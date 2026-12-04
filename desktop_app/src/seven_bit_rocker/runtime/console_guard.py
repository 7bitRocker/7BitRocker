"""Windowed-mode console stream safety and hidden-console subprocess tracking.

In Windows GUI builds packaged with `--windowed` / `console=False`:
  1. `sys.stdout` and `sys.stderr` are `None` — `NullSafeStream` prevents `AttributeError` on
     `print()` / `tqdm` while throttling `\r` progress carriage-returns before emitting to Qt.
  2. Child CLI tools (`ffmpeg`, `ffprobe`, `demucs`) would otherwise flash momentary black
     terminal windows — `managed_subprocess_scope` injects `CREATE_NO_WINDOW` on Windows and
     tracks active `Popen` children so `CANCEL JOB` can kill them immediately.
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from typing import TextIO


class NullSafeStream(io.TextIOBase):
    """Writable text stream that never crashes when windowed and throttles CR progress spam."""

    def __init__(
        self,
        callback: Callable[[str], None] | None = None,
        mirror: TextIO | None = None,
        cr_min_interval_sec: float = 0.25,
    ) -> None:
        self._callback = callback
        self._mirror = mirror
        self._buffer = ""
        self._cr_interval = max(0.0, cr_min_interval_sec)
        self._last_cr_emit = 0.0
        self._lock = threading.Lock()

    @property
    def encoding(self) -> str:
        return "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def _emit_safe(self, line: str) -> None:
        if self._callback is None:
            return
        cleaned = line.strip()
        if not cleaned:
            return
        try:
            self._callback(cleaned)
        except Exception:
            pass

    def write(self, text: str) -> int:
        if not text:
            return 0
        to_emit: list[str] = []
        with self._lock:
            if self._mirror is not None:
                try:
                    self._mirror.write(text)
                except Exception:
                    pass
            if self._callback is not None:
                normalized = text.replace("\r\n", "\n")
                for ch in normalized:
                    if ch == "\n":
                        line, self._buffer = self._buffer, ""
                        to_emit.append(line)
                    elif ch == "\r":
                        line, self._buffer = self._buffer, ""
                        now = time.monotonic()
                        if now - self._last_cr_emit >= self._cr_interval:
                            self._last_cr_emit = now
                            to_emit.append(line)
                    else:
                        self._buffer += ch
        for line in to_emit:
            self._emit_safe(line)
        return len(text)

    def flush(self) -> None:
        line_to_emit = ""
        with self._lock:
            if self._mirror is not None:
                try:
                    self._mirror.flush()
                except Exception:
                    pass
            if self._callback is not None and self._buffer.strip():
                line_to_emit, self._buffer = self._buffer, ""
        if line_to_emit:
            self._emit_safe(line_to_emit)


def install_windowed_stream_guard() -> None:
    """Ensure sys.stdout/stderr and sys.__stdout__/__stderr__ are valid writable streams."""
    if sys.stdout is None:
        sys.stdout = NullSafeStream()
    if sys.stderr is None:
        sys.stderr = NullSafeStream()
    if getattr(sys, "__stdout__", None) is None:
        sys.__stdout__ = sys.stdout  # type: ignore[misc]
    if getattr(sys, "__stderr__", None) is None:
        sys.__stderr__ = sys.stderr  # type: ignore[misc]


@contextlib.contextmanager
def redirect_std_streams(on_line: Callable[[str], None]) -> Iterator[None]:
    """Safely capture stdout/stderr lines from backend calls and emit them to a UI signal."""
    install_windowed_stream_guard()
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    mirror_out = orig_stdout if not isinstance(orig_stdout, NullSafeStream) else None
    mirror_err = orig_stderr if not isinstance(orig_stderr, NullSafeStream) else None

    stdout_proxy = NullSafeStream(callback=on_line, mirror=mirror_out)
    stderr_proxy = NullSafeStream(callback=on_line, mirror=mirror_err)
    sys.stdout = stdout_proxy
    sys.stderr = stderr_proxy
    try:
        yield
    finally:
        stdout_proxy.flush()
        stderr_proxy.flush()
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr


class SubprocessTracker:
    """Thread-safe tracker that hides child console popups on Windows and kills trees on cancel."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()
        self._cancelled = False

    def reset(self) -> None:
        with self._lock:
            self._cancelled = False
            self._procs = {p for p in self._procs if p.poll() is None}

    @staticmethod
    def _kill_proc_tree(proc: subprocess.Popen) -> None:
        orig_popen = _ORIG_POPEN
        try:
            if sys.platform == "win32":
                orig_popen(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                ).wait(timeout=2.0)
            else:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def register(self, proc: subprocess.Popen) -> None:
        kill_now = False
        with self._lock:
            self._procs = {p for p in self._procs if p.poll() is None}
            if self._cancelled:
                kill_now = True
            else:
                self._procs.add(proc)
        if kill_now and proc.poll() is None:
            self._kill_proc_tree(proc)

    def terminate_all(self) -> None:
        with self._lock:
            self._cancelled = True
            live = [p for p in self._procs if p.poll() is None]
            self._procs.clear()
        for proc in live:
            self._kill_proc_tree(proc)


_ORIG_POPEN = subprocess.Popen
_PATCH_LOCK = threading.Lock()
_ACTIVE_TRACKERS: list[SubprocessTracker] = []


class _GuardedPopen(_ORIG_POPEN):  # type: ignore[misc]
    def __init__(self, *args, **kwargs):
        if sys.platform == "win32":
            no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            kwargs["creationflags"] = int(kwargs.get("creationflags", 0) or 0) | no_win
        super().__init__(*args, **kwargs)
        with _PATCH_LOCK:
            trackers = list(_ACTIVE_TRACKERS)
        for tracker in trackers:
            tracker.register(self)


@contextlib.contextmanager
def managed_subprocess_scope(tracker: SubprocessTracker) -> Iterator[SubprocessTracker]:
    """Suppress Windows console flashes on child processes and register them in `tracker`."""
    tracker.reset()
    with _PATCH_LOCK:
        if not _ACTIVE_TRACKERS:
            subprocess.Popen = _GuardedPopen  # type: ignore[assignment]
        _ACTIVE_TRACKERS.append(tracker)
    try:
        yield tracker
    finally:
        with _PATCH_LOCK:
            if tracker in _ACTIVE_TRACKERS:
                _ACTIVE_TRACKERS.remove(tracker)
            if not _ACTIVE_TRACKERS:
                subprocess.Popen = _ORIG_POPEN  # type: ignore[assignment]
