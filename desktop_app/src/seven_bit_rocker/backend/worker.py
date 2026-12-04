"""Background QThread workers for non-blocking auto-charting and update checks."""

from __future__ import annotations

import json
import threading
import urllib.request
from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from ..runtime.console_guard import (
    SubprocessTracker,
    managed_subprocess_scope,
    redirect_std_streams,
)
from ..version import (
    APP_VERSION,
    RELEASES_URL,
    UPDATE_TIMEOUT_SECONDS,
    VERSION_CHECK_URL,
    is_newer_version,
)
from .interface import ChartCancelledError, ChartEngine, ChartJobConfig, ProgressUpdate


class ChartWorker(QThread):
    """Runs the selected ChartEngine on a background thread and emits UI-safe signals."""

    progress_changed = Signal(int, str, str)  # percent, stage, detail
    log_received = Signal(str)
    completed = Signal(object)  # ChartResult
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, engine: ChartEngine, config: ChartJobConfig, parent=None) -> None:
        super().__init__(parent)
        self._engine = engine
        self._config = config
        self._cancel_event = threading.Event()
        self._proc_tracker = SubprocessTracker()

    def request_cancel(self) -> None:
        """Signal the running engine to abort and immediately kill active child CLI tools."""
        self._cancel_event.set()
        self._proc_tracker.terminate_all()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _emit_progress(self, update: ProgressUpdate) -> None:
        pct = max(0, min(100, int(update.percent)))
        self.progress_changed.emit(pct, update.stage, update.detail)

    def run(self) -> None:
        try:
            with managed_subprocess_scope(self._proc_tracker), redirect_std_streams(
                self.log_received.emit
            ):
                result = self._engine.run(
                    self._config,
                    on_progress=self._emit_progress,
                    is_cancelled=self.is_cancelled,
                )
        except ChartCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.completed.emit(result)


@dataclass(frozen=True)
class UpdateInfo:
    """Payload emitted when a newer version is discovered in remote version.json."""

    version: str
    download_url: str
    notes: str = ""


class UpdateCheckWorker(QThread):
    """Non-blocking startup check against GitHub version.json with strict 2-second timeout."""

    update_available = Signal(object)  # UpdateInfo

    def __init__(
        self,
        url: str = VERSION_CHECK_URL,
        local_version: str = APP_VERSION,
        timeout_seconds: float = UPDATE_TIMEOUT_SECONDS,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._url = url
        self._local_version = local_version
        self._timeout = timeout_seconds
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self._cancel_event.is_set():
                return
            req = urllib.request.Request(
                self._url,
                headers={"User-Agent": f"7-Bit-Rocker/{self._local_version}"},
            )
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                raw = resp.read(32_768).decode("utf-8", errors="replace")
            if self._cancel_event.is_set():
                return
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                return

            remote_ver = str(
                payload.get("version")
                or payload.get("latest_version")
                or payload.get("tag_name")
                or ""
            ).strip()
            if not remote_ver:
                return

            if not self._cancel_event.is_set() and is_newer_version(remote_ver, self._local_version):
                download_url = str(
                    payload.get("download_url")
                    or payload.get("releases_url")
                    or RELEASES_URL
                ).strip()
                if not (
                    download_url.startswith("https://") or download_url.startswith("http://")
                ):
                    download_url = RELEASES_URL
                notes = str(payload.get("notes") or "").strip()
                normalized_ver = remote_ver.lstrip("vV")
                self.update_available.emit(
                    UpdateInfo(version=normalized_ver, download_url=download_url, notes=notes)
                )
        except Exception:
            # 100% offline-first: fail silently with zero popups or console noise.
            return


_EXITING_WORKERS: set[QThread] = set()


def retire_running_worker(worker: QThread | None, wait_ms: int = 1500) -> None:
    """Cancel and wait for a QThread without ever destroying a still-running C++ QThread."""
    if worker is None:
        return
    cancel_fn = getattr(worker, "request_cancel", None)
    if callable(cancel_fn):
        try:
            cancel_fn()
        except Exception:
            pass
    try:
        worker.setParent(None)
    except Exception:
        pass
    if not worker.isRunning():
        worker.deleteLater()
        return
    worker.wait(max(0, int(wait_ms)))
    if not worker.isRunning():
        worker.deleteLater()
        return
    _EXITING_WORKERS.add(worker)

    def _cleanup_retired(w: QThread = worker) -> None:
        _EXITING_WORKERS.discard(w)
        w.deleteLater()

    worker.finished.connect(_cleanup_retired)

