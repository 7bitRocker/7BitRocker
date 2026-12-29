"""Background QThread workers for non-blocking auto-charting and update checks."""

from __future__ import annotations

import json
import threading
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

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
from .interface import (
    AlbumStitchConfig,
    ChartCancelledError,
    ChartEngine,
    ChartJobConfig,
    ChartResult,
    ProgressUpdate,
)


class ChartWorker(QThread):
    """Runs one or more ChartJobConfigs on a background thread and emits UI-safe signals."""

    progress_changed = Signal(int, str, str)  # percent, stage, detail
    log_received = Signal(str)
    completed = Signal(object)  # ChartResult
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        engine: ChartEngine,
        config: ChartJobConfig | Sequence[ChartJobConfig] = (),
        batch_output_dir: Path | None = None,
        stitch_config: AlbumStitchConfig | None = None,
        stitch_only: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        if isinstance(config, ChartJobConfig):
            self._configs: tuple[ChartJobConfig, ...] = (config,)
        else:
            self._configs = tuple(config)
        self._stitch_config = stitch_config
        self._stitch_only = bool(stitch_only)
        if self._stitch_only:
            if self._stitch_config is None:
                raise ValueError("ChartWorker stitch_only=True requires stitch_config.")
        elif not self._configs:
            raise ValueError("ChartWorker requires at least one ChartJobConfig.")
        self._config = self._configs[0] if self._configs else None
        self._batch_output_dir = batch_output_dir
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

    def _run_batch(self) -> ChartResult:
        total = len(self._configs)
        results: list[ChartResult] = []
        failures: list[tuple[str, str]] = []
        wants_stitch = self._stitch_config is not None
        track_span_pct = 82.0 if wants_stitch else 100.0

        for idx, cfg in enumerate(self._configs, start=1):
            if self.is_cancelled():
                raise ChartCancelledError("Charting cancelled by user.")
            track_name = (
                cfg.output_dir.name.replace(" [7BR]", "").strip() or cfg.input_path.stem
            )
            print(f"\n=== [{idx}/{total}] Charting '{track_name}' -> {cfg.output_dir} ===", flush=True)

            def _emit_batch_progress(
                update: ProgressUpdate,
                _idx: int = idx,
                _name: str = track_name,
            ) -> None:
                sub_pct = max(0, min(100, int(update.percent)))
                overall = int(((_idx - 1) + (sub_pct / 100.0)) / total * track_span_pct)
                stage = f"[TRACK {_idx}/{total}] {update.stage}"
                detail = f"{_name} — {update.detail}" if update.detail else _name
                self.progress_changed.emit(max(0, min(100, overall)), stage, detail)

            try:
                res = self._engine.run(
                    cfg,
                    on_progress=_emit_batch_progress,
                    is_cancelled=self.is_cancelled,
                )
                results.append(res)
            except ChartCancelledError:
                raise
            except Exception as exc:
                if self.is_cancelled():
                    raise ChartCancelledError("Charting cancelled by user.") from exc
                err_txt = f"{type(exc).__name__}: {exc}"
                failures.append((track_name, err_txt))
                print(f"[!] Track {idx}/{total} FAILED ({track_name}): {err_txt}", flush=True)

        if not results:
            first_track, first_err = failures[0]
            raise RuntimeError(f"All {total} track(s) failed. First error ({first_track}): {first_err}")

        elapsed = round(sum(r.elapsed_seconds for r in results), 2)
        gen_files = tuple(f for r in results for f in r.generated_files)
        charted_insts = tuple(dict.fromkeys(inst for r in results for inst in r.instruments_charted))
        out_root = self._batch_output_dir or self._configs[0].output_dir.parent
        out_root.mkdir(parents=True, exist_ok=True)
        stitched_out_dir: Path | None = None
        all_carv_passed = all(r.carv_passed for r in results) and not failures
        summary = f"Batch Complete! {len(results)}/{total} songs charted in {elapsed:.1f}s"

        if wants_stitch and self._stitch_config is not None and not self.is_cancelled():
            is_strict_rb3 = str(self._configs[0].export_format or "").strip().lower().startswith("rb3")
            carv_failed_tracks = (
                [r.output_dir.name for r in results if not r.carv_passed]
                if is_strict_rb3
                else []
            )
            if failures:
                failures.append(
                    (
                        "Full Album Stitch (Skipped)",
                        f"Skipped continuous gapless stitch because {len(failures)} album track(s) failed.",
                    )
                )
            elif carv_failed_tracks:
                failures.append(
                    (
                        "Full Album Stitch (Skipped)",
                        f"Skipped RB3 album stitch because CARV check failed on: {', '.join(carv_failed_tracks[:3])}.",
                    )
                )
            else:
                uniq_dirs: list[Path] = []
                seen_norm: set[str] = set()
                for r in results:
                    nd = str(r.output_dir.resolve()).lower()
                    if nd not in seen_norm:
                        seen_norm.add(nd)
                        uniq_dirs.append(r.output_dir)
                succeeded_dirs = tuple(uniq_dirs)
                if len(succeeded_dirs) >= 2:
                    eff_stitch = replace(self._stitch_config, package_paths=succeeded_dirs)

                    def _emit_stitch_progress(update: ProgressUpdate) -> None:
                        sub_pct = max(0, min(100, int(update.percent)))
                        overall = int(82 + (sub_pct / 100.0) * 18)
                        stage = f"[FULL ALBUM] {update.stage}"
                        self.progress_changed.emit(max(0, min(100, overall)), stage, update.detail)

                    try:
                        stitch_res = self._engine.stitch_album(
                            eff_stitch,
                            on_progress=_emit_stitch_progress,
                            is_cancelled=self.is_cancelled,
                        )
                        elapsed = round(elapsed + stitch_res.elapsed_seconds, 2)
                        gen_files = gen_files + stitch_res.generated_files
                        stitched_out_dir = stitch_res.output_dir
                        all_carv_passed = all_carv_passed and stitch_res.carv_passed
                        summary = (
                            f"Album Complete! {len(results)}/{total} songs charted + "
                            f"stitched continuous album in {elapsed:.1f}s"
                        )
                    except ChartCancelledError:
                        raise
                    except Exception as stitch_exc:
                        if self.is_cancelled():
                            raise ChartCancelledError("Album stitching cancelled by user.") from stitch_exc
                        st_err = f"{type(stitch_exc).__name__}: {stitch_exc}"
                        failures.append(("Full Album Stitch", st_err))
                        all_carv_passed = False
                        print(f"[!] Continuous album stitch FAILED: {st_err}", flush=True)
                else:
                    print(
                        "[!] Skipping continuous album stitch: need at least 2 distinct succeeded tracks.",
                        flush=True,
                    )

        if failures:
            summary += f" ({len(failures)} failed — see errors below)"
        return ChartResult(
            output_dir=out_root,
            chart_file=results[-1].chart_file,
            generated_files=gen_files,
            instruments_charted=charted_insts,
            elapsed_seconds=elapsed,
            summary=summary,
            export_format=self._configs[0].export_format,
            bpm=results[-1].bpm,
            carv_passed=all_carv_passed,
            human_flow_pct=None,
            charter_notes_path=None,
            audit_report_path=None,
            is_mock_preview=all(r.is_mock_preview for r in results),
            stitched_output_dir=stitched_out_dir,
            succeeded_count=len(results),
            failed_tracks=tuple(failures),
        )

    def run(self) -> None:
        try:
            with managed_subprocess_scope(self._proc_tracker), redirect_std_streams(
                self.log_received.emit
            ):
                if self._stitch_only and self._stitch_config is not None:
                    result = self._engine.stitch_album(
                        self._stitch_config,
                        on_progress=self._emit_progress,
                        is_cancelled=self.is_cancelled,
                    )
                elif len(self._configs) == 1:
                    result = self._engine.run(
                        self._configs[0],
                        on_progress=self._emit_progress,
                        is_cancelled=self.is_cancelled,
                    )
                else:
                    result = self._run_batch()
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
    """Non-blocking startup/manual check against GitHub version.json with strict 2-second timeout."""

    update_available = Signal(object)  # UpdateInfo
    up_to_date = Signal(str)  # local_version
    check_failed = Signal(str)  # short error summary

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
                if not self._cancel_event.is_set():
                    self.check_failed.emit("Invalid release manifest")
                return

            remote_ver = str(
                payload.get("version")
                or payload.get("latest_version")
                or payload.get("tag_name")
                or ""
            ).strip()
            if not remote_ver:
                if not self._cancel_event.is_set():
                    self.check_failed.emit("Invalid release manifest")
                return

            if self._cancel_event.is_set():
                return
            if is_newer_version(remote_ver, self._local_version):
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
            else:
                self.up_to_date.emit(self._local_version)
        except Exception:
            # Silent for startup checks (nothing connected to check_failed); informative for manual checks.
            if not self._cancel_event.is_set():
                self.check_failed.emit("Could not reach GitHub")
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

