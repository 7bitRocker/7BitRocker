"""Production AutoCharter v7.0.0 desktop backend adapter."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from ..runtime.paths import INSTRUMENT_LABELS, autocharter_repo_root, local_appdata_root
from .exporters import apply_export_format, normalize_export_format, parse_song_ini
from .interface import (
    CancelCheck,
    ChartCancelledError,
    ChartJobConfig,
    ChartResult,
    ProgressCallback,
    ProgressUpdate,
)


def _clean_song_id(input_path: Path, input_mode: str) -> str:
    raw = input_path.name if input_mode == "stems_folder" else input_path.stem
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", raw).strip(" .")
    return cleaned or "7BR_Track"


def _build_isolated_song_entry(
    input_path: Path,
    input_mode: str,
    cache_root: Path,
) -> dict[str, object]:
    """Build a collision-free AutoCharter `song_entry` keeping a clean human `song_id`."""
    resolved = input_path.resolve()
    song_id = _clean_song_id(resolved, input_mode)
    path_key = str(resolved).lower().encode("utf-8")
    digest = hashlib.sha256(path_key).hexdigest()[:10]

    job_cache_dir = cache_root / "jobs" / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', song_id)[:40]}_{digest}"
    demucs_root = job_cache_dir / "stems_demucs"
    stem_dir = demucs_root / "htdemucs_6s" / song_id
    grid_dir = job_cache_dir / "beat_grids"
    grid_dir.mkdir(parents=True, exist_ok=True)

    entry: dict[str, object] = {
        "id": song_id,
        "stem_dir": str(stem_dir),
        "demucs_out_root": str(demucs_root),
        "mix_wav": str(grid_dir / f"{song_id}_fixed.wav"),
        "grid_npz": str(grid_dir / f"{song_id}_beat_grid.npz"),
        "audio_path": None,
        "raw_stems_dir": None,
        "album_dir": str(resolved.parent),
    }
    if input_mode == "stems_folder":
        entry["raw_stems_dir"] = str(resolved)
        entry["album_dir"] = str(resolved)
    else:
        entry["audio_path"] = str(resolved)
    return entry


class AutoCharterEngine:
    """Adapter executing the full 17-module AutoCharter v7.0.0 pipeline for desktop jobs."""

    engine_name = "7-Bit Rocker Engine (AutoCharter v7.0.0)"
    is_mock = False

    def __init__(self, cache_root: Path | None = None) -> None:
        self._cache_root = Path(cache_root) if cache_root else (local_appdata_root() / "cache")

    def _prepare_runtime_env(self) -> Path:
        repo_dir = autocharter_repo_root()
        repo_str = str(repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        self._cache_root.mkdir(parents=True, exist_ok=True)
        models_dir = local_appdata_root() / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        os.environ.setdefault("AUTOCHARTER_CACHE_ROOT", str(self._cache_root))
        os.environ.setdefault("TORCH_HOME", str(models_dir))
        if os.environ.get("SEVENBR_EDITION", "").strip().lower() == "commercial":
            os.environ["AUTOCHARTER_USE_ADTOF"] = "0"
        return repo_dir

    def run(
        self,
        config: ChartJobConfig,
        on_progress: ProgressCallback,
        is_cancelled: CancelCheck,
    ) -> ChartResult:
        started = time.monotonic()
        if is_cancelled():
            raise ChartCancelledError("Charting cancelled by user.")

        self._prepare_runtime_env()

        import autocharter as ac
        from charting_rules_and_profiles import PIPELINE_VERSION, SongChartJob
        from scoreboard_reporter import _parse_scorecard_text

        fmt_spec = normalize_export_format(config.export_format)
        selected_set = set(config.instruments or ("guitar", "bass", "drums", "keys", "vocals"))

        no_keys = "keys" not in selected_set
        no_vocals = "vocals" not in selected_set
        active_insts = [k for k in ("guitar", "bass", "drums", "keys") if k in selected_set]

        # Only populate `explicit_dials` when Auto-Dial is disabled so AutoCharter's
        # closed-loop density calibration runs unhindered by default!
        explicit_dials: dict[str, int] = {}
        if not config.auto_dial:
            explicit_dials["GUITAR"] = config.difficulty_for("guitar")
            explicit_dials["BASS"] = config.difficulty_for("bass")
            explicit_dials["DRUMS"] = config.difficulty_for("drums")
            explicit_dials["KEYS_5LANE"] = config.difficulty_for("keys")
            explicit_dials["PRO_KEYS_25"] = config.difficulty_for("keys")

        song_entry = _build_isolated_song_entry(
            config.input_path, config.input_mode, self._cache_root
        )
        song_id = str(song_entry["id"])

        req_local_stem = str(config.local_stem_mode or "auto").strip().lower()
        req_stem_explicit = req_local_stem not in ("", "auto")
        eff_local_stem, _ = ac.resolve_effective_local_stem_mode(
            req_local_stem, explicit=req_stem_explicit
        )

        use_remote_gpu = bool(
            config.input_mode != "stems_folder"
            and config.use_cloud_stem_endpoint
            and str(config.cloud_stem_endpoint_url or "").strip()
        )
        if config.input_mode != "stems_folder" and not use_remote_gpu:
            stem_dir_path = Path(str(song_entry["stem_dir"]))
            has_cached_stems = all(
                (stem_dir_path / f"{st_name}.wav").is_file()
                for st_name in ("drums", "bass", "guitar", "other")
            )
            is_commercial = os.environ.get("SEVENBR_EDITION", "").strip().lower() == "commercial"
            has_roformer = (
                not is_commercial and importlib.util.find_spec("audio_separator") is not None
            )
            has_demucs = (
                not is_commercial
                and (importlib.util.find_spec("demucs") is not None or shutil.which("demucs") is not None)
            )
            if eff_local_stem == "bs_roformer_sw":
                if not has_cached_stems and not has_roformer:
                    raise RuntimeError(
                        "Local BS-Roformer-SW separation requires 'audio-separator' (disabled in Commercial Edition). "
                        "Switch Local Stem Separator to Hardware-Smart Auto / HTDemucs 6s, or configure a Remote GPU Stem Endpoint."
                    )
            elif not has_cached_stems and not has_demucs:
                raise RuntimeError(
                    "Full-mix stem separation requires Demucs (included in the GPLv3 Community Edition) "
                    "or an opt-in Remote GPU Stem Endpoint in Settings. In Commercial Edition or "
                    "Demucs-free environments, load a pre-separated stems folder / .zip or configure a Remote GPU Stem Endpoint."
                )

        vocals_only = (not active_insts) and (not no_vocals)
        job = SongChartJob(
            song_path=str(config.input_path),
            song_id=song_id,
            tag=PIPELINE_VERSION,
            target=fmt_spec.pipeline_target,
            profile="auto",
            genre="auto",
            guitar_voice="auto",
            guitar=("guitar" in selected_set),
            bass=("standard" if "bass" in selected_set else "disabled"),
            drums=("drums" in selected_set),
            keys=("disabled" if no_keys else "auto"),
            vocals=(False if no_vocals else (True if vocals_only else "auto")),
            dials={
                "GUITAR": config.difficulty_for("guitar"),
                "BASS": config.difficulty_for("bass"),
                "DRUMS": config.difficulty_for("drums"),
                "KEYS_5LANE": config.difficulty_for("keys"),
                "PRO_KEYS_25": config.difficulty_for("keys"),
            },
            explicit_dials=explicit_dials,
            auto_polish=bool(config.auto_polish),
            auto_dial=bool(config.auto_dial),
            keep_versions=False,
        )

        output_dir = config.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        on_progress(
            ProgressUpdate(
                percent=5,
                stage="Loading Cartridge Audio…",
                detail=f"Preparing '{song_id}' -> {fmt_spec.short_label}",
            )
        )

        if use_remote_gpu:
            from .cloud_stem_client import fetch_remote_stems_for_audio

            job_cache_dir = Path(str(song_entry["demucs_out_root"])).parent
            remote_stems_dir = job_cache_dir / "remote_gpu_stems"
            on_progress(
                ProgressUpdate(
                    percent=9,
                    stage="Separating 6-Stem Audio on Remote GPU…",
                    detail=f"Streaming '{song_id}' to your private GPU endpoint ({config.cloud_stem_model})",
                )
            )
            rem_info = fetch_remote_stems_for_audio(
                audio_path=config.input_path,
                dest_dir=remote_stems_dir,
                endpoint_url=config.cloud_stem_endpoint_url,
                auth_token=config.cloud_stem_auth_token,
                model_key=config.cloud_stem_model,
                is_cancelled=is_cancelled,
            )
            song_entry["raw_stems_dir"] = str(remote_stems_dir)
            if rem_info.get("cached"):
                print(
                    f"[RemoteGPU] Reusing cached remote 6-stem pack ({len(rem_info['stems'])} stems) from '{remote_stems_dir}'.",
                    flush=True,
                )
            else:
                print(
                    f"[RemoteGPU] Separated {len(rem_info['stems'])} lossless stems on {rem_info['device']} "
                    f"in {rem_info['elapsed_seconds']:.1f}s -> '{remote_stems_dir}'.",
                    flush=True,
                )

        def _bridge_progress(pct: int, stage: str, detail: str) -> None:
            on_progress(ProgressUpdate(percent=pct, stage=stage, detail=detail))

        lyrics_str = (
            str(config.lyrics_path.resolve())
            if (config.lyrics_path is not None and config.lyrics_path.is_file())
            else ""
        )
        parts_arg = (
            ",".join(active_insts)
            if active_insts
            else ("vocals" if not no_vocals else "no-vocals")
        )

        try:
            audit_ok = ac.run_pipeline_for_job(
                job=job,
                song_entry=song_entry,
                genre_key="auto",
                instruments=active_insts,
                auto_skip_empty=True,
                stem_mode=req_local_stem,
                stem_mode_explicit=req_stem_explicit,
                reseparate=False,
                force_keys=None,
                no_vocals=no_vocals,
                lyrics_path=lyrics_str,
                playtest_mode=True,
                parts_override=parts_arg if len(active_insts) < 4 else None,
                custom_input_dir=str(song_entry.get("album_dir") or ""),
                audit_override=True,
                no_keys=no_keys,
                explicit_out_dir=str(output_dir),
                skip_scoreboard_record=True,
                progress_callback=_bridge_progress,
                cancel_check=is_cancelled,
            )
        except ac.PipelineCancelledError as exc:
            raise ChartCancelledError(str(exc)) from exc
        except Exception:
            if is_cancelled():
                raise ChartCancelledError("Charting cancelled by user.") from None
            raise

        if is_cancelled():
            raise ChartCancelledError("Charting cancelled by user.")

        # Read telemetry before optional .sng cleanup removes song.ini
        ini_meta = parse_song_ini(output_dir / "song.ini")
        display_title = ini_meta.get("name") or song_id
        audit_path = output_dir / "audit_report.txt"
        notes_md_path = output_dir / "CHARTER_NOTES.md"
        polish_json_path = output_dir / ".polish_summary.json"

        bpm = 0.0
        carv_passed = bool(audit_ok)
        if audit_path.is_file():
            try:
                parsed_sc = _parse_scorecard_text(
                    audit_path.read_text(encoding="utf-8", errors="replace"),
                    fallback_song_id=display_title,
                )
                bpm = float(parsed_sc.get("bpm") or 0.0)
                carv_passed = str(parsed_sc.get("status", "")).upper() == "PASS" or bool(audit_ok)
            except Exception:
                pass

        human_flow_pct: float | None = None
        if polish_json_path.is_file():
            try:
                pol = json.loads(polish_json_path.read_text(encoding="utf-8"))
                raw_hf = pol.get("human_flow_score")
                if isinstance(raw_hf, (int, float)):
                    human_flow_pct = float(raw_hf)
            except Exception:
                pass

        on_progress(
            ProgressUpdate(
                percent=97,
                stage=f"Exporting {fmt_spec.short_label}…",
                detail=f"Finalizing {fmt_spec.label}",
            )
        )
        primary_artifact = apply_export_format(output_dir, fmt_spec.key)
        generated_files = tuple(
            sorted(p for p in output_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        )

        on_progress(ProgressUpdate(percent=100, stage="Stage Clear!", detail="Chart package ready!"))
        elapsed = time.monotonic() - started

        inst_labels = ", ".join(INSTRUMENT_LABELS.get(i, i.title()) for i in config.instruments)
        bpm_tag = f" · {bpm:.1f} BPM" if bpm > 0 else ""
        flow_tag = f" · {human_flow_pct:.1f}% Human Flow" if human_flow_pct is not None else ""
        carv_tag = " · CARV PASS" if carv_passed else ""
        summary = (
            f"Charted '{display_title}' -> {fmt_spec.short_label} ({inst_labels}) "
            f"in {elapsed:.1f}s{bpm_tag}{flow_tag}{carv_tag}."
        )

        return ChartResult(
            output_dir=output_dir,
            chart_file=primary_artifact,
            generated_files=generated_files,
            instruments_charted=tuple(config.instruments),
            elapsed_seconds=elapsed,
            summary=summary,
            export_format=fmt_spec.key,
            bpm=bpm,
            carv_passed=carv_passed,
            human_flow_pct=human_flow_pct,
            charter_notes_path=notes_md_path if notes_md_path.is_file() else None,
            audit_report_path=audit_path if audit_path.is_file() else None,
            is_mock_preview=False,
        )
