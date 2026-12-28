"""Production AutoCharter v8.0.0 desktop backend adapter."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from ..runtime.paths import (
    INSTRUMENT_LABELS,
    STITCHED_ALBUM_MARKER,
    autocharter_repo_root,
    local_appdata_root,
)
from .exporters import (
    apply_export_format,
    normalize_export_format,
    parse_song_ini,
    unpack_sng_archive,
)
from .interface import (
    AlbumStitchConfig,
    CancelCheck,
    ChartCancelledError,
    ChartJobConfig,
    ChartResult,
    ProgressCallback,
    ProgressUpdate,
)


_MAX_SONG_ID_LEN = 64


def _strip_redundant_parent_prefix(name: str, parent_name: str) -> str:
    """Strip a repeated parent album-folder prefix from a Bandcamp-style track filename."""
    parent_clean = re.sub(r"\s*\[7BR\]\s*$", "", str(parent_name or "").strip(), flags=re.IGNORECASE).strip()
    target = str(name or "").strip()
    if not parent_clean or not target:
        return target
    if target.lower().startswith(parent_clean.lower()) and len(target) > len(parent_clean):
        remainder = target[len(parent_clean) :]
        for sep in (" - ", " – ", " — ", "_-_", "_", " "):
            if remainder.startswith(sep):
                stripped = remainder[len(sep) :].strip(" .-_–—")
                if len(stripped) >= 2:
                    return stripped
                break
    return target


def _clean_song_id(input_path: Path, input_mode: str) -> str:
    raw = input_path.name if input_mode == "stems_folder" else input_path.stem
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", raw).strip(" .")
    if input_mode != "stems_folder":
        cleaned = _strip_redundant_parent_prefix(cleaned, input_path.parent.name)
    if len(cleaned) > _MAX_SONG_ID_LEN:
        cleaned = cleaned[:_MAX_SONG_ID_LEN].rstrip(" .-_–—")
    return cleaned or "7BR_Track"


def _resolve_remote_stems_cache_dir(
    cache_root: Path,
    job_cache_dir: Path,
    digest: str,
    model_key: str = "",
) -> Path:
    """Return compact remote-stems cache dir, reusing legacy `jobs/*_<digest>/remote_gpu_stems` only when model matches."""
    m_tag = str(model_key or "bs_roformer_sw").strip().lower()
    primary = (job_cache_dir / "r_df") if m_tag.startswith("deformer_") else (job_cache_dir / "r")
    if (primary / ".remote_stem_cache.json").is_file():
        return primary
    if not m_tag.startswith("deformer_"):
        legacy_root = cache_root / "jobs"
        if legacy_root.is_dir():
            suffix = f"_{digest}"
            for cand in sorted(legacy_root.iterdir()):
                if not cand.is_dir() or not cand.name.endswith(suffix):
                    continue
                leg_remote = cand / "remote_gpu_stems"
                if (leg_remote / ".remote_stem_cache.json").is_file():
                    return leg_remote
    return primary


def _build_isolated_song_entry(
    input_path: Path,
    input_mode: str,
    cache_root: Path,
    stem_model_tag: str = "",
) -> dict[str, object]:
    """Build a collision-free, Windows MAX_PATH-safe AutoCharter `song_entry`."""
    resolved = input_path.resolve()
    song_id = _clean_song_id(resolved, input_mode)
    stat_part = ""
    try:
        if resolved.is_file():
            st = resolved.stat()
            stat_part = f"|{int(st.st_size)}|{int(st.st_mtime_ns)}"
    except OSError:
        stat_part = ""
    mdl_part = f"|{stem_model_tag.strip().lower()}" if stem_model_tag else ""
    path_key = f"{str(resolved).lower()}{stat_part}{mdl_part}".encode("utf-8")
    digest = hashlib.sha256(path_key).hexdigest()[:10]

    job_cache_dir = cache_root / "j" / digest
    demucs_root = job_cache_dir / "d"
    stem_dir = demucs_root / "htdemucs_6s" / song_id
    grid_dir = job_cache_dir / "g"
    grid_dir.mkdir(parents=True, exist_ok=True)

    entry: dict[str, object] = {
        "id": song_id,
        "job_cache_dir": str(job_cache_dir),
        "path_digest": digest,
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
    """Adapter executing the full 17-module AutoCharter v8.0.0 pipeline for desktop jobs."""

    engine_name = "7-Bit Rocker Engine (AutoCharter v8.0.0)"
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
        eff_rhythm_track, eff_bass_companion_mode = (
            config.resolved_guitar_bass_routing()
        )

        # Only populate `explicit_dials` when Auto-Dial is disabled so AutoCharter's
        # closed-loop density calibration runs unhindered by default!
        explicit_dials: dict[str, int] = {}
        if not config.auto_dial:
            explicit_dials["GUITAR"] = config.difficulty_for("guitar")
            explicit_dials["BASS"] = config.difficulty_for("bass")
            explicit_dials["DRUMS"] = config.difficulty_for("drums")
            explicit_dials["KEYS_5LANE"] = config.difficulty_for("keys")
            explicit_dials["PRO_KEYS_25"] = config.difficulty_for("keys")

        use_remote_gpu = bool(
            config.input_mode != "stems_folder"
            and config.use_cloud_stem_endpoint
            and str(config.cloud_stem_endpoint_url or "").strip()
        )
        req_local_stem = str(config.local_stem_mode or "auto").strip().lower()
        req_stem_explicit = req_local_stem not in ("", "auto")
        eff_local_stem, _ = ac.resolve_effective_local_stem_mode(
            req_local_stem, explicit=req_stem_explicit
        )
        eff_cache_model_tag = (
            f"cloud:{str(config.cloud_stem_model or 'bs_roformer_sw').strip().lower()}"
            if use_remote_gpu
            else (
                "stems_folder"
                if config.input_mode == "stems_folder"
                else f"local:{eff_local_stem}"
            )
        )
        song_entry = _build_isolated_song_entry(
            config.input_path,
            config.input_mode,
            self._cache_root,
            stem_model_tag=eff_cache_model_tag,
        )
        song_id = str(song_entry["id"])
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
            ensemble_mode=bool(config.ensemble_mode),
            group_play_drums=bool(config.group_play_drums),
            choral_harmonies=bool(config.ensemble_mode),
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

            job_cache_dir = Path(str(song_entry["job_cache_dir"]))
            remote_stems_dir = _resolve_remote_stems_cache_dir(
                self._cache_root,
                job_cache_dir,
                str(song_entry["path_digest"]),
                model_key=str(config.cloud_stem_model or ""),
            )
            stem_tier_lbl = "12-Stem" if str(config.cloud_stem_model or "").startswith("deformer_") else "6-Stem"
            on_progress(
                ProgressUpdate(
                    percent=9,
                    stage=f"Separating {stem_tier_lbl} Audio on Remote GPU…",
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
                bass_companion_mode=eff_bass_companion_mode,
                rhythm_track=eff_rhythm_track,
                ensemble_mode=bool(config.ensemble_mode),
                group_play_drums=bool(config.group_play_drums),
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
                parsed_status = str(parsed_sc.get("status", "")).strip().upper()
                if parsed_status in ("PASS", "FAIL"):
                    carv_passed = (parsed_status == "PASS") and bool(audit_ok)
            except Exception:
                pass

        human_flow_pct: float | None = None
        rhythm_emitted_hint: bool | None = None
        if polish_json_path.is_file():
            try:
                pol = json.loads(polish_json_path.read_text(encoding="utf-8"))
                raw_hf = pol.get("human_flow_score")
                if isinstance(raw_hf, (int, float)):
                    human_flow_pct = float(raw_hf)
                rhy_det = pol.get("rhythm_guitar_detection")
                if isinstance(rhy_det, dict) and rhy_det.get("requested"):
                    rhythm_emitted_hint = bool(rhy_det.get("emitted", False))
            except Exception:
                pass

        # Copy .lead_in_pad_sec beside compiled output so stitch_album.py gets exact trim duration
        # even when AutoCharter stem cache resides under %LOCALAPPDATA%.
        stem_pad_marker = Path(str(song_entry["stem_dir"])) / ".lead_in_pad_sec"
        if stem_pad_marker.is_file():
            try:
                shutil.copy2(stem_pad_marker, output_dir / ".lead_in_pad_sec")
            except OSError:
                pass

        on_progress(
            ProgressUpdate(
                percent=97,
                stage=f"Exporting {fmt_spec.short_label}…",
                detail=f"Finalizing {fmt_spec.label}",
            )
        )
        primary_artifact = apply_export_format(
            output_dir,
            fmt_spec.key,
            protected_source_path=config.input_path,
        )
        generated_files = tuple(
            sorted(p for p in output_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        )

        if fmt_spec.pipeline_target == "rb3" and not carv_passed:
            on_progress(
                ProgressUpdate(
                    percent=100,
                    stage="CARV Audit Warning",
                    detail="RB3 draft written with CARV warnings (inspect audit_report.txt)",
                )
            )
        else:
            on_progress(ProgressUpdate(percent=100, stage="Stage Clear!", detail="Chart package ready!"))
        elapsed = time.monotonic() - started

        label_list = [INSTRUMENT_LABELS.get(i, i.title()) for i in config.instruments]
        if rhythm_emitted_hint is not None:
            rhythm_actually_emitted = rhythm_emitted_hint
        elif "diff_guitar" in ini_meta:
            try:
                rhythm_actually_emitted = int(str(ini_meta.get("diff_rhythm", "-1")).strip()) >= 0
            except ValueError:
                rhythm_actually_emitted = False
        else:
            rhythm_actually_emitted = eff_rhythm_track
        if rhythm_actually_emitted and "Guitar" in label_list:
            g_idx = label_list.index("Guitar")
            label_list[g_idx : g_idx + 1] = ["Lead Guitar", "Rhythm Guitar"]
        inst_labels = ", ".join(label_list)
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

    @staticmethod
    def _infer_album_metadata(
        config: AlbumStitchConfig,
        staged_dirs: Sequence[Path],
    ) -> tuple[str, str, str, str, str]:
        """Resolve `(name, artist, album, genre, year)` from explicit config, track INIs, or safe fallbacks."""
        inferred_artist = ""
        inferred_album = ""
        inferred_genre = ""
        inferred_year = ""
        ignored_artists = {"", "unknown artist", "unknown"}
        ignored_albums = {"", "unknown album", "unknown"}

        for d in staged_dirs:
            meta = parse_song_ini(d / "song.ini")
            if not meta:
                continue
            cand_artist = str(meta.get("artist") or "").strip()
            if not inferred_artist and cand_artist.lower() not in ignored_artists:
                inferred_artist = cand_artist
            cand_album = str(meta.get("album") or "").strip()
            if not inferred_album and cand_album.lower() not in ignored_albums:
                inferred_album = cand_album
            cand_genre = str(meta.get("genre") or "").strip()
            if not inferred_genre and cand_genre and cand_genre.lower() not in ("unknown", "unknown genre"):
                inferred_genre = cand_genre
            cand_year = str(meta.get("year") or "").strip()
            if not inferred_year and cand_year:
                inferred_year = cand_year

        out_clean = re.sub(r"\s*\[7BR\]\s*$", "", config.output_dir.name.strip(), flags=re.IGNORECASE)
        out_clean = re.sub(r"\s*\(full album\)\s*$", "", out_clean.strip(), flags=re.IGNORECASE).strip()

        album = str(config.album or "").strip() or inferred_album or out_clean or "Full Album"
        name = str(config.name or "").strip() or f"{album} (Full Album)"
        artist = str(config.artist or "").strip() or inferred_artist or "Various Artists"
        genre = str(config.genre or "").strip() or inferred_genre or "Rock"
        year = str(config.year or "").strip() or inferred_year or ""
        return name, artist, album, genre, year

    def stitch_album(
        self,
        config: AlbumStitchConfig,
        on_progress: ProgressCallback,
        is_cancelled: CancelCheck,
    ) -> ChartResult:
        started = time.monotonic()
        if is_cancelled():
            raise ChartCancelledError("Album stitching cancelled by user.")
        if len(config.package_paths) < 2:
            raise ValueError("Select at least 2 charted song packages to stitch a continuous album.")

        self._prepare_runtime_env()
        import stitch_album as sa

        fmt_spec = normalize_export_format(config.export_format)
        output_dir = config.output_dir.resolve()
        resolved_inputs: set[str] = set()
        for raw_in in config.package_paths:
            p_in = Path(raw_in).resolve()
            cand_dir = p_in.parent if p_in.is_file() else p_in
            norm_in = os.path.normcase(str(cand_dir))
            if norm_in == os.path.normcase(str(output_dir)):
                raise ValueError(
                    f"Stitch output folder '{output_dir}' matches input package '{p_in}'. "
                    "Choose a distinct output folder so source packages are not overwritten."
                )
            resolved_inputs.add(norm_in)
        if len(resolved_inputs) < 2:
            raise ValueError("Select at least 2 distinct charted song packages to stitch a continuous album.")

        on_progress(
            ProgressUpdate(
                percent=8,
                stage="Preparing Album Tracks…",
                detail=f"Inspecting {len(config.package_paths)} charted package(s)",
            )
        )

        stage_out_dir = output_dir.parent / f".{output_dir.name}.stitch_tmp_{os.getpid()}"
        if stage_out_dir.exists():
            shutil.rmtree(stage_out_dir, ignore_errors=True)

        try:
            with tempfile.TemporaryDirectory(prefix="7br_stitch_stage_") as tmp_root_str:
                tmp_root = Path(tmp_root_str)
                staged_dirs: list[Path] = []
                for idx, raw_pkg in enumerate(config.package_paths, start=1):
                    if is_cancelled():
                        raise ChartCancelledError("Album stitching cancelled by user.")
                    pkg_path = Path(raw_pkg).resolve()
                    if pkg_path.is_dir() and (pkg_path / "notes.mid").is_file():
                        staged_dirs.append(pkg_path)
                        continue

                    if pkg_path.is_file() and pkg_path.suffix.lower() == ".sng":
                        sng_file = pkg_path
                        pad_parent = pkg_path.parent
                    elif pkg_path.is_dir():
                        sng_candidates = sorted(pkg_path.glob("*.sng"))
                        if not sng_candidates:
                            raise FileNotFoundError(
                                f"Charted package missing notes.mid or .sng archive: '{pkg_path}'"
                            )
                        sng_file = sng_candidates[0]
                        pad_parent = pkg_path
                    else:
                        raise FileNotFoundError(f"Charted package not found: '{pkg_path}'")

                    stage_sub = tmp_root / f"trk_{idx:03d}"
                    sng_meta, _ = unpack_sng_archive(sng_file, stage_sub)
                    if not (stage_sub / "song.ini").is_file() and sng_meta:
                        ini_lines = ["[song]"] + [f"{k} = {v}" for k, v in sng_meta.items()]
                        (stage_sub / "song.ini").write_text("\n".join(ini_lines) + "\n", encoding="utf-8")
                    if not (stage_sub / ".lead_in_pad_sec").is_file():
                        pad_src = pad_parent / ".lead_in_pad_sec"
                        if pad_src.is_file():
                            try:
                                shutil.copy2(pad_src, stage_sub / ".lead_in_pad_sec")
                            except OSError:
                                pass
                    staged_dirs.append(stage_sub)

                name, artist, album, genre, year = self._infer_album_metadata(config, staged_dirs)
                on_progress(
                    ProgressUpdate(
                        percent=25,
                        stage="Stitching Continuous Album Audio & MIDI…",
                        detail=f"Merging {len(staged_dirs)} tracks into '{name}'",
                    )
                )
                print(
                    f"\n=== Stitching {len(staged_dirs)} track(s) -> '{output_dir}' "
                    f"(target={fmt_spec.pipeline_target}, gapless={bool(config.trim_lead_in)}) ===",
                    flush=True,
                )
                stage_out_dir.mkdir(parents=True, exist_ok=True)
                _, audit_ok = sa.stitch_album(
                    package_dirs=[str(p) for p in staged_dirs],
                    out_dir=str(stage_out_dir),
                    name=name,
                    artist=artist,
                    album=album,
                    genre=genre,
                    year=year,
                    target=fmt_spec.pipeline_target,
                    run_audit=bool(config.run_audit),
                    reuse_audio=False,
                    trim_lead_in=bool(config.trim_lead_in),
                )

            if is_cancelled():
                raise ChartCancelledError("Album stitching cancelled by user.")

            output_dir.mkdir(parents=True, exist_ok=True)
            # Clean stale export artifacts from any prior stitch into output_dir before publishing
            for stale_prev in list(output_dir.iterdir()):
                if stale_prev.is_file() and (
                    stale_prev.suffix.lower() in (".ogg", ".mid", ".chart", ".sng", ".png", ".ini", ".txt")
                    or stale_prev.name == STITCHED_ALBUM_MARKER
                ):
                    try:
                        stale_prev.unlink()
                    except OSError:
                        pass
            for built_f in stage_out_dir.iterdir():
                if built_f.is_file():
                    shutil.move(str(built_f), str(output_dir / built_f.name))
        finally:
            if stage_out_dir.exists():
                shutil.rmtree(stage_out_dir, ignore_errors=True)

        (output_dir / STITCHED_ALBUM_MARKER).write_text("stitched_album\n", encoding="utf-8")

        on_progress(
            ProgressUpdate(
                percent=92,
                stage=f"Exporting {fmt_spec.short_label}…",
                detail=f"Finalizing {fmt_spec.label}",
            )
        )
        primary_artifact = apply_export_format(output_dir, fmt_spec.key)
        generated_files = tuple(
            sorted(p for p in output_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        )

        on_progress(ProgressUpdate(percent=100, stage="Stage Clear!", detail="Full album package ready!"))
        elapsed = time.monotonic() - started
        summary = (
            f"Stitched {len(config.package_paths)} tracks into '{name}' -> "
            f"{fmt_spec.short_label} in {elapsed:.1f}s."
        )
        return ChartResult(
            output_dir=output_dir,
            chart_file=primary_artifact,
            generated_files=generated_files,
            instruments_charted=(),
            elapsed_seconds=elapsed,
            summary=summary,
            export_format=fmt_spec.key,
            bpm=0.0,
            carv_passed=bool(audit_ok),
            human_flow_pct=None,
            charter_notes_path=None,
            audit_report_path=None,
            is_mock_preview=False,
            stitched_output_dir=output_dir,
        )
