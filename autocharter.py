import os
import re
import sys
import io
import time
import uuid
import contextlib
import functools
import subprocess
import threading
import argparse
from typing import Any, Callable
import soundfile as _sf
if not hasattr(_sf, "SoundFileRuntimeError"):
    _sf.SoundFileRuntimeError = getattr(_sf, "LibsndfileError", RuntimeError)
from charting_rules_and_profiles import (
    DEFAULT_OUTPUT_TARGET,
    OUTPUT_CURRENT_SUBDIR,
    OUTPUT_PREVIOUS_SUBDIR,
    OUTPUT_TARGET_PROFILES,
    PIPELINE_VERSION,
    SongChartJob,
    VALID_GENRES,
    VALID_GUITAR_VOICES,
    VALID_OUTPUT_TARGETS,
    format_benchmark_prefix,
    hidden_subprocess_kwargs,
    iter_packaged_song_dirs,
    normalize_genre,
    normalize_guitar_voice,
    normalize_output_target,
    probe_audio_ffprobe,
    resolve_current_output_dir,
)
from guitar_and_bass import (
    GENRE_PRESETS,
    SUPPORTED_CHART_PROFILES,
    load_chart_hints,
    resolve_song_chart_hints,
    inspect_stem_activity,
    auto_detect_genre,
    detect_ai_music_profile,
    detect_ghost_piano_bleed,
)
from package_song import (
    KNOWN_METADATA,
    _parse_leading_track_num,
    discover_songs as _leaf_discover_songs,
    find_ffmpeg_executable,
    find_ffprobe_executable,
    extract_audio_metadata,
    format_versioned_name,
    is_multistem_folder,
    load_album_metadata,
    match_songs_query,
    prune_old_song_outputs,
    strip_version_and_build_tags,
)
from scoreboard_reporter import (
    _atomic_write_text,
    _build_scoreboard_markdown_from_dir,
    _find_latest_packaged_output_for_song as _sr_find_latest_packaged_output_for_song,
    _flush_audit_benchmark_rows,
    _parse_scorecard_text,
    archive_benchmark_snapshot,
    format_charter_dashboard_card,
    prune_stale_benchmark_scorecards,
    record_audit_benchmark,
    regenerate_playtest_md,
    regenerate_scoreboard_md,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_SONGS_DIR = os.path.join(ROOT_DIR, "Test Songs")
BENCHMARK_SONGS_DIR = os.path.join(ROOT_DIR, "Benchmark Songs")
DEFAULT_CHART_QUEUE_DIR = (
    os.environ.get("AUTOCHARTER_CHART_QUEUE_DIR", "").strip()
    or os.path.join(os.path.expanduser("~"), "Music", "Songs to Chart")
)
_CACHE_ROOT_OVERRIDE = os.environ.get("AUTOCHARTER_CACHE_ROOT", "").strip()
DEMUCS_OUT_ROOT = (
    os.path.join(_CACHE_ROOT_OVERRIDE, "stems_demucs")
    if _CACHE_ROOT_OVERRIDE
    else os.path.join(ROOT_DIR, "stems_demucs")
)
DEMUCS_6S_DIR = os.path.join(DEMUCS_OUT_ROOT, "htdemucs_6s")
OUTPUT_ROOT = os.path.join(ROOT_DIR, "Output")
GRID_CACHE_DIR = (
    os.path.join(_CACHE_ROOT_OVERRIDE, "beat_grids")
    if _CACHE_ROOT_OVERRIDE
    else os.path.join(ROOT_DIR, "cache", "beat_grids")
)
BENCHMARKS_DIR = os.path.join(ROOT_DIR, "benchmarks")
SCORECARDS_DIR = os.path.join(BENCHMARKS_DIR, "scorecards")
HISTORY_DIR = os.path.join(BENCHMARKS_DIR, "history")
SCOREBOARD_HISTORY_MD = os.path.join(BENCHMARKS_DIR, "SCOREBOARD_HISTORY.md")
PLAYTEST_SCORECARDS_DIR = os.path.join(BENCHMARKS_DIR, "playtest_scorecards")
PLAYTEST_SONGS_MD = os.path.join(BENCHMARKS_DIR, "PLAYTEST_SONGS.md")
PYTHON_EXE = sys.executable
DEMUCS_EXE = os.path.join(os.path.dirname(PYTHON_EXE), "Scripts", "demucs.exe")


class PipelineCancelledError(RuntimeError):
    """Raised when an external caller (such as the Desktop GUI) cancels an active pipeline run."""


def get_demucs_cmd_prefix(demucs_exe: str = DEMUCS_EXE) -> list[str]:
    """Resolve the command prefix to run Demucs across Conda, venv, and frozen PyInstaller builds."""
    import shutil as _sh_dm_cmd

    if demucs_exe and os.path.isfile(demucs_exe):
        return [demucs_exe]
    which_dm = _sh_dm_cmd.which("demucs")
    if which_dm and os.path.isfile(which_dm):
        return [which_dm]
    if getattr(sys, "frozen", False):
        return [sys.executable, "--internal-demucs"]
    return [sys.executable, "-m", "demucs.separate"]


def detect_local_torch_accelerator() -> tuple[str, str]:
    """
    Detect whether a local CUDA GPU accelerator is available for PyTorch workloads
    (`Demucs`, `ADTOF-PyTorch`, `MMS_FA`), honoring `AUTOCHARTER_DEVICE=auto|cuda|cpu`.
    Returns `(device_key, human_label)` where `device_key` is `'cuda'` or `'cpu'`.
    """
    req_dev = os.environ.get("AUTOCHARTER_DEVICE", "auto").strip().lower()
    if req_dev in ("cpu", "0", "false", "off"):
        return "cpu", "CPU (forced via AUTOCHARTER_DEVICE)"
    try:
        from vocals_and_harmonies import _import_torch_and_torchaudio

        torch_mod, _ = _import_torch_and_torchaudio(need_torchaudio=False)
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            try:
                dev_name = str(torch_mod.cuda.get_device_name(0) or "CUDA GPU")
            except Exception:
                dev_name = "CUDA GPU"
            return "cuda", f"CUDA ({dev_name})"
    except Exception:
        pass
    return "cpu", "CPU"


def _demucs_device_args() -> list[str]:
    """Return `['-d', 'cuda']` when a local CUDA GPU is active, else `[]`."""
    dev_key, _ = detect_local_torch_accelerator()
    return ["-d", "cuda"] if dev_key == "cuda" else []


VALID_LOCAL_STEM_MODES = (
    "auto",
    "roformer",
    "bs_roformer_sw",
    "6s",
    "hybrid",
    "split_stereo_ft",
)


def has_local_audio_separator() -> bool:
    """Return True when `audio_separator` is installed locally."""
    import importlib.util

    return importlib.util.find_spec("audio_separator") is not None


def resolve_effective_local_stem_mode(
    requested_mode: str = "auto",
    explicit: bool = False,
) -> tuple[str, bool]:
    """
    Hardware-Smart Local Stem Separator Router:
      - `'auto'` (default): Selects `'bs_roformer_sw'` whenever a local CUDA GPU accelerator
        is active AND `audio-separator` is installed; otherwise
        selects `'6s'` (`htdemucs_6s`) so CPU-only machines avoid a 45-minute Roformer stall.
      - `'roformer'` / `'bs_roformer_sw'`: Explicitly selects `'bs_roformer_sw'` (`explicit=True`).
      - `'6s'` / `'hybrid'` / `'split_stereo_ft'`: Preserves the requested Demucs mode and `explicit` flag.
    """
    m = str(requested_mode or "auto").strip().lower()
    if m in ("roformer", "bs_roformer_sw"):
        return "bs_roformer_sw", True
    if m in ("6s", "hybrid", "split_stereo_ft"):
        return m, bool(explicit)
    dev_key, _ = detect_local_torch_accelerator()
    if dev_key == "cuda" and has_local_audio_separator():
        return "bs_roformer_sw", False
    return "6s", False


def resolve_uvr_model_cache_dir() -> str:
    """
    Locate or choose the local directory for `audio-separator` checkpoints (`BS-Roformer-SW.ckpt`),
    preferring any directory that already contains `BS-Roformer-SW.ckpt` to avoid a 667 MB re-download.
    """
    explicit_dir = os.environ.get("AUTOCHARTER_UVR_MODEL_DIR", "").strip()
    if explicit_dir:
        return explicit_dir

    bridge_root = os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge"
    torch_home = os.environ.get("TORCH_HOME", "").strip()
    candidates = [
        os.path.join(bridge_root, "UVR_Models") if bridge_root else "",
        os.path.join(torch_home, "uvr_models") if torch_home else "",
        os.path.join(DEMUCS_OUT_ROOT, "uvr_models"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, "BS-Roformer-SW.ckpt")):
            return cand
    if torch_home:
        return os.path.join(torch_home, "uvr_models")
    return os.path.join(DEMUCS_OUT_ROOT, "uvr_models")


def _infer_raw_stems_mode(raw_stems_dir: str) -> str:
    """
    Inspect `raw_stems_dir` for a `7br_stem_pack.json` manifest (produced by the Colab GPU Stemmer
    or BYO Modal/LAN GPU Stemmer). Returns `'bs_roformer_sw'` or `'6s'` when separated from a full
    mix so downstream bleed guards remain active, or `'multistem'` for genuine studio multitracks.
    """
    import json as _pk_json

    if not raw_stems_dir or not os.path.isdir(raw_stems_dir):
        return "multistem"
    manifest_p = os.path.join(raw_stems_dir, "7br_stem_pack.json")
    if not os.path.isfile(manifest_p):
        return "multistem"
    try:
        with open(manifest_p, "r", encoding="utf-8") as mf:
            data = _pk_json.load(mf)
        mdl = str((data or {}).get("model") or "").strip().lower()
        if "roformer" in mdl:
            return "bs_roformer_sw"
        if "demucs" in mdl or "6s" in mdl:
            return "6s"
    except Exception:
        pass
    return "bs_roformer_sw"

def discover_songs(
    test_songs_dir: str | None = None,
    demucs_6s_dir: str | None = None,
    only_in_test_dir: bool = False,
    benchmark_mode: bool | None = None,
) -> list[dict]:
    """
    Discover all songs in `test_songs_dir` and `demucs_6s_dir` via `charting_rules_and_profiles.discover_songs`
    while honoring module-level `TEST_SONGS_DIR`, `DEMUCS_6S_DIR`, and `BENCHMARK_SONGS_DIR` overrides.
    """
    return _leaf_discover_songs(
        test_songs_dir=TEST_SONGS_DIR if test_songs_dir is None else test_songs_dir,
        demucs_6s_dir=DEMUCS_6S_DIR if demucs_6s_dir is None else demucs_6s_dir,
        only_in_test_dir=only_in_test_dir,
        benchmark_mode=benchmark_mode,
        benchmark_songs_dir=BENCHMARK_SONGS_DIR,
    )


def resolve_requested_instruments(
    instruments_arg: str = "guitar,bass,drums,keys",
    parts_arg: str | None = None,
    no_keys: bool = False,
    force_keys: bool = False,
    instrumental: bool = False,
) -> dict:
    """
    Resolve active chart instruments and packaging flags from CLI part toggles:
      - `--parts` (e.g., `guitar,bass,drums` or `guitar,bass,drums,keys`)
      - `--no-keys` (force-disable `PART KEYS` and `keys.ogg`)
      - `--force-keys` (override ghost-piano bleed detector and force `PART KEYS`)
      - `--instrumental` / `--no-vocals` (omit `vocals.ogg` from `Output/`)
    """
    raw_str = parts_arg if (parts_arg is not None and str(parts_arg).strip() != "") else instruments_arg
    tokens = [t.strip().lower() for t in str(raw_str).replace(";", ",").split(",") if t.strip()]

    valid_insts = []
    for t in tokens:
        if t in ("guitar", "bass", "drums", "keys") and t not in valid_insts:
            valid_insts.append(t)

    if no_keys:
        valid_insts = [i for i in valid_insts if i != "keys"]
    elif force_keys and "keys" not in valid_insts:
        valid_insts.append("keys")

    no_vocs = bool(instrumental)
    if parts_arg is not None and ("no-vocals" in tokens or "novocals" in tokens or "instrumental" in tokens):
        no_vocs = True

    return {
        "instruments": valid_insts,
        "force_keys": bool(force_keys) and not bool(no_keys),
        "no_vocals": no_vocs,
    }


def _compute_multistem_ingest_manifest(
    raw_stems_dir: str,
    fold_keys_and_other_into_guitar: bool,
) -> dict:
    """Compute source-stem SHA-256 fingerprint + folding-routing manifest for `raw_stems_dir`."""
    sources: dict[str, dict] = {}
    if raw_stems_dir and os.path.isdir(raw_stems_dir):
        for fname in sorted(os.listdir(raw_stems_dir)):
            if not fname.lower().endswith((".mp3", ".wav", ".flac", ".ogg", ".m4a")):
                continue
            fpath = os.path.join(raw_stems_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                st = os.stat(fpath)
                sources[fname] = {
                    "size": int(st.st_size),
                    "sha256": _file_sha256_short(fpath),
                }
            except Exception:
                sources[fname] = {"size": 0, "sha256": ""}
    return {
        "version": 1,
        "fold_keys_and_other_into_guitar": bool(fold_keys_and_other_into_guitar),
        "sources": sources,
    }


def ingest_multistem_folder(
    raw_stems_dir: str,
    stem_dir: str,
    mix_wav: str,
    fold_keys_and_other_into_guitar: bool = False,
):
    """
    Decode a multi-stem export folder (e.g., Suno 12-stem MP3/WAV or UVR5/Colab folder) via `ffmpeg`
    into `44100 Hz` stereo float32 arrays and downmix into the 6 canonical AutoCharter stems
    (`drums.wav`, `bass.wav`, `guitar.wav`, `piano.wav`, `vocals.wav`, `other.wav`) plus `mix_wav`.
    When `fold_keys_and_other_into_guitar=True`, funnels 100% of `guitar + keyboard + synth + strings +
    brass + woodwinds + other` directly into `guitar.wav` and writes a silent `piano.wav`.
    """
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg executable is required to ingest multi-stem folders.")

    target_sr = 44100
    raw_audio_files = sorted(
        f
        for f in os.listdir(raw_stems_dir)
        if f.lower().endswith((".mp3", ".wav", ".flac", ".ogg", ".m4a"))
    )
    has_dry_lead = any("lead_vocals_dry" in f.lower() for f in raw_audio_files)
    has_stage2_vox = any(
        f.lower().startswith("02_") or ("lead" in f.lower() and "vocal" in f.lower())
        for f in raw_audio_files
    )
    has_stage3_inst = any(f.lower().startswith("03_") for f in raw_audio_files)
    has_stage4_split = any(f.lower().startswith("04_") for f in raw_audio_files)

    audio_files = []
    for f in raw_audio_files:
        low_f = f.lower()
        if low_f.startswith("trash_"):
            continue
        if low_f.startswith("01_master_vocals") and has_stage2_vox:
            continue
        if low_f.startswith("01_master_instrumental") and (has_stage3_inst or has_stage4_split):
            continue
        if has_dry_lead and "lead_vocals_wet" in low_f:
            continue
        if has_stage4_split and (low_f.startswith("03_other_") or low_f.startswith("05_")):
            continue
        audio_files.append(f)

    if not audio_files:
        raise FileNotFoundError(f"No audio stem files found in '{raw_stems_dir}'.")

    print(
        f"Ingesting {len(audio_files)}-stem folder '{raw_stems_dir}' -> '{stem_dir}' (44.1kHz 16-bit WAV)...",
        flush=True,
    )

    file_infos = {}
    declared_durs = []
    for fname in audio_files:
        p = os.path.join(raw_stems_dir, fname)
        try:
            inf = sf.info(p)
            file_infos[fname] = inf
            if inf.duration > 0:
                declared_durs.append(float(inf.duration))
        except Exception:
            pass
    consensus_dur_sec = float(np.median(declared_durs)) if declared_durs else 0.0

    decoded = {}
    max_frames = 0
    for fname in audio_files:
        p = os.path.join(raw_stems_dir, fname)
        inf = file_infos.get(fname)
        if (
            inf is not None
            and consensus_dur_sec > 5.0
            and inf.samplerate != target_sr
            and abs(float(inf.duration) - consensus_dur_sec) / consensus_dur_sec > 0.03
            and abs((float(inf.frames) / float(target_sr)) - consensus_dur_sec) / consensus_dur_sec <= 0.005
        ):
            print(
                f"  [MultiStem SampleRateFix] '{fname}' has {inf.samplerate}Hz header ({inf.duration:.2f}s) "
                f"but raw frames match {target_sr}Hz consensus ({inf.frames / float(target_sr):.2f}s) -> reading raw {target_sr}Hz PCM",
                flush=True,
            )
            stereo, _ = sf.read(p, dtype="float32", always_2d=True)
            if stereo.shape[1] == 1:
                stereo = np.repeat(stereo, 2, axis=1)
            elif stereo.shape[1] > 2:
                stereo = stereo[:, :2]
            stereo = np.ascontiguousarray(stereo, dtype=np.float32)
            n_frames = len(stereo)
        elif (
            inf is not None
            and int(inf.samplerate) == target_sr
            and fname.lower().endswith((".wav", ".flac", ".ogg"))
        ):
            stereo, _ = sf.read(p, dtype="float32", always_2d=True)
            if stereo.shape[1] == 1:
                stereo = np.repeat(stereo, 2, axis=1)
            elif stereo.shape[1] > 2:
                stereo = stereo[:, :2]
            stereo = np.ascontiguousarray(stereo, dtype=np.float32)
            n_frames = len(stereo)
        else:
            cmd = [
                ffmpeg_exe,
                "-nostdin",
                "-v",
                "error",
                "-i",
                p,
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "2",
                "-ar",
                str(target_sr),
                "pipe:1",
            ]
            res = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=300,
                check=True,
                **hidden_subprocess_kwargs(),
            )
            arr = np.frombuffer(res.stdout, dtype=np.float32)
            n_frames = len(arr) // 2
            stereo = arr[: n_frames * 2].reshape((n_frames, 2)).copy()
        decoded[fname] = stereo
        if n_frames > max_frames:
            max_frames = n_frames

    def _pad(arr: np.ndarray) -> np.ndarray:
        if len(arr) < max_frames:
            out = np.zeros((max_frames, 2), dtype=np.float32)
            out[: len(arr), :] = arr
            return out
        return arr[:max_frames]

    zero_stem = np.zeros((max_frames, 2), dtype=np.float32)
    buckets = {
        "lead_vocals": zero_stem.copy(),
        "backing_vocals": zero_stem.copy(),
        "vocals": zero_stem.copy(),
        "drums": zero_stem.copy(),
        "percussion": zero_stem.copy(),
        "bass": zero_stem.copy(),
        "guitar": zero_stem.copy(),
        "lead_guitar": zero_stem.copy(),
        "rhythm_guitar": zero_stem.copy(),
        "keyboard": zero_stem.copy(),
        "synth": zero_stem.copy(),
        "strings": zero_stem.copy(),
        "brass": zero_stem.copy(),
        "woodwinds": zero_stem.copy(),
        "other": zero_stem.copy(),
    }

    has_lead_vox = False
    has_backing_vox = False
    has_main_gtr = False
    has_lead_gtr = False
    has_rhy_gtr = False

    # Fast lossless passthrough for Meta DeFormer 12-stem folders (6 canonical + up to 9 granular WAVs):
    # Avoid double-summing `guitar + e_guitar + ac_guitar` or `piano + piano_acoustic + keys_synth`,
    # and preserve all granular DeFormer WAVs in `stem_dir` for Stage 3 & Ensemble Mode routing.
    _df_canon_roles = ("drums", "bass", "guitar", "piano", "vocals", "other")
    _df_aux_roles = (
        "e_guitar",
        "ac_guitar",
        "piano_acoustic",
        "keys_synth",
        "wind",
        "strings",
        "pitched_perc",
        "sitar",
        "sfx",
    )
    _df_role_aliases = {
        "guitar_electric": "e_guitar",
        "electric_guitar": "e_guitar",
        "guitar_acoustic": "ac_guitar",
        "acoustic_guitar": "ac_guitar",
        "keys": "keys_synth",
        "winds": "wind",
    }
    _decoded_by_role: dict[str, np.ndarray] = {}
    for fn, arr in decoded.items():
        raw_r = os.path.splitext(fn.lower())[0].strip()
        norm_r = _df_role_aliases.get(raw_r, raw_r)
        if norm_r in _decoded_by_role and norm_r != raw_r:
            _decoded_by_role[norm_r] = _decoded_by_role[norm_r] + _pad(arr)
        else:
            _decoded_by_role[norm_r] = _pad(arr)
    _has_df_vox = any(r in _decoded_by_role for r in ("vocals", "vocals_lead"))
    _has_df_gtr = any(r in _decoded_by_role for r in ("guitar", "e_guitar", "ac_guitar"))
    _is_deformer_pack = (
        all(r in _decoded_by_role for r in ("drums", "bass"))
        and _has_df_vox
        and _has_df_gtr
        and any(
            r in _decoded_by_role
            for r in ("e_guitar", "ac_guitar", "piano_acoustic", "keys_synth", "wind", "strings", "pitched_perc")
        )
    )
    if _is_deformer_pack:
        def _safe_peak_df(arr: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
            pk = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
            return (arr * (ceiling / pk)).astype(np.float32) if pk > ceiling else arr.astype(np.float32)

        canon_map_df: dict[str, np.ndarray] = {
            "drums": _decoded_by_role.get("drums", zero_stem).copy(),
            "bass": _decoded_by_role.get("bass", zero_stem).copy(),
            "vocals": (
                _decoded_by_role["vocals"].copy()
                if "vocals" in _decoded_by_role
                else (
                    _decoded_by_role.get("vocals_lead", zero_stem)
                    + 0.85 * _decoded_by_role.get("vocals_backing", zero_stem)
                ).astype(np.float32)
            ),
            "guitar": (
                _decoded_by_role["guitar"].copy()
                if "guitar" in _decoded_by_role
                else (
                    _decoded_by_role.get("e_guitar", zero_stem)
                    + _decoded_by_role.get("ac_guitar", zero_stem)
                ).astype(np.float32)
            ),
            "piano": (
                _decoded_by_role["piano"].copy()
                if "piano" in _decoded_by_role
                else (
                    _decoded_by_role.get("piano_acoustic", zero_stem)
                    + _decoded_by_role.get("keys_synth", zero_stem)
                ).astype(np.float32)
            ),
        }
        other_musical_df = (
            _decoded_by_role.get("wind", zero_stem)
            + _decoded_by_role.get("strings", zero_stem)
            + _decoded_by_role.get("pitched_perc", zero_stem)
            + _decoded_by_role.get("sitar", zero_stem)
        ).astype(np.float32)
        sfx_only_df = _decoded_by_role.get("sfx", zero_stem)
        if "other" in _decoded_by_role:
            canon_map_df["other"] = _decoded_by_role["other"].copy()
        else:
            canon_map_df["other"] = (other_musical_df + sfx_only_df).astype(np.float32)

        full_mix_df = sum((canon_map_df[r] for r in _df_canon_roles), zero_stem.copy())
        if fold_keys_and_other_into_guitar:
            # Fold musical keyboard & melodic non-SFX instruments cleanly into canonical guitar.wav
            # without double-summing granular guitar stems and NEVER folding sfx.wav applause into guitar!
            has_gran_other = any(
                r in _decoded_by_role for r in ("wind", "strings", "pitched_perc", "sitar")
            )
            fold_other_part = (
                other_musical_df
                if (has_gran_other or "sfx" in _decoded_by_role)
                else canon_map_df["other"]
            )
            canon_map_df["guitar"] = (
                canon_map_df["guitar"] + canon_map_df["piano"] + fold_other_part
            ).astype(np.float32)
            canon_map_df["piano"] = zero_stem.copy()
            canon_map_df["other"] = sfx_only_df.copy() if "sfx" in _decoded_by_role else zero_stem.copy()

        os.makedirs(stem_dir, exist_ok=True)
        for r_name in _df_canon_roles:
            arr_r = canon_map_df.get(r_name, zero_stem)
            sub_t = "FLOAT" if r_name == "vocals" else "PCM_16"
            sf.write(os.path.join(stem_dir, f"{r_name}.wav"), _safe_peak_df(arr_r), target_sr, subtype=sub_t)
        for aux_name in _df_aux_roles:
            aux_p = os.path.join(stem_dir, f"{aux_name}.wav")
            if aux_name in _decoded_by_role:
                sf.write(
                    aux_p,
                    _safe_peak_df(_decoded_by_role[aux_name]),
                    target_sr,
                    subtype="PCM_16",
                )
            elif os.path.isfile(aux_p):
                try:
                    os.remove(aux_p)
                except OSError:
                    pass
        for v_opt in ("vocals_lead", "vocals_backing"):
            vp = os.path.join(stem_dir, f"{v_opt}.wav")
            if v_opt in _decoded_by_role:
                sf.write(
                    vp,
                    _safe_peak_df(_decoded_by_role[v_opt]),
                    target_sr,
                    subtype="FLOAT",
                )
            elif os.path.isfile(vp):
                try:
                    os.remove(vp)
                except OSError:
                    pass
        for stale_g_split in ("lead_guitar.wav", "rhythm_guitar.wav", "_deformer_smart_guitar.wav"):
            sgp = os.path.join(stem_dir, stale_g_split)
            if os.path.isfile(sgp):
                try:
                    os.remove(sgp)
                except OSError:
                    pass
        mpk = float(np.max(np.abs(full_mix_df))) if full_mix_df.size > 0 else 0.0
        if mpk > 1e-6:
            full_mix_df = (full_mix_df * (0.92 / mpk)).astype(np.float32)
        os.makedirs(os.path.dirname(os.path.abspath(mix_wav)), exist_ok=True)
        sf.write(mix_wav, full_mix_df, target_sr, subtype="PCM_16")
        import shutil as _sh_df
        for f in os.listdir(raw_stems_dir):
            if f.lower().endswith((".lrc", ".txt")):
                src_l = os.path.join(raw_stems_dir, f)
                dst_l = os.path.join(stem_dir, f)
                if os.path.isfile(src_l) and os.path.abspath(src_l) != os.path.abspath(dst_l):
                    _sh_df.copy2(src_l, dst_l)
        inferred_df_mode = _infer_raw_stems_mode(raw_stems_dir)
        with open(os.path.join(stem_dir, ".stem_mode"), "w", encoding="utf-8") as f_sm:
            f_sm.write(inferred_df_mode)
        with open(os.path.join(stem_dir, "_multistem_ingest_manifest.json"), "w", encoding="utf-8") as f_mm:
            import json as _df_json
            _df_json.dump(_compute_multistem_ingest_manifest(raw_stems_dir, bool(fold_keys_and_other_into_guitar)), f_mm, indent=2)
        return

    for fname, arr in decoded.items():
        s = _pad(arr)
        low = fname.lower()
        stem_base_low = os.path.splitext(low)[0].strip()
        if "lead vocal" in low or low.startswith("0 lead vocal") or ("lead" in low and "vocal" in low):
            buckets["lead_vocals"] += s
            has_lead_vox = True
        elif (
            "backing vocal" in low
            or "harmony" in low
            or low.startswith("1 backing vocal")
            or ("backing" in low and "vocal" in low)
        ):
            buckets["backing_vocals"] += s
            has_backing_vox = True
        elif "vocal" in low:
            buckets["vocals"] += s
        elif "drum" in low:
            buckets["drums"] += s
        elif "percussion" in low:
            buckets["percussion"] += s
        elif "bass" in low:
            buckets["bass"] += s
        elif (
            stem_base_low in ("lead_guitar", "guitar_lead")
            or "lead_guitar" in low
            or "lead guitar" in low
            or "lead-guitar" in low
        ):
            buckets["lead_guitar"] += s
            has_lead_gtr = True
        elif (
            stem_base_low in ("rhythm_guitar", "guitar_rhythm")
            or "rhythm_guitar" in low
            or "rhythm guitar" in low
            or "rhythm-guitar" in low
        ):
            buckets["rhythm_guitar"] += s
            has_rhy_gtr = True
        elif "guitar" in low:
            buckets["guitar"] += s
            has_main_gtr = True
        elif "keyboard" in low or "piano" in low or "keys" in low:
            buckets["keyboard"] += s
        elif "synth" in low:
            buckets["synth"] += s
        elif "string" in low:
            buckets["strings"] += s
        elif "brass" in low or "horn" in low:
            buckets["brass"] += s
        elif "woodwind" in low or "flute" in low:
            buckets["woodwinds"] += s
        else:
            buckets["other"] += s

    # If a multistem folder supplies only lead_guitar + rhythm_guitar without a combined guitar stem,
    # synthesize the combined guitar bus cleanly without double-counting when guitar.wav/flac already exists.
    if not has_main_gtr and (has_lead_gtr or has_rhy_gtr):
        buckets["guitar"] = buckets["lead_guitar"] + buckets["rhythm_guitar"]

    # 1. drums.wav: 2 Drums + 0.75 * 6 Percussion
    out_drums = buckets["drums"] + 0.75 * buckets["percussion"]

    # 2. bass.wav: 3 Bass + low-passed (< 180 Hz) Synth+Keyboard in 2-second windows where 3 Bass is silent
    out_bass = buckets["bass"].copy()
    synth_keys_sum = buckets["synth"] + buckets["keyboard"]
    if float(np.max(np.abs(synth_keys_sum))) > 1e-4:
        sos_lp = butter(4, 180.0, btype="lowpass", fs=target_sr, output="sos")
        sk_sub = np.zeros_like(synth_keys_sum)
        for ch_i in range(2):
            sk_sub[:, ch_i] = sosfiltfilt(sos_lp, synth_keys_sum[:, ch_i]).astype(np.float32)
        win_len = 2 * target_sr
        for w0 in range(0, max_frames, win_len):
            w1 = min(max_frames, w0 + win_len)
            b_rms = float(np.sqrt(np.mean(out_bass[w0:w1] ** 2)))
            sk_rms = float(np.sqrt(np.mean(synth_keys_sum[w0:w1] ** 2)))
            if b_rms < 0.002 and sk_rms >= 0.002:
                out_bass[w0:w1] += 1.15 * sk_sub[w0:w1]

    if fold_keys_and_other_into_guitar:
        out_guitar = (
            buckets["guitar"]
            + buckets["keyboard"]
            + buckets["synth"]
            + buckets["strings"]
            + buckets["brass"]
            + buckets["woodwinds"]
            + buckets["other"]
        )
        out_piano = zero_stem.copy()
        out_other = zero_stem.copy()
    else:
        # 3. guitar.wav: 4 Guitar + horn/synth/string lead hooks (0.75x) in 2-second windows where 4 Guitar is quiet (< 35% of p90)
        out_guitar = buckets["guitar"].copy()
        lead_hook_mix = buckets["brass"] + 0.85 * buckets["synth"] + 0.75 * buckets["strings"]
        if float(np.max(np.abs(lead_hook_mix))) > 1e-4:
            win_len = 2 * target_sr
            g_win_rms = np.array(
                [
                    float(np.sqrt(np.mean(out_guitar[w0 : min(max_frames, w0 + win_len)] ** 2)))
                    for w0 in range(0, max_frames, win_len)
                ]
            )
            pos_gw = g_win_rms[g_win_rms > 1e-5]
            p90_guitar = float(np.percentile(pos_gw, 90)) if pos_gw.size > 0 else 0.01
            quiet_gtr_thresh = max(0.002, 0.35 * p90_guitar)

            for idx_w, w0 in enumerate(range(0, max_frames, win_len)):
                w1 = min(max_frames, w0 + win_len)
                g_rms = float(g_win_rms[idx_w])
                lh_rms = float(np.sqrt(np.mean(lead_hook_mix[w0:w1] ** 2)))
                if g_rms < quiet_gtr_thresh and lh_rms >= 0.0015:
                    out_guitar[w0:w1] += 0.75 * lead_hook_mix[w0:w1]

        # 4. piano.wav: 5 Keyboard + 0.85 * 8 Synth
        out_piano = buckets["keyboard"] + 0.85 * buckets["synth"]

        # 6. other.wav: 9 Other + 0.85 * 10 Brass + 0.75 * 7 Strings + 0.85 * 11 Woodwinds + 0.65 * 8 Synth
        out_other = (
            buckets["other"]
            + 0.85 * buckets["brass"]
            + 0.75 * buckets["strings"]
            + 0.85 * buckets["woodwinds"]
            + 0.65 * buckets["synth"]
        )

    # 5. vocals.wav: 0 Lead Vocals + 0.85 * 1 Backing Vocals
    out_vocals = buckets["lead_vocals"] + 0.85 * buckets["backing_vocals"] + buckets["vocals"]

    def _safe_peak(arr: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
        pk = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if pk > ceiling:
            return (arr * (ceiling / pk)).astype(np.float32)
        return arr.astype(np.float32)

    os.makedirs(stem_dir, exist_ok=True)

    # Save isolated lead & backing vocal stems for Stage 5 (PART VOCALS + HARM1/HARM2)
    if has_lead_vox:
        sf.write(
            os.path.join(stem_dir, "vocals_lead.wav"),
            _safe_peak(buckets["lead_vocals"]),
            target_sr,
            subtype="FLOAT",
        )
    if has_backing_vox:
        sf.write(
            os.path.join(stem_dir, "vocals_backing.wav"),
            _safe_peak(buckets["backing_vocals"]),
            target_sr,
            subtype="FLOAT",
        )
    # Save isolated lead & rhythm guitar stems for Stage 3 Lead/Rhythm Split (PART GUITAR + PART RHYTHM)
    if has_lead_gtr:
        sf.write(
            os.path.join(stem_dir, "lead_guitar.wav"),
            _safe_peak(buckets["lead_guitar"]),
            target_sr,
            subtype="PCM_16",
        )
    if has_rhy_gtr:
        sf.write(
            os.path.join(stem_dir, "rhythm_guitar.wav"),
            _safe_peak(buckets["rhythm_guitar"]),
            target_sr,
            subtype="PCM_16",
        )
    elif os.path.isfile(os.path.join(stem_dir, "rhythm_guitar.wav")):
        try:
            os.remove(os.path.join(stem_dir, "rhythm_guitar.wav"))
        except OSError:
            pass
    if not has_lead_gtr and os.path.isfile(os.path.join(stem_dir, "lead_guitar.wav")):
        try:
            os.remove(os.path.join(stem_dir, "lead_guitar.wav"))
        except OSError:
            pass
    for stale_aux_ms in (*_df_aux_roles, "_deformer_smart_guitar"):
        sap = os.path.join(stem_dir, f"{stale_aux_ms}.wav")
        if os.path.isfile(sap):
            try:
                os.remove(sap)
            except OSError:
                pass

    stem_outputs = {
        "drums.wav": _safe_peak(out_drums),
        "bass.wav": _safe_peak(out_bass),
        "guitar.wav": _safe_peak(out_guitar),
        "piano.wav": _safe_peak(out_piano),
        "vocals.wav": _safe_peak(out_vocals),
        "other.wav": _safe_peak(out_other),
    }
    for s_name, s_arr in stem_outputs.items():
        sub_t = "FLOAT" if s_name == "vocals.wav" else "PCM_16"
        sf.write(os.path.join(stem_dir, s_name), s_arr, target_sr, subtype=sub_t)

    inferred_raw_mode = _infer_raw_stems_mode(raw_stems_dir)
    if inferred_raw_mode == "multistem" or not os.path.isfile(mix_wav):
        # Synthesize balanced full mix WAV for full-mix audibility gating and song.ogg packaging
        full_mix = (
            buckets["drums"]
            + 0.75 * buckets["percussion"]
            + buckets["bass"]
            + buckets["guitar"]
            + buckets["keyboard"]
            + buckets["synth"]
            + buckets["lead_vocals"]
            + 0.80 * buckets["backing_vocals"]
            + buckets["vocals"]
            + buckets["other"]
            + buckets["brass"]
            + buckets["strings"]
            + buckets["woodwinds"]
        )
        mix_pk = float(np.max(np.abs(full_mix))) if full_mix.size > 0 else 0.0
        if mix_pk > 1e-6:
            full_mix = (full_mix * (0.92 / mix_pk)).astype(np.float32)
        os.makedirs(os.path.dirname(os.path.abspath(mix_wav)), exist_ok=True)
        sf.write(mix_wav, full_mix, target_sr, subtype="PCM_16")

    # Copy any sidecar .lrc or .txt lyric files from raw_stems_dir into stem_dir for Stage 5
    import shutil
    for f in os.listdir(raw_stems_dir):
        if f.lower().endswith((".lrc", ".txt")):
            src_lyric = os.path.join(raw_stems_dir, f)
            dst_lyric = os.path.join(stem_dir, f)
            if os.path.isfile(src_lyric) and os.path.abspath(src_lyric) != os.path.abspath(dst_lyric):
                shutil.copy2(src_lyric, dst_lyric)

    with open(os.path.join(stem_dir, ".stem_mode"), "w", encoding="utf-8") as f:
        f.write(inferred_raw_mode)
    try:
        import json as _ms_json

        manifest_payload = _compute_multistem_ingest_manifest(
            raw_stems_dir, bool(fold_keys_and_other_into_guitar)
        )
        _atomic_write_text(
            os.path.join(stem_dir, "_multistem_ingest_manifest.json"),
            _ms_json.dumps(manifest_payload, indent=2, sort_keys=True),
        )
    except Exception:
        pass



def fuse_hybrid_demucs_stems(ft_dir: str, s6_dir: str, out_dir: str):
    """
    Fuse `htdemucs_ft` (clean 4-stem drums, bass, vocals, other) with `htdemucs_6s`
    (guitar, piano, other) using soft spectral magnitude ratio masks onto `htdemucs_ft`'s
    `other.wav` stem so guitar + piano + other remain phase-coherent and free of 6-stem bleed.
    """
    import shutil
    import numpy as np
    import librosa
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    for clean_stem in ("drums.wav", "bass.wav", "vocals.wav"):
        src_p = os.path.join(ft_dir, clean_stem)
        dst_p = os.path.join(out_dir, clean_stem)
        if os.path.exists(src_p) and os.path.abspath(src_p) != os.path.abspath(dst_p):
            shutil.copy2(src_p, dst_p)

    ft_other_p = os.path.join(ft_dir, "other.wav")
    s6_guitar_p = os.path.join(s6_dir, "guitar.wav")
    s6_piano_p = os.path.join(s6_dir, "piano.wav")
    s6_other_p = os.path.join(s6_dir, "other.wav")

    if not (os.path.exists(ft_other_p) and os.path.exists(s6_guitar_p) and os.path.exists(s6_piano_p) and os.path.exists(s6_other_p)):
        return

    y_ft_o, sr = sf.read(ft_other_p, always_2d=True, dtype="float32")
    y_6g, _ = sf.read(s6_guitar_p, always_2d=True, dtype="float32")
    y_6p, _ = sf.read(s6_piano_p, always_2d=True, dtype="float32")
    y_6o, _ = sf.read(s6_other_p, always_2d=True, dtype="float32")

    min_len = min(len(y_ft_o), len(y_6g), len(y_6p), len(y_6o))
    n_ch = y_ft_o.shape[1]
    out_g = np.zeros((min_len, n_ch), dtype=np.float32)
    out_p = np.zeros((min_len, n_ch), dtype=np.float32)
    out_o = np.zeros((min_len, n_ch), dtype=np.float32)

    for c in range(n_ch):
        S_ft = librosa.stft(y_ft_o[:min_len, c], n_fft=2048, hop_length=512)
        M_g = np.abs(librosa.stft(y_6g[:min_len, c], n_fft=2048, hop_length=512))
        M_p = np.abs(librosa.stft(y_6p[:min_len, c], n_fft=2048, hop_length=512))
        M_o = np.abs(librosa.stft(y_6o[:min_len, c], n_fft=2048, hop_length=512))
        denom = M_g + M_p + M_o + 1e-8
        out_g[:, c] = librosa.istft((M_g / denom) * S_ft, hop_length=512, length=min_len)
        out_p[:, c] = librosa.istft((M_p / denom) * S_ft, hop_length=512, length=min_len)
        out_o[:, c] = librosa.istft((M_o / denom) * S_ft, hop_length=512, length=min_len)

    sf.write(os.path.join(out_dir, "guitar.wav"), out_g, sr)
    sf.write(os.path.join(out_dir, "piano.wav"), out_p, sr)
    sf.write(os.path.join(out_dir, "other.wav"), out_o, sr)


def _ensure_padded_mix_wav(
    stem_dir: str,
    mix_wav: str,
    pad_sec: float,
    reseparate: bool = False,
    grid_npz: str = "",
) -> tuple[str, bool]:
    """
    Guarantee `<stem_dir>/mix_padded.wav` exists with the exact frame count and sample rate
    of `<stem_dir>/drums.wav` whenever `pad_sec > 0.05`, even when `mix_wav` is an `.mp3`,
    missing, or slightly shorter than the Demucs stems (`len(y_mix) == len(y_stem)`).
    """
    import librosa
    import numpy as np
    import soundfile as sf

    if pad_sec <= 0.05 or not stem_dir or not os.path.isdir(stem_dir):
        return mix_wav, False

    canon_stems = ("drums.wav", "bass.wav", "guitar.wav", "piano.wav", "vocals.wav", "other.wav")
    ref_stem = ""
    for s_name in canon_stems:
        sp = os.path.join(stem_dir, s_name)
        if os.path.isfile(sp):
            ref_stem = sp
            break
    if not ref_stem:
        return mix_wav, False

    try:
        ref_info = sf.info(ref_stem)
        target_frames = int(ref_info.frames)
        sr_target = int(ref_info.samplerate)
        n_ch_target = max(1, min(2, int(ref_info.channels)))
        stem_dur_sec = float(ref_info.duration)
    except Exception:
        return mix_wav, False

    if target_frames <= 0:
        return mix_wav, False

    mix_padded_path = os.path.join(stem_dir, "mix_padded.wav")
    need_write = True
    if not reseparate and os.path.isfile(mix_padded_path):
        try:
            mp_info = sf.info(mix_padded_path)
            if int(mp_info.frames) == target_frames and int(mp_info.samplerate) == sr_target:
                need_write = False
        except Exception:
            need_write = True

    if need_write:
        y_m = None
        if mix_wav and os.path.isfile(mix_wav) and os.path.abspath(mix_wav) != os.path.abspath(mix_padded_path):
            try:
                y_raw, sr_m = sf.read(mix_wav, always_2d=True, dtype="float32")
                if int(sr_m) != sr_target:
                    ch_list = [
                        librosa.resample(y_raw[:, c], orig_sr=int(sr_m), target_sr=sr_target)
                        for c in range(y_raw.shape[1])
                    ]
                    min_c = min(len(ch_a) for ch_a in ch_list)
                    y_m = np.stack([ch_a[:min_c] for ch_a in ch_list], axis=1).astype(np.float32)
                else:
                    y_m = y_raw
            except Exception:
                try:
                    y_lb, _ = librosa.load(mix_wav, sr=sr_target, mono=False)
                    if y_lb.ndim == 1:
                        y_m = y_lb[:, None].astype(np.float32)
                    else:
                        y_m = y_lb.T.astype(np.float32)
                except Exception:
                    y_m = None

        if y_m is not None and len(y_m) > 0:
            if y_m.shape[1] == 1 and n_ch_target == 2:
                y_m = np.repeat(y_m, 2, axis=1)
            elif y_m.shape[1] > n_ch_target:
                y_m = y_m[:, :n_ch_target]

            pad_samples = int(round(pad_sec * sr_target))
            tol_samples = int(round(0.25 * sr_target))
            err_already_padded = abs(len(y_m) - target_frames)
            err_needs_prepend = abs((target_frames - len(y_m)) - pad_samples)
            # Disambiguate short lead-in pads (`0.05 < pad_sec <= 0.25s`): if `y_m` matches
            # `target_frames - pad_samples` more closely than `target_frames`, prepend silence instead
            # of appending to the tail.
            if pad_samples > 0 and err_needs_prepend <= tol_samples and err_needs_prepend < err_already_padded:
                lead_zeros = np.zeros((pad_samples, y_m.shape[1]), dtype=np.float32)
                y_m = np.concatenate([lead_zeros, y_m], axis=0)
                if len(y_m) < target_frames:
                    tail_zeros = np.zeros((target_frames - len(y_m), y_m.shape[1]), dtype=np.float32)
                    y_m = np.concatenate([y_m, tail_zeros], axis=0)
                elif len(y_m) > target_frames:
                    y_m = y_m[:target_frames]
            elif err_already_padded <= tol_samples:
                if len(y_m) < target_frames:
                    tail_zeros = np.zeros((target_frames - len(y_m), y_m.shape[1]), dtype=np.float32)
                    y_m = np.concatenate([y_m, tail_zeros], axis=0)
                elif len(y_m) > target_frames:
                    y_m = y_m[:target_frames]
            else:
                y_m = None

        if y_m is None or len(y_m) == 0:
            # Synthesize exact-length padded mix directly from the padded stems in `stem_dir`
            y_m = np.zeros((target_frames, n_ch_target), dtype=np.float32)
            for s_name in canon_stems:
                sp = os.path.join(stem_dir, s_name)
                if os.path.isfile(sp):
                    try:
                        y_s, sr_s = sf.read(sp, always_2d=True, dtype="float32")
                        if int(sr_s) != sr_target:
                            continue
                        if y_s.shape[1] == 1 and n_ch_target == 2:
                            y_s = np.repeat(y_s, 2, axis=1)
                        elif y_s.shape[1] > n_ch_target:
                            y_s = y_s[:, :n_ch_target]
                        n_copy = min(target_frames, len(y_s))
                        y_m[:n_copy] += y_s[:n_copy]
                    except Exception:
                        continue
            pk = float(np.max(np.abs(y_m))) if len(y_m) > 0 else 0.0
            if pk > 0.98:
                y_m *= float(0.95 / pk)

        out_arr = y_m[:, 0] if n_ch_target == 1 else y_m
        tmp_mix_p = f"{mix_padded_path}.{os.getpid()}.tmp.wav"
        sf.write(tmp_mix_p, out_arr, sr_target, subtype="PCM_16")
        os.replace(tmp_mix_p, mix_padded_path)

    # Invalidate any cached beat grid whose last beat fails to cover `stem_dur_sec + 1.0s`
    base_id = os.path.basename(os.path.normpath(stem_dir))
    cand_grids = [
        grid_npz,
        KNOWN_METADATA.get(base_id, {}).get("grid_npz", ""),
        os.path.join(GRID_CACHE_DIR, f"{base_id}_beat_grid.npz"),
        os.path.join(ROOT_DIR, f"{base_id}_beat_grid.npz"),
    ]
    for gp in cand_grids:
        if gp and os.path.isfile(gp):
            try:
                with np.load(gp) as _gd:
                    bt_arr = _gd["beat_times"]
                if len(bt_arr) == 0 or float(bt_arr[-1]) < stem_dur_sec + 0.95:
                    os.remove(gp)
            except Exception:
                pass

    return mix_padded_path, need_write


def ensure_universal_lead_in_pad(
    stem_dir: str,
    mix_wav: str,
    target_start_sec: float = 3.65,
    reseparate: bool = False,
    grid_npz: str = "",
) -> float:
    """
    Universal Multiplatform Lead-In Normalizer (RB3 Xbox 360 / Magma / YARG / Clone Hero):
    Ensures the audio in `stem_dir` (and `<stem_dir>/mix_padded.wav`) has at least `target_start_sec`
    (default `3.65s`, clearing both the `2.50s` Magma hard floor and `3.50s` RB3 Audition Mode buffer)
    of leading silence before the first audible transient without ever mutating external source WAVs in place.
    """
    import numpy as np
    import soundfile as sf

    if not stem_dir or not os.path.isdir(stem_dir):
        return 0.0

    pad_marker = os.path.join(stem_dir, ".lead_in_pad_sec")
    target_marker = os.path.join(stem_dir, ".lead_in_target_sec")
    pad_existing = 0.0
    if os.path.isfile(pad_marker) and not reseparate:
        try:
            with open(pad_marker, "r", encoding="utf-8") as f:
                pad_existing = float(f.read().strip())
            prev_target = 0.0
            if os.path.isfile(target_marker):
                with open(target_marker, "r", encoding="utf-8") as tf:
                    prev_target = float(tf.read().strip())
            if prev_target >= float(target_start_sec) - 0.05:
                if pad_existing > 0.05:
                    _ensure_padded_mix_wav(
                        stem_dir, mix_wav, pad_existing, reseparate=False, grid_npz=grid_npz
                    )
                return pad_existing
        except Exception:
            pad_existing = 0.0

    y_ref = None
    sr_ref = 44100
    ref_unpadded_frames = 0
    canon_stems = ("drums.wav", "bass.wav", "guitar.wav", "piano.wav", "vocals.wav", "other.wav")
    for s_name in canon_stems:
        sp = os.path.join(stem_dir, s_name)
        if os.path.isfile(sp):
            try:
                info_s = sf.info(sp)
                sr_s = int(info_s.samplerate)
                sr_ref = sr_s
                if ref_unpadded_frames <= 0:
                    ref_unpadded_frames = int(info_s.frames)
                scan_frames = min(int(info_s.frames), int(round(max(30.0, target_start_sec * 6.0) * sr_s)))
                y_s, _ = sf.read(sp, frames=scan_frames, always_2d=True, dtype="float32")
                mono_s = np.mean(y_s, axis=1)
                if y_ref is None:
                    y_ref = mono_s.copy()
                else:
                    n_min = min(len(y_ref), len(mono_s))
                    y_ref = y_ref[:n_min] + mono_s[:n_min]
            except Exception:
                continue

    if y_ref is None and mix_wav and os.path.isfile(mix_wav):
        try:
            info_m = sf.info(mix_wav)
            sr_ref = int(info_m.samplerate)
            ref_unpadded_frames = int(info_m.frames)
            scan_frames = min(int(info_m.frames), int(round(max(30.0, target_start_sec * 6.0) * sr_ref)))
            y_m, _ = sf.read(mix_wav, frames=scan_frames, always_2d=True, dtype="float32")
            y_ref = np.mean(y_m, axis=1)
        except Exception:
            y_ref = None

    if y_ref is None or len(y_ref) == 0:
        return 0.0

    if ref_unpadded_frames <= 0:
        ref_unpadded_frames = len(y_ref)

    win_len = max(1, int(round(0.025 * sr_ref)))
    n_wins = len(y_ref) // win_len
    if n_wins <= 0:
        return 0.0

    frames = y_ref[: n_wins * win_len].reshape((n_wins, win_len))
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    pos_rms = frame_rms[frame_rms > 1e-5]
    p95_rms = float(np.percentile(pos_rms, 95)) if pos_rms.size > 0 else 0.0
    thresh = max(0.003, 0.04 * p95_rms)
    active_idx = np.where(frame_rms > thresh)[0]
    if active_idx.size > 0:
        first_audio_sec = float(active_idx[0] * win_len) / float(sr_ref)
    else:
        first_audio_sec = float(target_start_sec)

    if first_audio_sec < target_start_sec - 0.05:
        delta_pad_sec = round(float(target_start_sec - first_audio_sec), 3)
    else:
        delta_pad_sec = 0.0
    total_pad_sec = round(float((0.0 if reseparate else pad_existing) + delta_pad_sec), 3)

    stem_write_ok = True
    if delta_pad_sec > 0.05:
        stem_wavs = (
            "drums.wav",
            "bass.wav",
            "guitar.wav",
            "piano.wav",
            "vocals.wav",
            "other.wav",
            "vocals_lead.wav",
            "vocals_backing.wav",
            "lead_guitar.wav",
            "rhythm_guitar.wav",
            "e_guitar.wav",
            "ac_guitar.wav",
            "piano_acoustic.wav",
            "keys_synth.wav",
            "wind.wav",
            "strings.wav",
            "pitched_perc.wav",
            "sitar.wav",
            "sfx.wav",
        )
        stem_targets = [
            os.path.join(stem_dir, w_name)
            for w_name in stem_wavs
            if os.path.isfile(os.path.join(stem_dir, w_name))
        ]
        # Never mutate external source WAVs (e.g. Test Songs/*_fixed.wav); stage all padded stem WAVs first
        # so any write failure aborts cleanly without leaving half-padded stems (preventing desync/double-pad).
        staged_writes: list[tuple[str, str]] = []
        for wav_p in stem_targets:
            tmp_w = f"{wav_p}.{os.getpid()}.tmp.wav"
            try:
                info = sf.info(wav_p)
                data, sr_w = sf.read(wav_p, always_2d=True, dtype="float32")
                pad_samples = int(round(delta_pad_sec * sr_w))
                if pad_samples > 0:
                    zeros = np.zeros((pad_samples, data.shape[1]), dtype=np.float32)
                    padded = np.concatenate([zeros, data], axis=0)
                    out_arr = padded[:, 0] if info.channels == 1 else padded
                    sf.write(tmp_w, out_arr, sr_w, subtype=info.subtype)
                    staged_writes.append((tmp_w, wav_p))
            except Exception as exc:
                stem_write_ok = False
                print(
                    f"  [LeadInPad] Warning: failed staging padded stem '{os.path.basename(wav_p)}' ({exc}); aborting pad to keep stems aligned.",
                    flush=True,
                )
                if os.path.exists(tmp_w):
                    try:
                        os.remove(tmp_w)
                    except Exception:
                        pass
                break

        if stem_write_ok:
            for tmp_w, wav_p in staged_writes:
                try:
                    os.replace(tmp_w, wav_p)
                except Exception as exc:
                    stem_write_ok = False
                    print(
                        f"  [LeadInPad] Warning: failed replacing stem '{os.path.basename(wav_p)}' ({exc}).",
                        flush=True,
                    )
                    if os.path.exists(tmp_w):
                        try:
                            os.remove(tmp_w)
                        except Exception:
                            pass
        else:
            for tmp_w, _ in staged_writes:
                if os.path.exists(tmp_w):
                    try:
                        os.remove(tmp_w)
                    except Exception:
                        pass

        if stem_write_ok:
            base_id = os.path.basename(os.path.normpath(stem_dir))
            stale_paths = [
                os.path.join(stem_dir, ".stem_analysis_cache.json"),
                os.path.join(stem_dir, "_mms_fa_emissions.npy"),
                os.path.join(stem_dir, "_adtof_drums.mid"),
                os.path.join(stem_dir, "_drumscript_drums.mid"),
                os.path.join(stem_dir, "drums.mid"),
                os.path.join(stem_dir, "_transkun_piano.mid"),
                os.path.join(stem_dir, "piano.mid"),
                grid_npz,
                KNOWN_METADATA.get(base_id, {}).get("grid_npz", ""),
                os.path.join(GRID_CACHE_DIR, f"{base_id}_beat_grid.npz"),
                os.path.join(ROOT_DIR, f"{base_id}_beat_grid.npz"),
            ]
            for f_name in os.listdir(stem_dir):
                if f_name.lower().endswith(".ogg"):
                    stale_paths.append(os.path.join(stem_dir, f_name))
            for sp in stale_paths:
                if sp and os.path.isfile(sp):
                    try:
                        os.remove(sp)
                    except Exception:
                        pass

            _ensure_padded_mix_wav(
                stem_dir, mix_wav, total_pad_sec, reseparate=True, grid_npz=grid_npz
            )

            print(
                f"  [LeadInPad] Prepended +{delta_pad_sec:.2f}s (total {total_pad_sec:.2f}s) of leading silence so audio starts at {target_start_sec:.2f}s (>= 3.50s RB3 Audition / YARG / CH rule)",
                flush=True,
            )
        else:
            total_pad_sec = round(float(0.0 if reseparate else pad_existing), 3)
    else:
        if total_pad_sec > 0.05:
            _ensure_padded_mix_wav(
                stem_dir, mix_wav, total_pad_sec, reseparate=False, grid_npz=grid_npz
            )

    if stem_write_ok:
        try:
            with open(pad_marker, "w", encoding="utf-8") as f:
                f.write(f"{total_pad_sec:.4f}\n")
            with open(target_marker, "w", encoding="utf-8") as tf:
                tf.write(f"{float(target_start_sec):.4f}\n")
        except Exception:
            pass

    return total_pad_sec


def precondition_audio_to_mix_wav(
    src_audio: str,
    mix_wav: str,
    ffmpeg_exe: str | None = None,
) -> bool:
    """
    Decode `src_audio` into 44.1 kHz 16-bit stereo PCM `mix_wav` with bitrate-adaptive
    lossy pre-conditioning (`-0.5 dB` inter-sample peak headroom + lowpass anti-ringing
    at 15.5 kHz for <= 140 kbps MP3/AAC or 18.5 kHz for <= 256 kbps).
    """
    import json

    if not src_audio or not os.path.isfile(src_audio):
        return False
    ffmpeg_bin = ffmpeg_exe or find_ffmpeg_executable()
    if not ffmpeg_bin:
        return False

    ext_low = os.path.splitext(src_audio)[1].lower()
    is_lossy = ext_low in (".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma")
    af_filter = ""
    kbps = 0
    if is_lossy:
        pr_info = probe_audio_ffprobe(src_audio, timeout=15.0)
        kbps = int(pr_info.get("bit_rate_kbps") or 0)
        if 0 < kbps <= 140:
            af_filter = "volume=-0.5dB,lowpass=f=15500"
        elif 140 < kbps <= 256:
            af_filter = "volume=-0.5dB,lowpass=f=18500"
        else:
            af_filter = "volume=-0.5dB"

    os.makedirs(os.path.dirname(os.path.abspath(mix_wav)), exist_ok=True)
    label_str = f" [lossy {kbps}kbps -> {af_filter}]" if af_filter else ""
    print(f"Converting '{src_audio}' -> '{mix_wav}' (44.1kHz 16-bit WAV){label_str}...", flush=True)
    cmd = [ffmpeg_bin, "-y", "-nostdin", "-loglevel", "error", "-i", src_audio]
    if af_filter:
        cmd.extend(["-af", af_filter])
    cmd.extend(["-ar", "44100", "-ac", "2", "-sample_fmt", "s16", mix_wav])
    subprocess.run(cmd, stdin=subprocess.DEVNULL, check=True, timeout=300, **hidden_subprocess_kwargs())
    return os.path.isfile(mix_wav)


def separate_split_stereo_stems(
    src_wav: str,
    stem_dir: str,
    demucs_exe: str = DEMUCS_EXE,
    threads: int = 4,
) -> bool:
    """
    Split a stereo audio file into independent Left and Right dual-mono WAVs, run
    `demucs -n htdemucs_ft` on each side separately, and recombine L/R stems into
    `stem_dir` (`drums.wav`, `bass.wav`, `guitar.wav` from `other`, `vocals.wav`,
    and silent `piano.wav` / `other.wav`). Returns `False` if the source is mono.
    """
    import shutil
    import tempfile
    import numpy as np

    if not src_wav or not os.path.isfile(src_wav):
        return False
    data, sr = _sf.read(src_wav, dtype="float32", always_2d=True)
    if data.ndim != 2 or data.shape[1] < 2:
        return False

    os.makedirs(stem_dir, exist_ok=True)
    os.makedirs(DEMUCS_OUT_ROOT, exist_ok=True)
    base_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.splitext(os.path.basename(src_wav))[0]).strip("_") or "track"
    left_stereo = np.column_stack([data[:, 0], data[:, 0]])
    right_stereo = np.column_stack([data[:, 1], data[:, 1]])
    n_jobs = max(1, min(8, int(threads)))

    print(
        f"Running Split-Stereo Dual-Mono Demucs separation (-n htdemucs_ft -j {n_jobs}) on '{src_wav}'...",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix=".split_stereo_ft_", dir=DEMUCS_OUT_ROOT) as tmp_root:
        in_dir = os.path.join(tmp_root, "in")
        out_dir = os.path.join(tmp_root, "out")
        os.makedirs(in_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        wav_l = os.path.join(in_dir, f"{base_name}_splitL.wav")
        wav_r = os.path.join(in_dir, f"{base_name}_splitR.wav")
        _sf.write(wav_l, left_stereo, int(sr), subtype="PCM_16")
        _sf.write(wav_r, right_stereo, int(sr), subtype="PCM_16")

        dm_dev_flags = _demucs_device_args()
        subprocess.run(
            [*get_demucs_cmd_prefix(demucs_exe), "-n", "htdemucs_ft", *dm_dev_flags, "-j", str(n_jobs), "-o", out_dir, wav_l, wav_r],
            check=True,
            timeout=1800,
        )

        dir_l = os.path.join(out_dir, "htdemucs_ft", f"{base_name}_splitL")
        dir_r = os.path.join(out_dir, "htdemucs_ft", f"{base_name}_splitR")
        stem_map = (
            ("drums.wav", "drums.wav"),
            ("bass.wav", "bass.wav"),
            ("other.wav", "guitar.wav"),
            ("vocals.wav", "vocals.wav"),
        )
        n_frames_ref = int(data.shape[0])
        sr_out = int(sr)
        for src_fn, dst_fn in stem_map:
            p_l = os.path.join(dir_l, src_fn)
            p_r = os.path.join(dir_r, src_fn)
            if not (os.path.isfile(p_l) and os.path.isfile(p_r)):
                raise RuntimeError(f"Missing split-stereo htdemucs_ft stem '{src_fn}' in '{dir_l}' / '{dir_r}'")
            yl, srl = _sf.read(p_l, dtype="float32", always_2d=True)
            yr, _ = _sf.read(p_r, dtype="float32", always_2d=True)
            n_min = min(int(yl.shape[0]), int(yr.shape[0]))
            n_frames_ref = n_min
            sr_out = int(srl)
            stereo_comb = np.column_stack([yl[:n_min, 0], yr[:n_min, 0]])
            dst_p = os.path.join(stem_dir, dst_fn)
            tmp_dst = f"{dst_p}.{os.getpid()}.tmp.wav"
            _sf.write(tmp_dst, stereo_comb, sr_out, subtype="PCM_16")
            os.replace(tmp_dst, dst_p)

        silence = np.zeros((n_frames_ref, 2), dtype=np.float32)
        for silent_fn in ("piano.wav", "other.wav"):
            dst_s = os.path.join(stem_dir, silent_fn)
            tmp_s = f"{dst_s}.{os.getpid()}.tmp.wav"
            _sf.write(tmp_s, silence, sr_out, subtype="PCM_16")
            os.replace(tmp_s, dst_s)

    return True


def resolve_configured_remote_gpu_stemmer(
    settings_path: str = "",
    override_model: str = "",
) -> dict[str, str] | None:
    """
    Resolve an opt-in BYO Remote / Modal GPU stemmer endpoint configured either via environment
    variables (`AUTOCHARTER_REMOTE_STEM_URL` + `AUTOCHARTER_REMOTE_STEM_TOKEN`) or via the user's
    local 7-Bit Rocker `settings.json` (`use_cloud_stem_endpoint=True`).
    Disabled automatically during `pytest` runs unless `settings_path` or `AUTOCHARTER_REMOTE_STEM_URL` is explicit.
    """
    import json as _rm_json

    if os.environ.get("AUTOCHARTER_DISABLE_REMOTE_GPU", "").strip().lower() in ("1", "true", "yes"):
        return None

    _valid_rem_models = ("bs_roformer_sw", "htdemucs_6s", "deformer_m", "deformer_paper_adv", "deformer_s")
    req_mdl = str(override_model or os.environ.get("AUTOCHARTER_REMOTE_STEM_MODEL", "")).strip().lower()
    if req_mdl not in _valid_rem_models:
        req_mdl = ""

    env_url = os.environ.get("AUTOCHARTER_REMOTE_STEM_URL", "").strip()
    if env_url:
        mdl = req_mdl or "bs_roformer_sw"
        return {
            "url": env_url,
            "token": os.environ.get("AUTOCHARTER_REMOTE_STEM_TOKEN", "").strip(),
            "model": mdl,
        }

    if os.environ.get("PYTEST_CURRENT_TEST") and not settings_path:
        return None

    cand_path = settings_path.strip()
    if not cand_path:
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            cand_path = os.path.join(appdata, "7-Bit Rocker", "settings.json")
        else:
            cand_path = os.path.join(os.path.expanduser("~"), ".config", "7-Bit Rocker", "settings.json")

    if not cand_path or not os.path.isfile(cand_path):
        return None
    try:
        with open(cand_path, "r", encoding="utf-8") as fh:
            raw = _rm_json.load(fh)
        if not isinstance(raw, dict) or not bool(raw.get("use_cloud_stem_endpoint", False)):
            return None
        url = str(raw.get("cloud_stem_endpoint_url") or "").strip()
        if not url:
            return None
        saved_mdl = str(raw.get("cloud_stem_model") or "bs_roformer_sw").strip().lower()
        if saved_mdl not in _valid_rem_models:
            saved_mdl = "bs_roformer_sw"
        mdl = req_mdl or saved_mdl
        return {
            "url": url,
            "token": str(raw.get("cloud_stem_auth_token") or "").strip(),
            "model": mdl,
        }
    except Exception:
        return None


def _build_remote_gpu_auth_headers(auth_token: str) -> dict[str, str]:
    tok = (auth_token or "").strip()
    if not tok:
        return {}
    if tok.lower().startswith("bearer "):
        tok = tok[7:].strip()
    for sep in (":", "."):
        if sep in tok:
            left, right = tok.split(sep, 1)
            ls, rs = left.strip(), right.strip()
            if ls.startswith("wk-") and rs.startswith("ws-"):
                return {"Modal-Key": ls, "Modal-Secret": rs}
    return {"Authorization": f"Bearer {tok}"} if tok else {}


class _RemoteMultipartUpload:
    """Streaming RFC 7578 multipart body for `autocharter.py` remote GPU separation."""

    def __init__(self, file_path: str, fields: dict[str, str], field_name: str = "file") -> None:
        self.file_path = str(file_path)
        self.boundary = f"----7BRBoundary{uuid.uuid4().hex}"
        safe_name = re.sub(r'[\\"\r\n]+', "_", os.path.basename(self.file_path)) or "track.mp3"

        pre_parts: list[bytes] = []
        for k, v in fields.items():
            safe_k = re.sub(r'[\\"\r\n]+', "_", str(k))
            pre_parts.append(
                f'--{self.boundary}\r\nContent-Disposition: form-data; name="{safe_k}"\r\n\r\n{v}\r\n'.encode(
                    "utf-8"
                )
            )
        safe_field = re.sub(r'[\\"\r\n]+', "_", str(field_name)) or "file"
        pre_parts.append(
            (
                f'--{self.boundary}\r\nContent-Disposition: form-data; name="{safe_field}"; '
                f'filename="{safe_name}"\r\nContent-Type: application/octet-stream\r\n\r\n'
            ).encode("utf-8")
        )
        self._preamble = b"".join(pre_parts)
        self._epilogue = f"\r\n--{self.boundary}--\r\n".encode("utf-8")
        self._file_size = int(os.path.getsize(self.file_path))
        self._fh = open(self.file_path, "rb")
        self._pre_pos = 0
        self._epi_pos = 0

    @property
    def content_type(self) -> str:
        return f"multipart/form-data; boundary={self.boundary}"

    def __len__(self) -> int:
        return len(self._preamble) + self._file_size + len(self._epilogue)

    def reset(self) -> None:
        self._pre_pos = 0
        self._epi_pos = 0
        self._fh.seek(0)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks = []
            if self._pre_pos < len(self._preamble):
                chunks.append(self._preamble[self._pre_pos :])
                self._pre_pos = len(self._preamble)
            chunks.append(self._fh.read())
            if self._epi_pos < len(self._epilogue):
                chunks.append(self._epilogue[self._epi_pos :])
                self._epi_pos = len(self._epilogue)
            return b"".join(chunks)
        if size == 0:
            return b""
        remaining = int(size)
        out = bytearray()
        if self._pre_pos < len(self._preamble) and remaining > 0:
            take = min(remaining, len(self._preamble) - self._pre_pos)
            out.extend(self._preamble[self._pre_pos : self._pre_pos + take])
            self._pre_pos += take
            remaining -= take
        if self._pre_pos >= len(self._preamble) and remaining > 0:
            file_chunk = self._fh.read(remaining)
            if file_chunk:
                out.extend(file_chunk)
                remaining -= len(file_chunk)
        if remaining > 0 and self._epi_pos < len(self._epilogue):
            take = min(remaining, len(self._epilogue) - self._epi_pos)
            out.extend(self._epilogue[self._epi_pos : self._epi_pos + take])
            self._epi_pos += take
        return bytes(out)

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self) -> "_RemoteMultipartUpload":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def separate_remote_gpu_stems(
    src_audio: str,
    stem_dir: str,
    endpoint_url: str,
    auth_token: str = "",
    model_key: str = "bs_roformer_sw",
    timeout_seconds: float = 840.0,
    hybrid_bass_rescue: bool = True,
) -> str:
    """
    Separate `src_audio` on the user's opt-in BYO Modal / LAN GPU stemmer endpoint, unpack
    the returned lossless FLAC/WAV stem archive into canonical `44100 Hz` `PCM_16` WAVs inside
    `stem_dir`, and return the canonical `.stem_mode` tag (`'bs_roformer_sw'` or `'6s'`).
    """
    import librosa
    import numpy as np
    import requests
    import zipfile
    from urllib.parse import urlparse

    if not src_audio or not os.path.isfile(src_audio):
        raise FileNotFoundError(f"Audio source not found for Remote GPU separation: '{src_audio}'")

    raw_model = str(model_key or "bs_roformer_sw").strip().lower()
    allowed_remote_models = ("bs_roformer_sw", "htdemucs_6s", "deformer_m", "deformer_paper_adv", "deformer_s")
    eff_model = raw_model if raw_model in allowed_remote_models else "bs_roformer_sw"
    headers = _build_remote_gpu_auth_headers(auth_token)
    from ensemble_routing.stem_router import resolve_remote_endpoint_for_model

    clean_url = resolve_remote_endpoint_for_model(endpoint_url.strip(), eff_model)
    opt_tags: list[str] = []
    if eff_model == "bs_roformer_sw" and hybrid_bass_rescue:
        opt_tags.append("hybrid_bass_rescue=on")
    opt_str = f", {', '.join(opt_tags)}" if opt_tags else ""
    print(
        f"Running Remote GPU 6-stem separation (model='{eff_model}'{opt_str}, endpoint='{clean_url}') on '{src_audio}'...",
        flush=True,
    )
    # Pre-warm cold `.modal.run` containers before streaming the audio payload.
    parsed_url = urlparse(clean_url)
    if parsed_url.netloc.lower().endswith(".modal.run") and "-separate." in parsed_url.netloc.lower():
        health_netloc = re.sub(
            r"-separate(?=(?:\.[a-z0-9-]+)*\.modal\.run$)",
            "-health",
            parsed_url.netloc,
            flags=re.IGNORECASE,
        )
        health_url = parsed_url._replace(netloc=health_netloc, path=parsed_url.path or "/").geturl()
        try:
            h_resp = requests.get(health_url, headers=headers, timeout=(15.0, 90.0))
            if h_resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Remote GPU stem endpoint rejected authentication (HTTP {h_resp.status_code}). "
                    "Check your Modal Proxy Auth token (wk-...:ws-...) in 7-Bit Rocker Settings."
                )
        except RuntimeError:
            raise
        except Exception:
            pass

    retry_delays = (2.0, 4.0)
    max_attempts = 1 + len(retry_delays)
    resp = None
    form_fields = {
        "model": eff_model,
        "stem_format": "flac",
        "hybrid_bass_rescue": "1" if hybrid_bass_rescue else "0",
    }
    with _RemoteMultipartUpload(src_audio, form_fields) as upload_body:
        post_headers = {
            **headers,
            "Content-Type": upload_body.content_type,
            "Content-Length": str(len(upload_body)),
        }
        for attempt in range(max_attempts):
            upload_body.reset()
            try:
                resp = requests.post(
                    clean_url,
                    headers=post_headers,
                    data=upload_body,
                    timeout=(120.0, float(timeout_seconds)),
                )
            except (
                requests.exceptions.SSLError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ):
                if attempt + 1 >= max_attempts:
                    raise
                time.sleep(retry_delays[attempt])
                continue
            if resp.status_code in (502, 503, 504) and attempt + 1 < max_attempts:
                time.sleep(retry_delays[attempt])
                continue
            break
    assert resp is not None
    if resp.status_code in (401, 403):
        raise RuntimeError(
            f"Remote GPU stem endpoint rejected authentication (HTTP {resp.status_code}). "
            "Check your Modal Proxy Auth token (wk-...:ws-...) in 7-Bit Rocker Settings."
        )
    if resp.status_code >= 400:
        detail = resp.text[:240].strip() if resp.text else f"HTTP {resp.status_code}"
        raise RuntimeError(f"Remote GPU stem endpoint error ({resp.status_code}): {detail}")

    if not zipfile.is_zipfile(io.BytesIO(resp.content)):
        preview = resp.text[:200].strip() if getattr(resp, "text", "") else f"{len(resp.content)} bytes"
        raise RuntimeError(f"Remote GPU stem endpoint returned a non-ZIP payload: {preview}")

    os.makedirs(stem_dir, exist_ok=True)
    canon_roles = ("vocals", "drums", "bass", "guitar", "piano", "other")
    aux_roles = (
        "e_guitar",
        "ac_guitar",
        "piano_acoustic",
        "keys_synth",
        "wind",
        "strings",
        "pitched_perc",
        "sitar",
        "sfx",
    )
    all_allowed_roles = canon_roles + aux_roles
    saved_roles: set[str] = set()
    saved_aux: set[str] = set()
    ref_frames = 0

    with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
        for zi in zf.infolist():
            if zi.is_dir():
                continue
            leaf = os.path.basename(zi.filename.replace("\\", "/"))
            stem_base, stem_ext = os.path.splitext(leaf)
            role_low = stem_base.strip().lower()
            if role_low not in all_allowed_roles or stem_ext.lower() not in (".flac", ".wav", ".ogg"):
                continue
            raw_bytes = zf.read(zi)
            data, sr_in = _sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
            if int(sr_in) != 44100:
                chs = [
                    librosa.resample(data[:, c], orig_sr=int(sr_in), target_sr=44100)
                    for c in range(data.shape[1])
                ]
                n_min = min(len(c_arr) for c_arr in chs)
                data = np.column_stack([c_arr[:n_min] for c_arr in chs]).astype(np.float32)
            if data.shape[1] == 1:
                data = np.column_stack([data[:, 0], data[:, 0]])
            elif data.shape[1] > 2:
                data = data[:, :2]
            pk_d = float(np.max(np.abs(data))) if data.size > 0 else 0.0
            if pk_d > 0.985:
                data = (data * (0.985 / pk_d)).astype(np.float32)
            if role_low in canon_roles:
                ref_frames = max(ref_frames, int(data.shape[0]))
            dst_wav = os.path.join(stem_dir, f"{role_low}.wav")
            tmp_wav = f"{dst_wav}.{os.getpid()}.tmp.wav"
            _sf.write(tmp_wav, data, 44100, subtype=("FLOAT" if role_low == "vocals" else "PCM_16"))
            os.replace(tmp_wav, dst_wav)
            if role_low in canon_roles:
                saved_roles.add(role_low)
            else:
                saved_aux.add(role_low)

    # Purge any stale DeFormer auxiliary or split guitar WAVs not returned in this separation run
    for stale_role in (*aux_roles, "lead_guitar", "rhythm_guitar", "_deformer_smart_guitar"):
        if stale_role not in saved_aux:
            stale_p = os.path.join(stem_dir, f"{stale_role}.wav")
            if os.path.isfile(stale_p):
                try:
                    os.remove(stale_p)
                except OSError:
                    pass

    if len(saved_roles) < 4 or "drums" not in saved_roles:
        raise RuntimeError(
            f"Remote GPU stem endpoint returned incomplete stems: {sorted(saved_roles)}"
        )
    if ref_frames > 0 and len(saved_roles) < 6:
        silence = np.zeros((ref_frames, 2), dtype=np.float32)
        for role in canon_roles:
            if role not in saved_roles:
                dst_s = os.path.join(stem_dir, f"{role}.wav")
                tmp_s = f"{dst_s}.{os.getpid()}.tmp.wav"
                _sf.write(tmp_s, silence, 44100, subtype="PCM_16")
                os.replace(tmp_s, dst_s)

    dev_hdr = resp.headers.get("X-7BR-Device", "Remote GPU")
    el_hdr = resp.headers.get("X-7BR-Elapsed", "?")
    hb_hdr = resp.headers.get("X-7BR-Hybrid-Bass-Sec", "0.0")
    extra_notes: list[str] = []
    try:
        if float(hb_hdr) >= 3.0:
            extra_notes.append(f"hybrid_bass_rescue=+{float(hb_hdr):.1f}s")
    except Exception:
        pass
    if saved_aux:
        extra_notes.append(f"+{', '.join(sorted(saved_aux))}")
    extra_sfx = f" [{', '.join(extra_notes)}]" if extra_notes else ""
    print(
        f"  [RemoteGPU] Imported {len(saved_roles)}/6 lossless stems{extra_sfx} from {dev_hdr} ({el_hdr}s GPU) -> '{stem_dir}'",
        flush=True,
    )
    if eff_model == "htdemucs_6s":
        return "6s"
    return eff_model


def separate_bs_roformer_sw_stems(
    src_audio: str,
    stem_dir: str,
) -> bool:
    """
    Separate `src_audio` into 6 canonical WAV stems (`vocals.wav`, `drums.wav`, `bass.wav`,
    `guitar.wav`, `piano.wav`, `other.wav`) in `stem_dir` using `audio-separator` with
    `BS-Roformer-SW.ckpt`. Honors `AUTOCHARTER_DEVICE`.
    """
    import shutil
    import tempfile
    import numpy as np

    if not src_audio or not os.path.isfile(src_audio):
        raise FileNotFoundError(f"Audio source not found for BS-Roformer-SW separation: '{src_audio}'")

    from audio_separator.separator import Separator

    dev_key, dev_label = detect_local_torch_accelerator()
    is_cuda = dev_key == "cuda"
    model_dir = resolve_uvr_model_cache_dir()
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(stem_dir, exist_ok=True)
    os.makedirs(DEMUCS_OUT_ROOT, exist_ok=True)

    print(
        f"Running BS-Roformer-SW 6-stem separation ({dev_label}, model_dir='{model_dir}') on '{src_audio}'...",
        flush=True,
    )
    stem_tag_map = {
        "_(vocals)_": "vocals.wav",
        "_(drums)_": "drums.wav",
        "_(bass)_": "bass.wav",
        "_(guitar)_": "guitar.wav",
        "_(piano)_": "piano.wav",
        "_(other)_": "other.wav",
    }
    with tempfile.TemporaryDirectory(prefix=".bs_roformer_sw_", dir=DEMUCS_OUT_ROOT) as tmp_out:
        sep = Separator(
            model_file_dir=model_dir,
            output_dir=tmp_out,
            output_format="WAV",
            sample_rate=44100,
            use_soundfile=True,
            use_autocast=is_cuda,
            mdxc_params={
                "segment_size": 256,
                "override_model_segment_size": False,
                "batch_size": 4 if is_cuda else 1,
                "overlap": 2,
            },
        )
        sep.load_model(model_filename="BS-Roformer-SW.ckpt")
        out_files = sep.separate(src_audio)

        saved_roles: set[str] = set()
        ref_frames = 0
        ref_sr = 44100
        for out_p in out_files:
            abs_p = out_p if os.path.isabs(out_p) else os.path.join(tmp_out, os.path.basename(out_p))
            bn_low = os.path.basename(abs_p).lower()
            dst_fn = next((role_fn for tag, role_fn in stem_tag_map.items() if tag in bn_low), None)
            if dst_fn and os.path.isfile(abs_p):
                if ref_frames <= 0:
                    try:
                        inf = _sf.info(abs_p)
                        ref_frames = int(inf.frames)
                        ref_sr = int(inf.samplerate)
                    except Exception:
                        pass
                dst_path = os.path.join(stem_dir, dst_fn)
                tmp_dst = f"{dst_path}.{os.getpid()}.tmp.wav"
                shutil.move(abs_p, tmp_dst)
                os.replace(tmp_dst, dst_path)
                saved_roles.add(dst_fn)

        if len(saved_roles) < 4 or "drums.wav" not in saved_roles:
            raise RuntimeError(
                f"BS-Roformer-SW failed to produce expected 6-stem WAVs (got {sorted(saved_roles)})."
            )
        if ref_frames > 0 and len(saved_roles) < 6:
            silence = np.zeros((ref_frames, 2), dtype=np.float32)
            for req_fn in stem_tag_map.values():
                if req_fn not in saved_roles:
                    dst_s = os.path.join(stem_dir, req_fn)
                    tmp_s = f"{dst_s}.{os.getpid()}.tmp.wav"
                    _sf.write(tmp_s, silence, ref_sr, subtype="PCM_16")
                    os.replace(tmp_s, dst_s)

    return True


_DEFORMER_CANON_ROLES = ("vocals", "drums", "bass", "guitar", "piano", "other")
_DEFORMER_AUX_ROLES = (
    "e_guitar",
    "ac_guitar",
    "piano_acoustic",
    "keys_synth",
    "wind",
    "strings",
    "pitched_perc",
    "sitar",
    "sfx",
)
_DEFORMER_REQUIRED_GRANULAR = ("e_guitar", "ac_guitar", "piano_acoustic", "keys_synth")


def _find_bridge_deformer_dir(
    bridge_root: str,
    song_id: str,
    audio_path: str = "",
    stem_dir: str = "",
) -> str | None:
    """
    Locate a complete Meta DeFormer 12-stem directory (`<Song>_DeFormer12`) under
    `<bridge_root>/Stems_Output/`. Accepts lossless `.flac` (`> 1 KB`) or `.wav` (`> 44 KB`).
    Enforces the same `AUTOCHARTER_BRIDGE_ROOT` / `DEMUCS_OUT_ROOT` containment guard as
    `_find_bridge_roformer_sw_dir()` so isolated unit tests never pull from Google Drive.
    """
    if not bridge_root:
        return None
    if not os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() and stem_dir:
        try:
            abs_stem = os.path.normcase(os.path.abspath(stem_dir))
            abs_demucs = os.path.normcase(os.path.abspath(DEMUCS_OUT_ROOT))
            if os.path.commonpath([abs_stem, abs_demucs]) != abs_demucs:
                return None
        except Exception:
            return None

    stems_out_root = os.path.join(bridge_root, "Stems_Output")
    if not os.path.isdir(stems_out_root):
        return None

    cands = [f"{song_id}_deformer12".lower()]
    raw_bases = [song_id]
    if audio_path:
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        cand_a = f"{base_name}_deformer12".lower()
        if cand_a not in cands:
            cands.append(cand_a)
        raw_bases.append(base_name)
    for rb in raw_bases:
        stripped = re.sub(r"^\d+\s*[-.\s]\s*", "", rb.strip()).strip()
        if stripped and stripped.lower() != rb.strip().lower():
            cand_s = f"{stripped}_deformer12".lower()
            if cand_s not in cands:
                cands.append(cand_s)

    try:
        entries = {d.lower(): d for d in os.listdir(stems_out_root)}
    except Exception:
        return None

    req_roles = (*_DEFORMER_CANON_ROLES, *_DEFORMER_REQUIRED_GRANULAR)

    def _role_file_ok(folder: str, role: str) -> tuple[bool, int]:
        for ext, min_sz in ((".wav", 44_000), (".flac", 1_000)):
            fp = os.path.join(folder, f"{role}{ext}")
            if os.path.isfile(fp):
                sz = os.path.getsize(fp)
                if sz > min_sz:
                    return True, sz
        return False, 0

    for key in cands:
        folder_name = entries.get(key)
        if not folder_name:
            continue
        full_dir = os.path.join(stems_out_root, folder_name)
        if not os.path.isdir(full_dir):
            continue
        sizes: dict[str, int] = {}
        ok = True
        for role in req_roles:
            found, sz = _role_file_ok(full_dir, role)
            if not found:
                ok = False
                break
            sizes[role] = sz
        if ok and max(sizes.get(r, 0) for r in ("drums", "vocals", "guitar", "bass", "piano")) > 20_000:
            return full_dir
    return None


def _import_bridge_deformer_stems(src_dir: str, stem_dir: str) -> list[str]:
    """
    Atomically import all 15 DeFormer 12-stem files (`.wav` copied, `.flac` decoded to
    `PCM_16` `.wav`) from `src_dir` into `stem_dir`.
    """
    import shutil as _sh_df
    import soundfile as _sf_df

    os.makedirs(stem_dir, exist_ok=True)
    imported: list[str] = []
    for role in (*_DEFORMER_CANON_ROLES, *_DEFORMER_AUX_ROLES):
        src_wav = os.path.join(src_dir, f"{role}.wav")
        src_flac = os.path.join(src_dir, f"{role}.flac")
        dst_wav = os.path.join(stem_dir, f"{role}.wav")
        tmp_wav = f"{dst_wav}.{os.getpid()}.tmp.wav"
        if os.path.isfile(src_wav):
            _sh_df.copy2(src_wav, tmp_wav)
            os.replace(tmp_wav, dst_wav)
            imported.append(role)
        elif os.path.isfile(src_flac):
            data, sr = _sf_df.read(src_flac, dtype="float32", always_2d=True)
            _sf_df.write(tmp_wav, data, int(sr), subtype="PCM_16")
            os.replace(tmp_wav, dst_wav)
            imported.append(role)
    return sorted(imported)


def _rehydrate_bridge_deformer_aux_stems(src_dir: str, stem_dir: str) -> list[str] | None:
    """
    Fast sample-exact rehydration of pruned DeFormer granular aux WAVs (`_DEFORMER_AUX_ROLES`)
    matching existing padded canonical WAVs (`drums.wav`, `.lead_in_pad_sec`) so valid beat grids,
    `_adtof_drums.mid`, and `_mms_fa_emissions.npy` are preserved untouched.
    Returns `None` when canonical WAVs, pad marker, sample rate, or length do not align cleanly.
    """
    import numpy as _np_df
    import soundfile as _sf_df

    if not all(os.path.isfile(os.path.join(stem_dir, f"{r}.wav")) for r in _DEFORMER_CANON_ROLES):
        return None
    pad_marker = os.path.join(stem_dir, ".lead_in_pad_sec")
    if not os.path.isfile(pad_marker):
        return None
    try:
        pad_sec = float(open(pad_marker, "r", encoding="utf-8").read().strip())
        ref_info = _sf_df.info(os.path.join(stem_dir, "drums.wav"))
    except Exception:
        return None
    ref_frames = int(ref_info.frames)
    ref_sr = int(ref_info.samplerate)
    if ref_frames <= 0 or ref_sr <= 0 or pad_sec < 0.0:
        return None
    pad_samples = int(round(pad_sec * ref_sr))

    # Validate alignment against one granular source file before writing anything.
    probe_src = None
    for ext in (".wav", ".flac"):
        cand_p = os.path.join(src_dir, f"e_guitar{ext}")
        if os.path.isfile(cand_p):
            probe_src = cand_p
            break
    if probe_src is None:
        return None
    try:
        src_info = _sf_df.info(probe_src)
    except Exception:
        return None
    if int(src_info.samplerate) != ref_sr:
        return None
    if abs((int(src_info.frames) + pad_samples) - ref_frames) > 256:
        return None

    rehydrated: list[str] = []
    for role in _DEFORMER_AUX_ROLES:
        dst_wav = os.path.join(stem_dir, f"{role}.wav")
        if os.path.isfile(dst_wav):
            continue
        src_p = None
        for ext in (".wav", ".flac"):
            cand_p = os.path.join(src_dir, f"{role}{ext}")
            if os.path.isfile(cand_p):
                src_p = cand_p
                break
        if src_p is None:
            return None
        data, sr_r = _sf_df.read(src_p, dtype="float32", always_2d=True)
        if int(sr_r) != ref_sr:
            return None
        if pad_samples > 0:
            zeros = _np_df.zeros((pad_samples, data.shape[1]), dtype=_np_df.float32)
            data = _np_df.concatenate([zeros, data], axis=0)
        if len(data) < ref_frames:
            tail = _np_df.zeros((ref_frames - len(data), data.shape[1]), dtype=_np_df.float32)
            data = _np_df.concatenate([data, tail], axis=0)
        elif len(data) > ref_frames:
            data = data[:ref_frames]
        tmp_wav = f"{dst_wav}.{os.getpid()}.tmp.wav"
        _sf_df.write(tmp_wav, data, ref_sr, subtype="PCM_16")
        os.replace(tmp_wav, dst_wav)
        rehydrated.append(role)

    for stale_aux in (".stem_analysis_cache.json", "_deformer_smart_guitar.wav"):
        sp = os.path.join(stem_dir, stale_aux)
        if os.path.isfile(sp):
            try:
                os.remove(sp)
            except Exception:
                pass
    return sorted(rehydrated)


def _find_bridge_roformer_sw_dir(
    bridge_root: str,
    song_id: str,
    audio_path: str = "",
    stem_dir: str = "",
) -> str | None:
    """
    Locate a complete `BS-Roformer-SW` 6-stem directory under `<bridge_root>/Stems_Output/`.
    Returns `None` if fewer than all 6 canonical WAVs (> 100 KB each) exist, or when called
    for an isolated non-`DEMUCS_OUT_ROOT` `stem_dir` without `AUTOCHARTER_BRIDGE_ROOT` set.
    """
    if not bridge_root:
        return None
    if not os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() and stem_dir:
        try:
            abs_stem = os.path.normcase(os.path.abspath(stem_dir))
            abs_demucs = os.path.normcase(os.path.abspath(DEMUCS_OUT_ROOT))
            if os.path.commonpath([abs_stem, abs_demucs]) != abs_demucs:
                return None
        except Exception:
            return None

    stems_out_root = os.path.join(bridge_root, "Stems_Output")
    if not os.path.isdir(stems_out_root):
        return None

    cands = [f"{song_id}_bs-roformer-sw".lower()]
    if audio_path:
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        cand_a = f"{base_name}_bs-roformer-sw".lower()
        if cand_a not in cands:
            cands.append(cand_a)

    canon_stems = ("vocals.wav", "drums.wav", "bass.wav", "guitar.wav", "piano.wav", "other.wav")
    try:
        entries = {d.lower(): d for d in os.listdir(stems_out_root)}
    except Exception:
        return None

    for key in cands:
        folder_name = entries.get(key)
        if not folder_name:
            continue
        full_dir = os.path.join(stems_out_root, folder_name)
        if not os.path.isdir(full_dir):
            continue
        if all(
            os.path.isfile(os.path.join(full_dir, fn)) and os.path.getsize(os.path.join(full_dir, fn)) > 100_000
            for fn in canon_stems
        ):
            return full_dir
    return None


def ensure_stems_and_mix(
    song_entry: dict,
    stem_mode: str = "auto",
    reseparate: bool = False,
    fold_keys_and_other_into_guitar: bool | None = None,
    no_keys: bool = False,
    profile: str = "",
    stem_mode_explicit: bool = False,
    sync_bridge: bool = False,
    is_benchmark: bool = False,
    split_stereo_stems: bool | None = None,
    remote_stem_model: str = "",
) -> tuple[str, str]:
    """Ensure 44.1kHz stereo mix WAV and 6-stem separation (`auto`, `bs_roformer_sw`, `6s`, `hybrid`, or `split_stereo_ft`) exist for `song_entry`."""
    stem_mode, stem_mode_explicit = resolve_effective_local_stem_mode(
        stem_mode, explicit=stem_mode_explicit
    )
    song_id = song_entry["id"]
    stem_dir = song_entry["stem_dir"]
    meta = KNOWN_METADATA.get(song_id, {})
    legacy_test_mix = os.path.join(TEST_SONGS_DIR, f"{song_id}_fixed.wav")
    default_cache_mix = os.path.join(GRID_CACHE_DIR, f"{song_id}_fixed.wav")
    if "mix_wav" in meta and os.path.exists(meta["mix_wav"]):
        mix_wav = meta["mix_wav"]
    elif song_entry.get("mix_wav"):
        mix_wav = str(song_entry["mix_wav"])
    elif os.path.exists(legacy_test_mix):
        mix_wav = legacy_test_mix
    else:
        mix_wav = default_cache_mix
    grid_npz = str(song_entry.get("grid_npz") or meta.get("grid_npz", os.path.join(GRID_CACHE_DIR, f"{song_id}_beat_grid.npz")))

    res_h: dict = {}
    if fold_keys_and_other_into_guitar is None or split_stereo_stems is None:
        prof_norm = str(profile or "").strip().lower()
        artist_cand = meta.get("artist") or song_entry.get("artist_hint", "")
        album_cand = meta.get("album") or song_entry.get("album_hint", "")
        title_cand = meta.get("name") or song_id
        try:
            album_hint_dir = str(song_entry.get("album_dir") or "").strip() or None
            h_map = load_chart_hints(root_dir=ROOT_DIR, input_dir=album_hint_dir)
            res_h = resolve_song_chart_hints(
                song_id=song_id,
                title=title_cand,
                hints_map=h_map,
                cli_profile=prof_norm or None,
                artist=artist_cand,
                album=album_cand,
                is_benchmark=bool(is_benchmark or song_entry.get("bench_idx")),
            )
        except Exception:
            res_h = {}
        if fold_keys_and_other_into_guitar is None:
            fold_keys_and_other_into_guitar = bool(
                prof_norm == "guitar_band_no_keys"
                or res_h.get("profile") == "guitar_band_no_keys"
                or res_h.get("fold_disabled_keys_into_guitar") is True
            )

    raw_stems_dir = song_entry.get("raw_stems_dir")
    eff_split_stereo = (
        bool(split_stereo_stems)
        if split_stereo_stems is not None
        else bool(res_h.get("split_stereo_stems", False))
    )

    if not os.path.exists(mix_wav) and song_entry.get("audio_path"):
        precondition_audio_to_mix_wav(song_entry["audio_path"], mix_wav)

    mode_file = os.path.join(stem_dir, ".stem_mode")
    prev_mode = None
    if os.path.exists(mode_file):
        try:
            with open(mode_file, "r", encoding="utf-8") as f:
                prev_mode = f.read().strip()
        except Exception:
            prev_mode = None

    _stale_stem_sidecars = (
        ".lead_in_pad_sec",
        "mix_padded.wav",
        ".stem_analysis_cache.json",
        "_mms_fa_emissions.npy",
        "_mms_fa_emissions.meta.json",
        "_adtof_drums.mid",
        "_drumscript_drums.mid",
        "_transkun_piano.mid",
        "other_with_piano.wav",
        "other_with_piano.wav.meta.json",
        "other_with_folded_stems.wav",
        "other_with_folded_stems.wav.meta.json",
        "_deformer_smart_guitar.wav",
    )
    _stale_deformer_aux_wavs = (
        "e_guitar.wav",
        "ac_guitar.wav",
        "piano_acoustic.wav",
        "keys_synth.wav",
        "wind.wav",
        "strings.wav",
        "pitched_perc.wav",
        "sitar.wav",
        "sfx.wav",
        "lead_guitar.wav",
        "rhythm_guitar.wav",
    )

    remote_cfg_early = resolve_configured_remote_gpu_stemmer(override_model=remote_stem_model)
    explicit_remote_mdl = str(
        remote_stem_model or os.environ.get("AUTOCHARTER_REMOTE_STEM_MODEL", "")
    ).strip().lower()
    wants_remote_deformer = bool(
        remote_cfg_early is not None
        and not (stem_mode_explicit and stem_mode in ("6s", "hybrid", "split_stereo_ft", "bs_roformer_sw"))
        and str(remote_cfg_early.get("model") or "").startswith("deformer_")
    )

    bridge_root = os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge"
    src_audio_hint = song_entry.get("audio_path") or mix_wav or ""

    deformer_bridge_dir: str | None = None
    if (
        not (raw_stems_dir and os.path.isdir(raw_stems_dir))
        and split_stereo_stems is not True
        and not (stem_mode_explicit and stem_mode in ("6s", "hybrid", "split_stereo_ft", "bs_roformer_sw"))
    ):
        deformer_bridge_dir = _find_bridge_deformer_dir(
            bridge_root, song_id, src_audio_hint, stem_dir=stem_dir
        )
        if deformer_bridge_dir is not None:
            missing_req_aux = not all(
                os.path.isfile(os.path.join(stem_dir, f"{r}.wav"))
                for r in _DEFORMER_REQUIRED_GRANULAR
            )
            rehydrated_aux: list[str] | None = None
            if (
                prev_mode == "deformer_m"
                and not reseparate
                and os.path.isfile(os.path.join(stem_dir, "drums.wav"))
                and missing_req_aux
            ):
                rehydrated_aux = _rehydrate_bridge_deformer_aux_stems(deformer_bridge_dir, stem_dir)
                if rehydrated_aux is not None:
                    print(
                        f"  [DeFormer-12Stem] Rehydrated {len(rehydrated_aux)} aux stem(s) from '{deformer_bridge_dir}' -> '{stem_dir}' (preserved padded stems, sidecars & beat grid)",
                        flush=True,
                    )
            if rehydrated_aux is None and (
                prev_mode != "deformer_m"
                or reseparate
                or missing_req_aux
                or not os.path.isfile(os.path.join(stem_dir, "drums.wav"))
            ):
                imported = _import_bridge_deformer_stems(deformer_bridge_dir, stem_dir)
                for stale_fn in _stale_stem_sidecars:
                    stale_p = os.path.join(stem_dir, stale_fn)
                    if os.path.isfile(stale_p):
                        try:
                            os.remove(stale_p)
                        except Exception:
                            pass
                if grid_npz and os.path.isfile(grid_npz):
                    try:
                        os.remove(grid_npz)
                    except Exception:
                        pass
                with open(mode_file, "w", encoding="utf-8") as f:
                    f.write("deformer_m")
                prev_mode = "deformer_m"
                reseparate = False
                print(
                    f"  [DeFormer-12Stem] Imported {len(imported)} stems from '{deformer_bridge_dir}' -> '{stem_dir}' (cleared stale sidecars & beat grid)",
                    flush=True,
                )
            stem_mode = "deformer_m"
            stem_mode_explicit = False
            wants_remote_deformer = False

    if (
        deformer_bridge_dir is None
        and not (raw_stems_dir and os.path.isdir(raw_stems_dir))
        and split_stereo_stems is not True
        and not wants_remote_deformer
        and not (stem_mode_explicit and stem_mode in ("6s", "hybrid", "split_stereo_ft"))
    ):
        roformer_dir = _find_bridge_roformer_sw_dir(
            bridge_root, song_id, src_audio_hint, stem_dir=stem_dir
        )
        if roformer_dir is not None:
            if (
                prev_mode != "bs_roformer_sw"
                or reseparate
                or not os.path.isfile(os.path.join(stem_dir, "drums.wav"))
            ):
                import shutil as _sh_ro

                os.makedirs(stem_dir, exist_ok=True)
                for r_fn in ("vocals.wav", "drums.wav", "bass.wav", "guitar.wav", "piano.wav", "other.wav"):
                    r_src = os.path.join(roformer_dir, r_fn)
                    r_dst = os.path.join(stem_dir, r_fn)
                    tmp_r = f"{r_dst}.{os.getpid()}.tmp.wav"
                    _sh_ro.copy2(r_src, tmp_r)
                    os.replace(tmp_r, r_dst)
                for stale_fn in (*_stale_stem_sidecars, *_stale_deformer_aux_wavs):
                    stale_p = os.path.join(stem_dir, stale_fn)
                    if os.path.isfile(stale_p):
                        try:
                            os.remove(stale_p)
                        except Exception:
                            pass
                if grid_npz and os.path.isfile(grid_npz):
                    try:
                        os.remove(grid_npz)
                    except Exception:
                        pass
                with open(mode_file, "w", encoding="utf-8") as f:
                    f.write("bs_roformer_sw")
                prev_mode = "bs_roformer_sw"
                reseparate = False
                print(
                    f"  [BS-Roformer-SW] Imported 6-stem WAVs from '{roformer_dir}' -> '{stem_dir}' (cleared stale sidecars & beat grid)",
                    flush=True,
                )
            stem_mode = "bs_roformer_sw"
            stem_mode_explicit = False

    if (
        eff_split_stereo
        and not (raw_stems_dir and os.path.isdir(raw_stems_dir))
        and (split_stereo_stems is True or prev_mode not in ("bs_roformer_sw", "deformer_m"))
    ):
        stem_mode = "split_stereo_ft"
        stem_mode_explicit = True

    if raw_stems_dir and os.path.isdir(raw_stems_dir):
        import json as _ms_chk_json

        has_lead_src = any(
            (
                "lead vocal" in f.lower()
                or f.lower().startswith("0 lead vocal")
                or ("lead" in f.lower() and "vocal" in f.lower())
            )
            for f in os.listdir(raw_stems_dir)
        )
        has_lead_gtr_src = any(
            (
                os.path.splitext(f.lower())[0].strip() in ("lead_guitar", "guitar_lead")
                or "lead_guitar" in f.lower()
                or "lead guitar" in f.lower()
                or "lead-guitar" in f.lower()
            )
            for f in os.listdir(raw_stems_dir)
        )
        has_rhy_gtr_src = any(
            (
                os.path.splitext(f.lower())[0].strip() in ("rhythm_guitar", "guitar_rhythm")
                or "rhythm_guitar" in f.lower()
                or "rhythm guitar" in f.lower()
                or "rhythm-guitar" in f.lower()
            )
            for f in os.listdir(raw_stems_dir)
        )
        expected_ms_manifest = _compute_multistem_ingest_manifest(
            raw_stems_dir, bool(fold_keys_and_other_into_guitar)
        )
        ms_manifest_path = os.path.join(stem_dir, "_multistem_ingest_manifest.json")
        ms_manifest_matches = False
        if os.path.isfile(ms_manifest_path):
            try:
                with open(ms_manifest_path, "r", encoding="utf-8") as _mf:
                    cached_ms_manifest = _ms_chk_json.load(_mf)
                ms_manifest_matches = cached_ms_manifest == expected_ms_manifest
            except Exception:
                ms_manifest_matches = False

        expected_raw_mode = _infer_raw_stems_mode(raw_stems_dir)
        if (
            reseparate
            or prev_mode != expected_raw_mode
            or not ms_manifest_matches
            or not os.path.exists(os.path.join(stem_dir, "drums.wav"))
            or not os.path.exists(mix_wav)
            or (has_lead_src and not os.path.exists(os.path.join(stem_dir, "vocals_lead.wav")))
            or (has_lead_gtr_src and not os.path.exists(os.path.join(stem_dir, "lead_guitar.wav")))
            or (has_rhy_gtr_src and not os.path.exists(os.path.join(stem_dir, "rhythm_guitar.wav")))
        ):
            ingest_multistem_folder(
                raw_stems_dir,
                stem_dir,
                mix_wav,
                fold_keys_and_other_into_guitar=bool(fold_keys_and_other_into_guitar),
            )
            for stale_fn in _stale_stem_sidecars:
                stale_p = os.path.join(stem_dir, stale_fn)
                if os.path.isfile(stale_p):
                    try:
                        os.remove(stale_p)
                    except Exception:
                        pass
            if grid_npz and os.path.isfile(grid_npz):
                try:
                    os.remove(grid_npz)
                except Exception:
                    pass
        elif os.path.isdir(stem_dir):
            # Sync updated sidecar .lrc / .txt lyrics from raw_stems_dir even when stems are cached
            import shutil as _sh_lyr

            for f_l in os.listdir(raw_stems_dir):
                if f_l.lower().endswith((".lrc", ".txt")):
                    src_l = os.path.join(raw_stems_dir, f_l)
                    dst_l = os.path.join(stem_dir, f_l)
                    if os.path.isfile(src_l) and os.path.abspath(src_l) != os.path.abspath(dst_l):
                        if not os.path.isfile(dst_l) or os.path.getmtime(src_l) > os.path.getmtime(dst_l) + 0.01:
                            try:
                                _sh_lyr.copy2(src_l, dst_l)
                            except Exception:
                                pass
        pad_sec = ensure_universal_lead_in_pad(
            stem_dir, mix_wav, target_start_sec=3.65, reseparate=reseparate, grid_npz=grid_npz
        )
        mix_padded_cand = os.path.join(stem_dir, "mix_padded.wav")
        if pad_sec > 0.05 and os.path.isfile(mix_padded_cand):
            mix_wav = mix_padded_cand
        return stem_dir, mix_wav

    split_mode_mismatch = (prev_mode is not None) and (
        (prev_mode == "split_stereo_ft") != (stem_mode == "split_stereo_ft")
    )
    target_compare_mode = (
        str(remote_cfg_early["model"])
        if (wants_remote_deformer and remote_cfg_early is not None)
        else stem_mode
    )
    mode_changed = (
        split_mode_mismatch
        or ((prev_mode is not None) and (prev_mode != target_compare_mode) and bool(stem_mode_explicit or explicit_remote_mdl or wants_remote_deformer))
    )
    bridge_stems_root = os.path.join(bridge_root, "stems_demucs", "htdemucs_6s")
    bridge_song_dir = os.path.join(bridge_stems_root, song_id)

    if (
        not reseparate
        and not mode_changed
        and not os.path.exists(os.path.join(stem_dir, "drums.wav"))
        and os.path.isfile(os.path.join(bridge_song_dir, "drums.wav"))
    ):
        import shutil as _sh_b

        os.makedirs(stem_dir, exist_ok=True)
        print(f"Restoring cached Demucs stems from Google Drive mirror '{bridge_song_dir}'...", flush=True)
        for b_fn in os.listdir(bridge_song_dir):
            b_src = os.path.join(bridge_song_dir, b_fn)
            b_dst = os.path.join(stem_dir, b_fn)
            if os.path.isfile(b_src) and not os.path.isfile(b_dst):
                try:
                    _sh_b.copy2(b_src, b_dst)
                except Exception:
                    pass

    if reseparate or mode_changed or not os.path.exists(os.path.join(stem_dir, "drums.wav")):
        src_audio = song_entry.get("audio_path") or mix_wav
        if not src_audio or not os.path.exists(src_audio):
            raise FileNotFoundError(f"Cannot find audio source or separated stems for '{song_id}'.")
        demucs_src = src_audio
        # Feed pre-conditioned 44.1kHz WAV (named `<song_id>.wav` so Demucs outputs to `<song_id>/`)
        # when separating lossy sources OR when lossless basename differs from album-namespaced `song_id`.
        src_ext = os.path.splitext(src_audio)[1].lower()
        src_stem_base = os.path.splitext(os.path.basename(src_audio))[0]
        needs_demucs_staging = (
            src_ext in (".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma")
            or (src_stem_base != song_id)
        )
        eff_demucs_root = str(song_entry.get("demucs_out_root") or DEMUCS_OUT_ROOT)
        if os.path.isfile(mix_wav) and needs_demucs_staging:
            precond_demucs_wav = os.path.join(os.path.dirname(os.path.abspath(grid_npz)), "demucs_input", f"{song_id}.wav")
            try:
                import shutil as _sh_dm

                os.makedirs(os.path.dirname(precond_demucs_wav), exist_ok=True)
                _sh_dm.copy2(mix_wav, precond_demucs_wav)
                demucs_src = precond_demucs_wav
            except Exception:
                demucs_src = src_audio
        remote_cfg = remote_cfg_early or resolve_configured_remote_gpu_stemmer(override_model=remote_stem_model)
        use_remote_for_job = bool(
            remote_cfg is not None
            and stem_mode not in ("hybrid", "split_stereo_ft")
            and not (stem_mode_explicit and stem_mode == "6s")
            and (
                bool(explicit_remote_mdl)
                or str(remote_cfg.get("model") or "").startswith("deformer_")
                or detect_local_torch_accelerator()[0] != "cuda"
            )
        )
        ran_remote_job = False
        try:
            if use_remote_for_job and remote_cfg is not None:
                remote_in = src_audio if os.path.isfile(src_audio) else demucs_src
                req_rem_model = (
                    "bs_roformer_sw"
                    if (stem_mode_explicit and stem_mode == "bs_roformer_sw")
                    else remote_cfg["model"]
                )
                stem_mode = separate_remote_gpu_stems(
                    remote_in,
                    stem_dir,
                    endpoint_url=remote_cfg["url"],
                    auth_token=remote_cfg["token"],
                    model_key=req_rem_model,
                )
                ran_remote_job = True
            elif stem_mode == "bs_roformer_sw":
                roformer_in = src_audio if os.path.isfile(src_audio) else demucs_src
                separate_bs_roformer_sw_stems(roformer_in, stem_dir)
            elif stem_mode == "hybrid":
                dm_cmd = get_demucs_cmd_prefix(DEMUCS_EXE)
                dm_dev_flags = _demucs_device_args()
                print(f"Running Hybrid Demucs separation (htdemucs_ft + htdemucs_6s spectral mask) on '{demucs_src}'...", flush=True)
                subprocess.run(
                    [*dm_cmd, "-n", "htdemucs_ft", *dm_dev_flags, "-j", "8", "-o", eff_demucs_root, demucs_src],
                    check=True,
                    timeout=1800,
                )
                subprocess.run(
                    [*dm_cmd, "-n", "htdemucs_6s", *dm_dev_flags, "-j", "8", "-o", eff_demucs_root, demucs_src],
                    check=True,
                    timeout=1800,
                )
                src_base = os.path.splitext(os.path.basename(demucs_src))[0]
                ft_dir = os.path.join(eff_demucs_root, "htdemucs_ft", src_base)
                s6_dir = os.path.join(eff_demucs_root, "htdemucs_6s", src_base)
                fuse_hybrid_demucs_stems(ft_dir, s6_dir, stem_dir)
            elif stem_mode == "split_stereo_ft":
                dm_cmd = get_demucs_cmd_prefix(DEMUCS_EXE)
                dm_dev_flags = _demucs_device_args()
                split_in = mix_wav if os.path.isfile(mix_wav) else demucs_src
                did_split = separate_split_stereo_stems(split_in, stem_dir, demucs_exe=DEMUCS_EXE)
                if not did_split:
                    stem_mode = "6s"
                    print(f"Input '{split_in}' is mono; falling back to htdemucs_6s separation...", flush=True)
                    subprocess.run(
                        [*dm_cmd, "-n", "htdemucs_6s", *dm_dev_flags, "-j", "8", "-o", eff_demucs_root, demucs_src],
                        check=True,
                        timeout=1800,
                    )
            else:
                dm_cmd = get_demucs_cmd_prefix(DEMUCS_EXE)
                dm_dev_flags = _demucs_device_args()
                print(f"Running Demucs 6-stem separation (-n htdemucs_6s -j 8) on '{demucs_src}'...", flush=True)
                subprocess.run(
                    [*dm_cmd, "-n", "htdemucs_6s", *dm_dev_flags, "-j", "8", "-o", eff_demucs_root, demucs_src],
                    check=True,
                    timeout=1800,
                )
        finally:
            if demucs_src != src_audio and os.path.isfile(demucs_src):
                try:
                    os.remove(demucs_src)
                except Exception:
                    pass
        os.makedirs(stem_dir, exist_ok=True)
        stale_cleanup_list = (
            _stale_stem_sidecars
            if ran_remote_job
            else (*_stale_stem_sidecars, *_stale_deformer_aux_wavs)
        )
        for stale_fn in stale_cleanup_list:
            stale_p = os.path.join(stem_dir, stale_fn)
            if os.path.isfile(stale_p):
                try:
                    os.remove(stale_p)
                except Exception:
                    pass
        if grid_npz and os.path.isfile(grid_npz):
            try:
                os.remove(grid_npz)
            except Exception:
                pass
        with open(mode_file, "w", encoding="utf-8") as f:
            f.write(stem_mode)
    elif not os.path.exists(mode_file) and os.path.exists(stem_dir):
        with open(mode_file, "w", encoding="utf-8") as f:
            f.write(stem_mode)

    pad_sec = ensure_universal_lead_in_pad(
        stem_dir, mix_wav, target_start_sec=3.65, reseparate=reseparate, grid_npz=grid_npz
    )
    mix_padded_cand = os.path.join(stem_dir, "mix_padded.wav")
    if pad_sec > 0.05 and os.path.isfile(mix_padded_cand):
        mix_wav = mix_padded_cand

    allow_bridge_sync = bool(
        sync_bridge or os.environ.get("AUTOCHARTER_SYNC_BRIDGE", "").strip() == "1"
    )
    if (
        allow_bridge_sync
        and stem_mode == "6s"
        and os.path.isdir(bridge_stems_root)
        and os.path.abspath(stem_dir) != os.path.abspath(bridge_song_dir)
        and (
            os.path.isdir(bridge_song_dir)
            or ("autocharter_bridge" in os.path.abspath(str(src_audio_hint)).lower())
        )
    ):
        import shutil as _sh_m

        try:
            os.makedirs(bridge_song_dir, exist_ok=True)
            for m_fn in (
                "drums.wav",
                "bass.wav",
                "guitar.wav",
                "piano.wav",
                "vocals.wav",
                "other.wav",
                "mix_padded.wav",
                ".lead_in_pad_sec",
                ".stem_mode",
                "_adtof_drums.mid",
                "_drumscript_drums.mid",
                "_transkun_piano.mid",
            ):
                s_p = os.path.join(stem_dir, m_fn)
                d_p = os.path.join(bridge_song_dir, m_fn)
                if os.path.isfile(s_p) and (not os.path.isfile(d_p) or os.path.getsize(d_p) != os.path.getsize(s_p)):
                    _sh_m.copy2(s_p, d_p)
        except Exception:
            pass

    return stem_dir, mix_wav


def batch_preseparate_stems(
    songs: list[dict],
    stem_mode: str = "auto",
    reseparate: bool = False,
    split_stereo_stems: bool = False,
) -> None:
    """
    When running a multi-song batch in 6-stem Demucs mode, stage each pending track under an
    isolated `song_id`-hashed token inside a temporary staging directory before invoking
    `demucs -n htdemucs_6s`, then verify and move each track's separated stems into its exact
    `s["stem_dir"]` so duplicate audio basenames across albums never collide.
    """
    import hashlib
    import shutil
    import tempfile

    eff_stem_mode, _ = resolve_effective_local_stem_mode(stem_mode)
    if (
        resolve_configured_remote_gpu_stemmer() is not None
        and detect_local_torch_accelerator()[0] != "cuda"
        and str(stem_mode or "auto").strip().lower() != "6s"
    ):
        return
    if eff_stem_mode != "6s" or split_stereo_stems or len(songs) < 2 or not os.path.isfile(DEMUCS_EXE):
        return

    bridge_root_pre = os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge"
    hints_map_pre = load_chart_hints(root_dir=ROOT_DIR)
    pending_entries: list[dict] = []
    pending_srcs: list[str] = []
    for s in songs:
        if s.get("raw_stems_dir") and os.path.isdir(s["raw_stems_dir"]):
            continue
        if _find_bridge_roformer_sw_dir(
            bridge_root_pre,
            str(s.get("id", "")),
            str(s.get("audio_path") or ""),
            stem_dir=str(s.get("stem_dir") or ""),
        ):
            continue
        meta_s = KNOWN_METADATA.get(s.get("id", ""), {})
        try:
            rh_s = resolve_song_chart_hints(
                song_id=str(s.get("id", "")),
                title=str(meta_s.get("name") or s.get("id") or ""),
                hints_map=hints_map_pre,
                artist=str(meta_s.get("artist") or s.get("artist_hint", "")),
                is_benchmark=bool(s.get("bench_idx")),
            )
            if bool(rh_s.get("split_stereo_stems", False)):
                continue
        except Exception:
            pass
        s_dir = s["stem_dir"]
        if not reseparate and os.path.isfile(os.path.join(s_dir, "drums.wav")):
            continue
        src_audio = s.get("audio_path")
        if src_audio and os.path.isfile(src_audio):
            pending_entries.append(s)
            pending_srcs.append(src_audio)

    if len(pending_srcs) < 2:
        return

    n_jobs = max(4, min(12, (os.cpu_count() or 8) - 2))
    print(
        f"\n=== Batch Pre-Separating {len(pending_srcs)} Tracks via Demucs (htdemucs_6s, -j {n_jobs}) ===",
        flush=True,
    )
    os.makedirs(DEMUCS_OUT_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".demucs_batch_stage_", dir=DEMUCS_OUT_ROOT) as stage_root:
        stage_in_dir = os.path.join(stage_root, "inputs")
        stage_out_dir = os.path.join(stage_root, "outputs")
        os.makedirs(stage_in_dir, exist_ok=True)
        os.makedirs(stage_out_dir, exist_ok=True)

        staged_srcs: list[str] = []
        entry_tokens: list[tuple[dict, str]] = []
        for idx, (s, src_audio) in enumerate(zip(pending_entries, pending_srcs)):
            sid_key = f"{idx:04d}:{s.get('id', '')}:{os.path.abspath(s['stem_dir'])}:{os.path.abspath(src_audio)}"
            tok_hash = hashlib.sha256(sid_key.encode("utf-8")).hexdigest()[:12]
            stage_token = f"s{idx:04d}_{tok_hash}"
            ext = os.path.splitext(src_audio)[1].lower() or ".wav"
            # Pre-condition lossy inputs (MP3/M4A/AAC/OGG/OPUS/WMA) to 44.1kHz WAV before Demucs
            precond_ok = False
            if ext in (".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma") and os.path.getsize(src_audio) > 1024:
                staged_in = os.path.join(stage_in_dir, f"{stage_token}.wav")
                try:
                    precond_ok = bool(precondition_audio_to_mix_wav(src_audio, staged_in))
                except Exception:
                    precond_ok = False
            if not precond_ok:
                staged_in = os.path.join(stage_in_dir, f"{stage_token}{ext}")
                try:
                    os.link(src_audio, staged_in)
                except Exception:
                    shutil.copy2(src_audio, staged_in)
            staged_srcs.append(staged_in)
            entry_tokens.append((s, stage_token))

        subprocess.run(
            [DEMUCS_EXE, "-n", "htdemucs_6s", *_demucs_device_args(), "-j", str(n_jobs), "-o", stage_out_dir, *staged_srcs],
            check=True,
            timeout=1800,
        )

        # Verify every staged song produced its isolated output directory before moving into s["stem_dir"]
        staged_model_root = os.path.join(stage_out_dir, "htdemucs_6s")
        for s, stage_token in entry_tokens:
            cand_sep_dir = os.path.join(staged_model_root, stage_token)
            if not os.path.isfile(os.path.join(cand_sep_dir, "drums.wav")):
                raise RuntimeError(
                    f"Batch Demucs failed to produce isolated stems for '{s.get('id', stage_token)}' "
                    f"(expected '{cand_sep_dir}/drums.wav')"
                )

        for s, stage_token in entry_tokens:
            cand_sep_dir = os.path.join(staged_model_root, stage_token)
            s_dir = s["stem_dir"]
            os.makedirs(s_dir, exist_ok=True)
            for fn_sep in os.listdir(cand_sep_dir):
                src_sep = os.path.join(cand_sep_dir, fn_sep)
                if not os.path.isfile(src_sep):
                    continue
                dst_sep = os.path.join(s_dir, fn_sep)
                tmp_dst = f"{dst_sep}.{os.getpid()}.tmp"
                shutil.move(src_sep, tmp_dst)
                os.replace(tmp_dst, dst_sep)
            if not os.path.isfile(os.path.join(s_dir, "drums.wav")):
                raise RuntimeError(f"Missing '{s_dir}/drums.wav' after batch Demucs staging transfer")
            s["_preseparated_this_run"] = True
            for stale_fn in (
                ".lead_in_pad_sec",
                ".lead_in_target_sec",
                "mix_padded.wav",
                ".stem_analysis_cache.json",
                "_mms_fa_emissions.npy",
                "_mms_fa_emissions.meta.json",
                "_adtof_drums.mid",
                "_drumscript_drums.mid",
                "_transkun_piano.mid",
                "other_with_piano.wav",
                "other_with_piano.wav.meta.json",
                "other_with_folded_stems.wav",
                "other_with_folded_stems.wav.meta.json",
            ):
                stale_p = os.path.join(s_dir, stale_fn)
                if os.path.isfile(stale_p):
                    try:
                        os.remove(stale_p)
                    except Exception:
                        pass
            sid_s = str(s.get("id", ""))
            for gp_stale in (
                KNOWN_METADATA.get(sid_s, {}).get("grid_npz", ""),
                os.path.join(GRID_CACHE_DIR, f"{sid_s}_beat_grid.npz") if sid_s else "",
            ):
                if gp_stale and os.path.isfile(gp_stale):
                    try:
                        os.remove(gp_stale)
                    except Exception:
                        pass
            try:
                with open(os.path.join(s_dir, ".stem_mode"), "w", encoding="utf-8") as f:
                    f.write("6s")
            except Exception:
                pass


_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def _file_sha256_short(path: str) -> str:
    """Return 16-char SHA-256 hex digest of `path` (or empty string if missing), stat-cached."""
    import hashlib

    if not path or not os.path.isfile(path):
        return ""
    cache_key: tuple[str, int, int] | None = None
    try:
        st = os.stat(path)
        cache_key = (os.path.normcase(os.path.abspath(path)), int(st.st_mtime_ns), int(st.st_size))
        cached = _FILE_SHA256_CACHE.get(cache_key)
        if cached is not None:
            return cached
    except OSError:
        cache_key = None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        digest = h.hexdigest()[:16]
        if cache_key is not None:
            if len(_FILE_SHA256_CACHE) > 2048:
                _FILE_SHA256_CACHE.clear()
            _FILE_SHA256_CACHE[cache_key] = digest
        return digest
    except Exception:
        return ""


def _atomic_write_json(path: str, obj: object) -> None:
    """Atomically serialize JSON via `scoreboard_reporter._atomic_write_text`."""
    import json

    _atomic_write_text(path, json.dumps(obj, indent=2))


def _find_latest_packaged_output_for_song(song_id: str, base_out_folder: str) -> str | None:
    """Find the most recently modified Output/<song> folder containing `notes.mid`."""
    return _sr_find_latest_packaged_output_for_song(song_id, base_out_folder, output_root=OUTPUT_ROOT)


_STREAM_ROUTER_LOCK = threading.RLock()
_ACTIVE_STDOUT_ROUTER: "_ThreadScopedStream | None" = None
_ACTIVE_STDERR_ROUTER: "_ThreadScopedStream | None" = None


class _ThreadScopedStream:
    """Thread-aware stream proxy so concurrent stage/vocal worker threads capture isolated stdout/stderr."""

    def __init__(self, fallback_stream: Any) -> None:
        self._fallback = fallback_stream
        self._targets: dict[int, list[Any]] = {}

    def push(self, tid: int, buf: Any) -> None:
        self._targets.setdefault(tid, []).append(buf)

    def pop(self, tid: int) -> int:
        stack = self._targets.get(tid)
        if stack:
            stack.pop()
            if not stack:
                self._targets.pop(tid, None)
        return len(self._targets)

    def _active(self) -> Any:
        stack = self._targets.get(threading.get_ident())
        return stack[-1] if stack else self._fallback

    def write(self, s: str) -> int:
        return self._active().write(s)

    def writelines(self, lines: Any) -> None:
        self._active().writelines(lines)

    def flush(self) -> None:
        self._active().flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._active(), name)


@contextlib.contextmanager
def _capture_thread_streams(out_buf: io.StringIO, err_buf: io.StringIO):
    """Redirect `sys.stdout` and `sys.stderr` strictly for the calling thread."""
    global _ACTIVE_STDOUT_ROUTER, _ACTIVE_STDERR_ROUTER
    tid = threading.get_ident()
    with _STREAM_ROUTER_LOCK:
        if _ACTIVE_STDOUT_ROUTER is None:
            _ACTIVE_STDOUT_ROUTER = _ThreadScopedStream(sys.stdout)
            sys.stdout = _ACTIVE_STDOUT_ROUTER  # type: ignore[assignment]
        if _ACTIVE_STDERR_ROUTER is None:
            _ACTIVE_STDERR_ROUTER = _ThreadScopedStream(sys.stderr)
            sys.stderr = _ACTIVE_STDERR_ROUTER  # type: ignore[assignment]
        _ACTIVE_STDOUT_ROUTER.push(tid, out_buf)
        _ACTIVE_STDERR_ROUTER.push(tid, err_buf)
    try:
        yield
    finally:
        with _STREAM_ROUTER_LOCK:
            if _ACTIVE_STDOUT_ROUTER is not None:
                rem_out = _ACTIVE_STDOUT_ROUTER.pop(tid)
                if rem_out == 0:
                    sys.stdout = _ACTIVE_STDOUT_ROUTER._fallback
                    _ACTIVE_STDOUT_ROUTER = None
            if _ACTIVE_STDERR_ROUTER is not None:
                rem_err = _ACTIVE_STDERR_ROUTER.pop(tid)
                if rem_err == 0:
                    sys.stderr = _ACTIVE_STDERR_ROUTER._fallback
                    _ACTIVE_STDERR_ROUTER = None


def _run_stage_in_process(
    stage_main: Callable[[list[str]], Any],
    argv: list[str],
    capture: bool = True,
    check: bool = True,
    stage_label: str = "",
) -> tuple[int, str, str]:
    """Execute a stage `main(argv)` entrypoint in-process with thread-scoped stdout/stderr capture and clean `SystemExit` handling."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    try:
        if capture:
            with _capture_thread_streams(out_buf, err_buf):
                ret = stage_main(list(argv))
        else:
            ret = stage_main(list(argv))
        if isinstance(ret, int) and not isinstance(ret, bool):
            rc = int(ret)
    except SystemExit as exc:
        code = exc.code
        if code is None or code == 0:
            rc = 0
        elif isinstance(code, int):
            rc = int(code)
        else:
            msg = f"{code}\n"
            if capture:
                err_buf.write(msg)
            else:
                sys.stderr.write(msg)
            rc = 1
    stdout_s = out_buf.getvalue() if capture else ""
    stderr_s = err_buf.getvalue() if capture else ""
    if check and rc != 0:
        if stdout_s:
            print(stdout_s, flush=True)
        if stderr_s:
            print(stderr_s, file=sys.stderr, flush=True)
        raise RuntimeError(f"{stage_label or 'Stage'} failed with exit code {rc}")
    return rc, stdout_s, stderr_s


def _exec_stage(
    stage_label: str,
    stage_main: Callable[[list[str]], Any],
    script_name: str,
    stage_args: list[str],
    capture: bool = True,
    check: bool = True,
    timeout: int = 600,
) -> tuple[int, str, str]:
    """
    Dispatch a pipeline stage in-process by default (eliminating Python/librosa/numpy startup
    overhead), with `AUTOCHARTER_SUBPROCESS_STAGES=1` opt-in subprocess fallback.
    """
    if os.environ.get("AUTOCHARTER_SUBPROCESS_STAGES", "0").strip() == "1":
        utf8_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        cmd = [PYTHON_EXE, os.path.join(ROOT_DIR, script_name)] + list(stage_args)
        if capture:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=utf8_env,
                check=check,
                timeout=timeout,
            )
            return int(res.returncode), res.stdout, res.stderr
        res = subprocess.run(cmd, check=check, timeout=timeout, env=utf8_env)
        return int(res.returncode), "", ""
    return _run_stage_in_process(
        stage_main=stage_main,
        argv=list(stage_args),
        capture=capture,
        check=check,
        stage_label=stage_label,
    )


def _read_donor_song_ini_metadata(base_out_folder: str, song_id: str) -> dict:
    """Fallback metadata reader from an existing `Output/<song_id>*/song.ini` (including versioned folders) when compiling cached stem-only songs."""
    import re

    if not os.path.isdir(OUTPUT_ROOT):
        return {}
    donor_p = None
    for cand_name in (strip_version_and_build_tags(base_out_folder), strip_version_and_build_tags(song_id)):
        if not cand_name:
            continue
        for cp in (
            os.path.join(resolve_current_output_dir(OUTPUT_ROOT, cand_name), "song.ini"),
            os.path.join(OUTPUT_ROOT, OUTPUT_PREVIOUS_SUBDIR, cand_name, "song.ini"),
            os.path.join(OUTPUT_ROOT, cand_name, "song.ini"),
        ):
            if os.path.isfile(cp):
                donor_p = cp
                break
        if donor_p:
            break
    if not donor_p:
        latest_dir = _find_latest_packaged_output_for_song(song_id, base_out_folder)
        if latest_dir:
            cp_ver = os.path.join(latest_dir, "song.ini")
            if os.path.isfile(cp_ver):
                donor_p = cp_ver
    if not donor_p:
        return {}
    out: dict = {}
    try:
        with open(donor_p, "r", encoding="utf-8", errors="replace") as df_ini:
            for raw_ln in df_ini:
                ln = raw_ln.strip()
                if "=" not in ln or ln.startswith("["):
                    continue
                k, v = [x.strip() for x in ln.split("=", 1)]
                if k == "name" and v:
                    v_clean = re.sub(r"\s+\[\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s*\|[^\]]*\]\s*$", "", v).strip()
                    out["name"] = strip_version_and_build_tags(v_clean)
                elif k in ("artist", "album", "genre", "year", "album_track") and v:
                    out[k] = v
    except Exception:
        return {}
    return out


def _resolve_effective_version_label(version_suffix: str = "") -> str:
    """Build a safe version label such as `v6.0.0-ai` from an optional suffix (default `v6.0.0`)."""
    raw = str(version_suffix or "").strip()
    if not raw or raw.lower() in ("none", "off"):
        return PIPELINE_VERSION
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw.lstrip("-")).strip("-.")
    if not clean or clean.lower() in ("none", "off"):
        return PIPELINE_VERSION
    return f"{PIPELINE_VERSION}-{clean}"


def run_pipeline_for_job(
    job: SongChartJob,
    song_entry: dict,
    genre_key: str,
    *,
    instruments: list[str] | None = None,
    auto_skip_empty: bool = True,
    intensity: str = "standard",
    stem_mode: str = "auto",
    reseparate: bool = False,
    ai_mode: str = "auto",
    force_keys: bool | None = None,
    no_vocals: bool | None = None,
    refresh_drums: bool = False,
    refresh_grid: bool = False,
    vocals_only: bool = False,
    use_whisper: bool = False,
    lyrics_path: str = "",
    playtest_mode: bool = False,
    parts_override: str | None = None,
    custom_input_dir: str = "",
    reencode_audio: bool = False,
    audit_override: bool | None = None,
    no_cache_override: bool = False,
    no_keys: bool | None = None,
    stem_mode_explicit: bool = False,
    no_bass_drought_companion: bool = False,
    bass_companion_mode: str = "off",
    rhythm_track: bool = False,
    ogg_threads: int = 6,
    sync_bridge: bool = False,
    precomputed_stems: tuple[str, str] | None = None,
    _deferred_audit_rows: list | None = None,
    orchestral_drums: bool | None = None,
    choral_harmonies: bool | None = None,
    ensemble_mode: bool | None = None,
    group_play_drums: bool | None = None,
    version_suffix: str = "",
    guitar_voice: str | None = None,
    mute_keys_audio: bool = False,
    split_stereo_stems: bool | None = None,
    explicit_out_dir: str = "",
    audio_stem_dir: str = "",
    deformer_guitar_mode: str = "",
    skip_scoreboard_record: bool = False,
    progress_callback: Callable[[int, str, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
):
    """
    Execute the AutoCharter Stage 2-4 pipeline directly from a canonical `SongChartJob`
    configuration object (ensuring `7br.py` CLI and GUI callers share one authoritative spec).
    """
    if instruments is None:
        insts: list[str] = []
        if job.guitar not in (False, "disabled"):
            insts.append("guitar")
        if job.bass not in (False, "disabled"):
            insts.append("bass")
        if job.drums not in (False, "disabled"):
            insts.append("drums")
        if job.keys not in (False, "disabled"):
            insts.append("keys")
        if insts:
            eff_insts = insts
        elif job.vocals is not False:
            eff_insts = []
            if not parts_override:
                parts_override = "vocals"
        else:
            eff_insts = ["guitar", "bass", "drums", "keys"]
    else:
        eff_insts = list(instruments)

    eff_no_keys = (job.keys in (False, "disabled")) if no_keys is None else bool(no_keys)
    eff_force_keys = (
        (not eff_no_keys and str(job.keys).strip().lower() in ("standard", "true"))
        if force_keys is None
        else bool(force_keys)
    )
    eff_no_vocals = (job.vocals is False) if no_vocals is None else bool(no_vocals)
    eff_profile = "" if str(job.profile or "auto").strip().lower() in ("", "auto") else str(job.profile).strip()
    eff_guitar_voice = normalize_guitar_voice(guitar_voice if guitar_voice is not None else getattr(job, "guitar_voice", "auto"))
    eff_genre = genre_key
    if str(eff_genre or "auto").strip().lower() == "auto":
        job_genre = normalize_genre(getattr(job, "genre", "auto"))
        if job_genre != "auto":
            eff_genre = job_genre
    exp_dials = job.explicit_dials or {}

    return run_pipeline_for_song(
        song_entry=song_entry,
        genre_key=eff_genre,
        instruments=eff_insts,
        auto_skip_empty=auto_skip_empty,
        tag=str(job.tag or ""),
        keep_versions=job.keep_versions,
        intensity=intensity,
        stem_mode=stem_mode,
        reseparate=reseparate,
        ai_mode=ai_mode,
        force_keys=eff_force_keys,
        no_vocals=eff_no_vocals,
        refresh_drums=refresh_drums,
        refresh_grid=refresh_grid,
        vocals_only=vocals_only,
        use_whisper=use_whisper,
        lyrics_path=lyrics_path,
        playtest_mode=playtest_mode,
        profile=eff_profile,
        parts_override=parts_override,
        custom_input_dir=custom_input_dir,
        reencode_audio=reencode_audio,
        audit_override=audit_override,
        no_cache_override=no_cache_override,
        guitar_dial=exp_dials.get("GUITAR"),
        bass_dial=exp_dials.get("BASS"),
        drums_dial=exp_dials.get("DRUMS"),
        keys_dial=exp_dials.get("KEYS_5LANE"),
        pro_keys_dial=exp_dials.get("PRO_KEYS_25"),
        auto_polish=bool(job.auto_polish),
        auto_dial=bool(job.auto_dial),
        no_keys=eff_no_keys,
        stem_mode_explicit=stem_mode_explicit,
        no_bass_drought_companion=no_bass_drought_companion,
        bass_companion_mode=bass_companion_mode,
        rhythm_track=bool(rhythm_track),
        ogg_threads=ogg_threads,
        sync_bridge=sync_bridge,
        target=job.target,
        precomputed_stems=precomputed_stems,
        _deferred_audit_rows=_deferred_audit_rows,
        job=job,
        orchestral_drums=bool(job.orchestral_drums) if orchestral_drums is None else bool(orchestral_drums),
        choral_harmonies=bool(job.choral_harmonies or job.orchestral_drums) if choral_harmonies is None else bool(choral_harmonies),
        ensemble_mode=bool(getattr(job, "ensemble_mode", False)) if ensemble_mode is None else bool(ensemble_mode),
        group_play_drums=(
            (True if bool(getattr(job, "group_play_drums", False)) else None)
            if group_play_drums is None
            else bool(group_play_drums)
        ),
        version_suffix=str(version_suffix or getattr(job, "version_suffix", "") or ""),
        guitar_voice=eff_guitar_voice,
        mute_keys_audio=bool(mute_keys_audio),
        split_stereo_stems=(
            (True if bool(getattr(job, "split_stereo_stems", False)) else None)
            if split_stereo_stems is None
            else bool(split_stereo_stems)
        ),
        explicit_out_dir=explicit_out_dir,
        audio_stem_dir=audio_stem_dir,
        deformer_guitar_mode=deformer_guitar_mode,
        skip_scoreboard_record=skip_scoreboard_record,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )


def _run_pipeline_for_song_impl(
    song_entry: dict,
    genre_key: str,
    instruments: list[str],
    auto_skip_empty: bool = True,
    tag: str = "",
    keep_versions: int | bool = 2,
    intensity: str = "standard",
    stem_mode: str = "auto",
    reseparate: bool = False,
    ai_mode: str = "auto",
    force_keys: bool = False,
    no_vocals: bool = False,
    refresh_drums: bool = False,
    refresh_grid: bool = False,
    vocals_only: bool = False,
    use_whisper: bool = False,
    lyrics_path: str = "",
    playtest_mode: bool = False,
    profile: str = "",
    parts_override: str | None = None,
    custom_input_dir: str = "",
    reencode_audio: bool = False,
    audit_override: bool | None = None,
    no_cache_override: bool = False,
    dial: int | None = None,
    guitar_dial: int | None = None,
    bass_dial: int | None = None,
    drums_dial: int | None = None,
    keys_dial: int | None = None,
    pro_keys_dial: int | None = None,
    auto_polish: bool = True,
    auto_dial: bool = True,
    no_keys: bool = False,
    stem_mode_explicit: bool = False,
    no_bass_drought_companion: bool = False,
    bass_companion_mode: str = "off",
    rhythm_track: bool = False,
    ogg_threads: int = 6,
    sync_bridge: bool = False,
    target: str = DEFAULT_OUTPUT_TARGET,
    precomputed_stems: tuple[str, str] | None = None,
    _deferred_audit_rows: list | None = None,
    job: SongChartJob | None = None,
    orchestral_drums: bool = False,
    choral_harmonies: bool = False,
    ensemble_mode: bool = False,
    group_play_drums: bool | None = None,
    version_suffix: str = "",
    guitar_voice: str = "auto",
    mute_keys_audio: bool = False,
    split_stereo_stems: bool | None = None,
    explicit_out_dir: str = "",
    audio_stem_dir: str = "",
    deformer_guitar_mode: str = "",
    skip_scoreboard_record: bool = False,
    progress_callback: Callable[[int, str, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
):
    """Run Stage 2 (if needed), Stage 3 (`guitar_and_bass.py`), and Stage 4 (`package_song.py`)."""
    def _check_cancel() -> None:
        if cancel_check is not None and cancel_check():
            raise PipelineCancelledError("Pipeline cancelled by caller.")

    def _emit_stage(pct: int, stage_title: str, detail: str = "") -> None:
        _check_cancel()
        if progress_callback is not None:
            try:
                progress_callback(int(pct), stage_title, detail)
            except Exception:
                pass

    _check_cancel()
    guitar_voice = normalize_guitar_voice(guitar_voice)
    if job is not None:
        if split_stereo_stems is None and bool(getattr(job, "split_stereo_stems", False)):
            split_stereo_stems = True
    if job is not None:
        if guitar_voice == "auto":
            guitar_voice = normalize_guitar_voice(getattr(job, "guitar_voice", "auto"))
        if not orchestral_drums and bool(getattr(job, "orchestral_drums", False)):
            orchestral_drums = True
        if not choral_harmonies and bool(getattr(job, "choral_harmonies", False)):
            choral_harmonies = True
        if not ensemble_mode and bool(getattr(job, "ensemble_mode", False)):
            ensemble_mode = True
        if group_play_drums is None and bool(getattr(job, "group_play_drums", False)):
            group_play_drums = True
        if not version_suffix and getattr(job, "version_suffix", ""):
            version_suffix = str(job.version_suffix or "")
        if not tag:
            tag = str(job.tag or "")
        out_target = normalize_output_target(job.target)
        if not profile and str(job.profile or "").strip().lower() not in ("", "auto"):
            profile = str(job.profile).strip()
        auto_polish = bool(job.auto_polish)
        auto_dial = bool(job.auto_dial)
        keep_versions = job.keep_versions
        if not no_vocals and job.vocals is False:
            no_vocals = True
        if not no_keys and job.keys in (False, "disabled"):
            no_keys = True
        if not force_keys and str(job.keys).strip().lower() in ("standard", "true"):
            force_keys = True
        exp_dials = job.explicit_dials or {}
        if guitar_dial is None and "GUITAR" in exp_dials:
            guitar_dial = int(exp_dials["GUITAR"])
        if bass_dial is None and "BASS" in exp_dials:
            bass_dial = int(exp_dials["BASS"])
        if drums_dial is None and "DRUMS" in exp_dials:
            drums_dial = int(exp_dials["DRUMS"])
        if keys_dial is None and "KEYS_5LANE" in exp_dials:
            keys_dial = int(exp_dials["KEYS_5LANE"])
        if pro_keys_dial is None and "PRO_KEYS_25" in exp_dials:
            pro_keys_dial = int(exp_dials["PRO_KEYS_25"])
    else:
        out_target = normalize_output_target(target)
    song_id = song_entry["id"]
    bench_idx = song_entry.get("bench_idx")
    stem_mode, stem_mode_explicit = resolve_effective_local_stem_mode(
        stem_mode, explicit=bool(stem_mode_explicit)
    )
    mode_file_check = os.path.join(song_entry["stem_dir"], ".stem_mode")
    mode_switched = False
    if os.path.exists(mode_file_check):
        try:
            with open(mode_file_check, "r", encoding="utf-8") as f:
                disk_mode = f.read().strip()
            want_mode = "split_stereo_ft" if split_stereo_stems is True else stem_mode
            if disk_mode and (
                (disk_mode == "split_stereo_ft") != (want_mode == "split_stereo_ft")
                or (bool(stem_mode_explicit) and disk_mode != stem_mode)
            ):
                mode_switched = True
        except Exception:
            pass
    if precomputed_stems is not None and not reseparate and not mode_switched:
        _emit_stage(14, "Loading Audio Stems…", f"Using prepared stems for '{song_id}'")
        stem_dir, mix_wav = precomputed_stems
    else:
        has_cached_drums = os.path.isfile(os.path.join(song_entry["stem_dir"], "drums.wav"))
        if song_entry.get("raw_stems_dir"):
            _emit_stage(12, "Ingesting Stems Folder…", f"Normalizing multi-stem audio for '{song_id}'")
        elif has_cached_drums and not reseparate and not mode_switched:
            _emit_stage(14, "Loading Cached Stems…", f"Reusing separated 6-stem audio for '{song_id}'")
        elif stem_mode == "bs_roformer_sw":
            _emit_stage(
                10,
                "Separating 6-Stem Audio (BS-Roformer-SW)…",
                f"Running BS-Roformer-SW 6-stem separation on '{song_id}'",
            )
        else:
            _emit_stage(
                10,
                "Separating 6-Stem Audio…",
                f"Running Demucs 6-stem separation on '{song_id}' (first run may download weights)",
            )
        stem_dir, mix_wav = ensure_stems_and_mix(
            song_entry,
            stem_mode=stem_mode,
            reseparate=reseparate,
            no_keys=bool(no_keys),
            profile=profile,
            stem_mode_explicit=bool(stem_mode_explicit),
            sync_bridge=bool(sync_bridge),
            is_benchmark=bool(bench_idx),
            split_stereo_stems=split_stereo_stems,
        )
    _check_cancel()

    extracted_meta = extract_audio_metadata(
        audio_path=song_entry.get("audio_path"),
        fallback_id=song_id,
        artist_hint=song_entry.get("artist_hint", ""),
        album_hint=song_entry.get("album_hint", ""),
    )
    _meta_dirs = [
        os.path.dirname(song_entry["raw_stems_dir"]) if song_entry.get("raw_stems_dir") else "",
        song_entry.get("album_dir") or "",
        custom_input_dir or "",
        os.path.dirname(song_entry["audio_path"]) if song_entry.get("audio_path") else "",
    ]
    album_meta = load_album_metadata(_meta_dirs, song_id)
    known = {**album_meta, **KNOWN_METADATA.get(song_id, {})}
    donor_ini = (
        _read_donor_song_ini_metadata(known.get("out_folder", song_id), song_id)
        if not song_entry.get("audio_path")
        else {}
    )

    song_title = known.get("name") or donor_ini.get("name") or extracted_meta.get("name") or song_id
    song_artist = (
        known.get("artist")
        or (extracted_meta.get("artist") if extracted_meta.get("artist") not in ("", "Unknown Artist") else None)
        or donor_ini.get("artist")
        or "Unknown Artist"
    )
    song_album = (
        known.get("album")
        or (extracted_meta.get("album") if extracted_meta.get("album") not in ("", "Unknown Album") else None)
        or donor_ini.get("album")
        or "Unknown Album"
    )
    song_genre = (
        known.get("genre_ini")
        or extracted_meta.get("genre")
        or donor_ini.get("genre")
        or ""
    )
    song_year = known.get("year") or extracted_meta.get("year") or donor_ini.get("year") or "2026"
    song_track_num = known.get("album_track") or extracted_meta.get("album_track") or donor_ini.get("album_track")

    grid_npz = str(song_entry.get("grid_npz") or known.get("grid_npz", os.path.join(GRID_CACHE_DIR, f"{song_id}_beat_grid.npz")))
    os.makedirs(os.path.dirname(os.path.abspath(grid_npz)), exist_ok=True)

    import datetime
    now = datetime.datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d %H:%M")

    base_out_folder = known.get("out_folder", song_id)
    bench_prefix = format_benchmark_prefix(bench_idx)
    if bench_prefix:
        if not str(song_title).startswith(bench_prefix):
            song_title = f"{bench_prefix}{song_title}"
        if not str(base_out_folder).startswith(bench_prefix):
            out_folder = f"{bench_prefix}{base_out_folder}"
        else:
            out_folder = base_out_folder
    else:
        out_folder = base_out_folder

    is_audit = bool(audit_override) if audit_override is not None else False
    final_tag = tag or genre_key

    prev_pkg_dir = None
    if vocals_only:
        prev_pkg_dir = _find_latest_packaged_output_for_song(song_id, base_out_folder)

    eff_version = _resolve_effective_version_label(version_suffix)
    out_base_unversioned = out_folder
    out_folder = format_versioned_name(out_folder, eff_version)

    eff_explicit_out = str(explicit_out_dir or "").strip()
    if eff_explicit_out:
        out_dir = os.path.abspath(eff_explicit_out)
    else:
        out_dir = resolve_current_output_dir(OUTPUT_ROOT, out_folder)
    os.makedirs(out_dir, exist_ok=True)
    midi_out = os.path.join(out_dir, "notes.mid")

    force_stage2 = bool(reseparate or mode_switched or refresh_grid or no_cache_override)
    force_reencode_ogg = bool(reencode_audio or reseparate)

    eff_hints_input_dir = str(custom_input_dir or song_entry.get("album_dir") or "").strip()
    hints_map = load_chart_hints(root_dir=ROOT_DIR, input_dir=eff_hints_input_dir or None)
    cli_genre_explicit = str(genre_key or "auto").strip().lower() != "auto"
    resolved_song_hints = resolve_song_chart_hints(
        song_id=song_id,
        title=str(song_title),
        hints_map=hints_map,
        cli_profile=profile or None,
        cli_parts=parts_override,
        artist=str(song_artist),
        cli_dial=dial,
        cli_guitar_dial=guitar_dial,
        cli_bass_dial=bass_dial,
        cli_drums_dial=drums_dial,
        cli_keys_dial=keys_dial,
        cli_pro_keys_dial=pro_keys_dial,
        is_benchmark=bool(bench_idx),
        cli_guitar_voice=(guitar_voice if guitar_voice != "auto" else None),
        cli_genre=(genre_key if cli_genre_explicit else None),
    )
    # Defer `auto_detect_genre()` until after `chart_hints.json` resolution so manual `"genre"` hints win
    if cli_genre_explicit:
        eff_genre_key = str(genre_key).strip().lower()
        stage3_genre_arg = eff_genre_key
    else:
        hint_g = normalize_genre(resolved_song_hints.get("genre", "auto"))
        if hint_g != "auto":
            eff_genre_key = hint_g
            stage3_genre_arg = "auto"
        else:
            eff_genre_key = auto_detect_genre(stem_dir, inspect_stem_activity(stem_dir), verbose=False)
            stage3_genre_arg = "auto"
    genre_key = eff_genre_key
    if not song_genre:
        preset_info = GENRE_PRESETS.get(eff_genre_key) or GENRE_PRESETS.get("indie_rock") or {}
        song_genre = str(preset_info.get("label", "Rock")).split("(")[0].strip() or "Rock"
    final_tag = tag or eff_genre_key
    eff_guitar_voice = normalize_guitar_voice(resolved_song_hints.get("guitar_voice", guitar_voice))
    eff_split_stereo_opt = (
        bool(split_stereo_stems)
        if split_stereo_stems is not None
        else bool(resolved_song_hints.get("split_stereo_stems", False))
    )
    orchestral_drums = bool(orchestral_drums or resolved_song_hints.get("orchestral_drums", False))
    ensemble_mode = bool(ensemble_mode or resolved_song_hints.get("ensemble_mode", False))
    eff_group_play_drums = (
        bool(group_play_drums)
        if group_play_drums is not None
        else bool(resolved_song_hints.get("group_play_drums", False) or ensemble_mode)
    )
    choral_harmonies = bool(
        choral_harmonies or orchestral_drums or ensemble_mode or resolved_song_hints.get("choral_harmonies", False)
    )
    canonical_audio_stem_dir = str(audio_stem_dir or "").strip() or stem_dir
    ensemble_meta: dict[str, Any] = {}
    ensemble_disable_transkun = False
    if ensemble_mode:
        from ensemble_routing.stem_router import prepare_ensemble_analysis_stems

        _emit_stage(
            24,
            "Routing Orchestral / Ensemble Stems…",
            f"Building non-traditional Guitar/Bass/Keys analysis stems for '{song_id}'",
        )
        stem_dir, ensemble_meta = prepare_ensemble_analysis_stems(
            canonical_audio_stem_dir,
            force_rebuild=bool(reseparate or no_cache_override),
        )
        if not orchestral_drums and bool(ensemble_meta.get("use_orchestral_drums", False)):
            orchestral_drums = True
        if (
            drums_dial is None
            and "DRUMS" not in set(resolved_song_hints.get("explicit_dials", []))
            and ensemble_meta.get("drums_dial_eff")
        ):
            drums_dial = int(ensemble_meta["drums_dial_eff"])
            resolved_song_hints["drums_dial"] = drums_dial
        if not bool(ensemble_meta.get("use_transkun", True)):
            ensemble_disable_transkun = True
        auto_skip_empty = False
        # Isolate Ensemble Mode beat grid & drums cache from standard rock-mode cache
        if grid_npz.endswith("_beat_grid.npz") and not grid_npz.endswith("_ensemble_beat_grid.npz"):
            grid_npz = grid_npz[: -len("_beat_grid.npz")] + "_ensemble_beat_grid.npz"
        elif not grid_npz.endswith("_ensemble_beat_grid.npz"):
            grid_npz = os.path.splitext(grid_npz)[0] + "_ensemble_beat_grid.npz"
        print(
            f"  [EnsembleMode] source={ensemble_meta.get('source_mode')} | "
            f"drum_mode={ensemble_meta.get('drum_mode')} (orch={orchestral_drums}, gp_drums={eff_group_play_drums}, dial={drums_dial}) | "
            f"transkun={not ensemble_disable_transkun} | trust_lrc={ensemble_meta.get('trust_lrc')}",
            flush=True,
        )
    if job is not None and job.vocals is True and not no_vocals:
        effective_no_vocals = False
    else:
        effective_no_vocals = bool(no_vocals or (resolved_song_hints.get("vocals") is False))

    # Fast reuse of an already-compiled Output/<song> package when stems, lyrics, and DSP modules are unchanged
    allow_fast_reuse = not (
        force_stage2
        or force_reencode_ogg
        or refresh_drums
        or vocals_only
        or no_cache_override
    )
    from tempo_and_drums import (
        BEAT_GRID_VERSION,
        DRUM_ENGINE_VERSION,
        is_cached_beat_grid_current,
    )

    _manifest_modules = (
        "7br.py",
        "autocharter.py",
        "charting_rules_and_profiles.py",
        "human_feel_coach.py",
        "tempo_and_drums.py",
        "guitar_charter.py",
        "bass_charter.py",
        "guitar_and_bass.py",
        "keys_and_synths.py",
        "difficulty_reducer.py",
        "fetch_instruments.py",
        "fetch_lyrics.py",
        "vocals_and_harmonies.py",
        "package_song.py",
        "auditor.py",
        "scoreboard_reporter.py",
        "stitch_album.py",
        os.path.join("ensemble_routing", "__init__.py"),
        os.path.join("ensemble_routing", "stem_router.py"),
        os.path.join("ensemble_routing", "drum_assist.py"),
    )
    _module_hashes = {
        m_fn: _file_sha256_short(os.path.join(ROOT_DIR, m_fn))
        for m_fn in _manifest_modules
        if os.path.isfile(os.path.join(ROOT_DIR, m_fn))
    }
    _resolved_lyric_hash = _file_sha256_short(lyrics_path) if lyrics_path else ""
    _discovered_lyr_path: str | None = None
    _discovered_lyr_checked = False
    if not _resolved_lyric_hash and not effective_no_vocals:
        _discovered_lyr_checked = True
        try:
            from vocals_and_harmonies import discover_lyrics_file_or_tags as _disc_lyr

            _ex_l_p, _ = _disc_lyr(
                stem_dir=stem_dir,
                song_title=str(song_title),
                song_id=song_id,
                audio_path=song_entry.get("audio_path"),
                album_dir=song_entry.get("album_dir"),
            )
            if _ex_l_p and os.path.isfile(_ex_l_p):
                _discovered_lyr_path = _ex_l_p
                _resolved_lyric_hash = _file_sha256_short(_ex_l_p)
        except Exception:
            _resolved_lyric_hash = ""

    eff_df_gtr_mode = str(
        deformer_guitar_mode
        or os.environ.get("AUTOCHARTER_DEFORMER_GUITAR_MODE", "smart_handoff")
        or "smart_handoff"
    ).strip().lower()
    if eff_df_gtr_mode not in ("smart_handoff", "dual", "combined"):
        eff_df_gtr_mode = "smart_handoff"
    _on_disk_stem_mode = ""
    if os.path.isfile(os.path.join(stem_dir, ".stem_mode")):
        try:
            with open(os.path.join(stem_dir, ".stem_mode"), "r", encoding="utf-8") as _sm_f:
                _on_disk_stem_mode = _sm_f.read().strip()
        except OSError:
            _on_disk_stem_mode = ""

    cur_build_opts = {
        "pipeline_version": eff_version,
        "target": out_target,
        "drum_engine_version": DRUM_ENGINE_VERSION,
        "beat_grid_version": BEAT_GRID_VERSION,
        "module_hashes": _module_hashes,
        "hints_hash": _file_sha256_short(os.path.join(ROOT_DIR, "chart_hints.json")),
        "custom_hints_hash": _file_sha256_short(os.path.join(eff_hints_input_dir, "chart_hints.json")) if eff_hints_input_dir else "",
        "lyrics_hash": _resolved_lyric_hash,
        "genre_key": str(genre_key),
        "instruments": sorted(str(x).strip().lower() for x in instruments if str(x).strip()),
        "auto_skip_empty": bool(auto_skip_empty),
        "intensity": str(intensity),
        "stem_mode": str(stem_mode),
        "on_disk_stem_mode": _on_disk_stem_mode,
        "deformer_guitar_mode": eff_df_gtr_mode,
        "ai_mode": str(ai_mode),
        "force_keys": bool(force_keys),
        "no_keys": bool(no_keys),
        "no_vocals": bool(effective_no_vocals),
        "no_bass_drought_companion": bool(no_bass_drought_companion),
        "bass_companion_mode": str(bass_companion_mode or "off"),
        "rhythm_track": bool(rhythm_track),
        "use_whisper": bool(use_whisper),
        "lyrics_path": os.path.abspath(lyrics_path) if lyrics_path else "",
        "profile": str(profile or ""),
        "guitar_voice": str(eff_guitar_voice),
        "split_stereo_stems": bool(eff_split_stereo_opt),
        "mute_keys_audio": bool(mute_keys_audio),
        "parts_override": str(parts_override or ""),
        "is_benchmark": bool(bench_idx),
        "guitar_dial": int(resolved_song_hints.get("guitar_dial", 5)),
        "bass_dial": int(resolved_song_hints.get("bass_dial", 5)),
        "drums_dial": int(resolved_song_hints.get("drums_dial", 5)),
        "keys_dial": int(resolved_song_hints.get("keys_dial", 5)),
        "pro_keys_dial": int(resolved_song_hints.get("pro_keys_dial", 5)),
        "explicit_dials": sorted(resolved_song_hints.get("explicit_dials", [])),
        "auto_polish": bool(auto_polish),
        "auto_dial": bool(auto_dial),
        "orchestral_drums": bool(orchestral_drums),
        "choral_harmonies": bool(choral_harmonies or orchestral_drums),
        "ensemble_mode": bool(ensemble_mode),
        "group_play_drums": bool(eff_group_play_drums),
        "job_routing": (
            {
                "guitar": getattr(job, "guitar", "auto"),
                "drums": getattr(job, "drums", "auto"),
                "bass": getattr(job, "bass", "auto"),
                "keys": getattr(job, "keys", "auto"),
                "vocals": getattr(job, "vocals", "auto"),
                "guitar_merge_other": bool(getattr(job, "guitar_merge_other", False)),
                "synth_to_guitar": bool(getattr(job, "synth_to_guitar", False)),
                "lyrics_guard": str(getattr(job, "lyrics_guard", "default") or "default"),
            }
            if job is not None
            else None
        ),
        "chart_hints": {
            k: v for k, v in resolved_song_hints.items() if k not in ("matched_patterns", "has_manual_hint")
        },
    }

    if allow_fast_reuse:
        cand_pkg_dir = (
            out_dir
            if eff_explicit_out
            else _find_latest_packaged_output_for_song(song_id, base_out_folder)
        )
        if (
            cand_pkg_dir
            and os.path.isfile(os.path.join(cand_pkg_dir, "notes.mid"))
            and os.path.isfile(os.path.join(cand_pkg_dir, "audit_report.txt"))
            and os.path.isfile(os.path.join(cand_pkg_dir, "song.ogg"))
        ):
            import json
            import re
            import shutil
            import pytakt as pt
            import soundfile as sf
            from package_song import write_song_ini

            cand_mid = os.path.join(cand_pkg_dir, "notes.mid")
            mid_mtime = os.path.getmtime(cand_mid)
            dep_paths = [os.path.join(ROOT_DIR, m_fn) for m_fn in _manifest_modules]
            dep_paths.append(os.path.join(ROOT_DIR, "chart_hints.json"))
            if eff_hints_input_dir:
                dep_paths.append(os.path.join(eff_hints_input_dir, "chart_hints.json"))
            for s_fn in (
                "drums.wav",
                "bass.wav",
                "guitar.wav",
                "vocals.wav",
                "piano.wav",
                "other.wav",
                "vocals_lead.wav",
                "vocals_backing.wav",
                "e_guitar.wav",
                "ac_guitar.wav",
                "piano_acoustic.wav",
                "keys_synth.wav",
                "wind.wav",
                "strings.wav",
                "pitched_perc.wav",
                "sitar.wav",
                "sfx.wav",
                "lead_guitar.wav",
                "rhythm_guitar.wav",
                "_adtof_drums.mid",
                "_drumscript_drums.mid",
                "drums.mid",
                "_transkun_piano.mid",
                "piano.mid",
            ):
                dep_paths.append(os.path.join(stem_dir, s_fn))
            if canonical_audio_stem_dir and os.path.abspath(canonical_audio_stem_dir) != os.path.abspath(stem_dir):
                dep_paths.append(os.path.join(canonical_audio_stem_dir, "sfx.wav"))
            if os.path.isfile(grid_npz):
                dep_paths.append(grid_npz)
            if lyrics_path and os.path.isfile(lyrics_path):
                dep_paths.append(lyrics_path)
            elif _discovered_lyr_path and os.path.isfile(_discovered_lyr_path):
                dep_paths.append(_discovered_lyr_path)
            elif not _discovered_lyr_checked:
                try:
                    from vocals_and_harmonies import discover_lyrics_file_or_tags

                    ex_lyr, _ = discover_lyrics_file_or_tags(
                        stem_dir=stem_dir,
                        song_title=str(song_title),
                        song_id=song_id,
                        audio_path=song_entry.get("audio_path"),
                        album_dir=song_entry.get("album_dir"),
                    )
                    _discovered_lyr_checked = True
                    if ex_lyr and os.path.isfile(ex_lyr):
                        _discovered_lyr_path = ex_lyr
                        dep_paths.append(ex_lyr)
                except Exception:
                    pass

            latest_dep = max((os.path.getmtime(dp) for dp in dep_paths if os.path.isfile(dp)), default=0.0)
            rep_txt = ""
            stage3_part = ""
            sc_cached = None
            active_trks: set[str] = set()
            opts_match = False
            if mid_mtime >= latest_dep:
                with open(
                    os.path.join(cand_pkg_dir, "audit_report.txt"), "r", encoding="utf-8", errors="replace"
                ) as _rf_rep:
                    rep_txt = _rf_rep.read()
                stage3_part = rep_txt.split("1. Loading beat grid")[0].strip()
                sc_cached = pt.readsmf(cand_mid)
                active_trks = {
                    str(getattr(ev, "value", "")).strip()
                    for ev in sc_cached.stream()
                    if getattr(ev, "mtype", None) == pt.M_TRACKNAME
                }
                manifest_p = os.path.join(cand_pkg_dir, ".build_manifest.json")
                has_polish_files = (
                    os.path.isfile(os.path.join(cand_pkg_dir, ".polish_summary.json"))
                    and os.path.isfile(os.path.join(cand_pkg_dir, "CHARTER_NOTES.md"))
                ) if auto_polish else True
                if os.path.isfile(manifest_p) and has_polish_files:
                    try:
                        with open(manifest_p, "r", encoding="utf-8") as _mf_prev:
                            prev_opts = json.load(_mf_prev)
                        opts_match = prev_opts == cur_build_opts
                    except Exception:
                        opts_match = False
                else:
                    opts_match = False

            if mid_mtime >= latest_dep and opts_match and sc_cached is not None:
                print(
                    f"\n--- Fast Reuse: '{song_id}' unchanged since '{os.path.basename(cand_pkg_dir)}' ---",
                    flush=True,
                )
                has_keys_trk = "PART KEYS" in active_trks
                if os.path.abspath(cand_pkg_dir) != os.path.abspath(out_dir):
                    shutil.copy2(cand_mid, midi_out)
                    for fn_asset in os.listdir(cand_pkg_dir):
                        if fn_asset.lower().endswith((".ogg", ".png")) or fn_asset in (
                            ".build_manifest.json",
                            ".ogg_manifest.json",
                            ".polish_summary.json",
                            "_resolved_chart_hints.json",
                            "CHARTER_NOTES.md",
                            "audit_report.txt",
                        ):
                            if effective_no_vocals and fn_asset.lower() == "vocals.ogg":
                                continue
                            if not has_keys_trk and fn_asset.lower() == "keys.ogg":
                                continue
                            src_a = os.path.join(cand_pkg_dir, fn_asset)
                            dst_a = os.path.join(out_dir, fn_asset)
                            if fn_asset in (
                                ".build_manifest.json",
                                ".ogg_manifest.json",
                                ".polish_summary.json",
                                "_resolved_chart_hints.json",
                                "CHARTER_NOTES.md",
                                "audit_report.txt",
                            ):
                                shutil.copy2(src_a, dst_a)
                                continue
                            try:
                                if os.path.exists(dst_a):
                                    os.remove(dst_a)
                                os.link(src_a, dst_a)
                            except Exception:
                                shutil.copy2(src_a, dst_a)
                if effective_no_vocals:
                    stale_v_ogg = os.path.join(out_dir, "vocals.ogg")
                    if os.path.exists(stale_v_ogg):
                        try:
                            os.remove(stale_v_ogg)
                        except Exception:
                            pass
                if not has_keys_trk:
                    stale_k_ogg = os.path.join(out_dir, "keys.ogg")
                    if os.path.exists(stale_k_ogg):
                        try:
                            os.remove(stale_k_ogg)
                        except Exception:
                            pass
                try:
                    _atomic_write_json(os.path.join(out_dir, ".build_manifest.json"), cur_build_opts)
                except Exception:
                    pass

                global_bpm = 120.0
                bt_times = None
                bt_ticks = None
                if os.path.isfile(grid_npz):
                    try:
                        import numpy as np

                        with np.load(grid_npz) as g_npz:
                            global_bpm = float(g_npz["global_bpm"])
                            bt_times = np.array(g_npz["beat_times"], copy=True)
                            bt_ticks = np.array(g_npz["beat_ticks"], copy=True)
                    except Exception:
                        pass

                stage4_part = ""
                if "1. Loading beat grid" in rep_txt:
                    rem_p = "1. Loading beat grid" + rep_txt.split("1. Loading beat grid", 1)[1]
                    stage4_part = rem_p.split("Auditing ")[0].strip()

                gem_counts = {}
                in_gb = False
                for raw_l in stage3_part.splitlines():
                    ln = raw_l.strip()
                    if ln.startswith("PART GUITAR"):
                        in_gb = True
                        continue
                    elif ln.startswith(("PART ", "Transcribing ", "Loaded cached", "Wrote ")):
                        in_gb = False
                    if in_gb:
                        for dk in ("Expert", "Hard", "Medium", "Easy"):
                            if dk in ln:
                                m_g = re.search(rf"{dk}.*?(\d+)\s+gems", ln)
                                if m_g:
                                    gem_counts[dk] = int(m_g.group(1))

                ref_len_wav = next(
                    (
                        os.path.join(stem_dir, cand_w)
                        for cand_w in ("drums.wav", "other.wav", "guitar.wav", "piano.wav", "bass.wav", "vocals.wav")
                        if os.path.isfile(os.path.join(stem_dir, cand_w))
                    ),
                    mix_wav,
                )
                song_len_ms = (
                    int(round(float(sf.info(ref_len_wav).duration) * 1000.0))
                    if (ref_len_wav and os.path.isfile(ref_len_wav))
                    else 0
                )
                prev_ini = os.path.join(cand_pkg_dir, "song.ini")
                if os.path.isfile(prev_ini):
                    with open(prev_ini, "r", encoding="utf-8", errors="replace") as p_if:
                        m_sl = re.search(r"song_length\s*=\s*(\d+)", p_if.read())
                    if m_sl:
                        song_len_ms = max(song_len_ms, int(m_sl.group(1)))

                write_song_ini(
                    out_dir=out_dir,
                    song_length_ms=song_len_ms,
                    name=str(song_title),
                    artist=str(song_artist),
                    album=str(song_album),
                    genre=str(song_genre),
                    year=str(song_year),
                    active_tracks=active_trks,
                    timestamp=timestamp_str,
                    tag=final_tag,
                    bpm=global_bpm,
                    gem_counts=gem_counts,
                    album_track=song_track_num,
                    playlist="7-Bit Rocker Benchmark" if bench_idx else "",
                    playlist_track=str(int(bench_idx)) if bench_idx else None,
                    chart_score=sc_cached,
                    beat_times=bt_times,
                    beat_ticks=bt_ticks,
                    version_label=eff_version,
                    target=out_target,
                )

                if keep_versions and not eff_explicit_out:
                    keep_n = 2 if keep_versions is True else max(1, int(keep_versions))
                    try:
                        prune_old_song_outputs(
                            OUTPUT_ROOT,
                            song_id=out_base_unversioned,
                            keep_versions=keep_n,
                            dry_run=False,
                            organize_buckets=True,
                        )
                    except Exception:
                        pass

                if is_audit:
                    import auditor

                    _emit_stage(94, "Auditing Playability & CARV Rules…", f"Validating '{song_id}' ({out_target})")
                    aud_rc, aud_out, aud_err = _exec_stage(
                        stage_label="Stage 5 Audit (Fast Reuse)",
                        stage_main=auditor.main,
                        script_name="auditor.py",
                        stage_args=[midi_out, "--target", out_target],
                        capture=True,
                        check=False,
                        timeout=180,
                    )
                    print(aud_out)
                    if aud_err:
                        print(aud_err, file=sys.stderr, flush=True)
                    if skip_scoreboard_record:
                        combined_rep = "\n\n".join(
                            p for p in (stage3_part.strip(), stage4_part.strip(), aud_out.strip()) if p
                        ) + "\n"
                        _atomic_write_text(os.path.join(out_dir, "audit_report.txt"), combined_rep)
                    else:
                        rec_row = record_audit_benchmark(
                            song_id=song_id,
                            genre_key=genre_key,
                            global_bpm=global_bpm,
                            timestamp_str=timestamp_str,
                            final_tag=final_tag,
                            out_dir=out_dir,
                            stage3_stdout=stage3_part,
                            audit_stdout=aud_out,
                            gem_counts=gem_counts,
                            stage4_stdout=stage4_part,
                            bench_prefix=bench_prefix,
                            playtest_mode=bool(playtest_mode or not bench_prefix),
                            defer_shared_writes=(_deferred_audit_rows is not None),
                        )
                        if _deferred_audit_rows is not None and rec_row is not None:
                            _deferred_audit_rows.append(rec_row)
                    return bool(aud_rc == 0 and "Audit passed." in aud_out)
                return True
    _expected_grid_dur: float | None = None
    try:
        import soundfile as _sf_dur

        _dur_src = os.path.join(stem_dir, "drums.wav") if os.path.isfile(os.path.join(stem_dir, "drums.wav")) else mix_wav
        if _dur_src and os.path.isfile(_dur_src):
            _expected_grid_dur = float(_sf_dur.info(_dur_src).duration)
    except Exception:
        _expected_grid_dur = None

    ran_stage2_just_now = False
    if force_stage2 or not is_cached_beat_grid_current(
        grid_npz,
        expected_duration_sec=_expected_grid_dur,
        stem_dir=stem_dir,
        group_play_drums=bool(eff_group_play_drums),
    ):
        import tempo_and_drums

        _emit_stage(34, "Analyzing Tempo, Meter & Pro Drums…", f"Extracting causal beat grid and drum kit for '{song_id}'")
        print(f"\n--- Stage 2: Extracting Beat Grid for '{song_id}' ---", flush=True)
        args_stage2 = [
            "--stem-dir",
            stem_dir,
            "--mix-wav",
            mix_wav,
            "--grid-out",
            grid_npz,
            "--title",
            song_id,
        ]
        if int(resolved_song_hints.get("drums_dial", 5)) != 5:
            args_stage2.extend(["--drums-dial", str(int(resolved_song_hints["drums_dial"]))])
        if orchestral_drums:
            args_stage2.append("--orchestral-drums")
        if eff_group_play_drums:
            args_stage2.append("--group-play-drums")
        _exec_stage(
            stage_label="Stage 2 Beat Grid & Drums",
            stage_main=tempo_and_drums.main,
            script_name="tempo_and_drums.py",
            stage_args=args_stage2,
            capture=False,
            check=True,
            timeout=600,
        )
        ran_stage2_just_now = True

    import numpy as np
    import re
    import json
    import shutil

    global_bpm = 120.0
    if os.path.exists(grid_npz):
        try:
            with np.load(grid_npz) as grid_data:
                global_bpm = float(grid_data["global_bpm"])
        except Exception:
            pass

    gem_counts = {}
    stage3_stdout_str = ""

    eff_lyrics_guard = str(
        resolved_song_hints.get("lyrics_guard")
        or (
            getattr(job, "lyrics_guard", "")
            if (job is not None and str(getattr(job, "lyrics_guard", "default") or "default").lower() != "default")
            else ""
        )
        or ("trust_lrc" if ensemble_meta.get("trust_lrc") else "")
        or ""
    ).strip()

    if not effective_no_vocals and not lyrics_path:
        try:
            existing_lyr = _discovered_lyr_path
            if not _discovered_lyr_checked:
                from vocals_and_harmonies import discover_lyrics_file_or_tags

                existing_lyr, _ = discover_lyrics_file_or_tags(
                    stem_dir=stem_dir,
                    song_title=str(song_title),
                    song_id=song_id,
                    audio_path=song_entry.get("audio_path"),
                    album_dir=song_entry.get("album_dir"),
                )
                _discovered_lyr_checked = True
                _discovered_lyr_path = existing_lyr
            lrclib_marker = os.path.join(stem_dir, ".lrclib_checked")
            if not existing_lyr and not os.path.exists(lrclib_marker):
                from fetch_lyrics import fetch_and_save_for_song

                lr_res = fetch_and_save_for_song(song_entry, overwrite=False, known_metadata=known)
                if not (isinstance(lr_res, dict) and lr_res.get("network_error")):
                    with open(lrclib_marker, "w", encoding="utf-8") as f:
                        f.write("1\n")
                from vocals_and_harmonies import discover_lyrics_file_or_tags as _disc_after

                post_lyr, _ = _disc_after(
                    stem_dir=stem_dir,
                    song_title=str(song_title),
                    song_id=song_id,
                    audio_path=song_entry.get("audio_path"),
                    album_dir=song_entry.get("album_dir"),
                )
                if post_lyr and os.path.isfile(post_lyr):
                    cur_build_opts["lyrics_hash"] = _file_sha256_short(post_lyr)
        except Exception:
            pass

    if prev_pkg_dir and os.path.isfile(os.path.join(prev_pkg_dir, "notes.mid")):
        prev_mid = os.path.join(prev_pkg_dir, "notes.mid")
        if os.path.abspath(prev_mid) != os.path.abspath(midi_out):
            shutil.copy2(prev_mid, midi_out)
        prev_rep = os.path.join(prev_pkg_dir, "audit_report.txt")
        if os.path.isfile(prev_rep):
            with open(prev_rep, "r", encoding="utf-8", errors="replace") as rf:
                rep_txt = rf.read()
            stage3_stdout_str = rep_txt.split("1. Loading beat grid")[0].strip()
        if not stage3_stdout_str:
            stage3_stdout_str = (
                f"Loaded beat anchors | Global BPM: {global_bpm:.2f} | Genre Preset: {genre_key} | AI Mode: False"
            )
        print(
            f"\n--- Stage 3: Reusing instrumental tracks from '{prev_pkg_dir}' (--vocals-only) ---",
            flush=True,
        )
    else:
        import guitar_and_bass

        inst_arg = ",".join(instruments)
        args_stage3 = [
            "--stem-dir",
            stem_dir,
            "--mix-wav",
            mix_wav,
            "--grid-out",
            grid_npz,
            "--midi-out",
            midi_out,
            "--title",
            song_id,
            "--artist",
            str(song_artist),
            "--genre",
            stage3_genre_arg,
            "--instruments",
            inst_arg,
            "--intensity",
            intensity,
            "--ai-mode",
            ai_mode,
            "--target",
            out_target,
        ]
        if not auto_skip_empty:
            args_stage3.append("--no-auto-skip-empty")
        if force_keys:
            args_stage3.append("--force-keys")
        if no_keys or (job is not None and job.keys in (False, "disabled")):
            args_stage3.append("--no-keys")
        elif job is not None and str(job.keys or "").strip().lower() in ("two_handed_boost", "synth_lead"):
            args_stage3.extend(["--keys-mode", str(job.keys).strip().lower()])
        if job is not None:
            if job.guitar in (False, "disabled"):
                args_stage3.append("--no-guitar")
            if job.drums in (False, "disabled"):
                args_stage3.append("--no-drums")
            jb_val = job.bass
            if jb_val is False or str(jb_val or "").strip().lower() == "disabled":
                args_stage3.extend(["--bass-mode", "disabled"])
            elif str(jb_val or "").strip().lower() in ("standard", "rhythm_split"):
                args_stage3.extend(["--bass-mode", str(jb_val).strip().lower()])
            if bool(getattr(job, "guitar_merge_other", False)):
                args_stage3.append("--guitar-merge-other")
            if bool(getattr(job, "synth_to_guitar", False)):
                args_stage3.append("--synth-to-guitar")
        if profile:
            args_stage3.extend(["--profile", str(profile)])
        if eff_guitar_voice != "auto":
            args_stage3.extend(["--guitar-voice", str(eff_guitar_voice)])
        if parts_override:
            args_stage3.extend(["--parts", str(parts_override)])
        elif not instruments and not effective_no_vocals:
            args_stage3.extend(["--parts", "vocals"])
        if eff_hints_input_dir:
            args_stage3.extend(["--input-dir", str(eff_hints_input_dir)])
        if refresh_drums and not ran_stage2_just_now:
            args_stage3.append("--refresh-drums")
        if no_bass_drought_companion:
            args_stage3.append("--no-bass-drought-companion")
        eff_bcm = str(bass_companion_mode or "off").strip().lower()
        if eff_bcm != "off":
            args_stage3.extend(["--bass-companion-mode", eff_bcm])
        if rhythm_track:
            args_stage3.append("--rhythm-track")
        if eff_df_gtr_mode != "smart_handoff":
            args_stage3.extend(["--deformer-guitar-mode", eff_df_gtr_mode])
        if ensemble_disable_transkun:
            args_stage3.append("--disable-transkun")
        if dial is not None:
            args_stage3.extend(["--dial", str(int(dial))])
        if guitar_dial is not None:
            args_stage3.extend(["--guitar-dial", str(int(guitar_dial))])
        if bass_dial is not None:
            args_stage3.extend(["--bass-dial", str(int(bass_dial))])
        if drums_dial is not None:
            args_stage3.extend(["--drums-dial", str(int(drums_dial))])
        if keys_dial is not None:
            args_stage3.extend(["--keys-dial", str(int(keys_dial))])
        if pro_keys_dial is not None:
            args_stage3.extend(["--pro-keys-dial", str(int(pro_keys_dial))])
        if auto_polish:
            args_stage3.append("--auto-polish")
        else:
            args_stage3.append("--no-auto-polish")
        if auto_dial:
            args_stage3.append("--auto-dial")
        if orchestral_drums:
            args_stage3.append("--orchestral-drums")
        if eff_group_play_drums:
            args_stage3.append("--group-play-drums")
        if bench_idx:
            args_stage3.append("--benchmark")

        _vox_worker_thread: threading.Thread | None = None
        _vox_worker_box: dict[str, Any] = {}
        if (
            not effective_no_vocals
            and stem_dir
            and os.path.isdir(stem_dir)
            and os.path.isfile(grid_npz)
            and os.environ.get("AUTOCHARTER_SUBPROCESS_STAGES", "0").strip() != "1"
            and os.environ.get("AUTOCHARTER_PARALLEL_VOCALS", "1").strip() != "0"
        ):
            try:
                import librosa as _lb_warm
                import package_song as _pkg_vox
                from human_feel_coach import song_audio_cache_scope as _vox_cache_scope
                from tempo_and_drums import load_beat_grid_meter as _load_bg_meter
                from vocals_and_harmonies import (
                    _import_torch_and_torchaudio as _warm_torch_vox,
                    build_vocals_and_harmonies_tracks as _build_vox_bg,
                )

                # Pre-warm lazy submodules on main thread so concurrent Stage 3 + Stage 5 never race on sys.modules
                _ = (_lb_warm.cqt, _lb_warm.pyin, _lb_warm.feature.rms, _lb_warm.onset.onset_strength)
                try:
                    _warm_torch_vox(need_torchaudio=True)
                except Exception:
                    pass

                with np.load(grid_npz) as _g_v:
                    _bt_v_raw = np.array(_g_v["beat_times"], copy=True)
                    _btk_v_raw = np.array(_g_v["beat_ticks"], copy=True)
                _meter_v = _load_bg_meter(grid_npz)
                _bpb_v = int(_meter_v.get("beats_per_bar", 4) or 4)
                _bt_v_ext, _btk_v_ext, _ = _pkg_vox.extend_stage4_beat_grid_to_stems(
                    beat_times=_bt_v_raw,
                    beat_ticks=_btk_v_raw,
                    stem_dir=stem_dir,
                    global_bpm=global_bpm,
                    beats_per_bar=_bpb_v,
                )
                _eff_choral_v = bool(choral_harmonies or orchestral_drums)
                _vox_key_bg = _pkg_vox.make_precomputed_vocals_key(
                    stem_dir=stem_dir,
                    beat_times_len=len(_bt_v_ext),
                    last_beat_tick=int(_btk_v_ext[-1]) if len(_btk_v_ext) > 0 else 0,
                    global_bpm=global_bpm,
                    song_title=str(song_title),
                    force_instrumental=False,
                    use_whisper=bool(use_whisper),
                    lyrics_path=lyrics_path or None,
                    audio_path=song_entry.get("audio_path") or None,
                    album_dir=song_entry.get("album_dir") or None,
                    song_id=song_id,
                    lyrics_guard=eff_lyrics_guard,
                    choral_harmonies=_eff_choral_v,
                )

                def _run_vocals_concurrently() -> None:
                    v_out_b = io.StringIO()
                    v_err_b = io.StringIO()
                    try:
                        with _vox_cache_scope(), _capture_thread_streams(v_out_b, v_err_b):
                            v_trks, v_sum = _build_vox_bg(
                                stem_dir=stem_dir,
                                beat_times=_bt_v_ext,
                                beat_ticks=_btk_v_ext,
                                global_bpm=global_bpm,
                                song_title=str(song_title),
                                start_track_num=100,
                                force_instrumental=False,
                                use_whisper=bool(use_whisper),
                                lyrics_path=lyrics_path or None,
                                audio_path=song_entry.get("audio_path") or None,
                                album_dir=song_entry.get("album_dir") or None,
                                song_id=song_id,
                                lyrics_guard=eff_lyrics_guard,
                                choral_harmonies=_eff_choral_v,
                            )
                        _vox_worker_box["ok"] = True
                        _vox_worker_box["key"] = _vox_key_bg
                        _vox_worker_box["tracks"] = v_trks
                        _vox_worker_box["summary"] = v_sum
                        _vox_worker_box["stdout"] = v_out_b.getvalue()
                    except Exception as _v_exc:
                        _vox_worker_box["ok"] = False
                        _vox_worker_box["error"] = _v_exc

                _vox_worker_thread = threading.Thread(
                    target=_run_vocals_concurrently,
                    name=f"7br-stage5-vocals-{song_id[:24]}",
                    daemon=True,
                )
                _vox_worker_thread.start()
            except Exception:
                _vox_worker_thread = None

        _emit_stage(
            56,
            "Mapping Guitar, Bass, Keys & Vocals…",
            f"Solving 5-lane Viterbi paths, Auto-Dial & parallel vocals ({inst_arg})",
        )
        print(
            f"\n--- Stage 3: Compiling Chart for '{song_id}' (Genre={genre_key}, Instruments={inst_arg}, Intensity={intensity}, AIMode={ai_mode}) ---",
            flush=True,
        )
        try:
            _rc3, stage3_stdout_str, stage3_stderr_str = _exec_stage(
                stage_label="Stage 3 Compile Chart",
                stage_main=guitar_and_bass.main,
                script_name="guitar_and_bass.py",
                stage_args=args_stage3,
                capture=True,
                check=True,
                timeout=600,
            )
        finally:
            if _vox_worker_thread is not None:
                _vox_worker_thread.join(timeout=300.0)
        if _vox_worker_box.get("ok"):
            import package_song as _pkg_stash

            _pkg_stash.stash_precomputed_vocals(
                _vox_worker_box["key"],
                _vox_worker_box["tracks"],
                _vox_worker_box["summary"],
                _vox_worker_box.get("stdout", ""),
            )
        print(stage3_stdout_str)
        if stage3_stderr_str:
            print(stage3_stderr_str, file=sys.stderr, flush=True)

    # Parse multiline PART GUITAR block from stage 3 output
    in_guitar_block = False
    for raw_line in stage3_stdout_str.splitlines():
        line = raw_line.strip()
        if line.startswith("PART GUITAR"):
            in_guitar_block = True
            continue
        elif line.startswith("PART ") or line.startswith("Transcribing ") or line.startswith("Loaded cached") or line.startswith("Wrote "):
            in_guitar_block = False
        if in_guitar_block:
            for diff_key in ("Expert", "Hard", "Medium", "Easy"):
                if diff_key in line:
                    m = re.search(rf"{diff_key}.*?(\d+)\s+gems", line)
                    if m:
                        gem_counts[diff_key] = int(m.group(1))

    _emit_stage(
        80,
        "Encoding Audio & Aligning Vocals…",
        f"Writing multi-track .ogg stems, song.ini & vocals for '{song_id}'",
    )
    print(f"\n--- Stage 4: Packaging Clone Hero / YARG Folder for '{song_id}' ---", flush=True)
    import package_song

    args_stage4 = [
        "--stem-dir",
        stem_dir,
        "--grid-out",
        grid_npz,
        "--midi-in",
        midi_out,
        "--out-dir",
        out_dir,
        "--name",
        str(song_title),
        "--artist",
        str(song_artist),
        "--album",
        str(song_album),
        "--genre",
        str(song_genre),
        "--year",
        str(song_year),
        "--timestamp",
        timestamp_str,
        "--tag",
        final_tag,
        "--bpm",
        str(global_bpm),
        "--gem-counts",
        json.dumps(gem_counts),
        "--song-id",
        song_id,
        "--ogg-threads",
        str(max(1, int(ogg_threads))),
        "--target",
        out_target,
    ]
    if song_track_num is not None:
        args_stage4.extend(["--album-track", str(song_track_num)])
    if bench_idx:
        args_stage4.extend(["--playlist", "7-Bit Rocker Benchmark", "--playlist-track", str(int(bench_idx))])
    if song_entry.get("audio_path"):
        args_stage4.extend(["--audio-path", str(song_entry["audio_path"])])
    if song_entry.get("album_dir"):
        args_stage4.extend(["--album-dir", str(song_entry["album_dir"])])
    if lyrics_path:
        args_stage4.extend(["--lyrics", str(lyrics_path)])
    if effective_no_vocals:
        args_stage4.append("--instrumental")
    if mute_keys_audio or resolved_song_hints.get("mute_keys_audio") is True:
        args_stage4.append("--mute-keys-audio")
    if use_whisper:
        args_stage4.append("--whisper")
    if force_reencode_ogg:
        args_stage4.append("--reencode-audio")
    if eff_lyrics_guard:
        args_stage4.extend(["--lyrics-guard", eff_lyrics_guard])
    if eff_version != PIPELINE_VERSION:
        args_stage4.extend(["--version-label", eff_version])
    if eff_explicit_out:
        args_stage4.append("--exact-out-dir")
    if orchestral_drums:
        args_stage4.append("--orchestral-drums")
    if choral_harmonies or orchestral_drums:
        args_stage4.append("--choral-harmonies")
    if canonical_audio_stem_dir and os.path.abspath(canonical_audio_stem_dir) != os.path.abspath(stem_dir):
        args_stage4.extend(["--audio-stem-dir", canonical_audio_stem_dir])

    _rc4, stage4_stdout_str, stage4_stderr_str = _exec_stage(
        stage_label="Stage 4 Package Song",
        stage_main=package_song.main,
        script_name="package_song.py",
        stage_args=args_stage4,
        capture=True,
        check=True,
        timeout=600,
    )
    print(stage4_stdout_str)
    if stage4_stderr_str:
        print(stage4_stderr_str, file=sys.stderr, flush=True)
    # Do not poison `.build_manifest.json` during `--vocals-only` (which skipped Stage 3 compilation)
    if not vocals_only:
        try:
            _atomic_write_json(os.path.join(out_dir, ".build_manifest.json"), cur_build_opts)
        except Exception:
            pass

    if keep_versions and not eff_explicit_out:
        keep_n = 2 if keep_versions is True else max(1, int(keep_versions))
        try:
            prune_old_song_outputs(
                OUTPUT_ROOT,
                song_id=out_base_unversioned,
                keep_versions=keep_n,
                dry_run=False,
                organize_buckets=True,
            )
        except Exception:
            pass

    if is_audit:
        import auditor

        _emit_stage(94, "Auditing Playability & CARV Rules…", f"Validating '{song_id}' ({out_target})")
        print(f"\n--- Auditing '{song_id}' (target={out_target}) ---", flush=True)
        aud_rc, aud_out, aud_err = _exec_stage(
            stage_label="Stage 5 Audit",
            stage_main=auditor.main,
            script_name="auditor.py",
            stage_args=[midi_out, "--target", out_target],
            capture=True,
            check=False,
            timeout=180,
        )
        print(aud_out)
        if aud_err:
            print(aud_err, file=sys.stderr, flush=True)

        if skip_scoreboard_record:
            combined_rep = "\n\n".join(
                p for p in (stage3_stdout_str.strip(), stage4_stdout_str.strip(), aud_out.strip()) if p
            ) + "\n"
            _atomic_write_text(os.path.join(out_dir, "audit_report.txt"), combined_rep)
        else:
            rec_row = record_audit_benchmark(
                song_id=song_id,
                genre_key=genre_key,
                global_bpm=global_bpm,
                timestamp_str=timestamp_str,
                final_tag=final_tag,
                out_dir=out_dir,
                stage3_stdout=stage3_stdout_str,
                audit_stdout=aud_out,
                gem_counts=gem_counts,
                stage4_stdout=stage4_stdout_str,
                bench_prefix=bench_prefix,
                playtest_mode=bool(playtest_mode or not bench_prefix),
                defer_shared_writes=(_deferred_audit_rows is not None),
            )
            if _deferred_audit_rows is not None and rec_row is not None:
                _deferred_audit_rows.append(rec_row)
        _check_cancel()
        return bool(aud_rc == 0 and "Audit passed." in aud_out)
    _check_cancel()
    return True


@functools.wraps(_run_pipeline_for_song_impl)
def run_pipeline_for_song(*args, **kwargs):
    from human_feel_coach import song_audio_cache_scope

    with song_audio_cache_scope():
        return _run_pipeline_for_song_impl(*args, **kwargs)


def interactive_menu():
    """Interactive terminal wizard for selecting Song, Genre preset, and Instruments."""
    print("=" * 68)
    print("  AUTOCHARTER -- INTERACTIVE GENRE & INSTRUMENT MENU")
    print("=" * 68)

    songs = discover_songs()
    if not songs:
        print("No songs found in 'C:\\AutoCharter\\Test Songs' or 'stems_demucs'.")
        return

    print("\n1. Select Song to Chart:")
    for idx, s in enumerate(songs, start=1):
        status = "Stems Ready" if os.path.exists(os.path.join(s["stem_dir"], "drums.wav")) else "Needs Demucs"
        album_tag = f" [{s['artist_hint']} - {s['album_hint']}]" if s.get("artist_hint") else ""
        print(f"   [{idx}] {s['id']}{album_tag} ({status})")
    print(f"   [{len(songs) + 1}] Process ALL songs with auto-detected Genre & Active Instruments")

    choice_raw = input(f"\nEnter choice [1-{len(songs) + 1}] (default=1): ").strip()
    choice_idx = int(choice_raw) if choice_raw.isdigit() else 1

    if choice_idx == len(songs) + 1:
        for s in songs:
            stem_dir, _ = ensure_stems_and_mix(s)
            stem_info = inspect_stem_activity(stem_dir)
            g_key = auto_detect_genre(stem_dir, stem_info)
            run_pipeline_for_song(s, g_key, ["guitar", "bass", "drums", "keys"], auto_skip_empty=True)
        return

    selected_song = songs[max(0, min(len(songs) - 1, choice_idx - 1))]
    stem_dir, _ = ensure_stems_and_mix(selected_song)
    stem_info = inspect_stem_activity(stem_dir)
    rec_genre = auto_detect_genre(stem_dir, stem_info)

    genre_keys = list(GENRE_PRESETS.keys())
    print(f"\n2. Select Genre Preset for '{selected_song['id']}':")
    default_g_num = 1
    for idx, gk in enumerate(genre_keys, start=1):
        rec_tag = " (Recommended)" if gk == rec_genre else ""
        if gk == rec_genre:
            default_g_num = idx
        print(f"   [{idx}] {GENRE_PRESETS[gk]['label']}{rec_tag}")

    g_raw = input(f"\nEnter genre [1-{len(genre_keys)}] (default={default_g_num}): ").strip()
    g_idx = int(g_raw) if g_raw.isdigit() else default_g_num
    chosen_genre = genre_keys[max(0, min(len(genre_keys) - 1, g_idx - 1))]

    inst_options = [
        ("guitar", "PART GUITAR", "guitar"),
        ("bass", "PART BASS", "bass"),
        ("drums", "PART DRUMS", "drums"),
        ("keys", "PART KEYS", "piano"),
    ]
    rec_insts = []
    ghost_info = detect_ghost_piano_bleed(stem_dir, stem_info)
    print(f"\n3. Select Instruments to Include for '{selected_song['id']}':")
    for idx, (inst_code, track_label, stem_key) in enumerate(inst_options, start=1):
        s_data = stem_info.get(stem_key, {"rms": 0.0, "active": False})
        if inst_code == "keys" and ghost_info.get("is_ghost_piano", False):
            status_str = f"GHOST PIANO (RMS={s_data['rms']:.4f}) -> Reclaimed into PART GUITAR & Auto-Skipped"
        elif s_data["active"] or (inst_code == "keys" and GENRE_PRESETS[chosen_genre]["force_include_keys"]):
            status_str = f"ACTIVE (RMS={s_data['rms']:.4f}) -> Included by default"
            rec_insts.append(inst_code)
        else:
            status_str = f"EMPTY/SILENT (RMS={s_data['rms']:.5f}) -> Auto-Skipped by default"
        print(f"   [{idx}] {track_label:<12} [{stem_key}.wav: {status_str}]")

    default_inst_str = ",".join(rec_insts)
    inst_raw = input(
        f"\nPress Enter to use recommended [{default_inst_str}], or enter numbers/names (e.g. 1,2,3): "
    ).strip()

    if not inst_raw:
        chosen_insts = rec_insts
        auto_skip = True
    else:
        num_map = {"1": "guitar", "2": "bass", "3": "drums", "4": "keys"}
        chosen_insts = []
        for token in inst_raw.replace(" ", ",").split(","):
            t_clean = token.strip().lower()
            if t_clean in num_map:
                chosen_insts.append(num_map[t_clean])
            elif t_clean in ("guitar", "bass", "drums", "keys"):
                chosen_insts.append(t_clean)
        if not chosen_insts:
            chosen_insts = rec_insts
        auto_skip = False

    ai_prof = stem_info.get("_ai_profile") or detect_ai_music_profile(stem_dir, stem_info, ai_mode_arg="auto")
    ai_status_label = "AUTO-ENABLED" if ai_prof["ai_mode"] else "OFF"
    print(
        f"\n4. AI / Vocal-Ducked Mode Status: {ai_status_label} "
        f"(vocal_duck_ratio={ai_prof['vocal_duck_ratio']:.2f}, bass_gtr_gap={ai_prof['bass_gtr_gap']*100:.0f}%)"
    )
    ai_raw = input("   Override AI Mode? [Enter=auto, on, off]: ").strip().lower()
    chosen_ai_mode = ai_raw if ai_raw in ("auto", "on", "off") else "auto"

    run_pipeline_for_song(
        selected_song,
        chosen_genre,
        chosen_insts,
        auto_skip_empty=auto_skip,
        ai_mode=chosen_ai_mode,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="AutoCharter Interactive Menu & Genre-Aware Pipeline Runner"
    )
    parser.add_argument(
        "--song",
        action="append",
        help="Song ID, semicolon-separated song list, repeatable --song flag, or Album/Artist folder name",
    )
    parser.add_argument(
        "--album",
        help="Album or Artist subfolder name inside 'Test Songs' to batch-chart in track-number order",
    )
    parser.add_argument(
        "--genre",
        default="auto",
        choices=list(VALID_GENRES),
        help="Genre charting preset",
    )
    parser.add_argument(
        "--guitar-voice",
        default="auto",
        choices=list(VALID_GUITAR_VOICES),
        help="Orthogonal PART GUITAR voice spotlighting mode (auto, lead_priority, rhythm_pocket, left, right)",
    )
    parser.add_argument(
        "--instruments",
        default="guitar,bass,drums,keys",
        help="Comma-separated list of instruments to include",
    )
    parser.add_argument(
        "--parts",
        default=None,
        help="Explicitly set active chart parts (e.g. --parts guitar,bass,drums or --parts guitar,bass,drums,keys)",
    )
    parser.add_argument(
        "--profile",
        default="",
        choices=["", *SUPPORTED_CHART_PROFILES],
        help="Optional v5.4.4 instrument profile override (full_band, acoustic_duo, piano_ballad, guitar_band_no_keys, synth_heavy, two_handed_keys)",
    )
    parser.add_argument(
        "--no-keys",
        action="store_true",
        help="Force-disable PART KEYS and keys.ogg",
    )
    parser.add_argument(
        "--force-keys",
        action="store_true",
        help="Override the ghost-piano detector and force PART KEYS to be charted",
    )
    parser.add_argument(
        "--instrumental",
        "--no-vocals",
        dest="instrumental",
        action="store_true",
        help="Force skip PART VOCALS and HARM1/HARM2 (Instrumental track override)",
    )
    parser.add_argument(
        "--lyrics",
        default="",
        help="Explicit path to synced .lrc or plain .txt lyrics file for Stage 5 forced alignment",
    )
    parser.add_argument(
        "--no-auto-skip-empty",
        action="store_true",
        help="Include all requested instruments even if stem audio is silent",
    )
    parser.add_argument(
        "--batch-all",
        action="store_true",
        help="Run non-interactively on all discovered songs using their auto-detected genre & active stems",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Run playability auditor after packaging.",
    )
    parser.add_argument(
        "--playtest",
        action="store_true",
        help="Run C:\\ChartPlaytester\\playtester_cli.py virtual playtester & DSP stem auditor on compiled Output/<song> packages.",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Tag for versioning",
    )
    parser.add_argument(
        "--intensity",
        default="standard",
        choices=["chill", "standard", "technical"],
        help="Auto-calibrating onset density profile (chill, standard, technical)",
    )
    parser.add_argument(
        "--stem-mode",
        default="auto",
        choices=list(VALID_LOCAL_STEM_MODES),
        help=(
            "Hardware-smart stem separation mode: 'auto' (default: BS-Roformer-SW on local CUDA GPU, "
            "htdemucs_6s on CPU), 'roformer' (force BS-Roformer-SW), '6s' (force htdemucs_6s), "
            "'hybrid', or 'split_stereo_ft'"
        ),
    )
    parser.add_argument(
        "--reseparate",
        action="store_true",
        help="Force fresh stem separation even if separated stems already exist",
    )
    parser.add_argument(
        "--ai-mode",
        default="auto",
        choices=["auto", "on", "off"],
        help="AI / vocal-ducked track compensation mode ('auto', 'on', or 'off')",
    )
    parser.add_argument(
        "--refresh-drums",
        action="store_true",
        help="Force refreshing the Stage 2 v5.2 drum cache while reusing cached beat_times",
    )
    parser.add_argument(
        "--refresh-grid",
        action="store_true",
        help="Force re-extracting Stage 2 beat grid and v5.2 drums from scratch",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Discover and chart songs exclusively from 'C:\\AutoCharter\\Benchmark Songs'",
    )
    parser.add_argument(
        "--input-dir",
        default="",
        help="Discover and chart non-benchmark playtest songs from a custom directory (writes Output/<Song Name> and PLAYTEST_SONGS.md)",
    )
    parser.add_argument(
        "--chart-queue",
        action="store_true",
        help=f"Convenience flag for --input-dir '{DEFAULT_CHART_QUEUE_DIR}' (non-benchmark playtest mode)",
    )
    parser.add_argument(
        "--keep-versions",
        nargs="?",
        const=2,
        default=2,
        type=int,
        help="Rolling N-version Output/ retention per song (default=2, keeping newest and previous version)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force full Stage 3 + Stage 4/5 recompilation even when an up-to-date Output/<song> package exists",
    )
    parser.add_argument(
        "--vocals-only",
        action="store_true",
        help="Reuse existing instrumental tracks from the latest Output folder and only re-run Stage 4/5 vocals + packaging",
    )
    parser.add_argument(
        "--whisper",
        action="store_true",
        help="Enable Whisper transcription fallback when no .lrc/.txt/ID3 lyrics exist",
    )
    parser.add_argument(
        "--reencode-audio",
        action="store_true",
        help="Force fresh .wav -> .ogg Vorbis encoding even when existing .ogg stems (> 10 KB) exist",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel CPU worker processes for multi-song Stages 2-5 batch runs (default=1)",
    )
    parser.add_argument(
        "--dial",
        type=int,
        default=None,
        help="Global default difficulty dial (1..10, default=5) for all instruments unless overridden per instrument",
    )
    parser.add_argument(
        "--guitar-dial",
        type=int,
        default=None,
        help="PART GUITAR difficulty dial (1..10, overrides --dial and chart_hints.json)",
    )
    parser.add_argument(
        "--bass-dial",
        type=int,
        default=None,
        help="PART BASS difficulty dial (1..10, overrides --dial and chart_hints.json)",
    )
    parser.add_argument(
        "--drums-dial",
        type=int,
        default=None,
        help="PART DRUMS / PART DRUMS_2X difficulty dial (1..10, overrides --dial and chart_hints.json)",
    )
    parser.add_argument(
        "--keys-dial",
        type=int,
        default=None,
        help="5-lane PART KEYS difficulty dial (1..10, overrides --dial and chart_hints.json)",
    )
    parser.add_argument(
        "--pro-keys-dial",
        type=int,
        default=None,
        help="25-key PART REAL_KEYS_X/H/M/E difficulty dial (1..10; >=8 unlocks full transcription accuracy mode on Expert)",
    )
    parser.add_argument(
        "--auto-polish",
        dest="auto_polish",
        action="store_true",
        default=True,
        help="Enable Human-Feel Coach pre-reducer Riff-Locking & Biomechanical Micro-Stutter Smoothing (default: True)",
    )
    parser.add_argument(
        "--no-auto-polish",
        dest="auto_polish",
        action="store_false",
        help="Disable Human-Feel Coach auto-polish pass",
    )
    parser.add_argument(
        "--auto-dial",
        dest="auto_dial",
        action="store_true",
        default=True,
        help="Enable closed-loop single-step instrument dial calibration (default: True)",
    )
    parser.add_argument(
        "--no-auto-dial",
        dest="auto_dial",
        action="store_false",
        help="Disable closed-loop instrument dial calibration",
    )
    parser.add_argument(
        "--no-bass-drought-companion",
        action="store_true",
        help="Disable smooth rhythm-guitar-to-bass companion handoff during extended bass droughts",
    )
    parser.add_argument(
        "--bass-companion-mode",
        default="off",
        choices=["auto", "mid_only", "off"],
        help="PART BASS Long-Drought Companion mode: 'off' (default, authentic bass + upper-neck & sub-105Hz recovery only), 'mid_only' (rest through intro), or 'auto' (intro + mid-song companion)",
    )
    parser.add_argument(
        "--rhythm-track",
        action="store_true",
        default=False,
        help="Opt-in native Clone Hero / YARG PART RHYTHM second-guitar 5-fret track (ignored on --target rb3)",
    )
    parser.add_argument(
        "--sync-bridge",
        action="store_true",
        help="Opt-in mirroring of separated stems/MIDI to Google Drive AutoCharter_Bridge (default: False)",
    )
    parser.add_argument(
        "--target",
        default=DEFAULT_OUTPUT_TARGET,
        choices=list(VALID_OUTPUT_TARGETS),
        help="MIDI output target ecosystem: 'rb3' (default strict RB3/Magma + YARG-safe), 'yarg' (+ [ld_range_shift]), or 'clonehero' (+ EVENTS lyrics)",
    )
    parser.add_argument(
        "--orchestral-drums",
        action="store_true",
        default=False,
        help="Opt-in DED-80 orchestral percussion engine & choral harmony de-jitter/bleed gate",
    )
    parser.add_argument(
        "--choral-harmonies",
        action="store_true",
        default=False,
        help="Opt-in choral HARM2/HARM3 vibrato coalescing and string/flute bleed gate",
    )
    parser.add_argument(
        "--ensemble-mode",
        "--orchestral-ensemble",
        dest="ensemble_mode",
        action="store_true",
        default=False,
        help="Opt-in Orchestral / Non-Traditional Ensemble Mode: routes brass, strings, woodwinds & chimes to Guitar/Bass/Keys while keeping canonical .ogg audio clean and enabling Group-Play Percussion Assist",
    )
    parser.add_argument(
        "--group-play-drums",
        action="store_true",
        default=False,
        help="Opt-in Group-Play Percussion Assist & Pro-Drums Groove Smoother for sparse/orchestral/ballad tracks",
    )
    parser.add_argument(
        "--version-suffix",
        default="",
        help="Optional suffix appended to version tag, e.g. 'ai' -> (v6.0.0-ai)",
    )
    parser.add_argument(
        "--split-stereo-stems",
        action="store_true",
        default=False,
        help="Split stereo audio into independent Left and Right mono stems via htdemucs_ft (for hard-panned 1960s stereo)",
    )
    return parser.parse_args()


def _run_song_worker(payload: dict) -> tuple[str, bool, list[dict]]:
    """Top-level picklable multi-process worker for `--workers N` batch execution on Windows (`spawn`)."""
    s = payload["song"]
    song_resep = bool(payload["reseparate"] and not s.get("_preseparated_this_run", False))
    stem_dir, mix_wav = ensure_stems_and_mix(
        s,
        stem_mode=payload["stem_mode"],
        reseparate=song_resep,
        no_keys=bool(payload.get("no_keys", False)),
        profile=str(payload.get("profile", "")),
        stem_mode_explicit=bool(payload.get("stem_mode_explicit", False)),
        sync_bridge=bool(payload.get("sync_bridge", False)),
        is_benchmark=bool(s.get("bench_idx")),
        split_stereo_stems=(True if payload.get("split_stereo_stems", False) else None),
    )
    # Keep `genre_arg == "auto"` deferred so `run_pipeline_for_song` honors `chart_hints.json` `"genre"` before `auto_detect_genre`
    g_key = str(payload["genre_arg"] or "auto")
    deferred_rows: list[dict] | None = [] if payload.get("defer_shared_writes", False) else None
    ok_audit = run_pipeline_for_song(
        s,
        g_key,
        payload["insts"],
        auto_skip_empty=payload["auto_skip_empty"],
        tag=payload["tag"],
        keep_versions=payload["keep_versions"],
        intensity=payload["intensity"],
        stem_mode=payload["stem_mode"],
        reseparate=False,
        ai_mode=payload["ai_mode"],
        force_keys=payload["force_keys"],
        no_vocals=payload["no_vocals"],
        refresh_drums=bool(payload["refresh_drums"] or payload["reseparate"]),
        refresh_grid=bool(payload["refresh_grid"] or payload["reseparate"]),
        vocals_only=payload["vocals_only"],
        use_whisper=payload["use_whisper"],
        lyrics_path=payload["lyrics_path"],
        playtest_mode=payload["playtest_mode"],
        profile=payload["profile"],
        parts_override=payload["parts_override"],
        custom_input_dir=payload["custom_input_dir"],
        reencode_audio=bool(payload["reencode_audio"] or payload["reseparate"]),
        audit_override=payload["audit"],
        no_cache_override=payload["no_cache"],
        dial=payload.get("dial"),
        guitar_dial=payload.get("guitar_dial"),
        bass_dial=payload.get("bass_dial"),
        drums_dial=payload.get("drums_dial"),
        keys_dial=payload.get("keys_dial"),
        pro_keys_dial=payload.get("pro_keys_dial"),
        auto_polish=bool(payload.get("auto_polish", True)),
        auto_dial=bool(payload.get("auto_dial", True)),
        no_keys=bool(payload.get("no_keys", False)),
        stem_mode_explicit=bool(payload.get("stem_mode_explicit", False)),
        no_bass_drought_companion=bool(payload.get("no_bass_drought_companion", False)),
        bass_companion_mode=str(payload.get("bass_companion_mode", "off") or "off"),
        rhythm_track=bool(payload.get("rhythm_track", False)),
        ogg_threads=int(payload.get("ogg_threads", 6)),
        sync_bridge=bool(payload.get("sync_bridge", False)),
        target=str(payload.get("target", DEFAULT_OUTPUT_TARGET)),
        precomputed_stems=(stem_dir, mix_wav),
        _deferred_audit_rows=deferred_rows,
        orchestral_drums=bool(payload.get("orchestral_drums", False)),
        choral_harmonies=bool(payload.get("choral_harmonies", False) or payload.get("orchestral_drums", False)),
        ensemble_mode=bool(payload.get("ensemble_mode", False)),
        group_play_drums=(
            True if payload.get("group_play_drums", False) else None
        ),
        version_suffix=str(payload.get("version_suffix", "") or ""),
        guitar_voice=str(payload.get("guitar_voice", "auto") or "auto"),
        split_stereo_stems=(True if payload.get("split_stereo_stems", False) else None),
    )
    return s["id"], bool(ok_audit), (deferred_rows or [])


def _execute_song_batch(
    songs_list: list[dict],
    args,
    insts: list[str],
    force_keys: bool,
    no_vocals: bool,
    is_playtest: bool,
    custom_input_dir: str,
) -> list[str]:
    """Run Stages 2-5 across `songs_list` sequentially (`--workers 1`) or via `ProcessPoolExecutor` (`--workers N`)."""
    from concurrent.futures import ProcessPoolExecutor

    raw_kv = getattr(args, "keep_versions", 2)
    keep_vers = 2 if raw_kv is True else (0 if raw_kv is False else max(1, int(raw_kv or 2)))
    n_workers = max(1, int(getattr(args, "workers", 1) or 1))
    use_multiproc = bool(n_workers > 1 and len(songs_list) > 1)
    max_w = min(n_workers, len(songs_list)) if use_multiproc else 1
    worker_ogg_threads = max(1, 6 // max_w) if use_multiproc else 6
    stem_mode_explicit = (
        any(a == "--stem-mode" or a.startswith("--stem-mode=") for a in sys.argv)
        and str(getattr(args, "stem_mode", "auto") or "auto").strip().lower() != "auto"
    )
    sync_bridge_flag = bool(getattr(args, "sync_bridge", False))
    prev_sync_env = os.environ.get("AUTOCHARTER_SYNC_BRIDGE")
    if sync_bridge_flag:
        os.environ["AUTOCHARTER_SYNC_BRIDGE"] = "1"

    try:
        payloads = [
            {
                "song": s,
                "genre_arg": args.genre,
                "insts": insts,
                "auto_skip_empty": not args.no_auto_skip_empty,
                "tag": args.tag,
                "keep_versions": False if use_multiproc else keep_vers,
                "intensity": args.intensity,
                "stem_mode": args.stem_mode,
                "stem_mode_explicit": stem_mode_explicit,
                "reseparate": bool(args.reseparate),
                "ai_mode": args.ai_mode,
                "force_keys": force_keys,
                "no_keys": bool(getattr(args, "no_keys", False)),
                "no_vocals": no_vocals,
                "refresh_drums": bool(args.refresh_drums),
                "refresh_grid": bool(args.refresh_grid),
                "vocals_only": bool(args.vocals_only),
                "use_whisper": bool(args.whisper),
                "lyrics_path": args.lyrics,
                "playtest_mode": is_playtest,
                "profile": args.profile,
                "parts_override": args.parts,
                "custom_input_dir": custom_input_dir,
                "reencode_audio": bool(args.reencode_audio),
                "audit": bool(args.audit),
                "no_cache": bool(args.no_cache),
                "dial": getattr(args, "dial", None),
                "guitar_dial": getattr(args, "guitar_dial", None),
                "bass_dial": getattr(args, "bass_dial", None),
                "drums_dial": getattr(args, "drums_dial", None),
                "keys_dial": getattr(args, "keys_dial", None),
                "pro_keys_dial": getattr(args, "pro_keys_dial", None),
                "auto_polish": bool(getattr(args, "auto_polish", True)),
                "auto_dial": bool(getattr(args, "auto_dial", True)),
                "no_bass_drought_companion": bool(getattr(args, "no_bass_drought_companion", False)),
                "bass_companion_mode": str(getattr(args, "bass_companion_mode", "off") or "off"),
                "rhythm_track": bool(getattr(args, "rhythm_track", False)),
                "ogg_threads": worker_ogg_threads,
                "sync_bridge": sync_bridge_flag,
                "target": normalize_output_target(getattr(args, "target", DEFAULT_OUTPUT_TARGET)),
                "orchestral_drums": bool(getattr(args, "orchestral_drums", False)),
                "choral_harmonies": bool(getattr(args, "choral_harmonies", False) or getattr(args, "orchestral_drums", False)),
                "ensemble_mode": bool(getattr(args, "ensemble_mode", False)),
                "group_play_drums": bool(getattr(args, "group_play_drums", False) or getattr(args, "ensemble_mode", False)),
                "version_suffix": str(getattr(args, "version_suffix", "") or ""),
                "guitar_voice": normalize_guitar_voice(getattr(args, "guitar_voice", "auto")),
                "split_stereo_stems": bool(getattr(args, "split_stereo_stems", False)),
                "defer_shared_writes": use_multiproc,
            }
            for s in songs_list
        ]

        failed_audits: list[str] = []
        if use_multiproc:
            print(
                f"=== Running Multi-Core Batch Compilation across {len(payloads)} song(s) with --workers {max_w} (ogg_threads={worker_ogg_threads}) ===",
                flush=True,
            )
            aggregated_rows: list[dict] = []
            with ProcessPoolExecutor(max_workers=max_w) as pool:
                for s_id, ok_audit, def_rows in pool.map(_run_song_worker, payloads):
                    if def_rows:
                        aggregated_rows.extend(def_rows)
                    if args.audit and not ok_audit:
                        failed_audits.append(s_id)
            if keep_vers > 0:
                for s in songs_list:
                    known = KNOWN_METADATA.get(s["id"], {})
                    base_out_f = known.get("out_folder", s["id"])
                    b_prefix = format_benchmark_prefix(s.get("bench_idx"))
                    if b_prefix and not str(base_out_f).startswith(b_prefix):
                        base_out_f = f"{b_prefix}{base_out_f}"
                    try:
                        prune_old_song_outputs(
                            OUTPUT_ROOT,
                            song_id=base_out_f,
                            keep_versions=keep_vers,
                            dry_run=False,
                            organize_buckets=True,
                        )
                    except Exception:
                        pass
            if args.audit:
                if aggregated_rows:
                    _flush_audit_benchmark_rows(aggregated_rows)
                elif is_playtest:
                    regenerate_playtest_md()
                else:
                    regenerate_scoreboard_md()
        else:
            for pl in payloads:
                s_id, ok_audit, _ = _run_song_worker(pl)
                if args.audit and not ok_audit:
                    failed_audits.append(s_id)

        if getattr(args, "playtest", False):
            _run_chart_playtester_for_songs(songs_list)

        return failed_audits
    finally:
        if sync_bridge_flag:
            if prev_sync_env is None:
                os.environ.pop("AUTOCHARTER_SYNC_BRIDGE", None)
            else:
                os.environ["AUTOCHARTER_SYNC_BRIDGE"] = prev_sync_env


def _run_chart_playtester_for_songs(songs_list: list[dict]) -> bool:
    """Invoke `C:\\ChartPlaytester\\playtester_cli.py` on compiled `Output/<song> (<PIPELINE_VERSION>)` directories."""
    playtester_script = r"C:\ChartPlaytester\playtester_cli.py"
    if not os.path.isfile(playtester_script):
        print(f"[ChartPlaytester] Skipping --playtest: '{playtester_script}' not found.", flush=True)
        return False

    target_dirs: list[str] = []
    seen_dirs: set[str] = set()
    for s in songs_list:
        s_id = s["id"]
        known = KNOWN_METADATA.get(s_id, {})
        base_out_folder = known.get("out_folder", s_id)
        bench_idx = s.get("bench_idx")
        bench_prefix = format_benchmark_prefix(bench_idx)
        if bench_prefix and not str(base_out_folder).startswith(bench_prefix):
            out_base = f"{bench_prefix}{base_out_folder}"
        else:
            out_base = base_out_folder
        ver_folder = format_versioned_name(out_base, PIPELINE_VERSION)
        cand_dir = resolve_current_output_dir(OUTPUT_ROOT, ver_folder)
        if not os.path.isfile(os.path.join(cand_dir, "notes.mid")):
            cand_dir = os.path.join(OUTPUT_ROOT, ver_folder)
        if os.path.isfile(os.path.join(cand_dir, "notes.mid")):
            abs_c = os.path.abspath(cand_dir)
            if abs_c not in seen_dirs:
                seen_dirs.add(abs_c)
                target_dirs.append(abs_c)
        elif os.path.isdir(OUTPUT_ROOT):
            matches = sorted(
                full_d
                for d, full_d in iter_packaged_song_dirs(OUTPUT_ROOT)
                if f"({PIPELINE_VERSION})" in d
                and s_id.lower() in d.lower()
                and os.path.isfile(os.path.join(full_d, "notes.mid"))
            )
            if matches:
                abs_c = os.path.abspath(matches[-1])
                if abs_c not in seen_dirs:
                    seen_dirs.add(abs_c)
                    target_dirs.append(abs_c)

    if not target_dirs:
        print(f"[ChartPlaytester] No compiled ({PIPELINE_VERSION}) packages found to playtest.", flush=True)
        return False

    print(
        f"\n=== Running ChartPlaytester across {len(target_dirs)} ({PIPELINE_VERSION}) package(s) ===",
        flush=True,
    )
    utf8_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    res_pt = subprocess.run(
        [PYTHON_EXE, playtester_script, *target_dirs],
        env=utf8_env,
        check=False,
    )
    return res_pt.returncode == 0


def main():
    args = parse_args()
    resolved = resolve_requested_instruments(
        instruments_arg=args.instruments,
        parts_arg=args.parts,
        no_keys=args.no_keys,
        force_keys=args.force_keys,
        instrumental=args.instrumental,
    )
    insts = resolved["instruments"]
    force_keys = resolved["force_keys"]
    no_vocals = resolved["no_vocals"]

    custom_input_dir = args.input_dir.strip() if args.input_dir else ""
    if args.chart_queue and not custom_input_dir:
        custom_input_dir = DEFAULT_CHART_QUEUE_DIR

    is_playtest = bool(custom_input_dir) and (not args.benchmark)
    if args.benchmark:
        source_dir = BENCHMARK_SONGS_DIR
        strict_dir = True
        bench_mode = True
    elif is_playtest:
        source_dir = custom_input_dir
        strict_dir = True
        bench_mode = False
    else:
        source_dir = TEST_SONGS_DIR
        strict_dir = False
        bench_mode = False

    run_all_in_source = bool(
        args.batch_all
        or (args.benchmark and not (args.album or args.song))
        or (is_playtest and not (args.album or args.song))
    )

    if run_all_in_source:
        songs = discover_songs(
            test_songs_dir=source_dir,
            only_in_test_dir=strict_dir,
            benchmark_mode=bench_mode,
        )
        if not songs:
            print(f"No songs discovered in '{source_dir}'.", flush=True)
            return
        if args.benchmark:
            prune_stale_benchmark_scorecards(
                songs, pre_tag=f"pre_{args.tag or 'benchmark'}"
            )
        batch_preseparate_stems(
            songs,
            stem_mode=args.stem_mode,
            reseparate=args.reseparate,
            split_stereo_stems=bool(getattr(args, "split_stereo_stems", False)),
        )
        failed_audits = _execute_song_batch(
            songs_list=songs,
            args=args,
            insts=insts,
            force_keys=force_keys,
            no_vocals=no_vocals,
            is_playtest=is_playtest,
            custom_input_dir=custom_input_dir,
        )
        if args.benchmark and args.audit:
            regenerate_scoreboard_md()
            arch_p = archive_benchmark_snapshot(
                tag=args.tag or "benchmark",
                append_to_history_md=True,
            )
            if arch_p:
                print(
                    f"\n[BenchmarkArchive] Archived SCOREBOARD.md & scorecards -> '{arch_p}' and appended to SCOREBOARD_HISTORY.md",
                    flush=True,
                )
        if failed_audits:
            print(f"\n[AuditError] {len(failed_audits)} song(s) failed CARV audit: {failed_audits}", file=sys.stderr, flush=True)
            sys.exit(1)
        return

    song_arg = ";".join(args.song) if isinstance(args.song, list) else (args.song or "")
    query_str = args.album or song_arg
    if query_str:
        songs = discover_songs(
            test_songs_dir=source_dir,
            only_in_test_dir=strict_dir,
            benchmark_mode=bench_mode,
        )
        if is_playtest and strict_dir and not args.album:
            all_cached_songs = None
            matched_list = []
            seen_m_ids: set[str] = set()
            for sub_q in [q.strip() for q in query_str.split(";") if q.strip()]:
                sub_m = match_songs_query(songs, sub_q, album_mode=False)
                if not sub_m:
                    if all_cached_songs is None:
                        all_cached_songs = discover_songs(
                            test_songs_dir=source_dir,
                            only_in_test_dir=False,
                            benchmark_mode=False,
                        )
                    sub_m = match_songs_query(all_cached_songs, sub_q, album_mode=False)
                for m_item in sub_m:
                    if m_item["id"] not in seen_m_ids:
                        seen_m_ids.add(m_item["id"])
                        matched_list.append(m_item)
        else:
            matched_list = match_songs_query(songs, query_str, album_mode=bool(args.album))
        if not matched_list:
            raise ValueError(f"Song/Album '{query_str}' not found. Available: {[s['id'] for s in songs]}")
        if len(matched_list) > 1:
            print(
                f"=== Queued {len(matched_list)} tracks for '{query_str}': {[s['id'] for s in matched_list]} ===",
                flush=True,
            )
        batch_preseparate_stems(
            matched_list,
            stem_mode=args.stem_mode,
            reseparate=args.reseparate,
            split_stereo_stems=bool(getattr(args, "split_stereo_stems", False)),
        )
        failed_audits = _execute_song_batch(
            songs_list=matched_list,
            args=args,
            insts=insts,
            force_keys=force_keys,
            no_vocals=no_vocals,
            is_playtest=is_playtest,
            custom_input_dir=custom_input_dir,
        )
        if args.benchmark and args.audit:
            regenerate_scoreboard_md()
            arch_p = archive_benchmark_snapshot(
                tag=args.tag or "benchmark_partial",
                append_to_history_md=True,
            )
            if arch_p:
                print(
                    f"\n[BenchmarkArchive] Archived SCOREBOARD.md & scorecards -> '{arch_p}' and appended to SCOREBOARD_HISTORY.md",
                    flush=True,
                )
        if failed_audits:
            print(f"\n[AuditError] {len(failed_audits)} song(s) failed CARV audit: {failed_audits}", file=sys.stderr, flush=True)
            sys.exit(1)
        return

    interactive_menu()


if __name__ == "__main__":
    main()
