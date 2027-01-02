import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from typing import Any
import numpy as np
import soundfile as sf
import pytakt as pt
from pytakt import Pitch, NoteEvent, MetaEvent, EventList, M_TRACKNAME, M_TEXT, M_COPYRIGHT, M_LYRIC
from charting_rules_and_profiles import (
    DEFAULT_OUTPUT_TARGET,
    OUTPUT_BUCKET_NAMES,
    OUTPUT_CURRENT_SUBDIR,
    OUTPUT_PREVIOUS_SUBDIR,
    OUTPUT_TARGET_PROFILES,
    PIPELINE_VERSION,
    VALID_OUTPUT_TARGETS,
    find_ffmpeg_executable as _crp_find_ffmpeg,
    find_ffprobe_executable as _crp_find_ffprobe,
    format_benchmark_prefix,
    hidden_subprocess_kwargs,
    is_output_bucket_dir,
    iter_packaged_song_dirs,
    normalize_output_target,
    probe_audio_ffprobe,
    strip_benchmark_prefix,
)
from auditor import (
    _build_tick_to_sec_converter,
    compute_csc_5lane_difficulty,
    compute_song_ini_difficulty_tiers,
    map_csc_score_to_tier,
)
from human_feel_coach import load_cached_audio_2d
from vocals_and_harmonies import build_vocals_and_harmonies_tracks

_PRECOMPUTED_VOCALS_LOCK = threading.Lock()
_PRECOMPUTED_VOCALS_CACHE: dict[tuple, tuple[list[EventList], dict, str]] = {}


def make_precomputed_vocals_key(
    *,
    stem_dir: str | None,
    beat_times_len: int,
    last_beat_tick: int,
    global_bpm: float,
    song_title: str,
    force_instrumental: bool,
    use_whisper: bool,
    lyrics_path: str | None,
    audio_path: str | None,
    album_dir: str | None,
    song_id: str,
    lyrics_guard: str,
    choral_harmonies: bool,
) -> tuple:
    """Build deterministic parameter fingerprint for concurrent Stage 5 vocal precomputation."""
    return (
        os.path.normcase(os.path.abspath(stem_dir)) if stem_dir else "",
        int(beat_times_len),
        int(last_beat_tick),
        round(float(global_bpm), 6),
        str(song_title or ""),
        bool(force_instrumental),
        bool(use_whisper),
        os.path.normcase(os.path.abspath(lyrics_path)) if lyrics_path else "",
        os.path.normcase(os.path.abspath(audio_path)) if audio_path else "",
        os.path.normcase(os.path.abspath(album_dir)) if album_dir else "",
        str(song_id or ""),
        str(lyrics_guard or "").strip(),
        bool(choral_harmonies),
    )


def stash_precomputed_vocals(key: tuple, vocal_tracks: list[EventList], vocal_summary: dict, log_text: str = "") -> None:
    """Store precomputed Stage 5 vocal tracks produced concurrently during Stage 3."""
    with _PRECOMPUTED_VOCALS_LOCK:
        if len(_PRECOMPUTED_VOCALS_CACHE) >= 16:
            _PRECOMPUTED_VOCALS_CACHE.clear()
        _PRECOMPUTED_VOCALS_CACHE[key] = (list(vocal_tracks), dict(vocal_summary), str(log_text or ""))


def pop_precomputed_vocals(key: tuple) -> tuple[list[EventList], dict, str] | None:
    """Consume a matching precomputed Stage 5 vocal payload once."""
    with _PRECOMPUTED_VOCALS_LOCK:
        return _PRECOMPUTED_VOCALS_CACHE.pop(key, None)


def _remap_vocal_tracks_start_tk(vocal_tracks: list[EventList], start_tk: int) -> list[EventList]:
    """Reassign `tk` across precomputed vocal `EventList`s (`start_tk`, `start_tk + 1`, ...) cleanly."""
    remapped: list[EventList] = []
    for offset, trk in enumerate(vocal_tracks):
        target_tk = int(start_tk + offset)
        dur = getattr(trk, "duration", None)
        new_evs = []
        for ev in trk:
            ev_cp = ev.copy() if hasattr(ev, "copy") else ev
            ev_cp.tk = target_tk
            new_evs.append(ev_cp)
        eff_dur = (
            dur
            if dur is not None
            else max((int(getattr(e, "t", 0)) + int(getattr(e, "L", 0)) for e in new_evs), default=0)
        )
        remapped.append(EventList(new_evs, duration=eff_dur))
    return remapped


def extend_stage4_beat_grid_to_stems(
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    stem_dir: str | None,
    global_bpm: float,
    beats_per_bar: int,
    ticks_per_beat: int = 480,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extend `(beat_times, beat_ticks)` to cover `full_stem_duration_sec + 1.0` identically across Stage 4/5."""
    bt_times = np.asarray(beat_times, dtype=np.float64)
    bt_ticks = np.asarray(beat_ticks, dtype=np.int64)
    full_stem_duration_sec = 0.0
    if stem_dir and os.path.isdir(stem_dir):
        for _s_fn in ("drums.wav", "guitar.wav", "vocals.wav", "other.wav", "bass.wav", "piano.wav"):
            _sp = os.path.join(stem_dir, _s_fn)
            if os.path.isfile(_sp):
                try:
                    full_stem_duration_sec = max(full_stem_duration_sec, float(sf.info(_sp).duration))
                except Exception:
                    pass
    ext_period = 60.0 / max(float(global_bpm), 40.0)
    if len(bt_times) >= 2 and full_stem_duration_sec > 0.0 and float(bt_times[-1]) < full_stem_duration_sec + 1.0:
        rem_sec = (full_stem_duration_sec + 1.0) - float(bt_times[-1])
        n_ext_beats = max(beats_per_bar, int(np.ceil(rem_sec / ext_period / float(beats_per_bar))) * beats_per_bar)
        ext_times = float(bt_times[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.float64) * ext_period
        ext_ticks = int(bt_ticks[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.int64) * int(ticks_per_beat)
        bt_times = np.concatenate([bt_times, ext_times])
        bt_ticks = np.concatenate([bt_ticks, ext_ticks])
    return bt_times, bt_ticks, full_stem_duration_sec

# ==========================================
# DEFAULT CONSTANTS & PATHS
# ==========================================
_PKG_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEST_SONGS_DIR = os.path.join(_PKG_ROOT_DIR, "Test Songs")
DEFAULT_BENCHMARK_SONGS_DIR = os.path.join(_PKG_ROOT_DIR, "Benchmark Songs")
DEFAULT_DEMUCS_6S_DIR = os.path.join(_PKG_ROOT_DIR, "stems_demucs", "htdemucs_6s")
DEFAULT_GRID_CACHE_DIR = os.path.join(_PKG_ROOT_DIR, "cache", "beat_grids")
DEFAULT_GRID_NPZ = os.path.join(DEFAULT_GRID_CACHE_DIR, "agape_beat_grid.npz")
DEFAULT_MIDI_IN = os.path.join(_PKG_ROOT_DIR, "notes.mid")
DEFAULT_STEM_DIR = os.path.join(DEFAULT_DEMUCS_6S_DIR, "01 - Agape")
DEFAULT_OUTPUT_DIR = os.path.join(
    _PKG_ROOT_DIR, "Output", f"Bear's Den - Agape ({PIPELINE_VERSION})"
)

KNOWN_METADATA: dict[str, dict[str, str]] = {
    "01 - Agape": {
        "name": "Agape",
        "artist": "Bear's Den",
        "album": "Islands",
        "genre_ini": "Indie Folk",
        "year": "2014",
        "out_folder": "Bear's Den - Agape",
        "mix_wav": os.path.join(DEFAULT_TEST_SONGS_DIR, "agape_fixed.wav"),
        "grid_npz": os.path.join(DEFAULT_GRID_CACHE_DIR, "agape_beat_grid.npz"),
    },
    "06 - Campus": {
        "name": "Campus",
        "artist": "Vampire Weekend",
        "album": "Vampire Weekend",
        "genre_ini": "Indie Rock",
        "year": "2008",
        "out_folder": "06 - Campus",
        "mix_wav": os.path.join(DEFAULT_TEST_SONGS_DIR, "campus_fixed.wav"),
        "grid_npz": os.path.join(DEFAULT_GRID_CACHE_DIR, "campus_beat_grid.npz"),
    },
    "Go Tell It on the Mountain": {
        "name": "Go Tell It on the Mountain",
        "artist": "Smokey Robinson & The Miracles",
        "album": "The Season for Miracles",
        "genre_ini": "Soul / Motown",
        "year": "1970",
        "out_folder": "Go Tell It on the Mountain",
    },
    "Run, Rudolph, Run": {
        "name": "Run, Rudolph, Run",
        "artist": "Chuck Berry",
        "album": "St. Louis to Liverpool",
        "genre_ini": "Rock & Roll / Holiday",
        "year": "1958",
        "out_folder": "Run, Rudolph, Run",
    },
    "Sleigh Ride (1965)": {
        "name": "Sleigh Ride (1965)",
        "artist": "The Ventures",
        "album": "The Ventures' Christmas Album",
        "genre_ini": "Surf Rock / Holiday",
        "year": "1965",
        "out_folder": "Sleigh Ride (1965)",
    },
}


def load_album_metadata(
    search_dirs: list[str] | tuple[str, ...],
    song_id: str,
) -> dict[str, Any]:
    """
    Load optional per-track metadata for `song_id` from `album_metadata.json` across `search_dirs`.
    Supports both `{"album": ..., "songs": {"<song_id>": {...}}}` and flat `{"<song_id>": {...}}`.
    """
    target_key = str(song_id or "").strip().lower()
    if not target_key or not search_dirs:
        return {}

    seen_dirs: set[str] = set()
    for raw_dir in search_dirs:
        if not raw_dir:
            continue
        abs_dir = os.path.normcase(os.path.abspath(str(raw_dir)))
        if abs_dir in seen_dirs or not os.path.isdir(str(raw_dir)):
            continue
        seen_dirs.add(abs_dir)

        meta_path = os.path.join(str(raw_dir), "album_metadata.json")
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                payload = json.load(mf)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue

        top_defaults: dict[str, Any] = {
            dk: str(payload[dk]).strip()
            for dk in ("album", "genre_ini", "year", "artist")
            if isinstance(payload.get(dk), str) and str(payload[dk]).strip()
        }
        songs_map = payload.get("songs") if isinstance(payload.get("songs"), dict) else payload
        if not isinstance(songs_map, dict):
            continue
        for k_raw, v_raw in songs_map.items():
            if str(k_raw).strip().lower() == target_key and isinstance(v_raw, dict):
                return {**top_defaults, **v_raw}
    return {}


def is_multistem_folder(folder_path: str) -> bool:
    """
    Distinguish a Multi-Stem Folder (folder name ends with `Stems` or contains `>= 2` stem
    audio filenames like `0 Lead Vocals`, `2 Drums`, `3 Bass`, `4 Guitar`, `drums.wav`, etc.)
    from an Album / Artist Subfolder containing full-song tracks.
    """
    if not folder_path or not os.path.isdir(folder_path):
        return False
    folder_base = os.path.basename(os.path.normpath(folder_path)).strip().lower()
    if folder_base.endswith(" stems") or folder_base.endswith("_stems") or folder_base.endswith("-stems"):
        return True

    try:
        audio_files = [
            f
            for f in os.listdir(folder_path)
            if os.path.isfile(os.path.join(folder_path, f))
            and f.lower().endswith((".mp3", ".flac", ".ogg", ".wav"))
        ]
    except Exception:
        return False

    if len(audio_files) < 2:
        return False

    stem_pattern = re.compile(
        r"(?:^|[\s_\-\d])(?:lead\s*vocals?|backing\s*vocals?|vocals?|drums?|percussion|bass|guitars?|keyboards?|piano|keys|synths?|strings?|brass|horns?|woodwinds?|flutes?|other)(?:$|[\s_.\-])",
        re.IGNORECASE,
    )
    stem_matches = sum(1 for f in audio_files if stem_pattern.search(os.path.splitext(f)[0]))
    return stem_matches >= 2 and (stem_matches / max(1, len(audio_files))) >= 0.50


def _parse_leading_track_num(name_str: str) -> int:
    m = re.match(r"^\s*(\d{1,3})\s*[-._)\s]+", name_str or "")
    return int(m.group(1)) if m else 999


def discover_songs(
    test_songs_dir: str = DEFAULT_TEST_SONGS_DIR,
    demucs_6s_dir: str = DEFAULT_DEMUCS_6S_DIR,
    only_in_test_dir: bool = False,
    benchmark_mode: bool | None = None,
    benchmark_songs_dir: str = DEFAULT_BENCHMARK_SONGS_DIR,
) -> list[dict]:
    """
    Discover all songs in `test_songs_dir` (including Multi-Stem folders and nested Artist/Album subfolders)
    and `stems_demucs/htdemucs_6s`, namespacing colliding track filenames across distinct albums.
    """
    songs_by_id: dict[str, dict] = {}
    is_bench_dir = bool(
        test_songs_dir
        and os.path.normcase(os.path.abspath(test_songs_dir))
        == os.path.normcase(os.path.abspath(benchmark_songs_dir))
    )
    use_bench_prefix = is_bench_dir if benchmark_mode is None else bool(benchmark_mode)
    strict_dir = bool(only_in_test_dir or is_bench_dir or use_bench_prefix)

    if not strict_dir and os.path.exists(demucs_6s_dir):
        for entry in sorted(os.listdir(demucs_6s_dir)):
            sdir = os.path.join(demucs_6s_dir, entry)
            if os.path.isdir(sdir) and os.path.exists(os.path.join(sdir, "drums.wav")):
                songs_by_id[entry] = {
                    "id": entry,
                    "stem_dir": sdir,
                    "audio_path": None,
                    "track_num": _parse_leading_track_num(entry),
                }

    if os.path.exists(test_songs_dir):
        for fname in sorted(os.listdir(test_songs_dir)):
            if fname.startswith("_") or fname.startswith("."):
                continue
            full_p = os.path.join(test_songs_dir, fname)
            if (
                not is_bench_dir
                and benchmark_songs_dir
                and os.path.normcase(os.path.abspath(full_p))
                == os.path.normcase(os.path.abspath(benchmark_songs_dir))
            ):
                continue
            if os.path.isdir(full_p):
                if is_multistem_folder(full_p):
                    base = fname
                    for _sfx in (" stems", "_stems", "-stems", "_flac", "-flac"):
                        if base.lower().endswith(_sfx):
                            base = base[: -len(_sfx)].strip()
                            break
                    if base in songs_by_id:
                        songs_by_id[base]["raw_stems_dir"] = full_p
                        songs_by_id[base].setdefault("album_dir", test_songs_dir)
                    else:
                        songs_by_id[base] = {
                            "id": base,
                            "stem_dir": os.path.join(demucs_6s_dir, base),
                            "audio_path": None,
                            "raw_stems_dir": full_p,
                            "album_dir": test_songs_dir,
                            "track_num": _parse_leading_track_num(base),
                        }
                else:
                    top_folder_name = fname
                    for root_w, dirs_w, files_w in os.walk(full_p):
                        dirs_w[:] = sorted(
                            d for d in dirs_w if not d.startswith("_") and not d.startswith(".")
                        )
                        if root_w != full_p and is_multistem_folder(root_w):
                            ms_base = os.path.basename(root_w)
                            for _sfx in (" stems", "_stems", "-stems", "_flac", "-flac"):
                                if ms_base.lower().endswith(_sfx):
                                    ms_base = ms_base[: -len(_sfx)].strip()
                                    break
                            parent_w = os.path.dirname(root_w)
                            imm_ms_folder = os.path.basename(parent_w)
                            ms_artist_hint = top_folder_name
                            ms_album_hint = imm_ms_folder if imm_ms_folder != top_folder_name else top_folder_name
                            eff_ms_id = ms_base
                            if eff_ms_id in songs_by_id:
                                existing_ms = songs_by_id[eff_ms_id]
                                ex_ms_dir = existing_ms.get("album_dir") or (
                                    os.path.dirname(existing_ms["raw_stems_dir"])
                                    if existing_ms.get("raw_stems_dir")
                                    else ""
                                )
                                if (
                                    ex_ms_dir
                                    and (existing_ms.get("audio_path") or existing_ms.get("raw_stems_dir"))
                                    and os.path.normcase(os.path.abspath(ex_ms_dir))
                                    != os.path.normcase(os.path.abspath(parent_w))
                                ):
                                    eff_ms_id = f"{ms_album_hint} - {ms_base}"
                                    if eff_ms_id in songs_by_id and ms_artist_hint != ms_album_hint:
                                        eff_ms_id = f"{ms_artist_hint} - {ms_album_hint} - {ms_base}"
                            ms_rel_dir = os.path.relpath(parent_w, test_songs_dir).replace("\\", "/")
                            if eff_ms_id in songs_by_id:
                                songs_by_id[eff_ms_id]["raw_stems_dir"] = root_w
                                songs_by_id[eff_ms_id].setdefault("album_dir", parent_w)
                                songs_by_id[eff_ms_id].setdefault("artist_hint", ms_artist_hint)
                                songs_by_id[eff_ms_id].setdefault("album_hint", ms_album_hint)
                                if ms_rel_dir != ".":
                                    songs_by_id[eff_ms_id].setdefault("rel_folder", ms_rel_dir)
                            else:
                                ms_entry: dict = {
                                    "id": eff_ms_id,
                                    "stem_dir": os.path.join(demucs_6s_dir, eff_ms_id),
                                    "audio_path": None,
                                    "raw_stems_dir": root_w,
                                    "album_dir": parent_w,
                                    "artist_hint": ms_artist_hint,
                                    "album_hint": ms_album_hint,
                                    "track_num": _parse_leading_track_num(ms_base),
                                }
                                if ms_rel_dir != ".":
                                    ms_entry["rel_folder"] = ms_rel_dir
                                songs_by_id[eff_ms_id] = ms_entry
                            dirs_w[:] = []
                            continue

                        audio_tracks = sorted(
                            f
                            for f in files_w
                            if f.lower().endswith((".mp3", ".flac", ".ogg", ".wav"))
                            and not f.lower().endswith("_fixed.wav")
                        )
                        if not audio_tracks:
                            continue

                        rel_dir = os.path.relpath(root_w, test_songs_dir).replace("\\", "/")
                        imm_folder = os.path.basename(root_w)
                        artist_hint = top_folder_name
                        album_hint = imm_folder if imm_folder != top_folder_name else top_folder_name

                        for af in audio_tracks:
                            af_path = os.path.join(root_w, af)
                            base = os.path.splitext(af)[0]
                            trk_num = _parse_leading_track_num(base)
                            eff_id = base
                            if eff_id in songs_by_id:
                                existing_e = songs_by_id[eff_id]
                                ex_e_dir = existing_e.get("album_dir") or (
                                    os.path.dirname(existing_e["raw_stems_dir"])
                                    if existing_e.get("raw_stems_dir")
                                    else ""
                                )
                                if (
                                    ex_e_dir
                                    and (existing_e.get("audio_path") or existing_e.get("raw_stems_dir"))
                                    and os.path.normcase(os.path.abspath(ex_e_dir))
                                    != os.path.normcase(os.path.abspath(root_w))
                                ):
                                    eff_id = f"{album_hint} - {base}"
                                    if eff_id in songs_by_id and artist_hint != album_hint:
                                        eff_id = f"{artist_hint} - {album_hint} - {base}"
                            entry_dict = songs_by_id.get(
                                eff_id,
                                {
                                    "id": eff_id,
                                    "stem_dir": os.path.join(demucs_6s_dir, eff_id),
                                },
                            )
                            entry_dict["audio_path"] = af_path
                            entry_dict["album_dir"] = root_w
                            entry_dict["artist_hint"] = artist_hint
                            entry_dict["album_hint"] = album_hint
                            entry_dict["rel_folder"] = rel_dir
                            entry_dict["track_num"] = trk_num
                            songs_by_id[eff_id] = entry_dict
            elif fname.lower().endswith((".mp3", ".flac", ".ogg", ".wav")) and not fname.lower().endswith("_fixed.wav"):
                base = os.path.splitext(fname)[0]
                if base in songs_by_id:
                    ex_root_e = songs_by_id[base]
                    ex_album_dir = ex_root_e.get("album_dir") or ""
                    same_dir = (
                        not ex_album_dir
                        or os.path.normcase(os.path.abspath(ex_album_dir))
                        == os.path.normcase(os.path.abspath(test_songs_dir))
                    )
                    if same_dir or not ex_root_e.get("audio_path"):
                        ex_root_e["audio_path"] = full_p
                        ex_root_e.setdefault("album_dir", test_songs_dir)
                    else:
                        root_id = f"{os.path.basename(os.path.normpath(test_songs_dir))} - {base}"
                        songs_by_id[root_id] = {
                            "id": root_id,
                            "stem_dir": os.path.join(demucs_6s_dir, root_id),
                            "audio_path": full_p,
                            "album_dir": test_songs_dir,
                            "track_num": _parse_leading_track_num(base),
                        }
                else:
                    songs_by_id[base] = {
                        "id": base,
                        "stem_dir": os.path.join(demucs_6s_dir, base),
                        "audio_path": full_p,
                        "album_dir": test_songs_dir,
                        "track_num": _parse_leading_track_num(base),
                    }

    sorted_songs = [songs_by_id[k] for k in sorted(songs_by_id.keys())]
    if use_bench_prefix:
        for idx_b, s_item in enumerate(sorted_songs, start=1):
            s_item["bench_idx"] = idx_b
            s_item["bench_prefix"] = format_benchmark_prefix(idx_b)
    return sorted_songs


def match_songs_query(
    songs: list[dict],
    query: str,
    album_mode: bool = False,
) -> list[dict]:
    """
    Match `--song` or `--album` against an Artist/Album subfolder name or semicolon-separated song queries.
    """
    if not query:
        return []

    if ";" in query and not album_mode:
        out = []
        seen_ids = set()
        for sub_q in [q.strip() for q in query.split(";") if q.strip()]:
            for m in match_songs_query(songs, sub_q, album_mode=False):
                if m["id"] not in seen_ids:
                    seen_ids.add(m["id"])
                    out.append(m)
        return out

    q_low = query.strip().lower().replace("\\", "/")
    q_base = os.path.basename(q_low.rstrip("/"))
    folder_matches = [
        s
        for s in songs
        if s.get("rel_folder")
        and (
            q_low in s.get("rel_folder", "").lower()
            or q_base == s.get("artist_hint", "").lower()
            or q_base == s.get("album_hint", "").lower()
            or (
                album_mode
                and (
                    q_base in s.get("artist_hint", "").lower()
                    or q_base in s.get("album_hint", "").lower()
                    or q_base in s.get("rel_folder", "").lower()
                )
            )
        )
    ]
    if folder_matches and (album_mode or not any(q_low == s["id"].lower() for s in songs)):
        folder_matches.sort(
            key=lambda s: (
                s.get("artist_hint", "").lower(),
                s.get("album_hint", "").lower(),
                int(s.get("track_num", 999)),
                s["id"].lower(),
            )
        )
        return folder_matches

    exact = next((s for s in songs if s["id"].lower() == q_low), None)
    if exact:
        return [exact]

    sub = next((s for s in songs if q_low in s["id"].lower()), None)
    if sub:
        return [sub]

    sub_folder = [
        s
        for s in songs
        if q_low in s.get("artist_hint", "").lower()
        or q_low in s.get("album_hint", "").lower()
        or q_low in s.get("rel_folder", "").lower()
    ]
    if sub_folder:
        sub_folder.sort(
            key=lambda s: (
                s.get("artist_hint", "").lower(),
                s.get("album_hint", "").lower(),
                int(s.get("track_num", 999)),
                s["id"].lower(),
            )
        )
        return sub_folder

    close = difflib.get_close_matches(q_low, [s["id"].lower() for s in songs], n=1, cutoff=0.75)
    if close:
        m = next((s for s in songs if s["id"].lower() == close[0]), None)
        if m:
            return [m]
    return []


def strip_version_and_build_tags(folder_name: str) -> str:
    """Strip leading `VX.Y` prefixes and trailing `(vX.Y.Z)` / `[YYYYMMDD_HHMM_...]` build tags without touching song subtitles."""
    s = str(folder_name or "").strip()
    while True:
        s_next = re.sub(r"\s+\[\d{8}_\d{4}[^\]]*\]\s*$", "", s)
        s_next = re.sub(r"\s+\(v\d+(?:\.\d+)*[a-zA-Z0-9_.-]*\)\s*$", "", s_next, flags=re.IGNORECASE)
        s_next = re.sub(r"^v\d+\.\d+(?:\.\d+)?(?:-[a-zA-Z0-9_.-]+)?\s+", "", s_next, flags=re.IGNORECASE)
        if s_next == s:
            break
        s = s_next
    return s.strip()


def format_versioned_name(raw_name: str, version: str = PIPELINE_VERSION) -> str:
    """Append ` (<version>)` to a packaged folder name unless already present."""
    clean = str(raw_name or "").strip()
    ver_tag = f"({version})"
    if not clean:
        return ver_tag
    if ver_tag.lower() in clean.lower():
        return clean
    return f"{clean} {ver_tag}"


def format_song_ini_version_prefix(version: str = PIPELINE_VERSION) -> str:
    """Format a version string like `v7.0.0` into an in-game `song.ini` prefix such as `V7.0` or `V6.0.1-lr`."""
    raw = str(version or PIPELINE_VERSION).strip() or PIPELINE_VERSION
    m = re.match(r"^v?(\d+)\.(\d+)(?:\.(\d+))?(.*)$", raw, flags=re.IGNORECASE)
    if m:
        major, minor, patch, rest = m.group(1), m.group(2), m.group(3), m.group(4) or ""
        if patch is not None and patch != "0":
            return f"V{major}.{minor}.{patch}{rest}"
        return f"V{major}.{minor}{rest}"
    return raw.upper() if raw.lower().startswith("v") else f"V{raw}"


def format_song_ini_title(
    raw_name: str,
    version: str = PIPELINE_VERSION,
    *,
    include_version_prefix: bool = False,
) -> str:
    """Format an in-game `song.ini` title cleanly (stripping version/build tags; opt-in `V<major>.<minor>` prefix)."""
    clean = strip_version_and_build_tags(raw_name)
    if not include_version_prefix:
        return clean
    prefix = format_song_ini_version_prefix(version)
    return f"{prefix} {clean}" if clean else prefix


def _parse_folder_version_key(folder_name: str, folder_path: str = "") -> tuple[tuple[int, int, int], int, float, str]:
    """
    Rank an `Output/<song>` folder from newest to oldest by:
      1. Semantic version tuple `(major, minor, patch)` (`(0, 0, 0)` for legacy un-suffixed folders)
      2. Clean `(vX.Y.Z)` suffix flag (`1` for canonical `(vX.Y.Z)` folders, `0` for `[YYYYMMDD_HHMM_...]` or un-suffixed)
      3. `notes.mid` modification time (falling back to folder mtime)
      4. Folder name tie-breaker
    """
    s = str(folder_name or "").strip()
    has_build_bracket = bool(re.search(r"\[\d{8}_\d{4}[^\]]*\]\s*$", s))
    m_paren = re.search(r"\(v(\d+)(?:\.(\d+))?(?:\.(\d+))?[a-zA-Z0-9_.-]*\)\s*$", s, flags=re.IGNORECASE)
    if not m_paren:
        s_no_bracket = re.sub(r"\s+\[\d{8}_\d{4}[^\]]*\]\s*$", "", s)
        m_paren = re.search(
            r"\(v(\d+)(?:\.(\d+))?(?:\.(\d+))?[a-zA-Z0-9_.-]*\)\s*$", s_no_bracket, flags=re.IGNORECASE
        )

    if m_paren:
        semver = (
            int(m_paren.group(1) or 0),
            int(m_paren.group(2) or 0),
            int(m_paren.group(3) or 0),
        )
        is_clean_ver = 0 if has_build_bracket else 1
    else:
        m_brk = re.search(r"\[[^\]]*?v(\d+)(?:\.(\d+))?(?:\.(\d+))?[^\]]*\]\s*$", s, flags=re.IGNORECASE)
        if m_brk:
            semver = (
                int(m_brk.group(1) or 0),
                int(m_brk.group(2) or 0),
                int(m_brk.group(3) or 0),
            )
        else:
            semver = (0, 0, 0)
        is_clean_ver = 0

    mtime = 0.0
    if folder_path and os.path.isdir(folder_path):
        notes_p = os.path.join(folder_path, "notes.mid")
        try:
            mtime = float(os.path.getmtime(notes_p) if os.path.isfile(notes_p) else os.path.getmtime(folder_path))
        except Exception:
            mtime = 0.0

    return (semver, is_clean_ver, mtime, s)


def _dir_size_bytes(dir_path: str) -> int:
    total = 0
    for root, _, files in os.walk(dir_path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
            except Exception:
                pass
    return total


def _disabled_ogg_stems_for_kept_dir(kept_dir: str) -> set[str]:
    """
    Inspect `kept_dir/song.ini` so `prune_old_song_outputs` never resurrects `.ogg` stems
    (`keys.ogg`, `vocals.ogg`, `drums.ogg`, `guitar.ogg`, `bass.ogg`) that were intentionally
    omitted/deleted for disabled parts (`diff_<part> = -1`).
    """
    disabled: set[str] = set()
    ini_p = os.path.join(kept_dir, "song.ini")
    if not os.path.isfile(ini_p):
        return disabled
    try:
        with open(ini_p, "r", encoding="utf-8", errors="replace") as f_ini:
            txt = f_ini.read()
    except Exception:
        return disabled
    part_to_ogg = (
        ("diff_keys", "keys.ogg"),
        ("diff_vocals", "vocals.ogg"),
        ("diff_drums", "drums.ogg"),
        ("diff_guitar", "guitar.ogg"),
        ("diff_bass", "bass.ogg"),
    )
    for ini_key, ogg_fn in part_to_ogg:
        m = re.search(rf"^\s*{ini_key}\s*=\s*(-?\d+)\s*$", txt, flags=re.MULTILINE | re.IGNORECASE)
        if m and int(m.group(1)) < 0:
            disabled.add(ogg_fn)
    return disabled


def prune_old_song_outputs(
    output_root: str,
    song_id: str | None = None,
    keep_versions: int = 2,
    dry_run: bool = False,
    organize_buckets: bool | None = None,
) -> dict:
    """
    Rolling N-Version `Output/` Retention (`keep_versions=2` by default):
      - Groups folders across `output_root/Current`, `output_root/Previous`, and legacy flat
        `output_root` by canonical base `song_id` (stripping trailing `(vX.Y.Z)` version tags
        and `[YYYYMMDD_HHMM_...]` build tags).
      - Ranks each song's folders from newest to oldest by parsed semantic version `(major, minor, patch)`
        (with un-suffixed folders treated as older `(0, 0, 0)`), breaking ties by `notes.mid` mtime.
      - Keeps the top `keep_versions` (`2`) most recent folders per song.
      - Before deleting any `3rd+` older folder, checks every `.ogg` (`> 10 KB`) and `album.png` in the
        older folder and copies any missing asset forward into ALL kept folders so donor seeding is
        100% preserved (Hard Guardrail #1).
      - When bucket organization is active (`organize_buckets=True`, or when
        `Current Charts/`/`Previous Charts/` already exists under `output_root`),
        places `kept[0]` in `Output/Current Charts/` and `kept[1:]` in `Output/Previous Charts/`.
      - Removes the `3rd+` older folders and reports reclaimed disk space in bytes/MB/GB.
    """
    keep_n = max(1, int(keep_versions))
    if not output_root or not os.path.isdir(output_root):
        return {
            "output_root": str(output_root or ""),
            "keep_versions": keep_n,
            "dry_run": bool(dry_run),
            "songs_scanned": 0,
            "kept_count": 0,
            "removed_count": 0,
            "removed_folders": [],
            "copied_assets_count": 0,
            "copied_assets": [],
            "moved_count": 0,
            "moved_folders": [],
            "reclaimed_bytes": 0,
            "reclaimed_mb": 0.0,
            "reclaimed_gb": 0.0,
        }

    eff_organize = (
        bool(organize_buckets)
        if organize_buckets is not None
        else (
            os.path.isdir(os.path.join(output_root, OUTPUT_CURRENT_SUBDIR))
            or os.path.isdir(os.path.join(output_root, OUTPUT_PREVIOUS_SUBDIR))
        )
    )

    target_base_low: set[str] = set()
    if song_id and str(song_id).strip():
        clean_target = strip_version_and_build_tags(str(song_id).strip())
        clean_no_b = strip_benchmark_prefix(clean_target)
        for t in (clean_target, clean_no_b):
            if t:
                target_base_low.add(t.lower())

    groups: dict[str, list[tuple[str, str]]] = {}
    for entry, full_p in iter_packaged_song_dirs(output_root):
        base_id = strip_version_and_build_tags(entry)
        if not base_id:
            continue
        if target_base_low:
            base_no_b = strip_benchmark_prefix(base_id)
            if base_id.lower() not in target_base_low and base_no_b.lower() not in target_base_low:
                continue
        groups.setdefault(base_id, []).append((entry, full_p))

    total_kept = 0
    removed_folders: list[str] = []
    copied_assets: list[str] = []
    moved_folders: list[str] = []
    total_reclaimed_bytes = 0

    for base_id in sorted(groups.keys()):
        items = groups[base_id]
        # Rank valid builds containing a non-empty `notes.mid` strictly ahead of incomplete/crashed folders
        def _prune_rank_key(it: tuple[str, str]):
            mid_cand = os.path.join(it[1], "notes.mid")
            has_valid_mid = 1 if (os.path.isfile(mid_cand) and os.path.getsize(mid_cand) > 0) else 0
            return (has_valid_mid, _parse_folder_version_key(it[0], it[1]))

        ranked = sorted(items, key=_prune_rank_key, reverse=True)
        kept = ranked[:keep_n]
        older = ranked[keep_n:]
        total_kept += len(kept)
        # Also clean any stale disabled `.ogg` stems already sitting inside kept folders
        kept_disabled_map = {
            kept_dir: _disabled_ogg_stems_for_kept_dir(kept_dir)
            for _kept_name, kept_dir in kept
        }
        if not dry_run:
            for _kept_name, kept_dir in kept:
                for dis_ogg in kept_disabled_map.get(kept_dir, set()):
                    stale_p = os.path.join(kept_dir, dis_ogg)
                    if os.path.isfile(stale_p):
                        try:
                            os.remove(stale_p)
                        except Exception:
                            pass

        # Hard Guardrail #1: Forward-copy any missing active .ogg (> 10 KB) or album.png from older folders
        # into kept folders (skipping parts explicitly disabled in kept_dir/song.ini) before deleting older folders.
        if older:
            seeded_targets: set[tuple[str, str]] = set()
            for old_name, old_dir in older:
                donor_assets: list[tuple[str, str, int]] = []
                try:
                    for fn in sorted(os.listdir(old_dir)):
                        src_fp = os.path.join(old_dir, fn)
                        if not os.path.isfile(src_fp):
                            continue
                        fn_low = fn.lower()
                        sz = os.path.getsize(src_fp)
                        if fn_low.endswith(".ogg") and sz > 10240:
                            donor_assets.append((fn, src_fp, 10240))
                        elif fn_low == "album.png" and sz > 0:
                            donor_assets.append((fn, src_fp, 1))
                except Exception:
                    continue

                all_verified = True
                for fn, src_fp, min_sz in donor_assets:
                    fn_low = fn.lower()
                    for kept_name, kept_dir in kept:
                        if fn_low in kept_disabled_map.get(kept_dir, set()):
                            continue
                        # Never overwrite or forward-copy an unfolded/folded song.ogg across mismatched stem parity
                        if fn_low == "song.ogg":
                            parity_mismatch = False
                            for st_ogg in ("keys.ogg", "drums.ogg", "bass.ogg", "guitar.ogg", "vocals.ogg"):
                                old_has_st = os.path.isfile(os.path.join(old_dir, st_ogg))
                                kept_wants_st = st_ogg not in kept_disabled_map.get(kept_dir, set())
                                if old_has_st != kept_wants_st:
                                    parity_mismatch = True
                                    break
                            if parity_mismatch:
                                continue
                        dst_fp = os.path.join(kept_dir, fn)
                        has_valid = (
                            (kept_dir, fn.lower()) in seeded_targets
                            or (os.path.isfile(dst_fp) and os.path.getsize(dst_fp) >= min_sz)
                        )
                        if not has_valid:
                            if not dry_run:
                                try:
                                    shutil.copy2(src_fp, dst_fp)
                                except Exception:
                                    all_verified = False
                                    break
                                if not (os.path.isfile(dst_fp) and os.path.getsize(dst_fp) >= min_sz):
                                    all_verified = False
                                    break
                            seeded_targets.add((kept_dir, fn.lower()))
                            copied_assets.append(f"{old_name}/{fn} -> {kept_name}/{fn}")
                    if not all_verified:
                        break

                if not all_verified:
                    continue

                folder_bytes = _dir_size_bytes(old_dir)
                if not dry_run:
                    try:
                        shutil.rmtree(old_dir)
                    except Exception:
                        continue
                removed_folders.append(old_name)
                total_reclaimed_bytes += folder_bytes

        if eff_organize and kept:
            for k_idx, (kept_name, kept_dir) in enumerate(kept):
                target_bucket = OUTPUT_CURRENT_SUBDIR if k_idx == 0 else OUTPUT_PREVIOUS_SUBDIR
                target_parent = os.path.join(output_root, target_bucket)
                target_dir = os.path.join(target_parent, kept_name)
                if os.path.abspath(kept_dir) == os.path.abspath(target_dir):
                    continue
                if os.path.exists(target_dir):
                    continue
                if not dry_run:
                    try:
                        os.makedirs(target_parent, exist_ok=True)
                        shutil.move(kept_dir, target_dir)
                    except Exception:
                        continue
                moved_folders.append(f"{target_bucket}/{kept_name}")

    return {
        "output_root": output_root,
        "keep_versions": keep_n,
        "dry_run": bool(dry_run),
        "songs_scanned": len(groups),
        "kept_count": total_kept,
        "removed_count": len(removed_folders),
        "removed_folders": removed_folders,
        "copied_assets_count": len(copied_assets),
        "copied_assets": copied_assets,
        "moved_count": len(moved_folders),
        "moved_folders": moved_folders,
        "reclaimed_bytes": total_reclaimed_bytes,
        "reclaimed_mb": round(total_reclaimed_bytes / (1024.0 * 1024.0), 2),
        "reclaimed_gb": round(total_reclaimed_bytes / (1024.0 * 1024.0 * 1024.0), 3),
    }


def find_donor_output_dirs(out_dir: str, song_id: str = "") -> list[str]:
    """
    Locate existing un-suffixed `Output/<song_id>` (preferred first) and prior versioned/timestamped
    sibling folders across `Output/Current Charts/`, `Output/Previous Charts/`, and legacy flat `Output/`
    for instant `.ogg` and `album.png` seeding.
    """
    abs_out = os.path.abspath(out_dir)
    parent_dir = os.path.dirname(abs_out)
    search_root = os.path.dirname(parent_dir) if is_output_bucket_dir(os.path.basename(parent_dir)) else parent_dir
    if not os.path.isdir(search_root):
        return []

    raw_folder = os.path.basename(abs_out)
    stripped_folder = strip_version_and_build_tags(raw_folder)
    stripped_no_b = strip_benchmark_prefix(stripped_folder)
    stripped_song_id = strip_benchmark_prefix(strip_version_and_build_tags(song_id or ""))

    # Also support generic ` [tag]` suffix stripping as secondary prefix match without colliding distinct titles
    generic_prefix = stripped_no_b.split(" [")[0].strip().lower()
    generic_id = stripped_song_id.split(" [")[0].strip().lower()
    exact_targets_low = {
        x.lower() for x in (stripped_folder, stripped_no_b, stripped_song_id) if x
    }

    exact_unsuffixed: list[str] = []
    other_matches: list[tuple[float, str]] = []
    for entry, cand_d in iter_packaged_song_dirs(search_root):
        if os.path.abspath(cand_d) == abs_out:
            continue
        entry_low = entry.strip().lower()
        if entry_low in exact_targets_low:
            exact_unsuffixed.append(cand_d)
            continue

        d_stripped = strip_version_and_build_tags(entry)
        d_no_b = strip_benchmark_prefix(d_stripped)
        d_gen = d_no_b.split(" [")[0].strip().lower()
        is_match = (d_stripped.lower() in exact_targets_low) or (d_no_b.lower() in exact_targets_low)
        if not is_match and ("[" in entry and not ("[" in stripped_no_b)):
            is_match = (bool(generic_id) and d_gen == generic_id) or (
                bool(generic_prefix) and d_gen == generic_prefix
            )
        if is_match:
            try:
                mt = os.path.getmtime(cand_d)
            except Exception:
                mt = 0.0
            other_matches.append((mt, cand_d))

    other_matches.sort(key=lambda x: x[0], reverse=True)
    return exact_unsuffixed + [d for _, d in other_matches]

TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920  # 4 beats * 480 ticks
BEAT_NOTE_LEN = 60
NOTE_VELOCITY = 100
FIRST_GEM_MIN_SEC = 2.50

DRUMS_TRACK = 3
DRUMS_CHANNEL = 10
KEYS_TRACK = 4
KEYS_CHANNEL = 3
EVENTS_TRACK = 5
EVENTS_CHANNEL = 1
BEAT_TRACK = 6
BEAT_CHANNEL = 1

PITCH_OVERDRIVE = 116
DRUM_FILL_PITCHES = [Pitch(120), Pitch(121), Pitch(122), Pitch(123), Pitch(124)]
PITCH_BEAT_DOWNBEAT = Pitch(12)
PITCH_BEAT_SUBBEAT = Pitch(13)

PRACTICE_SECTIONS = [
    "[prc_intro]",
    "[prc_verse_1]",
    "[prc_chorus_1]",
    "[prc_verse_2]",
    "[prc_chorus_2]",
    "[prc_bridge]",
    "[prc_main_riff]",
    "[prc_outro]",
]


def find_ffmpeg_executable() -> str | None:
    """Locate ffmpeg executable via bundled app binaries, env override, PATH, or Windows/Conda paths."""
    env_bin = os.environ.get("AUTOCHARTER_FFMPEG_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin):
        return env_bin

    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    meipass = getattr(sys, "_MEIPASS", "") or ""
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    bundled_candidates = [
        os.path.join(meipass, "bin", exe_name) if meipass else "",
        os.path.join(py_dir, "bin", exe_name),
        os.path.join(py_dir, "_internal", "bin", exe_name),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", exe_name),
    ]
    for bc in bundled_candidates:
        if bc and os.path.isfile(bc):
            return bc

    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    home_dir = os.path.expanduser("~")
    candidates = [
        os.path.join(py_dir, "Library", "bin", exe_name),
        os.path.join(home_dir, "miniconda3", "envs", "autocharter", "Library", "bin", exe_name),
        os.path.join(home_dir, "miniconda3", "Library", "bin", exe_name),
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def find_ffprobe_executable() -> str | None:
    """Locate ffprobe executable via bundled app binaries, env override, PATH, or alongside ffmpeg."""
    env_bin = os.environ.get("AUTOCHARTER_FFPROBE_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    shared = _crp_find_ffprobe()
    if shared:
        return shared
    ffmpeg_exe = find_ffmpeg_executable()
    if ffmpeg_exe:
        exe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        cand = os.path.join(os.path.dirname(ffmpeg_exe), exe_name)
        if os.path.isfile(cand):
            return cand
    return None


def extract_audio_metadata(
    audio_path: str | None,
    fallback_id: str = "",
    artist_hint: str = "",
    album_hint: str = "",
) -> dict:
    """
    Extract ID3 / container metadata (`name`, `artist`, `album`, `genre`, `year`, `album_track`)
    via `ffprobe`, falling back to filename (`NN - Title`) and
    parent folder hierarchy (`Artist/Album/NN - Title.mp3`).
    """
    import re
    import json

    base_str = fallback_id
    if not base_str and audio_path:
        base_str = os.path.splitext(os.path.basename(audio_path))[0]

    default_track_num = None
    default_title = base_str
    m_fn = re.match(r"^\s*(\d{1,3})\s*[-._)\s]+\s*(.+?)\s*$", base_str)
    if m_fn:
        default_track_num = int(m_fn.group(1))
        default_title = m_fn.group(2).strip()

    if audio_path and not (artist_hint and album_hint):
        parent_dir = os.path.dirname(os.path.abspath(audio_path))
        parent_name = os.path.basename(parent_dir)
        grandparent_dir = os.path.dirname(parent_dir)
        grandparent_name = os.path.basename(grandparent_dir)
        _NON_ARTIST_DIRS = {
            "test songs",
            "benchmark songs",
            "autocharter",
            "output",
            "output_archive",
            "stems_demucs",
            "htdemucs_6s",
        }
        if parent_name.lower() not in _NON_ARTIST_DIRS:
            if grandparent_name and grandparent_name.lower() not in _NON_ARTIST_DIRS:
                artist_hint = artist_hint or grandparent_name
                album_hint = album_hint or parent_name
            else:
                artist_hint = artist_hint or parent_name
                album_hint = album_hint or parent_name

    meta = {
        "name": default_title or fallback_id or "Unknown Track",
        "artist": artist_hint or "Unknown Artist",
        "album": album_hint or "Unknown Album",
        "genre": "",
        "year": "",
        "album_track": default_track_num,
    }

    if not audio_path or not os.path.exists(audio_path):
        return meta

    pr_meta = probe_audio_ffprobe(audio_path, timeout=15.0)
    raw_tags = dict(pr_meta.get("tags") or {})

    if raw_tags.get("title"):
        meta["name"] = raw_tags["title"]
    if raw_tags.get("artist") or raw_tags.get("album_artist") or raw_tags.get("albumartist"):
        meta["artist"] = (
            raw_tags.get("artist")
            or raw_tags.get("album_artist")
            or raw_tags.get("albumartist")
            or meta["artist"]
        )
    if raw_tags.get("album"):
        meta["album"] = raw_tags["album"]
    if raw_tags.get("genre"):
        meta["genre"] = raw_tags["genre"]

    date_raw = raw_tags.get("date") or raw_tags.get("year") or raw_tags.get("tyer") or ""
    if date_raw:
        m_yr = re.search(r"\b(19\d{2}|20\d{2})\b", date_raw)
        meta["year"] = m_yr.group(1) if m_yr else date_raw[:4]

    trk_raw = raw_tags.get("track") or raw_tags.get("tracknumber") or raw_tags.get("trck") or ""
    if trk_raw:
        m_trk = re.match(r"^\s*(\d+)", trk_raw)
        if m_trk:
            meta["album_track"] = int(m_trk.group(1))

    return meta


def export_album_art(
    audio_path: str | None,
    out_dir: str,
    album_dir: str | None = None,
    song_id: str = "",
) -> str | None:
    """
    Copy or extract album cover art into `<out_dir>/album.png` from either:
      0. An existing `<out_dir>/album.png` or un-suffixed base `Output/<song_id>/album.png` (`0` ffmpeg calls),
      1. A folder image (`album.png`, `cover.png`, `folder.jpg`, `cover.jpg`, `album.jpg`) in `album_dir`
         (or the directory containing `audio_path`), or
      2. Embedded ID3 APIC / MP4 / FLAC cover art inside `audio_path` via `ffmpeg`.
    Returns path to `album.png` if created, else `None`.
    """
    os.makedirs(out_dir, exist_ok=True)
    dst_png = os.path.join(out_dir, "album.png")
    if os.path.isfile(dst_png) and os.path.getsize(dst_png) > 1024:
        return dst_png

    for donor_d in find_donor_output_dirs(out_dir, song_id=song_id):
        donor_png = os.path.join(donor_d, "album.png")
        if os.path.isfile(donor_png) and os.path.getsize(donor_png) > 1024:
            shutil.copy2(donor_png, dst_png)
            return dst_png

    ffmpeg_exe = find_ffmpeg_executable()

    search_dirs = []
    if album_dir and os.path.isdir(album_dir):
        search_dirs.append(album_dir)
    if audio_path and os.path.exists(audio_path):
        a_dir = os.path.dirname(os.path.abspath(audio_path))
        if a_dir not in search_dirs:
            search_dirs.append(a_dir)

    candidate_names = (
        "album.png",
        "cover.png",
        "folder.png",
        "front.png",
        "folder.jpg",
        "cover.jpg",
        "album.jpg",
        "front.jpg",
        "folder.jpeg",
        "cover.jpeg",
        "album.jpeg",
    )
    for s_dir in search_dirs:
        try:
            entries_lower = {f.lower(): os.path.join(s_dir, f) for f in os.listdir(s_dir)}
        except Exception:
            continue
        for c_name in candidate_names:
            if c_name in entries_lower:
                src_img = entries_lower[c_name]
                if src_img.lower().endswith(".png"):
                    shutil.copy2(src_img, dst_png)
                    return dst_png
                if ffmpeg_exe:
                    res = subprocess.run(
                        [ffmpeg_exe, "-y", "-loglevel", "error", "-i", src_img, "-frames:v", "1", dst_png],
                        capture_output=True,
                        check=False,
                    )
                    if res.returncode == 0 and os.path.exists(dst_png) and os.path.getsize(dst_png) > 0:
                        return dst_png

    if audio_path and os.path.exists(audio_path) and ffmpeg_exe:
        res = subprocess.run(
            [ffmpeg_exe, "-y", "-loglevel", "error", "-i", audio_path, "-an", "-frames:v", "1", dst_png],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0 and os.path.exists(dst_png) and os.path.getsize(dst_png) > 0:
            return dst_png
        if os.path.exists(dst_png) and os.path.getsize(dst_png) == 0:
            try:
                os.remove(dst_png)
            except Exception:
                pass

    return None


def _extract_meter_from_score(score: EventList) -> tuple[int, int, int, int]:
    """
    Extract Track-0 time signature `(time_sig_num, time_sig_den, beats_per_bar, ticks_per_measure)`
    from `M_TIMESIG` (handling pytakt `TimeSignatureEvent` with `numerator()`/`denominator()` or
    `bytes` `b'\\x03\\x02\\x18\\x08'` as well as tuple/list meta payloads).
    Defaults to `(4, 4, 4, 1920)` when no time signature meta event is present.
    """
    for ev in score.stream():
        if getattr(ev, "mtype", None) == pt.M_TIMESIG:
            try:
                num: int | None = None
                den: int | None = None
                if callable(getattr(ev, "numerator", None)) and callable(getattr(ev, "denominator", None)):
                    num = int(ev.numerator())
                    den = int(ev.denominator())
                else:
                    val = getattr(ev, "value", None)
                    if isinstance(val, (bytes, bytearray)) and len(val) >= 2:
                        num = int(val[0])
                        den = 1 << int(val[1])
                    elif isinstance(val, (tuple, list)) and len(val) >= 2:
                        num = int(val[0])
                        raw_d = int(val[1])
                        den = (
                            (1 << raw_d)
                            if (0 <= raw_d <= 5 and len(val) >= 4)
                            else (raw_d if raw_d in (2, 4, 8, 16) else (1 << max(0, min(5, raw_d))))
                        )
                if num is not None and den is not None and num >= 2 and den in (2, 4, 8, 16):
                    ticks_per_m = max(2 * TICKS_PER_BEAT, int(round(num * (4.0 * TICKS_PER_BEAT / float(den)))))
                    beats_per_b = max(2, int(round(ticks_per_m / float(TICKS_PER_BEAT))))
                    return num, den, beats_per_b, ticks_per_m
            except Exception:
                pass
    return 4, 4, 4, TICKS_PER_MEASURE


def build_musical_crowd_and_sections(
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    total_measures: int,
    first_measure_idx: int,
    last_active_measure_idx: int,
    ticks_per_measure: int,
    beats_per_bar: int,
    time_sig_num: int,
    time_sig_den: int,
    playable_notes: list,
    drums_tk: int | None,
    active_tracks: set[str],
    vocal_summary: dict,
    stem_dir: str | None = None,
    audio_path: str | None = None,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """
    v5.7.0 Energy- & Groove-Aware Crowd Choreography Director + Audio-Segmented `[prc_*]` Sections:
      1. Computes bar-aligned full-band RMS energy, per-stem RMS (`drums`, `guitar`, `piano`, `vocals`),
         drum backbeat/groove regularity, local tempo stability, and bar-synchronous 12-bin chroma.
      2. Emits `[crowd_mellow]` / `[crowd_normal]` / `[crowd_intense]` dynamically at structural
         boundaries, and gates `[crowd_clap]` STRICTLY inside sustained (`>= 4` bars), high-energy,
         steady-drum-groove chorus/climax sections (outside intro/outro and rubato/quiet/drumless
         passages), immediately cutting back to `[crowd_noclap]` at every exit barline!
      3. When lyric `[Section]` markers are absent, segments structural boundaries via bar-synchronous
         chroma + energy checkerboard novelty and assigns neutral official RB3 tags
         (`[prc_intro]`, `[prc_verse_*]`, `[prc_chorus_*]`, `[prc_bridge]`, `[prc_main_riff]`, `[prc_outro]`).
    Returns: `(crowd_events, section_events)` as sorted `(tick, text_marker)` lists.
    """
    n_bars = max(1, int(total_measures))
    bar_ticks = max(2 * TICKS_PER_BEAT, int(ticks_per_measure))
    first_m = max(0, min(int(first_measure_idx), n_bars - 1))
    last_m = max(first_m, min(int(last_active_measure_idx), n_bars - 1))

    # Map bar boundaries to seconds via beat_times / beat_ticks
    bar_start_ticks = np.arange(n_bars + 1, dtype=np.float64) * float(bar_ticks)
    if len(beat_times) >= 2 and len(beat_ticks) >= 2:
        bar_start_secs = np.interp(bar_start_ticks, beat_ticks.astype(np.float64), beat_times.astype(np.float64))
    else:
        bar_start_secs = bar_start_ticks / float(TICKS_PER_BEAT) * 0.5

    # Local bar tempo stability (detects rubato / ritardando / accelerando bars where clapping feels awkward)
    bar_tempo_stable = np.ones(n_bars, dtype=bool)
    if len(beat_times) >= 3:
        bt_diffs = np.diff(beat_times)
        bt_bpms = 60.0 / np.maximum(bt_diffs, 1e-4)
        for m in range(n_bars):
            b0 = int(round((m * bar_ticks) / float(TICKS_PER_BEAT)))
            b1 = int(round(((m + 1) * bar_ticks) / float(TICKS_PER_BEAT)))
            lo_i = max(0, min(b0, len(bt_bpms) - 1))
            hi_i = max(lo_i + 1, min(b1, len(bt_bpms)))
            seg_bpms = bt_bpms[lo_i:hi_i]
            if seg_bpms.size >= 2 and (float(np.max(seg_bpms) - np.min(seg_bpms)) > 12.0):
                bar_tempo_stable[m] = False

    # Inspect per-bar MIDI note activity & drum groove stability
    bar_note_density = np.zeros(n_bars, dtype=np.float64)
    drum_kicks_bar = np.zeros(n_bars, dtype=np.int32)
    drum_snares_bar = np.zeros(n_bars, dtype=np.int32)
    drum_toms_bar = np.zeros(n_bars, dtype=np.int32)
    drum_total_bar = np.zeros(n_bars, dtype=np.int32)
    for ev in playable_notes:
        if not isinstance(ev, NoteEvent):
            continue
        t_ev = int(ev.t)
        m_i = t_ev // bar_ticks
        if not (0 <= m_i < n_bars):
            continue
        p_ev = int(ev.n)
        tk_ev = int(getattr(ev, "tk", -1))
        if 96 <= p_ev <= 100 or (48 <= p_ev <= 72 and tk_ev != drums_tk):
            bar_note_density[m_i] += 1.0
        if drums_tk is not None and tk_ev == drums_tk:
            if p_ev == 96:
                drum_kicks_bar[m_i] += 1
                drum_total_bar[m_i] += 1
            elif p_ev == 97:
                drum_snares_bar[m_i] += 1
                drum_total_bar[m_i] += 1
            elif 98 <= p_ev <= 100:
                drum_total_bar[m_i] += 1
            elif 110 <= p_ev <= 112:
                drum_toms_bar[m_i] += 1

    # Bar-aligned audio RMS & chroma (fast 11025 Hz read directly from stem_dir / mix)
    bar_rms = np.zeros(n_bars, dtype=np.float64)
    stem_bar_rms: dict[str, np.ndarray] = {}
    bar_chroma = np.zeros((12, n_bars), dtype=np.float64)
    audio_loaded = False

    def _bar_rms_from_wav(wav_p: str) -> tuple[np.ndarray | None, np.ndarray | None, int]:
        if not wav_p or not os.path.isfile(wav_p):
            return None, None, 0
        try:
            info_w = sf.info(wav_p)
            sr_orig = int(info_w.samplerate)
            step = max(1, sr_orig // 11025)
            y_full, _ = load_cached_audio_2d(wav_p)
            mono = np.mean(y_full[::step], axis=1).astype(np.float32)
            sr_ds = float(sr_orig) / float(step)
            out_r = np.zeros(n_bars, dtype=np.float64)
            n_m = len(mono)
            for m in range(n_bars):
                i0 = max(0, min(n_m, int(round(bar_start_secs[m] * sr_ds))))
                i1 = max(i0, min(n_m, int(round(bar_start_secs[m + 1] * sr_ds))))
                if i1 > i0:
                    out_r[m] = float(np.sqrt(np.mean(mono[i0:i1] ** 2)))
            return out_r, mono, int(round(sr_ds))
        except Exception:
            return None, None, 0

    mix_mono: np.ndarray | None = None
    mix_sr_ds = 0
    if stem_dir and os.path.isdir(stem_dir):
        for s_key, s_fn in (
            ("drums", "drums.wav"),
            ("guitar", "guitar.wav"),
            ("bass", "bass.wav"),
            ("piano", "piano.wav"),
            ("vocals", "vocals.wav"),
            ("other", "other.wav"),
        ):
            r_arr, y_ds, sr_d = _bar_rms_from_wav(os.path.join(stem_dir, s_fn))
            if r_arr is not None:
                stem_bar_rms[s_key] = r_arr
        mix_cand = os.path.join(stem_dir, "mix_padded.wav")
        if not os.path.isfile(mix_cand) and audio_path and os.path.isfile(audio_path):
            mix_cand = audio_path
        r_mix, y_mix_ds, sr_mix_ds = _bar_rms_from_wav(mix_cand)
        if r_mix is not None and float(np.max(r_mix)) > 1e-5:
            bar_rms = r_mix
            mix_mono = y_mix_ds
            mix_sr_ds = sr_mix_ds
            audio_loaded = True
        elif stem_bar_rms:
            sum_sq = np.zeros(n_bars, dtype=np.float64)
            for r_s in stem_bar_rms.values():
                sum_sq += r_s ** 2
            bar_rms = np.sqrt(sum_sq)
            if float(np.max(bar_rms)) > 1e-5:
                audio_loaded = True

    if not audio_loaded:
        # Fallback cleanly to MIDI playable note density when no audio stems are provided (e.g. unit tests)
        bar_rms = bar_note_density.copy()

    if mix_mono is not None and mix_sr_ds >= 4000 and len(mix_mono) >= 4096:
        try:
            import librosa

            hop_c = 1024
            chroma_mat = librosa.feature.chroma_stft(y=mix_mono, sr=mix_sr_ds, n_fft=4096, hop_length=hop_c)
            if chroma_mat.shape[1] >= 4:
                fr_b = np.clip(
                    librosa.time_to_frames(bar_start_secs, sr=mix_sr_ds, hop_length=hop_c),
                    0,
                    chroma_mat.shape[1] - 1,
                )
                for m in range(n_bars):
                    f0 = int(fr_b[m])
                    f1 = max(f0 + 1, min(chroma_mat.shape[1], int(fr_b[m + 1])))
                    v_c = np.mean(chroma_mat[:, f0:f1], axis=1)
                    nrm = float(np.linalg.norm(v_c))
                    if nrm > 1e-8:
                        bar_chroma[:, m] = v_c / nrm
        except Exception:
            pass

    active_slice = bar_rms[first_m : last_m + 1]
    pos_rms = active_slice[active_slice > 1e-5]
    p85_rms = float(np.percentile(pos_rms, 85)) if pos_rms.size > 0 else 1.0
    p50_rms = float(np.percentile(pos_rms, 50)) if pos_rms.size > 0 else 0.5 * p85_rms
    rel_energy = bar_rms / max(p85_rms, 1e-8)

    # Vocal activity per bar (MIDI phrases + vocal stem RMS)
    bar_has_vocals = np.zeros(n_bars, dtype=bool)
    if vocal_summary.get("active") and vocal_summary.get("phrase_spans"):
        for sp in vocal_summary["phrase_spans"]:
            m0 = max(0, int(sp.start_tick) // bar_ticks)
            m1 = min(n_bars - 1, max(m0, int(sp.end_tick) // bar_ticks))
            bar_has_vocals[m0 : m1 + 1] = True
    elif "vocals" in stem_bar_rms:
        v_arr = stem_bar_rms["vocals"]
        v_pos = v_arr[v_arr > 1e-5]
        if v_pos.size > 0:
            v_thr = max(0.004, 0.30 * float(np.percentile(v_pos, 85)))
            bar_has_vocals = v_arr >= v_thr

    # Drum groove steadiness per bar (required for musical `[crowd_clap]`)
    drums_rms_arr = stem_bar_rms.get("drums")
    drums_rms_p80 = (
        float(np.percentile(drums_rms_arr[drums_rms_arr > 1e-5], 80))
        if (drums_rms_arr is not None and np.any(drums_rms_arr > 1e-5))
        else 0.0
    )
    bar_has_steady_groove = np.zeros(n_bars, dtype=bool)
    has_drum_track = drums_tk is not None and int(np.sum(drum_total_bar)) >= 8
    for m in range(n_bars):
        if not bar_tempo_stable[m]:
            continue
        if has_drum_track:
            steady_midi = (
                drum_kicks_bar[m] >= 1
                and drum_snares_bar[m] >= 1
                and drum_total_bar[m] >= max(2, beats_per_bar)
                and drum_toms_bar[m] < 3
            )
            steady_audio = (
                True
                if (drums_rms_arr is None or drums_rms_p80 <= 1e-5)
                else (float(drums_rms_arr[m]) >= 0.45 * drums_rms_p80)
            )
            bar_has_steady_groove[m] = bool(steady_midi and steady_audio)

    # ------------------------------------------------------------------
    # 1. Audio-Segmented Structural Practice Sections (`[prc_*]`)
    # ------------------------------------------------------------------
    section_events: list[tuple[int, str]] = []
    lyric_sec_markers = vocal_summary.get("section_markers") or []
    section_boundaries: list[int] = [first_m]

    if lyric_sec_markers:
        seen_m: set[int] = set()
        seen_sec_ticks: set[int] = set()
        tag_counts: dict[str, int] = {}
        max_sec_m = max(last_m, n_bars - 1)
        for sec_time_s, raw_tag in lyric_sec_markers:
            raw_tick = float(np.interp(sec_time_s, beat_times, beat_ticks))
            m_int = max(first_m, min(last_m, int(round(raw_tick / float(bar_ticks)))))
            while m_int in seen_m and m_int < max_sec_m:
                m_int += 1
            seen_m.add(m_int)
            sec_tick = m_int * bar_ticks
            while sec_tick in seen_sec_ticks and (sec_tick + TICKS_PER_BEAT) < n_bars * bar_ticks:
                sec_tick += TICKS_PER_BEAT
            seen_sec_ticks.add(sec_tick)
            base_tag = raw_tag.strip("[]")
            tag_counts[base_tag] = tag_counts.get(base_tag, 0) + 1
            if tag_counts[base_tag] > 1 and not base_tag[-1].isdigit():
                final_sec = f"[{base_tag}_{tag_counts[base_tag]}]"
            else:
                final_sec = f"[{base_tag}]"
            section_events.append((sec_tick, final_sec))
            if m_int not in section_boundaries:
                section_boundaries.append(m_int)
        section_boundaries = sorted(set(section_boundaries))
    else:
        span_bars = max(1, last_m - first_m + 1)
        if span_bars <= 12:
            # Very short fixture / song: clean 2-4 sections
            n_sec_short = min(4, max(2, span_bars // 4))
            b_pts = sorted({int(x) for x in np.linspace(first_m, max(first_m + 1, last_m - 1), n_sec_short, dtype=int)})
            section_boundaries = b_pts
        else:
            # Build bar-synchronous feature matrix: [12 chroma + 2 energy + 4 stem ratios]
            feat_rows = [bar_chroma]
            feat_rows.append(np.clip(rel_energy, 0.0, 2.0)[None, :] * 0.75)
            feat_rows.append(bar_has_vocals.astype(np.float64)[None, :] * 0.60)
            for s_k in ("drums", "guitar", "piano", "vocals"):
                if s_k in stem_bar_rms:
                    sv = stem_bar_rms[s_k]
                    sp = float(np.percentile(sv[sv > 1e-5], 85)) if np.any(sv > 1e-5) else 1.0
                    feat_rows.append(np.clip(sv / max(sp, 1e-6), 0.0, 1.5)[None, :] * 0.45)
            F = np.vstack(feat_rows)
            norms = np.linalg.norm(F, axis=0, keepdims=True)
            F_norm = F / np.maximum(norms, 1e-8)
            S = np.clip(F_norm.T @ F_norm, -1.0, 1.0)

            # 4-bar Gaussian-tapered checkerboard novelty kernel
            L_k = 4
            g_1d = np.exp(-0.5 * (np.arange(-L_k, L_k) / (0.6 * L_k)) ** 2)
            sign_1d = np.concatenate([-np.ones(L_k), np.ones(L_k)])
            K_chk = np.outer(sign_1d * g_1d, sign_1d * g_1d)
            K_chk = K_chk / max(float(np.sum(np.abs(K_chk))), 1e-8)

            nov = np.zeros(n_bars, dtype=np.float64)
            for m in range(first_m + L_k, max(first_m + L_k, last_m - L_k + 1)):
                patch = S[m - L_k : m + L_k, m - L_k : m + L_k]
                if patch.shape == K_chk.shape:
                    nov[m] = float(np.sum(patch * K_chk))
            nov = np.maximum(0.0, nov)

            # Pick peaks with >= 4-bar spacing (target ~6..11 boundaries across full song)
            target_bounds = int(np.clip(round(span_bars / 12.0), 5, 11))
            cand_peaks: list[tuple[float, int]] = []
            for m in range(first_m + 4, max(first_m + 4, last_m - 3)):
                if nov[m] >= nov[m - 1] and nov[m] >= nov[m + 1] and nov[m] > 1e-4:
                    # Gentle preference for 4-bar hypermeter offsets from first_m
                    hyper_bonus = 1.12 if ((m - first_m) % 4 == 0) else 1.0
                    cand_peaks.append((float(nov[m]) * hyper_bonus, m))
            cand_peaks.sort(reverse=True)
            chosen_b = [first_m]
            for _sc, m_pk in cand_peaks:
                if len(chosen_b) >= target_bounds:
                    break
                if all(abs(m_pk - prev_b) >= 4 for prev_b in chosen_b) and (last_m - m_pk) >= 3:
                    chosen_b.append(m_pk)
            # Ensure a clean outro anchor near the end when song is long enough
            outro_m = max(first_m + 4, last_m - max(4, min(8, span_bars // 10)))
            if all(abs(outro_m - prev_b) >= 4 for prev_b in chosen_b) and outro_m > chosen_b[-1]:
                chosen_b.append(outro_m)
            # Ensure no segment exceeds 24 bars by bisecting long spans on 4-bar grid
            chosen_b.sort()
            filled_b = [chosen_b[0]]
            for nxt_b in chosen_b[1:] + [last_m + 1]:
                while nxt_b - filled_b[-1] > 24:
                    mid_b = filled_b[-1] + ((nxt_b - filled_b[-1]) // 8) * 4
                    if mid_b <= filled_b[-1] + 3 or nxt_b - mid_b <= 3:
                        break
                    filled_b.append(mid_b)
                if nxt_b <= last_m:
                    filled_b.append(nxt_b)
            section_boundaries = sorted(set(filled_b))

        # Label each segment using real stem dominance, energy, vocal presence & self-similarity
        segs: list[tuple[int, int]] = []
        for idx_s, b0 in enumerate(section_boundaries):
            b1 = section_boundaries[idx_s + 1] if (idx_s + 1 < len(section_boundaries)) else (last_m + 1)
            segs.append((b0, max(b0 + 1, b1)))

        n_segs = len(segs)
        tag_counts_auto: dict[str, int] = {}
        seg_energies = [float(np.mean(rel_energy[s0:s1])) for s0, s1 in segs]
        med_seg_e = float(np.median(seg_energies)) if seg_energies else 0.75

        for idx_s, (s0, s1) in enumerate(segs):
            seg_e = seg_energies[idx_s]
            vox_frac = float(np.mean(bar_has_vocals[s0:s1]))
            pos_frac = float(s0 - first_m) / float(max(1, last_m - first_m))

            if idx_s == 0:
                base_tag = "prc_intro" if (vox_frac < 0.65 or n_segs >= 3) else "prc_verse"
            elif idx_s == n_segs - 1 and n_segs >= 2:
                base_tag = "prc_outro"
            elif vox_frac < 0.25 and vocal_summary.get("active"):
                # Neutral instrumental break label (leave explicit solo callouts to human charter)
                if pos_frac >= 0.45 and tag_counts_auto.get("prc_bridge", 0) == 0:
                    base_tag = "prc_bridge"
                else:
                    base_tag = "prc_main_riff"
            elif not vocal_summary.get("active"):
                # Pure instrumental song -> neutral energy/structure sections (no auto solo labels)
                if seg_e >= max(0.84, med_seg_e * 1.10):
                    base_tag = "prc_main_riff"
                elif pos_frac >= 0.50 and tag_counts_auto.get("prc_bridge", 0) == 0:
                    base_tag = "prc_bridge"
                else:
                    base_tag = "prc_verse"
            else:
                # Vocal segment: high-energy chorus vs lower-energy verse vs contrasting late bridge
                if seg_e >= max(0.80, med_seg_e * 1.05):
                    base_tag = "prc_chorus"
                elif (
                    0.52 <= pos_frac <= 0.82
                    and tag_counts_auto.get("prc_bridge", 0) == 0
                    and tag_counts_auto.get("prc_chorus", 0) >= 1
                ):
                    base_tag = "prc_bridge"
                else:
                    base_tag = "prc_verse"

            tag_counts_auto[base_tag] = tag_counts_auto.get(base_tag, 0) + 1
            cnt_t = tag_counts_auto[base_tag]
            if base_tag in ("prc_verse", "prc_chorus", "prc_main_riff"):
                sec_name = f"[{base_tag}_{cnt_t}]"
            elif cnt_t > 1:
                sec_name = f"[{base_tag}_{cnt_t}]"
            else:
                sec_name = f"[{base_tag}]"
            section_events.append((s0 * bar_ticks, sec_name))

    # ------------------------------------------------------------------
    # 2. Energy- & Groove-Aware Crowd Director (`[crowd_*]`)
    # ------------------------------------------------------------------
    crowd_events: list[tuple[int, str]] = []
    # Initial crowd mood at first_m (always starts `[crowd_noclap]`)
    intro_e = float(np.mean(rel_energy[first_m : min(n_bars, first_m + 2)]))
    init_mood = "[crowd_mellow]" if (intro_e < 0.62 or not has_drum_track) else "[crowd_normal]"
    crowd_events.append((first_m * bar_ticks, init_mood))
    crowd_events.append((first_m * bar_ticks, "[crowd_noclap]"))
    cur_mood = init_mood

    # Dynamic crowd mood changes evaluated strictly at clean section boundaries
    for idx_s, s0 in enumerate(section_boundaries):
        s1 = section_boundaries[idx_s + 1] if (idx_s + 1 < len(section_boundaries)) else (last_m + 1)
        if s0 <= first_m:
            continue
        seg_e = float(np.mean(rel_energy[s0 : max(s0 + 1, s1)]))
        seg_steady_frac = float(np.mean(bar_has_steady_groove[s0 : max(s0 + 1, s1)]))
        if seg_e < 0.56 or (not has_drum_track and seg_e < 0.72):
            want_mood = "[crowd_mellow]"
        elif seg_e >= 0.86 and (seg_steady_frac >= 0.50 or not has_drum_track):
            want_mood = "[crowd_intense]"
        else:
            want_mood = "[crowd_normal]"
        if want_mood != cur_mood:
            crowd_events.append((s0 * bar_ticks, want_mood))
            cur_mood = want_mood

    # Strict Musical `[crowd_clap]` Gate:
    # ONLY allow clapping inside sustained (>= 4 bars), high-energy, steady-drum-groove chorus/climax
    # windows strictly outside the intro (>= first_m + 4) and outro (<= last_m - 4).
    # Quiet verses, ballads, rubato sections, breakdowns, and drumless tracks get ZERO `[crowd_clap]`.
    is_triple_meter = (time_sig_num == 3 and time_sig_den == 4)
    bar_clap_floor = 0.88 if is_triple_meter else 0.80
    mean_clap_floor = 0.92 if is_triple_meter else 0.86
    min_clap_start = first_m + 4
    max_clap_end = last_m - 4  # exclusive bar index

    clap_windows: list[tuple[int, int]] = []
    if has_drum_track and (max_clap_end - min_clap_start) >= 4:
        # Check global groove stability & energy floor (reject sparse/quiet songs wholesale)
        eligible = np.zeros(n_bars, dtype=bool)
        for m in range(min_clap_start, max_clap_end):
            if bar_has_steady_groove[m] and rel_energy[m] >= bar_clap_floor:
                eligible[m] = True

        # Extract maximal contiguous eligible runs >= 4 bars
        cand_runs: list[tuple[float, int, int]] = []
        m_cur = min_clap_start
        while m_cur < max_clap_end:
            if not eligible[m_cur]:
                m_cur += 1
                continue
            r0 = m_cur
            while m_cur < max_clap_end and eligible[m_cur]:
                m_cur += 1
            r1 = m_cur
            if (r1 - r0) >= 4:
                # Snap run entry to a structural boundary or 4-bar phrase boundary when possible
                snapped_r0 = r0
                for sb in section_boundaries:
                    if r0 <= sb <= r1 - 4:
                        snapped_r0 = sb
                        break
                else:
                    rem4 = (snapped_r0 - first_m) % 4
                    if rem4 != 0 and (snapped_r0 + (4 - rem4)) <= r1 - 4:
                        snapped_r0 += 4 - rem4
                # Cap individual clap window to 8 bars (or 12 if long chorus) so clapping never drags on
                snapped_r1 = min(r1, snapped_r0 + 8)
                for sb in section_boundaries:
                    if snapped_r0 + 4 <= sb < snapped_r1:
                        snapped_r1 = sb
                        break
                run_mean_e = float(np.mean(rel_energy[snapped_r0:snapped_r1]))
                if (snapped_r1 - snapped_r0) >= 4 and run_mean_e >= mean_clap_floor:
                    cand_runs.append((run_mean_e * float(snapped_r1 - snapped_r0), snapped_r0, snapped_r1))

        # Select up to 3 non-overlapping chorus/climax clap windows spaced >= 8 bars apart
        cand_runs.sort(reverse=True)
        chosen_runs: list[tuple[int, int]] = []
        for _sc, r0, r1 in cand_runs:
            if len(chosen_runs) >= 3:
                break
            if all((r1 + 8 <= cr0 or r0 >= cr1 + 8) for cr0, cr1 in chosen_runs):
                chosen_runs.append((r0, r1))
        chosen_runs.sort()
        clap_windows = chosen_runs

    for r0, r1 in clap_windows:
        crowd_events.append((r0 * bar_ticks, "[crowd_clap]"))
        crowd_events.append((r1 * bar_ticks, "[crowd_noclap]"))

    # Deduplicate identical (tick, text) pairs while preserving chronological order
    seen_ce: set[tuple[int, str]] = set()
    clean_crowd: list[tuple[int, str]] = []
    for t_c, txt_c in sorted(crowd_events, key=lambda x: (x[0], 0 if "noclap" in x[1] else 1)):
        if (t_c, txt_c) not in seen_ce:
            seen_ce.add((t_c, txt_c))
            clean_crowd.append((t_c, txt_c))

    section_events.sort(key=lambda x: x[0])
    # Deduplicate same-tick `[prc_*]` collisions (keeping the final/most-specific section tag per tick)
    dedup_sec_by_tick: dict[int, str] = {}
    for t_s, txt_s in section_events:
        dedup_sec_by_tick[int(t_s)] = txt_s
    clean_sections = [(t_s, dedup_sec_by_tick[t_s]) for t_s in sorted(dedup_sec_by_tick.keys())]
    return clean_crowd, clean_sections


PROVENANCE_ENGINE_NAME: str = "7-Bit Rocker"
PROVENANCE_COPYRIGHT_OWNER: str = "Second Chance Audio LLC"
PROVENANCE_REPO_URL: str = "https://github.com/7bitRocker/7BitRocker"
DEFAULT_CHARTER: str = "7bitrocker.com"
DEFAULT_LOADING_PHRASE: str = "Charted with 7-Bit Rocker - 7bitrocker.com"


def compute_chart_provenance_fingerprint(
    score: EventList,
    version_label: str = PIPELINE_VERSION,
    target: str = DEFAULT_OUTPUT_TARGET,
) -> str:
    """Compute a deterministic 12-hex-char SHA-256 build fingerprint across sorted playable notes."""
    eff_ver = str(version_label or PIPELINE_VERSION).strip() or PIPELINE_VERSION
    eff_target = normalize_output_target(target)
    h = hashlib.sha256()
    h.update(f"7br|v1|{eff_ver}|{eff_target}".encode("utf-8"))
    note_tuples = sorted(
        (
            int(getattr(ev, "tk", 0)),
            int(ev.t),
            int(ev.n),
            int(ev.L),
        )
        for ev in score.stream()
        if isinstance(ev, NoteEvent)
    )
    for tk_n, t_n, p_n, l_n in note_tuples:
        h.update(f"|{tk_n},{t_n},{p_n},{l_n}".encode("ascii"))
    return h.hexdigest()[:12]


def build_midi_provenance_events(
    fingerprint: str,
    version_label: str = PIPELINE_VERSION,
    target: str = DEFAULT_OUTPUT_TARGET,
) -> list[MetaEvent]:
    """Build standard Track 0 SMF Copyright (`M_COPYRIGHT`) and Text (`M_TEXT`) provenance events."""
    eff_ver = str(version_label or PIPELINE_VERSION).strip() or PIPELINE_VERSION
    eff_target = normalize_output_target(target)
    fp = str(fingerprint or "").strip() or "000000000000"
    copyright_txt = (
        f"Generated by {PROVENANCE_ENGINE_NAME} ({eff_ver}) | "
        f"{PROVENANCE_COPYRIGHT_OWNER} | {PROVENANCE_REPO_URL}"
    )
    tag_txt = (
        f"7br_provenance=v1|engine={PROVENANCE_ENGINE_NAME}|ver={eff_ver}"
        f"|target={eff_target}|build={fp}"
    )
    return [
        MetaEvent(0, M_COPYRIGHT, copyright_txt, tk=0),
        MetaEvent(0, M_TEXT, tag_txt, tk=0),
    ]


def stamp_score_provenance(
    score: EventList,
    version_label: str = PIPELINE_VERSION,
    target: str = DEFAULT_OUTPUT_TARGET,
) -> tuple[EventList, str]:
    """
    Idempotently stamp Track 0 provenance metadata (`M_COPYRIGHT` + `M_TEXT`) onto `score`
    and return `(stamped_score, provenance_id)`.
    """
    eff_ver = str(version_label or PIPELINE_VERSION).strip() or PIPELINE_VERSION
    eff_target = normalize_output_target(target)
    kept: list[Any] = []
    for ev in score.stream():
        if getattr(ev, "mtype", None) == pt.M_EOT:
            continue
        if int(getattr(ev, "tk", 0)) == 0 and isinstance(ev, MetaEvent):
            mt = getattr(ev, "mtype", None)
            raw_v = getattr(ev, "value", "")
            val_s = raw_v.decode("utf-8", "ignore") if isinstance(raw_v, bytes) else str(raw_v or "")
            if mt == M_COPYRIGHT and val_s.startswith(f"Generated by {PROVENANCE_ENGINE_NAME}"):
                continue
            if mt == M_TEXT and val_s.startswith("7br_provenance="):
                continue
        kept.append(ev)

    fp = compute_chart_provenance_fingerprint(score, version_label=eff_ver, target=eff_target)
    prov_evs = build_midi_provenance_events(fp, version_label=eff_ver, target=eff_target)
    combined = kept + prov_evs
    combined.sort(key=lambda e: (int(getattr(e, "t", 0)), int(getattr(e, "tk", 0))))
    dur_val = getattr(score, "duration", None)
    if dur_val is None and hasattr(score, "get_duration"):
        try:
            dur_val = int(score.get_duration())
        except Exception:
            dur_val = None
    if dur_val is None:
        dur_val = max((int(getattr(e, "t", 0)) + int(getattr(e, "L", 0)) for e in combined), default=0)
    stamped = EventList(combined, duration=dur_val)
    return stamped, f"7br:{eff_ver}:{fp}"


def extract_midi_provenance(midi_path_or_score: str | os.PathLike[str] | EventList) -> dict[str, str]:
    """Read Track 0 `7-Bit Rocker` provenance metadata from a `.mid` file path or `pytakt.EventList`."""
    copyright_str = ""
    raw_tag = ""

    if isinstance(midi_path_or_score, (str, os.PathLike)):
        import mido

        mid = mido.MidiFile(str(midi_path_or_score))
        if mid.tracks:
            for msg in mid.tracks[0]:
                if msg.type == "copyright" and not copyright_str:
                    copyright_str = str(getattr(msg, "text", "") or "").strip()
                elif msg.type == "text":
                    txt_v = str(getattr(msg, "text", "") or "").strip()
                    if txt_v.startswith("7br_provenance=") and not raw_tag:
                        raw_tag = txt_v
    else:
        for ev in midi_path_or_score.stream():
            if int(getattr(ev, "tk", 0)) != 0:
                continue
            mt = getattr(ev, "mtype", None)
            raw_v = getattr(ev, "value", "")
            val_s = (
                raw_v.decode("utf-8", "ignore").strip()
                if isinstance(raw_v, bytes)
                else str(raw_v or "").strip()
            )
            if mt == M_COPYRIGHT and not copyright_str:
                copyright_str = val_s
            elif mt == M_TEXT and val_s.startswith("7br_provenance=") and not raw_tag:
                raw_tag = val_s

    parsed: dict[str, str] = {}
    if raw_tag:
        for part in raw_tag.split("|"):
            if "=" in part:
                k, v = part.split("=", 1)
                parsed[k.strip()] = v.strip()

    ver_v = parsed.get("ver", "")
    build_v = parsed.get("build", "")
    prov_id = f"7br:{ver_v}:{build_v}" if (ver_v and build_v) else ""
    return {
        "copyright": copyright_str,
        "raw_tag": raw_tag,
        "engine": parsed.get("engine", ""),
        "ver": ver_v,
        "target": parsed.get("target", ""),
        "build": build_v,
        "provenance_id": prov_id,
    }


def build_drum_fills_events_and_beat(
    base_score: EventList,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    stem_dir: str | None = None,
    global_bpm: float = 120.0,
    song_title: str = "Song",
    force_instrumental: bool = False,
    use_whisper: bool = False,
    lyrics_path: str | None = None,
    audio_path: str | None = None,
    album_dir: str | None = None,
    song_id: str = "",
    lyrics_guard: str = "",
    target: str = DEFAULT_OUTPUT_TARGET,
    hints_dir: str | None = None,
    choral_harmonies: bool = False,
    version_label: str = PIPELINE_VERSION,
) -> tuple[EventList, dict]:
    """
    Dynamically detect meter (`M_TIMESIG`) and active instrument tracks (PART GUITAR, PART BASS,
    PART DRUMS, PART KEYS) in `base_score`, add meter-aligned Drum Fill lanes (Pitches 120-124),
    run Stage 5 Vocals & Harmonies (`PART VOCALS`, `HARM1`, `HARM2`), and append musical EVENTS
    (energy-/groove-aware `[crowd_*]` + audio-segmented `[prc_*]`) and meter-aligned BEAT tracks.
    """
    out_target = normalize_output_target(target)
    target_prof = OUTPUT_TARGET_PROFILES[out_target]
    emit_ch_events_lyrics = bool(target_prof["emit_clonehero_events_lyrics"])
    keep_yarg_ld_shift = bool(target_prof["emit_yarg_ld_range_shift"])

    time_sig_num, time_sig_den, beats_per_bar, bar_ticks = _extract_meter_from_score(base_score)

    beat_times, beat_ticks, full_stem_duration_sec = extend_stage4_beat_grid_to_stems(
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        stem_dir=stem_dir,
        global_bpm=global_bpm,
        beats_per_bar=beats_per_bar,
        ticks_per_beat=TICKS_PER_BEAT,
    )
    ext_period = 60.0 / max(float(global_bpm), 40.0)

    end_tick = int(beat_ticks[-1])
    total_measures = max(1, end_tick // bar_ticks)

    # 1. Discover track names and track numbers from base_score
    #    On strict RB3 (`out_target == "rb3"`), strip any imported `PART RHYTHM` track and compact
    #    remaining Stage-3 instrument track numbers contiguously (`1..K`) so Magma/CARV never sees `PART RHYTHM`.
    raw_tk_names: dict[int, str] = {}
    for ev in base_score.stream():
        if getattr(ev, "mtype", None) == M_TRACKNAME:
            raw_tk_names[int(getattr(ev, "tk", 0))] = str(getattr(ev, "value", "")).strip()
    if out_target == "rb3" and any(v == "PART RHYTHM" for v in raw_tk_names.values()):
        strip_rhy_tks = {tk_k for tk_k, nm_v in raw_tk_names.items() if nm_v == "PART RHYTHM"}
        kept_stage_tks = sorted(
            tk_k
            for tk_k in {int(getattr(e, "tk", 0)) for e in base_score.stream()}
            if tk_k > 0
            and tk_k not in strip_rhy_tks
            and raw_tk_names.get(tk_k, "") not in ("PART VOCALS", "HARM1", "HARM2", "HARM3", "EVENTS", "BEAT")
        )
        tk_remap_rb3 = {0: 0, **{old_tk: idx_new for idx_new, old_tk in enumerate(kept_stage_tks, start=1)}}
        rebuilt_base_evs = []
        for ev_orig in base_score.stream():
            old_tk = int(getattr(ev_orig, "tk", 0))
            if old_tk in strip_rhy_tks or old_tk not in tk_remap_rb3:
                continue
            ev_cp = ev_orig.copy() if hasattr(ev_orig, "copy") else ev_orig
            ev_cp.tk = tk_remap_rb3[old_tk]
            rebuilt_base_evs.append(ev_cp)
        base_score = EventList(rebuilt_base_evs, duration=getattr(base_score, "duration", end_tick))

    track_name_by_tk = {}
    for ev in base_score.stream():
        if getattr(ev, "mtype", None) == M_TRACKNAME:
            val = str(getattr(ev, "value", "")).strip()
            tk_num = int(getattr(ev, "tk", 0))
            if val in (
                "PART GUITAR",
                "PART RHYTHM",
                "PART BASS",
                "PART DRUMS",
                "PART DRUMS_2X",
                "PART KEYS",
                "PART REAL_KEYS_X",
                "PART REAL_KEYS_H",
                "PART REAL_KEYS_M",
                "PART REAL_KEYS_E",
                "PART KEYS_ANIM_RH",
                "PART KEYS_ANIM_LH",
                "PART VOCALS",
                "HARM1",
                "HARM2",
                "EVENTS",
                "BEAT",
            ):
                track_name_by_tk[tk_num] = val

    primary_inst_tks = {
        tk_num: name
        for tk_num, name in track_name_by_tk.items()
        if name in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART KEYS")
    }
    inst_tks = {
        tk_num: name
        for tk_num, name in track_name_by_tk.items()
        if name in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART DRUMS_2X", "PART KEYS")
    }
    pro_keys_tks = {
        tk_num: name
        for tk_num, name in track_name_by_tk.items()
        if name in ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E")
    }
    keys_anim_tks = {
        tk_num: name
        for tk_num, name in track_name_by_tk.items()
        if name in ("PART KEYS_ANIM_RH", "PART KEYS_ANIM_LH")
    }
    all_stage3_tks = {**inst_tks, **pro_keys_tks, **keys_anim_tks}
    drums_tk = next((tk_num for tk_num, name in inst_tks.items() if name == "PART DRUMS"), None)
    drums_2x_tk = next((tk_num for tk_num, name in inst_tks.items() if name == "PART DRUMS_2X"), None)
    max_inst_tk = max(all_stage3_tks.keys()) if all_stage3_tks else 3
    next_tk = max_inst_tk + 1

    # Build Track-0 piecewise-linear tick -> seconds mapping to strictly enforce the 2.50s gamertag rule
    tempo_events = sorted(
        [ev for ev in base_score.stream() if getattr(ev, "mtype", None) == pt.M_TEMPO],
        key=lambda e: int(e.t),
    )
    anchor_ticks = [0]
    anchor_secs = [0.0]
    if tempo_events:
        cur_tick = 0
        cur_sec = 0.0
        cur_bpm = float(tempo_events[0].value)
        for tev in tempo_events:
            t_ev = int(tev.t)
            if t_ev > cur_tick:
                cur_sec += ((t_ev - cur_tick) / float(TICKS_PER_BEAT)) * (60.0 / max(cur_bpm, 1e-6))
                cur_tick = t_ev
                anchor_ticks.append(cur_tick)
                anchor_secs.append(cur_sec)
            cur_bpm = float(tev.value)
        if end_tick + TICKS_PER_MEASURE * 4 > cur_tick:
            last_t = end_tick + TICKS_PER_MEASURE * 4
            cur_sec += ((last_t - cur_tick) / float(TICKS_PER_BEAT)) * (60.0 / max(cur_bpm, 1e-6))
            anchor_ticks.append(last_t)
            anchor_secs.append(cur_sec)
        a_ticks = np.asarray(anchor_ticks, dtype=np.float64)
        a_secs = np.asarray(anchor_secs, dtype=np.float64)
    else:
        a_ticks = np.asarray(beat_ticks, dtype=np.float64)
        a_secs = np.asarray(beat_times, dtype=np.float64)

    min_tick_track0_250s = int(np.ceil(float(np.interp(FIRST_GEM_MIN_SEC, a_secs, a_ticks))))
    min_tick_grid_250s = int(np.ceil(float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))))
    min_gem_tick = max(min_tick_track0_250s, min_tick_grid_250s)

    # Identify multi-instrument Unison Overdrive measures across primary PART GUITAR / BASS / DRUMS / KEYS
    unison_od_measures: set[int] = set()
    if total_measures >= 20:
        od_tracks_by_measure: dict[int, set[int]] = {}
        for ev in base_score.stream():
            if isinstance(ev, NoteEvent) and int(ev.n) == int(PITCH_OVERDRIVE):
                tk_num = int(getattr(ev, "tk", 0))
                if tk_num in primary_inst_tks and int(ev.t) < end_tick:
                    m_idx = int(ev.t) // bar_ticks
                    od_tracks_by_measure.setdefault(m_idx, set()).add(tk_num)
        unison_od_measures = {m for m, tks in od_tracks_by_measure.items() if len(tks) >= 2}

    unison_cutoff_tick = (total_measures - 12) * bar_ticks
    solo_od_cutoff_tick = (total_measures - 8) * bar_ticks

    cleaned_events = []
    playable_notes = []
    drum_od_intervals = []

    for ev in base_score.stream():
        tk_num = int(getattr(ev, "tk", 0))
        t_name = track_name_by_tk.get(tk_num, "")
        if t_name in ("PART VOCALS", "HARM1", "HARM2", "EVENTS", "BEAT") or tk_num > max_inst_tk:
            continue
        if (
            getattr(ev, "mtype", None) == M_TRACKNAME
            and str(getattr(ev, "value", "")).strip() in ("PART VOCALS", "HARM1", "HARM2", "EVENTS", "BEAT")
        ):
            continue
        if isinstance(ev, NoteEvent) and tk_num in inst_tks and 120 <= int(ev.n) <= 124:
            # Strip any pre-existing fill notes on PART DRUMS / PART DRUMS_2X (rebuilt below) or stray 120-124 on 5-lane tracks
            continue
        if (
            not keep_yarg_ld_shift
            and getattr(ev, "mtype", None) == M_TEXT
            and "ld_range_shift" in str(getattr(ev, "value", ""))
        ):
            continue
        if isinstance(ev, NoteEvent) and t_name == "PART KEYS" and int(ev.n) in (
            65, 66, 77, 78, 89, 90, 101, 102, 126
        ):
            continue
        if isinstance(ev, NoteEvent) and t_name in ("PART GUITAR", "PART BASS") and int(ev.n) in (
            65, 66, 77, 78
        ):
            continue
        if getattr(ev, "mtype", None) == pt.M_EOT:
            continue

        if int(ev.t) >= end_tick:
            continue
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            # Enforce 12-measure Unison OD cutoff & 8-measure Solo OD cutoff on full-length songs (>= 20 measures)
            if total_measures >= 20 and tk_num in all_stage3_tks and p == int(PITCH_OVERDRIVE):
                m_idx = int(ev.t) // bar_ticks
                if int(ev.t) >= solo_od_cutoff_tick:
                    continue
                if m_idx in unison_od_measures and int(ev.t) >= unison_cutoff_tick:
                    continue
            if tk_num in inst_tks and 60 <= p <= 112 and int(ev.t) < min_gem_tick:
                continue
            if tk_num in pro_keys_tks and 48 <= p <= 72 and int(ev.t) < min_gem_tick:
                continue
            if tk_num in keys_anim_tks and 48 <= p <= 72 and int(ev.t) < min_gem_tick:
                continue
            if int(ev.t + ev.L) > end_tick:
                ev.L = max(1, end_tick - int(ev.t))
            if tk_num in inst_tks and 60 <= p <= 112:
                if int(ev.L) < 30:
                    continue
                if t_name in ("PART DRUMS", "PART DRUMS_2X"):
                    # Only clamp playable drum gems (60..100) to <= 120t; preserve Drum Solo (103) and spanned Pro Tom markers (110-112)
                    if 60 <= p <= 100 and int(ev.L) > 120:
                        ev.L = 60
                elif p != 103 and 120 < int(ev.L) <= 240:
                    ev.L = 60
            elif tk_num in pro_keys_tks and 48 <= p <= 72:
                if int(ev.L) < 30:
                    continue
            if (tk_num in inst_tks and 60 <= p <= 100) or (tk_num in pro_keys_tks and 48 <= p <= 72):
                playable_notes.append(ev)
            if tk_num in all_stage3_tks and p == int(PITCH_OVERDRIVE):
                m_od = int(ev.t) // bar_ticks
                if (drums_tk is not None and tk_num == drums_tk) or (m_od in unison_od_measures):
                    drum_od_intervals.append((int(ev.t), int(ev.t + ev.L)))
            elif drums_tk is not None and tk_num == drums_tk and p == 103:
                drum_od_intervals.append((int(ev.t), int(ev.t + ev.L)))

        cleaned_events.append(ev)

    # 2. Drum Fills (on PART DRUMS and PART DRUMS_2X if included): stopping 4 measures before end
    #    Enforces `EXPERT_CHARTING_RULES["DRUMS"]["fill_collision_guards"]`:
    #      - End on exact crash tick (excluding `100+112` Green Floor Toms) and NEVER cross bar lines (`fill_end <= fill_start + 1920`).
    #      - Never overlap/touch `MIDI 116` Overdrive (or start OD on the fill crash) or `MIDI 103` Drum Solos.
    #      - Never place a fill in a silent drum measure or immediately before a >= 2-measure drum rest.
    drum_fill_events = []
    drum_fill_count = 0

    crash_activation_ticks = set()
    kick_activation_ticks = set()
    green_tom_112_ticks = set()
    all_drum_gem_ticks: list[int] = []
    if drums_tk is not None:
        for ev in cleaned_events:
            if isinstance(ev, NoteEvent) and getattr(ev, "tk", 0) == drums_tk and int(ev.n) == 112:
                green_tom_112_ticks.add(int(ev.t))
        for ev in playable_notes:
            if getattr(ev, "tk", 0) == drums_tk:
                p_n = int(ev.n)
                t_n = int(ev.t)
                if 96 <= p_n <= 100:
                    all_drum_gem_ticks.append(t_n)
                if p_n == 100 and t_n not in green_tom_112_ticks:
                    crash_activation_ticks.add(t_n)
                elif p_n == 96:
                    kick_activation_ticks.add(t_n)
    all_drum_gem_ticks = sorted(set(all_drum_gem_ticks))

    if drums_tk is not None:
        target_drum_tks = [drums_tk] + ([drums_2x_tk] if drums_2x_tk is not None else [])
        fill_spans: list[tuple[int, int]] = []
        for m in range(8, max(8, total_measures - 4), 4):
            fill_start = m * bar_ticks
            bar_limit = min(end_tick, fill_start + bar_ticks)
            if bar_limit - fill_start < TICKS_PER_BEAT:
                continue

            if bar_limit in crash_activation_ticks:
                fill_end = bar_limit
            else:
                interior_crashes = [
                    t for t in crash_activation_ticks
                    if (fill_start + min(2 * TICKS_PER_BEAT, bar_ticks - TICKS_PER_BEAT)) <= t <= bar_limit
                ]
                if interior_crashes:
                    fill_end = max(interior_crashes)
                else:
                    fill_end = bar_limit

            # Skip silent drum measures or fills immediately preceding a >= 2-measure drum rest
            if all_drum_gem_ticks:
                has_fill_hits = any(fill_start <= t < fill_end for t in all_drum_gem_ticks)
                has_post_fill_activity = any(
                    fill_end <= t < (fill_end + 2 * bar_ticks) for t in all_drum_gem_ticks
                )
                if not has_fill_hits or not has_post_fill_activity:
                    continue

            guard_start = fill_start - TICKS_PER_BEAT
            guard_end = fill_end + TICKS_PER_BEAT

            touches_od = any(
                not (od_end <= guard_start or od_start >= guard_end)
                for od_start, od_end in drum_od_intervals
            )

            if not touches_od:
                drum_fill_count += 1
                fill_spans.append((fill_start, fill_end))
                for d_tk in target_drum_tks:
                    for p_fill in DRUM_FILL_PITCHES:
                        drum_fill_events.append(
                            NoteEvent(
                                t=fill_start,
                                n=p_fill,
                                L=max(120, fill_end - fill_start),
                                v=NOTE_VELOCITY,
                                tk=d_tk,
                                ch=DRUMS_CHANNEL,
                            )
                        )

    active_tracks = set(all_stage3_tks.values())
    out_score = EventList(cleaned_events + drum_fill_events, duration=end_tick)

    # 2b. Stage 5: PART VOCALS, HARM1, and HARM2
    effective_lyrics_guard = str(lyrics_guard or "").strip()
    effective_force_instrumental = bool(force_instrumental)
    effective_choral_harmonies = bool(choral_harmonies)
    for _h_dir in (hints_dir, stem_dir):
        if _h_dir and os.path.isdir(_h_dir):
            hints_cache_p = os.path.join(_h_dir, "_resolved_chart_hints.json")
            if os.path.isfile(hints_cache_p):
                try:
                    with open(hints_cache_p, "r", encoding="utf-8") as _hf:
                        _hobj = json.load(_hf)
                    if isinstance(_hobj, dict):
                        if not effective_lyrics_guard and _hobj.get("lyrics_guard"):
                            effective_lyrics_guard = str(_hobj["lyrics_guard"]).strip()
                        if _hobj.get("vocals") is False or _hobj.get("vocals_enabled") is False:
                            effective_force_instrumental = True
                        if _hobj.get("choral_harmonies") is True or _hobj.get("orchestral_drums") is True:
                            effective_choral_harmonies = True
                        break
                except Exception:
                    pass

    if stem_dir and os.path.isdir(stem_dir):
        vox_key = make_precomputed_vocals_key(
            stem_dir=stem_dir,
            beat_times_len=len(beat_times),
            last_beat_tick=int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0,
            global_bpm=global_bpm,
            song_title=song_title,
            force_instrumental=effective_force_instrumental,
            use_whisper=use_whisper,
            lyrics_path=lyrics_path,
            audio_path=audio_path,
            album_dir=album_dir,
            song_id=song_id,
            lyrics_guard=effective_lyrics_guard,
            choral_harmonies=effective_choral_harmonies,
        )
        pre_vox = pop_precomputed_vocals(vox_key)
        if pre_vox is not None:
            raw_v_trks, vocal_summary, vox_log_txt = pre_vox
            if vox_log_txt:
                sys.stdout.write(vox_log_txt)
                if not vox_log_txt.endswith("\n"):
                    sys.stdout.write("\n")
                sys.stdout.flush()
            vocal_tracks = _remap_vocal_tracks_start_tk(raw_v_trks, next_tk)
        else:
            vocal_tracks, vocal_summary = build_vocals_and_harmonies_tracks(
                stem_dir=stem_dir,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                global_bpm=global_bpm,
                song_title=song_title,
                start_track_num=next_tk,
                force_instrumental=effective_force_instrumental,
                use_whisper=use_whisper,
                lyrics_path=lyrics_path,
                audio_path=audio_path,
                album_dir=album_dir,
                song_id=song_id,
                lyrics_guard=effective_lyrics_guard,
                choral_harmonies=effective_choral_harmonies,
            )
    else:
        vocal_tracks, vocal_summary = [], {
            "active": False,
            "reason": "No stem_dir provided",
            "lyric_source": "None",
            "part_vocals_notes": 0,
            "harm1_notes": 0,
            "harm2_notes": 0,
            "phrases": 0,
            "overdrive_phrases": 0,
            "talkie_notes": 0,
            "melisma_notes": 0,
            "lead_tubes": [],
            "phrase_spans": [],
            "section_markers": [],
        }

    for v_trk in vocal_tracks:
        for ev_vt in v_trk.stream():
            if getattr(ev_vt, "mtype", None) == M_TRACKNAME:
                track_name_by_tk[int(getattr(ev_vt, "tk", 0))] = str(getattr(ev_vt, "value", "")).strip()
        out_score = out_score & v_trk
        next_tk += 1

    events_tk = next_tk
    beat_tk = next_tk + 1

    # 3. EVENTS Track (tk=events_tk, ch=1) — Dynamic Meter + Musical Crowd Choreography + Audio-Segmented `[prc_*]`
    if playable_notes:
        first_note_tick = min(int(ev.t) for ev in playable_notes)
        last_note_start_tick = max(int(ev.t) for ev in playable_notes)
        last_note_end_tick = max(int(ev.t + ev.L) for ev in playable_notes)
    else:
        first_note_tick = bar_ticks
        last_note_start_tick = max(bar_ticks, end_tick - 2 * bar_ticks)
        last_note_end_tick = max(bar_ticks, end_tick - bar_ticks)

    if vocal_summary["active"] and vocal_summary["phrase_spans"]:
        first_vox_tick = min(int(sp.start_tick) for sp in vocal_summary["phrase_spans"])
        last_vox_start_tick = max(int(sp.start_tick) for sp in vocal_summary["phrase_spans"])
        last_vox_end_tick = max(int(sp.end_tick) for sp in vocal_summary["phrase_spans"])
        first_note_tick = min(first_note_tick, first_vox_tick)
        last_note_start_tick = max(last_note_start_tick, last_vox_start_tick)
        last_note_end_tick = max(last_note_end_tick, last_vox_end_tick)

    last_playable_note_sec = (
        float(np.interp(last_note_end_tick, beat_ticks, beat_times)) if len(beat_times) >= 2 else 0.0
    )
    target_end_sec = max(last_playable_note_sec + 1.0, full_stem_duration_sec)
    trimmed_outro_end_ms = 0
    if (
        full_stem_duration_sec > 0.0
        and last_playable_note_sec > 0.0
        and (full_stem_duration_sec - last_playable_note_sec) > 20.0
        and len(beat_times) >= 2
    ):
        solo_od_bars: list[int] = []
        od_by_bar_tr: dict[int, set[str]] = {}
        rk_solo_end_bar = -1
        for ev_od in out_score.stream():
            if not isinstance(ev_od, NoteEvent):
                continue
            p_od = int(ev_od.n)
            tk_od = int(getattr(ev_od, "tk", -1))
            tname_od = track_name_by_tk.get(tk_od, f"tk_{tk_od}")
            if p_od == 116:
                b_od = int(ev_od.t) // bar_ticks
                solo_od_bars.append(b_od)
                if tname_od not in ("PART VOCALS", "HARM1", "HARM2", "HARM3"):
                    od_by_bar_tr.setdefault(b_od, set()).add(tname_od)
            elif p_od == 115 and tname_od == "PART REAL_KEYS_X":
                b_rk_end = (int(ev_od.t) + int(ev_od.L) + bar_ticks - 1) // bar_ticks
                rk_solo_end_bar = max(rk_solo_end_bar, b_rk_end)

        unison_od_bars = [b_u for b_u, s_u in od_by_bar_tr.items() if len(s_u) >= 2]
        min_od_safe_bar = max(
            [0]
            + [b + 9 for b in solo_od_bars]
            + [b + 13 for b in unison_od_bars]
            + ([rk_solo_end_bar + 2] if rk_solo_end_bar >= 0 else [])
        )
        max_ev_end_tick = max(
            [last_note_end_tick]
            + [
                int(getattr(e_x, "t", 0)) + int(getattr(e_x, "L", 0))
                for e_x in out_score.stream()
                if isinstance(e_x, NoteEvent) or getattr(e_x, "mtype", None) == M_TEXT
            ],
        )
        min_safe_end_tick = max(max_ev_end_tick + bar_ticks, min_od_safe_bar * bar_ticks)
        min_safe_end_tick = ((min_safe_end_tick + bar_ticks - 1) // bar_ticks) * bar_ticks
        min_safe_end_sec = float(np.interp(min_safe_end_tick, beat_ticks, beat_times))
        trimmed_target_sec = max(last_playable_note_sec + 6.0, min_safe_end_sec)
        if trimmed_target_sec < full_stem_duration_sec - 8.0:
            target_end_sec = trimmed_target_sec
            raw_trim_tk = int(round(float(np.interp(target_end_sec, beat_times, beat_ticks))))
            trim_end_tick = max(min_safe_end_tick, ((raw_trim_tk + bar_ticks - 1) // bar_ticks) * bar_ticks)
            if trim_end_tick < end_tick:
                end_tick = trim_end_tick
                trim_end_sec = float(np.interp(end_tick, beat_ticks, beat_times))
                trimmed_outro_end_ms = int(round(trim_end_sec * 1000.0))
                print(
                    f"   [OutroTrim] Trimmed dead ambient outro: last_playable={last_playable_note_sec:.1f}s -> "
                    f"[end]={trim_end_sec:.1f}s (full_audio={full_stem_duration_sec:.1f}s)",
                    flush=True,
                )

    if len(beat_times) >= 2 and float(beat_times[-1]) < target_end_sec:
        rem_sec = target_end_sec - float(beat_times[-1])
        n_ext_beats = max(beats_per_bar, int(np.ceil(rem_sec / ext_period / float(beats_per_bar))) * beats_per_bar)
        ext_times = float(beat_times[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.float64) * ext_period
        ext_ticks = int(beat_ticks[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.int64) * TICKS_PER_BEAT
        beat_times = np.concatenate([beat_times, ext_times])
        beat_ticks = np.concatenate([beat_ticks, ext_ticks])
        end_tick = int(beat_ticks[-1])
    if last_note_end_tick + bar_ticks > end_tick:
        extra_m = int(np.ceil((last_note_end_tick + bar_ticks - end_tick) / float(bar_ticks)))
        n_ext_beats = max(beats_per_bar, extra_m * beats_per_bar)
        if len(beat_times) >= 2:
            ext_times = float(beat_times[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.float64) * ext_period
            ext_ticks = int(beat_ticks[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.int64) * TICKS_PER_BEAT
            beat_times = np.concatenate([beat_times, ext_times])
            beat_ticks = np.concatenate([beat_ticks, ext_ticks])
        end_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else (last_note_end_tick + bar_ticks)

    # Align `end_tick` cleanly to a full measure boundary so the final BEAT bar always contains
    # both Downbeat (12) and Upbeats (13) (never a lone Downbeat 12 before `[end]`).
    if end_tick % bar_ticks != 0:
        end_tick = ((end_tick // bar_ticks) + 1) * bar_ticks

    final_total_measures = max(1, end_tick // bar_ticks)
    # Ensure `[music_start]` lands on an exact barline at or before `first_note_tick` (never after the first gem!)
    first_measure_tick = min(first_note_tick, (first_note_tick // bar_ticks) * bar_ticks)
    first_prc_m = max(0, first_measure_tick // bar_ticks)
    last_active_m = max(first_prc_m, min(final_total_measures - 2, last_note_start_tick // bar_ticks))

    crowd_noclap_tick = max(
        first_measure_tick + bar_ticks,
        ((last_note_start_tick // bar_ticks) - 1) * bar_ticks,
    )
    crowd_noclap_tick = min(crowd_noclap_tick, max(first_measure_tick, end_tick - bar_ticks))
    music_end_tick = min(end_tick - 60, max(crowd_noclap_tick + 120, last_note_end_tick))

    events_track = [
        MetaEvent(0, M_TRACKNAME, "EVENTS", tk=events_tk, ch=EVENTS_CHANNEL),
        MetaEvent(first_measure_tick, M_TEXT, "[music_start]", tk=events_tk, ch=EVENTS_CHANNEL),
    ]

    if vocal_summary["active"]:
        active_tracks.add("PART VOCALS")
        if vocal_summary["harm2_notes"] > 0:
            active_tracks.add("HARM1")
            active_tracks.add("HARM2")

        # Mirror display lyrics into EVENTS ONLY when `--target clonehero` is explicitly requested
        # (strict RB3 Magma & YARG read lyrics directly from PART VOCALS/HARM1 and reject [lyric ...] in EVENTS).
        if emit_ch_events_lyrics:
            for sp in vocal_summary["phrase_spans"]:
                events_track.append(MetaEvent(int(sp.start_tick), M_TEXT, "[phrase_start]", tk=events_tk))
                events_track.append(MetaEvent(int(sp.end_tick), M_TEXT, "[phrase_end]", tk=events_tk))

            for tube in vocal_summary["lead_tubes"]:
                if tube.lyric == "+":
                    continue
                clean_ch_lyric = tube.lyric.rstrip("#^$%").replace("=", "-")
                if clean_ch_lyric:
                    events_track.append(
                        MetaEvent(int(tube.start_tick), M_TEXT, f"[lyric {clean_ch_lyric}]", tk=events_tk)
                    )

    crowd_ev_pairs, section_ev_pairs = build_musical_crowd_and_sections(
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        total_measures=final_total_measures,
        first_measure_idx=first_prc_m,
        last_active_measure_idx=last_active_m,
        ticks_per_measure=bar_ticks,
        beats_per_bar=beats_per_bar,
        time_sig_num=time_sig_num,
        time_sig_den=time_sig_den,
        playable_notes=playable_notes,
        drums_tk=drums_tk,
        active_tracks=active_tracks,
        vocal_summary=vocal_summary,
        stem_dir=stem_dir,
        audio_path=audio_path,
    )
    for t_c, txt_c in crowd_ev_pairs:
        safe_tc = max(first_measure_tick, min(end_tick - TICKS_PER_BEAT, int(t_c)))
        events_track.append(MetaEvent(safe_tc, M_TEXT, txt_c, tk=events_tk, ch=EVENTS_CHANNEL))
    for t_s, txt_s in section_ev_pairs:
        safe_ts = max(first_measure_tick, min(end_tick - bar_ticks, int(t_s)))
        events_track.append(MetaEvent(safe_ts, M_TEXT, txt_s, tk=events_tk, ch=EVENTS_CHANNEL))
    prc_count = len(section_ev_pairs)
    crowd_clap_count = sum(1 for _, tx in crowd_ev_pairs if tx == "[crowd_clap]")

    # Guarantee final `[crowd_noclap]` before `[music_end]` (unless already emitted at or after `crowd_noclap_tick`)
    if not any(tx == "[crowd_noclap]" and t_c >= crowd_noclap_tick for t_c, tx in crowd_ev_pairs):
        events_track.append(
            MetaEvent(crowd_noclap_tick, M_TEXT, "[crowd_noclap]", tk=events_tk, ch=EVENTS_CHANNEL)
        )
    events_track.extend(
        [
            MetaEvent(music_end_tick, M_TEXT, "[music_end]", tk=events_tk, ch=EVENTS_CHANNEL),
            MetaEvent(end_tick, M_TEXT, "[end]", tk=events_tk, ch=EVENTS_CHANNEL),
        ]
    )
    events_track = [
        ev_e
        for ev_e in events_track
        if int(ev_e.t) < end_tick or (int(ev_e.t) == end_tick and str(getattr(ev_e, "value", "")).strip() == "[end]")
    ]
    events_track.sort(key=lambda e: int(e.t))

    # 4. BEAT Track (tk=beat_tk, ch=1) — driven by actual Track-0 meter (`bar_ticks`, never hardcoded 1920!)
    beat_list = [MetaEvent(0, M_TRACKNAME, "BEAT", tk=beat_tk, ch=BEAT_CHANNEL)]
    beat_note_count = 0
    if time_sig_den == 8 and (time_sig_num % 3) == 0:
        beat_step_ticks = (3 * TICKS_PER_BEAT) // 2
    elif time_sig_den == 8:
        beat_step_ticks = TICKS_PER_BEAT // 2
    else:
        beat_step_ticks = TICKS_PER_BEAT
    max_beat_tick = end_tick - beat_step_ticks
    for b_tick in range(0, max_beat_tick + 1, beat_step_ticks):
        p_beat = PITCH_BEAT_DOWNBEAT if (b_tick % bar_ticks == 0) else PITCH_BEAT_SUBBEAT
        beat_list.append(
            NoteEvent(
                t=b_tick,
                n=p_beat,
                L=BEAT_NOTE_LEN,
                v=NOTE_VELOCITY,
                tk=beat_tk,
                ch=BEAT_CHANNEL,
            )
        )
        beat_note_count += 1

    # Re-filter base `out_score` against `end_tick` (handles `[OutroTrim]` and prevents post-`[end]` M_TEMPO / M_EOT overhang)
    vox_tks = {
        tk_k
        for tk_k, nm_k in track_name_by_tk.items()
        if nm_k in ("PART VOCALS", "HARM1", "HARM2", "HARM3")
    }
    surviving_vox_note_ticks: set[tuple[int, int]] = set()
    trimmed_base_notes_and_meta: list = []
    deferred_base_lyrics: list = []
    for ev_b in out_score.stream():
        t_b = int(getattr(ev_b, "t", 0))
        tk_b = int(getattr(ev_b, "tk", 0))
        if t_b >= end_tick and t_b > 0:
            continue
        if isinstance(ev_b, NoteEvent):
            p_b = int(ev_b.n)
            L_b = int(ev_b.L)
            if t_b + L_b > end_tick - 15:
                L_b = (end_tick - 15) - t_b
                min_stub = 15 if (tk_b in vox_tks and 36 <= p_b <= 83) else 30
                if L_b < min_stub:
                    continue
                if tk_b not in vox_tks and 60 <= p_b <= 102 and 120 < L_b <= 240:
                    L_b = 60
                ev_b = NoteEvent(
                    t=t_b,
                    n=Pitch(p_b),
                    L=int(L_b),
                    v=int(getattr(ev_b, "v", NOTE_VELOCITY)),
                    tk=tk_b,
                    ch=int(getattr(ev_b, "ch", 1)),
                )
            if tk_b in vox_tks and 36 <= p_b <= 83:
                surviving_vox_note_ticks.add((tk_b, t_b))
            trimmed_base_notes_and_meta.append(ev_b)
        elif getattr(ev_b, "mtype", None) == M_LYRIC:
            deferred_base_lyrics.append(ev_b)
        else:
            trimmed_base_notes_and_meta.append(ev_b)

    for ev_l in deferred_base_lyrics:
        tk_l = int(getattr(ev_l, "tk", 0))
        t_l = int(getattr(ev_l, "t", 0))
        if tk_l not in vox_tks or (tk_l, t_l) in surviving_vox_note_ticks:
            trimmed_base_notes_and_meta.append(ev_l)

    out_score = EventList(trimmed_base_notes_and_meta, duration=end_tick)
    out_score = out_score & EventList(events_track, duration=end_tick) & EventList(beat_list, duration=end_tick)
    final_evs = list(out_score)
    final_evs.sort(key=lambda e: (int(e.t), getattr(e, "tk", 0)))
    final_score = EventList(final_evs, duration=end_tick)
    final_score, provenance_id = stamp_score_provenance(
        final_score, version_label=version_label, target=out_target
    )

    summary = {
        "drum_fills": drum_fill_count,
        "drum_fill_notes": len(drum_fill_events),
        "events_count": len(events_track) - 1,
        "practice_sections": prc_count,
        "crowd_claps": crowd_clap_count,
        "time_signature": f"{time_sig_num}/{time_sig_den}",
        "beats_per_bar": beats_per_bar,
        "beat_markers": beat_note_count,
        "end_tick": end_tick,
        "min_song_length_ms": int(round(target_end_sec * 1000.0)),
        "trimmed_outro_end_ms": trimmed_outro_end_ms,
        "events_tk": events_tk,
        "beat_tk": beat_tk,
        "total_tracks": beat_tk + 1,
        "active_tracks": active_tracks,
        "vocal_summary": vocal_summary,
        "provenance_id": provenance_id,
    }
    return final_score, summary


def convert_stems_to_ogg(
    stem_dir: str,
    out_dir: str,
    song_id: str = "",
    include_keys: bool = True,
    include_vocals: bool = True,
    fold_skipped_piano_into_song: bool = True,
    include_guitar: bool = True,
    include_bass: bool = True,
    include_drums: bool = True,
    reencode_audio: bool = False,
    ogg_threads: int = 6,
    fold_skipped_vocals_into_song: bool = False,
    keys_mode: str = "standard",
) -> int:
    """
    Upgrade 7.1 & 7.2:
      Export active `.ogg` stems (`guitar.ogg`, `bass.ogg`, `drums.ogg`, `keys.ogg`,
      `vocals.ogg`, and `song.ogg`), remove stale `.ogg` files for disabled parts,
      skip `.wav -> .ogg` encoding when existing target `.ogg` files (`> 10 KB`) are
      already present in `out_dir` (unless `reencode_audio=True`), and encode any
      missing/requested `.ogg` stems concurrently via `ThreadPoolExecutor(max_workers=6)`.
      Returns exact song duration in milliseconds.
    """
    import glob
    import hashlib
    import threading
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs(out_dir, exist_ok=True)
    ffmpeg_exe = find_ffmpeg_executable()

    def _remove_stale_ogg(ogg_name: str) -> None:
        stale_p = os.path.join(out_dir, ogg_name)
        if os.path.exists(stale_p):
            try:
                os.remove(stale_p)
            except Exception:
                pass

    def _stem_has_audible_signal(wav_path: str, rms_floor: float = 0.0005) -> bool:
        if not wav_path or not os.path.isfile(wav_path):
            return False
        try:
            w_inf = sf.info(wav_path)
            if int(w_inf.frames) <= 0:
                return False
            sq_sum = 0.0
            n_cnt = 0
            blk_sz = max(4096, int(w_inf.samplerate) * 4)
            y_cached, _ = load_cached_audio_2d(wav_path)
            n_tot = len(y_cached)
            for i0 in range(0, n_tot, blk_sz):
                sub = y_cached[i0 : min(n_tot, i0 + blk_sz)][::8]
                sq_sum += float(np.sum(sub * sub))
                n_cnt += int(sub.size)
            return bool(n_cnt > 0 and np.sqrt(sq_sum / max(1, n_cnt)) >= rms_floor)
        except Exception:
            return False

    _stem_fp_cache: dict[str, str] = {}

    def _stem_audio_fingerprint(wav_path: str) -> str:
        if not wav_path or not os.path.isfile(wav_path):
            return "missing"
        norm_p = os.path.abspath(wav_path)
        if norm_p in _stem_fp_cache:
            return _stem_fp_cache[norm_p]
        h = hashlib.sha256()
        try:
            st = os.stat(norm_p)
            h.update(f"size={st.st_size};".encode("utf-8"))
            with open(norm_p, "rb") as fh:
                while True:
                    chunk = fh.read(131072)
                    if not chunk:
                        break
                    h.update(chunk)
            digest = h.hexdigest()
            _stem_fp_cache[norm_p] = digest
            return digest
        except Exception:
            return "error"

    stem_mappings: list[tuple[str, str]] = []
    if include_guitar:
        stem_mappings.append(("guitar.wav", "guitar.ogg"))
    else:
        _remove_stale_ogg("guitar.ogg")

    if include_bass:
        stem_mappings.append(("bass.wav", "bass.ogg"))
    else:
        _remove_stale_ogg("bass.ogg")

    if include_drums:
        stem_mappings.append(("drums.wav", "drums.ogg"))
    else:
        _remove_stale_ogg("drums.ogg")

    piano_wav_path = os.path.join(stem_dir, "piano.wav")
    other_wav_base = os.path.join(stem_dir, "other.wav")
    keys_from_other = bool(
        include_keys
        and str(keys_mode or "").strip().lower() == "synth_lead"
        and os.path.isfile(other_wav_base)
        and not _stem_has_audible_signal(piano_wav_path, rms_floor=0.0020)
        and _stem_has_audible_signal(other_wav_base, rms_floor=0.0030)
    )
    if include_keys:
        if keys_from_other:
            stem_mappings.append(("other.wav", "keys.ogg"))
            print(
                "  [SynthLeadAudio] Routing audible other.wav -> keys.ogg (piano.wav silent); avoiding double-render in song.ogg",
                flush=True,
            )
        else:
            stem_mappings.append(("piano.wav", "keys.ogg"))
    else:
        _remove_stale_ogg("keys.ogg")

    if include_vocals:
        stem_mappings.append(("vocals.wav", "vocals.ogg"))
    else:
        _remove_stale_ogg("vocals.ogg")

    # Pass 2.2: Separate playable-part selection from backing-mix audio inclusion.
    # Every disabled/uncharted non-vocal audible stem folds into `song.ogg` once at unity gain,
    # while explicit `--instrumental`/`--no-vocals` (`include_vocals=False`) and `--mute-keys-audio`
    # (`fold_skipped_piano_into_song=False`) remain respected.
    folded_extra_stems: list[str] = []
    if not include_guitar and _stem_has_audible_signal(os.path.join(stem_dir, "guitar.wav")):
        folded_extra_stems.append("guitar.wav")
    if not include_bass and _stem_has_audible_signal(os.path.join(stem_dir, "bass.wav")):
        folded_extra_stems.append("bass.wav")
    if not include_drums and _stem_has_audible_signal(os.path.join(stem_dir, "drums.wav")):
        folded_extra_stems.append("drums.wav")
    if (
        not include_keys
        and fold_skipped_piano_into_song
        and _stem_has_audible_signal(os.path.join(stem_dir, "piano.wav"))
    ):
        folded_extra_stems.append("piano.wav")
    if (
        not include_vocals
        and fold_skipped_vocals_into_song
        and _stem_has_audible_signal(os.path.join(stem_dir, "vocals.wav"))
    ):
        folded_extra_stems.append("vocals.wav")
    want_piano_in_song_ogg = "piano.wav" in folded_extra_stems

    if keys_from_other:
        song_base_name = "piano.wav" if os.path.isfile(piano_wav_path) else "other.wav"
        song_component_stems = []
        if folded_extra_stems:
            if (
                os.path.isfile(piano_wav_path)
                and _stem_has_audible_signal(piano_wav_path, rms_floor=0.0005)
                and "piano.wav" not in folded_extra_stems
            ):
                song_component_stems.append("piano.wav")
            for ex_s in folded_extra_stems:
                if ex_s not in song_component_stems and os.path.isfile(os.path.join(stem_dir, ex_s)):
                    song_component_stems.append(ex_s)
        if not song_component_stems:
            song_component_stems = [song_base_name]
        stem_mappings.append((song_base_name, "song.ogg"))
    else:
        song_base_name = "other.wav"
        song_component_stems = []
        if os.path.isfile(other_wav_base):
            song_component_stems.append("other.wav")
        for ex_s in folded_extra_stems:
            if ex_s not in song_component_stems and os.path.isfile(os.path.join(stem_dir, ex_s)):
                song_component_stems.append(ex_s)
        if not song_component_stems:
            song_component_stems = ["other.wav"]

        stem_mappings.append(("other.wav", "song.ogg"))

    ref_wav_path = os.path.join(stem_dir, "drums.wav")
    if not os.path.isfile(ref_wav_path):
        for cand_w in ("other.wav", "guitar.wav", "piano.wav", "bass.wav", "vocals.wav"):
            cp = os.path.join(stem_dir, cand_w)
            if os.path.isfile(cp):
                ref_wav_path = cp
                break
    info = sf.info(ref_wav_path)
    song_length_ms = int(round(info.duration * 1000.0))

    def _measure_first_active_sec(audio_path: str, max_sec: float = 6.0) -> float | None:
        try:
            a_info = sf.info(audio_path)
            frames_to_read = min(int(a_info.frames), int(a_info.samplerate * max_sec))
            if frames_to_read <= 0:
                return None
            y_head, sr_h = sf.read(audio_path, frames=frames_to_read, always_2d=True, dtype="float32")
            mono = np.mean(y_head, axis=1)
            idx = np.where(np.abs(mono) > 0.005)[0]
            return float(idx[0] / sr_h) if len(idx) > 0 else max_sec
        except Exception:
            return None

    ref_wav_lead_in = _measure_first_active_sec(ref_wav_path)

    def _is_valid_ogg_vorbis(ogg_path: str) -> tuple[bool, float]:
        if not ogg_path or not os.path.isfile(ogg_path):
            return False, -1.0
        try:
            o_info = sf.info(ogg_path)
            fmt_up = str(getattr(o_info, "format", "")).upper()
            sub_up = str(getattr(o_info, "subtype", "")).upper()
            dur_val = float(o_info.duration)
            if dur_val <= 0.0 or "OGG" not in fmt_up or "VORBIS" not in sub_up:
                return False, -1.0
            return True, dur_val
        except Exception:
            return False, -1.0

    def _ogg_matches_ref_wav(
        ogg_path: str,
        src_wav_path: str | None = None,
        verify_content_similarity: bool = False,
    ) -> bool:
        is_valid, ogg_dur = _is_valid_ogg_vorbis(ogg_path)
        if not is_valid:
            return False
        if abs(ogg_dur - float(info.duration)) > 0.10:
            return False
        wav_check = src_wav_path if (src_wav_path and os.path.isfile(src_wav_path)) else ref_wav_path
        wav_lead = _measure_first_active_sec(wav_check) if wav_check != ref_wav_path else ref_wav_lead_in
        ogg_lead = _measure_first_active_sec(ogg_path)
        if wav_lead is not None and ogg_lead is not None and abs(ogg_lead - wav_lead) > 0.25:
            return False
        if verify_content_similarity and src_wav_path and os.path.isfile(src_wav_path):
            try:
                w_i = sf.info(src_wav_path)
                o_i = sf.info(ogg_path)
                if int(w_i.samplerate) == int(o_i.samplerate) and int(w_i.frames) > 2048:
                    start_s = float(wav_lead) if (wav_lead is not None and wav_lead < float(info.duration) - 0.2) else 0.0
                    f0_c = max(0, min(int(start_s * w_i.samplerate), int(w_i.frames) - 1024))
                    n_c = min(int(w_i.samplerate), int(w_i.frames) - f0_c, int(o_i.frames) - f0_c)
                    if n_c >= 1024:
                        yw, _ = sf.read(src_wav_path, start=f0_c, frames=n_c, always_2d=True, dtype="float32")
                        yo, _ = sf.read(ogg_path, start=f0_c, frames=n_c, always_2d=True, dtype="float32")
                        mw = np.mean(yw, axis=1)
                        mo = np.mean(yo, axis=1)
                        ew = float(np.linalg.norm(mw))
                        eo = float(np.linalg.norm(mo))
                        if (ew > 1e-3) != (eo > 1e-3):
                            return False
                        if ew > 1e-3 and eo > 1e-3:
                            fw = np.abs(np.fft.rfft(mw[: min(n_c, 16384)]))
                            fo = np.abs(np.fft.rfft(mo[: min(n_c, 16384)]))
                            denom = float(np.linalg.norm(fw) * np.linalg.norm(fo))
                            if denom > 1e-9 and float(np.dot(fw, fo) / denom) < 0.90:
                                return False
            except Exception:
                return False
        return True

    def _expected_output_spec(dst_name: str, src_name: str) -> tuple[dict[str, str], dict]:
        if dst_name == "song.ogg":
            fps = {
                comp_s: _stem_audio_fingerprint(os.path.join(stem_dir, comp_s))
                for comp_s in song_component_stems
            }
            opts = {
                "codec": "vorbis",
                "q": 6,
                "folded_stems": list(folded_extra_stems),
                "components": list(song_component_stems),
                "keys_from_other": bool(keys_from_other),
            }
            return fps, opts
        fps = {src_name: _stem_audio_fingerprint(os.path.join(stem_dir, src_name))}
        opts = {"codec": "vorbis", "q": 6, "folded_stems": [], "components": [src_name]}
        return fps, opts

    def _load_ogg_manifest_dict(m_path: str) -> dict | None:
        if not os.path.isfile(m_path):
            return None
        try:
            with open(m_path, "r", encoding="utf-8") as mf:
                d = json.load(mf)
            return d if isinstance(d, dict) else None
        except Exception:
            return None

    def _manifest_allows_reuse(
        manifest_dict: dict | None,
        cand_ogg: str,
        dst_name: str,
        src_name: str,
    ) -> bool:
        if not os.path.isfile(cand_ogg):
            return False
        cand_sz = os.path.getsize(cand_ogg)
        if cand_sz <= 0:
            return False
        exp_fps, exp_opts = _expected_output_spec(dst_name, src_name)
        if isinstance(manifest_dict, dict) and manifest_dict.get("version") == 2:
            outs_m = manifest_dict.get("outputs")
            if not isinstance(outs_m, dict) or dst_name not in outs_m:
                return False
            ent = outs_m[dst_name]
            if not isinstance(ent, dict):
                return False
            if ent.get("src_fingerprints") != exp_fps or ent.get("options") != exp_opts:
                return False
            rec_sz = int(ent.get("ogg_size") or 0)
            if rec_sz > 0 and cand_sz != rec_sz:
                return False
            # For folded `song.ogg` (containing piano/drums/vocals/etc. in addition to `other.wav`),
            # lead-in may legitimately precede unfolded `other.wav` — validate Vorbis format & duration.
            if dst_name == "song.ogg" and (folded_extra_stems or keys_from_other):
                is_v_ok, o_dur = _is_valid_ogg_vorbis(cand_ogg)
                return bool(is_v_ok and abs(o_dur - float(info.duration)) <= 0.10)
            return _ogg_matches_ref_wav(cand_ogg, os.path.join(stem_dir, src_name))

        if cand_sz <= 10240:
            return False

        # Legacy folder without v2 per-output fingerprints: disallow folded non-piano mismatches,
        # require strict mtime >= all component WAV mtimes (no unsuffixed bypass), valid Vorbis, & content match!
        if dst_name == "song.ogg":
            if any(s != "piano.wav" for s in folded_extra_stems):
                return False
            if isinstance(manifest_dict, dict) and "song_ogg_includes_piano" in manifest_dict:
                if bool(manifest_dict["song_ogg_includes_piano"]) != want_piano_in_song_ogg:
                    return False
            elif want_piano_in_song_ogg:
                return False
        comp_paths = [os.path.join(stem_dir, c_s) for c_s in exp_opts["components"]]
        req_mt = os.path.getmtime(ref_wav_path)
        for cp in comp_paths:
            if os.path.isfile(cp):
                req_mt = max(req_mt, os.path.getmtime(cp))
        if os.path.getmtime(cand_ogg) < req_mt:
            return False
        src_p_check = comp_paths[0] if comp_paths else os.path.join(stem_dir, src_name)
        return _ogg_matches_ref_wav(cand_ogg, src_p_check, verify_content_similarity=True)

    ogg_manifest_path = os.path.join(out_dir, ".ogg_manifest.json")
    prev_manifest = _load_ogg_manifest_dict(ogg_manifest_path)

    fold_failed_for_song_ogg = False

    def _write_ogg_manifest() -> None:
        try:
            outputs_payload: dict[str, dict] = {}
            eff_folded = [] if fold_failed_for_song_ogg else list(folded_extra_stems)
            for s_n, d_n in stem_mappings:
                d_p = os.path.join(out_dir, d_n)
                fps_d, opts_d = _expected_output_spec(d_n, s_n)
                if d_n == "song.ogg" and fold_failed_for_song_ogg:
                    fps_d = {s_n: _stem_audio_fingerprint(os.path.join(stem_dir, s_n))}
                    opts_d = {**opts_d, "folded_stems": [], "components": [s_n]}
                outputs_payload[d_n] = {
                    "src_fingerprints": fps_d,
                    "options": opts_d,
                    "ogg_size": os.path.getsize(d_p) if os.path.isfile(d_p) else 0,
                }
            manifest_payload = {
                "version": 2,
                "song_ogg_includes_piano": (want_piano_in_song_ogg and not fold_failed_for_song_ogg),
                "folded_stems": eff_folded,
                "outputs": outputs_payload,
            }
            tmp_om = f"{ogg_manifest_path}.{os.getpid()}.tmp"
            with open(tmp_om, "w", encoding="utf-8") as _fom:
                json.dump(manifest_payload, _fom, indent=2, sort_keys=True)
            os.replace(tmp_om, ogg_manifest_path)
        except Exception:
            pass

    # Upgrade 7.1: Reuse existing valid target .ogg stems (> 10 KB) in out_dir only when fingerprints & options match
    reused_in_place: list[str] = []
    pending_mappings: list[tuple[str, str]] = []
    if not reencode_audio:
        for src_name, dst_name in stem_mappings:
            dst_p = os.path.join(out_dir, dst_name)
            if _manifest_allows_reuse(prev_manifest, dst_p, dst_name, src_name):
                reused_in_place.append(dst_name)
            else:
                pending_mappings.append((src_name, dst_name))
    else:
        pending_mappings = list(stem_mappings)

    if not pending_mappings:
        _write_ogg_manifest()
        print(
            f"Skipped redundant .ogg encoding (reused {len(reused_in_place)} existing .ogg stems > 10 KB in '{out_dir}').",
            flush=True,
        )
        return song_length_ms

    # Validated .ogg seeding across ALL matching donor output directories when fingerprints & options match
    if not reencode_audio:
        for d in find_donor_output_dirs(out_dir, song_id=song_id):
            if not pending_mappings:
                break
            d_ref_ogg = None
            d_ref_src_wav = None
            for cand_ogg_fn, cand_wav_fn in (("drums.ogg", "drums.wav"), ("guitar.ogg", "guitar.wav"), ("song.ogg", song_base_name)):
                cand_p = os.path.join(d, cand_ogg_fn)
                if os.path.isfile(cand_p) and os.path.getsize(cand_p) > 10240:
                    d_ref_ogg = cand_p
                    d_ref_src_wav = os.path.join(stem_dir, cand_wav_fn)
                    break
            if not d_ref_ogg:
                continue
            donor_ok = (
                (_is_valid_ogg_vorbis(d_ref_ogg)[0] and abs(_is_valid_ogg_vorbis(d_ref_ogg)[1] - float(info.duration)) <= 0.10)
                if os.path.basename(d_ref_ogg) == "song.ogg"
                else _ogg_matches_ref_wav(d_ref_ogg, d_ref_src_wav)
            )
            if not donor_ok:
                continue
            donor_manifest = _load_ogg_manifest_dict(os.path.join(d, ".ogg_manifest.json"))
            still_pending: list[tuple[str, str]] = []
            seeded_cnt = 0
            neighbor_has_keys = os.path.isfile(os.path.join(d, "keys.ogg"))
            for src_name, dst_name in pending_mappings:
                if (
                    dst_name == "song.ogg"
                    and (not isinstance(donor_manifest, dict) or donor_manifest.get("version") != 2)
                    and bool(include_keys) != bool(neighbor_has_keys)
                    and not (donor_manifest and "song_ogg_includes_piano" in donor_manifest)
                ):
                    still_pending.append((src_name, dst_name))
                    continue
                cand_ogg = os.path.join(d, dst_name)
                if _manifest_allows_reuse(donor_manifest, cand_ogg, dst_name, src_name):
                    new_ogg = os.path.join(out_dir, dst_name)
                    tmp_seed = f"{new_ogg}.{os.getpid()}.seed.tmp"
                    shutil.copy2(cand_ogg, tmp_seed)
                    os.replace(tmp_seed, new_ogg)
                    seeded_cnt += 1
                else:
                    still_pending.append((src_name, dst_name))
            pending_mappings = still_pending
            if seeded_cnt > 0:
                print(f"Seeded {seeded_cnt} existing .ogg stem(s) (> 10 KB) from '{d}'...", flush=True)
        if not pending_mappings:
            _write_ogg_manifest()
            return song_length_ms

    # Fold every uncharted/disabled audible non-vocal stem into `song.ogg` once at 1.0x unity gain
    if any(dst_n == "song.ogg" for _, dst_n in pending_mappings) and folded_extra_stems:
        folded_wav_name = (
            "other_with_piano.wav"
            if folded_extra_stems == ["piano.wav"] and os.path.isfile(other_wav_base)
            else "other_with_folded_stems.wav"
        )
        folded_wav = os.path.join(stem_dir, folded_wav_name)
        folded_meta_p = f"{folded_wav}.meta.json"
        song_fps_cur, _ = _expected_output_spec("song.ogg", song_base_name)
        need_fold = not os.path.isfile(folded_wav)
        if not need_fold:
            try:
                if os.path.isfile(folded_meta_p):
                    with open(folded_meta_p, "r", encoding="utf-8") as _fmr:
                        fm = json.load(_fmr)
                    if not isinstance(fm, dict) or fm.get("src_fingerprints") != song_fps_cur:
                        need_fold = True
                else:
                    need_fold = True
            except Exception:
                need_fold = True
        try:
            if need_fold:
                comp_arrays: list[np.ndarray] = []
                sr_mix: int | None = None
                target_ch = 1
                out_subtype = "PCM_16"
                for comp_s in song_component_stems:
                    comp_p = os.path.join(stem_dir, comp_s)
                    if not os.path.isfile(comp_p):
                        continue
                    c_inf = sf.info(comp_p)
                    y_c, sr_c = load_cached_audio_2d(comp_p)
                    if sr_mix is None:
                        sr_mix = int(sr_c)
                        target_ch = int(c_inf.channels)
                        out_subtype = c_inf.subtype
                    elif int(sr_c) != sr_mix:
                        continue
                    if y_c.shape[1] > target_ch:
                        target_ch = y_c.shape[1]
                    comp_arrays.append(y_c)
                if comp_arrays and sr_mix is not None:
                    max_len = max(len(a) for a in comp_arrays)
                    y_mix = np.zeros((max_len, target_ch), dtype=np.float32)
                    for a in comp_arrays:
                        if a.shape[1] == 1 and target_ch == 2:
                            a_use = np.repeat(a, 2, axis=1)
                        elif a.shape[1] > target_ch:
                            a_use = a[:, :target_ch]
                        else:
                            a_use = a
                        y_mix[: len(a_use)] += a_use
                    pk = float(np.max(np.abs(y_mix))) if y_mix.size > 0 else 0.0
                    if pk > 0.98:
                        y_mix *= float(0.98 / pk)
                    out_arr = y_mix[:, 0] if target_ch == 1 else y_mix
                    tmp_fw = f"{folded_wav}.{os.getpid()}.tmp.wav"
                    sf.write(tmp_fw, out_arr, sr_mix, subtype=out_subtype)
                    os.replace(tmp_fw, folded_wav)
                    tmp_fm = f"{folded_meta_p}.{os.getpid()}.tmp"
                    with open(tmp_fm, "w", encoding="utf-8") as _ffm:
                        json.dump({"src_fingerprints": song_fps_cur}, _ffm)
                    os.replace(tmp_fm, folded_meta_p)
            if os.path.isfile(folded_wav):
                pending_mappings = [
                    (folded_wav_name, dst_n) if dst_n == "song.ogg" else (src_n, dst_n)
                    for src_n, dst_n in pending_mappings
                ]
            else:
                fold_failed_for_song_ogg = True
        except Exception as exc:
            fold_failed_for_song_ogg = True
            print(
                f"  [AudioFold] Warning: failed folding {folded_extra_stems} into song.ogg ({exc}); encoding base stem without poisoning manifest.",
                flush=True,
            )

    # Upgrade 7.2 & Pass 2.3: Encode pending .ogg stems to isolated temp path, validate, and atomically replace
    max_ogg_workers = min(max(1, int(ogg_threads or 6)), max(1, len(pending_mappings)))
    tmp_stage_root = os.path.join(out_dir, f".ogg_tmp_{os.getpid()}")
    os.makedirs(tmp_stage_root, exist_ok=True)
    locked_skip_files: list[str] = []
    try:
        if ffmpeg_exe:
            print(
                f"Using ffmpeg at '{ffmpeg_exe}' to encode {len(pending_mappings)} Ogg Vorbis stem(s) "
                f"concurrently (max_workers={max_ogg_workers}, -q:a 6)...",
                flush=True,
            )

            def _encode_one_ffmpeg(pair: tuple[str, str]) -> None:
                src_name, dst_name = pair
                src_path = os.path.join(stem_dir, src_name)
                dst_path = os.path.join(out_dir, dst_name)
                worker_dir = os.path.join(tmp_stage_root, str(threading.get_ident()))
                os.makedirs(worker_dir, exist_ok=True)
                tmp_dst_path = os.path.join(worker_dir, dst_name)
                cmd = [
                    ffmpeg_exe,
                    "-y",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    src_path,
                    "-c:a",
                    "libvorbis",
                    "-q:a",
                    "6",
                    tmp_dst_path,
                ]
                subprocess.run(cmd, stdin=subprocess.DEVNULL, timeout=300, check=True, **hidden_subprocess_kwargs())
                valid_ff, _ = _is_valid_ogg_vorbis(tmp_dst_path)
                if not valid_ff:
                    raise RuntimeError(f"Encoded Ogg Vorbis validation failed for '{dst_name}'")
                try:
                    os.replace(tmp_dst_path, dst_path)
                except PermissionError:
                    if os.path.isfile(dst_path) and os.path.getsize(dst_path) > 10240:
                        locked_skip_files.append(dst_name)
                        print(
                            f"   [Stage4] Warning: '{dst_name}' is locked by another process (e.g. YARG); keeping existing .ogg file.",
                            flush=True,
                        )
                        return
                    raise

            with ThreadPoolExecutor(max_workers=max_ogg_workers) as pool:
                list(pool.map(_encode_one_ffmpeg, pending_mappings))
        else:
            print("ffmpeg not found on PATH; encoding Ogg Vorbis directly via libsndfile (soundfile)...", flush=True)

            def _encode_one_sf(pair: tuple[str, str]) -> None:
                src_name, dst_name = pair
                src_path = os.path.join(stem_dir, src_name)
                dst_path = os.path.join(out_dir, dst_name)
                worker_dir = os.path.join(tmp_stage_root, str(threading.get_ident()))
                os.makedirs(worker_dir, exist_ok=True)
                tmp_dst_path = os.path.join(worker_dir, dst_name)
                data, sr = sf.read(src_path, dtype="float32")
                sf.write(tmp_dst_path, data, sr, format="OGG", subtype="VORBIS")
                valid_sf, _ = _is_valid_ogg_vorbis(tmp_dst_path)
                if not valid_sf:
                    raise RuntimeError(f"SoundFile Vorbis validation failed for '{dst_name}'")
                try:
                    os.replace(tmp_dst_path, dst_path)
                except PermissionError:
                    if os.path.isfile(dst_path) and os.path.getsize(dst_path) > 10240:
                        locked_skip_files.append(dst_name)
                        print(
                            f"   [Stage4] Warning: '{dst_name}' is locked by another process (e.g. YARG); keeping existing .ogg file.",
                            flush=True,
                        )
                        return
                    raise

            with ThreadPoolExecutor(max_workers=max_ogg_workers) as pool:
                list(pool.map(_encode_one_sf, pending_mappings))
    finally:
        shutil.rmtree(tmp_stage_root, ignore_errors=True)

    if not locked_skip_files:
        _write_ogg_manifest()
    return song_length_ms


def write_song_ini(
    out_dir: str,
    song_length_ms: int,
    name: str,
    artist: str,
    album: str,
    genre: str,
    year: str,
    active_tracks: set[str] | None = None,
    timestamp: str = "",
    tag: str = "",
    bpm: float = 120.0,
    gem_counts: dict | None = None,
    album_track: int | str | None = None,
    playlist: str = "",
    playlist_track: int | str | None = None,
    chart_score: EventList | None = None,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    diff_guitar_override: int | None = None,
    diff_rhythm_override: int | None = None,
    diff_bass_override: int | None = None,
    version_label: str = PIPELINE_VERSION,
    provenance_id: str = "",
    target: str = DEFAULT_OUTPUT_TARGET,
    charter: str = "",
    loading_phrase: str = "",
    include_version_prefix: bool = False,
):
    """Write standard Clone Hero / YARG song.ini configuration based on included instrument tracks."""
    if active_tracks is None:
        active_tracks = {"PART GUITAR", "PART BASS", "PART DRUMS", "PART KEYS"}
    dynamic_tiers: dict[str, int] = {}
    if chart_score is not None:
        try:
            _tier_overrides: dict[str, int] = {}
            if "PART GUITAR" not in active_tracks:
                _tier_overrides["diff_guitar"] = -1
            elif diff_guitar_override is not None:
                _tier_overrides["diff_guitar"] = int(diff_guitar_override)
            if "PART BASS" not in active_tracks:
                _tier_overrides["diff_bass"] = -1
            elif diff_bass_override is not None:
                _tier_overrides["diff_bass"] = int(diff_bass_override)
            dynamic_tiers = compute_song_ini_difficulty_tiers(
                chart_score,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                diff_overrides=_tier_overrides or None,
            )
        except Exception:
            dynamic_tiers = {}

    if "PART GUITAR" not in active_tracks:
        diff_g = -1
    elif diff_guitar_override is not None:
        diff_g = int(diff_guitar_override)
    elif dynamic_tiers.get("diff_guitar", -1) >= 0:
        diff_g = int(dynamic_tiers["diff_guitar"])
    else:
        diff_g = 3

    if "PART BASS" not in active_tracks:
        diff_b = -1
    elif diff_bass_override is not None:
        diff_b = int(diff_bass_override)
    elif dynamic_tiers.get("diff_bass", -1) >= 0:
        diff_b = int(dynamic_tiers["diff_bass"])
    else:
        diff_b = 2

    if "PART DRUMS" not in active_tracks:
        diff_d = -1
        diff_dr = -1
    else:
        diff_d = int(dynamic_tiers["diff_drums"]) if dynamic_tiers.get("diff_drums", -1) >= 0 else 3
        diff_dr = int(dynamic_tiers["diff_drums_real"]) if dynamic_tiers.get("diff_drums_real", -1) >= 0 else diff_d

    if "PART KEYS" not in active_tracks:
        diff_k = -1
    elif dynamic_tiers.get("diff_keys", -1) >= 0:
        diff_k = int(dynamic_tiers["diff_keys"])
    else:
        diff_k = 3

    has_real_keys = "PART REAL_KEYS_X" in active_tracks
    if not has_real_keys and chart_score is not None:
        has_real_keys = any(
            getattr(ev, "mtype", None) == M_TRACKNAME and str(getattr(ev, "value", "")).strip() == "PART REAL_KEYS_X"
            for ev in chart_score.stream()
        )
    elif not has_real_keys and chart_score is None and "PART KEYS" in active_tracks:
        has_real_keys = True
    if not has_real_keys:
        diff_kr = -1
    elif dynamic_tiers.get("diff_keys_real", -1) >= 0:
        diff_kr = int(dynamic_tiers["diff_keys_real"])
    else:
        diff_kr = diff_k if diff_k >= 0 else 3
    if "PART VOCALS" not in active_tracks:
        diff_v = -1
    elif dynamic_tiers.get("diff_vocals", -1) >= 0:
        diff_v = int(dynamic_tiers["diff_vocals"])
    else:
        diff_v = 3

    if "HARM2" not in active_tracks:
        diff_vh = -1
    elif dynamic_tiers.get("diff_vocals_harm", -1) >= 0:
        diff_vh = int(dynamic_tiers["diff_vocals_harm"])
    else:
        diff_vh = 3
    active_inst_tiers = [x for x in (diff_g, diff_b, diff_d, diff_k) if x >= 0]
    if dynamic_tiers.get("diff_band", -1) >= 0 and active_inst_tiers:
        diff_band_val = int(dynamic_tiers["diff_band"])
    elif active_inst_tiers:
        diff_band_val = int(round(sum(active_inst_tiers) / float(len(active_inst_tiers))))
    else:
        diff_band_val = 3

    def _clean_ini_val(val: Any) -> str:
        return re.sub(r"[\r\n]+", " ", str(val if val is not None else "")).strip()

    eff_ver = _clean_ini_val(version_label or PIPELINE_VERSION) or PIPELINE_VERSION
    eff_target = normalize_output_target(target)
    clean_name_in = _clean_ini_val(name)
    clean_artist = _clean_ini_val(artist)
    clean_album = _clean_ini_val(album)
    clean_genre = _clean_ini_val(genre)
    clean_year = _clean_ini_val(year)
    clean_tag = _clean_ini_val(tag)
    clean_ts = _clean_ini_val(timestamp)
    full_name = _clean_ini_val(
        format_song_ini_title(clean_name_in, eff_ver, include_version_prefix=include_version_prefix)
    )
    eff_charter = _clean_ini_val(charter) or DEFAULT_CHARTER
    raw_lp = str(loading_phrase if loading_phrase is not None else "").strip()
    eff_loading_phrase = (
        re.sub(r"\r\n|\r|\n", "<br>", raw_lp).strip() if raw_lp else DEFAULT_LOADING_PHRASE
    )

    album_track_line = ""
    if album_track is not None and str(album_track).strip() != "":
        try:
            trk_int = int(str(album_track).strip())
            if trk_int > 0:
                album_track_line = f"album_track = {trk_int}\n"
        except Exception:
            pass

    playlist_lines = ""
    clean_playlist = _clean_ini_val(playlist)
    if clean_playlist:
        playlist_lines += f"playlist = {clean_playlist}\n"
    if playlist_track is not None and str(playlist_track).strip() != "":
        try:
            pl_trk_int = int(str(playlist_track).strip())
            if pl_trk_int > 0:
                playlist_lines += f"playlist_track = {pl_trk_int}\n"
        except Exception:
            pass

    eff_prov_id = _clean_ini_val(provenance_id)
    if not eff_prov_id and chart_score is not None:
        try:
            eff_prov_id = _clean_ini_val(extract_midi_provenance(chart_score).get("provenance_id", ""))
        except Exception:
            eff_prov_id = ""
        if not eff_prov_id:
            try:
                eff_prov_id = f"7br:{eff_ver}:{compute_chart_provenance_fingerprint(chart_score, version_label=eff_ver, target=eff_target)}"
            except Exception:
                eff_prov_id = ""

    provenance_lines = (
        f"generator = {PROVENANCE_ENGINE_NAME} ({eff_ver})\n"
        f"generator_url = {PROVENANCE_REPO_URL}\n"
    )
    if eff_prov_id:
        provenance_lines += f"provenance_id = {eff_prov_id}\n"

    has_rhythm = "PART RHYTHM" in active_tracks
    if not has_rhythm:
        diff_r_line = ""
    elif diff_rhythm_override is not None:
        diff_r_line = f"diff_rhythm = {int(diff_rhythm_override)}\n"
    elif dynamic_tiers.get("diff_rhythm", -1) >= 0:
        diff_r_line = f"diff_rhythm = {int(dynamic_tiers['diff_rhythm'])}\n"
    else:
        diff_r_line = f"diff_rhythm = {diff_g if diff_g >= 0 else 2}\n"

    pro_drums_str = "True" if diff_d >= 0 else "False"
    preview_start_ms = min(45000, max(0, int(song_length_ms) // 3))
    ini_path = os.path.join(out_dir, "song.ini")
    ini_content = f"""[song]
name = {full_name}
artist = {clean_artist}
album = {clean_album}
genre = {clean_genre}
year = {clean_year}
{album_track_line}{playlist_lines}charter = {eff_charter}
song_length = {song_length_ms}
preview_start_time = {preview_start_ms}
pro_drums = {pro_drums_str}
diff_guitar = {diff_g}
{diff_r_line}diff_bass = {diff_b}
diff_drums = {diff_d}
diff_drums_real = {diff_dr}
diff_keys = {diff_k}
diff_keys_real = {diff_kr}
diff_vocals = {diff_v}
diff_vocals_harm = {diff_vh}
diff_band = {diff_band_val}
loading_phrase = {eff_loading_phrase}
{provenance_lines}"""
    with open(ini_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(ini_content)
    return ini_path, diff_k


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Stage 4: Add Drum Fills, EVENTS & BEAT tracks, encode .ogg stems, and package song.ini"
    )
    parser.add_argument("--stem-dir", default=DEFAULT_STEM_DIR, help="Path to separated 6-stem directory")
    parser.add_argument("--grid-out", default=DEFAULT_GRID_NPZ, help="Path to beat grid .npz file")
    parser.add_argument("--midi-in", default=DEFAULT_MIDI_IN, help="Input MIDI path")
    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR, help="Output Clone Hero / YARG song folder")
    parser.add_argument("--name", default="Agape", help="Song title for song.ini")
    parser.add_argument("--artist", default="Bear's Den", help="Artist name for song.ini")
    parser.add_argument("--album", default="Islands", help="Album name for song.ini")
    parser.add_argument("--genre", default="Indie Folk", help="Genre for song.ini")
    parser.add_argument("--year", default="2014", help="Release year for song.ini")
    parser.add_argument("--album-track", default="", help="Album track number for song.ini")
    parser.add_argument("--audio-path", default="", help="Source audio file path for ID3 tags / cover art")
    parser.add_argument("--album-dir", default="", help="Source album directory for folder cover art")
    parser.add_argument("--lyrics", default="", help="Explicit path to synced .lrc or plain .txt lyrics file")
    parser.add_argument(
        "--no-vocals",
        "--instrumental",
        dest="no_vocals",
        action="store_true",
        help="Omit vocals.ogg from the packaged output folder",
    )
    parser.add_argument(
        "--whisper",
        action="store_true",
        help="Enable Whisper transcription fallback when no .lrc/.txt/ID3 lyrics exist",
    )
    parser.add_argument(
        "--mute-keys-audio",
        action="store_true",
        help="Do not fold piano.wav into song.ogg when PART KEYS is explicitly excluded (--no-keys)",
    )
    parser.add_argument(
        "--reencode-audio",
        action="store_true",
        help="Force fresh .wav -> .ogg Vorbis encoding even when existing .ogg stems (> 10 KB) exist",
    )
    parser.add_argument(
        "--lyrics-guard",
        default="",
        help="Optional v5.4.4 lyrics sync guard mode (e.g. 'strict_audio_align')",
    )
    parser.add_argument("--timestamp", default="", help="Build timestamp")
    parser.add_argument("--tag", default="", help="Build tag")
    parser.add_argument("--version-label", default="", help="Optional full version tag (e.g. 'v6.0.0-ai')")
    parser.add_argument(
        "--exact-out-dir",
        action="store_true",
        default=False,
        help="Write directly to --out-dir without appending a version suffix",
    )
    parser.add_argument("--bpm", default=120.0, type=float, help="Global BPM")
    parser.add_argument("--gem-counts", default="", help="JSON string of gem counts")
    parser.add_argument("--song-id", default="", help="Original Song ID for ogg reuse")
    parser.add_argument("--ogg-threads", default=6, type=int, help="Max concurrent Ogg Vorbis encoder threads (default=6)")
    parser.add_argument("--playlist", default="", help="Playlist name for song.ini (e.g. '7-Bit Rocker Benchmark')")
    parser.add_argument("--playlist-track", default="", help="Playlist track order number for song.ini")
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
        help="Accepted with --choral-harmonies; enables choral HARM2/HARM3 de-jitter & string-bleed gate",
    )
    parser.add_argument(
        "--choral-harmonies",
        action="store_true",
        default=False,
        help="Enable choral HARM2/HARM3 vibrato coalescing and string/flute bleed gate",
    )
    parser.add_argument(
        "--audio-stem-dir",
        default="",
        help="Optional clean canonical WAV stem directory for .ogg encoding (defaults to --stem-dir; used by Ensemble Mode so blended analysis stems never double-render in playback audio)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    eff_ver = str(getattr(args, "version_label", "") or "").strip() or PIPELINE_VERSION
    out_parent = os.path.dirname(os.path.abspath(args.out_dir))
    out_base = os.path.basename(os.path.abspath(args.out_dir))
    if not getattr(args, "exact_out_dir", False) and not re.search(r"\[\d{8}_\d{4}[^\]]*\]\s*$", out_base):
        args.out_dir = os.path.join(out_parent, format_versioned_name(out_base, eff_ver))
    os.makedirs(args.out_dir, exist_ok=True)
    output_notes_mid = os.path.join(args.out_dir, "notes.mid")

    print(f"1. Loading beat grid ('{args.grid_out}') and MIDI ('{args.midi_in}')...", flush=True)
    with np.load(args.grid_out) as grid_data:
        beat_times = np.array(grid_data["beat_times"], copy=True)
        beat_ticks = np.array(grid_data["beat_ticks"], copy=True)
    base_score = pt.readsmf(args.midi_in)

    midi_in_dir = os.path.dirname(os.path.abspath(args.midi_in))
    hint_vocals_disabled = False
    hint_keys_mode = "standard"
    for _h_dir in (midi_in_dir, args.out_dir, args.stem_dir):
        if _h_dir and os.path.isdir(_h_dir):
            hints_cache_p = os.path.join(_h_dir, "_resolved_chart_hints.json")
            if os.path.isfile(hints_cache_p):
                try:
                    with open(hints_cache_p, "r", encoding="utf-8") as _hf:
                        _hobj = json.load(_hf)
                    if isinstance(_hobj, dict):
                        if _hobj.get("vocals") is False or _hobj.get("vocals_enabled") is False:
                            hint_vocals_disabled = True
                        if _hobj.get("keys_mode"):
                            hint_keys_mode = str(_hobj.get("keys_mode") or "standard").strip().lower()
                        break
                except Exception:
                    pass
    effective_no_vocals = bool(args.no_vocals or hint_vocals_disabled)

    print("2. Adding Drum Fills (120-124), Stage 5 Vocals/Harmonies, EVENTS track, and BEAT track...", flush=True)
    final_score, midi_summary = build_drum_fills_events_and_beat(
        base_score,
        beat_times,
        beat_ticks,
        stem_dir=args.stem_dir,
        global_bpm=args.bpm,
        song_title=args.name,
        force_instrumental=effective_no_vocals,
        use_whisper=args.whisper,
        lyrics_path=args.lyrics or None,
        audio_path=args.audio_path or None,
        album_dir=args.album_dir or None,
        song_id=args.song_id,
        lyrics_guard=args.lyrics_guard,
        target=args.target,
        hints_dir=midi_in_dir,
        choral_harmonies=bool(getattr(args, "choral_harmonies", False) or getattr(args, "orchestral_drums", False)),
        version_label=eff_ver,
    )

    if os.path.abspath(args.midi_in) != os.path.abspath(output_notes_mid):
        final_score.writesmf(args.midi_in)
    final_score.writesmf(output_notes_mid)
    vox_sum = midi_summary.get("vocal_summary", {})
    if vox_sum.get("active"):
        vox_line = (
            f"   - Stage 5 Vocals/Harmonies : PART VOCALS={vox_sum['part_vocals_notes']} notes "
            f"({vox_sum['phrases']} phrases, {vox_sum['overdrive_phrases']} OD, "
            f"HARM1={vox_sum['harm1_notes']}, HARM2={vox_sum['harm2_notes']}, "
            f"Source={vox_sum.get('lyric_source', 'Auto')})\n"
        )
    else:
        vox_line = f"   - Stage 5 Vocals/Harmonies : Skipped ({vox_sum.get('reason', 'Inactive')})\n"
    print(
        f"   Saved {midi_summary['total_tracks']}-track Format-1 SMF to '{output_notes_mid}'\n"
        f"   - Active Instruments       : {', '.join(sorted(midi_summary['active_tracks']))}\n"
        f"   - Drum Fill Lanes (120-124): {midi_summary['drum_fills']} fills ({midi_summary['drum_fill_notes']} NoteEvents)\n"
        f"{vox_line}"
        f"   - EVENTS Track (tk={midi_summary['events_tk']})      : {midi_summary['events_count']} text events ({midi_summary['practice_sections']} practice sections)\n"
        f"   - BEAT Track (tk={midi_summary['beat_tk']})        : {midi_summary['beat_markers']} beat markers (Pitch 12/13)",
        flush=True,
    )

    print("3. Converting separated stems to multi-track Ogg Vorbis files...", flush=True)
    active_trks = midi_summary["active_tracks"]
    has_guitar = ("PART GUITAR" in active_trks) or ("PART RHYTHM" in active_trks)
    has_bass = "PART BASS" in active_trks
    has_drums = "PART DRUMS" in active_trks
    has_keys = "PART KEYS" in active_trks
    has_vocals = (not effective_no_vocals) and ("PART VOCALS" in active_trks)
    eff_audio_stem_dir = str(getattr(args, "audio_stem_dir", "") or "").strip() or args.stem_dir
    song_length_ms = convert_stems_to_ogg(
        eff_audio_stem_dir,
        args.out_dir,
        song_id=args.song_id,
        include_keys=has_keys,
        include_vocals=has_vocals,
        fold_skipped_piano_into_song=not args.mute_keys_audio,
        include_guitar=has_guitar,
        include_bass=has_bass,
        include_drums=has_drums,
        reencode_audio=args.reencode_audio,
        ogg_threads=max(1, int(args.ogg_threads or 6)),
        fold_skipped_vocals_into_song=(not effective_no_vocals),
        keys_mode=hint_keys_mode,
    )

    art_path = export_album_art(
        audio_path=args.audio_path or None,
        out_dir=args.out_dir,
        album_dir=args.album_dir or None,
        song_id=args.song_id,
    )
    if art_path:
        print(f"   Extracted/copied album cover art -> '{art_path}'", flush=True)

    import json
    gem_counts = {}
    if args.gem_counts:
        try:
            gem_counts = json.loads(args.gem_counts)
        except Exception:
            pass

    song_length_ms = max(int(song_length_ms), int(midi_summary.get("min_song_length_ms", 0)))
    if int(midi_summary.get("trimmed_outro_end_ms", 0)) > 0:
        song_length_ms = min(int(song_length_ms), int(midi_summary["trimmed_outro_end_ms"]) + 2000)
    csc_g_tier, csc_g_info = compute_csc_5lane_difficulty(
        final_score, "PART GUITAR", beat_times=beat_times, beat_ticks=beat_ticks
    )
    csc_r_tier = -1
    if "PART RHYTHM" in midi_summary["active_tracks"]:
        csc_r_tier, _ = compute_csc_5lane_difficulty(
            final_score, "PART RHYTHM", beat_times=beat_times, beat_ticks=beat_ticks
        )
    csc_b_tier, csc_b_info = compute_csc_5lane_difficulty(
        final_score, "PART BASS", beat_times=beat_times, beat_ticks=beat_ticks
    )
    ini_path, diff_k = write_song_ini(
        out_dir=args.out_dir,
        song_length_ms=song_length_ms,
        name=args.name,
        artist=args.artist,
        album=args.album,
        genre=args.genre,
        year=args.year,
        active_tracks=midi_summary["active_tracks"],
        timestamp=args.timestamp,
        tag=args.tag,
        bpm=args.bpm,
        gem_counts=gem_counts,
        album_track=args.album_track,
        playlist=args.playlist,
        playlist_track=args.playlist_track,
        chart_score=final_score,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        diff_guitar_override=(csc_g_tier if csc_g_tier >= 0 else None),
        diff_rhythm_override=(csc_r_tier if csc_r_tier >= 0 else None),
        diff_bass_override=(csc_b_tier if csc_b_tier >= 0 else None),
        version_label=eff_ver,
        provenance_id=str(midi_summary.get("provenance_id", "")),
        target=args.target,
    )
    print(
        f"4. Generated '{ini_path}' (song_length = {song_length_ms} ms, "
        f"diff_guitar = {csc_g_tier} [CSC={csc_g_info['score']:.2f}], "
        f"diff_bass = {csc_b_tier} [CSC={csc_b_info['score']:.2f}], "
        f"diff_keys = {diff_k})...",
        flush=True,
    )

    print(f"\n=== PACKAGED SONG DIRECTORY: {args.out_dir} ===", flush=True)
    for fname in sorted(os.listdir(args.out_dir)):
        fpath = os.path.join(args.out_dir, fname)
        size_bytes = os.path.getsize(fpath)
        size_kb = size_bytes / 1024.0
        size_mb = size_kb / 1024.0
        if size_mb >= 1.0:
            print(f"  - {fname:<15} : {size_bytes:>10,} bytes ({size_mb:.2f} MB)", flush=True)
        else:
            print(f"  - {fname:<15} : {size_bytes:>10,} bytes ({size_kb:.2f} KB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
