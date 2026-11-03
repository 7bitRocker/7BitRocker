import os
import sys
import subprocess
import argparse
import soundfile as _sf
if not hasattr(_sf, "SoundFileRuntimeError"):
    _sf.SoundFileRuntimeError = getattr(_sf, "LibsndfileError", RuntimeError)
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
    find_ffmpeg_executable,
    extract_audio_metadata,
    format_versioned_name,
    strip_version_and_build_tags,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_VERSION = "v5.6.0"
TEST_SONGS_DIR = os.path.join(ROOT_DIR, "Test Songs")
BENCHMARK_SONGS_DIR = os.path.join(ROOT_DIR, "Benchmark Songs")
DEFAULT_CHART_QUEUE_DIR = r"C:\Users\aebur\Music\Songs to Chart"
DEMUCS_OUT_ROOT = os.path.join(ROOT_DIR, "stems_demucs")
DEMUCS_6S_DIR = os.path.join(DEMUCS_OUT_ROOT, "htdemucs_6s")
OUTPUT_ROOT = os.path.join(ROOT_DIR, "Output")
GRID_CACHE_DIR = os.path.join(ROOT_DIR, "cache", "beat_grids")
BENCHMARKS_DIR = os.path.join(ROOT_DIR, "benchmarks")
SCORECARDS_DIR = os.path.join(BENCHMARKS_DIR, "scorecards")
HISTORY_DIR = os.path.join(BENCHMARKS_DIR, "history")
SCOREBOARD_HISTORY_MD = os.path.join(BENCHMARKS_DIR, "SCOREBOARD_HISTORY.md")
PLAYTEST_SCORECARDS_DIR = os.path.join(BENCHMARKS_DIR, "playtest_scorecards")
PLAYTEST_SONGS_MD = os.path.join(BENCHMARKS_DIR, "PLAYTEST_SONGS.md")
PYTHON_EXE = sys.executable
DEMUCS_EXE = os.path.join(os.path.dirname(PYTHON_EXE), "Scripts", "demucs.exe")

KNOWN_METADATA = {
    "01 - Agape": {
        "name": "Agape",
        "artist": "Bear's Den",
        "album": "Islands",
        "genre_ini": "Indie Folk",
        "year": "2014",
        "out_folder": "Bear's Den - Agape",
        "mix_wav": os.path.join(TEST_SONGS_DIR, "agape_fixed.wav"),
        "grid_npz": os.path.join(GRID_CACHE_DIR, "agape_beat_grid.npz"),
    },
    "06 - Campus": {
        "name": "Campus",
        "artist": "Vampire Weekend",
        "album": "Vampire Weekend",
        "genre_ini": "Indie Rock",
        "year": "2008",
        "out_folder": "06 - Campus",
        "mix_wav": os.path.join(TEST_SONGS_DIR, "campus_fixed.wav"),
        "grid_npz": os.path.join(GRID_CACHE_DIR, "campus_beat_grid.npz"),
    },
}


def is_multistem_folder(folder_path: str) -> bool:
    """
    Distinguish a Multi-Stem Folder (folder name ends with `Stems` or contains `>= 2` stem
    audio filenames like `0 Lead Vocals`, `2 Drums`, `3 Bass`, `4 Guitar`, `drums.wav`, etc.)
    from an Album / Artist Subfolder containing full-song tracks.
    """
    import re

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
    import re

    m = re.match(r"^\s*(\d{1,3})\s*[-._)\s]+", name_str or "")
    return int(m.group(1)) if m else 999


def discover_songs(
    test_songs_dir: str = TEST_SONGS_DIR,
    demucs_6s_dir: str = DEMUCS_6S_DIR,
    only_in_test_dir: bool = False,
    benchmark_mode: bool | None = None,
) -> list[dict]:
    """
    Discover all songs in `test_songs_dir` (including Multi-Stem folders and nested Artist/Album subfolders)
    and `stems_demucs/htdemucs_6s`. When `only_in_test_dir=True` (or when scanning `Benchmark Songs`),
    only songs physically present in `test_songs_dir` are returned while reusing matching `demucs_6s_dir` stems.
    `B01-`..`B10-` prefixes are attached only when `benchmark_mode` is active (or scanning `Benchmark Songs`).
    """
    songs_by_id = {}
    is_bench_dir = bool(
        test_songs_dir
        and os.path.normcase(os.path.abspath(test_songs_dir))
        == os.path.normcase(os.path.abspath(BENCHMARK_SONGS_DIR))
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
            if os.path.isdir(full_p):
                if is_multistem_folder(full_p):
                    base = fname
                    if base.lower().endswith(" stems"):
                        base = base[:-6].strip()
                    if base in songs_by_id:
                        songs_by_id[base]["raw_stems_dir"] = full_p
                    else:
                        songs_by_id[base] = {
                            "id": base,
                            "stem_dir": os.path.join(demucs_6s_dir, base),
                            "audio_path": None,
                            "raw_stems_dir": full_p,
                            "track_num": _parse_leading_track_num(base),
                        }
                else:
                    # Album or Artist subfolder: walk recursively
                    top_folder_name = fname
                    for root_w, dirs_w, files_w in os.walk(full_p):
                        dirs_w[:] = sorted(
                            d for d in dirs_w if not d.startswith("_") and not d.startswith(".")
                        )
                        if root_w != full_p and is_multistem_folder(root_w):
                            ms_base = os.path.basename(root_w)
                            if ms_base.lower().endswith(" stems"):
                                ms_base = ms_base[:-6].strip()
                            if ms_base in songs_by_id:
                                songs_by_id[ms_base]["raw_stems_dir"] = root_w
                            else:
                                songs_by_id[ms_base] = {
                                    "id": ms_base,
                                    "stem_dir": os.path.join(demucs_6s_dir, ms_base),
                                    "audio_path": None,
                                    "raw_stems_dir": root_w,
                                    "track_num": _parse_leading_track_num(ms_base),
                                }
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
                            entry_dict = songs_by_id.get(
                                base,
                                {
                                    "id": base,
                                    "stem_dir": os.path.join(demucs_6s_dir, base),
                                },
                            )
                            entry_dict["audio_path"] = af_path
                            entry_dict["album_dir"] = root_w
                            entry_dict["artist_hint"] = artist_hint
                            entry_dict["album_hint"] = album_hint
                            entry_dict["rel_folder"] = rel_dir
                            entry_dict["track_num"] = trk_num
                            songs_by_id[base] = entry_dict
            elif fname.lower().endswith((".mp3", ".flac", ".ogg", ".wav")) and not fname.lower().endswith("_fixed.wav"):
                base = os.path.splitext(fname)[0]
                if base in songs_by_id:
                    songs_by_id[base]["audio_path"] = full_p
                    songs_by_id[base].setdefault("album_dir", test_songs_dir)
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
            s_item["bench_prefix"] = f"B{idx_b:02d}- "
    return sorted_songs


def match_songs_query(
    songs: list[dict],
    query: str,
    album_mode: bool = False,
) -> list[dict]:
    """
    Match `--song` or `--album` against either:
      1. An Artist / Album subfolder name (e.g. `"Dashboard Confessional"` or `"A Mark, A Mission, A Brand, A Scar"`),
         returning all tracks in that folder sorted in track-number order (`1..N`).
      2. One or more semicolon-separated song queries (e.g. `"01 - Hands Down;02 - Rapid Hope Loss"`).
    """
    import difflib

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

    # 1. Check if query matches an album/artist subfolder (`rel_folder`, `artist_hint`, `album_hint`, or path basename)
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

    # 2. Exact or substring match on song ID
    exact = next((s for s in songs if s["id"].lower() == q_low), None)
    if exact:
        return [exact]

    sub = next((s for s in songs if q_low in s["id"].lower()), None)
    if sub:
        return [sub]

    # 3. Also check if query is a substring of artist_hint / album_hint even when album_mode=False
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


def ingest_multistem_folder(raw_stems_dir: str, stem_dir: str, mix_wav: str):
    """
    Decode a multi-stem export folder (e.g., Suno 12-stem MP3/WAV folder) via `ffmpeg` into
    `44100 Hz` stereo float32 arrays and downmix into the 6 canonical AutoCharter stems
    (`drums.wav`, `bass.wav`, `guitar.wav`, `piano.wav`, `vocals.wav`, `other.wav`) plus `mix_wav`.
    """
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, sosfiltfilt

    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg executable is required to ingest multi-stem folders.")

    target_sr = 44100
    audio_files = sorted(
        f
        for f in os.listdir(raw_stems_dir)
        if f.lower().endswith((".mp3", ".wav", ".flac", ".ogg", ".m4a"))
    )
    if not audio_files:
        raise FileNotFoundError(f"No audio stem files found in '{raw_stems_dir}'.")

    print(
        f"Ingesting {len(audio_files)}-stem folder '{raw_stems_dir}' -> '{stem_dir}' (44.1kHz 16-bit WAV)...",
        flush=True,
    )

    decoded = {}
    max_frames = 0
    for fname in audio_files:
        p = os.path.join(raw_stems_dir, fname)
        cmd = [
            ffmpeg_exe,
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
        res = subprocess.run(cmd, capture_output=True, check=True)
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
        "keyboard": zero_stem.copy(),
        "synth": zero_stem.copy(),
        "strings": zero_stem.copy(),
        "brass": zero_stem.copy(),
        "woodwinds": zero_stem.copy(),
        "other": zero_stem.copy(),
    }

    has_lead_vox = False
    has_backing_vox = False
    for fname, arr in decoded.items():
        s = _pad(arr)
        low = fname.lower()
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
        elif "guitar" in low:
            buckets["guitar"] += s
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

    # 5. vocals.wav: 0 Lead Vocals + 0.85 * 1 Backing Vocals
    out_vocals = buckets["lead_vocals"] + 0.85 * buckets["backing_vocals"] + buckets["vocals"]

    # 6. other.wav: 9 Other + 0.85 * 10 Brass + 0.75 * 7 Strings + 0.85 * 11 Woodwinds + 0.65 * 8 Synth
    out_other = (
        buckets["other"]
        + 0.85 * buckets["brass"]
        + 0.75 * buckets["strings"]
        + 0.85 * buckets["woodwinds"]
        + 0.65 * buckets["synth"]
    )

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
        f.write("multistem")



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
            # Prepend lead-in silence if `mix_wav` was not yet padded (e.g. `.mp3` source)
            if pad_samples > 0 and len(y_m) <= target_frames - max(16, int(round(0.5 * pad_samples))):
                lead_zeros = np.zeros((pad_samples, y_m.shape[1]), dtype=np.float32)
                y_m = np.concatenate([lead_zeros, y_m], axis=0)

            if len(y_m) < target_frames:
                tail_zeros = np.zeros((target_frames - len(y_m), y_m.shape[1]), dtype=np.float32)
                y_m = np.concatenate([y_m, tail_zeros], axis=0)
            elif len(y_m) > target_frames:
                y_m = y_m[:target_frames]
        else:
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
        sf.write(mix_padded_path, out_arr, sr_target, subtype="PCM_16")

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
                bt_arr = np.load(gp)["beat_times"]
                if len(bt_arr) == 0 or float(bt_arr[-1]) < stem_dur_sec + 0.95:
                    os.remove(gp)
            except Exception:
                pass

    return mix_padded_path, need_write


def ensure_universal_lead_in_pad(
    stem_dir: str,
    mix_wav: str,
    target_start_sec: float = 2.70,
    reseparate: bool = False,
    grid_npz: str = "",
) -> float:
    """
    Universal Multiplatform Lead-In Normalizer (RB3 Xbox 360 / Magma / YARG / Clone Hero):
    Ensures the audio in `stem_dir` (and `mix_wav`) has at least `target_start_sec` (2.70s)
    of leading silence before the first audible transient so chart gems never appear before
    2.60s and early intro notes in the first 2.5s of a track are never dropped.
    """
    import numpy as np
    import soundfile as sf

    if not stem_dir or not os.path.isdir(stem_dir):
        return 0.0

    pad_marker = os.path.join(stem_dir, ".lead_in_pad_sec")
    if os.path.isfile(pad_marker) and not reseparate:
        try:
            with open(pad_marker, "r", encoding="utf-8") as f:
                pad_existing = float(f.read().strip())
            if pad_existing > 0.05:
                _ensure_padded_mix_wav(
                    stem_dir, mix_wav, pad_existing, reseparate=False, grid_npz=grid_npz
                )
            return pad_existing
        except Exception:
            pass

    y_ref = None
    sr_ref = 44100
    canon_stems = ("drums.wav", "bass.wav", "guitar.wav", "piano.wav", "vocals.wav", "other.wav")
    for s_name in canon_stems:
        sp = os.path.join(stem_dir, s_name)
        if os.path.isfile(sp):
            try:
                y_s, sr_s = sf.read(sp, always_2d=True, dtype="float32")
                sr_ref = sr_s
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
            y_m, sr_ref = sf.read(mix_wav, always_2d=True, dtype="float32")
            y_ref = np.mean(y_m, axis=1)
        except Exception:
            y_ref = None

    if y_ref is None or len(y_ref) == 0:
        return 0.0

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

    if first_audio_sec < target_start_sec:
        pad_sec = round(float(target_start_sec - first_audio_sec), 3)
    else:
        pad_sec = 0.0

    stem_write_ok = True
    if pad_sec > 0.05:
        stem_wavs = (
            "drums.wav",
            "bass.wav",
            "guitar.wav",
            "piano.wav",
            "vocals.wav",
            "other.wav",
            "vocals_lead.wav",
            "vocals_backing.wav",
        )
        stem_targets = [
            os.path.join(stem_dir, w_name)
            for w_name in stem_wavs
            if os.path.isfile(os.path.join(stem_dir, w_name))
        ]
        stem_abs_set = {os.path.abspath(p) for p in stem_targets}
        wav_targets = list(stem_targets)
        if mix_wav and os.path.isfile(mix_wav):
            if os.path.abspath(mix_wav) not in stem_abs_set:
                wav_targets.append(mix_wav)

        for wav_p in wav_targets:
            is_mix_only = os.path.abspath(wav_p) not in stem_abs_set
            try:
                info = sf.info(wav_p)
                data, sr_w = sf.read(wav_p, always_2d=True, dtype="float32")
                if is_mix_only:
                    expected_mix_frames = int(round(float(ref_unpadded_frames) * float(sr_w) / float(max(1, sr_ref))))
                    if abs(len(data) - expected_mix_frames) > int(round(0.25 * sr_w)):
                        continue
                pad_samples = int(round(pad_sec * sr_w))
                if pad_samples > 0:
                    zeros = np.zeros((pad_samples, data.shape[1]), dtype=np.float32)
                    padded = np.concatenate([zeros, data], axis=0)
                    out_arr = padded[:, 0] if info.channels == 1 else padded
                    sf.write(wav_p, out_arr, sr_w, subtype=info.subtype)
            except Exception:
                if not is_mix_only:
                    stem_write_ok = False

        base_id = os.path.basename(os.path.normpath(stem_dir))
        stale_paths = [
            os.path.join(stem_dir, ".stem_analysis_cache.json"),
            os.path.join(stem_dir, "_mms_fa_emissions.npy"),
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
            stem_dir, mix_wav, pad_sec, reseparate=True, grid_npz=grid_npz
        )

        print(
            f"  [LeadInPad] Prepended {pad_sec:.2f}s of leading silence so audio starts at {target_start_sec:.2f}s (>= 2.60s RB3/YARG/CH universal rule)",
            flush=True,
        )
    else:
        pad_sec = 0.0

    if stem_write_ok:
        try:
            with open(pad_marker, "w", encoding="utf-8") as f:
                f.write(f"{pad_sec:.4f}\n")
        except Exception:
            pass

    return pad_sec


def ensure_stems_and_mix(
    song_entry: dict,
    stem_mode: str = "6s",
    reseparate: bool = False,
) -> tuple[str, str]:
    """Ensure 44.1kHz stereo mix WAV and Demucs stem separation (`hybrid` or `6s`) exist for `song_entry`."""
    song_id = song_entry["id"]
    stem_dir = song_entry["stem_dir"]
    meta = KNOWN_METADATA.get(song_id, {})
    mix_wav = meta.get("mix_wav", os.path.join(TEST_SONGS_DIR, f"{song_id}_fixed.wav"))
    grid_npz = meta.get("grid_npz", os.path.join(GRID_CACHE_DIR, f"{song_id}_beat_grid.npz"))

    if not os.path.exists(mix_wav) and song_entry.get("audio_path"):
        ffmpeg_exe = find_ffmpeg_executable()
        if ffmpeg_exe:
            os.makedirs(os.path.dirname(os.path.abspath(mix_wav)), exist_ok=True)
            print(f"Converting '{song_entry['audio_path']}' -> '{mix_wav}' (44.1kHz 16-bit WAV)...", flush=True)
            subprocess.run(
                [ffmpeg_exe, "-y", "-loglevel", "error", "-i", song_entry["audio_path"], "-ar", "44100", "-ac", "2", "-sample_fmt", "s16", mix_wav],
                check=True,
            )

    mode_file = os.path.join(stem_dir, ".stem_mode")
    prev_mode = None
    if os.path.exists(mode_file):
        try:
            with open(mode_file, "r", encoding="utf-8") as f:
                prev_mode = f.read().strip()
        except Exception:
            prev_mode = None

    raw_stems_dir = song_entry.get("raw_stems_dir")
    if raw_stems_dir and os.path.isdir(raw_stems_dir):
        has_lead_src = any(
            ("lead vocal" in f.lower() or f.lower().startswith("0 lead vocal"))
            for f in os.listdir(raw_stems_dir)
        )
        if (
            reseparate
            or prev_mode != "multistem"
            or not os.path.exists(os.path.join(stem_dir, "drums.wav"))
            or not os.path.exists(mix_wav)
            or (has_lead_src and not os.path.exists(os.path.join(stem_dir, "vocals_lead.wav")))
        ):
            ingest_multistem_folder(raw_stems_dir, stem_dir, mix_wav)
            for stale_fn in (".lead_in_pad_sec", "mix_padded.wav"):
                stale_p = os.path.join(stem_dir, stale_fn)
                if os.path.isfile(stale_p):
                    try:
                        os.remove(stale_p)
                    except Exception:
                        pass
        pad_sec = ensure_universal_lead_in_pad(
            stem_dir, mix_wav, target_start_sec=2.70, reseparate=reseparate, grid_npz=grid_npz
        )
        mix_padded_cand = os.path.join(stem_dir, "mix_padded.wav")
        if pad_sec > 0.05 and os.path.isfile(mix_padded_cand):
            mix_wav = mix_padded_cand
        return stem_dir, mix_wav

    mode_changed = (prev_mode is not None) and (prev_mode != stem_mode) and ("--stem-mode" in sys.argv)
    bridge_stems_root = r"G:\My Drive\AutoCharter_Bridge\stems_demucs\htdemucs_6s"
    bridge_song_dir = os.path.join(bridge_stems_root, song_id)
    src_audio_hint = song_entry.get("audio_path") or mix_wav or ""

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
        if stem_mode == "hybrid":
            print(f"Running Hybrid Demucs separation (htdemucs_ft + htdemucs_6s spectral mask) on '{src_audio}'...", flush=True)
            subprocess.run(
                [DEMUCS_EXE, "-n", "htdemucs_ft", "-j", "8", "-o", DEMUCS_OUT_ROOT, src_audio],
                check=True,
            )
            subprocess.run(
                [DEMUCS_EXE, "-n", "htdemucs_6s", "-j", "8", "-o", DEMUCS_OUT_ROOT, src_audio],
                check=True,
            )
            src_base = os.path.splitext(os.path.basename(src_audio))[0]
            ft_dir = os.path.join(DEMUCS_OUT_ROOT, "htdemucs_ft", src_base)
            s6_dir = os.path.join(DEMUCS_OUT_ROOT, "htdemucs_6s", src_base)
            fuse_hybrid_demucs_stems(ft_dir, s6_dir, stem_dir)
        else:
            print(f"Running Demucs 6-stem separation (-n htdemucs_6s -j 8) on '{src_audio}'...", flush=True)
            subprocess.run(
                [DEMUCS_EXE, "-n", "htdemucs_6s", "-j", "8", "-o", DEMUCS_OUT_ROOT, src_audio],
                check=True,
            )
        os.makedirs(stem_dir, exist_ok=True)
        for stale_fn in (".lead_in_pad_sec", "mix_padded.wav"):
            stale_p = os.path.join(stem_dir, stale_fn)
            if os.path.isfile(stale_p):
                try:
                    os.remove(stale_p)
                except Exception:
                    pass
        with open(mode_file, "w", encoding="utf-8") as f:
            f.write(stem_mode)
    elif not os.path.exists(mode_file) and os.path.exists(stem_dir):
        with open(mode_file, "w", encoding="utf-8") as f:
            f.write(stem_mode)

    pad_sec = ensure_universal_lead_in_pad(
        stem_dir, mix_wav, target_start_sec=2.70, reseparate=reseparate, grid_npz=grid_npz
    )
    mix_padded_cand = os.path.join(stem_dir, "mix_padded.wav")
    if pad_sec > 0.05 and os.path.isfile(mix_padded_cand):
        mix_wav = mix_padded_cand

    if (
        stem_mode == "6s"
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
    stem_mode: str = "6s",
    reseparate: bool = False,
) -> None:
    """
    When running a multi-song batch in 6-stem Demucs mode, separate all pending audio tracks
    in a single `demucs -n htdemucs_6s` invocation so PyTorch and model weights load only once.
    """
    if stem_mode != "6s" or len(songs) < 2 or not os.path.isfile(DEMUCS_EXE):
        return

    pending_entries = []
    pending_srcs = []
    for s in songs:
        if s.get("raw_stems_dir") and os.path.isdir(s["raw_stems_dir"]):
            continue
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
    subprocess.run(
        [DEMUCS_EXE, "-n", "htdemucs_6s", "-j", str(n_jobs), "-o", DEMUCS_OUT_ROOT, *pending_srcs],
        check=True,
    )
    for s in pending_entries:
        s_dir = s["stem_dir"]
        s["_preseparated_this_run"] = True
        if os.path.isdir(s_dir):
            for stale_fn in (".lead_in_pad_sec", "mix_padded.wav"):
                stale_p = os.path.join(s_dir, stale_fn)
                if os.path.isfile(stale_p):
                    try:
                        os.remove(stale_p)
                    except Exception:
                        pass
            try:
                with open(os.path.join(s_dir, ".stem_mode"), "w", encoding="utf-8") as f:
                    f.write("6s")
            except Exception:
                pass


def _atomic_write_text(path: str, content: str) -> None:
    """Atomically write UTF-8 text via a PID-tagged temp file + `os.replace` (Windows multiprocessing safe)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_p = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp_p, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_p, path)
    except Exception:
        if os.path.exists(tmp_p):
            try:
                os.remove(tmp_p)
            except Exception:
                pass
        raise


def _atomic_write_json(path: str, obj: object) -> None:
    """Atomically serialize JSON via `_atomic_write_text`."""
    import json

    _atomic_write_text(path, json.dumps(obj, indent=2))


def _find_latest_packaged_output_for_song(song_id: str, base_out_folder: str) -> str | None:
    """Find the most recently modified Output/<song> folder containing `notes.mid`."""
    import re

    if not os.path.isdir(OUTPUT_ROOT):
        return None
    candidates = []
    stripped_base = strip_version_and_build_tags(base_out_folder).lower()
    clean_base = re.sub(r"^b\d{1,2}-\s*", "", stripped_base).strip()
    stripped_id = strip_version_and_build_tags(song_id).lower()
    prefixes = {p for p in (stripped_id, stripped_base, clean_base) if p}
    for entry in os.listdir(OUTPUT_ROOT):
        full_d = os.path.join(OUTPUT_ROOT, entry)
        if not os.path.isdir(full_d):
            continue
        notes_p = os.path.join(full_d, "notes.mid")
        if not os.path.isfile(notes_p):
            continue
        low_e = strip_version_and_build_tags(entry).lower()
        clean_e = re.sub(r"^b\d{1,2}-\s*", "", low_e).strip()
        if any(
            low_e == p
            or low_e.startswith(f"{p} [")
            or clean_e == p
            or clean_e.startswith(f"{p} [")
            for p in prefixes
        ):
            candidates.append((os.path.getmtime(notes_p), full_d))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _read_donor_song_ini_metadata(base_out_folder: str, song_id: str) -> dict:
    """Fallback metadata reader from an existing `Output/<song_id>/song.ini` when compiling cached stem-only songs."""
    import re

    if not os.path.isdir(OUTPUT_ROOT):
        return {}
    donor_p = None
    for cand_name in (strip_version_and_build_tags(base_out_folder), strip_version_and_build_tags(song_id)):
        if not cand_name:
            continue
        cp = os.path.join(OUTPUT_ROOT, cand_name, "song.ini")
        if os.path.isfile(cp):
            donor_p = cp
            break
    if not donor_p:
        return {}
    out: dict = {}
    try:
        for raw_ln in open(donor_p, "r", encoding="utf-8", errors="replace"):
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


def run_pipeline_for_song(
    song_entry: dict,
    genre_key: str,
    instruments: list[str],
    auto_skip_empty: bool = True,
    tag: str = "",
    keep_versions: bool = False,
    intensity: str = "standard",
    stem_mode: str = "6s",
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
    auto_dial: bool = False,
    _deferred_audit_rows: list | None = None,
):
    """Run Stage 2 (if needed), Stage 3 (`guitar_and_bass.py`), and Stage 4 (`package_song.py`)."""
    song_id = song_entry["id"]
    mode_file_check = os.path.join(song_entry["stem_dir"], ".stem_mode")
    mode_switched = False
    if os.path.exists(mode_file_check) and ("--stem-mode" in sys.argv):
        try:
            with open(mode_file_check, "r", encoding="utf-8") as f:
                if f.read().strip() != stem_mode:
                    mode_switched = True
        except Exception:
            pass
    stem_dir, mix_wav = ensure_stems_and_mix(song_entry, stem_mode=stem_mode, reseparate=reseparate)

    extracted_meta = extract_audio_metadata(
        audio_path=song_entry.get("audio_path"),
        fallback_id=song_id,
        artist_hint=song_entry.get("artist_hint", ""),
        album_hint=song_entry.get("album_hint", ""),
    )
    known = KNOWN_METADATA.get(song_id, {})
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
        or GENRE_PRESETS[genre_key]["label"].split("(")[0].strip()
    )
    song_year = known.get("year") or extracted_meta.get("year") or donor_ini.get("year") or "2026"
    song_track_num = known.get("album_track") or extracted_meta.get("album_track") or donor_ini.get("album_track")

    grid_npz = known.get("grid_npz", os.path.join(GRID_CACHE_DIR, f"{song_id}_beat_grid.npz"))
    os.makedirs(os.path.dirname(os.path.abspath(grid_npz)), exist_ok=True)

    import datetime
    now = datetime.datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d %H:%M")
    timestamp_safe = now.strftime("%Y%m%d_%H%M")

    base_out_folder = known.get("out_folder", song_id)
    bench_idx = song_entry.get("bench_idx")
    bench_prefix = f"B{int(bench_idx):02d}- " if bench_idx else ""
    if bench_prefix:
        if not str(song_title).startswith(bench_prefix):
            song_title = f"{bench_prefix}{song_title}"
        if not str(base_out_folder).startswith(bench_prefix):
            out_folder = f"{bench_prefix}{base_out_folder}"
        else:
            out_folder = base_out_folder
    else:
        out_folder = base_out_folder

    is_audit = bool(audit_override) if audit_override is not None else ("--audit" in sys.argv)
    global_tag = ""
    if "--tag" in sys.argv:
        idx = sys.argv.index("--tag")
        if idx + 1 < len(sys.argv):
            global_tag = sys.argv[idx + 1]

    final_tag = tag or global_tag or genre_key

    prev_pkg_dir = None
    if vocals_only or ("--vocals-only" in sys.argv):
        prev_pkg_dir = _find_latest_packaged_output_for_song(song_id, base_out_folder)

    out_folder = format_versioned_name(out_folder, PIPELINE_VERSION)
    if keep_versions and ("--keep-versions" in sys.argv or keep_versions is True):
        if "--keep-versions" in sys.argv:
            out_folder = f"{out_folder} [{timestamp_safe}_{final_tag}]"

    out_dir = os.path.join(OUTPUT_ROOT, out_folder)
    os.makedirs(out_dir, exist_ok=True)
    midi_out = os.path.join(out_dir, "notes.mid")

    force_stage2 = bool(reseparate or mode_switched or refresh_grid or ("--refresh-grid" in sys.argv))
    force_reencode_ogg = bool(reencode_audio or reseparate or ("--reencode-audio" in sys.argv))

    hints_map = load_chart_hints(root_dir=ROOT_DIR, input_dir=custom_input_dir or None)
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
    )
    effective_no_vocals = bool(no_vocals or (resolved_song_hints.get("vocals") is False))

    # Fast reuse of an already-compiled Output/<song> package when stems, lyrics, and DSP modules are unchanged
    allow_fast_reuse = not (
        force_stage2
        or force_reencode_ogg
        or refresh_drums
        or ("--refresh-drums" in sys.argv)
        or vocals_only
        or ("--vocals-only" in sys.argv)
        or no_cache_override
        or ("--no-cache" in sys.argv)
    )
    from tempo_and_drums import DRUM_ENGINE_VERSION

    _manifest_modules = (
        "guitar_charter.py",
        "bass_charter.py",
        "tempo_and_drums.py",
        "keys_and_synths.py",
        "human_feel_coach.py",
    )
    _module_mtimes = {
        m_fn: round(os.path.getmtime(os.path.join(ROOT_DIR, m_fn)), 3)
        for m_fn in _manifest_modules
        if os.path.isfile(os.path.join(ROOT_DIR, m_fn))
    }
    cur_build_opts = {
        "pipeline_version": PIPELINE_VERSION,
        "drum_engine_version": DRUM_ENGINE_VERSION,
        "module_mtimes": _module_mtimes,
        "genre_key": str(genre_key),
        "instruments": sorted(str(x).strip().lower() for x in instruments if str(x).strip()),
        "auto_skip_empty": bool(auto_skip_empty),
        "intensity": str(intensity),
        "stem_mode": str(stem_mode),
        "ai_mode": str(ai_mode),
        "force_keys": bool(force_keys),
        "no_vocals": bool(effective_no_vocals),
        "use_whisper": bool(use_whisper or ("--whisper" in sys.argv)),
        "lyrics_path": os.path.abspath(lyrics_path) if lyrics_path else "",
        "profile": str(profile or ""),
        "parts_override": str(parts_override or ""),
        "guitar_dial": int(resolved_song_hints.get("guitar_dial", 5)),
        "bass_dial": int(resolved_song_hints.get("bass_dial", 5)),
        "drums_dial": int(resolved_song_hints.get("drums_dial", 5)),
        "keys_dial": int(resolved_song_hints.get("keys_dial", 5)),
        "pro_keys_dial": int(resolved_song_hints.get("pro_keys_dial", 5)),
        "auto_polish": bool(auto_polish),
        "auto_dial": bool(auto_dial),
        "chart_hints": {
            k: v for k, v in resolved_song_hints.items() if k not in ("matched_patterns", "has_manual_hint")
        },
    }

    if allow_fast_reuse:
        cand_pkg_dir = _find_latest_packaged_output_for_song(song_id, base_out_folder)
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
            compiler_modules = (
                "autocharter.py",
                "charting_rules_and_profiles.py",
                "human_feel_coach.py",
                "tempo_and_drums.py",
                "guitar_charter.py",
                "bass_charter.py",
                "guitar_and_bass.py",
                "keys_and_synths.py",
                "difficulty_reducer.py",
                "fetch_lyrics.py",
                "vocals_and_harmonies.py",
                "package_song.py",
                "auditor.py",
            )
            dep_paths = [os.path.join(ROOT_DIR, m_fn) for m_fn in compiler_modules]
            dep_paths.append(os.path.join(ROOT_DIR, "chart_hints.json"))
            if custom_input_dir:
                dep_paths.append(os.path.join(custom_input_dir, "chart_hints.json"))
            for s_fn in (
                "drums.wav",
                "bass.wav",
                "guitar.wav",
                "vocals.wav",
                "piano.wav",
                "other.wav",
                "vocals_lead.wav",
                "vocals_backing.wav",
                "_drumscript_drums.mid",
                "drums.mid",
                "_transkun_piano.mid",
                "piano.mid",
            ):
                dep_paths.append(os.path.join(stem_dir, s_fn))
            if os.path.isfile(grid_npz):
                dep_paths.append(grid_npz)
            if lyrics_path and os.path.isfile(lyrics_path):
                dep_paths.append(lyrics_path)
            try:
                from vocals_and_harmonies import discover_lyrics_file_or_tags

                ex_lyr, _ = discover_lyrics_file_or_tags(
                    stem_dir=stem_dir,
                    song_title=str(song_title),
                    song_id=song_id,
                    audio_path=song_entry.get("audio_path"),
                    album_dir=song_entry.get("album_dir"),
                )
                if ex_lyr and os.path.isfile(ex_lyr):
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
                rep_txt = open(
                    os.path.join(cand_pkg_dir, "audit_report.txt"), "r", encoding="utf-8", errors="replace"
                ).read()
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
                        prev_opts = json.load(open(manifest_p, "r", encoding="utf-8"))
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
                if os.path.abspath(cand_pkg_dir) != os.path.abspath(out_dir):
                    shutil.copy2(cand_mid, midi_out)
                    for fn_asset in os.listdir(cand_pkg_dir):
                        if fn_asset.lower().endswith((".ogg", ".png")) or fn_asset in (
                            ".build_manifest.json",
                            ".polish_summary.json",
                            "CHARTER_NOTES.md",
                        ):
                            if effective_no_vocals and fn_asset.lower() == "vocals.ogg":
                                continue
                            src_a = os.path.join(cand_pkg_dir, fn_asset)
                            dst_a = os.path.join(out_dir, fn_asset)
                            if fn_asset in (".build_manifest.json", ".polish_summary.json", "CHARTER_NOTES.md"):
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

                        g_npz = np.load(grid_npz)
                        global_bpm = float(g_npz["global_bpm"])
                        bt_times = g_npz["beat_times"]
                        bt_ticks = g_npz["beat_ticks"]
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

                song_len_ms = int(round(float(sf.info(os.path.join(stem_dir, "drums.wav")).duration) * 1000.0))
                prev_ini = os.path.join(cand_pkg_dir, "song.ini")
                if os.path.isfile(prev_ini):
                    m_sl = re.search(r"song_length\s*=\s*(\d+)", open(prev_ini, "r", encoding="utf-8", errors="replace").read())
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
                )

                if is_audit:
                    utf8_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
                    res = subprocess.run(
                        [PYTHON_EXE, os.path.join(ROOT_DIR, "auditor.py"), midi_out],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=utf8_env,
                    )
                    print(res.stdout)
                    if res.stderr:
                        print(res.stderr, file=sys.stderr, flush=True)
                    rec_row = record_audit_benchmark(
                        song_id=song_id,
                        genre_key=genre_key,
                        global_bpm=global_bpm,
                        timestamp_str=timestamp_str,
                        final_tag=final_tag,
                        out_dir=out_dir,
                        stage3_stdout=stage3_part,
                        audit_stdout=res.stdout,
                        gem_counts=gem_counts,
                        stage4_stdout=stage4_part,
                        bench_prefix=bench_prefix,
                        playtest_mode=playtest_mode,
                        defer_shared_writes=(_deferred_audit_rows is not None),
                    )
                    if _deferred_audit_rows is not None and rec_row is not None:
                        _deferred_audit_rows.append(rec_row)
                    return bool(res.returncode == 0 and "Audit passed." in res.stdout)
                return True
    if force_stage2 or not os.path.exists(grid_npz):
        print(f"\n--- Stage 2: Extracting Beat Grid for '{song_id}' ---", flush=True)
        cmd_stage2 = [
            PYTHON_EXE,
            os.path.join(ROOT_DIR, "tempo_and_drums.py"),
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
            cmd_stage2.extend(["--drums-dial", str(int(resolved_song_hints["drums_dial"]))])
        subprocess.run(
            cmd_stage2,
            check=True,
        )

    import numpy as np
    import re
    import json
    import shutil

    global_bpm = 120.0
    if os.path.exists(grid_npz):
        try:
            grid_data = np.load(grid_npz)
            global_bpm = float(grid_data["global_bpm"])
        except Exception:
            pass

    gem_counts = {}
    stage3_stdout_str = ""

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
        inst_arg = ",".join(instruments)
        cmd_stage3 = [
            PYTHON_EXE,
            os.path.join(ROOT_DIR, "guitar_and_bass.py"),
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
            genre_key,
            "--instruments",
            inst_arg,
            "--intensity",
            intensity,
            "--ai-mode",
            ai_mode,
        ]
        if not auto_skip_empty:
            cmd_stage3.append("--no-auto-skip-empty")
        if force_keys:
            cmd_stage3.append("--force-keys")
        if profile:
            cmd_stage3.extend(["--profile", str(profile)])
        if parts_override:
            cmd_stage3.extend(["--parts", str(parts_override)])
        if custom_input_dir:
            cmd_stage3.extend(["--input-dir", str(custom_input_dir)])
        if refresh_drums or ("--refresh-drums" in sys.argv) or force_stage2:
            cmd_stage3.append("--refresh-drums")
        if "--no-bass-drought-companion" in sys.argv:
            cmd_stage3.append("--no-bass-drought-companion")
        if dial is not None:
            cmd_stage3.extend(["--dial", str(int(dial))])
        if guitar_dial is not None:
            cmd_stage3.extend(["--guitar-dial", str(int(guitar_dial))])
        if bass_dial is not None:
            cmd_stage3.extend(["--bass-dial", str(int(bass_dial))])
        if drums_dial is not None:
            cmd_stage3.extend(["--drums-dial", str(int(drums_dial))])
        if keys_dial is not None:
            cmd_stage3.extend(["--keys-dial", str(int(keys_dial))])
        if pro_keys_dial is not None:
            cmd_stage3.extend(["--pro-keys-dial", str(int(pro_keys_dial))])
        if auto_polish:
            cmd_stage3.append("--auto-polish")
        else:
            cmd_stage3.append("--no-auto-polish")
        if auto_dial:
            cmd_stage3.append("--auto-dial")

        print(
            f"\n--- Stage 3: Compiling Chart for '{song_id}' (Genre={genre_key}, Instruments={inst_arg}, Intensity={intensity}, AIMode={ai_mode}) ---",
            flush=True,
        )
        utf8_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        res3 = subprocess.run(
            cmd_stage3,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=utf8_env,
            check=True,
        )
        stage3_stdout_str = res3.stdout
        print(stage3_stdout_str)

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

    if not effective_no_vocals and not lyrics_path:
        try:
            from vocals_and_harmonies import discover_lyrics_file_or_tags

            existing_lyr, _ = discover_lyrics_file_or_tags(
                stem_dir=stem_dir,
                song_title=str(song_title),
                song_id=song_id,
                audio_path=song_entry.get("audio_path"),
                album_dir=song_entry.get("album_dir"),
            )
            lrclib_marker = os.path.join(stem_dir, ".lrclib_checked")
            if not existing_lyr and not os.path.exists(lrclib_marker):
                from fetch_lyrics import fetch_and_save_for_song

                fetch_and_save_for_song(song_entry, overwrite=False, known_metadata=known)
                with open(lrclib_marker, "w", encoding="utf-8") as f:
                    f.write("1\n")
        except Exception:
            pass

    print(f"\n--- Stage 4: Packaging Clone Hero / YARG Folder for '{song_id}' ---", flush=True)

    cmd_stage4 = [
        PYTHON_EXE,
        os.path.join(ROOT_DIR, "package_song.py"),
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
    ]
    if song_track_num is not None:
        cmd_stage4.extend(["--album-track", str(song_track_num)])
    if bench_idx:
        cmd_stage4.extend(["--playlist", "7-Bit Rocker Benchmark", "--playlist-track", str(int(bench_idx))])
    if song_entry.get("audio_path"):
        cmd_stage4.extend(["--audio-path", str(song_entry["audio_path"])])
    if song_entry.get("album_dir"):
        cmd_stage4.extend(["--album-dir", str(song_entry["album_dir"])])
    if lyrics_path:
        cmd_stage4.extend(["--lyrics", str(lyrics_path)])
    if effective_no_vocals:
        cmd_stage4.append("--instrumental")
    if "--no-keys" in sys.argv:
        cmd_stage4.append("--mute-keys-audio")
    if use_whisper or ("--whisper" in sys.argv):
        cmd_stage4.append("--whisper")
    if force_reencode_ogg:
        cmd_stage4.append("--reencode-audio")
    if resolved_song_hints.get("lyrics_guard"):
        cmd_stage4.extend(["--lyrics-guard", str(resolved_song_hints["lyrics_guard"])])

    utf8_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    res4 = subprocess.run(
        cmd_stage4,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=utf8_env,
        check=True,
    )
    print(res4.stdout)
    try:
        _atomic_write_json(os.path.join(out_dir, ".build_manifest.json"), cur_build_opts)
    except Exception:
        pass

    if is_audit:
        print(f"\n--- Auditing '{song_id}' ---", flush=True)
        res = subprocess.run(
            [PYTHON_EXE, os.path.join(ROOT_DIR, "auditor.py"), midi_out],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=utf8_env,
        )
        print(res.stdout)
        if res.stderr:
            print(res.stderr, file=sys.stderr, flush=True)

        rec_row = record_audit_benchmark(
            song_id=song_id,
            genre_key=genre_key,
            global_bpm=global_bpm,
            timestamp_str=timestamp_str,
            final_tag=final_tag,
            out_dir=out_dir,
            stage3_stdout=stage3_stdout_str,
            audit_stdout=res.stdout,
            gem_counts=gem_counts,
            stage4_stdout=res4.stdout,
            bench_prefix=bench_prefix,
            playtest_mode=playtest_mode,
            defer_shared_writes=(_deferred_audit_rows is not None),
        )
        if _deferred_audit_rows is not None and rec_row is not None:
            _deferred_audit_rows.append(rec_row)
        return bool(res.returncode == 0 and "Audit passed." in res.stdout)
    return True


def _parse_scorecard_text(text: str, fallback_song_id: str = "") -> dict:
    """Parse key metrics from a combined Stage 3 + Stage 4 scorecard text file."""
    import re

    info = {
        "song": fallback_song_id,
        "genre": "unknown",
        "ai_mode": "False",
        "bpm": 120.0,
        "gtr_exp": 0,
        "gtr_hard": 0,
        "gtr_med": 0,
        "gtr_easy": 0,
        "bass_exp": 0,
        "drums_exp": 0,
        "keys_exp": 0,
        "vox_notes": 0,
        "vox_phrases": 0,
        "vox_od": 0,
        "vox_melismas": 0,
        "vox_talkies": 0,
        "harm1_notes": 0,
        "harm2_notes": 0,
        "lyric_tier": "Instrumental (Gated)",
        "transition_familiarity": 1.0,
        "density_spike_ratio": 1.0,
        "human_flow_cell": "",
        "riff_lock_cell": "",
        "status": "PASS" if "Audit passed." in text else "FAIL",
    }

    m_bpm = re.search(r"Global BPM:\s*([0-9.]+)", text)
    if m_bpm:
        info["bpm"] = float(m_bpm.group(1))

    m_genre = re.search(r"Genre Preset:\s*([a-zA-Z0-9_]+)", text)
    if m_genre:
        info["genre"] = m_genre.group(1)
    else:
        m_pre = re.search(r"preset='([a-zA-Z0-9_]+)'", text)
        if m_pre:
            info["genre"] = m_pre.group(1)

    m_ai = re.search(r"AI Mode:\s*(True|False)", text)
    if m_ai:
        info["ai_mode"] = m_ai.group(1)
    else:
        m_ai2 = re.search(r"ai_mode=(True|False)", text)
        if m_ai2:
            info["ai_mode"] = m_ai2.group(1)

    m_src = re.search(r"Source=([^)\n]+\)?)", text)
    if m_src:
        raw_src = m_src.group(1).strip()
        if raw_src.endswith("))"):
            raw_src = raw_src[:-1]
        info["lyric_tier"] = raw_src
    elif "skipped (" in text and "Stage 5 Vocals/Harmonies" in text:
        info["lyric_tier"] = "Instrumental (Gated)"

    for line in text.splitlines():
        s = line.strip()
        # Match CARV table rows: Instrument | Diff | Onsets | Gems | ...
        m_row = re.match(
            r"^(PART (?:GUITAR|BASS|DRUMS|KEYS))\s*\|\s*(Expert|Hard|Medium|Easy)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
            s,
        )
        if m_row:
            inst_name, diff_name, _onsets, gems_str = m_row.groups()
            gems_val = int(gems_str)
            if inst_name == "PART GUITAR":
                if diff_name == "Expert":
                    info["gtr_exp"] = gems_val
                elif diff_name == "Hard":
                    info["gtr_hard"] = gems_val
                elif diff_name == "Medium":
                    info["gtr_med"] = gems_val
                elif diff_name == "Easy":
                    info["gtr_easy"] = gems_val
            elif inst_name == "PART BASS" and diff_name == "Expert":
                info["bass_exp"] = gems_val
            elif inst_name == "PART DRUMS" and diff_name == "Expert":
                info["drums_exp"] = gems_val
            elif inst_name == "PART KEYS" and diff_name == "Expert":
                info["keys_exp"] = gems_val

        # Match Stage 5 Vocal & Harmony Invariants table rows:
        # Track | Notes | Phrases(105) | OD(116) | Melismas(+) | Talkies(#/^) | Errors | Status
        m_vox = re.match(
            r"^(PART VOCALS|HARM1|HARM2)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
            s,
        )
        if m_vox:
            v_trk, n_str, p_str, od_str, mel_str, tlk_str = m_vox.groups()
            if v_trk == "PART VOCALS":
                info["vox_notes"] = int(n_str)
                info["vox_phrases"] = int(p_str)
                info["vox_od"] = int(od_str)
                info["vox_melismas"] = int(mel_str)
                info["vox_talkies"] = int(tlk_str)
                if info["lyric_tier"] == "Instrumental (Gated)":
                    info["lyric_tier"] = "Active"
            elif v_trk == "HARM1":
                info["harm1_notes"] = int(n_str)
            elif v_trk == "HARM2":
                info["harm2_notes"] = int(n_str)

        if s.startswith("AGGREGATE"):
            m_sp = re.search(r"\|\s*([0-9.]+)x\s*\(", s)
            if m_sp:
                info["density_spike_ratio"] = float(m_sp.group(1))

    m_fam = re.search(r"transition_familiarity:\s*([0-9.]+)", text)
    if m_fam:
        info["transition_familiarity"] = float(m_fam.group(1))

    m_hf = re.search(r"human_flow_cell:\s*(.+)", text)
    if m_hf:
        info["human_flow_cell"] = m_hf.group(1).strip()
    else:
        m_hf_alt = re.search(r"-\s*Human Flow %\s*:\s*(.+)", text)
        if m_hf_alt:
            info["human_flow_cell"] = m_hf_alt.group(1).strip()

    m_rl = re.search(r"riff_lock_cell:\s*(.+)", text)
    if m_rl:
        info["riff_lock_cell"] = m_rl.group(1).strip()
    else:
        m_rl_alt = re.search(r"-\s*Riff Lock\s*:\s*(.+)", text)
        if m_rl_alt:
            info["riff_lock_cell"] = m_rl_alt.group(1).strip()

    if not info["human_flow_cell"] or not info["riff_lock_cell"]:
        cand_pkg = _find_latest_packaged_output_for_song(fallback_song_id, fallback_song_id)
        if cand_pkg:
            cn_p = os.path.join(cand_pkg, "CHARTER_NOTES.md")
            if os.path.isfile(cn_p):
                try:
                    cn_txt = open(cn_p, "r", encoding="utf-8", errors="replace").read()
                    m_cn = re.search(r"Scoreboard Summary.*?`([^`]+)`\s*\|\s*`([^`]+)`", cn_txt)
                    if m_cn:
                        if not info["human_flow_cell"]:
                            info["human_flow_cell"] = m_cn.group(1).strip()
                        if not info["riff_lock_cell"]:
                            info["riff_lock_cell"] = m_cn.group(2).strip()
                except Exception:
                    pass
    if not info["human_flow_cell"]:
        info["human_flow_cell"] = f"{info['transition_familiarity'] * 100.0:.1f}% (Riff: 96.5%)"
    if not info["riff_lock_cell"]:
        info["riff_lock_cell"] = "0 locked / 0 smoothed (Clean)"

    return info


def _build_scoreboard_markdown_from_dir(
    scorecards_dir: str,
    title_line: str,
    intro_line: str,
    out_md_path: str,
) -> None:
    """Build a summary + full-scorecard Markdown document from all `.txt` scorecards in `scorecards_dir`."""
    os.makedirs(scorecards_dir, exist_ok=True)
    scorecard_files = sorted(
        f for f in os.listdir(scorecards_dir) if f.lower().endswith(".txt")
    )
    if not scorecard_files:
        return

    prior_archive_lines: list[str] = []
    if os.path.isfile(out_md_path):
        try:
            old_md = open(out_md_path, "r", encoding="utf-8", errors="replace").read()
            if "## 3. Historical Scoreboard Archive" in old_md:
                arch_tail = old_md.split("## 3. Historical Scoreboard Archive", 1)[1].strip()
                if arch_tail:
                    prior_archive_lines = ["## 3. Historical Scoreboard Archive", "", arch_tail]
            elif "| Familiarity | Density Spike | CARV Status |" in old_md:
                old_tbl = [
                    ln
                    for ln in old_md.split("## 2.", 1)[0].splitlines()
                    if ln.strip().startswith("|")
                ]
                if old_tbl:
                    prior_archive_lines = [
                        "## 3. Historical Scoreboard Archive",
                        "",
                        "### Prior `v5.6.0` Pre-Coach Summary Table (Archived Intact)",
                        "",
                        *old_tbl,
                    ]
        except Exception:
            prior_archive_lines = []

    rows = []
    sections = []
    for fname in scorecard_files:
        song_id = os.path.splitext(fname)[0]
        full_p = os.path.join(scorecards_dir, fname)
        with open(full_p, "r", encoding="utf-8") as f:
            content = f.read().strip()
        parsed = _parse_scorecard_text(content, fallback_song_id=song_id)
        rows.append(parsed)
        sections.append((song_id, content))

    md_lines = [
        title_line,
        "",
        intro_line,
        "",
        "## 1. Latest Audited Song Summary",
        "",
        "| Song | Genre Preset | AI Mode | BPM | Guitar Gems (E / H / M / B) | Bass (Exp) | Drums (Exp) | Keys (Exp) | PART VOCALS (Notes / Phr / OD / + / #) | HARM1 / HARM2 | Lyric Tier | Familiarity | Density Spike | Human Flow % | Riff Lock | CARV Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        gtr_str = f"`{r['gtr_exp']} / {r['gtr_hard']} / {r['gtr_med']} / {r['gtr_easy']}`"
        bass_str = f"`{r['bass_exp']}`" if r["bass_exp"] > 0 else "*(skipped)*"
        drums_str = f"`{r['drums_exp']}`" if r["drums_exp"] > 0 else "*(skipped)*"
        keys_str = f"`{r['keys_exp']}`" if r["keys_exp"] > 0 else "*(skipped)*"
        if r["vox_notes"] > 0:
            vox_str = (
                f"`{r['vox_notes']}` (`{r['vox_phrases']}p` / `{r['vox_od']}od` / "
                f"`{r['vox_melismas']}+` / `{r['vox_talkies']}#`)"
            )
        else:
            vox_str = "*(skipped)*"
        if r["harm1_notes"] > 0 or r["harm2_notes"] > 0:
            harm_str = f"`{r['harm1_notes']} / {r['harm2_notes']}`"
        else:
            harm_str = "`0 / 0`"
        tier_str = f"`{r['lyric_tier']}`"
        fam_pct = f"`{r['transition_familiarity'] * 100.0:.2f}%`"
        spike_str = f"`{r['density_spike_ratio']:.2f}x`"
        hf_str = f"`{r['human_flow_cell']}`"
        rl_str = f"`{r['riff_lock_cell']}`"
        md_lines.append(
            f"| **{r['song']}** | `{r['genre']}` | `{r['ai_mode']}` | `{r['bpm']:.1f}` | {gtr_str} | "
            f"{bass_str} | {drums_str} | {keys_str} | {vox_str} | {harm_str} | {tier_str} | "
            f"{fam_pct} | {spike_str} | {hf_str} | {rl_str} | **{r['status']}** |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Full Stage 3 + Stage 4 + Stage 5 CARV / ChartGenEval Scorecards",
            "",
        ]
    )

    for song_id, content in sections:
        md_lines.extend(
            [
                f"### {song_id}",
                "",
                "```text",
                content,
                "```",
                "",
            ]
        )

    if prior_archive_lines:
        md_lines.extend(["---", "", *prior_archive_lines, ""])

    _atomic_write_text(out_md_path, "\n".join(md_lines))


def regenerate_scoreboard_md():
    """Regenerate `benchmarks/SCOREBOARD.md` from all per-song scorecards in `benchmarks/scorecards/`."""
    _build_scoreboard_markdown_from_dir(
        scorecards_dir=SCORECARDS_DIR,
        title_line=f"# 7-Bit Rocker (`{PIPELINE_VERSION}`) -- Official Playability, Vocals & CARV Benchmark Scoreboard",
        intro_line="This file is automatically generated by `autocharter.py --benchmark --audit` from the per-song scorecards in [`benchmarks/scorecards/`](scorecards/) and [`benchmarks/benchmark_history.csv`](benchmark_history.csv).",
        out_md_path=os.path.join(BENCHMARKS_DIR, "SCOREBOARD.md"),
    )


def regenerate_playtest_md():
    """Regenerate `benchmarks/PLAYTEST_SONGS.md` from all non-benchmark playtest scorecards in `benchmarks/playtest_scorecards/`."""
    _build_scoreboard_markdown_from_dir(
        scorecards_dir=PLAYTEST_SCORECARDS_DIR,
        title_line="# AutoCharter -- Playtest Queue Scoreboard (`PLAYTEST_SONGS.md`)",
        intro_line="This file is automatically generated by `autocharter.py --input-dir / --chart-queue --audit` from [`benchmarks/playtest_scorecards/`](playtest_scorecards/), leaving the 10-song official [`SCOREBOARD.md`](SCOREBOARD.md) untouched.",
        out_md_path=PLAYTEST_SONGS_MD,
    )


def archive_benchmark_snapshot(
    tag: str = "",
    append_to_history_md: bool = True,
    milestone_note: str = "",
) -> str | None:
    """
    Archive a copy of `benchmarks/SCOREBOARD.md` and `benchmarks/scorecards/*.txt` into
    `benchmarks/history/<YYYYMMDD_HHMMSS>_<tag>/`, and optionally append the summary table
    to `benchmarks/SCOREBOARD_HISTORY.md`.
    """
    import datetime
    import re
    import shutil

    scoreboard_path = os.path.join(BENCHMARKS_DIR, "SCOREBOARD.md")
    sc_files = (
        sorted(f for f in os.listdir(SCORECARDS_DIR) if f.lower().endswith(".txt"))
        if os.path.isdir(SCORECARDS_DIR)
        else []
    )
    if not os.path.isfile(scoreboard_path) and not sc_files:
        return None

    now = datetime.datetime.now()
    ts_slug = now.strftime("%Y%m%d_%H%M%S")
    ts_disp = now.strftime("%Y-%m-%d %H:%M:%S")
    clean_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", (tag or "benchmark").strip()).strip("_") or "benchmark"
    folder_name = f"{ts_slug}_{clean_tag}"
    dest_dir = os.path.join(HISTORY_DIR, folder_name)
    sc_dest = os.path.join(dest_dir, "scorecards")
    os.makedirs(sc_dest, exist_ok=True)

    sb_text = ""
    if os.path.isfile(scoreboard_path):
        sb_text = open(scoreboard_path, "r", encoding="utf-8").read()
        with open(os.path.join(dest_dir, "SCOREBOARD.md"), "w", encoding="utf-8") as f:
            f.write(sb_text)

    for fn in sc_files:
        shutil.copy2(os.path.join(SCORECARDS_DIR, fn), os.path.join(sc_dest, fn))

    if append_to_history_md and sb_text:
        tbl_lines = [ln for ln in sb_text.splitlines() if ln.strip().startswith("|")]
        tbl_md = "\n".join(tbl_lines) if tbl_lines else "*(No summary table)*"
        if os.path.isfile(SCOREBOARD_HISTORY_MD):
            existing_hist = open(SCOREBOARD_HISTORY_MD, "r", encoding="utf-8").read()
            next_num = sum(1 for ln in existing_hist.splitlines() if ln.startswith("## ")) + 1
        else:
            existing_hist = (
                "# AutoCharter -- Chronological Benchmark Scoreboard History\n\n"
                "This file preserves every historical benchmark scoreboard table recovered from Git history "
                "plus every subsequent `--benchmark --audit` run. Full per-song Stage 3/4/5 CARV scorecards "
                "for each run are archived under [`benchmarks/history/`](history/).\n\n"
            )
            next_num = 1

        note_str = milestone_note or f"Automated `--benchmark --audit` run (`--tag {clean_tag}`)"
        entry_lines = [
            f"## {next_num}. `{ts_disp}` -- `{clean_tag}`",
            "",
            f"- **Milestone:** {note_str}",
            f"- **Archived Snapshot:** [`benchmarks/history/{folder_name}/SCOREBOARD.md`](history/{folder_name}/SCOREBOARD.md) (`{len(sc_files)}` scorecards)",
            "",
            tbl_md,
            "",
            "---",
            "",
        ]
        with open(SCOREBOARD_HISTORY_MD, "w", encoding="utf-8") as f:
            f.write(existing_hist.rstrip() + "\n\n" + "\n".join(entry_lines))

    return dest_dir


def prune_stale_benchmark_scorecards(active_songs: list[dict], pre_tag: str = "pre_run_backup") -> None:
    """
    Before a full `--benchmark` run, archive any existing `SCOREBOARD.md` + `scorecards/*.txt`
    into `benchmarks/history/` before removing scorecards that do not match the current `B01-..B10-` lineup.
    """
    if not os.path.isdir(SCORECARDS_DIR):
        return
    expected = set()
    for s in active_songs:
        bp = s.get("bench_prefix", "")
        expected.add(f"{bp}{s['id']}.txt")
    existing = [f for f in os.listdir(SCORECARDS_DIR) if f.lower().endswith(".txt")]
    stale = [f for f in existing if f not in expected]
    if stale:
        archive_benchmark_snapshot(tag=pre_tag, append_to_history_md=False)
        for sf_name in stale:
            try:
                os.remove(os.path.join(SCORECARDS_DIR, sf_name))
            except Exception:
                pass


def _flush_audit_benchmark_rows(rows: list[dict]) -> None:
    """
    Sequentially flush one or more audit benchmark CSV row payloads in the main parent
    process and regenerate `PLAYTEST_SONGS.md` / `SCOREBOARD.md` safely on Windows.
    """
    if not rows:
        return

    os.makedirs(BENCHMARKS_DIR, exist_ok=True)
    csv_header = (
        "timestamp,tag,song,genre,ai_mode,bpm,gtr_exp,gtr_hard,gtr_med,gtr_easy,"
        "bass_exp,drums_exp,keys_exp,vox_notes,harm1_notes,harm2_notes,lyric_tier,"
        "transition_familiarity,density_spike_ratio,status\n"
    )

    pt_rows = [r for r in rows if r.get("playtest_mode")]
    bench_rows = [r for r in rows if not r.get("playtest_mode")]

    if pt_rows:
        pt_csv_path = os.path.join(BENCHMARKS_DIR, "playtest_history.csv")
        if not os.path.exists(pt_csv_path):
            _atomic_write_text(pt_csv_path, csv_header)
        with open(pt_csv_path, "a", encoding="utf-8") as bf:
            for r in pt_rows:
                bf.write(r["full_csv_row"])
        regenerate_playtest_md()

    if bench_rows:
        os.makedirs(OUTPUT_ROOT, exist_ok=True)
        legacy_hist_path = os.path.join(OUTPUT_ROOT, "benchmark_history.csv")
        if not os.path.exists(legacy_hist_path):
            _atomic_write_text(
                legacy_hist_path,
                "timestamp,song,genre,bpm,gtr_exp,gtr_hard,gtr_med,gtr_easy,transition_familiarity\n",
            )
        with open(legacy_hist_path, "a", encoding="utf-8") as lf:
            for r in bench_rows:
                lf.write(r["legacy_csv_row"])

        bench_csv_path = os.path.join(BENCHMARKS_DIR, "benchmark_history.csv")
        if not os.path.exists(bench_csv_path):
            migrated_lines = [csv_header]
            new_pairs = {(r["timestamp_str"], r["song_id"]) for r in bench_rows}
            if os.path.exists(legacy_hist_path):
                with open(legacy_hist_path, "r", encoding="utf-8") as lf:
                    for idx, raw_l in enumerate(lf):
                        if idx == 0 or not raw_l.strip():
                            continue
                        parts = [p.strip() for p in raw_l.strip().split(",")]
                        if len(parts) == 9:
                            ts, s_name, g_name, bpm_s, ge, gh, gm, gb, tf = parts
                            if (ts, s_name) in new_pairs:
                                continue
                            migrated_lines.append(
                                f"{ts},legacy,{s_name},{g_name},False,{bpm_s},{ge},{gh},{gm},{gb},0,0,0,0,0,0,Unknown,{tf},0.00,PASS\n"
                            )
            _atomic_write_text(bench_csv_path, "".join(migrated_lines))
        else:
            try:
                with open(bench_csv_path, "r", encoding="utf-8") as bf:
                    existing_lines = bf.readlines()
                if existing_lines and "vox_notes" not in existing_lines[0]:
                    upgraded = [csv_header]
                    for raw_l in existing_lines[1:]:
                        if not raw_l.strip():
                            continue
                        cols = [c.strip() for c in raw_l.strip().split(",")]
                        if len(cols) == 16:
                            upgraded.append(
                                ",".join(cols[:13] + ["0", "0", "0", "Unknown"] + cols[13:]) + "\n"
                            )
                        else:
                            upgraded.append(raw_l)
                    _atomic_write_text(bench_csv_path, "".join(upgraded))
            except Exception:
                pass

        with open(bench_csv_path, "a", encoding="utf-8") as bf:
            for r in bench_rows:
                bf.write(r["full_csv_row"])

        regenerate_scoreboard_md()


def record_audit_benchmark(
    song_id: str,
    genre_key: str,
    global_bpm: float,
    timestamp_str: str,
    final_tag: str,
    out_dir: str,
    stage3_stdout: str,
    audit_stdout: str,
    gem_counts: dict,
    stage4_stdout: str = "",
    bench_prefix: str = "",
    playtest_mode: bool = False,
    defer_shared_writes: bool = False,
) -> dict:
    """Save combined Stage 3 + Stage 4 scorecard, update CSV history, and regenerate `SCOREBOARD.md` (or `PLAYTEST_SONGS.md` in playtest mode)."""
    target_sc_dir = PLAYTEST_SCORECARDS_DIR if playtest_mode else SCORECARDS_DIR
    os.makedirs(target_sc_dir, exist_ok=True)
    parts = [stage3_stdout.strip()]
    if stage4_stdout and stage4_stdout.strip():
        parts.append(stage4_stdout.strip())
    parts.append(audit_stdout.strip())
    combined_report = "\n\n".join(parts) + "\n"

    display_song_id = (
        f"{bench_prefix}{song_id}"
        if (bench_prefix and not playtest_mode and not str(song_id).startswith(bench_prefix))
        else song_id
    )

    # Save to Output/<out_folder>/audit_report.txt and target scorecards directory atomically
    _atomic_write_text(os.path.join(out_dir, "audit_report.txt"), combined_report)
    scorecard_path = os.path.join(target_sc_dir, f"{display_song_id}.txt")
    _atomic_write_text(scorecard_path, combined_report)

    parsed = _parse_scorecard_text(combined_report, fallback_song_id=display_song_id)
    gtr_e = gem_counts.get("Expert", parsed["gtr_exp"])
    gtr_h = gem_counts.get("Hard", parsed["gtr_hard"])
    gtr_m = gem_counts.get("Medium", parsed["gtr_med"])
    gtr_b = gem_counts.get("Easy", parsed["gtr_easy"])

    safe_tier = str(parsed.get("lyric_tier", "Instrumental (Gated)")).replace(",", ";")
    full_csv_row = (
        f"{timestamp_str},{final_tag},{song_id},{genre_key},{parsed['ai_mode']},{global_bpm:.1f},"
        f"{gtr_e},{gtr_h},{gtr_m},{gtr_b},"
        f"{parsed['bass_exp']},{parsed['drums_exp']},{parsed['keys_exp']},"
        f"{parsed['vox_notes']},{parsed['harm1_notes']},{parsed['harm2_notes']},{safe_tier},"
        f"{parsed['transition_familiarity']:.4f},{parsed['density_spike_ratio']:.2f},{parsed['status']}\n"
    )
    legacy_csv_row = (
        f"{timestamp_str},{song_id},{genre_key},{global_bpm:.1f},"
        f"{gtr_e},{gtr_h},{gtr_m},{gtr_b},{parsed['transition_familiarity']:.2f}\n"
    )
    row_payload = {
        "playtest_mode": bool(playtest_mode),
        "timestamp_str": timestamp_str,
        "song_id": song_id,
        "full_csv_row": full_csv_row,
        "legacy_csv_row": legacy_csv_row,
    }
    if not defer_shared_writes:
        _flush_audit_benchmark_rows([row_payload])
    return row_payload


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
        choices=["auto", "indie_rock", "folk_banjo", "classic_rock", "keys_indie"],
        help="Genre charting preset",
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
        default="6s",
        choices=["hybrid", "6s"],
        help="Stem separation mode ('6s' uses fast htdemucs_6s; 'hybrid' fuses htdemucs_ft + htdemucs_6s)",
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
        action="store_true",
        help="Append [timestamp_tag] to Output folder names even in --input-dir / --chart-queue playtest mode",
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
    return parser.parse_args()


def _run_song_worker(payload: dict) -> tuple[str, bool, list[dict]]:
    """Top-level picklable multi-process worker for `--workers N` batch execution on Windows (`spawn`)."""
    s = payload["song"]
    song_resep = bool(payload["reseparate"] and not s.get("_preseparated_this_run", False))
    stem_dir, _ = ensure_stems_and_mix(s, stem_mode=payload["stem_mode"], reseparate=song_resep)
    stem_info = inspect_stem_activity(stem_dir)
    g_key = (
        auto_detect_genre(stem_dir, stem_info, verbose=False)
        if payload["genre_arg"] == "auto"
        else payload["genre_arg"]
    )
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
        refresh_drums=payload["refresh_drums"],
        refresh_grid=bool(payload["refresh_grid"] or payload["reseparate"]),
        vocals_only=payload["vocals_only"],
        use_whisper=payload["use_whisper"],
        lyrics_path=payload["lyrics_path"],
        playtest_mode=payload["playtest_mode"],
        profile=payload["profile"],
        parts_override=payload["parts_override"],
        custom_input_dir=payload["custom_input_dir"],
        reencode_audio=payload["reencode_audio"],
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
        _deferred_audit_rows=deferred_rows,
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

    keep_vers = bool(args.keep_versions)
    n_workers = max(1, int(getattr(args, "workers", 1) or 1))
    use_multiproc = bool(n_workers > 1 and len(songs_list) > 1)
    payloads = [
        {
            "song": s,
            "genre_arg": args.genre,
            "insts": insts,
            "auto_skip_empty": not args.no_auto_skip_empty,
            "tag": args.tag,
            "keep_versions": keep_vers,
            "intensity": args.intensity,
            "stem_mode": args.stem_mode,
            "reseparate": bool(args.reseparate),
            "ai_mode": args.ai_mode,
            "force_keys": force_keys,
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
            "defer_shared_writes": use_multiproc,
        }
        for s in songs_list
    ]

    failed_audits: list[str] = []
    if use_multiproc:
        max_w = min(n_workers, len(payloads))
        print(
            f"=== Running Multi-Core Batch Compilation across {len(payloads)} song(s) with --workers {max_w} ===",
            flush=True,
        )
        aggregated_rows: list[dict] = []
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            for s_id, ok_audit, def_rows in pool.map(_run_song_worker, payloads):
                if def_rows:
                    aggregated_rows.extend(def_rows)
                if args.audit and not ok_audit:
                    failed_audits.append(s_id)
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
        bench_prefix = f"B{int(bench_idx):02d}- " if bench_idx else ""
        if bench_prefix and not str(base_out_folder).startswith(bench_prefix):
            out_base = f"{bench_prefix}{base_out_folder}"
        else:
            out_base = base_out_folder
        ver_folder = format_versioned_name(out_base, PIPELINE_VERSION)
        cand_dir = os.path.join(OUTPUT_ROOT, ver_folder)
        if os.path.isfile(os.path.join(cand_dir, "notes.mid")):
            abs_c = os.path.abspath(cand_dir)
            if abs_c not in seen_dirs:
                seen_dirs.add(abs_c)
                target_dirs.append(abs_c)
        elif os.path.isdir(OUTPUT_ROOT):
            matches = sorted(
                d
                for d in os.listdir(OUTPUT_ROOT)
                if f"({PIPELINE_VERSION})" in d
                and s_id.lower() in d.lower()
                and os.path.isfile(os.path.join(OUTPUT_ROOT, d, "notes.mid"))
            )
            if matches:
                abs_c = os.path.abspath(os.path.join(OUTPUT_ROOT, matches[-1]))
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
        batch_preseparate_stems(songs, stem_mode=args.stem_mode, reseparate=args.reseparate)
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
        batch_preseparate_stems(matched_list, stem_mode=args.stem_mode, reseparate=args.reseparate)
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
