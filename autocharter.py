import os
import sys
import subprocess
import argparse
from guitar_and_bass import (
    GENRE_PRESETS,
    inspect_stem_activity,
    auto_detect_genre,
    detect_ai_music_profile,
    detect_ghost_piano_bleed,
)
from package_song import find_ffmpeg_executable

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_SONGS_DIR = os.path.join(ROOT_DIR, "Test Songs")
DEMUCS_OUT_ROOT = os.path.join(ROOT_DIR, "stems_demucs")
DEMUCS_6S_DIR = os.path.join(DEMUCS_OUT_ROOT, "htdemucs_6s")
OUTPUT_ROOT = os.path.join(ROOT_DIR, "Output")
BENCHMARKS_DIR = os.path.join(ROOT_DIR, "benchmarks")
SCORECARDS_DIR = os.path.join(BENCHMARKS_DIR, "scorecards")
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
        "grid_npz": os.path.join(ROOT_DIR, "agape_beat_grid.npz"),
    },
    "06 - Campus": {
        "name": "Campus",
        "artist": "Vampire Weekend",
        "album": "Vampire Weekend",
        "genre_ini": "Indie Rock",
        "year": "2008",
        "out_folder": "06 - Campus",
        "mix_wav": os.path.join(TEST_SONGS_DIR, "campus_fixed.wav"),
        "grid_npz": os.path.join(ROOT_DIR, "campus_beat_grid.npz"),
    },
}


def discover_songs() -> list[dict]:
    """Discover all songs in `Test Songs` and `stems_demucs/htdemucs_6s`."""
    songs_by_id = {}

    if os.path.exists(DEMUCS_6S_DIR):
        for entry in sorted(os.listdir(DEMUCS_6S_DIR)):
            sdir = os.path.join(DEMUCS_6S_DIR, entry)
            if os.path.isdir(sdir) and os.path.exists(os.path.join(sdir, "drums.wav")):
                songs_by_id[entry] = {
                    "id": entry,
                    "stem_dir": sdir,
                    "audio_path": None,
                }

    if os.path.exists(TEST_SONGS_DIR):
        for fname in sorted(os.listdir(TEST_SONGS_DIR)):
            if fname.startswith("_") or fname.startswith("."):
                continue
            full_p = os.path.join(TEST_SONGS_DIR, fname)
            if os.path.isdir(full_p):
                sub_audio = [
                    sf_name
                    for sf_name in os.listdir(full_p)
                    if sf_name.lower().endswith((".mp3", ".flac", ".ogg", ".wav"))
                ]
                if len(sub_audio) >= 2:
                    base = fname
                    if base.lower().endswith(" stems"):
                        base = base[:-6].strip()
                    if base in songs_by_id:
                        songs_by_id[base]["raw_stems_dir"] = full_p
                    else:
                        songs_by_id[base] = {
                            "id": base,
                            "stem_dir": os.path.join(DEMUCS_6S_DIR, base),
                            "audio_path": None,
                            "raw_stems_dir": full_p,
                        }
            elif fname.lower().endswith((".mp3", ".flac", ".ogg", ".wav")) and not fname.lower().endswith("_fixed.wav"):
                base = os.path.splitext(fname)[0]
                if base in songs_by_id:
                    songs_by_id[base]["audio_path"] = full_p
                else:
                    songs_by_id[base] = {
                        "id": base,
                        "stem_dir": os.path.join(DEMUCS_6S_DIR, base),
                        "audio_path": full_p,
                    }

    return [songs_by_id[k] for k in sorted(songs_by_id.keys())]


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
        if f.lower().endswith((".mp3", ".wav", ".flac", ".ogg"))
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

    for fname, arr in decoded.items():
        s = _pad(arr)
        low = fname.lower()
        if "lead" in low and "vocal" in low:
            buckets["lead_vocals"] += s
        elif "backing" in low and "vocal" in low:
            buckets["backing_vocals"] += s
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

    # 5. vocals.wav: 0 Lead Vocals + 0.80 * 1 Backing Vocals
    out_vocals = buckets["lead_vocals"] + 0.80 * buckets["backing_vocals"] + buckets["vocals"]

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
    stem_outputs = {
        "drums.wav": _safe_peak(out_drums),
        "bass.wav": _safe_peak(out_bass),
        "guitar.wav": _safe_peak(out_guitar),
        "piano.wav": _safe_peak(out_piano),
        "vocals.wav": _safe_peak(out_vocals),
        "other.wav": _safe_peak(out_other),
    }
    for s_name, s_arr in stem_outputs.items():
        sf.write(os.path.join(stem_dir, s_name), s_arr, target_sr, subtype="PCM_16")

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

    if not os.path.exists(mix_wav) and song_entry.get("audio_path"):
        ffmpeg_exe = find_ffmpeg_executable()
        if ffmpeg_exe:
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
        if (
            reseparate
            or prev_mode != "multistem"
            or not os.path.exists(os.path.join(stem_dir, "drums.wav"))
            or not os.path.exists(mix_wav)
        ):
            ingest_multistem_folder(raw_stems_dir, stem_dir, mix_wav)
        return stem_dir, mix_wav

    mode_changed = (prev_mode is not None) and (prev_mode != stem_mode) and ("--stem-mode" in sys.argv)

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
        with open(mode_file, "w", encoding="utf-8") as f:
            f.write(stem_mode)
    elif not os.path.exists(mode_file) and os.path.exists(stem_dir):
        with open(mode_file, "w", encoding="utf-8") as f:
            f.write(stem_mode)

    return stem_dir, mix_wav


def run_pipeline_for_song(
    song_entry: dict,
    genre_key: str,
    instruments: list[str],
    auto_skip_empty: bool = True,
    tag: str = "",
    keep_versions: bool = True,
    intensity: str = "standard",
    stem_mode: str = "6s",
    reseparate: bool = False,
    ai_mode: str = "auto",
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
    meta = KNOWN_METADATA.get(song_id, {})

    grid_npz = meta.get("grid_npz", os.path.join(ROOT_DIR, f"{song_id}_beat_grid.npz"))

    import datetime
    now = datetime.datetime.now()
    timestamp_str = now.strftime("%Y-%m-%d %H:%M")
    timestamp_safe = now.strftime("%Y%m%d_%H%M")

    out_folder = meta.get("out_folder", song_id)

    is_audit = "--audit" in sys.argv
    global_tag = ""
    if "--tag" in sys.argv:
        idx = sys.argv.index("--tag")
        if idx + 1 < len(sys.argv):
            global_tag = sys.argv[idx + 1]

    final_tag = tag or global_tag or genre_key

    if keep_versions:
        out_folder = f"{out_folder} [{timestamp_safe}_{final_tag}]"

    out_dir = os.path.join(OUTPUT_ROOT, out_folder)
    os.makedirs(out_dir, exist_ok=True)
    midi_out = os.path.join(out_dir, "notes.mid")

    if reseparate or mode_switched or not os.path.exists(grid_npz):
        print(f"\n--- Stage 2: Extracting Beat Grid for '{song_id}' ---", flush=True)
        subprocess.run(
            [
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
            ],
            check=True,
        )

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

    print(
        f"\n--- Stage 3: Compiling Chart for '{song_id}' (Genre={genre_key}, Instruments={inst_arg}, Intensity={intensity}, AIMode={ai_mode}) ---",
        flush=True,
    )

    import numpy as np
    global_bpm = 120.0
    if os.path.exists(grid_npz):
        try:
            grid_data = np.load(grid_npz)
            global_bpm = float(grid_data["global_bpm"])
        except Exception:
            pass

    res3 = subprocess.run(cmd_stage3, capture_output=True, text=True, check=True)
    print(res3.stdout)

    import re
    import json
    gem_counts = {}

    # Parse multiline PART GUITAR block from stage 3 output
    in_guitar_block = False
    for raw_line in res3.stdout.splitlines():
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
        meta.get("name", song_id),
        "--artist",
        meta.get("artist", "Unknown Artist"),
        "--album",
        meta.get("album", "Unknown Album"),
        "--genre",
        meta.get("genre_ini", GENRE_PRESETS[genre_key]["label"].split("(")[0].strip()),
        "--year",
        meta.get("year", "2026"),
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
    subprocess.run(cmd_stage4, check=True)

    if is_audit:
        print(f"\n--- Auditing '{song_id}' ---", flush=True)
        res = subprocess.run([PYTHON_EXE, os.path.join(ROOT_DIR, "auditor.py"), midi_out], capture_output=True, text=True)
        print(res.stdout)

        record_audit_benchmark(
            song_id=song_id,
            genre_key=genre_key,
            global_bpm=global_bpm,
            timestamp_str=timestamp_str,
            final_tag=final_tag,
            out_dir=out_dir,
            stage3_stdout=res3.stdout,
            audit_stdout=res.stdout,
            gem_counts=gem_counts,
        )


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
        "transition_familiarity": 1.0,
        "density_spike_ratio": 1.0,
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

        if s.startswith("AGGREGATE"):
            m_sp = re.search(r"\|\s*([0-9.]+)x\s*\(", s)
            if m_sp:
                info["density_spike_ratio"] = float(m_sp.group(1))

    m_fam = re.search(r"transition_familiarity:\s*([0-9.]+)", text)
    if m_fam:
        info["transition_familiarity"] = float(m_fam.group(1))

    return info


def regenerate_scoreboard_md():
    """Regenerate `benchmarks/SCOREBOARD.md` from all per-song scorecards in `benchmarks/scorecards/`."""
    os.makedirs(SCORECARDS_DIR, exist_ok=True)
    scorecard_files = sorted(
        f for f in os.listdir(SCORECARDS_DIR) if f.lower().endswith(".txt")
    )
    if not scorecard_files:
        return

    rows = []
    sections = []
    for fname in scorecard_files:
        song_id = os.path.splitext(fname)[0]
        full_p = os.path.join(SCORECARDS_DIR, fname)
        with open(full_p, "r", encoding="utf-8") as f:
            content = f.read().strip()
        parsed = _parse_scorecard_text(content, fallback_song_id=song_id)
        rows.append(parsed)
        sections.append((song_id, content))

    md_lines = [
        "# 7-Bit Rocker (`v4.8`) -- Official Playability & CARV Benchmark Scoreboard",
        "",
        "This file is automatically generated by `autocharter.py --audit` from the per-song scorecards in [`benchmarks/scorecards/`](scorecards/) and [`benchmarks/benchmark_history.csv`](benchmark_history.csv).",
        "",
        "## 1. Latest Audited Song Summary",
        "",
        "| Song | Genre Preset | AI Mode | BPM | Guitar Gems (E / H / M / B) | Bass (Exp) | Drums (Exp) | Keys (Exp) | Familiarity | Density Spike | CARV Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        gtr_str = f"`{r['gtr_exp']} / {r['gtr_hard']} / {r['gtr_med']} / {r['gtr_easy']}`"
        keys_str = f"`{r['keys_exp']}`" if r["keys_exp"] > 0 else "*(skipped)*"
        fam_pct = f"`{r['transition_familiarity'] * 100.0:.2f}%`"
        spike_str = f"`{r['density_spike_ratio']:.2f}x`"
        md_lines.append(
            f"| **{r['song']}** | `{r['genre']}` | `{r['ai_mode']}` | `{r['bpm']:.1f}` | {gtr_str} | "
            f"`{r['bass_exp']}` | `{r['drums_exp']}` | {keys_str} | {fam_pct} | {spike_str} | **{r['status']}** |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Full Stage 3 + Stage 4 CARV / ChartGenEval Scorecards",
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

    scoreboard_path = os.path.join(BENCHMARKS_DIR, "SCOREBOARD.md")
    with open(scoreboard_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))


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
):
    """Save combined Stage 3 + Stage 4 scorecard, update `benchmarks/benchmark_history.csv`, and regenerate `SCOREBOARD.md`."""
    os.makedirs(SCORECARDS_DIR, exist_ok=True)
    combined_report = f"{stage3_stdout.strip()}\n\n{audit_stdout.strip()}\n"

    # Save to Output/<out_folder>/audit_report.txt and benchmarks/scorecards/<song_id>.txt
    with open(os.path.join(out_dir, "audit_report.txt"), "w", encoding="utf-8") as f:
        f.write(combined_report)

    scorecard_path = os.path.join(SCORECARDS_DIR, f"{song_id}.txt")
    with open(scorecard_path, "w", encoding="utf-8") as f:
        f.write(combined_report)

    parsed = _parse_scorecard_text(combined_report, fallback_song_id=song_id)
    gtr_e = gem_counts.get("Expert", parsed["gtr_exp"])
    gtr_h = gem_counts.get("Hard", parsed["gtr_hard"])
    gtr_m = gem_counts.get("Medium", parsed["gtr_med"])
    gtr_b = gem_counts.get("Easy", parsed["gtr_easy"])

    # Maintain legacy Output/benchmark_history.csv for backward compatibility
    legacy_hist_path = os.path.join(OUTPUT_ROOT, "benchmark_history.csv")
    if not os.path.exists(legacy_hist_path):
        with open(legacy_hist_path, "w", encoding="utf-8") as f:
            f.write("timestamp,song,genre,bpm,gtr_exp,gtr_hard,gtr_med,gtr_easy,transition_familiarity\n")
    with open(legacy_hist_path, "a", encoding="utf-8") as f:
        f.write(
            f"{timestamp_str},{song_id},{genre_key},{global_bpm:.1f},"
            f"{gtr_e},{gtr_h},{gtr_m},{gtr_b},{parsed['transition_familiarity']:.2f}\n"
        )

    # Update Git-tracked benchmarks/benchmark_history.csv (migrating legacy rows if newly created)
    bench_csv_path = os.path.join(BENCHMARKS_DIR, "benchmark_history.csv")
    csv_header = (
        "timestamp,tag,song,genre,ai_mode,bpm,gtr_exp,gtr_hard,gtr_med,gtr_easy,"
        "bass_exp,drums_exp,keys_exp,transition_familiarity,density_spike_ratio,status\n"
    )
    if not os.path.exists(bench_csv_path):
        migrated_lines = [csv_header]
        if os.path.exists(legacy_hist_path):
            with open(legacy_hist_path, "r", encoding="utf-8") as lf:
                for idx, raw_l in enumerate(lf):
                    if idx == 0 or not raw_l.strip():
                        continue
                    parts = [p.strip() for p in raw_l.strip().split(",")]
                    if len(parts) == 9:
                        ts, s_name, g_name, bpm_s, ge, gh, gm, gb, tf = parts
                        # Skip migrating the row we just appended above so we don't duplicate it
                        if ts == timestamp_str and s_name == song_id:
                            continue
                        migrated_lines.append(
                            f"{ts},legacy,{s_name},{g_name},False,{bpm_s},{ge},{gh},{gm},{gb},0,0,0,{tf},0.00,PASS\n"
                        )
        with open(bench_csv_path, "w", encoding="utf-8") as bf:
            bf.writelines(migrated_lines)

    with open(bench_csv_path, "a", encoding="utf-8") as bf:
        bf.write(
            f"{timestamp_str},{final_tag},{song_id},{genre_key},{parsed['ai_mode']},{global_bpm:.1f},"
            f"{gtr_e},{gtr_h},{gtr_m},{gtr_b},"
            f"{parsed['bass_exp']},{parsed['drums_exp']},{parsed['keys_exp']},"
            f"{parsed['transition_familiarity']:.4f},{parsed['density_spike_ratio']:.2f},{parsed['status']}\n"
        )

    regenerate_scoreboard_md()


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
        print(f"   [{idx}] {s['id']} ({status})")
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
    parser.add_argument("--song", help="Song ID (e.g. '01 - Agape' or '06 - Campus') for non-interactive mode")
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
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_all:
        songs = discover_songs()
        for s in songs:
            stem_dir, _ = ensure_stems_and_mix(s, stem_mode=args.stem_mode, reseparate=args.reseparate)
            stem_info = inspect_stem_activity(stem_dir)
            g_key = auto_detect_genre(stem_dir, stem_info) if args.genre == "auto" else args.genre
            insts = [x.strip().lower() for x in args.instruments.split(",") if x.strip()]
            run_pipeline_for_song(
                s,
                g_key,
                insts,
                auto_skip_empty=not args.no_auto_skip_empty,
                tag=args.tag,
                intensity=args.intensity,
                stem_mode=args.stem_mode,
                reseparate=args.reseparate,
                ai_mode=args.ai_mode,
            )
        return

    if args.song:
        songs = discover_songs()
        match = next((s for s in songs if args.song.lower() in s["id"].lower()), None)
        if not match:
            import difflib
            close = difflib.get_close_matches(args.song.lower(), [s["id"].lower() for s in songs], n=1, cutoff=0.75)
            if close:
                match = next((s for s in songs if s["id"].lower() == close[0]), None)
        if not match:
            raise ValueError(f"Song '{args.song}' not found. Available: {[s['id'] for s in songs]}")
        stem_dir, _ = ensure_stems_and_mix(match, stem_mode=args.stem_mode, reseparate=args.reseparate)
        stem_info = inspect_stem_activity(stem_dir)
        g_key = auto_detect_genre(stem_dir, stem_info) if args.genre == "auto" else args.genre
        insts = [x.strip().lower() for x in args.instruments.split(",") if x.strip()]
        run_pipeline_for_song(
            match,
            g_key,
            insts,
            auto_skip_empty=not args.no_auto_skip_empty,
            tag=args.tag,
            intensity=args.intensity,
            stem_mode=args.stem_mode,
            reseparate=args.reseparate,
            ai_mode=args.ai_mode,
        )
        return

    interactive_menu()


if __name__ == "__main__":
    main()
