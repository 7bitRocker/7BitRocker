import os
import sys
import subprocess
import argparse
from guitar_and_bass import GENRE_PRESETS, inspect_stem_activity, auto_detect_genre
from package_song import find_ffmpeg_executable

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_SONGS_DIR = os.path.join(ROOT_DIR, "Test Songs")
DEMUCS_OUT_ROOT = os.path.join(ROOT_DIR, "stems_demucs")
DEMUCS_6S_DIR = os.path.join(DEMUCS_OUT_ROOT, "htdemucs_6s")
OUTPUT_ROOT = os.path.join(ROOT_DIR, "Output")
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
            if fname.lower().endswith((".mp3", ".flac", ".ogg", ".wav")) and not fname.lower().endswith("_fixed.wav"):
                base = os.path.splitext(fname)[0]
                full_p = os.path.join(TEST_SONGS_DIR, fname)
                if base in songs_by_id:
                    songs_by_id[base]["audio_path"] = full_p
                else:
                    songs_by_id[base] = {
                        "id": base,
                        "stem_dir": os.path.join(DEMUCS_6S_DIR, base),
                        "audio_path": full_p,
                    }

    return [songs_by_id[k] for k in sorted(songs_by_id.keys())]


def ensure_stems_and_mix(song_entry: dict) -> tuple[str, str]:
    """Ensure 44.1kHz stereo mix WAV and 6-stem Demucs separation exist for `song_entry`."""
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

    if not os.path.exists(os.path.join(stem_dir, "drums.wav")):
        src_audio = song_entry.get("audio_path") or mix_wav
        if not src_audio or not os.path.exists(src_audio):
            raise FileNotFoundError(f"Cannot find audio source or separated stems for '{song_id}'.")
        print(f"Running Demucs 6-stem separation (-n htdemucs_6s -j 8) on '{src_audio}'...", flush=True)
        subprocess.run(
            [DEMUCS_EXE, "-n", "htdemucs_6s", "-j", "8", "-o", DEMUCS_OUT_ROOT, src_audio],
            check=True,
        )

    return stem_dir, mix_wav


def run_pipeline_for_song(
    song_entry: dict,
    genre_key: str,
    instruments: list[str],
    auto_skip_empty: bool = True,
    tag: str = "",
    keep_versions: bool = True,
    intensity: str = "standard",
):
    """Run Stage 2 (if needed), Stage 3 (`guitar_and_bass.py`), and Stage 4 (`package_song.py`)."""
    song_id = song_entry["id"]
    stem_dir, mix_wav = ensure_stems_and_mix(song_entry)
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

    if not os.path.exists(grid_npz):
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
    ]
    if not auto_skip_empty:
        cmd_stage3.append("--no-auto-skip-empty")

    print(
        f"\n--- Stage 3: Compiling Chart for '{song_id}' (Genre={genre_key}, Instruments={inst_arg}, Intensity={intensity}) ---",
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

    # Try to parse gem counts from stage 3 output
    # Look for "PART GUITAR ... Expert (96-100): 123 gems"
    for line in res3.stdout.split("\n"):
        if "PART GUITAR" in line:
            if "Expert" in line:
                m = re.search(r"Expert.*?(\d+)\s+gems", line)
                if m:
                    gem_counts["Expert"] = int(m.group(1))
            if "Hard" in line:
                m = re.search(r"Hard.*?(\d+)\s+gems", line)
                if m:
                    gem_counts["Hard"] = int(m.group(1))
            if "Medium" in line:
                m = re.search(r"Medium.*?(\d+)\s+gems", line)
                if m:
                    gem_counts["Medium"] = int(m.group(1))
            if "Easy" in line:
                m = re.search(r"Easy.*?(\d+)\s+gems", line)
                if m:
                    gem_counts["Easy"] = int(m.group(1))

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

        with open(os.path.join(out_dir, "audit_report.txt"), "w", encoding="utf-8") as f:
            f.write(res.stdout)

        hist_path = os.path.join(OUTPUT_ROOT, "benchmark_history.csv")
        if not os.path.exists(hist_path):
            with open(hist_path, "w", encoding="utf-8") as f:
                f.write("timestamp,song,genre,bpm,gtr_exp,gtr_hard,gtr_med,gtr_easy,transition_familiarity\n")

        t_fam = 1.0
        m = re.search(r"transition_familiarity:\s*([0-9.]+)", res.stdout)
        if m:
            t_fam = float(m.group(1))

        with open(hist_path, "a", encoding="utf-8") as f:
            f.write(
                f"{timestamp_str},{song_id},{genre_key},{global_bpm:.1f},"
                f"{gem_counts.get('Expert', 0)},{gem_counts.get('Hard', 0)},"
                f"{gem_counts.get('Medium', 0)},{gem_counts.get('Easy', 0)},{t_fam:.2f}\n"
            )


def interactive_menu():
    """Interactive terminal wizard for selecting Song, Genre preset, and Instruments."""
    print("=" * 68)
    print("  AUTOCHARTER — INTERACTIVE GENRE & INSTRUMENT MENU")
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
    print(f"\n3. Select Instruments to Include for '{selected_song['id']}':")
    for idx, (inst_code, track_label, stem_key) in enumerate(inst_options, start=1):
        s_data = stem_info.get(stem_key, {"rms": 0.0, "active": False})
        if s_data["active"] or (inst_code == "keys" and GENRE_PRESETS[chosen_genre]["force_include_keys"]):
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

    run_pipeline_for_song(selected_song, chosen_genre, chosen_insts, auto_skip_empty=auto_skip)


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
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_all:
        songs = discover_songs()
        for s in songs:
            stem_dir, _ = ensure_stems_and_mix(s)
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
            )
        return

    if args.song:
        songs = discover_songs()
        match = next((s for s in songs if args.song.lower() in s["id"].lower()), None)
        if not match:
            raise ValueError(f"Song '{args.song}' not found. Available: {[s['id'] for s in songs]}")
        stem_dir, _ = ensure_stems_and_mix(match)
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
        )
        return

    interactive_menu()


if __name__ == "__main__":
    main()
