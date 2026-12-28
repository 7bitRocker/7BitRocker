"""
Single Source of Truth for Instrument-Specific Charting Rules & EMHX Difficulty Reduction Profiles
(7-Bit Rocker — Rock Band 3 Customs / RBN 2.0 / C3 / CARV / Magma / Clone Hero / YARG).

This pure leaf module codifies two strictly separated architectural layers:
  1. `EXPERT_CHARTING_RULES`: Per-instrument Expert authoring standards, acoustic-to-highway
     ergonomic invariants, and CARV / Magma / Joule anti-pattern guards for:
       - `GUITAR` (`PART GUITAR`)
       - `BASS` (`PART BASS`)
       - `DRUMS` (`PART DRUMS` & `PART DRUMS_2X`)
       - `KEYS_5LANE` (`PART KEYS`)
       - `PRO_KEYS_25` (`PART REAL_KEYS_X/H/M/E`)
  2. `DIFFICULTY_REDUCTION_PROFILES`: Per-instrument EMHX (`EXPERT`, `HARD`, `MEDIUM`, `EASY`)
     difficulty reduction matrices for:
       - `GUITAR_BASS`
       - `DRUMS`
       - `KEYS_5LANE`
       - `PRO_KEYS_25`

Design Invariant:
  This module intentionally imports ONLY Python standard-library modules so that every pipeline
  stage (`tempo_and_drums`, `guitar_charter`, `bass_charter`, `guitar_and_bass`, `keys_and_synths`,
  `difficulty_reducer`, `package_song`, `auditor`) can import from it acyclically.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any


def hidden_subprocess_kwargs() -> dict[str, Any]:
    """Return Windows `CREATE_NO_WINDOW` subprocess kwargs so consoleless GUI builds never flash console windows."""
    if os.name == "nt":
        flag = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        return {"creationflags": flag}
    return {}


def _candidate_media_tool_paths(tool_base: str) -> list[str]:
    """Build ordered search paths for `ffmpeg` or `ffprobe` across bundled `_internal/bin`, Conda, and system dirs."""
    exe_name = f"{tool_base}.exe" if os.name == "nt" else tool_base
    cands: list[str] = []
    env_key = f"AUTOCHARTER_{tool_base.upper()}_EXE"
    env_override = os.environ.get(env_key, "").strip()
    if env_override:
        cands.append(env_override)

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.append(os.path.join(str(meipass), "bin", exe_name))
        cands.append(os.path.join(str(meipass), exe_name))

    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    cands.extend(
        [
            os.path.join(py_dir, "_internal", "bin", exe_name),
            os.path.join(py_dir, "bin", exe_name),
            os.path.join(py_dir, "Library", "bin", exe_name),
            os.path.join(py_dir, exe_name),
        ]
    )
    which_hit = shutil.which(tool_base)
    if which_hit:
        cands.append(which_hit)

    home_dir = os.path.expanduser("~")
    cands.extend(
        [
            os.path.join(home_dir, "miniconda3", "envs", "autocharter", "Library", "bin", exe_name),
            os.path.join(home_dir, "miniconda3", "Library", "bin", exe_name),
            os.path.join(home_dir, "anaconda3", "envs", "autocharter", "Library", "bin", exe_name),
            os.path.join(home_dir, "anaconda3", "Library", "bin", exe_name),
        ]
    )
    if os.name == "nt":
        cands.extend(
            [
                rf"C:\ffmpeg\bin\{exe_name}",
                rf"C:\Program Files\ffmpeg\bin\{exe_name}",
            ]
        )
    return cands


def find_ffprobe_executable() -> str | None:
    """Locate `ffprobe` across bundled PyInstaller `_internal/bin`, PATH, Conda, and standard Windows paths."""
    for cand in _candidate_media_tool_paths("ffprobe"):
        if cand and os.path.isfile(cand):
            return cand
    return None


def find_ffmpeg_executable() -> str | None:
    """Locate `ffmpeg` across bundled PyInstaller `_internal/bin`, PATH, Conda, `imageio_ffmpeg`, and Windows paths."""
    for cand in _candidate_media_tool_paths("ffmpeg"):
        if cand and os.path.isfile(cand):
            return cand
    try:
        import importlib

        iio_ff = importlib.import_module("imageio_ffmpeg")
        exe_iio = iio_ff.get_ffmpeg_exe()
        if exe_iio and os.path.isfile(exe_iio):
            return str(exe_iio)
    except Exception:
        pass
    return None


def probe_audio_ffprobe(audio_path: str, timeout: float = 15.0) -> dict[str, Any]:
    """
    Probe container + stream metadata via `ffprobe -show_format -show_streams` (`-nostdin`, `CREATE_NO_WINDOW`).
    Merges lowercased `streams[*].tags` (needed for Ogg Vorbis / Opus metadata & `LYRICS`) with `format.tags`.
    """
    empty: dict[str, Any] = {
        "ok": False,
        "format": {},
        "streams": [],
        "tags": {},
        "duration_sec": None,
        "bit_rate_kbps": 0,
    }
    if not audio_path or not os.path.isfile(audio_path):
        return empty
    ffprobe_exe = find_ffprobe_executable()
    if not ffprobe_exe:
        return empty
    try:
        res = subprocess.run(
            [
                ffprobe_exe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                "-i",
                str(audio_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout),
            check=False,
            **hidden_subprocess_kwargs(),
        )
        if res.returncode != 0 or not res.stdout:
            return empty
        data = json.loads(res.stdout)
        if not isinstance(data, dict):
            return empty
        fmt_obj = data.get("format") if isinstance(data.get("format"), dict) else {}
        streams_list = data.get("streams") if isinstance(data.get("streams"), list) else []

        merged_tags: dict[str, str] = {}
        for st_obj in streams_list:
            if isinstance(st_obj, dict) and isinstance(st_obj.get("tags"), dict):
                for k, v in st_obj["tags"].items():
                    if v is not None:
                        vs = str(v).strip()
                        kl = str(k).lower()
                        if vs and kl not in merged_tags:
                            merged_tags[kl] = vs
        fmt_tags = fmt_obj.get("tags") if isinstance(fmt_obj.get("tags"), dict) else {}
        for k, v in fmt_tags.items():
            if v is not None:
                vs = str(v).strip()
                kl = str(k).lower()
                if vs:
                    merged_tags[kl] = vs

        dur_sec: float | None = None
        raw_dur = fmt_obj.get("duration")
        if raw_dur is None:
            for st_obj in streams_list:
                if isinstance(st_obj, dict) and st_obj.get("duration") is not None:
                    raw_dur = st_obj.get("duration")
                    break
        if raw_dur is not None:
            try:
                d_f = float(raw_dur)
                if d_f > 0.0:
                    dur_sec = d_f
            except Exception:
                dur_sec = None

        kbps = 0
        br_raw = None
        for st_obj in streams_list:
            if isinstance(st_obj, dict) and st_obj.get("codec_type") == "audio" and st_obj.get("bit_rate"):
                br_raw = st_obj.get("bit_rate")
                break
        if br_raw is None:
            br_raw = fmt_obj.get("bit_rate")
        if br_raw is not None:
            try:
                kbps = max(0, int(int(br_raw) // 1000))
            except Exception:
                kbps = 0

        return {
            "ok": True,
            "format": fmt_obj,
            "streams": streams_list,
            "tags": merged_tags,
            "duration_sec": dur_sec,
            "bit_rate_kbps": kbps,
        }
    except Exception:
        return empty

# ==============================================================================
# 1. GLOBAL MIDI GRID & ENGINE BOUNDARY CONSTANTS (`TPQN = 480`)
# ==============================================================================

PIPELINE_VERSION: str = "v8.0.0"
"""Canonical AutoCharter (7-Bit Rocker) pipeline release version tag."""

BENCHMARK_SERIES_PREFIX: str = "B2.0"
"""Active benchmark series label emitted on benchmark `song.ini` names and `Output/` folders."""

OUTPUT_CURRENT_SUBDIR: str = "Current Charts"
"""Subdirectory inside `Output/` holding the newest compiled build per song."""

OUTPUT_PREVIOUS_SUBDIR: str = "Previous Charts"
"""Subdirectory inside `Output/` holding the prior replaced build(s) per song."""

OUTPUT_BUCKET_NAMES: tuple[str, str] = (OUTPUT_CURRENT_SUBDIR, OUTPUT_PREVIOUS_SUBDIR)
"""Ordered bucket subdirectories inside `Output/`."""


def is_output_bucket_dir(entry_name: str | None) -> bool:
    """Return True if `entry_name` is a reserved `Output/` bucket directory (`Current Charts` / `Previous Charts`)."""
    return str(entry_name or "").strip().lower() in {b.lower() for b in OUTPUT_BUCKET_NAMES}


def resolve_current_output_dir(output_root: str, folder_name: str) -> str:
    """Return `output_root/Current Charts/folder_name` for newly packaged song builds."""
    return os.path.join(output_root, OUTPUT_CURRENT_SUBDIR, folder_name)


def iter_packaged_song_dirs(output_root: str) -> list[tuple[str, str]]:
    """
    Enumerate packaged song directories inside `output_root` in bucket priority order:
      1. `output_root/Current Charts/<entry>`
      2. `output_root/Previous Charts/<entry>`
      3. Legacy flat `output_root/<entry>` (skipping reserved bucket names)
    Returns deduplicated `(entry_name, full_dir_path)` pairs.
    """
    if not output_root or not os.path.isdir(output_root):
        return []
    out: list[tuple[str, str]] = []
    seen_paths: set[str] = set()
    for bucket_name in OUTPUT_BUCKET_NAMES:
        bucket_dir = os.path.join(output_root, bucket_name)
        if not os.path.isdir(bucket_dir):
            continue
        for entry in sorted(os.listdir(bucket_dir)):
            full_d = os.path.join(bucket_dir, entry)
            if not os.path.isdir(full_d):
                continue
            norm_p = os.path.normcase(os.path.abspath(full_d))
            if norm_p not in seen_paths:
                seen_paths.add(norm_p)
                out.append((entry, full_d))
    for entry in sorted(os.listdir(output_root)):
        if is_output_bucket_dir(entry):
            continue
        full_d = os.path.join(output_root, entry)
        if not os.path.isdir(full_d):
            continue
        norm_p = os.path.normcase(os.path.abspath(full_d))
        if norm_p not in seen_paths:
            seen_paths.add(norm_p)
            out.append((entry, full_d))
    return out


def _split_benchmark_prefix(text: str | None) -> tuple[str, str]:
    """Split a leading active (`B2.0 01 - `) or legacy (`B01- `) benchmark prefix from `text`."""
    raw = str(text or "")
    s = raw.lstrip()
    if len(s) < 3 or s[0] not in ("b", "B") or not s[1].isdigit():
        return "", raw.strip()
    i = 2
    while i < len(s) and s[i].isdigit():
        i += 1
    if i < len(s) and s[i] == "-" and 1 <= (i - 1) <= 2:
        j = i + 1
        while j < len(s) and s[j].isspace():
            j += 1
        return s[:j], s[j:].strip()
    if i < len(s) and s[i] == ".":
        i += 1
        if i >= len(s) or not s[i].isdigit():
            return "", raw.strip()
        while i < len(s) and s[i].isdigit():
            i += 1
    ws0 = i
    while i < len(s) and s[i].isspace():
        i += 1
    if i == ws0 or i >= len(s) or not s[i].isdigit():
        return "", raw.strip()
    d0 = i
    while i < len(s) and s[i].isdigit():
        i += 1
    if not (1 <= (i - d0) <= 2):
        return "", raw.strip()
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s) or s[i] != "-":
        return "", raw.strip()
    i += 1
    while i < len(s) and s[i].isspace():
        i += 1
    return s[:i], s[i:].strip()


def format_benchmark_prefix(bench_idx: int | None) -> str:
    """Format the canonical benchmark prefix (e.g., `'B2.0 01 - '`) for 1-based `bench_idx`."""
    if not bench_idx or int(bench_idx) <= 0:
        return ""
    return f"{BENCHMARK_SERIES_PREFIX} {int(bench_idx):02d} - "


def strip_benchmark_prefix(text: str | None) -> str:
    """Strip any active (`B2.0 01 - `) or legacy (`B01- `) benchmark prefix from `text`."""
    return _split_benchmark_prefix(text)[1]


def has_benchmark_prefix(text: str | None) -> bool:
    """Return True if `text` begins with an active (`B2.0 01 - `) or legacy (`B01- `) benchmark prefix."""
    return bool(_split_benchmark_prefix(text)[0])

VALID_OUTPUT_TARGETS: tuple[str, ...] = ("rb3", "yarg", "clonehero")
"""Supported MIDI output target ecosystems (`rb3` default, `yarg`, `clonehero`)."""

DEFAULT_OUTPUT_TARGET: str = "rb3"
"""Default MIDI output target: strict Rock Band 3 (Magma) & YARG compliant."""

VALID_GUITAR_VOICES: tuple[str, ...] = ("auto", "lead_priority", "rhythm_pocket", "left", "right")
"""Supported orthogonal PART GUITAR voice spotlighting modes."""

VALID_GENRES: tuple[str, ...] = ("auto", "indie_rock", "folk_banjo", "classic_rock", "keys_indie")
"""Supported genre charting presets orthogonal to routing profiles."""


def normalize_guitar_voice(val: Any) -> str:
    """Normalize and validate an orthogonal `guitar_voice` routing hint."""
    s = str(val or "auto").strip().lower()
    return s if s in VALID_GUITAR_VOICES else "auto"


def normalize_genre(val: Any) -> str:
    """Normalize and validate an orthogonal `genre` preset hint."""
    s = str(val or "auto").strip().lower()
    return s if s in VALID_GENRES else "auto"

OUTPUT_TARGET_PROFILES: dict[str, dict[str, Any]] = {
    "rb3": {
        "name": "rb3",
        "label": "Rock Band 3 / Magma (Strict, YARG-Safe)",
        "emit_clonehero_events_lyrics": False,
        "emit_yarg_ld_range_shift": False,
        "require_strict_rb3_events": True,
        "require_strict_beat_12_13": True,
        "target_lead_in_sec": 3.65,
    },
    "yarg": {
        "name": "yarg",
        "label": "YARG (RB3 + Easy/Medium Fret Range Shifts)",
        "emit_clonehero_events_lyrics": False,
        "emit_yarg_ld_range_shift": True,
        "require_strict_rb3_events": True,
        "require_strict_beat_12_13": True,
        "target_lead_in_sec": 3.65,
    },
    "clonehero": {
        "name": "clonehero",
        "label": "Clone Hero (Full MIDI + EVENTS Lyric Mirroring)",
        "emit_clonehero_events_lyrics": True,
        "emit_yarg_ld_range_shift": False,
        "require_strict_rb3_events": False,
        "require_strict_beat_12_13": True,
        "target_lead_in_sec": 3.65,
    },
}


def normalize_output_target(target: str | None) -> str:
    """Normalize and validate an output target string into `('rb3', 'yarg', 'clonehero')`."""
    raw = str(target or DEFAULT_OUTPUT_TARGET).strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    aliases = {
        "rb3": "rb3",
        "rockband3": "rb3",
        "magma": "rb3",
        "c3": "rb3",
        "yarg": "yarg",
        "clonehero": "clonehero",
        "ch": "clonehero",
    }
    if raw not in aliases:
        raise ValueError(
            f"Unsupported output target {target!r}. Expected one of: {', '.join(VALID_OUTPUT_TARGETS)}."
        )
    return aliases[raw]

TPQN: int = 480
"""Standard Rock Band 3 / Magma / YARG / Clone Hero MIDI resolution (480 ticks per quarter note)."""

TICKS_128TH: int = 15
"""1/128th note at 480 TPQN (15 ticks; minimum safety clearance before end-of-track / roll end)."""

TICKS_64TH: int = 30
"""1/64th note at 480 TPQN (30 ticks; strict Magma minimum playable gem duration)."""

TICKS_32ND: int = 60
"""1/32nd note at 480 TPQN (60 ticks; standard crisp non-sustained tap gate & roll-lane cap)."""

TICKS_24TH_TRIPLET: int = 80
"""1/16th-note triplet (1/24th note) at 480 TPQN (80 ticks = 480 / 6)."""

TICKS_16TH: int = 120
"""1/16th note at 480 TPQN (120 ticks; strict Magma maximum duration for non-sustained single gems)."""

TICKS_TRIPLET_16TH: int = 160
"""Triplet subdivision at 480 TPQN (160 ticks = 480 / 3; non-sustained triplets MUST truncate to <= 120 ticks)."""

TICKS_8TH: int = 240
"""1/8th note at 480 TPQN (240 ticks)."""

TICKS_DOTTED_8TH: int = 360
"""Dotted 1/8th note (3/16 note) at 480 TPQN (360 ticks)."""

TICKS_QUARTER: int = 480
"""1/4 note (1 beat) at 480 TPQN (480 ticks)."""

TICKS_5_16TH: int = 600
"""5/16 note at 480 TPQN (600 ticks; high-tempo >160 BPM minimum sustain threshold)."""

TICKS_HALF: int = 960
"""1/2 note (2 beats) at 480 TPQN (960 ticks)."""

TICKS_BAR_4_4: int = 1920
"""Full 4/4 measure (4 beats) at 480 TPQN (1920 ticks)."""

MIN_GEM_TICKS: int = TICKS_64TH
"""Minimum legal MIDI gem duration (30 ticks = 1/64th note)."""

MAX_UNSUSTAINED_GEM_TICKS: int = TICKS_16TH
"""Maximum legal non-sustained gem duration (120 ticks = 1/16th note; triplets at 160 ticks must truncate)."""

MIN_BPM: float = 40.0
"""Strict Track-0 Conductor minimum tempo allowed by RB3 Magma (40.0 BPM)."""

MAX_BPM: float = 300.0
"""Strict Track-0 Conductor maximum tempo allowed by RB3 Magma (300.0 BPM)."""

HARD_MIN_FIRST_GEM_SEC: float = 2.50
"""Hard Magma compile boundary: no playable gem or vocal tube may appear before 2.50 seconds."""

RECOMMENDED_FIRST_GEM_SEC: float = 3.50
"""Recommended RB3 Audition Mode / gamertag banner safety buffer (3.50 seconds)."""

MIN_VALID_VELOCITY: int = 41
"""Strict Magma minimum note-on velocity (velocities <= 40 trigger Magma note-spacing compile errors)."""

DEFAULT_VELOCITY: int = 96
"""Canonical RBN 2.0 default MIDI note-on velocity (96)."""

HARD_LANE_VELOCITY_RANGE: tuple[int, int] = (41, 50)
"""Valid velocity window (41..50) enabling Trill (127), Tremolo (126), and Drum Roll (126/127) lanes on Hard + Expert."""

HARD_LANE_VELOCITY: int = 45
"""Canonical velocity (45 in 41..50; never <= 40) enabling free-form Trill/Tremolo/Roll lanes on Hard + Expert."""

OVERDRIVE_BEAT_SPACING: int = 40
"""Target active-beat spacing (~40 beats = 10 measures in 4/4) between Overdrive / Unison phrases."""


# ==============================================================================
# CANONICAL CHORD SHAPE & PRO KEYS VIEWPORT TABLES
# ==============================================================================

CHORD_SHAPES_1_2: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (3, 4))
"""Close 1-2 dyads (GR, RY, YB, BO) — adjacent fingers for fast chord motion and narrow intervals."""

CHORD_SHAPES_1_3: tuple[tuple[int, int], ...] = ((0, 2), (1, 3), (2, 4))
"""Standard 1-3 power/barre dyads (GY, RB, YO) — workhorse 2-note Rock Band chords."""

CHORD_SHAPES_1_4: tuple[tuple[int, int], ...] = ((0, 3), (1, 4))
"""Wide 1-4 octave/sus dyads (GB, RO) — allowed on Expert & Hard; banned on Medium & Easy Guitar/Bass."""

CHORD_SHAPES_1_5: tuple[tuple[int, int], ...] = ((0, 4),)
"""Full-span 1-5 wide octave dyad (GO) — strictly Expert-only on Guitar/Bass; allowed on X/H/M 5-Lane Keys."""

FORBIDDEN_GO_3NOTE_CHORDS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 4),  # G-R-O
    (0, 2, 4),  # G-Y-O
    (0, 3, 4),  # G-B-O
)
"""3-note chords spanning both Green (0) and Orange (4): STRICTLY BANNED on Guitar/Bass; legal on 5-Lane Keys (X/H)."""

LEGAL_GUITAR_BASS_3NOTE_CHORDS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),  # G-R-Y
    (1, 2, 3),  # R-Y-B
    (2, 3, 4),  # Y-B-O
    (0, 1, 3),  # G-R-B
    (0, 2, 3),  # G-Y-B
    (1, 2, 4),  # R-Y-O
    (1, 3, 4),  # R-B-O
)
"""The 7 ergonomic 3-note triads permitted on Expert Guitar (never containing both Green and Orange)."""

ALL_LEGAL_KEYS_3NOTE_CHORDS: tuple[tuple[int, int, int], ...] = (
    *LEGAL_GUITAR_BASS_3NOTE_CHORDS,
    *FORBIDDEN_GO_3NOTE_CHORDS,
)
"""All 10 3-note chord shapes permitted on Expert & Hard 5-Lane Keys (`PART KEYS`)."""

PRO_KEYS_VALID_WHITE_KEY_SHIFTS: dict[int, tuple[int, int]] = {
    0: (48, 64),  # C2 - E3 (Primary low 10-white-key viewport)
    2: (50, 65),  # D2 - F3 (Secondary step viewport)
    4: (52, 67),  # E2 - G3 (Secondary step viewport)
    5: (53, 69),  # F2 - A3 (Primary middle 10-white-key viewport)
    7: (55, 71),  # G2 - B3 (Secondary step viewport)
    9: (57, 72),  # A2 - C4 (Primary high 10-white-key viewport)
}
"""Legal RB3 25-Key Pro Keys 10-white-key range-shift markers (black-key shifts 1, 3, 6, 8, 10, 11 are strictly illegal)."""

PRO_KEYS_PRIMARY_SHIFTS: tuple[int, int, int] = (0, 5, 9)
"""Preferred primary Pro Keys range-shift anchors (`C2-E3`, `F2-A3`, `A2-C4`)."""

LANE_CONSISTENCY_4TIER_PRIORITY: tuple[str, str, str, str] = (
    "1_unique_moment_intro_outro_bridge_solo_peak",
    "2_infrequent_section_shifted_window",
    "3_sonic_or_rhythmic_riff_end_variation",
    "4_clean_well_spaced_transition",
)
"""
RBN / C3 4-Tier Priority Order for placing required Lane-Consistency colors (Orange on Medium; Blue & Orange on Easy)
without violating active 4-fret (Medium) or 3-fret (Easy) hand windows:
  1. Unique Moment: Intro accent, final/outro sustain, bridge climax, or solo peak.
  2. Infrequent Section: Shift an entire short section after >= 1/2-bar (Medium) or >= 1-bar (Easy) rest
     into `R-Y-B-O` (Medium) or `R-Y-B` / `Y-B-O` (Easy).
  3. Riff-End Variation: Sonic or rhythmic turnaround note at the end of a repeating riff.
  4. Clean Spaced Transition: Isolated single note with >= 1/4-note (Medium) or >= 1/2-note (Easy) clearance.
"""


# ==============================================================================
# 2. `EXPERT_CHARTING_RULES` (PER-INSTRUMENT AUTHORING & ANTI-PATTERN SPEC)
# ==============================================================================

_GUITAR_EXPERT_BASE_RULES: dict[str, Any] = {
    "track_names": ("PART GUITAR",),
    # Never merge simultaneous rhythm chords + lead fills into unplayable hybrid chord-melody spam.
    "single_part_focus": True,
    # All notes in a chord must share identical start and end ticks; zero overlapping notes anywhere on Guitar/Bass.
    "allow_overlapping_gems": False,
    "require_identical_chord_start_end_ticks": True,
    # Strictly ban 3-note chords containing both Green (0) and Orange (4): G-R-O, G-Y-O, G-B-O.
    "forbid_go_3note_chords": True,
    "forbidden_3note_chords": FORBIDDEN_GO_3NOTE_CHORDS,
    "allowed_3note_chords": LEGAL_GUITAR_BASS_3NOTE_CHORDS,
    "max_chord_notes": 3,
    # Chart palm-muted chugs and 8th/16th pickup strums before chord changes as single root notes on target chord's lowest fret.
    "palm_mute_and_pickup_to_single_root": True,
    # Chart discrete audible string bends with a leading 16th note 1 fret lower + Forced HOPO onto the target fret.
    "pitch_bend_leading_16th": True,
    # "Reasonable to Whammy" minimum sustain duration floor by local BPM:
    #   <= 100 BPM: >= 241 ticks (> 1/8 note)
    #   101..160 BPM: >= 361 ticks (> 3/16 note; full 1/4-note 480t pre-gap sustains trim to 360t post-gap)
    #   161..300 BPM: >= 600 ticks (>= 5/16 note)
    "sustain_min_ticks_by_bpm": [(100, 241), (160, 361), (300, 600)],
    # Mandatory CAT / RBN sustain tail release gap before next note onset by local BPM:
    #   40..70 BPM:   60 ticks (1/32 note)
    #   71..160 BPM: 120 ticks (1/16 note)
    #   161..300 BPM: 240 ticks (1/8 note)
    "sustain_gap_ticks_by_bpm": [(70, 60), (160, 120), (300, 240)],
    "allow_forced_hopo": True,
    "allow_tremolo_lane_126": True,
    "allow_trill_lane_127": True,
}

EXPERT_CHARTING_RULES: dict[str, dict[str, Any]] = {
    "GUITAR": dict(
        _GUITAR_EXPERT_BASE_RULES,
        doc=(
            "Expert PART GUITAR authoring rules: single-part lead/rhythm focus, zero overlapping gems, "
            "identical chord start/end ticks, strict ban on G+O 3-note chords (G-R-O, G-Y-O, G-B-O), "
            "palm-mute & 8th/16th pickup collapse to lowest target chord fret, leading-16th HOPO discrete "
            "pitch bends, and BPM-scaled CAT sustain floors and tail release gaps."
        ),
    ),
    "BASS": {
        **_GUITAR_EXPERT_BASE_RULES,
        "track_names": ("PART BASS",),
        # Wrap each song section (verse/chorus/bridge or >=1-bar rest window) independently so octave shifts
        # never pin an entire chorus to Orange (4) or verse to Green (0), while locking pitch-to-lane inside each section.
        "section_independent_octave_wrapping": True,
        # Monophonic priority: ban phantom 2/3-note chords unless genuine double-stops exist; max 2 notes per chord.
        "monophonic_priority": True,
        "max_chord_notes": 2,
        "allowed_3note_chords": (),
        # Never stack an Open Note with colored frets (0..4).
        "forbid_open_note_chords": True,
        # Consecutive Open Notes without an intervening fretted note must ALWAYS be strummed (never HOPO'd).
        "forbid_consecutive_open_hopos": True,
        "doc": (
            "Expert PART BASS authoring rules: inherits PART GUITAR sustain/gap/overlap/GO-chord invariants, "
            "plus section-independent octave wrapping, monophonic priority (max_chord_notes=2 only for true "
            "double-stops), ban on Open+colored chords, and ban on consecutive Open Note HOPOs."
        ),
    },
    "DRUMS": {
        "track_names": ("PART DRUMS", "PART DRUMS_2X"),
        # MIDI 98 (Yellow), 99 (Blue), 100 (Green) default to Pro Cymbals; MIDI 110/111/112 required for Toms.
        "default_ybg_is_cymbal": True,
        "pro_tom_markers": {98: 110, 99: 111, 100: 112},
        # Right-handed sticking ergonomics: wrap 4-6 tom descending fills by sending left hand to Yellow first,
        # and keep crashes immediately following a Green Floor Tom fill on Green Cymbal (100).
        "forbid_arm_crossovers": True,
        # On 2-hand 16th hi-hat grooves, wrap in [mix 3 drums0d] ... [mix 3 drums0] with Red hats (97)
        # and Yellow snare (98) + Pro Yellow Tom marker (110) so Pro Drums un-flips snare/hat automatically.
        "disco_flip_16th_hats": True,
        "disco_flip_start_event": "[mix 3 drums0d]",
        "disco_flip_end_event": "[mix 3 drums0]",
        # Canonical RBN two-hand flam & double-crash pad assignments.
        "flam_mappings": {
            "snare": ("R", "Y_TOM"),
            "tom": [("Y_TOM", "B_TOM"), ("B_TOM", "G_TOM")],
            "double_crash": [("G_CYM", "Y_CYM"), ("G_CYM", "B_CYM")],
        },
        # Thin 16th double-kick streams on 1x PART DRUMS to 8ths or 3-of-4 bursts; keep full 16th/32nd double-bass in PART DRUMS_2X.
        "thin_1x_double_bass": True,
        # MIDI 120-124 fills must end on exact crash tick, never cross bar lines, never overlap/touch MIDI 116 Overdrive
        # or start OD on the fill crash, and never occur during MIDI 103 Drum Solos or before multi-bar rests.
        "fill_collision_guards": True,
        # Cap notes inside MIDI 126/127 roll lanes at 32nd notes (60 ticks); MIDI 126 must never span multiple pads.
        "roll_lane_max_subdivision_ticks": TICKS_32ND,
        "single_pad_only_on_roll_126": True,
        "max_simultaneous_hand_gems": 2,
        "doc": (
            "Expert PART DRUMS & PART DRUMS_2X authoring rules: default Y/B/G cymbals with exact-duration "
            "MIDI 110/111/112 Pro Tom markers, right-handed anti-crossover sticking & 4-6 tom fill wrapping, "
            "Disco Flip ([mix 3 drums0d]) on 2-hand 16th hi-hat grooves, RBN flam mappings, 1x vs. 2x double-bass "
            "separation, Fill/Overdrive/Solo/barline/rest collision guards, and 32nd-note (60t) roll-lane caps."
        ),
    },
    "KEYS_5LANE": {
        "track_names": ("PART KEYS",),
        # Never raw copy-paste from Pro Keys octave-fudged pitches; wrap progressions for 5 stationary fingers.
        "decouple_from_pro_keys": True,
        # Allow all 6 chord types on 5-Lane Keys including G-R-O (0,1,4), G-Y-O (0,2,4), and G-B-O (0,3,4).
        "allow_go_3note_chords": True,
        "allowed_3note_chords": ALL_LEGAL_KEYS_3NOTE_CHORDS,
        "max_chord_notes": 3,
        # Permit up to 3 simultaneous overlapping sustains for broken/arpeggiated chords (zero same-lane overlaps).
        "max_overlapping_sustains": 3,
        # BPM-scaled chord release gap (compensating for absence of sustain pedal on 5-lane highway);
        # quarter-note chords (<= 480 ticks) NEVER get sustain tails.
        "chord_release_gap_ticks_by_bpm": [
            (60, 120),
            (120, 240),
            (160, 360),
            (239, 480),
            (300, 720),
        ],
        "quarter_note_chord_sustain_allowed": False,
        # Forced HOPOs (101/102/89/90/77/78/65/66) and Tremolo lanes (126) are strictly forbidden on PART KEYS.
        "allow_forced_hopo": False,
        "allow_tremolo_lane_126": False,
        "allow_trill_lane_127": True,
        "doc": (
            "Expert PART KEYS (5-Lane Keys) authoring rules: decoupled from Pro Keys octave folding, "
            "all 6 chord types allowed (including G+O 3-note triads) with visual chord motion, up to 3 "
            "overlapping broken-chord sustains, BPM-scaled no-sustain-pedal chord release gaps (quarter-note "
            "chords never sustained), and strict ban on Forced HOPO markers."
        ),
    },
    "PRO_KEYS_25": {
        "track_names": (
            "PART REAL_KEYS_X",
            "PART REAL_KEYS_H",
            "PART REAL_KEYS_M",
            "PART REAL_KEYS_E",
        ),
        # Playable 25-key highway range: C2 (MIDI 48) through C4 (MIDI 72).
        "pitch_range": (48, 72),
        # Legal white-key-only 10-key viewport shift notes (prefer primary 0, 5, 9; mandatory shift at tick 0 on X/H/M/E).
        "valid_white_key_shifts": dict(PRO_KEYS_VALID_WHITE_KEY_SHIFTS),
        "primary_white_key_shifts": PRO_KEYS_PRIMARY_SHIFTS,
        "mandatory_initial_shift_tick": 0,
        "shift_lead_time_ticks": TICKS_BAR_4_4,
        "min_shift_stay_ticks": TICKS_BAR_4_4,
        "min_notes_to_justify_shift": 3,
        # Configurable flag allowing full right-hand transcription fidelity on REAL_KEYS_X for real piano gamepads,
        # while enforcing strict RBN 1-hand playability (<=4 notes, <=12st span, <=4 overlaps) when RBN validation is active.
        "expert_transcription_accuracy_mode": True,
        "rbn_max_chord_notes": 4,
        "rbn_max_chord_span_semitones": 12,
        "rbn_max_melodic_jump_semitones": 16,
        "rbn_max_overlapping_sustains": 4,
        # Solo (115), Glissando (126, leaving first note uncovered), 2-note Trill (127), and Overdrive (116 matching PART KEYS)
        # belong strictly in PART REAL_KEYS_X and must be stripped from H/M/E.
        "isolate_markers_to_expert": True,
        "expert_only_markers": (115, 116, 126, 127),
        "glissando_leave_first_note_uncovered": True,
        "overdrive_must_match_5lane_keys": True,
        "doc": (
            "Expert 25-Key Pro Keys (PART REAL_KEYS_X/H/M/E) authoring rules: MIDI 48..72 (C2..C4), "
            "white-key-only range shifts {0, 2, 4, 5, 7, 9} preferring {0, 5, 9} with mandatory tick-0 "
            "marker on all 4 tracks (~1-bar early lead-in, >=1-bar stay, never shifting for 1-2 isolated notes), "
            "configurable expert_transcription_accuracy_mode vs. strict RBN 1-hand playability (max 4 notes, "
            "12st octave span, 4 overlaps), and strict isolation of 115/116/126/127 markers to REAL_KEYS_X."
        ),
    },
}


# ==============================================================================
# 3. `DIFFICULTY_REDUCTION_PROFILES` (PER-INSTRUMENT EMHX REDUCTION MATRIX)
# ==============================================================================

DIFFICULTY_REDUCTION_PROFILES: dict[str, dict[str, dict[str, Any]]] = {
    "GUITAR_BASS": {
        "EXPERT": {
            "midi_pitch_range": (96, 100),
            "active_fret_count": 5,
            "allowed_fret_windows": ((0, 1, 2, 3, 4),),
            "core_rhythm_ticks": TICKS_16TH,
            "max_chord_notes_guitar": 3,
            "max_chord_notes_bass": 2,
            "allowed_chord_types_guitar": ("1-2", "1-3", "1-4", "1-5", "3-note-no-GO"),
            "allowed_chord_types_bass": ("1-2", "1-3"),
            "forbid_go_3note_chords": True,
            "allow_forced_hopo": True,
            "forced_hopo_pitches": (101, 102),
            "sustain_pullback_ticks": 0,
            "min_sustain_gap_ticks_by_bpm": [(70, 60), (160, 120), (300, 240)],
            "never_stretch_into_deleted_gaps": True,
            "enforce_lane_consistency": True,
        },
        "HARD": {
            "midi_pitch_range": (84, 88),
            "active_fret_count": 5,
            "allowed_fret_windows": ((0, 1, 2, 3), (1, 2, 3, 4), (0, 1, 2, 3, 4)),
            "wrap_8th_go_jump_to_gb_at_bpm": 130.0,
            "core_rhythm_ticks": TICKS_8TH,
            "fast_8th_thinning_bpm": 160.0,
            "fast_8th_drop_every_nth_per_half_bar": 4,
            "reduce_16th_triplets_drop_2nd_or_3rd": True,
            "linear_scale_rewrap_after_thinning": True,
            "max_chord_notes_guitar": 2,
            "max_chord_notes_bass": 1,
            "allowed_chord_types": ("1-2", "1-3", "1-4"),
            "forbidden_chord_types": ("1-5", "3-note"),
            "reduce_chord_to_chord_hopo_to_single_to_chord": True,
            "allow_forced_hopo": True,
            "forced_hopo_pitches": (89, 90),
            "sustain_pullback_ticks": 0,
            "min_sustain_gap_ticks_by_bpm": [(70, 120), (160, 120), (300, 240)],
            "never_stretch_into_deleted_gaps": True,
            "enforce_lane_consistency": True,
        },
        "MEDIUM": {
            "midi_pitch_range": (72, 76),
            "active_fret_count": 4,
            "allowed_fret_windows": ((0, 1, 2, 3), (1, 2, 3, 4)),
            "min_rest_before_window_shift_ticks": TICKS_HALF,
            "yarg_ld_range_shift_template": "[ld_range_shift 1 {pos} 4]",
            "core_rhythm_ticks": TICKS_QUARTER,
            "allow_contextual_slow_8ths": True,
            "reduce_triplets_to_downbeats": True,
            "linear_scale_rewrap_to_4_lanes": True,
            "max_chord_notes_guitar": 2,
            "max_chord_notes_bass": 1,
            "allowed_chord_types": ("1-2", "1-3"),
            "forbidden_chord_types": ("1-4", "1-5", "3-note"),
            "retain_hard_chords_below_bpm": 170.0,
            "allow_forced_hopo": False,
            "strip_forced_hopo_pitches": (77, 78),
            "sustain_pullback_ticks": TICKS_8TH,
            "min_sustain_gap_ticks": TICKS_QUARTER,
            "min_surviving_sustain_ticks": TICKS_DOTTED_8TH,
            "never_stretch_into_deleted_gaps": True,
            "enforce_lane_consistency": True,
            "lane_consistency_priority": LANE_CONSISTENCY_4TIER_PRIORITY,
        },
        "EASY": {
            "midi_pitch_range": (60, 64),
            "active_fret_count": 3,
            "allowed_fret_windows": ((0, 1, 2), (1, 2, 3), (2, 3, 4)),
            "min_rest_before_window_shift_ticks": TICKS_BAR_4_4,
            "yarg_ld_range_shift_template": "[ld_range_shift 0 {pos} 3]",
            "core_rhythm_ticks": TICKS_HALF,
            "max_chord_notes_guitar": 1,
            "max_chord_notes_bass": 1,
            "allowed_chord_types": (),
            "forbidden_chord_types": ("1-2", "1-3", "1-4", "1-5", "3-note"),
            "allow_forced_hopo": False,
            "strip_forced_hopo_pitches": (65, 66),
            "sustain_pullback_ticks": TICKS_DOTTED_8TH,
            "extra_pullback_from_medium_ticks": TICKS_16TH,
            "min_sustain_gap_ticks": TICKS_QUARTER,
            "min_surviving_sustain_ticks": TICKS_DOTTED_8TH,
            "never_stretch_into_deleted_gaps": True,
            "enforce_lane_consistency": True,
            "lane_consistency_priority": LANE_CONSISTENCY_4TIER_PRIORITY,
        },
    },
    "DRUMS": {
        "EXPERT": {
            "midi_pitch_range": (96, 100),
            "max_limbs": 4,
            "max_simultaneous_gems": 3,
            "max_simultaneous_hand_gems": 2,
            "allow_disco_flip": True,
            "allow_kicks_in_fills": True,
            "allow_16th_rolls": True,
        },
        "HARD": {
            "midi_pitch_range": (84, 88),
            "max_limbs": 4,
            "max_simultaneous_gems": 3,
            "continuous_rh_8th_max_bpm": 170.0,
            "unflip_disco_beats_to_yellow_8th_hats_and_red_snare": True,
            "kick_thinning_ratio_between_medium_and_expert": 0.50,
            "allow_kicks_in_fills": False,
            "consolidate_crashes_to_green": True,
            "allow_gy_double_crash_after_rest_ticks": TICKS_QUARTER,
            "collapse_pre_crash_ry_snare_flam_to_red": True,
            "max_16th_roll_bpm": 140.0,
            "max_16th_roll_beats": 2,
            "require_even_16th_roll_hits": True,
            "ghost_snare_drop_ratio": 0.50,
        },
        "MEDIUM": {
            "midi_pitch_range": (72, 76),
            "max_limbs": 3,
            "max_simultaneous_gems": 2,
            "forbid_3_limb_hits": True,
            "forbid_offbeat_kicks_or_snares_between_rh_gems": True,
            "continuous_rh_8th_max_bpm": 140.0,
            "quarter_only_kicks_above_bpm": 105.0,
            "single_kick_per_bar_at_or_above_bpm": 170.0,
            "pair_kicks_with_downbeat_crashes_only": True,
            "allow_kicks_in_fills": False,
            "post_crash_rh_recovery_delete_at_or_above_bpm": 120.0,
            "post_crash_rh_recovery_window_ticks": TICKS_8TH,
            "reduce_16th_fills_to_8ths_or_quarters": True,
            "reduce_triplets_to_quarters": True,
        },
        "EASY": {
            "midi_pitch_range": (60, 64),
            "max_limbs_per_section": 2,
            "quiet_section_limbs": ("KICK", "SNARE"),
            "loud_section_limbs": ("HAT_OR_CYMBAL", "SNARE"),
            "forbid_kick_paired_with_any_hand_gem": True,
            "max_simultaneous_gems_with_kick": 1,
            "single_kick_per_bar_at_or_above_bpm": 170.0,
            "single_crash_zero_kick_or_snare_underneath": True,
            "fill_subdivision_ticks": TICKS_QUARTER,
            "quiet_section_fill_pad": "Y_TOM",
        },
    },
    "KEYS_5LANE": {
        "EXPERT": {
            "midi_pitch_range": (96, 100),
            "active_lanes": (0, 1, 2, 3, 4),
            "active_fret_count": 5,
            "core_rhythm_ticks": TICKS_16TH,
            "max_chord_notes": 3,
            "allowed_chord_types": ("1-2", "1-3", "1-4", "1-5", "3-note-all-including-GO"),
            "allow_go_3note_chords": True,
            "max_overlapping_sustains": 3,
            "allow_forced_hopo": False,
            "chord_release_gap_ticks_by_bpm": [
                (60, 120),
                (120, 240),
                (160, 360),
                (239, 480),
                (300, 720),
            ],
        },
        "HARD": {
            "midi_pitch_range": (84, 88),
            "active_lanes": (0, 1, 2, 3, 4),
            "active_fret_count": 5,
            "core_rhythm_ticks": TICKS_8TH,
            "fast_8th_thinning_bpm": 160.0,
            "max_chord_notes": 3,
            "allowed_chord_types": ("1-2", "1-3", "1-4", "1-5", "3-note-all-including-GO"),
            "allow_go_3note_chords": True,
            "thin_dense_3note_runs_to_2note": True,
            "max_overlapping_sustains": 3,
            "allow_forced_hopo": False,
            "strip_forced_hopo_pitches": (89, 90),
            "chord_release_gap_ticks_by_bpm": [
                (60, 120),
                (120, 240),
                (160, 360),
                (239, 480),
                (300, 720),
            ],
        },
        "MEDIUM": {
            "midi_pitch_range": (72, 76),
            "active_lanes": (0, 1, 2, 3, 4),
            "active_fret_count": 5,
            "core_rhythm_ticks": TICKS_QUARTER,
            "max_chord_notes": 2,
            "allowed_chord_types": ("1-2", "1-3", "1-4", "1-5"),
            "forbidden_chord_types": ("3-note",),
            "single_notes_only_at_or_above_bpm": 160.0,
            "max_overlapping_sustains": 0,
            "rare_2note_overlap_min_spacing_ticks": TICKS_QUARTER,
            "allow_forced_hopo": False,
            "strip_forced_hopo_pitches": (77, 78),
            "sustain_pullback_ticks": TICKS_8TH,
            "min_sustain_gap_ticks": TICKS_QUARTER,
            "min_surviving_sustain_ticks": TICKS_QUARTER,
        },
        "EASY": {
            "midi_pitch_range": (60, 64),
            "active_lanes": (0, 1, 2, 3, 4),
            "active_fret_count": 5,
            "core_rhythm_ticks": TICKS_HALF,
            "max_chord_notes": 1,
            "allowed_chord_types": (),
            "forbidden_chord_types": ("1-2", "1-3", "1-4", "1-5", "3-note"),
            "max_overlapping_sustains": 0,
            "allow_forced_hopo": False,
            "strip_forced_hopo_pitches": (65, 66),
            "min_sustain_gap_ticks": TICKS_QUARTER,
            "min_surviving_sustain_ticks": TICKS_QUARTER,
        },
    },
    "PRO_KEYS_25": {
        "EXPERT": {
            "track_name": "PART REAL_KEYS_X",
            "pitch_range": (48, 72),
            "min_note_spacing_ticks": TICKS_16TH,
            "max_chord_notes": 4,
            "max_chord_span_semitones": 12,
            "max_melodic_jump_semitones": 16,
            "max_overlapping_sustains": 4,
            "allow_mid_song_lane_shifts": True,
            "valid_white_key_shifts": tuple(PRO_KEYS_VALID_WHITE_KEY_SHIFTS.keys()),
            "allow_expert_markers": True,
            "allowed_markers": (115, 116, 126, 127),
            "single_sustain_gap_ticks": TICKS_16TH,
            "chord_sustain_gap_ticks": TICKS_8TH,
        },
        "HARD": {
            "track_name": "PART REAL_KEYS_H",
            "pitch_range": (48, 72),
            "strip_16ths_grace_and_lh_helpers": True,
            "min_note_spacing_ticks": TICKS_8TH,
            "max_chord_notes": 3,
            "max_chord_span_semitones": 11,
            "max_melodic_jump_semitones": 11,
            "large_jump_double_rest_threshold_semitones": 7,
            "max_overlapping_sustains": 3,
            "allow_mid_song_lane_shifts": True,
            "prune_unnecessary_lane_shifts": True,
            "valid_white_key_shifts": tuple(PRO_KEYS_VALID_WHITE_KEY_SHIFTS.keys()),
            "allow_expert_markers": False,
            "strip_markers": (115, 116, 126, 127),
            "single_sustain_gap_ticks": TICKS_16TH,
            "chord_sustain_gap_ticks": TICKS_8TH,
        },
        "MEDIUM": {
            "track_name": "PART REAL_KEYS_M",
            "pitch_range": (48, 72),
            "min_note_spacing_ticks": TICKS_QUARTER,
            "max_chord_notes": 2,
            "max_chord_span_semitones": 9,
            "max_melodic_jump_semitones": 9,
            "max_overlapping_sustains": 0,
            "allow_mid_song_lane_shifts": False,
            "max_lane_shifts": 1,
            "static_single_10_white_key_window": True,
            "valid_white_key_shifts": tuple(PRO_KEYS_VALID_WHITE_KEY_SHIFTS.keys()),
            "allow_expert_markers": False,
            "strip_markers": (115, 116, 126, 127),
            "sustain_gap_ticks": TICKS_QUARTER,
            "min_surviving_sustain_ticks": TICKS_DOTTED_8TH,
        },
        "EASY": {
            "track_name": "PART REAL_KEYS_E",
            "pitch_range": (48, 72),
            "min_note_spacing_ticks": TICKS_HALF,
            "max_chord_notes": 1,
            "max_chord_span_semitones": 0,
            "max_melodic_jump_semitones": 7,
            "max_overlapping_sustains": 0,
            "allow_mid_song_lane_shifts": False,
            "max_lane_shifts": 1,
            "static_single_10_white_key_window": True,
            "must_match_medium_static_window": True,
            "valid_white_key_shifts": tuple(PRO_KEYS_VALID_WHITE_KEY_SHIFTS.keys()),
            "allow_expert_markers": False,
            "strip_markers": (115, 116, 126, 127),
            "sustain_gap_ticks": TICKS_QUARTER,
            "min_surviving_sustain_ticks": TICKS_DOTTED_8TH,
        },
    },
}


# ==============================================================================
# 4. PURE DETERMINISTIC RULE LOOKUP & VALIDATION HELPERS
# ==============================================================================

def _lookup_bpm_step_table(bpm: float, table: list[tuple[float, int]]) -> int:
    """Resolve `(max_bpm_inclusive, ticks)` from an ascending BPM step table."""
    b_val = float(bpm if bpm and bpm > 0 else 120.0)
    for max_b, ticks_val in table:
        if b_val <= float(max_b):
            return int(ticks_val)
    return int(table[-1][1])


def get_guitar_sustain_min_ticks(bpm: float, instrument: str = "GUITAR") -> int:
    """
    Return the post-gap 'Reasonable to Whammy' minimum sustain duration (ticks)
    from `EXPERT_CHARTING_RULES[instrument]["sustain_min_ticks_by_bpm"]`.
    """
    key = "BASS" if str(instrument).upper() == "BASS" else "GUITAR"
    return _lookup_bpm_step_table(bpm, EXPERT_CHARTING_RULES[key]["sustain_min_ticks_by_bpm"])


def get_guitar_sustain_gap_ticks(
    bpm: float,
    difficulty: str = "EXPERT",
    instrument: str = "GUITAR",
) -> int:
    """
    Return the mandatory CAT/RBN pre-onset sustain tail gap (ticks) for Guitar/Bass
    across `EXPERT`, `HARD`, `MEDIUM`, and `EASY`.
    """
    diff_key = str(difficulty).strip().upper()
    prof = DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"].get(diff_key)
    if prof and "min_sustain_gap_ticks" in prof:
        return int(prof["min_sustain_gap_ticks"])
    if prof and "min_sustain_gap_ticks_by_bpm" in prof:
        return _lookup_bpm_step_table(bpm, prof["min_sustain_gap_ticks_by_bpm"])
    key = "BASS" if str(instrument).upper() == "BASS" else "GUITAR"
    return _lookup_bpm_step_table(bpm, EXPERT_CHARTING_RULES[key]["sustain_gap_ticks_by_bpm"])


def get_keys_chord_release_gap_ticks(bpm: float, difficulty: str = "EXPERT") -> int:
    """
    Return the BPM-scaled no-sustain-pedal chord release gap (ticks) for 5-Lane `PART KEYS`
    (`[(60, 120), (120, 240), (160, 360), (239, 480), (300, 720)]` on Expert/Hard; >= 480 on Medium/Easy).
    """
    diff_key = str(difficulty).strip().upper()
    prof = DIFFICULTY_REDUCTION_PROFILES["KEYS_5LANE"].get(diff_key, {})
    if "min_sustain_gap_ticks" in prof:
        return max(
            int(prof["min_sustain_gap_ticks"]),
            _lookup_bpm_step_table(bpm, EXPERT_CHARTING_RULES["KEYS_5LANE"]["chord_release_gap_ticks_by_bpm"]),
        )
    table = prof.get(
        "chord_release_gap_ticks_by_bpm",
        EXPERT_CHARTING_RULES["KEYS_5LANE"]["chord_release_gap_ticks_by_bpm"],
    )
    return _lookup_bpm_step_table(bpm, table)


def classify_5lane_chord_type(lanes: list[int] | tuple[int, ...]) -> str:
    """
    Classify a 5-lane gem set (`0..4`) into canonical RBN chord categories:
      - `"single"` (1 note)
      - `"1-2"`, `"1-3"`, `"1-4"`, `"1-5"` (2-note dyads by outer fret span)
      - `"3-note-GO"` (3-note triad containing both Green 0 and Orange 4)
      - `"3-note"` (standard 3-note triad without both Green and Orange)
      - `"4+-illegal"` (4 or 5 simultaneous 5-lane gems — illegal across all instruments)
    """
    uniq = sorted(set(int(x) for x in lanes))
    n = len(uniq)
    if n <= 1:
        return "single"
    if n == 2:
        span = uniq[-1] - uniq[0]
        if span == 1:
            return "1-2"
        if span == 2:
            return "1-3"
        if span == 3:
            return "1-4"
        return "1-5"
    if n == 3:
        if uniq[0] == 0 and uniq[-1] == 4:
            return "3-note-GO"
        return "3-note"
    return "4+-illegal"


def is_legal_5lane_chord(
    track_or_instrument: str,
    difficulty: str,
    lanes: list[int] | tuple[int, ...],
) -> bool:
    """
    Validate whether `lanes` (`0..4`) is a legal 5-lane chord for the given instrument
    (`PART GUITAR`, `PART BASS`, `PART KEYS`) and difficulty (`EXPERT`, `HARD`, `MEDIUM`, `EASY`).
    """
    uniq = sorted(set(int(x) for x in lanes))
    if any(x < 0 or x > 4 for x in uniq):
        return False
    n = len(uniq)
    if n <= 1:
        return True
    if n >= 4:
        return False

    inst = str(track_or_instrument).strip().upper()
    diff = str(difficulty).strip().upper()
    ctype = classify_5lane_chord_type(uniq)

    if "KEY" in inst:
        if diff in ("EXPERT", "HARD"):
            return ctype in ("1-2", "1-3", "1-4", "1-5", "3-note", "3-note-GO")
        if diff == "MEDIUM":
            return ctype in ("1-2", "1-3", "1-4", "1-5")
        if diff == "EASY":
            return False
        return False

    if "BASS" in inst:
        if diff == "EXPERT":
            return n <= int(EXPERT_CHARTING_RULES["BASS"]["max_chord_notes"]) and ctype in (
                "1-2",
                "1-3",
            )
        return False

    # Default: PART GUITAR
    if diff == "EXPERT":
        return ctype in ("1-2", "1-3", "1-4", "1-5", "3-note")
    if diff == "HARD":
        return ctype in ("1-2", "1-3", "1-4")
    if diff == "MEDIUM":
        return ctype in ("1-2", "1-3")
    return False


# ==============================================================================
# 7. PER-INSTRUMENT DIFFICULTY DIALS (`1..10`, DEFAULT `5` = EXACT BASELINE)
# ==============================================================================

MIN_DIAL: int = 1
MAX_DIAL: int = 10
DEFAULT_INSTRUMENT_DIAL: int = 5


def clamp_instrument_dial(val: int | float | None) -> int:
    """
    Clamp an instrument difficulty dial into `[1..10]`, defaulting `None` to `5`.
    """
    if val is None:
        return DEFAULT_INSTRUMENT_DIAL
    d = int(round(float(val)))
    if d < MIN_DIAL:
        return MIN_DIAL
    if d > MAX_DIAL:
        return MAX_DIAL
    return d


def _lerp_dial(d: int, v1: float, v5: float, v10: float) -> float:
    """
    Piecewise linear interpolation across `1..5` and `5..10`, returning `v5`
    verbatim (zero arithmetic) when `d == 5`.
    """
    if d == DEFAULT_INSTRUMENT_DIAL:
        return float(v5)
    if d < DEFAULT_INSTRUMENT_DIAL:
        t = float(d - MIN_DIAL) / float(DEFAULT_INSTRUMENT_DIAL - MIN_DIAL)
        return round(float(v1) + t * (float(v5) - float(v1)), 6)
    t = float(d - DEFAULT_INSTRUMENT_DIAL) / float(MAX_DIAL - DEFAULT_INSTRUMENT_DIAL)
    return round(float(v5) + t * (float(v10) - float(v5)), 6)


def resolve_instrument_dial_params(instrument: str, dial: int = DEFAULT_INSTRUMENT_DIAL) -> dict[str, Any]:
    """
    Deterministically map per-instrument difficulty `dial` (`1..10`, where `5`
    returns the exact `v5.5.5` baseline parameters bit-for-bit) to Expert
    transcription density/polyphony and EMHX reduction retention parameters.

    Supported instruments:
      - `"GUITAR"` (`PART GUITAR` / `--guitar-dial`)
      - `"BASS"` (`PART BASS` / `--bass-dial`)
      - `"DRUMS"` (`PART DRUMS`, `PART DRUMS_2X` / `--drums-dial`)
      - `"KEYS_5LANE"` (`PART KEYS` / `--keys-dial`)
      - `"PRO_KEYS_25"` (`PART REAL_KEYS_X/H/M/E` / `--pro-keys-dial`)
    """
    d = clamp_instrument_dial(dial)
    raw_inst = str(instrument).strip().upper()
    if raw_inst in ("GUITAR", "PART GUITAR"):
        key = "GUITAR"
    elif raw_inst in ("BASS", "PART BASS"):
        key = "BASS"
    elif raw_inst in ("DRUMS", "PART DRUMS", "PART DRUMS_2X", "DRUMS_1X", "DRUMS_2X"):
        key = "DRUMS"
    elif raw_inst in ("KEYS_5LANE", "PART KEYS", "KEYS"):
        key = "KEYS_5LANE"
    elif raw_inst in (
        "PRO_KEYS_25",
        "PRO_KEYS",
        "PART REAL_KEYS",
        "PART REAL_KEYS_X",
        "PART REAL_KEYS_H",
        "PART REAL_KEYS_M",
        "PART REAL_KEYS_E",
    ):
        key = "PRO_KEYS_25"
    else:
        raise ValueError(f"Unknown instrument for dial resolution: {instrument!r}")

    if key == "GUITAR":
        return {
            "dial": d,
            "nps_scale": _lerp_dial(d, 0.72, 1.0, 1.35),
            "cqt_chord_thresh": _lerp_dial(d, 0.86, 0.74, 0.64),
            "allow_triads": bool(d >= 4),
            "triad_cooldown_ticks": 3840 if d <= 4 else (1920 if d <= 7 else 960),
            "triad_beat_mod": 1920 if d <= 7 else 960,
            "hard_8th_thin_bpm": _lerp_dial(d, 136.0, 160.0, 190.0),
            "hard_max_ratio": _lerp_dial(d, 0.74, 0.84, 0.92),
            "med_max_ratio": _lerp_dial(d, 0.62, 0.75, 0.84),
            "easy_max_ratio": _lerp_dial(d, 0.35, 0.45, 0.52),
        }

    if key == "BASS":
        if d <= 2:
            max_chord_share = 0.0
        elif d <= 4:
            max_chord_share = 0.12
        elif d == 5:
            max_chord_share = 0.25
        else:
            max_chord_share = _lerp_dial(d, 0.0, 0.25, 0.40)
        return {
            "dial": d,
            "nps_scale": _lerp_dial(d, 0.75, 1.0, 1.30),
            "max_chord_share": max_chord_share,
            "chord_cooldown_bars": 3 if d <= 4 else (2 if d <= 7 else 1),
            "repluck_ratio_thresh": _lerp_dial(d, 1.65, 1.35, 1.18),
            "flurry_sub_rms_ratio": _lerp_dial(d, 0.75, 0.55, 0.38),
            "flurry_reattack_ratio": _lerp_dial(d, 1.45, 1.25, 1.12),
            "hard_8th_thin_bpm": _lerp_dial(d, 136.0, 160.0, 190.0),
            "hard_max_ratio": _lerp_dial(d, 0.74, 0.84, 0.92),
            "med_max_ratio": _lerp_dial(d, 0.62, 0.75, 0.84),
            "easy_max_ratio": _lerp_dial(d, 0.35, 0.45, 0.52),
        }

    if key == "DRUMS":
        return {
            "dial": d,
            "groove_ghost_snare_ratio": _lerp_dial(d, 0.68, 0.48, 0.28),
            "fill_ghost_snare_ratio": _lerp_dial(d, 0.42, 0.28, 0.18),
            "off16_cym_ratio": _lerp_dial(d, 0.96, 0.82, 0.62),
            "kick_16th_collapse_bpm": _lerp_dial(d, 80.0, 105.0, 135.0),
            "kick_8th_chain_thin_bpm": _lerp_dial(d, 105.0, 130.0, 165.0),
            "kick_max_8th_chain": 1 if d <= 2 else (2 if d <= 7 else 3),
            "hard_rh_8th_max_bpm": _lerp_dial(d, 150.0, 170.0, 190.0),
            "med_rh_8th_max_bpm": _lerp_dial(d, 120.0, 140.0, 160.0),
            "hard_ghost_drop_ratio": _lerp_dial(d, 0.80, 0.50, 0.20),
        }

    if key == "KEYS_5LANE":
        if d <= 2:
            cqt_max_triads = 0
        elif d == 3:
            cqt_max_triads = 2
        elif d == 4:
            cqt_max_triads = 3
        elif d == 5:
            cqt_max_triads = 5
        else:
            cqt_max_triads = int(round(_lerp_dial(d, 0.0, 5.0, 14.0)))
        return {
            "dial": d,
            "nps_scale": _lerp_dial(d, 0.75, 1.0, 1.30),
            "allow_5lane_triads": bool(d >= 3),
            "cqt_max_chord_ratio": _lerp_dial(d, 0.06, 0.14, 0.28),
            "cqt_max_triads": cqt_max_triads,
            "tk_min_dyad_ms": _lerp_dial(d, 300.0, 220.0, 150.0),
            "tk_min_triad_ms": _lerp_dial(d, 480.0, 350.0, 220.0),
            "tk_triad_cooldown_ticks": 1920 if d <= 3 else (960 if d <= 7 else 480),
            "tk_triad_beat_mod": 480,
            "hard_8th_thin_bpm": _lerp_dial(d, 136.0, 160.0, 190.0),
        }

    # PRO_KEYS_25
    if d <= 2:
        return {
            "dial": d,
            "rbn_strict_expert": True,
            "expert_max_notes": 2,
            "expert_max_span_st": 9,
            "hard_max_notes": 2,
            "med_max_notes": 1,
        }
    if d <= 4:
        return {
            "dial": d,
            "rbn_strict_expert": True,
            "expert_max_notes": 3,
            "expert_max_span_st": 11,
            "hard_max_notes": 3,
            "med_max_notes": 2,
        }
    if d <= 7:
        return {
            "dial": d,
            "rbn_strict_expert": True,
            "expert_max_notes": 4,
            "expert_max_span_st": 12,
            "hard_max_notes": 3,
            "med_max_notes": 2,
        }
    return {
        "dial": d,
        "rbn_strict_expert": False,
        "expert_max_notes": 6,
        "expert_max_span_st": 16,
        "hard_max_notes": 3,
        "med_max_notes": 2,
    }


# ==============================================================================
# 5. UI-READY `SongChartJob` CONFIGURATION DATACLASS
# ==============================================================================


def _default_job_dials() -> dict[str, int]:
    return {
        "GUITAR": 5,
        "BASS": 5,
        "DRUMS": 5,
        "KEYS_5LANE": 5,
        "PRO_KEYS_25": 5,
    }


def _coerce_bool_hint(val: Any, default: bool) -> bool:
    """Safely parse boolean hint values including string literals like `'false'`/`'0'`."""
    if val is None:
        return bool(default)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off", ""):
        return False
    return bool(default)


@dataclass
class SongChartJob:
    """
    Canonical UI-ready and CLI-ready configuration object for a single song charting job.
    Shared across `fetch_instruments.py`, `chart_hints.json`, `autocharter.py`, `7br.py`, and GUI layers.
    """

    song_path: str = ""
    song_id: str = ""
    tag: str = PIPELINE_VERSION
    target: str = DEFAULT_OUTPUT_TARGET
    profile: str = "auto"
    genre: str = "auto"
    guitar_voice: str = "auto"
    drums: bool | str = "auto"
    guitar: bool | str = "auto"
    bass: bool | str = "auto"
    keys: bool | str = "auto"
    vocals: bool | str = "auto"
    guitar_merge_other: bool = False
    synth_to_guitar: bool = False
    lyrics_guard: str = "default"
    dials: dict = field(default_factory=_default_job_dials)
    explicit_dials: dict[str, int] = field(default_factory=dict)
    auto_polish: bool = True
    auto_dial: bool = True
    keep_versions: int = 2
    orchestral_drums: bool = False
    choral_harmonies: bool = False
    ensemble_mode: bool = False
    group_play_drums: bool = False
    split_stereo_stems: bool = False
    version_suffix: str = ""

    def __post_init__(self) -> None:
        self.target = normalize_output_target(self.target)
        self.genre = normalize_genre(self.genre)
        self.guitar_voice = normalize_guitar_voice(self.guitar_voice)
        base_dials = _default_job_dials()
        alias_map = {
            "KEYS": "KEYS_5LANE",
            "PART KEYS": "KEYS_5LANE",
            "PRO_KEYS": "PRO_KEYS_25",
            "REAL_KEYS": "PRO_KEYS_25",
        }
        if isinstance(self.dials, dict):
            for k, v in self.dials.items():
                k_up = alias_map.get(str(k).strip().upper(), str(k).strip().upper())
                if k_up in base_dials:
                    base_dials[k_up] = clamp_instrument_dial(v)
        clean_explicit: dict[str, int] = {}
        if isinstance(self.explicit_dials, dict):
            for k, v in self.explicit_dials.items():
                if v is None:
                    continue
                k_up = alias_map.get(str(k).strip().upper(), str(k).strip().upper())
                if k_up in base_dials:
                    clamped_v = clamp_instrument_dial(v)
                    clean_explicit[k_up] = clamped_v
                    base_dials[k_up] = clamped_v
        self.dials = base_dials
        self.explicit_dials = clean_explicit
        self.keep_versions = max(1, int(self.keep_versions))
        self.version_suffix = str(self.version_suffix or "").strip()

    def to_dict(self) -> dict[str, Any]:
        """Serialize `SongChartJob` to a plain JSON-serializable dictionary."""
        return {
            "song_path": str(self.song_path),
            "song_id": str(self.song_id),
            "tag": str(self.tag),
            "target": str(self.target),
            "profile": str(self.profile),
            "genre": str(self.genre),
            "guitar_voice": str(self.guitar_voice),
            "drums": self.drums,
            "guitar": self.guitar,
            "bass": self.bass,
            "keys": self.keys,
            "vocals": self.vocals,
            "guitar_merge_other": bool(self.guitar_merge_other),
            "synth_to_guitar": bool(self.synth_to_guitar),
            "lyrics_guard": str(self.lyrics_guard),
            "dials": dict(self.dials),
            "explicit_dials": dict(self.explicit_dials),
            "auto_polish": bool(self.auto_polish),
            "auto_dial": bool(self.auto_dial),
            "keep_versions": int(self.keep_versions),
            "orchestral_drums": bool(self.orchestral_drums),
            "choral_harmonies": bool(self.choral_harmonies),
            "ensemble_mode": bool(self.ensemble_mode),
            "group_play_drums": bool(self.group_play_drums),
            "split_stereo_stems": bool(self.split_stereo_stems),
            "version_suffix": str(self.version_suffix),
        }

    @classmethod
    def from_chart_hints(
        cls,
        song_id: str,
        hints_dict: dict[str, Any] | None = None,
        song_path: str = "",
    ) -> SongChartJob:
        """
        Deserialize a `SongChartJob` from a `chart_hints.json` song entry (or `.to_dict()` payload).
        """
        raw = dict(hints_dict or {})
        resolved_path = str(song_path or raw.get("song_path", "") or "")
        resolved_id = str(song_id or raw.get("song_id", "") or "")
        tag = str(raw.get("tag", PIPELINE_VERSION) or PIPELINE_VERSION)
        target = normalize_output_target(raw.get("target", DEFAULT_OUTPUT_TARGET))
        profile = str(raw.get("profile", "auto") or "auto")
        genre = normalize_genre(raw.get("genre", "auto"))
        guitar_voice = normalize_guitar_voice(raw.get("guitar_voice", "auto"))

        drums_raw = raw.get("drums", "auto")
        if drums_raw is False or (
            isinstance(drums_raw, str) and drums_raw.strip().lower() in ("false", "disabled", "off", "no")
        ):
            drums_val: bool | str = False
        elif drums_raw is True or (isinstance(drums_raw, str) and drums_raw.strip().lower() in ("true", "on", "yes")):
            drums_val = True
        else:
            drums_val = drums_raw

        guitar_raw = raw.get("guitar", "auto")
        if guitar_raw is False or (
            isinstance(guitar_raw, str) and guitar_raw.strip().lower() in ("false", "disabled", "off", "no")
        ):
            guitar_val: bool | str = False
        elif guitar_raw is True or (isinstance(guitar_raw, str) and guitar_raw.strip().lower() in ("true", "on", "yes")):
            guitar_val = True
        else:
            guitar_val = "auto"

        bass_raw = raw.get("bass", "auto")
        if bass_raw is True or (isinstance(bass_raw, str) and bass_raw.strip().lower() in ("true", "on", "yes")):
            bass_val: bool | str = "standard"
        elif bass_raw is False or (
            isinstance(bass_raw, str) and bass_raw.strip().lower() in ("false", "disabled", "off", "no")
        ):
            bass_val = False
        else:
            bass_val = bass_raw

        keys_raw = raw.get("keys", "auto")
        if keys_raw is False or (
            isinstance(keys_raw, str) and keys_raw.strip().lower() in ("false", "disabled", "off", "no")
        ):
            keys_val: bool | str = "disabled"
        elif keys_raw is True or (isinstance(keys_raw, str) and keys_raw.strip().lower() in ("true", "on", "yes")):
            keys_val = "standard"
        else:
            keys_val = keys_raw

        vocals_raw = raw.get("vocals", "auto")
        if vocals_raw is False or (
            isinstance(vocals_raw, str) and vocals_raw.strip().lower() in ("false", "disabled", "off", "no")
        ):
            vocals_val: bool | str = False
        elif vocals_raw is True or (isinstance(vocals_raw, str) and vocals_raw.strip().lower() in ("true", "on", "yes")):
            vocals_val = True
        else:
            vocals_val = vocals_raw

        has_base_dial = raw.get("dial") is not None
        base_dial = clamp_instrument_dial(raw.get("dial", DEFAULT_INSTRUMENT_DIAL))
        raw_dials_in = raw.get("dials") if isinstance(raw.get("dials"), dict) else {}
        dial_alias_map = {
            "GUITAR": ("GUITAR", "guitar", "guitar_dial"),
            "BASS": ("BASS", "bass", "bass_dial"),
            "DRUMS": ("DRUMS", "drums", "drums_dial"),
            "KEYS_5LANE": ("KEYS_5LANE", "keys_5lane", "keys", "keys_dial"),
            "PRO_KEYS_25": ("PRO_KEYS_25", "pro_keys_25", "pro_keys", "pro_keys_dial"),
        }
        flat_dial_keys = {
            "GUITAR": "guitar_dial",
            "BASS": "bass_dial",
            "DRUMS": "drums_dial",
            "KEYS_5LANE": "keys_dial",
            "PRO_KEYS_25": "pro_keys_dial",
        }
        has_explicit_dials_dict = isinstance(raw.get("explicit_dials"), dict)
        raw_exp_in = raw.get("explicit_dials") if has_explicit_dials_dict else {}
        dials: dict[str, int] = {}
        explicit_dials: dict[str, int] = {}
        for canon_k, aliases in dial_alias_map.items():
            picked_val = None
            from_explicit = False
            for ak in aliases:
                if ak in raw_exp_in and raw_exp_in[ak] is not None:
                    picked_val = raw_exp_in[ak]
                    from_explicit = True
                    break
            if picked_val is None:
                for ak in aliases:
                    if ak in raw_dials_in and raw_dials_in[ak] is not None:
                        picked_val = raw_dials_in[ak]
                        if (not has_explicit_dials_dict) and clamp_instrument_dial(picked_val) != DEFAULT_INSTRUMENT_DIAL:
                            from_explicit = True
                        break
            flat_k = flat_dial_keys[canon_k]
            if picked_val is None and raw.get(flat_k) is not None:
                picked_val = raw.get(flat_k)
                from_explicit = True
            if picked_val is None and has_base_dial:
                picked_val = base_dial
                from_explicit = True
            clamped_v = clamp_instrument_dial(picked_val if picked_val is not None else base_dial)
            dials[canon_k] = clamped_v
            if from_explicit:
                explicit_dials[canon_k] = clamped_v

        return cls(
            song_path=resolved_path,
            song_id=resolved_id,
            tag=tag,
            target=target,
            profile=profile,
            genre=genre,
            guitar_voice=guitar_voice,
            drums=drums_val,
            guitar=guitar_val,
            bass=bass_val,
            keys=keys_val,
            vocals=vocals_val,
            guitar_merge_other=_coerce_bool_hint(raw.get("guitar_merge_other"), False),
            synth_to_guitar=_coerce_bool_hint(raw.get("synth_to_guitar"), False),
            lyrics_guard=str(raw.get("lyrics_guard", "default") or "default"),
            dials=dials,
            explicit_dials=explicit_dials,
            auto_polish=_coerce_bool_hint(raw.get("auto_polish"), True),
            auto_dial=_coerce_bool_hint(raw.get("auto_dial"), True),
            keep_versions=int(raw.get("keep_versions", 2)),
            orchestral_drums=_coerce_bool_hint(raw.get("orchestral_drums"), False),
            choral_harmonies=_coerce_bool_hint(raw.get("choral_harmonies"), False),
            ensemble_mode=_coerce_bool_hint(raw.get("ensemble_mode"), False),
            group_play_drums=_coerce_bool_hint(
                raw.get("group_play_drums"), _coerce_bool_hint(raw.get("ensemble_mode"), False)
            ),
            split_stereo_stems=_coerce_bool_hint(raw.get("split_stereo_stems"), False),
            version_suffix=str(raw.get("version_suffix", "") or "").strip(),
        )

    def to_chart_hints_entry(self) -> dict[str, Any]:
        """
        Convert this `SongChartJob` into a canonical `chart_hints.json` entry dictionary.
        """
        entry: dict[str, Any] = {
            "profile": str(self.profile or "auto"),
            "target": str(self.target or DEFAULT_OUTPUT_TARGET),
            "guitar_merge_other": bool(self.guitar_merge_other),
            "synth_to_guitar": bool(self.synth_to_guitar),
            "lyrics_guard": str(self.lyrics_guard or "default"),
            "auto_polish": bool(self.auto_polish),
            "auto_dial": bool(self.auto_dial),
        }
        if self.guitar != "auto":
            g_is_false = self.guitar in (False, "disabled") or (
                isinstance(self.guitar, str) and self.guitar.strip().lower() in ("false", "disabled", "off", "no")
            )
            entry["guitar"] = False if g_is_false else True
        exp_d = self.explicit_dials or {}
        for canon_k, flat_k in (
            ("GUITAR", "guitar_dial"),
            ("BASS", "bass_dial"),
            ("DRUMS", "drums_dial"),
            ("KEYS_5LANE", "keys_dial"),
            ("PRO_KEYS_25", "pro_keys_dial"),
        ):
            if canon_k in exp_d:
                entry[flat_k] = clamp_instrument_dial(exp_d[canon_k])
        if self.genre != "auto":
            entry["genre"] = str(self.genre)
        if self.guitar_voice != "auto":
            entry["guitar_voice"] = str(self.guitar_voice)
        if self.drums != "auto":
            d_is_false = self.drums in (False, "disabled") or (
                isinstance(self.drums, str) and self.drums.strip().lower() in ("false", "disabled", "off", "no")
            )
            entry["drums"] = False if d_is_false else bool(self.drums)
        if self.bass != "auto":
            b_is_false = self.bass in (False, "disabled") or (
                isinstance(self.bass, str) and self.bass.strip().lower() in ("false", "disabled", "off", "no")
            )
            entry["bass"] = False if b_is_false else str(self.bass)
        if self.keys != "auto":
            k_is_false = self.keys in (False, "disabled") or (
                isinstance(self.keys, str) and self.keys.strip().lower() in ("false", "disabled", "off", "no")
            )
            entry["keys"] = False if k_is_false else str(self.keys)
        if self.vocals != "auto":
            v_is_false = self.vocals in (False, "disabled") or (
                isinstance(self.vocals, str) and self.vocals.strip().lower() in ("false", "disabled", "off", "no")
            )
            entry["vocals"] = False if v_is_false else bool(self.vocals)
        if self.orchestral_drums:
            entry["orchestral_drums"] = True
        if self.choral_harmonies:
            entry["choral_harmonies"] = True
        if self.ensemble_mode:
            entry["ensemble_mode"] = True
        if self.group_play_drums:
            entry["group_play_drums"] = True
        if self.split_stereo_stems:
            entry["split_stereo_stems"] = True
        return entry

