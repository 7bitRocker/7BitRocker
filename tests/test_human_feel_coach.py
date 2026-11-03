"""
Unit & Integration Tests for `human_feel_coach.py` (Diagnostics + Closed-Loop Auto-Polish + Scoreboards).
"""

import ast
import os
import sys
import tempfile

import mido
import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import auditor
import autocharter
import human_feel_coach as hfc
import package_song
import scoreboard_reporter
from charting_rules_and_profiles import (
    PIPELINE_VERSION,
    SongChartJob,
    is_legal_5lane_chord,
)


def test_acyclic_13_module_import_graph():
    """Verify `human_feel_coach.py`, `scoreboard_reporter.py`, `7br.py`, and all core modules form a strictly acyclic DAG (0 cycles)."""
    core_modules = [
        "charting_rules_and_profiles",
        "human_feel_coach",
        "difficulty_reducer",
        "tempo_and_drums",
        "guitar_charter",
        "bass_charter",
        "keys_and_synths",
        "guitar_and_bass",
        "fetch_lyrics",
        "fetch_instruments",
        "vocals_and_harmonies",
        "package_song",
        "scoreboard_reporter",
        "auditor",
        "autocharter",
        "7br",
    ]
    mod_set = set(core_modules)
    adj: dict[str, set[str]] = {m: set() for m in core_modules}

    for mod_name in core_modules:
        py_path = os.path.join(ROOT_DIR, f"{mod_name}.py")
        assert os.path.isfile(py_path), f"Missing module {py_path}"
        with open(py_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=py_path)
        nodes_to_scan = ast.walk(tree) if mod_name == "human_feel_coach" else tree.body
        for node in nodes_to_scan:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in mod_set and top != mod_name:
                        adj[mod_name].add(top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in mod_set and top != mod_name:
                    adj[mod_name].add(top)

    # Specifically verify `human_feel_coach` only imports leaf `charting_rules_and_profiles` among repo modules
    assert adj["human_feel_coach"] <= {"charting_rules_and_profiles"}

    visited: dict[str, int] = {}

    def _has_cycle(u: str) -> bool:
        visited[u] = 1
        for v in adj.get(u, ()):
            st = visited.get(v, 0)
            if st == 1:
                return True
            if st == 0 and _has_cycle(v):
                return True
        visited[u] = 2
        return False

    for m in core_modules:
        if visited.get(m, 0) == 0:
            assert not _has_cycle(m), f"Import cycle detected starting from {m}"


def test_lock_repeating_riffs_snaps_drifted_window_and_respects_chord_legality():
    """
    Feed two 4-bar (`7680`-tick) windows (`>= 8` onsets) with identical relative onset ticks
    and identical pitch contours where Window B has 2 drifted lanes (`[3]->[4]` and `[2]->[3]`).
    Verify `lock_repeating_riffs()` snaps Window B to Window A's lower-strain canonical lanes.
    """
    rel_ticks = [0, 480, 960, 1440, 1920, 2400, 2880, 3360]
    pitches = [60, 62, 64, 65, 60, 62, 64, 65]
    win_a_lanes = [[0], [1], [2], [3], [0], [1], [2], [3]]
    win_b_lanes = [[0], [1], [2], [4], [0], [1], [3], [3]]  # 6/8 = 0.75 lane similarity, higher strain

    events = []
    for rt, p, lns in zip(rel_ticks, pitches, win_a_lanes):
        events.append({"tick": 3840 + rt, "lanes": list(lns), "L": 120, "pitches": [p]})
    for rt, p, lns in zip(rel_ticks, pitches, win_b_lanes):
        events.append({"tick": 3840 + 7680 + rt, "lanes": list(lns), "L": 120, "pitches": [p]})

    polished, log = hfc.lock_repeating_riffs(
        events, tempo_bpm=120.0, total_ticks=25000, instrument="GUITAR"
    )
    assert log["riffs_locked"] >= 1
    assert log["notes_snapped"] >= 2
    locked_b_lanes = [ev["lanes"] for ev in polished[8:16]]
    assert locked_b_lanes == win_a_lanes
    for ev in polished:
        assert is_legal_5lane_chord("GUITAR", "EXPERT", ev["lanes"])


def test_smooth_biomechanical_micro_stutters_drums_and_protected_rolls():
    """
    Verify:
      1. Isolated `85 ms` single-pad Snare (`97`) double-strike (`dt_prev, dt_next >= 2.5 * dt`)
         is collapsed to the stronger hit.
      2. Snare hits inside a protected `MIDI 126` roll lane or a continuous 4-hit 16th-note fill
         are NOT removed.
    """
    # At 120 BPM, 1 tick = 60000 / (120 * 480) = 1.04167 ms -> 82 ticks ~= 85.4 ms
    # Isolated snare double-strike at ticks 1920 and 2002, flanked by hits at 960 and 2880
    drum_events = [
        {"tick": 960, "pitch": 97, "dur_ticks": 60, "vel": 96},
        {"tick": 1920, "pitch": 97, "dur_ticks": 60, "vel": 96, "strength": 0.9},
        {"tick": 2002, "pitch": 97, "dur_ticks": 60, "vel": 96, "strength": 0.4},
        {"tick": 2880, "pitch": 97, "dur_ticks": 60, "vel": 96},
    ]
    smoothed, log = hfc.smooth_biomechanical_micro_stutters(
        drum_events, tempo_map_or_bpm=120.0, instrument="DRUMS", protected_ranges=[]
    )
    assert log["stutters_smoothed"] == 1
    kept_ticks = [ev["tick"] for ev in smoothed if ev["pitch"] == 97]
    assert kept_ticks == [960, 1920, 2880]

    # Now protect [1900, 2100] with a MIDI 126 roll lane: both hits must be preserved
    smoothed_prot, log_prot = hfc.smooth_biomechanical_micro_stutters(
        drum_events, tempo_map_or_bpm=120.0, instrument="DRUMS", protected_ranges=[(1900, 2100)]
    )
    assert log_prot["stutters_smoothed"] == 0
    assert len(smoothed_prot) == 4

    # Continuous 4-hit fast snare fill (82 ticks apart -> dt_prev and dt_next are NOT >= 2.5 * dt): must be preserved
    fill_events = [
        {"tick": 3840 + i * 82, "pitch": 97, "dur_ticks": 60, "vel": 96}
        for i in range(4)
    ]
    smoothed_fill, log_fill = hfc.smooth_biomechanical_micro_stutters(
        fill_events, tempo_map_or_bpm=120.0, instrument="DRUMS", protected_ranges=[]
    )
    assert log_fill["stutters_smoothed"] == 0
    assert len(smoothed_fill) == 4


def test_smooth_biomechanical_micro_stutters_guitar_whiplash_and_keys_pinky():
    """
    Verify:
      1. Guitar isolated `[0] -> [4] -> [0]` (`110 ms` in/out) whiplash is re-anchored inward to `[0] -> [3] -> [0]`.
      2. Keys isolated 16th-note (`120t`) pinky twitch on Orange (`[4]`) at `>= 140 BPM` returning to `G/R/Y`
         is folded inward to Blue (`[3]`).
    """
    # At 120 BPM, 105 ticks ~= 109.4 ms (< 135 ms)
    gtr_events = [
        {"tick": 1920, "lanes": [0], "L": 60, "pitches": [52]},
        {"tick": 2025, "lanes": [4], "L": 60, "pitches": [64]},
        {"tick": 2130, "lanes": [0], "L": 60, "pitches": [52]},
    ]
    smoothed_g, log_g = hfc.smooth_biomechanical_micro_stutters(
        gtr_events, tempo_map_or_bpm=120.0, instrument="GUITAR"
    )
    assert log_g["whiplash_smoothed"] == 1
    assert [ev["lanes"] for ev in smoothed_g] == [[0], [3], [0]]

    # Keys at 150 BPM: 16th note (120 ticks) on Orange [4] between [1] and [2]
    keys_events = [
        {"tick": 1920, "lanes": [1], "L": 60, "pitches": [62]},
        {"tick": 2040, "lanes": [4], "L": 60, "pitches": [72]},
        {"tick": 2160, "lanes": [2], "L": 60, "pitches": [64]},
    ]
    smoothed_k, log_k = hfc.smooth_biomechanical_micro_stutters(
        keys_events, tempo_map_or_bpm=150.0, instrument="KEYS_5LANE"
    )
    assert log_k["pinky_smoothed"] == 1
    assert [ev["lanes"] for ev in smoothed_k] == [[1], [3], [2]]


def test_calibrate_instrument_dial_closed_loop():
    """Verify closed-loop dial calibration for Phantom Grind, Missing Hooks, and Bass Blandness."""
    # 1. Phantom Grind: quiet stem RMS, high charted NPS (> 4.5 NPS) -> steps 5 down to 4
    quiet_stem = np.full(60, 0.0005, dtype=np.float64)
    dense_events = [{"tick": i * 120, "lanes": [i % 5]} for i in range(600)]
    new_d, reason = hfc.calibrate_instrument_dial_closed_loop(
        stem_rms_env=quiet_stem,
        other_rms_env=quiet_stem,
        compiled_events=dense_events,
        current_dial=5,
        instrument="GUITAR",
        duration_sec=120.0,
    )
    assert new_d == 4
    assert "Phantom Grind" in reason

    # 2. Missing Hooks: strong other.wav RMS, sparse guitar NPS (< 0.85 NPS) -> steps 5 up to 6
    strong_other = np.full(60, 0.045, dtype=np.float64)
    sparse_events = [{"tick": i * 1920, "lanes": [0]} for i in range(30)]
    new_d2, reason2 = hfc.calibrate_instrument_dial_closed_loop(
        stem_rms_env=quiet_stem,
        other_rms_env=strong_other,
        compiled_events=sparse_events,
        current_dial=5,
        instrument="GUITAR",
        duration_sec=120.0,
    )
    assert new_d2 == 6
    assert "Missing Hooks" in reason2

    # 3. Expert Bass Blandness: 10 active bars locked 100% to Green [0] -> steps 5 up to 6
    active_bass = np.full(60, 0.025, dtype=np.float64)
    monotone_bass = [{"tick": 3840 + i * 480, "lanes": [0]} for i in range(48)]
    new_d3, reason3 = hfc.calibrate_instrument_dial_closed_loop(
        stem_rms_env=active_bass,
        other_rms_env=quiet_stem,
        compiled_events=monotone_bass,
        current_dial=5,
        instrument="BASS",
        duration_sec=120.0,
    )
    assert new_d3 == 6
    assert "Bass Blandness" in reason3


def test_evaluate_human_feel_and_scoreboard_columns():
    """
    Build a valid Format-1 `notes.mid`, run `evaluate_human_feel_and_triage()`,
    `write_charter_notes_md()`, and `_build_scoreboard_markdown_from_dir()`, and verify:
      - `human_flow_score` and `riff_consistency_score` are in `0..100`
      - `CHARTER_NOTES.md` is written
      - Scoreboard Markdown contains `| Human Flow % | Riff Lock | CARV Status |` and preserves
        prior 14-column tables in `## 3. Historical Scoreboard Archive`.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        mid_path = os.path.join(tmpdir, "notes.mid")
        mf = mido.MidiFile(type=1, ticks_per_beat=480)

        # Track 0: Conductor
        t0 = mido.MidiTrack()
        t0.append(mido.MetaMessage("track_name", name="CONDUCTOR", time=0))
        t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
        t0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        t0.append(mido.MetaMessage("end_of_track", time=19200))
        mf.tracks.append(t0)

        # Track 1: PART GUITAR with two identical 4-bar riffs starting at bar 2 (tick 3840) and bar 6 (tick 11520)
        t1 = mido.MidiTrack()
        t1.append(mido.MetaMessage("track_name", name="PART GUITAR", time=0))
        events_raw = []
        for base_t in (3840, 11520):
            for idx_n in range(8):
                t_on = base_t + idx_n * 480
                lane = idx_n % 4
                for diff_base in (60, 72, 84, 96):
                    p = diff_base + (min(lane, 2) if diff_base == 60 else lane)
                    events_raw.append((t_on, "note_on", p, 96))
                    events_raw.append((t_on + 120, "note_off", p, 0))
        events_raw.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
        last_t = 0
        for tick_v, mtype, pitch_v, vel_v in events_raw:
            t1.append(mido.Message(mtype, note=pitch_v, velocity=vel_v, time=tick_v - last_t))
            last_t = tick_v
        t1.append(mido.MetaMessage("end_of_track", time=0))
        mf.tracks.append(t1)
        mf.save(mid_path)

        feel_rep = hfc.evaluate_human_feel_and_triage(
            mid_path,
            out_dir=tmpdir,
            polish_metadata={"total_riffs_locked": 2, "total_stutters_smoothed": 1},
        )
        assert 0.0 <= feel_rep["human_flow_score"] <= 100.0
        assert 0.0 <= feel_rep["riff_consistency_score"] <= 100.0
        assert "Riff:" in feel_rep["human_flow_cell"]
        assert feel_rep["riff_lock_cell"] == "2 locked / 1 smoothed"

        notes_md = hfc.write_charter_notes_md(
            out_dir=tmpdir,
            song_title="Synthetic Test Song (v5.6.0)",
            polish_summary={"total_riffs_locked": 2, "total_stutters_smoothed": 1},
            feel_report=feel_rep,
            song_ini_tiers={"diff_guitar": 3, "diff_band": 3},
        )
        assert os.path.isfile(notes_md)
        md_txt = open(notes_md, "r", encoding="utf-8").read()
        assert "Human Flow %" in md_txt
        assert "2 locked / 1 smoothed" in md_txt

        # Verify scoreboard generator preserves prior 14-column table & adds Human Flow % + Riff Lock
        sc_dir = os.path.join(tmpdir, "scorecards")
        os.makedirs(sc_dir, exist_ok=True)
        with open(os.path.join(sc_dir, "TestSong.txt"), "w", encoding="utf-8") as sf:
            sf.write(
                "Loaded 100 beat anchors | Global BPM: 120.0 | Genre Preset: indie_rock | AI Mode: False\n"
                "PART GUITAR    | Expert |     16 |     16 |      0 |          0 |           0 |            0 | PASS\n"
                "Audit passed.\n"
                "transition_familiarity: 0.9650\n"
                f"human_flow_cell: {feel_rep['human_flow_cell']}\n"
                f"riff_lock_cell: {feel_rep['riff_lock_cell']}\n"
            )
        sb_path = os.path.join(tmpdir, "SCOREBOARD.md")
        with open(sb_path, "w", encoding="utf-8") as old_sb:
            old_sb.write(
                "# Old Scoreboard\n\n## 1. Latest Audited Song Summary\n\n"
                "| Song | Genre Preset | AI Mode | BPM | Guitar Gems (E / H / M / B) | Bass (Exp) | Drums (Exp) | Keys (Exp) | PART VOCALS (Notes / Phr / OD / + / #) | HARM1 / HARM2 | Lyric Tier | Familiarity | Density Spike | CARV Status |\n"
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |\n"
                "| **OldSong** | `indie_rock` | `False` | `120.0` | `10 / 8 / 6 / 4` | *(skipped)* | *(skipped)* | *(skipped)* | *(skipped)* | `0 / 0` | `Instrumental (Gated)` | `95.00%` | `2.00x` | **PASS** |\n\n"
                "## 2. Full Stage 3 + Stage 4 + Stage 5 CARV / ChartGenEval Scorecards\n"
            )
        autocharter._build_scoreboard_markdown_from_dir(
            scorecards_dir=sc_dir,
            title_line="# Test Scoreboard",
            intro_line="Intro",
            out_md_path=sb_path,
        )
        new_sb = open(sb_path, "r", encoding="utf-8").read()
        assert "Aggregate Library Health Banner" in new_sb
        assert "| Human Flow % | Riff Lock | CARV Status |" in new_sb
        assert f"`{feel_rep['human_flow_cell']}`" in new_sb
        assert "`2 locked / 1 smoothed`" in new_sb
        assert "## 2. Per-Song Detailed Scorecards" in new_sb
        assert "[TestSong](scorecards/TestSong.txt)" in new_sb
        assert "## 3. Historical Scoreboard Archive" not in new_sb
        hist_md = open(os.path.join(tmpdir, "SCOREBOARD_HISTORY.md"), "r", encoding="utf-8").read()
        assert "| **OldSong** |" in hist_md


def test_song_chart_job_serialization_and_chart_hints_roundtrip():
    """Verify `SongChartJob` `.to_dict()`, `.from_chart_hints()`, and `.to_chart_hints_entry()` round-tripping."""
    hint_entry = {
        "profile": "acoustic_duo",
        "drums": False,
        "guitar": True,
        "bass": "rhythm_split",
        "keys": False,
        "vocals": True,
        "guitar_merge_other": True,
        "synth_to_guitar": False,
        "lyrics_guard": "strict_audio_align",
        "guitar_dial": 6,
        "bass_dial": 4,
        "drums_dial": 5,
        "keys_dial": 3,
        "pro_keys_dial": 7,
        "auto_polish": True,
        "auto_dial": False,
    }
    job = SongChartJob.from_chart_hints("01 - Agape", hint_entry, song_path="C:/Songs/01 - Agape.mp3")
    assert job.song_id == "01 - Agape"
    assert job.song_path == "C:/Songs/01 - Agape.mp3"
    assert job.tag == PIPELINE_VERSION
    assert job.profile == "acoustic_duo"
    assert job.drums is False
    assert job.guitar is True
    assert job.bass == "rhythm_split"
    assert job.keys == "disabled"
    assert job.vocals is True
    assert job.guitar_merge_other is True
    assert job.lyrics_guard == "strict_audio_align"
    assert job.dials == {"GUITAR": 6, "BASS": 4, "DRUMS": 5, "KEYS_5LANE": 3, "PRO_KEYS_25": 7}
    assert job.auto_polish is True
    assert job.auto_dial is False
    assert job.keep_versions == 2

    as_dict = job.to_dict()
    assert as_dict["dials"]["GUITAR"] == 6
    assert as_dict["keep_versions"] == 2

    exported_hint = job.to_chart_hints_entry()
    assert exported_hint["profile"] == "acoustic_duo"
    assert exported_hint["drums"] is False
    assert exported_hint["bass"] == "rhythm_split"
    assert exported_hint["keys"] is False
    assert exported_hint["guitar_dial"] == 6
    assert exported_hint["bass_dial"] == 4

    roundtripped = SongChartJob.from_chart_hints("01 - Agape", exported_hint, song_path=job.song_path)
    assert roundtripped == job


def test_prune_old_song_outputs_rolling_2_version_and_donor_forward_copy():
    """
    Create 3 mocked version folders `(v5.5.0)`, `(v5.5.5)`, `(v5.6.0)` in a temp Output directory,
    place donor `.ogg` (`> 10 KB`) and `album.png` in the oldest `(v5.5.0)` folder, and verify
    `prune_old_song_outputs(..., keep_versions=2)` copies them forward into BOTH kept folders before
    deleting only the 3rd (`(v5.5.0)`) folder.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        v550 = os.path.join(tmpdir, "03 - Broken Headlights (v5.5.0)")
        v555 = os.path.join(tmpdir, "03 - Broken Headlights (v5.5.5)")
        v560 = os.path.join(tmpdir, "03 - Broken Headlights (v5.6.0)")
        for d in (v550, v555, v560):
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "notes.mid"), "wb") as f:
                f.write(b"MThd" + b"\x00" * 64)
            with open(os.path.join(d, "song.ogg"), "wb") as f:
                f.write(b"OggS" + b"\x01" * 16384)

        # Put drums.ogg (> 10 KB) and album.png ONLY in the oldest folder (v5.5.0)
        with open(os.path.join(v550, "drums.ogg"), "wb") as f:
            f.write(b"OggS" + b"\x02" * 15000)
        with open(os.path.join(v550, "album.png"), "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 512)

        res = package_song.prune_old_song_outputs(tmpdir, keep_versions=2, dry_run=False)
        assert res["songs_scanned"] == 1
        assert res["kept_count"] == 2
        assert res["removed_count"] == 1
        assert res["removed_folders"] == ["03 - Broken Headlights (v5.5.0)"]
        assert res["reclaimed_bytes"] > 15000
        assert not os.path.exists(v550)
        assert os.path.isdir(v555)
        assert os.path.isdir(v560)
        # Verify forward-seeded donor assets exist in both kept folders
        for kept_d in (v555, v560):
            assert os.path.isfile(os.path.join(kept_d, "drums.ogg"))
            assert os.path.getsize(os.path.join(kept_d, "drums.ogg")) > 10240
            assert os.path.isfile(os.path.join(kept_d, "album.png"))


def test_7br_cli_help_and_subcommand_routing():
    """Verify `7br.py --help` and subcommand parser routing."""
    import importlib.util
    import subprocess

    cli_path = os.path.join(ROOT_DIR, "7br.py")
    assert os.path.isfile(cli_path)

    res = subprocess.run(
        [sys.executable, cli_path, "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    for subcmd in ("chart", "benchmark", "queue", "triage", "instruments", "lyrics", "clean"):
        assert subcmd in res.stdout

    spec = importlib.util.spec_from_file_location("seven_br", cli_path)
    assert spec and spec.loader
    seven_br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seven_br)

    parser = seven_br.build_parser()
    parsed_chart = parser.parse_args(["chart", "Agape", "--dial", "6", "--no-auto-dial"])
    assert parsed_chart.subcommand == "chart"
    assert parsed_chart.song == "Agape"
    assert parsed_chart.dial == 6
    assert parsed_chart.auto_dial is False

    waves = seven_br.slice_songs_into_waves([{"id": f"Song_{i}"} for i in range(77)], total_waves=4)
    assert len(waves) == 4
    assert sum(len(w) for w in waves) == 77
    assert all(15 <= len(w) <= 21 for w in waves)

