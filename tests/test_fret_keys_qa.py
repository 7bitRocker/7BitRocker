import ast
import glob
import os
import sys
import time

import mido

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fret_keys_qa import (
    evaluate_5lane_keys_playability,
    evaluate_bass_playability,
    evaluate_fret_and_keys_playability,
    evaluate_guitar_playability,
    evaluate_pro_keys_playability,
    evaluate_triad_candidate,
    render_5lane_highway_strip,
    render_pro_keys_strip,
    run_fret_keys_benchmark_suite,
)


def _make_midi(tracks_spec: dict[str, list[tuple[int, int, int, int]]], bpm: float = 120.0) -> mido.MidiFile:
    """
    Build an in-memory Type-1 `mido.MidiFile` at 480 TPQN.
    `tracks_spec`: `{track_name: [(tick, pitch, dur_ticks, vel), ...]}`.
    """
    mf = mido.MidiFile(type=1, ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="CONDUCTOR", time=0))
    t0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=int(round(60_000_000.0 / float(bpm))), time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(t0)

    for trk_name, ev_list in tracks_spec.items():
        trk = mido.MidiTrack()
        trk.append(mido.MetaMessage("track_name", name=trk_name, time=0))
        raw_msgs: list[tuple[int, int, str, int, int]] = []
        # tuple: (abs_tick, order_priority 0=off 1=on, type, pitch, vel)
        for tick, pitch, dur, vel in ev_list:
            t_on = int(tick)
            t_off = int(tick) + max(1, int(dur))
            raw_msgs.append((t_on, 1, "note_on", int(pitch), int(vel)))
            raw_msgs.append((t_off, 0, "note_off", int(pitch), 0))
        raw_msgs.sort(key=lambda x: (x[0], x[1], x[3]))
        prev_t = 0
        for abs_t, _, mtype, pitch, vel in raw_msgs:
            dt = max(0, abs_t - prev_t)
            prev_t = abs_t
            trk.append(mido.Message(mtype, note=pitch, velocity=vel, time=dt))
        trk.append(mido.MetaMessage("end_of_track", time=0))
        mf.tracks.append(trk)
    return mf


# ==============================================================================
# 1. PART GUITAR (5-FRET) TESTS
# ==============================================================================


def test_guitar_clean_scale_power_chords_and_hopos():
    """Clean GRYB scale, 1-3 power chords, and 16th-note HOPO run yield high Flow % and zero faults."""
    notes = []
    # Bar 2: Quarter-note 1-3 power chords (GY -> RB -> YO -> GY)
    for idx, root in enumerate((0, 1, 2, 0)):
        t = 1920 + idx * 480
        notes.append((t, 96 + root, 120, 96))
        notes.append((t, 96 + root + 2, 120, 96))
    # Bar 3: Smooth ascending/descending 16th-note HOPO run inside GRYB box
    for idx, ln in enumerate((0, 1, 2, 3, 2, 1, 0, 1)):
        notes.append((3840 + idx * 120, 96 + ln, 60, 96))
    # Bar 4: Clean sustained chord with >= 120t CAT release gap
    notes.append((5760, 96, 480, 96))
    notes.append((5760, 98, 480, 96))
    notes.append((6720, 97, 120, 96))

    mf = _make_midi({"PART GUITAR": notes}, bpm=120.0)
    rep = evaluate_guitar_playability(mf)
    assert rep["status"] == "ok"
    assert rep["guitar_flow_score"] >= 92.0
    assert rep["illegal_chord_count"] == 0
    assert rep["overlap_count"] == 0
    assert rep["sustain_gap_count"] == 0
    assert rep["teleport_count"] == 0
    assert rep["whiplash_count"] == 0
    assert rep["regrip_count"] == 0
    assert rep["hopo_count"] >= 6


def test_guitar_catches_forbidden_go_triads_and_4note_chords():
    """G+O 3-note chords (GRO, GYO, GBO) and 4-note chords must be flagged as ILLC."""
    notes = [
        # GRO (0,1,4)
        (1920, 96, 120, 96), (1920, 97, 120, 96), (1920, 100, 120, 96),
        # GYO (0,2,4)
        (2880, 96, 120, 96), (2880, 98, 120, 96), (2880, 100, 120, 96),
        # GBO (0,3,4)
        (3840, 96, 120, 96), (3840, 99, 120, 96), (3840, 100, 120, 96),
        # 4-note GRYB
        (4800, 96, 120, 96), (4800, 97, 120, 96), (4800, 98, 120, 96), (4800, 99, 120, 96),
    ]
    mf = _make_midi({"PART GUITAR": notes}, bpm=120.0)
    rep = evaluate_guitar_playability(mf)
    assert rep["illegal_chord_count"] == 4
    assert rep["rule_compliance_score"] < 70.0
    assert rep["guitar_flow_score"] < 90.0


def test_guitar_catches_whiplash_teleport_and_rapid_regrip():
    """Fast <110ms G<->O whiplash/teleport and rapid opposite-box chord swaps are flagged."""
    # At 150 BPM, 16th note = 100 ms
    notes = [
        # Bar 2: Rapid G <-> O whiplash (0 -> 4 -> 0 -> 4 -> 0)
        (1920, 96, 60, 96),
        (2040, 100, 60, 96),
        (2160, 96, 60, 96),
        (2280, 100, 60, 96),
        (2400, 96, 60, 96),
        # Bar 3: Rapid opposite-box chord swaps GR -> BO -> GR -> BO at 120t (100 ms)
        (3840, 96, 60, 96), (3840, 97, 60, 96),
        (3960, 99, 60, 96), (3960, 100, 60, 96),
        (4080, 96, 60, 96), (4080, 97, 60, 96),
        (4200, 99, 60, 96), (4200, 100, 60, 96),
    ]
    mf = _make_midi({"PART GUITAR": notes}, bpm=150.0)
    rep = evaluate_guitar_playability(mf)
    assert rep["teleport_count"] >= 3
    assert rep["whiplash_count"] >= 2
    assert rep["regrip_count"] >= 3
    assert any("Bar 1-4" in fp for fp in rep["friction_points"])


def test_guitar_force_strum_hopo_break_and_strum_fatigue_vs_tremolo():
    """Forced strum (102) on <105ms multi-lane step triggers HBRK; long 16th wall triggers SFAT unless wrapped in 126."""
    notes = []
    # Fast 16th jump G -> B with Force Strum 102 at 160 BPM (120t = 93.75 ms)
    notes.append((1920, 96, 60, 96))
    notes.append((2040, 99, 60, 96))
    notes.append((2040, 102, 60, 96))

    # 24 consecutive repeated Red 16th strums at 160 BPM (93.75 ms) -> SFAT
    wall_notes = list(notes)
    for k in range(24):
        wall_notes.append((2400 + k * 120, 97, 60, 96))

    mf_wall = _make_midi({"PART GUITAR": wall_notes}, bpm=160.0)
    rep_wall = evaluate_guitar_playability(mf_wall)
    assert rep_wall["hopo_break_count"] >= 1
    assert len(rep_wall["strum_fatigue_bars"]) >= 1

    # Same wall wrapped in Tremolo lane 126 -> SFAT forgiven
    wall_trem = list(wall_notes)
    wall_trem.append((2400, 126, 24 * 120, 96))
    mf_trem = _make_midi({"PART GUITAR": wall_trem}, bpm=160.0)
    rep_trem = evaluate_guitar_playability(mf_trem)
    assert len(rep_trem["strum_fatigue_bars"]) == 0


def test_guitar_overlap_sustain_gap_and_medium_box_violation():
    """Catches gem overlap, missing CAT sustain gap, and Medium 5-fret box stretch."""
    notes = [
        # Expert overlap & sustain gap violation (120 BPM requires >= 120t gap)
        (1920, 96, 480, 96),
        (2280, 97, 480, 96),  # overlaps 1920+480=2400 -> OVLP
        (2820, 98, 120, 96),  # 2280+480=2760 -> only 60t gap (< 120t) -> SGAP
        # Medium phrase spanning G..O (72..76) without rest -> MBOX
        (1920, 72, 120, 96),
        (2160, 73, 120, 96),
        (2400, 74, 120, 96),
        (2640, 75, 120, 96),
        (2880, 76, 120, 96),
        (3120, 72, 120, 96),
        (3360, 76, 120, 96),
    ]
    mf = _make_midi({"PART GUITAR": notes}, bpm=120.0)
    rep_x = evaluate_guitar_playability(mf, difficulty="Expert")
    assert rep_x["overlap_count"] == 1
    assert rep_x["sustain_gap_count"] == 1

    rep_m = evaluate_guitar_playability(mf, difficulty="Medium")
    assert rep_m["box_violation_count"] >= 1


# ==============================================================================
# 2. GUITAR EXPERT TRIADS & PHASE-2 HELPER TESTS
# ==============================================================================


def test_guitar_legal_expert_triads_vs_fast_triad_chains():
    """Well-spaced legal Expert triads score cleanly; rapid alternating triads trigger TCHN."""
    # Clean well-spaced triads (1 bar apart): GRY, RYB, YBO, GYB, RBO
    clean_triads = [
        (1920, (0, 1, 2)),
        (3840, (1, 2, 3)),
        (5760, (2, 3, 4)),
        (7680, (0, 2, 3)),
        (9600, (1, 3, 4)),
    ]
    notes_clean = []
    for tick, lanes in clean_triads:
        for ln in lanes:
            notes_clean.append((tick, 96 + ln, 120, 96))
    rep_clean = evaluate_guitar_playability(_make_midi({"PART GUITAR": notes_clean}, bpm=120.0))
    assert rep_clean["triad_count"] == 5
    assert rep_clean["illegal_chord_count"] == 0
    assert rep_clean["triad_chain_count"] == 0
    assert rep_clean["guitar_flow_score"] >= 95.0

    # Fast 16th-note alternating different triads at 150 BPM (100 ms) -> TCHN
    notes_spam = []
    for k in range(6):
        lanes = (0, 1, 2) if (k % 2 == 0) else (2, 3, 4)
        t = 1920 + k * 120
        for ln in lanes:
            notes_spam.append((t, 96 + ln, 60, 96))
    rep_spam = evaluate_guitar_playability(_make_midi({"PART GUITAR": notes_spam}, bpm=150.0))
    assert rep_spam["triad_chain_count"] >= 4


def test_evaluate_triad_candidate_phase2_helper():
    """Phase-2 triad evaluator ranks ergonomic legal shapes, rejects G+O, and blocks fast chains."""
    res_good = evaluate_triad_candidate(
        prev_lanes=[1, 3],
        next_lanes=[2, 4],
        dt_prev_ms=400.0,
        dt_next_ms=400.0,
        preferred_root_lane=1,
    )
    assert res_good["ergonomic"] is True
    assert res_good["best_shape"][0] == 1
    assert 0 not in res_good["best_shape"] or 4 not in res_good["best_shape"]

    res_illegal = evaluate_triad_candidate(
        prev_lanes=[0],
        next_lanes=[0],
        candidate_triad=(0, 2, 4),  # G-Y-O
    )
    assert res_illegal["ergonomic"] is False
    assert "ILLC" in res_illegal["flags"]

    res_fast_chain = evaluate_triad_candidate(
        prev_lanes=[0, 2],
        next_lanes=[2, 4],
        dt_prev_ms=110.0,
        dt_next_ms=110.0,
        candidate_triad=(1, 2, 3),
    )
    assert res_fast_chain["ergonomic"] is False
    assert "TCHN" in res_fast_chain["flags"]


# ==============================================================================
# 3. PART BASS TESTS
# ==============================================================================


def test_bass_clean_and_illegal_patterns():
    """Clean walking bass + 1-3 double-stop scores high; 3-note bass chord, open stack, and open HOPO fail."""
    clean_notes = [
        (1920, 104, 120, 96),  # Open note
        (2400, 96, 120, 96),
        (2880, 97, 120, 96),
        (3360, 98, 120, 96),
        (3840, 96, 240, 96), (3840, 98, 240, 96),  # legal 1-3 double-stop
    ]
    rep_clean = evaluate_bass_playability(_make_midi({"PART BASS": clean_notes}, bpm=120.0))
    assert rep_clean["bass_flow_score"] if "bass_flow_score" in rep_clean else rep_clean["flow_score"] >= 92.0
    assert rep_clean["illegal_chord_count"] == 0

    bad_notes = [
        # Illegal 3-note Bass chord (GRY)
        (1920, 96, 120, 96), (1920, 97, 120, 96), (1920, 98, 120, 96),
        # Open (104) stacked with Green (96)
        (2400, 104, 120, 96), (2400, 96, 120, 96),
        # Consecutive Open Note HOPO (104 -> 104 + 101)
        (2880, 104, 120, 96),
        (3000, 104, 60, 96), (3000, 101, 60, 96),
    ]
    rep_bad = evaluate_bass_playability(_make_midi({"PART BASS": bad_notes}, bpm=120.0))
    assert rep_bad["illegal_chord_count"] == 2
    assert rep_bad["hopo_break_count"] == 1


# ==============================================================================
# 4. PART KEYS (5-LANE) TESTS
# ==============================================================================


def test_5lane_keys_clean_go_triads_and_broken_chords():
    """Clean 5-finger melody, legal G-Y-O triad, and <=3 overlapping broken-chord notes score high."""
    notes = [
        # Smooth 5-finger walk G R Y B O
        (1920, 96, 120, 96),
        (2160, 97, 120, 96),
        (2400, 98, 120, 96),
        (2640, 99, 120, 96),
        (2880, 100, 120, 96),
        # Legal G-Y-O triad on PART KEYS with proper 240t release gap at 120 BPM
        (3840, 96, 720, 96), (3840, 98, 720, 96), (3840, 100, 720, 96),
        # Broken-chord arpeggio (3 overlapping sustains: G, Y, O) well spaced
        (4800, 96, 960, 96),
        (5040, 98, 720, 96),
        (5280, 100, 480, 96),
    ]
    rep = evaluate_5lane_keys_playability(_make_midi({"PART KEYS": notes}, bpm=120.0))
    assert rep["status"] == "ok"
    assert rep["keys_5lane_flow_score"] >= 92.0
    assert rep["illegal_chord_count"] == 0
    assert rep["overlap_count"] == 0
    assert rep["chord_gap_violation_count"] == 0


def test_5lane_keys_catches_ring_pinky_trill_jackhammer_markers_and_gaps():
    """Catches B<->O trill (forgiven in 127), Orange jackhammer, illegal 101/126, 4-note overlap, CGAP & QCHD."""
    notes = [
        # Unmarked rapid B<->O trill at 160 BPM (120t = 93.75 ms) -> RPTR
        (1920, 99, 60, 96),
        (2040, 100, 60, 96),
        (2160, 99, 60, 96),
        (2280, 100, 60, 96),
        # Fast Orange pinky jackhammer at 160 BPM -> PJAK
        (2880, 100, 60, 96),
        (3000, 100, 60, 96),
        (3120, 100, 60, 96),
        (3240, 100, 60, 96),
        # Forbidden Force HOPO (101) & Tremolo (126) on PART KEYS -> ILLM
        (3840, 96, 60, 96), (3840, 101, 60, 96), (3840, 126, 240, 96),
        # 4 simultaneous overlapping broken-chord sustains -> OVLP + TANG
        (4800, 96, 960, 96),
        (4920, 97, 840, 96),
        (5040, 98, 720, 96),
        (5160, 99, 600, 96),
        # Quarter-note sustained chord (360t) lacking 240t release gap before 6120 -> QCHD + CGAP
        (5760, 96, 360, 96), (5760, 98, 360, 96),
        (6120, 97, 120, 96),
    ]
    rep = evaluate_5lane_keys_playability(_make_midi({"PART KEYS": notes}, bpm=160.0))
    assert rep["ring_pinky_trill_count"] >= 2
    assert rep["pinky_jackhammer_count"] >= 2
    assert rep["illegal_marker_count"] >= 2
    assert rep["overlap_count"] >= 1
    assert rep["entanglement_count"] >= 1
    assert rep["quarter_chord_sustain_count"] >= 1
    assert rep["chord_gap_violation_count"] >= 1

    # Same B<->O trill wrapped in MIDI 127 -> RPTR == 0
    trill_127 = [
        (1920, 99, 60, 96),
        (2040, 100, 60, 96),
        (2160, 99, 60, 96),
        (2280, 100, 60, 96),
        (1920, 127, 480, 96),
    ]
    rep_t = evaluate_5lane_keys_playability(_make_midi({"PART KEYS": trill_127}, bpm=160.0))
    assert rep_t["ring_pinky_trill_count"] == 0


# ==============================================================================
# 5. PART REAL_KEYS (25-KEY PRO KEYS) TESTS
# ==============================================================================


def test_pro_keys_clean_melody_triad_and_viewport_shift():
    """Clean C2-E3 melody, C-major triad (1-3-5), and clean 1-bar shift to F2-A3 (5) score >= 92."""
    notes = [
        (0, 0, 120, 96),       # C2-E3 viewport at tick 0
        # Bar 2: C2 D2 E2 G2 + C-major triad (48, 52, 55)
        (1920, 48, 240, 96),
        (2160, 50, 240, 96),
        (2400, 52, 240, 96),
        (2640, 55, 240, 96),
        (2880, 48, 480, 96), (2880, 52, 480, 96), (2880, 55, 480, 96),
        # Bar 3: Shift cleanly to F2-A3 (5) at tick 3840 and play F2-G2-A2-C3
        (3840, 5, 120, 96),
        (4320, 53, 240, 96),
        (4560, 55, 240, 96),
        (4800, 57, 240, 96),
        (5040, 60, 240, 96),
    ]
    rep = evaluate_pro_keys_playability(_make_midi({"PART REAL_KEYS_X": notes}, bpm=120.0))
    assert rep["status"] == "ok"
    assert rep["pro_keys_flow_score"] >= 92.0
    assert rep["impossible_chord_count"] == 0
    assert rep["out_of_viewport_count"] == 0
    assert rep["sustain_vp_cross_count"] == 0
    # Check C-major triad fingering is (1, 3, 5)
    triad_ons = [o for o in rep["per_onset_fingering"] if len(o["pitches"]) == 3][0]
    assert triad_ons["fingers"] == (1, 3, 5)


def test_pro_keys_catches_impossible_stretches_and_allows_two_hand_mode():
    """Wide >12st chords fail strict 1-hand mode (IMPS) but pass cleanly when two_hand_mode=True."""
    notes = [
        (0, 0, 120, 96),
        (1920, 48, 240, 96), (1920, 55, 240, 96), (1920, 62, 240, 96), (1920, 67, 240, 96),  # 19st
        (2880, 48, 240, 96), (2880, 53, 240, 96), (2880, 59, 240, 96), (2880, 62, 240, 96),  # 14st
    ]
    mf = _make_midi({"PART REAL_KEYS_X": notes}, bpm=120.0)
    rep_1h = evaluate_pro_keys_playability(mf, two_hand_mode=False)
    assert rep_1h["impossible_chord_count"] == 2

    rep_2h = evaluate_pro_keys_playability(mf, two_hand_mode=True)
    assert rep_2h["impossible_chord_count"] == 0


def test_pro_keys_catches_leaps_viewport_traps_shifts_and_hard_markers():
    """Catches fast >10st leaps, OOVP, SVPB, tight/illegal shifts, sustain TRAP, and Hard marker leaks."""
    notes_x = [
        (0, 0, 120, 96),        # C2-E3 (48..64)
        (0, 1, 120, 96),        # Illegal black-key shift C# -> ILLS
        # Sustain crossing viewport boundary: 48 held 1920..2880 across shift to 9 (57..72) at 2400 -> SVPB
        (1920, 48, 960, 96),
        (2400, 9, 120, 96),     # Tight shift (< 350ms from 2520? wait let's add 2520 shift)
        (2520, 5, 120, 96),     # 120t (100ms) after 2400 -> TSHF
        # Out of viewport: 48 inside F2-A3 (53..69) -> OOVP
        (2880, 48, 120, 96),
        # Fast >10st leap at 150 BPM (120t = 100ms): 53 -> 69 (16st) -> LEAP
        (3840, 53, 60, 96),
        (3960, 69, 60, 96),
        # Sustained-note 1-hand trap: hold 53 while playing 69 (>12st) -> TRAP
        (4800, 53, 960, 96),
        (5040, 69, 120, 96),
    ]
    rep_x = evaluate_pro_keys_playability(_make_midi({"PART REAL_KEYS_X": notes_x}, bpm=150.0))
    assert rep_x["illegal_shift_count"] >= 1
    assert rep_x["sustain_vp_cross_count"] >= 1
    assert rep_x["tight_shift_count"] >= 1
    assert rep_x["out_of_viewport_count"] >= 1
    assert rep_x["leap_count"] >= 1
    assert rep_x["sustain_trap_count"] >= 1

    # Non-Expert markers (116, 126) on PART REAL_KEYS_H -> ILLM
    notes_h = [
        (0, 0, 120, 96),
        (1920, 52, 240, 96),
        (1920, 116, 240, 96),
        (2400, 53, 240, 96),
        (2400, 126, 240, 96),
    ]
    rep_h = evaluate_pro_keys_playability(_make_midi({"PART REAL_KEYS_H": notes_h}, bpm=120.0), difficulty="Hard")
    assert rep_h["illegal_marker_count"] >= 2


# ==============================================================================
# 6. STRIPS, UNIFIED EVALUATOR, ACYCLICITY & REAL-CHART SMOKE TEST
# ==============================================================================


def test_highway_strips_unified_evaluator_and_acyclic_imports():
    """Verify ASCII highway strips, unified multi-instrument report, and strict leaf acyclicity."""
    mf = _make_midi(
        {
            "PART GUITAR": [(1920, 96, 120, 96), (2040, 100, 120, 96), (2160, 96, 120, 96)],
            "PART BASS": [(1920, 96, 240, 96), (2400, 97, 240, 96)],
            "PART KEYS": [(1920, 99, 60, 96), (2040, 100, 60, 96), (2160, 99, 60, 96)],
            "PART REAL_KEYS_X": [(0, 0, 120, 96), (1920, 48, 240, 96), (2160, 52, 240, 96)],
        },
        bpm=150.0,
    )
    rep = evaluate_fret_and_keys_playability(mf, keep_per_onset=True)
    assert rep["status"] == "ok"
    assert isinstance(rep["guitar_flow_score"], float)
    assert isinstance(rep["bass_flow_score"], float)
    assert isinstance(rep["keys_5lane_flow_score"], float)
    assert isinstance(rep["pro_keys_flow_score"], float)

    g_strip = render_5lane_highway_strip(rep["guitar"]["per_onset_fingering"], track_name="PART GUITAR", bar_start=2, bar_end=2)
    pk_strip = render_pro_keys_strip(rep["pro_keys"]["per_onset_fingering"], bar_start=2, bar_end=2)
    assert "Bar 2" in g_strip and "Gems (GRYBO)" in g_strip
    assert "Bar 2" in pk_strip and "Notes (C2-C4)" in pk_strip

    # Verify fret_keys_qa imports ZERO pipeline/auditor modules
    pkg_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fret_keys_qa")
    forbidden_roots = {
        "auditor", "human_feel_coach", "drum_qa", "guitar_charter",
        "bass_charter", "keys_and_synths", "guitar_and_bass",
        "tempo_and_drums", "difficulty_reducer", "package_song",
        "autocharter", "7br", "vocals_and_harmonies",
    }
    for fn in os.listdir(pkg_dir):
        if not fn.endswith(".py"):
            continue
        with open(os.path.join(pkg_dir, fn), "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=fn)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots


def test_real_packaged_charts_smoke_if_present():
    """Smoke-test up to 3 real Output/*/notes.mid charts if present on disk."""
    from charting_rules_and_profiles import OUTPUT_CURRENT_SUBDIR

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = sorted(
        set(glob.glob(os.path.join(root, "Output", OUTPUT_CURRENT_SUBDIR, "*", "notes.mid")))
        | set(glob.glob(os.path.join(root, "Output", "*", "notes.mid")))
    )
    if not cands:
        return

    # Prefer charts that have keys.ogg alongside notes.mid so Keys tracks are exercised too
    with_keys = [p for p in cands if os.path.isfile(os.path.join(os.path.dirname(p), "keys.ogg"))]
    sample = (with_keys[:2] + cands[:3])[:3]
    for mid_p in sample:
        t0 = time.perf_counter()
        rep = evaluate_fret_and_keys_playability(mid_p)
        elapsed = time.perf_counter() - t0
        assert rep["status"] == "ok"
        assert elapsed < 3.0
        for k in ("guitar_flow_score", "bass_flow_score", "keys_5lane_flow_score", "pro_keys_flow_score"):
            val = rep[k]
            if val is not None:
                assert 0.0 <= float(val) <= 100.0


def test_benchmark_suite_report_generation(tmp_path):
    """Multi-song benchmark runner scans B2.0 folders and writes FRET_KEYS_PLAYABILITY_REPORT.md."""
    from charting_rules_and_profiles import PIPELINE_VERSION

    out_root = tmp_path / "Output"
    d1 = out_root / f"B2.0 01 - Clean Rock ({PIPELINE_VERSION})"
    d2 = out_root / f"B2.0 02 - Keys Test ({PIPELINE_VERSION})"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)

    mf1 = _make_midi(
        {
            "PART GUITAR": [(1920, 96, 120, 96), (2400, 98, 120, 96), (3840, 96, 120, 96), (3840, 97, 120, 96), (3840, 98, 120, 96)],
            "PART BASS": [(1920, 96, 240, 96), (2400, 97, 240, 96)],
        },
        bpm=120.0,
    )
    mf2 = _make_midi(
        {
            "PART GUITAR": [(1920, 96, 120, 96), (2040, 100, 120, 96), (2160, 96, 120, 96)],
            "PART KEYS": [(1920, 96, 240, 96), (2400, 98, 240, 96)],
            "PART REAL_KEYS_X": [(0, 0, 120, 96), (1920, 48, 240, 96), (2400, 52, 240, 96)],
        },
        bpm=150.0,
    )
    mf1.save(str(d1 / "notes.mid"))
    mf2.save(str(d2 / "notes.mid"))

    md_out = tmp_path / "FRET_KEYS_REPORT.md"
    res = run_fret_keys_benchmark_suite(
        output_root=str(out_root),
        version_tag=PIPELINE_VERSION,
        benchmark_only=True,
        out_md_path=str(md_out),
    )
    assert res["songs_audited"] == 2
    assert res["total_guitar_triads"] >= 1
    assert md_out.is_file()
    txt = md_out.read_text(encoding="utf-8")
    assert "Fret & Keys Library Health Banner" in txt
    assert "B2.0 01 - Clean Rock" in txt
    assert "B2.0 02 - Keys Test" in txt


def test_auditor_and_human_feel_coach_integration(tmp_path):
    """Auditor, human_feel_coach, and CHARTER_NOTES.md include Guitar/Bass/Keys Flow % & Section 6."""
    import auditor as aud_mod
    import human_feel_coach as hfc_mod

    mid_p = tmp_path / "notes.mid"
    mf = _make_midi(
        {
            "PART GUITAR": [
                (1920, 96, 120, 96), (2400, 97, 120, 96), (2880, 98, 120, 96), (3360, 99, 120, 96),
                (3840, 96, 120, 96), (4320, 97, 120, 96), (4800, 98, 120, 96), (5280, 99, 120, 96),
            ],
            "PART BASS": [(1920, 96, 240, 96), (2400, 97, 240, 96), (2880, 98, 240, 96), (3360, 99, 240, 96)],
            "PART KEYS": [(1920, 96, 240, 96), (2400, 98, 240, 96), (2880, 100, 240, 96)],
            "PART REAL_KEYS_X": [(0, 0, 120, 96), (1920, 48, 240, 96), (2400, 52, 240, 96), (2880, 55, 240, 96)],
        },
        bpm=120.0,
    )
    mf.save(str(mid_p))

    inst_rep = aud_mod.audit_instrument_chart_and_difficulties(str(mid_p))
    assert inst_rep["guitar_flow_score"] >= 92.0
    assert inst_rep["bass_flow_score"] >= 92.0
    assert inst_rep["keys_5lane_flow_score"] >= 92.0
    assert inst_rep["pro_keys_flow_score"] >= 92.0

    feel_rep = hfc_mod.evaluate_human_feel_and_triage(str(mid_p), out_dir=str(tmp_path))
    assert feel_rep["guitar_flow_score"] >= 92.0
    assert feel_rep["fret_keys_playability"]["status"] == "ok"

    notes_md = hfc_mod.write_charter_notes_md(str(tmp_path), "Synthetic Song", {}, feel_rep)
    md_text = open(notes_md, "r", encoding="utf-8").read()
    assert "## 6. Virtual Guitarist & Keyboardist Playability Audit" in md_text
    assert "PART GUITAR Flow %" in md_text
    assert "PART REAL_KEYS_X Flow %" in md_text


def test_7br_fret_audit_cli_smoke(tmp_path, capsys):
    """`7br.py fret-audit <notes.mid> --json` runs cleanly and emits valid JSON."""
    import importlib
    import json as _json

    cli_mod = importlib.import_module("7br")
    mid_p = tmp_path / "notes.mid"
    mf = _make_midi(
        {
            "PART GUITAR": [(1920, 96, 120, 96), (2400, 98, 120, 96)],
            "PART KEYS": [(1920, 96, 240, 96), (2400, 98, 240, 96)],
        },
        bpm=120.0,
    )
    mf.save(str(mid_p))
    rc = cli_mod.main(["fret-audit", str(mid_p), "--json"])
    assert rc == 0
    out_obj = _json.loads(capsys.readouterr().out)
    assert out_obj["status"] == "ok"
    assert out_obj["guitar_flow_score"] >= 92.0
    assert out_obj["keys_5lane_flow_score"] >= 92.0


def test_phase2_ergonomic_expert_triads_promotion_and_downgrade():
    """
    build_guitar_5lane_track() promotes well-spaced 3-pitch-class downbeat chords to legal
    non-G+O Expert triads, while keeping power octaves, solos, and fast chords as dyads/singles,
    and reducing cleanly across Hard/Medium/Easy.
    """
    import numpy as np
    import pytakt as pt
    import guitar_charter as gc
    from charting_rules_and_profiles import is_legal_5lane_chord

    beat_ticks = np.arange(0, 64, dtype=np.int64) * 480
    # Synthetic guitar events (all >= 2.5s -> tick >= 1920 at 120 BPM):
    # - Bar 2 (1920): C-E-G resonant downbeat triad -> MUST promote to 3-note Expert triad
    # - Bar 3 (3840): R-5-R power-chord octave [48, 55, 60] -> only 2 pitch classes -> MUST stay 2-note dyad
    # - Bar 4 (5760): F-A-C resonant downbeat triad -> MUST promote to 3-note Expert triad
    # - Bar 5 (7680): G-B-D inside solo bar (_in_solo_bar=True) -> MUST stay <= 2 notes
    # - Bar 6 (9600, 9840): Fast 8th chord pair at 160 BPM? Keep clean 120 BPM spacing then test fast pair at 9600/9720
    events = [
        {"tick": 1920, "pitches": [48, 52, 55], "raw_dur": 480, "attack_rms": 0.8},
        {"tick": 2880, "pitches": [52], "raw_dur": 120, "attack_rms": 0.7},
        {"tick": 3840, "pitches": [48, 55, 60], "raw_dur": 480, "attack_rms": 0.8},
        {"tick": 4800, "pitches": [53], "raw_dur": 120, "attack_rms": 0.7},
        {"tick": 5760, "pitches": [53, 57, 60], "raw_dur": 480, "attack_rms": 0.8},
        {"tick": 6720, "pitches": [55], "raw_dur": 120, "attack_rms": 0.7},
        {"tick": 7680, "pitches": [55, 59, 62], "raw_dur": 480, "attack_rms": 0.8, "_in_solo_bar": True},
        {"tick": 9600, "pitches": [48, 52, 55], "raw_dur": 120, "attack_rms": 0.8},
        {"tick": 9720, "pitches": [53, 57, 60], "raw_dur": 120, "attack_rms": 0.8},
    ]
    score, _, _, _stats = gc.build_guitar_5lane_track(
        events,
        beat_ticks=beat_ticks,
        global_bpm=120.0,
        tk=1,
        ch=1,
        guitar_dial=5,
    )

    exp_by_t: dict[int, list[int]] = {}
    hard_by_t: dict[int, list[int]] = {}
    med_by_t: dict[int, list[int]] = {}
    easy_by_t: dict[int, list[int]] = {}
    for ev in score.stream():
        if not isinstance(ev, pt.NoteEvent):
            continue
        t_ev = int(ev.t)
        p = int(ev.n)
        if 96 <= p <= 100:
            exp_by_t.setdefault(t_ev, []).append(p - 96)
        elif 84 <= p <= 88:
            hard_by_t.setdefault(t_ev, []).append(p - 84)
        elif 72 <= p <= 76:
            med_by_t.setdefault(t_ev, []).append(p - 72)
        elif 60 <= p <= 64:
            easy_by_t.setdefault(t_ev, []).append(p - 60)

    assert len(exp_by_t[1920]) == 3
    assert len(exp_by_t[3840]) == 2  # power octave stays dyad
    assert len(exp_by_t[5760]) == 3
    assert len(exp_by_t[7680]) <= 2  # solo bar stays <= 2 notes
    assert len(exp_by_t[9600]) <= 2  # fast 120t chord transition stays <= 2 notes

    for t_e, lanes_e in exp_by_t.items():
        assert is_legal_5lane_chord("PART GUITAR", "EXPERT", lanes_e), f"Illegal Expert chord at {t_e}: {lanes_e}"
    for d_nm, d_map in (("HARD", hard_by_t), ("MEDIUM", med_by_t), ("EASY", easy_by_t)):
        for t_d, lanes_d in d_map.items():
            assert len(lanes_d) <= 2, f"{d_nm} should have 0 triads at {t_d}: {lanes_d}"
            assert is_legal_5lane_chord("PART GUITAR", d_nm, lanes_d), f"Illegal {d_nm} chord at {t_d}: {lanes_d}"


def test_harmonic_chroma_triad_detection_and_riff_lock_propagation():
    """
    1. _detect_harmonic_chroma_triad_pitch() detects genuine C-E-G / A-C-E triads from
       sieved CQT energy while rejecting pure 2-note power chords (C-G + octave C).
    2. lock_repeating_riffs() on PART GUITAR propagates ergonomic 3-note triads onto
       matching repeated chorus 2-note chords and never downgrades 3-note triads to dyads.
    """
    import numpy as np
    import guitar_charter as gc
    import human_feel_coach as hfc

    midi_min = 40  # E2
    n_bins = 49
    # C3 (48 -> bin 8), G3 (55 -> bin 15), E3 (52 -> bin 12)
    sieved_triad = np.full(n_bins, 0.05, dtype=np.float64)
    sieved_triad[8] = 1.00   # C3
    sieved_triad[15] = 0.85  # G3
    sieved_triad[12] = 0.62  # E3 (major 3rd)
    det_p = gc._detect_harmonic_chroma_triad_pitch(sieved_triad, 8, 15, midi_min, guitar_dial=5)
    assert det_p == 52

    # Pure power chord C3 + G3 + C4 octave (bin 20) -> no 3rd pitch class -> None
    sieved_power = np.full(n_bins, 0.05, dtype=np.float64)
    sieved_power[8] = 1.00
    sieved_power[15] = 0.85
    sieved_power[20] = 0.80  # C4 octave
    assert gc._detect_harmonic_chroma_triad_pitch(sieved_power, 8, 15, midi_min, guitar_dial=5) is None

    # Riff-Lock propagation: 4-bar canonical window (Bars 1-4) has a legal triad at Beat 1;
    # repeated 4-bar window (Bars 5-8) has matching 2-note dyad at Beat 1 -> MUST propagate 3-note triad!
    # Also Bar 9-12 vs Bar 13-16: later window has triad while earlier has dyad -> MUST NOT downgrade triad!
    def _make_win_events(bar_offset_ticks: int, first_lanes: list[int], later_lanes: list[int] | None = None):
        evs_w = []
        pattern = [
            (0, first_lanes, [48, 52, 55] if len(first_lanes) == 3 else [48, 55]),
            (480, [0], [48]),
            (960, [1], [50]),
            (1440, [2], [52]),
            (1920, later_lanes or [1, 3], [53, 57]),
            (2400, [1], [50]),
            (2880, [2], [52]),
            (3360, [3], [55]),
            (3840, [0], [48]),
            (4800, [1], [50]),
        ]
        for dt_w, lns, ps in pattern:
            evs_w.append(
                {
                    "tick": bar_offset_ticks + dt_w,
                    "L": 120,
                    "lanes": list(lns),
                    "pitches": list(ps),
                }
            )
        return evs_w

    w1 = _make_win_events(0, [0, 1, 2])         # Bar 1-4 canonical triad GRY
    w2 = _make_win_events(4 * 1920, [0, 2])      # Bar 5-8 drifted to dyad GY -> propagate to GRY!
    locked_evs, lock_log = hfc.lock_repeating_riffs(
        w1 + w2,
        tempo_bpm=120.0,
        total_ticks=8 * 1920,
        instrument="PART GUITAR",
    )
    assert lock_log["locked_windows_count"] >= 1
    by_tick = {int(e["tick"]): e["lanes"] for e in locked_evs}
    assert by_tick[4 * 1920] == [0, 1, 2]

    # Ensure 2 -> 3 in opposite direction NEVER downgrades an existing 3-note triad
    w3 = _make_win_events(0, [0, 2])             # Bar 1-4 dyad GY
    w4 = _make_win_events(4 * 1920, [0, 1, 2])   # Bar 5-8 already has triad GRY -> preserve GRY!
    locked_evs_2, _ = hfc.lock_repeating_riffs(
        w3 + w4,
        tempo_bpm=120.0,
        total_ticks=8 * 1920,
        instrument="PART GUITAR",
    )
    by_tick_2 = {int(e["tick"]): e["lanes"] for e in locked_evs_2}
    assert by_tick_2[4 * 1920] == [0, 1, 2]


def test_spread_triads_and_chord_progression_variation(tmp_path):
    """
    Verify:
      1. evaluate_triad_candidate() returns ranked_details covering all 7 legal RB3 triads.
      2. A shifting 4-chord progression (F -> G7 -> Am7 -> Cmaj) promoted with
         _apply_ergonomic_expert_triads(..., guitar_dial=5) yields >= 3 triads, >= 2 distinct shapes,
         at least 1 legal spread triad (GRB/GYB/RBO/RYO), monotonic upward contour, 0 G+O triads,
         and 100.0% Guitar Flow with 0 ILLC/TCHN/REGP flags.
      3. Identical-harmony chords spaced 480 ticks apart respect the 960-tick cooldown and retain
         shape consistency on the next half-bar hit.
      4. A wide-voiced sus4/1-4 chord selects a legal spread triad shape.
    """
    import guitar_charter as gc
    from charting_rules_and_profiles import LEGAL_GUITAR_BASS_3NOTE_CHORDS, is_legal_5lane_chord

    SPREAD_TRIADS = {(0, 1, 3), (0, 2, 3), (1, 2, 4), (1, 3, 4)}

    # 1. ranked_details contract
    probe = evaluate_triad_candidate(prev_lanes=[0, 1], next_lanes=[2, 3], dt_prev_ms=500.0, dt_next_ms=500.0)
    assert "ranked_details" in probe
    assert len(probe["ranked_details"]) == len(LEGAL_GUITAR_BASS_3NOTE_CHORDS)
    for item in probe["ranked_details"]:
        assert {"shape", "cost", "ergonomic", "flags"}.issubset(item.keys())

    # 2. Shifting 4-chord progression -> multiple distinct triad shapes + spread triad + 100% flow
    evs = [
        {"tick": 1920, "raw_dur": 480, "pitches": [41, 45, 48], "local_bpm": 120.0, "attack_rms": 0.25},      # F
        {"tick": 2880, "raw_dur": 480, "pitches": [43, 50, 55, 59], "local_bpm": 120.0, "attack_rms": 0.25},  # G (wide)
        {"tick": 3840, "raw_dur": 480, "pitches": [45, 52, 57, 60], "local_bpm": 120.0, "attack_rms": 0.25},  # Am7 (wide)
        {"tick": 4800, "raw_dur": 480, "pitches": [48, 55, 60, 64], "local_bpm": 120.0, "attack_rms": 0.25},  # C (wide)
    ]
    pre_lanes = [[0, 1], [0, 3], [1, 3], [2, 4]]
    # Add 6 power-chord octave dyads later so cap (35% of 10 = 4) allows all 4 progression triads
    for k in range(6):
        evs.append({"tick": 6720 + k * 960, "raw_dur": 240, "pitches": [40, 47, 52], "local_bpm": 120.0, "attack_rms": 0.20})
        pre_lanes.append([0, 2])
    phrase_ids = [1] * len(evs)

    promoted = gc._apply_ergonomic_expert_triads(
        evs,
        pre_lanes,
        phrase_ids,
        allow_guitar_triads=True,
        triad_cooldown_ticks=1920,
        triad_beat_mod=1920,
        ticks_per_measure=1920,
        global_bpm=120.0,
        med_attack_rms=0.20,
        guitar_dial=5,
    )
    assert promoted >= 3
    prog_triads = [tuple(pre_lanes[idx]) for idx in range(4) if len(pre_lanes[idx]) == 3]
    assert len(prog_triads) >= 3
    assert len(set(prog_triads)) >= 2
    assert any(sh in SPREAD_TRIADS for sh in prog_triads), f"Expected at least one spread triad in {prog_triads}"
    centroids = [sum(sh) / 3.0 for sh in prog_triads]
    assert centroids == sorted(centroids), f"Expected monotonic upward contour, got {prog_triads}"
    for sh in prog_triads:
        assert not ({0, 4}.issubset(sh))
        assert is_legal_5lane_chord("PART GUITAR", "EXPERT", sh)

    # Full Guitar Flow verification on the resulting Expert notes
    midi_notes = [
        (int(ev["tick"]), 96 + int(ln), 60, 96)
        for ev, lns in zip(evs, pre_lanes)
        for ln in lns
    ]
    mid_p = tmp_path / "prog_triads.mid"
    _make_midi({"PART GUITAR": midi_notes}, bpm=120.0).save(str(mid_p))
    qa = evaluate_guitar_playability(str(mid_p))
    assert qa["guitar_flow_score"] == 100.0
    assert qa["illegal_chord_count"] == 0
    assert qa["triad_chain_count"] == 0
    assert qa["regrip_count"] == 0

    # 3. Identical repeated harmony spaced 480t apart respects 960t cooldown and stays consistent
    rep_evs = [
        {"tick": 1920, "raw_dur": 240, "pitches": [48, 52, 55], "local_bpm": 120.0, "attack_rms": 0.25},
        {"tick": 2400, "raw_dur": 240, "pitches": [48, 52, 55], "local_bpm": 120.0, "attack_rms": 0.25},
        {"tick": 2880, "raw_dur": 240, "pitches": [48, 52, 55], "local_bpm": 120.0, "attack_rms": 0.25},
    ]
    rep_lanes = [[1, 3], [1, 3], [1, 3]]
    for k in range(7):
        rep_evs.append({"tick": 4800 + k * 960, "raw_dur": 240, "pitches": [40, 47, 52], "local_bpm": 120.0, "attack_rms": 0.20})
        rep_lanes.append([0, 2])
    gc._apply_ergonomic_expert_triads(
        rep_evs,
        rep_lanes,
        [1] * len(rep_evs),
        allow_guitar_triads=True,
        triad_cooldown_ticks=1920,
        triad_beat_mod=1920,
        ticks_per_measure=1920,
        global_bpm=120.0,
        med_attack_rms=0.20,
        guitar_dial=5,
    )
    assert len(rep_lanes[0]) == 3
    assert len(rep_lanes[1]) == 2  # +480t same harmony blocked by 960t cooldown
    assert tuple(rep_lanes[2]) == tuple(rep_lanes[0])

    # 4. Wide-voiced sus4 / 1-4 chord selects a legal spread triad
    wide_res = evaluate_triad_candidate(prev_lanes=None, next_lanes=None, preferred_root_lane=0)
    wide_shape, _ = gc._choose_musical_triad_shape(
        wide_res["ranked_details"],
        pitches=(45, 52, 57, 62),  # A2-E3-A3-D4 wide sus4 (ds=17, 1-4 GB outer frame)
        base_lanes=[0, 3],
        prev_triad_info=None,
        t_cur=1920,
        progression_window_ticks=3840,
        max_cost=3.5,
    )
    assert wide_shape in SPREAD_TRIADS, f"Expected spread triad for wide sus4 chord, got {wide_shape}"
