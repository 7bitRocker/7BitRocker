"""
Unit & Integration Tests for Instrument-Specific Charting Rules & EMHX Difficulty Reduction Profiles
(`charting_rules_and_profiles.py`, `guitar_charter.py`, `bass_charter.py`, `tempo_and_drums.py`,
`keys_and_synths.py`, `difficulty_reducer.py`, `package_song.py`, and `auditor.py`).
"""

from __future__ import annotations

import ast
import os
import numpy as np
import mido
import pytakt as pt
import soundfile as sf
from pytakt import EventList, MetaEvent, NoteEvent, Pitch

import auditor as aud
import bass_charter as bc
import charting_rules_and_profiles as crp
import difficulty_reducer as dr
import guitar_and_bass as gb
import guitar_charter as gc
import keys_and_synths as ks
import package_song as pkg
import stitch_album as sa
import tempo_and_drums as td
import vocals_and_harmonies as vh


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_global_constants_and_profiles_single_source_of_truth():
    """Verify Part 1 constants, `EXPERT_CHARTING_RULES`, `DIFFICULTY_REDUCTION_PROFILES`, and helpers."""
    assert crp.TPQN == 480
    assert crp.TICKS_128TH == 15
    assert crp.TICKS_64TH == 30
    assert crp.TICKS_32ND == 60
    assert crp.TICKS_16TH == 120
    assert crp.TICKS_TRIPLET_16TH == 160
    assert crp.TICKS_8TH == 240
    assert crp.TICKS_DOTTED_8TH == 360
    assert crp.TICKS_QUARTER == 480
    assert crp.TICKS_5_16TH == 600
    assert crp.TICKS_HALF == 960
    assert crp.TICKS_BAR_4_4 == 1920

    assert crp.MIN_BPM == 40.0
    assert crp.MAX_BPM == 300.0
    assert crp.HARD_MIN_FIRST_GEM_SEC == 2.50
    assert crp.RECOMMENDED_FIRST_GEM_SEC == 3.50
    assert crp.DEFAULT_VELOCITY == 96
    assert 41 <= crp.HARD_LANE_VELOCITY <= 50 and crp.HARD_LANE_VELOCITY == 45
    assert crp.OVERDRIVE_BEAT_SPACING == 40

    # Verify all 5 Expert instrument rule specs exist with required flags
    assert set(crp.EXPERT_CHARTING_RULES.keys()) == {
        "GUITAR",
        "BASS",
        "DRUMS",
        "KEYS_5LANE",
        "PRO_KEYS_25",
    }
    g_rules = crp.EXPERT_CHARTING_RULES["GUITAR"]
    assert g_rules["single_part_focus"] is True
    assert g_rules["allow_overlapping_gems"] is False
    assert g_rules["forbid_go_3note_chords"] is True
    assert g_rules["palm_mute_and_pickup_to_single_root"] is True
    assert g_rules["pitch_bend_leading_16th"] is True
    assert g_rules["sustain_min_ticks_by_bpm"] == [(100, 241), (160, 361), (300, 600)]
    assert g_rules["sustain_gap_ticks_by_bpm"] == [(70, 60), (160, 120), (300, 240)]

    b_rules = crp.EXPERT_CHARTING_RULES["BASS"]
    assert b_rules["section_independent_octave_wrapping"] is True
    assert b_rules["monophonic_priority"] is True
    assert b_rules["max_chord_notes"] == 2
    assert b_rules["forbid_open_note_chords"] is True
    assert b_rules["forbid_consecutive_open_hopos"] is True

    d_rules = crp.EXPERT_CHARTING_RULES["DRUMS"]
    assert d_rules["default_ybg_is_cymbal"] is True
    assert d_rules["forbid_arm_crossovers"] is True
    assert d_rules["disco_flip_16th_hats"] is True
    assert d_rules["thin_1x_double_bass"] is True
    assert d_rules["fill_collision_guards"] is True
    assert d_rules["roll_lane_max_subdivision_ticks"] == 60
    assert d_rules["flam_mappings"]["snare"] == ("R", "Y_TOM")

    k5_rules = crp.EXPERT_CHARTING_RULES["KEYS_5LANE"]
    assert k5_rules["decouple_from_pro_keys"] is True
    assert k5_rules["allow_go_3note_chords"] is True
    assert k5_rules["max_overlapping_sustains"] == 3
    assert k5_rules["chord_release_gap_ticks_by_bpm"] == [
        (60, 120),
        (120, 240),
        (160, 360),
        (239, 480),
        (300, 720),
    ]
    assert k5_rules["allow_forced_hopo"] is False

    pk_rules = crp.EXPERT_CHARTING_RULES["PRO_KEYS_25"]
    assert pk_rules["pitch_range"] == (48, 72)
    assert pk_rules["valid_white_key_shifts"] == {
        0: (48, 64),
        2: (50, 65),
        4: (52, 67),
        5: (53, 69),
        7: (55, 71),
        9: (57, 72),
    }
    assert pk_rules["expert_transcription_accuracy_mode"] is True
    assert pk_rules["isolate_markers_to_expert"] is True

    # Verify EMHX profiles across all 4 instrument families
    assert set(crp.DIFFICULTY_REDUCTION_PROFILES.keys()) == {
        "GUITAR_BASS",
        "DRUMS",
        "KEYS_5LANE",
        "PRO_KEYS_25",
    }
    for fam, mat in crp.DIFFICULTY_REDUCTION_PROFILES.items():
        assert set(mat.keys()) == {"EXPERT", "HARD", "MEDIUM", "EASY"}, fam
    for diff_k in ("EXPERT", "HARD", "MEDIUM", "EASY"):
        assert crp.DIFFICULTY_REDUCTION_PROFILES["KEYS_5LANE"][diff_k]["active_fret_count"] == 5
        assert crp.DIFFICULTY_REDUCTION_PROFILES["KEYS_5LANE"][diff_k]["active_lanes"] == (0, 1, 2, 3, 4)

    # Verify BPM helpers & chord legality matrix
    assert crp.get_guitar_sustain_min_ticks(90.0) == 241
    assert crp.get_guitar_sustain_min_ticks(120.0) == 361
    assert crp.get_guitar_sustain_min_ticks(180.0) == 600
    assert crp.get_guitar_sustain_gap_ticks(65.0) == 60
    assert crp.get_guitar_sustain_gap_ticks(120.0) == 120
    assert crp.get_guitar_sustain_gap_ticks(180.0) == 240
    assert [crp.get_keys_chord_release_gap_ticks(b) for b in (55, 110, 150, 200, 260)] == [
        120,
        240,
        360,
        480,
        720,
    ]

    assert crp.is_legal_5lane_chord("PART GUITAR", "EXPERT", [0, 2, 4]) is False
    assert crp.is_legal_5lane_chord("PART KEYS", "EXPERT", [0, 2, 4]) is True
    assert crp.is_legal_5lane_chord("PART KEYS", "HARD", [0, 2, 4]) is True
    assert crp.is_legal_5lane_chord("PART GUITAR", "HARD", [0, 4]) is False
    assert crp.is_legal_5lane_chord("PART GUITAR", "MEDIUM", [0, 3]) is False
    assert crp.is_legal_5lane_chord("PART KEYS", "MEDIUM", [0, 4]) is True
    assert crp.is_legal_5lane_chord("PART GUITAR", "EASY", [0, 1]) is False
    assert crp.is_legal_5lane_chord("PART KEYS", "EASY", [0, 1]) is False


def test_green_tier_ast_hygiene_and_pure_dsp_guardrails():
    """Verify AST compilation across all workspace Python modules and pure-DSP Stage 3 hygiene."""
    py_files = [
        os.path.join(ROOT_DIR, fn)
        for fn in os.listdir(ROOT_DIR)
        if fn.endswith(".py")
    ] + [
        os.path.join(ROOT_DIR, "tests", fn)
        for fn in os.listdir(os.path.join(ROOT_DIR, "tests"))
        if fn.endswith(".py")
    ]
    assert len(py_files) >= 13

    for path in py_files:
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=path)
        if os.path.basename(path) == "charting_rules_and_profiles.py":
            allowed_stdlib = (
                "typing",
                "__future__",
                "dataclasses",
                "importlib",
                "json",
                "os",
                "shutil",
                "subprocess",
                "sys",
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name in allowed_stdlib
                elif isinstance(node, ast.ImportFrom):
                    assert node.module in allowed_stdlib

    forbidden_neural = (
        "basic_pitch",
        "onnxruntime",
        "predict_basic_pitch_guitar_notes",
        "infer_presong_guitar_sections",
        "arbitrate_section_guitar_role",
        "compute_section_swing_ratio",
        "compute_monotonic_scale_wrap_lanes",
    )
    for pure_mod in ("guitar_charter.py", "bass_charter.py", "guitar_and_bass.py"):
        with open(os.path.join(ROOT_DIR, pure_mod), "r", encoding="utf-8") as f:
            txt = f.read()
        for bad in forbidden_neural:
            assert bad not in txt, f"Forbidden token '{bad}' found in {pure_mod}"


def test_guitar_and_bass_expert_rules_and_emhx_reduction():
    """Verify Guitar & Bass Expert anti-patterns and `GUITAR_BASS` EMHX difficulty reductions."""
    # 1. Ban G-R-O / G-Y-O / G-B-O 3-note chords and 4+ chords on Guitar; cap Bass at <=2 notes
    for bad_go in ([0, 1, 4], [0, 2, 4], [0, 3, 4], [0, 1, 2, 3, 4]):
        san = gc.sanitize_guitar_chord_lanes(bad_go, is_bass=False)
        assert len(san) <= 3 and not (len(san) == 3 and 0 in san and 4 in san)
    assert gc.sanitize_guitar_chord_lanes([0, 2, 3], is_bass=True) == [0, 2]
    assert gc.sanitize_guitar_chord_lanes([0, 4], is_bass=True) == [0, 3]

    # 2. Discrete pitch-bend leading 16th note + Forced HOPO (101) & palm-mute/pickup single-root collapse
    beat_ticks = np.arange(0, 64, dtype=np.int64) * 480
    gtr_evs = [
        {"tick": 3840, "pitches": [52, 59], "raw_dur": 240, "attack_rms": 0.7, "is_palm_mute": True},
        {"tick": 4560, "pitches": [55, 62], "raw_dur": 240, "attack_rms": 0.8},  # 8th pickup before 4800 strong-beat chord
        {"tick": 4800, "pitches": [57, 64], "raw_dur": 480, "attack_rms": 0.9},
        {"tick": 5760, "pitches": [64], "raw_dur": 480, "attack_rms": 0.85, "is_pitch_bend": True, "bend_semitones": 2},
    ]
    gtr_trk, _, _, _ = gc.build_guitar_5lane_track(gtr_evs, beat_ticks=beat_ticks, global_bpm=120.0, tk=1, ch=1)
    exp_by_t: dict[int, list[int]] = {}
    hopo_101: set[int] = set()
    for ev in gtr_trk:
        if isinstance(ev, NoteEvent):
            if 96 <= int(ev.n) <= 100:
                exp_by_t.setdefault(int(ev.t), []).append(int(ev.n) - 96)
            elif int(ev.n) == 101:
                hopo_101.add(int(ev.t))
    assert len(exp_by_t[3840]) == 1, "Palm-muted chord must collapse to single root note"
    assert len(exp_by_t[4800]) >= 2
    assert len(exp_by_t[4560]) == 1 and exp_by_t[4560][0] == min(exp_by_t[4800]), "Pickup must align to target chord root"
    assert 5640 in exp_by_t and len(exp_by_t[5640]) == 1, "Discrete bend must emit leading 16th at t-120"
    assert exp_by_t[5640][0] == exp_by_t[5760][0] - 1 and 5760 in hopo_101

    # 3. Chord start/end alignment & zero-overlap guard
    misaligned = [
        NoteEvent(t=3840, n=Pitch(96), L=600, v=96, tk=1, ch=1),
        NoteEvent(t=3840, n=Pitch(98), L=420, v=96, tk=1, ch=1),
        NoteEvent(t=4080, n=Pitch(99), L=120, v=96, tk=1, ch=1),
    ]
    gc.enforce_chord_alignment_and_zero_overlaps(misaligned)
    assert misaligned[0].L == misaligned[1].L and (3840 + int(misaligned[0].L)) < 4080

    # 4. Bass section-independent octave wrapping & open-note chord / consecutive open HOPO guards
    raw_open_evs = [
        {"tick": 3840, "pitches": [28, 40], "is_open_note": True, "raw_dur": 240},
        {"tick": 4080, "pitches": [28], "is_open_note": True, "is_hopo": True, "force_hopo": True, "raw_dur": 240},
    ]
    clean_open = bc.sanitize_bass_open_notes_and_hopos(raw_open_evs)
    assert len(clean_open[0]["pitches"]) == 1
    assert clean_open[1].get("is_hopo") is False and clean_open[1].get("force_hopo") is False
    assert clean_open[1].get("forbid_hopo") is True

    bass_sec_evs = [
        {"tick": 3840 + i * 480, "pitches": [36 + (i % 4) * 2], "raw_dur": 360, "section_id": "verse"}
        for i in range(8)
    ] + [
        {"tick": 7680 + i * 480, "pitches": [48 + (i % 4) * 2], "raw_dur": 360, "section_id": "chorus"}
        for i in range(8)
    ]
    b_trk, _, _, _ = bc.build_bass_5lane_track(bass_sec_evs, beat_ticks=beat_ticks, global_bpm=120.0, tk=2, ch=2)
    chorus_lanes = [
        int(ev.n) - 96
        for ev in b_trk
        if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100 and int(ev.t) >= 7680
    ]
    assert min(chorus_lanes) <= 1 and len(set(chorus_lanes)) >= 3, "Chorus octave shift must wrap independently"

    # 5. GUITAR_BASS EMHX Reduction (`reduce_5lane_difficulties`) at 168 BPM & >=170 BPM
    resolved_fast: list[dict] = []
    # Bar 2 (3840..5760): continuous 8ths (>160 BPM 4th-8th drop + G->O 8th jump at 3840->4080)
    bar2_lanes = [[0], [4], [1], [2], [0, 2, 4], [1, 4], [0, 4], [3]]
    for idx_8, ln in enumerate(bar2_lanes):
        resolved_fast.append(
            {"tick": 3840 + idx_8 * 240, "lanes": ln, "L": 120, "raw_dur": 200, "local_bpm": 168.0}
        )
    # Bar 4 (7680..): 16th triplet (7680, 7760, 7840) + chord-to-chord HOPO + upper-box R-Y-B-O phrase after >=960t rest
    resolved_fast.extend(
        [
            {"tick": 7680, "lanes": [0], "L": 60, "raw_dur": 60, "local_bpm": 168.0},
            {"tick": 7760, "lanes": [1], "L": 60, "raw_dur": 60, "local_bpm": 168.0},
            {"tick": 7840, "lanes": [2], "L": 60, "raw_dur": 60, "local_bpm": 168.0},
            {"tick": 8160, "lanes": [0, 2], "L": 120, "raw_dur": 120, "local_bpm": 168.0},
            {"tick": 8400, "lanes": [1, 3], "L": 600, "raw_dur": 720, "was_hopo": True, "local_bpm": 168.0},
            # Rest >= 1920t -> Bar 6 (11520..): high-fret phrase
            {"tick": 11520, "lanes": [2, 4], "L": 720, "raw_dur": 840, "local_bpm": 168.0},
            {"tick": 12480, "lanes": [3], "L": 600, "raw_dur": 720, "local_bpm": 168.0},
            {"tick": 13440, "lanes": [4], "L": 600, "raw_dur": 720, "local_bpm": 168.0},
            {"tick": 14400, "lanes": [2], "L": 600, "raw_dur": 720, "local_bpm": 168.0},
        ]
    )
    red_evs, counts = dr.reduce_5lane_difficulties(
        resolved_fast,
        min_sustain_ticks=600,
        sustain_gap_ticks=240,
        tk=1,
        ch=1,
        global_bpm=168.0,
        emit_ld_range_shift=True,
    )
    hard_by_t: dict[int, list[int]] = {}
    med_by_t: dict[int, list[int]] = {}
    easy_by_t: dict[int, list[int]] = {}
    pitches_emitted = set()
    ld_texts = []
    for ev in red_evs:
        if isinstance(ev, MetaEvent) and getattr(ev, "mtype", None) == pt.M_TEXT:
            ld_texts.append(str(ev.value))
        elif isinstance(ev, NoteEvent):
            p = int(ev.n)
            pitches_emitted.add(p)
            if 84 <= p <= 88:
                hard_by_t.setdefault(int(ev.t), []).append(p - 84)
            elif 72 <= p <= 76:
                med_by_t.setdefault(int(ev.t), []).append(p - 72)
            elif 60 <= p <= 64:
                easy_by_t.setdefault(int(ev.t), []).append(p - 60)

    # Zero Forced HOPO/Strum markers on Medium & Easy
    assert pitches_emitted.isdisjoint({65, 66, 77, 78})
    assert any("[ld_range_shift 1 " in s for s in ld_texts)
    assert any("[ld_range_shift 0 " in s for s in ld_texts)

    # Hard: < 8 8ths kept in Bar 2 (>160 BPM 4th-8th drop), no 3-note or [0,4] chords, no 8th 0->4 jump, 2 of 3 triplet notes kept
    bar2_hard_t = [t for t in sorted(hard_by_t) if 3840 <= t < 5760]
    assert len(bar2_hard_t) <= 6
    for t_h, ls_h in hard_by_t.items():
        sh = sorted(set(ls_h))
        assert len(sh) <= 2 and sh != [0, 4]
    triplet_hard = [t for t in (7680, 7760, 7840) if t in hard_by_t]
    assert len(triplet_hard) == 2

    # Medium (<170 BPM): retains >=1 narrow 1-2/1-3 chord, zero 1-4/1-5/3-note chords, and all 5 Expert colors represented
    assert counts["Medium"]["chords"] >= 1
    for t_m, ls_m in med_by_t.items():
        sm = sorted(set(ls_m))
        assert len(sm) <= 2 and (sm[-1] - sm[0]) <= 2
    assert {l for ls in med_by_t.values() for l in ls} == {0, 1, 2, 3, 4}

    # Easy: ZERO chords and all 5 Expert colors represented via Lane Consistency
    assert counts["Easy"]["chords"] == 0
    assert all(len(set(ls_e)) == 1 for ls_e in easy_by_t.values())
    assert {l for ls in easy_by_t.values() for l in ls} == {0, 1, 2, 3, 4}

    # At >= 170 BPM, Medium collapses all chords to single notes
    _, counts_175 = dr.reduce_5lane_difficulties(resolved_fast, global_bpm=175.0, tk=1, ch=1)
    assert counts_175["Medium"]["chords"] == 0


def test_drums_expert_rules_and_emhx_reduction():
    """Verify Drum Expert anti-crossover, flams, roll cap, Disco Flip, and EMHX reductions."""
    # 1. Anti-crossover 4/5/6-tom descending wrap (Left Hand to Yellow 0 first)
    assert td.wrap_descending_tom_fill_ranks(
        [0, 1, 2, 2], [380.0, 300.0, 220.0, 170.0], [3840, 3960, 4080, 4200]
    ) == [0, 1, 0, 2]
    assert td.wrap_descending_tom_fill_ranks(
        [0, 1, 2, 2, 2], [400.0, 330.0, 260.0, 200.0, 155.0], [3840, 3960, 4080, 4200, 4320]
    ) == [0, 1, 0, 1, 2]
    assert td.wrap_descending_tom_fill_ranks(
        [0, 1, 2, 2, 2, 2],
        [410.0, 350.0, 290.0, 235.0, 185.0, 145.0],
        [3840, 3960, 4080, 4200, 4320, 4440],
    ) == [0, 1, 2, 0, 1, 2]

    # 2. Post-Green-Floor-Tom fill crash anti-crossover (Blue 99 downbeat -> Green Crash 100)
    toms_in = {
        5280: (Pitch(99), Pitch(111), "Tom_B"),
        5520: (Pitch(100), Pitch(112), "Tom_G"),
    }
    _, _, rides_out, crashes_out, _, _ = td.apply_expert_drum_playability_vetoes(
        snare_ticks=[],
        hihat_ticks=[],
        ride_ticks=[5760],
        crash_ticks=[],
        tom_assignments=toms_in,
        global_bpm=120.0,
    )
    assert 5760 in crashes_out and 5760 not in rides_out

    # 3. Flam mappings & 32nd-note (60t) roll-lane subdivision cap
    assert td.resolve_drum_flam_pitches("snare") == ([97, 98], [110])
    assert td.resolve_drum_flam_pitches("tom", 0) == ([98, 99], [110, 111])
    assert td.resolve_drum_flam_pitches("double_crash", 0) == ([98, 100], [])

    roll_lane = [NoteEvent(t=3840, n=Pitch(126), L=240, v=45, tk=3, ch=9)]
    sub32_roll = [
        NoteEvent(t=3840 + k * 30, n=Pitch(97), L=30, v=96, tk=3, ch=9) for k in range(8)
    ]
    capped_roll = td.enforce_drum_roll_lane_subdivision_cap(sub32_roll, roll_lane)
    kept_roll_t = sorted(int(e.t) for e in capped_roll)
    assert all((kept_roll_t[i] - kept_roll_t[i - 1]) >= 60 for i in range(1, len(kept_roll_t)))

    # 4. Disco Flip `[mix 3 drums0d]` on Expert + Hard Disco Un-Flip & EMHX Drum Reductions
    disco_raw: list[NoteEvent] = []
    # Bars 2 & 3 (3840..7680): 16th Yellow Hi-Hats (98) + Red Snare (97) on beats 2 & 4 + Kick (96) on 1 & 3 (quiet/no crashes!)
    for bar_i in (2, 3):
        b0 = bar_i * 1920
        for s16 in range(16):
            tk_s = b0 + s16 * 120
            if tk_s in (b0 + 480, b0 + 1440):
                disco_raw.append(NoteEvent(t=tk_s, n=Pitch(97), L=60, v=96, tk=3, ch=9))
            else:
                disco_raw.append(NoteEvent(t=tk_s, n=Pitch(98), L=60, v=96, tk=3, ch=9))
            if tk_s in (b0, b0 + 960):
                disco_raw.append(NoteEvent(t=tk_s, n=Pitch(96), L=60, v=96, tk=3, ch=9))
    # Bar 4 (7680..9600): Loud chorus bar with Crash (100) + 8th Blue Rides (99) + ghost snares (v=60) + off-beat kicks
    b4 = 7680
    disco_raw.extend(
        [
            NoteEvent(t=b4, n=Pitch(96), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4, n=Pitch(100), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 240, n=Pitch(99), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 360, n=Pitch(96), L=60, v=96, tk=3, ch=9),  # Off-beat 16th kick between RH rides!
            NoteEvent(t=b4 + 480, n=Pitch(97), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 480, n=Pitch(99), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 600, n=Pitch(97), L=60, v=60, tk=3, ch=9),  # Ghost snare 1
            NoteEvent(t=b4 + 720, n=Pitch(99), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 840, n=Pitch(97), L=60, v=60, tk=3, ch=9),  # Ghost snare 2
            NoteEvent(t=b4 + 960, n=Pitch(96), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 960, n=Pitch(99), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 1200, n=Pitch(99), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 1440, n=Pitch(97), L=60, v=96, tk=3, ch=9),
            NoteEvent(t=b4 + 1440, n=Pitch(99), L=60, v=96, tk=3, ch=9),
        ]
    )
    # Bar 5 (9600..11520): Tom Fill with kicks inside fill
    b5 = 9600
    for step_f, (gem_f, tom_m) in enumerate([(98, 110), (98, 110), (99, 111), (100, 112)]):
        tf = b5 + step_f * 240
        disco_raw.append(NoteEvent(t=tf, n=Pitch(96), L=60, v=96, tk=3, ch=9))
        disco_raw.append(NoteEvent(t=tf, n=Pitch(gem_f), L=60, v=96, tk=3, ch=9))
        disco_raw.append(NoteEvent(t=tf, n=Pitch(tom_m), L=60, v=96, tk=3, ch=9))

    # Bar 6 (11520..13440): Quiet quarter-hat verse bar (4 hats < 6, 0 crashes/rides, Kick on 1&3, Snare on 2&4)
    b6 = 11520
    for q_step in range(4):
        tq = b6 + q_step * 480
        disco_raw.append(NoteEvent(t=tq, n=Pitch(98), L=60, v=96, tk=3, ch=9))
        if q_step in (0, 2):
            disco_raw.append(NoteEvent(t=tq, n=Pitch(96), L=60, v=96, tk=3, ch=9))
        else:
            disco_raw.append(NoteEvent(t=tq, n=Pitch(97), L=60, v=96, tk=3, ch=9))

    flipped_notes, disco_meta, flip_cnt = td.apply_disco_flip_to_expert_drums(disco_raw, tk=3, ch=9)
    assert flip_cnt == 2
    meta_vals = [str(m.value) for m in disco_meta]
    assert "[mix 3 drums0d]" in meta_vals and "[mix 3 drums0]" in meta_vals
    # Inside Bar 2 (3840..5760), Expert Hi-Hats are flipped to Red (97) and beat-2 Snare (4320) is Yellow+110!
    bar2_pitches_at_4320 = {int(e.n) for e in flipped_notes if int(e.t) == 4320}
    assert {98, 110}.issubset(bar2_pitches_at_4320)

    red_drm, d_counts = dr.reduce_drum_difficulties(
        list(flipped_notes) + list(disco_meta), global_bpm=148.0, tk=3, ch=9
    )
    hard_d: dict[int, list[int]] = {}
    med_d: dict[int, list[int]] = {}
    easy_d: dict[int, list[int]] = {}
    for ev in red_drm:
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            if 84 <= p <= 88:
                hard_d.setdefault(int(ev.t), []).append(p - 84)
            elif 72 <= p <= 76:
                med_d.setdefault(int(ev.t), []).append(p - 72)
            elif 60 <= p <= 64:
                easy_d.setdefault(int(ev.t), []).append(p - 60)

    # Hard un-flips Bar 2 beat 2 (4320) back to Red Snare (1) + Yellow 8th Hat (2) and removes fill kicks in Bar 5
    assert 1 in hard_d.get(4320, []), f"Expected Hard un-flipped Red Snare at 4320, got {hard_d.get(4320)}"
    assert not any(0 in hard_d.get(t, []) for t in hard_d if 9600 <= t < 10560), "Hard must strip kicks from fills"

    # Medium at 148 BPM (>= 140 BPM): zero 3-limb hits, zero fill kicks, zero off-quarter kicks (>105 BPM),
    # and RH timekeeping reduced from continuous 8ths to quarter notes
    for t_m, ls_m in med_d.items():
        assert len(set(ls_m)) <= 2
        if 9600 <= t_m < 10560:
            assert 0 not in ls_m
        elif 0 in ls_m:
            assert (t_m % 480) == 0, f"Medium emitted off-quarter kick at {t_m} at 148 BPM"

    # Easy: 0 Kick+Hand pairs, quiet verse Bar 6 has Kick/Snare only (0 hats), loud chorus Bar 4 has Hat/Ride/Snare (0 kicks)
    for t_e, ls_e in easy_d.items():
        assert not (0 in ls_e and len(set(ls_e)) > 1)
    bar6_easy_lanes = {l for t, ls in easy_d.items() if 11520 <= t < 13440 for l in ls}
    bar4_easy_lanes = {l for t, ls in easy_d.items() if 7680 <= t < 9600 for l in ls}
    assert bar6_easy_lanes == {0, 1}, f"Quiet verse Easy bar should be Kick+Snare only, got {bar6_easy_lanes}"
    assert 0 not in bar4_easy_lanes, f"Loud chorus Easy bar should be 2-hand Hat/Ride+Snare with 0 kicks, got {bar4_easy_lanes}"


def test_keys_5lane_and_pro_keys_25_rules_and_reduction():
    """Verify 5-Lane `PART KEYS` vs 25-Key `PART REAL_KEYS_X/H/M/E` rules and EMHX reductions."""
    bpm = 132.0
    beat_ticks = np.arange(0, 64, dtype=np.int64) * 480

    # 1. Quarter-note chords (480t) lose sustain tails & BPM-scaled chord release gap (`360`t at 132 BPM)
    chord_evs = [
        ks.KeyEvent(tick_start=3840, tick_end=4320, pitches=[60, 64], lanes_5=[0, 2]),  # 480t quarter chord -> tap!
        ks.KeyEvent(tick_start=4320, tick_end=5280, pitches=[60, 64, 67], lanes_5=[0, 2, 4]),  # 960t half chord -> 960-360=600t!
        ks.KeyEvent(tick_start=5280, tick_end=5760, pitches=[62], lanes_5=[1]),
    ]
    ks.apply_broken_chord_and_sustain_rules(chord_evs, tick_to_bpm_fn=lambda _t: bpm)
    assert all((end_t - chord_evs[0].tick_start) <= 120 for end_t in chord_evs[0].lane_ends_5.values())
    assert all(
        (end_t - chord_evs[1].tick_start) == (960 - crp.get_keys_chord_release_gap_ticks(bpm))
        for end_t in chord_evs[1].lane_ends_5.values()
    )

    # 2. 5-Lane Keys RBN Reduction Profile (`profile_mode="rbn"`): all 5 lanes active on EMHX, G+O triads on Hard,
    #    all 2-note spans on Medium (<160 BPM), and 0 chords across all 5 lanes on Easy
    k5_resolved = [
        {"tick": 3840, "lanes": [0, 2, 4], "L": 600, "raw_dur": 960, "pitches": [60, 64, 67], "melody_pitch": 67},
        {"tick": 4800, "lanes": [0, 4], "L": 600, "raw_dur": 960, "pitches": [60, 72], "melody_pitch": 72},
        {"tick": 5760, "lanes": [1], "L": 120, "raw_dur": 240, "pitches": [62], "melody_pitch": 62},
        {"tick": 6240, "lanes": [3], "L": 120, "raw_dur": 240, "pitches": [65], "melody_pitch": 65},
        {"tick": 6720, "lanes": [2], "L": 120, "raw_dur": 240, "pitches": [64], "melody_pitch": 64},
        {"tick": 7680, "lanes": [4], "L": 600, "raw_dur": 960, "pitches": [71], "melody_pitch": 71},
        {"tick": 8640, "lanes": [0], "L": 600, "raw_dur": 960, "pitches": [57], "melody_pitch": 57},
        {"tick": 9600, "lanes": [1, 3], "L": 600, "raw_dur": 960, "pitches": [59, 65], "melody_pitch": 65},
        {"tick": 10560, "lanes": [2], "L": 600, "raw_dur": 960, "pitches": [62], "melody_pitch": 62},
        {"tick": 11520, "lanes": [3], "L": 600, "raw_dur": 960, "pitches": [65], "melody_pitch": 65},
    ]
    k5_red, k5_cnt = dr.reduce_keys_difficulties(k5_resolved, global_bpm=bpm, tk=4, ch=3, profile_mode="rbn")
    k5_by_d: dict[str, dict[int, list[int]]] = {"H": {}, "M": {}, "E": {}}
    for ne in k5_red:
        p = int(ne.n)
        assert p not in (65, 66, 77, 78, 89, 90, 101, 102)
        if 84 <= p <= 88:
            k5_by_d["H"].setdefault(int(ne.t), []).append(p - 84)
        elif 72 <= p <= 76:
            k5_by_d["M"].setdefault(int(ne.t), []).append(p - 72)
        elif 60 <= p <= 64:
            k5_by_d["E"].setdefault(int(ne.t), []).append(p - 60)
    assert sorted(set(k5_by_d["H"][3840])) == [0, 2, 4], "Hard 5-Lane Keys must allow G+Y+O [0,2,4] triad"
    assert sorted(set(k5_by_d["M"][4800])) == [0, 4], "Medium 5-Lane Keys (<160 BPM) must allow 1-5 [0,4] dyad"
    assert all(len(set(ls)) == 1 for ls in k5_by_d["E"].values())
    assert {l for ls in k5_by_d["E"].values() for l in ls} == {0, 1, 2, 3, 4}

    # 3. 25-Key Pro Keys: isolated 1-note excursion absorption, rbn_strict vs transcription accuracy mode,
    #    and H/M/E semitone span (11/9/0st), jump caps (11/9/7st), & static matching M/E shifts
    pk_evs = [
        ks.KeyEvent(tick_start=3840, tick_end=4680, pitches=[53, 57, 60, 64, 67], raw_pitches=[53, 57, 60, 64, 67], lanes_5=[0, 2, 4]),
        ks.KeyEvent(tick_start=4800, tick_end=5640, pitches=[55, 62, 69], raw_pitches=[55, 62, 69], lanes_5=[1, 3]),
        ks.KeyEvent(tick_start=5760, tick_end=6120, pitches=[72], raw_pitches=[72], lanes_5=[4]),  # Single isolated high C4 note!
        ks.KeyEvent(tick_start=6240, tick_end=7080, pitches=[53, 60, 65], raw_pitches=[53, 60, 65], lanes_5=[0, 2]),
        ks.KeyEvent(tick_start=7200, tick_end=8040, pitches=[55, 60], raw_pitches=[55, 60], lanes_5=[1, 2]),
        ks.KeyEvent(tick_start=8160, tick_end=9000, pitches=[57], raw_pitches=[57], lanes_5=[2]),
    ]
    shifts_strict = ks.schedule_pro_keys_viewports_viterbi(pk_evs, rbn_strict=True)
    assert len(shifts_strict) == 1 and shifts_strict[0][0] == 0, f"Must not shift viewport for 1 isolated note: {shifts_strict}"

    pro_strict, _ = ks.build_pro_keys_tracks(
        pk_evs, beat_ticks=beat_ticks, global_bpm=bpm, overdrive_spans=[(3840, 5760)], rbn_strict=True
    )
    pro_acc, _ = ks.build_pro_keys_tracks(
        pk_evs, beat_ticks=beat_ticks, global_bpm=bpm, overdrive_spans=[(3840, 5760)], rbn_strict=False
    )
    x_strict_3840 = [e for e in pro_strict["PART REAL_KEYS_X"] if isinstance(e, NoteEvent) and 48 <= int(e.n) <= 72 and int(e.t) == 3840]
    x_acc_3840 = [e for e in pro_acc["PART REAL_KEYS_X"] if isinstance(e, NoteEvent) and 48 <= int(e.n) <= 72 and int(e.t) == 3840]
    assert len(x_strict_3840) <= 4 and (max(int(e.n) for e in x_strict_3840) - min(int(e.n) for e in x_strict_3840)) <= 12
    assert len(x_acc_3840) == 5, "Transcription accuracy mode (rbn_strict=False) must retain full 5-note RH chord on REAL_KEYS_X"

    # Verify zero markers on H/M/E, static matching M & E shifts, and semitone jump/span caps
    for sub_trk in ("PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E"):
        markers = [e for e in pro_strict[sub_trk] if isinstance(e, NoteEvent) and int(e.n) in (115, 116, 126, 127)]
        assert markers == [], f"{sub_trk} must strip all Expert markers"
    sh_m = [(int(e.t), int(e.n)) for e in pro_strict["PART REAL_KEYS_M"] if isinstance(e, NoteEvent) and int(e.n) in crp.PRO_KEYS_VALID_WHITE_KEY_SHIFTS]
    sh_e = [(int(e.t), int(e.n)) for e in pro_strict["PART REAL_KEYS_E"] if isinstance(e, NoteEvent) and int(e.n) in crp.PRO_KEYS_VALID_WHITE_KEY_SHIFTS]
    assert len(sh_m) == 1 and sh_m[0][0] == 0 and sh_m == sh_e


def test_auditor_instrument_validator_and_song_ini_difficulty_tiers(tmp_path):
    """Verify `audit_instrument_chart_and_difficulties()` (PASS & injected FAILs) + `compute_song_ini_difficulty_tiers()`."""
    bpm = 120.0
    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480

    # Assemble a clean multi-instrument Format-1 score via the pipeline compilers
    g_evs = [
        {"tick": 3840 + i * 480, "pitches": [52 + (i % 5) * 2], "raw_dur": 360, "attack_rms": 0.8}
        for i in range(16)
    ]
    b_evs = [
        {"tick": 3840 + i * 960, "pitches": [40 + (i % 5) * 2], "raw_dur": 600, "attack_rms": 0.8}
        for i in range(8)
    ]
    g_trk, _, _, _ = gc.build_guitar_5lane_track(g_evs, beat_ticks=beat_ticks, global_bpm=bpm, tk=1, ch=1)
    b_trk, _, _, _ = bc.build_bass_5lane_track(b_evs, beat_ticks=beat_ticks, global_bpm=bpm, tk=2, ch=2)

    d_exp = []
    for i in range(16):
        td_i = 3840 + i * 480
        d_exp.append(NoteEvent(t=td_i, n=Pitch(98), L=60, v=96, tk=3, ch=9))
        if i % 2 == 0:
            d_exp.append(NoteEvent(t=td_i, n=Pitch(96), L=60, v=96, tk=3, ch=9))
        else:
            d_exp.append(NoteEvent(t=td_i, n=Pitch(97), L=60, v=96, tk=3, ch=9))
    d_red, _ = dr.reduce_drum_difficulties(d_exp, global_bpm=bpm, tk=3, ch=9)
    d_trk = list(d_exp) + list(d_red)

    k_evs = [
        ks.KeyEvent(
            tick_start=3840 + i * 480,
            tick_end=3840 + i * 480 + 360,
            pitches=[60 + (i % 5) * 2],
            raw_pitches=[60 + (i % 5) * 2],
            melody_pitch=60 + (i % 5) * 2,
            lanes_5=[i % 5],
            attack_rms=0.8,
        )
        for i in range(16)
    ]
    k5_trk, _, _, k_stats = ks.compile_key_events_to_5lane_track(
        k_evs, beat_ticks=beat_ticks, global_bpm=bpm, tick_to_bpm_fn=lambda _t: bpm, tk=4, ch=3
    )
    pro_map = k_stats["pro_keys_tracks"]

    headers = [
        ("PART GUITAR", 1, 1),
        ("PART BASS", 2, 2),
        ("PART DRUMS", 3, 9),
        ("PART KEYS", 4, 3),
        ("PART REAL_KEYS_X", 5, 3),
        ("PART REAL_KEYS_H", 6, 3),
        ("PART REAL_KEYS_M", 7, 3),
        ("PART REAL_KEYS_E", 8, 3),
        ("PART KEYS_ANIM_RH", 9, 3),
        ("PART KEYS_ANIM_LH", 10, 3),
    ]
    cond = td.build_dynamic_conductor(beat_times, bpm, "Rules Overhaul Audit Test", headers)
    merged = list(cond) + list(g_trk) + list(b_trk) + list(d_trk) + list(k5_trk)
    for tk_i, nm in enumerate(
        ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E", "PART KEYS_ANIM_RH", "PART KEYS_ANIM_LH"),
        start=5,
    ):
        for ev in pro_map[nm]:
            ec = ev.copy()
            ec.tk = tk_i
            merged.append(ec)
    raw_score = EventList(merged, duration=int(beat_ticks[-1]))
    clean_score, _ = pkg.build_drum_fills_events_and_beat(raw_score, beat_times, beat_ticks)

    rep_clean = aud.audit_instrument_chart_and_difficulties(
        clean_score, beat_times=beat_times, beat_ticks=beat_ticks
    )
    assert rep_clean["all_ok"] is True, f"Expected clean score PASS, got errors: {rep_clean['errors']}"
    tiers_clean = rep_clean["song_ini_tiers"]
    for k_tier in ("diff_guitar", "diff_bass", "diff_drums", "diff_drums_real", "diff_keys", "diff_keys_real", "diff_band"):
        assert 0 <= tiers_clean[k_tier] <= 6
    assert tiers_clean["diff_vocals"] == -1

    # Verify dynamic scaling: dense 16th-note polyphonic chart scores strictly higher tiers than sparse warmup chart
    dense_evs = [pt.TempoEvent(0, 180.0, tk=0), MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1)]
    for i in range(64):
        t_d = 5760 + i * 120
        dense_evs.append(NoteEvent(t=t_d, n=Pitch(96 + (i % 3)), L=60, v=96, tk=1, ch=1))
        if i % 2 == 0:
            dense_evs.append(NoteEvent(t=t_d, n=Pitch(96 + ((i % 3) + 2)), L=60, v=96, tk=1, ch=1))
    dense_score = EventList(dense_evs, duration=15360)
    dense_tiers = aud.compute_song_ini_difficulty_tiers(dense_score)
    assert dense_tiers["diff_guitar"] > tiers_clean["diff_guitar"]
    assert dense_tiers["diff_drums"] == -1

    # Verify `write_song_ini` writes dynamic tiers cleanly
    ini_path, _ = pkg.write_song_ini(
        str(tmp_path),
        song_length_ms=32000,
        name="Audit Tier Test",
        artist="7-Bit Rocker",
        album="Rules Overhaul",
        genre="Indie Rock",
        year="2026",
        active_tracks={"PART GUITAR", "PART BASS", "PART DRUMS", "PART KEYS", "PART REAL_KEYS_X"},
        chart_score=clean_score,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )
    with open(ini_path, "r", encoding="utf-8") as f:
        ini_txt = f.read()
    assert f"diff_drums = {tiers_clean['diff_drums']}" in ini_txt
    assert f"diff_keys = {tiers_clean['diff_keys']}" in ini_txt
    assert f"diff_keys_real = {tiers_clean['diff_keys_real']}" in ini_txt

    # Inject anti-patterns and verify `audit_instrument_chart_and_difficulties()` flags every single violation
    bad_evs = [
        pt.TempoEvent(0, 120.0, tk=0),
        MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1),
        NoteEvent(3840, Pitch(96), 160, 96, tk=1, ch=1),   # Unsustained 160t triplet!
        NoteEvent(4320, Pitch(96), 60, 96, tk=1, ch=1),
        NoteEvent(4320, Pitch(97), 60, 96, tk=1, ch=1),
        NoteEvent(4320, Pitch(100), 60, 96, tk=1, ch=1),   # Forbidden G-R-O [0,1,4] triad!
        NoteEvent(4800, Pitch(72), 60, 35, tk=1, ch=1),    # Velocity <= 40!
        NoteEvent(4800, Pitch(77), 60, 96, tk=1, ch=1),    # Medium Forced HOPO (77)!
        MetaEvent(0, pt.M_TRACKNAME, "PART DRUMS", tk=2),
        NoteEvent(3840, Pitch(98), 60, 96, tk=2, ch=9),
        NoteEvent(3840, Pitch(72), 60, 96, tk=2, ch=9),
        NoteEvent(3840, Pitch(73), 60, 96, tk=2, ch=9),
        NoteEvent(3840, Pitch(74), 60, 96, tk=2, ch=9),    # Medium 3-limb hit!
        NoteEvent(4080, Pitch(72), 60, 96, tk=2, ch=9),    # Medium off-beat kick between 3840 & 4320 RH hats!
        NoteEvent(4320, Pitch(74), 60, 96, tk=2, ch=9),
        NoteEvent(3840, Pitch(60), 60, 96, tk=2, ch=9),
        NoteEvent(3840, Pitch(61), 60, 96, tk=2, ch=9),    # Easy Kick + Snare pair!
        MetaEvent(0, pt.M_TRACKNAME, "PART KEYS", tk=3),
        NoteEvent(3840, Pitch(96), 60, 96, tk=3, ch=3),
        NoteEvent(3840, Pitch(101), 60, 96, tk=3, ch=3),   # Forbidden Forced HOPO on PART KEYS!
        MetaEvent(0, pt.M_TRACKNAME, "PART REAL_KEYS_M", tk=4),
        NoteEvent(0, Pitch(0), 120, 96, tk=4, ch=3),
        NoteEvent(3840, Pitch(55), 240, 96, tk=4, ch=3),
        NoteEvent(5760, Pitch(5), 120, 96, tk=4, ch=3),    # Illegal mid-song shift on REAL_KEYS_M!
        NoteEvent(5760, Pitch(60), 240, 96, tk=4, ch=3),
        MetaEvent(0, pt.M_TRACKNAME, "PART REAL_KEYS_E", tk=5),
        NoteEvent(0, Pitch(9), 120, 96, tk=5, ch=3),       # Mismatched static shift vs REAL_KEYS_M!
        NoteEvent(3840, Pitch(60), 240, 96, tk=5, ch=3),
    ]
    bad_score = EventList(bad_evs, duration=9600)
    bad_rep = aud.audit_instrument_chart_and_difficulties(bad_score)
    assert bad_rep["all_ok"] is False
    joined_errs = "\n".join(bad_rep["errors"])
    assert "160 ticks" in joined_errs
    assert "G+O 3-note chord" in joined_errs
    assert "Velocity 35 <= 40" in joined_errs
    assert "MIDI 77" in joined_errs
    assert "Medium illegal simultaneous limb hit" in joined_errs
    assert "Medium off-beat kick/snare" in joined_errs
    assert "Easy pairs Kick with hand gem" in joined_errs
    assert "PART KEYS: Forbidden Forced HOPO/Strum marker (MIDI 101)" in joined_errs
    assert "PART REAL_KEYS_M: Must have exactly 1 fixed range shift" in joined_errs
    assert "Easy static shift marker (9) must match Medium static shift marker (0)" in joined_errs

    # Also verify non-480 TPQN SMF header detection
    bad_tpqn_mid = os.path.join(str(tmp_path), "bad_220_tpqn.mid")
    mf = mido.MidiFile(ticks_per_beat=220)
    trk = mido.MidiTrack()
    mf.tracks.append(trk)
    trk.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    trk.append(mido.MetaMessage("end_of_track", time=0))
    mf.save(bad_tpqn_mid)
    tpqn_rep = aud.audit_instrument_chart_and_difficulties(bad_tpqn_mid)
    assert tpqn_rep["tpqn_ok"] is False and tpqn_rep["all_ok"] is False


def test_v555_full_codebase_audit_7_findings_resolution(tmp_path, capsys):
    """
    Regression verification for all 7 v5.5.5 Full-Codebase Audit resolutions:
      1. `auditor.audit_chart(midi_path)` invokes `audit_instrument_chart_and_difficulties(midi_path)`,
         prints `song_ini_tiers` and profile errors, and fails when an instrument-profile violation is present.
      2. `enrich_bass_long_sustain_chords()` invents 0 phantom chords on monophonic stems (`rhythm_split=False`,
         `harm_interval == 0`), upgrades verified CQT double-stops (`harm_interval > 0`), and preserves
         `downbeat_trig` (`+7`) strictly when `rhythm_split=True`.
      3. `reduce_keys_difficulties()` enables Hard broken-chord sustain overlaps (up to 3 active lanes) in both
         modes, thins dense 3+ consecutive triads & weak outer-finger `[1,3,4]/[2,3,4]` spam while keeping
         wide `[0,x,4]` voicings in `"rbn"` mode, and keeps all 5 lanes (`0..4`) active on Medium single notes.
      4. `save_drums_to_grid_npz()` & `load_cached_drums_from_npz()` round-trip `[mix 3 drums0d]` / `[mix 3 drums0]`
         Disco Flip events with 100% fidelity and zero duplicate `t == 360` headers.
      5. `write_song_ini()` dynamically wires `diff_drums_real`, `diff_vocals`, and `diff_vocals_harm` from
         `compute_song_ini_difficulty_tiers()`.
      6. `KeyEvent.pro_raw_pitches` preserves un-truncated 1-octave RH pitches from `load_transkun_midi_events()`
         and unmasks 5-note RH chords in `build_pro_keys_tracks(..., rbn_strict=False)`.
      7. `guitar_charter.py` & `guitar_and_bass.py`: single-pitch `lead_ev["_orig_pitches"]` on bends, CQT discrete
         string-bend detection (`>= 6` monotonic upward frames), accented downbeat 3-note triads (`tick % 1920 == 0`
         with `>= 1920`t cooldown & `0` `G+O` triads), and 4-bar Drum Fill (`m >= 8 and m % 4 == 0`) OD avoidance.
    """
    bpm = 120.0
    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480
    end_tick = int(beat_ticks[-1])

    # ------------------------------------------------------------------
    # Finding 1: `audit_chart(midi_path)` invokes `audit_instrument_chart_and_difficulties(midi_path)`
    # ------------------------------------------------------------------
    g_evs = [
        {"tick": 3840 + i * 480, "pitches": [52 + (i % 5) * 2], "raw_dur": 240, "attack_rms": 0.9}
        for i in range(10)
    ]
    g_trk, _, _, _ = gc.build_guitar_5lane_track(g_evs, beat_ticks=beat_ticks, global_bpm=bpm, tk=1, ch=1)
    cond = td.build_dynamic_conductor(beat_times, bpm, "Audit7 Test", [("PART GUITAR", 1, 1)])
    clean_base = EventList(list(cond) + list(g_trk), duration=end_tick)
    clean_full, _ = pkg.build_drum_fills_events_and_beat(clean_base, beat_times, beat_ticks, force_instrumental=True)

    clean_mid = str(tmp_path / "clean_audit7.mid")
    clean_full.writesmf(clean_mid)
    assert aud.audit_chart(clean_mid) is True
    out_clean = capsys.readouterr().out
    assert "Computed song.ini Difficulty Tiers (0..6):" in out_clean
    assert "diff_guitar=" in out_clean
    assert "Audit passed." in out_clean

    # Inject a profile-only error directly on `tk=1` (`PART GUITAR`: strip Hard Orange MIDI 88 to violate RBN Lane Consistency —
    # `compute_carv_scorecard` alone returns `all_ok=True`, so `audit_chart()` ONLY fails via `audit_instrument_chart_and_difficulties()`!)
    prof_bad_evs = [
        ev.copy()
        for ev in clean_full.stream()
        if not (isinstance(ev, NoteEvent) and int(getattr(ev, "tk", 0)) == 1 and int(ev.n) == 88)
    ]
    prof_bad_score = EventList(prof_bad_evs, duration=clean_full.duration)
    prof_bad_mid = str(tmp_path / "profile_bad_audit7.mid")
    prof_bad_score.writesmf(prof_bad_mid)
    assert aud.compute_carv_scorecard(pt.readsmf(prof_bad_mid))["all_ok"] is True
    assert aud.audit_chart(prof_bad_mid) is False
    out_bad = capsys.readouterr().out
    assert "ERROR (Profile):" in out_bad and "RBN Lane Consistency" in out_bad
    assert "Audit passed." not in out_bad

    # ------------------------------------------------------------------
    # Finding 2: Monophonic vs Double-Stop vs Acoustic-Duo Bass Sustain Chords
    # ------------------------------------------------------------------
    mono_bass_in = [
        {
            "tick": (2 + b_i * 2) * 1920,
            "tick_raw": float((2 + b_i * 2) * 1920),
            "pitches": [40 + (b_i % 4)],
            "raw_dur": 1200,
            "attack_rms": 0.45,
            "sub_rms": 0.45,
            "secondary_harmonic_ratio": 0.0,
        }
        for b_i in range(6)
    ]
    mono_out, mono_stats = bc.enrich_bass_long_sustain_chords(
        events=[dict(e) for e in mono_bass_in], ticks_per_beat=480, rhythm_split=False
    )
    assert mono_stats["upgraded_chords"] == 0
    assert all(len(e["pitches"]) == 1 for e in mono_out)

    # Verified CQT secondary harmonic peak (`harm_ratio >= 0.35` -> `harm_interval > 0`) upgrades on monophonic stem
    dbl_stop_in = [dict(e) for e in mono_bass_in]
    dbl_stop_in[0]["secondary_harmonic_ratio"] = 0.52
    dbl_stop_in[0]["secondary_harmonic_interval"] = 7
    dbl_out, dbl_stats = bc.enrich_bass_long_sustain_chords(
        events=dbl_stop_in, ticks_per_beat=480, rhythm_split=False
    )
    assert dbl_stats["upgraded_chords"] == 1
    assert dbl_out[0]["pitches"] == [40, 47]

    # Acoustic-duo `rhythm_split=True` still allows `downbeat_trig` (`+7`) fallback even when `harm_interval == 0`
    duo_out, duo_stats = bc.enrich_bass_long_sustain_chords(
        events=[dict(e) for e in mono_bass_in], ticks_per_beat=480, rhythm_split=True
    )
    assert duo_stats["upgraded_chords"] >= 1
    assert any(len(e["pitches"]) == 2 for e in duo_out)

    # ------------------------------------------------------------------
    # Finding 3: `reduce_keys_difficulties()` Hard Broken-Chord Overlaps & RBN/Ergonomic Alignment
    # ------------------------------------------------------------------
    broken_k_evs = [
        {"tick": 3840, "lanes": [0], "L": 900, "raw_dur": 960, "pitches": [60], "melody_pitch": 60},
        {"tick": 4080, "lanes": [2], "L": 660, "raw_dur": 720, "pitches": [64], "melody_pitch": 64},
        {"tick": 4320, "lanes": [4], "L": 420, "raw_dur": 480, "pitches": [67], "melody_pitch": 67},
        {"tick": 5280, "lanes": [1, 3], "L": 600, "raw_dur": 960, "pitches": [62, 65], "melody_pitch": 65},
    ]
    red_ergo, _ = dr.reduce_keys_difficulties(broken_k_evs, global_bpm=120.0, profile_mode="ergonomic")
    hard_3840 = [e for e in red_ergo if 84 <= int(e.n) <= 88 and int(e.t) == 3840]
    assert len(hard_3840) == 1 and (3840 + int(hard_3840[0].L)) > 4080, "Hard must allow broken-chord sustain overlap in ergonomic mode"

    rbn_triad_spam = [
        {"tick": 3840, "lanes": [0, 2, 4], "L": 600, "raw_dur": 720, "pitches": [60, 64, 67], "melody_pitch": 67},
        {"tick": 4800, "lanes": [1, 3, 4], "L": 600, "raw_dur": 720, "pitches": [62, 65, 69], "melody_pitch": 69},
        {"tick": 5760, "lanes": [0, 1, 2], "L": 600, "raw_dur": 720, "pitches": [60, 62, 64], "melody_pitch": 64},
        {"tick": 6720, "lanes": [0, 1, 3], "L": 600, "raw_dur": 720, "pitches": [60, 62, 65], "melody_pitch": 65},
        {"tick": 7680, "lanes": [4], "L": 360, "raw_dur": 480, "pitches": [72], "melody_pitch": 72},
    ]
    red_rbn_k, _ = dr.reduce_keys_difficulties(rbn_triad_spam, global_bpm=120.0, profile_mode="rbn")
    rbn_h_by_t: dict[int, list[int]] = {}
    rbn_m_by_t: dict[int, list[int]] = {}
    for ne in red_rbn_k:
        p = int(ne.n)
        if 84 <= p <= 88:
            rbn_h_by_t.setdefault(int(ne.t), []).append(p - 84)
        elif 72 <= p <= 76:
            rbn_m_by_t.setdefault(int(ne.t), []).append(p - 72)
    assert sorted(rbn_h_by_t[3840]) == [0, 2, 4]
    assert len(rbn_h_by_t[4800]) == 2, "RBN Hard must thin weak outer-finger [1,3,4] triad spam to dyad"
    assert rbn_m_by_t[7680] == [4], "Medium must keep lane 4 active without clamping 4 -> 3"

    # ------------------------------------------------------------------
    # Finding 4: Stage 2 `.npz` Drum Cache Disco Flip Round-Trip Fidelity
    # ------------------------------------------------------------------
    disco_in: list[NoteEvent] = []
    for bar_i in (2, 3):
        b0 = bar_i * 1920
        for s16 in range(16):
            t_d = b0 + s16 * 120
            disco_in.append(NoteEvent(t=t_d, n=Pitch(98), L=60, v=96, tk=3, ch=9))
            if s16 in (4, 12):
                disco_in.append(NoteEvent(t=t_d, n=Pitch(97), L=60, v=96, tk=3, ch=9))
            if s16 in (0, 8):
                disco_in.append(NoteEvent(t=t_d, n=Pitch(96), L=60, v=96, tk=3, ch=9))
    flipped_exp, disco_meta, flipped_bars = td.apply_disco_flip_to_expert_drums(disco_in, tk=3, ch=9)
    assert flipped_bars == 2 and len(disco_meta) == 2
    headers_d = td.build_drum_mix_text_events(tk=3, ch=9)
    drum_trk_orig = EventList(headers_d + disco_meta + flipped_exp, duration=end_tick)

    npz_path = str(tmp_path / "disco_cache_test.npz")
    td.save_drums_to_grid_npz(
        grid_out=npz_path,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        global_bpm=bpm,
        drums_track=drum_trk_orig,
        gem_counts={"Kick_Ticks": [3840, 4800]},
    )
    reloaded_trk, reloaded_counts = td.load_cached_drums_from_npz(npz_path, tk=3, ch=9)
    assert reloaded_trk is not None and reloaded_counts is not None
    reloaded_meta = [
        (int(ev.t), str(ev.value).strip())
        for ev in reloaded_trk
        if isinstance(ev, MetaEvent)
    ]
    assert (3840, "[mix 3 drums0d]") in reloaded_meta
    assert (7680, "[mix 3 drums0]") in reloaded_meta
    assert sum(1 for t_m, _ in reloaded_meta if t_m == 360) == 1, f"Duplicate t=360 header in {reloaded_meta}"

    # Verify Hard un-flips properly when reducing from the reloaded cached track
    red_from_cache, _ = dr.reduce_drum_difficulties(list(reloaded_trk), global_bpm=bpm, tk=3, ch=9)
    hard_3840_pitches = sorted(int(e.n) for e in red_from_cache if 84 <= int(e.n) <= 88 and int(e.t) == 3840)
    assert 86 in hard_3840_pitches and 85 not in hard_3840_pitches, "Reloaded Disco Flip must un-flip Hard hi-hats back to Yellow (86)"

    # ------------------------------------------------------------------
    # Finding 5: Dynamic `diff_drums_real`, `diff_vocals`, and `diff_vocals_harm` in `write_song_ini()`
    # ------------------------------------------------------------------
    vox_drm_evs = [
        pt.TempoEvent(0, 150.0, tk=0),
        MetaEvent(0, pt.M_TRACKNAME, "PART DRUMS", tk=1),
        MetaEvent(0, pt.M_TRACKNAME, "PART VOCALS", tk=2),
        MetaEvent(0, pt.M_TRACKNAME, "HARM2", tk=3),
    ]
    # Sparse 4-hit drums with rapid cymbal/tom switches + dense wide-interval lead vocals + sparse flat harmony
    for i in range(12):
        t_i = 3840 + i * 240
        vox_drm_evs.append(NoteEvent(t=t_i, n=Pitch(98), L=60, v=96, tk=1, ch=9))
        if i % 2 == 1:
            vox_drm_evs.append(NoteEvent(t=t_i, n=Pitch(110), L=60, v=96, tk=1, ch=9))
    for i in range(40):
        t_v = 3840 + i * 120
        p_v = 55 + ((i * 7) % 18)
        vox_drm_evs.append(NoteEvent(t=t_v, n=Pitch(p_v), L=90, v=96, tk=2, ch=1))
    for i in range(4):
        vox_drm_evs.append(NoteEvent(t=3840 + i * 1920, n=Pitch(60), L=480, v=96, tk=3, ch=1))
    vox_drm_score = EventList(vox_drm_evs, duration=end_tick)
    dyn_tiers = aud.compute_song_ini_difficulty_tiers(vox_drm_score, beat_times=beat_times, beat_ticks=beat_ticks)
    assert dyn_tiers["diff_vocals"] >= 4 and dyn_tiers["diff_vocals_harm"] <= 1
    assert dyn_tiers["diff_vocals"] != 3 and dyn_tiers["diff_vocals_harm"] != 3

    ini_dyn_path, _ = pkg.write_song_ini(
        str(tmp_path),
        song_length_ms=32000,
        name="Dynamic Vox Drums Ini",
        artist="7-Bit Rocker",
        album="Audit7",
        genre="Rock",
        year="2026",
        active_tracks={"PART DRUMS", "PART VOCALS", "HARM2"},
        chart_score=vox_drm_score,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )
    ini_dyn_txt = open(ini_dyn_path, "r", encoding="utf-8").read()
    assert f"diff_drums = {dyn_tiers['diff_drums']}" in ini_dyn_txt
    assert f"diff_drums_real = {dyn_tiers['diff_drums_real']}" in ini_dyn_txt
    assert f"diff_vocals = {dyn_tiers['diff_vocals']}" in ini_dyn_txt
    assert f"diff_vocals_harm = {dyn_tiers['diff_vocals_harm']}" in ini_dyn_txt

    # ------------------------------------------------------------------
    # Finding 6: Unmasked `expert_transcription_accuracy_mode` via `KeyEvent.pro_raw_pitches`
    # ------------------------------------------------------------------
    tk_mid_path = str(tmp_path / "transkun_5note_rh.mid")
    mf_tk = mido.MidiFile(ticks_per_beat=480)
    trk_tk = mido.MidiTrack()
    mf_tk.tracks.append(trk_tk)
    trk_tk.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    # At t = 4.0s (tick 3840 at 120 BPM), emit a 5-note 1-octave right-hand chord [60, 62, 64, 67, 71]
    chord_5_rh = [60, 62, 64, 67, 71]
    for idx_p, p_tk in enumerate(chord_5_rh):
        trk_tk.append(mido.Message("note_on", note=p_tk, velocity=90, time=(3840 if idx_p == 0 else 0)))
    for idx_p, p_tk in enumerate(chord_5_rh):
        trk_tk.append(mido.Message("note_off", note=p_tk, velocity=0, time=(960 if idx_p == 0 else 0)))
    trk_tk.append(mido.MetaMessage("end_of_track", time=0))
    mf_tk.save(tk_mid_path)

    loaded_tk_evs, _ = ks.load_transkun_midi_events(
        tk_mid_path,
        time_to_tick_fn=lambda sec: float(sec) * 960.0,
        tick_to_bpm_fn=lambda _t: 120.0,
    )
    assert len(loaded_tk_evs) == 1
    assert len(loaded_tk_evs[0].pro_raw_pitches) == 5
    pro_strict_tk, _ = ks.build_pro_keys_tracks(loaded_tk_evs, beat_ticks=beat_ticks, global_bpm=120.0, rbn_strict=True)
    pro_acc_tk, _ = ks.build_pro_keys_tracks(loaded_tk_evs, beat_ticks=beat_ticks, global_bpm=120.0, rbn_strict=False)
    strict_notes = [e for e in pro_strict_tk["PART REAL_KEYS_X"] if isinstance(e, NoteEvent) and 48 <= int(e.n) <= 72]
    acc_notes = [e for e in pro_acc_tk["PART REAL_KEYS_X"] if isinstance(e, NoteEvent) and 48 <= int(e.n) <= 72]
    assert len(strict_notes) == 4
    assert len(acc_notes) == 5, f"Expected all 5 Transkun RH notes in transcription accuracy mode, got {len(acc_notes)}"

    # ------------------------------------------------------------------
    # Finding 7: Guitar Bend `_orig_pitches` + CQT Bend Detector + Downbeat Triads + 4-Bar Drum Fill OD Alignment
    # ------------------------------------------------------------------
    # 7a. `lead_ev["_orig_pitches"]` never inherits a chord's `_orig_pitches`
    bend_src_evs = [{"tick": 3840, "pitches": [64], "_orig_pitches": [52, 59, 64], "raw_dur": 480, "is_pitch_bend": True, "bend_semitones": 2}]
    bend_out_evs, bend_out_lanes = gc.apply_discrete_pitch_bend_leading_16ths(bend_src_evs, [[3]])
    assert len(bend_out_evs) == 2
    assert bend_out_evs[0]["_orig_pitches"] == [62] and bend_out_lanes[0] == [2]

    # 7b. `_detect_discrete_cqt_string_bend()` on synthetic monotonic 2-semitone upward CQT glide (>= 6 frames)
    synth_cqt = np.zeros((36, 16), dtype=np.float32)
    b0_test = 12
    for f_i, st_off in enumerate([0, 0, 1, 1, 2, 2, 2, 2]):
        synth_cqt[b0_test + st_off, 2 + f_i] = 1.0
        synth_cqt[b0_test, 2 + f_i] = max(synth_cqt[b0_test, 2 + f_i], 0.25)
    is_b_det, st_b_det = gc._detect_discrete_cqt_string_bend(synth_cqt, b0_test, 2, 9)
    assert is_b_det is True and st_b_det == 2

    # Non-monotonic trill oscillation must NOT trigger discrete string bend
    trill_cqt = np.zeros((36, 16), dtype=np.float32)
    for f_i, st_off in enumerate([0, 1, 0, 1, 0, 1, 0, 1]):
        trill_cqt[b0_test + st_off, 2 + f_i] = 1.0
    assert gc._detect_discrete_cqt_string_bend(trill_cqt, b0_test, 2, 9) == (False, 0)

    # 7c. Ergonomic 3-note triads at dial 5 (960t half-bar cooldown, 8th-grid chords, 0 G+O triads)
    triad_g_evs = [
        {"tick": 3840, "pitches": [52, 56, 59], "raw_dur": 720, "attack_rms": 1.0},  # Bar 2 Beat 1 -> 3-note triad!
        {"tick": 4320, "pitches": [52, 56, 59], "raw_dur": 480, "attack_rms": 1.0},  # Bar 2 Beat 2 (480t < 960t cooldown) -> 2-note dyad!
        {"tick": 4800, "pitches": [52, 56, 59], "raw_dur": 480, "attack_rms": 1.0},  # Bar 2 Beat 3 (960t cooldown met) -> 3-note triad!
        {"tick": 5760, "pitches": [55, 59, 62], "raw_dur": 720, "attack_rms": 1.0},  # Bar 3 Beat 1 (960t cooldown met) -> 3-note triad!
    ]
    tri_trk, _, _, _ = gc.build_guitar_5lane_track(triad_g_evs, beat_ticks=beat_ticks, global_bpm=bpm, tk=1, ch=1)
    tri_exp_by_t: dict[int, list[int]] = {}
    for ev in tri_trk:
        if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100:
            tri_exp_by_t.setdefault(int(ev.t), []).append(int(ev.n) - 96)
    assert len(tri_exp_by_t[3840]) == 3 and not (0 in tri_exp_by_t[3840] and 4 in tri_exp_by_t[3840])
    assert len(tri_exp_by_t[4320]) == 2, "Chord inside 960t dial-5 cooldown must remain 2-note dyad"
    assert len(tri_exp_by_t[4800]) == 3 and not (0 in tri_exp_by_t[4800] and 4 in tri_exp_by_t[4800])
    assert len(tri_exp_by_t[5760]) == 3 and not (0 in tri_exp_by_t[5760] and 4 in tri_exp_by_t[5760])

    # 7d. 4-bar Drum Fill candidate measure (`m >= 8 and m % 4 == 0`, e.g., bar 12) avoided by Drum Overdrive
    bt_od = np.arange(0, 28 * 4 + 1, dtype=np.int64) * 480
    d_od_notes: list[NoteEvent] = []
    # Give bars 11 and 12 equal drum onset density; bar 12 (`m == 12`, `12 % 4 == 0`, `12 % 8 != 0`) must be penalized!
    for m_bar in (11, 12):
        for b_step in range(4):
            d_od_notes.append(NoteEvent(t=m_bar * 1920 + b_step * 480, n=Pitch(96), L=60, v=96, tk=3, ch=9))
    coord_trks, _ = gb.coordinate_band_overdrive_and_unisons(
        {"drums": EventList(d_od_notes, duration=int(bt_od[-1]))},
        beat_ticks=bt_od,
    )
    od_bars_d = [int(e.t) // 1920 for e in coord_trks["drums"] if isinstance(e, NoteEvent) and int(e.n) == 116]
    assert 11 in od_bars_d and 12 not in od_bars_d, f"Drum OD should avoid m=12 (m%4==0 fill bar), got {od_bars_d}"


def test_instrument_dial_resolution_precedence_and_bit_for_bit_baseline(tmp_path):
    """
    Verify Part 1 & Part 2 dial resolution, 5-tier CLI/`chart_hints.json` precedence,
    Stage 2 `.npz` `Drum_Dial` cache invalidation, and 100% bit-for-bit identical output
    at the default dial (`5`) across all 5 instruments.
    """
    import autocharter as ac
    import pytest
    import soundfile as sf

    # 1. `clamp_instrument_dial` & `resolve_instrument_dial_params` baseline (`dial == 5`)
    assert crp.MIN_DIAL == 1 and crp.MAX_DIAL == 10 and crp.DEFAULT_INSTRUMENT_DIAL == 5
    assert crp.clamp_instrument_dial(None) == 5
    assert crp.clamp_instrument_dial(-3) == 1
    assert crp.clamp_instrument_dial(0) == 1
    assert crp.clamp_instrument_dial(5) == 5
    assert crp.clamp_instrument_dial(42) == 10

    with pytest.raises(ValueError):
        crp.resolve_instrument_dial_params("THEREMIN", 5)

    g5 = crp.resolve_instrument_dial_params("GUITAR", 5)
    assert g5 == {
        "dial": 5,
        "nps_scale": 1.0,
        "cqt_chord_thresh": 0.74,
        "allow_triads": True,
        "triad_cooldown_ticks": 1920,
        "triad_beat_mod": 1920,
        "hard_8th_thin_bpm": 160.0,
        "hard_max_ratio": 0.84,
        "med_max_ratio": 0.75,
        "easy_max_ratio": 0.45,
    }
    assert crp.resolve_instrument_dial_params("GUITAR", 1)["nps_scale"] == 0.72
    assert crp.resolve_instrument_dial_params("GUITAR", 10)["nps_scale"] == 1.35
    assert crp.resolve_instrument_dial_params("GUITAR", 3)["allow_triads"] is False
    assert crp.resolve_instrument_dial_params("GUITAR", 4)["allow_triads"] is True
    assert crp.resolve_instrument_dial_params("GUITAR", 4)["triad_cooldown_ticks"] == 3840
    assert crp.resolve_instrument_dial_params("GUITAR", 8)["triad_beat_mod"] == 960

    b5 = crp.resolve_instrument_dial_params("BASS", 5)
    assert b5["nps_scale"] == 1.0
    assert b5["max_chord_share"] == 0.25
    assert b5["chord_cooldown_bars"] == 2
    assert b5["repluck_ratio_thresh"] == 1.35
    assert b5["flurry_sub_rms_ratio"] == 0.55
    assert b5["flurry_reattack_ratio"] == 1.25
    assert crp.resolve_instrument_dial_params("BASS", 2)["max_chord_share"] == 0.0
    assert crp.resolve_instrument_dial_params("BASS", 10)["max_chord_share"] == 0.40

    d5 = crp.resolve_instrument_dial_params("DRUMS", 5)
    assert d5 == {
        "dial": 5,
        "groove_ghost_snare_ratio": 0.48,
        "fill_ghost_snare_ratio": 0.28,
        "off16_cym_ratio": 0.82,
        "kick_16th_collapse_bpm": 105.0,
        "kick_8th_chain_thin_bpm": 130.0,
        "kick_max_8th_chain": 2,
        "hard_rh_8th_max_bpm": 170.0,
        "med_rh_8th_max_bpm": 140.0,
        "hard_ghost_drop_ratio": 0.50,
    }

    k5 = crp.resolve_instrument_dial_params("KEYS_5LANE", 5)
    assert k5["nps_scale"] == 1.0
    assert k5["cqt_max_chord_ratio"] == 0.14
    assert k5["cqt_max_triads"] == 5
    assert k5["tk_min_dyad_ms"] == 220.0
    assert k5["tk_min_triad_ms"] == 350.0
    assert k5["tk_triad_cooldown_ticks"] == 960
    assert k5["tk_triad_beat_mod"] == 480
    assert k5["allow_5lane_triads"] is True
    assert k5["hard_8th_thin_bpm"] == 160.0
    assert crp.resolve_instrument_dial_params("KEYS_5LANE", 2)["allow_5lane_triads"] is False
    assert crp.resolve_instrument_dial_params("KEYS_5LANE", 2)["cqt_max_triads"] == 0

    pk5 = crp.resolve_instrument_dial_params("PRO_KEYS_25", 5)
    assert pk5["rbn_strict_expert"] is True
    assert pk5["expert_max_notes"] == 4
    assert pk5["expert_max_span_st"] == 12
    assert crp.resolve_instrument_dial_params("PRO_KEYS_25", 2)["expert_max_notes"] == 2
    assert crp.resolve_instrument_dial_params("PRO_KEYS_25", 8)["rbn_strict_expert"] is False
    assert crp.resolve_instrument_dial_params("PRO_KEYS_25", 8)["expert_max_notes"] == 6

    # 2. 5-tier precedence in `resolve_song_chart_hints` & CLI arg availability
    hints_map = {
        "Dial Precedence Song": {
            "dial": 3,
            "guitar_dial": 7,
            "pro_keys_dial": 9,
        }
    }
    res_hint_only = gb.resolve_song_chart_hints("Dial Precedence Song", "Dial Precedence Song", hints_map=hints_map)
    assert res_hint_only["guitar_dial"] == 7
    assert res_hint_only["bass_dial"] == 3
    assert res_hint_only["drums_dial"] == 3
    assert res_hint_only["keys_dial"] == 3
    assert res_hint_only["pro_keys_dial"] == 9

    res_cli_override = gb.resolve_song_chart_hints(
        "Dial Precedence Song",
        "Dial Precedence Song",
        hints_map=hints_map,
        cli_dial=6,
        cli_guitar_dial=2,
        cli_pro_keys_dial=10,
    )
    assert res_cli_override["guitar_dial"] == 2
    assert res_cli_override["bass_dial"] == 6
    assert res_cli_override["drums_dial"] == 6
    assert res_cli_override["keys_dial"] == 6
    assert res_cli_override["pro_keys_dial"] == 10

    res_default = gb.resolve_song_chart_hints("Unlisted Song", "Unlisted Song", hints_map={})
    for dk in ("dial", "guitar_dial", "bass_dial", "drums_dial", "keys_dial", "pro_keys_dial"):
        assert res_default[dk] == 5

    # Verify CLI parsers accept all 6 dial arguments
    import sys
    old_argv = list(sys.argv)
    try:
        sys.argv = [
            "autocharter.py",
            "--dial", "4",
            "--guitar-dial", "8",
            "--bass-dial", "3",
            "--drums-dial", "7",
            "--keys-dial", "6",
            "--pro-keys-dial", "9",
        ]
        ac_args = ac.parse_args()
        assert (
            ac_args.dial == 4
            and ac_args.guitar_dial == 8
            and ac_args.bass_dial == 3
            and ac_args.drums_dial == 7
            and ac_args.keys_dial == 6
            and ac_args.pro_keys_dial == 9
        )
    finally:
        sys.argv = old_argv

    # 3. Stage 2 `.npz` `Drum_Dial` cache hit vs invalidation on dial change
    bt_times = np.arange(0, 33, dtype=np.float64) * 0.5
    bt_ticks = np.arange(0, 33, dtype=np.int64) * 480
    npz_p = os.path.join(str(tmp_path), "dial_cache_grid.npz")
    sample_d_trk = EventList(
        td.build_drum_mix_text_events(tk=td.DRUMS_TRACK, ch=td.DRUMS_CHANNEL)
        + [NoteEvent(3840, Pitch(96), 60, 96, tk=td.DRUMS_TRACK, ch=td.DRUMS_CHANNEL)],
        duration=int(bt_ticks[-1]),
    )
    assert ac.PIPELINE_VERSION == pkg.PIPELINE_VERSION == "v7.0.0"
    assert td.DRUM_ENGINE_VERSION == "v6.0.1"

    td.save_drums_to_grid_npz(
        grid_out=npz_p,
        beat_times=bt_times,
        beat_ticks=bt_ticks,
        global_bpm=120.0,
        drums_track=sample_d_trk,
        gem_counts={"Drum_Engine_Version": td.DRUM_ENGINE_VERSION, "Drum_Dial": 5, "Onsets": 1, "Expert": 1},
        drums_dial=5,
    )
    hit_trk, hit_cnt = td.load_cached_drums_from_npz(npz_p, drums_dial=5)
    assert hit_trk is not None and hit_cnt is not None and hit_cnt["Drum_Dial"] == 5
    miss_trk, miss_cnt = td.load_cached_drums_from_npz(npz_p, drums_dial=8)
    assert miss_trk is None and miss_cnt is None, "Changing --drums-dial must invalidate cached Stage 2 drums!"

    # Also verify stale `v5.5.5` / `v5.6.0` Stage 2 `.npz` drum caches are invalidated by default under `v5.6.1`
    npz_v555 = os.path.join(str(tmp_path), "legacy_v555_grid.npz")
    existing_v560 = dict(np.load(npz_p, allow_pickle=False))
    existing_v560["drum_engine_version"] = np.array("v5.5.5")
    existing_v560.pop("drum_dial", None)
    np.savez(npz_v555, **existing_v560)
    v555_hit_trk, v555_hit_cnt = td.load_cached_drums_from_npz(npz_v555, drums_dial=5)
    assert v555_hit_trk is None and v555_hit_cnt is None
    v555_explicit_trk, v555_explicit_cnt = td.load_cached_drums_from_npz(
        npz_v555, required_version="v5.5.5", drums_dial=5
    )
    assert v555_explicit_trk is not None and v555_explicit_cnt is not None and v555_explicit_cnt["Drum_Dial"] == 5

    # 4. Bit-for-bit identical output when omitting dial kwargs vs explicitly passing `dial=5`
    def _serialize_evlist(evl: EventList) -> list[tuple]:
        out_s: list[tuple] = []
        for e in evl:
            if isinstance(e, NoteEvent):
                out_s.append(("N", int(e.t), int(e.n), int(e.L), int(e.v), int(e.tk), int(e.ch)))
            elif isinstance(e, MetaEvent):
                out_s.append(("M", int(e.t), int(getattr(e, "mtype", 0)), str(getattr(e, "value", "")), int(e.tk)))
        return out_s

    g_evs_b = [
        {"tick": 3840 + i * 240, "pitches": [52, 59] if i % 4 == 0 else [52 + (i % 5) * 2], "raw_dur": 240, "attack_rms": 0.9}
        for i in range(16)
    ]
    g_def, _, _, _ = gc.build_guitar_5lane_track(g_evs_b, beat_ticks=bt_ticks, global_bpm=120.0, tk=1, ch=1)
    g_d5, _, _, _ = gc.build_guitar_5lane_track(g_evs_b, beat_ticks=bt_ticks, global_bpm=120.0, tk=1, ch=1, guitar_dial=5)
    assert _serialize_evlist(g_def) == _serialize_evlist(g_d5)

    b_evs_b = [
        {"tick": 3840 + i * 480, "pitches": [40 + (i % 4) * 2], "raw_dur": 360, "attack_rms": 0.85}
        for i in range(10)
    ]
    b_def, _, _, _ = bc.build_bass_5lane_track(b_evs_b, beat_ticks=bt_ticks, global_bpm=120.0, tk=2, ch=2)
    b_d5, _, _, _ = bc.build_bass_5lane_track(b_evs_b, beat_ticks=bt_ticks, global_bpm=120.0, tk=2, ch=2, bass_dial=5)
    assert _serialize_evlist(b_def) == _serialize_evlist(b_d5)

    k_evs_b = [
        ks.KeyEvent(
            tick_start=3840 + i * 480,
            tick_end=3840 + i * 480 + 360,
            pitches=[60, 64, 67] if i % 4 == 0 else [60 + (i % 5)],
            pro_raw_pitches=[60, 64, 67, 71, 72] if i % 4 == 0 else [60 + (i % 5)],
            attack_rms=0.85,
        )
        for i in range(10)
    ]
    k_def, _, _, st_def = ks.compile_key_events_to_5lane_track(k_evs_b, beat_ticks=bt_ticks, global_bpm=120.0, tk=4, ch=3)
    k_d5, _, _, st_d5 = ks.compile_key_events_to_5lane_track(
        k_evs_b, beat_ticks=bt_ticks, global_bpm=120.0, tk=4, ch=3, keys_dial=5, pro_keys_dial=5
    )
    assert _serialize_evlist(k_def) == _serialize_evlist(k_d5)
    for pk_name in ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E"):
        assert _serialize_evlist(st_def["pro_keys_tracks"][pk_name]) == _serialize_evlist(st_d5["pro_keys_tracks"][pk_name])
        # Default dial 5 must emit zero accuracy-mode M_TEXT metadata
        assert not any(
            isinstance(e, MetaEvent) and "pro_keys_accuracy_mode" in str(getattr(e, "value", ""))
            for e in st_d5["pro_keys_tracks"][pk_name]
        )

    # Hybrid drums default vs drums_dial=5 bit-for-bit check
    sr = 22050
    dur_s = float(bt_times[-1]) + 1.0
    t_ax = np.arange(int(dur_s * sr), dtype=np.float64) / float(sr)
    y_drm = np.zeros_like(t_ax, dtype=np.float32)
    mf_d = mido.MidiFile(ticks_per_beat=480)
    tk_d = mido.MidiTrack()
    mf_d.tracks.append(tk_d)
    tk_d.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    prev_mt = 0
    for b_i in range(8, 24):
        mt = b_i * 480
        sec0 = float(b_i) * 0.5
        s0 = int(sec0 * sr)
        env = np.exp(-np.arange(int(0.08 * sr)) / (0.018 * sr))
        pitch_gm = 36 if (b_i % 2 == 0) else 38
        freq_hz = 68.0 if pitch_gm == 36 else 420.0
        y_drm[s0 : s0 + len(env)] += (0.75 * env * np.sin(2.0 * np.pi * freq_hz * np.arange(len(env)) / sr)).astype(np.float32)
        tk_d.append(mido.Message("note_on", channel=9, note=pitch_gm, velocity=100, time=mt - prev_mt))
        tk_d.append(mido.Message("note_off", channel=9, note=pitch_gm, velocity=0, time=60))
        prev_mt = mt + 60
    tk_d.append(mido.MetaMessage("end_of_track", time=0))
    d_mid_p = os.path.join(str(tmp_path), "b4b_drums.mid")
    d_mix_p = os.path.join(str(tmp_path), "b4b_mix.wav")
    mf_d.save(d_mid_p)
    sf.write(d_mix_p, y_drm, sr)
    d_trk_def, _ = td.build_hybrid_drums_from_midi(
        d_mid_p, y_drm, sr=sr, beat_times=bt_times, beat_ticks=bt_ticks, mix_wav=d_mix_p, lead_in_pad_sec=0.0
    )
    d_trk_d5, _ = td.build_hybrid_drums_from_midi(
        d_mid_p, y_drm, sr=sr, beat_times=bt_times, beat_ticks=bt_ticks, mix_wav=d_mix_p, lead_in_pad_sec=0.0, drums_dial=5
    )
    assert _serialize_evlist(d_trk_def) == _serialize_evlist(d_trk_d5)
    assert not any(
        isinstance(e, MetaEvent) and "drums_dial=" in str(getattr(e, "value", ""))
        for e in d_trk_d5
    )


def test_instrument_dials_monotonic_scaling_pro_keys_unlock_and_full_audit(tmp_path):
    """
    Part 3 End-to-End Verification across all 5 instruments:
      1. Strict monotonic gem scaling across Dial `2` vs. Dial `5` vs. Dial `9`
         (`Gems(Dial 2) < Gems(Dial 5) < Gems(Dial 9)`) for Guitar, Bass, Drums,
         5-Lane Keys, and 25-Key Pro Keys.
      2. `--pro-keys-dial 9` unlocks `rbn_strict=False` (`4+` note right-hand chords
         on `PART REAL_KEYS_X`) while `--pro-keys-dial 2` caps `PART REAL_KEYS_X` at `<= 2` notes.
      3. 100% CARV / Magma / Profile audit PASS (`audit_instrument_chart_and_difficulties`
         and `audit_chart`) at Dial `1`, Dial `5`, and Dial `10` across all instruments.
    """
    import soundfile as sf

    bpm = 120.0
    n_bars = 14
    beat_ticks = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480
    beat_times = np.arange(0, n_bars * 4 + 1, dtype=np.float64) * (60.0 / bpm)
    max_tick = int(beat_ticks[-1])
    sr = 22050
    dur_sec = float(beat_times[-1]) + 1.0
    n_samples = int(round(dur_sec * sr))

    def _count_playable_5lane(evl: EventList, lo: int = 60, hi: int = 100) -> int:
        return sum(1 for e in evl if isinstance(e, NoteEvent) and lo <= int(e.n) <= hi)

    def _count_pro_keys(evl: EventList) -> int:
        return sum(1 for e in evl if isinstance(e, NoteEvent) and 48 <= int(e.n) <= 72)

    def _max_simul_pro_keys(evl: EventList) -> int:
        by_t: dict[int, set[int]] = {}
        for e in evl:
            if isinstance(e, NoteEvent) and 48 <= int(e.n) <= 72:
                by_t.setdefault(int(e.t), set()).add(int(e.n))
        return max((len(v) for v in by_t.values()), default=0)

    # ------------------------------------------------------------------
    # Build synthetic audio & MIDI fixtures shared across Dial 1..10 runs
    # ------------------------------------------------------------------
    # A) Guitar synthetic stem (`y_gtr`) with primary + 0.78x/0.68x secondary chord harmonics & 8th-note lead runs
    y_gtr = np.zeros(n_samples, dtype=np.float32)
    for bar_i in range(2, 12):
        bar_t0 = bar_i * 1920
        for step_8 in range(8):
            tick_n = bar_t0 + step_8 * 240
            sec_n = float(np.interp(tick_n, beat_ticks, beat_times))
            s0 = int(round(sec_n * sr))
            is_accent = (step_8 % 4 == 0)
            note_len = int(round((0.40 if is_accent else 0.20) * sr))
            s1 = min(n_samples, s0 + note_len)
            if s1 <= s0:
                continue
            tt = np.arange(s1 - s0, dtype=np.float64) / float(sr)
            amp = 0.85 if is_accent else (0.55 if step_8 % 2 == 0 else 0.24 + 0.03 * (bar_i % 4))
            root_midi = 52 + ((bar_i + step_8) % 5) * 2
            f0 = 440.0 * (2.0 ** ((root_midi - 69) / 12.0))
            env = np.exp(-tt / (0.22 if is_accent else 0.10))
            sig = amp * np.sin(2.0 * np.pi * f0 * tt)
            if is_accent:
                # Add +7st fifth at 0.78x (passes dial>=5 cqt_chord_thresh=0.74, fails dial<=2 0.83)
                # and +10st seventh at 0.68x (passes dial>=9 cqt_chord_thresh=0.66, fails dial==5 0.74)
                f_fifth = 440.0 * (2.0 ** ((root_midi + 7 - 69) / 12.0))
                f_sev = 440.0 * (2.0 ** ((root_midi + 10 - 69) / 12.0))
                sig = sig + (amp * 0.79) * np.sin(2.0 * np.pi * f_fifth * tt) + (amp * 0.68) * np.sin(2.0 * np.pi * f_sev * tt)
            y_gtr[s0:s1] += (sig * env).astype(np.float32)
    gtr_wav_p = os.path.join(str(tmp_path), "guitar.wav")
    sf.write(gtr_wav_p, y_gtr, sr)

    # B) Bass synthetic stem (`y_bass`) withBeat-1 sustained roots (+7st CQT double-stop peak) + varying 8th/16th plucks
    y_bass = np.zeros(n_samples, dtype=np.float32)
    for bar_i in range(2, 12):
        bar_t0 = bar_i * 1920
        # Beat 1 long 2-beat sustain with verified +7st harmonic peak
        sec_b1 = float(np.interp(bar_t0, beat_ticks, beat_times))
        sb0 = int(round(sec_b1 * sr))
        sb1 = min(n_samples, sb0 + int(round(0.92 * sr)))
        tt_b = np.arange(sb1 - sb0, dtype=np.float64) / float(sr)
        b_midi = 40 + (bar_i % 3) * 2
        fb0 = 440.0 * (2.0 ** ((b_midi - 69) / 12.0))
        fb5 = 440.0 * (2.0 ** ((b_midi + 7 - 69) / 12.0))
        env_b = np.exp(-tt_b / 0.55)
        y_bass[sb0:sb1] += ((0.80 * np.sin(2.0 * np.pi * fb0 * tt_b) + 0.52 * np.sin(2.0 * np.pi * fb5 * tt_b)) * env_b).astype(np.float32)
        # Beats 3 & 4 varying-strength plucks (`step_16` at 8, 10, 12, 13, 14) so nps_scale & flurry thresholds scale smoothly
        for idx_p, (off_t, p_amp) in enumerate(((960, 0.72), (1200, 0.34), (1440, 0.65), (1560, 0.44), (1680, 0.28))):
            sec_p = float(np.interp(bar_t0 + off_t, beat_ticks, beat_times))
            sp0 = int(round(sec_p * sr))
            sp1 = min(n_samples, sp0 + int(round(0.16 * sr)))
            if sp1 <= sp0:
                continue
            ttp = np.arange(sp1 - sp0, dtype=np.float64) / float(sr)
            fp = 440.0 * (2.0 ** ((b_midi + (idx_p % 3) * 2 - 69) / 12.0))
            y_bass[sp0:sp1] += (p_amp * np.exp(-ttp / 0.09) * np.sin(2.0 * np.pi * fp * ttp)).astype(np.float32)
    bass_wav_p = os.path.join(str(tmp_path), "bass.wav")
    sf.write(bass_wav_p, y_bass, sr)

    # C) Drums synthetic stem (`y_drums`) + General MIDI (`drums_test.mid`) with:
    #    - 8th-note kick pairs (0, 240) + 16th-note double kicks (960, 1080)
    #    - Strong backbeat snares (480, 1440) + ghost snares at 840 (0.38x) & 1680 (0.54x)
    #    - 8th-note closed hi-hats (0..1680 step 240)
    rng = np.random.default_rng(77)
    y_drums = np.zeros(n_samples, dtype=np.float32)
    drm_events_raw: list[tuple[int, int, int, float]] = []
    for bar_i in range(2, 12):
        bt0 = bar_i * 1920
        # Kicks: 8th pair (0, 240) + 16th pair (960, 1080)
        for k_off in (0, 240, 960, 1080):
            drm_events_raw.append((bt0 + k_off, 36, 105, 0.90))
        # Backbeat snares + 2 tiered ghost snares
        drm_events_raw.append((bt0 + 480, 38, 110, 0.95))
        drm_events_raw.append((bt0 + 1440, 38, 110, 0.95))
        drm_events_raw.append((bt0 + 840, 38, 72, 0.37))
        drm_events_raw.append((bt0 + 1680, 38, 84, 0.55))
        # 8th-note closed hi-hats (with Beat 1 crash every 4 bars)
        for h_step in range(8):
            h_off = h_step * 240
            if h_step == 0 and bar_i % 4 == 2:
                drm_events_raw.append((bt0 + h_off, 49, 112, 0.95))
            else:
                drm_events_raw.append((bt0 + h_off, 42, 96, 0.70))

    drm_events_raw.sort(key=lambda x: (x[0], x[1]))
    mf_drm = mido.MidiFile(ticks_per_beat=480)
    trk_drm = mido.MidiTrack()
    mf_drm.tracks.append(trk_drm)
    trk_drm.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    midi_cursor = 0
    pending_offs: list[tuple[int, int, int]] = []
    raw_midi_msgs: list[tuple[int, str, int, int]] = []
    for t_hit, gm_n, vel_n, amp_n in drm_events_raw:
        raw_midi_msgs.append((t_hit, "note_on", gm_n, vel_n))
        raw_midi_msgs.append((t_hit + 45, "note_off", gm_n, 0))
        sec_h = float(np.interp(t_hit, beat_ticks, beat_times))
        sh0 = int(round(sec_h * sr))
        sh1 = min(n_samples, sh0 + int(round(0.075 * sr)))
        if sh1 <= sh0:
            continue
        tth = np.arange(sh1 - sh0, dtype=np.float64) / float(sr)
        if gm_n == 36:
            burst = amp_n * np.exp(-tth / 0.025) * np.sin(2.0 * np.pi * 65.0 * tth)
        elif gm_n == 38:
            noise_s = rng.standard_normal(len(tth)) * 0.45
            burst = amp_n * np.exp(-tth / 0.022) * (np.sin(2.0 * np.pi * 320.0 * tth) + noise_s)
        else:
            noise_h = rng.standard_normal(len(tth))
            freq_c = 4200.0 if gm_n == 49 else 7800.0
            burst = amp_n * np.exp(-tth / (0.045 if gm_n == 49 else 0.014)) * np.sin(2.0 * np.pi * freq_c * tth) * noise_h
        y_drums[sh0:sh1] += burst.astype(np.float32)

    raw_midi_msgs.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
    for t_m, m_kind, gm_n, vel_n in raw_midi_msgs:
        trk_drm.append(mido.Message(m_kind, channel=9, note=gm_n, velocity=vel_n, time=t_m - midi_cursor))
        midi_cursor = t_m
    trk_drm.append(mido.MetaMessage("end_of_track", time=0))
    drm_mid_p = os.path.join(str(tmp_path), "drums_test.mid")
    mf_drm.save(drm_mid_p)

    # D) Transkun Piano MIDI (`piano_test.mid`) with 5-note RH downbeat chords (430 ms),
    #    Beat-2 3-note chords (275 ms), Beat-3 2-note dyads (190 ms), and Beat-4 melodic 8th runs
    mf_pno = mido.MidiFile(ticks_per_beat=480)
    trk_pno = mido.MidiTrack()
    mf_pno.tracks.append(trk_pno)
    trk_pno.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    pno_msgs: list[tuple[int, str, int, int]] = []
    for bar_i in range(2, 12):
        bt0 = bar_i * 1920
        shift_st = (bar_i % 2) * 2
        # Beat 1: 5-note RH chord within 14st span, 430 ms (= 412 ticks at 120 BPM)
        for p_n in (55 + shift_st, 59 + shift_st, 62 + shift_st, 65 + shift_st, 67 + shift_st):
            pno_msgs.append((bt0, "note_on", p_n, 98))
            pno_msgs.append((bt0 + 412, "note_off", p_n, 0))
        # Beat 2 (+480t): 3-note triad, 275 ms (= 264 ticks at 120 BPM)
        for p_n in (57 + shift_st, 60 + shift_st, 64 + shift_st):
            pno_msgs.append((bt0 + 480, "note_on", p_n, 94))
            pno_msgs.append((bt0 + 480 + 264, "note_off", p_n, 0))
        # Beat 3 (+960t): 2-note dyad, 190 ms (= 182 ticks at 120 BPM)
        for p_n in (59 + shift_st, 62 + shift_st):
            pno_msgs.append((bt0 + 960, "note_on", p_n, 92))
            pno_msgs.append((bt0 + 960 + 182, "note_off", p_n, 0))
        # Beat 4 (+1440t, +1680t): melodic 8th notes
        pno_msgs.append((bt0 + 1440, "note_on", 64 + shift_st, 90))
        pno_msgs.append((bt0 + 1440 + 180, "note_off", 64 + shift_st, 0))
        pno_msgs.append((bt0 + 1680, "note_on", 62 + shift_st, 88))
        pno_msgs.append((bt0 + 1680 + 180, "note_off", 62 + shift_st, 0))

    pno_msgs.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
    pno_cursor = 0
    for t_m, m_kind, p_n, vel_n in pno_msgs:
        trk_pno.append(mido.Message(m_kind, channel=0, note=p_n, velocity=vel_n, time=t_m - pno_cursor))
        pno_cursor = t_m
    trk_pno.append(mido.MetaMessage("end_of_track", time=0))
    pno_mid_p = os.path.join(str(tmp_path), "piano_test.mid")
    mf_pno.save(pno_mid_p)

    # Full-mix WAV combining guitar + bass + drums so audibility gates pass naturally
    y_mix = np.clip(0.55 * y_gtr + 0.65 * y_bass + 0.70 * y_drums, -0.98, 0.98).astype(np.float32)
    mix_wav_p = os.path.join(str(tmp_path), "mix.wav")
    sf.write(mix_wav_p, y_mix, sr)

    # Precompute bass CQT once for `enrich_bass_long_sustain_chords`
    import librosa
    b_cqt_mag = np.abs(
        librosa.cqt(
            y=librosa.util.normalize(bc.bandpass_filter(y_bass, sr, 35.0, 900.0)),
            sr=sr,
            hop_length=bc.HOP_LENGTH,
            fmin=float(librosa.midi_to_hz(28)),
            n_bins=36,
            bins_per_octave=12,
        )
    )

    def _compile_all_instruments_at_dial(d_val: int) -> dict:
        # 1. Guitar
        g_evs = gc.extract_guitar_cqt_notes(
            gtr_wav_p,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            intensity="standard",
            mix_wav=mix_wav_p,
            guitar_dial=d_val,
        )
        g_trk, _, _, _ = gc.build_guitar_5lane_track(
            g_evs, beat_ticks=beat_ticks, global_bpm=bpm, tk=1, ch=1, guitar_dial=d_val
        )

        # 2. Bass
        b_evs = bc.extract_bass_f0_notes(
            bass_wav_p,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            intensity="standard",
            mix_wav=mix_wav_p,
            bass_dial=d_val,
        )
        b_evs, b_chd_info = bc.enrich_bass_long_sustain_chords(
            b_evs,
            cqt_mag=b_cqt_mag,
            midi_min=28,
            sr=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            bass_dial=d_val,
        )
        b_trk, _, _, _ = bc.build_bass_5lane_track(
            b_evs, beat_ticks=beat_ticks, global_bpm=bpm, tk=2, ch=2, bass_dial=d_val
        )

        # 3. Drums (1x + 2X)
        d_trk, d_counts = td.build_hybrid_drums_from_midi(
            drm_mid_p,
            y_drums,
            sr=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            mix_wav=mix_wav_p,
            lead_in_pad_sec=0.0,
            tk=3,
            ch=9,
            drums_dial=d_val,
        )
        d2x_raw = d_counts.get("_drums_2x_track")
        d2x_evs = []
        if d2x_raw is not None:
            for e in d2x_raw:
                if isinstance(e, NoteEvent):
                    d2x_evs.append(NoteEvent(int(e.t), Pitch(int(e.n)), int(e.L), int(e.v), tk=4, ch=9))
                elif isinstance(e, MetaEvent) and getattr(e, "mtype", None) != pt.M_TRACKNAME:
                    d2x_evs.append(MetaEvent(int(e.t), e.mtype, e.value, tk=4))
        d2x_trk = EventList(d2x_evs, duration=max_tick)

        # 4. 5-Lane Keys & 5. 25-Key Pro Keys
        k_evs, _ = ks.load_transkun_midi_events(
            pno_mid_p,
            time_to_tick_fn=lambda sec: float(np.interp(sec, beat_times, beat_ticks)),
            tick_to_bpm_fn=lambda _t: bpm,
            keys_dial=d_val,
            pro_keys_dial=d_val,
        )
        k_trk, _, _, k_stats = ks.compile_key_events_to_5lane_track(
            k_evs,
            beat_ticks=beat_ticks,
            global_bpm=bpm,
            tk=5,
            ch=3,
            keys_dial=d_val,
            pro_keys_dial=d_val,
        )
        pro_tracks = k_stats["pro_keys_tracks"]

        return {
            "guitar_trk": g_trk,
            "bass_trk": b_trk,
            "bass_chords": b_chd_info["upgraded_chords"],
            "drums_trk": d_trk,
            "drums_2x_trk": d2x_trk,
            "keys_trk": k_trk,
            "keys_stats": k_stats,
            "pro_tracks": pro_tracks,
        }

    compiled_by_dial = {d: _compile_all_instruments_at_dial(d) for d in (1, 2, 5, 9, 10)}

    # ------------------------------------------------------------------
    # Requirement 1: Strict Monotonic Scaling Across Dial 2 < Dial 5 < Dial 9
    # ------------------------------------------------------------------
    # Guitar (Expert & Total EMHX)
    g_exp = {d: _count_playable_5lane(compiled_by_dial[d]["guitar_trk"], 96, 100) for d in (2, 5, 9)}
    g_all = {d: _count_playable_5lane(compiled_by_dial[d]["guitar_trk"], 60, 100) for d in (2, 5, 9)}
    assert g_exp[2] < g_exp[5] < g_exp[9], f"Guitar Expert gems must scale monotonically (2<5<9): {g_exp}"
    assert g_all[2] < g_all[5] < g_all[9], f"Guitar EMHX gems must scale monotonically (2<5<9): {g_all}"

    # Bass (Expert & Total EMHX; Dial 2 strictly monophonic)
    assert compiled_by_dial[2]["bass_chords"] == 0, "Bass Dial <= 2 must be strictly monophonic (0 chords)"
    b_exp = {d: _count_playable_5lane(compiled_by_dial[d]["bass_trk"], 96, 100) for d in (2, 5, 9)}
    b_all = {d: _count_playable_5lane(compiled_by_dial[d]["bass_trk"], 60, 100) for d in (2, 5, 9)}
    assert b_exp[2] < b_exp[5] < b_exp[9], f"Bass Expert gems must scale monotonically (2<5<9): {b_exp}"
    assert b_all[2] < b_all[5] < b_all[9], f"Bass EMHX gems must scale monotonically (2<5<9): {b_all}"

    # Drums (Expert & Total EMHX)
    d_exp = {d: _count_playable_5lane(compiled_by_dial[d]["drums_trk"], 96, 100) for d in (2, 5, 9)}
    d_all = {d: _count_playable_5lane(compiled_by_dial[d]["drums_trk"], 60, 100) for d in (2, 5, 9)}
    assert d_exp[2] < d_exp[5] < d_exp[9], f"Drums Expert gems must scale monotonically (2<5<9): {d_exp}"
    assert d_all[2] < d_all[5] < d_all[9], f"Drums EMHX gems must scale monotonically (2<5<9): {d_all}"

    # 5-Lane Keys (Expert & Total EMHX; Dial 2 allows 0 triads)
    assert compiled_by_dial[2]["keys_stats"]["triads"] == 0, "5-Lane Keys Dial <= 2 must forbid 3-note triads"
    k_exp = {d: _count_playable_5lane(compiled_by_dial[d]["keys_trk"], 96, 100) for d in (2, 5, 9)}
    k_all = {d: _count_playable_5lane(compiled_by_dial[d]["keys_trk"], 60, 100) for d in (2, 5, 9)}
    assert k_exp[2] < k_exp[5] < k_exp[9], f"5-Lane Keys Expert gems must scale monotonically (2<5<9): {k_exp}"
    assert k_all[2] < k_all[5] < k_all[9], f"5-Lane Keys EMHX gems must scale monotonically (2<5<9): {k_all}"

    # 25-Key Pro Keys (Expert & Total X+H+M+E)
    pk_exp = {d: _count_pro_keys(compiled_by_dial[d]["pro_tracks"]["PART REAL_KEYS_X"]) for d in (2, 5, 9)}
    pk_all = {
        d: sum(
            _count_pro_keys(compiled_by_dial[d]["pro_tracks"][tn])
            for tn in ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E")
        )
        for d in (2, 5, 9)
    }
    assert pk_exp[2] < pk_exp[5] < pk_exp[9], f"Pro Keys X gems must scale monotonically (2<5<9): {pk_exp}"
    assert pk_all[2] < pk_all[5] < pk_all[9], f"Pro Keys XHME gems must scale monotonically (2<5<9): {pk_all}"

    # ------------------------------------------------------------------
    # Requirement 2: `--pro-keys-dial 9` Unlocks `rbn_strict=False` (`4+` Note RH Chords)
    #                While `--pro-keys-dial 2` Caps `PART REAL_KEYS_X` at `<= 2` Notes
    # ------------------------------------------------------------------
    max_sim_pk2 = _max_simul_pro_keys(compiled_by_dial[2]["pro_tracks"]["PART REAL_KEYS_X"])
    max_sim_pk5 = _max_simul_pro_keys(compiled_by_dial[5]["pro_tracks"]["PART REAL_KEYS_X"])
    max_sim_pk9 = _max_simul_pro_keys(compiled_by_dial[9]["pro_tracks"]["PART REAL_KEYS_X"])
    assert max_sim_pk2 <= 2, f"--pro-keys-dial 2 must cap PART REAL_KEYS_X at <= 2 notes, got {max_sim_pk2}"
    assert max_sim_pk5 == 4, f"--pro-keys-dial 5 must cap PART REAL_KEYS_X at 4 notes (rbn_strict=True), got {max_sim_pk5}"
    assert max_sim_pk9 >= 5, f"--pro-keys-dial 9 must unlock 4+ (5-note) RH chords on PART REAL_KEYS_X, got {max_sim_pk9}"
    # Lower Pro Keys difficulties remain strictly RBN-compliant even at Dial 9/10!
    assert _max_simul_pro_keys(compiled_by_dial[9]["pro_tracks"]["PART REAL_KEYS_H"]) <= 3
    assert _max_simul_pro_keys(compiled_by_dial[9]["pro_tracks"]["PART REAL_KEYS_M"]) <= 2
    assert _max_simul_pro_keys(compiled_by_dial[9]["pro_tracks"]["PART REAL_KEYS_E"]) <= 1

    # ------------------------------------------------------------------
    # Requirement 3: 100% CARV / Magma / Profile Audit PASS at Dial 1, Dial 5, and Dial 10
    # ------------------------------------------------------------------
    for d_audit in (1, 5, 10):
        comp = compiled_by_dial[d_audit]
        smf_events: list = [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            pt.TempoEvent(0, bpm, tk=0),
            pt.TimeSignatureEvent(0, 4, 4, tk=0),
        ]

        def _append_named_track(tk_idx: int, name_str: str, src_evl: EventList) -> None:
            smf_events.append(MetaEvent(0, pt.M_TRACKNAME, name_str, tk=tk_idx))
            for ev in src_evl:
                if isinstance(ev, NoteEvent):
                    smf_events.append(NoteEvent(int(ev.t), Pitch(int(ev.n)), int(ev.L), int(ev.v), tk=tk_idx, ch=int(ev.ch)))
                elif isinstance(ev, MetaEvent) and getattr(ev, "mtype", None) != pt.M_TRACKNAME:
                    smf_events.append(MetaEvent(int(ev.t), ev.mtype, ev.value, tk=tk_idx))

        _append_named_track(1, "PART GUITAR", comp["guitar_trk"])
        _append_named_track(2, "PART BASS", comp["bass_trk"])
        _append_named_track(3, "PART DRUMS", comp["drums_trk"])
        if len(comp["drums_2x_trk"]) > 0:
            _append_named_track(4, "PART DRUMS_2X", comp["drums_2x_trk"])
        _append_named_track(5, "PART KEYS", comp["keys_trk"])
        for offset_pk, pk_name in enumerate(("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E"), start=6):
            _append_named_track(offset_pk, pk_name, comp["pro_tracks"][pk_name])

        # Add BEAT & EVENTS tracks so full CARV `audit_chart(mid_path)` also validates end-to-end
        smf_events.append(MetaEvent(0, pt.M_TRACKNAME, "BEAT", tk=10))
        for b_idx, bt_val in enumerate(beat_ticks[:-1]):
            beat_pitch = 12 if (b_idx % 4 == 0) else 13
            smf_events.append(NoteEvent(int(bt_val), Pitch(beat_pitch), 120, 96, tk=10, ch=1))
        smf_events.append(MetaEvent(0, pt.M_TRACKNAME, "EVENTS", tk=11))
        smf_events.append(MetaEvent(0, pt.M_TEXT, "[music_start]", tk=11))
        smf_events.append(MetaEvent(int(beat_ticks[-2]), pt.M_TEXT, "[music_end]", tk=11))
        smf_events.append(MetaEvent(max_tick, pt.M_TEXT, "[end]", tk=11))

        dial_dir = os.path.join(str(tmp_path), f"pkg_dial_{d_audit}")
        os.makedirs(dial_dir, exist_ok=True)
        mid_p = os.path.join(dial_dir, "notes.mid")
        full_score = EventList(smf_events, duration=max_tick)
        pt.writesmf(full_score, mid_p)

        inst_rep = aud.audit_instrument_chart_and_difficulties(mid_p)
        assert inst_rep["all_ok"] is True, f"Dial {d_audit} failed profile audit: {inst_rep['errors']}"
        assert aud.audit_chart(mid_p) is True, f"Dial {d_audit} failed full CARV audit_chart()"


def test_bass_expert_double_stop_preserves_rbn_lane_consistency():
    """
    When Expert PART BASS introduces lane 4 (Orange) solely via an Expert-only
    2-note double-stop `[2, 4]`, Hard/Medium/Easy must stay monophonic (`0` chords)
    while still including all 5 Expert lanes `{0, 1, 2, 3, 4}` for RBN Lane Consistency.
    """
    bass_events = []
    tick = 3840
    for idx in range(24):
        if idx == 10:
            # Sole occurrence of Orange (4) is the upper note of an Expert double-stop
            lanes = [2, 4]
            pitches = [45, 52]
            raw_dur = 960
            step = 1440
        else:
            lane = idx % 4  # strictly lanes 0..3
            lanes = [lane]
            pitches = [40 + lane * 2]
            raw_dur = 240
            step = 480
        bass_events.append(
            {
                "tick": tick,
                "lanes": lanes,
                "L": raw_dur,
                "raw_dur": raw_dur,
                "pitches": pitches,
                "local_bpm": 140.0,
            }
        )
        tick += step

    reduced_evs, counts = dr.reduce_5lane_difficulties(
        bass_events,
        min_sustain_ticks=360,
        sustain_gap_ticks=120,
        tk=2,
        ch=2,
        global_bpm=140.0,
        is_bass=True,
    )

    for diff_name, base_pitch in (("Hard", 84), ("Medium", 72), ("Easy", 60)):
        assert counts[diff_name]["chords"] == 0, f"PART BASS {diff_name} must remain monophonic (0 chords)"
        diff_lanes = {
            int(ev.n) - base_pitch
            for ev in reduced_evs
            if isinstance(ev, NoteEvent) and base_pitch <= int(ev.n) <= base_pitch + 4
        }
        assert diff_lanes == {0, 1, 2, 3, 4}, (
            f"PART BASS {diff_name} missing Expert double-stop lane(s): got {sorted(diff_lanes)}"
        )


def test_orchestral_timpani_tom_routing_and_hysteresis():
    """Verify 140 Hz pitched timpani -> Blue Tom (99+111), <3st follow-up stays Blue Tom via hysteresis, 90 Hz -> Green Tom (100+112), broadband -> Kick (96)."""
    sr = 44100
    t = np.arange(int(0.16 * sr), dtype=np.float64) / float(sr)
    env = np.exp(-t / 0.085)

    burst_140 = (0.65 * np.sin(2.0 * np.pi * 140.0 * t) * env).astype(np.float32)
    burst_130 = (0.65 * np.sin(2.0 * np.pi * 130.0 * t) * env).astype(np.float32)
    burst_120 = (0.65 * np.sin(2.0 * np.pi * 120.0 * t) * env).astype(np.float32)
    burst_90 = (0.65 * np.sin(2.0 * np.pi * 90.0 * t) * env).astype(np.float32)

    rng = np.random.default_rng(1234)
    raw_noise = rng.normal(0.0, 1.0, len(t)).astype(np.float32)
    broadband_low = (td.filter_drum_band(raw_noise, sr, "bandpass", [55.0, 195.0]) * env).astype(np.float32)
    broadband_low /= max(float(np.max(np.abs(broadband_low))), 1e-6) * 1.5

    state: dict = {}
    r1 = td.classify_orchestral_hit(burst_140, sr=sr, state=state, onset_sec=3.0)
    assert r1["pitch"] == 99 and r1["tom_marker"] == 111 and not r1["is_cymbal"], r1

    r2 = td.classify_orchestral_hit(burst_130, sr=sr, state=state, onset_sec=3.5)
    assert r2["pitch"] == 99 and r2["tom_marker"] == 111, r2

    # 120 Hz (~2.66st below 140 Hz, slightly below B2 123.5 Hz) stays on Blue Tom via 3.0st hysteresis
    r2b = td.classify_orchestral_hit(burst_120, sr=sr, state=state, onset_sec=4.0)
    assert r2b["pitch"] == 99 and r2b["tom_marker"] == 111, r2b

    # 90 Hz (>3st drop) switches cleanly to Green Tom (100+112)
    r3 = td.classify_orchestral_hit(burst_90, sr=sr, state=state, onset_sec=4.5)
    assert r3["pitch"] == 100 and r3["tom_marker"] == 112 and not r3["is_cymbal"], r3

    r4 = td.classify_orchestral_hit(broadband_low, sr=sr, state=state, onset_sec=5.0)
    assert r4["pitch"] == 96 and r4["tom_marker"] is None and not r4["is_cymbal"], r4


def test_orchestral_sleigh_bell_rebound_decimation_and_blue_ride_relief():
    """Verify paired 7.5 kHz strike+rebound bursts decimate ~50% of rebounds and migrate to Blue Ride (99, no 111)."""
    sr = 44100
    t = np.arange(int(0.08 * sr), dtype=np.float64) / float(sr)
    strike = (0.60 * np.sin(2.0 * np.pi * 7500.0 * t) * np.exp(-t / 0.025)).astype(np.float32)
    rebound = (strike * 0.72).astype(np.float32)

    state: dict = {}
    kept_results: list[dict] = []
    for beat_i in range(16):
        t_strike = 3.0 + beat_i * 0.300
        res_s = td.classify_orchestral_hit(strike, sr=sr, state=state, onset_sec=t_strike, has_snare_backbeat=False)
        if not res_s["dropped"]:
            kept_results.append(res_s)
        res_r = td.classify_orchestral_hit(rebound, sr=sr, state=state, onset_sec=t_strike + 0.120, has_snare_backbeat=False)
        if not res_r["dropped"]:
            kept_results.append(res_r)

    assert len(kept_results) == 16, f"Expected 16 kept hits after rebound decimation, got {len(kept_results)}"
    blue_rides = [r for r in kept_results if r["pitch"] == 99 and r["tom_marker"] is None and r["is_cymbal"]]
    assert len(blue_rides) >= 7, f"Expected sustained sleigh-bell run to migrate to Blue Ride (99), got {kept_results}"


def test_orchestral_woodblock_alternates_yellow_blue_toms_and_whip_hits_snare():
    """Verify 1.4 kHz woodblocks alternate Y_TOM (98+110) <-> B_TOM (99+111) followed by broadband whip -> Red Snare (97)."""
    sr = 44100
    t = np.arange(int(0.14 * sr), dtype=np.float64) / float(sr)
    wb_burst = (0.60 * np.sin(2.0 * np.pi * 1400.0 * t) * np.exp(-t / 0.018)).astype(np.float32)

    rng = np.random.default_rng(77)
    whip_noise = rng.normal(0.0, 1.0, len(t)).astype(np.float32)
    whip_bp = td.filter_drum_band(whip_noise, sr, "bandpass", [900.0, 2700.0])
    whip_burst = (whip_bp * np.exp(-t / 0.010)).astype(np.float32)
    whip_burst /= max(float(np.max(np.abs(whip_burst))), 1e-6) * 1.4

    state: dict = {}
    seq = [
        td.classify_orchestral_hit(wb_burst, sr=sr, state=state, onset_sec=3.0 + i * 0.250)
        for i in range(4)
    ]
    assert [(r["pitch"], r["tom_marker"]) for r in seq] == [
        (98, 110),
        (99, 111),
        (98, 110),
        (99, 111),
    ]
    res_whip = td.classify_orchestral_hit(whip_burst, sr=sr, state=state, onset_sec=4.25)
    assert res_whip["pitch"] == 97 and res_whip["tom_marker"] is None and not res_whip["is_cymbal"], res_whip


def test_orchestral_drums_flag_off_preserves_default_behavior():
    """Verify orchestral_drums=False default preserves whole-track RMS gating and standard SongChartJob defaults."""
    job = crp.SongChartJob()
    assert job.orchestral_drums is False
    assert job.choral_harmonies is False

    sr = 44100
    dur_sec = 40.0
    y = np.zeros(int(dur_sec * sr), dtype=np.float32)
    # Place short 140 Hz timpani march only from 10s..15s so whole-track RMS < 0.0035 while p95_5s >= 0.01
    t_seg = np.arange(int(0.18 * sr), dtype=np.float64) / float(sr)
    pulse = (0.045 * np.sin(2.0 * np.pi * 140.0 * t_seg) * np.exp(-t_seg / 0.09)).astype(np.float32)
    for k in range(10):
        s0 = int((10.0 + k * 0.5) * sr)
        y[s0 : s0 + len(pulse)] += pulse
    whole_rms = float(np.sqrt(np.mean(y ** 2)))
    assert whole_rms < 0.0035

    beat_times = np.arange(0.0, dur_sec + 0.01, 0.5, dtype=np.float64)
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480

    tr_default, cnt_default = td.detect_multiband_drums(
        y, sr, beat_times, beat_ticks, mix_wav=None, stem_dir=None, auto_run_drumscript=False, orchestral_drums=False
    )
    assert cnt_default["Playable_Gems"] == 0 and len(list(tr_default)) == 0

    tr_orch, cnt_orch = td.detect_multiband_drums(
        y, sr, beat_times, beat_ticks, mix_wav=None, stem_dir=None, auto_run_drumscript=False, orchestral_drums=True
    )
    assert cnt_orch["Playable_Gems"] > 0 and cnt_orch.get("Orchestral_Drums") is True


def test_choral_harm2_vibrato_coalescing_and_bleed_gate():
    """Verify 523 Hz C5 +-45c 5.5 Hz vibrato -> 1 smooth sustained HARM2 tube, while -20 dB hi-reg bleed is gated out."""
    sr = 22050
    dur_sec = 6.0
    n_tot = int(dur_sec * sr)
    t = np.arange(n_tot, dtype=np.float64) / float(sr)

    # HARM1 reference (A4 = 440 Hz, amp=0.25 from 0.5s..2.1s)
    y_lead = np.zeros(n_tot, dtype=np.float32)
    m_lead = (t >= 0.5) & (t <= 2.1)
    y_lead[m_lead] = (0.25 * np.sin(2.0 * np.pi * 440.0 * t[m_lead])).astype(np.float32)

    # Backing choir: C5 (523.25 Hz) with +-45 cent 5.5 Hz vibrato during 0.5s..2.1s + -20 dB 3.4 kHz bleed during HARM1 silence (3.8s..4.8s)
    y_back = np.zeros(n_tot, dtype=np.float32)
    t_vib = t[m_lead] - 0.5
    freq_inst = 523.25 * (2.0 ** ((0.45 / 12.0) * np.sin(2.0 * np.pi * 5.5 * t_vib)))
    phase = 2.0 * np.pi * np.cumsum(freq_inst) / float(sr)
    y_back[m_lead] = (0.25 * np.sin(phase)).astype(np.float32)

    m_bleed = (t >= 3.8) & (t <= 4.8)
    y_back[m_bleed] = (0.025 * np.sin(2.0 * np.pi * 3400.0 * t[m_bleed])).astype(np.float32)

    beat_times = np.arange(0.0, dur_sec + 0.01, 0.5, dtype=np.float64)
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480
    lead_tubes = [
        vh.VocalNoteTube(
            lyric="Night", midi_pitch=69, start_sec=0.5, end_sec=2.1, start_tick=480, end_tick=2016
        )
    ]

    out_tubes = vh.extract_choral_harmony_tubes_from_audio(
        y_vox=y_back,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        lead_tubes=lead_tubes,
        y_lead_ref=y_lead,
        lrc_onset_ticks=None,
    )
    assert len(out_tubes) == 1, f"Expected 1 smooth coalesced C5 HARM2 tube, got {out_tubes}"
    assert out_tubes[0].midi_pitch == 72, f"Expected MIDI 72 (C5), got {out_tubes[0].midi_pitch}"
    assert (out_tubes[0].end_sec - out_tubes[0].start_sec) >= 1.2


def test_stitch_album_two_mini_packages_passes_carv(tmp_path):
    """Build 2 valid 4/4 and 3/4 mini packages with conflicting Pro Keys viewports and optional drums, stitch, and pass RB3 CARV."""
    sr = 44100
    p1 = tmp_path / "01_Mini_4_4"
    p2 = tmp_path / "02_Mini_3_4"
    p1.mkdir()
    p2.mkdir()

    def _make_mini_pkg(pkg_dir, num: int, den: int, shift_val: int, note_p: int, include_drums: bool):
        import subprocess

        dur_s = 12.0 if num == 4 else 9.0
        ffmpeg_exe = sa.find_ffmpeg_executable()

        def _write_ogg_safe(out_ogg) -> None:
            if ffmpeg_exe:
                subprocess.run(
                    [
                        ffmpeg_exe,
                        "-y",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"anullsrc=r={sr}:cl=stereo",
                        "-t",
                        str(dur_s),
                        "-c:a",
                        "libvorbis",
                        "-q:a",
                        "1",
                        str(out_ogg),
                    ],
                    check=True,
                )
            else:
                rem = int(dur_s * sr)
                blk = np.zeros((4096, 2), dtype=np.float32)
                with sf.SoundFile(str(out_ogg), mode="w", samplerate=sr, channels=2, format="OGG", subtype="VORBIS") as wf:
                    while rem > 0:
                        n_w = min(rem, len(blk))
                        wf.write(blk[:n_w])
                        rem -= n_w

        _write_ogg_safe(pkg_dir / "song.ogg")
        if include_drums:
            _write_ogg_safe(pkg_dir / "drums.ogg")

        bar_t = num * 480
        total_t = 6 * bar_t
        bpm = 120.0
        hdrs = pt.title("Mini") & pt.timesig(num, den) & pt.tempo(bpm)
        tracks_meta = [("PART GUITAR", 1, 1), ("PART KEYS", 2, 3), ("PART REAL_KEYS_X", 3, 3), ("PART REAL_KEYS_H", 4, 3), ("PART REAL_KEYS_M", 5, 3), ("PART REAL_KEYS_E", 6, 3), ("EVENTS", 7, 1), ("BEAT", 8, 1)]
        if include_drums:
            tracks_meta.append(("PART DRUMS", 9, 10))
        for nm, tki, chi in tracks_meta:
            hdrs = hdrs & pt.trackname(nm, tk=tki, ch=chi)

        evs: list = list(hdrs.stream())
        # Add notes >= 3.0s (>= 2880 ticks @ 120 BPM)
        for bar_i in range(2, 5):
            t0 = bar_i * bar_t
            lane_i = (bar_i - 2) % 3
            evs.append(NoteEvent(t=t0, n=Pitch(96 + lane_i), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t0, n=Pitch(84 + lane_i), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t0, n=Pitch(72 + lane_i), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t0, n=Pitch(60 + lane_i), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t0, n=Pitch(96 + lane_i), L=60, v=96, tk=2, ch=3))
            evs.append(NoteEvent(t=t0, n=Pitch(84 + lane_i), L=60, v=96, tk=2, ch=3))
            evs.append(NoteEvent(t=t0, n=Pitch(72 + lane_i), L=60, v=96, tk=2, ch=3))
            evs.append(NoteEvent(t=t0, n=Pitch(60 + lane_i), L=60, v=96, tk=2, ch=3))
        for tk_pk in (3, 4, 5, 6):
            evs.append(NoteEvent(t=0, n=Pitch(shift_val), L=120, v=96, tk=tk_pk, ch=3))
            evs.append(NoteEvent(t=2 * bar_t, n=Pitch(note_p), L=120, v=96, tk=tk_pk, ch=3))
        if include_drums:
            evs.extend([
                MetaEvent(0, pt.M_TEXT, "[mix 0 drums0]", tk=9),
                MetaEvent(120, pt.M_TEXT, "[mix 1 drums0]", tk=9),
                MetaEvent(240, pt.M_TEXT, "[mix 2 drums0]", tk=9),
                MetaEvent(360, pt.M_TEXT, "[mix 3 drums0]", tk=9),
            ])
            for bar_i in range(2, 5):
                for d_b in (96, 84, 72, 60):
                    evs.append(NoteEvent(t=bar_i * bar_t, n=Pitch(d_b), L=60, v=96, tk=9, ch=10))
        evs.extend([
            MetaEvent(2 * bar_t, pt.M_TEXT, "[music_start]", tk=7),
            MetaEvent(2 * bar_t, pt.M_TEXT, "[prc_sec]", tk=7),
            MetaEvent(total_t - 60, pt.M_TEXT, "[music_end]", tk=7),
            MetaEvent(total_t, pt.M_TEXT, "[end]", tk=7),
        ])
        for bt in range(0, total_t - 480 + 1, 480):
            evs.append(NoteEvent(t=bt, n=Pitch(12 if bt % bar_t == 0 else 13), L=60, v=96, tk=8, ch=1))
        EventList(evs, duration=total_t).writesmf(str(pkg_dir / "notes.mid"))

    _make_mini_pkg(p1, 4, 4, 0, 50, True)
    _make_mini_pkg(p2, 3, 4, 9, 71, False)

    out_album = tmp_path / "Stitched_Album"
    out_dir_res, ok = sa.stitch_album(
        package_dirs=[str(p1), str(p2)],
        out_dir=str(out_album),
        name="Mini Album",
        artist="Test",
        album="Mini",
        target="rb3",
        run_audit=True,
    )
    assert ok is True
    assert os.path.isfile(os.path.join(out_dir_res, "song.ogg"))
    assert os.path.isfile(os.path.join(out_dir_res, "drums.ogg"))
    assert os.path.isfile(os.path.join(out_dir_res, "song.ini"))
    sc = pt.readsmf(os.path.join(out_dir_res, "notes.mid"))
    ev_texts = [str(getattr(e, "value", "")).strip() for e in sc.stream() if getattr(e, "mtype", None) == pt.M_TEXT]
    assert sum(1 for x in ev_texts if x == "[end]") == 1
    assert sum(1 for x in ev_texts if x.startswith("[prc_")) == 2



