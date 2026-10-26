import os
import numpy as np
import pytest
import pytakt as pt
from pytakt import Pitch, NoteEvent, MetaEvent, EventList, tempo, timesig, title, trackname, M_TEXT

from auditor import (
    audit_chart,
    compute_carv_scorecard,
    get_chart_gen_eval_metrics,
)
from tempo_and_drums import extract_beat_grid, build_dynamic_conductor, generate_overdrive_phrases
from guitar_and_bass import (
    build_5lane_track,
    auto_calibrate_onsets,
    enforce_riff_consistency,
    route_lead_dominance,
    inspect_stem_activity,
    auto_detect_genre,
    detect_ai_music_profile,
    synthesize_ai_rhythm_pocket,
    route_bass_secondary_guitar,
    resolve_isolated_16th_pairs,
    detect_ghost_piano_bleed,
    detect_macro_crescendo_arc,
    apply_macro_crescendo_subdivision,
    detect_and_tag_trill_sequences,
    compute_dual_band_bass_envelopes,
    should_merge_bass_same_pitch_sustain,
    apply_bass_pocket_and_crescendo_subdivision,
)
from difficulty_reducer import reduce_drum_difficulties, reduce_5lane_difficulties, reduce_keys_difficulties


def _build_valid_test_score() -> EventList:
    """Construct a valid multi-track RB3 Format-1 score that satisfies all CARV & ChartGenEval rules."""
    beat_times = np.arange(0, 25, dtype=np.float64) * 0.5  # 120 BPM, 24 beats (12.0s)
    beat_ticks = np.arange(0, 25, dtype=np.int64) * 480
    end_tick = int(beat_ticks[-1])

    conductor = build_dynamic_conductor(
        beat_times,
        120.0,
        song_title="Unit Test Song",
        track_headers=[
            ("PART GUITAR", 1, 1),
            ("PART DRUMS", 3, 10),
            ("EVENTS", 5, 1),
            ("BEAT", 6, 1),
        ],
    )

    # First playable gem at tick 2880 = 3.00s (>= 2.50s rule)
    guitar_events = [
        {"tick": 2880, "pitches": [60], "raw_dur": 60, "attack_rms": 1.0},
        {"tick": 3120, "pitches": [62], "raw_dur": 60, "attack_rms": 0.9},
        {"tick": 3360, "pitches": [64], "raw_dur": 60, "attack_rms": 0.9},
        {"tick": 3840, "pitches": [60, 67], "raw_dur": 480, "attack_rms": 1.1},
    ]
    guitar_track, _, _, _ = build_5lane_track(
        guitar_events, beat_ticks=beat_ticks, global_bpm=120.0, tk=1, ch=1
    )

    drum_expert = [
        NoteEvent(t=2880, n=Pitch(96), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=3360, n=Pitch(97), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=3840, n=Pitch(96), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=3840, n=Pitch(98), L=60, v=100, tk=3, ch=10),
    ]
    drum_reduced, _ = reduce_drum_difficulties(drum_expert, tk=3, ch=10)
    # Non-overlapping Overdrive (measure 2: 3840..5760) and Drum Fill (measure 4: 7680..9600)
    drum_markers = [
        NoteEvent(t=3840, n=Pitch(116), L=1920, v=100, tk=3, ch=10),
    ] + [
        NoteEvent(t=7680, n=Pitch(p), L=1920, v=100, tk=3, ch=10)
        for p in range(120, 125)
    ]
    drums_track = EventList(drum_expert + drum_reduced + drum_markers, duration=end_tick)

    events_track = EventList(
        [
            MetaEvent(2880, M_TEXT, "[music_start]", tk=5, ch=1),
            MetaEvent(end_tick - 480, M_TEXT, "[music_end]", tk=5, ch=1),
            MetaEvent(end_tick, M_TEXT, "[end]", tk=5, ch=1),
        ],
        duration=end_tick,
    )

    beat_notes = [
        NoteEvent(
            t=b_t,
            n=Pitch(12 if b_t % 1920 == 0 else 13),
            L=60,
            v=100,
            tk=6,
            ch=1,
        )
        for b_t in range(0, end_tick - 480 + 1, 480)
    ]
    beat_track = EventList(beat_notes, duration=end_tick)

    return conductor & guitar_track & drums_track & events_track & beat_track


def test_auditor_valid_scorecard_and_table(tmp_path, capsys):
    score = _build_valid_test_score()
    midi_path = str(tmp_path / "valid_notes.mid")
    score.writesmf(midi_path)

    assert audit_chart(midi_path) is True
    captured = capsys.readouterr().out
    assert "RB3 CARV / MAGMA & CHARTGENEVAL PLAYABILITY SCORECARD" in captured
    assert "grid_phase_offset_ms" in captured
    assert "transition_familiarity" in captured
    assert "density_spike_ratio" in captured
    assert "Audit passed." in captured

    report = compute_carv_scorecard(pt.readsmf(midi_path))
    assert report["all_ok"] is True
    assert 40.0 <= report["tempo_stats"]["bpm_min"] <= report["tempo_stats"]["bpm_max"] <= 300.0
    assert report["tempo_stats"]["first_gem_sec"] >= 2.50
    assert report["tempo_stats"]["beat_end_aligned"] is True
    assert report["total_illegal_chords"] == 0
    assert report["total_invalid_nonsustain"] == 0
    assert report["drum_fill_od_overlaps"] == 0


def test_auditor_catches_carv_invariants():
    base_score = _build_valid_test_score()
    end_tick = 24 * 480

    # 1. Illegal G+R+O 3-note chord on Expert Guitar (96, 97, 100)
    bad_gro = base_score & EventList(
        [
            NoteEvent(t=4800, n=Pitch(96), L=60, v=100, tk=1, ch=1),
            NoteEvent(t=4800, n=Pitch(97), L=60, v=100, tk=1, ch=1),
            NoteEvent(t=4800, n=Pitch(100), L=60, v=100, tk=1, ch=1),
        ],
        duration=end_tick,
    )
    rep_gro = compute_carv_scorecard(bad_gro)
    assert rep_gro["total_illegal_chords"] >= 1
    assert rep_gro["all_ok"] is False

    # 2. Illegal 1-4 chord on Medium Guitar (72 + 75) and chord on Easy Guitar (60 + 61)
    bad_med_easy = base_score & EventList(
        [
            NoteEvent(t=5280, n=Pitch(72), L=60, v=100, tk=1, ch=1),
            NoteEvent(t=5280, n=Pitch(75), L=60, v=100, tk=1, ch=1),
            NoteEvent(t=5760, n=Pitch(60), L=60, v=100, tk=1, ch=1),
            NoteEvent(t=5760, n=Pitch(61), L=60, v=100, tk=1, ch=1),
        ],
        duration=end_tick,
    )
    rep_me = compute_carv_scorecard(bad_med_easy)
    assert rep_me["total_illegal_chords"] == 2
    assert rep_me["all_ok"] is False

    # 3. Illegal 3-limb hit on Medium Drums (72+73+74) and kick-paired gem on Easy Drums (60+61)
    bad_drums = base_score & EventList(
        [
            NoteEvent(t=5280, n=Pitch(72), L=60, v=100, tk=3, ch=10),
            NoteEvent(t=5280, n=Pitch(73), L=60, v=100, tk=3, ch=10),
            NoteEvent(t=5280, n=Pitch(74), L=60, v=100, tk=3, ch=10),
            NoteEvent(t=5760, n=Pitch(60), L=60, v=100, tk=3, ch=10),
            NoteEvent(t=5760, n=Pitch(61), L=60, v=100, tk=3, ch=10),
        ],
        duration=end_tick,
    )
    rep_drums = compute_carv_scorecard(bad_drums)
    assert rep_drums["total_illegal_chords"] == 2
    assert rep_drums["all_ok"] is False

    # 4. Non-sustained gem > 120 ticks (160 ticks) and Drum Fill / Overdrive overlap
    bad_nonsus_and_overlap = base_score & EventList(
        [
            NoteEvent(t=6240, n=Pitch(96), L=160, v=100, tk=1, ch=1),
            NoteEvent(t=7680, n=Pitch(116), L=1920, v=100, tk=3, ch=10),  # Overlaps fill at 7680
        ],
        duration=end_tick,
    )
    rep_ovlp = compute_carv_scorecard(bad_nonsus_and_overlap)
    assert rep_ovlp["total_invalid_nonsustain"] >= 1
    assert rep_ovlp["drum_fill_od_overlaps"] >= 1
    assert rep_ovlp["all_ok"] is False


def test_chart_gen_eval_metrics():
    score = _build_valid_test_score()
    cge = get_chart_gen_eval_metrics(score)

    assert cge["grid_phase_offset_ms"] == pytest.approx(0.0, abs=1e-3)
    assert cge["grid_phase_p95_ms"] == pytest.approx(0.0, abs=1e-3)
    assert 0.0 <= cge["transition_familiarity"] <= 1.0
    assert cge["transition_familiarity"] >= 0.90
    assert cge["density_spike_ratio"] >= 1.0
    assert "PART GUITAR" in cge["per_track"]
    assert "PART DRUMS" in cge["per_track"]


def test_tempo_integration(tmp_path):
    y = np.zeros(44100 * 5)
    y[44100 * 3] = 1.0
    y[int(44100 * 3.5)] = 1.0
    grid_path = str(tmp_path / "test_grid.npz")
    beat_times, beat_ticks, global_bpm = extract_beat_grid(y, 44100, grid_out=grid_path)
    assert beat_times[0] == 0.0
    assert len(beat_times) == len(beat_ticks)
    assert 40.0 <= global_bpm <= 300.0


def test_viterbi_solver():
    events = [
        {"tick": 2880, "pitches": [60], "raw_dur": 480, "attack_rms": 1.0},
        {"tick": 3000, "pitches": [62], "raw_dur": 120, "attack_rms": 0.9},
        {"tick": 3120, "pitches": [64], "raw_dur": 120, "attack_rms": 0.9},
        {"tick": 3240, "pitches": [65], "raw_dur": 120, "attack_rms": 0.9},
        {"tick": 3360, "pitches": [67], "raw_dur": 120, "attack_rms": 0.9},
        {"tick": 3480, "pitches": [69], "raw_dur": 120, "attack_rms": 0.9},
    ]
    beat_ticks = np.arange(10) * 480
    global_bpm = 120.0
    track, hopos, strums, stats = build_5lane_track(events, beat_ticks, global_bpm, tk=1, ch=1)
    assert stats["playable_gems"] == 6
    cge = get_chart_gen_eval_metrics(track)
    assert cge["transition_familiarity"] == 1.0


def test_drum_reductions():
    events = [NoteEvent(t=0, n=96, L=60, v=100, tk=3, ch=10)]
    reduced, counts = reduce_drum_difficulties(events)
    assert counts["Hard"]["gems"] == 1


def test_auto_calibrate_onsets():
    sr = 44100
    hop_length = 512
    duration_sec = 40.0
    n_frames = int(duration_sec * sr / hop_length)
    beat_times = np.arange(0.0, duration_sec, 0.5, dtype=np.float64)

    # 1. Soft / round bass envelope: a few accent peaks (1.0) while most bass notes have subtle prominence (0.045 - 0.095)
    soft_env = np.full(n_frames, 0.05, dtype=np.float64)
    soft_env[int(4.0 * sr / hop_length)] = 1.05  # occasional loud transient
    for idx_n, t_sec in enumerate(np.arange(3.0, duration_sec - 1.0, 0.35)):
        f_idx = int(t_sec * sr / hop_length)
        if 1 <= f_idx < n_frames - 1:
            prom = 0.045 + 0.050 * ((idx_n % 4) / 3.0)
            soft_env[f_idx] = max(soft_env[f_idx], 0.05 + prom)
    soft_rms = soft_env * 0.02

    frames_soft, delta_soft, prof_soft = auto_calibrate_onsets(
        soft_env,
        sr,
        hop_length,
        beat_times,
        role="bass",
        intensity="standard",
        wait=3,
        rms=soft_rms,
    )

    # 2. High-density noisy guitar envelope: frequent chatter spikes (0.06 - 0.16) plus true melodic attacks (0.25 - 0.95)
    noisy_env = np.full(n_frames, 0.04, dtype=np.float64)
    for f_idx in range(10, n_frames - 10, 5):  # ~17 chatter spikes per second
        chatter = 0.06 + 0.10 * ((f_idx // 5) % 4) / 3.0
        noisy_env[f_idx] = 0.04 + chatter
    for idx_n, t_sec in enumerate(np.arange(3.0, duration_sec - 0.5, 0.36)):  # ~2.8 true notes per second
        f_idx = int(t_sec * sr / hop_length)
        if 1 <= f_idx < n_frames - 1:
            noisy_env[f_idx] = 0.30 + 0.65 * ((idx_n % 5) / 4.0)
    noisy_rms = noisy_env * 0.08

    frames_noisy, delta_noisy, prof_noisy = auto_calibrate_onsets(
        noisy_env,
        sr,
        hop_length,
        beat_times,
        role="guitar",
        intensity="standard",
        wait=3,
        rms=noisy_rms,
    )

    assert delta_soft < 0.075, f"Expected low delta on soft bass envelope, got {delta_soft}"
    assert delta_noisy > 0.15, f"Expected higher delta on noisy envelope, got {delta_noisy}"
    assert delta_noisy > delta_soft
    assert 1.0 <= prof_soft["active_nps"] <= 2.9
    assert 2.0 <= prof_noisy["active_nps"] <= 3.8
    assert prof_soft["stem_floor"] > 0.0 and prof_noisy["stem_floor"] > prof_soft["stem_floor"]


def test_classic_highway_invariants():
    """Verify Classic Rock Band Highway rules:
    - 0 [ld_range_shift] text events
    - 0 MIDI 102 (Force Strum) or MIDI 90 (Hard Force Strum) events
    - 0 120-124 fill lanes or 126-127 free-form lanes on 5-lane tracks
    - <= 8 Overdrive (MIDI 116) phrases per track
    """
    beat_ticks = np.arange(0, 64 * 4 + 1, dtype=np.int64) * 480  # 64 measures
    events = []
    for bar in range(2, 60):
        base_t = bar * 1920
        events.append({"tick": base_t, "pitches": [52], "raw_dur": 240, "attack_rms": 1.0})
        events.append({"tick": base_t + 240, "pitches": [52], "raw_dur": 120, "attack_rms": 0.9})  # same pitch repeat
        events.append({"tick": base_t + 480, "pitches": [55], "raw_dur": 240, "attack_rms": 0.95})
        events.append({"tick": base_t + 720, "pitches": [57], "raw_dur": 120, "attack_rms": 0.9})  # fast slur
        events.append({"tick": base_t + 960, "pitches": [59, 64], "raw_dur": 480, "attack_rms": 1.1})

    track, hopos, strums, stats = build_5lane_track(events, beat_ticks, global_bpm=140.0, tk=1, ch=1)
    assert strums == 0

    for ev in track:
        if isinstance(ev, MetaEvent) and ev.htype == M_TEXT:
            assert "ld_range_shift" not in str(ev.value)
        elif isinstance(ev, NoteEvent):
            p = int(ev.n)
            assert p not in (90, 102, 120, 121, 122, 123, 124, 126, 127), f"Unexpected MIDI pitch {p} on 5-lane track"

    od_events = [ev for ev in track if isinstance(ev, NoteEvent) and int(ev.n) == 116]
    assert 4 <= len(od_events) <= 8, f"Expected 4..8 Overdrive phrases on 58-measure track, got {len(od_events)}"


def test_enforce_riff_consistency_locks_lanes():
    """Verify repeating 2-bar riffs lock to identical 5-fret lane sequences even with surrounding range shifts."""
    beat_ticks = np.arange(0, 24 * 4 + 1, dtype=np.int64) * 480
    riff_bars = [2, 4, 8, 10]  # four repeats of a 2-bar riff (bars 2-3, 4-5, 8-9, 10-11)
    events = []
    for start_bar in riff_bars:
        b0 = start_bar * 1920
        events.extend([
            {"tick": b0 + 0, "pitches": [60], "raw_dur": 240, "attack_rms": 1.0},
            {"tick": b0 + 480, "pitches": [63], "raw_dur": 240, "attack_rms": 0.95},
            {"tick": b0 + 960, "pitches": [65], "raw_dur": 240, "attack_rms": 0.95},
            {"tick": b0 + 1440, "pitches": [67], "raw_dur": 240, "attack_rms": 1.0},
            {"tick": b0 + 1920, "pitches": [65], "raw_dur": 480, "attack_rms": 0.95},
            {"tick": b0 + 2880, "pitches": [63], "raw_dur": 480, "attack_rms": 0.95},
        ])
    # Add a single low ghost note in bar 8 that shouldn't break the riff cluster
    events.append({"tick": 8 * 1920 + 240, "pitches": [60], "raw_dur": 60, "attack_rms": 0.20})
    # Add high solo notes in bars 6-7 to perturb global context between repeats
    for step in range(8):
        events.append({"tick": 6 * 1920 + step * 480, "pitches": [72 + (step % 4) * 2], "raw_dur": 240, "attack_rms": 1.1})

    events.sort(key=lambda e: e["tick"])
    stabilized = enforce_riff_consistency(events, beat_ticks)
    track, _, _, _ = build_5lane_track(stabilized, beat_ticks, global_bpm=120.0, tk=1, ch=1)

    expert_gems = [ev for ev in track if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100]
    riff_lane_seqs = []
    for start_bar in riff_bars:
        t0 = start_bar * 1920
        t1 = (start_bar + 2) * 1920
        lanes = [(int(ev.t) - t0, int(ev.n) - 96) for ev in expert_gems if t0 <= int(ev.t) < t1]
        riff_lane_seqs.append(lanes)

    for seq in riff_lane_seqs[1:]:
        assert seq == riff_lane_seqs[0], f"Riff lane sequence mismatch: {seq} != {riff_lane_seqs[0]}"


def test_symbolic_route_lead_dominance():
    """Verify symbolic lead dominance routing splices hook note events only during guitar gaps/dropouts."""
    beat_times = np.arange(0.0, 16.5, 0.5, dtype=np.float64)  # 120 BPM

    # Guitar active in bar 1 (ticks 1920..3840), silent in bar 2 (ticks 3840..5760), active again in bar 3 (5760..7680)
    guitar_events = [
        {"tick": 1920, "pitches": [60], "raw_dur": 240, "attack_rms": 0.8},
        {"tick": 2400, "pitches": [62], "raw_dur": 240, "attack_rms": 0.8},
        {"tick": 2880, "pitches": [64], "raw_dur": 240, "attack_rms": 0.8},
        {"tick": 3360, "pitches": [65], "raw_dur": 240, "attack_rms": 0.8},
        {"tick": 5760, "pitches": [60], "raw_dur": 480, "attack_rms": 0.9},
        {"tick": 6720, "pitches": [67], "raw_dur": 480, "attack_rms": 0.9},
    ]

    # Hook events present across bar 1 (competing with active guitar) and bar 2 (guitar dropout)
    hook_events = [
        {"tick": 1920, "pitches": [72], "raw_dur": 240, "attack_rms": 0.6},  # should NOT override active guitar in bar 1
        {"tick": 3840, "pitches": [69], "raw_dur": 240, "attack_rms": 1.2},  # bar 2 hook -> should be spliced
        {"tick": 4320, "pitches": [71], "raw_dur": 240, "attack_rms": 1.2},  # bar 2 hook -> should be spliced
        {"tick": 4800, "pitches": [72], "raw_dur": 240, "attack_rms": 1.2},  # bar 2 hook -> should be spliced
        {"tick": 5280, "pitches": [74], "raw_dur": 240, "attack_rms": 1.2},  # bar 2 hook -> should be spliced
    ]

    merged = route_lead_dominance(
        guitar_events,
        hook_events,
        beat_times=beat_times,
    )
    spliced = [e for e in merged if e.get("is_hook")]
    assert len(spliced) == 4
    assert [e["tick"] for e in spliced] == [3840, 4320, 4800, 5280]
    # Bar 1 at tick 1920 must retain original guitar pitch [60], not hook [72]
    bar1_first = next(e for e in merged if e["tick"] == 1920)
    assert bar1_first["pitches"] == [60]


def test_reduce_5lane_hard_ratio_and_medium_chords():
    """Verify reduce_5lane_difficulties preserves the 8th-note groove on Hard (dropping only the final
    8th pickup in continuous 8th-note bars), keeps quarter notes + up to 3 signature 8th riff hooks + 2-note
    chords on Medium, and keeps half notes + up to 1 prominent quarter note per dense bar on Easy (0 chords)."""
    resolved_events = []
    # 30 measures * 8 eighth-notes = 240 Expert onsets (> 150), with chords on downbeats
    for bar in range(2, 32):
        b_tick = bar * 1920
        for step in range(8):
            t = b_tick + step * 240
            if step in (0, 4):
                lanes = [0, 2]  # legal 1-3 power chord
            else:
                lanes = [(step % 4)]
            resolved_events.append(
                {
                    "tick": t,
                    "lanes": lanes,
                    "L": 60,
                    "raw_dur": 120,
                    "is_hopo": False,
                    "is_banjo": False,
                }
            )

    reduced, counts = reduce_5lane_difficulties(
        resolved_events,
        min_sustain_ticks=360,
        sustain_gap_ticks=120,
        tk=1,
        ch=1,
        medium_mode="quarter",
    )
    expert_onsets = len(resolved_events)
    hard_onsets = counts["Hard"]["onsets"]
    med_onsets = counts["Medium"]["onsets"]
    easy_onsets = counts["Easy"]["onsets"]
    med_chords = counts["Medium"]["chords"]
    easy_chords = counts["Easy"]["chords"]

    assert expert_onsets == 240
    # 30 bars * 6 kept eighth-notes (offsets 720 and 1680 dropped) = 180 Hard onsets (75% of Expert, <= 84% cap)
    assert hard_onsets == 180
    assert expert_onsets > hard_onsets > med_onsets > easy_onsets >= 60
    assert med_chords > 0, "Expected Medium to preserve 2-note chords from Hard"
    assert easy_chords == 0, "Expected Easy to have 0 chords"


def test_auto_detect_genre_from_acoustics():
    """Verify Preliminary Acoustic Song Analyzer classifies 01 - Agape as folk_banjo
    and 06 - Campus as indie_rock purely from stem acoustics (zero folder-name checks)."""
    agape_dir = os.path.join("stems_demucs", "htdemucs_6s", "01 - Agape")
    campus_dir = os.path.join("stems_demucs", "htdemucs_6s", "06 - Campus")
    if os.path.exists(os.path.join(agape_dir, "guitar.wav")):
        agape_info = inspect_stem_activity(agape_dir)
        assert "crest" in agape_info["guitar"]
        assert "sustain_duty" in agape_info["guitar"]
        assert "hi_pluck_ratio" in agape_info["guitar"]
        assert auto_detect_genre("anonymous_song_folder_A", agape_info) == "folk_banjo"

    if os.path.exists(os.path.join(campus_dir, "guitar.wav")):
        campus_info = inspect_stem_activity(campus_dir)
        assert auto_detect_genre("anonymous_song_folder_B", campus_info) == "indie_rock"


def test_ai_music_detection_and_rhythm_pocket():
    """Verify detect_ai_music_profile flags vocal-ducked / high bass-guitar gap tracks as ai_mode=True,
    and synthesize_ai_rhythm_pocket fills >=2-measure guitar dropouts with root-chug patterns."""
    # 1. Synthetic AI-like 2-second window profile (vocals + bass active across 10 windows, guitar ducked in 7 windows)
    ai_stem_info = {
        "vocals": {
            "rms": 0.08,
            "p95": 0.20,
            "crest": 2.4,
            "sustain_duty": 0.65,
            "win_rms": [0.06, 0.08, 0.09, 0.08, 0.07, 0.08, 0.09, 0.08, 0.07, 0.08],
        },
        "bass": {
            "rms": 0.12,
            "p95": 0.25,
            "crest": 2.1,
            "sustain_duty": 0.75,
            "win_rms": [0.10, 0.12, 0.13, 0.12, 0.11, 0.12, 0.13, 0.12, 0.11, 0.12],
        },
        "guitar": {
            "rms": 0.015,
            "p95": 0.08,
            "crest": 2.4,
            "sustain_duty": 0.35,
            "win_rms": [0.05, 0.005, 0.004, 0.005, 0.06, 0.004, 0.005, 0.004, 0.005, 0.06],
        },
        "piano": {
            "rms": 0.001,
            "p95": 0.002,
            "crest": 1.8,
            "sustain_duty": 0.10,
            "win_rms": [0.0] * 10,
        },
        "other": {
            "rms": 0.02,
            "p95": 0.04,
            "crest": 2.05,
            "sustain_duty": 0.50,
            "win_rms": [0.03, 0.005, 0.004, 0.005, 0.04, 0.004, 0.005, 0.004, 0.005, 0.04],
        },
    }
    ai_prof = detect_ai_music_profile("dummy_dir", ai_stem_info, ai_mode_arg="auto")
    assert ai_prof["ai_mode"] is True
    assert ai_prof["vocal_duck_ratio"] >= 0.40
    assert ai_prof["bass_gtr_gap"] >= 0.35

    # Verify explicit override --ai-mode off disables ai_mode
    ai_prof_off = detect_ai_music_profile("dummy_dir", ai_stem_info, ai_mode_arg="off")
    assert ai_prof_off["ai_mode"] is False

    # 2. Test synthesize_ai_rhythm_pocket across a 2-measure guitar dropout (bars 2 and 3: ticks 3840..7680)
    guitar_events = [
        {"tick": 1920, "pitches": [60], "raw_dur": 240, "attack_rms": 0.8},
        {"tick": 2400, "pitches": [62], "raw_dur": 240, "attack_rms": 0.8},
        {"tick": 7680, "pitches": [64], "raw_dur": 240, "attack_rms": 0.8},
    ]
    bass_events = []
    for bar in (2, 3):
        b_start = bar * 1920
        for step in range(4):
            bass_events.append(
                {
                    "tick": b_start + step * 480,
                    "pitches": [40 + step],
                    "raw_dur": 240,
                    "attack_rms": 0.9,
                }
            )
    merged_events, n_pocket, n_bars = synthesize_ai_rhythm_pocket(guitar_events, bass_events)
    pocket_notes = [e for e in merged_events if e.get("is_ai_pocket")]
    assert n_pocket == 6
    assert n_bars == 2
    assert len(pocket_notes) == 6  # up to 3 grid-aligned hits per measure across 2 dropout measures
    # Phrase downbeat at bar 2 (tick 3840) should be a root+fifth power dyad (+12 and +19 semitones above bass 40)
    bar2_downbeat = next(e for e in pocket_notes if e["tick"] == 3840)
    assert bar2_downbeat["pitches"] == [52, 59]

    # Verify a measure with 1 stray hook note (bar 2 has 1 note at tick 3840, leaving 1920 ticks empty)
    # still gets Rhythm Pocket notes on the remaining empty beats (>= 480 ticks away)
    guitar_with_stray = [
        {"tick": 3840, "pitches": [67], "raw_dur": 240, "attack_rms": 0.8, "is_hook": True},
    ]
    merged_stray, n_p_stray, n_b_stray = synthesize_ai_rhythm_pocket(guitar_with_stray, bass_events)
    assert n_p_stray == 5  # up to 2 remaining beats in bar 2 + 3 beats in bar 3
    assert n_b_stray == 2


def test_resolve_isolated_16th_pairs_and_bridge_8ths():
    """Verify isolated 'two quick + space' 16th-note double-taps (0, 120, 480) resolve to clean
    8th/quarter spacing (0, 240, 480), and orphaned 8th double-taps (0, 240 -> 960) are dropped
    on Hard and Medium while bridge 8th pickups (0, 240 -> 480) are preserved."""
    # 1. Isolated 2-note 16th pair at 1920, 2040 followed by 2400 (space >= 360) shifts 2040 -> 2160
    raw_16th_pair = [
        {"tick": 1920, "tick_raw": 1920.0, "pitches": [60], "raw_dur": 60, "attack_rms": 1.0},
        {"tick": 2040, "tick_raw": 2040.0, "pitches": [62], "raw_dur": 60, "attack_rms": 0.8},
        {"tick": 2400, "tick_raw": 2400.0, "pitches": [64], "raw_dur": 240, "attack_rms": 1.0},
    ]
    cleaned = resolve_isolated_16th_pairs(raw_16th_pair)
    assert [e["tick"] for e in cleaned] == [1920, 2160, 2400]

    # 2. Isolated 2-note 16th pair (1800, 1920) where shifting 1800 -> 1680 would crowd 1560 merges into 1920
    crowded_pair = [
        {"tick": 1560, "tick_raw": 1560.0, "pitches": [58], "raw_dur": 60, "attack_rms": 1.0},
        {"tick": 1800, "tick_raw": 1800.0, "pitches": [60], "raw_dur": 60, "attack_rms": 0.7},
        {"tick": 1920, "tick_raw": 1920.0, "pitches": [60], "raw_dur": 120, "attack_rms": 1.0},
        {"tick": 2400, "tick_raw": 2400.0, "pitches": [64], "raw_dur": 240, "attack_rms": 1.0},
    ]
    cleaned_crowded = resolve_isolated_16th_pairs(crowded_pair)
    assert 1800 not in [e["tick"] for e in cleaned_crowded]
    assert [e["tick"] for e in cleaned_crowded] == [1560, 1920, 2400]

    # 3. Orphaned 8th double-tap on Hard/Medium (1920, 2160 followed by 2880, missing 2400)
    resolved_with_orphan = [
        {"tick": 1920, "lanes": [0], "L": 60, "raw_dur": 120, "attack_rms": 1.0, "is_hopo": False},
        {"tick": 2160, "lanes": [1], "L": 60, "raw_dur": 120, "attack_rms": 0.9, "is_hopo": False},  # orphaned 8th
        {"tick": 2880, "lanes": [2], "L": 60, "raw_dur": 240, "attack_rms": 1.0, "is_hopo": False},
        {"tick": 3360, "lanes": [1], "L": 60, "raw_dur": 240, "attack_rms": 1.0, "is_hopo": False},
        {"tick": 3600, "lanes": [2], "L": 60, "raw_dur": 120, "attack_rms": 1.0, "is_hopo": True},   # bridge 8th into 3840
        {"tick": 3840, "lanes": [3], "L": 60, "raw_dur": 480, "attack_rms": 1.0, "is_hopo": False},
    ]
    red_events, _ = reduce_5lane_difficulties(
        resolved_with_orphan, min_sustain_ticks=360, sustain_gap_ticks=120, tk=1, ch=1
    )
    hard_ticks = sorted(set(int(e.t) for e in red_events if 84 <= int(e.n) <= 88))
    med_ticks = sorted(set(int(e.t) for e in red_events if 72 <= int(e.n) <= 76))
    assert 2160 not in hard_ticks, "Expected orphaned 8th double-tap at 2160 to be dropped on Hard"
    assert 2160 not in med_ticks, "Expected orphaned 8th double-tap at 2160 to be dropped on Medium"
    assert 3600 in hard_ticks, "Expected bridge 8th pickup at 3600 into 3840 to be kept on Hard"


def test_bass_secondary_guitar_crossover_and_handoff():
    """Verify route_bass_secondary_guitar routes single-note lower-register Guitar-2 events
    across >= 4-measure empty Bass spans with active Guitar, ignores short 1-2 measure bass rests,
    and enforces a >= 480-tick (1-beat) handoff gap before the first real Bass note."""
    beat_times = np.arange(0.0, 30.0, 0.5, dtype=np.float64)  # 120 BPM
    beat_ticks = np.arange(0, len(beat_times), dtype=np.int64) * 480

    # Bars 2, 3, 4, 5 (ticks 3840..11520): 4 consecutive empty Bass measures with active Guitar
    # Bars 6, 7 (ticks 11520..15360): Real Bass enters at tick 11520
    # Bars 8, 9 (ticks 15360..19200): Short 2-measure Bass rest (must be ignored)
    # Bar 10 (tick 19200..21120): Real Bass resumes
    guitar_events = []
    for bar in (2, 3, 4, 5, 8, 9):
        b0 = bar * 1920
        for step in range(8):
            t = b0 + step * 240
            # Include dyads/chords and high lead notes above G4 (MIDI 67)
            pitches = [50, 62] if (step % 2 == 0) else [74]
            dur = 600 if step == 6 else 240
            guitar_events.append(
                {
                    "tick": t,
                    "tick_raw": float(t),
                    "pitches": pitches,
                    "raw_dur": dur,
                    "strength": 1.0,
                    "attack_rms": 0.9 if (step % 2 == 0) else 0.7,
                }
            )

    bass_events = [
        {"tick": 6 * 1920, "tick_raw": float(6 * 1920), "pitches": [40], "raw_dur": 480, "attack_rms": 1.0},
        {"tick": 6 * 1920 + 960, "tick_raw": float(6 * 1920 + 960), "pitches": [43], "raw_dur": 480, "attack_rms": 0.95},
        {"tick": 7 * 1920, "tick_raw": float(7 * 1920), "pitches": [45], "raw_dur": 480, "attack_rms": 1.0},
        {"tick": 10 * 1920, "tick_raw": float(10 * 1920), "pitches": [38], "raw_dur": 480, "attack_rms": 1.0},
    ]

    merged_bass, n_routed, n_bars = route_bass_secondary_guitar(
        bass_events,
        guitar_events,
        ticks_per_beat=480,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )

    routed_notes = [e for e in merged_bass if e.get("is_guitar_crossover")]
    assert n_bars == 4, f"Expected 4 bass-dropout measures routed (bars 2..5), got {n_bars}"
    assert n_routed == len(routed_notes) > 0

    # 1. Short 2-measure bass rest in bars 8..9 (ticks 15360..19200) must be ignored
    assert all(not (8 * 1920 <= int(e["tick"]) < 10 * 1920) for e in routed_notes)

    # 2. All routed notes must be single-note events (0 chords) in MIDI 38..67 on the 8th/quarter grid, <= 6 per bar
    bars_count = {}
    for ev in routed_notes:
        assert len(ev["pitches"]) == 1, f"Expected single-note bass crossover event, got {ev['pitches']}"
        assert 38 <= ev["pitches"][0] <= 67, f"Expected lower-register pitch in [38, 67], got {ev['pitches'][0]}"
        assert int(ev["tick"]) % 240 == 0, f"Expected 8th-note grid quantization, got tick {ev['tick']}"
        b_idx = int(ev["tick"]) // 1920
        bars_count[b_idx] = bars_count.get(b_idx, 0) + 1
    assert all(cnt <= 6 for cnt in bars_count.values()), f"Expected <= 6 notes/measure cap, got {bars_count}"

    # 3. Clean >= 480-tick (1-beat) handoff gap before first real Bass note at tick 11520 (6 * 1920)
    first_real_bass_tick = 6 * 1920
    last_routed = max(routed_notes, key=lambda e: int(e["tick"]))
    assert first_real_bass_tick - int(last_routed["tick"]) >= 480
    assert int(last_routed["tick"]) + int(last_routed["raw_dur"]) <= first_real_bass_tick - 480


def test_ghost_piano_reclamation():
    """Verify detect_ghost_piano_bleed identifies:
    1. Low relative energy bleed (piano.rms < 0.22 * guitar.rms and piano_active_bars <= 0.50).
    2. Correlated acoustic/electric guitar bleed (piano.rms < 0.45 * guitar.rms with env_corr or
       +/- 45ms onset coincidence >= 0.55).
    3. Preserves independent keyboard parts, strong other.wav synth leads, and multistem folders."""
    # Case 1: Post-rock ghost piano (e.g., piano_rms=0.0075 = 6.4% of guitar_rms=0.1177, 25% active bars, 6s mode)
    ghost_stem_info = {
        "stem_mode": "6s",
        "guitar": {"rms": 0.1177, "active": True, "active_bar_ratio": 0.93},
        "piano": {"rms": 0.0075, "active": True, "active_bar_ratio": 0.25},
    }
    res_ghost = detect_ghost_piano_bleed("", ghost_stem_info)
    assert res_ghost["is_ghost_piano"] is True

    # Case 2: Correlated acoustic-guitar bleed in piano.wav (piano_rms = 0.25 * guitar_rms, high envelope correlation)
    sr = 11025
    t = np.arange(sr * 8, dtype=np.float32) / float(sr)
    strum_env = (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.0 * t)) ** 4
    y_gtr = (0.20 * strum_env * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    y_pno_bleed = (0.05 * strum_env * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    corr_bleed_info = {
        "stem_mode": "6s",
        "guitar": {"rms": 0.1000, "active": True, "active_bar_ratio": 0.85, "hi_pluck_ratio": 0.50},
        "piano": {"rms": 0.0250, "active": True, "active_bar_ratio": 0.65},
    }
    res_corr = detect_ghost_piano_bleed("", corr_bleed_info, y_guitar=y_gtr, y_piano=y_pno_bleed, sr=sr)
    assert res_corr["is_ghost_piano"] is True
    assert max(res_corr["env_corr"], res_corr["onset_coincidence"]) >= 0.55

    # Case 3: Genuine independent piano track (piano_rms=0.052 = 44% of guitar_rms=0.1177, 68% active bars, uncorrelated)
    real_piano_info = {
        "stem_mode": "6s",
        "guitar": {"rms": 0.1177, "active": True, "active_bar_ratio": 0.90},
        "piano": {"rms": 0.0520, "active": True, "active_bar_ratio": 0.68, "env_corr": 0.05, "onset_coincidence": 0.15},
    }
    res_real = detect_ghost_piano_bleed("", real_piano_info)
    assert res_real["is_ghost_piano"] is False

    # Case 4: Synth/orchestral Keys part carried by other.wav (e.g., 01 - I See A Dreamer: other.rms >= 0.65 * guitar.rms)
    synth_other_info = {
        "stem_mode": "6s",
        "guitar": {"rms": 0.0568, "active": True, "active_bar_ratio": 0.81},
        "piano": {"rms": 0.0031, "active": True, "active_bar_ratio": 0.04},
        "other": {"rms": 0.0496, "active": True, "active_bar_ratio": 0.85},
    }
    res_synth = detect_ghost_piano_bleed("", synth_other_info)
    assert res_synth["is_ghost_piano"] is False

    # Case 5: Multistem folder mode must never treat a dedicated keyboard stem as Demucs ghost-piano bleed
    multistem_info = {
        "stem_mode": "multistem",
        "guitar": {"rms": 0.1177, "active": True, "active_bar_ratio": 0.93},
        "piano": {"rms": 0.0075, "active": True, "active_bar_ratio": 0.25},
    }
    res_multi = detect_ghost_piano_bleed("", multistem_info)
    assert res_multi["is_ghost_piano"] is False


def test_macro_crescendo_climax_subdivision_and_power_chords():
    """Verify detect_macro_crescendo_arc and apply_macro_crescendo_subdivision classify
    Stage A (Low-Valley Build), Stage B (First Plateau), and Stage C (Final Climax),
    break zombie sustains >= 480 ticks, and promote Plateau/Climax Power Chords."""
    # Construct a 16-bar macro-dynamic crescendo arc:
    # Bars 0..3: normal intro (0.50)
    # Bars 4..8: Stage A low valley & rising build (0.18 -> 0.52)
    # Bars 9..11: Stage B first plateau (0.72..0.76)
    # Bars 12..15: Stage C final climax / apex (0.95..1.00)
    bar_rms = np.array(
        [0.50, 0.48, 0.45, 0.42, 0.18, 0.24, 0.33, 0.44, 0.54, 0.72, 0.75, 0.76, 0.95, 0.98, 1.00, 0.96],
        dtype=np.float64,
    )
    arc = detect_macro_crescendo_arc(bar_rms)
    assert arc["has_macro_arc"] is True
    assert len(arc["build_bars"]) >= 3
    assert set(arc["plateau_bars"]) == {9, 10, 11}
    assert set(arc["climax_bars"]) == {12, 13, 14, 15}

    # Place a single 15,000-tick "zombie sustain" starting at Bar 9 (tick 9 * 1920 = 17280)
    zombie_events = [
        {"tick": 9 * 1920, "tick_raw": float(9 * 1920), "pitches": [57], "raw_dur": 15000, "attack_rms": 0.9}
    ]
    sub_events, sub_stats = apply_macro_crescendo_subdivision(
        zombie_events, arc_info=arc, ticks_per_beat=480
    )
    assert sub_stats["added_strums"] > 10
    assert sub_stats["power_chords"] >= 10

    # Verify zombie sustain was broken (no note >= 480 ticks in plateau/climax)
    plateau_notes = [e for e in sub_events if 9 * 1920 <= int(e["tick"]) < 12 * 1920]
    climax_notes = [e for e in sub_events if 12 * 1920 <= int(e["tick"]) < 16 * 1920]
    assert all(int(e["raw_dur"]) < 480 for e in plateau_notes + climax_notes)

    # Verify Stage B Plateau has 2-note Power Chords on Beats 1 & 3 (tick % 960 == 0)
    plateau_chords = [e for e in plateau_notes if len(e["pitches"]) == 2]
    assert len(plateau_chords) == 6  # 2 per bar across 3 plateau bars
    assert all((int(e["tick"]) % 960) == 0 for e in plateau_chords)
    assert all(e["pitches"][1] - e["pitches"][0] == 7 for e in plateau_chords)

    # Verify Stage C Climax has driving 8th-note strums (8 per bar) and Power Chords on strong beats (tick % 480 == 0)
    assert len(climax_notes) == 4 * 8  # 8 8th-note strums per bar across 4 climax bars
    climax_chords = [e for e in climax_notes if len(e["pitches"]) == 2]
    assert len(climax_chords) == 4 * 4  # 4 strong-beat power chords per bar


def test_trill_detection_and_adjacent_lane_hopo_mapping():
    """Verify detect_and_tag_trill_sequences and build_5lane_track preserve rapid alternating
    pitch trills (1..4 semitones, >= 3 notes, dt <= 240), map them to alternating adjacent fret lanes,
    and emit HOPO flags (101) resetting every 4th note."""
    beat_ticks = np.arange(0, 40, dtype=np.int64) * 480
    # 6-note rapid 16th-note trill alternating 60 <-> 62 at tick 3840..4440
    trill_events = [
        {"tick": 2880, "tick_raw": 2880.0, "pitches": [52], "raw_dur": 240, "attack_rms": 1.0},
        {"tick": 3840, "tick_raw": 3840.0, "pitches": [60], "raw_dur": 120, "attack_rms": 0.95},
        {"tick": 3960, "tick_raw": 3960.0, "pitches": [62], "raw_dur": 120, "attack_rms": 0.92},
        {"tick": 4080, "tick_raw": 4080.0, "pitches": [60], "raw_dur": 120, "attack_rms": 0.90},
        {"tick": 4200, "tick_raw": 4200.0, "pitches": [62], "raw_dur": 120, "attack_rms": 0.91},
        {"tick": 4320, "tick_raw": 4320.0, "pitches": [60], "raw_dur": 120, "attack_rms": 0.89},
        {"tick": 4440, "tick_raw": 4440.0, "pitches": [62], "raw_dur": 120, "attack_rms": 0.90},
        {"tick": 5280, "tick_raw": 5280.0, "pitches": [67], "raw_dur": 480, "attack_rms": 1.0},
    ]
    tagged = detect_and_tag_trill_sequences(trill_events)
    trill_sub = [e for e in tagged if 3840 <= int(e["tick"]) <= 4440]
    assert len(trill_sub) == 6
    assert all(e.get("is_trill") is True for e in trill_sub)

    # Ensure resolve_isolated_16th_pairs does not drop or shift tagged trill notes
    after_16th = resolve_isolated_16th_pairs(tagged)
    assert [int(e["tick"]) for e in after_16th if 3840 <= int(e["tick"]) <= 4440] == [
        3840, 3960, 4080, 4200, 4320, 4440
    ]

    track_score, hopo_count, _, _ = build_5lane_track(
        after_16th, beat_ticks=beat_ticks, global_bpm=120.0, tk=1, ch=1
    )
    exp_notes = [
        e for e in track_score
        if isinstance(e, NoteEvent) and 96 <= int(e.n) <= 100 and 3840 <= int(e.t) <= 4440
    ]
    exp_lanes = [int(e.n) - 96 for e in sorted(exp_notes, key=lambda x: int(x.t))]
    assert len(exp_lanes) == 6
    # Consecutive trill notes must alternate between two adjacent lanes (abs(lane_b - lane_a) == 1)
    assert len(set(exp_lanes)) == 2
    assert abs(exp_lanes[1] - exp_lanes[0]) == 1
    assert exp_lanes == [exp_lanes[0], exp_lanes[1]] * 3

    # Verify HOPO (101) flags are emitted on trill notes and reset on the 4th consecutive HOPO
    hopo_ticks = sorted(
        int(e.t) for e in track_score if isinstance(e, NoteEvent) and int(e.n) == 101 and 3840 <= int(e.t) <= 4440
    )
    assert 3960 in hopo_ticks and 4080 in hopo_ticks and 4200 in hopo_ticks
    assert 4320 not in hopo_ticks, "Expected natural strum reset after 3 consecutive HOPOs at tick 4320"
    assert 4440 in hopo_ticks


def test_dual_band_bass_pluck_and_crescendo_subdivision():
    """Verify v4.8 Dual-Band Bass Pluck Detection, Pocket Sustain Re-Plucking,
    Macro-Crescendo Plateau/Climax Bass Subdivision, and Harmonic Overtone (+7/+12) Lane Variation."""
    sr = 22050
    hop_length = 256
    dur_s = 32.0
    t_samples = np.arange(int(dur_s * sr), dtype=np.float32) / float(sr)

    # Synthesize a bass signal with fundamental E1 (41.2 Hz, MIDI 28) + pick transients at 600 Hz every 0.5s
    y_sub_sig = 0.45 * np.sin(2.0 * np.pi * 41.2034 * t_samples)
    pluck_env = np.zeros_like(t_samples)
    for beat_idx in range(1, 60):
        t0 = beat_idx * 0.5
        mask = (t_samples >= t0) & (t_samples < t0 + 0.045)
        pluck_env[mask] = np.exp(-(t_samples[mask] - t0) / 0.012)
    y_pluck_sig = 0.35 * pluck_env * np.sin(2.0 * np.pi * 620.0 * t_samples)
    y_bass = (y_sub_sig + y_pluck_sig).astype(np.float32)

    dual_info = compute_dual_band_bass_envelopes(y_bass, sr=sr)
    assert len(dual_info["onset_blended"]) == len(dual_info["rms_sub"])
    assert float(np.max(dual_info["pluck_valley_ratio"])) >= 1.18

    # 1. Verify should_merge_bass_same_pitch_sustain:
    #    - Never merges dt >= 480 (quarter-note or wider re-plucks remain distinct notes)
    #    - Never merges dt == 240 when a distinct 250-1200 Hz pluck transient (>= 1.18x valley) is present
    prev_note = {"tick": 1920, "pitches": [33], "attack_rms": 1.0, "strength": 1.0, "pluck_ratio": 1.0}
    cur_quarter = {"tick": 2400, "pitches": [33], "attack_rms": 1.0, "strength": 1.0, "pluck_ratio": 1.0}
    cur_8th_plucked = {"tick": 2160, "pitches": [33], "attack_rms": 1.0, "strength": 1.0, "pluck_ratio": 1.28}
    cur_8th_passive = {"tick": 2160, "pitches": [33], "attack_rms": 0.95, "strength": 0.95, "pluck_ratio": 1.02}

    assert should_merge_bass_same_pitch_sustain(prev_note, cur_quarter) is False
    assert should_merge_bass_same_pitch_sustain(prev_note, cur_8th_plucked) is False
    assert should_merge_bass_same_pitch_sustain(prev_note, cur_8th_passive) is True

    # 2. Verify Pocket Sustain Re-Plucking, Plateau/Climax Bass Subdivision, and Harmonic Overtone Step
    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5  # 120 BPM (480 ticks = 0.5s, 16 bars)
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480
    n_frames = len(dual_info["rms_sub"])
    rms_sub_high = np.full(n_frames, 0.35, dtype=np.float64)
    pluck_valley_arr = np.full(n_frames, 1.05, dtype=np.float64)
    # Inject pluck spikes (>= 1.18x valley) on quarter-note beats inside Bar 2 (tick 3840..5760)
    for b_tick in (4320, 4800, 5280):
        b_sec = (b_tick / 480.0) * 0.5
        f_idx = int(round(b_sec * sr / hop_length))
        pluck_valley_arr[max(0, f_idx - 1):min(n_frames, f_idx + 2)] = 1.45

    # Construct CQT magnitude matrix (midi_min=28..62, 35 bins) with strong fundamental (MIDI 33 = bin 5)
    # and strong Fifth (+7 semitones = bin 12) + Octave (+12 semitones = bin 17) overtones
    cqt_mag = np.full((35, n_frames), 0.05, dtype=np.float64)
    cqt_mag[5, :] = 1.00   # Fundamental A1 (MIDI 33)
    cqt_mag[12, :] = 0.55  # Fifth E2 (MIDI 40, >= 0.40 * fundamental)
    cqt_mag[17, :] = 0.65  # Octave A2 (MIDI 45, >= 0.40 * fundamental)

    arc_info = {
        "has_macro_arc": True,
        "build_bars": [4, 5],
        "plateau_bars": [6, 7],
        "climax_bars": [8, 9],
        "p90_rms": 0.40,
        "bar_rms": np.full(16, 0.35, dtype=np.float64),
    }

    # Input bass events:
    # - Bar 2 (tick 3840): 1920-tick sustain across pluck spikes + kick_ticks -> should pocket re-pluck
    # - Bar 6 (tick 11520, plateau): 3840-tick zombie sustain across Bars 6-7 -> should subdivide into quarter pulses
    # - Bar 8 (tick 15360, climax): 3840-tick zombie sustain across Bars 8-9 -> should subdivide into crisp quarter/8th chugs
    raw_bass_events = [
        {"tick": 3840, "tick_raw": 3840.0, "pitches": [33], "raw_dur": 1920, "attack_rms": 0.85, "sub_rms": 0.35},
        {"tick": 11520, "tick_raw": 11520.0, "pitches": [33], "raw_dur": 3840, "attack_rms": 0.90, "sub_rms": 0.35},
        {"tick": 15360, "tick_raw": 15360.0, "pitches": [33], "raw_dur": 3840, "attack_rms": 0.95, "sub_rms": 0.35},
    ]
    sub_bass, b_stats = apply_bass_pocket_and_crescendo_subdivision(
        raw_bass_events,
        arc_info=arc_info,
        kick_ticks=[4320, 4800, 5280],
        rms_sub=rms_sub_high,
        pluck_valley_ratio=pluck_valley_arr,
        cqt_mag=cqt_mag,
        midi_min=28,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        ticks_per_beat=480,
    )
    assert b_stats["pocket_replucks"] >= 2
    assert b_stats["crescendo_pulses"] >= 14
    assert b_stats["overtone_steps"] >= 2

    # Plateau bars 6-7 (tick 11520..15360) must have quarter-note pulses (8 pulses across 2 bars)
    plateau_bass = [e for e in sub_bass if 11520 <= int(e["tick"]) < 15360]
    assert len(plateau_bass) == 8

    # Climax chugs in Bars 8-9 (tick 15360..19200) must have crisp release durations (<= 120 ticks)
    climax_bass = [e for e in sub_bass if 15360 <= int(e["tick"]) < 19200]
    assert len(climax_bass) >= 8
    assert all(int(e["raw_dur"]) <= 120 for e in climax_bass)

    # Overtone-stepped notes on accented beats (tick % 960 == 0) must step up by +7 or +12 semitones
    overtone_evs = [e for e in sub_bass if e.get("is_overtone_step", False)]
    assert len(overtone_evs) >= 2
    assert all(int(e["pitches"][0]) in (33 + 7, 33 + 12) for e in overtone_evs)

    # Verify build_5lane_track maps the held pedal + overtone step onto alternating fret lanes
    bass_track, _, _, _ = build_5lane_track(
        sub_bass, beat_ticks=beat_ticks, global_bpm=120.0, tk=2, ch=2, medium_mode="quarter"
    )
    climax_gems = [
        e for e in bass_track
        if isinstance(e, NoteEvent) and 96 <= int(e.n) <= 100 and 15360 <= int(e.t) < 19200
    ]
    assert len({int(e.n) for e in climax_gems}) >= 2, "Expected overtone step to alternate fret lanes on climax pedal"


def test_album_subfolder_vs_multistem_discovery_and_metadata(tmp_path):
    """Verify v4.9 Album Subfolder vs Multi-Stem folder discovery, track-number ordering,
    ID3/fallback metadata extraction, and song.ini album_track field."""
    from autocharter import is_multistem_folder, discover_songs, match_songs_query
    from package_song import extract_audio_metadata, write_song_ini

    test_songs_root = tmp_path / "Test Songs"
    demucs_root = tmp_path / "stems_demucs" / "htdemucs_6s"
    test_songs_root.mkdir(parents=True)
    demucs_root.mkdir(parents=True)

    # 1. Multi-Stem folder
    ms_dir = test_songs_root / "CustomTrack Stems"
    ms_dir.mkdir()
    for stem_file in ("0 Lead Vocals.mp3", "2 Drums.mp3", "3 Bass.mp3", "4 Guitar.mp3"):
        (ms_dir / stem_file).write_bytes(b"dummy")
    assert is_multistem_folder(str(ms_dir)) is True

    # 2. Nested Artist / Album subfolder with out-of-order file creation
    album_dir = test_songs_root / "Dashboard Confessional" / "A Mark, A Mission, A Brand, A Scar"
    album_dir.mkdir(parents=True)
    for track_file in ("03 - As Lovers Go.mp3", "01 - Hands Down.mp3", "02 - Rapid Hope Loss.mp3"):
        (album_dir / track_file).write_bytes(b"dummy")
    assert is_multistem_folder(str(album_dir)) is False
    assert is_multistem_folder(str(test_songs_root / "Dashboard Confessional")) is False

    songs = discover_songs(test_songs_dir=str(test_songs_root), demucs_6s_dir=str(demucs_root))
    song_ids = {s["id"] for s in songs}
    assert "CustomTrack" in song_ids
    assert {"01 - Hands Down", "02 - Rapid Hope Loss", "03 - As Lovers Go"}.issubset(song_ids)

    # Verify querying by Artist or Album folder queues all 3 tracks in track-number order (1 -> 2 -> 3)
    queued = match_songs_query(songs, "Dashboard Confessional", album_mode=True)
    assert [s["id"] for s in queued] == [
        "01 - Hands Down",
        "02 - Rapid Hope Loss",
        "03 - As Lovers Go",
    ]
    assert queued[0]["artist_hint"] == "Dashboard Confessional"
    assert queued[0]["album_hint"] == "A Mark, A Mission, A Brand, A Scar"

    # Verify fallback metadata and song.ini album_track
    meta = extract_audio_metadata(
        audio_path=queued[0]["audio_path"],
        fallback_id=queued[0]["id"],
        artist_hint=queued[0]["artist_hint"],
        album_hint=queued[0]["album_hint"],
    )
    assert meta["name"] == "Hands Down"
    assert meta["artist"] == "Dashboard Confessional"
    assert meta["album"] == "A Mark, A Mission, A Brand, A Scar"
    assert meta["album_track"] == 1

    out_pkg = tmp_path / "OutputPkg"
    out_pkg.mkdir()
    ini_path, _ = write_song_ini(
        out_dir=str(out_pkg),
        song_length_ms=186900,
        name=meta["name"],
        artist=meta["artist"],
        album=meta["album"],
        genre="Alternative Rock",
        year="2003",
        active_tracks={"PART GUITAR", "PART BASS"},
        album_track=meta["album_track"],
    )
    ini_text = open(ini_path, "r", encoding="utf-8").read()
    assert "album_track = 1" in ini_text
    assert "diff_drums = -1" in ini_text


def test_drumless_acoustic_safeguards_and_audit(tmp_path):
    """Verify v4.9 Drumless / Unplugged Acoustic Track Safeguards:
    1. select_beat_tracking_audio falls back to guitar/mix audio when drums.wav is silent or sparse (< 30% active windows).
    2. detect_multiband_drums returns 0 onsets when drums.wav is silent (< 0.0035 RMS).
    3. detect_ghost_piano_bleed reclaims acoustic string chime (< 0.22 * guitar.rms) when hi_pluck_ratio >= 1.25.
    4. audit_chart passes a drumless chart (PART GUITAR + PART BASS + EVENTS + BEAT) with 100% PASS."""
    from tempo_and_drums import select_beat_tracking_audio, detect_multiband_drums, build_dynamic_conductor
    from package_song import build_drum_fills_events_and_beat
    from auditor import audit_chart

    sr = 22050
    dur_s = 16.0
    n_samples = int(sr * dur_s)
    y_silent_drums = np.zeros(n_samples, dtype=np.float32) + 1e-4 * np.sin(np.linspace(0, 100, n_samples, dtype=np.float32))
    t_arr = np.arange(n_samples, dtype=np.float32) / float(sr)
    y_gtr_pulse = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_arr) * (0.5 + 0.5 * np.cos(2.0 * np.pi * 2.0 * t_arr))).astype(np.float32)

    # 1. Beat tracking audio fallback on drumless stem
    y_track, track_meta = select_beat_tracking_audio(y_silent_drums, sr, y_fallback=y_gtr_pulse)
    assert track_meta["used_fallback"] is True
    assert float(np.sqrt(np.mean(y_track ** 2))) > 0.05

    # 2. detect_multiband_drums returns 0 onsets on silent drums (< 0.0035 RMS)
    beat_times = np.arange(0, 33, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 33, dtype=np.int64) * 480
    drum_score, gem_counts = detect_multiband_drums(
        y_silent_drums, sr, beat_times, beat_ticks, mix_wav=None
    )
    assert gem_counts["Onsets"] == 0
    assert gem_counts["Playable_Gems"] == 0

    # 3. Acoustic string-chime reclamation in detect_ghost_piano_bleed
    acoustic_stem_info = {
        "stem_mode": "6s",
        "guitar": {"rms": 0.100, "active": True, "active_bar_ratio": 0.85, "hi_pluck_ratio": 1.45},
        "piano": {"rms": 0.018, "active": True, "active_bar_ratio": 0.50},
    }
    ghost_res = detect_ghost_piano_bleed("", acoustic_stem_info)
    assert ghost_res["is_ghost_piano"] is True

    # 4. Drumless chart (PART GUITAR + PART BASS only) passes audit_chart with 100% PASS
    t0 = build_dynamic_conductor(
        beat_times,
        120.0,
        song_title="Drumless Acoustic Test",
        track_headers=[
            ("PART GUITAR", 1, 1),
            ("PART BASS", 2, 2),
        ],
    )
    gtr_events = [
        {"tick": b * 480, "tick_raw": float(b * 480), "pitches": [52 + (b % 4) * 2], "raw_dur": 60, "attack_rms": 0.8}
        for b in range(6, 28)
    ]
    bass_events = [
        {"tick": b * 960, "tick_raw": float(b * 960), "pitches": [40 + (b % 3) * 2], "raw_dur": 60, "attack_rms": 0.8}
        for b in range(3, 14)
    ]
    gtr_tk, _, _, _ = build_5lane_track(gtr_events, beat_ticks=beat_ticks, global_bpm=120.0, tk=1, ch=1)
    bass_tk, _, _, _ = build_5lane_track(
        bass_events, beat_ticks=beat_ticks, global_bpm=120.0, tk=2, ch=2, medium_mode="quarter"
    )
    base_evs = list(t0) + list(gtr_tk) + list(bass_tk)
    base_evs.sort(key=lambda e: (int(e.t), getattr(e, "tk", 0)))
    base_score = pt.EventList(base_evs, duration=int(beat_ticks[-1]))
    final_score, summary = build_drum_fills_events_and_beat(base_score, beat_times, beat_ticks)
    assert "PART DRUMS" not in summary["active_tracks"]
    assert summary["drum_fills"] == 0

    midi_path = str(tmp_path / "drumless_notes.mid")
    final_score.writesmf(midi_path)
    ok = audit_chart(midi_path)
    assert ok is True


def test_cli_part_toggles_and_instrumental_flag():
    """Verify v4.9 CLI part toggles (--parts, --no-keys, --force-keys, --instrumental / --no-vocals)."""
    from autocharter import resolve_requested_instruments

    r1 = resolve_requested_instruments(parts_arg="guitar,bass,drums")
    assert r1["instruments"] == ["guitar", "bass", "drums"]
    assert r1["force_keys"] is False
    assert r1["no_vocals"] is False

    r2 = resolve_requested_instruments(instruments_arg="guitar,bass,drums,keys", no_keys=True)
    assert "keys" not in r2["instruments"]
    assert r2["force_keys"] is False

    r3 = resolve_requested_instruments(parts_arg="guitar,bass", force_keys=True, instrumental=True)
    assert r3["instruments"] == ["guitar", "bass", "keys"]
    assert r3["force_keys"] is True
    assert r3["no_vocals"] is True


def test_v50_3way_cymbal_routing_and_measure_cohesion(tmp_path):
    """Verify v5.0 3-Way Pro Cymbal Classifier (Yellow Hi-Hat 98 vs Blue Ride 99 vs Green Crash 100),
    Measure-Level Right-Hand Cohesion (Anti-Ping-Pong rule), Snare-Wire Rattle De-Bleed, and v5.0 .npz cache check."""
    from tempo_and_drums import (
        classify_3way_cymbals,
        save_drums_to_grid_npz,
        load_cached_drums_from_npz,
        DRUM_ENGINE_VERSION,
    )

    assert DRUM_ENGINE_VERSION == "v5.0"

    cym_candidates = {}
    snare_by_tick = {
        3840 + 480: 0.30,   # Bar 2 Beat 2 Snare (genuine 2-hand Snare + Hi-Hat)
        3840 + 1440: 0.32,  # Bar 2 Beat 4 Snare (bottom-snare wire rattle only -> should de-bleed)
        5760 + 480: 0.30,   # Bar 3 Beat 2 Snare (genuine 2-hand Snare + Ride)
        5760 + 1440: 0.30,  # Bar 3 Beat 4 Snare (genuine 2-hand Snare + Ride)
    }
    kick_tick_set = {3840, 3840 + 960, 5760, 5760 + 960}
    tom_tick_set = set()

    # Bar 2 (ticks 3840..5520): 8 eighth-note pulses, Hi-Hat dominant (< 25% Ride)
    # Give 1 outlier pulse Ride-like stats (1/7 = 14.3% < 25%) -> Measure cohesion must lock all kept non-crash to 98
    for i in range(8):
        t = 3840 + i * 240
        if t == 3840 + 1440:
            # Snare-wire rattle candidate (< 0.85 * median_measure_cymbal_peak and low cym/snare ratio)
            cym_candidates[t] = {
                "rms_ride": 0.015,
                "rms_hat": 0.025,
                "peak_rms": 0.040,
                "post_80ms_rms": 0.008,
                "tail_ratio": 0.18,
            }
        elif i == 3:
            # Single outlier Ride-like pulse inside a Hi-Hat bar -> should NOT ping-pong to 99
            cym_candidates[t] = {
                "rms_ride": 0.065,
                "rms_hat": 0.055,
                "peak_rms": 0.120,
                "post_80ms_rms": 0.045,
                "tail_ratio": 0.42,
            }
        else:
            # Crisp closed Hi-Hat (5.5-12 kHz dominant, fast decay)
            cym_candidates[t] = {
                "rms_ride": 0.025,
                "rms_hat": 0.095,
                "peak_rms": 0.120,
                "post_80ms_rms": 0.020,
                "tail_ratio": 0.18,
            }

    # Bar 3 (ticks 5760..7440):
    # - Beat 1 downbeat (5760, synced with Kick): Broadband Crash spike (>= 1.55x local median, post_80ms >= 0.45 * peak) -> Crash (100)
    # - Remaining 7 eighth-note pulses: 6 Ride Bell/Bow hits (>= 45% Ride) + 1 Hi-Hat-like pulse -> Measure cohesion locks all 7 to Blue Ride (99)
    for i in range(8):
        t = 5760 + i * 240
        if i == 0:
            cym_candidates[t] = {
                "rms_ride": 0.130,
                "rms_hat": 0.140,
                "peak_rms": 0.270,
                "post_80ms_rms": 0.150,
                "tail_ratio": 0.58,
            }
        elif i == 5:
            # Single non-ride-like pulse inside a Ride bar -> Measure cohesion locks to 99
            cym_candidates[t] = {
                "rms_ride": 0.040,
                "rms_hat": 0.080,
                "peak_rms": 0.120,
                "post_80ms_rms": 0.030,
                "tail_ratio": 0.25,
            }
        else:
            # Metallic Ride ping (rms_ride / rms_hat >= 0.78 and tail_ratio >= 0.35)
            cym_candidates[t] = {
                "rms_ride": 0.072,
                "rms_hat": 0.052,
                "peak_rms": 0.124,
                "post_80ms_rms": 0.052,
                "tail_ratio": 0.44,
            }

    res = classify_3way_cymbals(
        cym_candidates,
        tom_tick_set=tom_tick_set,
        kick_tick_set=kick_tick_set,
        snare_by_tick=snare_by_tick,
    )
    assert res["wire_debleed_dropped"] == 1
    assert (3840 + 1440) not in res["hihat_ticks"] and (3840 + 1440) not in res["ride_ticks"]
    assert (3840 + 480) in res["hihat_ticks"]  # Genuine 2-hand Snare + Hi-Hat preserved
    assert res["crash_ticks"] == [5760]

    # All 7 kept non-crash hits in Bar 2 must be locked to Yellow Hi-Hat (98)
    bar2_hihats = [t for t in res["hihat_ticks"] if 3840 <= t < 5760]
    bar2_rides = [t for t in res["ride_ticks"] if 3840 <= t < 5760]
    assert len(bar2_hihats) == 7
    assert len(bar2_rides) == 0

    # All 7 non-crash hits in Bar 3 must be locked to Blue Ride (99)
    bar3_hihats = [t for t in res["hihat_ticks"] if 5760 <= t < 7680]
    bar3_rides = [t for t in res["ride_ticks"] if 5760 <= t < 7680]
    assert len(bar3_hihats) == 0
    assert len(bar3_rides) == 7

    # Verify v5.0 .npz cache version check
    npz_path = str(tmp_path / "test_v50_grid.npz")
    beat_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    beat_ticks = np.array([0, 480, 960, 1440, 1920], dtype=np.int64)
    dummy_track = pt.EventList([pt.NoteEvent(t=1920, n=pt.Pitch(99), L=60, v=100, tk=3, ch=10)], duration=1920)
    save_drums_to_grid_npz(npz_path, beat_times, beat_ticks, 120.0, dummy_track, {"Ride": 1, "Kick_Ticks": []})

    loaded_trk, loaded_cnts = load_cached_drums_from_npz(npz_path)
    assert loaded_trk is not None and loaded_cnts is not None
    assert loaded_cnts["Drum_Engine_Version"] == "v5.0"

    # Simulate an older cache version -> load_cached_drums_from_npz must return (None, None)
    stale_trk, stale_cnts = load_cached_drums_from_npz(npz_path, required_version="v99.9")
    assert stale_trk is None and stale_cnts is None


def test_v50_snare_ghost_note_filter_groove_vs_fill():
    """Verify v5.0 Context-Aware Snare Ghost-Note Filter suppresses faint off-beat 16th groove taps
    (< 0.48 * backbeat_snare_rms) while preserving 16th-note snare fills (>= 0.28 * backbeat_snare_rms)."""
    from tempo_and_drums import filter_snare_ghost_notes

    # Bar 1 (ticks 1920..3840, standard groove measure, 0 toms):
    # - Beats 2 & 4 backbeats (2400, 3360) at RMS = 0.25
    # - Faint off-beat 16th ghost taps (2280, 3240) at RMS = 0.09 (0.36x backbeat < 0.48x) -> should be dropped
    # Bar 3 (ticks 5760..7680, phrase-ending fill measure (3+1)%4 == 0 with 2 tom hits):
    # - Fast 16th-note snare fill (6720, 6840, 6960, 7080, 7200, 7320) where off-beat 16th snares have RMS = 0.09 (0.36x >= 0.28x) -> should be kept
    snare_by_tick = {
        1920 + 360: 0.09,   # Ghost tap in groove bar -> DROP
        1920 + 480: 0.25,   # Beat 2 backbeat -> KEEP
        1920 + 1320: 0.09,  # Ghost tap in groove bar -> DROP
        1920 + 1440: 0.25,  # Beat 4 backbeat -> KEEP
        5760 + 480: 0.25,   # Fill bar Beat 2 -> KEEP
        5760 + 960: 0.22,   # Fill 16th run -> KEEP
        5760 + 1080: 0.09,  # Fill off-beat 16th (0.36x >= 0.28x) -> KEEP
        5760 + 1200: 0.20,  # Fill 8th -> KEEP
        5760 + 1320: 0.09,  # Fill off-beat 16th (0.36x >= 0.28x) -> KEEP
    }
    tom_tick_set = {5760 + 1440, 5760 + 1680}

    kept, dropped = filter_snare_ghost_notes(snare_by_tick, tom_tick_set)
    assert dropped == 2
    assert (1920 + 360) not in kept
    assert (1920 + 1320) not in kept
    assert (1920 + 480) in kept and (1920 + 1440) in kept
    assert (5760 + 1080) in kept and (5760 + 1320) in kept



