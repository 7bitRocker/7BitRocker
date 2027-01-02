import os
import numpy as np
try:
    import torch  # noqa: F401
    import torchaudio  # noqa: F401
except Exception:
    pass
import pytest
import pytakt as pt
from pytakt import Pitch, NoteEvent, MetaEvent, EventList, M_TEXT

from auditor import (
    audit_chart,
    compute_carv_scorecard,
    get_chart_gen_eval_metrics,
)
from tempo_and_drums import extract_beat_grid, build_dynamic_conductor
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
from difficulty_reducer import reduce_drum_difficulties, reduce_5lane_difficulties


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
        if isinstance(ev, MetaEvent) and getattr(ev, "mtype", None) == M_TEXT:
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
        min_empty_measures=4,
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
    """Verify v5.4.2 Sub-180 Hz Dual-Band Bass Pluck Detection, Authentic >= 960-Tick Pocket Sustain
    Re-Plucking (>= 1.35x valley, >= 240-tick clearance), Zero Synthetic Macro-Crescendo / Kick Bass
    Pulses, and 4-Measure Pocket-Locked Bass Lane Mapping."""
    sr = 22050
    hop_length = 512
    dur_s = 32.0
    t_samples = np.arange(int(dur_s * sr), dtype=np.float32) / float(sr)

    # Synthesize a bass signal with fundamental E1 (41.2 Hz, MIDI 28) + pick transients at 620 Hz every 0.5s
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
    assert dual_info["sub_stem_active"] is True
    assert float(np.max(dual_info["pluck_valley_ratio"])) >= 1.18

    # 1. Verify should_merge_bass_same_pitch_sustain:
    #    - Never merges dt >= 480 (quarter-note or wider re-plucks remain distinct notes)
    #    - Never merges dt == 240 when a distinct pluck transient (>= 1.18x valley) is present
    prev_note = {"tick": 1920, "pitches": [33], "attack_rms": 1.0, "strength": 1.0, "pluck_ratio": 1.0}
    cur_quarter = {"tick": 2400, "pitches": [33], "attack_rms": 1.0, "strength": 1.0, "pluck_ratio": 1.0}
    cur_8th_plucked = {"tick": 2160, "pitches": [33], "attack_rms": 1.0, "strength": 1.0, "pluck_ratio": 1.28}
    cur_8th_passive = {"tick": 2160, "pitches": [33], "attack_rms": 0.95, "strength": 0.95, "pluck_ratio": 1.02}

    assert should_merge_bass_same_pitch_sustain(prev_note, cur_quarter) is False
    assert should_merge_bass_same_pitch_sustain(prev_note, cur_8th_plucked) is False
    assert should_merge_bass_same_pitch_sustain(prev_note, cur_8th_passive) is True

    # 2. Verify Authentic Pocket Sustain Re-Plucking & Zero Synthetic Macro-Crescendo / Kick Pulses
    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5  # 120 BPM (480 ticks = 0.5s, 16 bars)
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480
    n_frames = len(dual_info["rms_sub"])
    rms_sub_high = np.full(n_frames, 0.35, dtype=np.float64)
    pluck_valley_arr = np.full(n_frames, 1.05, dtype=np.float64)
    # Inject genuine >= 1.35x re-articulation spikes on quarter-note beats inside Bar 2 (tick 3840..5760)
    for b_tick in (4320, 4800, 5280):
        b_sec = (b_tick / 480.0) * 0.5
        f_idx = int(round(b_sec * sr / hop_length))
        pluck_valley_arr[max(0, f_idx - 1):min(n_frames, f_idx + 2)] = 1.45

    cqt_mag = np.full((35, n_frames), 0.05, dtype=np.float64)
    cqt_mag[5, :] = 1.00   # Fundamental A1 (MIDI 33)
    cqt_mag[12, :] = 0.55  # Fifth E2 (MIDI 40)
    cqt_mag[17, :] = 0.65  # Octave A2 (MIDI 45)

    arc_info = {
        "has_macro_arc": True,
        "build_bars": [4, 5],
        "plateau_bars": [6, 7],
        "climax_bars": [8, 9],
        "p90_rms": 0.40,
        "bar_rms": np.full(16, 0.35, dtype=np.float64),
    }

    # Input bass events:
    # - Bar 2 (tick 3840): 1920-tick sustain across >= 1.35x pluck spikes -> should pocket re-pluck
    # - Bar 6 (tick 11520, plateau) & Bar 8 (tick 15360, climax): flat sustain with NO pluck spikes ->
    #   v5.4.2 MUST NOT synthesize fake guitar+drum macro-crescendo chugs or overtone steps!
    raw_bass_events = [
        {"tick": 3840, "tick_raw": 3840.0, "pitches": [33], "raw_dur": 1920, "attack_rms": 0.85, "sub_rms": 0.35},
        {"tick": 11520, "tick_raw": 11520.0, "pitches": [33], "raw_dur": 3840, "attack_rms": 0.90, "sub_rms": 0.35},
        {"tick": 15360, "tick_raw": 15360.0, "pitches": [36], "raw_dur": 3840, "attack_rms": 0.95, "sub_rms": 0.35},
    ]
    sub_bass, b_stats = apply_bass_pocket_and_crescendo_subdivision(
        raw_bass_events,
        arc_info=arc_info,
        kick_ticks=[4320, 4800, 5280, 12000, 12480, 15840, 16320],
        rms_sub=rms_sub_high,
        pluck_valley_ratio=pluck_valley_arr,
        cqt_mag=cqt_mag,
        midi_min=28,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        ticks_per_beat=480,
    )
    assert b_stats["pocket_replucks"] == 3
    assert b_stats["crescendo_pulses"] == 0
    assert b_stats["overtone_steps"] == 0

    # Bar 2 re-plucks remain locked to the fundamental pitch (MIDI 33) with >= 240-tick spacing
    bar2_bass = [e for e in sub_bass if 3840 <= int(e["tick"]) < 5760]
    assert len(bar2_bass) == 4
    assert all(int(e["pitches"][0]) == 33 for e in bar2_bass)

    # Plateau & climax sustained whole notes without bass re-articulation stay un-subdivided
    plateau_bass = [e for e in sub_bass if 11520 <= int(e["tick"]) < 15360]
    climax_bass = [e for e in sub_bass if 15360 <= int(e["tick"]) < 19200]
    assert len(plateau_bass) == 1 and len(climax_bass) == 1

    # Verify build_5lane_track keeps identical Bar-2 pitches locked on ONE fret lane,
    # and switches fret lanes only when the bass pitch changes in Bar 8 (33 -> 36)
    bass_track, _, _, _ = build_5lane_track(
        sub_bass, beat_ticks=beat_ticks, global_bpm=120.0, tk=2, ch=2, medium_mode="quarter"
    )
    bar2_gems = [
        e for e in bass_track
        if isinstance(e, NoteEvent) and 96 <= int(e.n) <= 100 and 3840 <= int(e.t) < 5760
    ]
    bar8_gems = [
        e for e in bass_track
        if isinstance(e, NoteEvent) and 96 <= int(e.n) <= 100 and 15360 <= int(e.t) < 19200
    ]
    assert len({int(e.n) for e in bar2_gems}) == 1, "Identical bass pitches in 4-bar phrase must lock to one lane"
    assert int(bar8_gems[0].n) != int(bar2_gems[0].n), "Pitch change 33 -> 36 must move to a higher fret lane"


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

    assert DRUM_ENGINE_VERSION == "v6.0.1"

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
    assert loaded_cnts["Drum_Engine_Version"] == "v6.0.1"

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


def test_stage5_vocals_and_harmonies_pipeline_and_auditor(tmp_path):
    """Verify Stage 5 PART VOCALS, HARM1, HARM2 pipeline, Clone Hero EVENTS lyric mirroring,
    song.ini diff_vocals / diff_vocals_harm fields, and audit_vocal_tracks CARV checks."""
    import soundfile as sf
    from vocals_and_harmonies import (
        LyricFormatter,
        evaluate_vocal_activity_gate,
        build_vocals_and_harmonies_tracks,
    )
    from package_song import build_drum_fills_events_and_beat, write_song_ini
    from auditor import audit_vocal_tracks, audit_chart

    # 1. Verify RBN LyricFormatter contractions, compound hyphens ('='), and punctuation stripping
    fmt = LyricFormatter()
    assert fmt.clean_and_syllabify_word("shouldn't", is_phrase_start=True) == ["Should-", "n't"]
    assert fmt.clean_and_syllabify_word("twenty-one!") == ["twen-", "ty=", "one!"]

    # 2. Synthesize 16s Lead Vocal + Harmony Backing Vocal stems with distinct harmonic syllable pulses
    sr = 22050
    dur_s = 16.0
    t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    y_lead = np.zeros_like(t)
    y_back = np.zeros_like(t)

    # Create 16 distinct 0.30s sung syllables between 3.0s and 13.0s at A3 (220 Hz) and C#4 (277.18 Hz)
    for idx in range(16):
        s0 = 3.0 + idx * 0.55
        s1 = s0 + 0.32
        mask = (t >= s0) & (t < s1)
        f0 = 220.0 * (2.0 ** (((idx % 4) * 2) / 12.0))
        # Rich harmonic voice (f0 + 2*f0 + 3*f0 in formant band)
        sig = (
            0.25 * np.sin(2.0 * np.pi * f0 * t[mask])
            + 0.18 * np.sin(2.0 * np.pi * 2.0 * f0 * t[mask])
            + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0 * t[mask])
        )
        win = np.hanning(len(sig))
        y_lead[mask] = (sig * win).astype(np.float32)
        if idx % 2 == 0:
            f0_h = f0 * (2.0 ** (4.0 / 12.0))  # Major third harmony
            sig_h = (
                0.20 * np.sin(2.0 * np.pi * f0_h * t[mask])
                + 0.14 * np.sin(2.0 * np.pi * 2.0 * f0_h * t[mask])
            )
            y_back[mask] = (sig_h * win).astype(np.float32)

    stem_dir = tmp_path / "stems"
    stem_dir.mkdir()
    sf.write(str(stem_dir / "vocals_lead.wav"), y_lead, sr)
    sf.write(str(stem_dir / "vocals_backing.wav"), y_back, sr)
    sf.write(str(stem_dir / "vocals.wav"), y_lead + 0.85 * y_back, sr)

    # Verify --instrumental gate bypass
    gate_inst = evaluate_vocal_activity_gate(
        str(stem_dir / "vocals_lead.wav"), str(stem_dir), force_instrumental=True
    )
    assert gate_inst["active"] is False

    beat_times = np.arange(0, 33, dtype=np.float64) * 0.5  # 120 BPM, 16.0s
    beat_ticks = np.arange(0, 33, dtype=np.int64) * 480
    base_score = _build_valid_test_score()

    final_score, summary = build_drum_fills_events_and_beat(
        base_score,
        beat_times,
        beat_ticks,
        stem_dir=str(stem_dir),
        global_bpm=120.0,
        song_title="Stage5Test",
        force_instrumental=False,
        use_whisper=False,
    )

    assert "PART VOCALS" in summary["active_tracks"]
    assert "HARM1" in summary["active_tracks"]
    assert "HARM2" in summary["active_tracks"]
    assert audit_vocal_tracks(final_score) == []

    # Verify default target='rb3' omits Clone Hero EVENTS lyric mirroring (strict RB3/Magma)
    ev_texts_rb3 = [
        str(ev.value)
        for ev in final_score.stream()
        if getattr(ev, "mtype", None) == M_TEXT and getattr(ev, "tk", -1) == summary["events_tk"]
    ]
    assert "[phrase_start]" not in ev_texts_rb3
    assert not any(tx.startswith("[lyric ") for tx in ev_texts_rb3)

    # Verify full RB3 chart passes audit_chart with zero errors
    mid_out = str(tmp_path / "stage5_full.mid")
    final_score.writesmf(mid_out)
    assert audit_chart(mid_out) is True

    # Verify explicit target='clonehero' mirrors [phrase_start], [lyric ...], [phrase_end] onto EVENTS
    ch_score, ch_summary = build_drum_fills_events_and_beat(
        _build_valid_test_score(),
        beat_times,
        beat_ticks,
        stem_dir=str(stem_dir),
        global_bpm=120.0,
        song_title="Stage5Test",
        force_instrumental=False,
        use_whisper=False,
        target="clonehero",
    )
    ev_texts = [
        str(ev.value)
        for ev in ch_score.stream()
        if getattr(ev, "mtype", None) == M_TEXT and getattr(ev, "tk", -1) == ch_summary["events_tk"]
    ]
    assert "[phrase_start]" in ev_texts
    assert "[phrase_end]" in ev_texts
    assert any(tx.startswith("[lyric ") for tx in ev_texts)
    ch_mid_out = str(tmp_path / "stage5_ch.mid")
    ch_score.writesmf(ch_mid_out)
    assert audit_chart(ch_mid_out, target="clonehero") is True

    # Verify song.ini writes diff_vocals = 3 and diff_vocals_harm = 3
    ini_path, _ = write_song_ini(
        out_dir=str(tmp_path),
        song_length_ms=16000,
        name="Stage5Test",
        artist="Tester",
        album="Album",
        genre="Rock",
        year="2026",
        active_tracks=summary["active_tracks"],
    )
    ini_txt = open(ini_path, "r", encoding="utf-8").read()
    assert "diff_vocals = 3" in ini_txt
    assert "diff_vocals_harm = 3" in ini_txt

    # 3. Verify audit_vocal_tracks catches Pitch 84, missing M_LYRIC, orphan note, and short phrase (< 480)
    bad_vox = pt.EventList(
        [
            pt.MetaEvent(0, pt.M_TRACKNAME, "PART VOCALS", tk=5),
            pt.NoteEvent(t=2880, n=pt.Pitch(105), L=240, v=100, tk=5, ch=4),  # < 480 ticks
            pt.NoteEvent(t=2880, n=pt.Pitch(84), L=120, v=100, tk=5, ch=4),   # Pitch 84 + missing M_LYRIC
            pt.MetaEvent(4800, pt.M_LYRIC, "Orphan", tk=5),
            pt.NoteEvent(t=4800, n=pt.Pitch(60), L=120, v=100, tk=5, ch=4),   # Outside MIDI 105 phrase
        ],
        duration=9600,
    )
    vox_errs = audit_vocal_tracks(bad_vox)
    assert any("Pitch 84" in e for e in vox_errs)
    assert any("missing M_LYRIC" in e for e in vox_errs)
    assert any("Orphan vocal note" in e for e in vox_errs)
    assert any("shorter than 480 ticks" in e for e in vox_errs)


def test_stage5_4tier_lyric_forced_aligner_and_section_tags(tmp_path):
    """Verify the 4-Tier Lyric Ingestion & Forced-Alignment Parser:
    - Implicit [Instrumental] / empty lyrics.txt detection
    - Plain .txt forced alignment with [Verse 1], [Chorus], and (parenthetical backing harmonies)
    - Synced .lrc alignment with timestamps
    - Routing of [prc_*] section tags into EVENTS and parenthetical harmonies into HARM2."""
    import soundfile as sf
    from vocals_and_harmonies import (
        LyricFormatter,
        parse_and_align_lyrics_file,
        check_explicit_instrumental_lyrics,
    )
    from package_song import build_drum_fills_events_and_beat
    from auditor import audit_vocal_tracks, audit_chart

    # 1. Implicit instrumental detection on [Instrumental] and empty file
    inst_txt = tmp_path / "inst.txt"
    inst_txt.write_text("[Instrumental]\n", encoding="utf-8")
    assert check_explicit_instrumental_lyrics(str(inst_txt)) is not None

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("# comment only\n\n", encoding="utf-8")
    assert check_explicit_instrumental_lyrics(str(empty_txt)) is not None

    # 2. Synthesize a single-stem vocal track (no vocals_backing.wav) + Plain .txt with (harmonies) and [Section] headers
    sr = 22050
    dur_s = 16.0
    t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    y_vox = np.zeros_like(t)
    for idx in range(14):
        s0 = 3.0 + idx * 0.60
        s1 = s0 + 0.35
        mask = (t >= s0) & (t < s1)
        f0 = 246.94 * (2.0 ** (((idx % 3) * 2) / 12.0))
        sig = (
            0.26 * np.sin(2.0 * np.pi * f0 * t[mask])
            + 0.18 * np.sin(2.0 * np.pi * 2.0 * f0 * t[mask])
        )
        y_vox[mask] = (sig * np.hanning(len(sig))).astype(np.float32)

    stem_dir = tmp_path / "stems_txt"
    stem_dir.mkdir()
    sf.write(str(stem_dir / "vocals.wav"), y_vox, sr)

    lyrics_txt = stem_dir / "lyrics.txt"
    lyrics_txt.write_text(
        "[Verse 1]\n"
        "Screaming infidelities and taking its wear (taking its wear)\n"
        "[Chorus]\n"
        "Hands down this is the best day (best day!)\n"
        "[Chorus]\n"
        "Hold on to every moment (ooh-ooh)\n",
        encoding="utf-8",
    )

    beat_times = np.arange(0, 33, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 33, dtype=np.int64) * 480
    base_score = _build_valid_test_score()

    final_score, summary = build_drum_fills_events_and_beat(
        base_score,
        beat_times,
        beat_ticks,
        stem_dir=str(stem_dir),
        global_bpm=120.0,
        song_title="Hands Down",
        force_instrumental=False,
        use_whisper=False,
    )

    assert "PART VOCALS" in summary["active_tracks"]
    # Parenthetical backing vocals in lyrics.txt must activate HARM1 + HARM2 even without vocals_backing.wav
    assert "HARM1" in summary["active_tracks"]
    assert "HARM2" in summary["active_tracks"]
    assert summary["vocal_summary"]["harm2_notes"] >= 4
    assert "Tier 2" in summary["vocal_summary"]["lyric_source"]
    assert audit_vocal_tracks(final_score) == []

    # Verify [Verse 1] and duplicate [Chorus] tags became [prc_verse_1], [prc_chorus], [prc_chorus_2] in EVENTS
    ev_texts = [
        str(ev.value)
        for ev in final_score.stream()
        if getattr(ev, "mtype", None) == M_TEXT and getattr(ev, "tk", -1) == summary["events_tk"]
    ]
    assert "[prc_verse_1]" in ev_texts
    assert "[prc_chorus]" in ev_texts
    assert "[prc_chorus_2]" in ev_texts

    mid_out = str(tmp_path / "stage5_txt_aligned.mid")
    final_score.writesmf(mid_out)
    assert audit_chart(mid_out) is True

    # 3. Verify Tier 1 Synced .lrc parser
    lrc_file = tmp_path / "test.lrc"
    lrc_file.write_text(
        "[00:03.00] [Verse 1]\n"
        "[00:03.20] Wake up in the morning (wake up!)\n"
        "[00:07.00] Shouldn't let you go\n",
        encoding="utf-8",
    )
    bundle_lrc = parse_and_align_lyrics_file(
        str(lrc_file), y_vox, [(3.0, 6.2), (6.8, 10.5)], LyricFormatter()
    )
    assert bundle_lrc is not None
    assert len(bundle_lrc.lead_words) == 9
    assert len(bundle_lrc.backing_words) == 2
    assert bundle_lrc.section_markers == [(3.0, "[prc_verse_1]")]


def test_v52_drum_engine_upgrades():
    """Verify all 6 v5.2 Drum Engine Playability Upgrades:
    1. Snare Backbeat Half-Time Verification (`verify_half_time_via_snare`)
    2. Adaptive Triplet vs 16th-Note Quantizer (`quantize_tick_adaptive`)
    3. Local Fill-Window Tom Centroid Sorting (`assign_pro_toms_locally`) + Kick-Suppresses-Floor-Tom Veto
    4. 5 STRUM / RBN Playability Vetoes (`apply_expert_drum_playability_vetoes`)
    5. Drum Roll Lanes (`generate_drum_roll_lanes`) & `build_drums_2x_track`
    6. Tempo-Aware Hard/Medium/Easy Drum Difficulty Reduction (`reduce_drum_difficulties`)
    """
    from tempo_and_drums import (
        verify_half_time_via_snare,
        quantize_tick_adaptive,
        assign_pro_toms_locally,
        apply_expert_drum_playability_vetoes,
        generate_drum_roll_lanes,
        build_drums_2x_track,
        PITCH_KICK,
        PITCH_SNARE,
        PITCH_HIHAT,
        PITCH_TOM_Y_GEM,
        PITCH_TOM_B_GEM,
        PITCH_TOM_G_GEM,
        PITCH_TOM_Y,
        PITCH_TOM_B,
        PITCH_TOM_G,
        PITCH_ROLL_1LANE,
        PITCH_ROLL_2LANE,
    )
    from difficulty_reducer import reduce_drum_difficulties

    # 1. Snare Backbeat Half-Time Verification (`verify_half_time_via_snare`):
    # Simulate a 94 BPM half-time beat grid (beat period = 60/94 = 0.6383s) where snares land on half-beats (0.5, 1.5, 2.5...)
    sr = 22050
    dur_sec = 16.0
    y_halftime = np.zeros(int(sr * dur_sec), dtype=np.float32)
    beat_period = 60.0 / 94.0
    beat_times = np.arange(0.0, dur_sec, beat_period, dtype=np.float64)
    rng = np.random.default_rng(123)
    for b_idx in range(len(beat_times) - 1):
        t_snare = (b_idx + 0.5) * beat_period
        s0 = int(t_snare * sr)
        s1 = min(len(y_halftime), s0 + int(0.04 * sr))
        if s1 > s0:
            t_vec = np.arange(s1 - s0, dtype=np.float32) / float(sr)
            burst = (np.sin(2.0 * np.pi * 650.0 * t_vec) + 0.5 * rng.standard_normal(s1 - s0)).astype(np.float32)
            env = np.exp(-t_vec / 0.012).astype(np.float32)
            y_halftime[s0:s1] += 0.8 * burst * env

    assert verify_half_time_via_snare(y_halftime, sr, beat_times, 94.0) is True

    # Simulate a genuine 80 BPM slow ballad where snares land on integer beats (Beats 2 and 4: 1.0, 3.0, 5.0...)
    y_ballad = np.zeros(int(sr * dur_sec), dtype=np.float32)
    ballad_period = 60.0 / 80.0
    ballad_beats = np.arange(0.0, dur_sec, ballad_period, dtype=np.float64)
    for b_idx in range(1, len(ballad_beats), 2):
        t_snare = b_idx * ballad_period
        s0 = int(t_snare * sr)
        s1 = min(len(y_ballad), s0 + int(0.04 * sr))
        if s1 > s0:
            t_vec = np.arange(s1 - s0, dtype=np.float32) / float(sr)
            burst = np.sin(2.0 * np.pi * 650.0 * t_vec).astype(np.float32)
            env = np.exp(-t_vec / 0.012).astype(np.float32)
            y_ballad[s0:s1] += 0.8 * burst * env

    assert verify_half_time_via_snare(y_ballad, sr, ballad_beats, 80.0) is False

    # 2. Adaptive Triplet vs 16th-Note Quantizer (`quantize_tick_adaptive`)
    assert quantize_tick_adaptive(158.0, allow_triplets=True) == 160   # 8th-note triplet (480/3)
    assert quantize_tick_adaptive(322.0, allow_triplets=True) == 320   # 8th-note triplet (2*480/3)
    assert quantize_tick_adaptive(122.0, allow_triplets=True) == 120   # Standard 16th note
    assert quantize_tick_adaptive(158.0, allow_triplets=False) == 120  # Triplets disabled -> snaps to 16th

    # 3. Local Fill-Window Tom Centroid Sorting + Kick-Suppresses-Floor-Tom Veto (`assign_pro_toms_locally`)
    tom_by_tick = {
        3840: (350.0, 0.40),       # High rack tom -> Tom_Y (98+110)
        3840 + 240: (260.0, 0.40), # Mid rack tom  -> Tom_B (99+111)
        3840 + 480: (165.0, 0.40), # Floor tom     -> Tom_G (100+112)
        3840 + 720: (150.0, 0.35), # Floor tom on a Kick tick -> suppressed by Kick-Suppresses-Floor-Tom veto!
    }
    toms_out = assign_pro_toms_locally(tom_by_tick, kick_tick_set={3840 + 720})
    assert toms_out[3840] == (PITCH_TOM_Y_GEM, PITCH_TOM_Y, "Tom_Y")
    assert toms_out[3840 + 240] == (PITCH_TOM_B_GEM, PITCH_TOM_B, "Tom_B")
    assert toms_out[3840 + 480] == (PITCH_TOM_G_GEM, PITCH_TOM_G, "Tom_G")
    assert (3840 + 720) not in toms_out

    # 4. 5 STRUM / RBN Playability Vetoes (`apply_expert_drum_playability_vetoes`)
    # - Tick 1920: Crash (100) + Ride (99) co-stack -> Ride (99) vetoed
    # - Tick 2160: Isolated Hi-Hat (98) flanked by 16th Snares at 2040 and 2280 -> converted to Snare (97)
    # - Tick 3600: Snare (97) + Hi-Hat (98) flam 240 ticks before a Crash (100) at 3840 -> Hi-Hat stripped (Pre-Crash Flam Relief)
    s_out, h_out, r_out, c_out, t_out, v_stats = apply_expert_drum_playability_vetoes(
        snare_ticks=[2040, 2280, 3600],
        hihat_ticks=[2160, 3600],
        ride_ticks=[1920],
        crash_ticks=[1920, 3840],
        tom_assignments={},
    )
    assert 1920 not in r_out and 1920 in c_out
    assert v_stats["crash_ride_costack_vetoed"] == 1
    assert 2160 in s_out and 2160 not in h_out
    assert v_stats["snare_roll_hat_converted"] == 1
    assert 3600 in s_out and 3600 not in h_out
    assert v_stats["pre_crash_flam_relieved"] == 1

    # 5. Drum Roll Lanes (`126`/`127`) & `build_drums_2x_track`
    roll_input = [
        pt.NoteEvent(t=1920 + i * 120, n=PITCH_SNARE, L=60, v=100, tk=3, ch=10)
        for i in range(8)
    ] + [
        pt.NoteEvent(
            t=3840 + i * 120,
            n=(PITCH_SNARE if i % 2 == 0 else PITCH_HIHAT),
            L=60,
            v=100,
            tk=3,
            ch=10,
        )
        for i in range(8)
    ]
    roll_lanes = generate_drum_roll_lanes(roll_input, max_tick=7680, tk=3, ch=10)
    assert any(int(ev.n) == int(PITCH_ROLL_1LANE) and 41 <= int(ev.v) <= 50 for ev in roll_lanes)
    assert not any(int(ev.n) == int(PITCH_ROLL_2LANE) for ev in roll_lanes)

    trk_1x = pt.EventList(
        [pt.NoteEvent(t=1920, n=PITCH_KICK, L=60, v=100, tk=3, ch=10)],
        duration=3840,
    )
    trk_2x = build_drums_2x_track(
        trk_1x,
        {"Kick_Ticks": [1920], "Kick_Ticks_2X": [1920, 2040, 2160, 2280]},
        tk=9,
        ch=10,
    )
    assert trk_2x is not None
    kicks_in_2x = [int(ev.t) for ev in trk_2x if isinstance(ev, pt.NoteEvent) and int(ev.n) == int(PITCH_KICK)]
    assert kicks_in_2x == [1920, 2040, 2160, 2280]

    # 6. Tempo-Aware Hard / Medium / Easy Drum Difficulty Reduction (`reduce_drum_difficulties` at 175 BPM):
    # - Measure 2 (ticks 3840..5760): Tom fill measure (2 toms at 4800, 5280) with Kick at 4800 -> Hard & Medium must strip Kick in fill!
    # - Measure 1 (ticks 1920..3840) at 175 BPM:
    #   * Medium right-hand 8th notes (1920 + 240) must be thinned to quarter notes (>= 140 BPM cap)
    #   * Medium & Easy kicks must be capped to at most 1 kick per measure at >= 170 BPM
    expert_evs = [
        pt.NoteEvent(t=1920, n=PITCH_KICK, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=1920, n=PITCH_HIHAT, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=1920 + 240, n=PITCH_HIHAT, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=1920 + 480, n=PITCH_SNARE, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=1920 + 480, n=PITCH_HIHAT, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=1920 + 960, n=PITCH_KICK, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=1920 + 960, n=PITCH_HIHAT, L=60, v=100, tk=3, ch=10),
        # Fill measure (Bar 2: 3840..5760)
        pt.NoteEvent(t=3840 + 960, n=PITCH_KICK, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=3840 + 960, n=PITCH_TOM_Y_GEM, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=3840 + 960, n=PITCH_TOM_Y, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=3840 + 1440, n=PITCH_TOM_B_GEM, L=60, v=100, tk=3, ch=10),
        pt.NoteEvent(t=3840 + 1440, n=PITCH_TOM_B, L=60, v=100, tk=3, ch=10),
    ]
    reduced_evs, diff_cnts = reduce_drum_difficulties(expert_evs, tk=3, ch=10, global_bpm=175.0)
    hard_kicks_in_fill = [
        ev for ev in reduced_evs if int(ev.n) == 84 and 3840 <= int(ev.t) < 5760
    ]
    med_8th_hats = [
        ev for ev in reduced_evs if int(ev.n) == 74 and (int(ev.t) % 480 != 0)
    ]
    med_bar1_kicks = [
        ev for ev in reduced_evs if int(ev.n) == 72 and 1920 <= int(ev.t) < 3840
    ]
    easy_bar1_kicks = [
        ev for ev in reduced_evs if int(ev.n) == 60 and 1920 <= int(ev.t) < 3840
    ]
    assert len(hard_kicks_in_fill) == 0
    assert len(med_8th_hats) == 0
    assert len(med_bar1_kicks) <= 1
    assert len(easy_bar1_kicks) <= 1


def test_keys_and_synths_skyline_broken_chords_and_consistency(tmp_path):
    """Verify the Playability-First Keyboard Engine (`keys_and_synths.py`):
    1. Polyphonic CQT + Skyline-Shell 1-Hand Filter (keeps right-hand triad within 12 semitones of skyline,
       drops left-hand bass octave C2=36, and suppresses cross-stem guitar bleed).
    2. Phrase-Locked Linear Pitch Hashing (`map_pro_to_5lane_keys`) for repeating riff consistency.
    3. 3-Lane Broken-Chord (Split-Sustain Arpeggio) preservation (`apply_broken_chord_and_sustain_rules`)
       with 0 CARV same-lane overlaps.
    """
    from keys_and_synths import (
        KeyEvent,
        extract_playable_keys_cqt,
        map_pro_to_5lane_keys,
        apply_broken_chord_and_sustain_rules,
        compile_key_events_to_5lane_track,
        make_tempo_interpolators,
    )
    from auditor import compute_carv_scorecard
    import librosa

    sr = 22050
    dur_sec = 8.0
    beat_times = np.arange(0, 17, dtype=np.float64) * 0.5  # 120 BPM
    beat_ticks = np.arange(0, 17, dtype=np.int64) * 480
    time_to_tick_fn, tick_to_bpm_fn = make_tempo_interpolators(beat_times, beat_ticks, 120.0)

    # 1. Synthesize a 3-note right-hand piano triad (C5=72, E5=76, G5=79) + loud left-hand C2=36 bass note at t=3.0s
    y_keys = np.zeros(int(sr * dur_sec), dtype=np.float32)
    s0 = int(3.0 * sr)
    s1 = int(3.8 * sr)
    t_vec = np.arange(s1 - s0, dtype=np.float32) / float(sr)
    env = np.exp(-t_vec / 0.35).astype(np.float32)
    for midi_p in (36, 72, 76, 79):
        hz = float(librosa.midi_to_hz(midi_p))
        y_keys[s0:s1] += 0.35 * np.sin(2.0 * np.pi * hz * t_vec).astype(np.float32) * env

    extracted = extract_playable_keys_cqt(
        y_keys=y_keys,
        sr=sr,
        time_to_tick_fn=time_to_tick_fn,
        tick_to_bpm_fn=tick_to_bpm_fn,
    )
    assert len(extracted) >= 1
    first_ev = extracted[0]
    # v5.5.1 Melody-First Skyline is G5 (79); left-hand C2 (36) must be filtered out and single-note default enforced!
    assert all(p >= 67 for p in first_ev.raw_pitches)
    assert first_ev.melody_pitch in (72, 76, 79)
    assert 1 <= len(first_ev.raw_pitches) <= 2

    # 2. Verify Phrase-Locked Pitch Hashing & 3-Lane Broken Chords
    # Construct a broken chord arpeggio:
    # - Root C4 (60) struck at tick 3840 and held acoustically until tick 5280
    # - Upper arpeggio notes E4 (64) at 4080, G4 (67) at 4320, B4 (71) at 4560
    # Followed by a sustained triad at 5760..6720
    arp_events = [
        KeyEvent(tick_start=3840, tick_end=5280, pitches=[60], raw_pitches=[60]),
        KeyEvent(tick_start=4080, tick_end=4320, pitches=[64], raw_pitches=[64]),
        KeyEvent(tick_start=4320, tick_end=4560, pitches=[67], raw_pitches=[67]),
        KeyEvent(tick_start=4560, tick_end=4800, pitches=[71], raw_pitches=[71]),
        KeyEvent(tick_start=5760, tick_end=6720, pitches=[60, 64, 67], raw_pitches=[60, 64, 67]),
    ]
    map_pro_to_5lane_keys(arp_events)
    apply_broken_chord_and_sustain_rules(arp_events, tick_to_bpm_fn, allow_broken_chords=True)

    root_lane = arp_events[0].lanes_5[0]
    root_end = arp_events[0].lane_ends_5[root_lane]
    # Root note at 3840 must sustain across the 4080 and 4320 arpeggio notes (broken chord!)
    # and cut off 120 ticks before the 4th note at 4560 (4560 - 120 = 4440)
    assert root_end == 4440
    assert root_end > arp_events[1].tick_start
    assert root_end > arp_events[2].tick_start

    # Compile into a full 4-difficulty PART KEYS track and verify 0 CARV errors
    keys_trk, hopos, f_strums, k_stats = compile_key_events_to_5lane_track(
        arp_events, beat_ticks=beat_ticks, global_bpm=120.0, tick_to_bpm_fn=tick_to_bpm_fn, tk=4, ch=3
    )
    assert k_stats["broken_chords"] >= 1
    assert k_stats["triads"] == 1

    base_score = _build_valid_test_score()
    # Replace track 4 (PART KEYS) in base_score with our compiled broken-chord keys_trk
    kept_evs = [ev for ev in base_score if getattr(ev, "tk", 0) != 4 or getattr(ev, "mtype", None) == pt.M_TRACKNAME]
    merged_score = pt.EventList(kept_evs + list(keys_trk), duration=int(beat_ticks[-1]))
    card = compute_carv_scorecard(merged_score)
    assert card["all_ok"] is True
    assert card["total_same_lane_overlaps"] == 0


def test_master_unification_cache_and_benchmark_discovery(tmp_path):
    """Verify Master Unification invariants:
    1. `.stem_analysis_cache.json` persistence in `inspect_stem_activity`.
    2. `build_5lane_keys_track` delegation to `keys_and_synths.py`.
    3. `discover_songs(test_songs_dir=BENCHMARK_SONGS_DIR, only_in_test_dir=True)` returns the 20 benchmark songs.
    4. `build_phrase_markers_and_overdrive` caps merged ensemble phrases at <= 5760 ticks.
    """
    import soundfile as sf
    from autocharter import BENCHMARK_SONGS_DIR, discover_songs
    from guitar_and_bass import inspect_stem_activity, build_5lane_keys_track
    from vocals_and_harmonies import VocalNoteTube, build_phrase_markers_and_overdrive

    # 1. Verify .stem_analysis_cache.json creation and fast reload
    stem_dir = tmp_path / "cached_stems"
    stem_dir.mkdir()
    sr = 11025
    t_arr = np.linspace(0.0, 2.5, int(2.5 * sr), dtype=np.float32)
    sf.write(str(stem_dir / "guitar.wav"), 0.15 * np.sin(2.0 * np.pi * 220.0 * t_arr), sr)
    sf.write(str(stem_dir / "drums.wav"), 0.12 * np.sin(2.0 * np.pi * 100.0 * t_arr), sr)
    sf.write(str(stem_dir / "piano.wav"), 0.02 * np.sin(2.0 * np.pi * 220.0 * t_arr), sr)

    info1 = inspect_stem_activity(str(stem_dir))
    cache_p = stem_dir / ".stem_analysis_cache.json"
    assert cache_p.is_file()
    info2 = inspect_stem_activity(str(stem_dir))
    assert abs(info1["guitar"]["rms"] - info2["guitar"]["rms"]) < 1e-6
    assert "env_corr" in info2["piano"]

    # 2. Verify build_5lane_keys_track delegates to keys_and_synths.py
    beat_ticks = np.arange(0, 17, dtype=np.int64) * 480
    legacy_evs = [
        {"tick": 1920, "raw_dur": 480, "pitches": [60, 64, 67], "attack_rms": 0.5},
        {"tick": 2880, "raw_dur": 240, "pitches": [62], "attack_rms": 0.4},
    ]
    k_trk, k_hopo, k_fs, k_stats = build_5lane_keys_track(legacy_evs, beat_ticks, 120.0, tk=4, ch=3)
    assert k_stats["triads"] == 1
    assert k_stats["single_notes"] == 1

    # 3. Verify Benchmark Songs strict discovery & B2.0 01 - .. B2.0 20 - prefix assignment
    if os.path.isdir(BENCHMARK_SONGS_DIR):
        bench_songs = discover_songs(test_songs_dir=BENCHMARK_SONGS_DIR, only_in_test_dir=True)
        assert len(bench_songs) == 20
        assert bench_songs[0]["bench_idx"] == 1 and bench_songs[0]["bench_prefix"] == "B2.0 01 - "
        assert bench_songs[5]["bench_idx"] == 6 and bench_songs[5]["bench_prefix"] == "B2.0 06 - "
        assert bench_songs[5]["id"] == "Get Back 4 Pizza (TMNT)"
        assert bench_songs[-1]["bench_idx"] == 20 and bench_songs[-1]["bench_prefix"] == "B2.0 20 - "

    from charting_rules_and_profiles import format_benchmark_prefix, has_benchmark_prefix, strip_benchmark_prefix
    assert format_benchmark_prefix(1) == "B2.0 01 - "
    assert strip_benchmark_prefix("B2.0 01 - Agape") == "Agape"
    assert strip_benchmark_prefix("B01- Agape") == "Agape"
    assert has_benchmark_prefix("B2.0 01 - Agape")
    assert has_benchmark_prefix("B01- Agape")

    # 3b. Verify write_song_ini emits playlist and playlist_track
    from package_song import PIPELINE_VERSION, format_song_ini_title, write_song_ini
    ini_path, _ = write_song_ini(
        out_dir=str(tmp_path),
        song_length_ms=180000,
        name="B01- Agape",
        artist="Bear's Den",
        album="Islands",
        genre="Indie Folk",
        year="2014",
        playlist="7-Bit Rocker Benchmark",
        playlist_track=1,
    )
    ini_txt = open(ini_path, "r", encoding="utf-8").read()
    assert f"name = {format_song_ini_title('B01- Agape', PIPELINE_VERSION)}" in ini_txt
    assert "playlist = 7-Bit Rocker Benchmark" in ini_txt
    assert "playlist_track = 1" in ini_txt

    # 4. Verify <= 5760-tick ensemble phrase cap when two long phrases have a tiny gap
    tubes = [
        VocalNoteTube(lyric="Line", midi_pitch=60, start_sec=3.0, end_sec=6.0, start_tick=2880, end_tick=5800, phrase_id=0),
        VocalNoteTube(lyric="Two", midi_pitch=62, start_sec=6.1, end_sec=9.2, start_tick=5830, end_tick=8800, phrase_id=1),
    ]
    spans = build_phrase_markers_and_overdrive(tubes, max_end_tick=12000)
    assert len(spans) == 2
    assert all((sp.end_tick - sp.start_tick) <= 5760 for sp in spans)


def test_v5_2_quarter_time_acoustic_bleed_and_parallel_duet(tmp_path):
    """
    Verify v5.2 Physics-Based Upgrades:
      1. Sub-68 BPM quarter-time auto-doubling in verify_half_time_via_snare.
      2. detect_acoustic_guitar_percussion_and_bass_bleed on correlated acoustic guitar slap/thumb bleed vs. real kit drums.
      3. detect_parallel_duet_harmonies on a synthetic 2-voice parallel-third (f0 + f0 * 2^(4/12)) vocal stem.
    """
    import soundfile as sf
    import librosa
    from tempo_and_drums import verify_half_time_via_snare
    from guitar_and_bass import detect_acoustic_guitar_percussion_and_bass_bleed
    from vocals_and_harmonies import VocalNoteTube, detect_parallel_duet_harmonies

    # 1. Sub-68 BPM quarter-time auto-doubling
    sr = 24050
    y_dummy = np.zeros(sr * 4, dtype=np.float32)
    beat_times_quarter = np.array([0.0, 1.32, 2.64, 3.96], dtype=np.float64)
    assert verify_half_time_via_snare(y_dummy, sr, beat_times_quarter, 45.4) is True

    # 2a. Correlated acoustic guitar body-slap & thumb-bass bleed
    slap_dir = tmp_path / "acoustic_slap"
    slap_dir.mkdir()
    dur = 4.0
    t_arr = np.linspace(0.0, dur, int(dur * sr), endpoint=False, dtype=np.float32)
    # Periodic 2 Hz pulse envelope
    env = np.exp(-12.0 * (np.mod(t_arr, 0.5))).astype(np.float32)
    y_gtr = (0.30 * env * (np.sin(2.0 * np.pi * 110.0 * t_arr) + 0.6 * np.sin(2.0 * np.pi * 220.0 * t_arr))).astype(np.float32)
    y_slap_drums = (0.16 * y_gtr).astype(np.float32)  # Low/mid body slap (< 5500 Hz), ~0.011 RMS
    y_thumb_bass = (0.08 * env * np.sin(2.0 * np.pi * 110.0 * t_arr)).astype(np.float32)  # Correlated thumb bass (~0.016 RMS < 0.035)
    sf.write(str(slap_dir / "guitar.wav"), y_gtr, sr)
    sf.write(str(slap_dir / "drums.wav"), y_slap_drums, sr)
    sf.write(str(slap_dir / "bass.wav"), y_thumb_bass, sr)

    bleed_res = detect_acoustic_guitar_percussion_and_bass_bleed(str(slap_dir))
    assert bleed_res["is_acoustic_slap_drums"] is True
    assert bleed_res["is_acoustic_thumb_bass"] is True

    # 2b. Real kit drums with prominent 5500-12000 Hz cymbal sizzle and high RMS
    kit_dir = tmp_path / "real_kit"
    kit_dir.mkdir()
    y_kit_drums = (0.12 * env * np.sin(2.0 * np.pi * 8000.0 * t_arr) + 0.15 * env * np.sin(2.0 * np.pi * 120.0 * t_arr)).astype(np.float32)
    sf.write(str(kit_dir / "guitar.wav"), y_gtr, sr)
    sf.write(str(kit_dir / "drums.wav"), y_kit_drums, sr)
    sf.write(str(kit_dir / "bass.wav"), 0.15 * np.sin(2.0 * np.pi * 65.0 * t_arr), sr)

    kit_res = detect_acoustic_guitar_percussion_and_bass_bleed(str(kit_dir))
    assert kit_res["is_acoustic_slap_drums"] is False
    assert kit_res["is_acoustic_thumb_bass"] is False

    # 3. Synthetic 2-voice parallel major-third (+4 semitones) duet
    sr_vox = 22050
    dur_vox = 3.0
    t_vox = np.linspace(0.0, dur_vox, int(dur_vox * sr_vox), endpoint=False, dtype=np.float32)
    f0 = float(librosa.midi_to_hz(60))  # C4 (MIDI 60)
    f_harm = float(f0 * (2.0 ** (4.0 / 12.0)))  # E4 (MIDI 64, +4 semitones)
    y_duet = (0.5 * np.sin(2.0 * np.pi * f0 * t_vox) + 0.35 * np.sin(2.0 * np.pi * f_harm * t_vox)).astype(np.float32)

    lead_tubes = [
        VocalNoteTube(
            start_sec=0.2,
            end_sec=0.8,
            midi_pitch=60,
            lyric="More",
            phrase_id=0,
            unpitched=False,
            start_tick=480,
            end_tick=960,
        ),
        VocalNoteTube(
            start_sec=1.0,
            end_sec=1.6,
            midi_pitch=60,
            lyric="than",
            phrase_id=0,
            unpitched=False,
            start_tick=1440,
            end_tick=1920,
        ),
        VocalNoteTube(
            start_sec=1.8,
            end_sec=2.5,
            midi_pitch=60,
            lyric="words",
            phrase_id=0,
            unpitched=False,
            start_tick=2400,
            end_tick=3120,
        ),
    ]
    duet_harm2 = detect_parallel_duet_harmonies(y_duet, lead_tubes, sr=sr_vox, hop_length=256)
    assert len(duet_harm2) == 3
    assert all(h.midi_pitch == 64 for h in duet_harm2)
    assert [h.lyric for h in duet_harm2] == ["More", "than", "words"]


def test_v5_2_3_sub_island_and_dp_vowel_peak_lyric_aligner():
    """Verify v5.2.3 Acoustic Sub-Island & Vowel-Peak Dynamic Aligner:
    1. A lyric line sung as two burst clusters separated by a 0.60s mid-line pause
       ('Say it to me, don't let me go') aligns the first cluster onto [1.0s, 1.8s]
       and the second cluster onto [2.4s, 3.2s], leaving the [1.82s, 2.38s] pause empty.
    2. Multi-syllable word internal boundary snapping in MelodicPitchExtractor.resolve_word_to_tubes
       snaps the syllable split onto the acoustic consonant RMS valley / vowel attack peak."""
    from vocals_and_harmonies import (
        LyricFormatter,
        MelodicPitchExtractor,
        _align_line_words_to_acoustic_window,
    )

    frame_sec = 256.0 / 22050.0  # ~11.61 ms per frame
    total_sec = 4.0
    n_frames = int(round(total_sec / frame_sec))
    rms_env = np.zeros(n_frames, dtype=np.float64)
    onset_env = np.zeros(n_frames, dtype=np.float64)

    # Cluster 1: 4 word vowel bursts in [1.00s, 1.75s]
    cluster1_peaks_sec = [1.02, 1.20, 1.38, 1.56]
    # Cluster 2: 4 word vowel bursts in [2.40s, 3.15s] (after a 0.65s pause in [1.75s, 2.40s])
    cluster2_peaks_sec = [2.42, 2.60, 2.78, 2.96]

    for pk_s in cluster1_peaks_sec + cluster2_peaks_sec:
        pk_f = int(round(pk_s / frame_sec))
        onset_env[max(0, pk_f - 1) : min(n_frames, pk_f + 2)] = [0.4, 1.0, 0.3]
        for f_i in range(max(0, pk_f - 1), min(n_frames, pk_f + 13)):
            dist = abs(f_i - pk_f)
            rms_env[f_i] = max(rms_env[f_i], 0.20 * np.exp(-0.18 * dist))

    formatter = LyricFormatter()
    line_text = "Say it to me don't let me go"
    aligned = _align_line_words_to_acoustic_window(
        line_text=line_text,
        win_start_sec=0.95,
        win_end_sec=3.35,
        phrase_id=0,
        onset_env=onset_env,
        frame_sec=frame_sec,
        formatter=formatter,
        rms_env=rms_env,
    )

    assert len(aligned) == 8
    first_half = aligned[:4]
    second_half = aligned[4:]

    # First 4 words must stay strictly inside the first sung cluster (<= 1.85s)
    assert all(w.start_sec >= 0.95 and w.end_sec <= 1.85 for w in first_half)
    # Last 4 words must start in the second sung cluster (>= 2.35s), leaving the 0.60s pause empty!
    assert all(w.start_sec >= 2.35 and w.end_sec <= 3.35 for w in second_half)
    # Gap between the two half-line clusters must be >= 0.50s (never linearly bridged)
    assert (second_half[0].start_sec - first_half[-1].end_sec) >= 0.50

    # 2. Verify multi-syllable boundary snapping in resolve_word_to_tubes
    extractor = MelodicPitchExtractor(sr=22050, hop_length=256)
    f0_hz = np.full(n_frames, 261.63, dtype=np.float64)  # C4
    voiced_probs = np.full(n_frames, 0.95, dtype=np.float64)
    flatness = np.full(n_frames, 0.02, dtype=np.float64)

    # Create a 2-syllable word 'ba-by' in [1.00s, 1.50s] where the consonant dip happens at 1.18s
    w_rms = np.full(n_frames, 0.15, dtype=np.float64)
    dip_f = int(round(1.18 / frame_sec))
    w_rms[dip_f - 1 : dip_f + 2] = 0.01  # Sharp consonant RMS valley at 1.18s
    w_rms[dip_f + 2 : dip_f + 6] = 0.25  # Second syllable vowel onset immediately after

    tubes = extractor.resolve_word_to_tubes(
        word_text="baby",
        syllables=["ba-", "by"],
        word_start_sec=1.00,
        word_end_sec=1.50,
        f0_hz=f0_hz,
        voiced_probs=voiced_probs,
        flatness=flatness,
        rms_env=w_rms,
        phrase_id=0,
    )
    assert len(tubes) == 2
    # Second syllable should snap to the consonant dip / vowel onset around 1.18s (±0.03s) rather than 1.25s midpoint
    assert abs(tubes[1].start_sec - 1.18) <= 0.035


def test_v5_3_green_light_guardrails():
    """Verify v5.3 Green-Light Playability & Engine Guardrails:
    1. RB3 Pitched-to-Talkie 120-tick MIDI 105 phrase buffer (while keeping phrases >= 480 ticks)
       and Static HUD '%' range divider on >= 26-semitone phrase jumps.
    2. 5-lane whammy sustain threshold aligned to 100 BPM (< 100 BPM = 240 ticks, >= 100 BPM = 360 ticks).
    3. Drum Roll Lane (126/127) +15-tick tail offset with velocity in 41..50.
    4. 12-measure Endgame Unison cutoff & 8-measure Solo OD cutoff on >= 20-measure scores."""
    from vocals_and_harmonies import VocalNoteTube, build_phrase_markers_and_overdrive
    from guitar_and_bass import get_tempo_sustain_params
    from tempo_and_drums import build_dynamic_conductor, generate_drum_roll_lanes
    from package_song import build_drum_fills_events_and_beat
    from auditor import compute_carv_scorecard

    # 1a. Pitched-to-Talkie 120-tick MIDI 105 phrase buffer & >= 26-semitone '%' range divider
    tubes_vox = [
        VocalNoteTube(
            start_sec=3.0,
            end_sec=3.5,
            midi_pitch=48,  # C3
            lyric="Sing",
            phrase_id=0,
            unpitched=False,
            start_tick=2880,
            end_tick=3360,
        ),
        VocalNoteTube(
            start_sec=4.0,
            end_sec=4.5,
            midi_pitch=76,  # E5 (+28 semitones jump -> triggers '%')
            lyric="High",
            phrase_id=1,
            unpitched=False,
            start_tick=3900,
            end_tick=4380,
        ),
        VocalNoteTube(
            start_sec=4.6,
            end_sec=5.1,
            midi_pitch=60,
            lyric="Shout#",
            phrase_id=2,
            unpitched=True,
            start_tick=4500,
            end_tick=4980,
        ),
    ]
    spans = build_phrase_markers_and_overdrive(tubes_vox, max_end_tick=9600)
    assert len(spans) == 3
    # Phrase 0 -> Phrase 1 jumps +28 semitones, so Phrase 0's final note gets '%'
    assert tubes_vox[0].lyric == "Sing%"
    # Phrase 1 (pitched) -> Phrase 2 (talkie 'Shout#') must have >= 120-tick MIDI 105 gap and both >= 480 ticks
    assert (spans[2].start_tick - spans[1].end_tick) >= 120
    assert all((sp.end_tick - sp.start_tick) >= 480 for sp in spans)

    # 2. 5-Lane Whammy Sustain Threshold at 100 BPM
    assert get_tempo_sustain_params(65.0) == (240, 60)
    assert get_tempo_sustain_params(92.5) == (240, 120)
    assert get_tempo_sustain_params(100.0) == (360, 120)
    assert get_tempo_sustain_params(140.0) == (360, 120)
    assert get_tempo_sustain_params(175.0) == (600, 240)

    # 3. Drum Roll Lane (126) -15-tick tail offset before last hit with velocity in 41..50
    roll_notes = [
        pt.NoteEvent(t=1920 + i * 120, n=pt.Pitch(97), L=60, v=100, tk=3, ch=10)
        for i in range(8)
    ]
    rolls = generate_drum_roll_lanes(roll_notes, max_tick=9600, tk=3, ch=10)
    assert len(rolls) == 1
    last_hit_start = 1920 + 7 * 120
    assert int(rolls[0].t) == 1920
    assert int(rolls[0].t + rolls[0].L) == last_hit_start - 15
    assert 41 <= int(rolls[0].v) <= 50

    # 4. 12-measure Unison OD cutoff & 8-measure Solo OD cutoff on a 24-measure score
    total_bars = 24
    beat_ticks = np.arange(0, total_bars * 4 + 1, dtype=np.int64) * 480
    beat_times = beat_ticks.astype(np.float64) / 480.0 * 0.5  # 120 BPM
    t0 = build_dynamic_conductor(
        beat_times,
        120.0,
        song_title="v5.3 Guardrail Test",
        track_headers=[("PART GUITAR", 1, 1), ("PART BASS", 2, 2)],
    )
    gtr_evs = [
        pt.MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1, dt=0),
        pt.NoteEvent(t=3 * 1920, n=pt.Pitch(96), L=60, v=100, tk=1, ch=1),
        # Safe Unison at Measure 6 (< 24 - 12 = 12) -> KEPT
        pt.NoteEvent(t=6 * 1920, n=pt.Pitch(116), L=1920, v=100, tk=1, ch=1),
        # Late Unison at Measure 14 (>= 24 - 12 = 12) -> STRIPPED
        pt.NoteEvent(t=14 * 1920, n=pt.Pitch(116), L=1920, v=100, tk=1, ch=1),
        # Late Solo OD at Measure 18 (>= 24 - 8 = 16) -> STRIPPED
        pt.NoteEvent(t=18 * 1920, n=pt.Pitch(116), L=1920, v=100, tk=1, ch=1),
    ]
    bass_evs = [
        pt.MetaEvent(0, pt.M_TRACKNAME, "PART BASS", tk=2, dt=0),
        pt.NoteEvent(t=3 * 1920, n=pt.Pitch(96), L=60, v=100, tk=2, ch=2),
        # Safe Unison partner at Measure 6 -> KEPT
        pt.NoteEvent(t=6 * 1920, n=pt.Pitch(116), L=1920, v=100, tk=2, ch=2),
        # Late Unison partner at Measure 14 -> STRIPPED
        pt.NoteEvent(t=14 * 1920, n=pt.Pitch(116), L=1920, v=100, tk=2, ch=2),
        # Safe Solo OD at Measure 13 (< 24 - 8 = 16, solo only) -> KEPT
        pt.NoteEvent(t=13 * 1920, n=pt.Pitch(116), L=1920, v=100, tk=2, ch=2),
    ]
    end_t = int(beat_ticks[-1])
    base_score = t0 & pt.EventList(gtr_evs, duration=end_t) & pt.EventList(bass_evs, duration=end_t)
    packaged_score, _ = build_drum_fills_events_and_beat(
        base_score, beat_times, beat_ticks, stem_dir=None, global_bpm=120.0
    )
    od_ticks_by_tk = {}
    for ev in packaged_score.stream():
        if isinstance(ev, pt.NoteEvent) and int(ev.n) == 116:
            od_ticks_by_tk.setdefault(int(ev.tk), []).append(int(ev.t) // 1920)

    assert od_ticks_by_tk.get(1) == [6]
    assert od_ticks_by_tk.get(2) == [6, 13]
    card = compute_carv_scorecard(packaged_score)
    assert card["endgame_od_violations"] == 0
    assert card["all_ok"] is True

    # 5. MMS_FA CTC Forced Alignment of multi-syllable words ('You have stolen my heart')
    from vocals_and_harmonies import LyricFormatter, _align_line_words_with_ctc

    fmt = LyricFormatter()
    assert fmt.clean_and_syllabify_word("stolen") == ["sto-", "len"]
    char_dict = {
        "-": 0,
        "y": 1,
        "o": 2,
        "u": 3,
        "h": 4,
        "a": 5,
        "v": 6,
        "e": 7,
        "s": 8,
        "t": 9,
        "l": 10,
        "n": 11,
        "m": 12,
        "r": 13,
    }
    # 500 CTC frames (10.0s at 20ms/frame): spike each syllable's characters at known timestamps
    ctc_em = np.full((500, 14), -10.0, dtype=np.float32)
    ctc_em[:, 0] = -0.05  # Default blank '-'
    syl_targets = [
        ("you", 50),    # 1.00s
        ("have", 90),   # 1.80s
        ("sto", 130),   # 2.60s
        ("len", 175),   # 3.50s
        ("my", 220),    # 4.40s
        ("heart", 265), # 5.30s
    ]
    for s_chars, f_start in syl_targets:
        for idx_c, ch in enumerate(s_chars):
            f_pos = f_start + idx_c * 2
            ctc_em[f_pos, :] = -10.0
            ctc_em[f_pos, char_dict[ch]] = -0.01

    ctc_words = _align_line_words_with_ctc(
        line_text="You have stolen my heart",
        win_start_sec=0.0,
        win_end_sec=8.0,
        phrase_id=0,
        ctc_emissions=ctc_em,
        char_dict=char_dict,
        rms_env=None,
        frame_sec=256.0 / 22050.0,
        formatter=fmt,
    )
    assert ctc_words is not None and len(ctc_words) == 5
    stolen_w = ctc_words[2]
    assert stolen_w.text == "stolen"
    assert stolen_w.syllable_spans is not None and len(stolen_w.syllable_spans) == 2
    assert abs(stolen_w.syllable_spans[0][1] - 2.60) <= 0.04  # 'sto-' starts at 2.60s
    assert abs(stolen_w.syllable_spans[1][1] - 3.50) <= 0.04  # 'len' starts at 3.50s


def test_v5_3_1_universal_lead_in_pad_and_lrc_shift(tmp_path):
    """Verify v5.3.1 Universal Multiplatform Lead-In Normalizer:
    - Audio starting at 0.10s is padded by +2.60s to 2.70s once (never double-padded on repeat calls)
    - Writes `<stem_dir>/.lead_in_pad_sec`
    - Shifts `.lrc` line and section timestamps by `+2.60s` so lyrics remain locked to the padded audio."""
    import soundfile as sf
    from autocharter import ensure_universal_lead_in_pad
    from vocals_and_harmonies import LyricFormatter, parse_and_align_lyrics_file

    sr = 22050
    orig_dur = 8.0
    t = np.arange(int(sr * orig_dur), dtype=np.float32) / float(sr)
    y = np.zeros_like(t)
    # Audio burst starts at 0.10s
    mask = t >= 0.10
    y[mask] = (0.35 * np.sin(2.0 * np.pi * 220.0 * t[mask])).astype(np.float32)

    stem_dir = tmp_path / "stems_pad"
    stem_dir.mkdir()
    mix_wav = tmp_path / "mix_pad.wav"
    sf.write(str(mix_wav), np.column_stack([y, y]), sr, subtype="PCM_16")
    for s_name in ("drums.wav", "bass.wav", "guitar.wav", "piano.wav", "vocals.wav", "other.wav"):
        sf.write(str(stem_dir / s_name), np.column_stack([y, y]), sr, subtype="PCM_16")

    pad1 = ensure_universal_lead_in_pad(str(stem_dir), str(mix_wav), target_start_sec=2.70)
    assert abs(pad1 - 2.60) <= 0.03
    assert (stem_dir / ".lead_in_pad_sec").is_file()
    info_padded = sf.info(str(stem_dir / "vocals.wav"))
    assert abs(info_padded.duration - (orig_dur + pad1)) <= 0.02

    # Second call must read `.lead_in_pad_sec` and never double-pad
    pad2 = ensure_universal_lead_in_pad(str(stem_dir), str(mix_wav), target_start_sec=2.70)
    assert pad2 == pad1
    assert abs(sf.info(str(stem_dir / "vocals.wav")).duration - info_padded.duration) <= 1e-4

    # Verify parse_and_align_lyrics_file shifts .lrc timestamps by +pad1 (+2.60s)
    lrc_path = stem_dir / "lyrics.lrc"
    lrc_path.write_text(
        "[00:01.00] [Verse 1]\n"
        "[00:01.00] Hello world\n",
        encoding="utf-8",
    )
    y_padded_vox, _ = sf.read(str(stem_dir / "vocals.wav"), always_2d=True, dtype="float32")
    y_mono = np.mean(y_padded_vox, axis=1)
    bundle = parse_and_align_lyrics_file(
        str(lrc_path),
        y_mono,
        [(3.60, 6.00)],
        LyricFormatter(),
        sr=sr,
        stem_dir=str(stem_dir),
    )
    assert bundle is not None
    assert len(bundle.section_markers) == 1
    assert abs(bundle.section_markers[0][0] - (1.00 + pad1)) <= 0.03
    assert len(bundle.lead_words) == 2
    assert abs(bundle.lead_words[0].start_sec - (1.00 + pad1)) <= 0.15


def test_v5_3_2_keys_cqt_arbitrage_and_full_tail_pad(tmp_path):
    """
    Verify v5.3.2 fixes:
    1) Read-only CQT-domain upper-register `other.wav` (>= 260 Hz) arbitrage + 4s sliding local
       onset ceiling in `extract_playable_keys_cqt` still detects -12 dB post-0:16 chords after a
       loud 0:03-0:16 piano intro even with overlapping `C_gtr`, without hallucinating notes in rests.
    2) `ensure_universal_lead_in_pad` / `_ensure_padded_mix_wav` produces `<stem_dir>/mix_padded.wav`
       matching `drums.wav` to the exact final sample (`min(len(y_stem), len(y_mix)) == len(y_stem)`)
       and `extract_beat_grid` extends `beat_times[-1] >= full_stem_duration_sec + 1.0`.
    """
    import soundfile as sf
    from autocharter import ensure_stems_and_mix, ensure_universal_lead_in_pad
    from keys_and_synths import extract_playable_keys_cqt, make_tempo_interpolators

    # --- Part A: Loud 0:03-0:16 intro followed by -12 dB post-0:16 chords + C_gtr overlap ---
    sr = 22050
    dur_sec = 36.0
    n_samples = int(sr * dur_sec)
    t_arr = np.arange(n_samples, dtype=np.float64) / float(sr)
    beat_times = np.arange(0.0, dur_sec + 1.5, 0.5, dtype=np.float64)  # 120 BPM
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480

    y_piano = np.zeros(n_samples, dtype=np.float32)
    y_other = np.zeros(n_samples, dtype=np.float32)
    y_guitar = np.zeros(n_samples, dtype=np.float32)

    def _add_chord_hit(buf: np.ndarray, t0: float, hold: float, freqs: list[float], amp: float):
        i0 = int(round(t0 * sr))
        i1 = min(n_samples, int(round((t0 + hold) * sr)))
        if i1 <= i0 + 16:
            return
        local_t = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        env = np.minimum(1.0, local_t / 0.008) * np.exp(-2.2 * local_t)
        sig = np.zeros_like(local_t)
        for f_hz in freqs:
            sig += np.sin(2.0 * np.pi * f_hz * local_t) + 0.35 * np.sin(4.0 * np.pi * f_hz * local_t)
        sig /= max(1, len(freqs))
        buf[i0:i1] += (amp * env * sig).astype(np.float32)

    # Loud solo piano intro (3.0s - 15.5s, 0 dB = 0.50 amp)
    intro_chords = [
        [261.63, 329.63, 392.00],  # C4 major
        [293.66, 369.99, 440.00],  # D4 major
        [329.63, 392.00, 493.88],  # E4 minor
        [349.23, 440.00, 523.25],  # F4 major
    ]
    for idx_hit, h_sec in enumerate(np.arange(3.0, 15.6, 1.0)):
        _add_chord_hit(y_piano, float(h_sec), 0.75, intro_chords[idx_hit % 4], amp=0.50)

    # Post-0:16 band arrangement (17.0s - 30.5s): -12 dB (0.25x = 0.125 amp) upper-register
    # keyboard chords (>= 260 Hz) routed into `other.wav` + residual -18 dB in `piano.wav`,
    # with overlapping mid-register rhythm guitar in `guitar.wav`.
    verse_keys_chords = [
        [523.25, 659.25, 783.99],  # C5 major
        [587.33, 739.99, 880.00],  # D5 major
        [440.00, 523.25, 659.25],  # A4 minor
        [392.00, 493.88, 587.33],  # G4 major
    ]
    gtr_chords = [
        [130.81, 196.00, 261.63],  # C3 power chord
        [146.83, 220.00, 293.66],  # D3 power chord
    ]
    for idx_hit, h_sec in enumerate(np.arange(17.0, 30.6, 1.0)):
        kc = verse_keys_chords[idx_hit % 4]
        _add_chord_hit(y_other, float(h_sec), 0.70, kc, amp=0.125)
        _add_chord_hit(y_piano, float(h_sec), 0.70, kc, amp=0.055)
        _add_chord_hit(y_guitar, float(h_sec), 0.45, gtr_chords[idx_hit % 2], amp=0.14)

    # 31.5s - 36.0s is pure rest (silence)
    time_to_tick_fn, tick_to_bpm_fn = make_tempo_interpolators(beat_times, beat_ticks, global_bpm=120.0)
    events = extract_playable_keys_cqt(
        y_piano,
        sr,
        time_to_tick_fn,
        tick_to_bpm_fn,
        y_guitar=y_guitar,
        y_other=y_other,
    )
    event_secs = [float(np.interp(ev.tick_start, beat_ticks, beat_times)) for ev in events]
    intro_events = [s for s in event_secs if 2.8 <= s <= 16.2]
    post16_events = [s for s in event_secs if 16.8 <= s <= 31.2]
    rest_events = [s for s in event_secs if s >= 32.5]

    assert len(intro_events) >= 8, f"Expected intro piano events, got {len(intro_events)}"
    assert len(post16_events) >= 8, (
        f"Expected -12 dB post-0:16 keyboard chords to be recovered via CQT arbitrage + local ceiling, got {len(post16_events)}"
    )
    assert len(rest_events) == 0, f"Expected 0 hallucinated notes in trailing rest, got {rest_events}"

    # --- Part B: Full tail duration preservation after `ensure_universal_lead_in_pad` ---
    orig_dur = 10.0
    n_orig = int(sr * orig_dur)
    t_orig = np.arange(n_orig, dtype=np.float32) / float(sr)
    # Audio active from 0.20s right up to 9.95s (including distinct tail marker in last 1.0s)
    y_stem_sig = np.zeros(n_orig, dtype=np.float32)
    act = (t_orig >= 0.20) & (t_orig <= 9.95)
    y_stem_sig[act] = (0.30 * np.sin(2.0 * np.pi * 220.0 * t_orig[act])).astype(np.float32)

    stem_dir = tmp_path / "stems_tail"
    stem_dir.mkdir()
    for s_name in ("drums.wav", "bass.wav", "guitar.wav", "piano.wav", "vocals.wav", "other.wav"):
        sf.write(str(stem_dir / s_name), np.column_stack([y_stem_sig, y_stem_sig]), sr, subtype="PCM_16")

    # Simulate an unpadded / slightly shorter source mix path (or non-WAV path where direct sf.write fails)
    short_mix_wav = tmp_path / "unpadded_short_mix.mp3"  # intentionally non-existing/non-WAV path
    pad_sec = ensure_universal_lead_in_pad(str(stem_dir), str(short_mix_wav), target_start_sec=2.70)
    assert abs(pad_sec - 2.50) <= 0.04

    mix_padded_path = stem_dir / "mix_padded.wav"
    assert mix_padded_path.is_file(), "Expected `<stem_dir>/mix_padded.wav` to be generated"

    y_drums_pad, _ = sf.read(str(stem_dir / "drums.wav"), always_2d=True, dtype="float32")
    y_mix_pad, _ = sf.read(str(mix_padded_path), always_2d=True, dtype="float32")
    assert len(y_mix_pad) == len(y_drums_pad), "Padded mix and padded stems must match to the exact final sample"
    assert abs((len(y_mix_pad) / float(sr)) - (orig_dur + pad_sec)) <= 0.02

    # `min(len(y_stem), len(y_mix))` must preserve 100% of the tail (including the last `pad_sec` seconds!)
    min_len = min(len(y_drums_pad), len(y_mix_pad))
    tail_rms = float(np.sqrt(np.mean(y_mix_pad[min_len - int(0.8 * sr) : min_len - int(0.1 * sr)] ** 2)))
    assert tail_rms > 0.10, f"Expected full tail signal preserved in final second of mix_padded.wav, got rms={tail_rms}"

    # Verify `ensure_stems_and_mix` routes `mix_wav` to `mix_padded.wav` and `extract_beat_grid` covers `full_dur + 1.0s`
    _, resolved_mix_wav = ensure_stems_and_mix(
        {"id": "stems_tail", "stem_dir": str(stem_dir), "audio_path": ""},
        stem_mode="6s",
        reseparate=False,
    )
    assert os.path.abspath(resolved_mix_wav) == os.path.abspath(str(mix_padded_path))

    grid_out = str(tmp_path / "tail_grid.npz")
    bt_out, _, _ = extract_beat_grid(
        np.mean(y_drums_pad, axis=1),
        sr,
        grid_out=grid_out,
        stem_dir=str(stem_dir),
        mix_wav=resolved_mix_wav,
    )
    full_padded_dur = float(len(y_drums_pad)) / float(sr)
    assert float(bt_out[-1]) >= full_padded_dur + 1.0 - 1e-3, (
        f"Expected beat_times[-1] ({bt_out[-1]:.3f}s) >= full_padded_dur + 1.0s ({full_padded_dur + 1.0:.3f}s)"
    )


def test_v5_3_2_history_archive_and_playtest_input_dir(tmp_path, monkeypatch):
    """
    Verify v5.3.2 workflow upgrades:
    1) Non-benchmark `--input-dir` / `--chart-queue` discovery (`only_in_test_dir=True, benchmark_mode=False`)
       discovers root & album-subfolder songs strictly inside the target folder WITHOUT `B01-` prefixes.
    2) `record_audit_benchmark(..., playtest_mode=True)` writes to `playtest_scorecards/` and
       `PLAYTEST_SONGS.md` without modifying `SCOREBOARD.md`.
    3) `archive_benchmark_snapshot` saves `SCOREBOARD.md` + `scorecards/*.txt` into `benchmarks/history/`
       and appends a chronological summary table to `SCOREBOARD_HISTORY.md`.
    """
    import autocharter as ac

    # 1. Non-benchmark playtest discovery vs benchmark discovery
    playtest_dir = tmp_path / "Songs to Chart"
    playtest_dir.mkdir()
    (playtest_dir / "01 - Permanent.mp3").write_bytes(b"fake_mp3_1")
    album_sub = playtest_dir / "The Oh Hellos" / "Dear Wormwood"
    album_sub.mkdir(parents=True)
    (album_sub / "11 - Dear Wormwood.mp3").write_bytes(b"fake_mp3_2")

    fake_demucs = tmp_path / "stems_demucs_6s"
    unrelated_stem = fake_demucs / "99 - Unrelated Cached Stem"
    unrelated_stem.mkdir(parents=True)
    (unrelated_stem / "drums.wav").write_bytes(b"fake_wav")

    pt_songs = ac.discover_songs(
        test_songs_dir=str(playtest_dir),
        demucs_6s_dir=str(fake_demucs),
        only_in_test_dir=True,
        benchmark_mode=False,
    )
    assert [s["id"] for s in pt_songs] == ["01 - Permanent", "11 - Dear Wormwood"]
    for s in pt_songs:
        assert "bench_idx" not in s
        assert "bench_prefix" not in s
        assert s.get("album_dir")

    bench_songs = ac.discover_songs(
        test_songs_dir=str(playtest_dir),
        demucs_6s_dir=str(fake_demucs),
        only_in_test_dir=True,
        benchmark_mode=True,
    )
    assert [s["bench_prefix"] for s in bench_songs] == ["B2.0 01 - ", "B2.0 02 - "]

    # 2. Isolated playtest scorecards vs official SCOREBOARD.md + history archiving
    fake_bench_root = tmp_path / "benchmarks"
    fake_sc_dir = fake_bench_root / "scorecards"
    fake_pt_sc_dir = fake_bench_root / "playtest_scorecards"
    fake_hist_dir = fake_bench_root / "history"
    fake_hist_md = fake_bench_root / "SCOREBOARD_HISTORY.md"
    fake_pt_md = fake_bench_root / "PLAYTEST_SONGS.md"
    fake_out_root = tmp_path / "Output"
    fake_sc_dir.mkdir(parents=True)
    fake_out_root.mkdir(parents=True)

    monkeypatch.setattr(ac, "BENCHMARKS_DIR", str(fake_bench_root))
    monkeypatch.setattr(ac, "SCORECARDS_DIR", str(fake_sc_dir))
    monkeypatch.setattr(ac, "PLAYTEST_SCORECARDS_DIR", str(fake_pt_sc_dir))
    monkeypatch.setattr(ac, "PLAYTEST_SONGS_MD", str(fake_pt_md))
    monkeypatch.setattr(ac, "HISTORY_DIR", str(fake_hist_dir))
    monkeypatch.setattr(ac, "SCOREBOARD_HISTORY_MD", str(fake_hist_md))
    monkeypatch.setattr(ac, "OUTPUT_ROOT", str(fake_out_root))

    official_sb = fake_bench_root / "SCOREBOARD.md"
    official_sb.write_text(
        "# Official Scoreboard\n\n| Song | Status |\n| :--- | :---: |\n| **B01- 01 - Agape** | **PASS** |\n",
        encoding="utf-8",
    )
    (fake_sc_dir / "B01- 01 - Agape.txt").write_text("Global BPM: 112.0\nAudit passed.\n", encoding="utf-8")

    pt_out_dir = fake_out_root / "01 - Permanent"
    pt_out_dir.mkdir()
    ac.record_audit_benchmark(
        song_id="01 - Permanent",
        genre_key="indie_rock",
        global_bpm=124.0,
        timestamp_str="2026-10-27 21:00",
        final_tag="v5.3.2",
        out_dir=str(pt_out_dir),
        stage3_stdout="Loaded beat anchors | Global BPM: 124.00 | Genre Preset: indie_rock | AI Mode: False",
        audit_stdout="PART GUITAR | Expert | 200 | 250 |\ntransition_familiarity: 0.9900\nAudit passed.",
        gem_counts={"Expert": 250, "Hard": 200, "Medium": 150, "Easy": 100},
        stage4_stdout="Source=Tier 1 (.lrc)",
        bench_prefix="",
        playtest_mode=True,
    )

    assert (fake_pt_sc_dir / "01 - Permanent.txt").is_file()
    assert fake_pt_md.is_file()
    assert "**01 - Permanent**" in fake_pt_md.read_text(encoding="utf-8")
    # Official SCOREBOARD.md and official scorecards/ must remain completely untouched
    assert "01 - Permanent" not in official_sb.read_text(encoding="utf-8")
    assert not (fake_sc_dir / "01 - Permanent.txt").exists()

    # 3. Archive benchmark snapshot & append to SCOREBOARD_HISTORY.md
    snap_dir = ac.archive_benchmark_snapshot(tag="v5.3.2_unit_test", append_to_history_md=True)
    assert snap_dir is not None and os.path.isdir(snap_dir)
    assert os.path.isfile(os.path.join(snap_dir, "SCOREBOARD.md"))
    assert os.path.isfile(os.path.join(snap_dir, "scorecards", "B01- 01 - Agape.txt"))
    assert fake_hist_md.is_file()
    assert "v5.3.2_unit_test" in fake_hist_md.read_text(encoding="utf-8")

    # 4. CLI flags parse cleanly
    monkeypatch.setattr(
        "sys.argv",
        ["autocharter.py", "--chart-queue", "--audit", "--tag", "v5.3.2"],
    )
    parsed_args = ac.parse_args()
    assert parsed_args.chart_queue is True
    assert parsed_args.audit is True
    assert parsed_args.tag == "v5.3.2"

    # 5. Regression guard: `_align_line_words_to_acoustic_window` with L_isl < 4 frames and K >= 2 words
    from vocals_and_harmonies import LyricFormatter, _align_line_words_to_acoustic_window

    tiny_onset = np.ones(10, dtype=np.float32) * 0.5
    tiny_rms = np.ones(10, dtype=np.float32) * 0.1
    short_words = _align_line_words_to_acoustic_window(
        line_text="water bridges",
        win_start_sec=0.01,
        win_end_sec=0.03,  # < 4 frames (~2 frames at 11.6ms/frame) with K > 1 syllables
        onset_env=tiny_onset,
        frame_sec=512.0 / 44100.0,
        phrase_id=1,
        formatter=LyricFormatter(),
        rms_env=tiny_rms,
    )
    assert len(short_words) >= 2
    assert short_words[1].start_sec > short_words[0].start_sec


def test_v5_4_green_tier_bass_upgrades():
    """Verify v5.4 Green-Tier PART BASS & Cross-Stem Arbitration upgrades:
      1. Smooth bass target_nps curve (crest_factor ~ 2.0 yields target_nps >= 1.85 instead of 1.05).
      2. Legato bass pitch-shift detection & CQT pitch re-sampling on pocket re-plucks.
      3. Ignore Gap register reset + 1-semitone bass lane movement (0 same-lane repeats on +/-1 or +/-2
         semitone steps) and turnaround bar exemption + 1-2 semitone preservation in enforce_riff_consistency.
      4. 2-measure Guitar-2 crossover routing (with weak ghost-note stripping) and Low Synth-Bass recovery
         + PART KEYS < MIDI 55 de-duplication.
    """
    import librosa
    from guitar_and_bass import (
        auto_calibrate_onsets,
        detect_legato_bass_pitch_shifts,
        apply_bass_pocket_and_crescendo_subdivision,
        enforce_riff_consistency,
        build_5lane_track,
        route_bass_secondary_guitar,
        recover_low_synth_bass_notes,
        HOP_LENGTH,
    )
    from keys_and_synths import extract_playable_keys_cqt, make_tempo_interpolators

    sr = 22050
    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5  # 120 BPM (480 ticks = 0.5s)
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480

    # --- 1. Smooth Bass Target NPS Calibration (v5.4.2 authentic pocket range 1.15..1.65 NPS, <= 0.85 * guitar_target_nps) ---
    n_env_frames = int(round(20.0 * sr / HOP_LENGTH))
    rng = np.random.default_rng(54)
    onset_env_warm = np.full(n_env_frames, 0.50, dtype=np.float64)
    for pulse_f in range(20, n_env_frames - 10, 16):
        onset_env_warm[pulse_f] = 1.15
        onset_env_warm[pulse_f + 1] = 1.12
    onset_env_warm += rng.uniform(0.0, 0.02, size=n_env_frames)
    rms_warm = np.full(n_env_frames, 0.18, dtype=np.float64)

    _, _, bass_prof = auto_calibrate_onsets(
        onset_env=onset_env_warm,
        sr=sr,
        hop_length=HOP_LENGTH,
        beat_times=beat_times[:41],
        role="bass",
        intensity="standard",
        wait=3,
        rms=rms_warm,
        sub_rms_180=rms_warm,
        guitar_target_nps=2.30,
    )
    assert 1.80 <= bass_prof["crest_factor"] <= 2.35, f"Unexpected synthetic crest: {bass_prof['crest_factor']}"
    assert 1.15 <= bass_prof["target_nps"] <= 1.65, (
        f"Expected v5.4.2 pocket bass target_nps in [1.15, 1.65] at crest={bass_prof['crest_factor']:.2f}, got {bass_prof['target_nps']}"
    )
    assert bass_prof["target_nps"] <= 0.85 * 2.30 + 1e-6
    assert bass_prof["min_nps"] == pytest.approx(1.00)

    # --- 2a. Legato Bass Pitch-Shift Detection (>= 2 semitones, >= 180 ms / >= 8 frames, >= 240-tick clearance) ---
    n_cqt_f = int(round(12.0 * sr / HOP_LENGTH))
    cqt_leg = np.full((47, n_cqt_f), 0.02, dtype=np.float64)  # midi_min=28 (E1), 35 fund + 12 harmonic bins
    rms_leg = np.full(n_cqt_f, 0.30, dtype=np.float64)
    # Start note at t = 4.0s (tick 3840) on A1 (MIDI 33 = bin 5), then >= 2-semitone legato shifts at 4.5s (B1 = bin 7) and 5.0s (D2 = bin 10)
    f_4s = int(round(4.0 * sr / HOP_LENGTH))
    f_45s = int(round(4.5 * sr / HOP_LENGTH))
    f_50s = int(round(5.0 * sr / HOP_LENGTH))
    f_55s = int(round(5.5 * sr / HOP_LENGTH))
    cqt_leg[5, f_4s:f_45s] = 1.0
    cqt_leg[5 + 12, f_4s:f_45s] = 0.65
    cqt_leg[7, f_45s:f_50s] = 0.95
    cqt_leg[7 + 12, f_45s:f_50s] = 0.60
    cqt_leg[10, f_50s:f_55s] = 0.92
    cqt_leg[10 + 12, f_50s:f_55s] = 0.58

    leg_shifts = detect_legato_bass_pitch_shifts(
        cqt_mag=cqt_leg,
        rms_sub=rms_leg,
        midi_min=28,
        n_fund_bins=35,
        f_start=f_4s,
        f_end=f_55s,
        cur_bin=5,
        peak_rms=0.32,
        q_tick_start=3840,
        tick_rel_raw=5280.0,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        next_onset_tick=5760,
    )
    leg_pitches = [ev["pitches"][0] for ev in leg_shifts]
    assert 35 in leg_pitches and 38 in leg_pitches, f"Expected legato shifts to MIDI 35 and 38, got {leg_pitches}"
    assert all(int(ev["tick"]) % 120 == 0 for ev in leg_shifts)

    # --- 2b. CQT Pitch Re-Sampling on Pocket Sustain Re-Plucks ---
    pluck_val = np.full(n_cqt_f, 1.05, dtype=np.float64)
    cqt_pocket = np.full((47, n_cqt_f), 0.02, dtype=np.float64)
    # Bar 2 sustain (ticks 3840..5760): pitch shifts across beats 33 -> 35 -> 36 -> 38
    slot_pitches_expected = [(3840, 33), (4320, 35), (4800, 36), (5280, 38)]
    for idx_sp, (tk_s, mp) in enumerate(slot_pitches_expected):
        t_s0 = (tk_s / 480.0) * 0.5
        t_s1 = ((tk_s + 480) / 480.0) * 0.5
        fs0 = int(round(t_s0 * sr / HOP_LENGTH))
        fs1 = min(n_cqt_f, int(round(t_s1 * sr / HOP_LENGTH)))
        b_i = mp - 28
        cqt_pocket[b_i, fs0:fs1] = 1.0
        cqt_pocket[b_i + 12, fs0:fs1] = 0.65
        if idx_sp > 0:
            pluck_val[max(0, fs0 - 1) : min(n_cqt_f, fs0 + 2)] = 1.42

    pocket_in = [
        {"tick": 3840, "tick_raw": 3840.0, "pitches": [33], "raw_dur": 1920, "attack_rms": 0.30, "sub_rms": 0.30}
    ]
    pocket_out, pocket_stats = apply_bass_pocket_and_crescendo_subdivision(
        pocket_in,
        arc_info=None,
        kick_ticks=[4320, 4800, 5280],
        rms_sub=rms_leg,
        pluck_valley_ratio=pluck_val,
        cqt_mag=cqt_pocket,
        midi_min=28,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        ticks_per_beat=480,
    )
    assert pocket_stats["pocket_replucks"] == 3
    out_pitches = [ev["pitches"][0] for ev in sorted(pocket_out, key=lambda e: int(e["tick"]))]
    assert out_pitches == [33, 35, 36, 38], f"Expected CQT-resampled pocket pitches [33, 35, 36, 38], got {out_pitches}"

    # --- 3. Riff Consistency 1-2 Semitone Preservation, Turnaround Exemption & Ignore-Gap Anti-Spam ---
    # 4 repeats of a 1-bar bass riff (bars 2, 3, 4, 5):
    # - Bar 3 has a real +1 semitone chromatic passing note (41 instead of 40) that MUST NOT be flattened to 40
    # - Bar 5 (4th bar of the 1-bar cluster) is a 6-note bass turnaround fill that MUST be exempted from locked_lane
    riff_notes = []
    for bar_i in (2, 3, 4):
        b0 = bar_i * 1920
        passing_p = 41 if bar_i == 3 else 40
        riff_notes.extend([
            {"tick": b0 + 0, "pitches": [40], "raw_dur": 240, "attack_rms": 0.9},
            {"tick": b0 + 480, "pitches": [passing_p], "raw_dur": 240, "attack_rms": 0.9},
            {"tick": b0 + 960, "pitches": [43], "raw_dur": 240, "attack_rms": 0.9},
            {"tick": b0 + 1440, "pitches": [45], "raw_dur": 240, "attack_rms": 0.9},
        ])
    b5 = 5 * 1920
    turnaround_pitches = [40, 42, 43, 45, 47, 48]
    for step_t, tp in enumerate(turnaround_pitches):
        riff_notes.append({"tick": b5 + step_t * 240, "pitches": [tp], "raw_dur": 180, "attack_rms": 0.92})

    # Add >= 480-tick Ignore Gap rest (bar 6 empty), then a high-register +/-1 & +/-2 semitone bass phrase in bar 7
    b7 = 7 * 1920
    high_phrase_pitches = [52, 53, 55, 53, 52, 50, 52]
    for step_h, hp in enumerate(high_phrase_pitches):
        riff_notes.append({"tick": b7 + step_h * 240, "pitches": [hp], "raw_dur": 180, "attack_rms": 0.88})

    checked_bass = enforce_riff_consistency(riff_notes, beat_times=beat_times, ticks_per_beat=480, role="bass")
    bar3_second = [e for e in checked_bass if int(e["tick"]) == 3 * 1920 + 480][0]
    assert bar3_second["pitches"] == [41], f"1-semitone bass step was flattened: {bar3_second}"
    bar5_turnaround = [e for e in checked_bass if 5 * 1920 <= int(e["tick"]) < 6 * 1920]
    assert len(bar5_turnaround) == 6
    assert all("locked_lane" not in e for e in bar5_turnaround), "Turnaround bar must be exempt from locked_lane"

    bass_trk, _, bass_fs, _ = build_5lane_track(
        checked_bass, beat_ticks=beat_ticks, global_bpm=120.0, tk=2, ch=2
    )
    assert bass_fs == 0
    assert not any(isinstance(ev, NoteEvent) and int(ev.n) in (90, 102) for ev in bass_trk)

    exp_bass_gems = sorted(
        [ev for ev in bass_trk if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100],
        key=lambda e: int(e.t),
    )
    lane_by_tick = {int(ev.t): int(ev.n) - 96 for ev in exp_bass_gems}
    sorted_checked = sorted(checked_bass, key=lambda e: int(e["tick"]))
    for i_ev in range(1, len(sorted_checked)):
        p_prev = sorted_checked[i_ev - 1]["pitches"][0]
        p_curr = sorted_checked[i_ev]["pitches"][0]
        l_prev = lane_by_tick[int(sorted_checked[i_ev - 1]["tick"])]
        l_curr = lane_by_tick[int(sorted_checked[i_ev]["tick"])]
        if p_curr != p_prev:
            assert l_curr != l_prev, (
                f"Same-lane repeat ({l_prev} -> {l_curr}) on bass pitch shift {p_prev} -> {p_curr} at tick {sorted_checked[i_ev]['tick']}"
            )
    # High-register post-Ignore-Gap phrase must re-center across >= 3 distinct middle/lower lanes (not pinned to Orange 4)
    high_lanes = [lane_by_tick[b7 + s_i * 240] for s_i in range(len(high_phrase_pitches))]
    assert len(set(high_lanes)) >= 3 and min(high_lanes) <= 1, f"Ignore Gap failed to re-center window: {high_lanes}"

    # --- 4a. 2-Measure Guitar-2 Crossover Routing with Weak Ghost-Note Stripping ---
    # Bars 2..3 have 0 real bass notes except 1 weak ghost note in bar 2 (attack_rms=0.15 < 0.32*1.0, raw_dur=60)
    ghost_tick = 2 * 1920 + 240
    xover_bass_in = [
        {"tick": ghost_tick, "tick_raw": float(ghost_tick), "pitches": [33], "raw_dur": 60, "attack_rms": 0.15},
        {"tick": 4 * 1920, "tick_raw": float(4 * 1920), "pitches": [40], "raw_dur": 480, "attack_rms": 1.0},
        {"tick": 4 * 1920 + 960, "tick_raw": float(4 * 1920 + 960), "pitches": [43], "raw_dur": 480, "attack_rms": 1.0},
        {"tick": 5 * 1920, "tick_raw": float(5 * 1920), "pitches": [45], "raw_dur": 480, "attack_rms": 1.0},
    ]
    xover_gtr_in = [
        {"tick": b_m * 1920 + st * 480, "tick_raw": float(b_m * 1920 + st * 480), "pitches": [50, 62], "raw_dur": 240, "attack_rms": 0.85}
        for b_m in (2, 3)
        for st in range(4)
    ]
    routed_bass, x_cnt, x_bars = route_bass_secondary_guitar(
        xover_bass_in,
        xover_gtr_in,
        ticks_per_beat=480,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )
    assert x_bars == 2 and x_cnt >= 4
    assert not any(int(e["tick"]) == ghost_tick and not e.get("is_guitar_crossover") for e in routed_bass)
    assert all(len(e["pitches"]) == 1 for e in routed_bass)

    # --- 4b. Low Synth-Bass Recovery (< 150 Hz Only When bass.wav Is Absent) & PART KEYS < MIDI 55 De-Duplication ---
    dur_synth_s = 12.0
    t_arr = np.arange(int(dur_synth_s * sr), dtype=np.float32) / float(sr)
    y_synth_piano = np.zeros_like(t_arr)
    y_pure_sub_other = np.zeros_like(t_arr)
    for beat_s in (4.0, 4.5, 5.0, 5.5):
        m_b = (t_arr >= beat_s) & (t_arr < beat_s + 0.42)
        env_b = np.exp(-(t_arr[m_b] - beat_s) / 0.30)
        f_e2 = float(librosa.midi_to_hz(40))
        sub_wave = (0.34 * env_b * np.sin(2.0 * np.pi * f_e2 * t_arr[m_b])).astype(np.float32)
        y_synth_piano[m_b] += sub_wave
        y_pure_sub_other[m_b] += sub_wave
        y_synth_piano[m_b] += (0.14 * env_b * np.sin(2.0 * np.pi * (2.0 * f_e2) * t_arr[m_b])).astype(np.float32)
    for chord_s in (4.0, 5.0):
        m_c = (t_arr >= chord_s) & (t_arr < chord_s + 0.45)
        env_c = np.exp(-(t_arr[m_c] - chord_s) / 0.35)
        for rh_midi in (64, 68, 71):
            y_synth_piano[m_c] += (0.16 * env_c * np.sin(2.0 * np.pi * float(librosa.midi_to_hz(rh_midi)) * t_arr[m_c])).astype(np.float32)

    # v5.4.2: When bass.wav is already active (len(bass_events) > 0), mid-song rests MUST stay silent (0 synth recovery)
    synth_bass_seed = [
        {"tick": 4 * 1920, "tick_raw": float(4 * 1920), "pitches": [40], "raw_dur": 480, "attack_rms": 1.0}
    ]
    _, s_cnt_active, _ = recover_low_synth_bass_notes(
        bass_events=synth_bass_seed,
        beat_times=beat_times[:25],
        beat_ticks=beat_ticks[:25],
        y_other=y_pure_sub_other,
        sr=sr,
        ticks_per_beat=480,
    )
    assert s_cnt_active == 0

    # When bass.wav is absent (bass_events=[]) and other.wav has true < 150 Hz sub-bass (>= 2.0x upper-mid), recover cleanly
    rec_bass, s_cnt, s_bars = recover_low_synth_bass_notes(
        bass_events=[],
        beat_times=beat_times[:25],
        beat_ticks=beat_ticks[:25],
        y_other=y_pure_sub_other,
        sr=sr,
        ticks_per_beat=480,
    )
    assert s_bars >= 1 and s_cnt >= 2
    rec_bar2 = [e for e in rec_bass if 2 * 1920 <= int(e["tick"]) < 3 * 1920]
    assert len(rec_bar2) >= 2 and all(28 <= e["pitches"][0] <= 55 for e in rec_bar2)

    # Verify PART KEYS preserves genuine piano energy (no destructive -95% bass pitch-class wipeout)
    # while folding playable Pro Keys pitches cleanly into C2..C4 (MIDI 48..72)
    t2tk, tk2bpm = make_tempo_interpolators(beat_times[:25], beat_ticks[:25], 120.0)
    keys_evs_dedup = extract_playable_keys_cqt(
        y_keys=y_synth_piano,
        sr=sr,
        time_to_tick_fn=t2tk,
        tick_to_bpm_fn=tk2bpm,
        active_bass_pitches_by_bar={2: [40]},
    )
    assert len(keys_evs_dedup) >= 1
    for kev in keys_evs_dedup:
        if 2 * 1920 <= kev.tick_start < 3 * 1920:
            assert all(48 <= p <= 72 for p in kev.pitches), (
                f"Expected Pro Keys pitches folded into C2..C4 [48, 72], got {kev.pitches}"
            )
            assert any(p >= 55 for p in kev.raw_pitches), (
                f"Expected >= MIDI 55 right-hand chord tones preserved, got {kev.raw_pitches}"
            )


def test_v5_4_1_pure_dsp_cqt_hygiene_and_zero_neural_invariants():
    """
    Verify v5.4.1 Section 1 — 100% Pure-DSP CQT Hygiene & Zero Neural Network Invariants:
      1. `guitar_and_bass.py` contains ZERO imports/references to `basic_pitch`, `onnxruntime`,
         `predict_basic_pitch_guitar_notes`, `infer_presong_guitar_sections`,
         `arbitrate_section_guitar_role`, `compute_section_swing_ratio`, or
         `compute_monotonic_scale_wrap_lanes`.
      2. Frequency Window Clamping strictly to MIDI 36..88 (C2..E6).
      3. Simultaneous Harmonic Ghost Pruning (+/- 50 ms, +12/+19/+24 semitones, amp <= 0.5x).
      4. Decay-Tail Harmonic Ghost Pruning (>= 100 ms delay, +12/+19/+24, amp <= 0.7x, +/- 30 ms offset,
         while preserving high octave notes that outlive the lower note).
      5. Vocal-Guitar Bleed Masking in MIDI 60..84 when coinciding with high-confidence vocal contour
         and lacking guitar pick-attack transient (< section median flux).
      6. Polyphony Cap (default 2-note dyad cap on PART GUITAR) & 30 ms chord coalescing.
    """
    import guitar_charter as gc
    import bass_charter as bc
    import guitar_and_bass as gb
    from guitar_and_bass import (
        clamp_guitar_frequency_window,
        enforce_polyphony_and_min_duration,
        mask_vocal_guitar_bleed,
        prune_decay_tail_harmonic_ghosts,
        prune_simultaneous_harmonic_ghosts,
        run_guitar_cqt_hygiene,
    )

    # 1. Zero Neural Networks & Removed Regression Symbols Assertion across all 3 Stage-3 modules
    for mod_obj in (gc, bc, gb):
        mod_src = open(mod_obj.__file__, "r", encoding="utf-8").read()
        for forbidden_token in (
            "basic_pitch",
            "onnxruntime",
            "predict_basic_pitch_guitar_notes",
            "infer_presong_guitar_sections",
            "arbitrate_section_guitar_role",
            "compute_section_swing_ratio",
            "compute_monotonic_scale_wrap_lanes",
        ):
            assert not hasattr(mod_obj, forbidden_token), f"Forbidden symbol still on {mod_obj.__name__}: {forbidden_token}"
            assert forbidden_token not in mod_src, f"Forbidden reference still in {mod_obj.__name__}: {forbidden_token}"

    # 2. Frequency Window Clamping (MIDI 36..88)
    raw_freq_notes = [
        {"start_sec": 3.0, "end_sec": 3.4, "pitch": 31, "amp": 0.9},  # < 36 -> clamp
        {"start_sec": 3.0, "end_sec": 3.4, "pitch": 36, "amp": 0.9},  # C2 -> keep
        {"start_sec": 3.5, "end_sec": 3.9, "pitch": 88, "amp": 0.8},  # E6 -> keep
        {"start_sec": 3.5, "end_sec": 3.9, "pitch": 93, "amp": 0.8},  # > 88 -> clamp
    ]
    kept_freq, n_clamped = clamp_guitar_frequency_window(raw_freq_notes, midi_min=36, midi_max=88)
    assert n_clamped == 2
    assert [n["pitch"] for n in kept_freq] == [36, 88]

    # 3. Simultaneous Harmonic Ghost Pruning (+/- 50 ms, +12/+19/+24, amp <= 0.5x)
    sim_notes = [
        {"start_sec": 4.000, "end_sec": 4.500, "pitch": 40, "amp": 0.90},  # Fundamental E2
        {"start_sec": 4.035, "end_sec": 4.480, "pitch": 52, "amp": 0.42},  # +12 within 50ms, <= 0.5x -> prune
        {"start_sec": 3.955, "end_sec": 4.450, "pitch": 59, "amp": 0.35},  # +19 within 50ms, <= 0.5x -> prune
        {"start_sec": 4.010, "end_sec": 4.420, "pitch": 64, "amp": 0.45},  # +24 within 50ms, == 0.5x -> prune
        {"start_sec": 4.015, "end_sec": 4.500, "pitch": 47, "amp": 0.80},  # +7 fifth power chord -> keep
        {"start_sec": 5.000, "end_sec": 5.500, "pitch": 45, "amp": 0.80},  # Fundamental A2
        {"start_sec": 5.010, "end_sec": 5.500, "pitch": 57, "amp": 0.65},  # +12 strong (> 0.5x) octave dyad -> keep
    ]
    kept_sim, n_sim = prune_simultaneous_harmonic_ghosts(sim_notes)
    assert n_sim == 3
    assert [n["pitch"] for n in kept_sim] == [40, 47, 45, 57]

    # 4. Decay-Tail Harmonic Ghost Pruning (>= 100 ms after onset, amp <= 0.7x, ends within +/- 30 ms of offset)
    decay_notes = [
        {"start_sec": 6.000, "end_sec": 6.800, "pitch": 40, "amp": 0.90},  # Lower note E2
        {"start_sec": 6.180, "end_sec": 6.820, "pitch": 52, "amp": 0.58},  # +12 decay overtone (+20ms end) -> prune
        {"start_sec": 6.220, "end_sec": 6.775, "pitch": 59, "amp": 0.50},  # +19 decay overtone (-25ms end) -> prune
        {"start_sec": 6.250, "end_sec": 7.150, "pitch": 64, "amp": 0.55},  # +24 OUTLIVES lower note (+350ms) -> keep!
    ]
    kept_dec, n_dec = prune_decay_tail_harmonic_ghosts(decay_notes)
    assert n_dec == 2
    assert [n["pitch"] for n in kept_dec] == [40, 64]

    # 5. Vocal-Guitar Bleed Masking (MIDI 60..84)
    voc_contour = [{"start_sec": 8.0, "end_sec": 8.6, "pitch": 67, "confidence": 0.92}]
    bleed_cands = [
        # Coincides with vocal G4 (67) and lacks guitar pick transient (0.35 < 1.0) -> suppress
        {"start_sec": 8.10, "end_sec": 8.45, "pitch": 67, "amp": 0.60, "onset_flux": 0.35, "section_median_flux": 1.0},
        # Coincides with vocal G4 (67) BUT has distinct guitar pick transient (1.65 >= 1.0) -> keep
        {"start_sec": 8.30, "end_sec": 8.55, "pitch": 67, "amp": 0.70, "onset_flux": 1.65, "section_median_flux": 1.0},
        # Low guitar root C3 (48 < 60) outside vocal overlap band -> keep even with soft flux
        {"start_sec": 8.10, "end_sec": 8.50, "pitch": 48, "amp": 0.75, "onset_flux": 0.30, "section_median_flux": 1.0},
    ]
    kept_voc, n_voc = mask_vocal_guitar_bleed(bleed_cands, vocal_contour=voc_contour)
    assert n_voc == 1
    assert [(n["start_sec"], n["pitch"]) for n in kept_voc] == [(8.30, 67), (8.10, 48)]

    # 6. Pure-DSP CQT Hygiene Pipeline & 2-Note Dyad Polyphony Cap
    poly_cands = [
        {"start_sec": 9.000, "end_sec": 9.085, "pitch": 55, "amp": 0.50},  # < 128 ms non-transient -> prune
        {"start_sec": 9.500, "end_sec": 9.640, "pitch": 57, "amp": 0.65},  # >= 128 ms -> keep
        {"start_sec": 10.000, "end_sec": 10.450, "pitch": 40, "amp": 0.95},
        {"start_sec": 10.006, "end_sec": 10.450, "pitch": 47, "amp": 0.85},
        {"start_sec": 10.012, "end_sec": 10.450, "pitch": 52, "amp": 0.55},  # 3rd note dropped by 2-note dyad cap
    ]
    kept_poly, poly_st = enforce_polyphony_and_min_duration(poly_cands, max_polyphony=2)
    assert poly_st["short_pruned"] == 1
    assert poly_st["coalesced_clusters"] == 1
    assert poly_st["polyphony_capped"] == 1
    chord_at_10 = [n for n in kept_poly if n["start_sec"] >= 9.9]
    assert [n["pitch"] for n in chord_at_10] == [40, 47]

    clean_all, h_stats = run_guitar_cqt_hygiene(
        raw_freq_notes + sim_notes, vocal_contour=voc_contour
    )
    assert h_stats["freq_clamped"] == 2 and h_stats["sim_harmonic_pruned"] == 3 and len(clean_all) == 6


def test_v5_4_1_ergonomic_5fret_dyad_cap_chord_collapse_and_articulation():
    """
    Verify v5.4.1 Section 2 — Pure-DSP 5-Fret Dyad Cap, Pre-Mutation Chord Collapse, 4-Bar Phrase Bound & Articulation:
      1. Unconditional `120`-tick neighbor chord collapse (pre-mutation chord state), Palm-Mute (`f0 < 165 Hz`)
         collapse, and `240`-tick 8th-note pickup strum collapse onto target chord's lowest fret.
      2. Strict 2-note dyad cap (`max_chord_notes=2`, `0` 3-note triads on `PART GUITAR`), interval-proportional
         dyads (`1-2`, `1-3`, `1-4`), and `0` illegal `G+O` triads even if `allow_triads=True`.
      3. 4-measure (`SECTION_WINDOW_TICKS = 7680` ticks) phrase pitch memory reset + zero same-lane pinning on
         consecutive different single-note pitches.
      4. Restored explicit `Force HOPO` (`101` / Hard `89`) on 16ths & legato 8ths, surgical `Force Strum`
         (`102` / Hard `90`) on Guitar palm-mute gallops & accented pickup-to-downbeat hits, and strictly
         `0` `Force Strum` (`102`/`90`) + `0` duplicate-tick chords on `PART BASS` (`tk=2`).
    """
    from guitar_and_bass import (
        build_5lane_track,
        evaluate_palm_mute_flag,
        select_rb3_chord_shape,
    )

    # 1. Palm-Mute Detector
    assert evaluate_palm_mute_flag(82.4, 0.065, 0.125, 720.0, 1400.0) is True
    assert evaluate_palm_mute_flag(196.0, 0.065, 0.125, 720.0, 1400.0) is False  # f0 >= 165 Hz
    assert evaluate_palm_mute_flag(82.4, 0.140, 0.125, 720.0, 1400.0) is False   # slow decay > 100 ms
    assert evaluate_palm_mute_flag(82.4, 0.065, 0.125, 1200.0, 1400.0) is False  # bright centroid >= 0.75x

    beat_ticks = np.arange(0, 16 * 4 + 1, dtype=np.int64) * 480
    collapse_evs = [
        # Bar 2: Active open chord [45, 52], followed by palm-muted chug [45, 52] at 4320
        {"tick": 3840, "pitches": [45, 52], "raw_dur": 480, "attack_rms": 1.0, "local_centroid_hz": 1500.0, "decay_12db_sec": 0.22},
        {"tick": 4320, "pitches": [45, 52], "raw_dur": 120, "attack_rms": 0.9, "local_centroid_hz": 750.0, "decay_12db_sec": 0.055},
        # Back-to-back 120-tick chords at 4800 -> 4920 -> BOTH collapse unconditionally via pre-mutation neighbor state!
        {"tick": 4800, "pitches": [48, 55], "raw_dur": 120, "attack_rms": 0.9, "local_centroid_hz": 1500.0, "decay_12db_sec": 0.20},
        {"tick": 4920, "pitches": [50, 57], "raw_dur": 240, "attack_rms": 0.9, "local_centroid_hz": 1500.0, "decay_12db_sec": 0.20},
        # 8th-note (240-tick) pickup strum at 5520 before sustained chord change at 5760 ([52, 59])
        {"tick": 5520, "pitches": [48, 55], "raw_dur": 180, "attack_rms": 0.85, "local_centroid_hz": 1450.0, "decay_12db_sec": 0.18},
        {"tick": 5760, "pitches": [52, 59], "raw_dur": 720, "attack_rms": 1.1, "local_centroid_hz": 1550.0, "decay_12db_sec": 0.25},
        # Multi-pitch input [52, 56, 59, 62] at 6720 -> strictly capped to 2-note dyad (0 triads!) on PART GUITAR
        {"tick": 6720, "pitches": [52, 56, 59, 62], "raw_dur": 720, "attack_rms": 1.1},
    ]
    trk_col, _, _, st_col = build_5lane_track(collapse_evs, beat_ticks, global_bpm=120.0, tk=1, ch=1)
    assert st_col["palm_mute_collapsed"] >= 1
    assert st_col["pickup_collapsed"] >= 1

    exp_by_t: dict[int, list[int]] = {}
    hard_by_t: dict[int, list[int]] = {}
    med_by_t: dict[int, list[int]] = {}
    easy_by_t: dict[int, list[int]] = {}
    for ev in trk_col:
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            t = int(ev.t)
            if 96 <= p <= 100:
                exp_by_t.setdefault(t, []).append(p - 96)
            elif 84 <= p <= 88:
                hard_by_t.setdefault(t, []).append(p - 84)
            elif 72 <= p <= 76:
                med_by_t.setdefault(t, []).append(p - 72)
            elif 60 <= p <= 64:
                easy_by_t.setdefault(t, []).append(p - 60)

    # Palm-mute at 4320 collapsed to single gem matching lowest fret of active chord at 3840
    assert len(exp_by_t[3840]) == 2 and exp_by_t[4320] == [min(exp_by_t[3840])]
    # Unconditional 120-tick neighbor chord collapse collapsed BOTH 4800 and 4920 to single notes
    assert len(exp_by_t[4800]) == 1 and len(exp_by_t[4920]) == 1
    # 8th-note pickup at 5520 collapsed to single gem matching lowest fret of sustained chord at 5760
    assert len(exp_by_t[5760]) == 2 and exp_by_t[5520] == [min(exp_by_t[5760])]
    # Ergonomic Expert triad promotion on resonant >=3-pitch-class chords (0 G+O triads!)
    assert 2 <= len(exp_by_t[6720]) <= 3
    assert all(len(v) <= 3 and not (len(v) == 3 and 0 in v and 4 in v) for v in exp_by_t.values())
    assert all(len(v) <= 2 and set(v) != {0, 4} for v in hard_by_t.values())
    assert all(len(v) <= 2 and (max(v) - min(v) <= 2 if len(v) == 2 else True) for v in med_by_t.values())
    assert all(len(v) == 1 for v in easy_by_t.values())

    # 2. Interval-Proportional 2-Note Dyads & G+O Safety Guard
    assert select_rb3_chord_shape([50, 54], root_prior_lane=1, dt_from_prev=480) == [1, 2]       # ds=4 -> 1-2 (RY)
    assert select_rb3_chord_shape([50, 57], root_prior_lane=1, dt_from_prev=480) == [1, 3]       # ds=7 -> 1-3 (RB)
    assert select_rb3_chord_shape([50, 62], root_prior_lane=1, dt_from_prev=480) == [1, 4]       # ds=12 -> 1-4 (RO)
    assert len(select_rb3_chord_shape([48, 52, 55, 58], root_prior_lane=1, dt_from_prev=480)) == 2  # default allow_triads=False
    for r_prior in range(5):
        for test_p in ([48, 52, 55, 58], [48, 51, 54], [48, 52, 56]):
            shape = select_rb3_chord_shape(test_p, root_prior_lane=r_prior, dt_from_prev=480, allow_triads=True)
            assert 1 <= len(shape) <= 3
            assert not (len(shape) == 3 and 0 in shape and 4 in shape), f"Illegal G+O triad emitted: {shape}"

    # 3. Restored Explicit HOPO (101) & Surgical Guitar-Only Force Strum (102), Plus 0 Force Strums / Chords on Bass
    artic_evs = [
        # (a) Bar 2: Re-picked 16th-note palm-mute gallop at 3840 -> 3960 (dt=120, both palm-muted + sharp flux) -> 102 & Hard 90
        {"tick": 3840, "pitches": [40], "raw_dur": 90, "attack_rms": 1.0, "is_palm_mute": True, "has_sharp_flux": True, "local_bpm": 105.0},
        {"tick": 3960, "pitches": [42], "raw_dur": 90, "attack_rms": 1.0, "is_palm_mute": True, "has_sharp_flux": True, "local_bpm": 105.0},
        # (b) Bar 2: Standard 16th-note melodic slur at 4320 -> 4440 (dt=120, non-palm-mute) -> explicit HOPO 101!
        {"tick": 4320, "pitches": [45], "raw_dur": 90, "attack_rms": 0.95, "is_palm_mute": False, "has_sharp_flux": False, "local_bpm": 105.0},
        {"tick": 4440, "pitches": [47], "raw_dur": 90, "attack_rms": 0.88, "is_palm_mute": False, "has_sharp_flux": False, "local_bpm": 105.0},
        # (c) Bar 3: Slow-tempo (< 115 BPM) continuous-envelope 8th-note slur at 5760 -> 6000 -> 101 & Hard 89
        {"tick": 5760, "pitches": [40], "raw_dur": 200, "attack_rms": 0.9, "has_sharp_flux": True, "env_trough_ratio": 0.10, "local_bpm": 105.0},
        {"tick": 6000, "pitches": [43], "raw_dur": 200, "attack_rms": 0.85, "has_sharp_flux": False, "env_trough_ratio": 0.68, "local_bpm": 105.0},
        {"tick": 6240, "pitches": [45], "raw_dur": 200, "attack_rms": 1.05, "has_sharp_flux": True, "env_trough_ratio": 0.10, "local_bpm": 105.0},
        # (d) Bar 3->4: Off-beat 16th pickup (7560) landing on accented measure downbeat (7680, 7680 % 1920 == 0) -> 102 & Hard 90
        {"tick": 7560, "pitches": [43], "raw_dur": 90, "attack_rms": 0.9, "has_sharp_flux": False, "local_bpm": 105.0},
        {"tick": 7680, "pitches": [45], "raw_dur": 240, "attack_rms": 1.15, "has_sharp_flux": True, "local_bpm": 105.0},
    ]
    trk_art, n_hopo, n_fstrum, _ = build_5lane_track(artic_evs, beat_ticks, global_bpm=105.0, tk=1, ch=1)
    exp_102_ticks = sorted(int(e.t) for e in trk_art if isinstance(e, NoteEvent) and int(e.n) == 102)
    exp_101_ticks = sorted(int(e.t) for e in trk_art if isinstance(e, NoteEvent) and int(e.n) == 101)
    hard_90_ticks = sorted(int(e.t) for e in trk_art if isinstance(e, NoteEvent) and int(e.n) == 90)
    hard_89_ticks = sorted(int(e.t) for e in trk_art if isinstance(e, NoteEvent) and int(e.n) == 89)
    assert n_fstrum == 2 and exp_102_ticks == [3960, 7680]
    assert n_hopo == 2 and exp_101_ticks == [4440, 6000]
    assert 3960 in hard_90_ticks and 7680 in hard_90_ticks
    assert 6000 in hard_89_ticks

    # Verify PART BASS (tk=2) emits strictly 0 MIDI 102 / Hard 90 Force Strums and deduplicates same-tick collisions
    bass_dup_evs = [dict(e) for e in artic_evs] + [{"tick": 7680, "pitches": [38, 45], "raw_dur": 360, "attack_rms": 1.3}]
    trk_bass, _, n_bass_fstrum, st_bass = build_5lane_track(bass_dup_evs, beat_ticks, global_bpm=105.0, tk=2, ch=2)
    assert n_bass_fstrum == 0
    assert st_bass["chords"] == 0
    assert not any(isinstance(e, NoteEvent) and int(e.n) in (90, 102) for e in trk_bass)


def test_v5_4_1_triplet_clamp_restored_sustains_csc_tiers_and_carv_audit(tmp_path):
    """
    Verify v5.4.1 Section 3 — Unsustained <= 120-Tick Clamp, Restored Quarter-Note Sustains, CSC Tiers & CARV Audit:
      1. 160-tick unsustained triplet bug fix (clamped to <= 120 ticks across all difficulties).
      2. Restored v5.3.2 sustain eligibility (`240 / 360 / 600` ticks pre-gap, `>= max(241, min_elig - req_gap)`
         post-gap) so 480-tick quarter notes at 120 BPM sustain cleanly (`360` ticks > `240` with `120`-tick gap),
         while shorter notes never land in `(120, 240]` ticks.
      3. Multi-Factor CSC `diff_guitar` / `diff_bass` 0..6 tier calculator in `package_song.py`.
      4. `auditor.py` CARV assertions catching illegal G+O triads, (120, 240]-tick unsustained notes, and overlaps.
    """
    from difficulty_reducer import compute_cat_sustain_duration
    from guitar_and_bass import build_5lane_track
    from package_song import (
        build_drum_fills_events_and_beat,
        compute_csc_5lane_difficulty,
        map_csc_score_to_tier,
    )
    from tempo_and_drums import build_dynamic_conductor

    # 1. 160-Tick Triplet Clamp & Restored Quarter-Note CAT Sustains
    L_trip, is_sus_trip, clamped_trip = compute_cat_sustain_duration(160, dt_to_next=160, local_bpm=120.0, difficulty="Expert")
    assert L_trip <= 120 and is_sus_trip is False and clamped_trip is True

    # Pre-gap eligibility & > 240 post-gap invariant checks
    assert compute_cat_sustain_duration(240, dt_to_next=960, local_bpm=90.0)[1] is False   # 240 < 241 -> tap <= 120
    assert compute_cat_sustain_duration(241, dt_to_next=960, local_bpm=90.0)[1] is True    # 241 >= 241 -> sustain!
    assert compute_cat_sustain_duration(359, dt_to_next=960, local_bpm=120.0)[1] is False  # < 360 -> tap <= 120
    assert compute_cat_sustain_duration(360, dt_to_next=960, local_bpm=120.0)[1] is True   # 360 before rest -> sustain!
    assert compute_cat_sustain_duration(360, dt_to_next=360, local_bpm=120.0)[1] is False  # 360 - 120 = 240 < 241 -> tap <= 120!
    assert compute_cat_sustain_duration(599, dt_to_next=1440, local_bpm=180.0)[1] is False
    assert compute_cat_sustain_duration(600, dt_to_next=1440, local_bpm=180.0)[1] is True

    # Restored quarter-note sustain: 480-tick note at 120 BPM with dt_to_next=480 -> 360-tick sustain + 120-tick gap!
    L_qtr, is_sus_qtr, _ = compute_cat_sustain_duration(480, dt_to_next=480, local_bpm=120.0, difficulty="Expert")
    assert L_qtr == 360 and is_sus_qtr is True

    # Build a full 4-difficulty track containing 160-tick raw durations and tight sustains -> 0 (120, 240] notes & 0 overlaps
    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5  # 120 BPM, 16 measures
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480
    triplet_events = [
        {"tick": 3840, "pitches": [50], "raw_dur": 160, "attack_rms": 1.0},
        {"tick": 4000, "pitches": [53], "raw_dur": 160, "attack_rms": 0.95},
        {"tick": 4160, "pitches": [55], "raw_dur": 160, "attack_rms": 0.95},
        {"tick": 4320, "pitches": [57], "raw_dur": 720, "attack_rms": 1.1},
        {"tick": 5280, "pitches": [52, 59], "raw_dur": 480, "attack_rms": 1.0},
        {"tick": 5760, "pitches": [50, 57], "raw_dur": 960, "attack_rms": 1.0},
    ]
    trk_t, _, _, st_t = build_5lane_track(triplet_events, beat_ticks, global_bpm=120.0, tk=1, ch=1)
    assert st_t["triplet_160_clamped"] == 3
    assert st_t["sustain_events"] == 3
    for ev in trk_t:
        if isinstance(ev, NoteEvent) and 60 <= int(ev.n) <= 102:
            assert not (120 < int(ev.L) <= 240), f"Illegal (120, 240] gem duration {ev.L} at tick {ev.t}"

    # 2. Multi-Factor CSC Tier Mapping & Sliding-Window Calculator
    assert [map_csc_score_to_tier(v) for v in (1.2, 2.4, 3.8, 5.1, 6.8, 8.4, 10.2)] == [0, 1, 2, 3, 4, 5, 6]

    conductor = build_dynamic_conductor(
        beat_times,
        120.0,
        song_title="CSC Test",
        track_headers=[("PART GUITAR", 1, 1), ("PART BASS", 2, 2)],
    )
    sparse_evs = [{"tick": b * 1920, "pitches": [48], "raw_dur": 240, "attack_rms": 0.9} for b in range(2, 14)]
    dense_evs = [
        {"tick": 3840 + k * 120, "pitches": [48 + ((k * 3) % 11)], "raw_dur": 60, "attack_rms": 1.0}
        for k in range(120)
    ]
    sparse_trk, _, _, _ = build_5lane_track(sparse_evs, beat_ticks, global_bpm=120.0, tk=1, ch=1)
    dense_trk, _, _, _ = build_5lane_track(dense_evs, beat_ticks, global_bpm=120.0, tk=2, ch=2)
    full_test_score, _ = build_drum_fills_events_and_beat(
        conductor & sparse_trk & dense_trk,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        global_bpm=120.0,
        force_instrumental=True,
    )
    tier_sparse, _ = compute_csc_5lane_difficulty(full_test_score, "PART GUITAR", beat_times=beat_times, beat_ticks=beat_ticks)
    tier_dense, _ = compute_csc_5lane_difficulty(full_test_score, "PART BASS", beat_times=beat_times, beat_ticks=beat_ticks)
    assert 0 <= tier_sparse <= 1, f"Expected sparse chart CSC tier 0..1, got {tier_sparse}"
    assert tier_dense >= 4, f"Expected dense 16th-note chart CSC tier >= 4, got {tier_dense}"

    # 3. CARV Auditor Enforcement (valid chart passes; G+O triad or 160-tick unsustained gem fails)
    valid_mid = str(tmp_path / "valid_v541.mid")
    full_test_score.writesmf(valid_mid)
    assert audit_chart(valid_mid) is True
    rep_valid = compute_carv_scorecard(pt.readsmf(valid_mid))
    assert rep_valid["all_ok"] is True
    assert rep_valid["total_illegal_go_triads"] == 0
    assert rep_valid["total_invalid_nonsustain"] == 0
    assert rep_valid["total_note_overlaps"] == 0

    # Inject an illegal G+Y+O (96, 98, 100) triad and an illegal 160-tick unsustained gem -> must FAIL CARV
    end_tick = int(beat_ticks[-1])
    bad_score = full_test_score & EventList(
        [
            NoteEvent(t=8640, n=Pitch(96), L=60, v=100, tk=1, ch=1),
            NoteEvent(t=8640, n=Pitch(98), L=60, v=100, tk=1, ch=1),
            NoteEvent(t=8640, n=Pitch(100), L=60, v=100, tk=1, ch=1),
            NoteEvent(t=8160, n=Pitch(97), L=160, v=100, tk=1, ch=1),
        ],
        duration=end_tick,
    )
    bad_mid = str(tmp_path / "bad_v541.mid")
    bad_score.writesmf(bad_mid)
    assert audit_chart(bad_mid) is False
    rep_bad = compute_carv_scorecard(pt.readsmf(bad_mid))
    assert rep_bad["all_ok"] is False
    assert rep_bad["total_illegal_go_triads"] >= 1
    assert rep_bad["total_invalid_nonsustain"] >= 1


def test_v5_4_2_modular_split_and_bass_pocket_hygiene():
    """
    Verify v5.4.2 Modular Split (`guitar_charter.py` + `bass_charter.py` + `guitar_and_bass.py`)
    & Authentic PART BASS Overhaul:
      1. Acyclic 3-module DAG (`guitar_charter` imports neither `bass_charter` nor `guitar_and_bass`;
         `bass_charter` never imports `guitar_and_bass`; `guitar_and_bass` re-exports all public symbols;
         `autocharter.PIPELINE_VERSION == "v5.4.2"`).
      2. Sub-180 Hz Dual-Band Rest Gate (`250-1200 Hz` midrange bleed without `< 180 Hz` sub-bass produces
         0 onset triggers) & Bass `auto_calibrate_onsets` pocket target (`1.15..1.65` NPS, `<= 0.85 * guitar`).
      3. Kick & Guitar Low-End De-Bleed (`suppress_bass_kick_and_guitar_bleed` rejects `+/- 35 ms` short
         kick thumps and `> 1.8x` guitar low-end bleed while keeping sustained `< 180 Hz` bass notes).
      4. Tamed Legato Shifts (`1`-semitone shimmer & `< 180 ms` blips rejected) & Multi-Note `<= 120`-Tick
         Flurry Collapse (`collapse_bass_16th_flurries` collapses 2-note and `>= 3`-note 16th bursts unless
         every note has `>= 0.55 * median_active_sub_rms` and independent `< 180 Hz` re-attack).
      5. `recover_low_synth_bass_notes` (`0` notes from `piano.wav` when `keys_active=True`, `0` notes
         during mid-song rests when `bass.wav` is already active).
      6. `build_bass_5lane_track` 4-measure pocket-locked lane stability (`0` lane changes on identical
         pitches, lane change on every pitch change, `0` chords, `0` MIDI `102`/`90` force strums).
    """
    import ast
    import autocharter as ac
    import guitar_charter as gc
    import bass_charter as bc
    import guitar_and_bass as gb

    # 1. Acyclic 3-Module Import DAG & Backward-Compatible Re-Exports
    assert ac.PIPELINE_VERSION >= "v5.4.2"

    def _imported_top_modules(mod_path: str) -> set[str]:
        tree = ast.parse(open(mod_path, "r", encoding="utf-8").read(), filename=mod_path)
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        return mods

    gc_imports = _imported_top_modules(gc.__file__)
    bc_imports = _imported_top_modules(bc.__file__)
    assert "bass_charter" not in gc_imports and "guitar_and_bass" not in gc_imports
    assert "guitar_and_bass" not in bc_imports
    for sym in (
        "extract_guitar_cqt_notes",
        "build_guitar_5lane_track",
        "extract_bass_f0_notes",
        "build_bass_5lane_track",
        "suppress_bass_kick_and_guitar_bleed",
        "collapse_bass_16th_flurries",
        "extract_cqt_notes",
        "build_5lane_track",
    ):
        assert hasattr(gb, sym), f"Missing backward-compatible symbol on guitar_and_bass: {sym}"

    sr = 22050
    dur_s = 12.0
    t_arr = np.arange(int(dur_s * sr), dtype=np.float32) / float(sr)
    beat_times = np.arange(0, 25, dtype=np.float64) * 0.5  # 120 BPM
    beat_ticks = np.arange(0, 25, dtype=np.int64) * 480

    # 2. Sub-180 Hz Rest Gate: Bar 1-2 has real 55 Hz A1 bass; Bar 3-4 has ONLY 600 Hz midrange bleed
    y_rest_test = np.zeros_like(t_arr)
    m_active = (t_arr >= 3.0) & (t_arr < 6.0)
    y_rest_test[m_active] += (0.40 * np.sin(2.0 * np.pi * 55.0 * t_arr[m_active])).astype(np.float32)
    for bleed_t in (7.0, 7.5, 8.0, 8.5, 9.0, 9.5):
        mb = (t_arr >= bleed_t) & (t_arr < bleed_t + 0.08)
        y_rest_test[mb] += (0.28 * np.sin(2.0 * np.pi * 620.0 * t_arr[mb])).astype(np.float32)

    dual_rest = bc.compute_dual_band_bass_envelopes(y_rest_test, sr=sr)
    f_rest_start = int(round(6.8 * sr / gc.HOP_LENGTH))
    assert float(np.max(dual_rest["onset_blended"][f_rest_start:])) == 0.0, (
        "Midrange 250-1200 Hz bleed during < 180 Hz bass rest must be completely zeroed"
    )

    # Also verify bleed-only silent stem (< 0.0020 p95 sub-180 RMS) is flagged inactive
    y_tiny_bleed = (0.0005 * np.sin(2.0 * np.pi * 450.0 * t_arr)).astype(np.float32)
    dual_silent = bc.compute_dual_band_bass_envelopes(y_tiny_bleed, sr=sr)
    assert dual_silent["sub_stem_active"] is False
    assert float(np.max(dual_silent["onset_blended"])) == 0.0

    # 3. Kick & Guitar Low-End De-Bleed (`suppress_bass_kick_and_guitar_bleed`)
    #    - At t = 4.0s: short 30 ms kick bleed in bass.wav (< 0.35 post-50ms decay) -> DROPPED
    #    - At t = 5.0s: strong guitar 140 Hz chord (> 1.8x bass 35-180 Hz) -> DROPPED
    #    - At t = 6.0s: genuine sustained 55 Hz bass note (400 ms sustain) -> KEPT
    y_bass_db = np.zeros_like(t_arr)
    y_gtr_db = np.zeros_like(t_arr)
    mk = (t_arr >= 4.0) & (t_arr < 4.04)
    y_bass_db[mk] += (0.30 * np.exp(-(t_arr[mk] - 4.0) / 0.015) * np.sin(2.0 * np.pi * 65.0 * t_arr[mk])).astype(np.float32)
    mg = (t_arr >= 5.0) & (t_arr < 5.30)
    y_bass_db[mg] += (0.08 * np.sin(2.0 * np.pi * 110.0 * t_arr[mg])).astype(np.float32)
    y_gtr_db[mg] += (0.35 * np.exp(-(t_arr[mg] - 5.0) / 0.12) * np.sin(2.0 * np.pi * 146.8 * t_arr[mg])).astype(np.float32)
    m_real = (t_arr >= 6.0) & (t_arr < 6.45)
    y_bass_db[m_real] += (0.36 * np.sin(2.0 * np.pi * 55.0 * t_arr[m_real])).astype(np.float32)

    cand_f = np.array([int(round(ts * sr / gc.HOP_LENGTH)) for ts in (4.0, 5.0, 6.0)], dtype=np.int64)
    kept_f, db_stats = bc.suppress_bass_kick_and_guitar_bleed(
        onset_frames=cand_f,
        y_bass_raw=y_bass_db,
        sr=sr,
        hop_length=gc.HOP_LENGTH,
        y_guitar_raw=y_gtr_db,
        kick_ticks=[3840],  # 4.0s at 120 BPM
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        median_active_sub_180_raw=0.20,
    )
    assert db_stats["kick_bleed_dropped"] == 1
    assert db_stats["guitar_bleed_dropped"] == 1
    assert list(kept_f) == [int(round(6.0 * sr / gc.HOP_LENGTH))]

    # 4a. Tamed Legato Shift: 1-semitone shimmer & < 180 ms (< 8 frame) blips must be rejected
    n_cqt_f = int(round(10.0 * sr / gc.HOP_LENGTH))
    cqt_shimmer = np.full((47, n_cqt_f), 0.02, dtype=np.float64)
    rms_shimmer = np.full(n_cqt_f, 0.30, dtype=np.float64)
    f0 = int(round(4.0 * sr / gc.HOP_LENGTH))
    f1 = int(round(4.5 * sr / gc.HOP_LENGTH))
    f2 = int(round(4.60 * sr / gc.HOP_LENGTH))  # only 100 ms (< 180 ms)
    f3 = int(round(5.2 * sr / gc.HOP_LENGTH))
    cqt_shimmer[5, f0:f1] = 1.0                 # MIDI 33
    cqt_shimmer[6, f1:f3] = 0.98                # +1 semitone shimmer (MIDI 34) -> REJECT
    cqt_shimmer[9, f1:f2] = 1.20                # +4 semitones but only 100 ms -> REJECT
    shimmer_out = bc.detect_legato_bass_pitch_shifts(
        cqt_mag=cqt_shimmer,
        rms_sub=rms_shimmer,
        midi_min=28,
        n_fund_bins=35,
        f_start=f0,
        f_end=f3,
        cur_bin=5,
        peak_rms=0.32,
        q_tick_start=3840,
        tick_rel_raw=5000.0,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        next_onset_tick=5280,
    )
    assert shimmer_out == []

    # 4b. Multi-Note <= 120-Tick Flurry Collapse (`collapse_bass_16th_flurries`)
    #     - Weak 4-note 16th burst at 3840, 3960, 4080, 4200 -> collapses onto 240-tick 8ths (3840, 4080)
    #     - Strong genuine funk 16th run at 5760, 5880, 6000 (sub_180 >= 0.55 * med & reartic >= 1.28) -> KEPT
    flurry_in = [
        {"tick": 3840, "pitches": [36], "raw_dur": 80, "sub_180_rms": 0.25, "attack_rms": 0.25, "sub_pluck_ratio": 1.40},
        {"tick": 3960, "pitches": [36], "raw_dur": 80, "sub_180_rms": 0.08, "attack_rms": 0.08, "sub_pluck_ratio": 1.02},
        {"tick": 4080, "pitches": [38], "raw_dur": 80, "sub_180_rms": 0.24, "attack_rms": 0.24, "sub_pluck_ratio": 1.35},
        {"tick": 4200, "pitches": [38], "raw_dur": 80, "sub_180_rms": 0.07, "attack_rms": 0.07, "sub_pluck_ratio": 1.01},
        {"tick": 5760, "pitches": [40], "raw_dur": 90, "sub_180_rms": 0.30, "attack_rms": 0.30, "sub_pluck_ratio": 1.45},
        {"tick": 5880, "pitches": [43], "raw_dur": 90, "sub_180_rms": 0.29, "attack_rms": 0.29, "sub_pluck_ratio": 1.42},
        {"tick": 6000, "pitches": [45], "raw_dur": 90, "sub_180_rms": 0.31, "attack_rms": 0.31, "sub_pluck_ratio": 1.48},
    ]
    collapsed_evs = bc.collapse_bass_16th_flurries(flurry_in, median_active_sub_rms=0.25)
    col_ticks = [int(e["tick"]) for e in collapsed_evs]
    assert len(flurry_in) - len(collapsed_evs) == 2
    assert col_ticks == [3840, 4080, 5760, 5880, 6000]

    # 5. Synth-Bass Recovery Guardrails: 0 notes from piano.wav when keys_active=True
    y_sub_only = (0.32 * np.sin(2.0 * np.pi * 65.4 * t_arr)).astype(np.float32)
    rec_keys_on, cnt_keys_on, _ = bc.recover_low_synth_bass_notes(
        bass_events=[],
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        y_piano=y_sub_only,
        sr=sr,
        keys_active=True,
        bass_stem_active=False,
    )
    assert cnt_keys_on == 0 and rec_keys_on == []

    # 6. Pocket-Locked 4-Measure Bass Lane Stability
    pocket_phrase = [
        {"tick": 3840 + i * 480, "pitches": [p], "raw_dur": 360, "attack_rms": 0.9}
        for i, p in enumerate([36, 36, 36, 36, 41, 41, 43, 36])
    ]
    b_trk, _, b_fs, b_st = bc.build_bass_5lane_track(pocket_phrase, beat_ticks=beat_ticks, global_bpm=120.0, tk=2, ch=2)
    assert b_fs == 0 and b_st["chords"] == 0
    exp_lanes = [
        int(e.n) - 96
        for e in sorted([ev for ev in b_trk if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100], key=lambda x: int(x.t))
    ]
    assert len(set(exp_lanes[:4])) == 1 and exp_lanes[7] == exp_lanes[0]
    assert exp_lanes[4] == exp_lanes[5] and exp_lanes[4] > exp_lanes[0]
    assert exp_lanes[6] > exp_lanes[5]


def test_v5_4_3_long_drought_bass_companion_and_velvet_handoff(tmp_path, monkeypatch):
    """
    Verify v5.4.3 "True Bass First + Long-Drought Companion + Velvet Handoff" & Tier 1 Hardening:
      1) Short 1..5-bar mid-song bass rests produce 0 companion notes.
      2) >= 4-bar Intro drought and >= 6-bar Mid-Song drought produce monophonic GRID_8TH/GRID_4TH
         companion notes (<= 4 notes/bar, 0 <= 120-tick pairs, <= 35% companion share).
      3) Mid-song droughts enforce >= 1,920-tick (1-bar) Entry Breath after real bass release and
         >= 960-tick (2-beat) Exit Breath before real bass re-enters.
      4) `build_bass_5lane_track` places final 2 pre-handoff companion notes on lanes >= 2 (Y/B/O)
         and drops the first re-entering real bass note onto Green (0) or Red (1).
      5) Bassless tracks (< 20 real bass notes) produce 0 companion notes.
      6) Tier 1 Auditor, Vocal >= 2.50s clamp, LRC [offset]/multi-timestamp, LRCLIB token matching &
         non-destructive skip, OGG prefix/key-parity/piano-fold hardening, and Fast-Reuse CSC song.ini.
    """
    import json
    import soundfile as sf
    import pytakt as pt
    import bass_charter as bc
    import auditor as aud
    import fetch_lyrics as fl
    import package_song as pkg
    from vocals_and_harmonies import (
        VocalNoteTube,
        LyricFormatter,
        quantize_and_clean_tubes,
        parse_and_align_lyrics_file,
    )

    bar_ticks = 1920
    # 24 bars at 120 BPM (bar 0..23 -> 96 beats + 4 padding beats = 100 beats -> 0..50s)
    beat_ticks = np.arange(0, 101 * 480, 480, dtype=np.float64)
    beat_times = beat_ticks / 960.0  # 120 BPM -> 960 ticks/sec (2.50s = tick 2400)

    # Active guitar pattern across bars 1..22 (4 notes/bar on quarter beats)
    guitar_evs = []
    for m in range(1, 23):
        for b_step, p_g in enumerate([52, 55, 57, 59]):
            guitar_evs.append(
                {
                    "tick": m * bar_ticks + b_step * 480,
                    "tick_raw": float(m * bar_ticks + b_step * 480),
                    "pitches": [p_g, p_g + 7],
                    "raw_dur": 360,
                    "attack_rms": 0.45,
                    "strength": 1.0,
                }
            )

    # A) Bassless guard (< 20 real bass notes) -> strictly 0 companion notes
    sparse_bass = [
        {"tick": 6 * bar_ticks + i * 480, "pitches": [40], "raw_dur": 360, "attack_rms": 0.6}
        for i in range(10)
    ]
    out_sparse, st_sparse = bc.integrate_long_drought_bass_companion(
        bass_events=sparse_bass,
        guitar_events=guitar_evs,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )
    assert len(out_sparse) == 10 and st_sparse["companion_notes"] == 0

    # B) Short 5-bar mid-song rest (bars 8..12 empty; real bass in bars 1..7 and 13..20) -> 0 companion notes
    real_bass_short_rest = []
    for m in list(range(2, 8)) + list(range(13, 20)):
        for b_step, p_b in enumerate([36, 36, 41, 43]):
            real_bass_short_rest.append(
                {
                    "tick": m * bar_ticks + b_step * 480,
                    "pitches": [p_b],
                    "raw_dur": 360,
                    "attack_rms": 0.65,
                    "is_true_bass": True,
                }
            )
    out_short, st_short = bc.integrate_long_drought_bass_companion(
        bass_events=real_bass_short_rest,
        guitar_events=guitar_evs,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )
    assert st_short["companion_notes"] == 0 and len(out_short) == len(real_bass_short_rest)

    # C) Qualifying >= 4-bar Intro drought (bars 1..5 empty before first real bass at bar 6)
    #    AND >= 6-bar Mid-Song drought (bars 10..16 = 7 empty bars before real bass re-enters at bar 17)
    real_bass_droughts = []
    for m in list(range(6, 10)) + list(range(17, 23)):
        for b_step, p_b in enumerate([36, 36, 41, 43]):
            real_bass_droughts.append(
                {
                    "tick": m * bar_ticks + b_step * 480,
                    "pitches": [p_b],
                    "raw_dur": 360,
                    "attack_rms": 0.70,
                    "is_true_bass": True,
                }
            )
    out_drought, st_drought = bc.integrate_long_drought_bass_companion(
        bass_events=real_bass_droughts,
        guitar_events=guitar_evs,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        guitar_gem_count=300,
    )
    assert st_drought["intro_drought_runs"] == 1
    assert st_drought["mid_drought_runs"] == 1
    assert st_drought["companion_notes"] > 0

    comp_evs = [e for e in out_drought if e.get("is_guitar_crossover", False)]
    assert len(comp_evs) == st_drought["companion_notes"]
    assert len(comp_evs) <= int(np.floor((0.35 / 0.65) * len(real_bass_droughts)))

    # Verify <= 4 companion notes per bar and 0 <= 120-tick rapid pairs
    comp_by_bar: dict[int, list[dict]] = {}
    for ce in comp_evs:
        assert len(ce["pitches"]) == 1
        assert int(ce["tick"]) % 240 == 0
        comp_by_bar.setdefault(int(ce["tick"]) // bar_ticks, []).append(ce)
    assert all(len(v) <= 4 for v in comp_by_bar.values())

    all_ticks_sorted = [int(e["tick"]) for e in sorted(out_drought, key=lambda x: int(x["tick"]))]
    assert all((all_ticks_sorted[i + 1] - all_ticks_sorted[i]) > 120 for i in range(len(all_ticks_sorted) - 1))

    # Verify Entry Breath (>= 1920t after bar-9 last real bass release) and Exit Breath (>= 960t before bar-6 / bar-17 real bass)
    intro_comp = [e for e in comp_evs if int(e["tick"]) < 6 * bar_ticks]
    mid_comp = [e for e in comp_evs if 10 * bar_ticks <= int(e["tick"]) < 17 * bar_ticks]
    assert len(intro_comp) >= 2 and len(mid_comp) >= 2

    last_intro_end = max(int(e["tick"]) + int(e["raw_dur"]) for e in intro_comp)
    assert (6 * bar_ticks) - last_intro_end >= 960

    bar9_last_end = max(
        int(e["tick"]) + int(e["raw_dur"])
        for e in real_bass_droughts
        if int(e["tick"]) < 10 * bar_ticks
    )
    first_mid_start = min(int(e["tick"]) for e in mid_comp)
    last_mid_end = max(int(e["tick"]) + int(e["raw_dur"]) for e in mid_comp)
    assert (first_mid_start - bar9_last_end) >= 1920
    assert (17 * bar_ticks - last_mid_end) >= 960

    # Verify Velvet Handoff Register-Drop Lane Bridge (Y/B/O >= 2 -> G/R in {0, 1})
    b_track, _, b_fs, b_stats = bc.build_bass_5lane_track(
        out_drought, beat_ticks=beat_ticks, global_bpm=120.0, tk=2, ch=2
    )
    assert b_fs == 0 and b_stats["chords"] == 0
    exp_notes_by_tick = {
        int(ev.t): int(ev.n) - 96
        for ev in b_track
        if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100
    }
    intro_comp_ticks = sorted(int(e["tick"]) for e in intro_comp)
    mid_comp_ticks = sorted(int(e["tick"]) for e in mid_comp)
    for t_pre in intro_comp_ticks[-2:] + mid_comp_ticks[-2:]:
        assert exp_notes_by_tick[t_pre] >= 2, f"Expected pre-handoff companion lane >= 2 (Y/B/O), got {exp_notes_by_tick[t_pre]}"
    assert exp_notes_by_tick[6 * bar_ticks] in (0, 1)
    assert exp_notes_by_tick[17 * bar_ticks] in (0, 1)

    # D) Tier 1 Auditor Hardening Checks (v5.4.4 allows Expert Bass 2-note sustain chords with span <= 2)
    assert aud._is_illegal_chord("PART BASS", "Expert", [0, 2]) is False
    assert aud._is_illegal_chord("PART BASS", "Expert", [0, 4]) is True
    assert aud._is_illegal_chord("PART BASS", "Expert", [0, 1, 2]) is True
    assert aud._is_illegal_chord("PART BASS", "Hard", [0, 1]) is True

    # Build minimal synthetic chart with:
    # - Illegal wide [0, 4] Expert Bass chord, sustain tail extending past [end], Drum Fill overlapping Drum Solo (103),
    # - < 2.50s vocal note, overlapping vocal notes, and mismatched Vocal 116 Overdrive
    bad_evs = [
        pt.TempoEvent(0, 120.0, tk=0),
        pt.MetaEvent(0, pt.M_TIMESIG, b"\x04\x02\x18\x08", tk=0),
        pt.MetaEvent(0, pt.M_TRACKNAME, "PART BASS", tk=1),
        pt.NoteEvent(2880, 96, 120, 96, tk=1, ch=1),
        pt.NoteEvent(2880, 100, 120, 96, tk=1, ch=1),  # Illegal wide [0, 4] 2-note bass chord
        pt.NoteEvent(3600, 96, 600, 96, tk=1, ch=1),  # Tail extends to 4200 > [end]=3840
        pt.MetaEvent(0, pt.M_TRACKNAME, "PART DRUMS", tk=2),
        pt.NoteEvent(2880, 103, 480, 96, tk=2, ch=9),  # Drum Solo [2880, 3360]
        pt.NoteEvent(2880, 120, 480, 96, tk=2, ch=9),  # Drum Fill overlapping Drum Solo
        pt.MetaEvent(0, pt.M_TRACKNAME, "PART VOCALS", tk=3),
        pt.NoteEvent(1920, 60, 240, 96, tk=3, ch=3),   # 2.00s < 2.50s vocal note!
        pt.MetaEvent(1920, pt.M_LYRIC, "Ear-", tk=3),
        pt.NoteEvent(2880, 62, 240, 96, tk=3, ch=3),   # Overlaps next vocal note at 3000!
        pt.MetaEvent(2880, pt.M_LYRIC, "ly", tk=3),
        pt.NoteEvent(3000, 64, 120, 96, tk=3, ch=3),
        pt.MetaEvent(3000, pt.M_LYRIC, "word", tk=3),
        pt.NoteEvent(1890, 105, 1320, 96, tk=3, ch=3),
        pt.NoteEvent(1920, 116, 960, 96, tk=3, ch=3),  # Mismatched 116 vs 105!
        pt.MetaEvent(0, pt.M_TRACKNAME, "EVENTS", tk=4),
        pt.MetaEvent(3840, pt.M_TEXT, "[end]", tk=4),
        pt.MetaEvent(0, pt.M_TRACKNAME, "BEAT", tk=5),
        pt.NoteEvent(0, 12, 120, 96, tk=5, ch=0),
        pt.NoteEvent(3360, 13, 120, 96, tk=5, ch=0),
    ]
    bad_score = pt.EventList(bad_evs, duration=4200)
    bad_rep = aud.compute_carv_scorecard(bad_score)
    assert bad_rep["all_ok"] is False
    assert bad_rep["total_illegal_chords"] >= 1
    assert bad_rep["tempo_stats"]["events_after_end"] >= 1
    assert bad_rep["tempo_stats"]["first_gem_ok"] is False
    assert bad_rep["drum_fill_od_overlaps"] >= 1
    assert any("Overlapping vocal notes" in err for err in bad_rep["vocal_errors"])
    assert any("Vocal Overdrive (116)" in err for err in bad_rep["vocal_errors"])

    # E) Vocal >= 2.50s Ceil Quantization at 140 BPM (`2.50s` = `2800.0` ticks -> rounds up to `2820` >= `2800`, never `2790`!)
    bt_140 = np.arange(0, 40 * 480, 480, dtype=np.float64)
    bsec_140 = bt_140 * (60.0 / (140.0 * 480.0))
    q_tubes = quantize_and_clean_tubes(
        [VocalNoteTube(lyric="Go", midi_pitch=60, start_sec=2.50, end_sec=2.90, phrase_id=0)],
        bsec_140,
        bt_140,
        140.0,
    )
    assert len(q_tubes) == 1
    first_vox_sec = float(np.interp(q_tubes[0].start_tick, bt_140, bsec_140))
    assert first_vox_sec >= 2.50 - 1e-6 and q_tubes[0].start_tick >= 2800

    # F) LRC `[offset:+500]` and multi-timestamp `[00:03.50][00:06.50]Hello world`
    sr_v = 22050
    t_v = np.arange(sr_v * 10, dtype=np.float32) / float(sr_v)
    y_v = np.zeros_like(t_v)
    mask_v = ((t_v >= 3.00) & (t_v <= 4.20)) | ((t_v >= 6.00) & (t_v <= 7.20))
    y_v[mask_v] = (0.30 * np.sin(2.0 * np.pi * 220.0 * t_v[mask_v])).astype(np.float32)
    lrc_multi = tmp_path / "multi.lrc"
    lrc_multi.write_text(
        "[offset:+500]\n"
        "[00:03.50] [Chorus]\n"
        "[00:03.50][00:06.50]Hello world\n",
        encoding="utf-8",
    )
    b_multi = parse_and_align_lyrics_file(
        str(lrc_multi), y_v, [(2.9, 4.3), (5.9, 7.3)], LyricFormatter(), sr=sr_v, stem_dir=str(tmp_path)
    )
    assert b_multi is not None and len(b_multi.lead_words) == 4
    assert len(b_multi.section_markers) == 1 and abs(b_multi.section_markers[0][0] - 3.00) <= 0.02
    assert abs(b_multi.lead_words[0].start_sec - 3.00) <= 0.20
    assert abs(b_multi.lead_words[2].start_sec - 6.00) <= 0.20

    # G) `fetch_lyrics`: non-destructive skip + exact normalized title + token match guard
    cover_dir = tmp_path / "cover_stems"
    cover_dir.mkdir()
    cover_txt = cover_dir / "lyrics.txt"
    cover_txt.write_text("Custom user lyrics", encoding="utf-8")
    inst_dir = tmp_path / "inst_stems"
    inst_dir.mkdir()
    inst_txt = inst_dir / "lyrics.txt"
    inst_txt.write_text("Keep me untouched", encoding="utf-8")

    res_inst = fl.fetch_and_save_for_song(
        {"id": "05 - Fresh Snow", "stem_dir": str(inst_dir), "audio_path": str(inst_dir / "05 - Fresh Snow.mp3")},
        overwrite=False,
    )
    assert res_inst["found"] is False and "Instrumental" in res_inst["tier"]
    assert inst_txt.is_file() and inst_txt.read_text(encoding="utf-8") == "Keep me untouched"

    monkeypatch.setattr(
        fl,
        "_http_get_json",
        lambda url, **kw: (
            None
            if "/api/get?" in url
            else [
                {
                    "trackName": "Completely Unrelated Song",
                    "artistName": "Wrong Artist",
                    "syncedLyrics": "[00:10.00]Wrong lyrics",
                }
            ]
        ),
    )
    assert fl.query_lrclib(track="Bird's Eye", artist="The Oh Hellos") is None

    monkeypatch.setattr(
        fl,
        "_http_get_json",
        lambda url, **kw: (
            None
            if "/api/get?" in url
            else [
                {
                    "trackName": "Fresh Snow - Vocal Cover",
                    "artistName": "Cover Artist",
                    "plainLyrics": "Fetched LRCLIB lyrics should not overwrite existing lyrics.txt",
                }
            ]
        ),
    )
    res_cover = fl.fetch_and_save_for_song(
        {
            "id": "05 - Fresh Snow - Vocal Cover",
            "stem_dir": str(cover_dir),
            "audio_path": str(cover_dir / "05 - Fresh Snow - Vocal Cover.mp3"),
            "artist_hint": "Cover Artist",
        },
        overwrite=False,
    )
    assert res_cover["found"] is True and "Instrumental" not in res_cover["tier"]
    assert cover_txt.read_text(encoding="utf-8") == "Custom user lyrics"

    # H) `convert_stems_to_ogg`: prefix-collision & key-parity guard + skipped `piano.wav` fold-in + `write_song_ini` CSC tiers
    sr_ogg = 44100
    t_ogg = np.arange(sr_ogg * 2, dtype=np.float32) / float(sr_ogg)
    ogg_stems = tmp_path / "ogg_stems"
    ogg_stems.mkdir()
    for s_nm in ("guitar.wav", "bass.wav", "drums.wav", "vocals.wav", "other.wav"):
        y_z = np.zeros((len(t_ogg), 2), dtype=np.float32)
        sf.write(str(ogg_stems / s_nm), y_z, sr_ogg, subtype="PCM_16")
    y_piano_sig = np.column_stack(
        [0.40 * np.sin(2.0 * np.pi * 440.0 * t_ogg), 0.40 * np.sin(2.0 * np.pi * 440.0 * t_ogg)]
    ).astype(np.float32)
    sf.write(str(ogg_stems / "piano.wav"), y_piano_sig, sr_ogg, subtype="PCM_16")

    out_parent = tmp_path / "OggOut"
    wrong_neighbor = out_parent / "01 - Home Again [old]"
    wrong_neighbor.mkdir(parents=True)
    for o_nm in ("guitar.ogg", "bass.ogg", "drums.ogg", "vocals.ogg", "song.ogg"):
        (wrong_neighbor / o_nm).write_bytes(b"FAKE_NEIGHBOR_OGG")

    fresh_ogg_ref = tmp_path / "_fresh_encoded_ref.ogg"
    sf.write(str(fresh_ogg_ref), y_piano_sig, sr_ogg, format="OGG", subtype="VORBIS")
    fresh_encoded_ogg_bytes = fresh_ogg_ref.read_bytes()

    copied_sources: list[str] = []

    def _fake_subproc_run(cmd, check=True, **kw):
        copied_sources.append(os.path.basename(cmd[-6]))
        with open(cmd[-1], "wb") as f_out:
            f_out.write(fresh_encoded_ogg_bytes)

    monkeypatch.setattr(pkg, "find_ffmpeg_executable", lambda: "fake_ffmpeg")
    monkeypatch.setattr(pkg.subprocess, "run", _fake_subproc_run)
    target_home = out_parent / "01 - Home [new]"
    pkg.convert_stems_to_ogg(
        stem_dir=str(ogg_stems),
        out_dir=str(target_home),
        song_id="01 - Home",
        include_keys=False,
        include_vocals=True,
        fold_skipped_piano_into_song=True,
    )
    assert "other_with_piano.wav" in copied_sources
    assert (target_home / "song.ogg").read_bytes() == fresh_encoded_ogg_bytes
    y_folded, _ = sf.read(str(ogg_stems / "other_with_piano.wav"), always_2d=True, dtype="float32")
    assert float(np.sqrt(np.mean(y_folded ** 2))) > 0.20

    # `write_song_ini` with `chart_score` computes dynamic CSC tier instead of hardcoded 3/2
    dense_gtr_evs = [
        pt.TempoEvent(0, 160.0, tk=0),
        pt.MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1),
    ] + [
        pt.NoteEvent(2880 + k * 120, 96 + (k % 5), 60, 96, tk=1, ch=1)
        for k in range(60)
    ]
    dense_score = pt.EventList(dense_gtr_evs, duration=12000)
    pkg.write_song_ini(
        out_dir=str(target_home),
        name="Home",
        artist="Artist",
        album="Album",
        genre="Rock",
        year="2026",
        song_length_ms=15000,
        active_tracks={"PART GUITAR"},
        chart_score=dense_score,
    )
    ini_txt = (target_home / "song.ini").read_text(encoding="utf-8")
    assert "diff_guitar = 3\n" not in ini_txt


def test_v544_upgrades_1_through_7(tmp_path, monkeypatch, capsys):
    """
    Comprehensive v5.4.4 unit tests covering Upgrades 1 through 7:
      1. `chart_hints.json` loader/merger, wildcard/profile/parts resolver, and zero-config pre-flight stem routing.
      2. Dual-Guitar Voice Split (`extract_dual_guitar_rhythm_split`) for drumless/bassless acoustic duos.
      3. Expert Bass Long-Sustain 2-Note Chords (`enrich_bass_long_sustain_chords` + Hard/Medium/Easy single-note reduction + CARV legality).
      4. Split-Hand Piano LH/RH CQT recovery, Smart Overtone Guard, `synth_lead` direct `other.wav` transcription, and `PART GUITAR` mirroring.
      5. Piano Cross-Bleed Dominance Gate, Windowed `other.wav` Guitar Rescue + Periodic Strum detection, and Sub-200 Hz Bass Rising-Edge Phase-Lock.
      6. Version-Safe Lyric Sync Guard (`evaluate_lrclib_version_sync_guard` + Stage 5 `.lrc` desync fallback to Tier 2).
      7. Instant MIDI-Only Re-Compilation (skipping existing `.ogg > 10 KB`, stale `.ogg` removal, `--reencode-audio`, `--profile`, `--workers`, `v5.4.4`).
    """
    import json
    import sys
    import soundfile as sf
    import pytakt as pt
    from pytakt.event import NoteEvent

    import auditor as aud
    import autocharter as ac
    import bass_charter as bc
    import fetch_lyrics as fl
    import guitar_and_bass as gab
    import guitar_charter as gc
    import keys_and_synths as ks
    import package_song as pkg
    import vocals_and_harmonies as vh

    assert ac.PIPELINE_VERSION == "v8.0.0"

    # ------------------------------------------------------------------
    # Upgrade 1: chart_hints.json loader, merger, profiles & zero-config stem ratio detection
    # ------------------------------------------------------------------
    root_hints_dir = tmp_path / "root_hints"
    local_hints_dir = tmp_path / "local_input"
    root_hints_dir.mkdir()
    local_hints_dir.mkdir()
    (root_hints_dir / "chart_hints.json").write_text(
        json.dumps(
            {
                "*Permanent*": {"profile": "acoustic_duo", "drums": False, "bass": "rhythm_split"},
                "*Homesick (Piano)*": {"profile": "piano_ballad", "guitar": False, "lyrics_guard": "strict_audio_align"},
            }
        ),
        encoding="utf-8",
    )
    (local_hints_dir / "chart_hints.json").write_text(
        json.dumps(
            {
                "*Lower the Heavens*": {"profile": "guitar_band_no_keys", "keys": False, "guitar_merge_other": True},
                "*Just Can't Get Enough*": {"profile": "synth_heavy", "keys": "synth_lead", "synth_to_guitar": True},
            }
        ),
        encoding="utf-8",
    )
    merged_hints = gab.load_chart_hints(root_dir=str(root_hints_dir), input_dir=str(local_hints_dir))
    assert "*Permanent*" in merged_hints and "*Lower the Heavens*" in merged_hints

    h_perm = gab.resolve_song_chart_hints("01 - Permanent", title="Permanent", hints_map=merged_hints)
    assert h_perm["profile"] == "acoustic_duo"
    assert h_perm["drums"] is False and h_perm["bass"] == "rhythm_split"

    h_home = gab.resolve_song_chart_hints("23 - Homesick (Piano)", hints_map=merged_hints)
    assert h_home["guitar"] is False and h_home["lyrics_guard"] == "strict_audio_align"

    h_cli = gab.resolve_song_chart_hints(
        "Unknown Song",
        hints_map=merged_hints,
        cli_profile="synth_heavy",
        cli_parts="keys,drums",
    )
    assert h_cli["keys"] == "synth_lead"
    assert h_cli["drums"] is True and h_cli["bass"] is False

    # Zero-config auto-drumless (< 2.0% mix RMS, no sub-120 Hz kicks) + auto-acoustic-duo (`rhythm_split`)
    sr_pf = 22050
    t_pf = np.arange(sr_pf * 6, dtype=np.float32) / float(sr_pf)
    duo_stems = tmp_path / "duo_stems"
    duo_stems.mkdir()
    # Polyphonic acoustic guitar (E2=82.4Hz + B3=246.9Hz + E4=329.6Hz)
    y_ac_gtr = (
        0.22 * np.sin(2.0 * np.pi * 82.41 * t_pf)
        + 0.18 * np.sin(2.0 * np.pi * 246.94 * t_pf)
        + 0.16 * np.sin(2.0 * np.pi * 329.63 * t_pf)
    ).astype(np.float32)
    y_tiny_clicks = (0.0015 * np.sin(2.0 * np.pi * 2400.0 * t_pf)).astype(np.float32)
    y_zero = np.zeros_like(t_pf)
    sf.write(str(duo_stems / "guitar.wav"), y_ac_gtr, sr_pf)
    sf.write(str(duo_stems / "other.wav"), 0.35 * y_ac_gtr, sr_pf)
    sf.write(str(duo_stems / "drums.wav"), y_tiny_clicks, sr_pf)
    sf.write(str(duo_stems / "bass.wav"), y_zero, sr_pf)
    sf.write(str(duo_stems / "piano.wav"), y_zero, sr_pf)
    sf.write(str(duo_stems / "vocals.wav"), y_zero, sr_pf)
    sf.write(str(duo_stems / "mix_padded.wav"), y_ac_gtr, sr_pf)

    auto_route = gab.detect_preflight_stem_routing(
        stem_dir=str(duo_stems),
        mix_wav=str(duo_stems / "mix_padded.wav"),
        resolved_hints=gab.resolve_song_chart_hints("Unlisted Acoustic Duo", hints_map={}),
    )
    assert auto_route["drums_enabled"] is False
    assert auto_route["reclaim_drumless_transients"] is True
    assert auto_route["bass_mode"] == "rhythm_split"
    assert auto_route["bass_enabled"] is True

    # Disabled-part re-routing checks (`piano_ballad` folds guitar into keys; `guitar_band_no_keys` folds keys into guitar)
    route_piano = gab.detect_preflight_stem_routing(
        stem_dir=str(duo_stems),
        mix_wav=str(duo_stems / "mix_padded.wav"),
        resolved_hints=h_home,
    )
    assert route_piano["guitar_enabled"] is False
    assert route_piano["fold_guitar_into_keys"] is True

    h_lower = gab.resolve_song_chart_hints("05 - Lower the Heavens", hints_map=merged_hints)
    route_lower = gab.detect_preflight_stem_routing(
        stem_dir=str(duo_stems),
        mix_wav=str(duo_stems / "mix_padded.wav"),
        resolved_hints=h_lower,
    )
    assert route_lower["keys_enabled"] is False
    assert route_lower["fold_disabled_keys_into_guitar"] is True
    assert route_lower["guitar_merge_other"] is True

    # ------------------------------------------------------------------
    # Upgrade 2: Dual-Guitar Voice Split (`extract_dual_guitar_rhythm_split`)
    # ------------------------------------------------------------------
    sr_sp = 22050
    dur_sp = 10.0
    n_sp = int(sr_sp * dur_sp)
    t_sp = np.arange(n_sp, dtype=np.float32) / float(sr_sp)
    y_split_gtr = np.zeros(n_sp, dtype=np.float32)
    y_split_drm = np.zeros(n_sp, dtype=np.float32)
    low_freqs = [82.41, 110.00, 98.00, 123.47]   # E2, A2, G2, B2
    high_freqs = [329.63, 392.00, 440.00, 493.88]  # E4, G4, A4, B4
    for step_idx, onset_s in enumerate(np.arange(2.75, 9.25, 0.50)):
        i0 = int(onset_s * sr_sp)
        i1 = min(n_sp, i0 + int(0.42 * sr_sp))
        seg_t = np.arange(i1 - i0, dtype=np.float32) / float(sr_sp)
        env = np.exp(-3.5 * seg_t)
        f_lo = low_freqs[step_idx % len(low_freqs)]
        f_hi = high_freqs[(step_idx + 1) % len(high_freqs)]
        y_split_gtr[i0:i1] += env * (
            0.35 * np.sin(2.0 * np.pi * f_lo * seg_t)
            + 0.32 * np.sin(2.0 * np.pi * f_hi * seg_t)
        )
        click_len = min(i1 - i0, int(0.02 * sr_sp))
        y_split_drm[i0 : i0 + click_len] += 0.08 * np.sin(
            2.0 * np.pi * 2200.0 * seg_t[:click_len]
        )

    bt_sp = np.arange(0.0, dur_sp + 0.5, 0.5, dtype=np.float64)
    bk_sp = np.arange(len(bt_sp), dtype=np.int64) * 480
    sf.write(str(duo_stems / "split_mix.wav"), y_split_gtr, sr_sp)
    up_evs, lo_evs, split_cqt, sp_stats = bc.extract_dual_guitar_rhythm_split(
        y_guitar=y_split_gtr,
        y_drums=y_split_drm,
        mix_wav=str(duo_stems / "split_mix.wav"),
        sr=sr_sp,
        beat_times=bt_sp,
        beat_ticks=bk_sp,
        reclaim_drums_transients=True,
    )
    assert len(up_evs) >= 4 and len(lo_evs) >= 4
    mean_up_p = float(np.mean([min(e["pitches"]) for e in up_evs]))
    mean_lo_p = float(np.mean([max(e["pitches"]) for e in lo_evs]))
    assert mean_up_p > mean_lo_p, f"Expected Upper Voice pitch ({mean_up_p}) > Lower Voice pitch ({mean_lo_p})"

    # ------------------------------------------------------------------
    # Upgrade 3: Expert Bass Long-Sustain 2-Note Chords + Hard/Med/Easy Single-Note Strip
    # ------------------------------------------------------------------
    assert bc.select_bass_2note_chord_shape(0, [40, 47]) == [0, 2]
    assert bc.select_bass_2note_chord_shape(3, [43, 47]) == [3, 4]
    # Build 8 eligible long-sustain bass notes (2 bars apart so 2-bar cooldown permits <= 25% = 2 chords)
    # plus fast 8th-note run notes that must NEVER become chords
    sustain_in = []
    for bar_i in range(0, 16, 2):
        t_b = (bar_i + 2) * 1920  # >= 3840 (> 2.50s at 120 BPM)
        sustain_in.append(
            {
                "tick": t_b,
                "tick_raw": float(t_b),
                "pitches": [40 + (bar_i % 5)],
                "raw_dur": 960,  # 2.0 beats >= 1.5 beats
                "attack_rms": 0.25,
                "sub_rms": 0.25,
                "secondary_harmonic_ratio": 0.48 if (bar_i % 4 == 0) else 0.0,
                "secondary_harmonic_interval": 7,
            }
        )
    # Add fast 8th-note run in bar 20 (must NOT trigger chords)
    for step8 in range(6):
        t8 = 20 * 1920 + step8 * 240
        sustain_in.append(
            {
                "tick": t8,
                "tick_raw": float(t8),
                "pitches": [40 + (step8 % 3)],
                "raw_dur": 240,
                "attack_rms": 0.30,
                "sub_rms": 0.30,
                "secondary_harmonic_ratio": 0.60,
            }
        )
    enriched_bass, b_ch_stats = bc.enrich_bass_long_sustain_chords(
        events=sustain_in,
        ticks_per_beat=480,
        rhythm_split=False,
        cooldown_bars=2,
        max_chord_share=0.25,
    )
    assert b_ch_stats["eligible_sustains"] == 8
    assert 1 <= b_ch_stats["upgraded_chords"] <= 2
    chord_ticks = [int(e["tick"]) for e in enriched_bass if len(e["pitches"]) == 2]
    assert len(chord_ticks) == b_ch_stats["upgraded_chords"]
    assert all(t < 20 * 1920 for t in chord_ticks)
    if len(chord_ticks) == 2:
        assert abs(chord_ticks[1] - chord_ticks[0]) >= 3840

    bt_b = np.arange(0, 120, dtype=np.int64) * 480
    bass_trk, _, _, bass_trk_stats = bc.build_bass_5lane_track(
        enriched_bass, beat_ticks=bt_b, global_bpm=120.0, tk=1, ch=1
    )
    assert bass_trk_stats["chords"] >= 1
    # Verify Hard (84-88), Medium (72-76), and Easy (60-64) have ZERO chords on PART BASS
    for lo_p, hi_p in ((84, 88), (72, 76), (60, 64)):
        by_t: dict[int, list[int]] = {}
        for ev in bass_trk:
            if isinstance(ev, NoteEvent) and lo_p <= int(ev.n) <= hi_p:
                by_t.setdefault(int(ev.t), []).append(int(ev.n))
        assert all(len(v) == 1 for v in by_t.values())

    # Verify CARV auditor passes Expert Bass 2-note sustain chords cleanly
    valid_bass_evs = (
        [
            pt.TempoEvent(0, 120.0, tk=0),
            pt.MetaEvent(0, pt.M_TIMESIG, b"\x04\x02\x18\x08", tk=0),
            pt.MetaEvent(0, pt.M_TRACKNAME, "PART BASS", tk=1),
            pt.MetaEvent(0, pt.M_TRACKNAME, "EVENTS", tk=2),
            pt.MetaEvent(56000, pt.M_TEXT, "[end]", tk=2),
            pt.MetaEvent(0, pt.M_TRACKNAME, "BEAT", tk=3),
            pt.NoteEvent(0, 12, 120, 96, tk=3, ch=0),
            pt.NoteEvent(480, 13, 120, 96, tk=3, ch=0),
        ]
        + list(bass_trk)
    )
    valid_bass_score = pt.EventList(valid_bass_evs, duration=56000)
    carv_bass = aud.compute_carv_scorecard(valid_bass_score)
    assert carv_bass["total_illegal_chords"] == 0

    # ------------------------------------------------------------------
    # Upgrade 4: Split-Hand LH/RH Piano Recovery, Smart Overtone Guard & Synth-Lead + Guitar Mirror
    # ------------------------------------------------------------------
    sr_k = 22050
    dur_k = 8.0
    n_k = int(sr_k * dur_k)
    t_k = np.arange(n_k, dtype=np.float32) / float(sr_k)
    # Heavy sustained Left-Hand C2 (65.41 Hz) + G2 (98.0 Hz) chord + quiet Right-Hand attacks (C3 octave 2*C2=130.8Hz/C5=523.25Hz, E5=659.25Hz, G5=783.99Hz)
    y_lh_heavy = np.zeros(n_k, dtype=np.float32)
    i_lh0 = int(3.0 * sr_k)
    y_lh_heavy[i_lh0:] = (
        0.42 * np.sin(2.0 * np.pi * 65.41 * t_k[: n_k - i_lh0])
        + 0.36 * np.sin(2.0 * np.pi * 98.00 * t_k[: n_k - i_lh0])
    )
    y_rh_other = np.zeros(n_k, dtype=np.float32)
    for idx_rh, (t_on_rh, f_rh) in enumerate([(3.5, 523.25), (4.0, 659.25), (4.5, 783.99), (5.0, 880.00)]):
        ir0 = int(t_on_rh * sr_k)
        ir1 = min(n_k, ir0 + int(0.35 * sr_k))
        st_r = np.arange(ir1 - ir0, dtype=np.float32) / float(sr_k)
        # Put half in piano.wav (quiet) and half in other.wav (Demucs RH piano bleed)
        tone_rh = (0.06 * np.exp(-4.0 * st_r) * np.sin(2.0 * np.pi * f_rh * st_r)).astype(np.float32)
        if idx_rh % 2 == 0:
            y_lh_heavy[ir0:ir1] += tone_rh
        else:
            y_rh_other[ir0:ir1] += 2.2 * tone_rh

    bt_k = np.arange(0.0, dur_k + 0.5, 0.5, dtype=np.float64)
    bk_k = np.arange(len(bt_k), dtype=np.int64) * 480
    t2tk_fn, tk2bpm_fn = ks.make_tempo_interpolators(bt_k, bk_k, 120.0)
    k_evs = ks.extract_playable_keys_cqt(
        y_keys=y_lh_heavy,
        sr=sr_k,
        time_to_tick_fn=t2tk_fn,
        tick_to_bpm_fn=tk2bpm_fn,
        y_other=y_rh_other,
        keys_mode="two_handed_boost",
    )
    all_k_pitches = [p for ev in k_evs for p in ev.raw_pitches]
    assert any(p >= 72 for p in all_k_pitches), f"Expected RH C5+ pitches (>=72) recovered over loud LH chord, got {all_k_pitches}"

    # Synth-Lead mode detection & direct `other.wav` transcription + mirror to `PART GUITAR`
    synth_dir = tmp_path / "synth_stems"
    synth_dir.mkdir()
    y_synth_other = np.zeros(n_k, dtype=np.float32)
    for st_i, on_s in enumerate(np.arange(3.0, 7.25, 0.25)):
        is0 = int(on_s * sr_k)
        is1 = min(n_k, is0 + int(0.18 * sr_k))
        st_s = np.arange(is1 - is0, dtype=np.float32) / float(sr_k)
        f0_s = [261.63, 329.63, 392.00, 523.25][st_i % 4]
        # Staccato sawtooth-like harmonic stack (f0 + 2f0 + 3f0)
        y_synth_other[is0:is1] += np.exp(-6.0 * st_s) * (
            0.30 * np.sin(2.0 * np.pi * f0_s * st_s)
            + 0.18 * np.sin(2.0 * np.pi * 2.0 * f0_s * st_s)
            + 0.11 * np.sin(2.0 * np.pi * 3.0 * f0_s * st_s)
        )
    y_sil_k = np.zeros(n_k, dtype=np.float32)
    sf.write(str(synth_dir / "piano.wav"), y_sil_k, sr_k)
    sf.write(str(synth_dir / "guitar.wav"), y_sil_k, sr_k)
    sf.write(str(synth_dir / "other.wav"), y_synth_other, sr_k)
    sf.write(str(synth_dir / "mix_padded.wav"), y_synth_other, sr_k)

    probe_sl = ks.detect_synth_lead_mode(
        y_piano=y_sil_k, y_other=y_synth_other, y_guitar=y_sil_k, sr=sr_k
    )
    assert probe_sl["synth_lead"] is True

    k_trk_sl, _, _, k_stats_sl, k_evs_sl = ks.transcribe_and_build_keys_track(
        piano_wav=str(synth_dir / "piano.wav"),
        beat_times=bt_k,
        beat_ticks=bk_k,
        global_bpm=120.0,
        other_wav=str(synth_dir / "other.wav"),
        guitar_wav=str(synth_dir / "guitar.wav"),
        mix_wav=str(synth_dir / "mix_padded.wav"),
        keys_mode="auto",
    )
    assert k_stats_sl["synth_lead"] is True
    assert k_stats_sl["playable_gems"] >= 6

    mir_trk, _, _, mir_stats = ks.compile_key_events_to_guitar_mirror_track(
        key_events=k_evs_sl, beat_ticks=bk_k, global_bpm=120.0, tk=1, ch=0
    )
    assert mir_stats["playable_gems"] >= 6
    assert mir_stats["mirrored_from_synth_lead"] is True

    # ------------------------------------------------------------------
    # Upgrade 5: Piano Dominance Gate, Windowed `other.wav` Guitar Rescue & Sub-200 Hz Bass Phase-Lock
    # ------------------------------------------------------------------
    sr_g = 22050
    n_g = sr_g * 6
    t_g = np.arange(n_g, dtype=np.float32) / float(sr_g)
    # First 3s: loud piano hammer attacks + faint coinciding bleed in guitar.wav -> MUST mute
    # Last 3s: loud independent sustained guitar -> MUST NOT mute
    y_p_dom = np.zeros(n_g, dtype=np.float32)
    y_g_bleed = np.zeros(n_g, dtype=np.float32)
    for p_on in np.arange(0.25, 2.75, 0.50):
        ip0 = int(p_on * sr_g)
        ip1 = min(sr_g * 3, ip0 + int(0.35 * sr_g))
        tp_s = np.arange(ip1 - ip0, dtype=np.float32) / float(sr_g)
        hammer = np.exp(-6.0 * tp_s) * np.sin(2.0 * np.pi * 440.0 * tp_s)
        y_p_dom[ip0:ip1] += 0.45 * hammer
        y_g_bleed[ip0:ip1] += 0.08 * hammer
    y_g_bleed[sr_g * 3 :] = 0.35 * np.sin(2.0 * np.pi * 329.63 * t_g[sr_g * 3 :])

    dom_mask, dom_stats = gc.compute_piano_cross_bleed_dominance_mask(y_g_bleed, y_p_dom, sr=sr_g)
    mid_frame = len(dom_mask) // 2
    assert dom_stats["muted_windows"] >= 2
    assert np.any(dom_mask[:mid_frame])
    assert not np.any(dom_mask[mid_frame + 4 :])

    # Windowed `other.wav` Guitar Rescue + Periodic 8th/16th Strumming detection
    y_g_drop = np.zeros(n_g, dtype=np.float32)
    y_o_strum = np.zeros(n_g, dtype=np.float32)
    for st_on in np.arange(0.25, 5.75, 0.25):  # Periodic 8th-note strums at 120 BPM
        is0 = int(st_on * sr_g)
        is1 = min(n_g, is0 + int(0.16 * sr_g))
        ts_s = np.arange(is1 - is0, dtype=np.float32) / float(sr_g)
        strum_wv = np.exp(-9.0 * ts_s) * (
            0.25 * np.sin(2.0 * np.pi * 330.0 * ts_s)
            + 0.20 * np.sin(2.0 * np.pi * 660.0 * ts_s)
            + 0.15 * np.sin(2.0 * np.pi * 1320.0 * ts_s)
        )
        y_o_strum[is0:is1] += strum_wv
    y_rescued, strum_mask, resc_stats = gc.rescue_windowed_other_guitar_and_strums(
        y_guitar=y_g_drop,
        y_other=y_o_strum,
        y_piano=np.zeros(n_g, dtype=np.float32),
        sr=sr_g,
    )
    assert resc_stats["rescued_windows"] >= 1
    assert float(np.sqrt(np.mean(y_rescued ** 2))) > 0.02
    assert bool(np.any(strum_mask))

    # Sub-200 Hz Bass Rising-Edge Foot (20% peak attack slope) Phase-Lock
    y_warm_bass = np.zeros(sr_g * 5, dtype=np.float32)
    true_foot_sec = 3.00
    if0 = int(true_foot_sec * sr_g)
    swell_len = int(0.12 * sr_g)  # Slow 120ms vintage attack ramp peaking at ~3.12s
    ramp = np.linspace(0.0, 1.0, swell_len, dtype=np.float32) ** 2
    sustain_tail = np.exp(-2.0 * np.arange(sr_g, dtype=np.float32) / float(sr_g))
    env_wb = np.concatenate([ramp, sustain_tail])
    t_wb = np.arange(len(env_wb), dtype=np.float32) / float(sr_g)
    y_warm_bass[if0 : if0 + len(env_wb)] = 0.45 * env_wb * np.sin(2.0 * np.pi * 82.41 * t_wb)
    late_peak_frame = int(round((true_foot_sec + 0.085) * sr_g / 512.0))
    aligned_secs, pl_stats = bc.align_bass_onsets_to_sub200_rising_edge(
        y_bass_raw=y_warm_bass,
        onset_frames=np.array([late_peak_frame], dtype=np.int64),
        sr=sr_g,
        hop_length=512,
    )
    assert pl_stats["aligned_count"] == 1
    assert pl_stats["mean_backshift_ms"] > 10.0
    assert float(aligned_secs[0]) < (true_foot_sec + 0.055)

    # ------------------------------------------------------------------
    # Upgrade 6: Version-Safe Lyric Sync Guard (`fetch_lyrics` + Stage 5 `.lrc` -> Tier 2 fallback)
    # ------------------------------------------------------------------
    dg_piano, reason_piano = fl.evaluate_lrclib_version_sync_guard(
        song_id="23 - Homesick (Piano)",
        track_name="Homesick (Piano)",
        unpadded_duration_sec=218.0,
        record={"trackName": "Homesick", "duration": 215.8},  # 2.2s > 1.5s & missing 'piano' modifier
    )
    assert dg_piano is True and "piano" in reason_piano.lower()

    dg_dur, _ = fl.evaluate_lrclib_version_sync_guard(
        song_id="01 - Song",
        track_name="Song",
        unpadded_duration_sec=200.0,
        record={"trackName": "Song", "duration": 205.5},  # 5.5s > 3.0s
    )
    assert dg_dur is True

    dg_ok, _ = fl.evaluate_lrclib_version_sync_guard(
        song_id="01 - Song",
        track_name="Song",
        unpadded_duration_sec=200.0,
        record={"trackName": "Song", "duration": 201.0},
    )
    assert dg_ok is False

    # Stage 5 `.lrc` desync fallback to Tier 2 alignment
    sr_v = 22050
    y_vox_test = np.zeros(sr_v * 12, dtype=np.float32)
    # Vocal phrase active ONLY between 7.0s and 10.5s, whereas .lrc claims lines at 1.0s, 2.2s, 3.4s (100% silent!)
    iv0, iv1 = int(7.0 * sr_v), int(10.5 * sr_v)
    tv_s = np.arange(iv1 - iv0, dtype=np.float32) / float(sr_v)
    y_vox_test[iv0:iv1] = 0.30 * np.sin(2.0 * np.pi * 261.63 * tv_s)
    bad_lrc_path = tmp_path / "desynced.lrc"
    bad_lrc_path.write_text(
        "[00:01.00] First line way too early\n"
        "[00:02.20] Second line in dead silence\n"
        "[00:03.40] Third line also desynced\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    bundle_fb = vh.parse_and_align_lyrics_file(
        lyrics_path=str(bad_lrc_path),
        y_formant=y_vox_test,
        phrase_spans=[(7.0, 10.5)],
        formatter=vh.LyricFormatter(),
        sr=sr_v,
        hop_length=256,
        y_vox=y_vox_test,
        stem_dir=str(tmp_path),
    )
    captured_out = capsys.readouterr().out
    assert "⚠️ Tier 1 .lrc desync detected; falling back to Tier 2 CTC Forced Alignment via _mms_fa_emissions.npy" in captured_out
    assert bundle_fb is not None and "Tier 2" in bundle_fb.source_tier
    assert len(bundle_fb.lead_words) >= 3 and all(w.start_sec >= 6.5 for w in bundle_fb.lead_words)

    # ------------------------------------------------------------------
    # Upgrade 7: Instant MIDI-Only Re-Compilation (skip existing `.ogg > 10 KB` + stale removal + CLI flags)
    # ------------------------------------------------------------------
    u7_stems = tmp_path / "u7_stems"
    u7_out = tmp_path / "u7_out"
    u7_stems.mkdir()
    u7_out.mkdir()
    sr_u7 = 44100
    rng_u7 = np.random.default_rng(7)
    t_u7 = np.linspace(0.0, 2.5, int(2.5 * sr_u7), endpoint=False, dtype=np.float32)
    y_u7 = np.column_stack(
        [
            0.12 * np.sin(2.0 * np.pi * 440.0 * t_u7) + 0.02 * rng_u7.standard_normal(len(t_u7), dtype=np.float32),
            0.12 * np.sin(2.0 * np.pi * 554.37 * t_u7) + 0.02 * rng_u7.standard_normal(len(t_u7), dtype=np.float32),
        ]
    ).astype(np.float32)
    y_u7_silent = np.zeros((len(t_u7), 2), dtype=np.float32)
    for w_nm in ("guitar.wav", "bass.wav", "piano.wav", "vocals.wav", "other.wav"):
        sf.write(str(u7_stems / w_nm), y_u7, sr_u7, subtype="PCM_16")
    sf.write(str(u7_stems / "drums.wav"), y_u7_silent, sr_u7, subtype="PCM_16")

    ref_u7_ogg = tmp_path / "_ref_u7.ogg"
    sf.write(str(ref_u7_ogg), y_u7, sr_u7, format="OGG", subtype="VORBIS")
    big_ogg_payload = ref_u7_ogg.read_bytes()
    assert len(big_ogg_payload) > 10240
    ref_u7_reenc = tmp_path / "_ref_u7_reenc.ogg"
    sf.write(str(ref_u7_reenc), (0.85 * y_u7).astype(np.float32), sr_u7, format="OGG", subtype="VORBIS")
    reencoded_ogg_payload = ref_u7_reenc.read_bytes()
    assert reencoded_ogg_payload != big_ogg_payload

    for o_nm in ("guitar.ogg", "bass.ogg", "drums.ogg", "keys.ogg", "vocals.ogg", "song.ogg"):
        (u7_out / o_nm).write_bytes(big_ogg_payload)

    ffmpeg_calls: list[list[str]] = []

    def _spy_ffmpeg(cmd, check=True, **kw):
        ffmpeg_calls.append(list(cmd))
        with open(cmd[-1], "wb") as f_o:
            f_o.write(reencoded_ogg_payload)

    monkeypatch.setattr(pkg, "find_ffmpeg_executable", lambda: "fake_ffmpeg")
    monkeypatch.setattr(pkg.subprocess, "run", _spy_ffmpeg)

    # Pass 1: Recompile with drums disabled (`include_drums=False`) and `reencode_audio=False`:
    #   - MUST skip all active existing `.ogg > 10 KB` (`0` ffmpeg calls)
    #   - MUST remove stale `drums.ogg`
    pkg.convert_stems_to_ogg(
        stem_dir=str(u7_stems),
        out_dir=str(u7_out),
        song_id="01 - Permanent",
        include_keys=True,
        include_vocals=True,
        include_guitar=True,
        include_bass=True,
        include_drums=False,
        reencode_audio=False,
    )
    assert len(ffmpeg_calls) == 0
    assert not (u7_out / "drums.ogg").exists()
    assert (u7_out / "guitar.ogg").read_bytes() == big_ogg_payload

    # Pass 2: With `reencode_audio=True`, MUST re-encode active stems concurrently
    pkg.convert_stems_to_ogg(
        stem_dir=str(u7_stems),
        out_dir=str(u7_out),
        song_id="01 - Permanent",
        include_keys=False,
        include_vocals=False,
        include_guitar=True,
        include_bass=False,
        include_drums=False,
        reencode_audio=True,
    )
    assert len(ffmpeg_calls) == 2  # guitar.ogg + song.ogg
    assert (u7_out / "guitar.ogg").read_bytes() == reencoded_ogg_payload

    # Verify CLI flags `--profile`, `--reencode-audio`, `--workers` on `autocharter.parse_args()`
    monkeypatch.setattr(
        sys,
        "argv",
        ["autocharter.py", "--profile", "acoustic_duo", "--reencode-audio", "--workers", "3"],
    )
    parsed_ac = ac.parse_args()
    assert parsed_ac.profile == "acoustic_duo"
    assert parsed_ac.reencode_audio is True
    assert parsed_ac.workers == 3


def test_stage5_early_lyric_safeguards(tmp_path, monkeypatch):
    """
    Verify Stage 5 Early-Lyric Safeguards in `vocals_and_harmonies.py`:
      1. Stale `_mms_fa_emissions.npy` Duration Validation Guard (`abs(npy_dur - audio_dur) > 0.15s`)
         and zero-drift 30s chunking with 80-sample conv lookahead.
      2. 20ms True Voiced Singing Gate + Pre-Vocal Bleed & `>= 1.0s` Instrumental-Gap CTC Blank Masking.
      3. Word Onset Rising-Edge Snap (`> 80 ms` pre-attack tail -> snaps forward to `25%` local peak RMS).
    """
    import torch
    import vocals_and_harmonies as vh

    # 1. Stale `.npy` Duration Validation Guard + Drift-Free Chunking
    sr_c = 16000
    dur_c = 35.0  # Crosses a 30s chunk boundary -> 1750 exact 20ms frames
    y_c = np.zeros(int(sr_c * dur_c), dtype=np.float32)
    stem_c = tmp_path / "ctc_guard"
    stem_c.mkdir()

    # Write a stale `.npy` corresponding to 32.30s (diff = -2.70s > 0.15s)
    stale_npy = stem_c / "_mms_fa_emissions.npy"
    np.save(str(stale_npy), np.full((1615, 8), -3.0, dtype=np.float16))

    model_calls = {"n": 0}

    def _fake_w2v_model(wav_t: torch.Tensor):
        model_calls["n"] += 1
        n_samp = int(wav_t.shape[-1])
        n_out = max(1, (n_samp - 400) // 320 + 1)
        out = torch.full((1, n_out, 8), -2.5, dtype=torch.float32)
        out[:, :, 0] = -0.1
        return out, None

    fake_dict = {"-": 0, "a": 1, "e": 2, "i": 3, "o": 4, "u": 5, "s": 6, "t": 7}
    monkeypatch.setattr(vh, "_get_mms_fa_bundle", lambda: (_fake_w2v_model, fake_dict))

    em_recomputed, _ = vh._get_or_compute_ctc_emissions(y_c, sr=sr_c, stem_dir=str(stem_c))
    assert em_recomputed is not None
    assert model_calls["n"] == 2  # Two 30s chunks (0..30s and 30..35s)
    assert em_recomputed.shape == (1750, 8)  # Exact 35.00s (zero boundary frame loss!)

    # Second load with fresh 35.00s `.npy` must hit cache (0 extra model calls)
    em_cached, _ = vh._get_or_compute_ctc_emissions(y_c, sr=sr_c, stem_dir=str(stem_c))
    assert em_cached is not None and em_cached.shape == (1750, 8)
    assert model_calls["n"] == 2

    # 2. 20ms True Voiced Singing Gate & CTC Blank Masking
    sr_v = 22050
    dur_v = 6.0
    n_ctc = int(round(dur_v / vh.CTC_FRAME_SEC))  # 300 frames
    t_v = np.arange(int(sr_v * dur_v), dtype=np.float32) / float(sr_v)
    y_vox = np.zeros_like(t_v)
    # 0.2..1.5s: faint high-frequency unvoiced breath/pick hiss at 5500 Hz (outside 200-3500 Hz band)
    m_hiss = (t_v >= 0.20) & (t_v <= 1.50)
    y_vox[m_hiss] = 0.045 * np.sin(2.0 * np.pi * 5500.0 * t_v[m_hiss])
    # 2.00..2.90s: first true voiced singing phrase (330 Hz)
    m_sing1 = (t_v >= 2.00) & (t_v <= 2.90)
    y_vox[m_sing1] = 0.35 * np.sin(2.0 * np.pi * 330.0 * t_v[m_sing1])
    # 2.90..4.30s: 1.40s (>= 1.0s) instrumental gap
    # 4.30..5.40s: second voiced singing phrase (330 Hz)
    m_sing2 = (t_v >= 4.30) & (t_v <= 5.40)
    y_vox[m_sing2] = 0.35 * np.sin(2.0 * np.pi * 330.0 * t_v[m_sing2])

    gate_20ms, first_voiced_sec, _ = vh.compute_true_voiced_singing_gate_20ms(
        y_vox, sr=sr_v, n_ctc_frames=n_ctc
    )
    assert 1.92 <= first_voiced_sec <= 2.08

    raw_em = np.full((n_ctc, 8), -1.5, dtype=np.float32)
    masked_em, fb_mask = vh.mask_ctc_emissions_with_vocal_gate(
        raw_em, gate_20ms, first_voiced_sec=first_voiced_sec, pre_onset_pad_sec=0.05, min_gap_sec=1.0
    )
    # Frames well before first_voiced_sec - 0.05s (e.g. 0.0s..1.80s -> frames 0..90) must be blank=0.0, non-blank=-10.0
    assert np.all(masked_em[:90, 0] == 0.0)
    assert np.all(masked_em[:90, 1:] == -10.0)
    # Frames inside the 1.40s instrumental gap (e.g. 3.20s..4.10s -> frames 160..205) must also be masked
    assert np.all(masked_em[160:205, 0] == 0.0)
    assert np.all(masked_em[160:205, 1:] == -10.0)
    # Active singing frames (e.g. 2.20s..2.70s -> frames 110..135) must remain unmasked (-1.5)
    assert np.all(masked_em[110:135, 1] == -1.5)

    # 3. Word Onset Rising-Edge Snap (> 80ms pre-attack tail -> snaps to 25% of local peak RMS)
    frame_sec = 0.010  # 10ms RMS grid
    rms_env = np.full(300, 0.002, dtype=np.float32)
    # Word 'construction' assigned 1.00..1.90s by CTC, but true vocal attack rises at 1.16..1.22s (peak=0.20 at 1.24s)
    # 25% of 0.20 = 0.05 -> crossed at 1.18s (+180ms > 80ms after 1.00s)
    rms_env[115:125] = np.linspace(0.002, 0.200, 10, dtype=np.float32)
    rms_env[125:185] = 0.16
    words_in = [
        vh.TimedWord(
            text="construction",
            start_sec=1.00,
            end_sec=1.90,
            phrase_id=0,
            syllable_spans=[("con-", 1.00, 1.38), ("struc-", 1.40, 1.66), ("tion", 1.68, 1.90)],
        )
    ]
    snapped = vh.snap_words_to_vocal_rising_edge(words_in, rms_env=rms_env, frame_sec=frame_sec)
    assert 1.15 <= snapped[0].start_sec <= 1.20
    assert snapped[0].syllable_spans is not None
    assert abs(snapped[0].syllable_spans[0][1] - snapped[0].start_sec) <= 1e-6
    assert snapped[0].syllable_spans[0][2] <= snapped[0].syllable_spans[1][1]
    assert snapped[0].syllable_spans[1][2] <= snapped[0].syllable_spans[2][1]


def test_v544_colab_npy_resampling_and_vocals_false_hints(tmp_path, monkeypatch):
    """
    Verify Final v5.4.4 Refinements:
      1. Colab GPU `_mms_fa_emissions.npy` Time-Axis Resampling (`duration_diff <= 0.50s`
         resamples to `expected_frames`, re-normalizes via `log_softmax`, overwrites `.npy`
         atomically, and executes 0 CPU `MMS_FA` neural network forward passes;
         `duration_diff > 0.50s` invalidates and recomputes).
      2. `resolve_song_chart_hints()` matching against `artist` metadata (`*Moonlit Sailor*`,
         `*Lumineers*`), `"vocals": false` Stage 5 skip via `_resolved_chart_hints.json`,
         and stale `vocals.ogg` removal in `package_song.py`.
      3. Windows `--workers N` top-level worker picklability and `defer_shared_writes`
         parent-process CSV/Markdown aggregation.
    """
    import json
    import pickle
    import soundfile as sf
    import pytakt as pt
    import torch
    import autocharter as ac
    import guitar_and_bass as gb
    import package_song as pkg
    import vocals_and_harmonies as vh

    # --- 1. Colab `.npy` Time-Axis Resampling (`duration_diff = 0.24s <= 0.50s`) ---
    sr_c = 16000
    dur_c = 35.0  # 1750 exact 20ms frames
    y_c = np.zeros(int(sr_c * dur_c), dtype=np.float32)
    stem_c = tmp_path / "colab_resample"
    stem_c.mkdir()

    # Simulate a pre-lookahead Colab `.npy` missing 12 frames (1738 frames = 34.76s; diff = 0.24s <= 0.50s)
    src_frames = 1738
    colab_logits = np.linspace(-3.0, -0.5, src_frames * 8, dtype=np.float32).reshape(src_frames, 8)
    colab_npy = stem_c / "_mms_fa_emissions.npy"
    np.save(str(colab_npy), colab_logits.astype(np.float16))

    model_calls = {"n": 0}

    def _forbid_cpu_model(wav_t: torch.Tensor):
        model_calls["n"] += 1
        n_out = max(1, (int(wav_t.shape[-1]) - 400) // 320 + 1)
        return torch.full((1, n_out, 8), -2.0, dtype=torch.float32), None

    fake_dict = {"-": 0, "a": 1, "e": 2, "i": 3, "o": 4, "u": 5, "s": 6, "t": 7}
    monkeypatch.setattr(vh, "_get_mms_fa_bundle", lambda: (_forbid_cpu_model, fake_dict))

    em_resampled, ret_dict = vh._get_or_compute_ctc_emissions(y_c, sr=sr_c, stem_dir=str(stem_c))
    assert em_resampled is not None and ret_dict == fake_dict
    assert model_calls["n"] == 0  # Zero CPU MMS_FA forward passes!
    assert em_resampled.shape == (1750, 8)
    # Every row must be a valid log-probability distribution (`sum(exp(log_p)) == 1.0`)
    prob_sums = np.sum(np.exp(em_resampled), axis=1)
    assert np.allclose(prob_sums, 1.0, atol=1e-4)
    # Persisted `.npy` on disk must now match `expected_frames` (1750)
    persisted = np.load(str(colab_npy))
    assert persisted.shape == (1750, 8)

    # --- 2. Artist Wildcard Matching & `"vocals": false` Routing ---
    hints_map = gb.load_chart_hints(root_dir=ac.ROOT_DIR)
    # Match purely via `artist="Moonlit Sailor"` even with an unknown track title/ID
    ms_hints = gb.resolve_song_chart_hints(
        song_id="99 - Unlisted Instrumental",
        title="Unlisted Instrumental",
        artist="Moonlit Sailor",
        hints_map=hints_map,
    )
    assert "*Moonlit Sailor*" in ms_hints["matched_patterns"]
    assert ms_hints.get("vocals") is False
    assert ms_hints.get("keys") is False
    assert ms_hints.get("keys_enabled") is False
    assert ms_hints.get("profile") == "guitar_band_no_keys"
    assert ms_hints.get("fold_disabled_keys_into_guitar") is True
    assert ms_hints.get("guitar_merge_other") is True
    assert ms_hints.get("active_insts") == ["guitar", "bass", "drums"]

    lum_hints = gb.resolve_song_chart_hints(
        song_id="99 - Bonus Folk Track",
        title="Bonus Folk Track",
        artist="The Lumineers",
        hints_map=hints_map,
    )
    assert "*Lumineers*" in lum_hints["matched_patterns"]
    assert lum_hints.get("keys") == "two_handed_boost"
    assert lum_hints.get("guitar_merge_other") is True
    assert lum_hints.get("vocals") is not False

    # Verify `_resolved_chart_hints.json` with `"vocals": false` skips Stage 5 & deletes stale `vocals.ogg`
    inst_stems = tmp_path / "ms_stems"
    inst_out = tmp_path / "ms_out"
    inst_stems.mkdir()
    inst_out.mkdir()
    sr_w = 22050
    y_short = 0.05 * np.sin(2.0 * np.pi * 220.0 * (np.arange(sr_w * 4, dtype=np.float32) / sr_w))
    for s_nm in ("drums", "bass", "guitar", "piano", "other", "vocals"):
        sf.write(str(inst_stems / f"{s_nm}.wav"), y_short, sr_w)
    # Even if a stray `.txt` lyrics file and stale `vocals.ogg` exist, `"vocals": false` must suppress both
    (inst_stems / "lyrics.txt").write_text("Hello world\nSecond line\n", encoding="utf-8")
    routing_ms = gb.detect_preflight_stem_routing(str(inst_stems), resolved_hints=ms_hints)
    assert routing_ms["vocals_enabled"] is False
    (inst_stems / "_resolved_chart_hints.json").write_text(json.dumps(routing_ms), encoding="utf-8")

    # Build minimal Track 0 + PART GUITAR score and run `build_drum_fills_events_and_beat`
    beat_times = np.arange(0, 9, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 9, dtype=np.int64) * 480
    cond = gb.build_dynamic_conductor(beat_times, 120.0, "Moonlit Test", [("PART GUITAR", 1, 1)])
    gtr_ev = pt.EventList([pt.NoteEvent(2880, 96, 120, v=96, tk=1, ch=1)], duration=3840)
    final_sc, summary = pkg.build_drum_fills_events_and_beat(
        cond & gtr_ev,
        beat_times,
        beat_ticks,
        stem_dir=str(inst_stems),
        global_bpm=120.0,
        song_title="Moonlit Test",
        force_instrumental=False,  # Must still be forced instrumental by `_resolved_chart_hints.json`!
    )
    assert "PART VOCALS" not in summary["active_tracks"]
    assert summary["vocal_summary"]["active"] is False

    rng_inst = np.random.default_rng(19)
    y_inst_ogg = (y_short + 0.015 * rng_inst.standard_normal(len(y_short), dtype=np.float32)).astype(np.float32)
    ref_inst_ogg = tmp_path / "_ref_inst.ogg"
    sf.write(str(ref_inst_ogg), y_inst_ogg, sr_w, format="OGG", subtype="VORBIS")
    valid_inst_ogg_bytes = ref_inst_ogg.read_bytes()
    assert len(valid_inst_ogg_bytes) > 10240
    stale_vox_ogg = inst_out / "vocals.ogg"
    stale_vox_ogg.write_bytes(valid_inst_ogg_bytes)
    for keep_ogg in ("guitar.ogg", "song.ogg"):
        (inst_out / keep_ogg).write_bytes(valid_inst_ogg_bytes)
    with monkeypatch.context() as mp_inst:
        mp_inst.setattr(pkg, "find_ffmpeg_executable", lambda: None)
        pkg.convert_stems_to_ogg(
            stem_dir=str(inst_stems),
            out_dir=str(inst_out),
            song_id="99 - Unlisted Instrumental",
            include_keys=False,
            include_vocals=routing_ms["vocals_enabled"],
            include_guitar=True,
            include_bass=False,
            include_drums=False,
            reencode_audio=False,
        )
    assert not stale_vox_ogg.exists()
    assert (inst_out / "guitar.ogg").exists()
    assert (inst_out / "song.ogg").exists()

    # --- 3. Windows `--workers N` Picklability & Parent-Process Aggregation ---
    sample_payload = {
        "song": {"id": "01 - Permanent", "stem_dir": str(inst_stems)},
        "genre_arg": "auto",
        "insts": ["guitar", "bass", "drums", "keys"],
        "auto_skip_empty": True,
        "tag": "v544",
        "keep_versions": False,
        "intensity": "standard",
        "stem_mode": "6s",
        "reseparate": False,
        "ai_mode": "auto",
        "force_keys": False,
        "no_vocals": False,
        "refresh_drums": False,
        "refresh_grid": False,
        "vocals_only": False,
        "use_whisper": False,
        "lyrics_path": "",
        "playtest_mode": True,
        "profile": "",
        "parts_override": None,
        "custom_input_dir": "",
        "reencode_audio": False,
        "audit": True,
        "no_cache": False,
        "defer_shared_writes": True,
    }
    assert pickle.loads(pickle.dumps(ac._run_song_worker)) is ac._run_song_worker
    assert pickle.loads(pickle.dumps(sample_payload))["defer_shared_writes"] is True

    fake_bench_dir = tmp_path / "benchmarks_mp"
    fake_sc_dir = fake_bench_dir / "playtest_scorecards"
    fake_md = fake_bench_dir / "PLAYTEST_SONGS.md"
    monkeypatch.setattr(ac, "BENCHMARKS_DIR", str(fake_bench_dir))
    monkeypatch.setattr(ac, "PLAYTEST_SCORECARDS_DIR", str(fake_sc_dir))
    monkeypatch.setattr(ac, "PLAYTEST_SONGS_MD", str(fake_md))

    row_p = ac.record_audit_benchmark(
        song_id="Moonlit Test",
        genre_key="keys_indie",
        global_bpm=120.0,
        timestamp_str="2026-10-30 12:55",
        final_tag="mp_test",
        out_dir=str(inst_out),
        stage3_stdout="Global BPM: 120.0 | Genre Preset: keys_indie",
        audit_stdout="Audit passed.",
        gem_counts={"Expert": 250, "Hard": 180, "Medium": 120, "Easy": 80},
        playtest_mode=True,
        defer_shared_writes=True,
    )
    # Child worker (`defer_shared_writes=True`) writes isolated scorecard, NOT shared CSV/Markdown
    assert (fake_sc_dir / "Moonlit Test.txt").is_file()
    assert not (fake_bench_dir / "playtest_history.csv").exists()
    assert not fake_md.exists()

    # Main parent process flushes aggregated rows once
    ac._flush_audit_benchmark_rows([row_p])
    assert (fake_bench_dir / "playtest_history.csv").is_file()
    assert fake_md.is_file()
    assert "Moonlit Test" in fake_md.read_text(encoding="utf-8")


def test_v544_harm1_ensemble_pitched_to_talkie_phrase_gap_guard():
    """
    Regression test for `05 - Could This Be Love_`:
    1. When HARM2 call-and-response pitched notes bridge a HARM1 pitched -> talkie ('#') gap
       across a `MAX_ENSEMBLE_PHRASE_TICKS` split boundary, `build_phrase_markers_and_overdrive`
       must detect the HARM1-specific pitched-to-talkie transition (not masked by HARM2 in `all_tubes`)
       and enforce a >= 120-tick MIDI 105 phrase gap (or merge phrases) so `audit_vocal_tracks` passes.
    2. When a short 30-tick pitched note sits < 120 ticks before a talkie phrase such that tail-clamping
       cannot open 120 ticks without violating `GRID_64TH`, the two phrases merge cleanly with 0 CARV errors.
    """
    import pytakt as pt
    import vocals_and_harmonies as vh
    import auditor

    # Case 1: Exact `05 - Could This Be Love_` HARM1/HARM2 call-and-response layout around tick 149280
    lead_tubes = [
        vh.VocalNoteTube("Could", 64, 149.31, 149.61, phrase_id=10, unpitched=False, start_tick=149310, end_tick=149610),
        vh.VocalNoteTube("love", 64, 153.24, 153.72, phrase_id=10, unpitched=False, start_tick=153240, end_tick=153720),
        vh.VocalNoteTube("For#", 60, 155.52, 155.61, phrase_id=12, unpitched=True, start_tick=155520, end_tick=155610),
        vh.VocalNoteTube("real", 64, 156.00, 160.50, phrase_id=12, unpitched=False, start_tick=156000, end_tick=160500),
    ]
    harm2_tubes = [
        vh.VocalNoteTube("This#", 60, 153.75, 154.17, phrase_id=10, unpitched=True, start_tick=153750, end_tick=154170),
        vh.VocalNoteTube("could", 63, 154.32, 154.74, phrase_id=10, unpitched=False, start_tick=154320, end_tick=154740),
        vh.VocalNoteTube("be", 63, 154.77, 155.16, phrase_id=11, unpitched=False, start_tick=154770, end_tick=155160),
        vh.VocalNoteTube("love", 61, 155.19, 155.49, phrase_id=11, unpitched=False, start_tick=155190, end_tick=155490),
    ]

    ensemble_phrases = vh.build_phrase_markers_and_overdrive(
        lead_tubes, extra_harmony_tubes=harm2_tubes, max_end_tick=170000
    )
    solo_phrases = [
        sp
        for sp in ensemble_phrases
        if any(sp.start_tick <= n.start_tick and n.end_tick <= sp.end_tick for n in lead_tubes)
    ]
    vox_trk = vh.build_pytakt_vocal_track("PART VOCALS", 5, 4, lead_tubes, solo_phrases, include_overdrive=True)
    h1_trk = vh.build_pytakt_vocal_track("HARM1", 6, 5, lead_tubes, ensemble_phrases, include_overdrive=True)
    h2_trk = vh.build_pytakt_vocal_track("HARM2", 7, 6, harm2_tubes, ensemble_phrases, include_overdrive=False)

    score = pt.EventList()
    for trk in (vox_trk, h1_trk, h2_trk):
        for ev in trk:
            score.append(ev)
    assert auditor.audit_vocal_tracks(score) == []

    # Case 2: Unclampable 30-tick pitched note sitting 30 ticks before a talkie phrase -> merges cleanly
    tight_tubes = [
        vh.VocalNoteTube("Sing", 64, 10.00, 10.45, phrase_id=1, unpitched=False, start_tick=10000, end_tick=10450),
        vh.VocalNoteTube("it", 65, 10.48, 10.51, phrase_id=1, unpitched=False, start_tick=10480, end_tick=10510),
        vh.VocalNoteTube("Now#", 60, 10.54, 11.10, phrase_id=2, unpitched=True, start_tick=10540, end_tick=11100),
    ]
    tight_phrases = vh.build_phrase_markers_and_overdrive(tight_tubes, max_end_tick=20000)
    tight_trk = vh.build_pytakt_vocal_track("PART VOCALS", 5, 4, tight_tubes, tight_phrases, include_overdrive=True)
    assert auditor.audit_vocal_tracks(tight_trk) == []


def test_v550_complete_rbn_c3_overhaul(tmp_path):
    """
    Comprehensive v5.5.0 RBN / C3 Overhaul Verification Suite across Parts 1-5:
      - Part 1: Harmonix Pro-Keys-First Piano (`PART REAL_KEYS_X/H/M/E` + `PART KEYS_ANIM_RH/LH` -> `PART KEYS`),
                Active Left-Hand Handoff, Viterbi 10-white-key viewports (`0,2,4,5,7,9`), Skyline+Centroid 22-state
                5-Lane compiler, polyphonic ghost-piano protection, and `diff_keys_real` in `song.ini`.
      - Part 2: Pro Drum Ergonomics (`DRUM_ENGINE_VERSION == "v5.5"`, off-beat 16th & downbeat quarter cymbal gates,
                1x vs 2x kick pacing, ride-context tom contrast, `126`-only `-15`t rolls, `[mix 0..3 drums0]`, `24..51` anims).
      - Part 3: Guitar destination-root chord pickups & palm-mute root collapse, Bass 4-bar register re-anchoring,
                `126` (`-15`t) vs `127` (`+15`t) at `v=45`, `103` early solo clamp, `40..59` fretboard anims, and
                Master Band Unison & Overdrive Coordinator (`PART KEYS == PART REAL_KEYS_X`).
      - Part 4: Unified RBN/C3 Multi-Difficulty Reducer (zero note stretching, Easy Drums 2-hand vs 0 kick+hand,
                strict 5-Lane color consistency).
      - Part 5: `< 90 BPM` 15-tick vocal grid, `MIDI 83` ceiling, `MIDI 105` 15-30t buffer + strong-beat snap,
                whole-word talkies (`cow-# ard-^ ice#`), RBN Lyric Formatter (`A.M.`, `=`, `'ve`/`n't`/`'d`,
                `All right`, `Whoa`, `Yeah`), block-harmony exact start+end lock, and `%` + `MIDI 0` Range Shift.
    """
    import soundfile as sf
    import auditor as aud
    import autocharter as ac
    import bass_charter as bc
    import difficulty_reducer as dr
    import guitar_and_bass as gab
    import guitar_charter as gc
    import keys_and_synths as ks
    import package_song as pkg
    import tempo_and_drums as td
    import vocals_and_harmonies as vh

    assert ac.PIPELINE_VERSION == "v8.0.0"
    assert td.DRUM_ENGINE_VERSION == "v6.0.1"

    # ==================================================================
    # PART 1: Harmonix Pro-Keys-First Piano & Skyline 5-Lane Compiler
    # ==================================================================
    # 1A. Polyphonic piano chord stack must NOT be flagged as ghost guitar bleed solely from onset_coincidence >= 0.55
    sr_p = 11025
    t_p = np.arange(sr_p * 8, dtype=np.float32) / float(sr_p)
    env_p = np.zeros_like(t_p)
    for hit_s in np.arange(0.5, 7.5, 0.5):
        m_h = (t_p >= hit_s) & (t_p < hit_s + 0.42)
        env_p[m_h] = np.exp(-3.0 * (t_p[m_h] - hit_s))
    y_gtr_hits = (0.20 * env_p * np.sin(2.0 * np.pi * 261.63 * t_p)).astype(np.float32)
    # Polyphonic C-major triad stack (C4 + E4 + G4) in piano.wav coinciding with guitar attacks
    y_pno_triad = (
        0.055
        * env_p
        * (
            np.sin(2.0 * np.pi * 261.63 * t_p)
            + 0.92 * np.sin(2.0 * np.pi * 329.63 * t_p)
            + 0.88 * np.sin(2.0 * np.pi * 392.00 * t_p)
        )
    ).astype(np.float32)
    poly_info = {
        "stem_mode": "6s",
        "guitar": {"rms": 0.110, "active": True, "active_bar_ratio": 0.85, "hi_pluck_ratio": 0.60},
        "piano": {"rms": 0.032, "active": True, "active_bar_ratio": 0.80},
    }
    res_poly = gab.detect_ghost_piano_bleed("", poly_info, y_guitar=y_gtr_hits, y_piano=y_pno_triad, sr=sr_p)
    assert res_poly["has_polyphonic_chords"] is True
    assert res_poly["is_ghost_piano"] is False

    # 1C. Smart Left-Hand Handoff (v5.5.1: ONLY after >= 1 full measure = 1920 ticks of RH >= MIDI 52 silence!)
    # Synthesize short RH C5 (523.25 Hz, MIDI 72) at 3.0s (tick 2880), LH ostinato during < 1920t (3.5..4.5s -> skipped),
    # and LH C3 (130.81 Hz, MIDI 48) after >= 1920t of RH silence (5.0s = tick 4800, 5.5s = tick 5280 -> charted!)
    bt_pk = np.arange(0, 49, dtype=np.int64) * 480  # 12 bars = 23040 ticks
    btm_pk = bt_pk.astype(np.float64) / 480.0 * 0.5
    t2tk_pk, tk2bpm_pk = ks.make_tempo_interpolators(btm_pk, bt_pk, 120.0)

    sr_ho = 22050
    n_ho = sr_ho * 7
    y_ho_piano = np.zeros(n_ho, dtype=np.float32)
    i_rh0 = int(3.0 * sr_ho)
    i_rh1 = int(3.38 * sr_ho)
    t_rh_seg = np.arange(i_rh1 - i_rh0, dtype=np.float32) / float(sr_ho)
    y_ho_piano[i_rh0:i_rh1] += 0.35 * np.exp(-5.0 * t_rh_seg) * np.sin(2.0 * np.pi * 523.25 * t_rh_seg)
    for t_lh_s, f_lh in ((3.5, 130.81), (4.0, 98.00), (4.5, 110.00), (5.0, 130.81), (5.5, 146.83)):
        il0 = int(t_lh_s * sr_ho)
        il1 = min(n_ho, il0 + int(0.35 * sr_ho))
        t_lh_seg = np.arange(il1 - il0, dtype=np.float32) / float(sr_ho)
        y_ho_piano[il0:il1] += 0.32 * np.exp(-4.5 * t_lh_seg) * np.sin(2.0 * np.pi * f_lh * t_lh_seg)

    handoff_cqt_evs = ks.extract_playable_keys_cqt(
        y_keys=y_ho_piano,
        sr=sr_ho,
        time_to_tick_fn=t2tk_pk,
        tick_to_bpm_fn=tk2bpm_pk,
        keys_mode="two_handed_boost",
    )
    assert len(handoff_cqt_evs) >= 2
    assert any(ev.is_lh_handoff for ev in handoff_cqt_evs)
    # Verify NO LH bass interleaving occurred during < 1920 ticks after RH onset at tick 2880!
    assert all((not ev.is_lh_handoff) or ev.tick_start >= 4800 for ev in handoff_cqt_evs)
    assert all(all(48 <= p <= 72 for p in ev.pitches) for ev in handoff_cqt_evs)

    arranged_pk = [
        ks.KeyEvent(tick_start=3840, tick_end=5640, pitches=[72], raw_pitches=[48, 72], lh_pitches=[48], rh_anim_pitches=[72], attack_rms=0.95),
        ks.KeyEvent(tick_start=4320, tick_end=4740, pitches=[67], raw_pitches=[55], lh_pitches=[55], is_lh_handoff=True, is_lh_filler=True, attack_rms=0.80),
        ks.KeyEvent(tick_start=4800, tick_end=5220, pitches=[69], raw_pitches=[57], lh_pitches=[57], is_lh_handoff=True, is_lh_filler=True, attack_rms=0.82),
        ks.KeyEvent(tick_start=5280, tick_end=5700, pitches=[67], raw_pitches=[55], lh_pitches=[55], is_lh_handoff=True, is_lh_filler=True, attack_rms=0.80),
        # Ascending melody with lower chord tone added on final chord (Skyline 64 -> 65 -> 67 with low 55)
        ks.KeyEvent(tick_start=5760, tick_end=6120, pitches=[64], raw_pitches=[64], rh_anim_pitches=[64], attack_rms=0.88),
        ks.KeyEvent(tick_start=6240, tick_end=6600, pitches=[65], raw_pitches=[65], rh_anim_pitches=[65], attack_rms=0.90),
        ks.KeyEvent(tick_start=6720, tick_end=7440, pitches=[55, 67], raw_pitches=[55, 67], lh_pitches=[55], rh_anim_pitches=[67], attack_rms=0.98),
        # White-key ascending glissando (>= 480 ticks, 5 consecutive 16th white keys: 60,62,64,65,67)
        ks.KeyEvent(tick_start=7680, tick_end=7740, pitches=[60], raw_pitches=[60], rh_anim_pitches=[60], attack_rms=0.85),
        ks.KeyEvent(tick_start=7800, tick_end=7860, pitches=[62], raw_pitches=[62], rh_anim_pitches=[62], attack_rms=0.85),
        ks.KeyEvent(tick_start=7920, tick_end=7980, pitches=[64], raw_pitches=[64], rh_anim_pitches=[64], attack_rms=0.85),
        ks.KeyEvent(tick_start=8040, tick_end=8100, pitches=[65], raw_pitches=[65], rh_anim_pitches=[65], attack_rms=0.85),
        ks.KeyEvent(tick_start=8160, tick_end=8400, pitches=[67], raw_pitches=[67], rh_anim_pitches=[67], attack_rms=0.88),
    ]
    shifts_vit = ks.schedule_pro_keys_viewports_viterbi(arranged_pk, trans_cost=40.0)
    assert shifts_vit[0][0] == 0 and all(vp in (0, 2, 4, 5, 7, 9) for (_, vp) in shifts_vit)

    keys_5l_trk, _, _, keys_5l_stats = ks.compile_key_events_to_5lane_track(
        arranged_pk, beat_ticks=bt_pk, global_bpm=120.0, tick_to_bpm_fn=tk2bpm_pk, tk=4, ch=3
    )
    # Verify Skyline-driven 5-lane contour: 64 (5760) -> 65 (6240) -> [55, 67] (6720) ascends in top lane!
    exp_k_by_t: dict[int, list[int]] = {}
    for ev in keys_5l_trk:
        if isinstance(ev, pt.NoteEvent) and 96 <= int(ev.n) <= 100:
            exp_k_by_t.setdefault(int(ev.t), []).append(int(ev.n) - 96)
    assert max(exp_k_by_t[6720]) >= max(exp_k_by_t[6240]) >= max(exp_k_by_t[5760])

    od_5l = [(int(ev.t), int(ev.t + ev.L)) for ev in keys_5l_trk if isinstance(ev, pt.NoteEvent) and int(ev.n) == 116]
    pro_map, pro_stats = ks.build_pro_keys_tracks(
        arranged_pk,
        beat_ticks=bt_pk,
        global_bpm=120.0,
        tick_to_bpm_fn=tk2bpm_pk,
        overdrive_spans=od_5l,
        solo_spans=[(5760, 8640)],
        ch=3,
    )
    assert set(pro_map.keys()) == {
        "PART REAL_KEYS_X",
        "PART REAL_KEYS_H",
        "PART REAL_KEYS_M",
        "PART REAL_KEYS_E",
        "PART KEYS_ANIM_RH",
        "PART KEYS_ANIM_LH",
    }
    # Verify Glissando (126) on PART REAL_KEYS_X leaves first note at 7680 uncovered (starts at 7800)
    gliss_evs = [ev for ev in pro_map["PART REAL_KEYS_X"] if isinstance(ev, pt.NoteEvent) and int(ev.n) == 126]
    assert len(gliss_evs) == 1 and int(gliss_evs[0].t) == 7800

    # Assemble full score with PART KEYS + PART REAL_KEYS_* + PART KEYS_ANIM_* and verify CARV + Pro Keys audit PASS
    pk_headers = [
        ("PART KEYS", 4, 3),
        ("PART REAL_KEYS_X", 5, 3),
        ("PART REAL_KEYS_H", 6, 3),
        ("PART REAL_KEYS_M", 7, 3),
        ("PART REAL_KEYS_E", 8, 3),
        ("PART KEYS_ANIM_RH", 9, 3),
        ("PART KEYS_ANIM_LH", 10, 3),
    ]
    cond_pk = td.build_dynamic_conductor(btm_pk, 120.0, "Pro Keys v5.5 Test", pk_headers)
    merged_pk_evs = list(cond_pk) + list(keys_5l_trk)
    for tk_i, nm_pk in enumerate(
        (
            "PART REAL_KEYS_X",
            "PART REAL_KEYS_H",
            "PART REAL_KEYS_M",
            "PART REAL_KEYS_E",
            "PART KEYS_ANIM_RH",
            "PART KEYS_ANIM_LH",
        ),
        start=5,
    ):
        for ev in pro_map[nm_pk]:
            ev_c = ev.copy()
            ev_c.tk = tk_i
            merged_pk_evs.append(ev_c)
    raw_pk_score = pt.EventList(merged_pk_evs, duration=int(bt_pk[-1]))
    final_pk_score, pk_pkg_sum = pkg.build_drum_fills_events_and_beat(raw_pk_score, btm_pk, bt_pk)
    assert "PART REAL_KEYS_X" in pk_pkg_sum["active_tracks"]
    pk_rep = aud.compute_carv_scorecard(final_pk_score)
    assert pk_rep["pro_keys_errors"] == []
    assert pk_rep["all_ok"] is True

    ini_dir = tmp_path / "pk_ini"
    ini_dir.mkdir()
    ini_file, _ = pkg.write_song_ini(
        str(ini_dir),
        song_length_ms=24000,
        name="Pro Keys Test",
        artist="7-Bit",
        album="v5.5",
        genre="Rock",
        year="2026",
        active_tracks=pk_pkg_sum["active_tracks"],
    )
    ini_txt = open(ini_file, encoding="utf-8").read()
    assert "diff_keys = 3" in ini_txt and "diff_keys_real = 3" in ini_txt

    # ==================================================================
    # PART 2: Pro Drum Ergonomics, Mix Headers & Avatar Animations
    # ==================================================================
    # Off-beat 16th cymbal gate (< 0.65 * measure_8th_cymbal_median dropped) & >= 2.2x quarter-note preservation
    cym_cands = {
        # Bar 2: 8th-note hi-hats (0.12) + faint off-beat 16th sizzle (0.04 < 0.65 * 0.12) -> off-beat 16th dropped!
        3840: {"rms_ride": 0.02, "rms_hat": 0.10, "peak_rms": 0.12, "post_80ms_rms": 0.02, "tail_ratio": 0.16},
        3960: {"rms_ride": 0.01, "rms_hat": 0.03, "peak_rms": 0.04, "post_80ms_rms": 0.01, "tail_ratio": 0.15},
        4080: {"rms_ride": 0.02, "rms_hat": 0.10, "peak_rms": 0.12, "post_80ms_rms": 0.02, "tail_ratio": 0.16},
        4320: {"rms_ride": 0.02, "rms_hat": 0.10, "peak_rms": 0.12, "post_80ms_rms": 0.02, "tail_ratio": 0.16},
        4560: {"rms_ride": 0.02, "rms_hat": 0.10, "peak_rms": 0.12, "post_80ms_rms": 0.02, "tail_ratio": 0.16},
        # Bar 3: Loud quarter-note downbeats (0.25 >= 2.2 * 0.08) -> faint in-between 8ths (0.08) suppressed!
        5760: {"rms_ride": 0.04, "rms_hat": 0.21, "peak_rms": 0.25, "post_80ms_rms": 0.04, "tail_ratio": 0.18},
        6000: {"rms_ride": 0.01, "rms_hat": 0.07, "peak_rms": 0.08, "post_80ms_rms": 0.01, "tail_ratio": 0.15},
        6240: {"rms_ride": 0.04, "rms_hat": 0.21, "peak_rms": 0.25, "post_80ms_rms": 0.04, "tail_ratio": 0.18},
        6480: {"rms_ride": 0.01, "rms_hat": 0.07, "peak_rms": 0.08, "post_80ms_rms": 0.01, "tail_ratio": 0.15},
        6720: {"rms_ride": 0.04, "rms_hat": 0.21, "peak_rms": 0.25, "post_80ms_rms": 0.04, "tail_ratio": 0.18},
        6960: {"rms_ride": 0.01, "rms_hat": 0.07, "peak_rms": 0.08, "post_80ms_rms": 0.01, "tail_ratio": 0.15},
        7200: {"rms_ride": 0.04, "rms_hat": 0.21, "peak_rms": 0.25, "post_80ms_rms": 0.04, "tail_ratio": 0.18},
    }
    cym_out = td.classify_3way_cymbals(cym_cands, tom_tick_set=set(), kick_tick_set={3840, 5760}, snare_by_tick={})
    assert 3960 not in cym_out["hihat_ticks"]
    assert all(t not in cym_out["hihat_ticks"] for t in (6000, 6480, 6960))
    assert all(t in cym_out["hihat_ticks"] for t in (5760, 6240, 6720, 7200))

    # 1x Kick Pacing at 128 BPM (4-hit 16th burst thinned to 8ths + kicks inside rapid tom fill stripped)
    kicks_2x = [3840, 3960, 4080, 4200, 5760, 5880]
    tom_fill = {5760, 5880, 6000, 6120}
    kicks_1x, n_k_dropped = td.pace_single_pedal_kicks(kicks_2x, global_bpm=128.0, tom_tick_set=tom_fill)
    assert n_k_dropped >= 4
    assert 3960 not in kicks_1x and 4200 not in kicks_1x
    assert 5760 not in kicks_1x and 5880 not in kicks_1x

    # Mix headers & drummer avatar animations
    mix_hdrs = td.build_drum_mix_text_events(tk=3, ch=10)
    assert [(int(e.t), str(e.value)) for e in mix_hdrs] == [
        (0, "[mix 0 drums0]"),
        (120, "[mix 1 drums0]"),
        (240, "[mix 2 drums0]"),
        (360, "[mix 3 drums0]"),
    ]
    sample_exp_drums = [
        pt.NoteEvent(3840, pt.Pitch(96), 60, 100, tk=3, ch=10),
        pt.NoteEvent(3840, pt.Pitch(100), 60, 100, tk=3, ch=10),
        pt.NoteEvent(4320, pt.Pitch(97), 60, 100, tk=3, ch=10),
        pt.NoteEvent(4800, pt.Pitch(98), 60, 100, tk=3, ch=10),
        pt.NoteEvent(5280, pt.Pitch(99), 60, 100, tk=3, ch=10),
        pt.NoteEvent(5280, pt.Pitch(111), 60, 100, tk=3, ch=10),
    ]
    d_anims = td.generate_drum_avatar_animations(sample_exp_drums, tk=3, ch=10)
    assert len(d_anims) >= 5 and all(24 <= int(e.n) <= 51 and int(e.n) != 33 for e in d_anims)

    # ==================================================================
    # PART 3 & PART 4: Guitar Pickups, Bass Re-Anchor, Lanes, Coordinator & Reducer
    # ==================================================================
    # Destination-root chord pickup (3600 -> 3840 chord) + tremolo (126, -15t) + trill (127, +15t) + anims (40..59)
    gtr_evs = [
        {"tick": 3600, "pitches": [62], "raw_dur": 120, "attack_rms": 0.9},
        {"tick": 3840, "pitches": [55, 62], "raw_dur": 480, "attack_rms": 1.1},
        # Palm-mute 8th chugs collapsed to single root
        {"tick": 5760, "pitches": [52, 59], "raw_dur": 120, "attack_rms": 0.8, "is_palm_mute": True},
        {"tick": 6000, "pitches": [52, 59], "raw_dur": 120, "attack_rms": 0.8, "is_palm_mute": True},
    ]
    # Add 8-note single-lane 16th tremolo at 7680..8520 (2 full beats)
    for i_trm in range(8):
        gtr_evs.append({"tick": 7680 + i_trm * 120, "pitches": [64], "raw_dur": 60, "attack_rms": 0.95})
    # Add 8-note alternating trill at 9600..10440 (2 full beats)
    for i_trl in range(8):
        gtr_evs.append(
            {
                "tick": 9600 + i_trl * 120,
                "pitches": [67 if i_trl % 2 == 0 else 69],
                "raw_dur": 60,
                "attack_rms": 0.95,
                "is_trill": True,
            }
        )
    bt_gb = np.arange(0, 129, dtype=np.int64) * 480  # 32 bars = 61440 ticks
    gtr_trk, _, _, _ = gc.build_guitar_5lane_track(gtr_evs, beat_ticks=bt_gb, global_bpm=120.0, tk=1, ch=1)
    gtr_exp_by_t: dict[int, list[int]] = {}
    for ev in gtr_trk:
        if isinstance(ev, pt.NoteEvent) and 96 <= int(ev.n) <= 100:
            gtr_exp_by_t.setdefault(int(ev.t), []).append(int(ev.n) - 96)
    # Pickup at 3600 aligns to lowest fret of destination chord at 3840
    assert len(gtr_exp_by_t[3840]) == 2
    assert gtr_exp_by_t[3600] == [min(gtr_exp_by_t[3840])]
    # Palm-mute chugs at 5760, 6000 collapsed to single root note
    assert len(gtr_exp_by_t[5760]) == 1 and len(gtr_exp_by_t[6000]) == 1
    # Tremolo 126 ends at 8520 - 15 = 8505 (v=45); Trill 127 ends at 10440 + 15 = 10455 (v=45)
    trm_126 = [ev for ev in gtr_trk if isinstance(ev, pt.NoteEvent) and int(ev.n) == 126]
    trl_127 = [ev for ev in gtr_trk if isinstance(ev, pt.NoteEvent) and int(ev.n) == 127]
    fret_anims = [ev for ev in gtr_trk if isinstance(ev, pt.NoteEvent) and 40 <= int(ev.n) <= 59]
    assert len(trm_126) == 1 and int(trm_126[0].t + trm_126[0].L) == 8520 - 15 and int(trm_126[0].v) == 45
    assert len(trl_127) == 1 and int(trl_127[0].t + trl_127[0].L) == 10440 + 15 and int(trl_127[0].v) == 45
    assert len(fret_anims) >= 2

    # Master Band Unison & Overdrive Coordinator (32 measures: Unisons < bar 20, Solos < bar 24, KEYS == REAL_KEYS_X)
    dense_gtr_evs = [
        {"tick": m * 1920 + b * 480, "pitches": [52 + (b % 3) * 2], "raw_dur": 240, "attack_rms": 0.9}
        for m in range(2, 28)
        for b in range(4)
    ]
    dense_bass_evs = [
        {"tick": m * 1920 + b * 480, "pitches": [40 + (b % 3) * 2], "raw_dur": 240, "attack_rms": 0.9}
        for m in range(2, 28)
        for b in range(4)
    ]
    dense_key_evs = [
        ks.KeyEvent(tick_start=m * 1920 + b * 480, tick_end=m * 1920 + b * 480 + 360, pitches=[60 + (b % 3) * 2], raw_pitches=[60 + (b % 3) * 2], attack_rms=0.9)
        for m in range(2, 28)
        for b in range(4)
    ]
    g_t, _, _, _ = gc.build_guitar_5lane_track(dense_gtr_evs, beat_ticks=bt_gb, global_bpm=120.0, tk=1, ch=1)
    b_t, _, _, _ = bc.build_bass_5lane_track(dense_bass_evs, beat_ticks=bt_gb, global_bpm=120.0, tk=2, ch=2)
    k_t, _, _, _ = ks.compile_key_events_to_5lane_track(dense_key_evs, beat_ticks=bt_gb, global_bpm=120.0, tk=4, ch=3)
    pk_t_map, _ = ks.build_pro_keys_tracks(dense_key_evs, beat_ticks=bt_gb, global_bpm=120.0, ch=3)
    d_exp = [
        pt.NoteEvent(m * 1920 + b * 480, pt.Pitch(96 if b % 2 == 0 else 97), 60, 100, tk=3, ch=10)
        for m in range(2, 28)
        for b in range(4)
    ]
    d_red, _ = dr.reduce_drum_difficulties(d_exp, tk=3, ch=10, global_bpm=120.0)
    d_t = pt.EventList(d_exp + d_red, duration=int(bt_gb[-1]))

    coord_tracks, coord_stats = gab.coordinate_band_overdrive_and_unisons(
        {"guitar": g_t, "bass": b_t, "drums": d_t, "keys": k_t},
        beat_ticks=bt_gb,
        pro_keys_tracks=pk_t_map,
    )
    assert len(coord_stats["unison_bars"]) >= 1
    assert all(m < 32 - 12 for m in coord_stats["unison_bars"])
    # Solo OD bars across instruments must be pairwise disjoint
    solo_sets = [set(v) for v in coord_stats["solo_bars_by_inst"].values()]
    for idx_a in range(len(solo_sets)):
        for idx_b in range(idx_a + 1, len(solo_sets)):
            assert solo_sets[idx_a].isdisjoint(solo_sets[idx_b])
    # PART KEYS and PART REAL_KEYS_X MIDI 116 must match 100%
    od_k5 = {(int(e.t), int(e.L)) for e in coord_tracks["keys"] if isinstance(e, pt.NoteEvent) and int(e.n) == 116}
    od_rkx = {(int(e.t), int(e.L)) for e in pk_t_map["PART REAL_KEYS_X"] if isinstance(e, pt.NoteEvent) and int(e.n) == 116}
    assert od_k5 == od_rkx and len(od_k5) >= 2

    # Part 4: Verify lower difficulties NEVER stretch preceding notes longer than Expert duration,
    # and Easy Drums allows 2-Hand Snare+Cymbal in loud chorus bars with 0 Kick+Hand pairs
    short_exp_in = [
        {"tick": 3840, "lanes": [0], "L": 60, "raw_dur": 960, "pitches": [52], "is_hopo": False},
        {"tick": 3960, "lanes": [1], "L": 60, "raw_dur": 60, "pitches": [55], "is_hopo": True},
        {"tick": 4800, "lanes": [2], "L": 480, "raw_dur": 600, "pitches": [57], "is_hopo": False},
    ]
    red_no_stretch, _ = dr.reduce_5lane_difficulties(
        short_exp_in, min_sustain_ticks=360, sustain_gap_ticks=120, tk=1, ch=1, global_bpm=120.0
    )
    for ev in red_no_stretch:
        if isinstance(ev, pt.NoteEvent) and int(ev.t) == 3840 and 60 <= int(ev.n) <= 88:
            assert int(ev.L) <= 60, f"Lower difficulty stretched note at 3840 to L={ev.L} (> Expert L=60)"

    loud_chorus_drums = []
    for step_d in range(8):
        td_cur = 3840 + step_d * 240
        loud_chorus_drums.append(pt.NoteEvent(td_cur, pt.Pitch(100 if step_d == 0 else 98), 60, 100, tk=3, ch=10))
        if step_d % 2 == 0:
            loud_chorus_drums.append(pt.NoteEvent(td_cur, pt.Pitch(96), 60, 100, tk=3, ch=10))
        else:
            loud_chorus_drums.append(pt.NoteEvent(td_cur, pt.Pitch(97), 60, 100, tk=3, ch=10))
    red_chorus_d, _ = dr.reduce_drum_difficulties(loud_chorus_drums, tk=3, ch=10, global_bpm=120.0)
    easy_d_by_t: dict[int, list[int]] = {}
    for ev in red_chorus_d:
        if isinstance(ev, pt.NoteEvent) and 60 <= int(ev.n) <= 64:
            easy_d_by_t.setdefault(int(ev.t), []).append(int(ev.n) - 60)
    assert all(not (0 in lns and len(lns) > 1) for lns in easy_d_by_t.values())

    # ==================================================================
    # PART 5: RBN / C3 Vocal, Harmony & Lyric Polish
    # ==================================================================
    fmt = vh.LyricFormatter()
    norm_line = fmt.normalize_lyric_line('Alright, "Woah" at 3 A.M. — Yea! well-known shouldn\'t should\'ve it\'d')
    assert "All right" in norm_line
    assert "Whoa" in norm_line
    assert "A.M." in norm_line
    assert "Yeah!" in norm_line
    assert "," not in norm_line and '"' not in norm_line and "\u2014" not in norm_line
    # Compound hyphens -> '=' and contraction hyphenation before n't / 've / 'd
    assert fmt.clean_and_syllabify_word("well-known", is_phrase_start=True) == ["Well=", "known"]
    assert fmt.syllabify_word("shouldn't") == ["should-", "n't"]
    assert fmt.syllabify_word("should've") == ["should-", "'ve"]
    assert fmt.syllabify_word("it'd") == ["it-", "'d"]

    # Whole-word talkie consistency: hyphens strictly BEFORE `#` / `^` (`cow-#`, `ard-^`, `ice#`)
    wt_tubes = [
        vh.VocalNoteTube("cow-#", 60, 4.0, 4.2, start_tick=3840, end_tick=4020, unpitched=True, phrase_id=0),
        vh.VocalNoteTube("ard-", 62, 4.25, 4.45, start_tick=4080, end_tick=4260, unpitched=False, phrase_id=0),
        vh.VocalNoteTube("ice^", 60, 4.5, 4.8, start_tick=4320, end_tick=4560, unpitched=True, phrase_id=0),
        vh.VocalNoteTube("extra", 62, 5.0, 5.3, start_tick=4800, end_tick=5100, unpitched=False, phrase_id=0),
    ]
    vh.enforce_word_talkie_consistency(wt_tubes)
    assert all(t.unpitched for t in wt_tubes[:3])
    assert wt_tubes[0].lyric == "cow-#"
    assert wt_tubes[1].lyric in ("ard-#", "ard-^")
    assert wt_tubes[2].lyric == "ice^"
    assert all(t.lyric.index("-") < max(t.lyric.find("#"), t.lyric.find("^")) for t in wt_tubes[:2])

    # `< 90 BPM` 15-tick vocal grid vs `>= 90 BPM` 30-tick vocal grid & strict MIDI 83 ceiling
    assert vh._vocal_grid_ticks_for_bpm(76.0) == 15
    assert vh._vocal_grid_ticks_for_bpm(120.0) == 30

    # Vocal Range Shift (`%` + `MIDI 0` in inter-phrase gap on > 26st shift) + 15-30t MIDI 105 tube buffers
    rs_tubes = [
        vh.VocalNoteTube("low", 44, 4.0, 4.5, start_tick=3840, end_tick=4320, unpitched=False, phrase_id=1),
        vh.VocalNoteTube("verse", 46, 4.6, 5.1, start_tick=4410, end_tick=4890, unpitched=False, phrase_id=1),
        vh.VocalNoteTube("high", 76, 8.0, 8.5, start_tick=7680, end_tick=8160, unpitched=False, phrase_id=2),
        vh.VocalNoteTube("soar", 79, 8.6, 9.1, start_tick=8250, end_tick=8730, unpitched=False, phrase_id=2),
    ]
    vh.apply_phrase_lyric_capitalization(rs_tubes)
    assert rs_tubes[0].lyric == "Low" and rs_tubes[2].lyric == "High"
    rs_phrases = vh.build_phrase_markers_and_overdrive(rs_tubes, max_end_tick=15360)
    assert len(rs_phrases) == 2
    assert rs_phrases[0].range_shift_after is True
    # MIDI 105 start/end buffers (> 0 ticks before first tube & after last tube)
    assert rs_phrases[0].start_tick <= 3840 - 15
    assert rs_phrases[0].end_tick >= 4890 + 15

    rs_trk = vh.build_pytakt_vocal_track("PART VOCALS", 1, 4, rs_tubes, rs_phrases, include_overdrive=True)
    midi0_evs = [ev for ev in rs_trk if isinstance(ev, pt.NoteEvent) and int(ev.n) == 0]
    lyr_vals = [
        (ev.value.decode("utf-8", "ignore") if isinstance(ev.value, bytes) else str(ev.value))
        for ev in rs_trk
        if isinstance(ev, pt.MetaEvent) and getattr(ev, "mtype", None) == pt.M_LYRIC
    ]
    assert len(midi0_evs) == 1
    assert any("%" in lv for lv in lyr_vals)
    rs_score = pt.Tracks([pt.EventList(duration=15360), rs_trk])
    assert aud.audit_vocal_tracks(rs_score) == []


def test_v551_melody_first_piano_charter():
    """
    Verify 7-Bit Rocker v5.5.1 Melody-First Piano Charter across all 5 surgical fixes:
      1. `auto_calibrate_keys_onsets` caps target active density at `1.35 - 2.15` onsets/sec with
         `delta >= 0.14` (`standard`) / `>= 0.125` (`two_handed_boost`, never `< 0.12`, `wait >= 3`),
         8th-note default quantization + strict 16th-note gate, and measure-level `other.wav` gating
         (`piano_bar_rms >= 0.25 * median_active_piano_rms`).
      2. Harmonic-Sieve fundamental scoring in `MIDI 48..79` (`C3-G5`) rejecting `+12/+19` overtones
         and `MIDI 80..107`, Viterbi melodic continuity (`<= 7` st bonus, `0.55x` penalty on `> 12` st
         leaps unless `>= 2.0x` stronger), and `>= 1920`-tick RH-silence LH bass guard.
      3. `map_pro_to_5lane_keys` driven strictly by un-folded `melody_pitch` (`raw_pitches[-1]`),
         completely decoupled from Pro Keys (`PART REAL_KEYS_X`) octave-fudging (`ev.pitches`).
      4. `>= 85%` single notes, `<= 15%` comfortable `1-2`/`1-3` dyads (`% 480 == 0`, `>= 960`t cooldown,
         `0` wide `[0,3],[1,4],[0,4]` dyads), and `<= 5` compact `[0,1,2],[1,2,3],[2,3,4]` triads (`0` wide triads).
    """
    import autocharter as ac
    import auditor as aud
    import keys_and_synths as ks
    import librosa

    assert ac.PIPELINE_VERSION == "v8.0.0"

    # 1. Verify `auto_calibrate_keys_onsets` delta floors and [1.35, 2.15] target cap
    sr = 22050
    hop = 512
    n_fr = int(round(14.0 * sr / hop))
    sparse_env = np.zeros(n_fr, dtype=np.float64)
    for f_i in range(130, n_fr - 20, 45):  # ~1.0/sec sparse spikes + tiny pedal noise ripples
        sparse_env[f_i] = 1.0
    rng = np.random.default_rng(551)
    sparse_env += 0.128 * rng.uniform(0.0, 1.0, size=n_fr)
    act_mask = np.ones(n_fr, dtype=bool)

    _, d_std, info_std = ks.auto_calibrate_keys_onsets(
        sparse_env, sr=sr, hop_length=hop, active_frame_mask=act_mask, keys_mode="standard", base_delta=0.08, wait=1
    )
    _, d_bst, info_bst = ks.auto_calibrate_keys_onsets(
        sparse_env, sr=sr, hop_length=hop, active_frame_mask=act_mask, keys_mode="two_handed_boost", base_delta=0.08, wait=1
    )
    assert d_std >= 0.14 and info_std["target_range"] == (1.35, 2.15)
    assert d_bst >= 0.125 and d_bst >= 0.12 and info_bst["target_range"] == (1.35, 2.15)

    # Verify measure-level `other.wav` gating during piano rests on full-band tracks
    bt_sec = np.arange(0, 25, dtype=np.float64) * 0.5  # 120 BPM, 12s = 6 measures
    bt_tks = np.arange(0, 25, dtype=np.int64) * 480
    t2tk, tk2bpm = ks.make_tempo_interpolators(bt_sec, bt_tks, 120.0)
    n_s = int(12.0 * sr)
    t_arr = np.arange(n_s, dtype=np.float32) / float(sr)
    y_pno_active_first = np.zeros(n_s, dtype=np.float32)
    # Piano active in measures 0..2 (0..6s), completely silent in measures 3..5 (6..12s)
    m_first = t_arr < 6.0
    y_pno_active_first[m_first] = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_arr[m_first])
    # Loud synth/cymbal wash in other.wav during piano-rest measures 3..5 (6..12s)
    y_oth_wash = (0.30 * np.sin(2.0 * np.pi * 587.33 * t_arr)).astype(np.float32)
    y_comp, _, _ = ks.reconstruct_keys_waveform_time_domain(
        y_piano=y_pno_active_first,
        y_other=y_oth_wash,
        sr=sr,
        fold_guitar_into_keys=False,
        is_synth_lead=False,
        time_to_tick_fn=t2tk,
    )
    rest_rms = float(np.sqrt(np.mean(y_comp[int(6.5 * sr) : int(11.5 * sr)] ** 2)))
    assert rest_rms < 1e-3, f"Expected other.wav gated out during piano rest measures, got rms={rest_rms}"

    # 2. Verify Harmonic-Sieve overtone rejection + Viterbi octave-jump suppression
    atk_spec = np.zeros(72, dtype=np.float64)
    dS_vec = np.zeros(72, dtype=np.float64)
    # Fundamental C4 (MIDI 60 -> bin 24) with strong +12 (bin 36) and +19 (bin 43) partials + high overtone bin 48 (MIDI 84)
    atk_spec[24] = 1.00
    atk_spec[36] = 0.65
    atk_spec[43] = 0.45
    atk_spec[48] = 1.40
    dS_vec[24] = 9.0
    dS_vec[36] = 6.5
    dS_vec[43] = 5.0
    dS_vec[48] = 11.0
    sieve = ks.compute_harmonic_sieve_salience(atk_spec, dS_vec, min_bin=16, max_bin=43, rh_ref=1.0, lh_ref=1.0)
    assert int(np.argmax(sieve)) == 24  # C4 fundamental beats +12/+19 partials
    assert float(np.max(sieve[44:])) == 0.0  # MIDI 80..107 strictly zero

    # Viterbi continuity: 64 -> (65 @ 0.86 vs erratic +14st leap 78 @ 1.00, < 2.0x stronger) -> must pick 65!
    s0 = np.zeros(72, dtype=np.float64)
    s0[64 - 36] = 1.0
    s1 = np.zeros(72, dtype=np.float64)
    s1[65 - 36] = 0.86
    s1[78 - 36] = 1.00
    vit_p = ks.track_piano_melody_viterbi(
        [
            {"raw_tick": 3840.0, "min_bin": 16, "max_bin": 43, "sieve_sal": s0},
            {"raw_tick": 4080.0, "min_bin": 16, "max_bin": 43, "sieve_sal": s1},
        ]
    )
    assert vit_p == [64, 65]

    # 3. Verify 5-Lane `PART KEYS` contour is 100% decoupled from Pro Keys octave-fudging!
    # Unfolded melody ascends monotonically: 60 -> 62 -> 64 -> 65 -> 67 (single phrase),
    # while Pro Keys `pitches` has a fake downward octave fudge (72 -> 62) in the middle!
    decoupled_evs = [
        ks.KeyEvent(tick_start=3840, tick_end=4200, pitches=[72], raw_pitches=[60], melody_pitch=60),
        ks.KeyEvent(tick_start=4320, tick_end=4680, pitches=[62], raw_pitches=[62], melody_pitch=62),
        ks.KeyEvent(tick_start=4800, tick_end=5160, pitches=[64], raw_pitches=[64], melody_pitch=64),
        ks.KeyEvent(tick_start=5280, tick_end=5640, pitches=[65], raw_pitches=[65], melody_pitch=65),
        ks.KeyEvent(tick_start=5760, tick_end=6120, pitches=[55], raw_pitches=[67], melody_pitch=67),
    ]
    ks.map_pro_to_5lane_keys(decoupled_evs)
    mapped_5l = [ev.lanes_5[0] for ev in decoupled_evs]
    assert mapped_5l == [0, 1, 2, 3, 4], f"Expected clean ascending 0..4 contour ignoring Pro Keys octave fudge, got {mapped_5l}"

    # 4. Verify >= 85% single notes, >= 960t chord cooldown, 0 wide chords on dense block-chord audio
    dur_dense = 20.0
    bt_d_sec = np.arange(0.0, dur_dense + 0.5, 0.5, dtype=np.float64)
    bt_d_tks = np.arange(len(bt_d_sec), dtype=np.int64) * 480
    t2tk_d, tk2bpm_d = ks.make_tempo_interpolators(bt_d_sec, bt_d_tks, 120.0)
    n_d = int(dur_dense * sr)
    y_dense = np.zeros(n_d, dtype=np.float32)
    mel_notes = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62]
    # Synthesize 16th-note block triads + LH bass every 0.125s from 3.0s to 18.5s (trying to trigger a 16th chord wall!)
    for idx_hit, hit_sec in enumerate(np.arange(3.0, 18.5, 0.125)):
        i0 = int(hit_sec * sr)
        i1 = min(n_d, i0 + int(0.11 * sr))
        tv = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        mp = mel_notes[idx_hit % len(mel_notes)]
        amp_scale = 1.35 if (idx_hit % 8 == 0) else 0.75
        env_h = (amp_scale * np.exp(-8.0 * tv)).astype(np.float32)
        for p_tone in (40, mp - 7, mp - 4, mp):
            y_dense[i0:i1] += 0.18 * env_h * np.sin(2.0 * np.pi * float(librosa.midi_to_hz(p_tone)) * tv).astype(np.float32)

    evs_clean = ks.extract_playable_keys_cqt(
        y_keys=y_dense,
        sr=sr,
        time_to_tick_fn=t2tk_d,
        tick_to_bpm_fn=tk2bpm_d,
        keys_mode="two_handed_boost",
    )
    assert len(evs_clean) >= 12
    trk_clean, _, _, st_clean = ks.compile_key_events_to_5lane_track(
        evs_clean, beat_ticks=bt_d_tks, global_bpm=120.0, tick_to_bpm_fn=tk2bpm_d, tk=4, ch=3
    )
    assert st_clean["single_note_ratio"] >= 0.85, f"Expected >= 85% single notes, got {st_clean['single_note_ratio']}"
    assert st_clean["triads"] <= 5
    # Verify >= 960t chord cooldown and zero forbidden wide dyads/triads
    chord_evs = [ev for ev in evs_clean if len(ev.lanes_5) >= 2]
    for ci in range(1, len(chord_evs)):
        assert (chord_evs[ci].tick_start - chord_evs[ci - 1].tick_start) >= 960
    for cev in chord_evs:
        assert cev.tick_start % 480 == 0
        if len(cev.lanes_5) == 2:
            assert tuple(cev.lanes_5) in {
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (0, 2),
                (1, 3),
                (2, 4),
                (0, 3),
                (1, 4),
            }
        elif len(cev.lanes_5) == 3:
            assert tuple(cev.lanes_5) in {
                (0, 1, 2),
                (1, 2, 3),
                (2, 3, 4),
                (0, 1, 3),
                (0, 2, 3),
                (1, 2, 4),
                (1, 3, 4),
            }

    # Verify CARV + Pro Keys audit PASS
    cond_d = pt.EventList([pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="CONDUCTOR", tk=0)], duration=int(bt_d_tks[-1]))
    hdr_k = pt.EventList([pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="PART KEYS", tk=4)], duration=int(bt_d_tks[-1]))
    pro_trks = st_clean["pro_keys_tracks"]
    pro_summaries, pro_errs = aud.audit_pro_keys_tracks(
        pt.Tracks(
            [
                cond_d,
                pt.EventList(
                    [pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="PART KEYS", tk=4)] + list(trk_clean),
                    duration=int(bt_d_tks[-1]),
                ),
            ]
            + [
                pt.EventList(
                    [pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value=nm, tk=5 + idx_nm)]
                    + [pt.NoteEvent(t=int(e.t), n=e.n, L=int(e.L), v=int(e.v), tk=5 + idx_nm, ch=3) for e in pro_trks[nm] if isinstance(e, pt.NoteEvent)],
                    duration=int(bt_d_tks[-1]),
                )
                for idx_nm, nm in enumerate(
                    ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E", "PART KEYS_ANIM_RH", "PART KEYS_ANIM_LH")
                )
            ]
        )
    )
    assert len(pro_summaries) == 6 and pro_errs == []


def test_transkun_piano_midi_loader_and_chart_compile(tmp_path):
    """
    Verify v5.5.2 Expert-Faithful Transkun Piano Compiler:
      - Filters ultra-low-velocity ghost bleed (`velocity < 22`),
      - Auto-aligns `.lead_in_pad_sec` (`+0.0s` for padded stems vs `+.lead_in_pad_sec` for unpadded MIDI),
      - Preserves ALL real onset clusters including interleaved Left-Hand (`< MIDI 52`) strikes,
      - Extracts Two-Handed Pitch-Class Voicings (single notes, 2-note dyads, 3-note triads),
      - Enforces RBN/C3 Expert chord playability guards (16th-note triad -> dyad step-down on changing
        chords vs repeated-chord triad preservation),
      - Enforces 25-state RBN 5-Lane Chord Consistency & Figures 2/7 Chord Motion,
      - Properly reduces Expert triads/dyads down to Hard (no `[0,x,4]`, thinned consecutive triads),
        Medium (0 triads, comfortable `1-2`/`1-3` dyads, `>= 480`t chord spacing), and Easy (0 chords,
        `>= 960`t spacing), passing CARV + `audit_pro_keys_tracks`.
    """
    import auditor as aud
    import difficulty_reducer as dr
    import keys_and_synths as ks
    import mido
    import pytakt as pt
    import tempo_and_drums as td
    import package_song as pkg
    import auditor as aud
    import pytakt as pt
    import soundfile as sf

    sr = 22050
    dur_sec = 16.0
    t_arr = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
    y_pad = np.zeros_like(t_arr)

    # Padded stem with 2.0s leading silence (first piano hit at 3.0s, beats every 0.5s at 120 BPM)
    note_specs_unpadded = [
        # (unpadded_start_s, dur_s, pitch, vel) -> with +2.0s pad aligns to 3.0s, 3.5s, 4.0s, ...
        (1.000, 0.45, 48, 52),  # 3.0s downbeat 2-hand triad: C3 (LH) + E4 + G4 (RH, rolled 30 ms) + ghost vel=15
        (1.015, 0.45, 64, 58),
        (1.030, 0.45, 67, 64),
        (1.010, 0.30, 79, 15),  # ghost bleed (< 22) -> must be ignored!
        (1.500, 0.40, 69, 60),  # 3.5s RH A4
        (2.000, 0.40, 71, 62),  # 4.0s RH B4
        (2.250, 0.20, 43, 45),  # 4.25s interleaved LH bass strike -> MUST be preserved in v5.5.2!
        (2.500, 0.45, 72, 66),  # 4.5s RH C5
        # RH rests while LH plays solo bass pulse at 6.0s & 6.5s
        (4.000, 0.45, 48, 56),  # 6.0s LH C3
        (4.500, 0.45, 50, 58),  # 6.5s LH D3
        (5.000, 0.80, 60, 55),  # 7.0s RH C4 + E4 dyad
        (5.012, 0.80, 64, 63),
        (6.000, 0.45, 48, 54),  # 8.0s exact repeat of 3.0s triad (48, 64, 67) -> must lock identical 5-lane chord!
        (6.010, 0.45, 64, 60),
        (6.020, 0.45, 67, 65),
        # 9.0s (tick 8640): repeated 16th-note triad stab (9.0s -> 9.125s same chord, then 9.25s different note)
        # 9.000s (dt=120t to identical chord at 9.125s) -> stays 3-note triad!
        # 9.125s (dt=120t to DIFFERENT pitch 72 at 9.250s) -> steps down to 2-note dyad!
        (7.000, 0.10, 60, 60),
        (7.005, 0.10, 64, 62),
        (7.010, 0.10, 67, 64),
        (7.125, 0.10, 60, 60),
        (7.130, 0.10, 64, 62),
        (7.135, 0.10, 67, 64),
        (7.250, 0.45, 72, 68),
        # 10.0s & 10.5s: wide 2-octave triad (36, 55, 76) + consecutive triad (60, 64, 67) for Hard/Medium reduction test
        (8.000, 0.45, 36, 58),
        (8.010, 0.45, 55, 60),
        (8.020, 0.45, 76, 66),
        (8.500, 0.45, 60, 58),
        (8.510, 0.45, 64, 60),
        (8.520, 0.45, 67, 64),
    ]

    # Synthesize matching padded piano.wav impulses at (unpadded_start + 2.0s)
    pad_val = 2.000
    for u_st, u_dur, p_m, v_m in note_specs_unpadded:
        if v_m < 22:
            continue
        s0 = int(round((u_st + pad_val) * sr))
        s1 = min(len(y_pad), int(round((u_st + pad_val + u_dur) * sr)))
        if s1 > s0:
            env = np.exp(-4.0 * np.linspace(0.0, u_dur, s1 - s0, dtype=np.float32))
            freq = float(440.0 * (2.0 ** ((p_m - 69) / 12.0)))
            y_pad[s0:s1] += (0.25 * env * np.sin(2.0 * np.pi * freq * t_arr[s0:s1])).astype(np.float32)

    stem_dir = tmp_path / "tk_song"
    stem_dir.mkdir()
    piano_wav = stem_dir / "piano.wav"
    sf.write(str(piano_wav), y_pad, sr)
    (stem_dir / ".lead_in_pad_sec").write_text(f"{pad_val:.4f}\n", encoding="utf-8")

    # Write unpadded Transkun piano.mid at 120 BPM (960 TPB)
    mf = mido.MidiFile(type=1, ticks_per_beat=960)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    mf.tracks.append(t0)
    t1 = mido.MidiTrack()
    raw_ev = []
    for u_st, u_dur, p_m, v_m in note_specs_unpadded:
        tk_on = int(round(u_st * 2.0 * 960))
        tk_off = int(round((u_st + u_dur) * 2.0 * 960))
        raw_ev.append((tk_on, "note_on", p_m, v_m))
        raw_ev.append((tk_off, "note_off", p_m, 0))
    raw_ev.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1))
    prev_tk = 0
    for tk_cur, m_tp, p_m, v_m in raw_ev:
        t1.append(mido.Message(m_tp, note=p_m, velocity=v_m, time=tk_cur - prev_tk))
        prev_tk = tk_cur
    mf.tracks.append(t1)
    mid_path = stem_dir / "piano.mid"
    mf.save(str(mid_path))

    beat_times = np.arange(0.0, dur_sec + 0.5, 0.5, dtype=np.float64)
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480

    trk5, _hopos, _fstrums, stats, evs = ks.transcribe_and_build_keys_track(
        piano_wav=str(piano_wav),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        global_bpm=120.0,
        tk=4,
        ch=3,
    )
    assert stats["transkun"] is not None
    assert abs(float(stats["transkun"]["offset_sec"]) - pad_val) < 0.01

    mel_pitches = [ev.melody_pitch for ev in evs]
    # Ghost pitch 79 (vel=15 < 22) must never appear
    assert 79 not in mel_pitches
    # Interleaved LH strike 43 at 4.25s + solo LH strikes 48, 50 MUST all be preserved!
    assert 43 in mel_pitches and 48 in mel_pitches and 50 in mel_pitches
    assert stats["transkun"]["lh_handoffs"] == 3

    ev_by_tick = {int(ev.tick_start): ev for ev in evs}
    # 3.0s (tick 2880) & 8.0s (tick 7680): 3-note triads with identical 5-lane voicing
    assert len(ev_by_tick[2880].lanes_5) == 3
    assert len(ev_by_tick[7680].lanes_5) == 3
    assert tuple(ev_by_tick[2880].lanes_5) == tuple(ev_by_tick[7680].lanes_5)
    # 7.0s (tick 6720): 2-note dyad
    assert len(ev_by_tick[6720].lanes_5) == 2
    # v5.5.5 softer Expert piano triad pacing: 9.0s (tick 8640) has <480t clearance to new chord at 8880 -> 2-note dyad!
    assert len(ev_by_tick[8640].lanes_5) == 2
    assert len(ev_by_tick[8760].lanes_5) == 2

    # Verify RBN Figures 2 & 7 ascending dyad motion (`G+R -> G+Y -> R+Y -> R+B -> Y+B`)
    fig2_evs = [
        ks.KeyEvent(tick_start=3840, tick_end=4200, pitches=[60, 63], raw_pitches=[60, 63], melody_pitch=63),
        ks.KeyEvent(tick_start=4320, tick_end=4680, pitches=[60, 67], raw_pitches=[60, 67], melody_pitch=67),
        ks.KeyEvent(tick_start=4800, tick_end=5160, pitches=[63, 67], raw_pitches=[63, 67], melody_pitch=67),
        ks.KeyEvent(tick_start=5280, tick_end=5640, pitches=[63, 70], raw_pitches=[63, 70], melody_pitch=70),
        ks.KeyEvent(tick_start=5760, tick_end=6120, pitches=[67, 70], raw_pitches=[67, 70], melody_pitch=70),
    ]
    ks.map_pro_to_5lane_keys(fig2_evs)
    fig2_means = [float(np.mean(ev.lanes_5)) for ev in fig2_evs]
    assert all(fig2_means[i] > fig2_means[i - 1] for i in range(1, len(fig2_means))), f"Expected strictly ascending dyad motion, got {[ev.lanes_5 for ev in fig2_evs]}"

    # Verify Hard / Medium / Easy 5-Lane Keys reduction rules directly on compiled `trk5`
    full_5lane = trk5
    by_diff = {"E": {}, "H": {}, "M": {}, "B": {}}
    for ne in full_5lane:
        if not isinstance(ne, pt.NoteEvent):
            continue
        p = int(ne.n)
        if 96 <= p <= 100:
            by_diff["E"].setdefault(int(ne.t), []).append(p - 96)
        elif 84 <= p <= 88:
            by_diff["H"].setdefault(int(ne.t), []).append(p - 84)
        elif 72 <= p <= 76:
            by_diff["M"].setdefault(int(ne.t), []).append(p - 72)
        elif 60 <= p <= 64:
            by_diff["B"].setdefault(int(ne.t), []).append(p - 60)

    # Hard: zero wide [0, x, 4] and zero outer-finger [1, 3, 4] / [2, 3, 4] 3-note triads
    for t_h, ls_h in by_diff["H"].items():
        s_h = sorted(set(ls_h))
        assert not (len(s_h) == 3 and s_h[0] == 0 and s_h[-1] == 4), f"Hard wide 1-5 triad forbidden at tick {t_h}: {s_h}"
        assert tuple(s_h) not in ((1, 3, 4), (2, 3, 4)), f"Hard outer-finger triad forbidden at tick {t_h}: {s_h}"
    # Medium: zero 3-note triads, Finger 1-2-3 (G/R/Y = 0..2) dyads ONLY (0 Blue/Orange chords), >= 960t chord spacing
    med_chord_ticks = []
    for t_m, ls_m in sorted(by_diff["M"].items()):
        s_m = sorted(set(ls_m))
        assert len(s_m) <= 2, f"Medium triad forbidden at tick {t_m}: {s_m}"
        if len(s_m) == 2:
            assert all(l in (0, 1, 2) for l in s_m), f"Medium B/O chord forbidden at tick {t_m}: {s_m}"
            med_chord_ticks.append(t_m)
    for idx_mc in range(1, len(med_chord_ticks)):
        assert (med_chord_ticks[idx_mc] - med_chord_ticks[idx_mc - 1]) >= 960
    # Easy: single notes only, >= 480t spacing
    easy_ticks = sorted(by_diff["B"].keys())
    for t_b in easy_ticks:
        assert len(set(by_diff["B"][t_b])) == 1
    for idx_eb in range(1, len(easy_ticks)):
        assert (easy_ticks[idx_eb] - easy_ticks[idx_eb - 1]) >= 480

    pro_trks = stats["pro_keys_tracks"]
    cond = pt.EventList([pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="CONDUCTOR", tk=0)], duration=int(beat_ticks[-1]))
    pro_summaries, pro_errs = aud.audit_pro_keys_tracks(
        pt.Tracks(
            [
                cond,
                pt.EventList(
                    [pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="PART KEYS", tk=4)] + list(full_5lane),
                    duration=int(beat_ticks[-1]),
                ),
            ]
            + [
                pt.EventList(
                    [pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value=nm, tk=5 + idx_nm)]
                    + [pt.NoteEvent(t=int(e.t), n=e.n, L=int(e.L), v=int(e.v), tk=5 + idx_nm, ch=3) for e in pro_trks[nm] if isinstance(e, pt.NoteEvent)],
                    duration=int(beat_ticks[-1]),
                )
                for idx_nm, nm in enumerate(
                    ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E", "PART KEYS_ANIM_RH", "PART KEYS_ANIM_LH")
                )
            ]
        )
    )
    assert len(pro_summaries) == 6 and pro_errs == []


def test_v553_biomechanical_rhythm_preserving_keys_reduction():
    """
    v5.5.3 regression suite verifying biomechanical & rhythm-preserving piano difficulty reduction
    across 5-Lane PART KEYS and 25-Key Pro Keys (PART REAL_KEYS_M / PART REAL_KEYS_E):
      1. Moderate rubato/syncopated ballad (~1.2 NPS at 178 BPM) retains >= 94% onsets on Hard and
         >= 85% onsets on Medium (no wipeout of +120/+240/+360 syncopations or +160/+320 triplets),
         and Easy retains >= 1 playable note in 100% of active Expert measures.
      2. Hard converts all [0, x, 4], [1, 3, 4], [2, 3, 4] triads, caps compact triads at <= 45% of Expert,
         collapses <240t back-to-back dyads, and shifts [3, 4] (B+O) inward to [2, 3] (Y+B).
      3. Medium has 0 triads, 0 Blue/Orange chords (100% of Medium dyads use Fingers 1-2-3 = {0, 1, 2}
         only on tick % 480 == 0 with >= 960t cooldown), and reserves Orange (4) for isolated climax single notes.
      4. Easy has 0 chords and places >= 90% of single-note gems on Fingers 1-2-3 (G=0, R=1, Y=2).
      5. PART REAL_KEYS_M preserves 8th/triplet/quarter melodic rhythm with <=7st downbeat dyads (>=960t cooldown)
         and PART REAL_KEYS_E covers active piano measures with 0 CARV / Pro Keys audit errors.
    """
    import auditor as aud
    import autocharter as ac
    import difficulty_reducer as dr
    import keys_and_synths as ks
    import package_song as pkg
    import pytakt as pt
    import tempo_and_drums as td

    assert ac.PIPELINE_VERSION == "v8.0.0"

    # Build a 32-active-measure rubato piano ballad at 178.0 BPM starting at bar 5 (tick 9600 >= 2.50s)
    bpm = 178.0
    n_beats = 40 * 4
    beat_times = np.arange(n_beats + 1, dtype=np.float64) * (60.0 / bpm)
    beat_ticks = np.arange(n_beats + 1, dtype=np.int64) * 480

    resolved_evs: list[dict] = []
    key_evs: list[ks.KeyEvent] = []
    triad_shapes = [
        ([0, 2, 4], [52, 60, 67]),
        ([1, 3, 4], [55, 62, 69]),
        ([2, 3, 4], [57, 64, 71]),
        ([0, 1, 2], [48, 55, 60]),
        ([0, 1, 3], [50, 57, 65]),
    ]

    for bar_i in range(5, 37):
        base_t = bar_i * 1920
        if bar_i % 3 == 0:
            # Downbeat triad + syncopated +1080 (+120 off-quarter!) melody note
            lanes_t, pitches_t = triad_shapes[(bar_i // 3) % len(triad_shapes)]
            t1, t2 = base_t, base_t + 1080
            resolved_evs.append({"tick": t1, "lanes": list(lanes_t), "L": 900, "raw_dur": 960, "pitches": list(pitches_t), "melody_pitch": pitches_t[-1], "attack_rms": 0.9})
            resolved_evs.append({"tick": t2, "lanes": [3], "L": 660, "raw_dur": 720, "pitches": [64], "melody_pitch": 64, "attack_rms": 0.75})
            key_evs.append(ks.KeyEvent(tick_start=t1, tick_end=t1 + 960, pitches=[p for p in pitches_t], raw_pitches=list(pitches_t), melody_pitch=pitches_t[-1], lanes_5=list(lanes_t), attack_rms=0.9))
            key_evs.append(ks.KeyEvent(tick_start=t2, tick_end=t2 + 720, pitches=[64], raw_pitches=[64], melody_pitch=64, lanes_5=[3], attack_rms=0.75))
        elif bar_i % 3 == 1:
            # Outer-finger [3, 4] dyad on beat 1 + quarter-triplet / 8th melodic motion (+720, +1040, +1360)
            pts = [
                (base_t, [3, 4], [62, 67], 600),
                (base_t + 720, [1], [60], 240),
                (base_t + 1040, [2], [62], 240),
                (base_t + 1360, [3], [65], 420),
            ]
            for tk_p, ln_p, pi_p, dur_p in pts:
                resolved_evs.append({"tick": tk_p, "lanes": list(ln_p), "L": max(60, dur_p - 120), "raw_dur": dur_p, "pitches": list(pi_p), "melody_pitch": pi_p[-1], "attack_rms": 0.8})
                key_evs.append(ks.KeyEvent(tick_start=tk_p, tick_end=tk_p + dur_p, pitches=list(pi_p), raw_pitches=list(pi_p), melody_pitch=pi_p[-1], lanes_5=list(ln_p), attack_rms=0.8))
        else:
            # Syncopated +360 lead-in + +960 dyad + +1440 climax single note (plus one 4-note 16th burst in bar 14)
            if bar_i == 14:
                burst = [
                    (base_t, [0], [60], 60),
                    (base_t + 120, [1], [62], 60),
                    (base_t + 240, [2], [64], 60),
                    (base_t + 360, [3], [65], 60),
                    (base_t + 480, [4], [67], 960),
                ]
                for tk_p, ln_p, pi_p, dur_p in burst:
                    resolved_evs.append({"tick": tk_p, "lanes": list(ln_p), "L": dur_p, "raw_dur": dur_p, "pitches": list(pi_p), "melody_pitch": pi_p[-1], "attack_rms": 0.85})
                    key_evs.append(ks.KeyEvent(tick_start=tk_p, tick_end=tk_p + max(120, dur_p), pitches=list(pi_p), raw_pitches=list(pi_p), melody_pitch=pi_p[-1], lanes_5=list(ln_p), attack_rms=0.85))
            else:
                pts2 = [
                    (base_t + 360, [0], [57], 480),
                    (base_t + 960, [2, 4], [60, 67], 360),
                    (base_t + 1440, [4], [71], 360),
                ]
                for tk_p, ln_p, pi_p, dur_p in pts2:
                    resolved_evs.append({"tick": tk_p, "lanes": list(ln_p), "L": max(60, dur_p - 120), "raw_dur": dur_p, "pitches": list(pi_p), "melody_pitch": pi_p[-1], "attack_rms": 0.82})
                    key_evs.append(ks.KeyEvent(tick_start=tk_p, tick_end=tk_p + dur_p, pitches=list(pi_p), raw_pitches=list(pi_p), melody_pitch=pi_p[-1], lanes_5=list(ln_p), attack_rms=0.82))

    red_evs, counts = dr.reduce_keys_difficulties(resolved_evs, global_bpm=bpm, tk=4, ch=3)
    n_exp = len(resolved_evs)
    exp_triads = sum(1 for e in resolved_evs if len(e["lanes"]) >= 3)
    active_exp_bars = {int(e["tick"]) // 1920 for e in resolved_evs}

    by_d: dict[str, dict[int, list[int]]] = {"H": {}, "M": {}, "B": {}}
    for ne in red_evs:
        p = int(ne.n)
        if 84 <= p <= 88:
            by_d["H"].setdefault(int(ne.t), []).append(p - 84)
        elif 72 <= p <= 76:
            by_d["M"].setdefault(int(ne.t), []).append(p - 72)
        elif 60 <= p <= 64:
            by_d["B"].setdefault(int(ne.t), []).append(p - 60)

    # 1. Rhythm-Preserving Onset Retention
    assert counts["Hard"]["onsets"] >= int(round(0.94 * n_exp)), f"Hard dropped too many ballad onsets: {counts['Hard']['onsets']}/{n_exp}"
    assert counts["Hard"]["onsets"] < n_exp, "Hard should thin the 4-note 16th burst at 178 BPM"
    assert counts["Medium"]["onsets"] >= int(round(0.85 * n_exp)), f"Medium left dead air: {counts['Medium']['onsets']}/{n_exp}"
    easy_bars = {t // 1920 for t in by_d["B"].keys()}
    assert easy_bars == active_exp_bars, f"Easy left blank active piano measures: missing {sorted(active_exp_bars - easy_bars)}"

    # 2. Hard Biomechanics: 0 [0,x,4] / [1,3,4] / [2,3,4] triads, <=45% triads kept, 0 [3,4] Ring+Pinky dyads
    assert counts["Hard"]["triads"] <= int(np.ceil(0.45 * exp_triads))
    for t_h, ls_h in by_d["H"].items():
        sh = sorted(set(ls_h))
        if len(sh) == 3:
            assert not (sh[0] == 0 and sh[-1] == 4)
            assert tuple(sh) not in ((1, 3, 4), (2, 3, 4))
        elif len(sh) == 2:
            assert sh != [3, 4], f"Hard failed to shift [3, 4] (B+O) dyad inward at tick {t_h}"

    # 3. Medium Biomechanics: 0 triads, 100% G/R/Y (0..2) dyads on strong beats >=960t apart, isolated climax Orange
    med_dyad_t = []
    med_orange_single = 0
    for t_m, ls_m in sorted(by_d["M"].items()):
        sm = sorted(set(ls_m))
        assert len(sm) <= 2
        if len(sm) == 2:
            assert (t_m % 480) == 0
            assert all(l in (0, 1, 2) for l in sm), f"Medium emitted illegal B/O chord {sm} at tick {t_m}"
            med_dyad_t.append(t_m)
        elif sm == [4]:
            med_orange_single += 1
    assert 1 <= len(med_dyad_t) <= int(len(by_d["M"]) * 0.25)
    for i_md in range(1, len(med_dyad_t)):
        assert (med_dyad_t[i_md] - med_dyad_t[i_md - 1]) >= 960
    assert 1 <= med_orange_single <= 4

    # 4. Easy Biomechanics: 100% single notes, >=90% on Fingers 1-2-3 (G=0, R=1, Y=2), all 5 Expert colors represented
    easy_gems = [ls_b[0] for _, ls_b in sorted(by_d["B"].items())]
    assert all(len(set(ls_b)) == 1 for ls_b in by_d["B"].values())
    gry_ratio = sum(1 for l in easy_gems if l in (0, 1, 2)) / float(len(easy_gems))
    assert gry_ratio >= 0.90, f"Expected >=90% Easy gems on Fingers 1-2-3 (G/R/Y), got {gry_ratio:.1%}"
    assert set(easy_gems) == {0, 1, 2, 3, 4}

    # 5. Full 5-Lane + 25-Key Pro Keys Compile & CARV Audit Verification
    trk5, _, _, stats5 = ks.compile_key_events_to_5lane_track(
        key_evs, beat_ticks=beat_ticks, global_bpm=bpm, tick_to_bpm_fn=lambda _t: bpm, tk=4, ch=3
    )
    pro_map = stats5["pro_keys_tracks"]
    rkm_notes = [e for e in pro_map["PART REAL_KEYS_M"] if isinstance(e, pt.NoteEvent) and 48 <= int(e.n) <= 72]
    rke_notes = [e for e in pro_map["PART REAL_KEYS_E"] if isinstance(e, pt.NoteEvent) and 48 <= int(e.n) <= 72]
    rkm_ticks = sorted({int(e.t) for e in rkm_notes})
    rke_bars = {int(e.t) // 1920 for e in rke_notes}
    assert len(rkm_ticks) >= int(round(0.85 * n_exp))
    assert rke_bars == active_exp_bars

    headers = [
        ("PART KEYS", 4, 3),
        ("PART REAL_KEYS_X", 5, 3),
        ("PART REAL_KEYS_H", 6, 3),
        ("PART REAL_KEYS_M", 7, 3),
        ("PART REAL_KEYS_E", 8, 3),
        ("PART KEYS_ANIM_RH", 9, 3),
        ("PART KEYS_ANIM_LH", 10, 3),
    ]
    cond = td.build_dynamic_conductor(beat_times, bpm, "v5.5.3 Biomechanical Piano Test", headers)
    merged = list(cond) + list(trk5)
    for tk_i, nm in enumerate(
        ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E", "PART KEYS_ANIM_RH", "PART KEYS_ANIM_LH"),
        start=5,
    ):
        for ev in pro_map[nm]:
            ev_c = ev.copy()
            ev_c.tk = tk_i
            merged.append(ev_c)
    raw_score = pt.EventList(merged, duration=int(beat_ticks[-1]))
    final_score, _ = pkg.build_drum_fills_events_and_beat(raw_score, beat_times, beat_ticks)
    rep = aud.compute_carv_scorecard(final_score)
    assert rep["pro_keys_errors"] == []
    assert rep["all_ok"] is True


def test_v554_hybrid_drums_from_midi(tmp_path):
    """
    Verify `build_hybrid_drums_from_midi` (MIDI Framework + DSP Audio Gate + RBN/C3 Rules):
      - Auto-aligns lead-in pad offset (`+0.0s` padded vs `+lead_in_pad_sec` unpadded).
      - Strips `MIDI 44` foot-chicks in active measures, low-velocity/inaudible ghost hits,
        and sub-16th buzz rebounds (`dt < 45 ms`).
      - Maps GM Toms (`48 -> 45 -> 41`) to Pro Toms (`98+110`, `99+111`, `100+112`), routes
        accented `MIDI 46` Open Hi-Hat barks & `51` Ride with Measure-Level Right-Hand Cohesion,
        caps simultaneous hand hits to `<= 2`, and passes 100% CARV/Magma audit across 1x & 2x tracks.
    """
    import mido
    import pytakt as pt
    import tempo_and_drums as td
    import package_song as pkg
    import auditor as aud

    sr = 44100
    bpm = 120.0
    beat_sec = 0.5
    pad_sec = 1.50
    dur_sec = 14.0
    n_samples = int(dur_sec * sr)
    t_axis = np.arange(n_samples, dtype=np.float32) / float(sr)
    y = np.zeros(n_samples, dtype=np.float32)
    rng = np.random.default_rng(42)

    def _add_hit(t0: float, kind: str, amp: float = 0.65) -> None:
        i0 = int(round(t0 * sr))
        if i0 < 0 or i0 >= n_samples - int(0.25 * sr):
            return
        if kind == "kick":
            ln = int(0.11 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            sig = amp * np.sin(2.0 * np.pi * 68.0 * tt) * np.exp(-tt / 0.032)
        elif kind == "snare":
            ln = int(0.13 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            noise = rng.standard_normal(ln).astype(np.float32)
            sig = amp * (0.55 * np.sin(2.0 * np.pi * 205.0 * tt) + 0.45 * noise) * np.exp(-tt / 0.038)
        elif kind.startswith("tom_"):
            freq = 330.0 if kind == "tom_hi" else (245.0 if kind == "tom_mid" else 165.0)
            ln = int(0.16 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            sig = amp * np.sin(2.0 * np.pi * freq * tt) * np.exp(-tt / 0.065)
        elif kind == "hat_closed":
            ln = int(0.06 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            noise = rng.standard_normal(ln).astype(np.float32)
            sig = amp * 0.45 * noise * np.sin(2.0 * np.pi * 8200.0 * tt) * np.exp(-tt / 0.015)
        elif kind == "hat_open":
            ln = int(0.22 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            noise = rng.standard_normal(ln).astype(np.float32)
            sig = amp * 0.62 * noise * (0.45 * np.sin(2.0 * np.pi * 3600.0 * tt) + 0.55 * np.sin(2.0 * np.pi * 7800.0 * tt)) * np.exp(-tt / 0.095)
        elif kind == "ride":
            ln = int(0.24 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            noise = rng.standard_normal(ln).astype(np.float32)
            sig = amp * 0.55 * (0.70 * np.sin(2.0 * np.pi * 3400.0 * tt) + 0.30 * noise * np.sin(2.0 * np.pi * 7200.0 * tt)) * np.exp(-tt / 0.115)
        else:  # crash
            ln = int(0.32 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            noise = rng.standard_normal(ln).astype(np.float32)
            sig = amp * 0.95 * noise * (0.50 * np.sin(2.0 * np.pi * 3500.0 * tt) + 0.50 * np.sin(2.0 * np.pi * 8000.0 * tt)) * np.exp(-tt / 0.160)
        y[i0 : i0 + len(sig)] += sig

    del t_axis
    n_beats = int(dur_sec / beat_sec) + 1
    beat_times = np.arange(n_beats, dtype=np.float64) * beat_sec
    beat_ticks = np.arange(n_beats, dtype=np.int64) * 480

    # Author unpadded MIDI events (starting at unpadded 1.50s -> padded 3.00s = Bar 1 Beat 2, >= 2.60s rule)
    # Bar 2 (padded 4.0s..6.0s): Kick+Crash on 4.0s, Closed Hats + Snare + Open-Hat bark on 5.75s, plus MIDI 44 foot-chick & buzz rebound
    # Bar 3 (padded 6.0s..8.0s): Ride measure (MIDI 51) + Kick/Snare
    # Bar 4 (padded 8.0s..10.0s): Descending Pro Tom fill (MIDI 48 -> 45 -> 41)
    unpadded_events = []  # (unpadded_sec, gm_pitch, vel)

    def _queue(padded_t: float, gm_p: int, vel: int, audio_kind: str | None, amp: float = 0.65) -> None:
        if audio_kind is not None:
            _add_hit(padded_t, audio_kind, amp=amp)
        unpadded_events.append((padded_t - pad_sec, gm_p, vel))

    # Bar 2 (padded 4.0s..6.0s)
    _queue(4.00, 36, 105, "kick", 0.75)
    _queue(4.00, 49, 115, "crash", 0.95)
    # Impossible 3-hand stack on 4.00s: add closed hat + snare at 4.00s -> must be capped to <= 2 hands!
    _queue(4.00, 38, 100, "snare", 0.70)
    _queue(4.00, 42, 95, None)
    _queue(4.25, 44, 80, "hat_closed", 0.25)  # Pedal hat foot-chick in active bar -> must be stripped!
    _queue(4.50, 38, 100, "snare", 0.70)
    _queue(4.50, 42, 96, "hat_closed", 0.55)
    _queue(4.52, 38, 90, None)                # Sub-16th buzz duplicate (+20 ms) -> must coalesce!
    _queue(4.625, 38, 28, None)               # Low-velocity ghost snare (v=28) in silence -> must strip!
    _queue(5.00, 36, 100, "kick", 0.72)
    _queue(5.00, 42, 96, "hat_closed", 0.55)
    _queue(5.50, 38, 102, "snare", 0.72)
    _queue(5.75, 46, 108, "hat_open", 0.75)   # Accented Open Hi-Hat bark -> Blue (99)

    # Bar 3 (padded 6.0s..8.0s): Ride measure (51)
    for b_off in (0.0, 0.5, 1.0, 1.5):
        _queue(6.00 + b_off, 51, 98, "ride", 0.62)
    _queue(6.00, 36, 102, "kick", 0.74)
    _queue(6.50, 38, 102, "snare", 0.72)
    _queue(7.00, 36, 102, "kick", 0.74)
    _queue(7.50, 38, 102, "snare", 0.72)

    # Bar 4 (padded 8.0s..10.0s): Descending High -> Mid -> Low Pro Tom fill (48 -> 45 -> 41)
    _queue(8.00, 48, 105, "tom_hi", 0.75)
    _queue(8.50, 45, 105, "tom_mid", 0.75)
    _queue(9.00, 41, 105, "tom_lo", 0.75)
    _queue(10.00, 36, 108, "kick", 0.78)
    _queue(10.00, 49, 118, "crash", 0.95)

    # Write unpadded GM Drum MIDI
    mid_p = str(tmp_path / "unpadded_drums.mid")
    mf = mido.MidiFile(type=1, ticks_per_beat=480)
    t0_trk = mido.MidiTrack()
    t0_trk.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    mf.tracks.append(t0_trk)
    t1_trk = mido.MidiTrack()
    midi_msgs = []
    for ts_u, gp, gv in unpadded_events:
        tk_u = max(0, int(round(ts_u / beat_sec * 480)))
        midi_msgs.append((tk_u, "note_on", gp, gv))
        midi_msgs.append((tk_u + 60, "note_off", gp, 0))
    midi_msgs.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
    prev_t = 0
    for tk_u, mtyp, gp, gv in midi_msgs:
        t1_trk.append(mido.Message(mtyp, channel=9, note=gp, velocity=gv, time=tk_u - prev_t))
        prev_t = tk_u
    mf.tracks.append(t1_trk)
    mf.save(mid_p)

    drums_trk, counts = td.build_hybrid_drums_from_midi(
        midi_path=mid_p,
        y=y,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=None,
        lead_in_pad_sec=pad_sec,
        tk=1,
        ch=10,
    )

    # 1. Lead-in offset auto-detected as +1.50s (unpadded MIDI -> padded audio)
    assert abs(counts["Lead_In_Offset_Sec"] - pad_sec) < 1e-3
    assert counts["Pedal_Hat_Dropped"] >= 1
    assert counts["Buzz_Coalesced"] >= 1
    assert counts["Velocity_Dropped"] >= 1
    assert counts["Open_Hat_Blue_Accents"] >= 1
    assert counts["Tom_Y"] >= 1 and counts["Tom_B"] >= 1 and counts["Tom_G"] >= 1

    # 2. Strict 2-hand physical cap on every Expert tick
    hand_by_tick: dict[int, list[int]] = {}
    for ev in drums_trk:
        if isinstance(ev, pt.NoteEvent) and 97 <= int(ev.n) <= 100:
            hand_by_tick.setdefault(int(ev.t), []).append(int(ev.n))
    assert all(len(p_list) <= 2 for p_list in hand_by_tick.values())

    # 3. Full CARV/Magma audit across PART DRUMS and PART DRUMS_2X
    drums_2x = td.build_drums_2x_track(drums_trk, counts, tk=2, ch=10, always_emit=True)
    headers = [("PART DRUMS", 1, 10), ("PART DRUMS_2X", 2, 10)]
    cond = td.build_dynamic_conductor(beat_times, bpm, "Hybrid Drums Test", headers)
    raw_score = pt.EventList(list(cond) + list(drums_trk) + list(drums_2x), duration=int(beat_ticks[-1]))
    final_score, _ = pkg.build_drum_fills_events_and_beat(raw_score, beat_times, beat_ticks)
    rep = aud.compute_carv_scorecard(final_score)
    assert rep["all_ok"] is True

    # 4. Off-phase (+120t) cached beat-grid guard at >140 BPM (e.g. 162 BPM half-time doubled grids):
    #    Medium must align to the dominant quarter-note phase (120/600/1080/1560) and never collapse below Easy.
    import difficulty_reducer as dr

    phased_exp: list[pt.NoteEvent] = []
    for bar_i in range(2, 10):
        b0 = bar_i * 1920 + 120
        for step_8 in range(8):
            tk_p = b0 + step_8 * 240
            phased_exp.append(pt.NoteEvent(t=tk_p, n=pt.Pitch(98), L=60, v=96, tk=1, ch=10))
            if step_8 in (0, 4):
                phased_exp.append(pt.NoteEvent(t=tk_p, n=pt.Pitch(96), L=60, v=96, tk=1, ch=10))
            elif step_8 in (2, 6):
                phased_exp.append(pt.NoteEvent(t=tk_p, n=pt.Pitch(97), L=60, v=96, tk=1, ch=10))
    _, phased_diff = dr.reduce_drum_difficulties(phased_exp, global_bpm=162.0, tk=1, ch=10)
    assert phased_diff["Hard"]["gems"] > phased_diff["Medium"]["gems"] >= phased_diff["Easy"]["gems"] > 0


def test_v555_auto_drumscript_and_ergonomic_dial_down(tmp_path):
    """
    v5.5.5 regression suite verifying:
      1. Automatic DrumScript discovery & caching (`load_or_run_drumscript_midi`) + `detect_multiband_drums` Hybrid default.
      2. ~15% Hybrid Drum ergonomic dial-down (`1x` right-foot >=480t recovery after 8th kick pair at >=125 BPM while
         keeping 100% of rapid kicks in `Kick_Ticks_2X`, off-beat 16th hi-hat stripping within <=240t of Snare, and
         240t post-crash right-hand reset at >=110 BPM).
      3. v5.5.5 Expert Piano triad pacing (triads strictly on `tick % 480 == 0` with `>= 480t` clearance and `>= 960t` cooldown).
    """
    import mido
    import pytakt as pt
    import soundfile as sf
    import tempo_and_drums as td
    import keys_and_synths as ks

    sr = 44100
    bpm = 132.0
    beat_sec = 60.0 / bpm
    dur_sec = 10.0
    n_samples = int(dur_sec * sr)
    y = np.zeros(n_samples, dtype=np.float32)
    rng = np.random.default_rng(555)

    def _hit(tk_val: int, kind: str, amp: float = 0.72) -> float:
        t0 = float(tk_val) / 480.0 * beat_sec
        i0 = int(round(t0 * sr))
        if 0 <= i0 < n_samples - int(0.22 * sr):
            if kind == "kick":
                ln = int(0.10 * sr)
                tt = np.arange(ln, dtype=np.float32) / float(sr)
                sig = amp * np.sin(2.0 * np.pi * 65.0 * tt) * np.exp(-tt / 0.030)
            elif kind == "snare":
                ln = int(0.12 * sr)
                tt = np.arange(ln, dtype=np.float32) / float(sr)
                sig = amp * (0.5 * np.sin(2.0 * np.pi * 210.0 * tt) + 0.5 * rng.standard_normal(ln).astype(np.float32)) * np.exp(-tt / 0.035)
            elif kind == "crash":
                ln = int(0.25 * sr)
                tt = np.arange(ln, dtype=np.float32) / float(sr)
                sig = amp * rng.standard_normal(ln).astype(np.float32) * np.sin(2.0 * np.pi * 5200.0 * tt) * np.exp(-tt / 0.14)
            else:
                ln = int(0.06 * sr)
                tt = np.arange(ln, dtype=np.float32) / float(sr)
                sig = amp * 0.50 * rng.standard_normal(ln).astype(np.float32) * np.sin(2.0 * np.pi * 8000.0 * tt) * np.exp(-tt / 0.015)
            y[i0 : i0 + len(sig)] += sig
        return t0

    n_beats = int(dur_sec / beat_sec) + 1
    beat_times = np.arange(n_beats, dtype=np.float64) * beat_sec
    beat_ticks = np.arange(n_beats, dtype=np.int64) * 480

    # Bar 4 (tick 7680 >= 2.60s at 132 BPM):
    # - Crash + Kick at 7680, followed by Yellow Hat at 7680+240 (must be suppressed by 240t post-crash reset at >=110 BPM!)
    # - 3 consecutive 8th kicks at 7680, 7920, 8160 -> 8160 must be dropped on 1x (480t recovery) while preserved in 2X!
    # - Snare backbeat at 8640 with off-beat 16th hat at 8520 (within <=240t of Snare -> stripped!)
    b4 = 4 * 1920  # 7680
    gm_notes = []
    for tk_k in (b4, b4 + 240, b4 + 480):
        _hit(tk_k, "kick", 0.78)
        gm_notes.append((tk_k, 36, 108))
    _hit(b4, "crash", 0.95)
    gm_notes.append((b4, 49, 116))
    for off_8 in (240, 480, 720, 960, 1200, 1440, 1680):
        _hit(b4 + off_8, "hat", 0.65)
        gm_notes.append((b4 + off_8, 42, 98))
    _hit(b4 + 960, "snare", 0.76)
    gm_notes.append((b4 + 960, 38, 106))
    # Off-beat 16th hi-hat 120t before Snare backbeat
    _hit(b4 + 840, "hat", 0.55)
    gm_notes.append((b4 + 840, 42, 90))

    stem_dir = tmp_path / "stems" / "09 - Test Hybrid Song"
    ext_out = tmp_path / "drum_outputs"
    stem_dir.mkdir(parents=True)
    ext_out.mkdir(parents=True)
    sf.write(str(stem_dir / "drums.wav"), y, sr)

    ext_mid_path = ext_out / "09_test_hybrid_song_drums.mid"
    mf = mido.MidiFile(type=1, ticks_per_beat=480)
    tr0 = mido.MidiTrack()
    tr0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    mf.tracks.append(tr0)
    tr1 = mido.MidiTrack()
    ev_m = []
    for tk_g, gp, gv in gm_notes:
        ev_m.append((tk_g, "note_on", gp, gv))
        ev_m.append((tk_g + 60, "note_off", gp, 0))
    ev_m.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
    pt_prev = 0
    for tk_g, mtyp, gp, gv in ev_m:
        tr1.append(mido.Message(mtyp, channel=9, note=gp, velocity=gv, time=tk_g - pt_prev))
        pt_prev = tk_g
    mf.tracks.append(tr1)
    mf.save(str(ext_mid_path))

    # 1. Verify load_or_run_drumscript_midi finds slug match & caches _drumscript_drums.mid
    cached_mid = td.load_or_run_drumscript_midi(
        stem_dir=str(stem_dir),
        drums_wav=str(stem_dir / "drums.wav"),
        run_if_missing=False,
        drumscript_outputs_dir=str(ext_out),
        bridge_stems_root=str(tmp_path / "no_bridge"),
    )
    assert cached_mid is not None and cached_mid.endswith("_drumscript_drums.mid")
    assert (stem_dir / "_drumscript_drums.mid").is_file()

    # 2. Verify detect_multiband_drums automatically routes through Hybrid engine and applies ~15% dial-down
    drums_trk, d_counts = td.detect_multiband_drums(
        y=y,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        stem_dir=str(stem_dir),
        auto_run_drumscript=False,
    )
    assert d_counts.get("Hybrid_Mode") is True
    exp_by_t: dict[int, set[int]] = {}
    for ne in drums_trk:
        if isinstance(ne, pt.NoteEvent) and 96 <= int(ne.n) <= 100:
            exp_by_t.setdefault(int(ne.t), set()).add(int(ne.n))

    # 3rd consecutive 8th kick (b4 + 480) dropped on 1x for right-foot recovery, preserved in Kick_Ticks_2X!
    assert 96 in exp_by_t.get(b4, set()) and 96 in exp_by_t.get(b4 + 240, set())
    assert 96 not in exp_by_t.get(b4 + 480, set())
    assert (b4 + 480) in set(d_counts.get("Kick_Ticks_2X", []))

    # 240t post-crash right-hand reset at 132 BPM (>=110 BPM): Yellow Hat at b4 + 240 suppressed!
    assert 98 not in exp_by_t.get(b4 + 240, set())
    # Off-beat 16th Hi-Hat at b4 + 840 (120t before Snare at b4 + 960) stripped!
    assert 98 not in exp_by_t.get(b4 + 840, set())

    # 3. Verify v5.5.5 Expert Piano Triad Pacing
    pm = tmp_path / "triad_pacing.mid"
    mf_p = mido.MidiFile(type=1, ticks_per_beat=480)
    tp0 = mido.MidiTrack()
    tp0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    mf_p.tracks.append(tp0)
    tp1 = mido.MidiTrack()
    # Triads at: 2880 (strong beat, >=480t clearance -> TRIAD), 3360 (only 480t after 2880 < 960t cooldown -> DYAD),
    # 3600 (off-beat 8th -> DYAD), 4320 (>=960t after 2880 & >=480t clearance -> TRIAD)
    p_evs = []
    for tk_p, chord_p in ((2880, (60, 64, 67)), (3360, (62, 65, 69)), (3600, (64, 67, 71)), (4320, (60, 65, 69))):
        for cp in chord_p:
            p_evs.append((tk_p, "note_on", cp, 90))
            p_evs.append((tk_p + 200, "note_off", cp, 0))
    p_evs.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
    pt_p = 0
    for tk_p, mt, cp, cv in p_evs:
        tp1.append(mido.Message(mt, channel=0, note=cp, velocity=cv, time=tk_p - pt_p))
        pt_p = tk_p
    mf_p.tracks.append(tp1)
    mf_p.save(str(pm))

    bt_120 = np.arange(25, dtype=np.float64) * 0.5
    bk_120 = np.arange(25, dtype=np.int64) * 480
    t2tk, tk2bpm = ks.make_tempo_interpolators(bt_120, bk_120, 120.0)
    kevs, _ = ks.load_transkun_midi_events(str(pm), t2tk, tk2bpm, pad_sec=0.0)
    ks.map_pro_to_5lane_keys(kevs)
    by_tk_p = {int(e.tick_start): e for e in kevs}
    assert len(by_tk_p[2880].lanes_5) == 3
    assert len(by_tk_p[3360].lanes_5) == 2
    assert len(by_tk_p[3600].lanes_5) == 2
    assert len(by_tk_p[4320].lanes_5) == 3


def test_v555_version_tagging_ogg_seeding_and_drum_monotonicity(tmp_path, monkeypatch):
    """
    Verify v5.5.5 Rollout Polish:
      1. `(v5.5.5)` output folder & `song.ini` title tagging (`format_versioned_name`, `strip_version_and_build_tags`, `write_song_ini`).
      2. Instant `.ogg` (> 10 KB) and `album.png` seeding from un-suffixed `Output/<song_id>` into `Output/<song_id> (v5.5.5)` with 0 FFmpeg calls.
      3. `reduce_drum_difficulties` `Medium >= int(1.15 * Easy)` monotonicity guard on mixed-phase loud-chorus drum grooves.
    """
    import soundfile as sf
    import autocharter as ac
    import package_song as pkg
    import difficulty_reducer as dr

    assert ac.PIPELINE_VERSION == pkg.PIPELINE_VERSION == "v8.0.0"

    # 1. Version formatting & subtitle-preserving tag stripping
    assert pkg.format_versioned_name("05 - Cry", "v5.6.4") == "05 - Cry (v5.6.4)"
    assert pkg.format_versioned_name("05 - Cry (v5.6.4)", "v5.6.4") == "05 - Cry (v5.6.4)"
    assert pkg.strip_version_and_build_tags("23 - Homesick (Piano) (v5.6.4)") == "23 - Homesick (Piano)"
    assert (
        pkg.strip_version_and_build_tags("06 - Song [Instrumental Version] (v5.6.4)")
        == "06 - Song [Instrumental Version]"
    )
    assert (
        pkg.strip_version_and_build_tags("B02- Fairy [Cover] [20261029_1857_v5.4.3]")
        == "B02- Fairy [Cover]"
    )

    # 2. Instant .ogg + album.png seeding from un-suffixed base folder + versioned song.ini `name = ... (v5.6.3)`
    sr = 22050
    rng = np.random.default_rng(42)
    t_arr = np.linspace(0.0, 4.0, int(4.0 * sr), dtype=np.float32)
    sig = np.column_stack(
        [
            0.20 * np.sin(2.0 * np.pi * 220.0 * t_arr) + 0.08 * rng.standard_normal(len(t_arr), dtype=np.float32),
            0.20 * np.sin(2.0 * np.pi * 330.0 * t_arr) + 0.08 * rng.standard_normal(len(t_arr), dtype=np.float32),
        ]
    ).astype(np.float32)
    stem_dir = tmp_path / "stems" / "05 - Cry"
    stem_dir.mkdir(parents=True)
    for w_fn in ("drums.wav", "bass.wav", "guitar.wav", "piano.wav", "vocals.wav", "other.wav"):
        sf.write(str(stem_dir / w_fn), sig, sr, subtype="PCM_16")

    out_root = tmp_path / "Output"
    donor_dir = out_root / "05 - Cry"
    donor_dir.mkdir(parents=True)
    for o_fn in ("drums.ogg", "bass.ogg", "guitar.ogg", "keys.ogg", "vocals.ogg", "song.ogg"):
        sf.write(str(donor_dir / o_fn), sig, sr, format="OGG", subtype="VORBIS")
        assert (donor_dir / o_fn).stat().st_size > 10240
    (donor_dir / "album.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"A" * 2048)

    ffmpeg_invocations: list[list[str]] = []

    def _forbid_ffmpeg(cmd, *a, **kw):
        ffmpeg_invocations.append(list(cmd))
        raise AssertionError(f"FFmpeg should not be called when donor .ogg/album.png exist: {cmd}")

    monkeypatch.setattr(pkg, "find_ffmpeg_executable", lambda: "fake_ffmpeg")
    monkeypatch.setattr(pkg.subprocess, "run", _forbid_ffmpeg)

    ver_dir = out_root / "05 - Cry (v5.6.4)"
    dur_ms = pkg.convert_stems_to_ogg(
        stem_dir=str(stem_dir),
        out_dir=str(ver_dir),
        song_id="05 - Cry",
        include_keys=True,
        include_vocals=True,
        include_guitar=True,
        include_bass=True,
        include_drums=True,
        reencode_audio=False,
    )
    assert dur_ms == 4000
    assert ffmpeg_invocations == []
    for o_fn in ("drums.ogg", "bass.ogg", "guitar.ogg", "keys.ogg", "vocals.ogg", "song.ogg"):
        assert (ver_dir / o_fn).is_file() and (ver_dir / o_fn).stat().st_size > 10240

    seeded_png = pkg.export_album_art(
        audio_path=None,
        out_dir=str(ver_dir),
        album_dir=None,
        song_id="05 - Cry",
    )
    assert seeded_png is not None and os.path.isfile(seeded_png)
    assert ffmpeg_invocations == []

    ini_p, _ = pkg.write_song_ini(
        out_dir=str(ver_dir),
        song_length_ms=dur_ms,
        name="Cry",
        artist="Benson Boone",
        album="Fireworks & Rollerblades",
        genre="Pop",
        year="2024",
        timestamp="2026-10-31 18:00",
        tag="keys_indie",
    )
    ini_txt = open(ini_p, "r", encoding="utf-8").read()
    assert f"name = {pkg.format_song_ini_title('Cry', pkg.PIPELINE_VERSION)}\n" in ini_txt
    assert "name = Cry\n" in ini_txt
    assert "charter = 7bitrocker.com\n" in ini_txt
    assert "loading_phrase = Charted with 7-Bit Rocker - 7bitrocker.com\n" in ini_txt
    assert f"generator = 7-Bit Rocker ({pkg.PIPELINE_VERSION})\n" in ini_txt
    assert pkg.format_song_ini_title("Cry", "v7.0.0") == "Cry"
    assert pkg.format_song_ini_title("Cry (v6.2.0)", "v6.2.0") == "Cry"
    assert pkg.format_song_ini_title("V7.0 Cry", "v7.0.0") == "Cry"
    assert pkg.format_song_ini_title("Sleigh Ride", "v6.0.1-lr", include_version_prefix=True) == "V6.0.1-lr Sleigh Ride"
    assert pkg.strip_version_and_build_tags("V7.0 Cry") == "Cry"
    assert pkg.strip_version_and_build_tags("V2 Schneider") == "V2 Schneider"

    # 3. Verify `Hard > Medium >= int(1.15 * Easy)` Drum Monotonicity Guard on mixed-phase loud-chorus drums (~65% mod 240 == 120)
    mixed_exp: list[pt.NoteEvent] = []
    # 6 bars on standard grid (12 ticks) + 6 loud chorus bars shifted by +120t (24 ticks -> 66.7% < 75% phase switch)
    for m in range(2, 8):
        b0 = m * 1920
        mixed_exp.append(pt.NoteEvent(b0, pt.Pitch(96), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 960, pt.Pitch(97), 60, 100, tk=3, ch=10))
    for m in range(8, 14):
        b0 = m * 1920
        # Crash at +120t makes bar loud on Easy (2-hand Snare+Cymbal) while off standard `t % 480 == 0` grid!
        mixed_exp.append(pt.NoteEvent(b0 + 120, pt.Pitch(96), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 120, pt.Pitch(100), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 360, pt.Pitch(99), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 600, pt.Pitch(97), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 600, pt.Pitch(99), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 1080, pt.Pitch(96), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 1080, pt.Pitch(99), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 1560, pt.Pitch(97), 60, 100, tk=3, ch=10))
        mixed_exp.append(pt.NoteEvent(b0 + 1560, pt.Pitch(99), 60, 100, tk=3, ch=10))

    red_evs, d_cnts = dr.reduce_drum_difficulties(mixed_exp, tk=3, ch=10, global_bpm=108.0)
    assert d_cnts["Hard"]["gems"] > d_cnts["Medium"]["gems"]
    assert d_cnts["Medium"]["gems"] >= int(1.15 * d_cnts["Easy"]["gems"])
    assert d_cnts["Medium"]["gems"] > d_cnts["Easy"]["gems"] > 0
    # Verify 0 3-limb hits on Medium and 0 Kick+Hand pairs on Easy
    med_by_t: dict[int, list[int]] = {}
    easy_by_t: dict[int, list[int]] = {}
    for ev in red_evs:
        p = int(ev.n)
        if 72 <= p <= 76:
            med_by_t.setdefault(int(ev.t), []).append(p - 72)
        elif 60 <= p <= 64:
            easy_by_t.setdefault(int(ev.t), []).append(p - 60)
    assert all(len(v) <= 2 for v in med_by_t.values())
    assert all(not (0 in v and len(v) > 1) for v in easy_by_t.values())


def test_v555_offphase_5lane_retention_kick_pacing_and_realtime_keys_chords(tmp_path):
    """
    Verify v5.5.5 Surgical Playability & Retention Fixes:
      1. `reduce_5lane_difficulties`: off-phase (`+120t`) & syncopated Guitar/Bass charts retain >=48% of Hard
         (and >=1.35x Easy, < Hard) on Medium and >=28% of Hard on Easy without note collapse.
      2. `pace_single_pedal_kicks`: preserves isolated 8th kicks and 2-hit 8th rock kick pairs (including `+120t`
         phase-shifted grids), thins 3+ consecutive 8th kick chains at >=135 BPM, strips `dt <= 120` double-kick
         bursts at >=105 BPM, and enforces `len(Kick_1X) >= int(0.65 * len(non_16th_Kick_2X))`.
      3. `detect_ghost_piano_bleed`: gates faint AI guitar bleed (`piano_rms < 0.0045` with `ai_mode=True`, even
         in `multistem` folders like B10).
      4. `load_transkun_midi_events`: enforces real-time (`ms`) chord clearance (`dt_to_next_ms >= 220 ms`, and
         `ms_since_last_chord >= 320 ms` at `>= 150 BPM`) so 190 BPM charts mix ~55-70% single notes and ~30-45% chords.
    """
    import mido
    import difficulty_reducer as dr
    import tempo_and_drums as td
    import guitar_and_bass as gab
    import keys_and_synths as ks

    # 1. Off-phase (+120t) Guitar & Bass charts must NOT collapse on Medium/Easy
    offphase_gtr = []
    for bar in range(2, 26):
        b0 = bar * 1920 + 120
        for step in range(8):
            offphase_gtr.append(
                {
                    "tick": b0 + step * 240,
                    "lanes": [0, 2] if step in (0, 4) else [step % 5],
                    "L": 60,
                    "raw_dur": 120,
                    "is_hopo": (step % 2 == 1),
                    "local_bpm": 130.0,
                }
            )
    _, g_cnts = dr.reduce_5lane_difficulties(
        offphase_gtr,
        min_sustain_ticks=360,
        sustain_gap_ticks=120,
        tk=1,
        ch=1,
        global_bpm=130.0,
    )
    h_on = g_cnts["Hard"]["onsets"]
    m_on = g_cnts["Medium"]["onsets"]
    e_on = g_cnts["Easy"]["onsets"]
    assert len(offphase_gtr) > h_on > m_on > e_on
    assert e_on >= int(0.28 * h_on)
    assert m_on >= max(int(0.48 * h_on), int(1.35 * e_on))

    # Syncopated mixed-offset acoustic riff (non-uniform offsets 120, 360, 720, 1320)
    sync_bass = []
    for bar in range(2, 22):
        b0 = bar * 1920
        for off_t, ln in ((120, 0), (360, 1), (840, 2), (1320, 3), (1680, 1)):
            sync_bass.append(
                {
                    "tick": b0 + off_t,
                    "lanes": [ln],
                    "L": 60,
                    "raw_dur": 240,
                    "is_hopo": False,
                    "local_bpm": 96.0,
                }
            )
    _, b_cnts = dr.reduce_5lane_difficulties(
        sync_bass,
        min_sustain_ticks=360,
        sustain_gap_ticks=120,
        tk=2,
        ch=2,
        is_bass=True,
        global_bpm=96.0,
    )
    bh, bm, be = b_cnts["Hard"]["onsets"], b_cnts["Medium"]["onsets"], b_cnts["Easy"]["onsets"]
    assert len(sync_bass) >= bh > bm > be
    assert be >= int(0.28 * bh)
    assert bm >= max(int(0.48 * bh), int(1.35 * be))

    # 2. Balanced Single-Foot Kick Pacing on +120t phase-shifted rock groove at 144 BPM
    # Bar 2: 2-hit 8th rock pair (3960, 4200) + isolated kick (4920) -> ALL 3 kept!
    # Bar 3: 3-hit 8th chain (5880, 6120, 6360) -> 6360 dropped (2 of 3 kept)!
    # Bar 4: 2-hit 16th double-kick burst (7800, 7920) -> thinned to 1 kick!
    raw_kicks_2x = [3960, 4200, 4920, 5880, 6120, 6360, 7800, 7920]
    paced_1x, _ = td.pace_single_pedal_kicks(raw_kicks_2x, tom_tick_set=set(), global_bpm=144.0)
    assert 3960 in paced_1x and 4200 in paced_1x and 4920 in paced_1x
    assert 5880 in paced_1x and 6120 in paced_1x and 6360 not in paced_1x
    assert len([k for k in paced_1x if k in (7800, 7920)]) == 1
    assert len(paced_1x) >= int(0.65 * 7)  # 7 non-16th kicks -> >= 4 (actual = 6)

    # 3. AI-mode faint piano bleed gate (< 0.0045 RMS in multistem mode, e.g. B10)
    b10_like_info = {
        "stem_mode": "multistem",
        "ai_profile": {"ai_mode": True},
        "guitar": {"rms": 0.0370, "active": True, "active_bar_ratio": 0.90, "hi_pluck_ratio": 2.07},
        "piano": {"rms": 0.0038, "active": True, "active_bar_ratio": 0.54},
        "other": {"rms": 0.0030, "active": True, "active_bar_ratio": 0.40},
    }
    gh_b10 = gab.detect_ghost_piano_bleed("", b10_like_info)
    assert gh_b10["is_ghost_piano"] is True

    # 4. High-BPM (190 BPM) Real-Time (ms) Piano Chord Clearance
    pm_190 = tmp_path / "fast_190_piano.mid"
    mf_fast = mido.MidiFile(type=1, ticks_per_beat=480)
    tf0 = mido.MidiTrack()
    tf0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(190.0), time=0))
    mf_fast.tracks.append(tf0)
    tf1 = mido.MidiTrack()
    ev_f = []
    # Start at tick 9600 (>= 3.15s at 190 BPM):
    # - 8 quarter-note chords (dt = 480t = 315.8 ms < 320 ms -> alternates chord/single = 4 chords + 4 singles)
    # - 4 eighth-note chords (dt = 240t = 157.9 ms < 220 ms -> collapses to singles)
    t_cur = 9600
    for step_q in range(8):
        for cp in (55, 64, 67) if (step_q % 2 == 0) else (57, 65, 69):
            ev_f.append((t_cur, "note_on", cp, 88))
            ev_f.append((t_cur + 180, "note_off", cp, 0))
        t_cur += 480
    for step_e in range(4):
        for cp in (60, 67):
            ev_f.append((t_cur, "note_on", cp, 86))
            ev_f.append((t_cur + 100, "note_off", cp, 0))
        t_cur += 240
    ev_f.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
    pt_f = 0
    for tk_f, mt_f, cp_f, cv_f in ev_f:
        tf1.append(mido.Message(mt_f, channel=0, note=cp_f, velocity=cv_f, time=tk_f - pt_f))
        pt_f = tk_f
    mf_fast.tracks.append(tf1)
    mf_fast.save(str(pm_190))

    bt_190 = np.arange(60, dtype=np.float64) * (60.0 / 190.0)
    bk_190 = np.arange(60, dtype=np.int64) * 480
    t2tk_190, tk2bpm_190 = ks.make_tempo_interpolators(bt_190, bk_190, 190.0)
    kevs_190, _ = ks.load_transkun_midi_events(str(pm_190), t2tk_190, tk2bpm_190, pad_sec=0.0)
    ks.map_pro_to_5lane_keys(kevs_190)
    n_tot_190 = len(kevs_190)
    n_chords_190 = sum(1 for e in kevs_190 if len(e.lanes_5) >= 2)
    chord_ratio_190 = n_chords_190 / float(max(n_tot_190, 1))
    assert 0.25 <= chord_ratio_190 <= 0.50


def test_v561_fetch_instruments_and_solo_intro_and_duet_safeguards(tmp_path):
    """
    Verify v5.6.1 Playtest Safeguards:
      1. `fetch_instruments.py` offline stem fingerprinting & `recommend_chart_hints_from_discovery()`
         for dual-guitar / bassless acoustic duets (`"bass": "rhythm_split"`).
      2. `tempo_and_drums.is_onset_audible()` unmasked solo-stem intro allowance (rescuing opening
         solo guitar notes >= 2.50s when the stem dominates >= 45% of mix energy).
      3. `guitar_and_bass.detect_preflight_stem_routing()` automatic `rhythm_split` detection when
         `bass.wav` has high-frequency guitar bleed (`b_rms = 0.0086 < 0.012`) but near-zero
         sub-180 Hz fundamental (`sub180_p95 < 0.0045`).
    """
    import soundfile as sf
    import fetch_instruments as fi
    import guitar_and_bass as gab
    import tempo_and_drums as td

    # 1. Solo-stem intro audibility gate (05 - Lower the Heavens pattern at t=2.72s)
    sr_a = 22050
    mix_rms = np.full(400, 0.039, dtype=np.float32)
    band_rms = np.full(400, 0.038, dtype=np.float32)
    # mix_floor * 1.15 = 0.0412 * 1.15 = 0.0474 > 0.039, but band_rms (0.038) >= 0.45 * mix_rms (0.039)
    assert td.is_onset_audible(
        t_sec=2.72,
        sr=sr_a,
        mix_rms=mix_rms,
        mix_floor=0.0412,
        band_rms=band_rms,
        band_floor=0.0258,
    ) is True
    # Before 2.50s must still be strictly rejected
    assert td.is_onset_audible(
        t_sec=2.40,
        sr=sr_a,
        mix_rms=mix_rms,
        mix_floor=0.0412,
        band_rms=band_rms,
        band_floor=0.0258,
    ) is False

    # 2. Dual-guitar / bassless duet stem fingerprint & pre-flight routing (03 - Broken Headlights pattern)
    stem_d = tmp_path / "duet_stems"
    stem_d.mkdir()
    sr_w = 11025
    t_w = np.arange(sr_w * 4, dtype=np.float32) / float(sr_w)
    # Stereo guitar with L/R decorrelation and both low (140 Hz) and high (440 Hz) energy
    y_g_l = 0.14 * np.sin(2.0 * np.pi * 140.0 * t_w) + 0.12 * np.sin(2.0 * np.pi * 440.0 * t_w)
    y_g_r = 0.14 * np.sin(2.0 * np.pi * 140.0 * t_w) + 0.12 * np.cos(2.0 * np.pi * 660.0 * t_w)
    sf.write(str(stem_d / "guitar.wav"), np.column_stack([y_g_l, y_g_r]), sr_w)
    # Bass stem has only > 300 Hz guitar bleed (rms ~ 0.0086) and near-zero sub-180 Hz energy
    y_b_bleed = 0.012 * np.sin(2.0 * np.pi * 380.0 * t_w)
    sf.write(str(stem_d / "bass.wav"), y_b_bleed, sr_w)
    for quiet_nm in ("drums", "piano", "other", "vocals"):
        sf.write(str(stem_d / f"{quiet_nm}.wav"), np.zeros_like(t_w), sr_w)

    fp = fi.analyze_stem_instrument_fingerprint(str(stem_d))
    assert fp["is_dual_guitar_or_bassless_duo"] is True
    assert fp["bass_sub180_p95"] < 0.0025
    assert fp["guitar_stereo_decorr"] > 0.05

    rec_res = fi.recommend_chart_hints_from_discovery(
        song_id="03 - Broken Headlights",
        local_meta={"artist": "The Milk Carton Kids", "title": "Broken Headlights", "genre": "Folk"},
        itunes_info={"ok": False},
        mb_info={"ok": False},
        stem_fp=fp,
    )
    assert rec_res["recommended_hints"].get("bass") == "rhythm_split"

    routing_duet = gab.detect_preflight_stem_routing(str(stem_d), resolved_hints={})
    assert routing_duet["bass_mode"] == "rhythm_split"
    assert routing_duet["auto_acoustic_duo"] is True


def test_v562_audit_fixes_and_cli_enhancements(tmp_path, monkeypatch):
    """
    Verify v5.6.2 comprehensive audit & improvement roadmap fixes:
      1. `P0-1`: `keys_and_synths.compile_key_events_to_5lane_track` preserves `KeyEvent.lane_ends_5`
         sustains after `apply_auto_polish_pass` removes/merges micro-stutters.
      2. `P0-2` & `P0-3`: `prune_old_song_outputs` never resurrects disabled `keys.ogg` / `vocals.ogg`
         when `song.ini` has `diff_keys = -1` / `diff_vocals = -1`, and `_ogg_matches_ref_wav` rejects
         corrupted `b"OggS..."` payloads.
      3. `P0-5`: `resolve_song_chart_hints` exempts `B04- 05 - Fresh Snow` (`is_benchmark=True`) from
         `"benchmark_exempt": true` wildcards while keeping normal `"05 - Fresh Snow"` keyless, and
         orders artist wildcards (`*Moonlit Sailor*`) before track overrides (`*Waterfall*`).
      4. `P1-1`, `P1-3`, `P1-5` & `P2-3`: `[7br_padded:true]` `.lrc` tag prevents double lead-in shifts,
         `build_pytakt_vocal_track("HARM2", ...)` strips empty `MIDI 105` phrases (`audit_vocal_tracks`
         enforces non-empty `HARM2` `105` phrases), and `write_song_ini` matches `auditor` tiers 100%.
      5. `P2-1` & CLI: `discover_songs` namespaces colliding multi-album track names, and `7br.py diff`
         + `7br.py doctor` succeed cleanly.
    """
    import importlib
    import pytakt as pt
    import soundfile as sf
    import auditor as aud
    import autocharter as ac
    import guitar_and_bass as gab
    import keys_and_synths as ks
    import package_song as pkg
    import vocals_and_harmonies as vh

    cli_7br = importlib.import_module("7br")

    # 1. P0-1: Keys sustain index preservation across auto_polish micro-stutter removal
    kevs = [
        ks.KeyEvent(tick_start=2880, tick_end=2910, pitches=[60], raw_pitches=[60], lanes_5=[0], lane_ends_5={0: 2910}),
        ks.KeyEvent(tick_start=2915, tick_end=2945, pitches=[62], raw_pitches=[62], lanes_5=[1], lane_ends_5={1: 2945}),
        ks.KeyEvent(
            tick_start=3360,
            tick_end=4320,
            pitches=[64, 67],
            raw_pitches=[64, 67],
            lanes_5=[2, 3],
            lane_ends_5={2: 4320, 3: 4320},
        ),
    ]
    k_trk, _k_gems, _k_od, k_sum = ks.compile_key_events_to_5lane_track(
        kevs,
        beat_ticks=np.arange(0, 13, dtype=np.int64) * 480,
        global_bpm=120.0,
        tk=4,
        ch=3,
        auto_polish=True,
    )
    sustained_t3360 = [
        int(round(ev.L))
        for ev in k_trk
        if hasattr(ev, "n") and hasattr(ev, "L") and 96 <= int(ev.n) <= 100 and int(round(ev.t)) == 3360
    ]
    assert sustained_t3360 and max(sustained_t3360) >= 600, (
        f"Expected downstream KeyEvent sustain preserved after auto_polish, got {sustained_t3360}"
    )
    assert k_sum["sustain_events"] >= 1

    # 2. P0-2 & P0-3: prune_old_song_outputs respects diff_keys=-1 / diff_vocals=-1 & _ogg_matches_ref_wav checks OggS
    out_root = tmp_path / "OutputRetention"
    old_d = out_root / "Test Song [20260101_1200_v1]"
    mid_d = out_root / "Test Song [20260201_1200_v2]"
    new_d = out_root / "Test Song (v5.6.0)"
    for idx_d, d_p in enumerate((old_d, mid_d, new_d)):
        d_p.mkdir(parents=True)
        sc_min = pt.EventList()
        sc_min.append(pt.TempoEvent(0, 120.0, tk=0))
        sc_min.append(pt.MetaEvent(3840, pt.M_EOT, b"", tk=0))
        sc_min.append(pt.MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1))
        sc_min.append(pt.NoteEvent(t=2880, n=96, L=120 + idx_d * 240, v=96, tk=1, ch=1))
        sc_min.append(pt.MetaEvent(3840, pt.M_EOT, b"", tk=1))
        sc_min.writesmf(str(d_p / "notes.mid"))
        os.utime(d_p / "notes.mid", (1700000000 + idx_d * 1000, 1700000000 + idx_d * 1000))
    (old_d / "guitar.ogg").write_bytes(b"X" * 16000)
    (old_d / "keys.ogg").write_bytes(b"X" * 16000)
    (old_d / "vocals.ogg").write_bytes(b"X" * 16000)
    (new_d / "keys.ogg").write_bytes(b"X" * 16000)  # stale resurrected file that must be cleaned!
    for d_kept in (mid_d, new_d):
        (d_kept / "song.ini").write_text(
            "[song]\nname = Test Song\ndiff_guitar = 3\ndiff_keys = -1\ndiff_vocals = -1\n",
            encoding="utf-8",
        )
    prune_res = pkg.prune_old_song_outputs(str(out_root), keep_versions=2, dry_run=False)
    assert prune_res["removed_count"] == 1
    assert (new_d / "guitar.ogg").is_file()
    assert not (new_d / "keys.ogg").exists()
    assert not (new_d / "vocals.ogg").exists()

    corrupt_stems = tmp_path / "corrupt_stems"
    corrupt_out = tmp_path / "corrupt_out"
    corrupt_stems.mkdir()
    corrupt_out.mkdir()
    for w_fn in ("guitar.wav", "other.wav"):
        sf.write(str(corrupt_stems / w_fn), np.zeros(22050 * 4, dtype=np.float32), 22050)
    (corrupt_out / "guitar.ogg").write_bytes(
        b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x01\x1e\x01vorbis" + b"\xff" * 16000
    )
    (corrupt_out / "song.ogg").write_bytes(b"CORRUPT_PAYLOAD_" * 1024)
    ref_corrupt_valid_ogg = tmp_path / "_ref_corrupt_valid.ogg"
    sf.write(
        str(ref_corrupt_valid_ogg),
        np.zeros(22050 * 4, dtype=np.float32),
        22050,
        format="OGG",
        subtype="VORBIS",
    )
    valid_reenc_ogg_bytes = ref_corrupt_valid_ogg.read_bytes()
    reencoded_targets: list[str] = []

    def _spy_corrupt_reencode(cmd, check=True, **kw):
        reencoded_targets.append(os.path.basename(cmd[-1]))
        with open(cmd[-1], "wb") as _fo:
            _fo.write(valid_reenc_ogg_bytes)

    with monkeypatch.context() as mp:
        mp.setattr(pkg, "find_ffmpeg_executable", lambda: "fake_ffmpeg")
        mp.setattr(pkg.subprocess, "run", _spy_corrupt_reencode)
        pkg.convert_stems_to_ogg(
            stem_dir=str(corrupt_stems),
            out_dir=str(corrupt_out),
            song_id="Corrupt Test",
            include_keys=False,
            include_vocals=False,
            include_guitar=True,
            include_bass=False,
            include_drums=False,
            reencode_audio=False,
        )
    assert sorted(reencoded_targets) == ["guitar.ogg", "song.ogg"]

    # 3. P0-5: Benchmark wildcard isolation & specificity ordering
    hints_map = gab.load_chart_hints(root_dir=ac.ROOT_DIR)
    h_bench = gab.resolve_song_chart_hints(
        song_id="05 - Fresh Snow",
        title="B04- Fresh Snow",
        hints_map=hints_map,
        artist="Moonlit Sailor",
        is_benchmark=True,
    )
    assert h_bench.get("keys") is not False
    assert h_bench.get("keys_enabled") is not False

    h_normal = gab.resolve_song_chart_hints(
        song_id="05 - Fresh Snow",
        title="Fresh Snow",
        hints_map=hints_map,
        artist="Moonlit Sailor",
        is_benchmark=False,
    )
    assert h_normal.get("keys") is False
    assert "keys" not in h_normal["active_insts"]
    assert h_normal.get("fold_disabled_keys_into_guitar") is True

    h_waterfall = gab.resolve_song_chart_hints(
        song_id="03 - Waterfall",
        title="Waterfall",
        hints_map=hints_map,
        artist="Moonlit Sailor",
        is_benchmark=False,
    )
    assert "keys" in h_waterfall.get("active_insts", ["keys"])
    assert h_waterfall.get("keys") == "two_handed_boost"

    # 4. P1-1 & P1-3: [7br_padded:true] tag + HARM2 empty phrase stripping & auditor enforcement
    pad_stem_dir = tmp_path / "padded_vox"
    pad_stem_dir.mkdir()
    (pad_stem_dir / ".lead_in_pad_sec").write_text("2.5000\n", encoding="utf-8")
    lrc_padded = pad_stem_dir / "lyrics.lrc"
    lrc_padded.write_text("[7br_padded:true]\n[00:10.00]Hello world\n[00:12.00]\n", encoding="utf-8")
    y_dummy_vox = np.zeros(22050 * 20, dtype=np.float32)
    t_vox = np.arange(len(y_dummy_vox), dtype=np.float32) / 22050.0
    y_dummy_vox[(t_vox >= 9.8) & (t_vox <= 12.2)] = 0.25 * np.sin(2.0 * np.pi * 261.63 * t_vox[(t_vox >= 9.8) & (t_vox <= 12.2)])
    parsed_lrc = vh.parse_and_align_lyrics_file(
        str(lrc_padded),
        y_dummy_vox,
        [(9.8, 12.2)],
        vh.LyricFormatter(),
        sr=22050,
        y_vox=y_dummy_vox,
        stem_dir=str(pad_stem_dir),
    )
    assert parsed_lrc is not None and parsed_lrc.lead_words
    assert abs(parsed_lrc.lead_words[0].start_sec - 10.0) < 0.35, (
        f"Expected [7br_padded:true] to suppress +2.50s double shift, got {parsed_lrc.lead_words[0].start_sec}"
    )

    ph_spans = [
        vh.VocalPhraseSpan(phrase_id=0, start_tick=2880, end_tick=3840, start_sec=3.0, end_sec=4.0),
        vh.VocalPhraseSpan(phrase_id=1, start_tick=4800, end_tick=5760, start_sec=5.0, end_sec=6.0),
    ]
    vox_tubes = [
        vh.VocalNoteTube(lyric="Sing", midi_pitch=60, start_sec=3.06, end_sec=3.31, start_tick=2940, end_tick=3180, phrase_id=0),
        vh.VocalNoteTube(lyric="Solo", midi_pitch=62, start_sec=5.06, end_sec=5.31, start_tick=4860, end_tick=5100, phrase_id=1),
    ]
    h2_tubes = [
        vh.VocalNoteTube(lyric="Sing", midi_pitch=64, start_sec=3.06, end_sec=3.31, start_tick=2940, end_tick=3180, phrase_id=0),
    ]
    vox_trk = vh.build_pytakt_vocal_track("PART VOCALS", 7, 5, vox_tubes, ph_spans)
    h1_trk = vh.build_pytakt_vocal_track("HARM1", 8, 6, vox_tubes, ph_spans)
    h2_trk = vh.build_pytakt_vocal_track("HARM2", 9, 7, h2_tubes, ph_spans, include_overdrive=False)
    h1_105 = [ev for ev in h1_trk if hasattr(ev, "n") and int(ev.n) == 105]
    h2_105 = [ev for ev in h2_trk if hasattr(ev, "n") and int(ev.n) == 105]
    assert len(h1_105) == 2
    assert len(h2_105) == 1, f"Expected HARM2 to omit empty phrase 2 MIDI 105 marker, got {len(h2_105)}"

    sc_vox = pt.EventList()
    t0 = pt.EventList()
    t0.append(pt.TempoEvent(0, 120.0, tk=0))
    t0.append(pt.MetaEvent(6720, pt.M_EOT, b"", tk=0))
    sc_vox.extend(t0)
    sc_vox.extend(vox_trk)
    sc_vox.extend(h1_trk)
    sc_vox.extend(h2_trk)
    vox_iss = aud.audit_vocal_tracks(sc_vox)
    assert vox_iss == [], f"Expected clean vocal audit, got {vox_iss}"

    # 5. P2-1: Multi-album song_id collision namespacing + 7br.py doctor & diff
    songs_root = tmp_path / "SongsRoot"
    alb_a = songs_root / "ArtistA" / "AlbumOne"
    alb_b = songs_root / "ArtistB" / "AlbumTwo"
    alb_a.mkdir(parents=True)
    alb_b.mkdir(parents=True)
    sf.write(str(alb_a / "01 - Intro.wav"), np.zeros(8000, dtype=np.float32), 8000)
    sf.write(str(alb_b / "01 - Intro.wav"), np.zeros(8000, dtype=np.float32), 8000)
    disc_multi = ac.discover_songs(test_songs_dir=str(songs_root), only_in_test_dir=True)
    assert len(disc_multi) == 2
    assert len({s["id"] for s in disc_multi}) == 2

    assert cli_7br.main(["doctor"]) == 0
    assert cli_7br.main(["diff", "--a", str(mid_d), "--b", str(new_d)]) == 0


def test_detect_lrc_vocal_desync_ctc_phonetic_mismatch() -> None:
    """CTC phonetic-fit check catches 1-line shifted .lrc files while allowing live intro banter."""
    import vocals_and_harmonies as vh

    letters = sorted(set("helloworldmusictoday"))
    char_dict = {"-": 0}
    for idx, ch in enumerate(letters, start=1):
        char_dict[ch] = idx

    n_frames = 900  # 18.0s at 20ms CTC frame
    em = np.full((n_frames, len(char_dict)), -8.0, dtype=np.float32)
    em[:, 0] = -0.01

    def _paint_word(word: str, start_sec: float, end_sec: float) -> None:
        f0 = int(round(start_sec / vh.CTC_FRAME_SEC))
        f1 = int(round(end_sec / vh.CTC_FRAME_SEC))
        step = max(1, (f1 - f0) // max(1, len(word)))
        for wi, ch in enumerate(word):
            cf0 = f0 + wi * step
            cf1 = min(f1, cf0 + max(1, step - 1))
            if cf0 < n_frames:
                em[cf0:min(n_frames, max(cf0 + 1, cf1)), 0] = -8.0
                em[cf0:min(n_frames, max(cf0 + 1, cf1)), char_dict[ch]] = -0.05

    _paint_word("hello", 3.2, 4.2)
    _paint_word("world", 6.2, 7.2)
    _paint_word("music", 9.2, 10.2)
    _paint_word("today", 12.2, 13.2)

    sr_v = vh.SR
    frame_sec = vh.HOP_LENGTH / float(sr_v)
    n_rms = int(round(18.0 / frame_sec))
    rms_full = np.zeros(n_rms, dtype=np.float32)
    rms_full[int(round(3.0 / frame_sec)):int(round(15.5 / frame_sec))] = 0.08

    y_vox = np.zeros(int(18.0 * sr_v), dtype=np.float32)
    t_arr = np.arange(len(y_vox), dtype=np.float32) / float(sr_v)
    sing_mask = (t_arr >= 3.0) & (t_arr <= 15.5)
    y_vox[sing_mask] = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_arr[sing_mask])

    formatter = vh.LyricFormatter()

    # Case A: 1-line shifted .lrc where every line still lands on active vocal energy
    shifted_lrc = [
        (6.0, None, "Hello", ""),
        (9.0, None, "World", ""),
        (12.0, None, "Music", ""),
    ]
    res_shifted = vh.detect_lrc_vocal_desync(
        lrc_lines=shifted_lrc,
        rms_full=rms_full,
        frame_sec=frame_sec,
        phrase_spans=[(3.0, 15.5)],
        ctc_emissions=em,
        char_dict=char_dict,
        y_vox=y_vox,
        sr=sr_v,
        formatter=formatter,
    )
    assert res_shifted["desynced"] is True
    assert res_shifted["failed_lines"] == 0
    assert "CTC phonetic mismatch" in res_shifted["reason"]

    # Case B: Well-synced .lrc with 2.3s of live intro banter before Line 1
    rms_banter = rms_full.copy()
    rms_banter[int(round(0.5 / frame_sec)):int(round(2.8 / frame_sec))] = 0.08
    y_vox_banter = y_vox.copy()
    banter_mask = (t_arr >= 0.5) & (t_arr <= 2.8)
    y_vox_banter[banter_mask] = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_arr[banter_mask])

    synced_lrc = [
        (3.0, None, "Hello", ""),
        (6.0, None, "World", ""),
        (9.0, None, "Music", ""),
        (12.0, None, "Today", ""),
    ]
    res_synced = vh.detect_lrc_vocal_desync(
        lrc_lines=synced_lrc,
        rms_full=rms_banter,
        frame_sec=frame_sec,
        phrase_spans=[(0.5, 2.8), (3.0, 15.5)],
        ctc_emissions=em,
        char_dict=char_dict,
        y_vox=y_vox_banter,
        sr=sr_v,
        formatter=formatter,
    )
    assert res_synced["desynced"] is False
    assert res_synced["reason"] == "ok"





