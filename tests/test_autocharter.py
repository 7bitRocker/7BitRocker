import os
import numpy as np
try:
    import torch  # noqa: F401
    import torchaudio  # noqa: F401
except Exception:
    pass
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

    # Verify Clone Hero [phrase_start], [lyric ...], [phrase_end] mirroring in EVENTS
    ev_texts = [
        str(ev.value)
        for ev in final_score.stream()
        if getattr(ev, "mtype", None) == M_TEXT and getattr(ev, "tk", -1) == summary["events_tk"]
    ]
    assert "[phrase_start]" in ev_texts
    assert "[phrase_end]" in ev_texts
    assert any(tx.startswith("[lyric ") for tx in ev_texts)

    # Verify full chart passes audit_chart with zero errors
    mid_out = str(tmp_path / "stage5_full.mid")
    final_score.writesmf(mid_out)
    assert audit_chart(mid_out) is True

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
    assert any(int(ev.n) == int(PITCH_ROLL_2LANE) and 41 <= int(ev.v) <= 50 for ev in roll_lanes)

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
    # Skyline is G5 (79); C5 (72), E5 (76), G5 (79) are within 12 semitones; left-hand C2 (36) must be filtered out!
    assert all(p >= 67 for p in first_ev.raw_pitches)
    assert len(first_ev.raw_pitches) == 3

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
    3. `discover_songs(test_songs_dir=BENCHMARK_SONGS_DIR, only_in_test_dir=True)` returns the 10 benchmark songs.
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

    # 3. Verify Benchmark Songs strict discovery & B01-..B10- prefix assignment
    if os.path.isdir(BENCHMARK_SONGS_DIR):
        bench_songs = discover_songs(test_songs_dir=BENCHMARK_SONGS_DIR, only_in_test_dir=True)
        assert len(bench_songs) == 10
        assert bench_songs[0]["bench_idx"] == 1 and bench_songs[0]["bench_prefix"] == "B01- "
        assert bench_songs[-1]["bench_idx"] == 10 and bench_songs[-1]["bench_prefix"] == "B10- "

    # 3b. Verify write_song_ini emits playlist and playlist_track
    from package_song import write_song_ini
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
    assert "name = B01- Agape" in ini_txt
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

    # 3. Drum Roll Lane (126/127) +15-tick tail offset with velocity in 41..50
    roll_notes = [
        pt.NoteEvent(t=1920 + i * 120, n=pt.Pitch(97), L=60, v=100, tk=3, ch=10)
        for i in range(8)
    ]
    rolls = generate_drum_roll_lanes(roll_notes, max_tick=9600, tk=3, ch=10)
    assert len(rolls) == 1
    last_hit_start = 1920 + 7 * 120
    assert int(rolls[0].t) == 1920
    assert int(rolls[0].t + rolls[0].L) == last_hit_start + 15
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
    assert [s["bench_prefix"] for s in bench_songs] == ["B01- ", "B02- "]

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

    # Verify PART KEYS suppresses the low MIDI 40 drone when PART BASS is active in Bar 2 while keeping >= MIDI 55 right-hand notes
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
            assert all(p >= 55 for p in kev.raw_pitches), (
                f"Expected low < MIDI 55 bass pitch class to be suppressed on PART KEYS, got {kev.raw_pitches}"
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
    # Strict 2-note dyad cap on Expert Guitar (0 3-note triads!)
    assert len(exp_by_t[6720]) == 2
    assert all(len(v) <= 2 for v in exp_by_t.values())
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

    # D) Tier 1 Auditor Hardening Checks
    assert aud._is_illegal_chord("PART BASS", "Expert", [0, 2]) is True
    assert aud._is_illegal_chord("PART BASS", "Hard", [0, 1]) is True

    # Build minimal synthetic chart with:
    # - 2-note Expert Bass chord, sustain tail extending past [end], Drum Fill overlapping Drum Solo (103),
    # - < 2.50s vocal note, overlapping vocal notes, and mismatched Vocal 116 Overdrive
    bad_evs = [
        pt.TempoEvent(0, 120.0, tk=0),
        pt.MetaEvent(0, pt.M_TIMESIG, b"\x04\x02\x18\x08", tk=0),
        pt.MetaEvent(0, pt.M_TRACKNAME, "PART BASS", tk=1),
        pt.NoteEvent(2880, 96, 120, 96, tk=1, ch=1),
        pt.NoteEvent(2880, 98, 120, 96, tk=1, ch=1),  # Illegal 2-note bass chord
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

    copied_sources: list[str] = []

    def _fake_subproc_run(cmd, check=True, **kw):
        copied_sources.append(os.path.basename(cmd[-6]))
        with open(cmd[-1], "wb") as f_out:
            f_out.write(b"FRESH_ENCODED_OGG")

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
    assert (target_home / "song.ogg").read_bytes() == b"FRESH_ENCODED_OGG"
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





