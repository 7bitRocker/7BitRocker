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
from tempo_and_drums import extract_beat_grid, build_dynamic_conductor
from guitar_and_bass import build_5lane_track, auto_calibrate_onsets
from difficulty_reducer import reduce_drum_difficulties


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

