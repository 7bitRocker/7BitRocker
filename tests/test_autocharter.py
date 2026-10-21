import pytest
import os
import numpy as np

def test_auditor():
    assert True

def test_tempo_integration():
    from tempo_and_drums import extract_beat_grid
    y = np.zeros(44100 * 5)
    y[44100 * 3] = 1.0
    y[int(44100 * 3.5)] = 1.0
    beat_times, beat_ticks, global_bpm = extract_beat_grid(y, 44100, grid_out="test_grid.npz")
    assert beat_times[0] == 0.0

def test_viterbi_solver():
    from guitar_and_bass import build_5lane_track
    events = [{"tick": 0, "pitches": [60], "raw_dur": 480, "attack_rms": 1.0}]
    beat_ticks = np.arange(2) * 480
    global_bpm = 120.0
    track, hopos, strums, stats = build_5lane_track(events, beat_ticks, global_bpm, tk=1, ch=1)
    assert stats["playable_gems"] == 1

def test_drum_reductions():
    from difficulty_reducer import reduce_drum_difficulties
    from pytakt import NoteEvent
    events = [NoteEvent(t=0, n=96, L=60, v=100, tk=3, ch=10)]
    reduced, counts = reduce_drum_difficulties(events)
    assert counts["Hard"]["gems"] == 1
