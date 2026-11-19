from __future__ import annotations

import os
import numpy as np
import pytakt as pt
import soundfile as sf
import torch

import auditor
import autocharter as ac
import guitar_charter as gc
import human_feel_coach as hfc
import keys_and_synths as ks
import package_song as pkg
import tempo_and_drums as td
import vocals_and_harmonies as vh


def _synth_perc_track(hit_times_sec: list[float], dur_sec: float = 36.0, sr: int = 44100) -> np.ndarray:
    """Synthesize sharp acoustic kick+snare transients with instantaneous rising attack at exact hit_times_sec."""
    n = int(round(dur_sec * sr))
    y = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(12345)
    burst_len = int(0.060 * sr)
    t_b = np.arange(burst_len, dtype=np.float32) / float(sr)
    env = np.exp(-t_b / 0.012).astype(np.float32)
    click = (
        0.65 * np.sin(2.0 * np.pi * 110.0 * t_b * np.exp(-t_b * 18.0))
        + 0.35 * rng.standard_normal(burst_len)
    ).astype(np.float32) * env
    click[0] = 0.85
    for idx, ht in enumerate(hit_times_sec):
        s0 = int(round(ht * sr))
        if 0 <= s0 < n:
            s1 = min(n, s0 + burst_len)
            gain = 0.90 if (idx % 2 == 0) else 0.78
            y[s0:s1] += gain * click[: s1 - s0]
    return np.clip(y, -0.98, 0.98).astype(np.float32)


def _fft_amp_at_freq(y: np.ndarray, sr: int, freq_hz: float) -> float:
    """Return single-sided sinusoidal amplitude around `freq_hz` from a mono/stereo waveform."""
    mono = np.mean(y, axis=1) if y.ndim > 1 else y
    n = len(mono)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(mono * win)) / (0.5 * np.sum(win))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    mask = np.abs(freqs - freq_hz) <= 3.0
    return float(np.max(spec[mask])) if np.any(mask) else 0.0


# ---------------------------------------------------------------------------
# Fixture 1: Beat-Grid Zero Offset, Transient Alignment, Cache Version & Stage 2/3 Attack Sync
# ---------------------------------------------------------------------------
def test_01_beat_grid_zero_offset_and_transient_alignment(tmp_path):
    sr = 44100

    # 1A. Constant 120 BPM click/anchor track: interior beats at 10.000s, 20.000s, 30.000s unchanged (no -85.7 ms bias)
    const_hits = [float(k) * 0.5 for k in range(4, 68)]  # 2.000s .. 33.500s
    y_const = _synth_perc_track(const_hits, dur_sec=36.0, sr=sr)
    bt_const, btk_const, bpm_const = td.extract_beat_grid(y_const, sr=sr)
    assert abs(bpm_const - 120.0) <= 0.25
    for target_s in (10.000, 20.000, 30.000):
        nearest_b = float(bt_const[int(np.argmin(np.abs(bt_const - target_s)))])
        err_ms = (nearest_b - target_s) * 1000.0
        assert abs(err_ms) <= 2.0, f"Expected {target_s:.3f}s beat within +-2.0 ms, got {nearest_b:.6f}s ({err_ms:+.3f} ms)"

    cond_const = td.build_dynamic_conductor(bt_const, bpm_const, "Const120", [])
    align_const = td.measure_transient_to_grid_alignment(
        y_const, sr, bt_const, conductor_score=cond_const, true_transient_times=np.asarray(const_hits)
    )
    assert align_const["transient_abs_mean_ms"] < 3.0
    assert abs(align_const["transient_signed_mean_ms"]) < 3.0
    assert align_const["conductor_max_ms"] < 0.5

    # 1B. Live-tempo ramp (116 -> 124 BPM smooth acceleration)
    live_hits = [2.0]
    n_live = 62
    for i in range(n_live):
        inst_bpm = 116.0 + 8.0 * (i / float(max(1, n_live - 1)))
        live_hits.append(live_hits[-1] + 60.0 / inst_bpm)
    y_live = _synth_perc_track(live_hits, dur_sec=36.0, sr=sr)
    bt_live, btk_live, bpm_live = td.extract_beat_grid(y_live, sr=sr)
    cond_live = td.build_dynamic_conductor(bt_live, bpm_live, "LiveRamp", [])
    align_live = td.measure_transient_to_grid_alignment(
        y_live, sr, bt_live, conductor_score=cond_live, true_transient_times=np.asarray(live_hits)
    )
    assert align_live["transient_abs_mean_ms"] < 10.0
    assert align_live["conductor_max_ms"] < 0.5

    # 1C. Silent intro (8.0s pure silence followed by 120 BPM hits at 8.0s..33.5s)
    silent_hits = [float(k) * 0.5 for k in range(16, 68)]
    y_silent = _synth_perc_track(silent_hits, dur_sec=36.0, sr=sr)
    bt_silent, btk_silent, _ = td.extract_beat_grid(y_silent, sr=sr)
    for target_s in (10.000, 20.000, 30.000):
        nearest_b = float(bt_silent[int(np.argmin(np.abs(bt_silent - target_s)))])
        assert abs(nearest_b - target_s) * 1000.0 <= 2.5
    align_silent = td.measure_transient_to_grid_alignment(
        y_silent, sr, bt_silent, true_transient_times=np.asarray(silent_hits)
    )
    assert align_silent["transient_abs_mean_ms"] < 4.0

    # 1D. Sparse-drum track (120 BPM hits every 2 beats = half-note groove starting at 3.0s)
    sparse_hits = [float(k) * 1.0 for k in range(3, 34)]
    y_sparse = _synth_perc_track(sparse_hits, dur_sec=36.0, sr=sr)
    bt_sparse, btk_sparse, _ = td.extract_beat_grid(y_sparse, sr=sr)
    idx_3s = int(np.argmin(np.abs(bt_sparse - 3.000)))
    assert abs(float(bt_sparse[idx_3s]) - 3.000) * 1000.0 < 1.0
    assert int(btk_sparse[idx_3s]) % 1920 == 0, (
        f"Expected 3.000s downbeat on tick % 1920 == 0, got tick {int(btk_sparse[idx_3s])}"
    )
    for target_s in (10.000, 20.000, 30.000):
        nearest_b = float(bt_sparse[int(np.argmin(np.abs(bt_sparse - target_s)))])
        assert abs(nearest_b - target_s) * 1000.0 <= 2.0
    align_sparse = td.measure_transient_to_grid_alignment(
        y_sparse, sr, bt_sparse, true_transient_times=np.asarray(sparse_hits)
    )
    assert align_sparse["transient_abs_mean_ms"] < 2.0
    assert align_sparse["transient_max_ms"] < 2.0, (
        f"Expected Sparse-Drum max transient error < 2.0 ms (no core_beats[0] deletion), got {align_sparse['transient_max_ms']:.3f} ms"
    )

    # 1D-bis. 150.0 BPM + 2.70s universal lead-in fixture (B01 - Agape / B08 geometry):
    # 2.700s must be preserved at 0.000 ms error and land on an exact bar downbeat (tick % 1920 == 0)
    hits_150 = [round(2.700 + k * 0.400, 6) for k in range(72)]  # 2.700s .. 31.100s at 150.0 BPM
    y_150 = _synth_perc_track(hits_150, dur_sec=34.0, sr=sr)
    bt_150, btk_150, bpm_150 = td.extract_beat_grid(y_150, sr=sr)
    assert abs(bpm_150 - 150.0) <= 0.25
    idx_270 = int(np.argmin(np.abs(bt_150 - 2.700)))
    assert abs(float(bt_150[idx_270]) - 2.700) * 1000.0 == 0.0, (
        f"Expected 2.700s preserved at 0.000 ms error, got {float(bt_150[idx_270]):.6f}s"
    )
    assert int(btk_150[idx_270]) % 1920 == 0, (
        f"Expected 2.700s on exact bar downbeat (tick % 1920 == 0), got tick {int(btk_150[idx_270])}"
    )
    for bar_m in (0, 4, 8, 12, 16):
        t_bar = round(2.700 + (4 * bar_m) * 0.400, 6)
        idx_bar = int(np.argmin(np.abs(bt_150 - t_bar)))
        assert abs(float(bt_150[idx_bar]) - t_bar) * 1000.0 < 1.0
        assert int(btk_150[idx_bar]) % 1920 == 0

    # Verify isolated single-beat dropout subdivision helper restores missing quarter note without shifting 4/4 barlines
    raw_dropout_beats = np.array([2.0, 2.5, 3.0, 3.5, 4.5, 5.0, 5.5, 6.0], dtype=np.float64)
    repaired_beats = td._subdivide_isolated_single_beat_dropouts(raw_dropout_beats, min_period=0.20)
    assert np.allclose(repaired_beats, np.array([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]))

    # 1E. Section-tempo-change track (115 BPM first half -> 126 BPM second half)
    sec_hits = [2.0]
    for _ in range(30):
        sec_hits.append(sec_hits[-1] + 60.0 / 115.0)
    for _ in range(32):
        sec_hits.append(sec_hits[-1] + 60.0 / 126.0)
    y_sec = _synth_perc_track(sec_hits, dur_sec=36.0, sr=sr)
    bt_sec, btk_sec, bpm_sec = td.extract_beat_grid(y_sec, sr=sr)
    cond_sec = td.build_dynamic_conductor(bt_sec, bpm_sec, "SecTempo", [])
    align_sec = td.measure_transient_to_grid_alignment(
        y_sec, sr, bt_sec, conductor_score=cond_sec, true_transient_times=np.asarray(sec_hits)
    )
    assert align_sec["transient_abs_mean_ms"] < 12.0
    assert align_sec["conductor_max_ms"] < 0.5

    # 1F. Stage 2 `_reanchor_attack` & Stage 3 guitar pick rising-edge phase lock: on-beat hits snap to exact beat ticks (% 480 == 0)
    drum_mid = tmp_path / "const120_drums.mid"
    sc_dm = pt.EventList()
    sc_dm.append(pt.TempoEvent(0, 120.0, tk=0))
    for k in range(6, 30):
        sc_dm.append(pt.NoteEvent(t=k * 480, n=36 if k % 2 == 0 else 38, L=60, v=100, tk=1, ch=9))
    sc_dm.writesmf(str(drum_mid))
    d_evs, _ = td.build_hybrid_drums_from_midi(
        str(drum_mid),
        y_const,
        sr=sr,
        beat_times=bt_const,
        beat_ticks=btk_const,
        mix_wav=None,
    )
    expert_drum_ticks = sorted({int(round(ev.t)) for ev in d_evs if hasattr(ev, "n") and 96 <= int(ev.n) <= 100})
    assert len(expert_drum_ticks) >= 12
    assert all((t % 480) == 0 for t in expert_drum_ticks), f"Expected exact beat ticks, got off-beat ticks: {expert_drum_ticks[:10]}"

    sr_g = 22050
    y_gtr_pick = _synth_perc_track([10.0, 10.5, 11.0, 11.5], dur_sec=14.0, sr=sr_g)
    rough_frames = np.array([int(round(ts * sr_g / 512.0)) + 1 for ts in (10.0, 10.5, 11.0, 11.5)], dtype=np.int64)
    aligned_sec, _ = gc.align_guitar_onsets_to_pick_rising_edge(y_gtr_pick, rough_frames, sr=sr_g, hop_length=512)
    snapped_ticks = [int(round(float(np.interp(ts, bt_const, btk_const)) / 120.0)) * 120 for ts in aligned_sec]
    assert all((tk % 480) == 0 for tk in snapped_ticks), f"Guitar pick phase-lock shifted off beat: {snapped_ticks}"

    # 1G. Beat-grid `.npz` version invalidation
    stale_npz = tmp_path / "stale_beat_grid.npz"
    np.savez(
        str(stale_npz),
        beat_times=bt_const,
        beat_ticks=btk_const,
        global_bpm=bpm_const,
        drum_engine_version=td.DRUM_ENGINE_VERSION,
    )
    assert td.is_cached_beat_grid_current(str(stale_npz)) is False
    assert td.load_cached_drums_from_npz(str(stale_npz))[0] is None
    fresh_npz = tmp_path / "fresh_beat_grid.npz"
    td.save_drums_to_grid_npz(str(fresh_npz), bt_const, btk_const, bpm_const, d_evs, {"ok": True})
    assert td.is_cached_beat_grid_current(str(fresh_npz)) is True
    assert td.is_cached_beat_grid_current(str(fresh_npz), expected_duration_sec=float(bt_const[-1]) - 0.5) is True
    assert td.is_cached_beat_grid_current(str(fresh_npz), expected_duration_sec=250.0) is False
    assert td.load_cached_drums_from_npz(str(fresh_npz))[0] is not None


# ---------------------------------------------------------------------------
# Fixture 2: Two-Cluster `enforce_riff_consistency()` Event Identity & Pitch-Snap Gate
# ---------------------------------------------------------------------------
def test_02_enforce_riff_consistency_two_cluster_event_identity_and_turnaround():
    notes: list[dict] = []

    # Cluster A (4 repetitions of a 2-bar riff at offsets 0, 480, 960, 1440):
    # Repetition 0 has a weak extra ghost note at offset 240 (early in `working_notes`).
    for rep in range(4):
        base = 3840 + rep * 3840
        for idx_o, (off, pitch, lane) in enumerate(((0, 52, 0), (480, 55, 1), (960, 57, 2), (1440, 59, 3))):
            notes.append(
                {
                    "tag": f"A_strong_{rep}_{idx_o}",
                    "tick": base + off,
                    "dur": 240,
                    "lane": lane,
                    "lanes": [lane],
                    "pitches": [pitch],
                    "strength": 0.90,
                    "attack_rms": 0.14,
                    "pitch_confidence": 0.94,
                    "attack_prominence": 1.45,
                }
            )
        if rep == 0:
            notes.append(
                {
                    "tag": "A_weak_extra",
                    "tick": base + 240,
                    "dur": 120,
                    "lane": 1,
                    "lanes": [1],
                    "pitches": [53],
                    "strength": 0.22,
                    "attack_rms": 0.025,
                    "pitch_confidence": 0.30,
                    "attack_prominence": 0.35,
                }
            )

    # Cluster B (4 repetitions of a distinct 2-bar riff at offsets 0, 480, 960, 1440, 2400):
    # Offset 1440 sits in the FIRST bar of each 2-bar phrase (never in `exempt_bars`!):
    # Repetition 0 has a weak extra ghost note at offset 240;
    # Repetition 2 has a FULL-STRENGTH 62 -> 63 variation at offset 1440 -> MUST survive on pitch 63 & lane 3;
    # Repetition 1 has a LOW-CONFIDENCE 62 -> 63 wobble at offset 1440 -> MUST snap back to pitch 62 & consensus lane 1!
    for rep in range(4):
        base = 23040 + rep * 3840
        for idx_o, (off, pitch, lane) in enumerate(((0, 60, 0), (480, 64, 2), (960, 65, 3), (1440, 62, 1), (2400, 67, 4))):
            p_use = pitch
            l_use = lane
            conf = 0.95
            prom = 1.50
            rms = 0.15
            strength = 0.92
            tag = f"B_strong_{rep}_{idx_o}"
            if off == 1440 and rep == 2:
                p_use = 63  # Intentional full-strength semitone step!
                l_use = 3
                tag = "B_turnaround_63"
            elif off == 1440 and rep == 1:
                p_use = 63  # Weak low-confidence pitch wobble -> should snap to 62!
                l_use = 3
                conf = 0.32
                prom = 0.38
                rms = 0.04
                strength = 0.35
                tag = "B_weak_wobble"
            notes.append(
                {
                    "tag": tag,
                    "tick": base + off,
                    "dur": 240,
                    "lane": l_use,
                    "lanes": [l_use],
                    "pitches": [p_use],
                    "strength": strength,
                    "attack_rms": rms,
                    "pitch_confidence": conf,
                    "attack_prominence": prom,
                }
            )
        if rep == 0:
            notes.append(
                {
                    "tag": "B_weak_extra",
                    "tick": base + 240,
                    "dur": 120,
                    "lane": 2,
                    "lanes": [2],
                    "pitches": [61],
                    "strength": 0.20,
                    "attack_rms": 0.022,
                    "pitch_confidence": 0.28,
                    "attack_prominence": 0.32,
                }
            )

    notes.sort(key=lambda d: int(d["tick"]))
    out_notes = gc.enforce_riff_consistency(notes, role="guitar")
    surviving_tags = {d["tag"] for d in out_notes}

    assert "A_weak_extra" not in surviving_tags
    assert "B_weak_extra" not in surviving_tags
    for rep in range(4):
        for idx_o in range(4):
            assert f"A_strong_{rep}_{idx_o}" in surviving_tags
    for rep in range(4):
        for idx_o in range(5):
            if not (rep in (1, 2) and idx_o == 3):
                assert f"B_strong_{rep}_{idx_o}" in surviving_tags
    assert "B_turnaround_63" in surviving_tags
    assert "B_weak_wobble" in surviving_tags
    assert all("_riff_ev_id" not in d for d in out_notes)

    by_tag = {d["tag"]: d for d in out_notes}
    assert by_tag["B_turnaround_63"]["pitches"] == [63]
    assert by_tag["B_turnaround_63"]["lanes"] == [3]
    assert by_tag["B_weak_wobble"]["pitches"] == [62]
    assert by_tag["B_weak_wobble"]["lanes"] == [1]


# ---------------------------------------------------------------------------
# Fixture 3: `lock_repeating_riffs()` & `apply_auto_polish_pass()` Preserve Chords, Turnarounds & `protected_ranges`
# ---------------------------------------------------------------------------
def test_03_lock_repeating_riffs_preserves_chords_turnarounds_and_protected_ranges():
    evs: list[dict] = []

    for win_idx in range(5):
        w0 = 7680 + win_idx * 7680
        for step in range(8):
            t = w0 + step * 960
            if win_idx == 0:
                lanes, pitches = [0], [60]
            elif win_idx == 1:
                lanes = [2] if step in (2, 5) else [0]
                pitches = [60]
            elif win_idx == 2:
                lanes, pitches = [0, 2], [60, 64]
            elif win_idx == 3:
                if step == 2:
                    lanes, pitches = [2], [60]
                elif step == 7:
                    lanes, pitches = [3], [63]
                else:
                    lanes, pitches = [0], [60]
            else:
                lanes = [2] if step in (2, 5) else [0]
                pitches = [60]
            evs.append({"tick": t, "lanes": lanes, "pitches": pitches})

    prot_span = [(7680 + 4 * 7680, 7680 + 5 * 7680)]
    polished, pol_stats = hfc.apply_auto_polish_pass(
        evs,
        tempo_bpm=120.0,
        instrument="GUITAR",
        protected_ranges=prot_span,
    )
    by_tick = {int(e["tick"]): e["lanes"] for e in polished}

    assert by_tick[7680 + 1 * 7680 + 2 * 960] == [0]
    assert by_tick[7680 + 1 * 7680 + 5 * 960] == [0]
    assert pol_stats["snapped_notes_count"] >= 2

    for step in range(8):
        assert by_tick[7680 + 2 * 7680 + step * 960] == [0, 2]

    assert by_tick[7680 + 3 * 7680 + 7 * 960] == [3]

    assert by_tick[7680 + 4 * 7680 + 2 * 960] == [2]
    assert by_tick[7680 + 4 * 7680 + 5 * 960] == [2]


# ---------------------------------------------------------------------------
# Fixture 4: Distinguishable Multi-Tone Stems Preserved Once in `song.ogg` Under `--parts guitar`
# ---------------------------------------------------------------------------
def test_04_uncharted_stems_preserved_once_in_song_ogg(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg, "find_ffmpeg_executable", lambda: None)
    sr = 44100
    t = np.linspace(0.0, 3.0, int(3.0 * sr), endpoint=False, dtype=np.float32)
    amp = 0.12
    tone_freqs = {
        "bass.wav": 110.0,
        "drums.wav": 220.0,
        "guitar.wav": 330.0,
        "other.wav": 440.0,
        "piano.wav": 550.0,
        "vocals.wav": 880.0,
    }
    stem_dir = tmp_path / "stems_multitone"
    stem_dir.mkdir()
    for fn, f_hz in tone_freqs.items():
        sig = np.column_stack([amp * np.sin(2.0 * np.pi * f_hz * t), amp * np.sin(2.0 * np.pi * f_hz * t)]).astype(np.float32)
        sf.write(str(stem_dir / fn), sig, sr, subtype="PCM_16")

    out_a = tmp_path / "out_parts_guitar"
    pkg.convert_stems_to_ogg(
        stem_dir=str(stem_dir),
        out_dir=str(out_a),
        song_id="MultiTone A",
        include_guitar=True,
        include_bass=False,
        include_drums=False,
        include_keys=False,
        include_vocals=True,
        fold_skipped_piano_into_song=True,
    )
    assert (out_a / "guitar.ogg").is_file()
    assert (out_a / "vocals.ogg").is_file()
    assert (out_a / "song.ogg").is_file()
    assert not (out_a / "bass.ogg").exists()
    assert not (out_a / "drums.ogg").exists()
    assert not (out_a / "keys.ogg").exists()

    y_g, _ = sf.read(str(out_a / "guitar.ogg"), always_2d=True, dtype="float32")
    y_v, _ = sf.read(str(out_a / "vocals.ogg"), always_2d=True, dtype="float32")
    y_s, _ = sf.read(str(out_a / "song.ogg"), always_2d=True, dtype="float32")
    n_min = min(len(y_g), len(y_v), len(y_s))
    summed = y_g[:n_min] + y_v[:n_min] + y_s[:n_min]
    for stem_fn, f_hz in tone_freqs.items():
        meas = _fft_amp_at_freq(summed, sr, f_hz)
        assert abs(meas - amp) <= 0.022, f"{stem_fn} ({f_hz} Hz) expected ~{amp:.3f} (1.0x), got {meas:.4f}"

    out_b = tmp_path / "out_parts_guitar_inst_mutekeys"
    pkg.convert_stems_to_ogg(
        stem_dir=str(stem_dir),
        out_dir=str(out_b),
        song_id="MultiTone B",
        include_guitar=True,
        include_bass=False,
        include_drums=False,
        include_keys=False,
        include_vocals=False,
        fold_skipped_piano_into_song=False,
    )
    assert not (out_b / "vocals.ogg").exists()
    y_gb, _ = sf.read(str(out_b / "guitar.ogg"), always_2d=True, dtype="float32")
    y_sb, _ = sf.read(str(out_b / "song.ogg"), always_2d=True, dtype="float32")
    n_b = min(len(y_gb), len(y_sb))
    summed_b = y_gb[:n_b] + y_sb[:n_b]
    for f_keep in (110.0, 220.0, 330.0, 440.0):
        assert abs(_fft_amp_at_freq(summed_b, sr, f_keep) - amp) <= 0.022
    assert _fft_amp_at_freq(summed_b, sr, 550.0) < 0.008
    assert _fft_amp_at_freq(summed_b, sr, 880.0) < 0.008


# ---------------------------------------------------------------------------
# Fixture 5: Vocal Harmonies Match Pitch Evidence Without Invented +3 Semitone Shifts
# ---------------------------------------------------------------------------
def test_05_vocal_harmonies_match_pitch_evidence_without_plus3_invention(tmp_path, monkeypatch):
    lead_tubes = [
        vh.VocalNoteTube("one", 60, 4.0, 4.25, start_tick=3840, end_tick=4080, phrase_id=0),
        vh.VocalNoteTube("two", 60, 4.5, 4.75, start_tick=4320, end_tick=4560, phrase_id=0),
        vh.VocalNoteTube("three", 60, 5.0, 5.25, start_tick=4800, end_tick=5040, phrase_id=0),
        vh.VocalNoteTube("four", 60, 5.5, 5.75, start_tick=5280, end_tick=5520, phrase_id=0),
    ]
    raw_backing = [
        vh.VocalNoteTube("+", 60, 4.0, 4.25, start_tick=3840, end_tick=4080, phrase_id=0),     # True unison -> stays 60!
        vh.VocalNoteTube("+", 63, 4.5, 4.75, start_tick=4320, end_tick=4560, phrase_id=0),     # Minor 3rd -> 63
        vh.VocalNoteTube("+", 64, 5.0, 5.25, start_tick=4800, end_tick=5040, phrase_id=0),     # Major 3rd -> 64
        vh.VocalNoteTube("+", 72, 5.5, 5.75, start_tick=5280, end_tick=5520, phrase_id=0),     # Octave -> 72
        vh.VocalNoteTube("Ah$", 67, 6.0, 6.35, start_tick=5760, end_tick=6100, phrase_id=0),   # Independent countermelody -> 67
    ]
    snapped = vh.snap_harmony_to_lead_tubes(lead_tubes, raw_backing)
    assert [t.midi_pitch for t in snapped] == [60, 63, 64, 72, 67]

    sr = vh.SR
    dur_s = 12.0
    t_arr = np.linspace(0.0, dur_s, int(dur_s * sr), endpoint=False, dtype=np.float32)
    stem_dir = tmp_path / "vox_harm_stems"
    stem_dir.mkdir()
    y_lead = np.zeros_like(t_arr)
    for s0, s1 in ((4.0, 4.25), (4.5, 4.75), (5.0, 5.25), (5.5, 5.75)):
        m = (t_arr >= s0) & (t_arr <= s1)
        y_lead[m] = 0.25 * np.sin(2.0 * np.pi * 261.63 * t_arr[m])  # C4 = MIDI 60
    sf.write(str(stem_dir / "vocals.wav"), y_lead, sr, subtype="PCM_16")

    duet_indep = vh.detect_parallel_duet_harmonies(
        y_lead, lead_tubes[:1], sr=sr, is_independent_backing_stem=True
    )
    assert [t.midi_pitch for t in duet_indep] == [60]
    duet_single = vh.detect_parallel_duet_harmonies(
        y_lead, lead_tubes[:1], sr=sr, is_independent_backing_stem=False
    )
    assert duet_single == []

    bt = np.arange(0, 25, dtype=np.float64) * 0.5
    btk = np.arange(0, 25, dtype=np.int64) * 480
    lyr_file = stem_dir / "lyrics.txt"
    lyr_file.write_text("hello world (echo)\n", encoding="utf-8")
    lead_w = [vh.TimedWord("hello", 4.0, 4.25, phrase_id=0), vh.TimedWord("world", 4.5, 4.75, phrase_id=0)]
    back_w = [vh.TimedWord("echo", 6.5, 7.1, phrase_id=0)]
    monkeypatch.setattr(
        vh,
        "parse_and_align_lyrics_file",
        lambda *a, **kw: vh.ParsedLyricBundle(lead_words=lead_w, backing_words=back_w, section_markers=[]),
    )

    y_formant_silent = vh._bandpass_filter(y_lead, sr, 130.0, 3800.0)
    tubes_l, tubes_b_silent, _, _ = vh.transcribe_stem_to_tubes(
        wav_path=str(stem_dir / "vocals.wav"),
        y_vox=y_lead,
        y_formant=y_formant_silent,
        stem_dir=str(stem_dir),
        song_title="VoxHarmTest",
        beat_times=bt,
        beat_ticks=btk,
        global_bpm=120.0,
        resolved_lyrics_path=str(lyr_file),
    )
    assert len(tubes_l) >= 2
    assert tubes_b_silent == [], f"Silent parenthetical backing lyric must be omitted, got {tubes_b_silent}"

    y_echo = y_lead.copy()
    m_echo = (t_arr >= 6.5) & (t_arr <= 7.1)
    y_echo[m_echo] = 0.25 * np.sin(2.0 * np.pi * 392.00 * t_arr[m_echo])  # G4 = MIDI 67
    sf.write(str(stem_dir / "vocals_echo.wav"), y_echo, sr, subtype="PCM_16")
    y_formant_echo = vh._bandpass_filter(y_echo, sr, 130.0, 3800.0)
    _, tubes_b_g4, _, _ = vh.transcribe_stem_to_tubes(
        wav_path=str(stem_dir / "vocals_echo.wav"),
        y_vox=y_echo,
        y_formant=y_formant_echo,
        stem_dir=str(stem_dir),
        song_title="VoxHarmTest",
        beat_times=bt,
        beat_ticks=btk,
        global_bpm=120.0,
        resolved_lyrics_path=str(lyr_file),
    )
    assert len(tubes_b_g4) >= 1
    assert all(abs(tb.midi_pitch - 67) <= 1 for tb in tubes_b_g4)
    assert all(tb.midi_pitch != 63 for tb in tubes_b_g4)


# ---------------------------------------------------------------------------
# Fixture 6: Sustain-Aware Pro Keys Range Shifts & Mid-Sustain Auditor Check
# ---------------------------------------------------------------------------
def test_06_pro_keys_sustain_aware_range_shifts_and_auditor():
    beat_ticks = np.arange(0, 33, dtype=np.int64) * 480
    key_events = [
        ks.KeyEvent(
            tick_start=5280,
            tick_end=7600,
            pitches=[48],
            lanes_5=[0],
            pro_pitch_ends={48: 7600},
        ),  # Held C3 across 5280..7600
        ks.KeyEvent(tick_start=6240, tick_end=6600, pitches=[57], lanes_5=[1], pro_pitch_ends={57: 6600}),
        ks.KeyEvent(tick_start=6720, tick_end=7080, pitches=[64], lanes_5=[2], pro_pitch_ends={64: 7080}),
        ks.KeyEvent(tick_start=7200, tick_end=7560, pitches=[72], lanes_5=[4], pro_pitch_ends={72: 7560}),
    ]
    pk_tracks, _ = ks.build_pro_keys_tracks(key_events, beat_ticks=beat_ticks, global_bpm=120.0)
    assert set(pk_tracks.keys()) >= {"PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E"}

    sc = pt.EventList()
    sc.append(pt.TempoEvent(0, 120.0, tk=0))
    sc.append(pt.MetaEvent(15360, pt.M_EOT, b"", tk=0))
    for idx_tk, (t_name, ev_list) in enumerate(pk_tracks.items(), start=1):
        sc.append(pt.MetaEvent(0, pt.M_TRACKNAME, t_name, tk=idx_tk))
        for ev in ev_list:
            ev_c = ev.copy()
            ev_c.tk = idx_tk
            sc.append(ev_c)
        sc.append(pt.MetaEvent(15360, pt.M_EOT, b"", tk=idx_tk))

    rows_pk, errs_pk = auditor.audit_pro_keys_tracks(sc)
    assert len(rows_pk) >= 4 and errs_pk == []

    # Inject a mid-sustain viewport violation: MIDI 48 held 5280..7600 while viewport shifts to Pitch 9 (57..72) at 6240!
    bad_sc = pt.EventList()
    bad_sc.append(pt.TempoEvent(0, 120.0, tk=0))
    bad_sc.append(pt.MetaEvent(0, pt.M_TRACKNAME, "PART REAL_KEYS_X", tk=1))
    bad_sc.append(pt.NoteEvent(t=0, n=0, L=120, v=96, tk=1, ch=3))       # C2..E3 (48..64)
    bad_sc.append(pt.NoteEvent(t=5280, n=48, L=2320, v=96, tk=1, ch=3))  # Held C3 through 7600!
    bad_sc.append(pt.NoteEvent(t=6240, n=9, L=120, v=96, tk=1, ch=3))    # Shift to A2..C4 (57..72) while 48 still sounding!
    bad_sc.append(pt.NoteEvent(t=6240, n=72, L=240, v=96, tk=1, ch=3))
    _, errs_bad = auditor.audit_pro_keys_tracks(bad_sc)
    assert any("48" in e and "PART REAL_KEYS_X" in e for e in errs_bad), f"Expected mid-sustain violation for MIDI 48, got {errs_bad}"


# ---------------------------------------------------------------------------
# Fixture 7: Same-Length/Same-Onset Stem Replacement Cache Invalidation & Batch Demucs Isolation
# ---------------------------------------------------------------------------
def test_07_stem_replacement_cache_invalidation_and_batch_demucs_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg, "find_ffmpeg_executable", lambda: None)

    # 7A. `.ogg_manifest.json`: replacing guitar.wav with same-length, same-onset, same-mtime audio invalidates ONLY guitar.ogg
    sr = 22050
    t = np.linspace(0.0, 3.0, int(3.0 * sr), endpoint=False, dtype=np.float32)
    stems_d = tmp_path / "cache_stems"
    out_d = tmp_path / "cache_out"
    stems_d.mkdir()
    for fn, hz in (("guitar.wav", 330.0), ("bass.wav", 110.0), ("other.wav", 440.0)):
        y_w = (0.15 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)
        sf.write(str(stems_d / fn), y_w, sr, subtype="PCM_16")
        os.utime(stems_d / fn, (1700000100, 1700000100))

    pkg.convert_stems_to_ogg(
        stem_dir=str(stems_d),
        out_dir=str(out_d),
        song_id="CacheTest",
        include_guitar=True,
        include_bass=True,
        include_drums=False,
        include_keys=False,
        include_vocals=False,
    )
    bass_mtime_before = (out_d / "bass.ogg").stat().st_mtime_ns
    song_mtime_before = (out_d / "song.ogg").stat().st_mtime_ns
    bass_bytes_before = (out_d / "bass.ogg").read_bytes()
    song_bytes_before = (out_d / "song.ogg").read_bytes()

    y_g_new = (0.15 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32)
    sf.write(str(stems_d / "guitar.wav"), y_g_new, sr, subtype="PCM_16")
    os.utime(stems_d / "guitar.wav", (1700000100, 1700000100))

    pkg.convert_stems_to_ogg(
        stem_dir=str(stems_d),
        out_dir=str(out_d),
        song_id="CacheTest",
        include_guitar=True,
        include_bass=True,
        include_drums=False,
        include_keys=False,
        include_vocals=False,
        reencode_audio=False,
    )
    assert (out_d / "bass.ogg").read_bytes() == bass_bytes_before
    assert (out_d / "song.ogg").read_bytes() == song_bytes_before
    assert (out_d / "bass.ogg").stat().st_mtime_ns == bass_mtime_before
    assert (out_d / "song.ogg").stat().st_mtime_ns == song_mtime_before
    y_g_dec, _ = sf.read(str(out_d / "guitar.ogg"), dtype="float32")
    assert _fft_amp_at_freq(y_g_dec, sr, 660.0) > 0.10
    assert _fft_amp_at_freq(y_g_dec, sr, 330.0) < 0.01

    # 7B. `_mms_fa_emissions.npy`: same-length/same-onset audio change OR vocab change invalidates cache; unchanged audio reuses
    vox_dir = tmp_path / "vox_em_cache"
    vox_dir.mkdir()
    sr_v = 16000
    tv = np.linspace(0.0, 2.0, 2 * sr_v, endpoint=False, dtype=np.float32)
    yv1 = (0.20 * np.sin(2.0 * np.pi * 220.0 * tv)).astype(np.float32)
    yv2 = (0.20 * np.sin(2.0 * np.pi * 440.0 * tv)).astype(np.float32)
    vocab_a = {"-": 0, "a": 1, "b": 2, "c": 3}
    vocab_b = {"-": 0, "a": 1, "b": 2, "c": 3, "d": 4}
    active_vocab = {"d": vocab_a}
    forward_calls = {"n": 0}

    class _DummyModel:
        def __call__(self, wav_t):
            forward_calls["n"] += 1
            n_fr = max(2, (int(wav_t.shape[-1]) - 80) // 320)
            v_sz = len(active_vocab["d"])
            logits = np.full((1, n_fr, v_sz), -2.0, dtype=np.float32)
            logits[:, :, forward_calls["n"] % v_sz] = 0.0
            logits = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))
            return (torch.from_numpy(logits), None)

    monkeypatch.setattr(vh, "_get_mms_fa_char_dict", lambda: active_vocab["d"])
    monkeypatch.setattr(vh, "_get_mms_fa_bundle", lambda: (_DummyModel(), active_vocab["d"]))

    em1, _ = vh._get_or_compute_ctc_emissions(yv1, sr=sr_v, stem_dir=str(vox_dir), min_duration_sec=1.0)
    assert em1 is not None and forward_calls["n"] == 1
    em1_cached, _ = vh._get_or_compute_ctc_emissions(yv1, sr=sr_v, stem_dir=str(vox_dir), min_duration_sec=1.0)
    assert forward_calls["n"] == 1 and np.allclose(em1, em1_cached, atol=5e-3)
    em2, _ = vh._get_or_compute_ctc_emissions(yv2, sr=sr_v, stem_dir=str(vox_dir), min_duration_sec=1.0)
    assert forward_calls["n"] == 2 and not np.allclose(em1, em2)
    active_vocab["d"] = vocab_b
    em3, _ = vh._get_or_compute_ctc_emissions(yv2, sr=sr_v, stem_dir=str(vox_dir), min_duration_sec=1.0)
    assert em3 is not None and em3.shape[1] == 5 and forward_calls["n"] == 3

    # 7C. `batch_preseparate_stems()` isolates colliding basenames across albums
    alb1 = tmp_path / "Album_One"
    alb2 = tmp_path / "Album_Two"
    alb1.mkdir()
    alb2.mkdir()
    p1 = alb1 / "01 - Intro.mp3"
    p2 = alb2 / "01 - Intro.mp3"
    p1.write_bytes(b"ALBUM_ONE_AUDIO_PAYLOAD")
    p2.write_bytes(b"ALBUM_TWO_AUDIO_PAYLOAD")
    sd1 = tmp_path / "demucs_out" / "Album_One__01 - Intro"
    sd2 = tmp_path / "demucs_out" / "Album_Two__01 - Intro"

    def _fake_demucs_run(cmd, check=True, **kw):
        out_base = cmd[cmd.index("-o") + 1]
        model_nm = cmd[cmd.index("-n") + 1]
        staged_files = [x for x in cmd[1:] if os.path.isfile(x)]
        assert len(staged_files) == 2
        for sf_p in staged_files:
            tok = os.path.splitext(os.path.basename(sf_p))[0]
            payload = open(sf_p, "rb").read()
            t_dir = os.path.join(out_base, model_nm, tok)
            os.makedirs(t_dir, exist_ok=True)
            hz = 220.0 if b"ONE" in payload else 550.0
            sig = (0.2 * np.sin(2.0 * np.pi * hz * np.linspace(0.0, 1.0, 22050, endpoint=False))).astype(np.float32)
            for s_n in ("drums.wav", "bass.wav", "guitar.wav", "piano.wav", "vocals.wav", "other.wav"):
                sf.write(os.path.join(t_dir, s_n), sig, 22050, subtype="PCM_16")

    monkeypatch.setattr(ac, "DEMUCS_OUT_ROOT", str(tmp_path / "demucs_out"))
    os.makedirs(ac.DEMUCS_OUT_ROOT, exist_ok=True)
    monkeypatch.setattr(ac.subprocess, "run", _fake_demucs_run)

    songs_batch = [
        {"id": "Album_One - 01 - Intro", "audio_path": str(p1), "stem_dir": str(sd1)},
        {"id": "Album_Two - 01 - Intro", "audio_path": str(p2), "stem_dir": str(sd2)},
    ]
    ac.batch_preseparate_stems(songs_batch, stem_mode="6s", reseparate=False)
    y_d1, sr_d1 = sf.read(str(sd1 / "drums.wav"), dtype="float32")
    y_d2, sr_d2 = sf.read(str(sd2 / "drums.wav"), dtype="float32")
    assert _fft_amp_at_freq(y_d1, sr_d1, 220.0) > 0.15
    assert _fft_amp_at_freq(y_d2, sr_d2, 550.0) > 0.15


# ---------------------------------------------------------------------------
# Fixture 8: Multistem `--no-keys` -> Keys-Enabled -> `--no-keys` Rebuild Transitions
# ---------------------------------------------------------------------------
def test_08_multistem_no_keys_to_keys_to_no_keys_transitions(tmp_path):
    sr = 44100
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    raw_ms = tmp_path / "RawMultistems"
    raw_ms.mkdir()
    sf.write(str(raw_ms / "drums.wav"), (0.15 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(raw_ms / "bass.wav"), (0.15 * np.sin(2.0 * np.pi * 165.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(raw_ms / "guitar.wav"), (0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(raw_ms / "keyboard.wav"), (0.15 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32), sr, subtype="PCM_16")

    stem_dir = tmp_path / "ingested_stems"
    song_entry = {
        "id": "Multistem Flip",
        "audio_path": None,
        "raw_stems_dir": str(raw_ms),
        "stem_dir": str(stem_dir),
    }

    # Transition 1: `--no-keys` -> keyboard (660 Hz) folded into `guitar.wav`, `piano.wav` silent
    ac.ensure_stems_and_mix(song_entry, no_keys=True, fold_keys_and_other_into_guitar=True)
    yg_1, sr_1 = sf.read(str(stem_dir / "guitar.wav"), dtype="float32")
    yp_1, _ = sf.read(str(stem_dir / "piano.wav"), dtype="float32")
    act_1 = yg_1[int(3.75 * sr_1) :]
    assert _fft_amp_at_freq(act_1, sr_1, 330.0) > 0.10
    assert _fft_amp_at_freq(act_1, sr_1, 660.0) > 0.10
    assert float(np.max(np.abs(yp_1))) < 1e-4

    # Transition 2: keys-enabled -> re-ingested from raw exports: `piano.wav` has 660 Hz, `guitar.wav` has ONLY 330 Hz!
    ac.ensure_stems_and_mix(song_entry, no_keys=False, fold_keys_and_other_into_guitar=False)
    yg_2, sr_2 = sf.read(str(stem_dir / "guitar.wav"), dtype="float32")
    yp_2, sr_p2 = sf.read(str(stem_dir / "piano.wav"), dtype="float32")
    act_g2 = yg_2[int(3.75 * sr_2) :]
    act_p2 = yp_2[int(3.75 * sr_p2) :]
    assert _fft_amp_at_freq(act_g2, sr_2, 330.0) > 0.10
    assert _fft_amp_at_freq(act_g2, sr_2, 660.0) < 0.005
    assert _fft_amp_at_freq(act_p2, sr_p2, 660.0) > 0.10

    # Transition 3: back to `--no-keys` -> `guitar.wav` folds 660 Hz again and `piano.wav` returns to silent!
    ac.ensure_stems_and_mix(song_entry, no_keys=True, fold_keys_and_other_into_guitar=True)
    yg_3, sr_3 = sf.read(str(stem_dir / "guitar.wav"), dtype="float32")
    yp_3, _ = sf.read(str(stem_dir / "piano.wav"), dtype="float32")
    act_g3 = yg_3[int(3.75 * sr_3) :]
    assert _fft_amp_at_freq(act_g3, sr_3, 660.0) > 0.10
    assert float(np.max(np.abs(yp_3))) < 1e-4


# ---------------------------------------------------------------------------
# Fixture 9: Conductor-Synced Auto-Dial Windows (80s Long-Outro & Variable-Tempo Conductor)
# ---------------------------------------------------------------------------
def test_09_auto_dial_conductor_seconds_alignment_long_outro_and_variable_bpm():
    sr = 22050
    hop = 512

    dur_80 = 80.0
    n_frames_80 = int(round(dur_80 * sr / hop))
    t_env = np.arange(n_frames_80, dtype=np.float64) * (hop / float(sr))
    stem_rms = np.full(n_frames_80, 0.001, dtype=np.float32)
    stem_rms[(t_env >= 0.0) & (t_env < 40.0)] = 0.06
    stem_rms[(t_env >= 8.0) & (t_env < 16.0)] = 0.25

    bt_80 = np.arange(0, 161, dtype=np.float64) * 0.5
    btk_80 = np.arange(0, 161, dtype=np.int64) * 480

    evs_covered = [
        pt.NoteEvent(t=2880 + k * 480, n=96 + (k % 4), L=120, v=96, tk=1, ch=1)
        for k in range(75)
    ]
    dial_cov, reason_cov = hfc.calibrate_instrument_dial_closed_loop(
        stem_rms,
        None,
        evs_covered,
        current_dial=5,
        instrument="GUITAR",
        duration_sec=dur_80,
        tempo_map_or_bpm=120.0,
        beat_times=bt_80,
        beat_ticks=btk_80,
    )
    assert dial_cov == 5
    assert "Missing Hook" not in reason_cov

    evs_missing_hook = [ev for ev in evs_covered if not (7680 <= int(ev.t) < 15360)]
    dial_miss, reason_miss = hfc.calibrate_instrument_dial_closed_loop(
        stem_rms,
        None,
        evs_missing_hook,
        current_dial=5,
        instrument="GUITAR",
        duration_sec=dur_80,
        tempo_map_or_bpm=120.0,
        beat_times=bt_80,
        beat_ticks=btk_80,
    )
    assert dial_miss == 6
    assert "Missing Hook" in reason_miss

    dur_var = 64.0
    nf_var = int(round(dur_var * sr / hop))
    t_var = np.arange(nf_var, dtype=np.float64) * (hop / float(sr))
    rms_var = np.full(nf_var, 0.001, dtype=np.float32)
    rms_var[(t_var >= 0.0) & (t_var < 40.0)] = 0.06
    rms_var[(t_var >= 24.0) & (t_var < 32.0)] = 0.25

    piecewise_tempo = [(0, 60.0), (9600, 180.0)]
    evs_var_covered = [
        pt.NoteEvent(t=1440 + k * 720, n=96 + (k % 4), L=120, v=96, tk=1, ch=1)
        for k in range(52)
    ]
    dial_var, reason_var = hfc.calibrate_instrument_dial_closed_loop(
        rms_var,
        None,
        evs_var_covered,
        current_dial=5,
        instrument="GUITAR",
        duration_sec=dur_var,
        tempo_map_or_bpm=piecewise_tempo,
    )
    assert dial_var == 5
    assert "Missing Hook" not in reason_var


# ---------------------------------------------------------------------------
# Fixture 10: Honest Human Flow %, Riff Consistency Statuses, 0 Coverage & Companion Bass Reporting
# ---------------------------------------------------------------------------
def test_10_honest_human_feel_statuses_and_coverage(tmp_path):
    # 10A. Missing MIDI -> `unavailable`, `human_flow_score is None`, `musical_coverage == 0.0` (never 95%)
    missing_mid = str(tmp_path / "does_not_exist.mid")
    rep_missing = hfc.evaluate_human_feel_and_triage(missing_mid)
    assert rep_missing["status"] == "unavailable"
    assert rep_missing["human_flow_score"] is None
    assert rep_missing["musical_coverage"] == 0.0
    assert rep_missing["analyzed_notes"] == 0

    # 10B. Malformed MIDI -> `evaluation_failed`, `human_flow_score is None`, `musical_coverage == 0.0`
    bad_mid = tmp_path / "corrupt.mid"
    bad_mid.write_bytes(b"NOT_A_VALID_SMF_HEADER_12345")
    rep_bad = hfc.evaluate_human_feel_and_triage(str(bad_mid))
    assert rep_bad["status"] == "evaluation_failed"
    assert rep_bad["human_flow_score"] is None
    assert rep_bad["musical_coverage"] == 0.0

    # 10C. Empty conductor-only MIDI -> `insufficient_data`, 0 coverage, no `98.6%` or `(Clean)`!
    empty_mid = tmp_path / "empty_conductor.mid"
    sc_emp = pt.EventList()
    sc_emp.append(pt.TempoEvent(0, 120.0, tk=0))
    sc_emp.append(pt.MetaEvent(7680, pt.M_EOT, b"", tk=0))
    sc_emp.writesmf(str(empty_mid))

    rep_emp = hfc.evaluate_human_feel_and_triage(str(empty_mid))
    assert rep_emp["status"] == "insufficient_data"
    assert rep_emp["analyzed_notes"] == 0
    assert rep_emp["musical_coverage"] == 0.0
    assert rep_emp["human_flow_score"] is None
    assert "98.6" not in str(rep_emp.get("human_flow_cell", ""))
    assert "Clean" not in str(rep_emp.get("riff_lock_cell", ""))

    aud_emp = auditor.audit_instrument_chart_and_difficulties(str(empty_mid))
    assert aud_emp["human_feel_status"] == "insufficient_data"
    assert aud_emp["human_flow_score"] is None

    # 10D. Through-composed passage with 0 repeated riffs -> `riff_consistency_score is None` (`insufficient_data`), never `96.5%`!
    norep_mid = tmp_path / "no_repeats.mid"
    sc_nr = pt.EventList()
    sc_nr.append(pt.TempoEvent(0, 120.0, tk=0))
    sc_nr.append(pt.MetaEvent(19200, pt.M_EOT, b"", tk=0))
    sc_nr.append(pt.MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1))
    ticks_irreg = [2880, 3120, 3600, 4200, 5040, 5880, 6840, 7920, 9120, 10440]
    for idx_n, tk_n in enumerate(ticks_irreg):
        sc_nr.append(pt.NoteEvent(t=tk_n, n=96 + (idx_n % 5), L=120, v=96, tk=1, ch=1))
    sc_nr.append(pt.MetaEvent(19200, pt.M_EOT, b"", tk=1))
    sc_nr.writesmf(str(norep_mid))

    rep_nr = hfc.evaluate_human_feel_and_triage(str(norep_mid))
    assert rep_nr["status"] == "ok"
    assert rep_nr["analyzed_notes"] == len(ticks_irreg)
    assert rep_nr["total_repeating_riffs"] == 0
    assert rep_nr["riff_consistency_score"] is None
    assert rep_nr["riff_consistency_status"] == "insufficient_data"
    assert rep_nr["strain_score"] is not None

    notes_md_dir = tmp_path / "charter_notes_out"
    notes_md_dir.mkdir()
    md_p = hfc.write_charter_notes_md(
        str(notes_md_dir),
        song_title="NoRepeats",
        polish_summary={
            "profile": "auto",
            "dials": {"guitar": 5},
            "companion_bass_notes": 14,
            "companion_bass_bar_spans": [(1, 6), (19, 25)],
            "parts": {},
        },
        feel_report=rep_nr,
    )
    md_txt = open(md_p, "r", encoding="utf-8").read()
    assert "Companion Bass Handoff Bars:" in md_txt
    assert "Bars 1" in md_txt and "19" in md_txt
    assert "96.5%" not in md_txt
