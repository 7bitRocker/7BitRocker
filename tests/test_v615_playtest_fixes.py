import os
import sys
import numpy as np
import pytakt as pt
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import guitar_charter as gc
import bass_charter as bc
import package_song as ps


def test_piano_dominance_gate_preserves_independent_and_loud_guitar():
    """Correlated faint piano bleed still mutes, while uncorrelated guitar and loud band hits stay active."""
    sr = 22050
    dur_s = 6.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)

    y_p = np.zeros(n, dtype=np.float32)
    y_g = np.zeros(n, dtype=np.float32)

    # 0-2s: faint coinciding piano hammer bleed in guitar.wav -> MUST mute
    for p_on in np.arange(0.2, 1.8, 0.45):
        i0 = int(p_on * sr)
        i1 = min(int(2.0 * sr), i0 + int(0.30 * sr))
        ts = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        h = np.exp(-7.0 * ts) * np.sin(2.0 * np.pi * 440.0 * ts)
        y_p[i0:i1] += 0.45 * h
        y_g[i0:i1] += 0.08 * h

    # 2-4s: loud piano + independent uncorrelated soft electric guitar (0.025 RMS vs 0.12 piano) -> MUST NOT mute
    y_p[int(2.0 * sr) : int(4.0 * sr)] = 0.17 * np.sin(2.0 * np.pi * 523.25 * t[int(2.0 * sr) : int(4.0 * sr)])
    for g_on in np.arange(2.1, 3.9, 0.35):
        j0 = int(g_on * sr)
        j1 = min(int(4.0 * sr), j0 + int(0.25 * sr))
        ts = np.arange(j1 - j0, dtype=np.float32) / float(sr)
        y_g[j0:j1] += 0.045 * np.exp(-4.0 * ts) * np.sin(2.0 * np.pi * 659.25 * ts)

    # 4-6s: loud full-band guitar hit with piano -> MUST NOT mute
    y_p[int(4.0 * sr) : n] = 0.18 * np.sin(2.0 * np.pi * 440.0 * t[int(4.0 * sr) : n])
    y_g[int(4.0 * sr) : n] = 0.09 * np.sin(2.0 * np.pi * 329.63 * t[int(4.0 * sr) : n])

    mask, stats = gc.compute_piano_cross_bleed_dominance_mask(y_g, y_p, sr=sr, win_sec=0.5, dominance_ratio=2.2)
    f_2s = int(2.0 * sr / gc.HOP_LENGTH)
    f_4s = int(4.0 * sr / gc.HOP_LENGTH)

    assert stats["muted_windows"] >= 2
    assert bool(np.any(mask[: f_2s - 2]))
    assert not bool(np.any(mask[f_2s + 6 : f_4s - 2]))
    assert not bool(np.any(mask[f_4s + 6 :]))


def test_macro_crescendo_skips_active_bars_and_caps_fast_bpm():
    """Active (>=3 notes/bar, no zombie sustain) climax bars are untouched; fast >=155 BPM caps to 4ths."""
    bar_rms = np.array(
        [0.45, 0.45, 0.40, 0.20, 0.25, 0.35, 0.48, 0.72, 0.75, 0.95, 0.98, 1.00],
        dtype=np.float64,
    )
    arc = gc.detect_macro_crescendo_arc(bar_rms)
    assert arc["has_macro_arc"] is True

    c_bar = arc["climax_bars"][0]
    m0 = c_bar * 1920
    # Bar c_bar already has 4 short strums (active, no zombie sustain -> untouched)
    # Bar c_bar + 1 has 1 zombie sustain (at 172 BPM -> quarter-note strums, 4 per bar)
    beat_times_fast = np.arange(0, 64, dtype=np.float64) * (60.0 / 172.0)
    beat_ticks_fast = np.arange(0, 64, dtype=np.int64) * 480
    evs = [
        {"tick": m0 + off, "tick_raw": float(m0 + off), "pitches": [60], "raw_dur": 120, "attack_rms": 0.8}
        for off in (0, 360, 720, 1200)
    ]
    z_bar = c_bar + 1
    evs.append(
        {"tick": z_bar * 1920, "tick_raw": float(z_bar * 1920), "pitches": [57], "raw_dur": 1920, "attack_rms": 0.9}
    )

    out_evs, _ = gc.apply_macro_crescendo_subdivision(
        evs,
        arc_info=arc,
        beat_times=beat_times_fast,
        beat_ticks=beat_ticks_fast,
        ticks_per_beat=480,
    )
    active_bar_evs = [e for e in out_evs if m0 <= int(e["tick"]) < m0 + 1920]
    fast_z_evs = [e for e in out_evs if z_bar * 1920 <= int(e["tick"]) < (z_bar + 1) * 1920]
    assert len(active_bar_evs) == 4
    assert all(len(e["pitches"]) == 1 for e in active_bar_evs)
    assert len(fast_z_evs) == 4


def test_detect_cqt_pitch_trills_rejects_slow_steps_and_keeps_tail_sustain():
    """Slow >0.45s pitch shifts do not false-trigger trills; genuine rapid trill preserves tail sustain."""
    sr = 22050
    hop = gc.HOP_LENGTH
    n_bins = 53
    beat_times = np.arange(0, 40, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 40, dtype=np.int64) * 480

    # Slow >0.55s transitions across a 3s window -> MUST NOT detect a trill
    cqt_slow = np.zeros((n_bins, 260), dtype=np.float64)
    for idx, f in enumerate(range(120, 240)):
        b = 20 if ((idx // 28) % 2 == 0) else 22
        cqt_slow[b, f] = 5.0
    assert gc.detect_cqt_pitch_trills(cqt_slow, 36, 120, 240, sr, beat_times, beat_ticks, tick_rel_raw=5000.0) == []

    # Rapid alternating trill (every 3 frames ~70 ms starting at 2.79s) followed by held release up to tick 4800 -> keeps tail sustain
    cqt_fast = np.zeros((n_bins, 220), dtype=np.float64)
    seq = [20] * 3 + [22] * 3 + [20] * 3 + [22] * 60
    for off, b in enumerate(seq):
        cqt_fast[b, 120 + off] = 5.0
    trills = gc.detect_cqt_pitch_trills(cqt_fast, 36, 120, 185, sr, beat_times, beat_ticks, tick_rel_raw=4800.0)
    assert len(trills) == 3
    assert int(trills[-1]["raw_dur"]) >= 480
    assert trills[-1]["is_trill"] is False


def test_suppress_bass_bleed_protects_rising_sustained_bass_note():
    """A strong sub-180 Hz sustained bass note coinciding with guitar energy is not dropped."""
    sr = 22050
    hop = gc.HOP_LENGTH
    dur = 4.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)

    # Swelling bass starts gently at t=1.98s and holds strongly through 2.05..3.0s at 82 Hz (E2)
    env_b = np.clip((t - 1.98) / 0.04, 0.0, 1.0) * (t < 3.1).astype(np.float32)
    y_b = 0.20 * env_b * np.sin(2.0 * np.pi * 82.4 * t)
    # Coinciding guitar transient at t=1.99s around 220 Hz
    env_g = np.exp(-15.0 * np.maximum(0.0, t - 1.99)) * (t >= 1.99).astype(np.float32)
    y_g = 0.30 * env_g * np.sin(2.0 * np.pi * 220.0 * t)

    f_test = int(round(2.00 * sr / hop))
    kept, stats = bc.suppress_bass_kick_and_guitar_bleed(
        onset_frames=np.array([f_test], dtype=np.int64),
        y_bass_raw=y_b,
        sr=sr,
        hop_length=hop,
        y_guitar_raw=y_g,
        median_active_sub_180_raw=0.12,
    )
    assert len(kept) == 1
    assert stats["guitar_bleed_dropped"] == 0


def test_package_song_trims_dead_ambient_outro_safely(tmp_path):
    """When playable notes end >20s before full stem duration, [end] trims cleanly past OD cutoff."""
    sr = 22050
    # 120s stem, all charted notes end around bar 34 (68s)
    sf.write(str(tmp_path / "guitar.wav"), np.zeros(int(120 * sr), dtype=np.float32), sr)

    beat_times = np.arange(0, 260, dtype=np.float64) * 0.5  # 120 BPM (2s/bar)
    beat_ticks = np.arange(0, 260, dtype=np.int64) * 480

    evs = [
        pt.MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1, ch=1),
        pt.TempoEvent(0, 120.0, tk=0),
        pt.MetaEvent(0, pt.M_TIMESIG, (4, 2, 24, 8), tk=0),
    ]
    for bar in range(2, 34):
        tk = bar * 1920
        evs.append(pt.NoteEvent(t=tk, n=96, L=240, v=96, tk=1, ch=1))
        evs.append(pt.NoteEvent(t=tk, n=84, L=240, v=96, tk=1, ch=1))
        evs.append(pt.NoteEvent(t=tk, n=72, L=240, v=96, tk=1, ch=1))
        evs.append(pt.NoteEvent(t=tk, n=60, L=240, v=96, tk=1, ch=1))
    # Overdrive at bar 10 (requires >= 19 bars -> 38s, well below 74s)
    evs.append(pt.NoteEvent(t=10 * 1920, n=116, L=3840, v=96, tk=1, ch=1))

    base_score = pt.EventList(evs, duration=240 * 480)
    final_score, summary = ps.build_drum_fills_events_and_beat(
        base_score=base_score,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        stem_dir=str(tmp_path),
        global_bpm=120.0,
        force_instrumental=True,
    )
    assert summary["trimmed_outro_end_ms"] > 0
    assert summary["trimmed_outro_end_ms"] < 90000
    assert summary["end_tick"] >= 35 * 1920
    assert final_score is not None


def test_suppress_other_rescue_keeps_other_stem_out_of_guitar(tmp_path):
    """When suppress_other_rescue=True (synth_lead), other.wav is never blended into guitar composite audio."""
    sr = 22050
    dur = 6.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Loud guitar first 2s (sets g_p80 high), quiet guitar 2..6s alongside loud organ in other.wav
    y_g = np.where(t < 2.0, 0.18, 0.01).astype(np.float32) * np.sin(2.0 * np.pi * 196.0 * t)
    y_o = np.where(t >= 2.0, 0.25, 0.0).astype(np.float32) * (
        0.7 * np.sin(2.0 * np.pi * 440.0 * t) + 0.5 * np.sin(2.0 * np.pi * 880.0 * t)
    )
    y_mix = (y_g + y_o).astype(np.float32)

    gtr_p = str(tmp_path / "guitar.wav")
    oth_p = str(tmp_path / "other.wav")
    mix_p = str(tmp_path / "mix.wav")
    sf.write(gtr_p, y_g, sr)
    sf.write(oth_p, y_o, sr)
    sf.write(mix_p, y_mix, sr)

    beat_times = np.arange(0, 14, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 14, dtype=np.int64) * 480

    box_default: dict = {}
    gc.extract_guitar_cqt_notes(
        wav_path=gtr_p,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=mix_p,
        suppress_other_rescue=False,
        out_rescued_audio=box_default,
    )

    box_suppressed: dict = {}
    gc.extract_guitar_cqt_notes(
        wav_path=gtr_p,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=mix_p,
        suppress_other_rescue=True,
        out_rescued_audio=box_suppressed,
    )

    i0, i1 = int(2.5 * sr), int(5.5 * sr)
    rms_default = float(np.sqrt(np.mean(box_default["y_guitar_composite"][i0:i1] ** 2)))
    rms_suppressed = float(np.sqrt(np.mean(box_suppressed["y_guitar_composite"][i0:i1] ** 2)))
    assert rms_default > 0.08
    assert rms_suppressed < 0.015


def test_rolling_beat_arpeggio_detection_and_rescue(tmp_path):
    """Fast 6/8 rolling arpeggios detect beat-rate periodicity and recover upper string plucks over ringing roots."""
    sr = 22050
    dur = 16.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)
    beat_sec = 60.0 / 232.0  # ~0.2586s per 8th-note beat
    beat_times = np.arange(0.0, dur, beat_sec, dtype=np.float64)
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480

    y = np.zeros(n, dtype=np.float32)
    arp_freqs = [110.0, 164.81, 220.0, 261.63, 329.63, 261.63]  # A2 -> E3 -> A3 -> C4 -> E4 -> C4
    for bi, bt in enumerate(beat_times):
        if bt < 2.6 or bt > dur - 0.5:
            continue
        step = bi % 6
        f0_hz = arp_freqs[step]
        i0 = int(round(bt * sr))
        ring_s = 1.65 if step == 0 else 0.35
        amp = 0.28 if step == 0 else 0.14
        i1 = min(n, i0 + int(round(ring_s * sr)))
        if i1 <= i0:
            continue
        ts = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        decay = np.exp(-(2.2 if step == 0 else 7.5) * ts)
        note_wave = amp * decay * (
            0.75 * np.sin(2.0 * np.pi * f0_hz * ts) + 0.35 * np.sin(2.0 * np.pi * 2.0 * f0_hz * ts)
        )
        y[i0:i1] += note_wave.astype(np.float32)

    # Confirm fast beat-rate detector triggers at 232 BPM, and stays off at 120 BPM
    _, _, stats_fast = gc.rescue_windowed_other_guitar_and_strums(
        y, None, sr=sr, win_sec=2.0, beat_times=beat_times
    )
    beat_times_slow = np.arange(0.0, dur, 0.5, dtype=np.float64)
    _, _, stats_slow = gc.rescue_windowed_other_guitar_and_strums(
        y, None, sr=sr, win_sec=2.0, beat_times=beat_times_slow
    )
    assert stats_fast["periodic_beat_arpeggio_windows"] >= 4
    assert stats_slow["periodic_beat_arpeggio_windows"] == 0

    gtr_p = str(tmp_path / "guitar.wav")
    mix_p = str(tmp_path / "mix.wav")
    sf.write(gtr_p, y, sr)
    sf.write(mix_p, y, sr)

    evs = gc.extract_guitar_cqt_notes(
        wav_path=gtr_p,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=mix_p,
        suppress_other_rescue=True,
    )
    active_beats = int(np.sum((beat_times >= 2.6) & (beat_times <= dur - 0.5)))
    assert len(evs) >= int(0.75 * active_beats)
    distinct_pitches = {int(min(e["pitches"])) for e in evs if e.get("pitches")}
    assert len(distinct_pitches) >= 4


def test_synth_lead_organ_stabs_not_suppressed_by_coincident_guitar():
    """In synth_lead mode, accented organ stabs over a drone survive loud coincident guitar hits."""
    import keys_and_synths as ks

    sr = 22050
    dur = 10.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)

    y_piano = np.zeros(n, dtype=np.float32)
    drone_mask = ((t >= 2.5) & (t <= 9.5)).astype(np.float32)
    y_other = (0.04 * drone_mask * (np.sin(2.0 * np.pi * 220.0 * t) + np.sin(2.0 * np.pi * 329.63 * t))).astype(np.float32)
    y_guitar = np.zeros(n, dtype=np.float32)

    stab_times = (3.5, 5.0, 6.5, 8.0)
    for t_hit in stab_times:
        i0 = int(round(t_hit * sr))
        i1 = min(n, i0 + int(round(0.45 * sr)))
        ts = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        stab = 0.28 * np.exp(-4.5 * ts) * (
            np.sin(2.0 * np.pi * 440.0 * ts)
            + np.sin(2.0 * np.pi * 523.25 * ts)
            + np.sin(2.0 * np.pi * 659.25 * ts)
        )
        y_other[i0:i1] += stab.astype(np.float32)
        gtr = 0.42 * np.exp(-9.0 * ts) * (
            np.sin(2.0 * np.pi * 440.0 * ts) + np.sin(2.0 * np.pi * 659.25 * ts)
        )
        y_guitar[i0:i1] += gtr.astype(np.float32)

    evs = ks.extract_playable_keys_cqt(
        y_keys=y_piano,
        y_other=y_other,
        y_guitar=y_guitar,
        sr=sr,
        time_to_tick_fn=lambda s: float(s) * 960.0,
        tick_to_bpm_fn=lambda _tk: 120.0,
        keys_mode="synth_lead",
        keys_dial=5,
        pro_keys_dial=5,
    )
    ev_secs = [float(e.tick_start) / 960.0 for e in evs]
    for t_hit in stab_times:
        assert any(abs(es - t_hit) <= 0.15 for es in ev_secs), f"Missed stab at {t_hit}s in {ev_secs}"


def test_hybrid_keys_synth_fill_activates_on_sparse_piano_and_skips_full_piano():
    """Tonal synth gap-fill activates on sparse-piano + tonal-synth songs and stays off on full-piano songs."""
    import keys_and_synths as ks

    sr = 22050
    dur = 24.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)
    beat_times = np.arange(0.0, dur + 0.5, 0.5, dtype=np.float64)
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480

    # Sparse piano (14..18s) + tonal synth in other.wav (0..12s & 20..24s)
    y_piano_sparse = np.where((t >= 14.0) & (t < 18.0), 0.16, 0.0).astype(np.float32) * np.sin(2.0 * np.pi * 523.25 * t)
    synth_mask = (((t >= 0.0) & (t < 12.0)) | ((t >= 20.0) & (t < 24.0))).astype(np.float32)
    y_other_synth = (
        0.10 * synth_mask * (np.sin(2.0 * np.pi * 440.0 * t) + 0.7 * np.sin(2.0 * np.pi * 659.25 * t))
    ).astype(np.float32)
    tk_sparse = [
        ks.KeyEvent(tick_start=int(round(s * 960.0)), tick_end=int(round((s + 0.5) * 960.0)), pitches=[72])
        for s in (14.2, 15.2, 16.2, 17.2)
    ]

    mask, stats = ks._detect_piano_silent_tonal_synth_windows(
        y_piano=y_piano_sparse,
        y_other=y_other_synth,
        y_guitar=None,
        tk_events=tk_sparse,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        sr=sr,
    )
    assert mask is not None
    assert stats["active"] is True
    assert stats["synth_fill_wins"] >= 7
    assert float(np.max(mask[int(14.3 * sr) : int(17.7 * sr)])) == 0.0
    assert float(np.min(mask[int(2.0 * sr) : int(10.0 * sr)])) > 0.8
    assert float(np.min(mask[int(21.0 * sr) : int(23.0 * sr)])) > 0.8

    # Continuous piano (2..22s) -> must NOT activate hybrid synth fill
    y_piano_full = np.where((t >= 2.0) & (t < 22.0), 0.16, 0.0).astype(np.float32) * np.sin(2.0 * np.pi * 523.25 * t)
    tk_full = [
        ks.KeyEvent(tick_start=int(round(s * 960.0)), tick_end=int(round((s + 0.5) * 960.0)), pitches=[72])
        for s in range(2, 22)
    ]
    mask_full, stats_full = ks._detect_piano_silent_tonal_synth_windows(
        y_piano=y_piano_full,
        y_other=y_other_synth,
        y_guitar=None,
        tk_events=tk_full,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        sr=sr,
    )
    assert mask_full is None
    assert stats_full["active"] is False


def test_synth_lead_legato_chord_change_and_long_sustain():
    """Legato organ chord changes (5.5s, 7.0s) and 5.0s final held chord sustain (>4.2s) are preserved."""
    import keys_and_synths as ks

    sr = 22050
    dur = 12.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)

    y_piano = np.zeros(n, dtype=np.float32)
    y_other = np.zeros(n, dtype=np.float32)

    # Smooth legato chord blocks with 40 ms crossfades (zero sharp percussive click)
    def _chord_wave(freqs):
        w = np.zeros(n, dtype=np.float32)
        for f_hz in freqs:
            w += 0.10 * np.sin(2.0 * np.pi * f_hz * t)
        return w

    w_am = _chord_wave((220.0, 261.63, 329.63))  # A3 C4 E4
    w_f = _chord_wave((174.61, 220.0, 261.63))  # F3 A3 C4

    # Hold Am (2.5..5.5s) -> smooth crossfade to F (5.5..7.0s) -> smooth crossfade to 5.0s held Am (7.0..12.0s)
    fade = int(round(0.04 * sr))
    env_am1 = np.where((t >= 2.5) & (t < 5.5), 1.0, 0.0).astype(np.float32)
    env_f = np.where((t >= 5.5) & (t < 7.0), 1.0, 0.0).astype(np.float32)
    env_am2 = np.where((t >= 7.0) & (t <= 11.95), 1.0, 0.0).astype(np.float32)
    kern = np.ones(fade, dtype=np.float32) / float(fade)
    env_am1 = np.convolve(env_am1, kern, mode="same")
    env_f = np.convolve(env_f, kern, mode="same")
    env_am2 = np.convolve(env_am2, kern, mode="same")
    y_other = (env_am1 * w_am + env_f * w_f + env_am2 * w_am).astype(np.float32)

    evs = ks.extract_playable_keys_cqt(
        y_keys=y_piano,
        y_other=y_other,
        y_guitar=None,
        sr=sr,
        time_to_tick_fn=lambda s: float(s) * 960.0,  # 120 BPM (960 ticks/sec)
        tick_to_bpm_fn=lambda _tk: 120.0,
        keys_mode="synth_lead",
        keys_dial=5,
        pro_keys_dial=5,
    )
    assert len(evs) >= 3
    ev_secs = [(float(e.tick_start) / 960.0, float(e.tick_end) / 960.0) for e in evs]
    assert any(abs(s0 - 5.5) <= 0.30 for s0, _ in ev_secs), f"Missed 5.5s legato change: {ev_secs}"
    assert any(abs(s0 - 7.0) <= 0.30 for s0, _ in ev_secs), f"Missed 7.0s legato change: {ev_secs}"
    final_durs = [s1 - s0 for s0, s1 in ev_secs if s0 >= 6.7]
    assert final_durs and max(final_durs) > 4.2, f"Final organ chord sustain truncated <=4.2s: {ev_secs}"


def test_synth_lead_dynamic_verse_and_loud_vamp_organ_rescue():
    """Mid-dynamic verse stabs/chord-changes survive loud finale r_med without splitting flat holds."""
    import keys_and_synths as ks

    sr = 22050
    dur = 16.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)

    y_piano = np.zeros(n, dtype=np.float32)

    def _chord_wave(freqs):
        w = np.zeros(n, dtype=np.float32)
        for f_hz in freqs:
            w += np.sin(2.0 * np.pi * f_hz * t)
        return w

    w_am = _chord_wave((220.0, 261.63, 329.63))  # A3 C4 E4
    w_f = _chord_wave((174.61, 220.0, 261.63))   # F3 A3 C4

    fade = int(round(0.04 * sr))
    kern = np.ones(fade, dtype=np.float32) / float(fade)

    # 1) Mid-dynamic verse (2.5..8.5s, amp ~0.045) with stab at 4.0s and legato Am -> F at 6.0s
    env_v_am = np.where((t >= 2.5) & (t < 6.0), 0.045, 0.0).astype(np.float32)
    env_v_f = np.where((t >= 6.0) & (t < 8.5), 0.045, 0.0).astype(np.float32)
    # 2) Loud finale vamp (8.5..15.5s, amp ~0.13) with legato F -> Am at 10.5s then flat 4.5s Am hold
    env_l_f = np.where((t >= 8.5) & (t < 10.5), 0.13, 0.0).astype(np.float32)
    env_l_am = np.where((t >= 10.5) & (t <= 15.2), 0.13, 0.0).astype(np.float32)

    env_v_am = np.convolve(env_v_am, kern, mode="same")
    env_v_f = np.convolve(env_v_f, kern, mode="same")
    env_l_f = np.convolve(env_l_f, kern, mode="same")
    env_l_am = np.convolve(env_l_am, kern, mode="same")

    y_other = (
        (env_v_am + env_l_am) * w_am + (env_v_f + env_l_f) * w_f
    ).astype(np.float32)

    # Crisp mid-dynamic verse stab at 4.0s (~0.50x finale level, so global r_med alone would reject if too strict)
    i0 = int(round(4.0 * sr))
    i1 = min(n, i0 + int(round(0.45 * sr)))
    ts = np.arange(i1 - i0, dtype=np.float32) / float(sr)
    stab = 0.08 * np.exp(-5.5 * ts) * (
        np.sin(2.0 * np.pi * 440.0 * ts)
        + np.sin(2.0 * np.pi * 523.25 * ts)
        + np.sin(2.0 * np.pi * 659.25 * ts)
    )
    y_other[i0:i1] += stab.astype(np.float32)

    evs = ks.extract_playable_keys_cqt(
        y_keys=y_piano,
        y_other=y_other,
        y_guitar=None,
        sr=sr,
        time_to_tick_fn=lambda s: float(s) * 960.0,  # 120 BPM
        tick_to_bpm_fn=lambda _tk: 120.0,
        keys_mode="synth_lead",
        keys_dial=5,
        pro_keys_dial=5,
    )
    ev_secs = [(float(e.tick_start) / 960.0, float(e.tick_end) / 960.0) for e in evs]
    assert any(abs(s0 - 4.0) <= 0.25 for s0, _ in ev_secs), f"Missed mid-dynamic verse stab at 4.0s: {ev_secs}"
    assert any(abs(s0 - 6.0) <= 0.30 for s0, _ in ev_secs), f"Missed mid-dynamic verse legato change at 6.0s: {ev_secs}"
    assert any(abs(s0 - 10.5) <= 0.30 for s0, _ in ev_secs), f"Missed loud finale legato change at 10.5s: {ev_secs}"
    final_durs = [s1 - s0 for s0, s1 in ev_secs if 10.2 <= s0 <= 10.9]
    assert final_durs and max(final_durs) > 3.5, f"Final held Am chord split or truncated <=3.5s: {ev_secs}"


def test_auto_import_bridge_bs_roformer_sw_stems_clears_sidecars_and_beats_split_stereo_hint(tmp_path, monkeypatch):
    """Auto-importing 6 complete BS-Roformer-SW WAVs clears stale Demucs caches, keeps lyrics, and bypasses split_stereo_stems."""
    import soundfile as sf
    import autocharter as ac

    bridge_root = tmp_path / "bridge"
    ro_dir = bridge_root / "Stems_Output" / "Sleigh Ride (1965)_BS-Roformer-SW"
    ro_dir.mkdir(parents=True)

    sr = 44100
    t = np.arange(int(sr * 1.5), dtype=np.float32) / float(sr)
    sig = np.column_stack([0.25 * np.sin(2.0 * np.pi * 220.0 * t), 0.25 * np.sin(2.0 * np.pi * 330.0 * t)]).astype(np.float32)

    monkeypatch.setenv("AUTOCHARTER_BRIDGE_ROOT", str(bridge_root))

    # 1) Incomplete folder (3/6 stems) must NOT be imported
    for fn in ("vocals.wav", "drums.wav", "bass.wav"):
        sf.write(str(ro_dir / fn), sig, sr, subtype="PCM_16")
    assert ac._find_bridge_roformer_sw_dir(str(bridge_root), "Sleigh Ride (1965)") is None

    # 2) Complete all 6 stems (>100 KB each)
    for fn in ("guitar.wav", "piano.wav", "other.wav"):
        sf.write(str(ro_dir / fn), sig, sr, subtype="PCM_16")
    assert ac._find_bridge_roformer_sw_dir(str(bridge_root), "Sleigh Ride (1965)") == str(ro_dir)

    stem_dir = tmp_path / "stems" / "Sleigh Ride (1965)"
    stem_dir.mkdir(parents=True)
    (stem_dir / ".stem_mode").write_text("split_stereo_ft", encoding="utf-8")
    (stem_dir / ".stem_analysis_cache.json").write_text("{}", encoding="utf-8")
    (stem_dir / "_adtof_drums.mid").write_bytes(b"MThd")
    (stem_dir / "_drumscript_drums.mid").write_bytes(b"MThd")
    (stem_dir / "song.lrc").write_text("[00:05.00] sleigh bells", encoding="utf-8")

    grid_cache = tmp_path / "grid_cache"
    grid_cache.mkdir(parents=True)
    mix_wav = grid_cache / "Sleigh Ride (1965)_fixed.wav"
    sf.write(str(mix_wav), sig, sr, subtype="PCM_16")
    grid_npz = grid_cache / "Sleigh Ride (1965)_beat_grid.npz"
    grid_npz.write_bytes(b"stale-npz")

    monkeypatch.setattr(ac, "GRID_CACHE_DIR", str(grid_cache))
    monkeypatch.setattr(
        ac,
        "separate_split_stereo_stems",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("split_stereo_ft must NOT override BS-Roformer-SW")),
    )

    out_stem_dir, _ = ac.ensure_stems_and_mix(
        {
            "id": "Sleigh Ride (1965)",
            "stem_dir": str(stem_dir),
            "audio_path": str(mix_wav),
        },
        stem_mode="6s",
        is_benchmark=True,
    )
    assert out_stem_dir == str(stem_dir)
    assert (stem_dir / ".stem_mode").read_text(encoding="utf-8").strip() == "bs_roformer_sw"
    assert not (stem_dir / ".stem_analysis_cache.json").exists()
    assert not (stem_dir / "_adtof_drums.mid").exists()
    assert not (stem_dir / "_drumscript_drums.mid").exists()
    assert not grid_npz.exists()
    assert (stem_dir / "song.lrc").is_file()
    assert (stem_dir / ".lead_in_pad_sec").is_file()


def test_synth_mirror_propagates_local_bpm_for_medium_170_bpm_single_note_cap():
    """SynthMirror must pass local_bpm into reduce_5lane_difficulties so Medium chords collapse when local BPM >= 170."""
    import keys_and_synths as ks

    ticks = [1920, 2880, 3840, 4800, 5760, 6720, 7680, 8640]
    chord_pitches = ([60, 67], [62, 69], [64, 71], [65, 72])
    key_evs = [
        ks.KeyEvent(
            tick_start=t,
            tick_end=t + 240,
            pitches=list(chord_pitches[i % len(chord_pitches)]),
            raw_pitches=list(chord_pitches[i % len(chord_pitches)]),
            melody_pitch=chord_pitches[i % len(chord_pitches)][-1],
        )
        for i, t in enumerate(ticks)
    ]
    beat_ticks = np.arange(0, 12000, 480, dtype=np.int64)
    trk, _, _, _ = ks.compile_key_events_to_guitar_mirror_track(
        key_events=key_evs,
        beat_ticks=beat_ticks,
        global_bpm=167.0,
        tick_to_bpm_fn=lambda t: 185.0 if t >= 4800 else 160.0,
        auto_polish=False,
    )

    med_by_tick: dict[int, list[int]] = {}
    for ev in trk:
        if isinstance(ev, pt.NoteEvent) and 72 <= int(ev.n) <= 76:
            med_by_tick.setdefault(int(ev.t), []).append(int(ev.n) - 72)

    fast_ticks = [t for t in med_by_tick if t >= 4800]
    assert fast_ticks, "Expected Medium notes in the >= 170 BPM region"
    assert all(len(med_by_tick[t]) == 1 for t in fast_ticks), (
        f"Medium retained >= 170 BPM chords via SynthMirror: {{t: med_by_tick[t] for t in fast_ticks if len(med_by_tick[t]) > 1}}"
    )
