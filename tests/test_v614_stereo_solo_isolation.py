"""Tests for v6.1.4 Stereo-Aware Vocal-Free Solo Isolation (Option 2) & Soft CQT Shelf (Option 3)."""
from __future__ import annotations

import numpy as np

import guitar_charter as gc


def _make_panned_solo_fixture(sr: int = gc.CQT_SR):
    bpm = 120.0
    n_bars = 14
    beat_times = np.arange(0, n_bars * 4 + 1, dtype=np.float64) * (60.0 / bpm)
    dur_sec = float(beat_times[-1]) + 0.25
    n_samp = int(round(dur_sec * sr))
    t = np.arange(n_samp, dtype=np.float32) / float(sr)

    y_L = np.zeros(n_samp, dtype=np.float32)
    y_R = np.zeros(n_samp, dtype=np.float32)
    y_vox = np.zeros(n_samp, dtype=np.float32)

    # Shared upper rhythm shimmer (880 Hz) + Left-heavy low rhythm body (180 Hz) across song
    for k in range(int(dur_sec * 2)):
        i0 = int(round((k * 0.5) * sr))
        i1 = min(n_samp, i0 + int(0.32 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        env = np.exp(-5.0 * seg)
        shimmer = (0.040 * env * np.sin(2.0 * np.pi * 880.0 * seg)).astype(np.float32)
        y_L[i0:i1] += (0.24 * env * np.sin(2.0 * np.pi * 180.0 * seg)).astype(np.float32) + shimmer
        y_R[i0:i1] += (0.07 * env * np.sin(2.0 * np.pi * 180.0 * seg)).astype(np.float32) + 0.90 * shimmer

    # Bars 1..7 (2s..16s): vocals active
    s_v0, s_v1 = int(2.0 * sr), int(16.0 * sr)
    y_vox[s_v0:s_v1] = (0.18 * np.sin(2.0 * np.pi * 330.0 * t[s_v0:s_v1])).astype(np.float32)

    # Bars 8..12 (16s..26s): vocal-free solo; Right plays bright 1175-1480 Hz lead on bars 8,9,11,12;
    # Bar 10 (20s..22s): Left briefly steps forward with 1046.5 Hz (~1.25x surge over Right, < 1.50x)
    solo_freqs = [1174.66, 1318.51, 1479.98, 1318.51]
    for idx, t0 in enumerate(np.arange(16.0, 26.0, 0.25)):
        i0 = int(round(t0 * sr))
        i1 = min(n_samp, i0 + int(0.20 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        env = np.exp(-4.0 * seg)
        f = solo_freqs[idx % len(solo_freqs)]
        if 20.0 <= t0 < 22.0:
            y_L[i0:i1] += (0.13 * env * np.sin(2.0 * np.pi * 1046.50 * seg)).astype(np.float32)
            y_R[i0:i1] += (0.10 * env * np.sin(2.0 * np.pi * f * seg)).astype(np.float32)
        else:
            y_R[i0:i1] += (0.16 * env * np.sin(2.0 * np.pi * f * seg)).astype(np.float32)

    y_spot = (0.5 * (y_L + y_R)).astype(np.float32)
    return y_L, y_R, y_spot, y_vox, beat_times


def test_panned_stereo_solo_adaptive_vs_span_locked():
    """Verify vocal-free correlation drops detect panned solos and contrast adaptive vs span_locked side selection."""
    y_L, y_R, y_spot, y_vox, beat_times = _make_panned_solo_fixture()

    res_adapt = gc._detect_and_isolate_stereo_solo_bars(
        y_L=y_L,
        y_R=y_R,
        y_spot=y_spot,
        yv_hygiene=y_vox,
        beat_times=beat_times,
        sr=gc.CQT_SR,
        solo_stereo_mode="adaptive",
    )
    res_lock = gc._detect_and_isolate_stereo_solo_bars(
        y_L=y_L,
        y_R=y_R,
        y_spot=y_spot,
        yv_hygiene=y_vox,
        beat_times=beat_times,
        sr=gc.CQT_SR,
        solo_stereo_mode="span_locked",
    )

    assert res_adapt["active"] is True
    assert res_lock["active"] is True
    assert set(range(8, 13)).issubset(set(res_adapt["solo_bars"]))
    assert set(range(8, 13)).issubset(set(res_lock["solo_bars"]))

    adapt_sides = {d["bar"]: d["side"] for d in res_adapt["bar_details"]}
    lock_sides = {d["bar"]: d["side"] for d in res_lock["bar_details"]}
    assert adapt_sides[8] == "R" and adapt_sides[9] == "R"
    assert adapt_sides[10] == "L"
    assert all(lock_sides[b] == "R" for b in range(8, 13))

    # Isolated Right solo bar (bar 8: 16s..18s) suppresses Left's 180 Hz rhythm relative to 1100-1550 Hz lead
    i0, i1 = int(16.0 * gc.CQT_SR), int(18.0 * gc.CQT_SR)
    y_iso = res_lock["y_solo_iso"]
    assert y_iso is not None
    lo_before = float(np.sqrt(np.mean(gc.bandpass_filter(y_spot[i0:i1], gc.CQT_SR, 140.0, 220.0) ** 2)))
    lo_after = float(np.sqrt(np.mean(gc.bandpass_filter(y_iso[i0:i1], gc.CQT_SR, 140.0, 220.0) ** 2)))
    hi_before = float(np.sqrt(np.mean(gc.bandpass_filter(y_spot[i0:i1], gc.CQT_SR, 1050.0, 1600.0) ** 2)))
    hi_after = float(np.sqrt(np.mean(gc.bandpass_filter(y_iso[i0:i1], gc.CQT_SR, 1050.0, 1600.0) ** 2)))
    assert (hi_after / max(lo_after, 1e-6)) > 1.5 * (hi_before / max(lo_before, 1e-6))


def test_center_panned_solo_over_double_tracked_rhythm():
    """Uncorrelated L/R double-tracked rhythm in verses + centered vocal-free lead solo triggers 'center' isolation."""
    sr = gc.CQT_SR
    beat_times = np.arange(0, 12 * 4 + 1, dtype=np.float64) * 0.5  # 12 bars, 24s
    n_samp = int(24.5 * sr)
    t = np.arange(n_samp, dtype=np.float32) / float(sr)

    y_L = np.zeros(n_samp, dtype=np.float32)
    y_R = np.zeros(n_samp, dtype=np.float32)
    y_vox = np.zeros(n_samp, dtype=np.float32)

    # Hard-panned uncorrelated rhythm throughout (L on beat, R off-beat at different freq)
    for k in range(46):
        i0_l = int(round((k * 0.5) * sr))
        i1_l = min(n_samp, i0_l + int(0.18 * sr))
        seg_l = np.arange(i1_l - i0_l, dtype=np.float32) / float(sr)
        y_L[i0_l:i1_l] += (0.12 * np.exp(-6.0 * seg_l) * np.sin(2.0 * np.pi * 880.0 * seg_l)).astype(np.float32)

        i0_r = int(round((k * 0.5 + 0.25) * sr))
        i1_r = min(n_samp, i0_r + int(0.18 * sr))
        if i1_r > i0_r:
            seg_r = np.arange(i1_r - i0_r, dtype=np.float32) / float(sr)
            y_R[i0_r:i1_r] += (0.12 * np.exp(-6.0 * seg_r) * np.sin(2.0 * np.pi * 1108.73 * seg_r)).astype(np.float32)

    # Bars 1..6 (2s..14s): vocals active
    y_vox[int(2.0 * sr) : int(14.0 * sr)] = (
        0.18 * np.sin(2.0 * np.pi * 330.0 * t[int(2.0 * sr) : int(14.0 * sr)])
    ).astype(np.float32)

    # Bars 7..10 (14s..22s): centered lead solo (identical L and R)
    for t0 in np.arange(14.0, 22.0, 0.25):
        i0 = int(round(t0 * sr))
        i1 = min(n_samp, i0 + int(0.20 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        lead = (0.22 * np.exp(-4.0 * seg) * np.sin(2.0 * np.pi * 1318.51 * seg)).astype(np.float32)
        y_L[i0:i1] += lead
        y_R[i0:i1] += lead

    y_spot = (0.5 * (y_L + y_R)).astype(np.float32)
    res = gc._detect_and_isolate_stereo_solo_bars(
        y_L=y_L,
        y_R=y_R,
        y_spot=y_spot,
        yv_hygiene=y_vox,
        beat_times=beat_times,
        sr=sr,
        solo_stereo_mode="adaptive",
    )
    assert res["active"] is True
    assert any(sp["archetype"] == "center" and sp["bar_sides"]["M"] >= 3 for sp in res["spans"])


def test_stereo_solo_instrumental_guard():
    """Silent vocal stem must disable stereo solo isolation so instrumentals are never altered."""
    y_L, y_R, y_spot, _, beat_times = _make_panned_solo_fixture()
    res = gc._detect_and_isolate_stereo_solo_bars(
        y_L=y_L,
        y_R=y_R,
        y_spot=y_spot,
        yv_hygiene=np.zeros_like(y_spot),
        beat_times=beat_times,
        sr=gc.CQT_SR,
        solo_stereo_mode="adaptive",
    )
    assert res["active"] is False
    assert res["y_solo_iso"] is None
    assert not np.any(res["solo_bar_mask"])


def test_option3_soft_low_end_shelf_preserves_solo_octave_and_low_blues():
    """Option 3 0.30x low-end CQT shelf prevents +24 rhythm roots from eating solo octaves while keeping standalone low notes."""
    n_bins = 53
    midi_min = 36
    shelf = np.ones(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mp = midi_min + b
        if mp <= 51:
            shelf[b] = 0.30
        elif mp <= 57:
            shelf[b] = 0.30 + 0.70 * (float(mp - 51) / 7.0)

    # Case 1: Strong low MIDI 41 (bin 5) rhythm root + MIDI 65 (bin 29, +24) lead solo note
    cqt_both = np.zeros(n_bins, dtype=np.float64)
    cqt_both[5] = 1.00
    cqt_both[29] = 0.42
    sv_un_shelved, _ = gc._compute_clamped_guitar_sieved(cqt_both, 0, n_bins, n_bins)
    sv_shelved, _ = gc._compute_clamped_guitar_sieved(cqt_both * shelf, 0, n_bins, n_bins)
    assert sv_un_shelved[29] == 0.0  # Baseline +24 guard kills it
    assert int(np.argmax(sv_shelved)) == 29  # Shelf rescues solo MIDI 65

    # Case 2: Standalone low blues note MIDI 45 (bin 9) with no upper solo note still decodes as MIDI 45
    cqt_low = np.zeros(n_bins, dtype=np.float64)
    cqt_low[9] = 0.80
    sv_low, _ = gc._compute_clamped_guitar_sieved(cqt_low * shelf, 0, n_bins, n_bins)
    assert int(np.argmax(sv_low)) == 9


def test_auto_polish_protects_is_solo_spans():
    """build_guitar_5lane_track(..., auto_polish=True) must never overwrite is_solo=True bars with verse riff templates."""
    beat_ticks = np.arange(0, 14 * 4 + 1, dtype=np.int64) * 480
    events: list[dict] = []

    # Bars 2..3 and Bars 5..6: identical 2-bar verse riff
    for bar0 in (2, 5):
        for off_b, p in enumerate((45, 47, 48, 50, 45, 47, 48, 50)):
            t_ev = bar0 * 1920 + off_b * 480
            events.append({"tick": t_ev, "tick_raw": float(t_ev), "pitches": [p], "raw_dur": 60, "attack_rms": 0.8})

    # Bars 9..10: solo section with same rhythmic spacing but distinct high descending contour (is_solo=True)
    solo_ticks: list[int] = []
    for off_b, p in enumerate((74, 72, 71, 69, 67, 65, 64, 62)):
        t_ev = 9 * 1920 + off_b * 480
        solo_ticks.append(t_ev)
        events.append(
            {
                "tick": t_ev,
                "tick_raw": float(t_ev),
                "pitches": [p],
                "raw_dur": 60,
                "attack_rms": 0.8,
                "is_solo": True,
            }
        )

    _, _, _, stats_nopolish = gc.build_guitar_5lane_track(
        [dict(e) for e in events], beat_ticks=beat_ticks, global_bpm=120.0, tk=1, ch=1, auto_polish=False
    )
    trk_polish, _, _, stats_polish = gc.build_guitar_5lane_track(
        [dict(e) for e in events], beat_ticks=beat_ticks, global_bpm=120.0, tk=1, ch=1, auto_polish=True
    )
    assert stats_nopolish["playable_gems"] > 0
    assert stats_polish["playable_gems"] > 0
    polish_details = " ".join(stats_polish.get("polish_summary", {}).get("details", []))
    assert "Bars 9-10" not in polish_details and "Bars 9-11" not in polish_details
    # Ensure descending solo notes inside Bars 9-10 stayed active and untouched
    solo_notes_out = [
        ev for ev in trk_polish
        if hasattr(ev, "n") and 96 <= int(ev.n) <= 100 and (9 * 1920) <= int(ev.t) < (11 * 1920)
    ]
    assert len(solo_notes_out) == len(solo_ticks)


def test_stft_wiener_suppresses_uncorrelated_double_tracked_rhythm():
    """Phase-invariant STFT Wiener masking suppresses uncorrelated double-tracked L/R rhythm while keeping panned lead."""
    sr = gc.CQT_SR
    beat_times = np.arange(0, 12 * 4 + 1, dtype=np.float64) * 0.5  # 12 bars, 24s
    n_samp = int(24.5 * sr)
    t = np.arange(n_samp, dtype=np.float32) / float(sr)

    y_L = np.zeros(n_samp, dtype=np.float32)
    y_R = np.zeros(n_samp, dtype=np.float32)
    y_vox = np.zeros(n_samp, dtype=np.float32)

    # Double-tracked rhythm throughout: identical frequencies/amplitudes, 90-degree phase shift (corr ~ 0)
    for k in range(int(24.0 * 2)):
        i0 = int(round((k * 0.5) * sr))
        i1 = min(n_samp, i0 + int(0.35 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        env = np.exp(-4.0 * seg)
        y_L[i0:i1] += (env * (0.20 * np.sin(2.0 * np.pi * 180.0 * seg) + 0.14 * np.sin(2.0 * np.pi * 260.0 * seg) + 0.05 * np.sin(2.0 * np.pi * 880.0 * seg))).astype(np.float32)
        y_R[i0:i1] += (env * (0.20 * np.cos(2.0 * np.pi * 180.0 * seg) + 0.14 * np.cos(2.0 * np.pi * 260.0 * seg) + 0.05 * np.cos(2.0 * np.pi * 880.0 * seg))).astype(np.float32)

    # Bars 1..6 (2s..14s): vocals active
    y_vox[int(2.0 * sr) : int(14.0 * sr)] = (
        0.18 * np.sin(2.0 * np.pi * 330.0 * t[int(2.0 * sr) : int(14.0 * sr)])
    ).astype(np.float32)

    # Bars 7..10 (14s..22s): panned Right 1318.5 Hz lead solo
    for t0 in np.arange(14.0, 22.0, 0.25):
        i0 = int(round(t0 * sr))
        i1 = min(n_samp, i0 + int(0.20 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        y_R[i0:i1] += (0.18 * np.exp(-4.0 * seg) * np.sin(2.0 * np.pi * 1318.51 * seg)).astype(np.float32)

    y_spot = (0.5 * (y_L + y_R)).astype(np.float32)
    res = gc._detect_and_isolate_stereo_solo_bars(
        y_L=y_L,
        y_R=y_R,
        y_spot=y_spot,
        yv_hygiene=y_vox,
        beat_times=beat_times,
        sr=sr,
        solo_stereo_mode="adaptive",
    )
    assert res["active"] is True
    y_iso = res["y_solo_iso"]
    assert y_iso is not None

    i0, i1 = int(14.0 * sr), int(22.0 * sr)
    rhythm_before = float(np.sqrt(np.mean(gc.bandpass_filter(y_R[i0:i1], sr, 150.0, 300.0) ** 2)))
    rhythm_after = float(np.sqrt(np.mean(gc.bandpass_filter(y_iso[i0:i1], sr, 150.0, 300.0) ** 2)))
    lead_after = float(np.sqrt(np.mean(gc.bandpass_filter(y_iso[i0:i1], sr, 1200.0, 1450.0) ** 2)))
    assert rhythm_after < 0.40 * rhythm_before
    assert lead_after > 0.05


def test_solo_pitch_decoder_does_not_penalize_midi78_in_solo_bars():
    """Inside solo_flags=True bars, high solo notes >= MIDI 76 (e.g. F#5=78) must not incur the +0.90 overtone penalty."""
    n_bins = 53
    s_solo = np.zeros(n_bins, dtype=np.float64)
    s_solo[18] = 0.72  # MIDI 54 (F#3, -24 below 78)
    s_solo[30] = 0.65  # MIDI 66 (F#4, -12 below 78)
    s_solo[42] = 0.85  # MIDI 78 (F#5)

    dec_solo = gc._decode_melodic_guitar_pitch_voice(
        [s_solo, s_solo],
        [10.0, 10.25],
        midi_min=36,
        solo_flags=[True, True],
    )
    dec_verse = gc._decode_melodic_guitar_pitch_voice(
        [s_solo, s_solo],
        [10.0, 10.25],
        midi_min=36,
        solo_flags=[False, False],
    )
    assert dec_solo[0] == 42  # MIDI 78 wins in solo
    assert dec_verse[0] == 18  # Overturned to lower fundamental in non-solo verse


def test_stereo_solo_tail_continuation_past_returning_vocals():
    """Active >=4-bar solo extends up to 4 bars past returning vocals while Wiener lead stays >=1.80x verse, then stops."""
    sr = gc.CQT_SR
    beat_times = np.arange(0, 16 * 4 + 1, dtype=np.float64) * 0.5  # 16 bars, 32s
    n_samp = int(32.5 * sr)
    t = np.arange(n_samp, dtype=np.float32) / float(sr)

    y_L = np.zeros(n_samp, dtype=np.float32)
    y_R = np.zeros(n_samp, dtype=np.float32)
    y_vox = np.zeros(n_samp, dtype=np.float32)

    # Rhythm across entire track
    for k in range(int(32.0 * 2)):
        i0 = int(round((k * 0.5) * sr))
        i1 = min(n_samp, i0 + int(0.32 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        env = np.exp(-5.0 * seg)
        shimmer = (0.04 * env * np.sin(2.0 * np.pi * 880.0 * seg)).astype(np.float32)
        y_L[i0:i1] += (0.20 * env * np.sin(2.0 * np.pi * 180.0 * seg)).astype(np.float32) + shimmer
        y_R[i0:i1] += (0.08 * env * np.sin(2.0 * np.pi * 180.0 * seg)).astype(np.float32) + 0.90 * shimmer

    # Vocals active in Bars 1..6 (2s..13.5s) and return at Bar 11..15 (22s..32s)
    y_vox[int(2.0 * sr) : int(13.5 * sr)] = (
        0.18 * np.sin(2.0 * np.pi * 330.0 * t[int(2.0 * sr) : int(13.5 * sr)])
    ).astype(np.float32)
    y_vox[int(22.0 * sr) : int(32.0 * sr)] = (
        0.18 * np.sin(2.0 * np.pi * 330.0 * t[int(22.0 * sr) : int(32.0 * sr)])
    ).astype(np.float32)

    # Lead solo on Right across Bars 7..10 (vocal-free, 14s..22s) AND Bars 11..12 (returning vocals, 22s..26s), then stops at Bar 13!
    for t0 in np.arange(14.0, 26.0, 0.25):
        i0 = int(round(t0 * sr))
        i1 = min(n_samp, i0 + int(0.20 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        y_R[i0:i1] += (0.18 * np.exp(-4.0 * seg) * np.sin(2.0 * np.pi * 1318.51 * seg)).astype(np.float32)

    y_spot = (0.5 * (y_L + y_R)).astype(np.float32)
    res = gc._detect_and_isolate_stereo_solo_bars(
        y_L=y_L,
        y_R=y_R,
        y_spot=y_spot,
        yv_hygiene=y_vox,
        beat_times=beat_times,
        sr=sr,
        solo_stereo_mode="adaptive",
    )
    assert res["active"] is True
    by_b = {d["bar"]: d for d in res["bar_details"]}
    assert 11 in by_b and by_b[11]["is_tail"] is True
    assert 12 in by_b and by_b[12]["is_tail"] is True
    assert 13 not in by_b


def test_stereo_solo_preserves_rest_bar_dynamic_contrast():
    """Span-consistent gain must preserve dynamic contrast between loud solo bars and quiet rest bars."""
    sr = gc.CQT_SR
    beat_times = np.arange(0, 12 * 4 + 1, dtype=np.float64) * 0.5  # 12 bars, 24s
    n_samp = int(24.5 * sr)
    t = np.arange(n_samp, dtype=np.float32) / float(sr)

    y_L = np.zeros(n_samp, dtype=np.float32)
    y_R = np.zeros(n_samp, dtype=np.float32)
    y_vox = np.zeros(n_samp, dtype=np.float32)

    for k in range(int(24.0 * 2)):
        i0 = int(round((k * 0.5) * sr))
        i1 = min(n_samp, i0 + int(0.32 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        env = np.exp(-5.0 * seg)
        shimmer = (0.04 * env * np.sin(2.0 * np.pi * 880.0 * seg)).astype(np.float32)
        y_L[i0:i1] += (0.20 * env * np.sin(2.0 * np.pi * 180.0 * seg)).astype(np.float32) + shimmer
        y_R[i0:i1] += (0.08 * env * np.sin(2.0 * np.pi * 180.0 * seg)).astype(np.float32) + 0.90 * shimmer

    y_vox[int(2.0 * sr) : int(14.0 * sr)] = (
        0.18 * np.sin(2.0 * np.pi * 330.0 * t[int(2.0 * sr) : int(14.0 * sr)])
    ).astype(np.float32)

    # Bars 7..10 (14s..22s): loud lead in Bars 7, 8, 10; quiet rest/hold in Bar 9 (18s..20s, 0.20x amp)
    for t0 in np.arange(14.0, 22.0, 0.25):
        i0 = int(round(t0 * sr))
        i1 = min(n_samp, i0 + int(0.20 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        amp = 0.04 if (18.0 <= t0 < 20.0) else 0.20
        y_R[i0:i1] += (amp * np.exp(-4.0 * seg) * np.sin(2.0 * np.pi * 1318.51 * seg)).astype(np.float32)

    y_spot = (0.5 * (y_L + y_R)).astype(np.float32)
    res = gc._detect_and_isolate_stereo_solo_bars(
        y_L=y_L,
        y_R=y_R,
        y_spot=y_spot,
        yv_hygiene=y_vox,
        beat_times=beat_times,
        sr=sr,
        solo_stereo_mode="adaptive",
    )
    assert res["active"] is True
    assert 9 in res["solo_bars"]
    y_iso = res["y_solo_iso"]
    assert y_iso is not None
    rms_b8 = float(np.sqrt(np.mean(y_iso[int(16.0 * sr) : int(18.0 * sr)] ** 2)))
    rms_b9 = float(np.sqrt(np.mean(y_iso[int(18.0 * sr) : int(20.0 * sr)] ** 2)))
    assert rms_b9 < 0.50 * rms_b8


