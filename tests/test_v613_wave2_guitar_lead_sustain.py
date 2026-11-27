"""Wave 2 (v6.1.3) regression tests: sectional organ bleed gate, ringing arpeggio plucks, stereo other-lead, rhythm-split sustain rescue & bright other-lead ducking."""
from __future__ import annotations

import numpy as np
import soundfile as sf

import bass_charter as bc
import guitar_and_bass as gab
import guitar_charter as gc


def test_ghost_piano_bleed_preserves_independent_sectional_keys():
    """Strong, uncorrelated, polyphonic sectional keys (House of the Rising Sun profile) are NOT ghost guitar bleed."""
    sectional_info = {
        "stem_mode": "6s",
        "guitar": {"rms": 0.087, "hi_pluck_ratio": 1.6, "win_rms": [0.08] * 10},
        "piano": {
            "rms": 0.0181,
            "active": True,
            "audible_bar_ratio": 0.17,
            "env_corr": 0.00,
            "onset_coincidence": 0.21,
            "has_polyphonic_chords": True,
            "has_independent_sustain": True,
        },
        "other": {"rms": 0.015},
    }
    res = gab.detect_ghost_piano_bleed("", stem_info=sectional_info)
    assert res["is_ghost_piano"] is False
    assert res["reason"] == "independent_keys"

    low_bleed_info = {
        "stem_mode": "6s",
        "guitar": {"rms": 0.087, "hi_pluck_ratio": 1.6, "win_rms": [0.08] * 10},
        "piano": {
            "rms": 0.006,
            "active": True,
            "audible_bar_ratio": 0.15,
            "env_corr": 0.10,
            "onset_coincidence": 0.25,
            "has_polyphonic_chords": True,
            "has_independent_sustain": True,
        },
        "other": {"rms": 0.005},
    }
    res_bleed = gab.detect_ghost_piano_bleed("", stem_info=low_bleed_info)
    assert res_bleed["is_ghost_piano"] is True


def test_ringing_arpeggio_fresh_pluck_tracks_upper_strings(tmp_path):
    """Upper arpeggio notes plucked over a passively decaying open bass string should ascend cleanly rather than pin to the bass root."""
    sr = gc.CQT_SR
    dur_sec = 9.0
    t = np.arange(int(dur_sec * sr), dtype=np.float32) / float(sr)
    y = np.zeros_like(t)

    beat_times = np.arange(0.0, dur_sec + 0.5, 0.5, dtype=np.float64)
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480

    # Long ringing low A2 bass note starting at t=3.0s plus fresh upper plucks (E3, A3, C4, E4)
    def _add_pluck(t0: float, midi: int, amp: float, tau: float):
        i0 = int(round(t0 * sr))
        n = min(len(y) - i0, int(round(2.5 * tau * sr)))
        if n <= 0:
            return
        ts = np.arange(n, dtype=np.float32) / float(sr)
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        env = np.exp(-ts / tau) * (1.0 - np.exp(-ts / 0.004))
        sig = amp * env * (0.75 * np.sin(2.0 * np.pi * freq * ts) + 0.25 * np.sin(4.0 * np.pi * freq * ts))
        y[i0 : i0 + n] += sig.astype(np.float32)

    for rep_t in (3.0, 5.0, 7.0):
        _add_pluck(rep_t + 0.00, 45, 0.65, 1.40)  # A2 ringing pedal root
        _add_pluck(rep_t + 0.33, 52, 0.42, 0.35)  # E3 (+7)
        _add_pluck(rep_t + 0.66, 57, 0.42, 0.35)  # A3 (+12)
        _add_pluck(rep_t + 1.00, 60, 0.44, 0.35)  # C4 (+15)
        _add_pluck(rep_t + 1.33, 64, 0.45, 0.35)  # E4 (+19)

    wav_p = tmp_path / "arp.wav"
    sf.write(str(wav_p), y, sr)
    events = gc.extract_guitar_cqt_notes(
        wav_path=str(wav_p),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        delta=0.05,
        wait=2,
        mix_wav=str(wav_p),
    )
    midis = [max(ev["pitches"]) for ev in events if ev.get("pitches")]
    assert len(midis) >= 8
    assert max(midis) - min(midis) >= 10, f"Expected upper arpeggio tracking over A2 pedal, got midis={midis}"


def test_asymmetric_stereo_other_lead_detection_vs_symmetric(tmp_path):
    """Panned Left lead + muted/comping Right in other.wav triggers Left StereoOtherLead; centered synth does not."""
    sr = gc.CQT_SR
    dur_sec = 26.0
    t = np.arange(int(dur_sec * sr), dtype=np.float32) / float(sr)

    # Asymmetric stereo other.wav: Left plays crisp funky plucks, Right has soft sustained pad
    y_L = np.zeros_like(t)
    for k in range(4, 25):
        for sub in (0.0, 0.25, 0.50, 0.75):
            t0 = k + sub
            i0 = int(round(t0 * sr))
            env = np.exp(-np.arange(int(0.12 * sr)) / (0.025 * sr))
            f = 523.25 if (k % 2 == 0) else 659.25
            seg = 0.45 * env * np.sin(2.0 * np.pi * f * np.arange(len(env)) / sr)
            n = min(len(seg), len(y_L) - i0)
            y_L[i0 : i0 + n] += seg[:n].astype(np.float32)
    y_R = 0.08 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

    asym_wav = tmp_path / "other_asym.wav"
    sf.write(str(asym_wav), np.stack([y_L, y_R], axis=1), sr)
    stem_info = {"guitar": {"rms": 0.002}, "other": {"rms": 0.060}}
    res_asym = gab.detect_asymmetric_stereo_other_lead(stem_info, str(asym_wav), guitar_voice="auto", sr=sr)
    assert res_asym["use_stereo_other_lead"] is True
    assert res_asym["lead_side"] == "left"

    # Symmetric stereo should NOT trigger StereoOtherLead
    sym_wav = tmp_path / "other_sym.wav"
    sf.write(str(sym_wav), np.stack([y_L, y_L], axis=1), sr)
    res_sym = gab.detect_asymmetric_stereo_other_lead(stem_info, str(sym_wav), guitar_voice="auto", sr=sr)
    assert res_sym["use_stereo_other_lead"] is False


def test_rescue_windowed_other_ducks_dark_guitar_for_bright_dominant_other():
    """When piano is quiet and other.wav dominates bright 900-3200 Hz lead energy, guitar bed is ducked and other lead is blended."""
    sr = gc.CQT_SR
    dur_sec = 8.0
    t = np.arange(int(dur_sec * sr), dtype=np.float32) / float(sr)

    # Low dark rhythm guitar (260 Hz) throughout vs dominant bright synth solo (1800 Hz) in other.wav at 4..8s
    yg = (0.08 * np.sin(2.0 * np.pi * 260.0 * t)).astype(np.float32)
    mask_solo = (t >= 4.0) & (t < 8.0)
    yo = np.where(mask_solo, 0.22 * np.sin(2.0 * np.pi * 1800.0 * t), 0.0).astype(np.float32)
    yp_quiet = np.zeros_like(yg)

    y_out, _, stats = gc.rescue_windowed_other_guitar_and_strums(
        y_guitar=yg,
        y_other=yo,
        y_piano=yp_quiet,
        sr=sr,
        force_merge_other=False,
    )
    assert stats["rescued_windows"] >= 1
    # Verify 4.5-7.5s spotlight retains bright 1800 Hz lead and ducks the dark 260 Hz bed (< 50% original power at 260 Hz)
    s0, s1 = int(4.5 * sr), int(7.5 * sr)
    yg_lo_before = float(np.sqrt(np.mean(gc.bandpass_filter(yg[s0:s1], sr, 200.0, 350.0) ** 2)))
    yg_lo_after = float(np.sqrt(np.mean(gc.bandpass_filter(y_out[s0:s1], sr, 200.0, 350.0) ** 2)))
    yo_hi_after = float(np.sqrt(np.mean(gc.bandpass_filter(y_out[s0:s1], sr, 1500.0, 2100.0) ** 2)))
    assert yg_lo_after < 0.45 * yg_lo_before
    assert yo_hi_after > 0.08

    # When piano dominates other.wav, do NOT blend or duck
    yp_loud = np.where(mask_solo, 0.30 * np.sin(2.0 * np.pi * 1200.0 * t), 0.0).astype(np.float32)
    y_out_p, _, stats_p = gc.rescue_windowed_other_guitar_and_strums(
        y_guitar=yg,
        y_other=yo,
        y_piano=yp_loud,
        sr=sr,
        force_merge_other=False,
    )
    assert stats_p["rescued_windows"] == 0
    assert np.allclose(y_out_p, yg)


def test_rhythm_split_sustain_rescue_recovers_pitch_shifts_and_skips_steady_holds():
    """Sustain-embedded pitch shifts and re-strums inside >=320ms gaps are rescued, while flat holds stay intact."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    n_f = 200
    n_b = 53
    rms_poly = np.full(n_f, 0.25, dtype=np.float64)
    rms_raw = np.full(n_f, 0.05, dtype=np.float64)
    oenv_hi = np.full(n_f, 0.05, dtype=np.float64)
    sieved_mat = np.zeros((n_b, n_f), dtype=np.float64)
    rolling_med = np.full(n_f, 18, dtype=np.int32)

    # Gap 1 (f=20 -> f=95): steady pitch bin 24 (no shift, no re-attack dip)
    sieved_mat[24, 20:96] = 1.0
    oenv_hi[20] = 5.0
    oenv_hi[95] = 5.0

    # Gap 2 (f=95 -> f=175): clear pitch jump to bin 31 at f=135
    sieved_mat[24, 95:133] = 1.0
    sieved_mat[31, 134:176] = 1.2
    oenv_hi[135] = 3.2
    oenv_hi[175] = 5.0

    merged, st = bc._rescue_rhythm_split_sustain_strums(
        onset_frames=np.array([20, 95, 175], dtype=np.int64),
        oenv_hi=oenv_hi,
        rms_poly=rms_poly,
        rms_raw_poly=rms_raw,
        raw_poly_rest_floor=0.01,
        sieved_mat=sieved_mat,
        rolling_med_bins=rolling_med,
        sr=sr,
        hop_length=hop,
    )
    assert st["rescued_onsets"] == 1
    assert any(131 <= int(f) <= 139 for f in merged)
    assert not any(40 <= int(f) <= 75 for f in merged)
