import os
import sys
import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import guitar_charter as gc


def test_macro_crescendo_survives_gentle_swell_inside_deep_quiet_valley():
    """Post-rock quiet valleys with gentle swells (e.g. 0.03 -> 0.36 -> 0.26 -> 0.76 -> 1.0)
    must not prematurely abort the backward build scan and drop the climax arc."""
    bar_rms = np.full(140, 0.65, dtype=np.float64)
    # 20-bar quiet interlude (bars 80..99) with a gentle clean-guitar swell peaking at 0.36x
    bar_rms[80:86] = np.array([0.14, 0.18, 0.16, 0.04, 0.03, 0.19])
    bar_rms[86:93] = np.array([0.26, 0.34, 0.36, 0.26, 0.27, 0.33, 0.35])
    bar_rms[93:97] = np.array([0.26, 0.27, 0.33, 0.76])  # 0.35 -> 0.26 dip >= 0.08 right before ramp
    bar_rms[97:99] = np.array([0.92, 0.96])
    bar_rms[99:138] = 1.00
    bar_rms[138:140] = 0.15

    arc = gc.detect_macro_crescendo_arc(bar_rms)
    assert arc["has_macro_arc"] is True
    assert len(arc["build_bars"]) >= 12
    assert len(arc["climax_bars"]) >= 30
    assert 100 in arc["climax_bars"]


def test_macro_crescendo_still_rejects_short_4bar_bridge_drop_from_loud_verse():
    """A short 4-bar quiet bridge dropping from a loud 0.62x verse must still be rejected."""
    bar_rms = np.full(90, 0.62, dtype=np.float64)
    bar_rms[50:54] = 0.24
    bar_rms[54:70] = 0.72
    bar_rms[70:86] = 0.95
    bar_rms[86:90] = 0.55

    arc = gc.detect_macro_crescendo_arc(bar_rms)
    assert arc["has_macro_arc"] is False


def test_rescue_compressed_loud_guitar_onsets_recovers_starved_wall_and_skips_drones_and_macro_mask():
    """Verify `_rescue_compressed_loud_guitar_onsets`:
    1. Recovers rhythmic attacks in a loud compressed 4-bar window masked by earlier huge flux spikes.
    2. Never chops a static held chord/feedback drone with flat onset flux.
    3. Skips windows already covered by `crescendo_plateau_climax_mask`."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    # 16 bars at 120 BPM (0.5s/beat -> 2.0s/bar -> 32s total, plus 4s lead-in = 36s)
    beat_times = 4.0 + np.arange(0, 65, dtype=np.float64) * 0.5
    n_frames = int(librosa.time_to_frames(38.0, sr=sr, hop_length=hop)) + 16
    n_bins = 53

    rms = np.full(n_frames, 0.12, dtype=np.float64)
    onset_env = np.full(n_frames, 0.80, dtype=np.float64)
    cqt_mag = np.full((n_bins, n_frames), 0.10, dtype=np.float64)

    # Bars 0..3 (4s..12s): clean sparse guitar with huge global flux spikes (12.0) and normal onsets
    f_b0 = int(librosa.time_to_frames(4.0, sr=sr, hop_length=hop))
    f_b4 = int(librosa.time_to_frames(12.0, sr=sr, hop_length=hop))
    clean_onsets = []
    for k in range(16):
        fk = int(librosa.time_to_frames(4.25 + k * 0.5, sr=sr, hop_length=hop))
        onset_env[fk] = 12.0 if (k % 4 == 0) else 5.5
        cqt_mag[12 + (k % 5), fk : fk + 4] = 3.0
        clean_onsets.append(fk)

    # Bars 4..7 (12s..20s): loud compressed jam-out (rms=0.22), starved (0 existing onsets),
    # with an initial clean-to-loud crash spike (11.5) plus steady rhythmic flux peaks (1.75 over 0.80 floor)
    f_b8 = int(librosa.time_to_frames(20.0, sr=sr, hop_length=hop))
    rms[f_b4:f_b8] = 0.22
    onset_env[f_b4:f_b8] = 0.80
    onset_env[f_b4 + 1] = 11.5  # single boundary drop transient must not blind p98 wall rescue
    for k in range(16):
        fk = int(librosa.time_to_frames(12.25 + k * 0.5, sr=sr, hop_length=hop))
        onset_env[fk] = 1.75
        if fk - 1 >= f_b4:
            onset_env[fk - 1] = 1.05
        if fk + 1 < f_b8:
            onset_env[fk + 1] = 1.05
        # Alternating chord/melody attack so fresh CQT attack is clear
        b_pitch = 16 if (k % 2 == 0) else 21
        cqt_mag[b_pitch, fk : min(n_frames, fk + 5)] = 2.8

    # Bars 8..11 (20s..28s): loud flat sustained drone/feedback (rms=0.22, flat onset_env=0.80, static CQT)
    f_b12 = int(librosa.time_to_frames(28.0, sr=sr, hop_length=hop))
    rms[f_b8:f_b12] = 0.22
    onset_env[f_b8:f_b12] = 0.80
    cqt_mag[18, f_b8:f_b12] = 2.5

    # Bars 12..15 (28s..36s): identical loud rhythmic wall as bars 4..7, but masked by macro_crescendo
    f_b16 = int(librosa.time_to_frames(36.0, sr=sr, hop_length=hop))
    rms[f_b12:f_b16] = 0.22
    onset_env[f_b12:f_b16] = 0.80
    for k in range(16):
        fk = int(librosa.time_to_frames(28.25 + k * 0.5, sr=sr, hop_length=hop))
        onset_env[fk] = 1.75
        b_pitch = 16 if (k % 2 == 0) else 21
        cqt_mag[b_pitch, fk : min(n_frames, fk + 5)] = 2.8

    macro_mask = np.zeros(n_frames, dtype=bool)
    macro_mask[f_b12:f_b16] = True

    existing = np.array(sorted(clean_onsets), dtype=np.int64)
    merged, stats = gc._rescue_compressed_loud_guitar_onsets(
        onset_frames=existing,
        onset_env=onset_env,
        rms=rms,
        y_raw=None,
        cqt_mag=cqt_mag,
        beat_times=beat_times,
        mix_rms=None,
        mix_floor=0.0,
        stem_floor=0.01,
        piano_muted_mask=None,
        crescendo_plateau_climax_mask=macro_mask,
        sr=sr,
        hop_length=hop,
        beats_per_bar=4,
    )

    rescued_jam = [int(f) for f in merged if f_b4 <= f < f_b8]
    rescued_drone = [int(f) for f in merged if f_b8 <= f < f_b12]
    rescued_masked = [int(f) for f in merged if f_b12 <= f < f_b16]

    assert stats["rescued_windows"] == 1
    assert len(rescued_jam) >= 8, f"Expected >= 8 rescued loud-wall strums in bars 4..7, got {len(rescued_jam)}"
    assert len(rescued_drone) == 0, f"Static drone must not be chopped, got {len(rescued_drone)}"
    assert len(rescued_masked) == 0, f"Macro-crescendo masked window must be skipped, got {len(rescued_masked)}"


def test_macro_crescendo_does_not_swallow_preceding_steady_mid_energy_verse():
    """A steady ~0.39x mid-energy verse (smooth_rms >= 0.36x) preceding a 0.22x valley
    must not be swallowed into build_bars (protects Fresh Snow bars 66..77)."""
    bar_rms = np.full(140, 0.50, dtype=np.float64)
    # Steady ~0.39x section (bars 66..77) before the true quiet valley (bars 80..89)
    bar_rms[66:78] = np.array([0.36, 0.39, 0.38, 0.37, 0.40, 0.39, 0.36, 0.41, 0.39, 0.36, 0.40, 0.38])
    bar_rms[78:80] = np.array([0.33, 0.28])
    bar_rms[80:90] = 0.22
    bar_rms[90:102] = np.linspace(0.45, 0.63, 12)
    bar_rms[102:126] = 0.72
    bar_rms[126:139] = 1.00
    bar_rms[139] = 0.20

    arc = gc.detect_macro_crescendo_arc(bar_rms)
    assert arc["has_macro_arc"] is True
    assert arc["build_bars"][0] >= 78, f"Build swallowed steady mid-energy verse: start={arc['build_bars'][0]}"


def test_rescue_compressed_loud_guitar_onsets_rejects_sparse_acoustic_and_uncompressed_ballads():
    """Sparse acoustic strums / gentle ballads with decaying silence (low p25/p90) or
    uncompressed high-crest audio (> 5.5) or low absolute RMS (< 0.055) must never trigger."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    beat_times = 4.0 + np.arange(0, 49, dtype=np.float64) * 0.5
    n_frames = int(librosa.time_to_frames(30.0, sr=sr, hop_length=hop)) + 16
    n_bins = 53

    rms = np.full(n_frames, 0.04, dtype=np.float64)
    onset_env = np.full(n_frames, 0.40, dtype=np.float64)
    cqt_mag = np.full((n_bins, n_frames), 0.10, dtype=np.float64)
    y_raw = np.zeros(int(30.0 * sr) + sr, dtype=np.float32)

    # Bars 0..3: loud peak spikes so global_oenv_max and p90_active_rms are realistic
    f_b0 = int(librosa.time_to_frames(4.0, sr=sr, hop_length=hop))
    f_b4 = int(librosa.time_to_frames(12.0, sr=sr, hop_length=hop))
    rms[f_b0:f_b4] = 0.14
    clean_onsets = []
    for k in range(16):
        fk = int(librosa.time_to_frames(4.25 + k * 0.5, sr=sr, hop_length=hop))
        onset_env[fk] = 14.0 if (k % 4 == 0) else 6.0
        cqt_mag[14, fk : fk + 4] = 2.5
        clean_onsets.append(fk)

    # Bars 4..7: sparse acoustic ballad chords (peaks at 0.12 but decays to 0.01 between chords -> low p25/p90)
    f_b8 = int(librosa.time_to_frames(20.0, sr=sr, hop_length=hop))
    rms[f_b4:f_b8] = 0.01
    for k in range(8):
        fk = int(librosa.time_to_frames(12.25 + k * 1.0, sr=sr, hop_length=hop))
        rms[fk : min(f_b8, fk + 8)] = 0.13
        onset_env[fk] = 2.2
        cqt_mag[18 + (k % 3), fk : fk + 5] = 2.5
        i0 = int((12.25 + k * 1.0) * sr)
        y_raw[i0 : i0 + 400] = 0.35

    # Bars 8..11: high sustained RMS (0.14) but uncompressed high crest factor (~9.0)
    f_b12 = int(librosa.time_to_frames(28.0, sr=sr, hop_length=hop))
    rms[f_b8:f_b12] = 0.14
    i_b8 = int(20.0 * sr)
    i_b12 = int(28.0 * sr)
    y_raw[i_b8:i_b12] = 0.07  # rms ~ 0.07
    for k in range(16):
        fk = int(librosa.time_to_frames(20.25 + k * 0.5, sr=sr, hop_length=hop))
        onset_env[fk] = 1.9
        cqt_mag[16 + (k % 2), fk : fk + 4] = 2.5
        idx_spike = int((20.25 + k * 0.5) * sr)
        y_raw[idx_spike : idx_spike + 8] = 0.85  # crest ~ 12.0 > 5.5

    merged, stats = gc._rescue_compressed_loud_guitar_onsets(
        onset_frames=np.array(clean_onsets, dtype=np.int64),
        onset_env=onset_env,
        rms=rms,
        y_raw=y_raw,
        cqt_mag=cqt_mag,
        beat_times=beat_times,
        mix_rms=None,
        mix_floor=0.0,
        stem_floor=0.005,
        sr=sr,
        hop_length=hop,
        beats_per_bar=4,
    )
    assert stats["rescued_windows"] == 0
    assert stats["rescued_onsets"] == 0
    assert len(merged) == len(clean_onsets)
