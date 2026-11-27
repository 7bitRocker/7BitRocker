"""Offline regression tests for v6.1.0 vintage mono, dual-guitar stereo, Motown skank, ergonomic guardrails, and decoupled keys routing."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import autocharter as ac
import bass_charter as bc
import charting_rules_and_profiles as crp
from addons.ai_song_advisor import schema as adv_schema
import guitar_and_bass as gb
import guitar_charter as gc


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_7br_cli():
    spec = importlib.util.spec_from_file_location("seven_bit_rocker_cli_v601", str(REPO_ROOT / "7br.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v601_decoupled_keys_false_routing_and_orthogonal_job_fields(tmp_path: Path) -> None:
    """Verify `keys=False` / `--no-keys` skips PART KEYS without folding piano/other into PART GUITAR."""
    hints_map = {
        "Aux Piano Track": {"keys": False},
        "Pure Guitar Track": {"profile": "guitar_band_no_keys"},
    }
    res_aux = gb.resolve_song_chart_hints("Aux Piano Track", hints_map=hints_map, cli_genre="classic_rock", cli_guitar_voice="lead_priority")
    assert res_aux["keys"] is False
    assert res_aux["keys_enabled"] is False
    assert res_aux["fold_disabled_keys_into_guitar"] is False
    assert res_aux.get("guitar_merge_other", False) is False
    assert res_aux["genre"] == "classic_rock"
    assert res_aux["guitar_voice"] == "lead_priority"

    route_aux = gb.detect_preflight_stem_routing(
        stem_dir="",
        mix_wav=None,
        stem_info={
            "guitar": {"rms": 0.05},
            "bass": {"rms": 0.04},
            "drums": {"rms": 0.04},
            "piano": {"rms": 0.015},
            "other": {"rms": 0.02},
            "vocals": {"rms": 0.04},
        },
        resolved_hints=res_aux,
    )
    assert route_aux["keys_enabled"] is False
    assert route_aux["fold_disabled_keys_into_guitar"] is False
    assert route_aux["guitar_merge_other"] is False
    assert route_aux["genre"] == "classic_rock"
    assert route_aux["guitar_voice"] == "lead_priority"

    res_gbnk = gb.resolve_song_chart_hints("Pure Guitar Track", hints_map=hints_map)
    assert res_gbnk["fold_disabled_keys_into_guitar"] is True
    assert res_gbnk["guitar_merge_other"] is True

    # Multistem ingest with plain `no_keys=True` keeps piano.wav separate from guitar.wav unless guitar_band_no_keys
    sr = 22050
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    raw_ms = tmp_path / "RawMS"
    raw_ms.mkdir()
    sf.write(str(raw_ms / "drums.wav"), (0.12 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(raw_ms / "bass.wav"), (0.12 * np.sin(2.0 * np.pi * 150.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(raw_ms / "guitar.wav"), (0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(raw_ms / "keyboard.wav"), (0.15 * np.sin(2.0 * np.pi * 660.0 * t)).astype(np.float32), sr, subtype="PCM_16")

    stem_dir = tmp_path / "Ingested"
    entry = {"id": "NoKeys Keep Piano", "audio_path": None, "raw_stems_dir": str(raw_ms), "stem_dir": str(stem_dir)}
    ac.ensure_stems_and_mix(entry, no_keys=True, profile="full_band")
    yg, sr_g = sf.read(str(stem_dir / "guitar.wav"), dtype="float32")
    yp, sr_p = sf.read(str(stem_dir / "piano.wav"), dtype="float32")
    if yg.ndim > 1:
        yg = np.mean(yg, axis=1)
    if yp.ndim > 1:
        yp = np.mean(yp, axis=1)
    act_g = yg[int(3.75 * sr_g) :]
    act_p = yp[int(3.75 * sr_p) :]
    amp_660_g = float(np.max(np.abs(np.fft.rfft(act_g))) * 0.0 + np.abs(np.sum(act_g * np.exp(-2j * np.pi * 660.0 * np.arange(len(act_g)) / sr_g))) * 2.0 / len(act_g))
    amp_660_p = float(np.abs(np.sum(act_p * np.exp(-2j * np.pi * 660.0 * np.arange(len(act_p)) / sr_p))) * 2.0 / len(act_p))
    assert amp_660_g < 0.01
    assert amp_660_p > 0.10

    # SongChartJob + 7br CLI flags
    job = crp.SongChartJob.from_chart_hints("Test", {"genre": "classic_rock", "guitar_voice": "rhythm_pocket"})
    assert job.genre == "classic_rock" and job.guitar_voice == "rhythm_pocket"
    assert job.to_dict()["genre"] == "classic_rock"
    assert job.to_chart_hints_entry()["guitar_voice"] == "rhythm_pocket"

    cli = _load_7br_cli()
    ns = cli.build_parser().parse_args(
        ["chart", "Test", "--genre", "classic_rock", "--guitar-voice", "lead_priority", "--ai-allow-dials", "--ai-refresh"]
    )
    assert ns.genre == "classic_rock"
    assert ns.guitar_voice == "lead_priority"
    assert ns.ai_allow_dials is True
    assert ns.ai_refresh is True


def test_v601_stereo_dual_guitar_lead_scoring_and_weighted_oenv(tmp_path: Path) -> None:
    """Verify melodic stereo spotlighting favors sustained/moving lead over dry rhythm & suppresses opposite oenv bleed."""
    sr = gc.CQT_SR
    dur = 12.0
    t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)

    # Left: melodic moving lead (4-note phrase sweeping 523 -> 659 -> 784 -> 880 Hz) + light shared center
    y_lead = np.zeros_like(t)
    lead_freqs = [523.25, 659.25, 783.99, 880.00]
    for idx, t0 in enumerate(np.arange(0.5, 11.5, 0.35)):
        i0 = int(t0 * sr)
        i1 = min(len(t), i0 + int(0.30 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        f = lead_freqs[idx % len(lead_freqs)]
        y_lead[i0:i1] += (0.28 * np.exp(-3.0 * seg) * np.sin(2.0 * np.pi * f * seg)).astype(np.float32)

    # Shared dry rhythm stabs in both channels (stronger in Right)
    y_rhythm = np.zeros_like(t)
    for t0 in np.arange(0.25, 11.75, 0.50):
        i0 = int(t0 * sr)
        i1 = min(len(t), i0 + int(0.08 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        y_rhythm[i0:i1] += (0.14 * np.exp(-20.0 * seg) * (np.sin(2.0 * np.pi * 220.0 * seg) + 0.8 * np.sin(2.0 * np.pi * 440.0 * seg))).astype(np.float32)

    stereo_wav = tmp_path / "dual_gtr.wav"
    L = (y_lead + 0.35 * y_rhythm).astype(np.float32)
    R = (0.15 * y_lead - 1.00 * y_rhythm).astype(np.float32)
    sf.write(str(stereo_wav), np.column_stack([L, R]), sr, subtype="PCM_16")

    _, _, stats_lp = gc.build_stereo_spotlight_guitar_signal(str(stereo_wav), sr=sr, guitar_voice="lead_priority")
    assert stats_lp["is_stereo_split"] is True
    assert stats_lp["left_wins"] > stats_lp["right_wins"]

    _, oenv_rp, stats_rp = gc.build_stereo_spotlight_guitar_signal(str(stereo_wav), sr=sr, guitar_voice="rhythm_pocket")
    assert stats_rp["panned_lead_isolated"] is False
    assert oenv_rp is not None and len(oenv_rp) > 10

    # Explicit `right` override selects Right even when Left is melodic lead
    _, _, stats_r = gc.build_stereo_spotlight_guitar_signal(str(stereo_wav), sr=sr, guitar_voice="right")
    assert stats_r["panned_lead_isolated"] is True
    assert stats_r["lead_side"] == "Right"


def test_v601_mono_register_jump_solo_rescue_and_voice_priority() -> None:
    """Verify compressed mono register-jump bars trigger `mono_solo_bars` and upper-voice pitch selection."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    bpm = 120.0
    beat_times = np.arange(0, 65, dtype=np.float64) * (60.0 / bpm)  # 16 bars, 32s

    n_samp = int(33.0 * sr)
    t = np.arange(n_samp, dtype=np.float32) / float(sr)
    y_gtr = np.zeros(n_samp, dtype=np.float32)
    y_vox = np.zeros(n_samp, dtype=np.float32)

    # Bars 2..9 (4s..20s): verse with loud vocals + low 160-260 Hz rhythm guitar
    for t_on in np.arange(4.0, 20.0, 0.5):
        i0 = int(t_on * sr)
        i1 = min(n_samp, i0 + int(0.35 * sr))
        seg = t[: i1 - i0]
        y_gtr[i0:i1] += (0.18 * np.exp(-4.0 * seg) * np.sin(2.0 * np.pi * 196.0 * seg)).astype(np.float32)
        y_vox[i0:i1] += (0.20 * np.sin(2.0 * np.pi * 330.0 * seg)).astype(np.float32)

    # Bars 10..13 (20s..28s): vocal-free solo with SAME overall RMS as verse, shifted up to 1100-1480 Hz
    solo_freqs = [1046.5, 1174.7, 1318.5, 1480.0]
    for idx, t_on in enumerate(np.arange(20.0, 28.0, 0.25)):
        i0 = int(t_on * sr)
        i1 = min(n_samp, i0 + int(0.22 * sr))
        seg = t[: i1 - i0]
        f = solo_freqs[idx % len(solo_freqs)]
        y_gtr[i0:i1] += (0.16 * np.exp(-5.0 * seg) * np.sin(2.0 * np.pi * f * seg)).astype(np.float32)

    cqt_mag = np.abs(
        gc.librosa.cqt(y=gc.librosa.util.normalize(y_gtr), sr=sr, hop_length=hop, fmin=float(gc.librosa.midi_to_hz(36)), n_bins=53)
    )
    rms = gc.librosa.feature.rms(y=gc.librosa.util.normalize(y_gtr), hop_length=hop)[0]
    oenv = gc.librosa.onset.onset_strength(y=gc.librosa.util.normalize(y_gtr), sr=sr, hop_length=hop)
    mix_rms = rms.copy()
    init_frames = np.array([int(gc.librosa.time_to_frames(ts, sr=sr, hop_length=hop)) for ts in np.arange(4.0, 20.0, 0.5)], dtype=np.int64)

    merged, stats = gc._rescue_spotlight_lead_guitar_solo_onsets(
        onset_frames=init_frames,
        onset_env=oenv,
        rms=rms,
        y_raw=gc.librosa.util.normalize(y_gtr),
        yv_hygiene=y_vox,
        cqt_mag=cqt_mag,
        beat_times=beat_times,
        mix_rms=mix_rms,
        mix_floor=0.01,
        stem_floor=0.01,
        sr=sr,
        hop_length=hop,
        lr_corr=1.0,
    )
    assert len(stats["mono_solo_bars"]) >= 2
    assert any(10 <= b <= 13 for b in stats["mono_solo_bars"])
    assert len(merged) > len(init_frames)

    # Verify _decode_melodic_guitar_pitch_voice steps up cleanly on solo entry without getting stuck on low roots
    s_low = np.zeros(53, dtype=np.float64)
    s_low[9] = 1.0  # MIDI 45 (A2)
    s_solo = np.zeros(53, dtype=np.float64)
    s_solo[12] = 0.85  # MIDI 48 competing low root (<52)
    s_solo[28] = 0.90  # MIDI 64 (E4) upper solo note (>=55)
    dec = gc._decode_melodic_guitar_pitch_voice(
        [s_low, s_low, s_solo, s_solo],
        [4.0, 4.5, 20.0, 20.25],
        midi_min=36,
        solo_flags=[False, False, True, True],
    )
    assert dec[0] == 9 and dec[2] == 28


def test_v601_backbeat_skank_detector_and_three_protections() -> None:
    """Verify Beat 2 & 4 skank detection (4/4 only), vocal-bleed polyphonic exemption, and preserved Beat 2&4 dyads."""
    sr = gc.CQT_SR
    bpm = 120.0
    beat_times = np.arange(0, 49, dtype=np.float64) * (60.0 / bpm)  # 12 bars
    beat_ticks = np.arange(0, 49, dtype=np.int64) * 480
    n_samp = int(25.0 * sr)
    y_skank = np.zeros(n_samp, dtype=np.float32)

    # Generate crisp staccato Beat 2 & 4 dyads (`~700 + ~1050 Hz`) decaying quickly within 70ms
    for bi in range(4, 48):
        if (bi % 4) in (1, 3):  # Beat 2 & 4
            t0 = float(beat_times[bi])
            i0 = int(t0 * sr)
            i1 = min(n_samp, i0 + int(0.085 * sr))
            seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
            env = np.exp(-32.0 * seg)
            y_skank[i0:i1] += (0.28 * env * (np.sin(2.0 * np.pi * 740.0 * seg) + np.sin(2.0 * np.pi * 1108.7 * seg))).astype(np.float32)

    mask_4_4, wins_4_4 = gc.detect_backbeat_skank_mask(y_skank, beat_times, sr=sr, beats_per_bar=4)
    assert wins_4_4 >= 2
    assert bool(mask_4_4[int(gc.librosa.time_to_frames(float(beat_times[9]), sr=sr, hop_length=gc.HOP_LENGTH))]) is True

    # Must not fire on 3/4 waltz meter
    _, wins_3_4 = gc.detect_backbeat_skank_mask(y_skank, beat_times, sr=sr, beats_per_bar=3)
    assert wins_3_4 == 0

    # Protection 2: polyphonic skank survives continuous vocal masking while non-skank soft bleed is pruned
    v_contour = [{"start_sec": 3.0, "end_sec": 12.0, "confidence": 0.95, "pitch": 67}]
    cands = [
        {
            "ev_idx": 0,
            "start_sec": 4.5,
            "end_sec": 4.62,
            "pitch": 67,
            "amp": 0.5,
            "onset_flux": 0.1,
            "section_median_flux": 1.0,
            "is_backbeat_skank": True,
            "has_polyphonic_chord": True,
            "fresh_transient_ratio": 2.0,
        },
        {
            "ev_idx": 0,
            "start_sec": 4.5,
            "end_sec": 4.62,
            "pitch": 71,
            "amp": 0.45,
            "onset_flux": 0.1,
            "section_median_flux": 1.0,
            "is_backbeat_skank": True,
            "has_polyphonic_chord": True,
            "fresh_transient_ratio": 2.0,
        },
        {
            "ev_idx": 1,
            "start_sec": 5.0,
            "end_sec": 5.12,
            "pitch": 67,
            "amp": 0.4,
            "onset_flux": 0.1,
            "section_median_flux": 1.0,
            "is_backbeat_skank": False,
            "has_polyphonic_chord": False,
            "fresh_transient_ratio": 1.0,
        },
    ]
    kept, pruned_cnt = gc.mask_vocal_guitar_bleed(cands, vocal_contour=v_contour)
    assert pruned_cnt == 1
    assert len(kept) == 2 and all(k["ev_idx"] == 0 for k in kept)

    # Protection 3: Beat 2 & 4 rapid-decay dyads (rel_offset <= 5) stay 2-note chords instead of collapsing
    skank_evs = [
        {"tick": 3840 + 480 * k, "tick_raw": float(3840 + 480 * k), "pitches": [60, 64], "raw_dur": 60, "rel_offset": 3, "strength": 1.0, "attack_rms": 0.5, "is_backbeat_skank": True}
        for k in range(0, 12, 2)  # Beats 2 & 4 (spaced >= 960t >= GRID_4TH)
    ]
    _, _, _, sk_stats = gc.build_guitar_5lane_track(
        skank_evs,
        beat_ticks=beat_ticks,
        global_bpm=bpm,
        tk=1,
        ch=1,
        auto_polish=False,
    )
    assert sk_stats["chords"] >= 5 and sk_stats["collapsed_chords"] == 0

    # Non-skank rel_offset=3 short chords still collapse normally
    non_skank_evs = [
        {"tick": 3840 + 480 * k, "tick_raw": float(3840 + 480 * k), "pitches": [60, 64], "raw_dur": 60, "rel_offset": 3, "strength": 1.0, "attack_rms": 0.5, "is_backbeat_skank": False}
        for k in range(0, 12, 2)
    ]
    _, _, _, nsk_stats = gc.build_guitar_5lane_track(
        non_skank_evs,
        beat_ticks=beat_ticks,
        global_bpm=bpm,
        tk=1,
        ch=1,
        auto_polish=False,
    )
    assert nsk_stats["collapsed_chords"] == 6


def test_v601_stereo_rhythm_wall_inversion_picks_brighter_lead_side(tmp_path: Path) -> None:
    """Verify loud dark Left rhythm bricks flip to the quieter, brighter, melodically moving Right lead."""
    sr = gc.CQT_SR
    dur = 26.0
    t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)

    # Dark percussive rhythm chugs biased Left (`~349/523 Hz` sharp strums -> high oenv contrast & higher RMS)
    y_rhythm = np.zeros_like(t)
    for t0 in np.arange(0.15, dur - 0.3, 0.20):
        i0 = int(t0 * sr)
        i1 = min(len(t), i0 + int(0.07 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        y_rhythm[i0:i1] += (
            0.38 * np.exp(-28.0 * seg) * (np.sin(2.0 * np.pi * 349.23 * seg) + 0.65 * np.sin(2.0 * np.pi * 523.25 * seg))
        ).astype(np.float32)

    # Quieter, brighter, sustained moving melody biased Right (`784 -> 1046 -> 1318 -> 1568 -> 1975 Hz`)
    y_lead = np.zeros_like(t)
    lead_freqs = [783.99, 1046.50, 1318.51, 1567.98, 1975.53]
    for idx, t0 in enumerate(np.arange(0.20, dur - 0.5, 0.35)):
        i0 = int(t0 * sr)
        i1 = min(len(t), i0 + int(0.32 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        f = lead_freqs[idx % len(lead_freqs)]
        y_lead[i0:i1] += (
            0.12 * np.exp(-2.5 * seg) * (np.sin(2.0 * np.pi * f * seg) + 0.55 * np.sin(2.0 * np.pi * 2.0 * f * seg))
        ).astype(np.float32)

    L = (1.00 * y_rhythm + 0.15 * y_lead).astype(np.float32)
    R = (0.58 * y_rhythm + 0.72 * y_lead).astype(np.float32)
    wav_inv = tmp_path / "rhythm_wall_left_lead_right.wav"
    sf.write(str(wav_inv), np.column_stack([L, R]), sr, subtype="PCM_16")

    _, _, stats_auto = gc.build_stereo_spotlight_guitar_signal(str(wav_inv), sr=sr, guitar_voice="auto")
    assert stats_auto["is_stereo_split"] is True
    assert stats_auto["panned_lead_isolated"] is True
    assert stats_auto["lead_side"] == "Right"


def test_v601_ai_advisor_vetoes_guitar_band_no_keys_when_other_or_piano_active() -> None:
    """Verify `guitar_band_no_keys` downgrades to `full_band` when `other`/`piano` stems carry active audio."""
    res_active = adv_schema.sanitize_and_veto_advice(
        {"hints": {"profile": "guitar_band_no_keys", "keys": False}, "confidence": 0.92},
        stem_fp={
            "stem_dir_exists": True,
            "piano_rms": 0.010,
            "other_rms": 0.021,
            "is_ghost_piano": False,
            "transkun_piano_notes": 19,
            "piano_active_bar_ratio": 0.08,
        },
    )
    assert res_active["chart_hints"]["profile"] == "full_band"
    assert res_active["chart_hints"]["keys"] is False
    assert "guitar_merge_other" not in res_active["chart_hints"]

    # True zero-keys band keeps guitar_band_no_keys intact
    res_pure = adv_schema.sanitize_and_veto_advice(
        {"hints": {"profile": "guitar_band_no_keys", "keys": False}, "confidence": 0.92},
        stem_fp={
            "stem_dir_exists": True,
            "piano_rms": 0.001,
            "other_rms": 0.002,
            "is_ghost_piano": True,
        },
    )
    assert res_pure["chart_hints"]["profile"] == "guitar_band_no_keys"


def test_v601_full_band_low_register_walking_bass_fallback(tmp_path: Path) -> None:
    """Verify 45-240 Hz walking-bass extraction recovers 4-note quarter-note ascending runs under loud upper guitar."""
    sr = gc.CQT_SR
    bpm = 120.0
    beat_times = np.arange(0, 41, dtype=np.float64) * (60.0 / bpm)  # 10 bars
    beat_ticks = np.arange(0, 41, dtype=np.int64) * 480
    n_samp = int(21.0 * sr)
    y_gtr = np.zeros(n_samp, dtype=np.float32)

    # Walking bass C2 (65.41 Hz) -> E2 (82.41 Hz) -> G2 (98.00 Hz) -> A2 (110.00 Hz) on beats 8..39 (4.0s..19.5s)
    walk_hz = [65.41, 82.41, 98.00, 110.00]
    for bi in range(8, 40):
        t0 = float(beat_times[bi])
        i0 = int(t0 * sr)
        i1 = min(n_samp, i0 + int(0.42 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        f_b = walk_hz[(bi - 8) % 4]
        y_gtr[i0:i1] += (
            0.22 * np.exp(-2.8 * seg) * (np.sin(2.0 * np.pi * f_b * seg) + 0.55 * np.sin(2.0 * np.pi * 2.0 * f_b * seg))
        ).astype(np.float32)
        # Competing loud upper guitar double-stops (E5 + G#5 = 659 / 830 Hz)
        y_gtr[i0:i1] += (
            0.30 * np.exp(-7.0 * seg) * (np.sin(2.0 * np.pi * 659.25 * seg) + np.sin(2.0 * np.pi * 830.61 * seg))
        ).astype(np.float32)

    gtr_wav = tmp_path / "guitar_walk.wav"
    mix_wav = tmp_path / "mix_walk.wav"
    bass_wav = tmp_path / "bass_silent.wav"
    sf.write(str(gtr_wav), y_gtr, sr, subtype="PCM_16")
    sf.write(str(mix_wav), y_gtr, sr, subtype="PCM_16")
    sf.write(str(bass_wav), np.zeros(n_samp, dtype=np.float32), sr, subtype="PCM_16")

    low_evs, _, stats = bc.extract_full_band_low_register_bass(
        guitar_wav=str(gtr_wav),
        bass_wav=str(bass_wav),
        mix_wav=str(mix_wav),
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )
    active_ticks = [int(beat_ticks[bi]) for bi in range(8, 40)]
    hit_ticks = {int(ev["tick"]) for ev in low_evs}
    beat_hits = sum(1 for tk in active_ticks if any(abs(tk - ht) <= 120 for ht in hit_ticks))
    assert beat_hits >= int(0.75 * len(active_ticks))
    # Verify ascending walking bass pitches stay in authentic bass range (MIDI 34..50)
    pitches = [int(ev["pitches"][0]) for ev in low_evs]
    assert all(34 <= p <= 52 for p in pitches)
    assert max(pitches) - min(pitches) >= 7


def test_v601_bass_silence_clamp_and_pocket_cap(tmp_path: Path) -> None:
    """Verify bass sustains never stretch across multi-second silence gaps."""
    sr = gc.CQT_SR
    bpm = 120.0
    beat_times = np.arange(0, 33, dtype=np.float64) * (60.0 / bpm)  # 16s
    beat_ticks = np.arange(0, 33, dtype=np.int64) * 480
    n_samp = int(17.0 * sr)
    y_bass = np.zeros(n_samp, dtype=np.float32)

    # Active bass groove 4.0s..6.5s (beats 8..13), silent 7.0s..12.0s, active again 12.0s..15.0s
    active_times = [4.0, 4.5, 5.0, 5.5, 6.0, 12.0, 12.5, 13.0, 13.5, 14.0]
    for ts in active_times:
        i0 = int(ts * sr)
        i1 = min(n_samp, i0 + int(0.32 * sr))
        seg = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        y_bass[i0:i1] += (
            0.25 * np.exp(-5.0 * seg) * (np.sin(2.0 * np.pi * 82.41 * seg) + 0.50 * np.sin(2.0 * np.pi * 164.81 * seg))
        ).astype(np.float32)

    b_wav = tmp_path / "bass_gap.wav"
    m_wav = tmp_path / "mix_gap.wav"
    sf.write(str(b_wav), y_bass, sr, subtype="PCM_16")
    sf.write(str(m_wav), y_bass, sr, subtype="PCM_16")

    evs = bc.extract_bass_f0_notes(
        wav_path=str(b_wav),
        mix_wav=str(m_wav),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )
    pre_gap = [ev for ev in evs if int(ev["tick"]) <= 6000]
    assert pre_gap
    assert max(int(ev["raw_dur"]) for ev in pre_gap) <= 960

    # Also verify pocket subdivision clamps raw_dur / span_end cleanly at silence
    rms_sub = gc.librosa.feature.rms(y=y_bass, hop_length=gc.HOP_LENGTH)[0]
    oversized = [{"tick": 5760, "pitches": [40], "raw_dur": 5760, "attack_rms": 0.25, "sub_rms": 0.25, "sub_180_rms": 0.25}]
    out_pk, _ = bc.apply_bass_pocket_and_crescendo_subdivision(
        oversized,
        rms_sub=rms_sub,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        rms_sub_180_raw=rms_sub,
    )
    assert all(int(ev["tick"]) < 6960 for ev in out_pk)


def test_v601_isolated_lead_arpeggio_rescue_preserves_true_sustains() -> None:
    """Verify _rescue_isolated_lead_sustain_pitch_changes splits arpeggios without breaking held single-pitch sustains."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    n_samp = int(10.0 * sr)
    t = np.arange(n_samp, dtype=np.float32) / float(sr)
    y = np.zeros(n_samp, dtype=np.float32)

    # Phrase A (3.8s..6.0s): steady single held B3 (246.94 Hz) sustain (like 0:48 control)
    i0 = int(3.8 * sr)
    i1 = int(6.0 * sr)
    seg_a = t[: i1 - i0]
    y[i0:i1] += (0.25 * np.exp(-0.6 * seg_a) * (np.sin(2.0 * np.pi * 246.94 * seg_a) + 0.4 * np.sin(2.0 * np.pi * 493.88 * seg_a))).astype(np.float32)

    # Phrase B (6.8s..8.8s): 4-note reverberant arpeggio (E4 -> G4 -> B4 -> D5) with only E4 seeded
    arp_notes = [(6.8, 329.63), (7.15, 392.00), (7.50, 493.88), (7.85, 587.33)]
    for t_a, f_a in arp_notes:
        a0 = int(t_a * sr)
        a1 = min(n_samp, a0 + int(0.85 * sr))
        seg_b = np.arange(a1 - a0, dtype=np.float32) / float(sr)
        y[a0:a1] += (0.22 * np.exp(-3.5 * seg_b) * (np.sin(2.0 * np.pi * f_a * seg_b) + 0.35 * np.sin(2.0 * np.pi * 2.0 * f_a * seg_b))).astype(np.float32)

    y_norm = gc.librosa.util.normalize(y)
    cqt_mag = np.abs(
        gc.librosa.cqt(y=y_norm, sr=sr, hop_length=hop, fmin=float(gc.librosa.midi_to_hz(36)), n_bins=53)
    )
    rms = gc.librosa.feature.rms(y=y_norm, hop_length=hop)[0]
    oenv = gc.librosa.onset.onset_strength(y=y_norm, sr=sr, hop_length=hop)

    seed = np.array(
        [
            int(gc.librosa.time_to_frames(3.8, sr=sr, hop_length=hop)),
            int(gc.librosa.time_to_frames(6.8, sr=sr, hop_length=hop)),
            int(gc.librosa.time_to_frames(8.6, sr=sr, hop_length=hop)),
        ],
        dtype=np.int64,
    )
    merged, stats = gc._rescue_isolated_lead_sustain_pitch_changes(
        onset_frames=seed,
        onset_env=oenv,
        rms=rms,
        cqt_mag=cqt_mag,
        mix_rms=rms,
        mix_floor=0.01,
        stem_floor=0.01,
        midi_min=36,
        sr=sr,
        hop_length=hop,
    )
    merged_secs = [float(gc.librosa.frames_to_time(int(f), sr=sr, hop_length=hop)) for f in merged]
    splits_in_hold = [s for s in merged_secs if 4.0 <= s <= 6.2]
    rescued_in_arp = [s for s in merged_secs if 7.0 <= s <= 8.2]
    assert len(splits_in_hold) == 0
    assert stats["rescued_onsets"] >= 2 and len(rescued_in_arp) >= 2


def test_v601_ergonomic_fast_transition_guardrail_and_no_forced_strum_jumps() -> None:
    """Verify fast (<=120t, <105ms) jumps clamp to <=2 lanes without Force Strums and tail chatter is thinned."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    bpm = 167.0
    beat_ticks = np.arange(0, 33, dtype=np.int64) * 480

    # Synthetic 167 BPM fast surf passage:
    # - Sharp wide 120t pitch jumps (48 -> 76 -> 45 -> 79) with high attack_rms spike (2.0x)
    # - Followed by a weak low-RMS sustain-tail same-lane 120t burst (attack_rms=0.08 vs 0.60 median)
    events = [
        {"tick": 3840, "raw_dur": 120, "pitches": [48], "attack_rms": 0.55, "local_bpm": bpm, "has_sharp_flux": True},
        {"tick": 3960, "raw_dur": 120, "pitches": [76], "attack_rms": 1.15, "local_bpm": bpm, "has_sharp_flux": True},
        {"tick": 4080, "raw_dur": 120, "pitches": [45], "attack_rms": 0.65, "local_bpm": bpm, "has_sharp_flux": True},
        {"tick": 4200, "raw_dur": 120, "pitches": [79], "attack_rms": 1.25, "local_bpm": bpm, "has_sharp_flux": True},
        {"tick": 4320, "raw_dur": 120, "pitches": [52], "attack_rms": 0.60, "local_bpm": bpm, "has_sharp_flux": True},
        {"tick": 4440, "raw_dur": 120, "pitches": [77], "attack_rms": 1.10, "local_bpm": bpm, "has_sharp_flux": True},
        # Strong sustain entry + fading weak tail chatter on identical MIDI pitch 62
        {"tick": 5760, "raw_dur": 240, "pitches": [62], "attack_rms": 0.70, "local_bpm": bpm},
        {"tick": 6000, "raw_dur": 120, "pitches": [62], "attack_rms": 0.08, "local_bpm": bpm},
        {"tick": 6120, "raw_dur": 120, "pitches": [62], "attack_rms": 0.07, "local_bpm": bpm},
        {"tick": 6240, "raw_dur": 120, "pitches": [62], "attack_rms": 0.06, "local_bpm": bpm},
        {"tick": 6360, "raw_dur": 120, "pitches": [62], "attack_rms": 0.05, "local_bpm": bpm},
    ]

    note_evs, resolved_evs, _, _ = gc.build_guitar_5lane_track(
        events,
        beat_ticks=beat_ticks,
        global_bpm=bpm,
        tk=1,
        ch=1,
        auto_polish=True,
    )

    exp_gems_by_t: dict[int, list[int]] = {}
    force_strums: set[int] = set()
    for ev in note_evs:
        if not isinstance(ev, gc.NoteEvent):
            continue
        p = int(ev.n)
        t_ev = int(ev.t)
        if 96 <= p <= 100:
            exp_gems_by_t.setdefault(t_ev, []).append(p - 96)
        elif p == 102:
            force_strums.add(t_ev)

    ticks_sorted = sorted(exp_gems_by_t.keys())
    for idx in range(1, len(ticks_sorted)):
        t_cur = ticks_sorted[idx]
        t_prv = ticks_sorted[idx - 1]
        l_cur = exp_gems_by_t[t_cur]
        l_prv = exp_gems_by_t[t_prv]
        if len(l_cur) == 1 and len(l_prv) == 1 and (t_cur - t_prv) <= 120:
            jump = abs(l_cur[0] - l_prv[0])
            assert jump <= 2
            if jump >= 2:
                assert t_cur not in force_strums

    # Ensure weak 120t tail chatter (>= 6000t) was thinned
    tail_ticks = [t_ev for t_ev in ticks_sorted if t_ev >= 6000]
    consec_fast_tail = sum(
        1 for i in range(1, len(tail_ticks)) if (tail_ticks[i] - tail_ticks[i - 1]) <= 120
    )
    assert consec_fast_tail == 0

    # Verify _rescue_isolated_lead_sustain_pitch_changes skips fading low-RMS sustain tails
    n_samp = int(8.0 * sr)
    t_arr = np.arange(n_samp, dtype=np.float32) / float(sr)
    y_tail = np.zeros(n_samp, dtype=np.float32)
    # Loud onset 3.8..4.5s, weak ghost pitch change at 5.2s (< 32% median active RMS)
    i0, i1 = int(3.8 * sr), int(4.6 * sr)
    y_tail[i0:i1] = (0.65 * np.sin(2.0 * np.pi * 329.63 * t_arr[: i1 - i0])).astype(np.float32)
    g0, g1 = int(5.1 * sr), int(5.5 * sr)
    y_tail[g0:g1] = (0.045 * np.sin(2.0 * np.pi * 587.33 * t_arr[: g1 - g0])).astype(np.float32)
    cqt_t = np.abs(gc.librosa.cqt(y=y_tail, sr=sr, hop_length=hop, fmin=float(gc.librosa.midi_to_hz(36)), n_bins=53))
    rms_t = gc.librosa.feature.rms(y=y_tail, hop_length=hop)[0]
    oenv_t = gc.librosa.onset.onset_strength(y=y_tail, sr=sr, hop_length=hop)
    seed_t = np.array(
        [
            int(gc.librosa.time_to_frames(3.8, sr=sr, hop_length=hop)),
            int(gc.librosa.time_to_frames(6.2, sr=sr, hop_length=hop)),
        ],
        dtype=np.int64,
    )
    _, tail_stats = gc._rescue_isolated_lead_sustain_pitch_changes(
        onset_frames=seed_t,
        onset_env=oenv_t,
        rms=rms_t,
        cqt_mag=cqt_t,
        mix_rms=rms_t,
        mix_floor=0.005,
        stem_floor=0.005,
        midi_min=36,
        sr=sr,
        hop_length=hop,
    )
    assert tail_stats["rescued_onsets"] == 0


def test_v601_split_stereo_stems_job_hint_and_cli_flag() -> None:
    """Verify `split_stereo_stems` round-trips cleanly via SongChartJob, chart_hints, and CLI parsers."""
    job = crp.SongChartJob.from_chart_hints(
        "Sleigh Ride (1965)",
        {"split_stereo_stems": True, "guitar_voice": "right", "keys": False, "vocals": False},
    )
    assert job.split_stereo_stems is True
    assert job.to_dict()["split_stereo_stems"] is True
    assert job.to_chart_hints_entry()["split_stereo_stems"] is True

    cli = _load_7br_cli()
    ns = cli.build_parser().parse_args(["chart", "Sleigh Ride (1965)", "--split-stereo-stems"])
    assert ns.split_stereo_stems is True


def test_v601_sparse_mono_htdemucs_bass_triggers_full_band_fallback() -> None:
    """Verify weak mono-Demucs bleed-only bass (<0.015 RMS, <=30% guitar RMS) triggers FullBandBassFallback."""
    assert gb._should_allow_full_band_sparse_bass_fallback(
        raw_bass_stem_count=46,
        cur_bass_count=76,
        guitar_playable_gems=638,
        routing={"drums_enabled": True},
        active_insts=["guitar", "bass", "drums"],
        bass_rms=0.0091,
        guitar_rms=0.0469,
    ) is True
    assert gb._should_allow_full_band_sparse_bass_fallback(
        raw_bass_stem_count=46,
        cur_bass_count=76,
        guitar_playable_gems=638,
        routing={"drums_enabled": True},
        active_insts=["guitar", "bass", "drums"],
        bass_rms=0.0242,
        guitar_rms=0.0442,
    ) is False
    assert gb._should_allow_full_band_sparse_bass_fallback(
        raw_bass_stem_count=46,
        cur_bass_count=200,
        guitar_playable_gems=638,
        routing={"drums_enabled": True},
        active_insts=["guitar", "bass", "drums"],
        bass_rms=0.0091,
        guitar_rms=0.0469,
    ) is False
    assert gb._should_allow_full_band_sparse_bass_fallback(
        raw_bass_stem_count=46,
        cur_bass_count=76,
        guitar_playable_gems=638,
        routing={"drums_enabled": True},
        active_insts=["guitar", "bass", "drums"],
        bass_rms=None,
        guitar_rms=None,
    ) is False
