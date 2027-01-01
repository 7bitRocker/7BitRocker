"""v8.0.0 unit tests for DeFormer Smart Guitar Handoff, stem guards, keys cache guard, and live vocal banter filter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

import bass_charter as bc
import guitar_charter as gc
import keys_and_synths as ks
import vocals_and_harmonies as vh


def _make_plucked_burst(n_samples: int, sr: int, freq: float, hits_per_sec: float, amp: float) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    sig = np.zeros(n_samples, dtype=np.float32)
    step = max(1, int(round(sr / max(0.5, hits_per_sec))))
    decay = np.exp(-np.arange(step, dtype=np.float32) / (0.06 * sr))
    for i0 in range(0, n_samples, step):
        i1 = min(n_samples, i0 + step)
        k = i1 - i0
        sig[i0:i1] += amp * np.sin(2.0 * np.pi * freq * t[i0:i1]) * decay[:k]
    return np.column_stack([sig, sig]).astype(np.float32)


def _make_flat_drone(n_samples: int, sr: int, freq: float, amp: float) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return np.column_stack([sig, sig]).astype(np.float32)


def test_deformer_smart_handoff_acoustic_backbone_skips_drone_takes_outro(tmp_path: Path) -> None:
    """Acoustic-dominant song keeps active acoustic over a flat E-bow drone, hands off on true outro dropout."""
    sr = 22050
    bar_sec = 2.0
    n_bars = 10
    n_samp = int(n_bars * bar_sec * sr)
    beat_times = np.arange(0, n_bars * 4 + 1, dtype=np.float64) * (bar_sec / 4.0)

    # Acoustic plays steady strums on Bars 1..8 (indices 0..7), drops silent on Bars 9..10 (indices 8..9)
    ac = np.zeros((n_samp, 2), dtype=np.float32)
    b8_end = int(8 * bar_sec * sr)
    ac[:b8_end] = _make_plucked_burst(b8_end, sr, 220.0, hits_per_sec=4.0, amp=0.14)

    # Electric has a flat ambient drone on Bars 4..5 (indices 3..4) AND rings loud on Outro Bars 9..10 (indices 8..9)
    eg = np.zeros((n_samp, 2), dtype=np.float32)
    s3, s5 = int(3 * bar_sec * sr), int(5 * bar_sec * sr)
    eg[s3:s5] = _make_flat_drone(s5 - s3, sr, 493.88, amp=0.045)
    eg[b8_end:] = _make_flat_drone(n_samp - b8_end, sr, 246.94, amp=0.055)

    sf.write(str(tmp_path / "ac_guitar.wav"), ac, sr)
    sf.write(str(tmp_path / "e_guitar.wav"), eg, sr)
    sf.write(str(tmp_path / "guitar.wav"), np.clip(ac + eg, -1.0, 1.0), sr)

    out_wav = tmp_path / "_deformer_smart_guitar.wav"
    info = gc.build_deformer_smart_guitar_handoff_wav(str(tmp_path), beat_times, str(out_wav), beats_per_bar=4)
    assert info["applied"] is True
    assert info["mode"] == "ac_backbone"
    # Bars 4..5 drone must NOT hijack active acoustic strumming; Bars 9..10 dropout MUST hand off
    assert (4, 5) not in info["spans"]
    assert any(a <= 9 and b >= 10 for a, b in info["spans"])
    assert out_wav.is_file()


def test_deformer_smart_handoff_electric_backbone_switches_on_4bar_acoustic_verse(tmp_path: Path) -> None:
    """Electric-dominant / balanced song switches to ac_guitar on >=4-bar acoustic-led verses."""
    sr = 22050
    bar_sec = 1.6
    n_bars = 12
    n_samp = int(n_bars * bar_sec * sr)
    beat_times = np.arange(0, n_bars * 4 + 1, dtype=np.float64) * (bar_sec / 4.0)

    eg = _make_plucked_burst(n_samp, sr, 330.0, hits_per_sec=4.0, amp=0.16)
    ac = _make_plucked_burst(n_samp, sr, 196.0, hits_per_sec=4.0, amp=0.06)
    # Bars 5..8 (indices 4..7): electric drops back, acoustic takes lead
    s4, s8 = int(4 * bar_sec * sr), int(8 * bar_sec * sr)
    eg[s4:s8] *= 0.20
    ac[s4:s8] *= 3.0

    sf.write(str(tmp_path / "ac_guitar.wav"), np.clip(ac, -1.0, 1.0), sr)
    sf.write(str(tmp_path / "e_guitar.wav"), np.clip(eg, -1.0, 1.0), sr)
    sf.write(str(tmp_path / "guitar.wav"), np.clip(ac + eg, -1.0, 1.0), sr)

    out_wav = tmp_path / "_deformer_smart_guitar.wav"
    info = gc.build_deformer_smart_guitar_handoff_wav(str(tmp_path), beat_times, str(out_wav), beats_per_bar=4)
    assert info["applied"] is True
    assert info["mode"] == "e_backbone"
    assert (5, 8) in info["spans"]


def test_resolve_deformer_guitar_pair_mode_acoustic_only_fallback(tmp_path: Path) -> None:
    """Bright vintage guitar routed into ac_guitar (ra >= 3x re) triggers ac_only fallback in dual mode."""
    sr = 22050
    n_samp = 4 * sr
    ac = _make_plucked_burst(n_samp, sr, 220.0, hits_per_sec=4.0, amp=0.18)
    eg = _make_plucked_burst(n_samp, sr, 440.0, hits_per_sec=2.0, amp=0.025)  # rms ~ 0.007 vs ac ~ 0.05
    sf.write(str(tmp_path / "ac_guitar.wav"), ac, sr)
    sf.write(str(tmp_path / "e_guitar.wav"), eg, sr)

    info = gc.resolve_deformer_guitar_pair_mode(str(tmp_path))
    assert info["available"] is True
    assert info["ac_only"] is True
    assert info["no_guitar"] is False


def test_deformer_keys_guard_bypasses_stale_transkun_cache_when_synth_dominates(tmp_path: Path) -> None:
    """When DeFormer keys_synth.wav dominates near-silent piano_acoustic.wav, stale _transkun_piano.mid is bypassed."""
    sr = 22050
    n_samp = 3 * sr
    pa = _make_flat_drone(n_samp, sr, 261.63, amp=0.001)
    k_syn = _make_flat_drone(n_samp, sr, 523.25, amp=0.045)
    sf.write(str(tmp_path / "piano_acoustic.wav"), pa, sr)
    sf.write(str(tmp_path / "keys_synth.wav"), k_syn, sr)
    sf.write(str(tmp_path / "piano.wav"), np.clip(pa + k_syn, -1.0, 1.0), sr)
    # Plant a fake stale local _transkun_piano.mid
    (tmp_path / "_transkun_piano.mid").write_bytes(b"MThd" + b"\x00" * 120)

    discovered = ks._discover_transkun_midi_path(piano_wav=str(tmp_path / "piano.wav"))
    assert discovered is None


def test_live_banter_guard_strips_stage_banter_and_post_song_crowd_tail(tmp_path: Path) -> None:
    """Intro/outro stage banter and post-song crowd tail are pruned while studio lines & a cappella stay intact."""
    sr = 11025
    dur_sec = 45.0
    n_samp = int(dur_sec * sr)
    # Acoustic guitar plays 3s..32s, silent 0..3s and 32..45s
    ac = np.zeros((n_samp, 2), dtype=np.float32)
    ac[3 * sr : 32 * sr] = _make_plucked_burst(29 * sr, sr, 220.0, hits_per_sec=3.0, amp=0.14)
    # Live crowd applause roars 33..45s
    rng = np.random.default_rng(7)
    sfx = np.zeros((n_samp, 2), dtype=np.float32)
    sfx[33 * sr :] = (0.06 * rng.standard_normal((12 * sr, 2))).astype(np.float32)

    sf.write(str(tmp_path / "guitar.wav"), ac, sr)
    sf.write(str(tmp_path / "sfx.wav"), sfx, sr)

    lrc_lines = [
        (0.2, 2.5, "Here's a song about feeling bad and feeling better", ""),
        (10.0, None, "I heard about the trip", ""),
        (14.0, None, "I heard about your souvenirs", ""),
        (18.0, None, "Well don't you see that the charade is over", ""),
        (22.0, None, "And all the best deceptions go to you", ""),
        (26.0, None, "You're calling too late", ""),
        (35.0, None, "You're calling too late", ""),  # post-song crowd-only singalong under roaring sfx!
        (40.0, None, "So you guys sound good", ""),
        (42.5, None, "Don't be shy", ""),
    ]
    kept_lrc, _, pruned = vh.filter_live_stage_banter_and_crowd_lines(lrc_lines, [], stem_dir=str(tmp_path))
    kept_texts = [x[2] for x in kept_lrc]
    assert "Here's a song about feeling bad and feeling better" not in kept_texts
    assert "So you guys sound good" not in kept_texts
    assert "Don't be shy" not in kept_texts
    assert len([t for t in kept_texts if t == "You're calling too late"]) == 1
    assert "I heard about the trip" in kept_texts
    assert len(pruned) == 4

    # Studio a cappella (no instrumental stems): normal lyrics must NEVER be pruned
    acapella_dir = tmp_path / "acapella"
    acapella_dir.mkdir()
    studio_lines = [
        (1.0, None, "First sung line", ""),
        (4.0, None, "Second sung line", ""),
        (7.0, None, "Third sung line", ""),
        (10.0, None, "Fourth sung line", ""),
        (13.0, None, "Fifth sung line", ""),
        (16.0, None, "Final chorus line", ""),
    ]
    kept_ac, _, pruned_ac = vh.filter_live_stage_banter_and_crowd_lines(studio_lines, [], stem_dir=str(acapella_dir))
    assert len(kept_ac) == len(studio_lines)
    assert pruned_ac == []


def test_rhythm_split_ignores_deformer_sfx_other_stem(tmp_path: Path) -> None:
    """DeFormer stem dirs with sfx.wav/ac_guitar.wav must not blend crowd applause from other.wav into guitar."""
    sr = 22050
    dur = 8.0
    n = int(dur * sr)
    # Guitar plays 0..4s, silent 4..8s; other.wav (crowd/wind) roars 4..8s
    ac = np.zeros(n, dtype=np.float32)
    ac[: 4 * sr] = _make_plucked_burst(4 * sr, sr, 220.0, hits_per_sec=3.0, amp=0.14)[:, 0]
    other = np.zeros(n, dtype=np.float32)
    other[4 * sr :] = _make_plucked_burst(4 * sr, sr, 440.0, hits_per_sec=4.0, amp=0.22)[:, 0]
    mix = np.clip(ac + other, -1.0, 1.0)

    sf.write(str(tmp_path / "guitar.wav"), ac, sr)
    sf.write(str(tmp_path / "ac_guitar.wav"), ac, sr)
    sf.write(str(tmp_path / "sfx.wav"), other, sr)
    sf.write(str(tmp_path / "other.wav"), other, sr)
    sf.write(str(tmp_path / "mix.wav"), mix, sr)

    bt = np.arange(0, 17, dtype=np.float64) * 0.5
    btk = np.arange(0, 17, dtype=np.int64) * 480
    upper, lower, _, _ = bc.extract_dual_guitar_rhythm_split(
        guitar_wav=str(tmp_path / "guitar.wav"),
        other_wav=str(tmp_path / "other.wav"),
        mix_wav=str(tmp_path / "mix.wav"),
        beat_times=bt,
        beat_ticks=btk,
    )
    # Zero events should be emitted in the 4..8s silence tail (tick >= 3840)
    assert all(int(ev["tick"]) < 3840 for ev in upper)
    assert all(int(ev["tick"]) < 3840 for ev in lower)


def test_smart_handoff_never_bridges_onto_silent_bar_and_rescues_short_silent_backbone_intro(
    tmp_path: Path,
) -> None:
    """Regression (G1): 1-bar gap bridge must not mute an electric-only bar, 2-bar silent-electric intro is rescued, and outro tail is preserved."""
    sr = 22050
    bar_sec = 1.6
    n_bars = 16
    tail_samp = int(0.8 * sr)  # trailing half-bar outro past final barline
    n_samp = int(n_bars * bar_sec * sr) + tail_samp
    beat_times = np.arange(0, n_bars * 4 + 1, dtype=np.float64) * (bar_sec / 4.0)

    eg = _make_plucked_burst(n_samp, sr, 330.0, hits_per_sec=4.0, amp=0.24)
    ac = np.zeros((n_samp, 2), dtype=np.float32)

    # Bars 1..2 (indices 0..1): electric silent, acoustic fingerpicked intro (< 4 bars!)
    b2_end = int(2 * bar_sec * sr)
    eg[:b2_end] = 0.0
    ac[:b2_end] = _make_plucked_burst(b2_end, sr, 220.0, hits_per_sec=4.0, amp=0.07)

    # Bars 4..5 and 7..8 (indices 3..4 and 6..7): acoustic loud, while Bar 6 (index 5) is ELECTRIC-ONLY (ac=0)!
    for idx_b in (3, 4, 6, 7):
        s0, s1 = int(idx_b * bar_sec * sr), int((idx_b + 1) * bar_sec * sr)
        ac[s0:s1] = _make_plucked_burst(s1 - s0, sr, 196.0, hits_per_sec=4.0, amp=0.16)
        eg[s0:s1] *= 0.25

    # Bar 16 (index 15) + trailing tail: acoustic outro while electric drops out
    s_last = int(15 * bar_sec * sr)
    eg[s_last:] = 0.0
    ac[s_last:] = _make_plucked_burst(n_samp - s_last, sr, 220.0, hits_per_sec=4.0, amp=0.10)

    sf.write(str(tmp_path / "ac_guitar.wav"), ac, sr)
    sf.write(str(tmp_path / "e_guitar.wav"), eg, sr)
    sf.write(str(tmp_path / "guitar.wav"), np.clip(ac + eg, -1.0, 1.0), sr)

    out_wav = tmp_path / "_deformer_smart_guitar.wav"
    info = gc.build_deformer_smart_guitar_handoff_wav(str(tmp_path), beat_times, str(out_wav), beats_per_bar=4)
    assert info["applied"] is True
    assert info["mode"] == "e_backbone"

    out_arr, _ = sf.read(str(out_wav), dtype="float32", always_2d=True)
    # 1. 2-bar silent-electric intro (Bars 1..2) must be rescued onto acoustic
    intro_rms = float(np.sqrt(np.mean(out_arr[int(0.2 * sr) : int(1.4 * bar_sec * sr)] ** 2)))
    assert intro_rms > 0.008
    # 2. Bar 6 (index 5) electric-only bar between two 2-bar acoustic spans must NOT be bridged/muted!
    b6_mid_0 = int(5.2 * bar_sec * sr)
    b6_mid_1 = int(5.8 * bar_sec * sr)
    b6_rms = float(np.sqrt(np.mean(out_arr[b6_mid_0:b6_mid_1] ** 2)))
    assert b6_rms > 0.025
    # 3. Trailing outro samples past final barline (bt[-1]) must stay on handoff acoustic, not snap to 0!
    tail_rms = float(np.sqrt(np.mean(out_arr[-tail_samp + int(0.1 * sr) :] ** 2)))
    assert tail_rms > 0.010


def test_piano_dominance_mask_two_frame_tail_and_sustain_floor_kwarg() -> None:
    """Regression (G5 & G6): 2-frame final window must not crash np.dot, and sustain_floor kwarg works."""
    sr = 22050
    hop = 512
    # 12 frames total with win_sec producing 10-frame windows -> final window has exactly 2 frames
    n_frames = 12
    win_sec = (10.0 * hop) / float(sr)
    n_samp = n_frames * hop
    t = np.arange(n_samp, dtype=np.float32) / float(sr)
    y_g = (0.02 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    y_p = (0.25 * np.sin(2.0 * np.pi * 523.25 * t) * (1.0 + 0.8 * np.sin(2.0 * np.pi * 8.0 * t))).astype(np.float32)

    mask, stats = gc.compute_piano_cross_bleed_dominance_mask(
        y_g, y_p, sr=sr, hop_length=hop, win_sec=win_sec, dominance_ratio=2.2
    )
    assert len(mask) > 0
    assert isinstance(stats["total_windows"], int)

    rms_env = np.array([0.05, 0.20, 0.14, 0.08, 0.04, 0.02], dtype=np.float32)
    pk, rel = gc.measure_rms_attack_and_release(rms_env, 0, 6, sustain_floor=0.09)
    assert pk >= 0.19
    assert 1 <= rel <= 6


def test_deformer_keys_guard_skips_live_transkun_cli_invocation(tmp_path: Path, monkeypatch) -> None:
    """Regression (G4): Synth-dominant DeFormer bypass must NOT invoke live transkun CLI even when installed."""
    sr = 22050
    n_samp = 3 * sr
    pa = _make_flat_drone(n_samp, sr, 261.63, amp=0.001)
    k_syn = _make_flat_drone(n_samp, sr, 523.25, amp=0.050)
    sf.write(str(tmp_path / "piano_acoustic.wav"), pa, sr)
    sf.write(str(tmp_path / "keys_synth.wav"), k_syn, sr)
    sf.write(str(tmp_path / "piano.wav"), np.clip(pa + k_syn, -1.0, 1.0), sr)

    called_cli = {"count": 0}

    def _fake_find_tk():
        called_cli["count"] += 1
        return ["transkun_mock_should_never_run"]

    monkeypatch.setattr(ks, "_find_transkun_cli", _fake_find_tk)
    evs, meta = ks.load_or_run_transkun_piano_midi(
        piano_wav=str(tmp_path / "piano.wav"),
        time_to_tick_fn=lambda s: int(s * 960),
        tick_to_bpm_fn=lambda _tk: 120.0,
        run_if_missing=True,
    )
    assert evs == []
    assert meta is None
    assert called_cli["count"] == 0


def test_ingest_deformer_pack_with_fold_keys_no_double_sum_and_excludes_sfx(tmp_path: Path) -> None:
    """Regression (C1): fold_keys_and_other_into_guitar=True on DeFormer 12-stem pack avoids double-summing and excludes sfx.wav."""
    import autocharter as ac

    raw_dir = tmp_path / "raw_df"
    out_dir = tmp_path / "stems_out"
    mix_wav = tmp_path / "mix.wav"
    raw_dir.mkdir()

    sr = 44100
    n = sr * 2
    eg = _make_flat_drone(n, sr, 330.0, amp=0.10)
    ag = _make_flat_drone(n, sr, 220.0, amp=0.10)
    pa = _make_flat_drone(n, sr, 440.0, amp=0.08)
    sfx_noise = _make_flat_drone(n, sr, 880.0, amp=0.25)
    zeros = np.zeros((n, 2), dtype=np.float32)

    sf.write(str(raw_dir / "drums.wav"), zeros, sr)
    sf.write(str(raw_dir / "bass.wav"), zeros, sr)
    sf.write(str(raw_dir / "vocals.wav"), zeros, sr)
    sf.write(str(raw_dir / "e_guitar.wav"), eg, sr)
    sf.write(str(raw_dir / "ac_guitar.wav"), ag, sr)
    sf.write(str(raw_dir / "guitar.wav"), eg + ag, sr)
    sf.write(str(raw_dir / "piano_acoustic.wav"), pa, sr)
    sf.write(str(raw_dir / "keys_synth.wav"), zeros, sr)
    sf.write(str(raw_dir / "piano.wav"), pa, sr)
    sf.write(str(raw_dir / "wind.wav"), zeros, sr)
    sf.write(str(raw_dir / "strings.wav"), zeros, sr)
    sf.write(str(raw_dir / "sfx.wav"), sfx_noise, sr)
    sf.write(str(raw_dir / "other.wav"), sfx_noise, sr)

    ac.ingest_multistem_folder(
        str(raw_dir), str(out_dir), str(mix_wav), fold_keys_and_other_into_guitar=True
    )
    # Granular DeFormer stems MUST still be preserved!
    assert (out_dir / "e_guitar.wav").is_file()
    assert (out_dir / "ac_guitar.wav").is_file()
    # guitar.wav must equal (eg + ag + pa), NOT double-summed 2*(eg+ag) and NOT containing 880 Hz sfx_noise!
    g_out, _ = sf.read(str(out_dir / "guitar.wav"), dtype="float32", always_2d=True)
    expected = eg + ag + pa
    diff_rms = float(np.sqrt(np.mean((g_out - expected) ** 2)))
    assert diff_rms < 1e-3


def test_remote_stemmer_env_override_and_bidirectional_modal_url(tmp_path: Path, monkeypatch) -> None:
    """Regression (C4): AUTOCHARTER_REMOTE_STEM_MODEL overrides settings.json, and Modal URLs rewrite symmetrically."""
    import json
    import autocharter as ac
    from desktop_app.src.seven_bit_rocker.backend.cloud_stem_client import (
        resolve_remote_endpoint_for_model as resolve_client_url,
    )
    from ensemble_routing.stem_router import resolve_remote_endpoint_for_model as resolve_router_url

    settings_p = tmp_path / "settings.json"
    settings_p.write_text(
        json.dumps(
            {
                "use_cloud_stem_endpoint": True,
                "cloud_stem_endpoint_url": "https://demo--7br-stem-separate.modal.run",
                "cloud_stem_auth_token": "wk-abc:ws-def",
                "cloud_stem_model": "bs_roformer_sw",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("AUTOCHARTER_REMOTE_STEM_URL", raising=False)
    monkeypatch.setenv("AUTOCHARTER_REMOTE_STEM_MODEL", "deformer_m")
    cfg = ac.resolve_configured_remote_gpu_stemmer(settings_path=str(settings_p))
    assert cfg is not None
    assert cfg["model"] == "deformer_m"

    for fn in (resolve_router_url, resolve_client_url):
        u_df = fn("demo--7br-stem-separate.modal.run", "deformer_m")
        assert u_df == "https://demo--7br-deformer-separate.modal.run"
        u_bsr = fn("https://demo--7br-deformer-separate.modal.run", "bs_roformer_sw")
        assert u_bsr == "https://demo--7br-stem-separate.modal.run"


def test_live_banter_guard_preserves_studio_good_night_and_trust_lrc(tmp_path: Path) -> None:
    """Regression (V1): Untimed studio lyrics ('Good night, little star') and trust_lrc lyrics are never deleted."""
    plain = [
        ("Twinkle twinkle little star", "", None),
        ("How I wonder what you are", "", None),
        ("Up above the world so high", "", None),
        ("Like a diamond in the sky", "", None),
        ("Don't be shy beneath the moon", "", None),
        ("Good night, little star", "", None),
    ]
    _, kept_plain, pruned = vh.filter_live_stage_banter_and_crowd_lines([], plain, stem_dir=None)
    assert len(kept_plain) == 6
    assert pruned == []

    # Even with a live banter phrase, trust_lrc must preserve 100% of lines
    lrc = [
        (0.5, 2.0, "Here's a song about stars", ""),
        (8.0, 11.0, "Ooh ahh la la", ""),
        (12.0, 15.0, "Good night everybody", ""),
    ]
    kept_trusted, _, pruned_trusted = vh.filter_live_stage_banter_and_crowd_lines(
        lrc, [], stem_dir=str(tmp_path), lyrics_guard="trust_lrc"
    )
    assert len(kept_trusted) == 3
    assert pruned_trusted == []


def test_drum_assist_pro_tom_spans_no_same_pitch_overlaps_and_2_4_meter_bounds(tmp_path: Path) -> None:
    """Regression (E1): Pro Tom span markers keep all covered gems as toms, fast rolls don't overlap, and 2/4 stays in-bar."""
    from pytakt import NoteEvent, Pitch
    from ensemble_routing.drum_assist import apply_group_play_drum_assist

    sr = 22050
    dur = 12.0
    y_drm = np.zeros(int(dur * sr), dtype=np.float32)
    y_mix = _make_plucked_burst(int(dur * sr), sr, 220.0, hits_per_sec=2.0, amp=0.12)[:, 0]
    mix_p = tmp_path / "mix.wav"
    sf.write(str(mix_p), y_mix, sr)

    # 2/4 meter: 2 beats per bar = 960 ticks/bar at 120 BPM (0.5s/beat)
    n_beats = 24
    bt = np.arange(n_beats + 1, dtype=np.float64) * 0.5
    btk = np.arange(n_beats + 1, dtype=np.int64) * 480

    # Place a real drum bar at Bar 6 (ticks 5760..6720) with:
    #   - 32nd-triplet snare roll at 5760, 5800, 5840 (40 ticks apart < 60!)
    #   - Multi-hit spanned Yellow Pro Tom marker (110) covering 6000 and 6120 (L=240)
    real_evs = [
        NoteEvent(t=5760, n=Pitch(97), L=30, v=96, tk=1, ch=10),
        NoteEvent(t=5800, n=Pitch(97), L=30, v=96, tk=1, ch=10),
        NoteEvent(t=5840, n=Pitch(97), L=30, v=96, tk=1, ch=10),
        NoteEvent(t=6000, n=Pitch(98), L=60, v=96, tk=1, ch=10),
        NoteEvent(t=6120, n=Pitch(98), L=60, v=96, tk=1, ch=10),
        NoteEvent(t=6000, n=Pitch(110), L=240, v=96, tk=1, ch=10),
    ]
    out_evs, _ = apply_group_play_drum_assist(
        expert_events=real_evs,
        y_drums=y_drm,
        sr_drums=sr,
        beat_times=bt,
        beat_ticks=btk,
        global_bpm=120.0,
        tick_to_bpm_fn=lambda _t: 120.0,
        bar_ticks=960,
        mix_wav=str(mix_p),
        drum_mode="orchestral_perc",
        use_orchestral_drums=True,
    )
    # Both 6000 and 6120 must retain Yellow Pro Tom marker (110)!
    tom_110_ticks = {int(e.t) for e in out_evs if int(e.n) == 110}
    assert 6000 in tom_110_ticks
    assert 6120 in tom_110_ticks
    # Zero same-pitch overlaps across the entire output track (even on 40-tick rolls & 2/4 bar seams)!
    by_p: dict[int, list[tuple[int, int]]] = {}
    for e in out_evs:
        by_p.setdefault(int(e.n), []).append((int(e.t), int(e.t + e.L)))
    for p_k, spans in by_p.items():
        spans.sort()
        for (s0, e0), (s1, _e1) in zip(spans, spans[1:]):
            assert e0 <= s1, f"Overlap on pitch {p_k}: ({s0},{e0}) vs {s1}"


def test_rb3_rejects_part_rhythm_and_stitch_rejects_self_overwrite(tmp_path: Path) -> None:
    """Regression (P1 & P2): auditor rejects PART RHYTHM on rb3, and stitch_album rejects output==input."""
    import pytakt as pt
    from pytakt import EventList, MetaEvent, NoteEvent, Pitch
    import auditor
    import stitch_album as sa

    evs = list(pt.title("Test").stream())[:1] + [
        pt.TempoEvent(0, 120.0, tk=0),
        MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1),
        NoteEvent(t=5760, n=Pitch(96), L=60, v=96, tk=1, ch=1),
        MetaEvent(0, pt.M_TRACKNAME, "PART RHYTHM", tk=2),
        NoteEvent(t=5760, n=Pitch(98), L=60, v=96, tk=2, ch=4),
        MetaEvent(0, pt.M_TRACKNAME, "EVENTS", tk=3),
        MetaEvent(5760, pt.M_TEXT, "[music_start]", tk=3),
        MetaEvent(7680, pt.M_TEXT, "[music_end]", tk=3),
        MetaEvent(9600, pt.M_TEXT, "[end]", tk=3),
        MetaEvent(0, pt.M_TRACKNAME, "BEAT", tk=4),
    ]
    for b_i in range(20):
        evs.append(NoteEvent(t=b_i * 480, n=Pitch(12 if b_i % 4 == 0 else 13), L=60, v=96, tk=4, ch=1))
    sc = EventList(evs, duration=9600)

    sc_rb3 = auditor.compute_carv_scorecard(sc, target="rb3")
    assert sc_rb3["all_ok"] is False
    assert any("PART RHYTHM" in err for err in sc_rb3["events_errors"])

    sc_yarg = auditor.compute_carv_scorecard(sc, target="yarg")
    assert not any("PART RHYTHM" in err for err in sc_yarg["events_errors"])

    pkg_a = tmp_path / "Song A"
    pkg_b = tmp_path / "Song B"
    pkg_a.mkdir()
    pkg_b.mkdir()
    try:
        sa.stitch_album([str(pkg_a), str(pkg_b)], out_dir=str(pkg_a))
        raised = False
    except ValueError:
        raised = True
    assert raised is True


def test_desktop_intake_recognizes_15_file_deformer_stems_folder(tmp_path: Path) -> None:
    """Regression (D2): Unmarked 15-WAV DeFormer folder classifies as stems_folder, not 15-song album_folder."""
    from desktop_app.src.seven_bit_rocker.runtime.paths import inspect_input_path

    sr = 11025
    tiny = np.zeros((256, 2), dtype=np.float32)
    for role in (
        "drums",
        "bass",
        "guitar",
        "piano",
        "vocals",
        "other",
        "e_guitar",
        "ac_guitar",
        "piano_acoustic",
        "keys_synth",
        "wind",
        "strings",
        "pitched_perc",
        "sitar",
        "sfx",
    ):
        sf.write(str(tmp_path / f"{role}.wav"), tiny, sr)

    info = inspect_input_path(tmp_path)
    assert info.mode == "stems_folder"


def test_chart_sheet_viewer_blocks_path_traversal_and_keys_hopos(tmp_path: Path) -> None:
    """Regression (T1): resolve_stem_path enforces allowlist/containment and PART KEYS never emits HOPOs."""
    from tools import chart_sheet_viewer as csv_mod

    chart_dir = tmp_path / "My Song"
    chart_dir.mkdir()
    (chart_dir / "song.ogg").write_bytes(b"OggS")
    secret = tmp_path / "secret.ogg"
    secret.write_bytes(b"OggS")

    assert csv_mod.resolve_stem_path(chart_dir, "song") == (chart_dir / "song.ogg").resolve()
    assert csv_mod.resolve_stem_path(chart_dir, "../secret") is None
    assert csv_mod.resolve_stem_path(chart_dir, str(secret.with_suffix(""))) is None
    assert csv_mod.resolve_stem_path(chart_dir, "df_../../secret") is None


def test_bridge_deformer_auto_import_prefers_df12_and_honors_explicit_bsr(
    tmp_path: Path, monkeypatch
) -> None:
    """Bridge DF12 `<Song>_DeFormer12` FLAC packs auto-import ahead of BSR and respect explicit override."""
    import autocharter as ac

    bridge = tmp_path / "Bridge"
    stems_out = bridge / "Stems_Output"
    df_dir = stems_out / "Test Song_DeFormer12"
    bsr_dir = stems_out / "Test Song_BS-Roformer-SW"
    df_dir.mkdir(parents=True)
    bsr_dir.mkdir(parents=True)

    sr = 44100
    rng = np.random.default_rng(42)
    sig = (0.2 * rng.standard_normal((sr // 2, 2))).astype(np.float32)
    roles = (
        "vocals", "drums", "bass", "guitar", "piano", "other",
        "e_guitar", "ac_guitar", "piano_acoustic", "keys_synth",
        "wind", "strings", "pitched_perc", "sitar", "sfx",
    )
    for role in roles:
        sf.write(str(df_dir / f"{role}.flac"), sig, sr, format="FLAC", subtype="PCM_16")
    for role in ("vocals", "drums", "bass", "guitar", "piano", "other"):
        sf.write(str(bsr_dir / f"{role}.wav"), sig, sr, subtype="PCM_16")

    # Without AUTOCHARTER_BRIDGE_ROOT, isolated stem_dir outside DEMUCS_OUT_ROOT must return None.
    isolated_stem = tmp_path / "isolated_stems"
    isolated_stem.mkdir()
    monkeypatch.delenv("AUTOCHARTER_BRIDGE_ROOT", raising=False)
    assert ac._find_bridge_deformer_dir(str(bridge), "Test Song", stem_dir=str(isolated_stem)) is None

    # With AUTOCHARTER_BRIDGE_ROOT, DF12 FLAC pack is found and preferred over BSR.
    monkeypatch.setenv("AUTOCHARTER_BRIDGE_ROOT", str(bridge))
    monkeypatch.setattr(ac, "resolve_configured_remote_gpu_stemmer", lambda **_kw: None)
    assert ac._find_bridge_deformer_dir(str(bridge), "Test Song", stem_dir=str(isolated_stem)) == str(df_dir)

    mix_wav = tmp_path / "Test Song.wav"
    sf.write(str(mix_wav), sig, sr, subtype="PCM_16")
    entry = {
        "id": "Test Song",
        "audio_path": str(mix_wav),
        "mix_wav": str(mix_wav),
        "stem_dir": str(isolated_stem),
        "grid_npz": str(tmp_path / "Test Song_beat_grid.npz"),
    }
    ac.ensure_stems_and_mix(entry, stem_mode="auto", stem_mode_explicit=False)
    assert (isolated_stem / ".stem_mode").read_text(encoding="utf-8").strip() == "deformer_m"
    for role in roles:
        assert (isolated_stem / f"{role}.wav").is_file()

    # Explicit `bs_roformer_sw` override bypasses DF12 and imports BSR while clearing stale aux WAVs.
    ac.ensure_stems_and_mix(entry, stem_mode="bs_roformer_sw", stem_mode_explicit=True)
    assert (isolated_stem / ".stem_mode").read_text(encoding="utf-8").strip() == "bs_roformer_sw"
    assert not (isolated_stem / "e_guitar.wav").exists()

    # Safe track-number-stripped fallback matches unnumbered `<Title>_DeFormer12` only (never cross-matches numbered versions).
    assert ac._find_bridge_deformer_dir(str(bridge), "01 - Test Song", stem_dir=str(isolated_stem)) == str(df_dir)
    assert (
        ac._find_bridge_deformer_dir(
            str(bridge),
            "Album - 05 - Test Song",
            audio_path=str(tmp_path / "05 - Test Song.flac"),
            stem_dir=str(isolated_stem),
        )
        == str(df_dir)
    )
    other_df_dir = stems_out / "05 Other Song_DeFormer12"
    other_df_dir.mkdir(parents=True)
    for role in roles:
        sf.write(str(other_df_dir / f"{role}.flac"), sig, sr, format="FLAC", subtype="PCM_16")
    assert ac._find_bridge_deformer_dir(str(bridge), "18 Other Song", stem_dir=str(isolated_stem)) is None


def test_recover_misrouted_bass_returns_bar_indices_without_type_error() -> None:
    """Regression: recover_misrouted_bass_from_guitar returns 0-indexed recovered_bar_indices alongside int count."""
    import bass_charter as bc

    # Empty return path must include both int recovered_bars and list recovered_bar_indices.
    ev_empty, st_empty = bc.recover_misrouted_bass_from_guitar([], [], None, None)
    assert ev_empty == []
    assert st_empty["recovered_bars"] == 0
    assert st_empty["recovered_bar_indices"] == []

    # Synthetic 120 BPM (0.5 s/beat, 2.0 s/bar) song with 24 bars:
    # Bars 0..3 silent in bass with strong 110 Hz (A2) sine in y_guitar; bars 4..23 populated in bass.
    sr = 22050
    n_beats = 97
    beat_times = np.arange(n_beats, dtype=np.float64) * 0.5
    beat_ticks = np.arange(n_beats, dtype=np.int64) * 480
    total_samples = int(beat_times[-1] * sr) + sr
    y_guitar = np.zeros(total_samples, dtype=np.float32)
    t_axis = np.arange(int(8.0 * sr), dtype=np.float32) / float(sr)
    y_guitar[: len(t_axis)] = 0.6 * np.sin(2.0 * np.pi * 110.0 * t_axis)

    bass_events = [
        {"tick": int((16 + i) * 480), "raw_dur": 240, "midi": 45, "lane": 0}
        for i in range(40)
    ]
    combined, stats = bc.recover_misrouted_bass_from_guitar(
        bass_events=bass_events,
        misrouted_bars=[0, 1, 2, 3],
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        y_guitar=y_guitar,
        sr=sr,
        ticks_per_beat=480,
        beats_per_bar=4,
    )
    assert isinstance(stats["recovered_bars"], int)
    assert isinstance(stats["recovered_bar_indices"], list)
    assert len(stats["recovered_bar_indices"]) == stats["recovered_bars"]
    if stats["recovered_bars"] > 0:
        assert stats["recovered_bar_indices"] == sorted(stats["recovered_bar_indices"])
        assert all(0 <= b <= 3 for b in stats["recovered_bar_indices"])
        assert len(combined) > len(bass_events)

    # Mirror guitar_and_bass.py extraction logic (must never raise TypeError).
    raw_rec_bars = stats.get("recovered_bar_indices")
    if raw_rec_bars is None:
        rb_fallback = stats.get("recovered_bars")
        raw_rec_bars = rb_fallback if isinstance(rb_fallback, (list, tuple, set)) else []
    assert isinstance(set(int(b) for b in raw_rec_bars), set)


def test_sunbeams_hint_enables_keys_without_folding_while_moonlit_sailor_keeps_guitar_band() -> None:
    """`*Sunbeams*` charts its piano outro on PART KEYS without folding into guitar; other Moonlit Sailor tracks stay guitar-band."""
    import guitar_and_bass as gab
    from pathlib import Path as _P

    hints_map = gab.load_chart_hints(root_dir=str(_P(__file__).resolve().parent.parent))
    sb = gab.resolve_song_chart_hints(
        song_id="01 - Sunbeams",
        title="Sunbeams",
        artist="Moonlit Sailor",
        album="So Close to Life",
        hints_map=hints_map,
    )
    assert sb["keys"] is True
    assert sb["keys_enabled"] is True
    assert sb["fold_disabled_keys_into_guitar"] is False
    assert sb["guitar_merge_other"] is False
    assert "keys" in sb["active_insts"]
    assert "guitar" in sb["active_insts"]

    fs = gab.resolve_song_chart_hints(
        song_id="05 - Fresh Snow",
        title="Fresh Snow",
        artist="Moonlit Sailor",
        album="So Close to Life",
        hints_map=hints_map,
    )
    assert fs["keys"] is False
    assert fs["fold_disabled_keys_into_guitar"] is True

    unlisted_album = gab.resolve_song_chart_hints(
        song_id="99 - Bonus Track",
        title="Bonus Track",
        artist="",
        album="So Close to Life",
        hints_map=hints_map,
    )
    assert "*So Close to Life*" in unlisted_album["matched_patterns"]
    assert unlisted_album["fold_disabled_keys_into_guitar"] is True


def test_piano_dominance_gate_uses_full_piano_for_e_guitar_and_pa_only_for_ac_guitar(
    tmp_path: Path,
) -> None:
    """Electric-guitar DF12 songs mute keys_synth bleed via full piano.wav; acoustic-guitar DF12 songs narrow to piano_acoustic.wav."""
    import guitar_charter as gc

    sr = 22050
    dur_s = 6.0
    t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)

    # First 3s: soft bleed into guitar + loud synth/organ in keys_synth (piano_acoustic silent).
    # Last 3s: loud real guitar + silent keys_synth.
    pulse = (np.sin(2.0 * np.pi * 2.0 * t) > 0.0).astype(np.float32)
    synth_sig = np.where(t < 3.0, 0.08 * pulse * np.sin(2.0 * np.pi * 440.0 * t), 0.0).astype(np.float32)
    bleed_gtr = np.where(t < 3.0, 0.008 * pulse * np.sin(2.0 * np.pi * 440.0 * t), 0.12 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    silent = np.zeros_like(t)

    def _run_case(name: str, e_sig: np.ndarray, a_sig: np.ndarray) -> np.ndarray:
        cdir = tmp_path / name
        cdir.mkdir()
        gtr_sig = e_sig if np.max(np.abs(e_sig)) >= np.max(np.abs(a_sig)) else a_sig
        for role, arr in (
            ("guitar", gtr_sig),
            ("e_guitar", e_sig),
            ("ac_guitar", a_sig),
            ("piano", synth_sig),
            ("piano_acoustic", silent),
            ("keys_synth", synth_sig),
            ("drums", silent),
            ("bass", silent),
            ("vocals", silent),
            ("other", silent),
        ):
            sf.write(str(cdir / f"{role}.wav"), np.column_stack([arr, arr]), sr, subtype="PCM_16")
        ctx = gc._prepare_guitar_composite_audio(
            wav_path=str(cdir / "guitar.wav"),
            midi_min=36,
            midi_max=88,
            polyphonic_chords=True,
            bass_emphasis=False,
            beat_times=None,
            blend_piano_path=None,
            keys_other_blend_path=None,
            banjo_other_path=None,
            fmin_note=None,
            n_bins=None,
            mix_wav=None,
            other_hook_path=None,
            reclaim_ghost_piano=False,
            reclaim_thumb_bass=False,
            ghost_detector_fn=None,
            acoustic_bleed_detector_fn=None,
            guitar_merge_other=False,
            fold_disabled_keys=False,
            reclaim_drumless_transients=False,
            piano_dominance_gate=True,
            out_rescued_audio=None,
            guitar_voice="auto",
            beats_per_bar=4,
            suppress_other_rescue=True,
        )
        return ctx["piano_muted_mask"]

    # Electric-guitar-dominant: keys_synth MUST mute the bleed frames in the first 3s.
    m_elec = _run_case("e_dom", bleed_gtr, silent)
    assert m_elec is not None and bool(np.any(m_elec[: len(m_elec) // 2]))

    # Acoustic-guitar-dominant: silent piano_acoustic.wav MUST NOT mute real acoustic guitar against synth pad.
    m_ac = _run_case("ac_dom", silent, bleed_gtr)
    assert m_ac is None or not bool(np.any(m_ac[: len(m_ac) // 2]))


def test_bridge_deformer_aux_rehydration_preserves_grid_and_alignment(
    tmp_path: Path, monkeypatch
) -> None:
    """Pruned DF12 aux WAVs rehydrate sample-exact with lead-in padding while preserving beat grid and ADTOF MIDI."""
    import autocharter as ac

    bridge = tmp_path / "Bridge"
    df_dir = bridge / "Stems_Output" / "Pad Song_DeFormer12"
    df_dir.mkdir(parents=True)
    stem_dir = tmp_path / "stems"
    stem_dir.mkdir()

    sr = 44100
    rng = np.random.default_rng(7)
    raw_len = sr // 2
    sig = (0.2 * rng.standard_normal((raw_len, 2))).astype(np.float32)
    pad_sec = 0.5
    pad_len = int(round(pad_sec * sr))
    padded_sig = np.concatenate([np.zeros((pad_len, 2), dtype=np.float32), sig], axis=0)

    roles = (
        "vocals", "drums", "bass", "guitar", "piano", "other",
        "e_guitar", "ac_guitar", "piano_acoustic", "keys_synth",
        "wind", "strings", "pitched_perc", "sitar", "sfx",
    )
    for role in roles:
        sf.write(str(df_dir / f"{role}.flac"), sig, sr, format="FLAC", subtype="PCM_16")
    for role in ("vocals", "drums", "bass", "guitar", "piano", "other"):
        sf.write(str(stem_dir / f"{role}.wav"), padded_sig, sr, subtype="PCM_16")

    (stem_dir / ".stem_mode").write_text("deformer_m", encoding="utf-8")
    (stem_dir / ".lead_in_pad_sec").write_text(f"{pad_sec:.4f}\n", encoding="utf-8")
    (stem_dir / ".lead_in_target_sec").write_text("3.6500\n", encoding="utf-8")
    adtof_mid = stem_dir / "_adtof_drums.mid"
    adtof_mid.write_bytes(b"KEEP_ADTOF")
    grid_npz = tmp_path / "Pad Song_beat_grid.npz"
    grid_npz.write_bytes(b"KEEP_GRID")
    mix_wav = tmp_path / "Pad Song.wav"
    sf.write(str(mix_wav), padded_sig, sr, subtype="PCM_16")

    monkeypatch.setenv("AUTOCHARTER_BRIDGE_ROOT", str(bridge))
    monkeypatch.setattr(ac, "resolve_configured_remote_gpu_stemmer", lambda **_kw: None)

    entry = {
        "id": "Pad Song",
        "audio_path": str(mix_wav),
        "mix_wav": str(mix_wav),
        "stem_dir": str(stem_dir),
        "grid_npz": str(grid_npz),
    }
    ac.ensure_stems_and_mix(entry, stem_mode="auto", stem_mode_explicit=False)

    assert adtof_mid.read_bytes() == b"KEEP_ADTOF"
    assert grid_npz.read_bytes() == b"KEEP_GRID"
    for role in ac._DEFORMER_AUX_ROLES:
        p = stem_dir / f"{role}.wav"
        assert p.is_file()
        assert sf.info(str(p)).frames == len(padded_sig)
        lead_chunk, _ = sf.read(str(p), frames=pad_len, always_2d=True, dtype="float32")
        assert float(np.max(np.abs(lead_chunk))) < 1e-6


def test_deformer_keys_synth_bleed_gate_rejects_guitar_shadow_and_preserves_real_keys(tmp_path: Path) -> None:
    """DeFormer 12-stem keys_synth bleed gate rejects guitar-locked residuals while preserving real piano & synth."""
    import guitar_and_bass as gab

    sr = 22050
    dur_s = 6.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Rhythmic bursts every 0.5s (duty ~40%) so onset coincidence is high and independent sustain is False.
    burst_env = np.zeros(n, dtype=np.float32)
    for k in range(int(dur_s * 2)):
        i0 = int(k * 0.5 * sr)
        i1 = min(n, i0 + int(0.18 * sr))
        local = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        burst_env[i0:i1] = np.exp(-local * 14.0)

    e_gtr = (0.20 * burst_env * (np.sin(2.0 * np.pi * 220.0 * t) + 0.5 * np.sin(2.0 * np.pi * 330.0 * t))).astype(np.float32)
    zeros = np.zeros(n, dtype=np.float32)
    loud_wind = (0.06 * np.sin(2.0 * np.pi * 392.0 * t)).astype(np.float32)

    def _write_case(case_dir: Path, ks: np.ndarray, pa: np.ndarray, gtr: np.ndarray, wind: np.ndarray) -> None:
        case_dir.mkdir(parents=True, exist_ok=True)
        sf.write(str(case_dir / "e_guitar.wav"), gtr, sr, subtype="PCM_16")
        sf.write(str(case_dir / "ac_guitar.wav"), zeros, sr, subtype="PCM_16")
        sf.write(str(case_dir / "guitar.wav"), gtr, sr, subtype="PCM_16")
        sf.write(str(case_dir / "sfx.wav"), zeros, sr, subtype="PCM_16")
        sf.write(str(case_dir / "piano_acoustic.wav"), pa, sr, subtype="PCM_16")
        sf.write(str(case_dir / "keys_synth.wav"), ks, sr, subtype="PCM_16")
        sf.write(str(case_dir / "piano.wav"), (pa + ks).astype(np.float32), sr, subtype="PCM_16")
        sf.write(str(case_dir / "wind.wav"), wind, sr, subtype="PCM_16")
        sf.write(str(case_dir / "other.wav"), wind, sr, subtype="PCM_16")
        sf.write(str(case_dir / "bass.wav"), zeros, sr, subtype="PCM_16")
        sf.write(str(case_dir / "drums.wav"), zeros, sr, subtype="PCM_16")
        sf.write(str(case_dir / "vocals.wav"), zeros, sr, subtype="PCM_16")

    # Case A: Agape/Superstition-style guitar-locked keys_synth bleed (near-silent piano_acoustic, loud wind/other)
    case_a = tmp_path / "case_a_bleed"
    ks_bleed = (0.30 * e_gtr).astype(np.float32)
    pa_quiet = (0.001 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    _write_case(case_a, ks_bleed, pa_quiet, e_gtr, loud_wind)
    res_a = gab.detect_ghost_piano_bleed(str(case_a))
    assert res_a["is_ghost_piano"] is True
    assert res_a["reason"] == "deformer_keys_synth_bleed"
    assert res_a["is_deformer_keys_synth_bleed"] is True

    # Case B: Bird's Eye / Fun Fun Fun-style real acoustic piano (piano_acoustic RMS >= 0.015)
    case_b = tmp_path / "case_b_acoustic_piano"
    pa_real = (0.03 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    _write_case(case_b, ks_bleed, pa_real, e_gtr, zeros)
    res_b = gab.detect_ghost_piano_bleed(str(case_b))
    assert res_b["is_ghost_piano"] is False
    assert res_b["is_deformer_keys_synth_bleed"] is False

    # Case C: Tom Sawyer / House Of The Rising Sun-style real dominant synth (rms >= 0.55 * guitar_rms)
    case_c = tmp_path / "case_c_dominant_synth"
    ks_dom = (0.65 * e_gtr).astype(np.float32)
    _write_case(case_c, ks_dom, pa_quiet, e_gtr, zeros)
    res_c = gab.detect_ghost_piano_bleed(str(case_c))
    assert res_c["is_ghost_piano"] is False
    assert res_c["is_deformer_keys_synth_bleed"] is False


def test_convert_stems_to_ogg_synth_lead_routes_other_to_keys_without_double_render(tmp_path: Path) -> None:
    """In synth_lead mode with silent piano.wav, other.wav routes to keys.ogg and is NOT double-rendered in song.ogg."""
    import json
    import package_song as pkg

    stem_dir = tmp_path / "stems"
    out_dir = tmp_path / "out"
    stem_dir.mkdir()
    out_dir.mkdir()

    sr = 44100
    n = sr * 2
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    tone_low = (0.20 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    silent = np.zeros(n, dtype=np.float32)

    sf.write(str(stem_dir / "drums.wav"), tone_low, sr, subtype="PCM_16")
    sf.write(str(stem_dir / "bass.wav"), tone_low, sr, subtype="PCM_16")
    sf.write(str(stem_dir / "guitar.wav"), tone_low, sr, subtype="PCM_16")
    sf.write(str(stem_dir / "vocals.wav"), tone_low, sr, subtype="PCM_16")
    sf.write(str(stem_dir / "piano.wav"), silent, sr, subtype="PCM_16")
    sf.write(str(stem_dir / "other.wav"), tone, sr, subtype="PCM_16")

    def _rms(p: Path) -> float:
        y, _ = sf.read(str(p), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        return float(np.sqrt(np.mean(y * y)))

    pkg.convert_stems_to_ogg(
        str(stem_dir),
        str(out_dir),
        include_keys=True,
        keys_mode="synth_lead",
        reencode_audio=True,
    )
    keys_ogg = out_dir / "keys.ogg"
    song_ogg = out_dir / "song.ogg"
    assert keys_ogg.is_file()
    assert song_ogg.is_file()
    other_rms = _rms(stem_dir / "other.wav")
    assert _rms(keys_ogg) > 0.7 * other_rms
    assert _rms(song_ogg) < 0.01

    manifest = json.loads((out_dir / ".ogg_manifest.json").read_text(encoding="utf-8"))
    assert manifest["outputs"]["keys.ogg"]["options"]["components"] == ["other.wav"]
    assert "other.wav" not in manifest["outputs"]["song.ogg"]["options"]["components"]
    assert manifest["outputs"]["song.ogg"]["options"]["keys_from_other"] is True

    # Switching keys_mode to 'standard' with reencode_audio=False must invalidate cache and re-route cleanly.
    pkg.convert_stems_to_ogg(
        str(stem_dir),
        str(out_dir),
        include_keys=True,
        keys_mode="standard",
        reencode_audio=False,
    )
    assert _rms(keys_ogg) < 0.01
    assert _rms(song_ogg) > 0.7 * other_rms
    manifest_std = json.loads((out_dir / ".ogg_manifest.json").read_text(encoding="utf-8"))
    assert manifest_std["outputs"]["keys.ogg"]["options"]["components"] == ["piano.wav"]
    assert manifest_std["outputs"]["song.ogg"]["options"]["components"] == ["other.wav"]
    assert manifest_std["outputs"]["song.ogg"]["options"]["keys_from_other"] is False


def test_deformer_high_octave_whistle_siren_rejected_while_playable_synth_preserved(tmp_path: Path) -> None:
    """High-octave (> G5) chordless DF12 keys_synth whistle is rejected; playable mid-range synth is preserved."""
    import guitar_and_bass as gab

    sr = 22050
    dur_s = 6.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    zeros = np.zeros(n, dtype=np.float32)
    gtr = (0.06 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    pa_silent = (0.0004 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    def _write_case(case_dir: Path, ks_sig: np.ndarray) -> None:
        case_dir.mkdir(parents=True, exist_ok=True)
        for role, arr in (
            ("e_guitar", gtr),
            ("ac_guitar", zeros),
            ("guitar", gtr),
            ("sfx", zeros),
            ("piano_acoustic", pa_silent),
            ("keys_synth", ks_sig),
            ("piano", (pa_silent + ks_sig).astype(np.float32)),
            ("other", zeros),
            ("bass", zeros),
            ("drums", zeros),
            ("vocals", zeros),
        ):
            sf.write(str(case_dir / f"{role}.wav"), arr, sr, subtype="PCM_16")

    # Case A: The Distance-style F#6/G6 (~1520 Hz) whistle siren at p/g ~ 0.62
    whistle_dir = tmp_path / "whistle"
    whistle_sig = (0.037 * np.sin(2.0 * np.pi * 1520.0 * t)).astype(np.float32)
    _write_case(whistle_dir, whistle_sig)
    res_whistle = gab.detect_ghost_piano_bleed(str(whistle_dir))
    assert res_whistle["is_ghost_piano"] is True
    assert res_whistle["reason"] == "deformer_keys_synth_whistle"
    assert res_whistle["is_deformer_high_whistle"] is True

    # Case A2: Vibrato/dual-tone high-octave whistle (1520 Hz + 1580 Hz, trips has_polyphonic_chords=True)
    vib_dir = tmp_path / "whistle_vib"
    vib_sig = (0.026 * np.sin(2.0 * np.pi * 1520.0 * t) + 0.026 * np.sin(2.0 * np.pi * 1580.0 * t)).astype(np.float32)
    _write_case(vib_dir, vib_sig)
    res_vib = gab.detect_ghost_piano_bleed(str(vib_dir), stem_info={
        "stem_mode": "deformer_m",
        "guitar": {"rms": 0.042, "hi_pluck_ratio": 1.0},
        "piano": {"rms": 0.026, "active": True, "has_polyphonic_chords": True, "has_independent_sustain": True},
        "other": {"rms": 0.025},
    })
    assert res_vib["is_ghost_piano"] is True
    assert res_vib["reason"] == "deformer_keys_synth_whistle"
    assert res_vib["is_deformer_high_whistle"] is True

    # Case B: Playable mid-range synth lead (330 Hz + 440 Hz) at p/g ~ 0.62
    synth_dir = tmp_path / "playable_synth"
    synth_sig = (0.026 * np.sin(2.0 * np.pi * 330.0 * t) + 0.026 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    _write_case(synth_dir, synth_sig)
    res_synth = gab.detect_ghost_piano_bleed(str(synth_dir))
    assert res_synth["is_ghost_piano"] is False
    assert res_synth["is_deformer_high_whistle"] is False


def test_deformer_whisper_bleed_rejected_even_with_self_normalized_sustain_while_real_piano_preserved(
    tmp_path: Path,
) -> None:
    """Whisper-quiet DF12 bleed is rejected even with self-normalized sustain; Run Rudolph Run & vintage mixes pass."""
    import guitar_and_bass as gab

    sr = 22050
    dur_s = 6.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    zeros = np.zeros(n, dtype=np.float32)

    # First 3s guitar silent while tiny bleed plays -> triggers self-normalized has_independent_sustain=True.
    gtr_gap = np.where(t >= 3.0, 0.062 * np.sin(2.0 * np.pi * 220.0 * t), 0.0).astype(np.float32)

    def _write_case(case_dir: Path, gtr: np.ndarray, pa: np.ndarray, ks_sig: np.ndarray) -> None:
        case_dir.mkdir(parents=True, exist_ok=True)
        for role, arr in (
            ("e_guitar", gtr),
            ("ac_guitar", zeros),
            ("guitar", gtr),
            ("sfx", zeros),
            ("piano_acoustic", pa),
            ("keys_synth", ks_sig),
            ("piano", (pa + ks_sig).astype(np.float32)),
            ("other", zeros),
            ("bass", zeros),
            ("drums", zeros),
            ("vocals", zeros),
        ):
            sf.write(str(case_dir / f"{role}.wav"), arr, sr, subtype="PCM_16")

    # 1. I Saw Mommy-style whisper bleed (pa=0.0016, ks=0.0046, g=0.031) with silent-guitar gap
    mommy_dir = tmp_path / "mommy_bleed"
    pa_mom = (0.0022 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    ks_mom = (0.0065 * np.sin(2.0 * np.pi * 523.25 * t)).astype(np.float32)
    _write_case(mommy_dir, gtr_gap, pa_mom, ks_mom)
    res_mom = gab.detect_ghost_piano_bleed(str(mommy_dir))
    assert res_mom["is_ghost_piano"] is True
    assert res_mom["is_deformer_keys_synth_bleed"] is True

    # 2. MTV Unplugged-style tiny mixed bleed (pa=0.004, ks=0.003, p~0.005, g~0.07)
    unp_dir = tmp_path / "unplugged_bleed"
    gtr_loud = (0.10 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    pa_unp = (0.0056 * np.sin(2.0 * np.pi * 392.0 * t)).astype(np.float32)
    ks_unp = (0.0042 * np.sin(2.0 * np.pi * 493.88 * t)).astype(np.float32)
    _write_case(unp_dir, gtr_loud, pa_unp, ks_unp)
    res_unp = gab.detect_ghost_piano_bleed(str(unp_dir))
    assert res_unp["is_ghost_piano"] is True

    # 3. Run, Rudolph, Run-style real quiet acoustic piano (pa=0.0075, g=0.053) -> PRESERVED
    rrr_dir = tmp_path / "rrr_real_piano"
    gtr_rrr = (0.075 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    pa_rrr = (0.0106 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    _write_case(rrr_dir, gtr_rrr, pa_rrr, zeros)
    res_rrr = gab.detect_ghost_piano_bleed(str(rrr_dir))
    assert res_rrr["is_ghost_piano"] is False

    # 4. Quiet vintage mix (White Christmas-style: g=0.0072, p=0.0045, p/g=0.62) -> PRESERVED
    wc_dir = tmp_path / "white_xmas_vintage"
    gtr_wc = (0.0102 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    pa_wc = (0.0064 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    _write_case(wc_dir, gtr_wc, pa_wc, zeros)
    res_wc = gab.detect_ghost_piano_bleed(str(wc_dir))
    assert res_wc["is_ghost_piano"] is False


def test_transkun_quiet_bleed_guard_blocks_near_silent_pa_and_stale_drive_cache(
    tmp_path: Path, monkeypatch
) -> None:
    """Transkun guard skips near-silent DF12 piano_acoustic.wav, whisper-quiet piano bleed, and stale Drive cache."""
    import os
    import time

    sr = 22050
    n = sr * 2
    t = np.arange(n, dtype=np.float32) / float(sr)
    zeros = np.zeros(n, dtype=np.float32)

    # Case 1: DF12 near-silent piano_acoustic.wav (< 0.0030) blocks cached _transkun_piano.mid & live CLI
    df_quiet = tmp_path / "df_quiet"
    df_quiet.mkdir()
    pa_tiny = (0.0020 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    ks_tiny = (0.0050 * np.sin(2.0 * np.pi * 523.25 * t)).astype(np.float32)
    sf.write(str(df_quiet / "piano_acoustic.wav"), pa_tiny, sr, subtype="PCM_16")
    sf.write(str(df_quiet / "keys_synth.wav"), ks_tiny, sr, subtype="PCM_16")
    sf.write(str(df_quiet / "piano.wav"), (pa_tiny + ks_tiny).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(df_quiet / "guitar.wav"), (0.06 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    (df_quiet / "_transkun_piano.mid").write_bytes(b"MThd" + b"\x00" * 120)

    called_cli = {"count": 0}
    monkeypatch.setattr(ks, "_find_transkun_cli", lambda: (called_cli.__setitem__("count", called_cli["count"] + 1) or ["mock"]))
    assert ks.is_piano_stem_too_quiet_for_transkun(str(df_quiet / "piano.wav")) is True
    assert ks._discover_transkun_midi_path(str(df_quiet / "piano.wav")) is None
    evs, meta = ks.load_or_run_transkun_piano_midi(
        piano_wav=str(df_quiet / "piano.wav"),
        time_to_tick_fn=lambda s: int(s * 960),
        tick_to_bpm_fn=lambda _tk: 120.0,
        run_if_missing=True,
    )
    assert evs == [] and meta is None and called_cli["count"] == 0

    # Case 2: Non-DF12 whisper-quiet bleed (< 0.0055 and < 0.20 * guitar) blocked
    whisper_dir = tmp_path / "whisper_bleed"
    whisper_dir.mkdir()
    sf.write(str(whisper_dir / "piano.wav"), (0.004 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(whisper_dir / "guitar.wav"), (0.08 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    assert ks.is_piano_stem_too_quiet_for_transkun(str(whisper_dir / "piano.wav")) is True

    # Case 3: Real acoustic piano (pa=0.015) passes AND stale Drive _transkun_piano.mid is ignored
    bridge = tmp_path / "Bridge"
    b_song = bridge / "stems_demucs" / "htdemucs_6s" / "real_piano"
    b_song.mkdir(parents=True)
    real_dir = tmp_path / "real_piano"
    real_dir.mkdir()
    stale_mid = b_song / "_transkun_piano.mid"
    stale_mid.write_bytes(b"MThd" + b"\x00" * 120)
    old_ts = time.time() - 3600.0
    os.utime(str(stale_mid), (old_ts, old_ts))

    pa_real = (0.022 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(real_dir / "piano_acoustic.wav"), pa_real, sr, subtype="PCM_16")
    sf.write(str(real_dir / "keys_synth.wav"), zeros, sr, subtype="PCM_16")
    sf.write(str(real_dir / "piano.wav"), pa_real, sr, subtype="PCM_16")
    sf.write(str(real_dir / "guitar.wav"), (0.06 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    monkeypatch.setenv("AUTOCHARTER_BRIDGE_ROOT", str(bridge))
    assert ks.is_piano_stem_too_quiet_for_transkun(str(real_dir / "piano.wav")) is False
    assert ks._discover_transkun_midi_path(str(real_dir / "piano.wav")) is None


def test_guitar_auto_calibrate_onsets_floor_blocks_silent_rests_when_resting_gt_25pct() -> None:
    """When guitar rests > 25% of the song with -70 dB bleed, stem_floor uses active frames so silent rests emit 0 onsets."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    fps = float(sr) / float(hop)
    dur_s = 20.0
    n_frames = int(round(dur_s * fps))
    split_f = int(round(7.0 * fps))  # 35% silent rest bleed (0..7s), 65% active guitar (7..20s)

    rms = np.full(n_frames, 0.05, dtype=np.float32)
    rms[:split_f] = 0.0003
    # Add mild loudness variation in active region so p95 ~ 0.075
    rms[split_f : split_f + int(1.5 * fps)] = 0.076

    onset_env = np.zeros(n_frames, dtype=np.float32)
    # Stray bleed spikes during silent rest (3.5..6.8s, all past FIRST_GEM_MIN_SEC)
    for t_sp in (3.5, 4.5, 5.5, 6.5):
        fi = int(round(t_sp * fps))
        if fi < split_f:
            onset_env[fi] = 0.90
    # Real active guitar attacks (7.5..19.5s)
    for t_ok in np.arange(7.5, 19.6, 0.5):
        fi = int(round(float(t_ok) * fps))
        if fi < n_frames:
            onset_env[fi] = 1.0

    mix_rms = np.full(n_frames, 0.15, dtype=np.float32)
    beat_times = np.arange(0.0, dur_s + 0.5, 0.5, dtype=np.float64)

    frames, _delta, prof = gc.auto_calibrate_onsets(
        onset_env=onset_env,
        sr=sr,
        hop_length=hop,
        beat_times=beat_times,
        role="guitar",
        intensity="standard",
        wait=3,
        rms=rms,
        mix_rms=mix_rms,
        mix_floor=0.01,
    )
    assert prof["stem_floor"] >= 0.0018
    assert all(int(f) >= split_f for f in frames), f"Phantom onset(s) leaked into silent rest: {[round(float(f)/fps, 2) for f in frames if f < split_f]}"
    assert len(frames) >= 15
