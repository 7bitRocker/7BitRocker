"""
Unit & integration tests for first-class Orchestral / Non-Traditional Ensemble Mode,
Group-Play Percussion Assist, DeFormer 12-stem ingestion/routing, and Desktop App wiring.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from pytakt import NoteEvent, Pitch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import autocharter as ac
from charting_rules_and_profiles import SongChartJob
from drum_qa import audit_drum_groove_coherence, parse_drum_midi, simulate_drum_sticking
from ensemble_routing import (
    apply_group_play_drum_assist,
    classify_drum_activity,
    has_deformer_granular_stems,
    is_vowel_heavy_lrc,
    prepare_ensemble_analysis_stems,
    resolve_remote_endpoint_for_model,
    smooth_cymbal_jitter_and_sticking_edges,
)


def _write_tone_stereo(path: Path, freq_hz: float, dur_sec: float = 4.0, amp: float = 0.25, sr: int = 44100) -> None:
    t = np.arange(int(round(dur_sec * sr)), dtype=np.float32) / float(sr)
    if freq_hz > 0 and amp > 0:
        sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    else:
        sig = np.zeros_like(t, dtype=np.float32)
    sf.write(str(path), np.column_stack([sig, sig]), sr, subtype="PCM_16")


def _write_drum_midi_from_events(path: Path, events: list[NoteEvent], bpm: float = 152.0) -> Path:
    mf = mido.MidiFile(ticks_per_beat=480, type=1)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=int(round(60_000_000.0 / bpm)), time=0))
    t0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(t0)

    td = mido.MidiTrack()
    td.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    msgs: list[tuple[int, int, mido.Message]] = []
    for ev in events:
        t_s = int(ev.t)
        p = int(ev.n)
        dur = max(30, int(ev.L))
        msgs.append((t_s, 1, mido.Message("note_on", channel=9, note=p, velocity=96, time=0)))
        msgs.append((t_s + dur, 0, mido.Message("note_off", channel=9, note=p, velocity=0, time=0)))
    msgs.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    for t_abs, _prio, msg in msgs:
        msg.time = max(0, t_abs - cur)
        cur = t_abs
        td.append(msg)
    td.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(td)
    mf.save(str(path))
    return path


def test_ensemble_routing_package_is_strictly_leaf_acyclic():
    """Verify `ensemble_routing` never imports non-leaf root AutoCharter modules."""
    forbidden = {
        "7br",
        "autocharter",
        "auditor",
        "human_feel_coach",
        "tempo_and_drums",
        "guitar_charter",
        "bass_charter",
        "guitar_and_bass",
        "keys_and_synths",
        "difficulty_reducer",
        "package_song",
        "scoreboard_reporter",
        "stitch_album",
        "fetch_lyrics",
        "fetch_instruments",
        "vocals_and_harmonies",
    }
    pkg_dir = ROOT_DIR / "ensemble_routing"
    for py_f in pkg_dir.glob("*.py"):
        tree = ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert al.name.split(".")[0] not in forbidden, f"{py_f.name} imports {al.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_f.name} imports {node.module}"


def test_resolve_remote_endpoint_for_model_modal_vs_lan():
    modal_url = "https://user--7br-stem-separate.us-east.modal.run"
    assert resolve_remote_endpoint_for_model(modal_url, "bs_roformer_sw") == modal_url
    assert resolve_remote_endpoint_for_model(modal_url, "deformer_m") == (
        "https://user--7br-deformer-separate.us-east.modal.run"
    )
    lan_url = "http://192.168.1.42:8765/separate"
    assert resolve_remote_endpoint_for_model(lan_url, "deformer_m") == lan_url


def test_prepare_ensemble_analysis_stems_deformer_12stem_and_6stem_fallback(tmp_path: Path):
    # 1. DeFormer 12-stem pack
    d12 = tmp_path / "df12"
    d12.mkdir()
    for silent in ("drums", "bass", "guitar", "piano", "e_guitar", "ac_guitar", "piano_acoustic", "keys_synth", "vocals"):
        _write_tone_stereo(d12 / f"{silent}.wav", 0.0, dur_sec=4.0, amp=0.0)
    _write_tone_stereo(d12 / "wind.wav", 440.0, dur_sec=4.0, amp=0.22)
    _write_tone_stereo(d12 / "strings.wav", 110.0, dur_sec=4.0, amp=0.20)
    _write_tone_stereo(d12 / "pitched_perc.wav", 880.0, dur_sec=4.0, amp=0.15)
    _write_tone_stereo(d12 / "other.wav", 440.0, dur_sec=4.0, amp=0.22)
    (d12 / "choral.lrc").write_text("[00:05.00] Ooh\n[00:10.00] Ahh\n[00:15.00] Ooh ahh\n[00:20.00] Fall on your knees\n", encoding="utf-8")

    assert has_deformer_granular_stems(str(d12)) is True
    assert is_vowel_heavy_lrc(str(d12 / "choral.lrc")) is True

    ana_dir, meta = prepare_ensemble_analysis_stems(str(d12))
    assert meta["source_mode"] == "deformer_12stem"
    assert meta["drum_mode"] == "ballad_assist"
    assert meta["trust_lrc"] is True
    assert meta["guitar_wind_fill_pct"] >= 80.0
    assert meta["bass_orch_fill_pct"] >= 80.0
    # Canonical guitar.wav must remain untouched (0 RMS), while analysis guitar.wav receives wind
    canon_g, _ = sf.read(str(d12 / "guitar.wav"), dtype="float32")
    ana_g, _ = sf.read(str(Path(ana_dir) / "guitar.wav"), dtype="float32")
    assert float(np.sqrt(np.mean(canon_g ** 2))) < 1e-4
    assert float(np.sqrt(np.mean(ana_g ** 2))) > 0.05

    # 2. Offline 6-stem fallback (no DeFormer granular stems)
    d6 = tmp_path / "s6"
    d6.mkdir()
    for silent in ("drums", "bass", "guitar", "piano", "vocals"):
        _write_tone_stereo(d6 / f"{silent}.wav", 0.0, dur_sec=4.0, amp=0.0)
    _write_tone_stereo(d6 / "other.wav", 330.0, dur_sec=4.0, amp=0.25)

    assert has_deformer_granular_stems(str(d6)) is False
    ana6, meta6 = prepare_ensemble_analysis_stems(str(d6))
    assert meta6["source_mode"] == "canonical_6stem"
    assert meta6["guitar_other_fill_pct"] >= 80.0
    ana6_g, _ = sf.read(str(Path(ana6) / "guitar.wav"), dtype="float32")
    assert float(np.sqrt(np.mean(ana6_g ** 2))) > 0.05


def test_group_play_drum_assist_fixes_rubato_backbeat_flip_and_chime_jitter(tmp_path: Path):
    """
    Verify our polished Group-Play Assist fixes BOTH Virtual Drummer Simulator issues:
      1. Rubato ballad hovering around 152 BPM (150.5..153.5) stays locked in steady 4/4 (0 backbeat drops!).
      2. Pitched percussion chime bursts stay on the active cymbal lane (0 cymbal jitter bars!).
      3. Smooth sticking (100% Sticking Flow, 100% Foot, >= 95% Groove Coherence).
    """
    sr = 22050
    dur_sec = 42.0
    n_s = int(dur_sec * sr)
    t_arr = np.arange(n_s, dtype=np.float32) / float(sr)

    # Full-band ballad audio + pitched_perc chime impulses on every 8th off-beat
    mix_wav = tmp_path / "mix.wav"
    bass_wav = tmp_path / "bass.wav"
    pp_wav = tmp_path / "pp.wav"
    sf.write(str(mix_wav), (0.18 * np.sin(2.0 * np.pi * 261.6 * t_arr)).astype(np.float32), sr)
    sf.write(str(bass_wav), (0.12 * np.sin(2.0 * np.pi * 65.4 * t_arr)).astype(np.float32), sr)

    # Build a 24-bar beat grid oscillating gently between 150.5 and 153.5 BPM (exact An Old-Fashioned Christmas scenario!)
    beat_times_l = [0.0]
    beat_ticks_l = [0]
    cur_s = 0.0
    for b_idx in range(24):
        bar_bpm = 150.5 if (b_idx % 2 == 0) else 153.5
        spb = 60.0 / bar_bpm
        for q in range(4):
            cur_s += spb
            beat_times_l.append(cur_s)
            beat_ticks_l.append((b_idx * 4 + q + 1) * 480)
    beat_times = np.asarray(beat_times_l, dtype=np.float64)
    beat_ticks = np.asarray(beat_ticks_l, dtype=np.int64)

    # Put chime transients at 1&, 2&, 3&, 4& inside bars 8..16
    y_pp = np.zeros(n_s, dtype=np.float32)
    for b_idx in range(8, 16):
        for off_b in range(4):
            tk = b_idx * 1920 + off_b * 480 + 240
            ts = float(np.interp(tk, beat_ticks, beat_times))
            i0 = int(round(ts * sr))
            if i0 + 800 < n_s:
                env = np.exp(-np.arange(800, dtype=np.float32) / 160.0)
                y_pp[i0 : i0 + 800] += 0.35 * env * np.sin(2.0 * np.pi * 1760.0 * np.arange(800) / sr)
    sf.write(str(pp_wav), y_pp, sr)

    def _tick_to_bpm(tk_v: int) -> float:
        bar_i = int(tk_v) // 1920
        return 150.5 if (bar_i % 2 == 0) else 153.5

    y_drums = np.zeros(n_s, dtype=np.float32)
    out_evs, diag = apply_group_play_drum_assist(
        expert_events=[],
        y_drums=y_drums,
        sr_drums=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        global_bpm=152.0,
        tick_to_bpm_fn=_tick_to_bpm,
        bar_ticks=1920,
        mix_wav=str(mix_wav),
        bass_wav=str(bass_wav),
        pitched_perc_wav=str(pp_wav),
        drum_mode="ballad_assist",
    )
    assert diag["applied"] is True
    assert diag["final_expert_gems"] >= 60

    mid_p = _write_drum_midi_from_events(tmp_path / "gp_test.mid", out_evs, bpm=152.0)
    parsed = parse_drum_midi(str(mid_p))
    stk = simulate_drum_sticking(parsed)
    grv = audit_drum_groove_coherence(parsed)

    assert stk["sticking_flow_score"] == 100.0
    assert stk["foot_fatigue_score"] == 100.0
    assert stk["crossover_count"] == 0
    assert stk["cym_tom_whip_count"] == 0
    assert len(grv["cymbal_jitter_bars"]) == 0
    assert len(grv["backbeat_drop_bars"]) == 0
    assert grv["groove_coherence_score"] >= 95.0


def test_smooth_cymbal_jitter_and_sticking_edges_fixes_whip_jitter_and_fill_exit():
    beat_ticks = np.arange(0, 1920 * 6 + 1, 480, dtype=np.int64)
    beat_times = beat_ticks.astype(np.float64) / (480.0 * 2.5)  # 150 BPM -> 120t = 100ms
    bar_ticks = 1920

    # Bar 2: rapid Yh <-> Br jitter; Bar 3: vertical Tom_G (100+tom) -> Crash_G (100+cym) in 100ms whip
    # + Floor Tom fill exit into downbeat Blue Ride (99)
    hits: dict[int, dict[int, bool]] = {
        # Bar 2 (ticks 1920..3839) jitter
        1920: {96: False, 98: False},
        2160: {99: False},
        2400: {97: False, 98: False},
        2640: {99: False},
        2880: {96: False, 98: False},
        3120: {99: False},
        3360: {97: False, 98: False},
        # Bar 3: rapid vertical whip (Tom_G at 4080 -> Crash_G at 4200, 100 ms)
        4080: {100: True},
        4200: {100: False},
        # Fill ending on Floor Tom into Bar 4 downbeat Ride
        5280: {99: True},
        5520: {100: True},
        5760: {96: False, 99: False},
    }
    rep = smooth_cymbal_jitter_and_sticking_edges(hits, beat_times, beat_ticks, bar_ticks)
    assert rep["jitter_bars_smoothed"] >= 1
    assert rep["whips_fixed"] >= 1
    assert rep["fill_exits_fixed"] >= 1
    # Bar 4 downbeat now lands cleanly on Green Crash (100 cymbal)
    assert hits[5760].get(100) is False


def test_deformer_multistem_ingest_avoids_double_counting_and_preserves_granular(tmp_path: Path):
    raw_dir = tmp_path / "raw_df"
    raw_dir.mkdir()
    _write_tone_stereo(raw_dir / "drums.wav", 80.0, dur_sec=2.0, amp=0.10)
    _write_tone_stereo(raw_dir / "bass.wav", 60.0, dur_sec=2.0, amp=0.10)
    _write_tone_stereo(raw_dir / "guitar.wav", 330.0, dur_sec=2.0, amp=0.20)
    _write_tone_stereo(raw_dir / "e_guitar.wav", 330.0, dur_sec=2.0, amp=0.12)
    _write_tone_stereo(raw_dir / "ac_guitar.wav", 330.0, dur_sec=2.0, amp=0.08)
    _write_tone_stereo(raw_dir / "piano.wav", 440.0, dur_sec=2.0, amp=0.15)
    _write_tone_stereo(raw_dir / "piano_acoustic.wav", 440.0, dur_sec=2.0, amp=0.15)
    _write_tone_stereo(raw_dir / "wind.wav", 523.0, dur_sec=2.0, amp=0.12)
    _write_tone_stereo(raw_dir / "strings.wav", 220.0, dur_sec=2.0, amp=0.12)
    _write_tone_stereo(raw_dir / "pitched_perc.wav", 880.0, dur_sec=2.0, amp=0.10)
    _write_tone_stereo(raw_dir / "vocals.wav", 300.0, dur_sec=2.0, amp=0.15)
    _write_tone_stereo(raw_dir / "other.wav", 523.0, dur_sec=2.0, amp=0.12)

    out_stem = tmp_path / "stems_out"
    mix_out = tmp_path / "mix.wav"
    ac.ingest_multistem_folder(str(raw_dir), str(out_stem), str(mix_out), fold_keys_and_other_into_guitar=False)

    # Granular stems preserved verbatim
    for aux in ("e_guitar.wav", "ac_guitar.wav", "wind.wav", "strings.wav", "pitched_perc.wav"):
        assert (out_stem / aux).is_file()
    # guitar.wav RMS matches original 0.20 sine (not 0.40 double-counted!)
    g_in, _ = sf.read(str(raw_dir / "guitar.wav"), dtype="float32")
    g_out, _ = sf.read(str(out_stem / "guitar.wav"), dtype="float32")
    assert abs(float(np.sqrt(np.mean(g_in ** 2))) - float(np.sqrt(np.mean(g_out ** 2)))) < 0.005


def test_song_chart_job_and_desktop_settings_roundtrip_ensemble_mode(tmp_path: Path):
    job = SongChartJob.from_chart_hints(
        "O Holy Night",
        {"ensemble_mode": True, "target": "rb3"},
    )
    assert job.ensemble_mode is True
    assert job.group_play_drums is True
    assert job.to_dict()["ensemble_mode"] is True
    assert job.to_chart_hints_entry()["ensemble_mode"] is True

    # Desktop runtime settings + cloud_stem_client DeFormer model routing
    sys.path.insert(0, str(ROOT_DIR / "desktop_app" / "src"))
    from seven_bit_rocker.backend.cloud_stem_client import (
        VALID_REMOTE_STEM_MODEL_KEYS,
        resolve_remote_endpoint_for_model as desk_resolve,
    )
    from seven_bit_rocker.runtime.settings import AppSettings

    assert "deformer_m" in VALID_REMOTE_STEM_MODEL_KEYS
    assert desk_resolve("https://x--7br-stem-separate.us-east.modal.run", "deformer_m") == (
        "https://x--7br-deformer-separate.us-east.modal.run"
    )
    s_path = tmp_path / "settings.json"
    cfg = AppSettings(cloud_stem_model="deformer_m", default_ensemble_mode=True)
    cfg.save(s_path)
    loaded = AppSettings.load(s_path)
    assert loaded.cloud_stem_model == "deformer_m"
    assert loaded.default_ensemble_mode is True


def test_tempo_and_drums_detect_multiband_group_play_end_to_end(tmp_path: Path):
    """End-to-end smoke test of `tempo_and_drums.detect_multiband_drums(..., group_play_drums=True)`."""
    import tempo_and_drums as td

    sr = 22050
    dur = 28.0
    t_arr = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
    mix_wav = tmp_path / "mix.wav"
    sf.write(str(mix_wav), (0.18 * np.sin(2.0 * np.pi * 220.0 * t_arr)).astype(np.float32), sr)

    beat_ticks = np.arange(0, 1920 * 14 + 1, 480, dtype=np.int64)
    beat_times = beat_ticks.astype(np.float64) / (480.0 * 2.0)  # 120 BPM
    y_silent = np.zeros_like(t_arr)

    trk, counts = td.detect_multiband_drums(
        y_silent,
        sr,
        beat_times,
        beat_ticks,
        mix_wav=str(mix_wav),
        stem_dir=str(tmp_path),
        drums_dial=6,
        group_play_drums=True,
    )
    assert counts["Group_Play_Drums"] is True
    assert counts["Playable_Gems"] >= 40
    assert counts["Difficulties"]["Easy"]["gems"] > 0
    assert counts["Difficulties"]["Medium"]["gems"] > 0
    assert counts["Difficulties"]["Hard"]["gems"] > 0
    assert len(trk) > 40

