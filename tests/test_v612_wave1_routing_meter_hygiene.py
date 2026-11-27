"""Wave 1 (v6.1.2) regression tests: solo-piano gate, 4/4 meter guard, post-gap CAT floor, AI_MODE & LRCLIB retry."""
from __future__ import annotations

import os
import urllib.error
import numpy as np
from pytakt.event import MetaEvent, NoteEvent, TempoEvent
from pytakt.score import EventList
from pytakt.constants import M_EOT, M_TEXT, M_TRACKNAME

import auditor
import fetch_lyrics as fl
import guitar_and_bass as gab
import tempo_and_drums as td


def test_preflight_auto_solo_piano_gate_and_non_trigger(tmp_path):
    """Solo-piano ballads auto-disable Guitar & Bass without folding into Keys; mixed ballads stay full."""
    luckiest_info = {
        "guitar": {"rms": 0.0051},
        "bass": {"rms": 0.0001},
        "drums": {"rms": 0.0004},
        "piano": {"rms": 0.0669},
        "other": {"rms": 0.0243},
        "vocals": {"rms": 0.0450},
    }
    routing = gab.detect_preflight_stem_routing(
        stem_dir=str(tmp_path),
        stem_info=luckiest_info,
        resolved_hints={},
    )
    assert routing["auto_solo_piano"] is True
    assert routing["guitar_enabled"] is False
    assert routing["bass_enabled"] is False
    assert routing["bass_mode"] == "disabled"
    assert routing["keys_enabled"] is True
    assert routing["fold_guitar_into_keys"] is False

    # Mixed orchestral ballad (Have Yourself) must NOT trigger auto_solo_piano
    have_yourself_info = {
        "guitar": {"rms": 0.0155},
        "bass": {"rms": 0.0223},
        "drums": {"rms": 0.0096},
        "piano": {"rms": 0.0084},
        "other": {"rms": 0.0293},
        "vocals": {"rms": 0.0500},
    }
    routing_hy = gab.detect_preflight_stem_routing(
        stem_dir=str(tmp_path),
        stem_info=have_yourself_info,
        resolved_hints={},
    )
    assert routing_hy["auto_solo_piano"] is False
    assert routing_hy["guitar_enabled"] is True
    assert routing_hy["bass_enabled"] is True


def test_meter_guard_prevents_4_4_ternary_groove_flip_while_keeping_waltz():
    """A 4/4 pulse with subtle 3-beat harmonic drift stays 4/4, while a clear 3/4 waltz stays 3/4."""
    sr = 22050
    bpm = 108.0
    per = 60.0 / bpm
    n_beats = 48
    bt = np.arange(n_beats, dtype=np.float64) * per
    dur_s = bt[-1] + per
    t = np.arange(int(round(dur_s * sr)), dtype=np.float32) / float(sr)

    # 3/4 waltz: strong low kick on beat 0 mod 3, light snare/chick on beats 1 & 2 mod 3
    y_waltz = np.zeros_like(t)
    for k, b_t in enumerate(bt):
        idx = int(round(b_t * sr))
        env = np.exp(-np.arange(int(0.08 * sr)) / (0.018 * sr))
        if k % 3 == 0:
            amp, freq = 0.85, 75.0
        else:
            amp, freq = 0.34, 800.0
        seg = amp * env * np.sin(2.0 * np.pi * freq * np.arange(len(env)) / sr)
        n_cp = min(len(seg), len(y_waltz) - idx)
        y_waltz[idx : idx + n_cp] += seg[:n_cp].astype(np.float32)
    res_w = td.detect_meter_and_downbeats(y_waltz, sr=sr, core_beats=bt, global_bpm=bpm)
    assert (res_w["time_sig_num"], res_w["time_sig_den"]) == (3, 4)

    # 4/4 track: clear 4-beat kick/snare backbeat (beats 0, 2 kick; beats 1, 3 snare)
    y_rock = np.zeros_like(t)
    for k, b_t in enumerate(bt):
        idx = int(round(b_t * sr))
        env = np.exp(-np.arange(int(0.08 * sr)) / (0.018 * sr))
        freq = 75.0 if (k % 2 == 0) else 800.0
        amp = 0.70 if (k % 4 == 0) else (0.55 if (k % 2 == 1) else 0.40)
        seg = amp * env * np.sin(2.0 * np.pi * freq * np.arange(len(env)) / sr)
        n_cp = min(len(seg), len(y_rock) - idx)
        y_rock[idx : idx + n_cp] += seg[:n_cp].astype(np.float32)
    res_r = td.detect_meter_and_downbeats(y_rock, sr=sr, core_beats=bt, global_bpm=bpm)
    assert (res_r["time_sig_num"], res_r["time_sig_den"]) == (4, 4)


def test_auditor_post_gap_cat_sustain_floor_at_fast_bpm(tmp_path):
    """At 180 BPM (min_elig=600, gap=240 -> post-gap floor 360t), L=360 passes cleanly while L=250 warns."""
    def _build_score(sus_len: int) -> str:
        t0 = 480 * 16  # 16 beats at 180 BPM (~5.33s >= 2.50s)
        t1 = t0 + sus_len + 240
        t2 = t1 + 480
        end_t = t2 + 480
        tr0 = EventList([
            MetaEvent(0, M_TRACKNAME, "CONDUCTOR", tk=0),
            TempoEvent(0, 180.0, tk=0),
            MetaEvent(end_t, M_TEXT, "[end]", tk=0),
            MetaEvent(end_t, M_EOT, b"", tk=0),
        ], duration=end_t)
        tr1 = EventList([
            MetaEvent(0, M_TRACKNAME, "PART GUITAR", tk=1),
            NoteEvent(t0, 96, sus_len, 96, tk=1, ch=1),
            NoteEvent(t1, 97, 60, 96, tk=1, ch=1),
            NoteEvent(t2, 98, 60, 96, tk=1, ch=1),
            NoteEvent(t0, 72, sus_len, 96, tk=1, ch=1),
            NoteEvent(t1, 73, 60, 96, tk=1, ch=1),
            NoteEvent(t2, 74, 60, 96, tk=1, ch=1),
            MetaEvent(end_t, M_EOT, b"", tk=1),
        ], duration=end_t)
        out_mid = tmp_path / f"test_{sus_len}.mid"
        (tr0 & tr1).writesmf(str(out_mid))
        return str(out_mid)

    import pytakt as pt
    rep_ok = auditor.audit_instrument_chart_and_difficulties(pt.readsmf(_build_score(360)))
    assert not any("post-gap CAT floor" in w for w in rep_ok["warnings"]), rep_ok["warnings"]

    rep_short = auditor.audit_instrument_chart_and_difficulties(pt.readsmf(_build_score(250)))
    assert any("below 360t post-gap CAT floor" in w for w in rep_short["warnings"]), rep_short["warnings"]


def test_detect_ai_music_profile_rejects_bass_forward_rock_accepts_ducked_ai():
    """Bass-forward rock with active aux stems (e.g., The Distance) stays ai_mode=False; vocal-ducked AI stays True."""
    rock_info = {
        "guitar": {"rms": 0.0408, "win_rms": [0.04] * 10},
        "bass": {"rms": 0.1078, "win_rms": [0.10] * 10},
        "piano": {"rms": 0.0001, "win_rms": [0.0001] * 10},
        "other": {"rms": 0.0330, "crest": 2.58, "win_rms": [0.03] * 10},
        "vocals": {"rms": 0.0709, "win_rms": [0.07] * 10},
        "vocal_duck_ratio": 0.349,
    }
    # Force fallback summary branch where vocal_duck_ratio=0.349 & aux ratio=0.222
    rock_info_summary = {
        "guitar": {"rms": 0.0408, "active": True, "active_ratio": 0.78},
        "bass": {"rms": 0.1078, "active": True, "active_ratio": 0.92},
        "piano": {"rms": 0.0001},
        "other": {"rms": 0.0330, "crest": 2.58},
        "vocals": {"rms": 0.0709, "active": True, "active_ratio": 0.85},
        "vocal_duck_ratio": 0.349,
    }
    res_rock = gab.detect_ai_music_profile("dummy_rock", rock_info_summary, ai_mode_arg="auto")
    assert res_rock["ai_mode"] is False

    ai_info_summary = {
        "guitar": {"rms": 0.0372, "active": True, "active_ratio": 0.95},
        "bass": {"rms": 0.0716, "active": True, "active_ratio": 0.94},
        "piano": {"rms": 0.0038},
        "other": {"rms": 0.0030, "crest": 2.28},
        "vocals": {"rms": 0.0558, "active": True, "active_ratio": 0.85},
        "vocal_duck_ratio": 0.762,
    }
    res_ai = gab.detect_ai_music_profile("dummy_ai", ai_info_summary, ai_mode_arg="auto")
    assert res_ai["ai_mode"] is True


def test_lrclib_network_error_flagged_to_avoid_permanent_lockout(tmp_path, monkeypatch):
    """Transient HTTP 503/network outages flag network_error=True so .lrclib_checked is not cached."""
    stem_dir = tmp_path / "stems" / "SongX"
    stem_dir.mkdir(parents=True)
    wav_p = tmp_path / "SongX.wav"
    wav_p.write_bytes(b"RIFF")

    def _boom(*args, **kwargs):
        raise urllib.error.URLError("temporary network outage")

    monkeypatch.setattr(fl, "_http_get_json", _boom)
    monkeypatch.setattr(fl, "extract_audio_metadata", lambda *a, **kw: {"name": "SongX", "artist": "ArtistX", "album": ""})
    monkeypatch.setattr(fl, "get_unpadded_track_duration_sec", lambda *a, **kw: 200.0)

    res = fl.fetch_and_save_for_song(
        {"id": "SongX", "stem_dir": str(stem_dir), "audio_path": str(wav_p)},
        overwrite=False,
    )
    assert res["found"] is False
    assert res["network_error"] is True
