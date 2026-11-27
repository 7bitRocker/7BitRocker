"""Offline regression & equivalence tests for v6.1.1 Milestone 3 (Zero-Chart-Diff Speed Pass)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import pytakt as pt
import soundfile as sf


def test_vocals_module_does_not_eagerly_import_torch(tmp_path: Path) -> None:
    """Importing `vocals_and_harmonies` must stay lazy AND still load torch/torchaudio after `librosa.load()`."""
    wav_p = tmp_path / "tone.wav"
    sr = 22050
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    sf.write(str(wav_p), (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), sr, subtype="PCM_16")
    code = (
        "import sys, librosa, vocals_and_harmonies as vh; "
        "lazy_ok = ('torch' not in sys.modules and 'torchaudio' not in sys.modules); "
        f"librosa.load(r'{wav_p}', sr=22050, mono=True); "
        "cd = vh._get_mms_fa_char_dict(); "
        "print(int(lazy_ok), int(isinstance(cd, dict) and len(cd) > 20))"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip().splitlines()[-1].strip() == "1 1"


def test_song_audio_cache_scope_hits_invalidates_and_cleans_up(tmp_path: Path, monkeypatch) -> None:
    """Per-song audio cache deduplicates librosa.load & full-mix gate, isolates mutations, and clears on exit."""
    import human_feel_coach as hfc
    import tempo_and_drums as td

    wav_p = tmp_path / "mix.wav"
    sr = 22050
    t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    sig1 = 0.25 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    sf.write(str(wav_p), sig1, sr, subtype="PCM_16")

    real_load = librosa.load
    load_calls = {"n": 0}

    def _counting_load(*args, **kwargs):
        load_calls["n"] += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(librosa, "load", _counting_load)

    with hfc.song_audio_cache_scope():
        y1, sr1 = librosa.load(str(wav_p), sr=sr, mono=True)
        assert load_calls["n"] == 1
        y1[:] = 999.0  # Mutating returned buffer must NOT poison cache
        y2, sr2 = librosa.load(str(wav_p), sr=sr, mono=True)
        assert load_calls["n"] == 1
        assert sr1 == sr2 == sr
        assert float(np.max(np.abs(y2))) < 1.0

        rms1, fl1 = td.load_full_mix_audibility_gate(sr=sr, mix_wav=str(wav_p))
        rms1[:] = -1.0
        rms2, fl2 = td.load_full_mix_audibility_gate(sr=sr, mix_wav=str(wav_p))
        assert load_calls["n"] == 1
        assert fl1 == fl2
        assert float(np.min(rms2)) >= 0.0
        st = hfc.get_audio_cache_stats()
        assert st["active"] is True
        assert st["hits"] >= 1
        assert st["aux_hits"] == 1

        # Modify file -> stat key changes -> cache must reload fresh audio
        sig2 = 0.40 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0.0, 0.75, int(sr * 0.75), endpoint=False, dtype=np.float32))
        sf.write(str(wav_p), sig2.astype(np.float32), sr, subtype="PCM_16")
        y3, _ = librosa.load(str(wav_p), sr=sr, mono=True)
        assert load_calls["n"] == 2
        assert len(y3) > len(y2)

    st_after = hfc.get_audio_cache_stats()
    assert st_after["active"] is False
    assert st_after["entries"] == 0
    assert st_after["aux_entries"] == 0
    assert st_after["bytes"] == 0
    assert librosa.load is _counting_load


def test_vectorized_dual_band_bass_envelopes_bit_identical() -> None:
    """Vectorized `compute_dual_band_bass_envelopes()` must match the frame-by-frame loop to <= 1e-12."""
    import bass_charter as bc

    sr = 22050
    t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
    env = np.where((t % 0.4) < 0.22, np.exp(-6.0 * (t % 0.4)), 0.0)
    y = (env * (0.45 * np.sin(2.0 * np.pi * 82.4 * t) + 0.22 * np.sin(2.0 * np.pi * 330.0 * t))).astype(np.float32)

    res = bc.compute_dual_band_bass_envelopes(y, sr)
    rms_sub_180_raw = res["rms_sub_180_raw"]
    rms_sub_180_fast = res["rms_sub_180_fast"]
    rms_pluck = res["rms_pluck"]
    onset_pluck = res["onset_pluck"]
    gate_mask = res["gate_mask"]
    n_f = len(rms_pluck)

    plk_act_vals = rms_pluck[gate_mask & (rms_pluck > 1e-6)]
    plk_med = float(np.median(plk_act_vals)) if plk_act_vals.size > 0 else 1e-4
    oenv_act_vals = onset_pluck[gate_mask & (onset_pluck > 1e-6)]
    oenv_med = float(np.median(oenv_act_vals)) if oenv_act_vals.size > 0 else 1e-4
    act_180_fast = rms_sub_180_fast[gate_mask & (rms_sub_180_fast > 1e-5)]
    med_180_fast = float(np.median(act_180_fast)) if act_180_fast.size > 0 else res["median_active_sub_180_raw"]

    ref_pluck = np.ones(n_f, dtype=np.float64)
    ref_sub = np.ones(n_f, dtype=np.float64)
    for f_i in range(n_f):
        if not gate_mask[f_i]:
            continue
        w_pre0 = max(0, f_i - 6)
        w_pre1 = max(w_pre0 + 1, f_i)
        w_pk0 = max(0, f_i - 1)
        w_pk1 = min(n_f, f_i + 3)
        r_pk = float(np.max(rms_pluck[w_pk0:w_pk1]))
        r_val = max(float(np.min(rms_pluck[w_pre0:w_pre1])), 0.25 * plk_med, 1e-6)
        o_pk = float(np.max(onset_pluck[w_pk0:w_pk1]))
        o_val = max(float(np.min(onset_pluck[w_pre0:w_pre1])), 0.25 * oenv_med, 1e-6)
        ref_pluck[f_i] = max(r_pk / r_val, o_pk / o_val)

        s_tr0 = max(0, f_i - 4)
        s_tr1 = max(s_tr0 + 1, f_i)
        s_at0 = f_i
        s_at1 = min(n_f, f_i + 3)
        s_pk = float(np.max(rms_sub_180_fast[s_at0:s_at1]))
        s_val = max(float(np.min(rms_sub_180_fast[s_tr0:s_tr1])), 0.22 * med_180_fast, 1e-6)
        ref_sub[f_i] = s_pk / s_val

    assert np.allclose(res["pluck_valley_ratio"], ref_pluck, rtol=1e-12, atol=1e-12)
    assert np.allclose(res["sub_pluck_valley_ratio"], ref_sub, rtol=1e-12, atol=1e-12)


def test_ai_advisor_cache_first_zero_http_and_no_transient_fallback_cache(tmp_path: Path, monkeypatch) -> None:
    """Cache hit must avoid HTTP context calls; transient online failures must not poison cache; .env is stat-cached."""
    import fetch_instruments as fi
    from addons.ai_song_advisor import advisor, backends, context

    cache_p = tmp_path / "adv_cache.json"
    stem_dir = tmp_path / "stems"
    stem_dir.mkdir()

    http_calls = {"n": 0}

    def _boom_http(*a, **k):
        http_calls["n"] += 1
        return {"ok": False}

    monkeypatch.setattr(fi, "query_itunes_metadata", _boom_http)
    monkeypatch.setattr(fi, "query_musicbrainz_instruments_and_tags", _boom_http)
    monkeypatch.setattr(context, "query_wikipedia_song_summary", _boom_http)
    monkeypatch.setattr(fi, "analyze_stem_instrument_fingerprint", lambda d: {"stem_dir_exists": False})

    # 1. Seed a normal online response into cache
    monkeypatch.setattr(
        advisor,
        "run_backend",
        lambda *a, **k: (
            "gemini",
            {
                "metadata": {"artist": "Test", "title": "Song", "album": "", "year": "", "genre_ini": "Rock"},
                "hints": {"profile": "full_band"},
                "confidence": 0.90,
                "rationale": "ok",
                "arrangement_notes": [],
            },
        ),
    )
    first = advisor.advise_song("Test Song", stem_dir=str(stem_dir), backend="auto", offline=False, cache_path=str(cache_p))
    assert first["cached"] is False
    assert http_calls["n"] == 3  # iTunes + MB + Wiki on cold miss

    # 2. Repeat call must hit disk cache FIRST with ZERO additional HTTP calls
    second = advisor.advise_song("Test Song", stem_dir=str(stem_dir), backend="auto", offline=False, cache_path=str(cache_p))
    assert second["cached"] is True
    assert http_calls["n"] == 3

    # 3. Transient failure fallback under backend="auto", offline=False must NOT be cached
    cache_p2 = tmp_path / "adv_cache_transient.json"
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(backends, "_probe_ollama", lambda *a, **k: False)

    def _failing_gemini(*a, **k):
        raise RuntimeError("503 Service Unavailable")

    monkeypatch.setattr(backends, "_call_gemini", _failing_gemini)
    monkeypatch.setattr(advisor, "run_backend", backends.run_backend)

    r_fail = advisor.advise_song("Transient Song", stem_dir=str(stem_dir), backend="auto", offline=False, cache_path=str(cache_p2))
    assert r_fail["backend"] == "heuristic"
    assert r_fail.get("transient_fallback") is True
    assert not cache_p2.exists() or len(advisor.load_advice_cache(str(cache_p2))) == 0

    # 4. _load_dotenv_map stat-caching and invalidation on edit
    env_p = tmp_path / ".env"
    env_p.write_text("GEMINI_API_KEY=alpha\n", encoding="utf-8")
    assert backends._load_dotenv_map(str(env_p))["GEMINI_API_KEY"] == "alpha"
    env_p.write_text("GEMINI_API_KEY=beta_updated\n", encoding="utf-8")
    assert backends._load_dotenv_map(str(env_p))["GEMINI_API_KEY"] == "beta_updated"


def test_auditor_searchsorted_csc_skip_overrides_and_pk_dedup(monkeypatch) -> None:
    """Verify searchsorted CSC parity, diff_overrides skipping, bisect Medium drums, and Pro Keys dedup."""
    import auditor

    t0 = pt.EventList()
    t0.append(pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="TEST", tk=0))
    t0.append(pt.TempoEvent(t=0, value=120.0, tk=0))

    # PART GUITAR with rapid notes
    tg = pt.EventList()
    tg.append(pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="PART GUITAR", tk=1))
    for i in range(40):
        tk = 2880 + i * 120
        tg.append(pt.NoteEvent(t=tk, n=pt.Pitch(96 + (i % 5)), L=60, v=96, tk=1))

    # PART BASS
    tb = pt.EventList()
    tb.append(pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="PART BASS", tk=2))
    for i in range(20):
        tb.append(pt.NoteEvent(t=2880 + i * 240, n=pt.Pitch(96 + (i % 3)), L=60, v=96, tk=2))

    # PART DRUMS with Medium off-beat kick strictly between RH 8th hi-hats
    tdrm = pt.EventList()
    tdrm.append(pt.MetaEvent(t=0, mtype=pt.M_TRACKNAME, value="PART DRUMS", tk=3))
    tdrm.append(pt.NoteEvent(t=2880, n=pt.Pitch(98), L=60, v=96, tk=3))
    tdrm.append(pt.NoteEvent(t=3120, n=pt.Pitch(98), L=60, v=96, tk=3))
    tdrm.append(pt.NoteEvent(t=2880, n=pt.Pitch(74), L=60, v=96, tk=3))  # Med RH cym
    tdrm.append(pt.NoteEvent(t=3000, n=pt.Pitch(72), L=60, v=96, tk=3))  # Med off-beat kick (violation)
    tdrm.append(pt.NoteEvent(t=3120, n=pt.Pitch(74), L=60, v=96, tk=3))  # Med RH cym

    sc = pt.Tracks([t0, tg, tb, tdrm])

    # 1. diff_overrides skips recomputing PART GUITAR and PART BASS
    csc_calls: list[str] = []
    real_csc = auditor.compute_csc_5lane_difficulty

    def _spy_csc(score_or_path, track_name, **kwargs):
        csc_calls.append(track_name)
        return real_csc(score_or_path, track_name, **kwargs)

    monkeypatch.setattr(auditor, "compute_csc_5lane_difficulty", _spy_csc)
    tiers_full = auditor.compute_song_ini_difficulty_tiers(sc)
    assert "PART GUITAR" in csc_calls and "PART BASS" in csc_calls
    csc_calls.clear()
    tiers_fast = auditor.compute_song_ini_difficulty_tiers(
        sc,
        diff_overrides={"diff_guitar": tiers_full["diff_guitar"], "diff_bass": tiers_full["diff_bass"]},
    )
    assert "PART GUITAR" not in csc_calls and "PART BASS" not in csc_calls
    assert tiers_fast == tiers_full

    # 2. Precomputed CARV scorecard skips duplicate audit_pro_keys_tracks() call AND catches Medium drum error
    carv = auditor.compute_carv_scorecard(sc)
    pk_calls = {"n": 0}
    real_pk = auditor.audit_pro_keys_tracks

    def _spy_pk(*a, **k):
        pk_calls["n"] += 1
        return real_pk(*a, **k)

    monkeypatch.setattr(auditor, "audit_pro_keys_tracks", _spy_pk)
    inst_rep = auditor.audit_instrument_chart_and_difficulties(sc, _precomputed_carv=carv)
    assert pk_calls["n"] == 0
    assert any("Medium off-beat kick/snare" in e for e in inst_rep["instrument_errors"].get("PART DRUMS", []))


def test_human_feel_bisect_and_absent_track_ogg_skip(tmp_path: Path, monkeypatch) -> None:
    """`bisect_right` tick-to-sec matches exact piecewise integration; absent tracks skip `.ogg` chroma loads."""
    import human_feel_coach as hfc
    import mido

    fn = hfc._build_conductor_tick_to_sec_fn([(0, 120.0), (1920, 150.0), (3840, 100.0)])
    # 1920 ticks @ 120 BPM = 2.0s; +1920 ticks @ 150 BPM = 1.6s (total 3.6s); +960 ticks @ 100 BPM = 1.2s (total 4.8s)
    assert abs(fn(0) - 0.0) < 1e-9
    assert abs(fn(1920) - 2.0) < 1e-9
    assert abs(fn(3840) - 3.6) < 1e-9
    assert abs(fn(4800) - 4.8) < 1e-9

    # Build minimal MIDI with PART GUITAR only (no PART KEYS, no PART BASS)
    mf = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mf.tracks.append(t0)
    tg = mido.MidiTrack()
    tg.append(mido.MetaMessage("track_name", name="PART GUITAR", time=0))
    cur_t = 0
    for bar in range(10):
        for step in range(4):
            target_t = 1920 + bar * 1920 + step * 480
            dt = target_t - cur_t
            tg.append(mido.Message("note_on", note=96 + (step % 4), velocity=96, time=dt))
            tg.append(mido.Message("note_off", note=96 + (step % 4), velocity=0, time=60))
            cur_t = target_t + 60
    mf.tracks.append(tg)
    mid_p = tmp_path / "notes.mid"
    mf.save(str(mid_p))

    # Create dummy >8KB files for guitar.ogg, bass.ogg, keys.ogg
    for fn_ogg in ("guitar.ogg", "bass.ogg", "keys.ogg"):
        (tmp_path / fn_ogg).write_bytes(b"OggS" + b"\x00" * 10000)

    loaded_oggs: list[str] = []

    def _fake_chroma(path, total_ticks, tick_to_sec_fn, **kwargs):
        loaded_oggs.append(os.path.basename(path))
        n_bars = max(1, (total_ticks // 1920) + 1)
        arr = np.zeros((12, n_bars), dtype=np.float64)
        for b in range(n_bars):
            arr[b % 4, b] = 1.0
        return arr

    monkeypatch.setattr(hfc, "compute_bar_synchronous_chroma", _fake_chroma)
    rep = hfc.evaluate_human_feel_and_triage(str(mid_p), out_dir=str(tmp_path))
    assert rep["status"] == "ok"
    assert loaded_oggs == ["guitar.ogg"]


def test_autocharter_single_demucs_split_stereo_and_sha256_cache(tmp_path: Path, monkeypatch) -> None:
    """Split-stereo Demucs must invoke `demucs` once with `[wav_l, wav_r]`; sha256 cache invalidates on edit."""
    import autocharter as ac

    sr = 44100
    stereo = np.zeros((sr // 4, 2), dtype=np.float32)
    stereo[:, 0] = 0.2
    stereo[:, 1] = -0.2
    src_wav = tmp_path / "stereo_mix.wav"
    sf.write(str(src_wav), stereo, sr, subtype="PCM_16")
    stem_dir = tmp_path / "stems_out"
    stem_dir.mkdir()

    monkeypatch.setattr(ac, "DEMUCS_OUT_ROOT", str(tmp_path))

    demucs_cmds: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        demucs_cmds.append(list(cmd))
        out_idx = cmd.index("-o") + 1
        out_root = cmd[out_idx]
        for wav_in in cmd[out_idx + 1 :]:
            tag = os.path.splitext(os.path.basename(wav_in))[0]
            d_out = os.path.join(out_root, "htdemucs_ft", tag)
            os.makedirs(d_out, exist_ok=True)
            for fn in ("drums.wav", "bass.wav", "other.wav", "vocals.wav"):
                sf.write(os.path.join(d_out, fn), stereo, sr, subtype="PCM_16")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ac.subprocess, "run", _fake_run)
    ok = ac.separate_split_stereo_stems(str(src_wav), str(stem_dir), demucs_exe="fake_demucs", threads=2)
    assert ok is True
    assert len(demucs_cmds) == 1
    assert any(arg.endswith("_splitL.wav") for arg in demucs_cmds[0])
    assert any(arg.endswith("_splitR.wav") for arg in demucs_cmds[0])
    assert (stem_dir / "guitar.wav").is_file()

    # SHA-256 cache + invalidation
    f_p = tmp_path / "sample.txt"
    f_p.write_text("hello", encoding="utf-8")
    h1 = ac._file_sha256_short(str(f_p))
    assert len(h1) == 16
    assert ac._file_sha256_short(str(f_p)) == h1
    f_p.write_text("hello world updated", encoding="utf-8")
    h2 = ac._file_sha256_short(str(f_p))
    assert h2 != h1


def test_stitch_album_ffmpeg_pipe_streaming_no_temp_wav(tmp_path: Path, monkeypatch) -> None:
    """`stitch_audio_stems()` streams f32le PCM directly to ffmpeg stdin without creating temp WAV files."""
    import stitch_album as sa

    sr = 44100
    n_frames = 4410  # 0.1s per song
    pkg1 = tmp_path / "pkg1"
    pkg2 = tmp_path / "pkg2"
    out_dir = tmp_path / "stitched"
    pkg1.mkdir()
    pkg2.mkdir()
    out_dir.mkdir()

    # Write small dummy .ogg placeholders and mock sf.info + _decode_ogg_segment
    for pkg in (pkg1, pkg2):
        (pkg / "song.ogg").write_bytes(b"OggS" + b"\x00" * 64)
        (pkg / "guitar.ogg").write_bytes(b"OggS" + b"\x00" * 64)

    class _FakeInfo:
        frames = n_frames
        samplerate = sr

    monkeypatch.setattr(sa.sf, "info", lambda p: _FakeInfo())
    monkeypatch.setattr(
        sa,
        "_decode_ogg_segment",
        lambda path, target_frames, target_sr=44100: np.full((target_frames, 2), 0.1, dtype=np.float32),
    )
    monkeypatch.setattr(sa, "find_ffmpeg_executable", lambda: "fake_ffmpeg")

    seen_cmds: list[list[str]] = []
    seen_bytes: dict[str, int] = {}

    class _FakeStdin:
        def __init__(self, key: str):
            self.key = key
            self.total = 0

        def write(self, data: bytes) -> int:
            self.total += len(data)
            return len(data)

        def close(self) -> None:
            seen_bytes[self.key] = self.total

    class _FakeStderr:
        def read(self) -> bytes:
            return b""

    class _FakePopen:
        def __init__(self, cmd, stdin=None, stderr=None):
            seen_cmds.append(list(cmd))
            out_path = cmd[-1]
            self._out_path = out_path
            self.stdin = _FakeStdin(os.path.basename(out_path))
            self.stderr = _FakeStderr()

        def wait(self) -> int:
            Path(self._out_path).write_bytes(b"OggS" + b"\x00" * 128)
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(sa.subprocess, "Popen", _FakePopen)
    info = sa.stitch_audio_stems([str(pkg1), str(pkg2)], str(out_dir), target_sr=sr, reuse_audio=False)
    assert info["total_frames"] == 2 * n_frames
    assert len(seen_cmds) == 2
    for cmd in seen_cmds:
        assert "-f" in cmd and "f32le" in cmd and "pipe:0" in cmd
    # 2 tracks * 4410 frames * 2 channels * 4 bytes/float32 = 70560 bytes per stem
    assert seen_bytes["song.ogg"] == 2 * n_frames * 2 * 4
    assert seen_bytes["guitar.ogg"] == 2 * n_frames * 2 * 4
    assert (out_dir / "song.ogg").is_file()
    assert (out_dir / "guitar.ogg").is_file()
    assert list(out_dir.glob("*.wav")) == []
