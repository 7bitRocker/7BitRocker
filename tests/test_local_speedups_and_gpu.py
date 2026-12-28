"""Regression & bit-exactness tests for zero-diff local DSP speedups, GPU auto-detect, and cloud templates."""

from __future__ import annotations

import ast
import io
import json
import threading
from pathlib import Path

import librosa
import numpy as np
import pytest
import pytakt as pt
import soundfile as sf


def test_native_waveform_single_read_cache_across_sr_mono_and_2d(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading the same WAV across multiple sample rates, mono/stereo, and `load_cached_audio_2d` hits disk ONCE and stays bit-exact."""
    import human_feel_coach as hfc

    sr_native = 44100
    t = np.linspace(0.0, 0.6, int(sr_native * 0.6), endpoint=False, dtype=np.float32)
    left = (0.30 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    right = (0.20 * np.cos(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    stereo = np.column_stack([left, right])
    wav_p = tmp_path / "stem_stereo.wav"
    sf.write(str(wav_p), stereo, sr_native, subtype="PCM_16")

    # Compute ground-truth uncached outputs first
    ref_44k_m, _ = librosa.load(str(wav_p), sr=44100, mono=True)
    ref_22k_st, _ = librosa.load(str(wav_p), sr=22050, mono=False)
    ref_22k_m, _ = librosa.load(str(wav_p), sr=22050, mono=True)
    ref_11k_m, _ = librosa.load(str(wav_p), sr=11025, mono=True)
    ref_2d, ref_2d_sr = sf.read(str(wav_p), dtype="float32", always_2d=True)

    real_load = librosa.load
    disk_loads = {"n": 0}

    def _spy_load(*args, **kwargs):
        disk_loads["n"] += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(librosa, "load", _spy_load)

    with hfc.song_audio_cache_scope():
        got_11k_m, sr1 = librosa.load(str(wav_p), sr=11025, mono=True)
        got_22k_st, sr2 = librosa.load(str(wav_p), sr=22050, mono=False)
        got_22k_m, sr3 = librosa.load(str(wav_p), sr=22050, mono=True)
        got_44k_m, sr4 = librosa.load(str(wav_p), sr=44100, mono=True)
        got_2d, sr5 = hfc.load_cached_audio_2d(wav_p)

        assert disk_loads["n"] == 1
        assert (sr1, sr2, sr3, sr4, sr5) == (11025, 22050, 22050, 44100, ref_2d_sr)
        assert np.array_equal(got_11k_m, ref_11k_m)
        assert np.array_equal(got_22k_st, ref_22k_st)
        assert np.array_equal(got_22k_m, ref_22k_m)
        assert np.array_equal(got_44k_m, ref_44k_m)
        assert np.array_equal(got_2d, ref_2d)

        # Child thread inside active scope also reuses shared native waveform without disk I/O
        child_ok: list[bool] = []

        def _child_reader() -> None:
            with hfc.song_audio_cache_scope():
                c_y, _ = librosa.load(str(wav_p), sr=22050, mono=True)
                child_ok.append(bool(np.array_equal(c_y, ref_22k_m)))

        th = threading.Thread(target=_child_reader)
        th.start()
        th.join()
        assert child_ok == [True]
        assert disk_loads["n"] == 1

    st_end = hfc.get_audio_cache_stats()
    assert st_end["active"] is False
    assert st_end["entries"] == 0
    assert st_end["bytes"] == 0


def test_pre_dial_cqt_cache_bit_exact_on_guitar_and_bass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_pre_dial_cache` must skip redundant audio/CQT prep on Auto-Dial retries while returning identical events."""
    import bass_charter as bc
    import guitar_charter as gc

    sr = 22050
    dur = 8.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # Periodic plucked guitar & sub-bass test stems
    pluck_env = np.exp(-9.0 * (t % 0.5)).astype(np.float32)
    y_gtr = (0.35 * pluck_env * (np.sin(2 * np.pi * 220.0 * t) + 0.4 * np.sin(2 * np.pi * 440.0 * t))).astype(np.float32)
    y_bas = (0.40 * pluck_env * (np.sin(2 * np.pi * 82.4 * t) + 0.35 * np.sin(2 * np.pi * 164.8 * t))).astype(np.float32)

    gtr_wav = tmp_path / "guitar.wav"
    bas_wav = tmp_path / "bass.wav"
    mix_wav = tmp_path / "mix.wav"
    sf.write(str(gtr_wav), y_gtr, sr, subtype="PCM_16")
    sf.write(str(bas_wav), y_bas, sr, subtype="PCM_16")
    sf.write(str(mix_wav), np.clip(y_gtr + y_bas, -0.95, 0.95), sr, subtype="PCM_16")

    beat_times = np.arange(0.0, dur + 0.01, 0.5, dtype=np.float64)
    beat_ticks = (np.arange(len(beat_times), dtype=np.int64) * 480)

    # 1. Guitar Auto-Dial cache parity (dial 5 -> dial 4 vs cold dial 4)
    prep_calls = {"n": 0}
    orig_prep = gc._prepare_guitar_composite_audio

    def _spy_prep(*a, **kw):
        prep_calls["n"] += 1
        return orig_prep(*a, **kw)

    monkeypatch.setattr(gc, "_prepare_guitar_composite_audio", _spy_prep)

    g_cache: dict = {}
    _ = gc.extract_guitar_cqt_notes(
        wav_path=str(gtr_wav),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=str(mix_wav),
        guitar_dial=5,
        _pre_dial_cache=g_cache,
    )
    assert prep_calls["n"] == 1
    cached_d4 = gc.extract_guitar_cqt_notes(
        wav_path=str(gtr_wav),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=str(mix_wav),
        guitar_dial=4,
        _pre_dial_cache=g_cache,
    )
    assert prep_calls["n"] == 1  # Zero re-execution of _prepare_guitar_composite_audio!

    cold_d4 = gc.extract_guitar_cqt_notes(
        wav_path=str(gtr_wav),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=str(mix_wav),
        guitar_dial=4,
    )
    assert prep_calls["n"] == 2
    assert [(e["tick"], e["pitches"], e["raw_dur"]) for e in cached_d4] == [
        (e["tick"], e["pitches"], e["raw_dur"]) for e in cold_d4
    ]

    # 2. Bass Auto-Dial cache parity (dial 5 -> dial 4 vs cold dial 4)
    b_cache: dict = {}
    _ = bc.extract_bass_f0_notes(
        wav_path=str(bas_wav),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=str(mix_wav),
        bass_dial=5,
        _pre_dial_cache=b_cache,
    )
    cached_b4 = bc.extract_bass_f0_notes(
        wav_path=str(bas_wav),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=str(mix_wav),
        bass_dial=4,
        _pre_dial_cache=b_cache,
    )
    cold_b4 = bc.extract_bass_f0_notes(
        wav_path=str(bas_wav),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        mix_wav=str(mix_wav),
        bass_dial=4,
    )
    assert [(e["tick"], e["pitches"], e["raw_dur"]) for e in cached_b4] == [
        (e["tick"], e["pitches"], e["raw_dur"]) for e in cold_b4
    ]


def test_thread_scoped_stream_router_and_precomputed_vocals_remap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent thread stdout capture must stay isolated, and precomputed vocal tracks must remap `tk` cleanly."""
    import autocharter as ac
    import package_song as ps

    main_out, main_err = io.StringIO(), io.StringIO()
    bg_out, bg_err = io.StringIO(), io.StringIO()
    barrier = threading.Barrier(2)

    def _bg_printer() -> None:
        with ac._capture_thread_streams(bg_out, bg_err):
            barrier.wait(timeout=3.0)
            print("VOCAL_BG_LINE")

    with ac._capture_thread_streams(main_out, main_err):
        th = threading.Thread(target=_bg_printer)
        th.start()
        barrier.wait(timeout=3.0)
        print("STAGE3_MAIN_LINE")
        th.join(timeout=3.0)

    assert main_out.getvalue().strip() == "STAGE3_MAIN_LINE"
    assert bg_out.getvalue().strip() == "VOCAL_BG_LINE"

    # Verify vocal track number remapping (100, 101 -> 5, 6)
    trk_v = pt.EventList(
        [pt.MetaEvent(0, pt.M_TRACKNAME, "PART VOCALS", tk=100), pt.NoteEvent(1920, pt.Pitch(60), 240, 96, tk=100)],
        duration=3840,
    )
    trk_h1 = pt.EventList(
        [pt.MetaEvent(0, pt.M_TRACKNAME, "HARM1", tk=101), pt.NoteEvent(1920, pt.Pitch(60), 240, 96, tk=101)],
        duration=3840,
    )
    remapped = ps._remap_vocal_tracks_start_tk([trk_v, trk_h1], start_tk=5)
    assert all(int(ev.tk) == 5 for ev in remapped[0])
    assert all(int(ev.tk) == 6 for ev in remapped[1])
    # Original cached EventLists untouched
    assert all(int(ev.tk) == 100 for ev in trk_v)

    # Verify GPU accelerator env toggle & cloud templates parse cleanly
    monkeypatch.setenv("AUTOCHARTER_DEVICE", "cpu")
    dev_k, _ = ac.detect_local_torch_accelerator()
    assert dev_k == "cpu"
    assert ac._demucs_device_args() == []

    repo_root = Path(__file__).resolve().parent.parent
    colab_nb = repo_root / "cloud_worker" / "7Bit_Rocker_Colab_GPU_Stemmer.ipynb"
    modal_py = repo_root / "cloud_worker" / "modal_stem_worker.py"
    assert colab_nb.is_file()
    nb_data = json.loads(colab_nb.read_text(encoding="utf-8"))
    assert nb_data.get("nbformat") == 4 and len(nb_data.get("cells", [])) >= 3
    assert modal_py.is_file()
    ast.parse(modal_py.read_text(encoding="utf-8"), filename=str(modal_py))


def test_hardware_smart_local_stem_mode_and_stem_pack_manifest_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`auto` selects `bs_roformer_sw` on CUDA + `audio_separator`, `6s` on CPU or Commercial Edition, and honors explicit overrides."""
    import autocharter as ac

    monkeypatch.delenv("SEVENBR_EDITION", raising=False)

    # 1. CPU fallback -> htdemucs_6s ("6s")
    monkeypatch.setattr(ac, "detect_local_torch_accelerator", lambda: ("cpu", "CPU"))
    monkeypatch.setattr(ac, "has_local_audio_separator", lambda: True)
    assert ac.resolve_effective_local_stem_mode("auto") == ("6s", False)

    # 2. Local CUDA GPU + audio_separator -> BS-Roformer-SW ("bs_roformer_sw")
    monkeypatch.setattr(ac, "detect_local_torch_accelerator", lambda: ("cuda", "CUDA (RTX 4070)"))
    monkeypatch.setattr(ac, "has_local_audio_separator", lambda: True)
    assert ac.resolve_effective_local_stem_mode("auto") == ("bs_roformer_sw", False)

    # 3. Local CUDA GPU without audio_separator -> fallback to "6s"
    monkeypatch.setattr(ac, "has_local_audio_separator", lambda: False)
    assert ac.resolve_effective_local_stem_mode("auto") == ("6s", False)

    # 4. Explicit overrides
    assert ac.resolve_effective_local_stem_mode("roformer") == ("bs_roformer_sw", True)
    assert ac.resolve_effective_local_stem_mode("6s", explicit=True) == ("6s", True)

    # 5. Commercial Edition guard blocks local BS-Roformer-SW execution and forces "auto" -> "6s"
    monkeypatch.setenv("SEVENBR_EDITION", "commercial")
    monkeypatch.setattr(ac, "has_local_audio_separator", lambda: False)
    assert ac.resolve_effective_local_stem_mode("auto") == ("6s", False)
    dummy_src = tmp_path / "song.wav"
    dummy_src.write_bytes(b"RIFF")
    with pytest.raises(RuntimeError, match="Commercial Edition"):
        ac.separate_bs_roformer_sw_stems(str(dummy_src), str(tmp_path / "stems"))
    monkeypatch.delenv("SEVENBR_EDITION", raising=False)

    # 6. 7br_stem_pack.json manifest mode inference keeps full-mix bleed guards active on Colab / Modal stem packs
    studio_dir = tmp_path / "studio_multitrack"
    studio_dir.mkdir()
    assert ac._infer_raw_stems_mode(str(studio_dir)) == "multistem"

    roformer_pack = tmp_path / "colab_roformer_pack"
    roformer_pack.mkdir()
    (roformer_pack / "7br_stem_pack.json").write_text(
        json.dumps({"model": "BS-Roformer-SW.ckpt", "format": "flac"}), encoding="utf-8"
    )
    assert ac._infer_raw_stems_mode(str(roformer_pack)) == "bs_roformer_sw"

    demucs_pack = tmp_path / "colab_demucs_pack"
    demucs_pack.mkdir()
    (demucs_pack / "7br_stem_pack.json").write_text(
        json.dumps({"model": "htdemucs_6s.yaml", "format": "flac"}), encoding="utf-8"
    )
    assert ac._infer_raw_stems_mode(str(demucs_pack)) == "6s"

    # 7. CLI `resolve_configured_remote_gpu_stemmer` reads opt-in 7BR settings.json cleanly
    fake_settings = tmp_path / "settings.json"
    fake_settings.write_text(
        json.dumps(
            {
                "use_cloud_stem_endpoint": True,
                "cloud_stem_endpoint_url": "https://user--7br-stem-separate.us-east.modal.run",
                "cloud_stem_auth_token": "wk-123:ws-456",
                "cloud_stem_model": "bs_roformer_sw",
            }
        ),
        encoding="utf-8",
    )
    rem_cfg = ac.resolve_configured_remote_gpu_stemmer(str(fake_settings))
    assert rem_cfg is not None
    assert rem_cfg["model"] == "bs_roformer_sw"
    assert ac._build_remote_gpu_auth_headers(rem_cfg["token"]) == {
        "Modal-Key": "wk-123",
        "Modal-Secret": "ws-456",
    }


def test_modal_worker_uses_wav_for_separator_and_encodes_pcm16_flac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`separate_audio_bytes_to_stem_zip` must pre-decode compressed uploads to PCM_16 WAV and pass output_format='WAV'."""
    import shutil
    import subprocess
    import sys
    import types
    import zipfile

    from cloud_worker import modal_stem_worker as msw

    init_calls: list[dict[str, object]] = []
    seen_sep_inputs: list[tuple[str, str, str]] = []

    class _FakeSeparator:
        def __init__(self, **kwargs: object) -> None:
            init_calls.append(dict(kwargs))
            self.output_dir = Path(str(kwargs["output_dir"]))

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, src_path: str) -> list[str]:
            in_info = sf.info(src_path)
            seen_sep_inputs.append((Path(src_path).suffix.lower(), in_info.format, in_info.subtype))
            sr = 44100
            pcm = np.zeros((sr // 10, 2), dtype=np.float32)
            pcm[:100, :] = 0.1
            stem_tags = ("Vocals", "Drums", "Bass", "Guitar", "Piano", "Other")
            outs: list[str] = []
            for tag in stem_tags:
                out_p = self.output_dir / f"input_({tag})_BS-Roformer-SW.wav"
                sf.write(str(out_p), pcm, sr, format="WAV", subtype="FLOAT")
                outs.append(str(out_p))
            return outs

    fake_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = _FakeSeparator  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    src_sr = 44100
    t_arr = np.linspace(0.0, 0.2, int(src_sr * 0.2), endpoint=False, dtype=np.float32)
    tone = np.column_stack([0.2 * np.sin(2.0 * np.pi * 440.0 * t_arr)] * 2)
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        raw_wav = tmp_path / "src.wav"
        raw_mp3 = tmp_path / "02 Scrooge.Mp3"
        sf.write(str(raw_wav), tone, src_sr, format="WAV", subtype="PCM_16")
        subprocess.run(
            [ffmpeg_exe, "-y", "-v", "error", "-i", str(raw_wav), "-codec:a", "libmp3lame", "-b:a", "128k", str(raw_mp3)],
            check=True,
        )
        audio_bytes = raw_mp3.read_bytes()
        upload_name = "02 Scrooge.Mp3"
    else:
        raw_ogg = tmp_path / "02 Scrooge.ogg"
        sf.write(str(raw_ogg), tone, src_sr, format="OGG", subtype="VORBIS")
        audio_bytes = raw_ogg.read_bytes()
        upload_name = "02 Scrooge.ogg"

    zip_bytes, manifest = msw.separate_audio_bytes_to_stem_zip(
        audio_bytes=audio_bytes,
        filename=upload_name,
        model_key="bs_roformer_sw",
        stem_format="flac",
        model_cache_dir=str(tmp_path / "models"),
    )

    assert len(init_calls) == 1
    assert init_calls[0]["output_format"] == "WAV"
    assert init_calls[0]["use_soundfile"] is True
    assert seen_sep_inputs == [(".wav", "WAV", "PCM_16")]
    assert manifest["format"] == "flac"

    unpack_dir = tmp_path / "unpacked"
    unpack_dir.mkdir()
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        expected_roles = ("vocals", "drums", "bass", "guitar", "piano", "other")
        assert "7br_stem_pack.json" in names
        for role in expected_roles:
            assert f"{role}.flac" in names
        zf.extract("bass.flac", unpack_dir)

    info = sf.info(str(unpack_dir / "bass.flac"))
    assert info.format == "FLAC"
    assert info.subtype == "PCM_16"


def test_modal_worker_hybrid_demucs_bass_rescue_and_deformer_packing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify hybrid Demucs bass gap detection/splicing AND DeFormer 12-stem canonical+granular packing."""
    import zipfile

    from cloud_worker import modal_stem_worker as msw

    sr = 44100
    dur_s = 30
    n = sr * dur_s
    t = np.arange(n, dtype=np.float32) / float(sr)

    # BS-Roformer-SW bass: silent for 0..20s (20s >= 12s dropout!), active for 20..30s
    bsr_bass = np.zeros((n, 2), dtype=np.float32)
    bsr_bass[20 * sr :, :] = 0.14 * np.sin(2.0 * np.pi * 82.4 * t[20 * sr :])[:, None]

    # Demucs bass: silent 0..5s (true solo guitar intro!), active 5..20s (15s real bass!), plus 1s stray bump at 2s
    dem_bass = np.zeros((n, 2), dtype=np.float32)
    dem_bass[2 * sr : 3 * sr, :] = 0.05 * np.sin(2.0 * np.pi * 82.4 * t[2 * sr : 3 * sr])[:, None]
    dem_bass[5 * sr : 20 * sr, :] = 0.12 * np.sin(2.0 * np.pi * 82.4 * t[5 * sr : 20 * sr])[:, None]

    gtr = (0.10 * np.sin(2.0 * np.pi * 330.0 * t))[:, None].repeat(2, axis=1)
    drm = (0.08 * np.sin(2.0 * np.pi * 140.0 * t))[:, None].repeat(2, axis=1)

    bsr_b_p = tmp_path / "bsr_bass.wav"
    dem_b_p = tmp_path / "dem_bass.wav"
    gtr_p = tmp_path / "guitar.wav"
    drm_p = tmp_path / "drums.wav"
    out_b_p = tmp_path / "rescued_bass.wav"
    sf.write(str(bsr_b_p), bsr_bass, sr, subtype="FLOAT")
    sf.write(str(dem_b_p), dem_bass, sr, subtype="FLOAT")
    sf.write(str(gtr_p), gtr, sr, subtype="FLOAT")
    sf.write(str(drm_p), drm, sr, subtype="FLOAT")

    gap_info = msw._detect_bsr_bass_dropout_needing_demucs(
        {"bass": str(bsr_b_p), "guitar": str(gtr_p), "drums": str(drm_p)}
    )
    assert gap_info["needs_rescue"] is True
    assert gap_info["max_contig_silent_sec"] >= 18

    spliced_sec = msw._splice_demucs_bass_into_silent_gaps(str(bsr_b_p), str(dem_b_p), str(out_b_p))
    assert 14.0 <= spliced_sec <= 16.0
    rescued, _ = sf.read(str(out_b_p), dtype="float32", always_2d=True)
    # 0..4s must stay silent (stray 1s bump at 2s ignored by >= 3.0s run guard!)
    assert float(np.sqrt(np.mean(rescued[: 4 * sr] ** 2))) < 0.001
    # 6..19s must carry Demucs bass cleanly
    assert float(np.sqrt(np.mean(rescued[6 * sr : 19 * sr] ** 2))) >= 0.06
    # 21..29s must preserve original BS-Roformer-SW bass cleanly
    assert float(np.sqrt(np.mean(rescued[21 * sr : 29 * sr] ** 2))) >= 0.08

    # Drum-bleed veto: if Demucs bass is simply the identical resonant floor-tom/kick waveform
    # already present in BS-Roformer-SW drums.wav (corr >= 0.30), splice MUST reject it (0.0s)!
    dem_bleed = drm.copy()
    dem_bleed[: 5 * sr, :] = 0.0
    dem_bleed[20 * sr :, :] = 0.0
    dem_bleed_p = tmp_path / "dem_bass_bleed.wav"
    out_bleed_p = tmp_path / "rescued_bleed.wav"
    sf.write(str(dem_bleed_p), dem_bleed, sr, subtype="FLOAT")
    spliced_bleed = msw._splice_demucs_bass_into_silent_gaps(
        str(bsr_b_p), str(dem_bleed_p), str(out_bleed_p), bsr_drums_path=str(drm_p)
    )
    assert spliced_bleed == 0.0

    # Real bass played AT THE SAME TIME as drums (uncorrelated phase/frequency) MUST still pass!
    out_real_with_drm = tmp_path / "rescued_real_with_drm.wav"
    spliced_real_drm = msw._splice_demucs_bass_into_silent_gaps(
        str(bsr_b_p), str(dem_b_p), str(out_real_with_drm), bsr_drums_path=str(drm_p)
    )
    assert 14.0 <= spliced_real_drm <= 16.0

    # End-to-end mocked DeFormer 12-stem export packs 6 canonical + 9 granular FLACs cleanly
    import sys
    import types

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    def _fake_deformer_12(audio_wav_path: str, out_dir: str, model_key: str, model_cache_dir: str, is_cuda: bool):
        assert model_key == "deformer_m"
        pcm_s = np.zeros((sr // 10, 2), dtype=np.float32)
        pcm_s[:200, :] = 0.1
        roles = (
            "drums", "bass", "vocals", "guitar", "piano", "other",
            "e_guitar", "ac_guitar", "piano_acoustic", "keys_synth",
            "wind", "strings", "pitched_perc", "sitar", "sfx",
        )
        out_map: dict[str, str] = {}
        for role in roles:
            p = str(Path(out_dir) / f"{role}.wav")
            sf.write(p, pcm_s, sr, format="WAV", subtype="FLOAT")
            out_map[role] = p
        return out_map

    monkeypatch.setattr(msw, "_separate_deformer_12stems", _fake_deformer_12)
    mdl_dir = tmp_path / "models"
    mdl_dir.mkdir()
    in_wav = tmp_path / "short_in.wav"
    sf.write(str(in_wav), np.zeros((sr // 5, 2), dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    z_bytes, man = msw.separate_audio_bytes_to_stem_zip(
        audio_bytes=in_wav.read_bytes(),
        filename="short_in.wav",
        model_key="deformer_m",
        stem_format="flac",
        model_cache_dir=str(mdl_dir),
        hybrid_bass_rescue=False,
    )
    assert man["model"] == "deformer_m.pt"
    with zipfile.ZipFile(io.BytesIO(z_bytes), "r") as zf:
        znames = set(zf.namelist())
        assert {"drums.flac", "bass.flac", "vocals.flac", "guitar.flac", "piano.flac", "other.flac"}.issubset(znames)
        assert {"e_guitar.flac", "ac_guitar.flac", "piano_acoustic.flac", "keys_synth.flac", "wind.flac", "strings.flac"}.issubset(znames)


def test_ingest_multistem_folder_preserves_lead_and_rhythm_guitar_without_double_counting(tmp_path: Path) -> None:
    """Ingesting a multi-stem folder with explicit lead_guitar + rhythm_guitar writes them without double-counting into guitar.wav."""
    import autocharter as ac

    sr = 44100
    n = sr // 2
    t = np.arange(n, dtype=np.float32) / float(sr)

    raw_dir = tmp_path / "raw_remote_8stem"
    raw_dir.mkdir()
    g_sig = np.column_stack([0.20 * np.sin(2 * np.pi * 220.0 * t)] * 2).astype(np.float32)
    l_sig = np.column_stack([0.12 * np.sin(2 * np.pi * 440.0 * t)] * 2).astype(np.float32)
    r_sig = np.column_stack([0.08 * np.sin(2 * np.pi * 165.0 * t)] * 2).astype(np.float32)
    z_sig = np.zeros((n, 2), dtype=np.float32)

    for fname, arr in (
        ("drums.flac", z_sig),
        ("bass.flac", z_sig),
        ("guitar.flac", g_sig),
        ("lead_guitar.flac", l_sig),
        ("rhythm_guitar.flac", r_sig),
        ("piano.flac", z_sig),
        ("vocals.flac", z_sig),
        ("other.flac", z_sig),
    ):
        sf.write(str(raw_dir / fname), arr, sr, format="FLAC", subtype="PCM_16")

    stem_dir = tmp_path / "stems_out"
    mix_wav = tmp_path / "mix.wav"
    ac.ingest_multistem_folder(str(raw_dir), str(stem_dir), str(mix_wav))

    assert (stem_dir / "guitar.wav").is_file()
    assert (stem_dir / "lead_guitar.wav").is_file()
    assert (stem_dir / "rhythm_guitar.wav").is_file()

    g_out, _ = sf.read(str(stem_dir / "guitar.wav"), dtype="float32")
    l_out, _ = sf.read(str(stem_dir / "lead_guitar.wav"), dtype="float32")
    r_out, _ = sf.read(str(stem_dir / "rhythm_guitar.wav"), dtype="float32")
    # guitar.wav must match input guitar.flac amplitude (not guitar + lead + rhythm!)
    assert abs(float(np.sqrt(np.mean(g_out ** 2))) - float(np.sqrt(np.mean(g_sig ** 2)))) < 0.005
    assert abs(float(np.sqrt(np.mean(l_out ** 2))) - float(np.sqrt(np.mean(l_sig ** 2)))) < 0.005
    assert abs(float(np.sqrt(np.mean(r_out ** 2))) - float(np.sqrt(np.mean(r_sig ** 2)))) < 0.005

