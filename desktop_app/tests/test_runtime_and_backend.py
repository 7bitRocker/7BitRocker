"""Unit tests for 7-Bit Rocker runtime utilities, stream guards, versioning, and mock engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seven_bit_rocker.backend import (
    ChartCancelledError,
    ChartJobConfig,
    MockDSPEngine,
    ProgressUpdate,
)
from seven_bit_rocker.runtime.console_guard import (
    install_windowed_stream_guard,
    redirect_std_streams,
)
from seven_bit_rocker.runtime.paths import (
    asset_path,
    default_output_dir_for_input,
    inspect_input_path,
)
from seven_bit_rocker.version import is_newer_version, parse_semver


def test_semver_comparison() -> None:
    assert parse_semver("v1.2.3") == (1, 2, 3)
    assert is_newer_version("1.0.1", "1.0.0") is True
    assert is_newer_version("v2.0.0", "1.9.9") is True
    assert is_newer_version("1.0.0", "1.0.0") is False
    assert is_newer_version("0.9.9", "1.0.0") is False
    assert is_newer_version("invalid", "1.0.0") is False


def test_bundled_assets_and_meipass_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Dev resolution finds all fonts, icons, sprites, SFX
    for rel in [
        ("fonts", "PressStart2P-Regular.ttf"),
        ("fonts", "VT323-Regular.ttf"),
        ("icons", "7br_icon.ico"),
        ("icons", "7br_icon_256.png"),
        ("sprites", "logo_badge.png"),
        ("sprites", "7br_logo.png"),
        ("sprites", "cartridge_slot.png"),
        ("sprites", "rocker_frame_0.png"),
        ("sprites", "rocker_frame_3.png"),
        ("sprites", "stage_clear_star.png"),
        ("sprites", "barricade_studio.png"),
        ("band", "guitar_lead.png"),
        ("band", "guitar_rhythm.png"),
        ("band", "bass.png"),
        ("band", "bass_thumbs_up.png"),
        ("band", "drums.png"),
        ("band", "keys.png"),
        ("band", "vocals_punk.png"),
        ("band", "vocals_pop.png"),
        ("band", "drums_anim.gif"),
        ("band", "guitar_lead_anim.gif"),
        ("video", "7br_intro.mp4"),
        ("video", "7br_band_intro.mp4"),
        ("sfx", "press_start.wav"),
        ("sfx", "stage_clear.wav"),
    ]:
        assert asset_path(*rel).is_file(), f"Missing bundled asset: {rel}"

    # Multi-resolution .ico verification
    Image = pytest.importorskip("PIL.Image")
    ico = Image.open(asset_path("icons", "7br_icon.ico"))
    sizes = set(ico.info.get("sizes", ()))
    assert {(16, 16), (32, 32), (48, 48), (256, 256)}.issubset(sizes)

    # Simulated PyInstaller sys._MEIPASS resolution
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert asset_path("icons", "7br_icon.ico") == tmp_path / "assets" / "icons" / "7br_icon.ico"


def test_inspect_input_path_full_mix_and_stems(tmp_path: Path) -> None:
    # Full mix file
    song = tmp_path / "neon_shred.flac"
    song.write_bytes(b"fLaC")
    info = inspect_input_path(song)
    assert info.mode == "full_mix"
    assert info.is_stems is False
    assert default_output_dir_for_input(song) == tmp_path / "neon_shred [7BR]"

    # Unsupported extension raises clean ValueError
    bad = tmp_path / "readme.txt"
    bad.write_text("not audio", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        inspect_input_path(bad)

    # Empty stems folder raises clean ValueError
    empty_dir = tmp_path / "empty_stems"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No audio stems found"):
        inspect_input_path(empty_dir)

    # Valid stems folder detects instruments accurately
    stems_dir = tmp_path / "my_song_stems"
    stems_dir.mkdir()
    for fname in ["lead_guitar.wav", "bass.ogg", "drums_kit.mp3", "synth_keys.flac", "fx_pad.wav"]:
        (stems_dir / fname).write_bytes(b"0000")
    stems_info = inspect_input_path(stems_dir)
    assert stems_info.is_stems is True
    assert set(stems_info.detected_stems.keys()) == {"guitar", "bass", "drums", "keys"}
    assert len(stems_info.extra_audio_files) == 1
    assert default_output_dir_for_input(stems_dir) == tmp_path / "my_song_stems [7BR]"


def test_windowed_console_guard_when_streams_are_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    install_windowed_stream_guard()
    assert sys.stdout is not None
    assert sys.stderr is not None
    print("Windowed print test should never crash!")

    captured: list[str] = []
    with redirect_std_streams(captured.append):
        print("Analyzing beat grid...")
        print("Second line", file=sys.stderr)

    assert "Analyzing beat grid..." in captured
    assert "Second line" in captured


def test_mock_dsp_engine_run_and_cancel(tmp_path: Path) -> None:
    audio_file = tmp_path / "arcade_anthem.wav"
    audio_file.write_bytes(b"RIFF")

    engine = MockDSPEngine(step_delay_seconds=0.0)

    # 1. Default format (yarg_folder) produces notes.mid, song.ini, and CHARTER_NOTES.md
    out_yarg = tmp_path / "arcade_anthem_yarg [7BR]"
    cfg_yarg = ChartJobConfig(
        input_path=audio_file,
        output_dir=out_yarg,
        input_mode="full_mix",
        instruments=("guitar", "drums"),
        global_difficulty=7,
    )
    updates: list[ProgressUpdate] = []
    res_yarg = engine.run(cfg_yarg, on_progress=updates.append, is_cancelled=lambda: False)
    assert res_yarg.is_mock_preview is True
    assert res_yarg.output_dir == out_yarg
    assert (out_yarg / "notes.mid").is_file()
    assert (out_yarg / "song.ini").is_file()
    assert (out_yarg / "CHARTER_NOTES.md").is_file()
    assert updates[-1].percent == 100

    # 2. Clone Hero + Moonscraper format produces both notes.chart and notes.mid
    out_ch = tmp_path / "arcade_anthem_ch [7BR]"
    cfg_ch = ChartJobConfig(
        input_path=audio_file,
        output_dir=out_ch,
        input_mode="full_mix",
        instruments=("guitar", "drums"),
        export_format="clonehero_chart",
    )
    res_ch = engine.run(cfg_ch, on_progress=lambda _: None, is_cancelled=lambda: False)
    assert res_ch.chart_file == out_ch / "notes.chart"
    assert (out_ch / "notes.chart").is_file()
    assert (out_ch / "notes.mid").is_file()

    # 3. Single-file .sng package bundles sources and removes loose song.ini / notes.mid
    out_sng = tmp_path / "arcade_anthem_sng [7BR]"
    cfg_sng = ChartJobConfig(
        input_path=audio_file,
        output_dir=out_sng,
        input_mode="full_mix",
        instruments=("guitar", "drums"),
        export_format="sng_package",
    )
    res_sng = engine.run(cfg_sng, on_progress=lambda _: None, is_cancelled=lambda: False)
    assert res_sng.chart_file.suffix == ".sng"
    assert res_sng.chart_file.is_file()
    assert not (out_sng / "song.ini").exists()
    assert not (out_sng / "notes.mid").exists()

    # Immediate cancellation raises ChartCancelledError cleanly
    with pytest.raises(ChartCancelledError):
        engine.run(cfg_yarg, on_progress=lambda _: None, is_cancelled=lambda: True)


def test_app_settings_local_persistence(tmp_path: Path) -> None:
    from seven_bit_rocker.runtime.settings import AppSettings

    cfg_file = tmp_path / "settings.json"
    default_cfg = AppSettings.load(cfg_file)
    assert default_cfg.play_intro_on_startup is True
    assert default_cfg.default_export_format == "yarg_folder"
    assert default_cfg.default_auto_dial is True
    assert default_cfg.default_difficulty == 5
    assert default_cfg.local_stem_mode == "auto"
    assert default_cfg.last_output_dir == ""

    custom = AppSettings(
        play_intro_on_startup=False,
        sfx_enabled=False,
        check_updates_on_startup=False,
        use_custom_default_output=True,
        custom_default_output_dir=str(tmp_path / "Songs"),
        last_output_dir=str(tmp_path / "LastSave"),
        default_export_format="clonehero_chart",
        default_auto_dial=False,
        default_difficulty=8,
        auto_open_output_on_complete=True,
        local_stem_mode="roformer",
    )
    custom.save(cfg_file)
    loaded = AppSettings.load(cfg_file)
    assert loaded == custom


def test_wave3_semver_prerelease_and_stem_regex_collisions(tmp_path: Path) -> None:
    # P2-10: Tag prefixes & SemVer 2.0 pre-release ordering
    assert parse_semver("7br-v1.0.0") == (1, 0, 0)
    assert parse_semver("1.0.0-rc1") == (1, 0, 0)
    assert is_newer_version("1.0.0", "1.0.0-rc1") is True
    assert is_newer_version("1.0.0-rc1", "1.0.0") is False
    assert is_newer_version("1.0.0-rc2", "1.0.0-rc1") is True

    # P2-10: lead_vocals / lead-vocals must map to vocals (not guitar); bass_drum to drums (not bass)
    stems_dir = tmp_path / "tricky_stems"
    stems_dir.mkdir()
    (stems_dir / "lead-vocals.wav").write_bytes(b"RIFF")
    (stems_dir / "bass-drum.wav").write_bytes(b"RIFF")
    info = inspect_input_path(stems_dir)
    assert set(info.detected_stems.keys()) == {"vocals", "drums"}


def test_wave3_console_guard_dunder_streams_and_cancel_race(monkeypatch: pytest.MonkeyPatch) -> None:
    from seven_bit_rocker.runtime.console_guard import SubprocessTracker

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "__stdout__", None)
    monkeypatch.setattr(sys, "__stderr__", None)
    install_windowed_stream_guard()
    assert sys.__stdout__ is not None
    assert sys.__stderr__ is not None

    # P1-17: Registering a child process after terminate_all() immediately kills it
    tracker = SubprocessTracker()
    tracker.terminate_all()
    killed: list[bool] = []

    class _FakeProc:
        pid = 999999

        def poll(self):
            return None

        def kill(self):
            killed.append(True)

    monkeypatch.setattr(tracker, "_kill_proc_tree", lambda p: p.kill())
    tracker.register(_FakeProc())  # type: ignore[arg-type]
    assert killed == [True]


def test_wave3_missing_demucs_guard_and_vocals_only_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins
    import importlib.util
    import shutil

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    import app_main
    from seven_bit_rocker.backend.autochart_engine import AutoCharterEngine

    # Missing demucs cleanly blocks --internal-demucs and uncached full-mix runs
    real_import = builtins.__import__

    def _block_demucs_import(name, *args, **kwargs):
        if name == "demucs" or name.startswith("demucs."):
            raise ImportError("mocked missing demucs")
        return real_import(name, *args, **kwargs)

    real_find_spec = importlib.util.find_spec
    real_which = shutil.which

    monkeypatch.setattr(builtins, "__import__", _block_demucs_import)
    assert app_main._maybe_dispatch_internal_subcommand(["app_main.py", "--internal-demucs", "x.wav"]) == 2
    monkeypatch.setattr(builtins, "__import__", real_import)

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name in ("demucs", "audio_separator") else real_find_spec(name, *a, **kw),
    )
    monkeypatch.setattr(
        shutil,
        "which",
        lambda exe, *a, **kw: None if exe == "demucs" else real_which(exe, *a, **kw),
    )

    mix_file = tmp_path / "full_song.mp3"
    mix_file.write_bytes(b"ID3")
    eng = AutoCharterEngine(cache_root=tmp_path / "cache")
    cfg_mix = ChartJobConfig(
        input_path=mix_file,
        output_dir=tmp_path / "out",
        input_mode="full_mix",
        instruments=("guitar",),
    )
    with pytest.raises(RuntimeError, match="Demucs"):
        eng.run(cfg_mix, on_progress=lambda _: None, is_cancelled=lambda: False)

    # Restore find_spec/which before vocals-only pipeline test
    monkeypatch.setattr(importlib.util, "find_spec", real_find_spec)
    monkeypatch.setattr(shutil, "which", real_which)

    # P0-17: Vocals-only job passes parts_override="vocals" and job.vocals=True
    stems_dir = tmp_path / "vox_stems"
    stems_dir.mkdir()
    for s in ("drums", "bass", "guitar", "other", "vocals"):
        (stems_dir / f"{s}.wav").write_bytes(b"RIFF")

    captured_kwargs: dict[str, object] = {}
    import autocharter as ac

    def _fake_run_pipeline(**kwargs):
        captured_kwargs.update(kwargs)
        out_p = Path(str(kwargs["explicit_out_dir"]))
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "notes.mid").write_bytes(b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0MTrk\x00\x00\x00\x04\x00\xff/\x00")
        (out_p / "song.ini").write_text("[song]\nname = VoxOnly\n", encoding="utf-8")
        return True

    monkeypatch.setattr(ac, "run_pipeline_for_job", _fake_run_pipeline)
    cfg_vox = ChartJobConfig(
        input_path=stems_dir,
        output_dir=tmp_path / "vox_out",
        input_mode="stems_folder",
        instruments=("vocals",),
        export_format="yarg_folder",
    )
    eng.run(cfg_vox, on_progress=lambda _: None, is_cancelled=lambda: False)
    assert captured_kwargs["parts_override"] == "vocals"
    assert captured_kwargs["no_vocals"] is False
    assert getattr(captured_kwargs["job"], "vocals", None) is True


def test_colab_zip_stem_pack_ingest_and_remote_gpu_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import zipfile
    from seven_bit_rocker.backend.autochart_engine import AutoCharterEngine
    from seven_bit_rocker.backend.cloud_stem_client import (
        build_remote_stem_auth_headers,
        derive_health_url,
        fetch_remote_stems_for_audio,
    )
    from seven_bit_rocker.runtime import paths as runtime_paths

    monkeypatch.setattr(runtime_paths, "local_appdata_root", lambda: tmp_path / "appdata")

    # 1. Colab `<Song>_7BR_Stems.zip` unpacks cleanly and defaults output next to the .zip
    zip_p = tmp_path / "downloads" / "Neon Highway_7BR_Stems.zip"
    zip_p.parent.mkdir(parents=True, exist_ok=True)
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_STORED) as zf:
        for role in ("drums", "bass", "guitar", "piano", "vocals", "other"):
            zf.writestr(f"nested/{role}.flac", b"fLaC0000")
    zip_bytes = zbuf.getvalue()
    zip_p.write_bytes(zip_bytes)

    z_info = inspect_input_path(zip_p)
    assert z_info.is_stems is True
    assert z_info.origin_path == zip_p.resolve()
    assert set(z_info.detected_stems.keys()) == {"drums", "bass", "guitar", "keys", "vocals"}
    assert default_output_dir_for_input(z_info.origin_path) == zip_p.parent / "Neon Highway [7BR]"

    # 2. Modal Proxy Auth (`wk-...:ws-...` or `wk-....ws-...`) vs LAN Bearer headers & health URL derivation
    assert build_remote_stem_auth_headers("wk-abc123:ws-sec999") == {
        "Modal-Key": "wk-abc123",
        "Modal-Secret": "ws-sec999",
    }
    assert build_remote_stem_auth_headers("wk-abc123.ws-sec999") == {
        "Modal-Key": "wk-abc123",
        "Modal-Secret": "ws-sec999",
    }
    assert build_remote_stem_auth_headers("my-lan-secret") == {
        "Authorization": "Bearer my-lan-secret"
    }
    assert (
        derive_health_url("https://user--7br-stemmer-separate.modal.run")
        == "https://user--7br-stemmer-health.modal.run/"
    )
    assert (
        derive_health_url("https://user--7br-stem-separate.us-east.modal.run")
        == "https://user--7br-stem-health.us-east.modal.run/"
    )
    assert derive_health_url("http://192.168.1.50:8765/separate") == "http://192.168.1.50:8765/health"

    # 3. Remote GPU stem client streams multipart uploads, pre-warms Modal, retries transient SSLWantWriteError,
    # and caches returned stems so repeat runs do not re-upload
    import requests
    from seven_bit_rocker.backend.cloud_stem_client import _MultipartAudioUpload

    song_mp3 = tmp_path / "track.mp3"
    song_mp3.write_bytes(b"ID3_PAYLOAD_DATA" * 64)

    with _MultipartAudioUpload(song_mp3, {"model": "bs_roformer_sw", "stem_format": "flac"}) as up:
        declared_len = len(up)
        chunks = []
        while True:
            part = up.read(37)
            if not part:
                break
            chunks.append(part)
        streamed_1 = b"".join(chunks)
        assert len(streamed_1) == declared_len
        assert b"ID3_PAYLOAD_DATA" in streamed_1
        assert b'name="model"\r\n\r\nbs_roformer_sw' in streamed_1
        assert b'filename="track.mp3"' in streamed_1
        up.reset()
        streamed_2 = up.read()
        assert streamed_2 == streamed_1

    get_calls: list[str] = []
    post_calls = {"n": 0}
    seen_payloads: list[bytes] = []

    class _FakeHealthResp:
        status_code = 200

    class _FakeResp:
        status_code = 200
        content = zip_bytes
        text = ""
        headers = {"X-7BR-Device": "CUDA (NVIDIA L4)", "X-7BR-Elapsed": "21.4"}

    def _fake_get(url, **kwargs):
        get_calls.append(url)
        return _FakeHealthResp()

    def _fake_post(url, **kwargs):
        post_calls["n"] += 1
        assert kwargs["headers"]["Modal-Key"] == "wk-test"
        assert isinstance(kwargs["timeout"], tuple) and kwargs["timeout"][0] >= 60.0
        body_obj = kwargs["data"]
        seen_payloads.append(body_obj.read())
        if post_calls["n"] == 1:
            raise requests.exceptions.SSLError(
                "SSLWantWriteError(3, 'The operation did not complete (write)')"
            )
        return _FakeResp()

    monkeypatch.setattr(requests, "get", _fake_get)
    monkeypatch.setattr(requests, "post", _fake_post)
    monkeypatch.setattr("seven_bit_rocker.backend.cloud_stem_client.time.sleep", lambda _s: None)
    remote_cache_dir = tmp_path / "remote_cache"

    r1 = fetch_remote_stems_for_audio(
        audio_path=song_mp3,
        dest_dir=remote_cache_dir,
        endpoint_url="https://user--7br-separate.modal.run",
        auth_token="wk-test:ws-secret",
    )
    assert r1["cached"] is False
    assert r1["device"] == "CUDA (NVIDIA L4)"
    assert get_calls == ["https://user--7br-health.modal.run/"]
    assert post_calls["n"] == 2  # Retried transient SSLWantWriteError cleanly
    assert len(seen_payloads) == 2 and seen_payloads[0] == seen_payloads[1]

    r2 = fetch_remote_stems_for_audio(
        audio_path=song_mp3,
        dest_dir=remote_cache_dir,
        endpoint_url="https://user--7br-separate.modal.run",
        auth_token="wk-test:ws-secret",
    )
    assert r2["cached"] is True
    assert post_calls["n"] == 2  # Zero duplicate upload!

    # 4. Full-mix charting works when opt-in Remote GPU Stem Endpoint is enabled (even without local Demucs)
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    import autocharter as ac

    seen_song_entry: dict[str, object] = {}

    def _fake_ac_run(**kwargs):
        seen_song_entry.update(kwargs["song_entry"])
        out_p = Path(str(kwargs["explicit_out_dir"]))
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "notes.mid").write_bytes(b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0MTrk\x00\x00\x00\x04\x00\xff/\x00")
        (out_p / "song.ini").write_text("[song]\nname = CloudSong\n", encoding="utf-8")
        return True

    monkeypatch.setattr(ac, "run_pipeline_for_job", _fake_ac_run)
    eng = AutoCharterEngine(cache_root=tmp_path / "eng_cache")
    cfg_cloud = ChartJobConfig(
        input_path=song_mp3,
        output_dir=tmp_path / "cloud_out",
        input_mode="full_mix",
        instruments=("guitar", "drums"),
        use_cloud_stem_endpoint=True,
        cloud_stem_endpoint_url="https://user--7br-separate.modal.run",
        cloud_stem_auth_token="wk-test:ws-secret",
    )
    res_cloud = eng.run(cfg_cloud, on_progress=lambda _: None, is_cancelled=lambda: False)
    assert res_cloud.output_dir == tmp_path / "cloud_out"
    assert seen_song_entry["raw_stems_dir"] is not None
    assert Path(str(seen_song_entry["raw_stems_dir"])).is_dir()


def test_album_folder_and_multi_file_batch_detection(tmp_path: Path) -> None:
    from seven_bit_rocker.runtime.paths import inspect_input_paths

    # 1. Album folder containing multiple full-mix tracks (including "03 - Piano Man.mp3" & "10 - Finale.mp3")
    album_dir = tmp_path / "Greatest Hits"
    album_dir.mkdir()
    for name in (
        "01 - Opening Riff.mp3",
        "02 - Neon Drive.mp3",
        "03 - Piano Man.mp3",
        "04 - Encore.mp3",
        "10 - Finale.mp3",
    ):
        (album_dir / name).write_bytes(b"ID3")

    album_info = inspect_input_path(album_dir)
    assert album_info.mode == "album_folder"
    assert album_info.is_batch is True
    assert album_info.track_count == 5
    # Natural sort order: Track 10 comes after Track 4, not before Track 2
    assert [it.display_name for it in album_info.batch_items] == [
        "01 - Opening Riff.mp3",
        "02 - Neon Drive.mp3",
        "03 - Piano Man.mp3",
        "04 - Encore.mp3",
        "10 - Finale.mp3",
    ]
    assert all(it.mode == "full_mix" for it in album_info.batch_items)

    # 2. Parent folder containing nested per-song stems subfolders
    stems_album = tmp_path / "Stems Album"
    stems_album.mkdir()
    t1 = stems_album / "01 Track A"
    t1.mkdir()
    (t1 / "drums.wav").write_bytes(b"RIFF")
    (t1 / "bass.wav").write_bytes(b"RIFF")
    t2 = stems_album / "02 Track B"
    t2.mkdir()
    (t2 / "drums.wav").write_bytes(b"RIFF")
    (t2 / "guitar.wav").write_bytes(b"RIFF")

    nested_info = inspect_input_path(stems_album)
    assert nested_info.is_batch is True
    assert nested_info.track_count == 2
    assert all(it.is_stems for it in nested_info.batch_items)
    assert [it.display_name for it in nested_info.batch_items] == ["01 Track A", "02 Track B"]

    # 3. Multi-file inspect_input_paths creates a batch from individual audio files
    multi_info = inspect_input_paths(
        [
            album_dir / "01 - Opening Riff.mp3",
            album_dir / "03 - Piano Man.mp3",
            album_dir / "10 - Finale.mp3",
        ]
    )
    assert multi_info.is_batch is True
    assert multi_info.track_count == 3
    assert multi_info.display_name == "Selected Batch (3 tracks)"

    # 4. Real single-song stems folder still classifies as stems_folder
    real_stems = tmp_path / "Single Song Stems"
    real_stems.mkdir()
    for s_name in ("drums.wav", "bass.wav", "guitar.wav", "vocals.wav"):
        (real_stems / s_name).write_bytes(b"RIFF")
    single_stems_info = inspect_input_path(real_stems)
    assert single_stems_info.mode == "stems_folder"
    assert single_stems_info.is_batch is False
    assert single_stems_info.is_stems is True


def test_compiled_album_detection_and_multi_selection(tmp_path: Path) -> None:
    from seven_bit_rocker.runtime.paths import (
        STITCHED_ALBUM_MARKER,
        inspect_input_paths,
        is_compiled_package_dir,
    )

    album_out = tmp_path / "Charted Album [7BR]"
    album_out.mkdir()
    for name in ("01 Intro [7BR]", "02 Anthem [7BR]", "10 Finale [7BR]"):
        d = album_out / name
        d.mkdir()
        (d / "notes.mid").write_bytes(b"MThd")
        (d / "song.ini").write_text("[song]\nname = Test\n", encoding="utf-8")
        # Include .ogg stems to verify compiled packages are NOT mistaken for raw stems_folder
        (d / "song.ogg").write_bytes(b"OggS")
        (d / "drums.ogg").write_bytes(b"OggS")
        (d / "guitar.ogg").write_bytes(b"OggS")
        assert is_compiled_package_dir(d) is True

    # Already-stitched full-album folder inside album_out must be skipped
    stitched_a = album_out / "Charted Album (Full Album) [7BR]"
    stitched_a.mkdir()
    (stitched_a / "notes.mid").write_bytes(b"MThd")
    (stitched_a / "song.ini").write_text("[song]\nname = Full\n", encoding="utf-8")
    (stitched_a / STITCHED_ALBUM_MARKER).write_text("stitched_album\n", encoding="utf-8")

    compiled_info = inspect_input_path(album_out)
    assert compiled_info.mode == "compiled_album"
    assert compiled_info.is_compiled_album is True
    assert compiled_info.track_count == 3
    assert [it.display_name for it in compiled_info.batch_items] == [
        "01 Intro",
        "02 Anthem",
        "10 Finale",
    ]

    # Single compiled package folder must NOT be misclassified as raw stems_folder
    with pytest.raises(ValueError, match="at least 2 charted tracks"):
        inspect_input_path(album_out / "01 Intro [7BR]")

    # Single .sng file raises clear 2-track minimum error
    sng1 = tmp_path / "01 One.sng"
    sng2 = tmp_path / "02 Two.sng"
    sng1.write_bytes(b"SNGPKG")
    sng2.write_bytes(b"SNGPKG")
    with pytest.raises(ValueError, match="at least 2 charted tracks"):
        inspect_input_path(sng1)

    # Selecting 2+ .sng files -> compiled_album
    sng_album = inspect_input_paths([sng1, sng2])
    assert sng_album.is_compiled_album is True
    assert sng_album.track_count == 2
    assert [it.display_name for it in sng_album.batch_items] == ["01 One", "02 Two"]

    # Selecting 2+ compiled folders -> compiled_album
    dir_album = inspect_input_paths([album_out / "01 Intro [7BR]", album_out / "02 Anthem [7BR]"])
    assert dir_album.is_compiled_album is True
    assert dir_album.track_count == 2

    # Mixing raw audio + compiled package raises clear ValueError
    raw_mp3 = tmp_path / "raw_song.mp3"
    raw_mp3.write_bytes(b"ID3")
    with pytest.raises(ValueError, match="Cannot mix"):
        inspect_input_paths([raw_mp3, album_out / "01 Intro [7BR]"])


def test_long_bandcamp_paths_stay_under_windows_max_path_and_reuse_legacy_remote_cache(
    tmp_path: Path,
) -> None:
    from seven_bit_rocker.backend.autochart_engine import (
        _build_isolated_song_entry,
        _resolve_remote_stems_cache_dir,
    )

    album_name = "Explosions in the Sky - Cold Dead Place – Anniversary"
    track_file = f"{album_name} - 03 Six Days At The Bottom Of The Ocean.flac"
    album_dir = tmp_path / album_name
    album_dir.mkdir(parents=True)
    audio_path = album_dir / track_file
    audio_path.write_bytes(b"fLaC")

    cache_root = tmp_path / "cache"
    entry = _build_isolated_song_entry(audio_path, "full_mix", cache_root)
    assert entry["id"] == "03 Six Days At The Bottom Of The Ocean"
    assert len(str(entry["stem_dir"])) + 40 < 260
    assert len(str(entry["grid_npz"])) + 20 < 260

    digest = str(entry["path_digest"])
    job_cache_dir = Path(str(entry["job_cache_dir"]))
    # Default new remote dir is compact `<job_cache_dir>/r`
    assert _resolve_remote_stems_cache_dir(cache_root, job_cache_dir, digest) == job_cache_dir / "r"

    # Legacy remote stem cache matching `<digest>` is reused seamlessly without re-uploading
    legacy_remote = cache_root / "jobs" / f"Explosions_in_the_Sky_-_The_Earth_Is_Not_{digest}" / "remote_gpu_stems"
    legacy_remote.mkdir(parents=True)
    (legacy_remote / ".remote_stem_cache.json").write_text("{}", encoding="utf-8")
    assert _resolve_remote_stems_cache_dir(cache_root, job_cache_dir, digest) == legacy_remote


def test_platform_default_lead_rhythm_authentic_bass_for_ch_yarg_and_combined_bass_for_rb3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import zipfile
    import requests
    from seven_bit_rocker.backend import (
        AutoCharterEngine,
        resolve_platform_guitar_bass_routing,
    )
    from seven_bit_rocker.backend.exporters import parse_song_ini, read_smf_raw

    # 1. Pure platform routing defaults
    for fmt_key in ("yarg_folder", "clonehero_chart", "sng_package"):
        rhy, bm = resolve_platform_guitar_bass_routing(
            fmt_key, ("guitar", "bass", "drums")
        )
        assert (rhy, bm) == (True, "off")

    # RB3 never emits PART RHYTHM and defaults to Authentic Bass (`off`); explicit 'platform' resolves to 'auto'
    assert resolve_platform_guitar_bass_routing(
        "rb3_authoring", ("guitar", "bass", "drums")
    ) == (False, "off")
    assert resolve_platform_guitar_bass_routing(
        "rb3_authoring", ("guitar", "bass", "drums"), bass_companion_mode="platform"
    ) == (False, "auto")

    # Explicit user override on YARG/CH (disabling PART RHYTHM reverts Platform Auto bass to Combined Bass)
    assert resolve_platform_guitar_bass_routing(
        "yarg_folder", ("guitar", "bass"), rhythm_track=False, bass_companion_mode="platform"
    ) == (False, "auto")

    # 2. MockDSPEngine emits PART RHYTHM + diff_rhythm for YARG/CH and omits them for RB3
    song = tmp_path / "cowboys.flac"
    song.write_bytes(b"fLaC")
    mock = MockDSPEngine(step_delay_seconds=0.0)

    out_yarg = tmp_path / "out_yarg"
    mock.run(
        ChartJobConfig(input_path=song, output_dir=out_yarg, input_mode="full_mix", export_format="yarg_folder"),
        on_progress=lambda _: None,
        is_cancelled=lambda: False,
    )
    _, trks_y = read_smf_raw((out_yarg / "notes.mid").read_bytes())
    names_y = {p[0] for t in trks_y for _, k, p in t if k == "track_name"}
    assert {"PART GUITAR", "PART RHYTHM", "PART BASS"}.issubset(names_y)
    assert "diff_rhythm" in parse_song_ini(out_yarg / "song.ini")

    out_rb3 = tmp_path / "out_rb3"
    mock.run(
        ChartJobConfig(input_path=song, output_dir=out_rb3, input_mode="full_mix", export_format="rb3_authoring"),
        on_progress=lambda _: None,
        is_cancelled=lambda: False,
    )
    _, trks_r = read_smf_raw((out_rb3 / "notes.mid").read_bytes())
    names_r = {p[0] for t in trks_r for _, k, p in t if k == "track_name"}
    assert "PART RHYTHM" not in names_r
    assert "diff_rhythm" not in parse_song_ini(out_rb3 / "song.ini")

    # 3. AutoCharterEngine forwards platform-smart flags to Remote GPU & pipeline
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    import autocharter as ac

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_STORED) as zf:
        for role in ("drums", "bass", "guitar", "piano", "vocals", "other"):
            zf.writestr(f"{role}.flac", b"fLaC0000")
    zip_bytes = zbuf.getvalue()

    posted_bodies: list[bytes] = []

    class _FakeResp:
        status_code = 200
        content = zip_bytes
        text = ""
        headers = {"X-7BR-Device": "CUDA (NVIDIA L4)", "X-7BR-Elapsed": "45.0"}

    monkeypatch.setattr(requests, "get", lambda *_a, **_kw: _FakeResp())

    def _fake_post(url, **kwargs):
        posted_bodies.append(kwargs["data"].read())
        return _FakeResp()

    monkeypatch.setattr(requests, "post", _fake_post)

    seen_calls: list[dict[str, object]] = []

    def _fake_run(**kwargs):
        seen_calls.append(dict(kwargs))
        out_p = Path(str(kwargs["explicit_out_dir"]))
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "notes.mid").write_bytes(b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0MTrk\x00\x00\x00\x04\x00\xff/\x00")
        (out_p / "song.ini").write_text("[song]\nname = Cowboys\n", encoding="utf-8")
        return True

    monkeypatch.setattr(ac, "run_pipeline_for_job", _fake_run)
    eng = AutoCharterEngine(cache_root=tmp_path / "eng_cache")

    # YARG with Remote GPU -> rhythm_track=True, bass_companion_mode='off'
    eng.run(
        ChartJobConfig(
            input_path=song,
            output_dir=tmp_path / "eng_yarg",
            input_mode="full_mix",
            export_format="yarg_folder",
            use_cloud_stem_endpoint=True,
            cloud_stem_endpoint_url="https://user--7br-separate.modal.run",
            cloud_stem_auth_token="wk-a:ws-b",
        ),
        on_progress=lambda _: None,
        is_cancelled=lambda: False,
    )
    assert len(posted_bodies) == 1
    assert b'name="split_lead_rhythm"' not in posted_bodies[0]
    assert seen_calls[-1]["rhythm_track"] is True
    assert seen_calls[-1]["bass_companion_mode"] == "off"

    # RB3 reuses the cached 6-stem pack without re-uploading, sets rhythm_track=False & bass_companion_mode='off' by default
    eng.run(
        ChartJobConfig(
            input_path=song,
            output_dir=tmp_path / "eng_rb3",
            input_mode="full_mix",
            export_format="rb3_authoring",
            use_cloud_stem_endpoint=True,
            cloud_stem_endpoint_url="https://user--7br-separate.modal.run",
            cloud_stem_auth_token="wk-a:ws-b",
        ),
        on_progress=lambda _: None,
        is_cancelled=lambda: False,
    )
    assert len(posted_bodies) == 1  # Cached 6-stem pack satisfied RB3 with zero re-upload!
    assert seen_calls[-1]["rhythm_track"] is False
    assert seen_calls[-1]["bass_companion_mode"] == "off"

    # Honest summary: if Stage 3 auto-skipped PART RHYTHM on a single-guitar song, summary reports Guitar (not Lead + Rhythm)
    import json

    def _fake_run_single_guitar(**kwargs):
        out_p = Path(str(kwargs["explicit_out_dir"]))
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "notes.mid").write_bytes(b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0MTrk\x00\x00\x00\x04\x00\xff/\x00")
        (out_p / "song.ini").write_text("[song]\nname = AcousticSolo\ndiff_guitar = 2\n", encoding="utf-8")
        (out_p / ".polish_summary.json").write_text(
            json.dumps(
                {
                    "rhythm_guitar_detection": {
                        "requested": True,
                        "emitted": False,
                        "source": "none",
                        "reason": "mono/narrow-stereo guitar",
                    }
                }
            ),
            encoding="utf-8",
        )
        return True

    monkeypatch.setattr(ac, "run_pipeline_for_job", _fake_run_single_guitar)
    res_single = eng.run(
        ChartJobConfig(
            input_path=song,
            output_dir=tmp_path / "eng_single_gtr",
            input_mode="full_mix",
            export_format="yarg_folder",
            instruments=("guitar", "bass"),
            use_cloud_stem_endpoint=True,
            cloud_stem_endpoint_url="https://user--7br-separate.modal.run",
            cloud_stem_auth_token="wk-a:ws-b",
        ),
        on_progress=lambda _: None,
        is_cancelled=lambda: False,
    )
    assert "Rhythm Guitar" not in res_single.summary
    assert "(Guitar, Bass)" in res_single.summary


def test_remote_stem_async_202_polling_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HTTP 202 async job polling, same-origin auth isolation, and failure surfacing."""
    import io
    import zipfile
    import requests
    from seven_bit_rocker.backend.cloud_stem_client import fetch_remote_stems_for_audio

    audio = tmp_path / "async_track.mp3"
    audio.write_bytes(b"ID3" + b"\x00" * 64)

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        for role in ("drums", "bass", "vocals", "guitar", "piano", "other"):
            zf.writestr(f"{role}.wav", b"RIFF" + b"\x00" * 48)
    zip_bytes = zip_buf.getvalue()

    class _FakeResp:
        def __init__(self, status_code: int, content: bytes = b"", headers=None, json_data=None):
            self.status_code = status_code
            self.content = content
            self.headers = dict(headers or {})
            self._json = json_data
            self.text = content.decode("utf-8", errors="replace") if content else ""

        def json(self):
            return self._json

    seen_calls: list[tuple[str, str, dict]] = []
    poll_state = {"count": 0}

    def _fake_post(url, headers=None, data=None, timeout=None):
        seen_calls.append(("POST", url, dict(headers or {})))
        return _FakeResp(
            202,
            json_data={"status": "queued", "status_url": "/jobs/abc123", "retry_after": 0.05},
        )

    def _fake_get(url, headers=None, timeout=None):
        seen_calls.append(("GET", url, dict(headers or {})))
        if url.endswith("/jobs/abc123"):
            poll_state["count"] += 1
            if poll_state["count"] == 1:
                return _FakeResp(200, json_data={"status": "processing", "retry_after": 0.05})
            return _FakeResp(
                200,
                json_data={
                    "status": "completed",
                    "download_url": "https://cdn.example-storage.invalid/signed/stems.zip?sig=xyz",
                    "device": "RunPod RTX 4090",
                    "elapsed_seconds": 19.5,
                },
            )
        assert url == "https://cdn.example-storage.invalid/signed/stems.zip?sig=xyz"
        return _FakeResp(200, content=zip_bytes, headers={"Content-Type": "application/zip"})

    monkeypatch.setattr(requests, "post", _fake_post)
    monkeypatch.setattr(requests, "get", _fake_get)

    dest = tmp_path / "async_out"
    res = fetch_remote_stems_for_audio(
        audio_path=audio,
        dest_dir=dest,
        endpoint_url="https://gpu.example.com/separate",
        auth_token="my-secret-token",
        model_key="bs_roformer_sw",
        poll_interval_seconds=0.05,
    )
    assert res["cached"] is False
    assert len(res["stems"]) == 6
    assert res["device"] == "RunPod RTX 4090"
    assert res["elapsed_seconds"] == pytest.approx(19.5)
    assert (dest / ".remote_stem_cache.json").is_file()

    # Auth header MUST be sent to same-origin status poll, and MUST NOT leak to cross-origin CDN download.
    status_calls = [hdrs for m, u, hdrs in seen_calls if m == "GET" and u.endswith("/jobs/abc123")]
    dl_calls = [hdrs for m, u, hdrs in seen_calls if m == "GET" and "example-storage.invalid" in u]
    assert len(status_calls) == 2
    assert all(h.get("Authorization") == "Bearer my-secret-token" for h in status_calls)
    assert len(dl_calls) == 1
    assert "Authorization" not in dl_calls[0]

    # Failure path: 202 -> failed JSON surfaces server error clearly
    def _fake_get_fail(url, headers=None, timeout=None):
        return _FakeResp(200, json_data={"status": "failed", "error": "CUDA out of memory"})

    monkeypatch.setattr(requests, "get", _fake_get_fail)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        fetch_remote_stems_for_audio(
            audio_path=audio,
            dest_dir=tmp_path / "async_fail_out",
            endpoint_url="https://gpu.example.com/separate",
            auth_token="my-secret-token",
            model_key="bs_roformer_sw",
            poll_interval_seconds=0.05,
        )






