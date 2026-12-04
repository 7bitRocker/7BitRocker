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

    custom = AppSettings(
        play_intro_on_startup=False,
        sfx_enabled=False,
        check_updates_on_startup=False,
        use_custom_default_output=True,
        custom_default_output_dir=str(tmp_path / "Songs"),
        default_export_format="clonehero_chart",
        default_auto_dial=False,
        default_difficulty=8,
        auto_open_output_on_complete=True,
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


def test_wave3_commercial_demucs_guard_and_vocals_only_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    import app_main
    from seven_bit_rocker.backend.autochart_engine import AutoCharterEngine

    # P0-17: Commercial edition blocks --internal-demucs and uncached full-mix runs cleanly
    monkeypatch.setenv("SEVENBR_EDITION", "commercial")
    assert app_main._maybe_dispatch_internal_subcommand(["app_main.py", "--internal-demucs", "x.wav"]) == 2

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

    # P0-17: Vocals-only job passes parts_override="vocals" and job.vocals=True
    monkeypatch.setenv("SEVENBR_EDITION", "full")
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

