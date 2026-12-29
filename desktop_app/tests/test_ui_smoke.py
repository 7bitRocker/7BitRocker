"""Offscreen PySide6 smoke & workflow tests covering every 7-Bit Rocker screen."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_MEDIA_BACKEND", "windows")

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seven_bit_rocker.backend import MockDSPEngine, UpdateCheckWorker, UpdateInfo
from seven_bit_rocker.runtime.sfx import SoundEffects
from seven_bit_rocker.ui.main_window import MainWindow
from seven_bit_rocker.ui.splash_screen import ArcadeSplashDialog
from seven_bit_rocker.ui.theme import Colors, build_stylesheet, load_retro_fonts


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    fonts = load_retro_fonts()
    app.setStyleSheet(build_stylesheet(fonts))
    return app


def test_retro_fonts_load_bundled_families(qapp: QApplication) -> None:
    fonts = load_retro_fonts()
    assert "press start" in fonts.pixel_header.lower()
    assert "vt323" in fonts.pixel_body.lower()


def test_splash_screen_copy_and_credits_mode(qapp: QApplication) -> None:
    sfx = SoundEffects(enabled=False)
    splash = ArcadeSplashDialog(sfx=sfx, auto_advance=True)
    text_blob = " ".join(lbl.text() for lbl in splash.findChildren(type(splash._auto_hint)))
    assert "7-BIT ROCKER" in text_blob
    assert "Chart Less, Rock More" in text_blob
    assert "The Last Bit is Up to You" in text_blob
    assert "LOCAL-FIRST & PRIVATE" in text_blob
    assert "YARG" in text_blob
    assert "Moonscraper" in text_blob
    assert "NOT neural networks" not in text_blob
    splash.close()


def test_main_window_start_screen_settings_help_and_charter_workflow(
    qapp: QApplication, tmp_path: Path
) -> None:
    from seven_bit_rocker.runtime.settings import AppSettings

    song = tmp_path / "boss_theme.mp3"
    song.write_bytes(b"ID3")
    cfg_path = tmp_path / "settings.json"

    engine = MockDSPEngine(step_delay_seconds=0.01)
    sfx = SoundEffects(enabled=False)
    settings = AppSettings(sfx_enabled=False)
    win = MainWindow(
        engine=engine,
        sfx=sfx,
        settings=settings,
        settings_path=cfg_path,
        start_on_menu=True,
        check_updates=False,
    )

    # Starts on the retro Start Screen (START / SETTINGS / HELP)
    assert win.is_on_start_screen is True
    assert win._menu_btn.isHidden() is True
    assert win.manual_window is None

    # Clicking HELP opens the standalone modeless OS booklet window without leaving Start Screen
    win.start_screen._on_help()
    assert win.is_on_start_screen is True
    manual_win = win.manual_window
    assert manual_win is not None
    assert manual_win.parent() is None
    assert manual_win.isWindow() is True
    assert manual_win.isModal() is False
    assert manual_win.isVisible() is True

    # Calling open_help() again reuses the same standalone OS window instance
    win.open_help()
    assert win.manual_window is manual_win

    # Jump to SETTINGS and change default difficulty & Auto-Dial
    win.start_screen._on_settings()
    assert win.tabs.currentIndex() == MainWindow.TAB_SETTINGS
    win.settings_tab._default_auto_dial_cb.setChecked(False)
    win.settings_tab._default_diff_slider.setValue(7)
    assert AppSettings.load(cfg_path).default_auto_dial is False
    assert AppSettings.load(cfg_path).default_difficulty == 7
    assert win.auto_charter_tab._auto_dial_cb.isChecked() is False
    assert win.auto_charter_tab._global_diff_slider.value() == 7

    # Jump to START -> Auto-Charter!
    win.show_start_screen(play_sfx=False)
    win.start_screen._on_start()
    assert win.tabs.currentIndex() == MainWindow.TAB_AUTO_CHARTER

    # Update banner hidden by default, displays exact retro gold text on UpdateInfo
    assert win.update_banner.isHidden() is True
    win.update_banner.show_update(
        UpdateInfo(version="1.2.0", download_url="https://github.com/7bitRocker/7BitRocker/releases")
    )
    assert win.update_banner.isHidden() is False
    assert "NEW CARTRIDGE AVAILABLE (v1.2.0) — CLICK TO DOWNLOAD" in win.update_banner._link_btn.text()

    # Tab 1: Auto-Charter starts clean with Quick Dials collapsed, Export Format selector & ROCK! disabled
    tab1 = win.auto_charter_tab
    assert tab1._dials_drawer.isHidden() is True
    assert tab1._rock_btn.isEnabled() is False
    assert tab1._format_combo.count() == 4
    assert tab1.selected_export_format == "yarg_folder"

    # Load song -> output defaults next to input, ROCK! activates
    assert tab1.load_audio_path(song) is True
    assert tab1._rock_btn.isEnabled() is True
    assert tab1._output_dir == tmp_path / "boss_theme [7BR]"

    # Trigger ROCK! and wait for worker QThread to finish
    tab1._start_charting()
    assert tab1._action_stack.currentIndex() == 1
    assert "If you see the rockers rocking, the charter is charting." in tab1._processing_stage._patience_hint.text()

    import time

    deadline = time.monotonic() + 5.0
    while tab1._action_stack.currentIndex() != 2 and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert tab1._action_stack.currentIndex() == 2  # STAGE CLEAR!
    assert (tmp_path / "boss_theme [7BR]" / "notes.mid").is_file()
    assert (tmp_path / "boss_theme [7BR]" / "song.ini").is_file()
    assert tab1._open_notes_btn.isHidden() is False

    # Tab 2: Chart Studio coming soon + coin Easter egg
    tab2 = win.chart_studio_tab
    assert tab2.credits_count == 0
    tab2._on_insert_coin()
    assert tab2.credits_count == 1

    # 6 clean main workspace tabs: Auto-Charter, Chart Studio, Converter, Settings, About / Donate!, Shout Outs
    assert win.tabs.count() == 6
    assert win.tabs.tabText(MainWindow.TAB_CONVERTER) == "3. CONVERTER"
    assert win.tabs.tabText(MainWindow.TAB_SETTINGS) == "4. SETTINGS"
    assert win.tabs.tabText(MainWindow.TAB_ABOUT_DONATE) == "5. ABOUT / DONATE!"
    assert win.tabs.tabText(MainWindow.TAB_SHOUT_OUTS) == "6. SHOUT OUTS"
    portrait_pm = win.about_donate_tab._portrait_label.pixmap()
    assert portrait_pm is not None and not portrait_pm.isNull()
    assert win.about_donate_tab.donate_url == "https://www.paypal.com/ncp/payment/5FH8QPEUENC9U"
    assert win.shout_outs_tab.entry_count >= 12
    from PySide6.QtWidgets import QLabel
    shout_texts = " ".join(lbl.text() for lbl in win.shout_outs_tab.findChildren(QLabel))
    assert "Michael Lane" in shout_texts
    assert "Rock Band 3 Customs Book" in shout_texts
    assert win._manual_btn.isVisibleTo(win) is True
    win.close()
    assert manual_win.isVisible() is False


def test_manual_booklet_window_pages_navigation_and_notes(
    qapp: QApplication, tmp_path: Path
) -> None:
    from PySide6.QtWidgets import QLabel
    from seven_bit_rocker.ui.manual_window import ManualBookletWindow

    notes_file = tmp_path / "manual_notes.txt"
    booklet = ManualBookletWindow(sfx=SoundEffects(enabled=False), notes_path=notes_file)
    assert booklet.page_count == 8
    assert booklet.current_page_index == 0

    booklet.next_page()
    assert booklet.current_page_index == 1
    booklet.prev_page()
    assert booklet.current_page_index == 0
    booklet.go_to_page(6)
    assert booklet.current_page_index == 6
    booklet.go_to_page(7)
    assert booklet.current_page_index == 7

    all_text = " ".join(lbl.text() for lbl in booklet.findChildren(QLabel))
    for expected in ("90%", "Moonscraper", "YARG", ".sng"):
        assert expected in all_text
    assert "7-BIT ROCKER BAND" in all_text.upper()
    band_page = booklet._pages_stack.widget(6)
    band_text = " ".join(lbl.text() for lbl in band_page.findChildren(QLabel)).upper()
    for removed in ("SYNTHIA", "BUCK", "AXEL", "MELODY", "RIOT", "CHORD"):
        assert removed not in band_text
    for removed in ("SYNTHIA", "BUCK", "AXEL", "MELODY", "RIOT"):
        assert removed not in all_text.upper()

    # Page 7 NOTES scratchpad persists locally
    assert booklet._notes_edit is not None
    booklet._notes_edit.setPlainText("Add custom guitar solo at bar 48")
    booklet.close()
    assert notes_file.is_file()
    assert "Add custom guitar solo at bar 48" in notes_file.read_text(encoding="utf-8")

    # Reloaded booklet restores saved notes
    booklet2 = ManualBookletWindow(sfx=SoundEffects(enabled=False), notes_path=notes_file)
    assert booklet2.notes_text == "Add custom guitar solo at bar 48"
    booklet2.close()


def test_band_gif_animations_load_in_qmovie(qapp: QApplication) -> None:
    from PySide6.QtGui import QMovie
    from seven_bit_rocker.runtime.paths import asset_path
    from seven_bit_rocker.ui.widgets.band_stage import BAND_LINEUP

    assert len(BAND_LINEUP) == 7
    assert not asset_path("band", "vocals_mini.png").exists()

    for role in ("drums", "guitar_lead", "guitar_rhythm", "bass", "keys", "vocals_punk", "vocals_pop"):
        movie = QMovie(str(asset_path("band", f"{role}_anim.gif")))
        assert movie.isValid() is True, f"Invalid GIF for {role}"
        assert movie.frameCount() >= 20, f"Unexpected frame count for {role}: {movie.frameCount()}"


def test_intro_video_dialog_two_clip_playlist_and_fade_out(qapp: QApplication) -> None:
    """Real end-to-end Media Foundation test: Clip 1 EndOfMedia -> Clip 2 playback -> fade to black."""
    import time
    from PySide6.QtMultimedia import QMediaPlayer
    from seven_bit_rocker.ui.intro_video import IntroVideoDialog

    dlg = IntroVideoDialog(muted=True)
    assert dlg.is_playable() is True
    assert len(dlg.playlist) == 2
    assert dlg.playlist[0].name == "7br_intro.mp4"
    assert dlg.playlist[1].name == "7br_band_intro.mp4"

    dlg.show()

    # Wait for Clip 1 to enter BufferedMedia with decoded frames before seeking near its end (9.4s)
    deadline = time.monotonic() + 3.0
    while (
        not dlg.has_video_frame
        or dlg._player is None
        or dlg._player.duration() < 9000
        or dlg._player.mediaStatus() != QMediaPlayer.MediaStatus.BufferedMedia
    ) and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)
    assert dlg.has_video_frame is True
    assert dlg.current_clip_index == 0
    assert dlg._player is not None
    dlg._player.setPosition(9450)

    # Wait for REAL EndOfMedia on Clip 1 -> fresh player launches Clip 2 and actually plays past 200ms!
    deadline = time.monotonic() + 4.0
    next_reseek = time.monotonic() + 0.15
    while (
        dlg.current_clip_index != 1
        or not dlg.has_video_frame
        or dlg._player is None
        or dlg._player.position() < 200
    ) and time.monotonic() < deadline:
        if (
            dlg.current_clip_index == 0
            and dlg._player is not None
            and dlg._player.position() < 8000
            and time.monotonic() >= next_reseek
        ):
            dlg._player.setPosition(9450)
            next_reseek = time.monotonic() + 0.25
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert dlg.current_clip_index == 1
    assert dlg.is_final_clip is True
    assert dlg.has_video_frame is True
    assert dlg._player is not None
    assert dlg._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
    assert dlg._player.position() >= 200

    # Seek Clip 2 into the final 1.2s outro window -> verify real fade-to-black & auto-close!
    deadline = time.monotonic() + 2.0
    while (
        dlg._player is not None
        and dlg._player.mediaStatus() != QMediaPlayer.MediaStatus.BufferedMedia
        and time.monotonic() < deadline
    ):
        QCoreApplication.processEvents()
        time.sleep(0.02)
    dlg._player.setPosition(9300)
    saw_fade = False
    deadline = time.monotonic() + 4.0
    next_reseek2 = time.monotonic() + 0.15
    while dlg.isVisible() and time.monotonic() < deadline:
        if (
            dlg._player is not None
            and dlg._player.position() < 8000
            and time.monotonic() >= next_reseek2
        ):
            dlg._player.setPosition(9300)
            next_reseek2 = time.monotonic() + 0.25
        QCoreApplication.processEvents()
        if dlg.fade_black_alpha > 0.25:
            saw_fade = True
        time.sleep(0.02)

    assert saw_fade is True
    assert dlg.fade_black_alpha == 1.0
    assert dlg.isVisible() is False
    dlg.close()


def test_update_worker_fails_silently_when_offline(qapp: QApplication) -> None:
    emitted: list[object] = []
    up_to_date: list[str] = []
    failed: list[str] = []
    # Unreachable local port fails fast and emits check_failed without raising exceptions
    worker = UpdateCheckWorker(
        url="http://127.0.0.1:9/nonexistent-version.json",
        local_version="1.0.0",
        timeout_seconds=0.3,
    )
    worker.update_available.connect(emitted.append)
    worker.up_to_date.connect(up_to_date.append)
    worker.check_failed.connect(failed.append)
    worker.start()
    assert worker.wait(3000) is True
    QCoreApplication.processEvents()
    assert emitted == []
    assert up_to_date == []
    assert len(failed) == 1


def test_settings_manual_update_check_button_and_banner_wiring(
    qapp: QApplication, tmp_path: Path, monkeypatch
) -> None:
    import io
    import json
    import urllib.request
    from seven_bit_rocker.backend.worker import UpdateInfo
    from seven_bit_rocker.runtime.settings import AppSettings
    from seven_bit_rocker.version import APP_VERSION

    win = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(sfx_enabled=False),
        settings_path=tmp_path / "upd_settings.json",
        start_on_menu=False,
        check_updates=False,
    )
    assert win.settings_tab._check_updates_now_btn.isEnabled() is True

    # Up-to-date path updates the status label without showing banner
    win.settings_tab._on_manual_update_up_to_date(APP_VERSION)
    assert f"Up to date (v{APP_VERSION})." in win.settings_tab._update_status_lbl.text()
    assert win.update_banner.isVisible() is False

    # Update-available path updates status label and shows banner
    win.settings_tab._on_manual_update_available(
        UpdateInfo(
            version="1.2.0",
            download_url="https://github.com/7bitRocker/7BitRocker/releases",
        )
    )
    assert "Update available: v1.2.0!" in win.settings_tab._update_status_lbl.text()
    assert win.update_banner.isHidden() is False
    assert "1.2.0" in win.update_banner.announced_version
    win.close()

    # Worker emits up_to_date (not update_available) when remote version equals local version
    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: _FakeResp(json.dumps({"version": APP_VERSION}).encode("utf-8")),
    )
    avail: list[object] = []
    same: list[str] = []
    errs: list[str] = []
    w = UpdateCheckWorker(url="https://example.invalid/version.json", local_version=APP_VERSION)
    w.update_available.connect(avail.append)
    w.up_to_date.connect(same.append)
    w.check_failed.connect(errs.append)
    w.start()
    assert w.wait(3000) is True
    QCoreApplication.processEvents()
    assert avail == []
    assert same == [APP_VERSION]
    assert errs == []


def test_wave3_retire_running_worker_safe_exit(qapp: QApplication) -> None:
    """P0-16: Closing a window while a QThread is mid-sleep retires the worker without qFatal."""
    import time
    from PySide6.QtCore import QThread
    from seven_bit_rocker.backend.worker import _EXITING_WORKERS, retire_running_worker

    class _SlowWorker(QThread):
        def __init__(self) -> None:
            super().__init__(None)
            self.cancel_called = False

        def request_cancel(self) -> None:
            self.cancel_called = True

        def run(self) -> None:
            time.sleep(0.25)

    w = _SlowWorker()
    w.start()
    retire_running_worker(w, wait_ms=10)
    assert w.cancel_called is True
    assert w in _EXITING_WORKERS
    deadline = time.monotonic() + 2.0
    while w in _EXITING_WORKERS and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)
    assert w not in _EXITING_WORKERS


def test_opt_in_cloud_gpu_settings_and_privacy_badge_sync(
    qapp: QApplication, tmp_path: Path
) -> None:
    from seven_bit_rocker.runtime.settings import AppSettings

    cfg_path = tmp_path / "cloud_settings.json"
    win = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(sfx_enabled=False),
        settings_path=cfg_path,
        start_on_menu=False,
        check_updates=False,
    )
    # Strictly offline by default & dark 16-bit QLineEdit styling prevents white-on-white inputs
    qss = build_stylesheet(load_retro_fonts())
    assert "QLineEdit {" in qss
    qline_block = qss.split("QLineEdit {", 1)[1].split("}", 1)[0]
    assert Colors.BG_SUNKEN in qline_block
    assert Colors.TEXT_PRIMARY in qline_block

    assert "LOCAL-FIRST & PRIVATE" in win._offline_badge.text()
    assert win.settings_tab._cloud_enable_cb.isChecked() is False

    # Enable opt-in BYO Modal GPU endpoint in Settings -> badge & job config update transparently
    win.settings_tab._cloud_url_edit.setText("https://me--7br-separate.modal.run")
    win.settings_tab._cloud_token_edit.setText("wk-demo:ws-demo")
    win.settings_tab._cloud_enable_cb.setChecked(True)

    saved = AppSettings.load(cfg_path)
    assert saved.use_cloud_stem_endpoint is True
    assert saved.cloud_stem_endpoint_url == "https://me--7br-separate.modal.run"
    assert "OPT-IN BYO GPU" in win._offline_badge.text()

    song = tmp_path / "demo_track.mp3"
    song.write_bytes(b"ID3")
    assert win.auto_charter_tab.load_audio_path(song) is True
    assert "Remote GPU Stemmer" in win.auto_charter_tab._ready_hint.text()
    job_cfg = win.auto_charter_tab.build_job_config()
    assert job_cfg is not None
    assert job_cfg.use_cloud_stem_endpoint is True
    assert job_cfg.cloud_stem_endpoint_url == "https://me--7br-separate.modal.run"

    # Resetting defaults restores Local-First & Private immediately
    win.settings_tab._reset_defaults()
    assert "LOCAL-FIRST & PRIVATE" in win._offline_badge.text()
    win.close()


def test_custom_output_folder_creates_song_subfolder_without_double_nesting(
    qapp: QApplication, tmp_path: Path
) -> None:
    from seven_bit_rocker.runtime.settings import AppSettings

    song1 = tmp_path / "02 Scrooge.mp3"
    song2 = tmp_path / "03 Another Song.mp3"
    song1.write_bytes(b"ID3")
    song2.write_bytes(b"ID3")

    parent_dir = tmp_path / "7BR Program Tests"
    parent_dir.mkdir()
    song_named_dir = tmp_path / "02 Scrooge"
    song_named_dir.mkdir()
    song_7br_dir = tmp_path / "02 Scrooge [7BR]"
    song_7br_dir.mkdir()

    win = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(sfx_enabled=False),
        settings_path=tmp_path / "sub_settings.json",
        start_on_menu=False,
        check_updates=False,
    )
    tab1 = win.auto_charter_tab

    # 1. Selecting a parent folder after loading song 1 puts output inside `<Song> [7BR]`
    assert tab1.load_audio_path(song1) is True
    tab1.set_custom_output_folder(parent_dir)
    assert tab1._output_dir == parent_dir / "02 Scrooge [7BR]"

    # 2. Loading song 2 while the custom parent folder is active targets song 2's own subfolder
    assert tab1.load_audio_path(song2) is True
    assert tab1._output_dir == parent_dir / "03 Another Song [7BR]"

    # 3. Selecting a folder already named after the song does not double-nest
    assert tab1.load_audio_path(song1) is True
    tab1.set_custom_output_folder(song_named_dir)
    assert tab1._output_dir == song_named_dir
    tab1.set_custom_output_folder(song_7br_dir)
    assert tab1._output_dir == song_7br_dir

    win.close()


def test_last_save_location_persists_across_restarts_and_next_track(
    qapp: QApplication, tmp_path: Path
) -> None:
    from seven_bit_rocker.runtime.settings import AppSettings

    song1 = tmp_path / "song1.mp3"
    song2 = tmp_path / "song2.mp3"
    song1.write_bytes(b"ID3")
    song2.write_bytes(b"ID3")

    saved_root = tmp_path / "MySavedCharts"
    saved_root.mkdir()
    cfg_path = tmp_path / "persisted_settings.json"

    # 1. Pick a custom save folder, verify it persists and resolves song1's subfolder
    win1 = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(sfx_enabled=False),
        settings_path=cfg_path,
        start_on_menu=False,
        check_updates=False,
    )
    tab1 = win1.auto_charter_tab
    assert tab1.load_audio_path(song1) is True
    tab1.set_custom_output_folder(saved_root)
    assert AppSettings.load(cfg_path).last_output_dir == str(saved_root)
    assert tab1._output_dir == saved_root / "song1 [7BR]"

    # 2. Clicking "CHART ANOTHER TRACK" keeps the remembered folder in Step 2
    tab1._reset_for_next_song()
    assert tab1._custom_output_root == saved_root
    assert str(saved_root) in tab1._output_path_label.text()
    win1.close()

    # 3. Relaunching loads last_output_dir by default before any audio is loaded
    reloaded = AppSettings.load(cfg_path)
    win2 = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=reloaded,
        settings_path=cfg_path,
        start_on_menu=False,
        check_updates=False,
    )
    tab2 = win2.auto_charter_tab
    assert tab2._custom_output_root == saved_root
    assert str(saved_root) in tab2._output_path_label.text()
    assert tab2.load_audio_path(song2) is True
    assert tab2._output_dir == saved_root / "song2 [7BR]"

    # 4. Clicking AUTO clears the remembered folder and reverts to next-to-input subfolder
    tab2.clear_custom_output_folder()
    assert AppSettings.load(cfg_path).last_output_dir == ""
    assert tab2._output_dir == tmp_path / "song2 [7BR]"
    win2.close()

    # 5. A deleted/missing last_output_dir falls back cleanly on startup
    stale_settings = AppSettings(
        sfx_enabled=False,
        last_output_dir=str(tmp_path / "DoesNotExistAnymore"),
    )
    win3 = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=stale_settings,
        settings_path=cfg_path,
        start_on_menu=False,
        check_updates=False,
    )
    tab3 = win3.auto_charter_tab
    assert tab3._custom_output_root is None
    assert tab3._output_path_label.text() == "Waiting for audio cartridge…"
    win3.close()


def test_album_folder_batch_charting_end_to_end(
    qapp: QApplication, tmp_path: Path
) -> None:
    import time
    from seven_bit_rocker.runtime.settings import AppSettings

    album_dir = tmp_path / "My Test Album"
    album_dir.mkdir()
    for name in ("01 First.mp3", "02 Second.mp3", "03 Third.mp3"):
        (album_dir / name).write_bytes(b"ID3")

    out_root = tmp_path / "Exports"
    out_root.mkdir()

    win = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(
            sfx_enabled=False,
            use_custom_default_output=True,
            custom_default_output_dir=str(out_root),
        ),
        settings_path=tmp_path / "album_settings.json",
        start_on_menu=False,
        check_updates=False,
    )
    tab1 = win.auto_charter_tab

    assert tab1.load_audio_path(album_dir) is True
    assert tab1._source is not None
    assert tab1._source.mode == "album_folder"
    assert tab1._source.track_count == 3

    expected_album_out = out_root / "My Test Album [7BR]"
    assert tab1._output_dir == expected_album_out
    configs = tab1.build_job_configs()
    assert len(configs) == 3
    assert [c.output_dir for c in configs] == [
        expected_album_out / "01 First [7BR]",
        expected_album_out / "02 Second [7BR]",
        expected_album_out / "03 Third [7BR]",
    ]

    tab1._start_charting()
    deadline = time.monotonic() + 8.0
    while tab1._action_stack.currentIndex() != 2 and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert tab1._action_stack.currentIndex() == 2
    assert "3/3 songs charted" in tab1._clear_summary_lbl.text()
    for track_sub in ("01 First [7BR]", "02 Second [7BR]", "03 Third [7BR]"):
        assert (expected_album_out / track_sub / "notes.mid").is_file()
        assert (expected_album_out / track_sub / "song.ini").is_file()
    win.close()


def test_album_batch_with_continuous_stitch_and_standalone_stitch_mode(
    qapp: QApplication, tmp_path: Path
) -> None:
    import time
    from seven_bit_rocker.backend.exporters import parse_song_ini
    from seven_bit_rocker.runtime.paths import STITCHED_ALBUM_MARKER
    from seven_bit_rocker.runtime.settings import AppSettings

    # ---- Flow A: One-shot batch + continuous full-album stitch ----
    album_dir = tmp_path / "Concept Album"
    album_dir.mkdir()
    for name in ("01 Dawn.mp3", "02 Noon.mp3", "03 Dusk.mp3"):
        (album_dir / name).write_bytes(b"ID3")

    out_root = tmp_path / "Exports"
    out_root.mkdir()

    win = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(
            sfx_enabled=False,
            use_custom_default_output=True,
            custom_default_output_dir=str(out_root),
        ),
        settings_path=tmp_path / "stitch_settings_a.json",
        start_on_menu=False,
        check_updates=False,
    )
    tab1 = win.auto_charter_tab
    assert tab1.load_audio_path(album_dir) is True
    assert tab1._stitch_panel.isHidden() is False
    assert tab1._stitch_enable_cb.isHidden() is False
    tab1.set_stitch_continuous_album(True)
    assert tab1._stitch_options_box.isHidden() is False

    tab1._stitch_name_edit.setText("Concept Album Live")
    tab1._stitch_artist_edit.setText("The Pixel Band")
    tab1._stitch_album_edit.setText("Concept Album")
    tab1._stitch_year_edit.setText("2026")

    tab1._start_charting()
    deadline = time.monotonic() + 8.0
    while tab1._action_stack.currentIndex() != 2 and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert tab1._action_stack.currentIndex() == 2
    assert "3/3 songs charted + stitched continuous album" in tab1._clear_summary_lbl.text()
    assert tab1._stitch_now_btn.isHidden() is True

    expected_batch_out = out_root / "Concept Album [7BR]"
    for track_sub in ("01 Dawn [7BR]", "02 Noon [7BR]", "03 Dusk [7BR]"):
        assert (expected_batch_out / track_sub / "notes.mid").is_file()

    stitched_a = expected_batch_out / "Concept Album Live [7BR]"
    assert (stitched_a / "notes.mid").is_file()
    assert (stitched_a / STITCHED_ALBUM_MARKER).is_file()
    ini_a = parse_song_ini(stitched_a / "song.ini")
    assert ini_a["name"] == "Concept Album Live"
    assert ini_a["artist"] == "The Pixel Band"
    assert ini_a["year"] == "2026"
    win.close()

    # ---- Flow B: Non-stitched batch -> Stage Clear "STITCH CONTINUOUS ALBUM" -> reorder & stitch ----
    album_b = tmp_path / "Separate LP"
    album_b.mkdir()
    for name in ("01 Track One.mp3", "02 Track Two.mp3"):
        (album_b / name).write_bytes(b"ID3")

    win2 = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(
            sfx_enabled=False,
            use_custom_default_output=True,
            custom_default_output_dir=str(out_root),
        ),
        settings_path=tmp_path / "stitch_settings_b.json",
        start_on_menu=False,
        check_updates=False,
    )
    tab2 = win2.auto_charter_tab
    assert tab2.load_audio_path(album_b) is True
    tab2.set_stitch_continuous_album(False)
    tab2._start_charting()
    deadline = time.monotonic() + 8.0
    while tab2._action_stack.currentIndex() != 2 and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert tab2._action_stack.currentIndex() == 2
    assert tab2._stitch_now_btn.isHidden() is False

    # Click shortcut to open just-charted album in standalone Stitch Mode
    tab2._stitch_now_btn.click()
    assert tab2._source is not None
    assert tab2._source.is_compiled_album is True
    assert tab2._dials_toggle_btn.isHidden() is True
    assert "STITCH FULL ALBUM" in tab2._rock_btn.text()
    assert tab2._stitch_tracks_list.count() == 2

    # Move Track 2 up above Track 1
    tab2._stitch_tracks_list.setCurrentRow(1)
    tab2._move_stitch_track(-1)
    assert tab2._stitch_tracks_list.item(0).text() == "02 Track Two"
    assert tab2._stitch_tracks_list.item(1).text() == "01 Track One"

    tab2._stitch_name_edit.setText("Separate LP Continuous")
    tab2._stitch_artist_edit.setText("Synth Heroes")
    stitch_cfg = tab2.build_stitch_config()
    assert stitch_cfg is not None
    assert [p.name for p in stitch_cfg.package_paths] == [
        "02 Track Two [7BR]",
        "01 Track One [7BR]",
    ]

    tab2._start_charting()
    deadline = time.monotonic() + 8.0
    while tab2._action_stack.currentIndex() != 2 and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert tab2._action_stack.currentIndex() == 2
    stitched_b = out_root / "Separate LP Continuous [7BR]"
    assert (stitched_b / "notes.mid").is_file()
    assert (stitched_b / STITCHED_ALBUM_MARKER).is_file()
    ini_b = parse_song_ini(stitched_b / "song.ini")
    assert ini_b["name"] == "Separate LP Continuous"
    assert ini_b["artist"] == "Synth Heroes"
    win2.close()


def test_long_bandcamp_output_paths_and_partial_batch_failure_ui(
    qapp: QApplication, tmp_path: Path
) -> None:
    import time
    from seven_bit_rocker.runtime.settings import AppSettings

    album_name = "Explosions in the Sky - Cold Dead Place – Anniversary"
    album_dir = tmp_path / album_name
    album_dir.mkdir()
    track_names = (
        f"{album_name} - 01 First Breath After Coma.flac",
        f"{album_name} - 02 The Only Moment We Were Alone.flac",
        f"{album_name} - 03 Six Days At The Bottom Of The Ocean.flac",
    )
    for name in track_names:
        (album_dir / name).write_bytes(b"fLaC")

    class _PartialFailEngine(MockDSPEngine):
        def run(self, config, on_progress, is_cancelled):
            if "01 First Breath" in config.input_path.name:
                return super().run(config, on_progress, is_cancelled)
            raise RuntimeError("boom")

    win = MainWindow(
        engine=_PartialFailEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(sfx_enabled=False),
        settings_path=tmp_path / "partial_fail_settings.json",
        start_on_menu=False,
        check_updates=False,
    )
    tab1 = win.auto_charter_tab
    assert tab1.load_audio_path(album_dir) is True
    configs = tab1.build_job_configs()
    assert len(configs) == 3
    for cfg in configs:
        assert len(str(cfg.output_dir)) <= 195
        assert album_name not in cfg.output_dir.name

    tab1._start_charting()
    deadline = time.monotonic() + 8.0
    while tab1._action_stack.currentIndex() != 2 and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert tab1._action_stack.currentIndex() == 2
    assert "BATCH FINISHED WITH ERRORS" in tab1._clear_badge.text()
    assert tab1._clear_errors_box.isHidden() is False
    err_txt = tab1._clear_errors_box.toPlainText()
    assert "02 The Only Moment" in err_txt
    assert "03 Six Days" in err_txt
    assert "boom" in err_txt
    assert tab1._stitch_now_btn.isHidden() is True
    win.close()


def test_ui_platform_switch_syncs_lead_rhythm_and_rb3_combined_bass_defaults(
    qapp: QApplication, tmp_path: Path
) -> None:
    from seven_bit_rocker.runtime.settings import AppSettings

    song = tmp_path / "cowboys.flac"
    song.write_bytes(b"fLaC")
    cfg_path = tmp_path / "routing_settings.json"

    win = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(sfx_enabled=False),
        settings_path=cfg_path,
        start_on_menu=False,
        check_updates=False,
    )
    tab1 = win.auto_charter_tab
    assert tab1.load_audio_path(song) is True

    # Default format (yarg_folder): Lead + Rhythm Guitar + Authentic Bass
    assert tab1._rhythm_track_cb.isEnabled() is True
    assert tab1._rhythm_track_cb.isChecked() is True
    assert "Lead + Rhythm Guitar (PART RHYTHM) + Authentic Bass" in tab1._platform_routing_lbl.text()
    cfg_yarg = tab1.build_job_config()
    assert cfg_yarg is not None
    assert cfg_yarg.resolved_guitar_bass_routing() == (True, "off")

    # Clone Hero + .chart: also Lead + Rhythm Guitar + Authentic Bass
    tab1.set_export_format("clonehero_chart")
    assert tab1._rhythm_track_cb.isEnabled() is True
    assert tab1._rhythm_track_cb.isChecked() is True
    cfg_ch = tab1.build_job_config()
    assert cfg_ch is not None
    assert cfg_ch.resolved_guitar_bass_routing() == (True, "off")

    # Switching to RB3 disables PART RHYTHM and defaults to Authentic Bass
    tab1.set_export_format("rb3_authoring")
    assert tab1._rhythm_track_cb.isEnabled() is False
    assert tab1._rhythm_track_cb.isChecked() is False
    assert "Authentic Bass" in tab1._platform_routing_lbl.text()
    cfg_rb3 = tab1.build_job_config()
    assert cfg_rb3 is not None
    assert cfg_rb3.resolved_guitar_bass_routing() == (False, "off")

    # Explicit 'platform' selection routes RB3 to Combined Bass ('auto')
    idx_plat = tab1._bass_mode_combo.findData("platform")
    assert idx_plat >= 0
    tab1._bass_mode_combo.setCurrentIndex(idx_plat)
    assert "Combined Bass" in tab1._platform_routing_lbl.text()
    cfg_rb3_plat = tab1.build_job_config()
    assert cfg_rb3_plat is not None
    assert cfg_rb3_plat.resolved_guitar_bass_routing() == (False, "auto")
    tab1._bass_mode_combo.setCurrentIndex(tab1._bass_mode_combo.findData("off"))

    # Switching back to YARG restores Lead + Rhythm Guitar + Authentic Bass cleanly
    tab1.set_export_format("yarg_folder")
    assert tab1._rhythm_track_cb.isEnabled() is True
    assert tab1._rhythm_track_cb.isChecked() is True
    cfg_back = tab1.build_job_config()
    assert cfg_back is not None
    assert cfg_back.resolved_guitar_bass_routing() == (True, "off")

    # Toggling the Settings tab default persists and syncs live to AutoCharterTab
    win.settings_tab._default_ch_yarg_rhythm_cb.setChecked(False)
    assert AppSettings.load(cfg_path).default_ch_yarg_rhythm_track is False
    assert tab1._rhythm_track_cb.isChecked() is False
    cfg_no_rhy = tab1.build_job_config()
    assert cfg_no_rhy is not None
    assert cfg_no_rhy.resolved_guitar_bass_routing() == (False, "off")

    win.close()


def test_ensemble_mode_and_deformer_ui_toggles(qapp: QApplication, tmp_path: Path) -> None:
    """Verify Orchestral / Ensemble Mode, Group-Play Drums & DeFormer 12-stem UI wiring."""
    from seven_bit_rocker.runtime.settings import AppSettings

    song = tmp_path / "carpenters_christmas.flac"
    song.write_bytes(b"fLaC")
    cfg_path = tmp_path / "ensemble_settings.json"

    win = MainWindow(
        engine=MockDSPEngine(step_delay_seconds=0.0),
        sfx=SoundEffects(enabled=False),
        settings=AppSettings(sfx_enabled=False),
        settings_path=cfg_path,
        start_on_menu=False,
        check_updates=False,
    )
    tab1 = win.auto_charter_tab
    tab3 = win.settings_tab
    assert tab1.load_audio_path(song) is True

    # Default off
    cfg_off = tab1.build_job_config()
    assert cfg_off is not None
    assert cfg_off.ensemble_mode is False
    assert cfg_off.group_play_drums is False

    # Enabling Ensemble Mode auto-arms Group-Play Percussion Assist & shows status badges
    tab1._ensemble_mode_cb.setChecked(True)
    assert tab1._group_play_drums_cb.isChecked() is True
    assert "ENSEMBLE" in tab1._dials_toggle_btn.text()
    assert "Orchestral Ensemble" in tab1._platform_routing_lbl.text()
    cfg_on = tab1.build_job_config()
    assert cfg_on is not None
    assert cfg_on.ensemble_mode is True
    assert cfg_on.group_play_drums is True

    # User can still disable Group-Play Drums independently while keeping Ensemble stem routing
    tab1._group_play_drums_cb.setChecked(False)
    cfg_no_gp = tab1.build_job_config()
    assert cfg_no_gp is not None
    assert cfg_no_gp.ensemble_mode is True
    assert cfg_no_gp.group_play_drums is False

    # Settings tab lists Meta DeFormer 12-stem in Remote Model combo & persists cleanly
    df_idx = tab3._cloud_model_combo.findData("deformer_m")
    assert df_idx >= 0
    tab3._cloud_model_combo.setCurrentIndex(df_idx)
    assert AppSettings.load(cfg_path).cloud_stem_model == "deformer_m"

    # Active Quality Tier badge updates cleanly across Tier 1, Tier 2, Tier 3, and Multitracks
    assert "TIER 1" in tab1._tier_badge_lbl.text()
    s_t2 = AppSettings.load(cfg_path)
    s_t2.use_cloud_stem_endpoint = True
    s_t2.cloud_stem_endpoint_url = "https://example--7br-stem-separate.modal.run"
    s_t2.cloud_stem_model = "bs_roformer_sw"
    tab1.apply_settings(s_t2)
    assert "TIER 2" in tab1._tier_badge_lbl.text()
    s_t2.cloud_stem_model = "deformer_m"
    tab1.apply_settings(s_t2)
    assert "TIER 3" in tab1._tier_badge_lbl.text()
    stems_dir = tmp_path / "studio_stems"
    stems_dir.mkdir()
    for name in ("guitar.wav", "bass.wav", "drums.wav"):
        (stems_dir / name).write_bytes(b"RIFF")
    tab1.load_audio_path(stems_dir)
    assert "MULTITRACKS" in tab1._tier_badge_lbl.text()

    win.close()







