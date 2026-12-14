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
    assert "100% LOCAL & OFFLINE" in text_blob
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
        UpdateInfo(version="1.2.0", download_url="https://github.com/aeburger30/7BitRocker/releases")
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

    # 5 clean main workspace tabs: Auto-Charter, Chart Studio, Settings, About / Donate!, Shout Outs (Manual lives in OS window)
    assert win.tabs.count() == 5
    assert win.tabs.tabText(MainWindow.TAB_ABOUT_DONATE) == "4. ABOUT / DONATE!"
    assert win.tabs.tabText(MainWindow.TAB_SHOUT_OUTS) == "5. SHOUT OUTS"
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
    for expected in ("90%", "Moonscraper", "YARG", ".sng", "7BR DRUMS", "SYNTHIA", "BUCK", "AXEL", "MELODY", "RIOT", "CHORD"):
        assert expected in all_text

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
    # Unreachable local port fails fast and must fail silently with zero exceptions
    worker = UpdateCheckWorker(
        url="http://127.0.0.1:9/nonexistent-version.json",
        local_version="1.0.0",
        timeout_seconds=0.3,
    )
    worker.update_available.connect(emitted.append)
    worker.start()
    assert worker.wait(3000) is True
    assert emitted == []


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

    assert "100% LOCAL & OFFLINE" in win._offline_badge.text()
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

    # Resetting defaults restores 100% Local & Offline immediately
    win.settings_tab._reset_defaults()
    assert "100% LOCAL & OFFLINE" in win._offline_badge.text()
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


