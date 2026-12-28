"""Render PNG screenshots of every 7-Bit Rocker screen & state for visual QA."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_MEDIA_BACKEND", "windows")

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import seven_bit_rocker  # noqa: E402, F401  (preloads System32 icuuc.dll before PySide6)
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from seven_bit_rocker.backend import ChartResult, MockDSPEngine, UpdateInfo
from seven_bit_rocker.runtime.sfx import SoundEffects
from seven_bit_rocker.ui.intro_video import IntroVideoDialog
from seven_bit_rocker.ui.main_window import MainWindow
from seven_bit_rocker.ui.manual_window import ManualBookletWindow
from seven_bit_rocker.ui.splash_screen import ArcadeSplashDialog
from seven_bit_rocker.ui.theme import build_stylesheet, load_retro_fonts


def _flush(app: QApplication, ticks: int = 4) -> None:
    for _ in range(ticks):
        QCoreApplication.processEvents()


def main() -> None:
    out_dir = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else str(ROOT / "build" / "screenshots")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    app = QApplication([])
    app.setStyle("Fusion")
    fonts = load_retro_fonts()
    app.setStyleSheet(build_stylesheet(fonts))
    sfx = SoundEffects(enabled=False)

    # 0. Startup Console Intro Video Sequence (Clip 1 Dedication + Clip 2 Band Intro!)
    import time
    from PySide6.QtMultimedia import QMediaPlayer
    intro = IntroVideoDialog(muted=True)
    if intro.is_playable():
        intro.show()
        deadline = time.monotonic() + 3.0
        while not intro.has_video_frame and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.02)
        _flush(app)
        intro.grab().save(str(out_dir / "00_intro_video.png"))

        # Advance to Clip 2 (7BR Band Intro) and seek to ~3.5s (bright neon stage lights!)
        intro._schedule_next_clip()
        deadline = time.monotonic() + 3.0
        while (intro.current_clip_index != 1 or not intro.has_video_frame) and time.monotonic() < deadline:
            QCoreApplication.processEvents()
            time.sleep(0.02)
        if intro._player is not None:
            intro._player.setPosition(3500)
        time.sleep(0.35)
        _flush(app, ticks=10)
        intro.grab().save(str(out_dir / "00b_band_intro_video.png"))
        intro.finish_intro(fade=False)
        intro.close()

    # 1. Credits / Splash Dialog with Official 7BR Logo
    splash = ArcadeSplashDialog(sfx=sfx, auto_advance=False)
    splash.show()
    _flush(app)
    splash.grab().save(str(out_dir / "01b_credits_modal.png"))
    splash.close()

    # Main Window at crisp default 980x890 desktop size (opens on Start Screen!)
    win = MainWindow(engine=MockDSPEngine(), sfx=sfx, start_on_menu=True, check_updates=False)
    win.resize(980, 890)
    win.show()
    _flush(app)

    # 1a. Retro SNES Start Screen (7BR Logo + 8-Member Band + START / SETTINGS / HELP!)
    win.grab().save(str(out_dir / "01_start_screen.png"))

    # 2. Auto-Charter Idle (entered via START)
    win.open_auto_charter()
    _flush(app)
    win.grab().save(str(out_dir / "02_auto_charter_idle.png"))

    # Create temporary stems folder for loaded state screenshots
    with tempfile.TemporaryDirectory() as tmp:
        stems = Path(tmp) / "Cyber_Dragon_Stems"
        stems.mkdir()
        for f in ["guitar.wav", "bass.wav", "drums.wav", "keys.flac", "vocals.ogg"]:
            (stems / f).write_bytes(b"RIFF")

        # 3. Loaded Stems + Quick Dials Expanded + Gold Update Banner
        win.update_banner.show_update(
            UpdateInfo(
                version="1.2.0",
                download_url="https://github.com/7bitRocker/7BitRocker/releases",
            )
        )
        win.auto_charter_tab.load_audio_path(stems)
        win.auto_charter_tab.set_quick_dials_expanded(True)
        win.resize(980, 990)
        _flush(app)
        win.grab().save(str(out_dir / "03_loaded_dials_banner.png"))

        # 4. Live Processing Stage at default 980x890 (animated lead guitarist power solo + equalizer!)
        win.auto_charter_tab.set_quick_dials_expanded(False)
        win.resize(980, 890)
        stage = win.auto_charter_tab._processing_stage
        stage.start_stage()
        for _ in range(5):
            stage._tick_animation()
        stage.update_progress(
            64,
            "Mapping Lead Guitar…",
            "Guitar target difficulty dial: 5/10 — extracting solo onsets locally…",
        )
        stage._band_sprite.jump_to_peak_frame()
        stage.append_log("[DSP  22%] Analyzing Tempo & Beat Grid… (142.0 BPM locked)")
        stage.append_log("[DSP  36%] Computing Spectral Onsets… (classic HPSS active)")
        stage.append_log("[DSP  64%] Mapping Lead Guitar… (quantizing 5-fret run)")
        win.auto_charter_tab._action_stack.setCurrentIndex(1)
        _flush(app)
        win.grab().save(str(out_dir / "04_processing_stage.png"))
        stage.stop_stage()

        # 5. STAGE CLEAR! Completion Card with Thumbs-Up Bassist
        out_folder = Path(tmp) / "Cyber_Dragon_Stems [7BR]"
        out_folder.mkdir()
        notes_md = out_folder / "CHARTER_NOTES.md"
        notes_md.write_text("# Charter Notes\n", encoding="utf-8")
        fake_res = ChartResult(
            output_dir=out_folder,
            chart_file=out_folder / "notes.chart",
            generated_files=(out_folder / "notes.chart", out_folder / "song.ini", notes_md),
            instruments_charted=("guitar", "bass", "drums", "keys", "vocals"),
            elapsed_seconds=3.4,
            summary=(
                "Preview package created for 'Cyber_Dragon_Stems' "
                "(Guitar, Bass, Drums, Keys, Vocals) in 3.4s — ready for YARG & Clone Hero!"
            ),
            charter_notes_path=notes_md,
            is_mock_preview=True,
        )
        win.auto_charter_tab._on_chart_completed(fake_res)
        _flush(app)
        win.grab().save(str(out_dir / "05_stage_clear.png"))

    # 6. Tab 2: Chart Studio (Locked / Coming Soon with flanking band rockers!)
    win.update_banner.hide()
    win.resize(980, 840)
    win.tabs.setCurrentIndex(MainWindow.TAB_CHART_STUDIO)
    win.chart_studio_tab._on_insert_coin()
    win.chart_studio_tab._left_rocker.jump_to_peak_frame()
    win.chart_studio_tab._right_rocker.jump_to_peak_frame()
    _flush(app)
    win.grab().save(str(out_dir / "06_chart_studio.png"))
    win.chart_studio_tab._stop_coin_jam()

    # 7. Tab 3: Settings
    win.open_settings()
    win.resize(980, 860)
    _flush(app)
    win.grab().save(str(out_dir / "09_settings_tab.png"))

    # 8. Standalone SNES Instruction Booklet OS Window (Cover, Quick-Start, Formats, Band, Notes)
    with tempfile.TemporaryDirectory() as notes_tmp:
        booklet = ManualBookletWindow(
            sfx=sfx,
            notes_path=Path(notes_tmp) / "manual_notes.txt",
        )
        booklet.show()
        for idx, fname in (
            (0, "07a_manual_cover.png"),
            (2, "07b_manual_quickstart.png"),
            (5, "07c_manual_formats.png"),
            (6, "07d_manual_band_roster.png"),
            (7, "07e_manual_notes.png"),
        ):
            booklet.go_to_page(idx, play_sfx=False)
            if idx == 7 and booklet._notes_edit is not None:
                booklet._notes_edit.setPlainText(
                    "Bar 33: Polish lead guitar trill in Moonscraper\n"
                    "Bar 64: Add double crash on chorus outro"
                )
            _flush(app)
            booklet.grab().save(str(out_dir / fname))
        booklet.close()

    win.close()
    print(f"Saved UI + Manual Booklet screenshots to {out_dir}")


if __name__ == "__main__":
    main()
