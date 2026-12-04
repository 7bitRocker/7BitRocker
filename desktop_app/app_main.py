"""7-Bit Rocker (7BR) standalone desktop application entry point."""

from __future__ import annotations

import argparse
import ctypes
import multiprocessing
import os
import sys
from pathlib import Path

# Ensure local src/ and parent AutoCharter repo are importable in dev and direct launches
_DESKTOP_ROOT = Path(__file__).resolve().parent
_SRC = _DESKTOP_ROOT / "src"
_REPO_ROOT = _DESKTOP_ROOT.parent
for _p in (_SRC, _REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import seven_bit_rocker  # noqa: F401  (preloads Windows System32 ICU before PySide6)
from seven_bit_rocker.runtime.console_guard import install_windowed_stream_guard

# MUST run before Qt or backend imports so --windowed builds never crash on None streams
install_windowed_stream_guard()


def _maybe_dispatch_internal_subcommand(argv: list[str]) -> int | None:
    """Handle `--internal-demucs ...` inside frozen builds without launching a GUI window."""
    if len(argv) >= 2 and argv[1] == "--internal-demucs":
        if os.environ.get("SEVENBR_EDITION", "").strip().lower() == "commercial":
            print(
                "[7-Bit Rocker] Demucs stem separation is disabled in Commercial Edition. "
                "Please load a pre-separated stems folder.",
                file=sys.stderr,
            )
            return 2
        try:
            from demucs.separate import main as demucs_main
        except ImportError:
            print(
                "[7-Bit Rocker] Optional dependency 'demucs' is not installed. "
                "Please load a pre-separated stems folder or install demucs.",
                file=sys.stderr,
            )
            return 2

        demucs_main(argv[2:])
        return 0
    return None


def _set_windows_app_id(app_version: str) -> None:
    """Assign a Windows AppUserModelID so the taskbar uses our crisp custom .ico."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                f"SevenBitRocker.DesktopApp.{app_version}"
            )
        except Exception:
            pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from seven_bit_rocker.version import APP_NAME, APP_VERSION

    parser = argparse.ArgumentParser(description=f"{APP_NAME} v{APP_VERSION} Desktop UI")
    parser.add_argument(
        "--skip-intro",
        action="store_true",
        help="Skip the startup intro videos and open directly on the Start Screen.",
    )
    parser.add_argument(
        "--skip-splash",
        action="store_true",
        help="Alias for --skip-intro; opens directly on the Start Screen.",
    )
    parser.add_argument(
        "--direct-charter",
        action="store_true",
        help="Skip the Start Screen and open directly into Tab 1 (Auto-Charter).",
    )
    parser.add_argument(
        "--preview-update-banner",
        action="store_true",
        help="Show a simulated 'New Cartridge Available' banner for visual testing.",
    )
    parser.add_argument(
        "--no-update-check",
        action="store_true",
        help="Disable the non-blocking startup check against GitHub version.json.",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="Start with retro 16-bit UI sound effects and intro audio muted.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    install_windowed_stream_guard()

    # Handle internal headless worker dispatch before touching Qt
    raw_argv = [sys.argv[0], *argv] if argv is not None else sys.argv
    sub_rc = _maybe_dispatch_internal_subcommand(raw_argv)
    if sub_rc is not None:
        return sub_rc

    if sys.platform == "win32":
        os.environ.setdefault("QT_MEDIA_BACKEND", "windows")

    from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from seven_bit_rocker.backend import create_default_engine
    from seven_bit_rocker.runtime.paths import asset_path
    from seven_bit_rocker.runtime.settings import AppSettings
    from seven_bit_rocker.runtime.sfx import SoundEffects
    from seven_bit_rocker.ui.intro_video import IntroVideoDialog
    from seven_bit_rocker.ui.main_window import MainWindow
    from seven_bit_rocker.ui.theme import build_stylesheet, load_retro_fonts
    from seven_bit_rocker.version import APP_NAME, APP_VERSION

    _set_windows_app_id(APP_VERSION)
    args = parse_args(argv)

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")

    ico_path = asset_path("icons", "7br_icon.ico")
    if ico_path.is_file():
        app.setWindowIcon(QIcon(str(ico_path)))

    fonts = load_retro_fonts()
    app.setStyleSheet(build_stylesheet(fonts))

    settings = AppSettings.load()
    sfx = SoundEffects(enabled=(settings.sfx_enabled and not args.mute))

    played_intro = False
    should_play_intro = (
        settings.play_intro_on_startup
        and not args.skip_intro
        and not args.skip_splash
        and not args.direct_charter
    )
    if should_play_intro:
        intro = IntroVideoDialog(muted=(args.mute or not settings.sfx_enabled))
        if intro.is_playable():
            intro.exec()
            played_intro = True

    window = MainWindow(
        engine=create_default_engine(),
        sfx=sfx,
        settings=settings,
        start_on_menu=not args.direct_charter,
        check_updates=not args.no_update_check,
        preview_update_banner=args.preview_update_banner,
    )

    if played_intro and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        window.setWindowOpacity(0.0)
        window.show()
        fade_in = QPropertyAnimation(window, b"windowOpacity", window)
        fade_in.setDuration(320)
        fade_in.setStartValue(0.0)
        fade_in.setEndValue(1.0)
        fade_in.setEasingCurve(QEasingCurve.Type.OutCubic)
        fade_in.start()
        window._boot_fade_anim = fade_in
    else:
        window.show()

    if getattr(args, "smoke_test", False):
        QTimer.singleShot(150, app.quit)

    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
