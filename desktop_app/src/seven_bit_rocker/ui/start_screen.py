"""Retro 16-bit SNES Main Start Screen with START, SETTINGS, and HELP arcade menu."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..runtime.paths import asset_path
from ..runtime.sfx import SoundEffects
from ..version import APP_ATTRIBUTION, APP_TAGLINE, APP_TITLE_DISPLAY, APP_VERSION
from .theme import Colors
from .widgets.band_stage import BandLineupStage


class StartScreenWidget(QWidget):
    """Console-style Title / Start Screen displayed after the startup intro videos."""

    start_requested = Signal()
    settings_requested = Signal()
    help_requested = Signal()
    replay_intro_requested = Signal()
    credits_requested = Signal()

    def __init__(self, sfx: SoundEffects, parent=None) -> None:
        super().__init__(parent)
        self._sfx = sfx
        self._selected_idx = 0
        self._blink_on = True

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 14)
        root.setSpacing(12)
        root.addStretch(1)

        # Centered 16-bit Arcade Cabinet Card
        cabinet = QFrame()
        cabinet.setObjectName("StartCabinet")
        cabinet.setMaximumWidth(860)
        cabinet.setStyleSheet(
            f"QFrame#StartCabinet {{ background-color: {Colors.BG_PANEL}; "
            f"border-top: 4px solid {Colors.ACCENT_GOLD}; "
            f"border-left: 4px solid {Colors.ACCENT_GOLD}; "
            f"border-right: 4px solid {Colors.ACCENT_GOLD_DARK}; "
            f"border-bottom: 4px solid {Colors.ACCENT_GOLD_DARK}; }}"
        )

        cab_lay = QVBoxLayout(cabinet)
        cab_lay.setContentsMargins(28, 16, 28, 16)
        cab_lay.setSpacing(10)

        # Top cartridge ROM status strip
        top_meta = QHBoxLayout()
        rom_lbl = QLabel(f"7BR CARTRIDGE · v{APP_VERSION}")
        rom_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 17px;")
        top_meta.addWidget(rom_lbl)
        top_meta.addStretch(1)
        dsp_lbl = QLabel("★ LOCAL-FIRST & PRIVATE ★")
        dsp_lbl.setStyleSheet(
            f"color: {Colors.ACCENT_GREEN}; background-color: #0e2010; "
            f"border: 2px solid {Colors.ACCENT_GREEN_DARK}; padding: 2px 10px; font-size: 16px;"
        )
        top_meta.addWidget(dsp_lbl)
        cab_lay.addLayout(top_meta)

        # Official 7-Bit Rocker Circular Pixel Emblem!
        logo_lbl = QLabel()
        logo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_lbl.setStyleSheet("border: none; background: transparent;")
        logo_path = asset_path("sprites", "7br_logo.png")
        if logo_path.is_file():
            logo_lbl.setPixmap(
                QPixmap(str(logo_path)).scaled(
                    178,
                    178,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            cab_lay.addWidget(logo_lbl)
        else:
            title_lbl = QLabel(APP_TITLE_DISPLAY)
            title_lbl.setProperty("role", "heroTitle")
            title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cab_lay.addWidget(title_lbl)

        tag_lbl = QLabel(f'"{APP_TAGLINE}"  ·  {APP_ATTRIBUTION}')
        tag_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tag_lbl.setStyleSheet(f"color: {Colors.ACCENT_CYAN}; font-size: 22px;")
        cab_lay.addWidget(tag_lbl)

        # Full 7-Member 7BR Pixel Band Concert Stage!
        band_stage = BandLineupStage(sprite_size=68, show_labels=False)
        cab_lay.addWidget(band_stage)

        # Classic Vertical Arcade Menu (START / SETTINGS / HELP)
        menu_box = QFrame()
        menu_box.setProperty("panelStyle", "sunken")
        menu_lay = QVBoxLayout(menu_box)
        menu_lay.setContentsMargins(22, 12, 22, 12)
        menu_lay.setSpacing(8)

        self._start_btn = QPushButton("▶  START  ◀")
        self._start_btn.setProperty("btnVariant", "rock")
        self._start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._start_btn.setMinimumHeight(52)
        self._start_btn.setToolTip("Load a song or stems folder and auto-chart!")
        self._start_btn.clicked.connect(self._on_start)
        menu_lay.addWidget(self._start_btn)

        sub_row = QHBoxLayout()
        sub_row.setSpacing(12)

        self._settings_btn = QPushButton("SETTINGS")
        self._settings_btn.setProperty("btnVariant", "gold")
        self._settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._settings_btn.setMinimumHeight(42)
        self._settings_btn.setToolTip("Configure startup intro, SFX, output defaults & preferences")
        self._settings_btn.clicked.connect(self._on_settings)
        sub_row.addWidget(self._settings_btn, stretch=1)

        self._help_btn = QPushButton("HELP")
        self._help_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._help_btn.setMinimumHeight(42)
        self._help_btn.setToolTip("How to use 7-Bit Rocker, stems tips & Clone Hero / YARG guide")
        self._help_btn.clicked.connect(self._on_help)
        sub_row.addWidget(self._help_btn, stretch=1)

        menu_lay.addLayout(sub_row)

        self._menu_hint = QLabel(
            "START to load a song · SETTINGS to customize · HELP for quick-start guide"
        )
        self._menu_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._menu_hint.setProperty("role", "muted")
        menu_lay.addWidget(self._menu_hint)

        cab_lay.addWidget(menu_box)

        # Bottom utility links (Replay Intro & Credits)
        util_row = QHBoxLayout()
        util_row.setSpacing(10)
        util_row.addStretch(1)

        self._replay_btn = QPushButton("▶ REPLAY INTRO")
        self._replay_btn.setProperty("btnVariant", "compact")
        self._replay_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._replay_btn.clicked.connect(self._on_replay_intro)
        util_row.addWidget(self._replay_btn)

        self._credits_btn = QPushButton("ABOUT / CREDITS")
        self._credits_btn.setProperty("btnVariant", "compact")
        self._credits_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._credits_btn.clicked.connect(self._on_credits)
        util_row.addWidget(self._credits_btn)

        util_row.addStretch(1)
        cab_lay.addLayout(util_row)

        center_row = QHBoxLayout()
        center_row.addStretch(1)
        center_row.addWidget(cabinet, stretch=1)
        center_row.addStretch(1)
        root.addLayout(center_row)

        root.addStretch(1)

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(520)
        self._blink_timer.timeout.connect(self._pulse_start_arrows)
        self._blink_timer.start()

    def _pulse_start_arrows(self) -> None:
        self._blink_on = not self._blink_on
        self._start_btn.setText("▶  START  ◀" if self._blink_on else "   START   ")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._blink_timer.isActive():
            self._blink_timer.start()

    def hideEvent(self, event) -> None:
        self._blink_timer.stop()
        super().hideEvent(event)

    def _on_start(self) -> None:
        self._sfx.play("press_start")
        self.start_requested.emit()

    def _on_settings(self) -> None:
        self._sfx.play("button_blip")
        self.settings_requested.emit()

    def _on_help(self) -> None:
        self._sfx.play("button_blip")
        self.help_requested.emit()

    def _on_replay_intro(self) -> None:
        self._sfx.play("button_blip")
        self.replay_intro_requested.emit()

    def _on_credits(self) -> None:
        self._sfx.play("button_blip")
        self.credits_requested.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self._on_start()
            return
        super().keyPressEvent(event)
