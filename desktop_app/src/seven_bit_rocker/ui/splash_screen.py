"""Boot / Arcade Title Screen (2.5s auto-advance splash gate & About/Credits modal)."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QKeyEvent, QPainter, QPaintEvent, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ..runtime.paths import asset_path
from ..runtime.sfx import SoundEffects
from ..version import (
    APP_ATTRIBUTION,
    APP_TAGLINE,
    APP_TITLE_DISPLAY,
    APP_VERSION,
)
from .theme import Colors
from .widgets.band_stage import BandLineupStage


class _CountdownStrip(QFrame):
    """Thin retro pixel countdown bar for the 2.5-second boot auto-advance."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._ratio = 1.0
        self.setFixedHeight(8)

    def set_ratio(self, ratio: float) -> None:
        self._ratio = max(0.0, min(1.0, ratio))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(Colors.BG_SUNKEN))
        fill_w = int(w * self._ratio)
        if fill_w > 0:
            painter.fillRect(0, 0, fill_w, h, QColor(Colors.ACCENT_CYAN))
        painter.end()


class ArcadeSplashDialog(QDialog):
    """Retro SNES boot screen with blinking PRESS START and optional 2.5s auto-advance."""

    AUTO_ADVANCE_MS = 2500

    def __init__(
        self,
        sfx: SoundEffects,
        auto_advance: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._sfx = sfx
        self._auto_advance = auto_advance
        self._elapsed_ms = 0
        self._blink_on = True

        self.setWindowTitle(f"{APP_TITLE_DISPLAY} — Credits" if not auto_advance else APP_TITLE_DISPLAY)
        if auto_advance:
            self.setWindowFlags(
                Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint
            )
        else:
            self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.WindowCloseButtonHint)
        self.setModal(True)
        self.setFixedWidth(740)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        # Heavy 16-bit gold-and-cyan cabinet frame (scoped strictly by ID so child frames keep their own style)
        cabinet = QFrame()
        cabinet.setObjectName("SplashCabinet")
        cabinet.setStyleSheet(
            f"QFrame#SplashCabinet {{ background-color: {Colors.BG_CRT}; "
            f"border-top: 4px solid {Colors.ACCENT_GOLD}; "
            f"border-left: 4px solid {Colors.ACCENT_GOLD}; "
            f"border-right: 4px solid {Colors.ACCENT_GOLD_DARK}; "
            f"border-bottom: 4px solid {Colors.ACCENT_GOLD_DARK}; }}"
        )
        outer.addWidget(cabinet)

        layout = QVBoxLayout(cabinet)
        layout.setContentsMargins(32, 24, 32, 22)
        layout.setSpacing(12)

        # Top arcade marquee line
        top_meta = QHBoxLayout()
        ver_lbl = QLabel(f"CARTRIDGE ROM v{APP_VERSION}")
        ver_lbl.setStyleSheet(
            f"border: none; color: {Colors.TEXT_MUTED}; font-size: 16px;"
        )
        top_meta.addWidget(ver_lbl)
        top_meta.addStretch(1)
        dsp_chip = QLabel("LOCAL-FIRST & PRIVATE")
        dsp_chip.setStyleSheet(
            f"border: 2px solid {Colors.ACCENT_GREEN_DARK}; background-color: #0e2010; "
            f"color: {Colors.ACCENT_GREEN}; padding: 2px 8px; font-size: 16px;"
        )
        top_meta.addWidget(dsp_chip)
        layout.addLayout(top_meta)

        # Official 7-Bit Rocker Circular Pixel Emblem (plus title for accessibility)
        logo_path = asset_path("sprites", "7br_logo.png")
        if logo_path.is_file():
            logo_lbl = QLabel()
            logo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            logo_lbl.setStyleSheet("border: none; background: transparent;")
            logo_lbl.setPixmap(
                QPixmap(str(logo_path)).scaled(
                    138,
                    138,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            layout.addWidget(logo_lbl)

        title_lbl = QLabel(APP_TITLE_DISPLAY)
        title_lbl.setProperty("role", "heroTitle")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setStyleSheet("border: none; font-size: 20px;")
        layout.addWidget(title_lbl)

        # Tagline
        tagline_lbl = QLabel(f'"{APP_TAGLINE}"')
        tagline_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tagline_lbl.setStyleSheet(
            f"border: none; color: {Colors.ACCENT_CYAN}; font-size: 25px;"
        )
        layout.addWidget(tagline_lbl)

        # Attribution
        attr_lbl = QLabel(f"— {APP_ATTRIBUTION} —")
        attr_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        attr_lbl.setStyleSheet(
            f"border: none; color: {Colors.ACCENT_GOLD}; font-size: 20px;"
        )
        layout.addWidget(attr_lbl)

        # Full 7-Member 7BR Pixel Band Stage Lineup!
        band_stage = BandLineupStage(sprite_size=70, show_labels=False)
        layout.addWidget(band_stage)

        # Dedication & Classic DSP Engine Note Box
        note_box = QFrame()
        note_box.setProperty("panelStyle", "sunken")
        note_layout = QVBoxLayout(note_box)
        note_layout.setContentsMargins(18, 14, 18, 16)
        note_layout.setSpacing(8)

        dedication = QLabel(
            "Dedicated to the custom rhythm-gaming community — Clone Hero, YARG, and Rock Band."
        )
        dedication.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dedication.setWordWrap(True)
        dedication.setStyleSheet(f"border: none; color: {Colors.TEXT_PRIMARY}; font-size: 20px;")
        note_layout.addWidget(dedication)

        engine_note = QLabel(
            "Exports ready-to-play YARG folders, Clone Hero + Moonscraper .chart packs, "
            "single-file .sng archives, and RB3 authoring MIDIs. 7BR gets your track 90%+ "
            "there locally; add custom flourishes, guitar solos, and drum solos (the last bit!) "
            "in Moonscraper or REAPER."
        )
        engine_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        engine_note.setWordWrap(True)
        engine_note.setMinimumHeight(76)
        engine_note.setStyleSheet(
            f"border: none; color: {Colors.TEXT_SECONDARY}; font-size: 19px; padding-bottom: 4px;"
        )
        note_layout.addWidget(engine_note)

        layout.addWidget(note_box)

        # Action Button (blinking PRESS START on boot; REPLAY INTRO + RETURN TO STAGE in Credits)
        btn_wrap = QHBoxLayout()
        btn_wrap.setSpacing(12)
        btn_wrap.addStretch(1)
        if not auto_advance and asset_path("video", "7br_intro.mp4").is_file():
            self._replay_intro_btn = QPushButton("▶ REPLAY INTRO VIDEO")
            self._replay_intro_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._replay_intro_btn.clicked.connect(self._replay_intro)
            btn_wrap.addWidget(self._replay_intro_btn)
        self._start_btn = QPushButton(
            "▶ PRESS START ◀" if auto_advance else "RETURN TO STAGE"
        )
        self._start_btn.setProperty("btnVariant", "gold")
        self._start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._start_btn.setMinimumWidth(240)
        self._start_btn.clicked.connect(self._trigger_start)
        btn_wrap.addWidget(self._start_btn)
        btn_wrap.addStretch(1)
        layout.addLayout(btn_wrap)

        # Auto-advance footer (boot mode only)
        self._countdown_strip = _CountdownStrip()
        self._auto_hint = QLabel("AUTO-ADVANCING IN 2.5s · PRESS ENTER OR CLICK TO START")
        self._auto_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._auto_hint.setStyleSheet(f"border: none; color: {Colors.TEXT_MUTED}; font-size: 16px;")

        if auto_advance:
            layout.addWidget(self._countdown_strip)
            layout.addWidget(self._auto_hint)
        else:
            credits_footer = QLabel(
                "Dual-Licensed (GPLv3 / Commercial) · UI powered by Qt / PySide6 (LGPLv3) · "
                "Fonts: Press Start 2P & VT323 (SIL OFL)"
            )
            credits_footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
            credits_footer.setStyleSheet(
                f"border: none; color: {Colors.TEXT_MUTED}; font-size: 16px;"
            )
            layout.addWidget(credits_footer)

        # Timers
        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(450)
        self._blink_timer.timeout.connect(self._pulse_start_prompt)
        if auto_advance:
            self._blink_timer.start()

        self._advance_timer = QTimer(self)
        self._advance_timer.setInterval(50)
        self._advance_timer.timeout.connect(self._tick_auto_advance)
        if auto_advance:
            self._advance_timer.start()

    def _pulse_start_prompt(self) -> None:
        self._blink_on = not self._blink_on
        self._start_btn.setText("▶ PRESS START ◀" if self._blink_on else "  PRESS START  ")

    def _tick_auto_advance(self) -> None:
        self._elapsed_ms += 50
        remaining = max(0, self.AUTO_ADVANCE_MS - self._elapsed_ms)
        self._countdown_strip.set_ratio(remaining / self.AUTO_ADVANCE_MS)
        self._auto_hint.setText(
            f"AUTO-ADVANCING IN {remaining / 1000.0:.1f}s · PRESS ENTER OR CLICK TO START"
        )
        if remaining <= 0:
            self._stop_timers()
            self.accept()

    def _replay_intro(self) -> None:
        from .intro_video import IntroVideoDialog

        self._sfx.play("button_blip")
        dlg = IntroVideoDialog(muted=not self._sfx.enabled, parent=self)
        if dlg.is_playable():
            dlg.exec()

    def _trigger_start(self) -> None:
        self._stop_timers()
        if self._auto_advance:
            self._sfx.play("press_start")
        else:
            self._sfx.play("button_blip")
        self.accept()

    def _stop_timers(self) -> None:
        self._blink_timer.stop()
        self._advance_timer.stop()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self._trigger_start()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self._stop_timers()
        super().closeEvent(event)
