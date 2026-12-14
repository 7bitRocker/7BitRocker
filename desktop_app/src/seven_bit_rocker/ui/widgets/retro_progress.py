"""Retro segmented 16-bit progress bar, 5-fret LED equalizer, and animated rocker stage."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from ...runtime.paths import asset_path
from ..theme import Colors
from .band_stage import BAND_STAGE_CYCLE, BandSpriteWidget, resolve_band_role_for_stage


class SegmentedProgressBar(QFrame):
    """Chunky 16-bit SNES segmented pixel progress bar (0..100%)."""

    def __init__(self, segments: int = 24, parent=None) -> None:
        super().__init__(parent)
        self._segments = max(8, segments)
        self._value = 0
        self.setMinimumHeight(34)
        self.setMaximumHeight(34)

    @property
    def value(self) -> int:
        return self._value

    def setValue(self, percent: int) -> None:
        clamped = max(0, min(100, int(percent)))
        if clamped != self._value:
            self._value = clamped
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        rect = self.rect()
        w = rect.width()
        h = rect.height()

        # Outer 16-bit sunken bevel box
        painter.fillRect(0, 0, w, h, QColor(Colors.BG_SUNKEN))
        painter.fillRect(0, 0, w, 3, QColor(Colors.BORDER_DARK))
        painter.fillRect(0, 0, 3, h, QColor(Colors.BORDER_DARK))
        painter.fillRect(0, h - 3, w, 3, QColor(Colors.BORDER_LIGHT))
        painter.fillRect(w - 3, 0, 3, h, QColor(Colors.BORDER_LIGHT))

        inner_x = 6
        inner_y = 6
        inner_w = max(1, w - 12)
        inner_h = max(1, h - 12)

        gap = 3
        seg_w = max(4, (inner_w - gap * (self._segments - 1)) // self._segments)
        filled = int(round((self._value / 100.0) * self._segments))

        for i in range(self._segments):
            sx = inner_x + i * (seg_w + gap)
            if sx + seg_w > w - 5:
                break
            if i < filled:
                if self._value >= 100:
                    fill_col = QColor(Colors.ACCENT_GREEN)
                    hi_col = QColor("#b8ffaa")
                    lo_col = QColor(Colors.ACCENT_GREEN_DARK)
                elif i >= int(self._segments * 0.78):
                    fill_col = QColor(Colors.ACCENT_GOLD)
                    hi_col = QColor("#fff39e")
                    lo_col = QColor(Colors.ACCENT_GOLD_DARK)
                else:
                    fill_col = QColor(Colors.ACCENT_CYAN)
                    hi_col = QColor("#9ef9ff")
                    lo_col = QColor(Colors.ACCENT_CYAN_DARK)

                painter.fillRect(sx, inner_y, seg_w, inner_h, fill_col)
                painter.fillRect(sx, inner_y, seg_w, 3, hi_col)
                painter.fillRect(sx, inner_y + inner_h - 3, seg_w, 3, lo_col)
            else:
                painter.fillRect(sx, inner_y, seg_w, inner_h, QColor("#181826"))
                painter.fillRect(sx, inner_y, seg_w, 2, QColor("#10101a"))

        painter.end()


class RetroEqualizerWidget(QFrame):
    """Animated 10-band 16-bit LED equalizer styled in the 5-fret arcade palette."""

    _BAR_COLORS = (
        Colors.ACCENT_GREEN,
        Colors.ACCENT_RED,
        Colors.ACCENT_GOLD,
        Colors.ACCENT_BLUE,
        Colors.ACCENT_ORANGE,
        Colors.ACCENT_ORANGE,
        Colors.ACCENT_BLUE,
        Colors.ACCENT_GOLD,
        Colors.ACCENT_RED,
        Colors.ACCENT_GREEN,
    )

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._tick = 0
        self._active = False
        self._levels = [2] * len(self._BAR_COLORS)
        self._peaks = [2] * len(self._BAR_COLORS)
        self._max_blocks = 10
        self.setMinimumSize(180, 96)
        self.setMaximumHeight(110)

    def step_animation(self) -> None:
        """Advance one arcade beat frame."""
        self._tick += 1
        for i in range(len(self._levels)):
            phase = self._tick * 0.45 + i * 0.75
            wave = 0.5 + 0.5 * math.sin(phase)
            harmonic = 0.5 + 0.5 * math.cos(phase * 1.63 + i)
            level = 2 + int((0.62 * wave + 0.38 * harmonic) * (self._max_blocks - 2))
            self._levels[i] = max(1, min(self._max_blocks, level))
            if self._levels[i] >= self._peaks[i]:
                self._peaks[i] = self._levels[i]
            elif self._tick % 2 == 0 and self._peaks[i] > 1:
                self._peaks[i] -= 1
        self.update()

    def reset_idle(self) -> None:
        self._levels = [2] * len(self._BAR_COLORS)
        self._peaks = [2] * len(self._BAR_COLORS)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(Colors.BG_SUNKEN))
        painter.fillRect(0, 0, w, 2, QColor(Colors.BORDER_DARK))
        painter.fillRect(0, 0, 2, h, QColor(Colors.BORDER_DARK))
        painter.fillRect(0, h - 2, w, 2, QColor(Colors.BORDER_LIGHT))
        painter.fillRect(w - 2, 0, 2, h, QColor(Colors.BORDER_LIGHT))

        cols = len(self._BAR_COLORS)
        pad_x = 10
        pad_y = 8
        gap_x = 4
        gap_y = 2
        avail_w = max(1, w - pad_x * 2)
        avail_h = max(1, h - pad_y * 2)
        bar_w = max(6, (avail_w - gap_x * (cols - 1)) // cols)
        block_h = max(4, (avail_h - gap_y * (self._max_blocks - 1)) // self._max_blocks)

        total_bars_w = cols * bar_w + (cols - 1) * gap_x
        start_x = (w - total_bars_w) // 2

        for c in range(cols):
            bx = start_x + c * (bar_w + gap_x)
            col_q = QColor(self._BAR_COLORS[c])
            dim_q = QColor("#181827")
            lvl = self._levels[c]
            peak = self._peaks[c]
            for b in range(self._max_blocks):
                by = h - pad_y - (b + 1) * block_h - b * gap_y
                if b < lvl:
                    painter.fillRect(bx, by, bar_w, block_h, col_q)
                elif b == peak - 1 and peak > lvl:
                    painter.fillRect(bx, by, bar_w, block_h, QColor("#ffffff"))
                else:
                    painter.fillRect(bx, by, bar_w, block_h, dim_q)

        painter.end()


class ProcessingStageWidget(QFrame):
    """Live processing panel with animated 7BR band stage, equalizer, and progress bar."""

    cancel_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setProperty("panelStyle", "cartridge")
        self._cycle_index = 0
        self._manual_spotlight = False

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # Stage top visual strip: Animated 7BR Band Spotlight + Stage Status + Live Equalizer
        stage_row = QHBoxLayout()
        stage_row.setSpacing(14)

        spotlight_box = QFrame()
        spotlight_box.setProperty("panelStyle", "sunken")
        spotlight_box.setFixedSize(142, 132)
        spot_lay = QVBoxLayout(spotlight_box)
        spot_lay.setContentsMargins(4, 3, 4, 3)
        spot_lay.setSpacing(1)

        self._band_sprite = BandSpriteWidget(size=104)
        self._band_sprite.set_role("drums", animated=False)
        spot_lay.addWidget(self._band_sprite, alignment=Qt.AlignmentFlag.AlignCenter)

        self._spotlight_tag = QLabel("ON STAGE: 7BR DRUMS")
        self._spotlight_tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._spotlight_tag.setStyleSheet(
            f"border: none; background: transparent; color: {Colors.ACCENT_GOLD}; font-size: 14px;"
        )
        spot_lay.addWidget(self._spotlight_tag)
        stage_row.addWidget(spotlight_box)

        mid_col = QVBoxLayout()
        mid_col.setSpacing(6)

        self._stage_label = QLabel("ANALYZING TEMPO & BEAT GRID…")
        self._stage_label.setProperty("role", "stageStatus")
        self._stage_label.setWordWrap(True)
        mid_col.addWidget(self._stage_label)

        self._detail_label = QLabel("Classic local DSP signal processing in progress…")
        self._detail_label.setProperty("role", "bodyLarge")
        self._detail_label.setWordWrap(True)
        mid_col.addWidget(self._detail_label)

        pct_row = QHBoxLayout()
        self._pct_label = QLabel("0% COMPLETE")
        self._pct_label.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
        pct_row.addWidget(self._pct_label)
        pct_row.addStretch(1)

        self._next_member_btn = QPushButton("NEXT ROCKER ▶")
        self._next_member_btn.setProperty("btnVariant", "compact")
        self._next_member_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._next_member_btn.setToolTip("Cycle which 7BR band member jams on stage")
        self._next_member_btn.clicked.connect(self._cycle_band_member)
        pct_row.addWidget(self._next_member_btn)
        mid_col.addLayout(pct_row)

        self._patience_hint = QLabel(
            '"If you see the rockers rocking, the charter is charting." '
            "Charting process can take a while."
        )
        self._patience_hint.setProperty("role", "muted")
        self._patience_hint.setStyleSheet(f"color: {Colors.TEXT_SECONDARY};")
        self._patience_hint.setWordWrap(True)
        mid_col.addWidget(self._patience_hint)

        mid_col.addStretch(1)

        stage_row.addLayout(mid_col, stretch=1)

        self._equalizer = RetroEqualizerWidget()
        self._equalizer.setFixedSize(195, 114)
        stage_row.addWidget(self._equalizer)

        root.addLayout(stage_row)

        # Segmented retro progress bar
        self._progress_bar = SegmentedProgressBar(segments=26)
        self._progress_bar.setFixedHeight(28)
        root.addWidget(self._progress_bar)

        # Footer controls: toggleable DSP log + Cancel button
        controls_row = QHBoxLayout()
        controls_row.setSpacing(10)

        self._log_toggle = QPushButton("▶ SHOW DSP LOG")
        self._log_toggle.setProperty("btnVariant", "compact")
        self._log_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._log_toggle.clicked.connect(self._toggle_log)
        controls_row.addWidget(self._log_toggle)

        controls_row.addStretch(1)

        self._cancel_btn = QPushButton("CANCEL JOB")
        self._cancel_btn.setProperty("btnVariant", "danger")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        controls_row.addWidget(self._cancel_btn)

        root.addLayout(controls_row)

        self._log_console = QPlainTextEdit()
        self._log_console.setObjectName("DspLogConsole")
        self._log_console.setReadOnly(True)
        self._log_console.setMaximumBlockCount(500)
        self._log_console.setMaximumHeight(105)
        self._log_console.hide()
        root.addWidget(self._log_console)

        # Animation timer for the 5-fret LED equalizer
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(100)
        self._anim_timer.timeout.connect(self._tick_animation)

    def start_stage(self) -> None:
        """Reset visual state and start the live animated band & equalizer stage."""
        self._log_console.clear()
        self._manual_spotlight = False
        self._progress_bar.setValue(0)
        self._pct_label.setText("0% COMPLETE")
        self._stage_label.setText("WARMING UP CLASSIC DSP ENGINE…")
        self._detail_label.setText("Reading audio cartridge locally — zero cloud uploads.")
        self._cancel_btn.setEnabled(True)
        self._cancel_btn.setText("CANCEL JOB")
        self._set_stage_performer("drums", "7BR DRUMS")
        self._anim_timer.start()

    def stop_stage(self) -> None:
        self._anim_timer.stop()
        self._band_sprite.stop()

    def _set_stage_performer(self, role: str, tag: str) -> None:
        self._spotlight_tag.setText(f"ON STAGE: {tag}")
        if self._band_sprite.current_role != role or not self._band_sprite._playing:
            self._band_sprite.set_role(role, animated=True)

    def _cycle_band_member(self) -> None:
        self._manual_spotlight = True
        self._cycle_index = (self._cycle_index + 1) % len(BAND_STAGE_CYCLE)
        role, tag = BAND_STAGE_CYCLE[self._cycle_index]
        self._set_stage_performer(role, tag)

    def update_progress(self, percent: int, stage: str, detail: str = "") -> None:
        self._progress_bar.setValue(percent)
        self._pct_label.setText(f"{percent}% COMPLETE")
        self._stage_label.setText(stage.upper())
        if detail:
            self._detail_label.setText(detail)
        if not self._manual_spotlight:
            role, tag = resolve_band_role_for_stage(stage)
            self._set_stage_performer(role, tag)

    def append_log(self, line: str) -> None:
        self._log_console.appendPlainText(line)

    def _toggle_log(self) -> None:
        showing = not self._log_console.isVisible()
        self._log_console.setVisible(showing)
        self._log_toggle.setText("▼ HIDE DSP LOG" if showing else "▶ SHOW DSP LOG")

    def _on_cancel_clicked(self) -> None:
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setText("CANCELLING…")
        self._stage_label.setText("ABORTING DSP PIPELINE…")
        self.cancel_requested.emit()

    def _tick_animation(self) -> None:
        self._equalizer.step_animation()
