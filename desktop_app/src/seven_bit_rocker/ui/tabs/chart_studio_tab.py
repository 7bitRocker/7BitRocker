"""Tab 2: CHART STUDIO — Intentional retro arcade 'Under Construction / Coming Soon' screen."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...runtime.paths import asset_path
from ...runtime.sfx import SoundEffects
from ..theme import Colors
from ..widgets.band_stage import BandSpriteWidget


class ChartStudioTab(QWidget):
    """Playful retro locked workbench screen pointing v1.0 users to Moonscraper."""

    def __init__(self, sfx: SoundEffects, parent=None) -> None:
        super().__init__(parent)
        self._sfx = sfx
        self._credits = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(12)
        root.addStretch(1)

        cabinet = QFrame()
        cabinet.setProperty("panelStyle", "cartridge")
        cabinet.setMaximumWidth(820)
        cab_layout = QVBoxLayout(cabinet)
        cab_layout.setContentsMargins(28, 22, 28, 22)
        cab_layout.setSpacing(14)

        # Top hazard pill
        top_row = QHBoxLayout()
        top_row.addStretch(1)
        pill = QLabel("// UNDER CONSTRUCTION · INSERT COIN LATER //")
        pill.setStyleSheet(
            f"background-color: #2b2206; color: {Colors.ACCENT_GOLD}; "
            f"border: 2px solid {Colors.ACCENT_GOLD}; padding: 5px 14px; font-size: 19px;"
        )
        top_row.addWidget(pill)
        top_row.addStretch(1)
        cab_layout.addLayout(top_row)

        # Center stage: Rhythm Guitarist + Hazard Barricade + Mini Rocker!
        stage_row = QHBoxLayout()
        stage_row.setSpacing(12)
        stage_row.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._left_rocker = BandSpriteWidget(size=126)
        self._left_rocker.set_role("guitar_rhythm", animated=False)
        stage_row.addWidget(self._left_rocker, alignment=Qt.AlignmentFlag.AlignBottom)

        art_lbl = QLabel()
        art_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        art_path = asset_path("sprites", "barricade_studio.png")
        if art_path.is_file():
            art_lbl.setPixmap(
                QPixmap(str(art_path)).scaled(
                    336,
                    154,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            )
        stage_row.addWidget(art_lbl, alignment=Qt.AlignmentFlag.AlignBottom)

        self._right_rocker = BandSpriteWidget(size=122)
        self._right_rocker.set_role("vocals_pop", animated=False)
        stage_row.addWidget(self._right_rocker, alignment=Qt.AlignmentFlag.AlignBottom)

        cab_layout.addLayout(stage_row)

        # Headline
        headline = QLabel("CHART STUDIO — COMING SOON!")
        headline.setProperty("role", "arcadeHeadline")
        headline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cab_layout.addWidget(headline)

        # Official Copy
        copy_box = QFrame()
        copy_box.setProperty("panelStyle", "sunken")
        copy_layout = QVBoxLayout(copy_box)
        copy_layout.setContentsMargins(20, 12, 20, 12)

        copy_lbl = QLabel(
            "Built-in note tweaking, fretboard previewing, and custom solo polishing "
            "are currently in the workshop. For v1.0, polish your 8th bit in Moonscraper!"
        )
        copy_lbl.setProperty("role", "bodyLarge")
        copy_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        copy_lbl.setWordWrap(True)
        copy_layout.addWidget(copy_lbl)
        cab_layout.addWidget(copy_box)

        # Playful Arcade Coin Counter Easter Egg (triggers a 4s band jam!)
        coin_row = QHBoxLayout()
        coin_row.addStretch(1)

        self._credits_lbl = QLabel("CREDITS  00")
        self._credits_lbl.setStyleSheet(
            f"background-color: {Colors.BG_SUNKEN}; color: {Colors.ACCENT_GREEN}; "
            f"border: 2px solid {Colors.ACCENT_GREEN_DARK}; padding: 8px 14px; font-size: 20px;"
        )
        coin_row.addWidget(self._credits_lbl)

        self._insert_coin_btn = QPushButton("INSERT COIN")
        self._insert_coin_btn.setProperty("btnVariant", "gold")
        self._insert_coin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._insert_coin_btn.clicked.connect(self._on_insert_coin)
        coin_row.addWidget(self._insert_coin_btn)

        coin_row.addStretch(1)
        cab_layout.addLayout(coin_row)

        center_row = QHBoxLayout()
        center_row.addStretch(1)
        center_row.addWidget(cabinet, stretch=1)
        center_row.addStretch(1)
        root.addLayout(center_row)

        root.addStretch(1)

        self._jam_stop_timer = QTimer(self)
        self._jam_stop_timer.setSingleShot(True)
        self._jam_stop_timer.setInterval(4500)
        self._jam_stop_timer.timeout.connect(self._stop_coin_jam)

    @property
    def credits_count(self) -> int:
        return self._credits

    def _on_insert_coin(self) -> None:
        self._credits = min(99, self._credits + 1)
        self._credits_lbl.setText(f"CREDITS  {self._credits:02d}")
        self._sfx.play("coin_insert")
        # Trigger live jamming animations on both rockers flanking the barricade!
        self._left_rocker.set_role("guitar_rhythm", animated=True)
        self._right_rocker.set_role("vocals_pop", animated=True)
        self._jam_stop_timer.start()

    def _stop_coin_jam(self) -> None:
        self._left_rocker.set_role("guitar_rhythm", animated=False)
        self._right_rocker.set_role("vocals_pop", animated=False)
