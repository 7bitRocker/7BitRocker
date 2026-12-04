"""Tab 3: SETTINGS — Local retro preferences for startup, audio, export format & cache."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ...backend.exporters import EXPORT_FORMATS, normalize_export_format
from ...runtime.paths import local_appdata_root
from ...runtime.settings import AppSettings
from ...runtime.sfx import SoundEffects
from ...version import ENGINE_VERSION
from ..theme import Colors


class SettingsTab(QWidget):
    """Retro SNES options panel persisted locally with live UI synchronization."""

    settings_changed = Signal(object)  # AppSettings

    def __init__(
        self,
        settings: AppSettings,
        sfx: SoundEffects,
        settings_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._sfx = sfx
        self._settings_path = settings_path
        self._loading = True

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)

        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(12)

        # Header banner
        hdr_card = QFrame()
        hdr_card.setProperty("panelStyle", "sunken")
        hl = QHBoxLayout(hdr_card)
        hl.setContentsMargins(14, 10, 14, 10)
        hl.setSpacing(10)

        h_col = QVBoxLayout()
        h_col.setSpacing(2)
        h_title = QLabel("OPTIONS & CARTRIDGE SETTINGS")
        h_title.setProperty("role", "arcadeHeadline")
        h_col.addWidget(h_title)
        h_sub = QLabel("Saved locally on your machine — zero cloud accounts or telemetry.")
        h_sub.setProperty("role", "muted")
        h_col.addWidget(h_sub)
        hl.addLayout(h_col, stretch=1)

        self._saved_badge = QLabel("SAVED LOCALLY")
        self._saved_badge.setStyleSheet(
            f"background-color: #0e2010; color: {Colors.ACCENT_GREEN}; "
            f"border: 2px solid {Colors.ACCENT_GREEN_DARK}; padding: 4px 10px; font-size: 16px;"
        )
        hl.addWidget(self._saved_badge)
        layout.addWidget(hdr_card)

        # ==================== SECTION 1: STARTUP & ARCADE AUDIO ====================
        s1 = QFrame()
        s1.setProperty("panelStyle", "cartridge")
        s1_lay = QVBoxLayout(s1)
        s1_lay.setContentsMargins(16, 12, 16, 12)
        s1_lay.setSpacing(10)

        s1_hdr = QLabel("STARTUP & ARCADE AUDIO")
        s1_hdr.setProperty("role", "sectionTitle")
        s1_lay.addWidget(s1_hdr)

        self._intro_cb = QCheckBox("PLAY STARTUP INTRO VIDEOS ON LAUNCH")
        self._intro_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._intro_cb.toggled.connect(self._on_control_changed)
        s1_lay.addWidget(self._intro_cb)

        self._sfx_cb = QCheckBox("ENABLE RETRO 16-BIT UI SOUND EFFECTS (SFX)")
        self._sfx_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._sfx_cb.toggled.connect(self._on_control_changed)
        s1_lay.addWidget(self._sfx_cb)

        self._updates_cb = QCheckBox(
            "CHECK GITHUB FOR NEW RELEASES ON LAUNCH (2s TIMEOUT, SILENT OFFLINE)"
        )
        self._updates_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._updates_cb.toggled.connect(self._on_control_changed)
        s1_lay.addWidget(self._updates_cb)

        layout.addWidget(s1)

        # ==================== SECTION 2: AUTO-CHARTER DEFAULTS ====================
        s2 = QFrame()
        s2.setProperty("panelStyle", "cartridge")
        s2_lay = QVBoxLayout(s2)
        s2_lay.setContentsMargins(16, 12, 16, 12)
        s2_lay.setSpacing(10)

        s2_hdr = QLabel("AUTO-CHARTER WORKFLOW DEFAULTS")
        s2_hdr.setProperty("role", "sectionTitle")
        s2_lay.addWidget(s2_hdr)

        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(12)
        fmt_lbl = QLabel("Default Export Format:")
        fmt_lbl.setProperty("role", "bodyLarge")
        fmt_row.addWidget(fmt_lbl)

        self._default_fmt_combo = QComboBox()
        self._default_fmt_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for spec in EXPORT_FORMATS:
            self._default_fmt_combo.addItem(spec.label, spec.key)
        self._default_fmt_combo.currentIndexChanged.connect(self._on_control_changed)
        fmt_row.addWidget(self._default_fmt_combo, stretch=1)
        s2_lay.addLayout(fmt_row)

        out_lbl = QLabel("Default Export Destination:")
        out_lbl.setProperty("role", "bodyLarge")
        s2_lay.addWidget(out_lbl)

        self._out_auto_radio = QRadioButton(
            "Auto-create a clean [7BR] subfolder next to each input song (Recommended)"
        )
        self._out_auto_radio.setCursor(Qt.CursorShape.PointingHandCursor)
        self._out_auto_radio.toggled.connect(self._on_control_changed)
        s2_lay.addWidget(self._out_auto_radio)

        self._out_custom_radio = QRadioButton(
            "Always export into a fixed folder (e.g. your YARG or Clone Hero Songs folder):"
        )
        self._out_custom_radio.setCursor(Qt.CursorShape.PointingHandCursor)
        self._out_custom_radio.toggled.connect(self._on_control_changed)
        s2_lay.addWidget(self._out_custom_radio)

        custom_row = QHBoxLayout()
        custom_row.setSpacing(10)
        self._custom_dir_lbl = QLabel("No custom folder selected yet…")
        self._custom_dir_lbl.setProperty("role", "pathReadout")
        custom_row.addWidget(self._custom_dir_lbl, stretch=1)

        self._browse_dir_btn = QPushButton("BROWSE FOLDER")
        self._browse_dir_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._browse_dir_btn.clicked.connect(self._pick_custom_output_dir)
        custom_row.addWidget(self._browse_dir_btn)
        s2_lay.addLayout(custom_row)

        self._default_auto_dial_cb = QCheckBox(
            "ENABLE CLOSED-LOOP AUTO-DIAL BY DEFAULT (AUTO-CALIBRATES DIFFICULTY PER SONG)"
        )
        self._default_auto_dial_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._default_auto_dial_cb.toggled.connect(self._on_control_changed)
        s2_lay.addWidget(self._default_auto_dial_cb)

        # Fallback Manual Difficulty Dial
        diff_row = QHBoxLayout()
        diff_row.setSpacing(12)
        d_title = QLabel("Default Manual Difficulty Dial (1-10):")
        d_title.setProperty("role", "bodyLarge")
        diff_row.addWidget(d_title)

        self._default_diff_slider = QSlider(Qt.Orientation.Horizontal)
        self._default_diff_slider.setRange(1, 10)
        self._default_diff_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._default_diff_slider.setTickInterval(1)
        self._default_diff_slider.valueChanged.connect(self._on_control_changed)
        diff_row.addWidget(self._default_diff_slider, stretch=1)

        self._default_diff_val = QLabel("5 / 10")
        self._default_diff_val.setFixedWidth(72)
        self._default_diff_val.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._default_diff_val.setStyleSheet(f"color: {Colors.ACCENT_GOLD}; font-size: 20px;")
        diff_row.addWidget(self._default_diff_val)
        s2_lay.addLayout(diff_row)

        self._auto_open_cb = QCheckBox("AUTO-OPEN OUTPUT FOLDER WHEN STAGE CLEAR! FINISHES")
        self._auto_open_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._auto_open_cb.toggled.connect(self._on_control_changed)
        s2_lay.addWidget(self._auto_open_cb)

        layout.addWidget(s2)

        # ==================== SECTION 3: AUTOCHARTER ENGINE & LOCAL CACHE ====================
        s3 = QFrame()
        s3.setProperty("panelStyle", "sunken")
        s3_lay = QVBoxLayout(s3)
        s3_lay.setContentsMargins(16, 12, 16, 12)
        s3_lay.setSpacing(8)

        s3_hdr = QLabel(f"AUTOCHARTER ENGINE v{ENGINE_VERSION} · LOCAL STEM & MODEL CACHE")
        s3_hdr.setStyleSheet(f"color: {Colors.ACCENT_GOLD}; font-size: 19px;")
        s3_lay.addWidget(s3_hdr)

        cache_row = QHBoxLayout()
        cache_row.setSpacing(10)
        self._cache_dir_lbl = QLabel(str(local_appdata_root()))
        self._cache_dir_lbl.setProperty("role", "pathReadout")
        cache_row.addWidget(self._cache_dir_lbl, stretch=1)

        open_cache_btn = QPushButton("OPEN CACHE FOLDER")
        open_cache_btn.setProperty("btnVariant", "compact")
        open_cache_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        open_cache_btn.clicked.connect(self._open_cache_dir)
        cache_row.addWidget(open_cache_btn)
        s3_lay.addLayout(cache_row)

        layout.addWidget(s3)

        # Footer action row
        foot_row = QHBoxLayout()
        foot_row.addStretch(1)
        self._reset_btn = QPushButton("RESET TO DEFAULTS")
        self._reset_btn.setProperty("btnVariant", "danger")
        self._reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._reset_btn.clicked.connect(self._reset_defaults)
        foot_row.addWidget(self._reset_btn)
        layout.addLayout(foot_row)

        layout.addStretch(1)

        self.sync_from_settings(settings)
        self._loading = False

    def sync_from_settings(self, settings: AppSettings) -> None:
        """Populate every control from an AppSettings snapshot without triggering save loops."""
        prev = self._loading
        self._loading = True
        self._settings = settings

        self._intro_cb.setChecked(settings.play_intro_on_startup)
        self._sfx_cb.setChecked(settings.sfx_enabled)
        self._updates_cb.setChecked(settings.check_updates_on_startup)

        fmt_spec = normalize_export_format(settings.default_export_format)
        fmt_idx = self._default_fmt_combo.findData(fmt_spec.key)
        if fmt_idx >= 0:
            self._default_fmt_combo.setCurrentIndex(fmt_idx)

        if settings.use_custom_default_output:
            self._out_custom_radio.setChecked(True)
        else:
            self._out_auto_radio.setChecked(True)

        self._custom_dir_lbl.setText(
            settings.custom_default_output_dir or "No custom folder selected yet…"
        )
        self._browse_dir_btn.setEnabled(settings.use_custom_default_output)

        self._default_auto_dial_cb.setChecked(settings.default_auto_dial)
        self._default_diff_slider.setValue(settings.default_difficulty)
        self._default_diff_val.setText(f"{settings.default_difficulty} / 10")
        self._auto_open_cb.setChecked(settings.auto_open_output_on_complete)

        self._loading = prev

    def _pick_custom_output_dir(self) -> None:
        start = self._settings.custom_default_output_dir or ""
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Default Output Folder (e.g. YARG / Clone Hero Songs)", start
        )
        if chosen:
            self._settings.custom_default_output_dir = chosen
            self._custom_dir_lbl.setText(chosen)
            self._out_custom_radio.setChecked(True)
            self._on_control_changed()

    def _open_cache_dir(self) -> None:
        root = local_appdata_root()
        root.mkdir(parents=True, exist_ok=True)
        self._sfx.play("button_blip")
        if sys.platform == "win32":
            try:
                os.startfile(str(root))
                return
            except OSError:
                pass
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(root)))

    def _on_control_changed(self, *_args) -> None:
        if self._loading:
            return
        self._settings.play_intro_on_startup = self._intro_cb.isChecked()
        self._settings.sfx_enabled = self._sfx_cb.isChecked()
        self._settings.check_updates_on_startup = self._updates_cb.isChecked()
        self._settings.default_export_format = str(
            self._default_fmt_combo.currentData() or self._settings.default_export_format
        )
        self._settings.use_custom_default_output = self._out_custom_radio.isChecked()
        self._browse_dir_btn.setEnabled(self._settings.use_custom_default_output)
        self._settings.default_auto_dial = self._default_auto_dial_cb.isChecked()
        self._settings.default_difficulty = self._default_diff_slider.value()
        self._default_diff_val.setText(f"{self._settings.default_difficulty} / 10")
        self._settings.auto_open_output_on_complete = self._auto_open_cb.isChecked()

        try:
            self._settings.save(self._settings_path)
            self._saved_badge.setText("SAVED LOCALLY")
        except OSError:
            self._saved_badge.setText("SESSION ONLY")

        self._sfx.enabled = self._settings.sfx_enabled
        self._sfx.play("button_blip")
        self.settings_changed.emit(self._settings)

    def _reset_defaults(self) -> None:
        defaults = AppSettings()
        self.sync_from_settings(defaults)
        try:
            defaults.save(self._settings_path)
            self._saved_badge.setText("DEFAULTS RESTORED")
        except OSError:
            pass
        self._sfx.enabled = defaults.sfx_enabled
        self._sfx.play("button_blip")
        self.settings_changed.emit(defaults)
