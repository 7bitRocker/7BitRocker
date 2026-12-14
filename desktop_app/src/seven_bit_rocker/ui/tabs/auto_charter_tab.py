"""Tab 1: AUTO-CHARTER — Drop audio/stems, pick your format, hit ROCK!, and play."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ...backend.exporters import EXPORT_FORMATS, normalize_export_format
from ...backend.interface import ChartEngine, ChartJobConfig, ChartResult
from ...backend.worker import ChartWorker
from ...runtime.paths import (
    INSTRUMENT_KEYS,
    INSTRUMENT_LABELS,
    InputSourceInfo,
    asset_path,
    default_output_dir_for_input,
)
from ...runtime.settings import AppSettings
from ...runtime.sfx import SoundEffects
from ..theme import Colors
from ..widgets import INSTRUMENT_TO_BAND_ROLE, CartridgeDropZone, ProcessingStageWidget

_DIFFICULTY_DESCRIPTIONS: dict[int, str] = {
    1: "CHILL",
    2: "EASY",
    3: "CASUAL",
    4: "STANDARD",
    5: "BALANCED",
    6: "ENERGETIC",
    7: "HARD",
    8: "SHREDDER",
    9: "EXPERT+",
    10: "MAX OVERDRIVE",
}

_INST_COLORS: dict[str, str] = {
    "guitar": Colors.ACCENT_GREEN,
    "bass": Colors.ACCENT_RED,
    "drums": Colors.ACCENT_GOLD,
    "keys": Colors.ACCENT_CYAN,
    "vocals": Colors.ACCENT_ORANGE,
}


class AutoCharterTab(QWidget):
    """Core auto-charting tab: Load Audio -> Output & Format -> Quick Dials -> ROCK! -> STAGE CLEAR!"""

    def __init__(
        self,
        engine: ChartEngine,
        sfx: SoundEffects,
        settings: AppSettings | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._sfx = sfx
        self._settings = settings or AppSettings()
        self._worker: ChartWorker | None = None
        self._source: InputSourceInfo | None = None
        self._output_dir: Path | None = None
        self._custom_output_dir: bool = False
        self._custom_output_root: Path | None = None
        self._lyrics_path: Path | None = None
        self._custom_lyrics_override: bool = False
        self._last_result: ChartResult | None = None

        self._inst_checks: dict[str, QCheckBox] = {}
        self._inst_tiles: dict[str, QFrame] = {}
        self._per_inst_sliders: dict[str, QSlider] = {}
        self._per_inst_val_labels: dict[str, QLabel] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        outer.addWidget(self._scroll)

        content = QWidget()
        self._scroll.setWidget(content)

        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 12, 16, 14)
        layout.setSpacing(10)

        # ==================== STEP 1: LOAD AUDIO ====================
        step1_panel = QFrame()
        step1_panel.setProperty("panelStyle", "cartridge")
        s1_layout = QVBoxLayout(step1_panel)
        s1_layout.setContentsMargins(14, 10, 14, 10)
        s1_layout.setSpacing(8)

        s1_hdr = QHBoxLayout()
        s1_tag = QLabel("STEP 1")
        s1_tag.setProperty("role", "stepTag")
        s1_hdr.addWidget(s1_tag)
        s1_title = QLabel("LOAD AUDIO")
        s1_title.setProperty("role", "sectionTitle")
        s1_hdr.addWidget(s1_title)
        s1_hdr.addStretch(1)
        s1_formats = QLabel("MP3 · WAV · OGG · FLAC · M4A · STEMS FOLDER / .ZIP")
        s1_formats.setProperty("role", "muted")
        s1_hdr.addWidget(s1_formats)
        s1_layout.addLayout(s1_hdr)

        self._drop_zone = CartridgeDropZone()
        self._drop_zone.source_changed.connect(self._on_source_changed)
        self._drop_zone.error_occurred.connect(self._show_error_banner)
        s1_layout.addWidget(self._drop_zone)

        self._error_banner = QLabel("")
        self._error_banner.setWordWrap(True)
        self._error_banner.setStyleSheet(
            f"background-color: #2b0f18; color: {Colors.ACCENT_RED}; "
            f"border: 2px solid {Colors.ACCENT_RED}; padding: 6px 10px;"
        )
        self._error_banner.hide()
        s1_layout.addWidget(self._error_banner)

        layout.addWidget(step1_panel)

        # ==================== STEP 2: OUTPUT FOLDER & EXPORT FORMAT ====================
        step2_panel = QFrame()
        step2_panel.setProperty("panelStyle", "cartridge")
        s2_layout = QVBoxLayout(step2_panel)
        s2_layout.setContentsMargins(14, 10, 14, 10)
        s2_layout.setSpacing(8)

        s2_hdr = QHBoxLayout()
        s2_tag = QLabel("STEP 2")
        s2_tag.setProperty("role", "stepTag")
        s2_hdr.addWidget(s2_tag)
        s2_title = QLabel("OUTPUT & EXPORT FORMAT")
        s2_title.setProperty("role", "sectionTitle")
        s2_hdr.addWidget(s2_title)
        s2_hdr.addStretch(1)
        self._out_mode_hint = QLabel("AUTO-CREATES SUBFOLDER NEXT TO INPUT")
        self._out_mode_hint.setProperty("role", "muted")
        s2_hdr.addWidget(self._out_mode_hint)
        s2_layout.addLayout(s2_hdr)

        out_row = QHBoxLayout()
        out_row.setSpacing(10)

        self._output_path_label = QLabel("Waiting for audio cartridge…")
        self._output_path_label.setProperty("role", "pathReadout")
        self._output_path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        out_row.addWidget(self._output_path_label, stretch=1)

        self._change_out_btn = QPushButton("CHANGE FOLDER")
        self._change_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._change_out_btn.clicked.connect(self._browse_output_folder)
        out_row.addWidget(self._change_out_btn)
        s2_layout.addLayout(out_row)

        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(10)
        fmt_lbl = QLabel("PLATFORM / FORMAT:")
        fmt_lbl.setStyleSheet(f"color: {Colors.TEXT_SECONDARY};")
        fmt_row.addWidget(fmt_lbl)

        self._format_combo = QComboBox()
        self._format_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for spec in EXPORT_FORMATS:
            self._format_combo.addItem(spec.label, spec.key)
        self._format_combo.currentIndexChanged.connect(self._on_format_changed)
        fmt_row.addWidget(self._format_combo, stretch=1)
        s2_layout.addLayout(fmt_row)

        layout.addWidget(step2_panel)

        # ==================== STEP 3: OPTIONAL QUICK DIALS (COLLAPSED) ====================
        dials_wrapper = QVBoxLayout()
        dials_wrapper.setSpacing(0)

        self._dials_toggle_btn = QPushButton("")
        self._dials_toggle_btn.setProperty("btnVariant", "drawerToggle")
        self._dials_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dials_toggle_btn.clicked.connect(self._toggle_quick_dials)
        dials_wrapper.addWidget(self._dials_toggle_btn)

        self._dials_drawer = QFrame()
        self._dials_drawer.setProperty("panelStyle", "cartridge")
        drawer_layout = QVBoxLayout(self._dials_drawer)
        drawer_layout.setContentsMargins(16, 14, 16, 14)
        drawer_layout.setSpacing(12)

        # Instrument player-select tiles with custom 7BR band character portraits
        inst_hdr = QLabel("BAND & INSTRUMENTS TO CHART")
        inst_hdr.setProperty("role", "sectionTitle")
        drawer_layout.addWidget(inst_hdr)

        inst_row = QHBoxLayout()
        inst_row.setSpacing(10)
        for key in INSTRUMENT_KEYS:
            tile = QFrame()
            tile.setStyleSheet(
                f"QFrame {{ background-color: {Colors.BG_SUNKEN}; "
                f"border: 2px solid {_INST_COLORS[key]}; }}"
            )
            t_lay = QVBoxLayout(tile)
            t_lay.setContentsMargins(8, 6, 8, 6)
            t_lay.setSpacing(4)
            t_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

            avatar = QLabel()
            avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
            avatar.setFixedSize(64, 64)
            avatar.setStyleSheet("border: none; background: transparent;")
            role_key = INSTRUMENT_TO_BAND_ROLE[key]
            avatar_path = asset_path("band", f"{role_key}.png")
            if avatar_path.is_file():
                avatar.setPixmap(
                    QPixmap(str(avatar_path)).scaled(
                        62,
                        62,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
            t_lay.addWidget(avatar, alignment=Qt.AlignmentFlag.AlignCenter)

            cb = QCheckBox(INSTRUMENT_LABELS[key].upper())
            cb.setChecked(True)
            cb.setCursor(Qt.CursorShape.PointingHandCursor)
            cb.setStyleSheet(
                f"QCheckBox {{ color: {_INST_COLORS[key]}; background: transparent; border: none; }}"
            )
            cb.toggled.connect(self._on_quick_dials_changed)
            t_lay.addWidget(cb, alignment=Qt.AlignmentFlag.AlignCenter)

            self._inst_checks[key] = cb
            self._inst_tiles[key] = tile
            inst_row.addWidget(tile, stretch=1)
        drawer_layout.addLayout(inst_row)

        # Closed-loop Auto-Dial toggle + Manual Difficulty Dial (1..10)
        diff_hdr_row = QHBoxLayout()
        diff_lbl = QLabel("DIFFICULTY CALIBRATION")
        diff_lbl.setProperty("role", "sectionTitle")
        diff_hdr_row.addWidget(diff_lbl)
        diff_hdr_row.addStretch(1)
        self._global_diff_readout = QLabel("AUTO-DIAL ACTIVE")
        self._global_diff_readout.setStyleSheet(f"color: {Colors.ACCENT_GOLD}; font-size: 20px;")
        diff_hdr_row.addWidget(self._global_diff_readout)
        drawer_layout.addLayout(diff_hdr_row)

        self._auto_dial_cb = QCheckBox(
            "AUTO-CALIBRATE DENSITY PER SONG (CLOSED-LOOP AUTO-DIAL — RECOMMENDED)"
        )
        self._auto_dial_cb.setChecked(self._settings.default_auto_dial)
        self._auto_dial_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._auto_dial_cb.toggled.connect(self._on_auto_dial_toggled)
        drawer_layout.addWidget(self._auto_dial_cb)

        self._manual_diff_box = QWidget()
        md_lay = QVBoxLayout(self._manual_diff_box)
        md_lay.setContentsMargins(0, 0, 0, 0)
        md_lay.setSpacing(8)

        slider_row = QHBoxLayout()
        slider_row.setSpacing(10)

        self._diff_minus_btn = QPushButton("-")
        self._diff_minus_btn.setProperty("btnVariant", "compact")
        self._diff_minus_btn.setFixedWidth(34)
        self._diff_minus_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._diff_minus_btn.clicked.connect(lambda: self._nudge_global_diff(-1))
        slider_row.addWidget(self._diff_minus_btn)

        self._global_diff_slider = QSlider(Qt.Orientation.Horizontal)
        self._global_diff_slider.setRange(1, 10)
        self._global_diff_slider.setValue(5)
        self._global_diff_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._global_diff_slider.setTickInterval(1)
        self._global_diff_slider.valueChanged.connect(self._on_global_diff_changed)
        slider_row.addWidget(self._global_diff_slider, stretch=1)

        self._diff_plus_btn = QPushButton("+")
        self._diff_plus_btn.setProperty("btnVariant", "compact")
        self._diff_plus_btn.setFixedWidth(34)
        self._diff_plus_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._diff_plus_btn.clicked.connect(lambda: self._nudge_global_diff(1))
        slider_row.addWidget(self._diff_plus_btn)
        md_lay.addLayout(slider_row)

        # Optional per-instrument difficulty overrides
        self._per_inst_toggle = QCheckBox("FINE-TUNE DIFFICULTY PER INSTRUMENT")
        self._per_inst_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._per_inst_toggle.toggled.connect(self._on_per_inst_toggled)
        md_lay.addWidget(self._per_inst_toggle)

        self._per_inst_panel = QFrame()
        self._per_inst_panel.setProperty("panelStyle", "sunken")
        grid = QGridLayout(self._per_inst_panel)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)

        for row_idx, key in enumerate(INSTRUMENT_KEYS):
            lbl = QLabel(INSTRUMENT_LABELS[key].upper())
            lbl.setStyleSheet(f"color: {_INST_COLORS[key]}; min-width: 72px;")
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(1, 10)
            sl.setValue(5)
            val_lbl = QLabel("5")
            val_lbl.setFixedWidth(28)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
            sl.valueChanged.connect(
                lambda val, k=key: self._per_inst_val_labels[k].setText(str(val))
            )

            self._per_inst_sliders[key] = sl
            self._per_inst_val_labels[key] = val_lbl
            grid.addWidget(lbl, row_idx, 0)
            grid.addWidget(sl, row_idx, 1)
            grid.addWidget(val_lbl, row_idx, 2)

        self._per_inst_panel.hide()
        md_lay.addWidget(self._per_inst_panel)
        drawer_layout.addWidget(self._manual_diff_box)

        # Optional Lyrics Sidecar Row (.lrc / .txt)
        lyr_hdr = QLabel("OPTIONAL VOCAL LYRICS FILE (.LRC OR .TXT)")
        lyr_hdr.setProperty("role", "sectionTitle")
        drawer_layout.addWidget(lyr_hdr)

        lyr_row = QHBoxLayout()
        lyr_row.setSpacing(10)
        self._lyrics_lbl = QLabel("Auto-detects matching .lrc/.txt or fetches LRCLIB when available")
        self._lyrics_lbl.setProperty("role", "pathReadout")
        lyr_row.addWidget(self._lyrics_lbl, stretch=1)

        self._browse_lyrics_btn = QPushButton("ATTACH LYRICS")
        self._browse_lyrics_btn.setProperty("btnVariant", "compact")
        self._browse_lyrics_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._browse_lyrics_btn.clicked.connect(self._browse_lyrics_file)
        lyr_row.addWidget(self._browse_lyrics_btn)

        self._clear_lyrics_btn = QPushButton("CLEAR")
        self._clear_lyrics_btn.setProperty("btnVariant", "danger")
        self._clear_lyrics_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_lyrics_btn.clicked.connect(self._clear_lyrics_file)
        self._clear_lyrics_btn.hide()
        lyr_row.addWidget(self._clear_lyrics_btn)
        drawer_layout.addLayout(lyr_row)

        self._dials_drawer.hide()
        dials_wrapper.addWidget(self._dials_drawer)
        layout.addLayout(dials_wrapper)

        # ==================== ACTION / LIVE STAGE / STAGE CLEAR STACK ====================
        self._action_stack = QStackedWidget()

        # Page 0: ROCK! Start Button Card
        ready_page = QFrame()
        ready_page.setProperty("panelStyle", "cartridge")
        ready_layout = QVBoxLayout(ready_page)
        ready_layout.setContentsMargins(16, 14, 16, 14)
        ready_layout.setSpacing(8)

        self._rock_btn = QPushButton("★  ROCK!  ★")
        self._rock_btn.setProperty("btnVariant", "rock")
        self._rock_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._rock_btn.setEnabled(False)
        self._rock_btn.setMinimumHeight(58)
        self._rock_btn.clicked.connect(self._start_charting)
        ready_layout.addWidget(self._rock_btn)

        self._ready_hint = QLabel(
            "Drop a song or stems folder in Step 1 to power up the ROCK! button."
        )
        self._ready_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ready_hint.setProperty("role", "muted")
        ready_layout.addWidget(self._ready_hint)

        self._action_stack.addWidget(ready_page)

        # Page 1: Live Processing Stage
        self._processing_stage = ProcessingStageWidget()
        self._processing_stage.cancel_requested.connect(self._cancel_charting)
        self._action_stack.addWidget(self._processing_stage)

        # Page 2: STAGE CLEAR! Completion Card
        clear_page = QFrame()
        clear_page.setProperty("panelStyle", "stageClear")
        clear_layout = QVBoxLayout(clear_page)
        clear_layout.setContentsMargins(14, 10, 14, 10)
        clear_layout.setSpacing(8)

        clear_top = QHBoxLayout()
        clear_top.setSpacing(16)

        hero_lbl = QLabel()
        hero_lbl.setFixedSize(96, 96)
        hero_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hero_lbl.setStyleSheet(
            f"background-color: {Colors.BG_SUNKEN}; "
            f"border: 2px solid {Colors.ACCENT_GREEN_DARK};"
        )
        thumbs_path = asset_path("band", "bass_thumbs_up.png")
        fallback_star = asset_path("sprites", "stage_clear_star.png")
        chosen_hero = thumbs_path if thumbs_path.is_file() else fallback_star
        if chosen_hero.is_file():
            hero_lbl.setPixmap(
                QPixmap(str(chosen_hero)).scaled(
                    90,
                    90,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        clear_top.addWidget(hero_lbl)

        clear_text_col = QVBoxLayout()
        clear_text_col.setSpacing(4)

        clear_badge = QLabel("★ STAGE CLEAR! ★")
        clear_badge.setProperty("role", "stageClearTitle")
        clear_text_col.addWidget(clear_badge)

        self._clear_summary_lbl = QLabel("Your chart package is ready!")
        self._clear_summary_lbl.setProperty("role", "bodyLarge")
        self._clear_summary_lbl.setWordWrap(True)
        clear_text_col.addWidget(self._clear_summary_lbl)

        last_bit_tip = QLabel(
            "THE LAST BIT: 7BR gets your chart 90%+ of the way there — open notes.chart or "
            "notes.mid in Moonscraper or REAPER to add custom flourishes and solos!"
        )
        last_bit_tip.setWordWrap(True)
        last_bit_tip.setStyleSheet(f"color: {Colors.ACCENT_GOLD}; font-size: 17px;")
        clear_text_col.addWidget(last_bit_tip)

        self._clear_path_lbl = QLabel("")
        self._clear_path_lbl.setProperty("role", "pathReadout")
        self._clear_path_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        clear_text_col.addWidget(self._clear_path_lbl)

        clear_top.addLayout(clear_text_col, stretch=1)
        clear_layout.addLayout(clear_top)

        clear_btn_row = QHBoxLayout()
        clear_btn_row.setSpacing(12)

        self._open_folder_btn = QPushButton("OPEN OUTPUT FOLDER")
        self._open_folder_btn.setProperty("btnVariant", "gold")
        self._open_folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_folder_btn.clicked.connect(self._open_output_folder)
        clear_btn_row.addWidget(self._open_folder_btn, stretch=2)

        self._open_notes_btn = QPushButton("CHARTER NOTES")
        self._open_notes_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_notes_btn.clicked.connect(self._open_charter_notes)
        self._open_notes_btn.hide()
        clear_btn_row.addWidget(self._open_notes_btn, stretch=1)

        self._chart_another_btn = QPushButton("CHART ANOTHER TRACK")
        self._chart_another_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._chart_another_btn.clicked.connect(self._reset_for_next_song)
        clear_btn_row.addWidget(self._chart_another_btn, stretch=1)

        clear_layout.addLayout(clear_btn_row)
        self._action_stack.addWidget(clear_page)

        self._action_stack.currentChanged.connect(self._sync_stack_heights)
        self._sync_stack_heights(0)

        layout.addWidget(self._action_stack)
        layout.addStretch(1)

        self._set_selected_format_key(self._settings.default_export_format)
        self._global_diff_slider.setValue(self._settings.default_difficulty)
        self._sync_auto_dial_controls()
        self._refresh_quick_dials_summary()

    # -------------------- Public Helpers for Tests / MainWindow --------------------

    @property
    def selected_export_format(self) -> str:
        return str(self._format_combo.currentData() or self._settings.default_export_format)

    def set_export_format(self, format_key: str) -> None:
        self._set_selected_format_key(format_key)

    def _set_selected_format_key(self, format_key: str) -> None:
        spec = normalize_export_format(format_key)
        idx = self._format_combo.findData(spec.key)
        if idx >= 0:
            self._format_combo.blockSignals(True)
            self._format_combo.setCurrentIndex(idx)
            self._format_combo.blockSignals(False)
        self._update_rock_button_state()
        self._refresh_quick_dials_summary()

    def apply_settings(self, settings: AppSettings) -> None:
        """Apply updated user settings cleanly to idle Auto-Charter defaults."""
        self._settings = settings
        if not self.is_running and self._source is None:
            self._set_selected_format_key(settings.default_export_format)
            self._auto_dial_cb.setChecked(settings.default_auto_dial)
            self._global_diff_slider.setValue(settings.default_difficulty)
        elif not self.is_running and self._source is not None:
            if not self._custom_output_dir:
                self._output_dir = self._compute_default_output_dir(
                    self._source.origin_path or self._source.path
                )
                self._output_path_label.setText(str(self._output_dir))
            self._update_rock_button_state()

    def _resolve_output_dir_in_root(self, root_dir: Path, input_path: Path) -> Path:
        """Place the song inside `<Song Name> [7BR]` under `root_dir`, avoiding double-nesting."""
        base = default_output_dir_for_input(input_path)
        plain_song_name = base.name[:-6].strip() if base.name.endswith(" [7BR]") else base.name
        if root_dir.name.strip().lower() in (base.name.lower(), plain_song_name.lower()):
            return root_dir
        return root_dir / base.name

    def _compute_default_output_dir(self, input_path: Path) -> Path:
        base = default_output_dir_for_input(input_path)
        if self._settings.use_custom_default_output and self._settings.custom_default_output_dir:
            custom_root = Path(self._settings.custom_default_output_dir)
            return self._resolve_output_dir_in_root(custom_root, input_path)
        return base

    def set_custom_output_folder(self, folder: str | Path) -> None:
        """Select a Step 2 custom output parent folder (auto-creating a per-song subfolder)."""
        self._custom_output_root = Path(folder)
        self._custom_output_dir = True
        if self._source is not None:
            self._output_dir = self._resolve_output_dir_in_root(
                self._custom_output_root, self._source.origin_path or self._source.path
            )
            self._output_path_label.setText(str(self._output_dir))
            self._out_mode_hint.setText("AUTO-SUBFOLDER IN CUSTOM FOLDER")
        else:
            self._output_dir = self._custom_output_root
            self._output_path_label.setText(
                f"{self._custom_output_root}  (+ <Song Name> [7BR])"
            )
            self._out_mode_hint.setText("CUSTOM PARENT FOLDER — AUTO-CREATES SONG SUBFOLDER")
        self._update_rock_button_state()

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def load_audio_path(self, path: str | Path) -> bool:
        """Programmatically load an audio file or stems folder into Step 1."""
        return self._drop_zone.load_path(path)

    def set_quick_dials_expanded(self, expanded: bool) -> None:
        self._dials_drawer.setVisible(expanded)
        self._refresh_quick_dials_summary()

    def build_job_config(self) -> ChartJobConfig | None:
        """Collect all UI inputs into an immutable ChartJobConfig for the backend."""
        if self._source is None or self._output_dir is None:
            return None
        selected = tuple(k for k in INSTRUMENT_KEYS if self._inst_checks[k].isChecked())
        if not selected:
            return None
        auto_dial = self._auto_dial_cb.isChecked()
        global_diff = self._global_diff_slider.value()
        per_inst: dict[str, int] = {}
        if not auto_dial and self._per_inst_toggle.isChecked():
            per_inst = {k: self._per_inst_sliders[k].value() for k in selected}
        use_remote = bool(
            self._settings.use_cloud_stem_endpoint
            and str(self._settings.cloud_stem_endpoint_url or "").strip()
        )
        return ChartJobConfig(
            input_path=self._source.path,
            output_dir=self._output_dir,
            input_mode=self._source.mode,
            instruments=selected,
            export_format=self.selected_export_format,
            auto_dial=auto_dial,
            auto_polish=True,
            global_difficulty=global_diff,
            per_instrument_difficulty=per_inst,
            lyrics_path=self._lyrics_path,
            local_stem_mode=self._settings.local_stem_mode,
            use_cloud_stem_endpoint=use_remote,
            cloud_stem_endpoint_url=self._settings.cloud_stem_endpoint_url if use_remote else "",
            cloud_stem_auth_token=self._settings.cloud_stem_auth_token if use_remote else "",
            cloud_stem_model=self._settings.cloud_stem_model,
        )

    def shutdown_worker(self) -> None:
        """Gracefully cancel and retire any active charting worker during app exit."""
        worker = self._worker
        if worker is None:
            return
        self._worker = None
        for sig, slot in (
            (worker.progress_changed, self._processing_stage.update_progress),
            (worker.log_received, self._processing_stage.append_log),
            (worker.completed, self._on_chart_completed),
            (worker.cancelled, self._on_chart_cancelled),
            (worker.failed, self._on_chart_failed),
            (worker.finished, self._on_worker_finished),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        from ...backend.worker import retire_running_worker

        retire_running_worker(worker, wait_ms=3000)

    # -------------------- Internal Slots --------------------

    def _sync_stack_heights(self, active_index: int) -> None:
        """Let the stacked action area tightly fit whichever stage card is active."""
        for i in range(self._action_stack.count()):
            page = self._action_stack.widget(i)
            if page is not None:
                if i == active_index:
                    page.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                else:
                    page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._action_stack.adjustSize()

    def _show_error_banner(self, message: str) -> None:
        self._error_banner.setText(f"[!] {message}")
        self._error_banner.show()

    def _clear_error_banner(self) -> None:
        self._error_banner.hide()
        self._error_banner.setText("")

    def _on_format_changed(self, _index: int) -> None:
        self._sfx.play("button_blip")
        self._refresh_quick_dials_summary()
        self._update_rock_button_state()

    def _on_source_changed(self, info: InputSourceInfo | None) -> None:
        self._clear_error_banner()
        self._source = info

        if info is None:
            self._output_dir = None
            self._custom_output_dir = False
            self._custom_output_root = None
            if not self._custom_lyrics_override:
                self._lyrics_path = None
                self._refresh_lyrics_readout()
            self._output_path_label.setText("Waiting for audio cartridge…")
            self._out_mode_hint.setText("AUTO-CREATES SUBFOLDER NEXT TO INPUT")
            self._action_stack.setCurrentIndex(0)
            self._update_rock_button_state()
            return

        self._sfx.play("cart_load")
        if self._custom_output_root is not None:
            self._output_dir = self._resolve_output_dir_in_root(
                self._custom_output_root, info.origin_path or info.path
            )
            self._output_path_label.setText(str(self._output_dir))
            self._out_mode_hint.setText("AUTO-SUBFOLDER IN CUSTOM FOLDER")
        elif not self._custom_output_dir:
            self._output_dir = self._compute_default_output_dir(info.origin_path or info.path)
            self._output_path_label.setText(str(self._output_dir))
            if (
                self._settings.use_custom_default_output
                and self._settings.custom_default_output_dir
            ):
                self._out_mode_hint.setText("DEFAULT EXPORT FOLDER (FROM SETTINGS)")
            else:
                self._out_mode_hint.setText("AUTO-SUBFOLDER NEXT TO INPUT")

        if not self._custom_lyrics_override:
            self._lyrics_path = info.detected_lyrics
            self._refresh_lyrics_readout()

        if info.is_stems and info.detected_stems:
            for key in INSTRUMENT_KEYS:
                self._inst_checks[key].blockSignals(True)
                self._inst_checks[key].setChecked(key in info.detected_stems)
                self._inst_checks[key].blockSignals(False)
            self._sync_inst_tile_styles()
            self._refresh_quick_dials_summary()

        self._action_stack.setCurrentIndex(0)
        self._update_rock_button_state()

    def _browse_output_folder(self) -> None:
        start_dir = (
            str(self._custom_output_root)
            if self._custom_output_root
            else (str(self._output_dir.parent) if self._output_dir else "")
        )
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Output Parent Folder (Song Subfolder Auto-Created)", start_dir
        )
        if chosen:
            self.set_custom_output_folder(chosen)
            self._sfx.play("button_blip")

    def _browse_lyrics_file(self) -> None:
        start_dir = str(self._source.path.parent) if self._source else ""
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Select Synced (.lrc) or Plain (.txt) Lyrics File",
            start_dir,
            "Lyrics Files (*.lrc *.txt);;All Files (*.*)",
        )
        if chosen:
            self._lyrics_path = Path(chosen)
            self._custom_lyrics_override = True
            self._sfx.play("button_blip")
            self._refresh_lyrics_readout()
            self._refresh_quick_dials_summary()

    def _clear_lyrics_file(self) -> None:
        self._lyrics_path = None
        self._custom_lyrics_override = False
        self._sfx.play("button_blip")
        self._refresh_lyrics_readout()
        self._refresh_quick_dials_summary()

    def _refresh_lyrics_readout(self) -> None:
        if self._lyrics_path is not None and self._lyrics_path.is_file():
            self._lyrics_lbl.setText(f"Lyrics: {self._lyrics_path.name}")
            self._clear_lyrics_btn.show()
        else:
            self._lyrics_lbl.setText(
                "Auto-detects matching .lrc/.txt or fetches LRCLIB when available"
            )
            self._clear_lyrics_btn.hide()

    def _toggle_quick_dials(self) -> None:
        self._sfx.play("button_blip")
        self.set_quick_dials_expanded(not self._dials_drawer.isVisible())

    def _on_auto_dial_toggled(self, _checked: bool) -> None:
        self._sync_auto_dial_controls()
        self._refresh_quick_dials_summary()

    def _sync_auto_dial_controls(self) -> None:
        auto_on = self._auto_dial_cb.isChecked()
        self._manual_diff_box.setEnabled(not auto_on)
        if auto_on:
            self._global_diff_readout.setText("AUTO-DIAL ACTIVE")
        else:
            val = self._global_diff_slider.value()
            desc = _DIFFICULTY_DESCRIPTIONS.get(val, "CUSTOM")
            self._global_diff_readout.setText(f"{val} / 10 — {desc}")

    def _nudge_global_diff(self, delta: int) -> None:
        if self._auto_dial_cb.isChecked():
            self._auto_dial_cb.setChecked(False)
        val = max(1, min(10, self._global_diff_slider.value() + delta))
        self._global_diff_slider.setValue(val)

    def _on_global_diff_changed(self, value: int) -> None:
        if not self._auto_dial_cb.isChecked():
            desc = _DIFFICULTY_DESCRIPTIONS.get(value, "CUSTOM")
            self._global_diff_readout.setText(f"{value} / 10 — {desc}")
        if not self._per_inst_toggle.isChecked():
            for sl in self._per_inst_sliders.values():
                sl.setValue(value)
        self._refresh_quick_dials_summary()

    def _on_per_inst_toggled(self, checked: bool) -> None:
        self._per_inst_panel.setVisible(checked)
        self._refresh_quick_dials_summary()

    def _sync_inst_tile_styles(self) -> None:
        for key, tile in self._inst_tiles.items():
            checked = self._inst_checks[key].isChecked()
            border_col = _INST_COLORS[key] if checked else Colors.BORDER_MID
            bg_col = Colors.BG_SUNKEN if checked else "#11111a"
            tile.setStyleSheet(
                f"QFrame {{ background-color: {bg_col}; border: 2px solid {border_col}; }}"
            )

    def _on_quick_dials_changed(self) -> None:
        self._sync_inst_tile_styles()
        self._refresh_quick_dials_summary()
        self._update_rock_button_state()

    def _refresh_quick_dials_summary(self) -> None:
        arrow = "▼" if self._dials_drawer.isVisible() else "▶"
        selected = [
            INSTRUMENT_LABELS[k] for k in INSTRUMENT_KEYS if self._inst_checks[k].isChecked()
        ]
        if len(selected) == len(INSTRUMENT_KEYS):
            inst_summary = "ALL INSTRUMENTS"
        elif selected:
            inst_summary = ", ".join(s.upper() for s in selected)
        else:
            inst_summary = "NONE SELECTED"

        if self._auto_dial_cb.isChecked():
            diff_tag = "AUTO-DIAL"
        elif self._per_inst_toggle.isChecked():
            diff_tag = "PER-INSTRUMENT"
        else:
            diff_tag = f"DIFF {self._global_diff_slider.value()}/10"

        lyr_tag = f" · {self._lyrics_path.suffix.upper()}" if self._lyrics_path else ""
        self._dials_toggle_btn.setText(
            f"{arrow} STEP 3: QUICK DIALS (OPTIONAL)  —  {inst_summary} · {diff_tag}{lyr_tag}"
        )

    def _update_rock_button_state(self) -> None:
        selected_count = sum(1 for cb in self._inst_checks.values() if cb.isChecked())
        fmt_spec = normalize_export_format(self.selected_export_format)
        if self._source is None:
            self._rock_btn.setEnabled(False)
            self._ready_hint.setText(
                "Drop a song or stems folder in Step 1 to power up the ROCK! button."
            )
        elif selected_count == 0:
            self._rock_btn.setEnabled(False)
            self._ready_hint.setText(
                "Select at least one instrument inside Step 3 (Quick Dials) to start charting."
            )
        else:
            self._rock_btn.setEnabled(True)
            if self._source.is_stems:
                mode_str = "stems pack"
            elif (
                self._settings.use_cloud_stem_endpoint
                and str(self._settings.cloud_stem_endpoint_url or "").strip()
            ):
                mode_str = "full mix · Remote GPU Stemmer"
            else:
                mode_str = "full mix · Local Offline"
            self._ready_hint.setText(
                f"Ready to chart '{self._source.display_name}' ({mode_str}) -> {fmt_spec.short_label}!"
            )

    def _set_controls_locked(self, locked: bool) -> None:
        self._drop_zone.set_interactive(not locked)
        self._change_out_btn.setEnabled(not locked)
        self._format_combo.setEnabled(not locked)
        self._dials_drawer.setEnabled(not locked)

    def _start_charting(self) -> None:
        config = self.build_job_config()
        if config is None or self.is_running:
            return

        self._clear_error_banner()
        self._sfx.play("press_start")
        self._set_controls_locked(True)
        self._processing_stage.start_stage()
        self._action_stack.setCurrentIndex(1)

        worker = ChartWorker(self._engine, config, parent=None)
        worker.progress_changed.connect(self._processing_stage.update_progress)
        worker.log_received.connect(self._processing_stage.append_log)
        worker.completed.connect(self._on_chart_completed)
        worker.cancelled.connect(self._on_chart_cancelled)
        worker.failed.connect(self._on_chart_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        worker.start()

    def _cancel_charting(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()

    def _on_chart_completed(self, result: ChartResult) -> None:
        self._processing_stage.stop_stage()
        self._last_result = result
        self._clear_summary_lbl.setText(result.summary)
        self._clear_path_lbl.setText(str(result.output_dir))
        has_notes = result.charter_notes_path is not None and result.charter_notes_path.is_file()
        self._open_notes_btn.setVisible(has_notes)
        self._action_stack.setCurrentIndex(2)
        self._sfx.play("stage_clear")
        if self._settings.auto_open_output_on_complete:
            self._open_output_folder()

    def _on_chart_cancelled(self) -> None:
        self._processing_stage.stop_stage()
        self._action_stack.setCurrentIndex(0)
        self._show_error_banner("Auto-charting job cancelled.")

    def _on_chart_failed(self, error_msg: str) -> None:
        self._processing_stage.stop_stage()
        self._action_stack.setCurrentIndex(0)
        self._show_error_banner(f"Pipeline error: {error_msg}")

    def _on_worker_finished(self) -> None:
        self._set_controls_locked(False)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    def _open_output_folder(self) -> None:
        target = self._last_result.output_dir if self._last_result else self._output_dir
        if target is None:
            return
        self._sfx.play("button_blip")
        if sys.platform == "win32" and target.exists():
            try:
                os.startfile(str(target))
                return
            except OSError:
                pass
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _open_charter_notes(self) -> None:
        if self._last_result is None or self._last_result.charter_notes_path is None:
            return
        notes_file = self._last_result.charter_notes_path
        if not notes_file.is_file():
            return
        self._sfx.play("button_blip")
        if sys.platform == "win32":
            try:
                os.startfile(str(notes_file))
                return
            except OSError:
                pass
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(notes_file)))

    def _reset_for_next_song(self) -> None:
        self._sfx.play("button_blip")
        self._last_result = None
        self._custom_lyrics_override = False
        self._lyrics_path = None
        self._drop_zone.clear_source()
        self._action_stack.setCurrentIndex(0)
