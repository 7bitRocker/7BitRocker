"""Tab 1: AUTO-CHARTER — Drop audio/stems, pick your format, hit ROCK!, and play."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Sequence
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
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ...backend.exporters import (
    EXPORT_FORMATS,
    normalize_export_format,
    parse_song_ini,
    read_sng_metadata,
)
from ...backend.interface import (
    AlbumStitchConfig,
    ChartEngine,
    ChartJobConfig,
    ChartResult,
    resolve_platform_guitar_bass_routing,
)
from ...backend.worker import ChartWorker
from ...runtime.paths import (
    INSTRUMENT_KEYS,
    INSTRUMENT_LABELS,
    InputSourceInfo,
    asset_path,
    default_output_dir_for_input,
    is_compiled_package_dir,
    is_stitched_album_dir,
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

_MAX_SAFE_OUTPUT_DIR_LEN = 195


def _strip_album_prefix(name: str, album_folder_name: str) -> str:
    """Strip repeated leading album folder name from a track subfolder name."""
    alb_clean = re.sub(r"\s*\[7BR\]\s*$", "", str(album_folder_name or "").strip(), flags=re.IGNORECASE).strip()
    target = str(name or "").strip()
    if not alb_clean or not target:
        return target
    if target.lower().startswith(alb_clean.lower()) and len(target) > len(alb_clean):
        remainder = target[len(alb_clean) :]
        for sep in (" - ", " – ", " — ", "_-_", "_", " "):
            if remainder.startswith(sep):
                trimmed = remainder[len(sep) :].strip(" .-_–—")
                if len(trimmed) >= 2:
                    return trimmed
                break
    return target


def _fit_output_subdir(
    root_dir: Path,
    folder_name: str,
    max_total_len: int = _MAX_SAFE_OUTPUT_DIR_LEN,
) -> Path:
    """Keep `<root_dir>/<folder_name>` safely under Windows MAX_PATH (260 chars)."""
    cand = root_dir / folder_name
    if len(str(cand)) <= max_total_len:
        return cand
    suffix_tag = " [7BR]" if folder_name.endswith(" [7BR]") else ""
    stem = folder_name[: -len(suffix_tag)].strip() if suffix_tag else folder_name.strip()
    short_hash = hashlib.sha256(stem.encode("utf-8")).hexdigest()[:6]
    tail = f"_{short_hash}{suffix_tag}"
    avail = max(16, max_total_len - len(str(root_dir)) - 1 - len(tail))
    trimmed = stem[:avail].rstrip(" .-_–—") or "7br_track"
    return root_dir / f"{trimmed}{tail}"


class AutoCharterTab(QWidget):
    """Core auto-charting tab: Load Audio -> Output & Format -> Quick Dials -> ROCK! -> STAGE CLEAR!"""

    def __init__(
        self,
        engine: ChartEngine,
        sfx: SoundEffects,
        settings: AppSettings | None = None,
        settings_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._sfx = sfx
        self._settings = settings or AppSettings()
        self._settings_path = settings_path
        self._worker: ChartWorker | None = None
        self._source: InputSourceInfo | None = None
        self._output_dir: Path | None = None
        self._custom_output_dir: bool = False
        self._custom_output_root: Path | None = None
        self._lyrics_path: Path | None = None
        self._custom_lyrics_override: bool = False
        self._last_result: ChartResult | None = None
        self._preferred_ch_yarg_rhythm: bool = bool(self._settings.default_ch_yarg_rhythm_track)
        self._gp_drums_auto_enabled_by_ensemble: bool = False
        self._prev_source_was_stems: bool = False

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

        self._tier_badge_lbl = QLabel("")
        self._tier_badge_lbl.setWordWrap(True)
        self._tier_badge_lbl.setStyleSheet(
            f"background-color: {Colors.BG_SUNKEN}; color: {Colors.TEXT_SECONDARY}; "
            f"border: 1px solid {Colors.BORDER_MID}; padding: 4px 10px; font-size: 16px;"
        )
        s1_layout.addWidget(self._tier_badge_lbl)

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

        self._reset_out_btn = QPushButton("AUTO")
        self._reset_out_btn.setProperty("btnVariant", "compact")
        self._reset_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._reset_out_btn.setToolTip(
            "Clear remembered save folder and auto-create output next to each input song"
        )
        self._reset_out_btn.clicked.connect(self.clear_custom_output_folder)
        self._reset_out_btn.hide()
        out_row.addWidget(self._reset_out_btn)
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

        self._platform_routing_lbl = QLabel("")
        self._platform_routing_lbl.setWordWrap(True)
        self._platform_routing_lbl.setStyleSheet(f"color: {Colors.ACCENT_CYAN}; font-size: 16px;")
        s2_layout.addWidget(self._platform_routing_lbl)

        # Optional / active Continuous Full-Album Stitch controls (shown for album batches & stitch mode)
        self._stitch_panel = QWidget()
        st_lay = QVBoxLayout(self._stitch_panel)
        st_lay.setContentsMargins(0, 4, 0, 0)
        st_lay.setSpacing(6)

        self._stitch_enable_cb = QCheckBox("ALSO STITCH CONTINUOUS FULL ALBUM (GAPLESS)")
        self._stitch_enable_cb.setChecked(False)
        self._stitch_enable_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stitch_enable_cb.toggled.connect(self._on_stitch_enable_toggled)
        st_lay.addWidget(self._stitch_enable_cb)

        self._stitch_options_box = QFrame()
        self._stitch_options_box.setProperty("panelStyle", "sunken")
        sob_lay = QVBoxLayout(self._stitch_options_box)
        sob_lay.setContentsMargins(12, 10, 12, 10)
        sob_lay.setSpacing(8)

        meta_grid = QGridLayout()
        meta_grid.setHorizontalSpacing(10)
        meta_grid.setVerticalSpacing(6)

        lbl_title = QLabel("TITLE")
        lbl_title.setStyleSheet(f"color: {Colors.TEXT_SECONDARY}; font-size: 17px;")
        self._stitch_name_edit = QLineEdit()
        self._stitch_name_edit.setPlaceholderText("My Album (Full Album)")
        self._stitch_name_edit.textChanged.connect(self._on_stitch_meta_changed)

        lbl_artist = QLabel("ARTIST")
        lbl_artist.setStyleSheet(f"color: {Colors.TEXT_SECONDARY}; font-size: 17px;")
        self._stitch_artist_edit = QLineEdit()
        self._stitch_artist_edit.setPlaceholderText("Auto-detect from tracks")

        meta_grid.addWidget(lbl_title, 0, 0)
        meta_grid.addWidget(self._stitch_name_edit, 0, 1, 1, 2)
        meta_grid.addWidget(lbl_artist, 0, 3)
        meta_grid.addWidget(self._stitch_artist_edit, 0, 4, 1, 2)

        lbl_album = QLabel("ALBUM")
        lbl_album.setStyleSheet(f"color: {Colors.TEXT_SECONDARY}; font-size: 17px;")
        self._stitch_album_edit = QLineEdit()
        self._stitch_album_edit.setPlaceholderText("Auto-detect from tracks")
        self._stitch_album_edit.textChanged.connect(self._on_stitch_meta_changed)

        lbl_genre = QLabel("GENRE")
        lbl_genre.setStyleSheet(f"color: {Colors.TEXT_SECONDARY}; font-size: 17px;")
        self._stitch_genre_edit = QLineEdit()
        self._stitch_genre_edit.setPlaceholderText("Auto-detect from tracks")

        lbl_year = QLabel("YEAR")
        lbl_year.setStyleSheet(f"color: {Colors.TEXT_SECONDARY}; font-size: 17px;")
        self._stitch_year_edit = QLineEdit()
        self._stitch_year_edit.setPlaceholderText("YYYY")
        self._stitch_year_edit.setMaximumWidth(90)

        meta_grid.addWidget(lbl_album, 1, 0)
        meta_grid.addWidget(self._stitch_album_edit, 1, 1)
        meta_grid.addWidget(lbl_genre, 1, 2)
        meta_grid.addWidget(self._stitch_genre_edit, 1, 3)
        meta_grid.addWidget(lbl_year, 1, 4)
        meta_grid.addWidget(self._stitch_year_edit, 1, 5)
        meta_grid.setColumnStretch(1, 2)
        meta_grid.setColumnStretch(3, 2)
        sob_lay.addLayout(meta_grid)

        self._stitch_gapless_cb = QCheckBox(
            "GAPLESS PLAYBACK (TRIM INTER-TRACK LEAD-IN PAUSES)"
        )
        self._stitch_gapless_cb.setChecked(True)
        self._stitch_gapless_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        sob_lay.addWidget(self._stitch_gapless_cb)

        self._stitch_tracks_box = QWidget()
        stb_lay = QVBoxLayout(self._stitch_tracks_box)
        stb_lay.setContentsMargins(0, 2, 0, 0)
        stb_lay.setSpacing(6)

        trk_hdr = QLabel("STITCH TRACK ORDER (DRAG-FREE REORDER / ADD / REMOVE):")
        trk_hdr.setStyleSheet(f"color: {Colors.ACCENT_GOLD}; font-size: 16px;")
        stb_lay.addWidget(trk_hdr)

        trk_row = QHBoxLayout()
        trk_row.setSpacing(8)

        self._stitch_tracks_list = QListWidget()
        self._stitch_tracks_list.setMaximumHeight(116)
        self._stitch_tracks_list.setStyleSheet(
            f"QListWidget {{ background-color: {Colors.BG_CRT}; color: {Colors.TEXT_PRIMARY}; "
            f"border: 2px solid {Colors.BORDER_MID}; padding: 2px; font-size: 18px; }}"
            f"QListWidget::item:selected {{ background-color: {Colors.BG_HOVER}; "
            f"color: {Colors.ACCENT_CYAN}; }}"
        )
        trk_row.addWidget(self._stitch_tracks_list, stretch=1)

        trk_btns = QVBoxLayout()
        trk_btns.setSpacing(4)
        self._stitch_up_btn = QPushButton("▲ UP")
        self._stitch_up_btn.setProperty("btnVariant", "compact")
        self._stitch_up_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stitch_up_btn.clicked.connect(lambda: self._move_stitch_track(-1))
        trk_btns.addWidget(self._stitch_up_btn)

        self._stitch_down_btn = QPushButton("▼ DOWN")
        self._stitch_down_btn.setProperty("btnVariant", "compact")
        self._stitch_down_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stitch_down_btn.clicked.connect(lambda: self._move_stitch_track(1))
        trk_btns.addWidget(self._stitch_down_btn)

        self._stitch_add_btn = QPushButton("+ ADD TRACK")
        self._stitch_add_btn.setProperty("btnVariant", "compact")
        self._stitch_add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stitch_add_btn.clicked.connect(self._add_stitch_track)
        trk_btns.addWidget(self._stitch_add_btn)

        self._stitch_remove_btn = QPushButton("REMOVE")
        self._stitch_remove_btn.setProperty("btnVariant", "danger")
        self._stitch_remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stitch_remove_btn.clicked.connect(self._remove_stitch_track)
        trk_btns.addWidget(self._stitch_remove_btn)
        trk_btns.addStretch(1)

        trk_row.addLayout(trk_btns)
        stb_lay.addLayout(trk_row)
        self._stitch_tracks_box.hide()
        sob_lay.addWidget(self._stitch_tracks_box)

        self._stitch_options_box.hide()
        st_lay.addWidget(self._stitch_options_box)
        self._stitch_panel.hide()
        s2_layout.addWidget(self._stitch_panel)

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

        # Platform-smart Lead / Rhythm Guitar & Bass Routing controls
        routing_hdr = QLabel("LEAD / RHYTHM GUITAR & BASS ROUTING")
        routing_hdr.setProperty("role", "sectionTitle")
        drawer_layout.addWidget(routing_hdr)

        self._rhythm_track_cb = QCheckBox(
            "INCLUDE RHYTHM GUITAR TRACK (PART RHYTHM — YARG / CLONE HERO DEFAULT)"
        )
        self._rhythm_track_cb.setChecked(self._preferred_ch_yarg_rhythm)
        self._rhythm_track_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._rhythm_track_cb.toggled.connect(self._on_rhythm_track_toggled)
        drawer_layout.addWidget(self._rhythm_track_cb)

        bass_row = QHBoxLayout()
        bass_row.setSpacing(10)
        bass_lbl = QLabel("Bass Routing:")
        bass_lbl.setStyleSheet(f"color: {Colors.TEXT_SECONDARY};")
        bass_row.addWidget(bass_lbl)

        self._bass_mode_combo = QComboBox()
        self._bass_mode_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bass_mode_combo.addItem(
            "Platform Auto (YARG/CH: Authentic Bass · RB3: Combined Bass)",
            "platform",
        )
        self._bass_mode_combo.addItem(
            "Authentic Bass Only (No Guitar Crossover)",
            "off",
        )
        self._bass_mode_combo.addItem(
            "Combined Bass — Mid-Song Droughts Only",
            "mid_only",
        )
        self._bass_mode_combo.addItem(
            "Combined Bass — Intro + Mid-Song Droughts (RB3 Style)",
            "auto",
        )
        self._bass_mode_combo.currentIndexChanged.connect(self._on_bass_mode_changed)
        bass_row.addWidget(self._bass_mode_combo, stretch=1)
        drawer_layout.addLayout(bass_row)

        # Orchestral / Non-Traditional Ensemble Mode & Group-Play Percussion Assist
        ens_hdr = QLabel("ORCHESTRAL / NON-TRADITIONAL ENSEMBLE MODE")
        ens_hdr.setProperty("role", "sectionTitle")
        drawer_layout.addWidget(ens_hdr)

        self._ensemble_mode_cb = QCheckBox(
            "ENSEMBLE / ORCHESTRAL MODE (ROUTE BRASS, STRINGS, WINDS & CHIMES TO FULL BAND)"
        )
        self._ensemble_mode_cb.setChecked(bool(self._settings.default_ensemble_mode))
        self._ensemble_mode_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ensemble_mode_cb.toggled.connect(self._on_ensemble_mode_toggled)
        drawer_layout.addWidget(self._ensemble_mode_cb)

        self._group_play_drums_cb = QCheckBox(
            "GROUP-PLAY PERCUSSION ASSIST (ADD TASTEFUL BRUSH GROOVES ON DRUMLESS BALLADS)"
        )
        self._group_play_drums_cb.setChecked(bool(self._settings.default_ensemble_mode))
        self._group_play_drums_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._group_play_drums_cb.toggled.connect(self._on_group_play_drums_toggled)
        drawer_layout.addWidget(self._group_play_drums_cb)

        ens_hint = QLabel(
            "Great for holiday, orchestral, jazz, soundtrack & acoustic songs. Works offline with "
            "6 stems or unlocks full brass-vs-strings 12-stem routing with Meta DeFormer in Settings."
        )
        ens_hint.setWordWrap(True)
        ens_hint.setProperty("role", "muted")
        drawer_layout.addWidget(ens_hint)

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
        self._clear_badge = clear_badge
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

        self._clear_errors_box = QPlainTextEdit()
        self._clear_errors_box.setReadOnly(True)
        self._clear_errors_box.setMaximumHeight(110)
        self._clear_errors_box.setStyleSheet(
            f"background-color: #1c0c12; color: #ffd4dc; "
            f"border: 2px solid {Colors.ACCENT_RED}; padding: 6px 8px; font-size: 16px;"
        )
        self._clear_errors_box.hide()
        clear_layout.addWidget(self._clear_errors_box)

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

        self._stitch_now_btn = QPushButton("STITCH CONTINUOUS ALBUM")
        self._stitch_now_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stitch_now_btn.setToolTip(
            "Open the just-charted album folders in Stitch Mode to combine them into a continuous full album."
        )
        self._stitch_now_btn.clicked.connect(self._load_last_batch_for_stitching)
        self._stitch_now_btn.hide()
        clear_btn_row.addWidget(self._stitch_now_btn, stretch=2)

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
        self._sync_platform_routing_controls()
        self._restore_initial_output_root()
        self._refresh_quick_dials_summary()
        self._refresh_quality_tier_badge()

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
        self._sync_platform_routing_controls()
        self._update_rock_button_state()
        self._refresh_quick_dials_summary()

    def apply_settings(self, settings: AppSettings) -> None:
        """Apply updated user settings cleanly to idle Auto-Charter defaults."""
        self._settings = settings
        if not self.is_running:
            self._preferred_ch_yarg_rhythm = bool(settings.default_ch_yarg_rhythm_track)
            if not str(settings.last_output_dir or "").strip():
                self._custom_output_root = None
                self._custom_output_dir = False
                self._reset_out_btn.hide()
            if self._source is None:
                self._set_selected_format_key(settings.default_export_format)
                self._auto_dial_cb.setChecked(settings.default_auto_dial)
                self._global_diff_slider.setValue(settings.default_difficulty)
                self._restore_initial_output_root()
            else:
                if not self._custom_output_dir:
                    self._output_dir = self._resolve_source_output_dir(self._source)
                    self._output_path_label.setText(str(self._output_dir))
                    if (
                        self._settings.use_custom_default_output
                        and self._settings.custom_default_output_dir
                    ):
                        self._out_mode_hint.setText("DEFAULT EXPORT FOLDER (FROM SETTINGS)")
                    else:
                        self._out_mode_hint.setText("AUTO-SUBFOLDER NEXT TO INPUT")
                self._sync_platform_routing_controls()
                self._refresh_quick_dials_summary()
                self._update_rock_button_state()
        self._refresh_quality_tier_badge()

    def _refresh_quality_tier_badge(self) -> None:
        """Display the active quality/separation tier and real-world per-track time estimate."""
        src = self._source
        if src is not None and getattr(src, "is_stems", False) and not getattr(src, "is_batch", False):
            txt = "ACTIVE TIER: STUDIO MULTITRACKS / STEMS (SKIP SEPARATION)  ·  EST. ~1–1.5 MIN/SONG"
            fg, bd = Colors.ACCENT_GREEN, Colors.ACCENT_GREEN_DARK
        elif self._settings.use_cloud_stem_endpoint and str(self._settings.cloud_stem_endpoint_url or "").strip():
            mdl = str(self._settings.cloud_stem_model or "bs_roformer_sw").strip().lower()
            if mdl.startswith("deformer_"):
                txt = "ACTIVE TIER: TIER 3 · FLAGSHIP 12-STEM (META DEFORMER)  ·  EST. ~2.5–4.5 MIN/SONG (H100)"
                fg, bd = Colors.ACCENT_GOLD, Colors.ACCENT_GOLD_DARK
            elif mdl == "htdemucs_6s":
                txt = "ACTIVE TIER: TIER 1 · REMOTE GPU (HTDEMUCS 6S)  ·  EST. ~1.5–2 MIN/SONG"
                fg, bd = Colors.ACCENT_CYAN, Colors.ACCENT_CYAN_DARK
            else:
                txt = "ACTIVE TIER: TIER 2 · STUDIO 6-STEM (BS-ROFORMER-SW GPU)  ·  EST. ~1.5–2.5 MIN/SONG"
                fg, bd = Colors.ACCENT_CYAN, Colors.ACCENT_CYAN_DARK
        else:
            local_mode = str(self._settings.local_stem_mode or "auto").strip().lower()
            if local_mode == "roformer":
                txt = "ACTIVE TIER: TIER 2 · LOCAL BS-ROFORMER-SW (GPU ~1.5–2.5 MIN · CPU SLOWER)  ·  4. SETTINGS"
                fg, bd = Colors.ACCENT_CYAN, Colors.ACCENT_CYAN_DARK
            else:
                txt = "ACTIVE TIER: TIER 1 · OFFLINE CPU (HTDEMUCS 6S)  ·  EST. ~4–6.5 MIN/SONG  ·  LEVEL UP IN 4. SETTINGS"
                fg, bd = Colors.TEXT_SECONDARY, Colors.BORDER_MID
        self._tier_badge_lbl.setText(txt)
        self._tier_badge_lbl.setStyleSheet(
            f"background-color: {Colors.BG_SUNKEN}; color: {fg}; "
            f"border: 1px solid {bd}; padding: 4px 10px; font-size: 16px;"
        )

    def _resolve_output_dir_in_root(
        self,
        root_dir: Path,
        input_path: Path,
        *,
        allow_root_collapse: bool = True,
    ) -> Path:
        """Place the song inside `<Song Name> [7BR]` under `root_dir`, avoiding double-nesting and MAX_PATH."""
        base = default_output_dir_for_input(input_path)
        plain_song_name = base.name[:-6].strip() if base.name.endswith(" [7BR]") else base.name
        if allow_root_collapse and root_dir.name.strip().lower() in (base.name.lower(), plain_song_name.lower()):
            return root_dir
        trimmed_name = _strip_album_prefix(plain_song_name, root_dir.name)
        return _fit_output_subdir(root_dir, f"{trimmed_name} [7BR]")

    def _compute_default_output_dir(self, input_path: Path) -> Path:
        base = default_output_dir_for_input(input_path)
        if self._settings.use_custom_default_output and self._settings.custom_default_output_dir:
            custom_root = Path(self._settings.custom_default_output_dir)
            return self._resolve_output_dir_in_root(custom_root, input_path)
        return base

    def _safe_stitch_folder_name(self, fallback_album: str = "Full Album") -> str:
        raw_title = (
            self._stitch_name_edit.text().strip()
            or (f"{self._stitch_album_edit.text().strip()} (Full Album)" if self._stitch_album_edit.text().strip() else "")
            or f"{fallback_album} (Full Album)"
        )
        safe = re.sub(r'[<>:"/\\|?*]+', "_", raw_title).strip(" .")
        return f"{safe or 'Full Album'} [7BR]"

    def _resolve_source_output_dir(
        self, info: InputSourceInfo, root_dir: Path | None = None
    ) -> Path:
        """Resolve output dir (or album container root for batches) given optional `root_dir`."""
        if info.is_compiled_album:
            folder_name = self._safe_stitch_folder_name(info.display_name)
            base_parent = (
                root_dir
                if root_dir is not None
                else (
                    Path(self._settings.custom_default_output_dir)
                    if (self._settings.use_custom_default_output and self._settings.custom_default_output_dir)
                    else info.path
                )
            )
            cand_out = _fit_output_subdir(base_parent, folder_name)
            in_norms = {
                os.path.normcase(str((it.path.parent if it.path.is_file() else it.path).resolve()))
                for it in info.batch_items
            }
            if os.path.normcase(str(cand_out.resolve())) in in_norms:
                stem_n = folder_name[:-6].strip() if folder_name.endswith(" [7BR]") else folder_name
                cand_out = _fit_output_subdir(base_parent, f"{stem_n} (Full Album) [7BR]")
            return cand_out
        if info.is_batch and info.display_name.startswith("Selected Batch ("):
            if root_dir is not None:
                return root_dir
            if self._settings.use_custom_default_output and self._settings.custom_default_output_dir:
                return Path(self._settings.custom_default_output_dir)
            return info.path
        target = info.origin_path or info.path
        if root_dir is not None:
            return self._resolve_output_dir_in_root(root_dir, target)
        return self._compute_default_output_dir(target)

    def _persist_last_output_dir(self, folder: str) -> None:
        self._settings.last_output_dir = str(folder or "").strip()
        try:
            self._settings.save(self._settings_path)
        except OSError:
            pass

    def _restore_initial_output_root(self) -> None:
        last_dir = str(self._settings.last_output_dir or "").strip()
        if last_dir and Path(last_dir).is_dir():
            self._custom_output_root = Path(last_dir)
            self._custom_output_dir = True
            self._output_dir = self._custom_output_root
            self._output_path_label.setText(
                f"{self._custom_output_root}  (+ <Song Name> [7BR])"
            )
            self._out_mode_hint.setText("LAST SAVE FOLDER — AUTO-CREATES SONG SUBFOLDER")
            self._reset_out_btn.show()
            return

        if (
            self._settings.use_custom_default_output
            and self._settings.custom_default_output_dir
            and Path(self._settings.custom_default_output_dir).is_dir()
        ):
            self._custom_output_root = None
            self._custom_output_dir = False
            self._output_dir = None
            self._output_path_label.setText(
                f"{Path(self._settings.custom_default_output_dir)}  (+ <Song Name> [7BR])"
            )
            self._out_mode_hint.setText("DEFAULT EXPORT FOLDER (FROM SETTINGS)")
            self._reset_out_btn.hide()
            return

        self._custom_output_root = None
        self._custom_output_dir = False
        self._output_dir = None
        self._output_path_label.setText("Waiting for audio cartridge…")
        self._out_mode_hint.setText("AUTO-CREATES SUBFOLDER NEXT TO INPUT")
        self._reset_out_btn.hide()

    def set_custom_output_folder(self, folder: str | Path, persist: bool = True) -> None:
        """Select a Step 2 custom output parent folder (auto-creating a per-song subfolder)."""
        self._custom_output_root = Path(folder)
        self._custom_output_dir = True
        if persist:
            self._persist_last_output_dir(str(self._custom_output_root))
        if self._source is not None:
            self._output_dir = self._resolve_source_output_dir(
                self._source, self._custom_output_root
            )
            self._output_path_label.setText(str(self._output_dir))
            self._out_mode_hint.setText(
                "STITCHED ALBUM OUTPUT FOLDER"
                if self._source.is_compiled_album
                else (
                    "ALBUM PARENT — SUBFOLDER PER TRACK"
                    if self._source.is_batch
                    else "AUTO-SUBFOLDER IN CUSTOM FOLDER"
                )
            )
        else:
            self._output_dir = self._custom_output_root
            self._output_path_label.setText(
                f"{self._custom_output_root}  (+ <Song Name> [7BR])"
            )
            self._out_mode_hint.setText("CUSTOM PARENT FOLDER — AUTO-CREATES SONG SUBFOLDER")
        self._reset_out_btn.show()
        self._update_rock_button_state()

    def clear_custom_output_folder(self) -> None:
        """Clear the remembered save folder and revert to Settings/auto-subfolder behavior."""
        self._custom_output_root = None
        self._custom_output_dir = False
        self._persist_last_output_dir("")
        self._sfx.play("button_blip")
        if self._source is not None:
            self._output_dir = self._resolve_source_output_dir(self._source)
            self._output_path_label.setText(str(self._output_dir))
            if (
                self._settings.use_custom_default_output
                and self._settings.custom_default_output_dir
            ):
                self._out_mode_hint.setText("DEFAULT EXPORT FOLDER (FROM SETTINGS)")
            else:
                self._out_mode_hint.setText(
                    "STITCHED ALBUM OUTPUT (INSIDE ALBUM FOLDER)"
                    if self._source.is_compiled_album
                    else (
                        "ALBUM FOLDER — AUTO-CREATES SUBFOLDER PER TRACK"
                        if self._source.is_batch
                        else "AUTO-SUBFOLDER NEXT TO INPUT"
                    )
                )
            self._reset_out_btn.hide()
        else:
            self._restore_initial_output_root()
        self._update_rock_button_state()

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def load_audio_path(self, path: str | Path) -> bool:
        """Programmatically load an audio file, stems folder, or album folder into Step 1."""
        return self._drop_zone.load_path(path)

    def load_audio_paths(self, paths: Sequence[str | Path]) -> bool:
        """Programmatically load one or more audio files/folders into Step 1."""
        return self._drop_zone.load_paths(paths)

    def set_quick_dials_expanded(self, expanded: bool) -> None:
        self._dials_drawer.setVisible(expanded)
        self._refresh_quick_dials_summary()

    def set_stitch_continuous_album(self, enabled: bool) -> None:
        """Enable or disable automatic continuous full-album stitching for album batches."""
        self._stitch_enable_cb.setChecked(bool(enabled))

    def _stitch_track_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        for idx in range(self._stitch_tracks_list.count()):
            item = self._stitch_tracks_list.item(idx)
            if item is not None:
                data = item.data(Qt.ItemDataRole.UserRole)
                if data is not None:
                    paths.append(Path(str(data)))
        return tuple(paths)

    def _populate_stitch_fields(self, info: InputSourceInfo) -> None:
        """Populate stitch metadata fields and (for compiled albums) the ordered track list."""
        base_album = ""
        inferred_artist = ""
        inferred_album = ""
        inferred_genre = ""
        inferred_year = ""
        ignored_artists = {"", "unknown artist", "unknown"}
        ignored_albums = {"", "unknown album", "unknown"}

        if info.is_compiled_album:
            self._stitch_tracks_list.clear()
            for it in info.batch_items:
                li = QListWidgetItem(it.display_name)
                li.setData(Qt.ItemDataRole.UserRole, str(it.path))
                li.setToolTip(str(it.path))
                self._stitch_tracks_list.addItem(li)
                meta: dict[str, str] = {}
                if it.path.is_dir() and (it.path / "song.ini").is_file():
                    meta = parse_song_ini(it.path / "song.ini")
                elif it.path.is_file() and it.path.suffix.lower() == ".sng":
                    try:
                        meta = read_sng_metadata(it.path)
                    except ValueError:
                        meta = {}
                elif it.path.is_dir():
                    sngs = sorted(it.path.glob("*.sng"))
                    if sngs:
                        try:
                            meta = read_sng_metadata(sngs[0])
                        except ValueError:
                            meta = {}
                if meta:
                    ca = str(meta.get("artist") or "").strip()
                    if not inferred_artist and ca.lower() not in ignored_artists:
                        inferred_artist = ca
                    cb = str(meta.get("album") or "").strip()
                    if not inferred_album and cb.lower() not in ignored_albums:
                        inferred_album = cb
                    cg = str(meta.get("genre") or "").strip()
                    if not inferred_genre and cg and cg.lower() not in ("unknown", "unknown genre"):
                        inferred_genre = cg
                    cy = str(meta.get("year") or "").strip()
                    if not inferred_year and cy:
                        inferred_year = cy
            if not info.display_name.startswith("Selected Charted Album ("):
                base_album = re.sub(r"\s*\[7BR\]\s*$", "", info.display_name.strip(), flags=re.IGNORECASE)
                base_album = re.sub(r"\s*\(v\d+\.\d+\.\d+[^)]*\)\s*$", "", base_album.strip(), flags=re.IGNORECASE).strip()
        elif info.is_batch:
            meta_json = info.path / "album_metadata.json"
            if meta_json.is_file():
                try:
                    payload = json.loads(meta_json.read_text(encoding="utf-8"))
                    if isinstance(payload, dict):
                        inferred_album = str(payload.get("album") or "").strip()
                        inferred_artist = str(payload.get("artist") or "").strip()
                        inferred_genre = str(payload.get("genre_ini") or payload.get("genre") or "").strip()
                        inferred_year = str(payload.get("year") or "").strip()
                except Exception:
                    pass
            if not info.display_name.startswith("Selected Batch ("):
                base_album = info.display_name.strip()

        eff_album = inferred_album or base_album
        eff_title = f"{eff_album} (Full Album)" if eff_album else ""

        for edit, val in (
            (self._stitch_name_edit, eff_title),
            (self._stitch_artist_edit, inferred_artist),
            (self._stitch_album_edit, eff_album),
            (self._stitch_genre_edit, inferred_genre),
            (self._stitch_year_edit, inferred_year),
        ):
            edit.blockSignals(True)
            edit.setText(val)
            edit.blockSignals(False)

    def _on_stitch_enable_toggled(self, checked: bool) -> None:
        if self._source is not None and self._source.is_batch:
            self._stitch_options_box.setVisible(bool(checked))
        self._update_rock_button_state()

    def _on_stitch_meta_changed(self, _text: str) -> None:
        if self._source is not None and self._source.is_compiled_album and not self.is_running:
            self._output_dir = self._resolve_source_output_dir(self._source, self._custom_output_root)
            self._output_path_label.setText(str(self._output_dir))

    def _move_stitch_track(self, delta: int) -> None:
        row = self._stitch_tracks_list.currentRow()
        if row < 0:
            return
        new_row = row + delta
        if not (0 <= new_row < self._stitch_tracks_list.count()):
            return
        item = self._stitch_tracks_list.takeItem(row)
        self._stitch_tracks_list.insertItem(new_row, item)
        self._stitch_tracks_list.setCurrentRow(new_row)
        self._sfx.play("button_blip")

    def _add_stitch_track(self) -> None:
        start_dir = str(self._source.path) if self._source is not None else ""
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Charted Song Package Folder to Add", start_dir
        )
        if not chosen:
            return
        cand = Path(chosen).resolve()
        if not is_compiled_package_dir(cand) or is_stitched_album_dir(cand):
            self._show_error_banner(
                f"'{cand.name}' is not a single charted song package folder (expected notes.mid + song.ini/.ogg or .sng)."
            )
            return
        existing = {p.resolve() for p in self._stitch_track_paths()}
        if cand in existing:
            self._show_error_banner(f"'{cand.name}' is already in the stitch list.")
            return
        self._clear_error_banner()
        clean_name = re.sub(r"\s*\[7BR\]\s*$", "", cand.name, flags=re.IGNORECASE).strip()
        li = QListWidgetItem(clean_name)
        li.setData(Qt.ItemDataRole.UserRole, str(cand))
        li.setToolTip(str(cand))
        self._stitch_tracks_list.addItem(li)
        self._sfx.play("button_blip")
        self._update_rock_button_state()

    def _remove_stitch_track(self) -> None:
        row = self._stitch_tracks_list.currentRow()
        if row < 0:
            return
        self._stitch_tracks_list.takeItem(row)
        self._sfx.play("button_blip")
        self._update_rock_button_state()

    def build_stitch_config(self) -> AlbumStitchConfig | None:
        """Build an AlbumStitchConfig for compiled-album stitch mode or batch+stitch mode."""
        if self._source is None or self._output_dir is None:
            return None
        if self._source.is_compiled_album:
            pkg_paths = self._stitch_track_paths()
            if len(pkg_paths) < 2:
                return None
            out_dir = self._output_dir
        elif self._source.is_batch and self._stitch_enable_cb.isChecked():
            pkg_paths = ()
            fallback_album = (
                self._source.display_name
                if not self._source.display_name.startswith("Selected Batch (")
                else "Full Album"
            )
            out_dir = _fit_output_subdir(
                self._output_dir, self._safe_stitch_folder_name(fallback_album)
            )
        else:
            return None

        return AlbumStitchConfig(
            package_paths=pkg_paths,
            output_dir=out_dir,
            name=self._stitch_name_edit.text().strip(),
            artist=self._stitch_artist_edit.text().strip(),
            album=self._stitch_album_edit.text().strip(),
            genre=self._stitch_genre_edit.text().strip(),
            year=self._stitch_year_edit.text().strip(),
            export_format=self.selected_export_format,
            trim_lead_in=self._stitch_gapless_cb.isChecked(),
            reuse_audio=False,
            run_audit=True,
        )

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
        fmt_spec = normalize_export_format(self.selected_export_format)
        req_rhythm = False if fmt_spec.pipeline_target == "rb3" else bool(self._rhythm_track_cb.isChecked())
        req_bass_mode = str(self._bass_mode_combo.currentData() or "platform")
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
            rhythm_track=req_rhythm,
            bass_companion_mode=req_bass_mode,
            ensemble_mode=bool(self._ensemble_mode_cb.isChecked()),
            group_play_drums=bool(self._group_play_drums_cb.isChecked()),
        )

    def build_job_configs(self) -> list[ChartJobConfig]:
        """Collect all UI inputs into one ChartJobConfig per track (supports album/multi-file batches)."""
        if self._source is None or self._output_dir is None:
            return []
        if not self._source.is_batch:
            single = self.build_job_config()
            return [single] if single is not None else []

        selected = tuple(k for k in INSTRUMENT_KEYS if self._inst_checks[k].isChecked())
        if not selected:
            return []
        auto_dial = self._auto_dial_cb.isChecked()
        global_diff = self._global_diff_slider.value()
        per_inst: dict[str, int] = {}
        if not auto_dial and self._per_inst_toggle.isChecked():
            per_inst = {k: self._per_inst_sliders[k].value() for k in selected}
        use_remote = bool(
            self._settings.use_cloud_stem_endpoint
            and str(self._settings.cloud_stem_endpoint_url or "").strip()
        )
        fmt_spec = normalize_export_format(self.selected_export_format)
        req_rhythm = False if fmt_spec.pipeline_target == "rb3" else bool(self._rhythm_track_cb.isChecked())
        req_bass_mode = str(self._bass_mode_combo.currentData() or "platform")
        batch_root = self._output_dir
        configs: list[ChartJobConfig] = []
        reserved_outs: set[str] = set()
        for idx_item, item in enumerate(self._source.batch_items, start=1):
            src_target = item.origin_path or item.path
            song_out = self._resolve_output_dir_in_root(
                batch_root,
                src_target,
                allow_root_collapse=False,
            )
            norm_cand = os.path.normcase(str(song_out.resolve()))
            if norm_cand in reserved_outs:
                base_n = song_out.name[:-6].strip() if song_out.name.endswith(" [7BR]") else song_out.name
                disc_lbl = src_target.parent.name.strip()
                if disc_lbl and disc_lbl.lower() != batch_root.name[:-6].strip().lower():
                    disambig = f"{disc_lbl} - {base_n} [7BR]"
                else:
                    disambig = f"{idx_item:02d} - {base_n} [7BR]"
                song_out = _fit_output_subdir(batch_root, disambig)
                norm_cand = os.path.normcase(str(song_out.resolve()))
                suffix_n = 2
                while norm_cand in reserved_outs:
                    song_out = _fit_output_subdir(batch_root, f"{base_n} ({suffix_n}) [7BR]")
                    norm_cand = os.path.normcase(str(song_out.resolve()))
                    suffix_n += 1
            reserved_outs.add(norm_cand)
            configs.append(
                ChartJobConfig(
                    input_path=item.path,
                    output_dir=song_out,
                    input_mode=item.mode,
                    instruments=selected,
                    export_format=self.selected_export_format,
                    auto_dial=auto_dial,
                    auto_polish=True,
                    global_difficulty=global_diff,
                    per_instrument_difficulty=per_inst,
                    lyrics_path=item.detected_lyrics,
                    local_stem_mode=self._settings.local_stem_mode,
                    use_cloud_stem_endpoint=use_remote,
                    cloud_stem_endpoint_url=self._settings.cloud_stem_endpoint_url if use_remote else "",
                    cloud_stem_auth_token=self._settings.cloud_stem_auth_token if use_remote else "",
                    cloud_stem_model=self._settings.cloud_stem_model,
                    rhythm_track=req_rhythm,
                    bass_companion_mode=req_bass_mode,
                    ensemble_mode=bool(self._ensemble_mode_cb.isChecked()),
                    group_play_drums=bool(self._group_play_drums_cb.isChecked()),
                )
            )
        return configs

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
        self._sync_platform_routing_controls()
        self._refresh_quick_dials_summary()
        self._update_rock_button_state()

    def _on_rhythm_track_toggled(self, checked: bool) -> None:
        fmt_spec = normalize_export_format(self.selected_export_format)
        if fmt_spec.pipeline_target != "rb3":
            self._preferred_ch_yarg_rhythm = bool(checked)
        self._update_platform_routing_readout()
        self._refresh_quick_dials_summary()

    def _on_bass_mode_changed(self, _index: int) -> None:
        self._update_platform_routing_readout()
        self._refresh_quick_dials_summary()

    def _on_ensemble_mode_toggled(self, checked: bool) -> None:
        self._sfx.play("button_blip")
        if checked:
            if not self._group_play_drums_cb.isChecked():
                self._gp_drums_auto_enabled_by_ensemble = True
                self._group_play_drums_cb.blockSignals(True)
                self._group_play_drums_cb.setChecked(True)
                self._group_play_drums_cb.blockSignals(False)
            else:
                self._gp_drums_auto_enabled_by_ensemble = False
        elif self._gp_drums_auto_enabled_by_ensemble:
            self._gp_drums_auto_enabled_by_ensemble = False
            self._group_play_drums_cb.blockSignals(True)
            self._group_play_drums_cb.setChecked(False)
            self._group_play_drums_cb.blockSignals(False)
        self._update_platform_routing_readout()
        self._refresh_quick_dials_summary()

    def _on_group_play_drums_toggled(self, checked: bool) -> None:
        self._sfx.play("button_blip")
        self._gp_drums_auto_enabled_by_ensemble = False
        if checked and "drums" in self._inst_checks and not self._inst_checks["drums"].isChecked():
            self._inst_checks["drums"].blockSignals(True)
            self._inst_checks["drums"].setChecked(True)
            self._inst_checks["drums"].blockSignals(False)
            self._sync_inst_tile_styles()
        self._update_platform_routing_readout()
        self._refresh_quick_dials_summary()

    def _sync_platform_routing_controls(self) -> None:
        fmt_spec = normalize_export_format(self.selected_export_format)
        is_rb3 = fmt_spec.pipeline_target == "rb3"
        has_guitar = self._inst_checks["guitar"].isChecked()
        self._rhythm_track_cb.blockSignals(True)
        if is_rb3:
            self._rhythm_track_cb.setChecked(False)
            self._rhythm_track_cb.setEnabled(False)
            self._rhythm_track_cb.setToolTip(
                "Rock Band 3 / Magma does not support PART RHYTHM — uses Combined Bass instead."
            )
        else:
            self._rhythm_track_cb.setEnabled(has_guitar)
            self._rhythm_track_cb.setChecked(bool(self._preferred_ch_yarg_rhythm and has_guitar))
            self._rhythm_track_cb.setToolTip(
                "Auto-detects dual guitars and charts Rhythm Guitar (PART RHYTHM) alongside Lead Guitar + Authentic Bass (auto-skips single-guitar tracks)."
            )
        self._rhythm_track_cb.blockSignals(False)
        self._update_platform_routing_readout()

    def _update_platform_routing_readout(self) -> None:
        selected = tuple(k for k in INSTRUMENT_KEYS if self._inst_checks[k].isChecked())
        fmt_spec = normalize_export_format(self.selected_export_format)
        is_rb3 = fmt_spec.pipeline_target == "rb3"
        req_rhy = False if is_rb3 else bool(self._rhythm_track_cb.isChecked())
        req_bm = str(self._bass_mode_combo.currentData() or "platform")
        eff_rhy, eff_bm = resolve_platform_guitar_bass_routing(
            export_format=self.selected_export_format,
            instruments=selected,
            rhythm_track=req_rhy,
            bass_companion_mode=req_bm,
        )
        if "guitar" not in selected and "bass" not in selected:
            self._platform_routing_lbl.setStyleSheet(f"color: {Colors.TEXT_MUTED}; font-size: 16px;")
            self._platform_routing_lbl.setText("Guitar & Bass Routing: Disabled in Step 3")
            return

        parts_txt: list[str] = []
        if "guitar" in selected:
            if eff_rhy:
                parts_txt.append("Lead + Rhythm Guitar (PART RHYTHM)")
            else:
                parts_txt.append("Lead Guitar")
        if "bass" in selected:
            if eff_bm == "off":
                parts_txt.append("Authentic Bass")
            elif eff_bm == "mid_only":
                parts_txt.append("Combined Bass (Mid-Song Companion)")
            else:
                parts_txt.append("Combined Bass (RB3 Long-Drought Companion)")
        color = Colors.ACCENT_GOLD if is_rb3 else Colors.ACCENT_CYAN
        self._platform_routing_lbl.setStyleSheet(f"color: {color}; font-size: 16px;")
        ens_badges: list[str] = []
        if self._ensemble_mode_cb.isChecked():
            ens_badges.append("Orchestral Ensemble")
        if self._group_play_drums_cb.isChecked():
            ens_badges.append("Group-Play Drums")
        ens_sfx = f"  |  {' + '.join(ens_badges)}" if ens_badges else ""
        self._platform_routing_lbl.setText(f"Guitar & Bass Routing: {' + '.join(parts_txt)}{ens_sfx}")

    def _on_source_changed(self, info: InputSourceInfo | None) -> None:
        self._clear_error_banner()
        self._source = info

        if info is None:
            if not self._custom_lyrics_override:
                self._lyrics_path = None
                self._refresh_lyrics_readout()
            self._stitch_panel.hide()
            self._stitch_options_box.hide()
            self._stitch_tracks_box.hide()
            self._stitch_enable_cb.setChecked(False)
            self._stitch_tracks_list.clear()
            self._dials_toggle_btn.show()
            if self._custom_output_root is not None:
                self._output_dir = self._custom_output_root
                self._output_path_label.setText(
                    f"{self._custom_output_root}  (+ <Song Name> [7BR])"
                )
                self._out_mode_hint.setText("LAST SAVE FOLDER — AUTO-CREATES SONG SUBFOLDER")
                self._reset_out_btn.show()
            else:
                self._restore_initial_output_root()
            self._action_stack.setCurrentIndex(0)
            self._update_rock_button_state()
            self._refresh_quality_tier_badge()
            return

        self._sfx.play("cart_load")
        if info.is_compiled_album:
            self._populate_stitch_fields(info)
            self._stitch_panel.show()
            self._stitch_enable_cb.hide()
            self._stitch_options_box.show()
            self._stitch_tracks_box.show()
            self._dials_toggle_btn.hide()
            self._dials_drawer.hide()
        elif info.is_batch:
            self._populate_stitch_fields(info)
            self._stitch_panel.show()
            self._stitch_enable_cb.show()
            self._stitch_tracks_box.hide()
            self._stitch_options_box.setVisible(self._stitch_enable_cb.isChecked())
            self._dials_toggle_btn.show()
        else:
            self._stitch_panel.hide()
            self._stitch_options_box.hide()
            self._stitch_tracks_box.hide()
            self._stitch_enable_cb.setChecked(False)
            self._dials_toggle_btn.show()

        if self._custom_output_root is not None:
            self._output_dir = self._resolve_source_output_dir(info, self._custom_output_root)
            self._output_path_label.setText(str(self._output_dir))
            self._out_mode_hint.setText(
                "STITCHED ALBUM OUTPUT FOLDER"
                if info.is_compiled_album
                else (
                    "ALBUM PARENT — SUBFOLDER PER TRACK"
                    if info.is_batch
                    else "AUTO-SUBFOLDER IN CUSTOM FOLDER"
                )
            )
            self._reset_out_btn.show()
        elif not self._custom_output_dir:
            self._output_dir = self._resolve_source_output_dir(info)
            self._output_path_label.setText(str(self._output_dir))
            if (
                self._settings.use_custom_default_output
                and self._settings.custom_default_output_dir
            ):
                self._out_mode_hint.setText("DEFAULT EXPORT FOLDER (FROM SETTINGS)")
            else:
                self._out_mode_hint.setText(
                    "STITCHED ALBUM OUTPUT (INSIDE ALBUM FOLDER)"
                    if info.is_compiled_album
                    else (
                        "ALBUM FOLDER — AUTO-CREATES SUBFOLDER PER TRACK"
                        if info.is_batch
                        else "AUTO-SUBFOLDER NEXT TO INPUT"
                    )
                )

        if not self._custom_lyrics_override:
            self._lyrics_path = info.detected_lyrics
            self._refresh_lyrics_readout()

        if info.is_stems and info.detected_stems:
            self._prev_source_was_stems = True
            for key in INSTRUMENT_KEYS:
                should_check = (key in info.detected_stems) or (
                    key == "drums" and self._group_play_drums_cb.isChecked()
                )
                self._inst_checks[key].blockSignals(True)
                self._inst_checks[key].setChecked(should_check)
                self._inst_checks[key].blockSignals(False)
            self._sync_inst_tile_styles()
        elif self._prev_source_was_stems and not info.is_compiled_album:
            self._prev_source_was_stems = False
            for key in INSTRUMENT_KEYS:
                self._inst_checks[key].blockSignals(True)
                self._inst_checks[key].setChecked(True)
                self._inst_checks[key].blockSignals(False)
            self._sync_inst_tile_styles()

        self._platform_routing_lbl.setVisible(not info.is_compiled_album)
        self._sync_platform_routing_controls()
        self._refresh_quick_dials_summary()
        self._refresh_quality_tier_badge()

        self._action_stack.setCurrentIndex(0)
        self._update_rock_button_state()

    def _browse_output_folder(self) -> None:
        last_dir = str(self._settings.last_output_dir or "").strip()
        default_custom = str(self._settings.custom_default_output_dir or "").strip()
        if self._custom_output_root is not None:
            start_dir = str(self._custom_output_root)
        elif last_dir and Path(last_dir).is_dir():
            start_dir = last_dir
        elif self._output_dir is not None:
            start_dir = str(self._output_dir.parent)
        elif default_custom and Path(default_custom).is_dir():
            start_dir = default_custom
        else:
            start_dir = ""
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
        if self._source is not None and self._source.is_batch:
            self._lyrics_lbl.setText(
                "Auto-detects per-track .lrc/.txt or fetches LRCLIB per song"
            )
            self._clear_lyrics_btn.hide()
        elif self._lyrics_path is not None and self._lyrics_path.is_file():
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
        self._sync_platform_routing_controls()
        self._refresh_quick_dials_summary()
        self._update_rock_button_state()

    def _refresh_quick_dials_summary(self) -> None:
        arrow = "▼" if self._dials_drawer.isVisible() else "▶"
        selected_keys = [k for k in INSTRUMENT_KEYS if self._inst_checks[k].isChecked()]
        selected = [INSTRUMENT_LABELS[k] for k in selected_keys]
        fmt_spec = normalize_export_format(self.selected_export_format)
        eff_rhy, eff_bm = resolve_platform_guitar_bass_routing(
            export_format=self.selected_export_format,
            instruments=selected_keys,
            rhythm_track=(False if fmt_spec.pipeline_target == "rb3" else bool(self._rhythm_track_cb.isChecked())),
            bass_companion_mode=str(self._bass_mode_combo.currentData() or "platform"),
        )
        if len(selected) == len(INSTRUMENT_KEYS):
            inst_summary = "ALL + RHYTHM" if eff_rhy else "ALL INSTRUMENTS"
        elif selected:
            labels_s = list(selected)
            if eff_rhy and "Guitar" in labels_s:
                gi = labels_s.index("Guitar")
                labels_s[gi : gi + 1] = ["Lead", "Rhythm"]
            inst_summary = ", ".join(s.upper() for s in labels_s)
        else:
            inst_summary = "NONE SELECTED"

        if "bass" in selected_keys:
            bass_tag = " · AUTH BASS" if eff_bm == "off" else " · COMBINED BASS"
        else:
            bass_tag = ""

        if self._auto_dial_cb.isChecked():
            diff_tag = "AUTO-DIAL"
        elif self._per_inst_toggle.isChecked():
            diff_tag = "PER-INSTRUMENT"
        else:
            diff_tag = f"DIFF {self._global_diff_slider.value()}/10"

        lyr_tag = f" · {self._lyrics_path.suffix.upper()}" if self._lyrics_path else ""
        ens_tag = (
            " · ENSEMBLE"
            if self._ensemble_mode_cb.isChecked()
            else (" · GROUP-PLAY DRUMS" if self._group_play_drums_cb.isChecked() else "")
        )
        self._dials_toggle_btn.setText(
            f"{arrow} STEP 3: QUICK DIALS (OPTIONAL)  —  {inst_summary}{bass_tag}{ens_tag} · {diff_tag}{lyr_tag}"
        )

    def _update_rock_button_state(self) -> None:
        selected_count = sum(1 for cb in self._inst_checks.values() if cb.isChecked())
        fmt_spec = normalize_export_format(self.selected_export_format)
        if self._source is not None and self._source.is_compiled_album:
            n_tracks = self._stitch_tracks_list.count()
            self._rock_btn.setText("★  STITCH FULL ALBUM!  ★")
            if n_tracks < 2:
                self._rock_btn.setEnabled(False)
                self._ready_hint.setText(
                    "Add at least 2 charted song packages above to stitch a continuous album."
                )
            else:
                self._rock_btn.setEnabled(True)
                self._ready_hint.setText(
                    f"Ready to stitch {n_tracks} charted tracks into continuous album -> {fmt_spec.short_label}!"
                )
            return

        self._rock_btn.setText("★  ROCK!  ★")
        if self._source is None:
            self._rock_btn.setEnabled(False)
            self._ready_hint.setText(
                "Drop a song, stems folder, or charted album in Step 1 to power up the ROCK! button."
            )
        elif selected_count == 0:
            self._rock_btn.setEnabled(False)
            self._ready_hint.setText(
                "Select at least one instrument inside Step 3 (Quick Dials) to start charting."
            )
        else:
            self._rock_btn.setEnabled(True)
            use_remote = bool(
                self._settings.use_cloud_stem_endpoint
                and str(self._settings.cloud_stem_endpoint_url or "").strip()
            )
            if self._source.is_batch:
                all_stems = all(it.is_stems for it in self._source.batch_items)
                any_stems = any(it.is_stems for it in self._source.batch_items)
                if all_stems:
                    mode_str = "stems"
                elif any_stems:
                    mode_str = "mixed stems & full mixes"
                elif use_remote:
                    mode_str = "full mixes · Remote GPU Stemmer"
                else:
                    mode_str = "full mixes · Local Offline"
                stitch_suffix = (
                    " + continuous full album stitch"
                    if self._stitch_enable_cb.isChecked()
                    else ""
                )
                self._ready_hint.setText(
                    f"Ready to chart {self._source.track_count} tracks from '{self._source.display_name}' ({mode_str}) -> {fmt_spec.short_label}{stitch_suffix}!"
                )
            else:
                if self._source.is_stems:
                    mode_str = "stems pack"
                elif use_remote:
                    mode_str = "full mix · Remote GPU Stemmer"
                else:
                    mode_str = "full mix · Local Offline"
                self._ready_hint.setText(
                    f"Ready to chart '{self._source.display_name}' ({mode_str}) -> {fmt_spec.short_label}!"
                )

    def _set_controls_locked(self, locked: bool) -> None:
        self._drop_zone.set_interactive(not locked)
        self._change_out_btn.setEnabled(not locked)
        self._reset_out_btn.setEnabled(not locked)
        self._format_combo.setEnabled(not locked)
        self._stitch_panel.setEnabled(not locked)
        self._dials_drawer.setEnabled(not locked)

    def _start_charting(self) -> None:
        if self._source is None or self.is_running:
            return

        if self._source.is_compiled_album:
            stitch_cfg = self.build_stitch_config()
            if stitch_cfg is None:
                self._show_error_banner(
                    "Need at least 2 charted song packages to stitch a continuous album."
                )
                return
            self._clear_error_banner()
            self._sfx.play("press_start")
            self._set_controls_locked(True)
            self._processing_stage.start_stage()
            self._action_stack.setCurrentIndex(1)
            worker = ChartWorker(
                self._engine,
                stitch_config=stitch_cfg,
                stitch_only=True,
                parent=None,
            )
        else:
            configs = self.build_job_configs()
            if not configs:
                return
            stitch_cfg = (
                self.build_stitch_config()
                if (self._source.is_batch and self._stitch_enable_cb.isChecked())
                else None
            )
            self._clear_error_banner()
            self._sfx.play("press_start")
            self._set_controls_locked(True)
            self._processing_stage.start_stage()
            self._action_stack.setCurrentIndex(1)
            worker = ChartWorker(
                self._engine,
                configs,
                batch_output_dir=self._output_dir,
                stitch_config=stitch_cfg,
                parent=None,
            )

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
        if (
            result.stitched_output_dir is not None
            and result.stitched_output_dir != result.output_dir
        ):
            self._clear_path_lbl.setText(
                f"{result.output_dir}\nStitched Album: {result.stitched_output_dir}"
            )
        else:
            self._clear_path_lbl.setText(str(result.output_dir))
        is_rb3_export = str(result.export_format or "").strip().lower().startswith("rb3")
        if result.failed_tracks:
            self._clear_badge.setText("⚠ BATCH FINISHED WITH ERRORS")
            self._clear_badge.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
            err_lines = [f"[!] {t_name}: {t_err}" for t_name, t_err in result.failed_tracks]
            self._clear_errors_box.setPlainText("\n".join(err_lines))
            self._clear_errors_box.show()
        elif is_rb3_export and not result.carv_passed:
            self._clear_badge.setText("⚠ RB3 DRAFT — CARV CHECK WARNING")
            self._clear_badge.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
            audit_hint = (
                f"CARV compliance reported an issue. Inspect {result.audit_report_path} before compiling in Magma."
                if result.audit_report_path is not None
                else "CARV compliance reported an issue. Inspect audit_report.txt before compiling in Magma."
            )
            self._clear_errors_box.setPlainText(audit_hint)
            self._clear_errors_box.show()
        else:
            self._clear_badge.setText("★ STAGE CLEAR! ★")
            self._clear_badge.setStyleSheet("")
            self._clear_errors_box.clear()
            self._clear_errors_box.hide()
        has_notes = result.charter_notes_path is not None and result.charter_notes_path.is_file()
        self._open_notes_btn.setVisible(has_notes)
        can_stitch_after_batch = bool(
            self._source is not None
            and self._source.is_batch
            and result.stitched_output_dir is None
            and result.succeeded_count >= 2
        )
        self._stitch_now_btn.setVisible(can_stitch_after_batch)
        self._action_stack.setCurrentIndex(2)
        self._sfx.play("stage_clear")
        if self._settings.auto_open_output_on_complete:
            self._open_output_folder()

    def _load_last_batch_for_stitching(self) -> None:
        if self._last_result is None:
            return
        batch_dir = self._last_result.output_dir
        self._sfx.play("button_blip")
        self._custom_lyrics_override = False
        self._lyrics_path = None
        if not self.load_audio_path(batch_dir):
            return
        self._action_stack.setCurrentIndex(0)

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
