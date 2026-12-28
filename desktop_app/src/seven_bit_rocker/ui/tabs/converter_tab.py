"""Tab 3: CONVERTER — Native retro SNES batch format converter (7-Bit Mixer)."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...backend.worker import retire_running_worker
from ...converter.formats.audio import find_ffmpeg
from ...converter.models import (
    AudioOutputMode,
    ConvertOptions,
    JobStatus,
    LoadedSong,
    OutputTarget,
    SourceFormat,
)
from ...converter.pipeline import convert_songs_sync, load_songs_from_paths
from ...runtime.settings import AppSettings
from ...runtime.sfx import SoundEffects
from ..theme import Colors

_SOURCE_BADGES: dict[SourceFormat, str] = {
    SourceFormat.RB3_CON: "RB3 CON",
    SourceFormat.CLONE_HERO_FOLDER: "CH/YARG DIR",
    SourceFormat.CLONE_HERO_ZIP: "ZIP",
    SourceFormat.YARG_SNG: "SNG",
}

_INST_SHORT: dict[str, str] = {
    "guitar": "G",
    "bass": "B",
    "drums": "D",
    "keys": "K",
    "vocals": "V",
    "rhythm": "R",
}


class ConverterWorker(QThread):
    """Background worker executing `convert_songs_sync` off the Qt UI thread."""

    progress_changed = Signal(int, int, str)
    completed = Signal(object)  # JobStatus
    failed = Signal(str)

    def __init__(
        self,
        songs: list[LoadedSong],
        options: ConvertOptions,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._songs = list(songs)
        self._options = options
        self._cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            job = convert_songs_sync(
                songs=self._songs,
                options=self._options,
                progress_cb=lambda done, total, label: self.progress_changed.emit(done, total, label),
                is_cancelled=self._cancel_event.is_set,
            )
            self.completed.emit(job)
        except Exception as exc:
            self.failed.emit(str(exc))


class ConverterTab(QWidget):
    """Offline drag-and-drop format converter for YARG, Clone Hero, .sng, and RB3 Single CON."""

    open_in_studio_requested = Signal(Path)

    def __init__(
        self,
        sfx: SoundEffects,
        settings: AppSettings | None = None,
        settings_path: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._sfx = sfx
        self._settings = settings or AppSettings()
        self._settings_path = settings_path
        self._songs: list[LoadedSong] = []
        self._worker: ConverterWorker | None = None
        self._last_job: JobStatus | None = None
        self._last_studio_dir: Path | None = None
        self._scratch_dir = Path(tempfile.mkdtemp(prefix="7br_conv_"))
        self._output_dir: Path = self._resolve_default_output_dir(self._settings)

        self.setAcceptDrops(True)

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

        # ==================== HEADER BANNER ====================
        hdr_card = QFrame()
        hdr_card.setProperty("panelStyle", "sunken")
        hl = QHBoxLayout(hdr_card)
        hl.setContentsMargins(14, 10, 14, 10)
        hl.setSpacing(10)

        h_col = QVBoxLayout()
        h_col.setSpacing(2)
        h_title = QLabel("FORMAT CONVERTER (7-BIT MIXER)")
        h_title.setProperty("role", "arcadeHeadline")
        h_col.addWidget(h_title)
        h_sub = QLabel(
            "Convert YARG, Clone Hero (.chart / .mid / .sng / .zip), and Rock Band 3 CON — 100% offline."
        )
        h_sub.setProperty("role", "muted")
        h_sub.setWordWrap(True)
        h_col.addWidget(h_sub)
        hl.addLayout(h_col, stretch=1)

        ffmpeg_ok = bool(find_ffmpeg())
        self._ffmpeg_badge = QLabel("FFMPEG READY" if ffmpeg_ok else "FFMPEG MISSING")
        if ffmpeg_ok:
            self._ffmpeg_badge.setStyleSheet(
                f"background-color: #0e2010; color: {Colors.ACCENT_GREEN}; "
                f"border: 2px solid {Colors.ACCENT_GREEN_DARK}; padding: 4px 10px; font-size: 16px;"
            )
        else:
            self._ffmpeg_badge.setStyleSheet(
                f"background-color: #2b0f16; color: {Colors.ACCENT_RED}; "
                f"border: 2px solid {Colors.ACCENT_RED_DARK}; padding: 4px 10px; font-size: 16px;"
            )
        hl.addWidget(self._ffmpeg_badge)
        layout.addWidget(hdr_card)

        # ==================== CARD 1: LOAD SONGS QUEUE ====================
        c1 = QFrame()
        c1.setProperty("panelStyle", "cartridge")
        c1_lay = QVBoxLayout(c1)
        c1_lay.setContentsMargins(16, 12, 16, 12)
        c1_lay.setSpacing(8)

        c1_hdr_row = QHBoxLayout()
        c1_hdr = QLabel("1. LOAD SONGS (DRAG & DROP OR BROWSE)")
        c1_hdr.setProperty("role", "sectionTitle")
        c1_hdr_row.addWidget(c1_hdr)
        c1_hdr_row.addStretch(1)
        self._queue_count_lbl = QLabel("0 QUEUED")
        self._queue_count_lbl.setProperty("role", "muted")
        c1_hdr_row.addWidget(self._queue_count_lbl)
        c1_lay.addLayout(c1_hdr_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._add_files_btn = QPushButton("ADD FILES...")
        self._add_files_btn.setProperty("btnVariant", "compact")
        self._add_files_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_files_btn.clicked.connect(self._browse_files)
        btn_row.addWidget(self._add_files_btn)

        self._add_folder_btn = QPushButton("ADD FOLDER...")
        self._add_folder_btn.setProperty("btnVariant", "compact")
        self._add_folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._add_folder_btn.clicked.connect(self._browse_folder)
        btn_row.addWidget(self._add_folder_btn)

        btn_row.addStretch(1)

        self._remove_btn = QPushButton("REMOVE SELECTED")
        self._remove_btn.setProperty("btnVariant", "compact")
        self._remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._remove_btn.clicked.connect(self._remove_selected)
        btn_row.addWidget(self._remove_btn)

        self._clear_btn = QPushButton("CLEAR QUEUE")
        self._clear_btn.setProperty("btnVariant", "compact")
        self._clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_btn.clicked.connect(self._clear_queue)
        btn_row.addWidget(self._clear_btn)
        c1_lay.addLayout(btn_row)

        self._queue_list = QListWidget()
        self._queue_list.setMinimumHeight(140)
        self._queue_list.setMaximumHeight(220)
        self._queue_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self._queue_list.setStyleSheet(
            f"background-color: {Colors.BG_SUNKEN}; border: 2px solid {Colors.BORDER_MID}; "
            f"padding: 4px; color: {Colors.TEXT_PRIMARY};"
        )
        c1_lay.addWidget(self._queue_list)

        drop_hint = QLabel(
            "Supports Clone Hero / YARG folders, .zip archives, .sng packages, and Rock Band 3 CON/LIVE files."
        )
        drop_hint.setProperty("role", "muted")
        drop_hint.setWordWrap(True)
        c1_lay.addWidget(drop_hint)

        self._error_banner = QLabel("")
        self._error_banner.setWordWrap(True)
        self._error_banner.setStyleSheet(
            f"background-color: #2b0f16; color: {Colors.ACCENT_RED}; "
            f"border: 2px solid {Colors.ACCENT_RED_DARK}; padding: 6px 10px;"
        )
        self._error_banner.hide()
        c1_lay.addWidget(self._error_banner)

        layout.addWidget(c1)

        # ==================== CARD 2: TARGET FORMAT & OUTPUT ====================
        c2 = QFrame()
        c2.setProperty("panelStyle", "cartridge")
        c2_lay = QVBoxLayout(c2)
        c2_lay.setContentsMargins(16, 12, 16, 12)
        c2_lay.setSpacing(10)

        c2_hdr = QLabel("2. TARGET FORMAT & OUTPUT")
        c2_hdr.setProperty("role", "sectionTitle")
        c2_lay.addWidget(c2_hdr)

        tgt_row = QHBoxLayout()
        tgt_row.setSpacing(10)
        tgt_lbl = QLabel("Output Format:")
        tgt_lbl.setProperty("role", "bodyLarge")
        tgt_row.addWidget(tgt_lbl)

        self._target_combo = QComboBox()
        self._target_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._target_combo.addItem("YARG — Song Folder (notes.mid + Audio)", OutputTarget.YARG_FOLDER.value)
        self._target_combo.addItem(
            "Clone Hero — Song Folder (notes.chart + notes.mid + Audio)",
            OutputTarget.CLONE_HERO.value,
        )
        self._target_combo.addItem(
            "Single-File .sng Package (YARG & Clone Hero v1.1+)",
            OutputTarget.SNG_PACKAGE.value,
        )
        self._target_combo.addItem(
            "Rock Band 3 — Single Song CON (Xbox 360 STFS)",
            OutputTarget.RB3_SINGLE.value,
        )
        self._target_combo.currentIndexChanged.connect(self._on_target_changed)
        tgt_row.addWidget(self._target_combo, stretch=1)
        c2_lay.addLayout(tgt_row)

        # Conditional Panel A: PC Audio Options (YARG / Clone Hero / .sng)
        self._pc_options_panel = QFrame()
        self._pc_options_panel.setProperty("panelStyle", "sunken")
        pc_lay = QVBoxLayout(self._pc_options_panel)
        pc_lay.setContentsMargins(12, 10, 12, 10)
        pc_lay.setSpacing(8)

        audio_row = QHBoxLayout()
        audio_row.setSpacing(10)
        audio_lbl = QLabel("Audio Export:")
        audio_row.addWidget(audio_lbl)
        self._audio_mode_combo = QComboBox()
        self._audio_mode_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._audio_mode_combo.addItem("Separated Stems (Default)", AudioOutputMode.STEMS.value)
        self._audio_mode_combo.addItem("Mixed Single Stereo (song.ogg)", AudioOutputMode.MIXED.value)
        audio_row.addWidget(self._audio_mode_combo, stretch=1)
        pc_lay.addLayout(audio_row)

        self._keep_chart_cb = QCheckBox("KEEP ORIGINAL NOTES.CHART IF PRESENT")
        self._keep_chart_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._keep_chart_cb.setChecked(True)
        pc_lay.addWidget(self._keep_chart_cb)
        c2_lay.addWidget(self._pc_options_panel)

        # Conditional Panel B: RB3 Retail Signing (KV.bin) Options
        self._rb3_options_panel = QFrame()
        self._rb3_options_panel.setProperty("panelStyle", "sunken")
        rb3_lay = QVBoxLayout(self._rb3_options_panel)
        rb3_lay.setContentsMargins(12, 10, 12, 10)
        rb3_lay.setSpacing(8)

        kv_hdr_row = QHBoxLayout()
        kv_title = QLabel("Retail Xbox 360 Signing (Optional KV.bin):")
        kv_hdr_row.addWidget(kv_title)
        kv_hdr_row.addStretch(1)
        self._kv_status_badge = QLabel("UNSIGNED — RESIGN IN NAUTILUS OR ADD KV.BIN")
        kv_hdr_row.addWidget(self._kv_status_badge)
        rb3_lay.addLayout(kv_hdr_row)

        kv_row = QHBoxLayout()
        kv_row.setSpacing(8)
        self._kv_path_edit = QLineEdit()
        self._kv_path_edit.setPlaceholderText("Optional path to decrypted Xbox 360 KV.bin")
        self._kv_path_edit.textChanged.connect(self._update_kv_badge)
        kv_row.addWidget(self._kv_path_edit, stretch=1)

        self._browse_kv_btn = QPushButton("BROWSE KV.BIN...")
        self._browse_kv_btn.setProperty("btnVariant", "compact")
        self._browse_kv_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._browse_kv_btn.clicked.connect(self._browse_kv_file)
        kv_row.addWidget(self._browse_kv_btn)
        rb3_lay.addLayout(kv_row)

        rb3_note = QLabel(
            "Note: Single-song CON files are exported here. For multi-song RB3 packs or USB drive "
            "transfers, use Nautilus / C3 CON Tools for now."
        )
        rb3_note.setProperty("role", "muted")
        rb3_note.setWordWrap(True)
        rb3_lay.addWidget(rb3_note)
        c2_lay.addWidget(self._rb3_options_panel)

        # Output Folder Row
        out_row = QHBoxLayout()
        out_row.setSpacing(10)
        out_lbl = QLabel("Output Folder:")
        out_row.addWidget(out_lbl)
        self._output_dir_edit = QLineEdit(str(self._output_dir))
        self._output_dir_edit.editingFinished.connect(self._sync_output_dir_from_edit)
        out_row.addWidget(self._output_dir_edit, stretch=1)

        self._browse_out_btn = QPushButton("BROWSE FOLDER")
        self._browse_out_btn.setProperty("btnVariant", "compact")
        self._browse_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._browse_out_btn.clicked.connect(self._browse_output_folder)
        out_row.addWidget(self._browse_out_btn)
        c2_lay.addLayout(out_row)

        layout.addWidget(c2)

        # ==================== CARD 3: RUN / PROGRESS / RESULTS ====================
        c3 = QFrame()
        c3.setProperty("panelStyle", "cartridge")
        c3_lay = QVBoxLayout(c3)
        c3_lay.setContentsMargins(16, 12, 16, 12)
        c3_lay.setSpacing(10)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self._convert_btn = QPushButton("CONVERT 0 SONGS")
        self._convert_btn.setProperty("btnVariant", "gold")
        self._convert_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._convert_btn.setEnabled(False)
        self._convert_btn.clicked.connect(self._start_conversion)
        action_row.addWidget(self._convert_btn, stretch=1)

        self._cancel_btn = QPushButton("CANCEL")
        self._cancel_btn.setProperty("btnVariant", "compact")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.clicked.connect(self._cancel_conversion)
        self._cancel_btn.hide()
        action_row.addWidget(self._cancel_btn)
        c3_lay.addLayout(action_row)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.hide()
        c3_lay.addWidget(self._progress_bar)

        self._status_lbl = QLabel("Queue songs above, pick a target format, and hit Convert.")
        self._status_lbl.setProperty("role", "muted")
        self._status_lbl.setWordWrap(True)
        c3_lay.addWidget(self._status_lbl)

        self._results_box = QListWidget()
        self._results_box.setMinimumHeight(80)
        self._results_box.setMaximumHeight(160)
        self._results_box.setStyleSheet(
            f"background-color: {Colors.BG_SUNKEN}; border: 2px solid {Colors.BORDER_MID}; "
            f"padding: 4px; color: {Colors.TEXT_PRIMARY};"
        )
        self._results_box.hide()
        c3_lay.addWidget(self._results_box)

        res_btn_row = QHBoxLayout()
        res_btn_row.setSpacing(8)
        self._open_out_btn = QPushButton("OPEN OUTPUT FOLDER")
        self._open_out_btn.setProperty("btnVariant", "compact")
        self._open_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_out_btn.setEnabled(False)
        self._open_out_btn.clicked.connect(self._open_output_folder)
        res_btn_row.addWidget(self._open_out_btn)

        self._open_studio_btn = QPushButton("OPEN IN CHART STUDIO")
        self._open_studio_btn.setProperty("btnVariant", "compact")
        self._open_studio_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_studio_btn.setEnabled(False)
        self._open_studio_btn.clicked.connect(self._on_open_in_studio)
        res_btn_row.addWidget(self._open_studio_btn)
        res_btn_row.addStretch(1)
        c3_lay.addLayout(res_btn_row)

        layout.addWidget(c3)
        layout.addStretch(1)

        self._update_kv_badge()
        self._on_target_changed()

    # -------------------- Public API --------------------

    @property
    def queued_songs(self) -> list[LoadedSong]:
        return list(self._songs)

    @property
    def selected_target(self) -> OutputTarget:
        raw = str(self._target_combo.currentData() or OutputTarget.YARG_FOLDER.value)
        return OutputTarget(raw)

    def set_target(self, target: OutputTarget | str) -> None:
        val = target.value if isinstance(target, OutputTarget) else str(target)
        idx = self._target_combo.findData(val)
        if idx >= 0:
            self._target_combo.setCurrentIndex(idx)

    def apply_settings(self, settings: AppSettings) -> None:
        self._settings = settings
        # Only update output dir if user hasn't manually changed it away from old default? Keep gentle.
        if not self._output_dir_edit.text().strip():
            self._output_dir = self._resolve_default_output_dir(settings)
            self._output_dir_edit.setText(str(self._output_dir))

    def add_paths(self, paths: Sequence[str | Path]) -> tuple[int, list[str]]:
        """Load songs from files or folders into the converter queue."""
        path_objs = [Path(p) for p in paths]
        loaded, errors = load_songs_from_paths(path_objs, scratch_root=self._scratch_dir)
        existing_keys = {(s.source.path.resolve(), s.metadata.shortname) for s in self._songs}
        added = 0
        for song in loaded:
            key = (song.source.path.resolve(), song.metadata.shortname)
            if key in existing_keys:
                continue
            existing_keys.add(key)
            self._songs.append(song)
            added += 1

        self._refresh_queue_ui()
        if errors:
            self._show_error("\n".join(errors))
        elif added > 0:
            self._clear_error()
        return added, errors

    def shutdown_worker(self) -> None:
        worker = self._worker
        if worker is not None:
            self._worker = None
            worker.request_cancel()
            for sig, slot in (
                (worker.progress_changed, self._on_progress),
                (worker.completed, self._on_completed),
                (worker.failed, self._on_failed),
                (worker.finished, self._on_worker_finished),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            retire_running_worker(worker, wait_ms=800)
        shutil.rmtree(self._scratch_dir, ignore_errors=True)

    # -------------------- Drag & Drop --------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        local_paths = [u.toLocalFile() for u in urls if u.isLocalFile() and u.toLocalFile()]
        if local_paths:
            self._sfx.play("cart_load")
            self.add_paths(local_paths)
            event.acceptProposedAction()
        else:
            event.ignore()

    # -------------------- Internal Helpers --------------------

    @staticmethod
    def _resolve_default_output_dir(settings: AppSettings) -> Path:
        if settings.use_custom_default_output and settings.custom_default_output_dir.strip():
            return Path(settings.custom_default_output_dir.strip())
        if settings.last_output_dir.strip():
            return Path(settings.last_output_dir.strip())
        return Path.home() / "Documents" / "7BR Converted"

    def _show_error(self, msg: str) -> None:
        self._error_banner.setText(msg)
        self._error_banner.show()

    def _clear_error(self) -> None:
        self._error_banner.clear()
        self._error_banner.hide()

    def _refresh_queue_ui(self) -> None:
        self._queue_list.clear()
        for song in self._songs:
            badge = _SOURCE_BADGES.get(song.source.format, "FILE")
            inst_tokens = " ".join(_INST_SHORT.get(i.lower(), i[:1].upper()) for i in song.instruments)
            inst_str = f"  ({inst_tokens})" if inst_tokens else ""
            warn_flag = "  [!]" if song.warnings else ""
            label = f"{song.metadata.artist} - {song.metadata.name}  [{badge}]{inst_str}{warn_flag}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, song.uid)
            tip_lines = [f"Source: {song.source.path}"]
            if song.warnings:
                tip_lines.append("Warnings:\n- " + "\n- ".join(song.warnings))
            item.setToolTip("\n".join(tip_lines))
            self._queue_list.addItem(item)

        n = len(self._songs)
        self._queue_count_lbl.setText(f"{n} QUEUED")
        self._update_convert_btn()

    def _update_convert_btn(self) -> None:
        n = len(self._songs)
        busy = self._worker is not None
        self._convert_btn.setEnabled(n > 0 and not busy)
        noun = "SONG" if n == 1 else "SONGS"
        target = self.selected_target
        if target == OutputTarget.RB3_SINGLE:
            self._convert_btn.setText(f"CONVERT {n} {noun} TO RB3 CON")
        elif target == OutputTarget.SNG_PACKAGE:
            self._convert_btn.setText(f"PACK {n} {noun} TO .SNG")
        elif target == OutputTarget.CLONE_HERO:
            self._convert_btn.setText(f"CONVERT {n} {noun} TO CLONE HERO")
        else:
            self._convert_btn.setText(f"CONVERT {n} {noun} TO YARG")

    def _on_target_changed(self, _index: int = 0) -> None:
        target = self.selected_target
        is_rb3 = target == OutputTarget.RB3_SINGLE
        self._pc_options_panel.setVisible(not is_rb3)
        self._rb3_options_panel.setVisible(is_rb3)
        self._keep_chart_cb.setVisible(target == OutputTarget.CLONE_HERO)
        self._update_convert_btn()

    def _update_kv_badge(self) -> None:
        raw = self._kv_path_edit.text().strip()
        if raw and Path(raw).is_file():
            self._kv_status_badge.setText("KV.BIN READY — SIGNED FOR RETAIL XBOX 360")
            self._kv_status_badge.setStyleSheet(
                f"background-color: #0e2010; color: {Colors.ACCENT_GREEN}; "
                f"border: 2px solid {Colors.ACCENT_GREEN_DARK}; padding: 2px 8px; font-size: 15px;"
            )
        else:
            self._kv_status_badge.setText("UNSIGNED — RESIGN IN NAUTILUS OR ADD KV.BIN")
            self._kv_status_badge.setStyleSheet(
                f"background-color: #2b2206; color: {Colors.ACCENT_GOLD}; "
                f"border: 2px solid {Colors.ACCENT_GOLD_DARK}; padding: 2px 8px; font-size: 15px;"
            )

    def _sync_output_dir_from_edit(self) -> None:
        raw = self._output_dir_edit.text().strip()
        if raw:
            self._output_dir = Path(raw)

    # -------------------- Browsing & Queue Actions --------------------

    def _browse_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Song Archives or RB3 CON Files",
            "",
            "Rhythm Game Files (*.sng *.zip *.*);;All Files (*)",
        )
        if files:
            self._sfx.play("cart_load")
            self.add_paths(files)

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Song Folder (or Parent Folder)")
        if folder:
            self._sfx.play("cart_load")
            self.add_paths([folder])

    def _browse_kv_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Xbox 360 KV.bin",
            "",
            "KV Binary (*.bin);;All Files (*)",
        )
        if path:
            self._kv_path_edit.setText(path)

    def _browse_output_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder",
            str(self._output_dir),
        )
        if folder:
            self._output_dir = Path(folder)
            self._output_dir_edit.setText(folder)

    def _remove_selected(self) -> None:
        uids = {
            item.data(Qt.ItemDataRole.UserRole)
            for item in self._queue_list.selectedItems()
        }
        if not uids:
            return
        self._songs = [s for s in self._songs if s.uid not in uids]
        self._refresh_queue_ui()

    def _clear_queue(self) -> None:
        self._songs.clear()
        self._clear_error()
        self._refresh_queue_ui()

    # -------------------- Conversion Lifecycle --------------------

    def _build_options(self) -> ConvertOptions:
        self._sync_output_dir_from_edit()
        kv_raw = self._kv_path_edit.text().strip()
        kv_path = Path(kv_raw) if (kv_raw and Path(kv_raw).is_file()) else None
        audio_mode = AudioOutputMode(str(self._audio_mode_combo.currentData() or "stems"))
        return ConvertOptions(
            output_dir=self._output_dir,
            target=self.selected_target,
            audio_mode=audio_mode,
            keep_chart_if_present=self._keep_chart_cb.isChecked(),
            kv_path=kv_path,
            overwrite=True,
        )

    def _set_running_ui(self, running: bool) -> None:
        for w in (
            self._add_files_btn,
            self._add_folder_btn,
            self._remove_btn,
            self._clear_btn,
            self._target_combo,
            self._audio_mode_combo,
            self._keep_chart_cb,
            self._kv_path_edit,
            self._browse_kv_btn,
            self._output_dir_edit,
            self._browse_out_btn,
        ):
            w.setEnabled(not running)
        self._cancel_btn.setVisible(running)
        self._progress_bar.setVisible(running)
        self._update_convert_btn()

    def _start_conversion(self) -> None:
        if not self._songs or self._worker is not None:
            return
        self._sfx.play("press_start")
        self._clear_error()
        self._results_box.clear()
        self._results_box.hide()
        self._open_studio_btn.setEnabled(False)
        self._last_studio_dir = None

        options = self._build_options()
        self._progress_bar.setValue(0)
        self._status_lbl.setText(f"Starting conversion of {len(self._songs)} song(s)...")

        worker = ConverterWorker(self._songs, options, parent=self)
        worker.progress_changed.connect(self._on_progress)
        worker.completed.connect(self._on_completed)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_running_ui(True)
        worker.start()

    def _cancel_conversion(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self._status_lbl.setText("Cancelling after current song...")

    def _on_progress(self, done: int, total: int, label: str) -> None:
        pct = int(round((done / max(1, total)) * 100.0))
        self._progress_bar.setValue(pct)
        self._status_lbl.setText(f"[{done}/{total}] Converting: {label}")

    def _on_completed(self, job: JobStatus) -> None:
        self._last_job = job
        self._progress_bar.setValue(100 if job.status == "completed" else self._progress_bar.value())
        self._status_lbl.setText(job.message or f"Status: {job.status}")
        self._results_box.clear()
        studio_candidate: Path | None = None
        for res in job.results:
            mark = "[OK]" if res.success else "[ERR]"
            detail = res.output_path if res.success else res.message
            self._results_box.addItem(f"{mark} {res.song_name} -> {detail}")
            if res.success and res.output_path and studio_candidate is None:
                p = Path(res.output_path)
                if p.is_dir():
                    studio_candidate = p
        self._results_box.show()
        self._open_out_btn.setEnabled(Path(job.output_dir).is_dir())
        self._last_studio_dir = studio_candidate
        self._open_studio_btn.setEnabled(studio_candidate is not None)
        if job.status == "completed":
            self._sfx.play("stage_clear")

    def _on_failed(self, err: str) -> None:
        self._show_error(f"Conversion error: {err}")
        self._status_lbl.setText("Conversion failed.")

    def _on_worker_finished(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        self._set_running_ui(False)

    def _open_output_folder(self) -> None:
        target = Path(self._last_job.output_dir) if self._last_job else self._output_dir
        if target.is_dir():
            if sys.platform == "win32":
                os.startfile(str(target))  # type: ignore[attr-defined]
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _on_open_in_studio(self) -> None:
        if self._last_studio_dir is not None and self._last_studio_dir.is_dir():
            self.open_in_studio_requested.emit(self._last_studio_dir)
