"""Forgiving drag-and-drop SNES Cartridge Slot widget for full mixes or stem folders."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDragLeaveEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...backend.cloud_stem_client import COLAB_STEMMER_GITHUB_URL
from ...runtime.paths import (
    INSTRUMENT_KEYS,
    INSTRUMENT_LABELS,
    InputSourceInfo,
    asset_path,
    inspect_input_path,
    inspect_input_paths,
)
from ..theme import Colors

_FRET_TAG_COLORS: dict[str, str] = {
    "guitar": Colors.ACCENT_GREEN,
    "bass": Colors.ACCENT_RED,
    "drums": Colors.ACCENT_GOLD,
    "keys": Colors.ACCENT_CYAN,
    "vocals": Colors.ACCENT_ORANGE,
}


class CartridgeDropZone(QFrame):
    """Drag-and-drop audio bay accepting a full mix file or pre-split stems folder."""

    source_changed = Signal(object)  # InputSourceInfo | None
    error_occurred = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("CartridgeDropZone")
        self.setProperty("dropState", "empty")
        self.setAcceptDrops(True)
        self.setMinimumHeight(132)

        self._source: InputSourceInfo | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        # Top row: Cartridge pixel icon + status copy
        top_row = QHBoxLayout()
        top_row.setSpacing(14)

        self._icon_label = QLabel()
        self._icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon_label.setFixedSize(84, 62)
        sprite = asset_path("sprites", "cartridge_slot.png")
        if sprite.is_file():
            self._icon_label.setPixmap(
                QPixmap(str(sprite)).scaled(
                    81,
                    60,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            )
        top_row.addWidget(self._icon_label)

        text_col = QVBoxLayout()
        text_col.setSpacing(4)

        self._mode_badge = QLabel("INSERT AUDIO CARTRIDGE")
        self._mode_badge.setProperty("role", "sectionTitle")
        text_col.addWidget(self._mode_badge)

        self._headline_label = QLabel(
            "Drag & drop song(s) (.mp3, .wav, .ogg, .flac, .m4a), an album folder, stems folder, Colab .zip, or charted album to stitch"
        )
        self._headline_label.setProperty("role", "bodyLarge")
        self._headline_label.setWordWrap(True)
        text_col.addWidget(self._headline_label)

        self._sub_label = QLabel(
            "100% local DSP processing — files stay strictly on your machine."
        )
        self._sub_label.setProperty("role", "muted")
        self._sub_label.setWordWrap(True)
        text_col.addWidget(self._sub_label)

        # Dynamic stem fret badges container (visible when stems folder loaded)
        self._stems_bar = QWidget()
        self._stems_layout = QHBoxLayout(self._stems_bar)
        self._stems_layout.setContentsMargins(0, 4, 0, 0)
        self._stems_layout.setSpacing(6)
        self._stems_layout.addStretch(1)
        self._stems_bar.hide()
        text_col.addWidget(self._stems_bar)

        top_row.addLayout(text_col, stretch=1)
        root.addLayout(top_row)

        # Action button row
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self._browse_file_btn = QPushButton("BROWSE AUDIO FILE(S)")
        self._browse_file_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._browse_file_btn.clicked.connect(self._browse_file)
        btn_row.addWidget(self._browse_file_btn)

        self._browse_folder_btn = QPushButton("BROWSE FOLDER (ALBUM / STEMS)")
        self._browse_folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._browse_folder_btn.clicked.connect(self._browse_folder)
        btn_row.addWidget(self._browse_folder_btn)

        self._stitch_album_btn = QPushButton("STITCH CHARTED ALBUM")
        self._stitch_album_btn.setProperty("btnVariant", "compact")
        self._stitch_album_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stitch_album_btn.setToolTip(
            "Select a folder containing 2+ already-charted song packages (or .sng files) to stitch into one continuous gapless album."
        )
        self._stitch_album_btn.clicked.connect(self._browse_stitch_album)
        btn_row.addWidget(self._stitch_album_btn)

        self._colab_btn = QPushButton("FREE COLAB GPU STEMMER")
        self._colab_btn.setProperty("btnVariant", "compact")
        self._colab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._colab_btn.setToolTip(
            "No gaming GPU? Open our free Google Colab T4 GPU notebook in your browser to split "
            "6 lossless stems in ~45s ($0, no credit card), then drop the downloaded .zip right here!"
        )
        self._colab_btn.clicked.connect(self._open_colab_stemmer)
        btn_row.addWidget(self._colab_btn)

        btn_row.addStretch(1)

        self._eject_btn = QPushButton("EJECT")
        self._eject_btn.setProperty("btnVariant", "danger")
        self._eject_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._eject_btn.clicked.connect(self.clear_source)
        self._eject_btn.hide()
        btn_row.addWidget(self._eject_btn)

        root.addLayout(btn_row)

    @property
    def source(self) -> InputSourceInfo | None:
        return self._source

    def set_interactive(self, enabled: bool) -> None:
        """Disable drop/browse actions while a charting job is actively running."""
        self.setAcceptDrops(enabled)
        self._browse_file_btn.setEnabled(enabled)
        self._browse_folder_btn.setEnabled(enabled)
        self._stitch_album_btn.setEnabled(enabled)
        self._colab_btn.setEnabled(enabled)
        self._eject_btn.setEnabled(enabled)

    def _set_drop_state(self, state: str) -> None:
        self.setProperty("dropState", state)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def load_path(self, raw_path: str | Path) -> bool:
        """Validate and lock a file, stems folder, or album folder into the cartridge slot."""
        try:
            info = inspect_input_path(raw_path)
        except ValueError as exc:
            self.error_occurred.emit(str(exc))
            return False
        self._apply_loaded_source(info)
        return True

    def load_paths(self, raw_paths: Sequence[str | Path]) -> bool:
        """Validate and lock one or more files/folders into the cartridge slot."""
        try:
            info = inspect_input_paths(raw_paths)
        except ValueError as exc:
            self.error_occurred.emit(str(exc))
            return False
        self._apply_loaded_source(info)
        return True

    def _apply_loaded_source(self, info: InputSourceInfo) -> None:
        self._source = info
        self._set_drop_state("loaded")
        self._eject_btn.show()

        if info.is_compiled_album:
            self._mode_badge.setText(
                f"CHARTED ALBUM LOADED ({info.track_count} TRACKS — STITCH MODE)"
            )
            self._mode_badge.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
            self._headline_label.setText(f"Ready to Stitch: {info.display_name}")
            preview_names = [it.display_name for it in info.batch_items[:3]]
            preview = ", ".join(preview_names)
            if info.track_count > 3:
                preview += f" (+{info.track_count - 3} more)"
            self._sub_label.setText(f"{info.path}  ·  {preview}")
            self._rebuild_compiled_album_pills(info)
            self._stems_bar.show()
        elif info.is_batch:
            self._mode_badge.setText(
                f"ALBUM / BATCH CARTRIDGE LOADED ({info.track_count} TRACKS)"
            )
            self._mode_badge.setStyleSheet(f"color: {Colors.ACCENT_CYAN};")
            self._headline_label.setText(f"Album / Batch: {info.display_name}")
            preview_names = [it.display_name for it in info.batch_items[:3]]
            preview = ", ".join(preview_names)
            if info.track_count > 3:
                preview += f" (+{info.track_count - 3} more)"
            self._sub_label.setText(f"{info.path}  ·  {preview}")
            self._rebuild_batch_pills(info)
            self._stems_bar.show()
        elif info.is_stems:
            self._mode_badge.setText(
                f"STEMS CARTRIDGE LOADED ({info.audio_file_count} AUDIO FILES)"
            )
            self._mode_badge.setStyleSheet(f"color: {Colors.ACCENT_GREEN};")
            self._headline_label.setText(f"Folder: {info.display_name}")
            self._sub_label.setText(str(info.path))
            self._rebuild_stem_pills(info)
            self._stems_bar.show()
        else:
            self._mode_badge.setText("FULL MIX CARTRIDGE LOADED")
            self._mode_badge.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
            self._headline_label.setText(info.display_name)
            self._sub_label.setText(str(info.path))
            self._stems_bar.hide()

        self.source_changed.emit(info)

    def clear_source(self) -> None:
        """Eject the current cartridge and return the slot to its idle state."""
        self._source = None
        self._set_drop_state("empty")
        self._mode_badge.setText("INSERT AUDIO CARTRIDGE")
        self._mode_badge.setStyleSheet("")
        self._headline_label.setText(
            "Drag & drop song(s) (.mp3, .wav, .ogg, .flac, .m4a), an album folder, stems folder, Colab .zip, or charted album to stitch"
        )
        self._sub_label.setText("100% local DSP processing — files stay strictly on your machine.")
        self._stems_bar.hide()
        self._eject_btn.hide()
        self.source_changed.emit(None)

    def _rebuild_compiled_album_pills(self, info: InputSourceInfo) -> None:
        while self._stems_layout.count():
            item = self._stems_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        queue_pill = QLabel(f"[STITCH QUEUE: {info.track_count} CHARTED SONGS]")
        queue_pill.setStyleSheet(
            f"color: {Colors.ACCENT_GOLD}; background-color: #0b0b12; "
            f"border: 2px solid {Colors.ACCENT_GOLD}; padding: 1px 7px; font-size: 16px;"
        )
        self._stems_layout.addWidget(queue_pill)

        gapless_pill = QLabel("[GAPLESS FULL ALBUM]")
        gapless_pill.setStyleSheet(
            f"color: {Colors.ACCENT_GREEN}; background-color: #0b0b12; "
            f"border: 2px solid {Colors.ACCENT_GREEN}; padding: 1px 7px; font-size: 16px;"
        )
        self._stems_layout.addWidget(gapless_pill)

        self._stems_layout.addStretch(1)

    def _rebuild_batch_pills(self, info: InputSourceInfo) -> None:
        while self._stems_layout.count():
            item = self._stems_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        queue_pill = QLabel(f"[ALBUM QUEUE: {info.track_count} SONGS]")
        queue_pill.setStyleSheet(
            f"color: {Colors.ACCENT_CYAN}; background-color: #0b0b12; "
            f"border: 2px solid {Colors.ACCENT_CYAN}; padding: 1px 7px; font-size: 16px;"
        )
        self._stems_layout.addWidget(queue_pill)

        if any(it.is_stems for it in info.batch_items):
            stem_pill = QLabel("[+] PRE-SPLIT STEMS")
            stem_pill.setStyleSheet(
                f"color: {Colors.ACCENT_GREEN}; background-color: #0b0b12; "
                f"border: 2px solid {Colors.ACCENT_GREEN}; padding: 1px 7px; font-size: 16px;"
            )
            self._stems_layout.addWidget(stem_pill)

        self._stems_layout.addStretch(1)

    def _rebuild_stem_pills(self, info: InputSourceInfo) -> None:
        while self._stems_layout.count():
            item = self._stems_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for key in INSTRUMENT_KEYS:
            if key in info.detected_stems:
                color = _FRET_TAG_COLORS.get(key, Colors.ACCENT_CYAN)
                pill = QLabel(f"[+] {INSTRUMENT_LABELS[key].upper()}")
                pill.setStyleSheet(
                    f"color: {color}; background-color: #0b0b12; "
                    f"border: 2px solid {color}; padding: 1px 7px; font-size: 16px;"
                )
                self._stems_layout.addWidget(pill)

        if info.extra_audio_files:
            extra = QLabel(f"+{len(info.extra_audio_files)} OTHER STEM(S)")
            extra.setStyleSheet(
                f"color: {Colors.TEXT_SECONDARY}; background-color: #0b0b12; "
                f"border: 2px solid {Colors.BORDER_MID}; padding: 2px 6px; font-size: 16px;"
            )
            self._stems_layout.addWidget(extra)

        self._stems_layout.addStretch(1)

    def _browse_file(self) -> None:
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Audio File(s) or Stem Pack(s) (.zip) for 7-Bit Rocker",
            "",
            "Audio & Stem Packs (*.mp3 *.wav *.ogg *.flac *.m4a *.zip);;All Files (*.*)",
        )
        if file_paths:
            self.load_paths(file_paths)

    def _open_colab_stemmer(self) -> None:
        QDesktopServices.openUrl(QUrl(COLAB_STEMMER_GITHUB_URL))

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Album Folder or Pre-Split Stems Folder",
            "",
        )
        if folder:
            self.load_path(folder)

    def _browse_stitch_album(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Charted Album Folder (Containing 2+ Charted Songs) to Stitch",
            "",
        )
        if folder:
            self.load_path(folder)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            urls = [u for u in event.mimeData().urls() if u.isLocalFile()]
            if urls:
                event.acceptProposedAction()
                self._set_drop_state("dragOver")
                return
        event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_drop_state("loaded" if self._source is not None else "empty")
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        urls = [u for u in event.mimeData().urls() if u.isLocalFile()]
        if urls:
            local_paths = [u.toLocalFile() for u in urls]
            if not self.load_paths(local_paths):
                self._set_drop_state("loaded" if self._source is not None else "empty")
            event.acceptProposedAction()
            return
        self._set_drop_state("loaded" if self._source is not None else "empty")
        event.ignore()
