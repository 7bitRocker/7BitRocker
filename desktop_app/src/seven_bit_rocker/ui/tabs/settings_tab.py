"""Tab 4: SETTINGS — Local retro preferences for startup, audio, export format & cache."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ...backend.cloud_stem_client import (
    COLAB_STEMMER_GITHUB_URL,
    REMOTE_STEM_MODELS,
    local_cloud_setup_guide_path,
    probe_remote_stem_endpoint,
)
from ...backend.exporters import EXPORT_FORMATS, normalize_export_format
from ...backend.worker import UpdateCheckWorker, UpdateInfo, retire_running_worker
from ...runtime.paths import local_appdata_root
from ...runtime.settings import AppSettings
from ...runtime.sfx import SoundEffects
from ...version import ENGINE_VERSION
from ..theme import Colors


class _RemoteEndpointProbeWorker(QThread):
    """Background health check for the user's BYO Modal / LAN GPU endpoint."""

    succeeded = Signal(dict)
    failed = Signal(str)

    def __init__(self, endpoint_url: str, auth_token: str, model_key: str = "", parent=None) -> None:
        super().__init__(parent)
        self._url = endpoint_url
        self._token = auth_token
        self._model = model_key

    def run(self) -> None:
        try:
            info = probe_remote_stem_endpoint(self._url, self._token, timeout=35.0, model_key=self._model)
            self.succeeded.emit(info)
        except Exception as exc:
            self.failed.emit(str(exc))


class SettingsTab(QWidget):
    """Retro SNES options panel persisted locally with live UI synchronization."""

    settings_changed = Signal(object)  # AppSettings
    update_discovered = Signal(object)  # UpdateInfo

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
        self._probe_worker: _RemoteEndpointProbeWorker | None = None
        self._manual_update_worker: UpdateCheckWorker | None = None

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

        updates_row = QHBoxLayout()
        updates_row.setSpacing(10)
        self._updates_cb = QCheckBox(
            "CHECK GITHUB FOR NEW RELEASES ON LAUNCH (2s TIMEOUT, SILENT OFFLINE)"
        )
        self._updates_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._updates_cb.toggled.connect(self._on_control_changed)
        updates_row.addWidget(self._updates_cb, stretch=1)

        self._check_updates_now_btn = QPushButton("CHECK NOW")
        self._check_updates_now_btn.setProperty("btnVariant", "compact")
        self._check_updates_now_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._check_updates_now_btn.clicked.connect(self._check_for_updates_now)
        updates_row.addWidget(self._check_updates_now_btn)
        s1_lay.addLayout(updates_row)

        self._update_status_lbl = QLabel("")
        self._update_status_lbl.setProperty("role", "muted")
        self._update_status_lbl.setWordWrap(True)
        self._update_status_lbl.hide()
        s1_lay.addWidget(self._update_status_lbl)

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

        stem_row = QHBoxLayout()
        stem_row.setSpacing(12)
        stem_lbl = QLabel("Local Stem Separator:")
        stem_lbl.setProperty("role", "bodyLarge")
        stem_row.addWidget(stem_lbl)

        self._local_stem_combo = QComboBox()
        self._local_stem_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._local_stem_combo.addItem(
            "Hardware-Smart Auto (GPU: Tier 2 BS-Roformer · CPU: Tier 1 HTDemucs 6s ~3–5 min)",
            "auto",
        )
        self._local_stem_combo.addItem(
            "Tier 2: Always BS-Roformer-SW (Best 6-Stem Isolation — GPU Recommended)",
            "roformer",
        )
        self._local_stem_combo.addItem(
            "Tier 1: Always HTDemucs 6-Stem (Fastest Local CPU — ~3–5 min/song)",
            "6s",
        )
        self._local_stem_combo.currentIndexChanged.connect(self._on_control_changed)
        stem_row.addWidget(self._local_stem_combo, stretch=1)
        s2_lay.addLayout(stem_row)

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

        self._default_ch_yarg_rhythm_cb = QCheckBox(
            "DEFAULT TO LEAD + RHYTHM GUITAR (PART RHYTHM) + AUTHENTIC BASS FOR YARG / CLONE HERO (RB3 USES COMBINED BASS)"
        )
        self._default_ch_yarg_rhythm_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._default_ch_yarg_rhythm_cb.toggled.connect(self._on_control_changed)
        s2_lay.addWidget(self._default_ch_yarg_rhythm_cb)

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

        # ==================== SECTION 2B: OPT-IN CLOUD & REMOTE GPU STEMMER ====================
        s_cloud = QFrame()
        s_cloud.setProperty("panelStyle", "cartridge")
        sc_lay = QVBoxLayout(s_cloud)
        sc_lay.setContentsMargins(16, 12, 16, 12)
        sc_lay.setSpacing(8)

        sc_hdr = QLabel("CLOUD & REMOTE GPU STEMMER (STRICTLY OPT-IN)")
        sc_hdr.setProperty("role", "sectionTitle")
        sc_lay.addWidget(sc_hdr)

        sc_note = QLabel(
            "Tier 1 (Local CPU HTDemucs 6s): ~4–6.5 min/song on a Ryzen 7 8745HS laptop. "
            "Tier 2 (BS-Roformer-SW 6-Stem): ~1.5–2.5 min total on free Colab T4 / Modal L4. "
            "Tier 3 (Meta DeFormer 12-Stem — needs 23+ GB VRAM + bf16 A100/H100; avoid 16 GB T4 which takes ~25–30+ min/song): "
            "~2.5–4.5 min on Modal H100 / ~4–6.5 min on Colab A100. "
            "Real multitrack stems or cached re-charts skip separation (~1–1.5 min/song)."
        )
        sc_note.setProperty("role", "muted")
        sc_note.setWordWrap(True)
        sc_lay.addWidget(sc_note)

        self._cloud_enable_cb = QCheckBox(
            "USE CUSTOM REMOTE GPU STEM ENDPOINT (MODAL / RUNPOD / VAST.AI / DOCKER / LAN)"
        )
        self._cloud_enable_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cloud_enable_cb.toggled.connect(self._on_control_changed)
        sc_lay.addWidget(self._cloud_enable_cb)

        url_row = QHBoxLayout()
        url_row.setSpacing(10)
        url_lbl = QLabel("Endpoint URL:")
        url_lbl.setMinimumWidth(116)
        url_row.addWidget(url_lbl)

        self._cloud_url_edit = QLineEdit()
        self._cloud_url_edit.setPlaceholderText(
            "https://<your-gpu-host>/separate  (Modal, RunPod, Vast.ai, Docker, or http://LAN-IP:8765/separate)"
        )
        self._cloud_url_edit.editingFinished.connect(self._on_control_changed)
        self._apply_input_placeholder_palette(self._cloud_url_edit)
        url_row.addWidget(self._cloud_url_edit, stretch=1)
        sc_lay.addLayout(url_row)

        tok_row = QHBoxLayout()
        tok_row.setSpacing(10)
        tok_lbl = QLabel("Auth Token:")
        tok_lbl.setMinimumWidth(116)
        tok_row.addWidget(tok_lbl)

        self._cloud_token_edit = QLineEdit()
        self._cloud_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._cloud_token_edit.setPlaceholderText(
            "Modal Proxy Auth (wk-...:ws-...) or LAN Bearer Secret"
        )
        self._cloud_token_edit.editingFinished.connect(self._on_control_changed)
        self._apply_input_placeholder_palette(self._cloud_token_edit)
        tok_row.addWidget(self._cloud_token_edit, stretch=1)

        self._show_tok_btn = QPushButton("SHOW")
        self._show_tok_btn.setProperty("btnVariant", "compact")
        self._show_tok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._show_tok_btn.clicked.connect(self._toggle_token_visibility)
        tok_row.addWidget(self._show_tok_btn)
        sc_lay.addLayout(tok_row)

        mdl_row = QHBoxLayout()
        mdl_row.setSpacing(10)
        mdl_lbl = QLabel("Remote Model:")
        mdl_lbl.setMinimumWidth(116)
        mdl_row.addWidget(mdl_lbl)

        self._cloud_model_combo = QComboBox()
        self._cloud_model_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for m_key, m_label in REMOTE_STEM_MODELS:
            self._cloud_model_combo.addItem(m_label, m_key)
        self._cloud_model_combo.currentIndexChanged.connect(self._on_control_changed)
        mdl_row.addWidget(self._cloud_model_combo, stretch=1)
        sc_lay.addLayout(mdl_row)

        df_attr_lbl = QLabel(
            "Optional 12-Stem Model Attribution: DeFormer by Or Tal &amp; Yossi Adi / Meta FAIR "
            '(<a href="https://github.com/facebookresearch/DeFormer">GitHub</a> · '
            '<a href="https://huggingface.co/facebook/DeFormer">Hugging Face access form</a>), '
            'licensed under <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC-BY-NC 4.0</a> '
            "for personal, non-commercial use. Unbundled; runs only on your external GPU worker."
        )
        df_attr_lbl.setProperty("role", "muted")
        df_attr_lbl.setWordWrap(True)
        df_attr_lbl.setTextFormat(Qt.TextFormat.RichText)
        df_attr_lbl.setOpenExternalLinks(True)
        sc_lay.addWidget(df_attr_lbl)

        cloud_btns = QHBoxLayout()
        cloud_btns.setSpacing(10)

        self._test_cloud_btn = QPushButton("TEST CONNECTION")
        self._test_cloud_btn.setProperty("btnVariant", "compact")
        self._test_cloud_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._test_cloud_btn.clicked.connect(self._test_remote_endpoint)
        cloud_btns.addWidget(self._test_cloud_btn)

        self._open_colab_btn = QPushButton("FREE COLAB GPU STEMMER")
        self._open_colab_btn.setProperty("btnVariant", "compact")
        self._open_colab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_colab_btn.clicked.connect(self._open_colab_notebook)
        cloud_btns.addWidget(self._open_colab_btn)

        self._open_guide_btn = QPushButton("MODAL / LAN SETUP GUIDE")
        self._open_guide_btn.setProperty("btnVariant", "compact")
        self._open_guide_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_guide_btn.clicked.connect(self._open_cloud_setup_guide)
        cloud_btns.addWidget(self._open_guide_btn)

        cloud_btns.addStretch(1)
        sc_lay.addLayout(cloud_btns)

        self._cloud_status_lbl = QLabel(
            "Status: Disabled (local processing active — your audio never leaves this PC)."
        )
        self._cloud_status_lbl.setProperty("role", "muted")
        self._cloud_status_lbl.setWordWrap(True)
        sc_lay.addWidget(self._cloud_status_lbl)

        layout.addWidget(s_cloud)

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

        stem_idx = self._local_stem_combo.findData(settings.local_stem_mode)
        if stem_idx >= 0:
            self._local_stem_combo.setCurrentIndex(stem_idx)

        if settings.use_custom_default_output:
            self._out_custom_radio.setChecked(True)
        else:
            self._out_auto_radio.setChecked(True)

        self._custom_dir_lbl.setText(
            settings.custom_default_output_dir or "No custom folder selected yet…"
        )
        self._browse_dir_btn.setEnabled(settings.use_custom_default_output)

        self._default_auto_dial_cb.setChecked(settings.default_auto_dial)
        self._default_ch_yarg_rhythm_cb.setChecked(settings.default_ch_yarg_rhythm_track)
        self._default_diff_slider.setValue(settings.default_difficulty)
        self._default_diff_val.setText(f"{settings.default_difficulty} / 10")
        self._auto_open_cb.setChecked(settings.auto_open_output_on_complete)

        self._cloud_enable_cb.setChecked(settings.use_cloud_stem_endpoint)
        self._cloud_url_edit.setText(settings.cloud_stem_endpoint_url)
        self._cloud_token_edit.setText(settings.cloud_stem_auth_token)
        mdl_idx = self._cloud_model_combo.findData(settings.cloud_stem_model)
        if mdl_idx >= 0:
            self._cloud_model_combo.setCurrentIndex(mdl_idx)
        self._sync_cloud_controls_enabled()

        self._loading = prev

    def _pick_custom_output_dir(self) -> None:
        start = self._settings.custom_default_output_dir or self._settings.last_output_dir or ""
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Default Output Folder (e.g. YARG / Clone Hero Songs)", start
        )
        if chosen:
            self._settings.custom_default_output_dir = chosen
            self._settings.last_output_dir = ""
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

    def _sync_cloud_controls_enabled(self) -> None:
        enabled = self._cloud_enable_cb.isChecked()
        self._cloud_url_edit.setEnabled(enabled)
        self._cloud_token_edit.setEnabled(enabled)
        self._show_tok_btn.setEnabled(enabled)
        self._cloud_model_combo.setEnabled(enabled)
        self._test_cloud_btn.setEnabled(enabled)
        if not enabled:
            self._cloud_status_lbl.setStyleSheet("")
            self._cloud_status_lbl.setText(
                "Status: Disabled (local processing active — your audio never leaves this PC)."
            )
        elif not self._cloud_url_edit.text().strip():
            self._cloud_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
            self._cloud_status_lbl.setText(
                "Status: Paste your Modal (-separate.modal.run) or LAN (/separate) URL above, then click TEST CONNECTION."
            )
        else:
            self._cloud_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_CYAN};")
            self._cloud_status_lbl.setText(
                "Status: Opt-in Remote GPU Stemmer armed for full-mix tracks (Stages 2-5 DSP stay 100% local)."
            )

    def _apply_input_placeholder_palette(self, widget: QLineEdit) -> None:
        """Keep placeholder hint text legible on the dark sunken 16-bit input background."""
        pal = widget.palette()
        pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(Colors.TEXT_MUTED))
        widget.setPalette(pal)

    def _toggle_token_visibility(self) -> None:
        self._sfx.play("button_blip")
        if self._cloud_token_edit.echoMode() == QLineEdit.EchoMode.Password:
            self._cloud_token_edit.setEchoMode(QLineEdit.EchoMode.Normal)
            self._show_tok_btn.setText("HIDE")
        else:
            self._cloud_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
            self._show_tok_btn.setText("SHOW")

    def _test_remote_endpoint(self) -> None:
        self._sfx.play("button_blip")
        url = self._cloud_url_edit.text().strip()
        tok = self._cloud_token_edit.text().strip()
        if not url:
            self._cloud_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_RED};")
            self._cloud_status_lbl.setText("[!] Enter an Endpoint URL first.")
            return
        if self._probe_worker is not None and self._probe_worker.isRunning():
            return
        self._on_control_changed()
        self._test_cloud_btn.setEnabled(False)
        self._cloud_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
        self._cloud_status_lbl.setText("Probing remote GPU health endpoint…")
        mdl_key = str(self._cloud_model_combo.currentData() or "")
        worker = _RemoteEndpointProbeWorker(url, tok, model_key=mdl_key, parent=None)
        worker.succeeded.connect(self._on_probe_succeeded)
        worker.failed.connect(self._on_probe_failed)
        worker.finished.connect(self._on_probe_finished)
        self._probe_worker = worker
        worker.start()

    def shutdown_probe_worker(self) -> None:
        """Safely detach and retire any in-flight remote health probe or manual update check on window close."""
        pw = self._probe_worker
        if pw is not None:
            self._probe_worker = None
            for sig, slot in (
                (pw.succeeded, self._on_probe_succeeded),
                (pw.failed, self._on_probe_failed),
                (pw.finished, self._on_probe_finished),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            retire_running_worker(pw, wait_ms=300)

        uw = self._manual_update_worker
        if uw is not None:
            self._manual_update_worker = None
            for sig, slot in (
                (uw.update_available, self._on_manual_update_available),
                (uw.up_to_date, self._on_manual_update_up_to_date),
                (uw.check_failed, self._on_manual_update_failed),
                (uw.finished, self._on_manual_update_finished),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            retire_running_worker(uw, wait_ms=300)

    def _check_for_updates_now(self) -> None:
        self._sfx.play("button_blip")
        if self._manual_update_worker is not None and self._manual_update_worker.isRunning():
            return
        self._check_updates_now_btn.setEnabled(False)
        self._update_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
        self._update_status_lbl.setText("Checking GitHub for new releases…")
        self._update_status_lbl.show()
        worker = UpdateCheckWorker(parent=None)
        worker.update_available.connect(self._on_manual_update_available)
        worker.up_to_date.connect(self._on_manual_update_up_to_date)
        worker.check_failed.connect(self._on_manual_update_failed)
        worker.finished.connect(self._on_manual_update_finished)
        self._manual_update_worker = worker
        worker.start()

    def _on_manual_update_available(self, info: UpdateInfo) -> None:
        self._update_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_GREEN};")
        self._update_status_lbl.setText(
            f"Update available: v{info.version}! Click the banner above to download."
        )
        self._update_status_lbl.show()
        self.update_discovered.emit(info)

    def _on_manual_update_up_to_date(self, version: str) -> None:
        self._update_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_GREEN};")
        self._update_status_lbl.setText(f"Up to date (v{version}).")
        self._update_status_lbl.show()

    def _on_manual_update_failed(self, msg: str) -> None:
        self._update_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_GOLD};")
        self._update_status_lbl.setText(f"Could not check right now ({msg}).")
        self._update_status_lbl.show()

    def _on_manual_update_finished(self) -> None:
        self._check_updates_now_btn.setEnabled(True)
        if self._manual_update_worker is not None:
            self._manual_update_worker.deleteLater()
            self._manual_update_worker = None

    def _on_probe_succeeded(self, info: dict) -> None:
        dev = info.get("device") or "Remote GPU"
        svc = info.get("service") or "Worker"
        self._cloud_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_GREEN};")
        self._cloud_status_lbl.setText(f"[PASS] Connected to {svc} · Accelerator: {dev}")

    def _on_probe_failed(self, err: str) -> None:
        self._cloud_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_RED};")
        self._cloud_status_lbl.setText(f"[FAIL] {err}")

    def _on_probe_finished(self) -> None:
        self._test_cloud_btn.setEnabled(self._cloud_enable_cb.isChecked())
        if self._probe_worker is not None:
            self._probe_worker.deleteLater()
            self._probe_worker = None

    def _open_colab_notebook(self) -> None:
        self._sfx.play("button_blip")
        QDesktopServices.openUrl(QUrl(COLAB_STEMMER_GITHUB_URL))

    def _open_cloud_setup_guide(self) -> None:
        self._sfx.play("button_blip")
        guide = local_cloud_setup_guide_path()
        if guide.is_file():
            if sys.platform == "win32":
                try:
                    os.startfile(str(guide))
                    return
                except OSError:
                    pass
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(guide)))
        else:
            QDesktopServices.openUrl(
                QUrl("https://github.com/7bitRocker/7BitRocker/tree/main/cloud_worker")
            )

    def _on_control_changed(self, *_args) -> None:
        if self._loading:
            return
        self._settings.play_intro_on_startup = self._intro_cb.isChecked()
        self._settings.sfx_enabled = self._sfx_cb.isChecked()
        self._settings.check_updates_on_startup = self._updates_cb.isChecked()
        self._settings.default_export_format = str(
            self._default_fmt_combo.currentData() or self._settings.default_export_format
        )
        self._settings.local_stem_mode = str(
            self._local_stem_combo.currentData() or self._settings.local_stem_mode
        )
        prev_use_custom = self._settings.use_custom_default_output
        self._settings.use_custom_default_output = self._out_custom_radio.isChecked()
        if self._settings.use_custom_default_output != prev_use_custom:
            self._settings.last_output_dir = ""
        self._browse_dir_btn.setEnabled(self._settings.use_custom_default_output)
        self._settings.default_auto_dial = self._default_auto_dial_cb.isChecked()
        self._settings.default_ch_yarg_rhythm_track = self._default_ch_yarg_rhythm_cb.isChecked()
        self._settings.default_difficulty = self._default_diff_slider.value()
        self._default_diff_val.setText(f"{self._settings.default_difficulty} / 10")
        self._settings.auto_open_output_on_complete = self._auto_open_cb.isChecked()
        self._settings.use_cloud_stem_endpoint = self._cloud_enable_cb.isChecked()
        self._settings.cloud_stem_endpoint_url = self._cloud_url_edit.text().strip()
        self._settings.cloud_stem_auth_token = self._cloud_token_edit.text().strip()
        self._settings.cloud_stem_model = str(
            self._cloud_model_combo.currentData() or self._settings.cloud_stem_model
        )
        self._sync_cloud_controls_enabled()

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
