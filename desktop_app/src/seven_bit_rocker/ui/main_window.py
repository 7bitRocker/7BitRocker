"""Main retro SNES desktop window shell with Start Screen, Settings, and Help navigation."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..backend import ChartEngine, UpdateCheckWorker, UpdateInfo, create_default_engine
from ..runtime.paths import asset_path
from ..runtime.settings import AppSettings
from ..runtime.sfx import SoundEffects
from ..version import (
    APP_ATTRIBUTION,
    APP_NAME,
    APP_TAGLINE,
    APP_TITLE_DISPLAY,
    APP_VERSION,
    ENGINE_VERSION,
)
from .manual_window import ManualBookletWindow
from .splash_screen import ArcadeSplashDialog
from .start_screen import StartScreenWidget
from .tabs import (
    AboutDonateTab,
    AutoCharterTab,
    ChartStudioTab,
    ConverterTab,
    SettingsTab,
    ShoutOutsTab,
)
from .widgets import UpdateBanner


class MainWindow(QMainWindow):
    """Standalone PySide6 desktop shell: Start Screen -> Auto-Charter / Studio / Settings + Booklet."""

    TAB_AUTO_CHARTER = 0
    TAB_CHART_STUDIO = 1
    TAB_CONVERTER = 2
    TAB_SETTINGS = 3
    TAB_ABOUT_DONATE = 4
    TAB_SHOUT_OUTS = 5

    def __init__(
        self,
        engine: ChartEngine | None = None,
        sfx: SoundEffects | None = None,
        settings: AppSettings | None = None,
        settings_path: Path | None = None,
        start_on_menu: bool = True,
        check_updates: bool = True,
        preview_update_banner: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine or create_default_engine()
        self._settings = settings or AppSettings()
        self._settings_path = settings_path
        self._sfx = sfx or SoundEffects(enabled=self._settings.sfx_enabled)
        self._update_worker: UpdateCheckWorker | None = None
        self._manual_window: ManualBookletWindow | None = None

        self.setWindowTitle(f"{APP_NAME} (v{APP_VERSION})")
        self.setMinimumSize(900, 760)
        self.resize(980, 890)
        self._apply_window_icon()

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 8)
        root.setSpacing(10)

        # 1. Persistent Top Marquee ("New Cartridge Available" — hidden by default)
        self.update_banner = UpdateBanner()
        root.addWidget(self.update_banner)

        # 2. Retro SNES Header Bar
        header = QFrame()
        header.setObjectName("TopHeaderBar")
        hdr_layout = QHBoxLayout(header)
        hdr_layout.setContentsMargins(14, 8, 14, 8)
        hdr_layout.setSpacing(12)

        icon_lbl = QLabel()
        icon_lbl.setFixedSize(42, 42)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_png = asset_path("icons", "7br_icon_256.png")
        if icon_png.is_file():
            icon_lbl.setPixmap(
                QPixmap(str(icon_png)).scaled(
                    40,
                    40,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        hdr_layout.addWidget(icon_lbl)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(2)
        title_lbl = QLabel(APP_TITLE_DISPLAY)
        title_lbl.setObjectName("HeaderTitle")
        brand_col.addWidget(title_lbl)

        sub_lbl = QLabel(f'"{APP_TAGLINE}"  ·  YARG / CH / RB3 Auto-Charter')
        sub_lbl.setObjectName("HeaderTagline")
        brand_col.addWidget(sub_lbl)
        hdr_layout.addLayout(brand_col)

        hdr_layout.addStretch(1)

        self._menu_btn = QPushButton("◀ START MENU")
        self._menu_btn.setProperty("btnVariant", "compact")
        self._menu_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._menu_btn.setToolTip("Return to the 7-Bit Rocker Start Screen")
        self._menu_btn.clicked.connect(self.show_start_screen)
        hdr_layout.addWidget(self._menu_btn)

        self._sfx_btn = QPushButton("SFX: ON" if self._sfx.enabled else "SFX: OFF")
        self._sfx_btn.setProperty("btnVariant", "compact")
        self._sfx_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._sfx_btn.setToolTip("Toggle retro 16-bit UI sound effects")
        self._sfx_btn.clicked.connect(self._toggle_sfx)
        hdr_layout.addWidget(self._sfx_btn)

        self._manual_btn = QPushButton("MANUAL")
        self._manual_btn.setProperty("btnVariant", "compact")
        self._manual_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._manual_btn.setToolTip("Open the 7-Bit Rocker Official Instruction Booklet (F1)")
        self._manual_btn.clicked.connect(self.open_help)
        hdr_layout.addWidget(self._manual_btn)

        self._credits_btn = QPushButton("ABOUT / CREDITS")
        self._credits_btn.setProperty("btnVariant", "compact")
        self._credits_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._credits_btn.setToolTip("Open Credits & Engine Info")
        self._credits_btn.clicked.connect(self.open_credits_dialog)
        hdr_layout.addWidget(self._credits_btn)

        root.addWidget(header)

        # 3. Main Screen Stack: Page 0 = Retro Start Screen | Page 1 = Workspace Tabs
        self.screen_stack = QStackedWidget()

        self.start_screen = StartScreenWidget(sfx=self._sfx)
        self.start_screen.start_requested.connect(self.open_auto_charter)
        self.start_screen.settings_requested.connect(self.open_settings)
        self.start_screen.help_requested.connect(self.open_help)
        self.start_screen.replay_intro_requested.connect(self.replay_intro_video)
        self.start_screen.credits_requested.connect(self.open_credits_dialog)
        self.screen_stack.addWidget(self.start_screen)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(False)

        self.auto_charter_tab = AutoCharterTab(
            engine=self._engine,
            sfx=self._sfx,
            settings=self._settings,
            settings_path=self._settings_path,
        )
        self.chart_studio_tab = ChartStudioTab(sfx=self._sfx)
        self.converter_tab = ConverterTab(
            sfx=self._sfx,
            settings=self._settings,
            settings_path=self._settings_path,
        )
        self.settings_tab = SettingsTab(
            settings=self._settings,
            sfx=self._sfx,
            settings_path=self._settings_path,
        )
        self.settings_tab.settings_changed.connect(self._on_settings_updated)
        self.settings_tab.update_discovered.connect(self.update_banner.show_update)
        self.about_donate_tab = AboutDonateTab(sfx=self._sfx)
        self.shout_outs_tab = ShoutOutsTab(sfx=self._sfx)

        self.tabs.addTab(self.auto_charter_tab, "1. AUTO-CHARTER")
        self.tabs.addTab(self.chart_studio_tab, "2. CHART STUDIO")
        self.tabs.addTab(self.converter_tab, "3. CONVERTER")
        self.tabs.addTab(self.settings_tab, "4. SETTINGS")
        self.tabs.addTab(self.about_donate_tab, "5. ABOUT / DONATE!")
        self.tabs.addTab(self.shout_outs_tab, "6. SHOUT OUTS")
        self.tabs.currentChanged.connect(lambda _: self._sfx.play("button_blip"))

        self._f1_shortcut = QShortcut(QKeySequence("F1"), self)
        self._f1_shortcut.activated.connect(self.open_help)

        self.screen_stack.addWidget(self.tabs)
        root.addWidget(self.screen_stack, stretch=1)

        # 4. Retro Status Footer Bar
        footer = QFrame()
        footer.setObjectName("StatusFooterBar")
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(12, 6, 12, 6)
        f_layout.setSpacing(10)

        self._offline_badge = QLabel("★ LOCAL-FIRST & PRIVATE")
        self._offline_badge.setObjectName("FooterBadge")
        f_layout.addWidget(self._offline_badge)
        self._refresh_privacy_footer_badge()

        if getattr(self._engine, "is_mock", False):
            preview_badge = QLabel("UI PREVIEW SIMULATOR")
            preview_badge.setObjectName("PreviewModeBadge")
            preview_badge.setToolTip(
                "Running lightweight UI preview simulator (DSP packages not active in this Python env)."
            )
            f_layout.addWidget(preview_badge)

        f_layout.addStretch(1)

        footer_right = QLabel(
            f'v{APP_VERSION} (Engine v{ENGINE_VERSION})  ·  "{APP_ATTRIBUTION}"'
        )
        footer_right.setObjectName("FooterText")
        f_layout.addWidget(footer_right)

        root.addWidget(footer)

        # Initial screen state (Start Screen by default after intro videos!)
        if start_on_menu:
            self.show_start_screen(play_sfx=False)
        else:
            self.open_auto_charter()

        # Optional startup update check (or preview banner for QA)
        if preview_update_banner:
            self.update_banner.show_update(
                UpdateInfo(
                    version="1.1.0",
                    download_url="https://github.com/7bitRocker/7BitRocker/releases",
                    notes="Preview update banner",
                )
            )
        elif check_updates and self._settings.check_updates_on_startup:
            self._start_update_check()

    # -------------------- Public Navigation --------------------

    @property
    def is_on_start_screen(self) -> bool:
        return self.screen_stack.currentIndex() == 0

    @property
    def manual_window(self) -> ManualBookletWindow | None:
        return self._manual_window

    def show_start_screen(self, play_sfx: bool = True) -> None:
        if play_sfx:
            self._sfx.play("button_blip")
        self.screen_stack.setCurrentIndex(0)
        self._menu_btn.hide()

    def open_auto_charter(self) -> None:
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self.TAB_AUTO_CHARTER)
        self.tabs.blockSignals(False)
        self.screen_stack.setCurrentIndex(1)
        self._menu_btn.show()

    def open_converter(self) -> None:
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self.TAB_CONVERTER)
        self.tabs.blockSignals(False)
        self.screen_stack.setCurrentIndex(1)
        self._menu_btn.show()

    def open_settings(self) -> None:
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self.TAB_SETTINGS)
        self.tabs.blockSignals(False)
        self.screen_stack.setCurrentIndex(1)
        self._menu_btn.show()

    def open_about_donate(self) -> None:
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self.TAB_ABOUT_DONATE)
        self.tabs.blockSignals(False)
        self.screen_stack.setCurrentIndex(1)
        self._menu_btn.show()

    def open_shout_outs(self) -> None:
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self.TAB_SHOUT_OUTS)
        self.tabs.blockSignals(False)
        self.screen_stack.setCurrentIndex(1)
        self._menu_btn.show()

    def open_help(self) -> None:
        """Open or raise the standalone modeless SNES Instruction Booklet OS window."""
        self._sfx.play("button_blip")
        if self._manual_window is None:
            self._manual_window = ManualBookletWindow(sfx=self._sfx)
            self._manual_window.position_beside(self)
        self._manual_window.setWindowState(
            self._manual_window.windowState() & ~Qt.WindowState.WindowMinimized
        )
        self._manual_window.show()
        self._manual_window.raise_()
        self._manual_window.activateWindow()

    def replay_intro_video(self) -> None:
        from .intro_video import IntroVideoDialog

        dlg = IntroVideoDialog(muted=not self._sfx.enabled, parent=self)
        if dlg.is_playable():
            dlg.exec()

    # -------------------- Internal Helpers --------------------

    def _apply_window_icon(self) -> None:
        ico_path = asset_path("icons", "7br_icon.ico")
        if ico_path.is_file():
            self.setWindowIcon(QIcon(str(ico_path)))
            return
        png_path = asset_path("icons", "7br_icon_256.png")
        if png_path.is_file():
            self.setWindowIcon(QIcon(str(png_path)))

    def _toggle_sfx(self) -> None:
        self._sfx.enabled = not self._sfx.enabled
        self._settings.sfx_enabled = self._sfx.enabled
        self._sfx_btn.setText("SFX: ON" if self._sfx.enabled else "SFX: OFF")
        self.settings_tab.sync_from_settings(self._settings)
        try:
            self._settings.save(self._settings_path)
        except OSError:
            pass
        if self._sfx.enabled:
            self._sfx.play("button_blip")

    def _refresh_privacy_footer_badge(self) -> None:
        if (
            self._settings.use_cloud_stem_endpoint
            and str(self._settings.cloud_stem_endpoint_url or "").strip()
        ):
            self._offline_badge.setText("☁ OPT-IN BYO GPU + LOCAL DSP")
            self._offline_badge.setToolTip(
                "Full-mix Stage 1 stems use your configured Remote GPU Endpoint; Stages 2-5 DSP & dial tweaks run 100% locally."
            )
        else:
            self._offline_badge.setText("★ LOCAL-FIRST & PRIVATE")
            self._offline_badge.setToolTip(
                "Audio separation and DSP charting run locally on this machine "
                "(offline after one-time model download; optional GitHub release check in 4. SETTINGS)."
            )

    def _on_settings_updated(self, updated: AppSettings) -> None:
        self._settings = updated
        self._sfx.enabled = updated.sfx_enabled
        self._sfx_btn.setText("SFX: ON" if updated.sfx_enabled else "SFX: OFF")
        self._refresh_privacy_footer_badge()
        self.auto_charter_tab.apply_settings(updated)
        self.converter_tab.apply_settings(updated)

    def open_credits_dialog(self) -> None:
        """Open the Arcade Credits & Classic DSP Engine info modal."""
        self._sfx.play("button_blip")
        dlg = ArcadeSplashDialog(sfx=self._sfx, auto_advance=False, parent=self)
        dlg.exec()

    def _start_update_check(self) -> None:
        worker = UpdateCheckWorker(parent=None)
        worker.update_available.connect(self.update_banner.show_update)
        worker.finished.connect(self._cleanup_update_worker)
        self._update_worker = worker
        worker.start()

    def _cleanup_update_worker(self) -> None:
        if self._update_worker is not None:
            self._update_worker.deleteLater()
            self._update_worker = None

    def closeEvent(self, event) -> None:
        self.auto_charter_tab.shutdown_worker()
        self.converter_tab.shutdown_worker()
        self.settings_tab.shutdown_probe_worker()
        self.chart_studio_tab._stop_coin_jam()
        if self._manual_window is not None:
            self._manual_window.close()
        upd_worker = self._update_worker
        if upd_worker is not None:
            self._update_worker = None
            for sig, slot in (
                (upd_worker.update_available, self.update_banner.show_update),
                (upd_worker.finished, self._cleanup_update_worker),
            ):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            from ..backend.worker import retire_running_worker

            retire_running_worker(upd_worker, wait_ms=500)
        super().closeEvent(event)
