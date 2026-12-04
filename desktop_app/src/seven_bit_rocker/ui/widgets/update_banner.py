"""Persistent gold retro top marquee: 'New Cartridge Available' banner."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFrame, QHBoxLayout, QPushButton

from ...backend.worker import UpdateInfo
from ...version import RELEASES_URL


class UpdateBanner(QFrame):
    """Hidden-by-default top gold banner announcing a newer GitHub release."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("UpdateBanner")
        self._download_url: str = RELEASES_URL
        self._version: str = ""
        self._blink_bright = True

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 2, 10, 2)
        layout.setSpacing(8)

        self._link_btn = QPushButton("")
        self._link_btn.setObjectName("UpdateBannerLink")
        self._link_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._link_btn.clicked.connect(self._open_release_page)
        layout.addWidget(self._link_btn, stretch=1)

        self._dismiss_btn = QPushButton("X")
        self._dismiss_btn.setObjectName("UpdateBannerDismiss")
        self._dismiss_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._dismiss_btn.setToolTip("Dismiss update notice")
        self._dismiss_btn.setFixedWidth(28)
        self._dismiss_btn.clicked.connect(self.hide)
        layout.addWidget(self._dismiss_btn)

        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(650)
        self._blink_timer.timeout.connect(self._toggle_star_pulse)

        self.hide()

    @property
    def download_url(self) -> str:
        return self._download_url

    @property
    def announced_version(self) -> str:
        return self._version

    def show_update(self, info: UpdateInfo) -> None:
        """Display the retro gold update banner with the discovered remote version."""
        self._version = info.version.lstrip("vV")
        self._download_url = info.download_url or RELEASES_URL
        self._update_banner_text()
        if info.notes:
            self._link_btn.setToolTip(f"{info.notes}\n\nClick to open GitHub Releases.")
        else:
            self._link_btn.setToolTip("Click to open the GitHub Releases download page.")
        self.show()
        self._blink_timer.start()

    def _update_banner_text(self) -> None:
        star = "★" if self._blink_bright else "☆"
        self._link_btn.setText(
            f"{star} NEW CARTRIDGE AVAILABLE (v{self._version}) — CLICK TO DOWNLOAD {star}"
        )

    def _toggle_star_pulse(self) -> None:
        self._blink_bright = not self._blink_bright
        self._update_banner_text()

    def hideEvent(self, event) -> None:
        self._blink_timer.stop()
        super().hideEvent(event)

    def _open_release_page(self) -> None:
        QDesktopServices.openUrl(QUrl(self._download_url))
