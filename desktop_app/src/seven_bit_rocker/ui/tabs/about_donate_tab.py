"""Tab 4: ABOUT / DONATE! — Creator portrait, story, and PayPal/Venmo Insert Coin button."""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...runtime.paths import asset_path
from ...runtime.sfx import SoundEffects
from ...version import DONATE_URL, GITHUB_ISSUES_URL, GITHUB_REPO_URL
from ..theme import Colors


class AboutDonateTab(QWidget):
    """Retro SNES Tab 4 featuring the creator's pixel portrait, story, and donation link."""

    def __init__(self, sfx: SoundEffects, parent=None) -> None:
        super().__init__(parent)
        self._sfx = sfx
        self.donate_url = DONATE_URL

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)

        # ---- Card 1: Meet the Creator (Pixel Portrait + Bio) ----
        hero_card = QFrame()
        hero_card.setProperty("panelStyle", "cartridge")
        hero_row = QHBoxLayout(hero_card)
        hero_row.setContentsMargins(16, 16, 18, 16)
        hero_row.setSpacing(18)

        portrait_frame = QFrame()
        portrait_frame.setProperty("panelStyle", "sunken")
        portrait_lay = QVBoxLayout(portrait_frame)
        portrait_lay.setContentsMargins(8, 8, 8, 8)
        portrait_lay.setSpacing(6)

        self._portrait_label = QLabel()
        self._portrait_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._portrait_label.setStyleSheet("border: none; background: transparent;")
        portrait_path = asset_path("sprites", "creator_portrait.jpg")
        if portrait_path.is_file():
            pm = QPixmap(str(portrait_path))
            if not pm.isNull():
                self._portrait_label.setPixmap(
                    pm.scaled(
                        340,
                        255,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.FastTransformation,
                    )
                )
        portrait_lay.addWidget(self._portrait_label, alignment=Qt.AlignmentFlag.AlignCenter)

        portrait_caption = QLabel("PLAYER 1 READY  ·  ROCK BAND NIGHTS")
        portrait_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        portrait_caption.setStyleSheet(
            f"border: none; color: {Colors.ACCENT_GOLD}; font-size: 14px;"
        )
        portrait_lay.addWidget(portrait_caption)
        hero_row.addWidget(portrait_frame, stretch=0, alignment=Qt.AlignmentFlag.AlignTop)

        bio_col = QVBoxLayout()
        bio_col.setSpacing(10)

        bio_hdr = QLabel("MEET THE CREATOR")
        bio_hdr.setProperty("role", "sectionTitle")
        bio_col.addWidget(bio_hdr)

        bio_sub = QLabel('Second Chance Audio LLC  ·  "Chart Less, Rock More"')
        bio_sub.setStyleSheet(f"color: {Colors.ACCENT_CYAN}; font-size: 18px;")
        bio_sub.setWordWrap(True)
        bio_col.addWidget(bio_sub)

        bio_p1 = QLabel(
            "I built 7-Bit Rocker because I love playing rhythm games — Rock Band, Clone Hero, "
            "and YARG — and I had way too many favorite songs I wished I could play with friends, "
            "without enough hours in the day to hand-chart every single instrument from scratch."
        )
        bio_p1.setWordWrap(True)
        bio_p1.setStyleSheet(f"color: {Colors.TEXT_PRIMARY};")
        bio_col.addWidget(bio_p1)

        bio_p2 = QLabel(
            "7-Bit Rocker was designed around playability, not just dumping raw audio notes onto "
            "a highway. It wasn't trained by scraping community charts — it analyzes your audio "
            "directly to get the beat grid, grooves, harmonies, and all four difficulties 90%+ of "
            "the way there automatically, leaving \"the last bit\" to you if you want to polish "
            "solos or flourishes in Moonscraper or REAPER."
        )
        bio_p2.setWordWrap(True)
        bio_p2.setStyleSheet(f"color: {Colors.TEXT_SECONDARY};")
        bio_col.addWidget(bio_p2)

        bio_col.addStretch(1)
        hero_row.addLayout(bio_col, stretch=1)
        layout.addWidget(hero_card)

        # ---- Card 2: Shameless Plug — Insert Coin! ----
        donate_card = QFrame()
        donate_card.setProperty("panelStyle", "cartridge")
        donate_lay = QVBoxLayout(donate_card)
        donate_lay.setContentsMargins(16, 14, 16, 16)
        donate_lay.setSpacing(10)

        donate_hdr = QLabel("SHAMELESS PLUG — INSERT COIN TO SUPPORT 7-BIT ROCKER!")
        donate_hdr.setProperty("role", "sectionTitle")
        donate_lay.addWidget(donate_hdr)

        donate_p1 = QLabel(
            "7-Bit Rocker is 100% free and open-source for the rhythm-gaming community — no "
            "subscriptions, no paywalls, and no accounts required. If this app saved you hours of "
            "charting or helped you finally play your favorite song on plastic instruments, "
            "consider dropping a coin in the arcade cabinet!"
        )
        donate_p1.setWordWrap(True)
        donate_p1.setStyleSheet(f"color: {Colors.TEXT_PRIMARY};")
        donate_lay.addWidget(donate_p1)

        donate_p2 = QLabel(
            "Donations go toward keeping updates rolling, testing costs, late-night coffee, and "
            "funding a Windows code-signing certificate so that \"Windows protected your PC\" "
            "popup finally goes away."
        )
        donate_p2.setWordWrap(True)
        donate_p2.setStyleSheet(f"color: {Colors.TEXT_SECONDARY};")
        donate_lay.addWidget(donate_p2)

        self._donate_btn = QPushButton("★ INSERT COIN — DONATE (PAYPAL / VENMO) ★")
        self._donate_btn.setProperty("btnVariant", "gold")
        self._donate_btn.setMinimumHeight(48)
        self._donate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._donate_btn.setToolTip(f"Open PayPal / Venmo support page ({DONATE_URL})")
        self._donate_btn.clicked.connect(self._open_donate_page)
        donate_lay.addWidget(self._donate_btn)

        links_row = QHBoxLayout()
        links_row.setSpacing(10)

        self._copy_donate_btn = QPushButton("COPY DONATE LINK")
        self._copy_donate_btn.setProperty("btnVariant", "compact")
        self._copy_donate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_donate_btn.clicked.connect(self._copy_donate_link)
        links_row.addWidget(self._copy_donate_btn)

        self._github_btn = QPushButton("GITHUB REPO")
        self._github_btn.setProperty("btnVariant", "compact")
        self._github_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._github_btn.clicked.connect(self._open_github_repo)
        links_row.addWidget(self._github_btn)

        self._issues_btn = QPushButton("REPORT BUG / IDEA")
        self._issues_btn.setProperty("btnVariant", "compact")
        self._issues_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._issues_btn.clicked.connect(self._open_github_issues)
        links_row.addWidget(self._issues_btn)

        links_row.addStretch(1)
        donate_lay.addLayout(links_row)

        self._donate_status_lbl = QLabel(f"Direct link: {DONATE_URL}")
        self._donate_status_lbl.setProperty("role", "muted")
        self._donate_status_lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._donate_status_lbl.setWordWrap(True)
        donate_lay.addWidget(self._donate_status_lbl)

        layout.addWidget(donate_card)
        layout.addStretch(1)
        scroll.setWidget(body)

    def _open_donate_page(self) -> None:
        self._sfx.play("coin_insert")
        QDesktopServices.openUrl(QUrl(DONATE_URL))

    def _copy_donate_link(self) -> None:
        self._sfx.play("button_blip")
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(DONATE_URL)
        self._donate_status_lbl.setText("Copied PayPal / Venmo link to clipboard!")
        self._donate_status_lbl.setStyleSheet(f"color: {Colors.ACCENT_GREEN};")

    def _open_github_repo(self) -> None:
        self._sfx.play("button_blip")
        QDesktopServices.openUrl(QUrl(GITHUB_REPO_URL))

    def _open_github_issues(self) -> None:
        self._sfx.play("button_blip")
        QDesktopServices.openUrl(QUrl(GITHUB_ISSUES_URL))
