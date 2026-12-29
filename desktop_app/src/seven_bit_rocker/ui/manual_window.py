"""Standalone modeless 1990s SNES-style Official Instruction Booklet OS window."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..runtime.paths import asset_path, local_appdata_root
from ..runtime.sfx import SoundEffects
from ..version import (
    APP_ATTRIBUTION,
    APP_NAME,
    APP_TAGLINE,
    APP_TITLE_DISPLAY,
    APP_VERSION,
)
from .theme import Colors
from .widgets.band_stage import BandLineupStage

_PAPER_CREAM = "#f4ecd6"
_PAPER_PANEL = "#eae0c4"
_PAPER_HIGHLIGHT = "#fff9ea"
_INK_BLACK = "#1c1a16"
_INK_MUTED = "#595043"
_INK_RULE = "#b9ad90"
_SNES_RED = "#b01e2b"
_SNES_BLUE = "#1c4a8a"
_SNES_GREEN = "#1a6e28"
_SNES_GOLD = "#9c6b00"

_CHAPTER_TABS: tuple[tuple[str, str], ...] = (
    ("COVER", "Cover"),
    ("TOC", "Table of Contents"),
    ("START", "Quick-Start Controls"),
    ("STEMS", "Full Mix vs. Stems"),
    ("DIALS", "Quick Dials & Auto-Dial"),
    ("PLAY", "Export Formats & The Last Bit"),
    ("BAND", "Meet the 7BR Band"),
    ("NOTES", "Troubleshooting & Notes"),
)

_BAND_ROSTER_BIOS: tuple[tuple[str, str, str, str], ...] = (
    (
        "keys",
        "SYNTHIA",
        "KEYS & SYNTHS",
        "Locks onto acoustic piano hooks, organ swells, and 25-key Pro Keys viewports.",
    ),
    (
        "bass",
        "BUCK",
        "BASS GROOVE",
        "Guards the sub-180 Hz pocket and gives a crisp thumbs-up on every Stage Clear!",
    ),
    (
        "guitar_lead",
        "AXEL",
        "LEAD GUITAR",
        "Solves 5-lane Viterbi fret paths and isolates stereo solos cleanly.",
    ),
    (
        "drums",
        "7BR DRUMS",
        "PRO DRUMS & 2X",
        "Anchors causal rising-edge transients, 3-way Pro Cymbals, Pro Toms & fills.",
    ),
    (
        "vocals_pop",
        "MELODY",
        "POP & HARMONY VOX",
        "Aligns `.lrc` / `.txt` syllables and verifies pitch-accurate HARM1/HARM2 lines.",
    ),
    (
        "vocals_punk",
        "RIOT",
        "LEAD VOCALS",
        "Belts out the main `PART VOCALS` track with clean overdrive phrase spacing.",
    ),
    (
        "guitar_rhythm",
        "CHORD",
        "RHYTHM GUITAR",
        "Locks repeating bar-synchronous chord progressions and acoustic riffs.",
    ),
)


def default_manual_notes_path() -> Path:
    """Return local user scratchpad path under %APPDATA% (Windows) or ~/.config."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "7-Bit Rocker" / "manual_notes.txt"
    return Path.home() / ".config" / "7-Bit Rocker" / "manual_notes.txt"


def _ink_label(
    text: str,
    *,
    color: str = _INK_BLACK,
    size_px: int = 19,
    bold: bool = False,
    wrap: bool = True,
) -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(wrap)
    weight = "font-weight: bold;" if bold else ""
    lbl.setStyleSheet(
        f"color: {color}; background-color: transparent; border: none; "
        f"font-size: {size_px}px; {weight}"
    )
    return lbl


def _paper_box(
    title: str,
    accent: str = _SNES_BLUE,
    fill: str = _PAPER_HIGHLIGHT,
) -> tuple[QFrame, QVBoxLayout]:
    box = QFrame()
    box.setObjectName("BookletCalloutBox")
    box.setStyleSheet(
        f"QFrame#BookletCalloutBox {{ background-color: {fill}; "
        f"border: 2px solid {accent}; }}"
    )
    lay = QVBoxLayout(box)
    lay.setContentsMargins(12, 9, 12, 10)
    lay.setSpacing(6)

    hdr = QLabel(title)
    hdr.setStyleSheet(
        f"background-color: {accent}; color: #fffdf6; "
        f"padding: 3px 8px; font-size: 17px; font-weight: bold; border: none;"
    )
    lay.addWidget(hdr)
    return box, lay


class _RuledNotesEdit(QPlainTextEdit):
    """Vintage lined back-page NOTES scratchpad painted directly on cream paper."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("BookletNotesEdit")
        self.setPlaceholderText(
            "Jot down BPM tweaks, custom solo reminders, or Moonscraper polish notes here...\n"
            "(Saved automatically on your machine.)"
        )
        self.setStyleSheet(
            f"QPlainTextEdit#BookletNotesEdit {{ "
            f"background-color: {_PAPER_HIGHLIGHT}; color: {_INK_BLACK}; "
            f"border: 2px solid {_INK_BLACK}; font-size: 20px; padding: 8px 10px; "
            f"selection-background-color: #d6c89d; selection-color: {_INK_BLACK}; }}"
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self.viewport())
        painter.fillRect(self.viewport().rect(), QColor(_PAPER_HIGHLIGHT))
        line_h = max(20, self.fontMetrics().lineSpacing())
        pen_col = QColor("#d6ccb0")
        y = line_h + 4
        h = self.viewport().height()
        w = self.viewport().width()
        while y < h:
            painter.fillRect(6, y, w - 12, 1, pen_col)
            y += line_h
        painter.end()
        super().paintEvent(event)


class _BookletPaperPage(QFrame):
    """Warm cream printed-paper page with painted left staple spine & running header/footer."""

    def __init__(
        self,
        page_num: int,
        total_pages: int,
        section_title: str,
        body_widget: QWidget,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("BookletPaper")
        self.setStyleSheet(
            f"QFrame#BookletPaper {{ background-color: {_PAPER_CREAM}; "
            f"border-top: 2px solid #fff7e0; "
            f"border-left: 3px solid #2b2620; "
            f"border-right: 3px solid #2b2620; "
            f"border-bottom: 3px solid #2b2620; "
            f"color: {_INK_BLACK}; }}"
        )

        outer = QVBoxLayout(self)
        # Leave 28px on the left for the painted staple-bound spine crease
        outer.setContentsMargins(28, 12, 18, 10)
        outer.setSpacing(6)

        # Running top header line
        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 2)
        run_left = QLabel("7-BIT ROCKER · OFFICIAL INSTRUCTION BOOKLET")
        run_left.setStyleSheet(
            f"color: {_INK_MUTED}; background: transparent; border: none; font-size: 14px;"
        )
        hdr_row.addWidget(run_left)
        hdr_row.addStretch(1)
        run_right = QLabel(section_title.upper())
        run_right.setStyleSheet(
            f"color: {_SNES_RED}; background: transparent; border: none; "
            f"font-size: 14px; font-weight: bold;"
        )
        hdr_row.addWidget(run_right)
        outer.addLayout(hdr_row)

        rule_top = QFrame()
        rule_top.setFixedHeight(2)
        rule_top.setStyleSheet(f"background-color: {_INK_BLACK}; border: none;")
        outer.addWidget(rule_top)

        # Scrollable cream-paper page body
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            f"QScrollArea {{ background-color: {_PAPER_CREAM}; border: none; }} "
            f"QScrollArea > QWidget > QWidget {{ background-color: {_PAPER_CREAM}; }}"
        )
        body_widget.setStyleSheet(f"background-color: {_PAPER_CREAM}; color: {_INK_BLACK};")
        scroll.setWidget(body_widget)
        outer.addWidget(scroll, stretch=1)

        rule_bot = QFrame()
        rule_bot.setFixedHeight(1)
        rule_bot.setStyleSheet(f"background-color: {_INK_RULE}; border: none;")
        outer.addWidget(rule_bot)

        footer = QLabel(f"— {page_num:02d} —")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setStyleSheet(
            f"color: {_INK_MUTED}; background: transparent; border: none; font-size: 15px;"
        )
        outer.addWidget(footer)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        h = self.height()

        # Subtle left spine fold shadow
        painter.fillRect(3, 2, 15, h - 5, QColor("#e3d7ba"))
        painter.fillRect(18, 2, 2, h - 5, QColor("#b7aa8d"))
        painter.fillRect(20, 2, 1, h - 5, QColor("#fff7e2"))

        # Two metallic silver booklet staples on the left margin
        for sy in (int(h * 0.23), int(h * 0.72)):
            painter.fillRect(7, sy, 8, 26, QColor("#5d626e"))
            painter.fillRect(8, sy + 1, 6, 24, QColor("#c8cedb"))
            painter.fillRect(9, sy + 2, 3, 22, QColor("#eef2fa"))
        painter.end()


class ManualBookletWindow(QMainWindow):
    """Independent OS window presenting a 1990s SNES-style printed instruction booklet."""

    def __init__(
        self,
        sfx: SoundEffects | None = None,
        notes_path: Path | None = None,
    ) -> None:
        super().__init__(parent=None)
        self._sfx = sfx or SoundEffects(enabled=False)
        self._notes_path = Path(notes_path) if notes_path else default_manual_notes_path()
        self._chapter_buttons: list[QPushButton] = []
        self._notes_edit: _RuledNotesEdit | None = None
        self._notes_status_lbl: QLabel | None = None
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(250)
        self._save_timer.timeout.connect(self._persist_notes_to_disk)

        self.setWindowFlags(Qt.WindowType.Window)
        self.setWindowTitle(f"{APP_NAME} — Official Instruction Booklet")
        self.setMinimumSize(560, 660)
        self.resize(640, 840)
        self._apply_window_icon()

        central = QWidget()
        central.setObjectName("ManualDeskSurface")
        central.setStyleSheet(
            f"QWidget#ManualDeskSurface {{ background-color: #101018; color: {Colors.TEXT_PRIMARY}; }}"
        )
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # 1. Top Chapter Strip
        nav_bar = QFrame()
        nav_bar.setObjectName("ManualChapterBar")
        nav_bar.setStyleSheet(
            f"QFrame#ManualChapterBar {{ background-color: {Colors.BG_PANEL}; "
            f"border: 2px solid {Colors.BORDER_MID}; }}"
        )
        nav_lay = QHBoxLayout(nav_bar)
        nav_lay.setContentsMargins(6, 5, 6, 5)
        nav_lay.setSpacing(4)

        for idx, (short_tag, full_title) in enumerate(_CHAPTER_TABS):
            btn = QPushButton(short_tag)
            btn.setProperty("btnVariant", "compact")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"Jump to {full_title}")
            btn.clicked.connect(lambda _=False, i=idx: self.go_to_page(i))
            self._chapter_buttons.append(btn)
            nav_lay.addWidget(btn, stretch=1)
        root.addWidget(nav_bar)

        # 2. Booklet Page Stack (8 pages: 0=Cover, 1..7=Interior Pages)
        self._pages_stack = QStackedWidget()
        self._pages_stack.addWidget(self._build_cover_page())
        self._pages_stack.addWidget(
            _BookletPaperPage(1, 7, "Table of Contents", self._build_toc_body())
        )
        self._pages_stack.addWidget(
            _BookletPaperPage(2, 7, "Quick-Start Controls", self._build_quickstart_body())
        )
        self._pages_stack.addWidget(
            _BookletPaperPage(3, 7, "Full Mix vs. Stems", self._build_stems_body())
        )
        self._pages_stack.addWidget(
            _BookletPaperPage(4, 7, "Quick Dials & Auto-Dial", self._build_dials_body())
        )
        self._pages_stack.addWidget(
            _BookletPaperPage(5, 7, "Export Formats & The Last Bit", self._build_formats_body())
        )
        self._pages_stack.addWidget(
            _BookletPaperPage(6, 7, "Meet the 7-Bit Rocker Band", self._build_band_body())
        )
        self._pages_stack.addWidget(
            _BookletPaperPage(7, 7, "Troubleshooting & Notes", self._build_notes_body())
        )
        root.addWidget(self._pages_stack, stretch=1)

        # 3. Bottom Page-Flip Footer Bar
        foot_bar = QFrame()
        foot_bar.setObjectName("ManualFooterBar")
        foot_bar.setStyleSheet(
            f"QFrame#ManualFooterBar {{ background-color: {Colors.BG_PANEL}; "
            f"border: 2px solid {Colors.BORDER_MID}; }}"
        )
        foot_lay = QHBoxLayout(foot_bar)
        foot_lay.setContentsMargins(10, 6, 10, 6)
        foot_lay.setSpacing(10)

        self._prev_btn = QPushButton("◀ PREV PAGE")
        self._prev_btn.setProperty("btnVariant", "compact")
        self._prev_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._prev_btn.clicked.connect(self.prev_page)
        foot_lay.addWidget(self._prev_btn)

        foot_lay.addStretch(1)
        self._page_counter_lbl = QLabel("COVER · PAGE 00 / 07")
        self._page_counter_lbl.setStyleSheet(
            f"color: {Colors.ACCENT_GOLD}; background: transparent; border: none; font-size: 18px;"
        )
        foot_lay.addWidget(self._page_counter_lbl)
        foot_lay.addStretch(1)

        self._next_btn = QPushButton("NEXT PAGE ▶")
        self._next_btn.setProperty("btnVariant", "gold")
        self._next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._next_btn.clicked.connect(self.next_page)
        foot_lay.addWidget(self._next_btn)

        root.addWidget(foot_bar)

        # Keyboard shortcuts for snapping through booklet pages
        for seq, handler in (
            ("Left", self.prev_page),
            ("PgUp", self.prev_page),
            ("Right", self.next_page),
            ("PgDown", self.next_page),
            ("Home", lambda: self.go_to_page(0)),
            ("End", lambda: self.go_to_page(self.page_count - 1)),
            ("Escape", self.close),
        ):
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(handler)

        self._load_notes_from_disk()
        self.go_to_page(0, play_sfx=False)

    # -------------------- Public API --------------------

    @property
    def current_page_index(self) -> int:
        return self._pages_stack.currentIndex()

    @property
    def page_count(self) -> int:
        return self._pages_stack.count()

    @property
    def notes_text(self) -> str:
        return self._notes_edit.toPlainText() if self._notes_edit is not None else ""

    def go_to_page(self, index: int, play_sfx: bool = True) -> None:
        clamped = max(0, min(self.page_count - 1, int(index)))
        changed = clamped != self._pages_stack.currentIndex()
        self._pages_stack.setCurrentIndex(clamped)
        if play_sfx and changed:
            self._sfx.play("button_blip")
        self._sync_nav_state()

    def next_page(self) -> None:
        if self.current_page_index < self.page_count - 1:
            self.go_to_page(self.current_page_index + 1)

    def prev_page(self) -> None:
        if self.current_page_index > 0:
            self.go_to_page(self.current_page_index - 1)

    def position_beside(self, anchor_window: QWidget) -> None:
        """Place the booklet cleanly beside `anchor_window` within the available desktop screen."""
        screen = anchor_window.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail: QRect = screen.availableGeometry()
        ag = anchor_window.frameGeometry()
        w = self.width()
        h = min(self.height(), avail.height() - 24)
        self.resize(w, h)

        right_x = ag.right() + 12
        left_x = ag.left() - w - 12
        if right_x + w <= avail.right():
            target_x = right_x
        elif left_x >= avail.left():
            target_x = left_x
        else:
            target_x = max(avail.left(), avail.right() - w - 12)

        target_y = max(avail.top() + 8, min(ag.top(), avail.bottom() - h - 8))
        self.move(target_x, target_y)

    # -------------------- Internal Helpers --------------------

    def _apply_window_icon(self) -> None:
        ico_path = asset_path("icons", "7br_icon.ico")
        if ico_path.is_file():
            self.setWindowIcon(QIcon(str(ico_path)))
            return
        png_path = asset_path("icons", "7br_icon_256.png")
        if png_path.is_file():
            self.setWindowIcon(QIcon(str(png_path)))

    def _sync_nav_state(self) -> None:
        idx = self.current_page_index
        self._prev_btn.setEnabled(idx > 0)
        self._next_btn.setEnabled(idx < self.page_count - 1)
        if idx == 0:
            self._page_counter_lbl.setText("COVER · PAGE 00 / 07")
        else:
            self._page_counter_lbl.setText(f"PAGE {idx:02d} OF 07")

        for b_idx, btn in enumerate(self._chapter_buttons):
            if b_idx == idx:
                btn.setStyleSheet(
                    f"background-color: {Colors.ACCENT_GOLD}; color: #101018; "
                    f"border: 2px solid #ffffff; font-size: 8px; padding: 6px 6px;"
                )
            else:
                btn.setStyleSheet(
                    f"background-color: {Colors.BG_RAISED}; color: {Colors.TEXT_SECONDARY}; "
                    f"border: 2px solid {Colors.BORDER_MID}; font-size: 8px; padding: 6px 6px;"
                )

    def _load_notes_from_disk(self) -> None:
        if self._notes_edit is None:
            return
        if self._notes_path.is_file():
            try:
                text = self._notes_path.read_text(encoding="utf-8", errors="replace")
                self._notes_edit.blockSignals(True)
                self._notes_edit.setPlainText(text)
                self._notes_edit.blockSignals(False)
            except OSError:
                pass

    def _on_notes_text_changed(self) -> None:
        if self._notes_status_lbl is not None:
            self._notes_status_lbl.setText("SAVING…")
        self._save_timer.start()

    def _persist_notes_to_disk(self) -> None:
        if self._notes_edit is None:
            return
        try:
            self._notes_path.parent.mkdir(parents=True, exist_ok=True)
            self._notes_path.write_text(self._notes_edit.toPlainText(), encoding="utf-8")
            if self._notes_status_lbl is not None:
                self._notes_status_lbl.setText("SAVED LOCALLY")
        except OSError:
            if self._notes_status_lbl is not None:
                self._notes_status_lbl.setText("SESSION ONLY")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._persist_notes_to_disk()
        super().closeEvent(event)

    # -------------------- Booklet Page Builders --------------------

    def _build_cover_page(self) -> QFrame:
        cover = QFrame()
        cover.setObjectName("ManualCover")
        cover.setStyleSheet(
            f"QFrame#ManualCover {{ background-color: #131424; "
            f"border-top: 4px solid {Colors.ACCENT_GOLD}; "
            f"border-left: 6px solid #080810; "
            f"border-right: 4px solid {Colors.ACCENT_GOLD_DARK}; "
            f"border-bottom: 4px solid {Colors.ACCENT_GOLD_DARK}; }}"
        )
        lay = QVBoxLayout(cover)
        lay.setContentsMargins(24, 18, 24, 18)
        lay.setSpacing(10)

        # Classic 90s top red/gold diagonal-feeling header banner
        top_strip = QLabel(f"OFFICIAL INSTRUCTION BOOKLET  ·  MODEL 7BR-v{APP_VERSION}")
        top_strip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_strip.setStyleSheet(
            f"background-color: {_SNES_RED}; color: #fff8e6; "
            f"border: 2px solid {Colors.ACCENT_GOLD}; padding: 6px 10px; "
            f"font-size: 16px; font-weight: bold;"
        )
        lay.addWidget(top_strip)
        lay.addStretch(1)

        logo_path = asset_path("sprites", "7br_logo.png")
        if logo_path.is_file():
            logo_lbl = QLabel()
            logo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            logo_lbl.setStyleSheet("border: none; background: transparent;")
            logo_lbl.setPixmap(
                QPixmap(str(logo_path)).scaled(
                    168,
                    168,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            lay.addWidget(logo_lbl)

        title_lbl = QLabel(APP_TITLE_DISPLAY)
        title_lbl.setProperty("role", "heroTitle")
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setStyleSheet("border: none; background: transparent;")
        lay.addWidget(title_lbl)

        tag_lbl = QLabel(f'"{APP_TAGLINE}"')
        tag_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tag_lbl.setStyleSheet(
            f"color: {Colors.ACCENT_CYAN}; background: transparent; border: none; font-size: 24px;"
        )
        lay.addWidget(tag_lbl)

        ribbon = QLabel(f"★  {APP_ATTRIBUTION.upper()}  ★")
        ribbon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ribbon.setStyleSheet(
            f"color: {Colors.ACCENT_GOLD}; background-color: #1d1a0b; "
            f"border: 2px solid {Colors.ACCENT_GOLD_DARK}; padding: 4px 12px; font-size: 17px;"
        )
        lay.addWidget(ribbon)

        stage = BandLineupStage(sprite_size=54, show_labels=False)
        lay.addWidget(stage)

        lay.addStretch(1)

        open_row = QHBoxLayout()
        open_row.addStretch(1)
        open_btn = QPushButton("OPEN BOOKLET ▶")
        open_btn.setProperty("btnVariant", "gold")
        open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        open_btn.setMinimumWidth(220)
        open_btn.clicked.connect(lambda: self.go_to_page(1))
        open_row.addWidget(open_btn)
        open_row.addStretch(1)
        lay.addLayout(open_row)

        seal = QLabel(
            "OFFICIAL SEAL OF PLAYABILITY · YARG · CLONE HERO · ROCK BAND 3"
        )
        seal.setAlignment(Qt.AlignmentFlag.AlignCenter)
        seal.setStyleSheet(
            f"color: {Colors.ACCENT_GOLD}; background-color: #0b0b12; "
            f"border: 2px solid {Colors.ACCENT_GOLD_DARK}; padding: 5px 10px; font-size: 14px;"
        )
        lay.addWidget(seal)
        return cover

    def _build_toc_body(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(10)

        warn_box, warn_lay = _paper_box(
            "IMPORTANT! READ THIS BOOKLET BEFORE ROCKING!", accent=_SNES_RED, fill="#fff4ea"
        )
        warn_lay.addWidget(
            _ink_label(
                "Keep this Instruction Booklet open right next to 7-Bit Rocker while charting! "
                "Your audio files are processed 100% locally on your computer — nothing is ever "
                "uploaded to the cloud. Turn pages anytime with ← / → or click a chapter below.",
                size_px=19,
            )
        )
        lay.addWidget(warn_box)

        toc_box, toc_lay = _paper_box("TABLE OF CONTENTS (CLICK TO JUMP)", accent=_SNES_BLUE)
        chapters = (
            (2, "PAGE 02 — QUICK-START CONTROLS", "3-Step Workflow & Hotkeys"),
            (3, "PAGE 03 — FULL MIX VS. STEMS & LYRICS", "Best Input Prep & .LRC Sync"),
            (4, "PAGE 04 — QUICK DIALS & AUTO-DIAL", "Closed-Loop Calibration vs. 1-10"),
            (5, "PAGE 05 — EXPORT FORMATS & THE LAST BIT", "YARG, Clone Hero, .sng & RB3"),
            (6, "PAGE 06 — MEET THE 7-BIT ROCKER BAND", "7-Member Roster & Instruments"),
            (7, "PAGE 07 — TROUBLESHOOTING & NOTES", "Cache Paths, Tips & Memo Pad"),
        )
        for page_idx, title_txt, sub_txt in chapters:
            btn = QPushButton(f"{title_txt}   ·   {sub_txt}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {_PAPER_CREAM}; color: {_INK_BLACK}; "
                f"border: 2px solid {_INK_BLACK}; text-align: left; padding: 8px 12px; "
                f"font-size: 17px; font-family: 'VT323', 'Consolas', monospace; }} "
                f"QPushButton:hover {{ background-color: #fff2c6; color: {_SNES_RED}; "
                f"border-color: {_SNES_RED}; }}"
            )
            btn.clicked.connect(lambda _=False, i=page_idx: self.go_to_page(i))
            toc_lay.addWidget(btn)
        lay.addWidget(toc_box)
        lay.addStretch(1)
        return w

    def _build_quickstart_body(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(10)

        for badge, title, accent, body in (
            (
                "STEP 1",
                "INSERT YOUR AUDIO CARTRIDGE",
                _SNES_BLUE,
                "Drag & drop any single song file (.mp3, .wav, .ogg, .flac, .m4a) OR a folder "
                "of pre-split stems directly into the Step 1 Cartridge Slot (or use the Browse buttons).",
            ),
            (
                "STEP 2",
                "CHOOSE OUTPUT FOLDER & PLATFORM FORMAT",
                _SNES_GOLD,
                "7BR automatically targets a clean [Track Name] [7BR] folder next to your song "
                "(or your fixed Songs folder from Settings). Pick your output format right in the "
                "dropdown: YARG Folder, Clone Hero + Moonscraper (.chart), Single-File .sng, or RB3.",
            ),
            (
                "STEP 3",
                "OPTIONAL QUICK DIALS & HIT ROCK!",
                _SNES_GREEN,
                "Leave Step 3 collapsed for one-click Auto-Dial charting, or expand it to toggle "
                "instruments, attach an .lrc/.txt lyrics file, or set manual 1–10 difficulty dials. "
                "Click ROCK! and watch the 7BR band jam until STAGE CLEAR! lights up.",
            ),
        ):
            box, b_lay = _paper_box(f"{badge}: {title}", accent=accent)
            b_lay.addWidget(_ink_label(body, size_px=19))
            lay.addWidget(box)

        keys_box, k_lay = _paper_box("CONTROLLER / KEYBOARD SHORTCUTS", accent=_INK_BLACK, fill=_PAPER_PANEL)
        k_lay.addWidget(
            _ink_label(
                "• F1 (Main Window):  Open or raise this Instruction Booklet\n"
                "• ← / →  or  PgUp / PgDn:  Flip booklet pages\n"
                "• HOME / END:  Jump to Cover or Notes back page\n"
                "• ENTER / SPACE (Title & Intro):  Start or skip boot intro",
                size_px=18,
            )
        )
        lay.addWidget(keys_box)
        lay.addStretch(1)
        return w

    def _build_stems_body(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(10)

        mix_box, m_lay = _paper_box("OPTION A: FULL MIX AUDIO (.MP3 / .WAV / .OGG / .FLAC / .M4A)", accent=_SNES_BLUE)
        m_lay.addWidget(
            _ink_label(
                "• Fastest drop-and-rock workflow — drop any stereo mix file.\n"
                "• 7BR automatically runs local 6-stem separation (drums, bass, guitar, piano, "
                "vocals, other) and caches the stems in your local AppData folder for instant re-charts.\n"
                "• Tip: First-ever full-mix run caches separation model weights locally.",
                size_px=19,
            )
        )
        lay.addWidget(mix_box)

        stems_box, s_lay = _paper_box("OPTION B: PRE-SPLIT STEMS FOLDER (HIGHEST ACCURACY)", accent=_SNES_GREEN)
        s_lay.addWidget(
            _ink_label(
                "• Drop any folder containing separated audio stems (4-stem, 6-stem Demucs / "
                "BS-Roformer-SW, or 12-stem exports).\n"
                "• Isolated stems deliver the cleanest guitar solos, kick/snare separation, and Pro Keys.\n"
                "• Keep instrument keywords in filenames (guitar, bass, drums, piano/keys, vocals).",
                size_px=19,
            )
        )
        lay.addWidget(stems_box)

        lyr_box, l_lay = _paper_box("VOCAL LYRICS (.LRC / .TXT) TIPS", accent=_SNES_RED, fill="#fff6eb")
        l_lay.addWidget(
            _ink_label(
                "• Place a matching .lrc (synced) or .txt (plain) file next to your audio or inside "
                "your stems folder — 7BR detects it automatically!\n"
                "• You can also pick any .lrc/.txt file manually inside Step 3 Quick Dials.",
                size_px=19,
            )
        )
        lay.addWidget(lyr_box)

        tier_box, t_lay = _paper_box("QUALITY TIERS & PER-TRACK TIME ESTIMATES (RYZEN 7 8745HS BASELINE)", accent=_SNES_GOLD, fill="#fffbf0")
        t_lay.addWidget(
            _ink_label(
                "Typical 3.5–4.5 min song (baseline: AMD Ryzen 7 8745HS CPU, 32 GB RAM, no NVIDIA GPU):\n"
                "• Tier 1 — Standard (Offline CPU · HTDemucs 6-Stem): ~3–5 min sep + ~45–90s DSP = ~4–6.5 min\n"
                "• Tier 2 — Studio 6-Stem (BS-Roformer-SW GPU): ~30–60s (Colab T4) / ~20–35s (Modal L4 or LAN RTX) + ~45–90s DSP = ~1.5–2.5 min\n"
                "• Tier 3 — Flagship 12-Stem (Meta DeFormer): ~1.5–3 min (Modal H100) / ~3–5 min (Colab A100) + ~45–90s DSP = ~2.5–6.5 min\n"
                "  (Requires 23+ GB VRAM + bf16 A100/H100 for full speed; free 16 GB Colab T4 drops to ~25–30+ min/song — use T4 for Tier 2 instead.)\n"
                "• Studio Multitracks / Pre-Split Stems: 0s sep + ~45–90s DSP = ~1–1.5 min (also applies to cached re-charts & dial tweaks!)",
                size_px=18,
            )
        )
        lay.addWidget(tier_box)
        lay.addStretch(1)
        return w

    def _build_dials_body(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(10)

        auto_box, a_lay = _paper_box("CLOSED-LOOP AUTO-DIAL (RECOMMENDED DEFAULT)", accent=_SNES_GREEN)
        a_lay.addWidget(
            _ink_label(
                "By default, Auto-Dial measures your song's real note-per-second density, chord "
                "patterns, and stamina spikes, then automatically calibrates the best density dial "
                "for Guitar, Bass, Drums, and Keys — zero guesswork needed.",
                size_px=19,
            )
        )
        lay.addWidget(auto_box)

        man_box, mn_lay = _paper_box("MANUAL 1–10 DIFFICULTY DIALS", accent=_SNES_BLUE)
        mn_lay.addWidget(
            _ink_label(
                "Uncheck Auto-Dial in Step 3 to steer chart density manually (or fine-tune each "
                "instrument individually). Every chart still generates all 4 difficulties (EMHX):",
                size_px=19,
            )
        )
        tiers = _ink_label(
            "• 1–2  CHILL / EASY       — Relaxed pockets, sparse chord accents\n"
            "• 3–4  CASUAL / STANDARD  — Clean rhythm grooves, approachable runs\n"
            "• 5–6  BALANCED / ENERGY  — Classic Harmonix-style chart pacing\n"
            "• 7–8  HARD / SHREDDER    — Tighter 16th subdivisions & denser solos\n"
            "• 9–10 EXPERT+ / OVERDRIVE — Maximum detail & full acoustic nuance",
            color=_SNES_BLUE,
            size_px=18,
            bold=False,
        )
        mn_lay.addWidget(tiers)
        lay.addWidget(man_box)
        lay.addStretch(1)
        return w

    def _build_formats_body(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(9)

        fmt_box, f_lay = _paper_box("CHOOSING YOUR EXPORT FORMAT (STEP 2 & SETTINGS)", accent=_SNES_BLUE)
        f_lay.addWidget(
            _ink_label(
                "1. YARG SONG FOLDER (Default): Writes 480-PPQN notes.mid + multi-stem .ogg + "
                "song.ini + album.png. Copy folder into your YARG Songs directory and Scan Songs.\n\n"
                "2. CLONE HERO + MOONSCRAPER (.CHART + .MID): Writes both notes.mid AND a synced "
                "480-resolution notes.chart (Pro Drum cymbals 66/67/68, 2x Kick 32, Star Power, HOPOs).\n\n"
                "3. SINGLE-FILE .SNG PACKAGE: Packs audio stems, album art, metadata & chart into "
                "one portable .sng file (drag & drop into YARG or Clone Hero v1.1+).\n\n"
                "4. ROCK BAND 3 AUTHORING PACK: Strict Magma/CARV-compliant notes.mid + stems for "
                "REAPER, Magma, or C3.",
                size_px=18,
            )
        )
        lay.addWidget(fmt_box)

        last_box, lb_lay = _paper_box('THE "LAST BIT" PHILOSOPHY (90%+ -> 100%)', accent=_SNES_GOLD, fill="#fff8e0")
        lb_lay.addWidget(
            _ink_label(
                "7-Bit Rocker does the heavy lifting — tempo mapping, beat grids, 4-difficulty "
                "reductions, CARV checks, and vocals — getting you 90%+ there in minutes. On STAGE "
                "CLEAR!, click CHARTER NOTES to review AutoCharter's summary, then open notes.chart "
                "or notes.mid in Moonscraper or REAPER to add your personal 8th-bit flourishes and solos!",
                size_px=18,
            )
        )
        lay.addWidget(last_box)
        lay.addStretch(1)
        return w

    def _build_band_body(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(7)

        intro_lbl = _ink_label(
            "Every member of the 7BR concert lineup takes the spotlight on stage while your track compiles:",
            size_px=18,
        )
        lay.addWidget(intro_lbl)

        for role, name, role_tag, bio in _BAND_ROSTER_BIOS:
            card = QFrame()
            card.setObjectName("BandBioCard")
            card.setStyleSheet(
                f"QFrame#BandBioCard {{ background-color: {_PAPER_HIGHLIGHT}; "
                f"border: 2px solid {_INK_BLACK}; }}"
            )
            c_lay = QHBoxLayout(card)
            c_lay.setContentsMargins(8, 5, 10, 5)
            c_lay.setSpacing(10)

            portrait = QLabel()
            portrait.setFixedSize(56, 56)
            portrait.setAlignment(Qt.AlignmentFlag.AlignCenter)
            portrait.setStyleSheet(
                f"background-color: #161626; border: 2px solid {_INK_BLACK};"
            )
            png = asset_path("band", f"{role}.png")
            if png.is_file():
                portrait.setPixmap(
                    QPixmap(str(png)).scaled(
                        50,
                        50,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
            c_lay.addWidget(portrait)

            text_col = QVBoxLayout()
            text_col.setSpacing(1)
            text_col.addWidget(
                _ink_label(f"{name}  ·  {role_tag}", color=_SNES_RED, size_px=17, bold=True, wrap=True)
            )
            text_col.addWidget(_ink_label(bio, size_px=17))
            c_lay.addLayout(text_col, stretch=1)
            lay.addWidget(card)

        lay.addStretch(1)
        return w

    def _build_notes_body(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 6, 4, 6)
        lay.setSpacing(10)

        qa_box, qa_lay = _paper_box("QUICK TROUBLESHOOTING", accent=_SNES_BLUE)
        qa_lay.addWidget(
            _ink_label(
                f"• First Full-Mix Run Slow? Stem weights cache once under:\n  {local_appdata_root()}\n"
                "• Need to Abort? Click CANCEL JOB anytime to terminate child processes cleanly.\n"
                "• Offline Mode? 100% of charting & exports work with zero internet connection.",
                size_px=18,
            )
        )
        lay.addWidget(qa_box)

        notes_hdr = QHBoxLayout()
        notes_hdr.addWidget(
            _ink_label("NOTES (YOUR PERSONAL CARTRIDGE MEMO PAD)", color=_SNES_RED, size_px=18, bold=True, wrap=False)
        )
        notes_hdr.addStretch(1)
        self._notes_status_lbl = _ink_label("SAVED LOCALLY", color=_SNES_GREEN, size_px=15, bold=True, wrap=False)
        notes_hdr.addWidget(self._notes_status_lbl)
        lay.addLayout(notes_hdr)

        self._notes_edit = _RuledNotesEdit()
        self._notes_edit.setMinimumHeight(260)
        self._notes_edit.textChanged.connect(self._on_notes_text_changed)
        lay.addWidget(self._notes_edit, stretch=1)
        return w
