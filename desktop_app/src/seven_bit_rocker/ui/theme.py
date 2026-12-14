"""Retro SNES 16-bit palette, bundled pixel font loader, and Qt Style Sheet (QSS)."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QFont, QFontDatabase

from ..runtime.paths import asset_path


class Colors:
    """High-contrast 16-bit CRT & arcade color tokens."""

    BG_CRT = "#14141f"
    BG_PANEL = "#1e1e2e"
    BG_RAISED = "#282840"
    BG_SUNKEN = "#0d0d16"
    BG_HOVER = "#323252"

    BORDER_OUTER = "#08080f"
    BORDER_LIGHT = "#545882"
    BORDER_MID = "#393c5e"
    BORDER_DARK = "#0c0c15"

    TEXT_PRIMARY = "#f2f4ff"
    TEXT_SECONDARY = "#b8bfd8"
    TEXT_MUTED = "#7d85a6"

    ACCENT_GOLD = "#ffd700"
    ACCENT_GOLD_DARK = "#9e7a00"
    ACCENT_CYAN = "#00f0ff"
    ACCENT_CYAN_DARK = "#007c8a"
    ACCENT_GREEN = "#39ff14"
    ACCENT_GREEN_DARK = "#1a7a08"
    ACCENT_RED = "#ff3860"
    ACCENT_RED_DARK = "#8c1430"
    ACCENT_ORANGE = "#ff8c00"
    ACCENT_BLUE = "#2894ff"


@dataclass(frozen=True)
class LoadedFonts:
    """Resolved font family names after registering bundled TTFs."""

    pixel_header: str
    pixel_body: str
    mono_fallback: str = "Consolas"

    def header_font(self, pixel_size: int = 12, bold: bool = False) -> QFont:
        f = QFont(self.pixel_header)
        f.setPixelSize(pixel_size)
        f.setBold(bold)
        return f

    def body_font(self, pixel_size: int = 20) -> QFont:
        f = QFont(self.pixel_body)
        f.setPixelSize(pixel_size)
        return f


def load_retro_fonts() -> LoadedFonts:
    """Load bundled Press Start 2P and VT323 fonts with safe monospace fallbacks."""
    header_family = "Consolas"
    body_family = "Consolas"

    p2p_path = asset_path("fonts", "PressStart2P-Regular.ttf")
    if p2p_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(p2p_path))
        if font_id != -1:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                header_family = families[0]

    vt_path = asset_path("fonts", "VT323-Regular.ttf")
    if vt_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(vt_path))
        if font_id != -1:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                body_family = families[0]

    return LoadedFonts(pixel_header=header_family, pixel_body=body_family)


def build_stylesheet(fonts: LoadedFonts) -> str:
    """Return the complete SNES 16-bit QSS stylesheet (zero rounded corners)."""
    hdr = fonts.pixel_header
    body = fonts.pixel_body
    # VT323 renders smaller per px than Consolas, so adjust body sizing if fallback occurred
    is_vt = body.lower().startswith("vt323")
    body_md = "21px" if is_vt else "14px"
    body_sm = "18px" if is_vt else "12px"
    body_lg = "25px" if is_vt else "16px"

    return f"""
    * {{
        border-radius: 0px;
        outline: none;
    }}

    QMainWindow, QDialog {{
        background-color: {Colors.BG_CRT};
        color: {Colors.TEXT_PRIMARY};
    }}

    QWidget {{
        color: {Colors.TEXT_PRIMARY};
        font-family: "{body}", "Consolas", "Courier New", monospace;
        font-size: {body_md};
    }}

    /* ---------- Header & Footer Bars ---------- */
    QFrame#TopHeaderBar {{
        background-color: {Colors.BG_PANEL};
        border-top: 2px solid {Colors.BORDER_LIGHT};
        border-left: 2px solid {Colors.BORDER_LIGHT};
        border-right: 2px solid {Colors.BORDER_DARK};
        border-bottom: 3px solid {Colors.ACCENT_GOLD};
    }}

    QLabel#HeaderTitle {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 16px;
        color: {Colors.ACCENT_GOLD};
        letter-spacing: 1px;
    }}

    QLabel#HeaderTagline {{
        font-family: "{body}", "Consolas", monospace;
        font-size: {body_sm};
        color: {Colors.ACCENT_CYAN};
    }}

    QFrame#StatusFooterBar {{
        background-color: {Colors.BG_SUNKEN};
        border-top: 2px solid {Colors.BORDER_MID};
    }}

    QLabel#FooterText {{
        font-family: "{body}", "Consolas", monospace;
        font-size: {body_sm};
        color: {Colors.TEXT_MUTED};
    }}

    QLabel#FooterBadge {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 8px;
        color: {Colors.ACCENT_GREEN};
        background-color: #102412;
        border: 2px solid {Colors.ACCENT_GREEN_DARK};
        padding: 3px 6px;
    }}

    QLabel#PreviewModeBadge {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 8px;
        color: {Colors.ACCENT_GOLD};
        background-color: #26200b;
        border: 2px solid {Colors.ACCENT_GOLD_DARK};
        padding: 3px 6px;
    }}

    /* ---------- Beveled 16-bit Panels ---------- */
    QFrame[panelStyle="cartridge"] {{
        background-color: {Colors.BG_PANEL};
        border-top: 3px solid {Colors.BORDER_LIGHT};
        border-left: 3px solid {Colors.BORDER_LIGHT};
        border-right: 3px solid {Colors.BORDER_DARK};
        border-bottom: 3px solid {Colors.BORDER_DARK};
    }}

    QFrame[panelStyle="sunken"] {{
        background-color: {Colors.BG_SUNKEN};
        border-top: 3px solid {Colors.BORDER_DARK};
        border-left: 3px solid {Colors.BORDER_DARK};
        border-right: 3px solid {Colors.BORDER_LIGHT};
        border-bottom: 3px solid {Colors.BORDER_LIGHT};
    }}

    QFrame[panelStyle="stageClear"] {{
        background-color: #0f2114;
        border-top: 3px solid {Colors.ACCENT_GREEN};
        border-left: 3px solid {Colors.ACCENT_GREEN};
        border-right: 3px solid {Colors.ACCENT_GREEN_DARK};
        border-bottom: 3px solid {Colors.ACCENT_GREEN_DARK};
    }}

    /* ---------- Update Marquee Banner ---------- */
    QFrame#UpdateBanner {{
        background-color: #2a2107;
        border-top: 3px solid {Colors.ACCENT_GOLD};
        border-left: 3px solid {Colors.ACCENT_GOLD};
        border-right: 3px solid {Colors.ACCENT_GOLD_DARK};
        border-bottom: 3px solid {Colors.ACCENT_GOLD_DARK};
    }}

    QFrame#UpdateBanner:hover {{
        background-color: #3a2e0a;
    }}

    QPushButton#UpdateBannerLink {{
        background-color: transparent;
        border: none;
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 10px;
        color: {Colors.ACCENT_GOLD};
        padding: 8px 6px;
        text-align: center;
    }}

    QPushButton#UpdateBannerDismiss {{
        background-color: #1c1605;
        color: {Colors.ACCENT_GOLD};
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 9px;
        border: 2px solid {Colors.ACCENT_GOLD_DARK};
        padding: 4px 7px;
    }}

    QPushButton#UpdateBannerDismiss:hover {{
        background-color: {Colors.ACCENT_GOLD};
        color: {Colors.BG_CRT};
    }}

    /* ---------- Pixel Typography Roles ---------- */
    QLabel[role="sectionTitle"] {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 11px;
        color: {Colors.ACCENT_CYAN};
    }}

    QLabel[role="stepTag"] {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 9px;
        color: {Colors.BG_CRT};
        background-color: {Colors.ACCENT_GOLD};
        padding: 4px 7px;
    }}

    QLabel[role="heroTitle"] {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 24px;
        color: {Colors.ACCENT_GOLD};
    }}

    QLabel[role="arcadeHeadline"] {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 15px;
        color: {Colors.ACCENT_GOLD};
    }}

    QLabel[role="stageClearTitle"] {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 18px;
        color: {Colors.ACCENT_GREEN};
    }}

    QLabel[role="stageStatus"] {{
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 12px;
        color: {Colors.ACCENT_CYAN};
    }}

    QLabel[role="muted"] {{
        color: {Colors.TEXT_MUTED};
        font-size: {body_sm};
    }}

    QLabel[role="bodyLarge"] {{
        color: {Colors.TEXT_PRIMARY};
        font-size: {body_lg};
    }}

    QLabel[role="pathReadout"] {{
        background-color: {Colors.BG_SUNKEN};
        color: {Colors.ACCENT_CYAN};
        border-top: 2px solid {Colors.BORDER_DARK};
        border-left: 2px solid {Colors.BORDER_DARK};
        border-right: 2px solid {Colors.BORDER_LIGHT};
        border-bottom: 2px solid {Colors.BORDER_LIGHT};
        padding: 6px 10px;
        font-family: "{body}", "Consolas", monospace;
        font-size: {body_md};
    }}

    /* ---------- Arcade Tabs (3 Main Tabs) ---------- */
    QTabWidget::pane {{
        background-color: {Colors.BG_CRT};
        border-top: 3px solid {Colors.ACCENT_CYAN};
        border-left: 3px solid {Colors.BORDER_MID};
        border-right: 3px solid {Colors.BORDER_DARK};
        border-bottom: 3px solid {Colors.BORDER_DARK};
        top: -2px;
    }}

    QTabBar::tab {{
        background-color: {Colors.BG_PANEL};
        color: {Colors.TEXT_SECONDARY};
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 10px;
        padding: 11px 18px;
        margin-right: 4px;
        border-top: 3px solid {Colors.BORDER_LIGHT};
        border-left: 3px solid {Colors.BORDER_LIGHT};
        border-right: 3px solid {Colors.BORDER_DARK};
        border-bottom: 2px solid {Colors.ACCENT_CYAN};
    }}

    QTabBar::tab:hover {{
        background-color: {Colors.BG_HOVER};
        color: {Colors.TEXT_PRIMARY};
    }}

    QTabBar::tab:selected {{
        background-color: {Colors.BG_CRT};
        color: {Colors.ACCENT_CYAN};
        border-top: 3px solid {Colors.ACCENT_CYAN};
        border-left: 3px solid {Colors.ACCENT_CYAN};
        border-right: 3px solid {Colors.ACCENT_CYAN_DARK};
        border-bottom: 3px solid {Colors.BG_CRT};
    }}

    /* ---------- Tactile 16-bit Buttons ---------- */
    QPushButton {{
        background-color: {Colors.BG_RAISED};
        color: {Colors.TEXT_PRIMARY};
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 10px;
        padding: 9px 14px;
        border-top: 3px solid {Colors.BORDER_LIGHT};
        border-left: 3px solid {Colors.BORDER_LIGHT};
        border-right: 3px solid {Colors.BORDER_DARK};
        border-bottom: 3px solid {Colors.BORDER_DARK};
    }}

    QPushButton:hover {{
        background-color: {Colors.BG_HOVER};
        border-top: 3px solid {Colors.ACCENT_CYAN};
        border-left: 3px solid {Colors.ACCENT_CYAN};
        color: {Colors.ACCENT_CYAN};
    }}

    QPushButton:pressed {{
        background-color: {Colors.BG_SUNKEN};
        border-top: 3px solid {Colors.BORDER_DARK};
        border-left: 3px solid {Colors.BORDER_DARK};
        border-right: 3px solid {Colors.BORDER_LIGHT};
        border-bottom: 3px solid {Colors.BORDER_LIGHT};
        padding-top: 11px;
        padding-left: 16px;
        padding-bottom: 7px;
        padding-right: 12px;
    }}

    QPushButton:disabled {{
        background-color: #191926;
        color: #555978;
        border-top: 3px solid #2b2d42;
        border-left: 3px solid #2b2d42;
        border-right: 3px solid #0e0e17;
        border-bottom: 3px solid #0e0e17;
    }}

    QPushButton[btnVariant="compact"] {{
        font-size: 8px;
        padding: 6px 10px;
    }}

    QPushButton[btnVariant="rock"] {{
        background-color: #178a0a;
        color: #ffffff;
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 16px;
        padding: 16px 28px;
        border-top: 4px solid {Colors.ACCENT_GREEN};
        border-left: 4px solid {Colors.ACCENT_GREEN};
        border-right: 4px solid #0a4204;
        border-bottom: 4px solid #0a4204;
    }}

    QPushButton[btnVariant="rock"]:hover {{
        background-color: #1fa810;
        color: #ffffd0;
        border-top: 4px solid #96ff80;
        border-left: 4px solid #96ff80;
    }}

    QPushButton[btnVariant="rock"]:pressed {{
        background-color: #116607;
        border-top: 4px solid #083303;
        border-left: 4px solid #083303;
        border-right: 4px solid {Colors.ACCENT_GREEN};
        border-bottom: 4px solid {Colors.ACCENT_GREEN};
        padding-top: 18px;
        padding-bottom: 14px;
    }}

    QPushButton[btnVariant="rock"]:disabled {{
        background-color: #1c2420;
        color: #566b5c;
        border-top: 4px solid #2d3b32;
        border-left: 4px solid #2d3b32;
        border-right: 4px solid #101512;
        border-bottom: 4px solid #101512;
    }}

    QPushButton[btnVariant="gold"] {{
        background-color: #b88a00;
        color: #101018;
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 11px;
        padding: 11px 18px;
        border-top: 3px solid #ffe866;
        border-left: 3px solid #ffe866;
        border-right: 3px solid #5e4600;
        border-bottom: 3px solid #5e4600;
    }}

    QPushButton[btnVariant="gold"]:hover {{
        background-color: {Colors.ACCENT_GOLD};
        color: #0b0b12;
    }}

    QPushButton[btnVariant="gold"]:pressed {{
        background-color: #8c6900;
        border-top: 3px solid #5e4600;
        border-left: 3px solid #5e4600;
        border-right: 3px solid #ffe866;
        border-bottom: 3px solid #ffe866;
    }}

    QPushButton[btnVariant="danger"] {{
        background-color: #6b1529;
        color: #ffdce3;
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 9px;
        padding: 8px 14px;
        border-top: 3px solid {Colors.ACCENT_RED};
        border-left: 3px solid {Colors.ACCENT_RED};
        border-right: 3px solid #380914;
        border-bottom: 3px solid #380914;
    }}

    QPushButton[btnVariant="danger"]:hover {{
        background-color: {Colors.ACCENT_RED};
        color: #ffffff;
    }}

    QPushButton[btnVariant="drawerToggle"] {{
        background-color: {Colors.BG_PANEL};
        color: {Colors.TEXT_SECONDARY};
        text-align: left;
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 9px;
        padding: 9px 12px;
        border: 2px solid {Colors.BORDER_MID};
    }}

    QPushButton[btnVariant="drawerToggle"]:hover {{
        border-color: {Colors.ACCENT_GOLD};
        color: {Colors.ACCENT_GOLD};
    }}

    /* ---------- Cartridge Drop Bay ---------- */
    QFrame#CartridgeDropZone {{
        background-color: {Colors.BG_SUNKEN};
        border: 3px dashed {Colors.BORDER_LIGHT};
    }}

    QFrame#CartridgeDropZone[dropState="dragOver"] {{
        background-color: #102430;
        border: 3px solid {Colors.ACCENT_CYAN};
    }}

    QFrame#CartridgeDropZone[dropState="loaded"] {{
        background-color: #131c29;
        border-top: 3px solid {Colors.ACCENT_CYAN};
        border-left: 3px solid {Colors.ACCENT_CYAN};
        border-right: 3px solid {Colors.ACCENT_CYAN_DARK};
        border-bottom: 3px solid {Colors.ACCENT_CYAN_DARK};
    }}

    /* ---------- Checkboxes & Retro Sliders ---------- */
    QCheckBox {{
        spacing: 8px;
        font-family: "{hdr}", "Consolas", monospace;
        font-size: 9px;
        color: {Colors.TEXT_PRIMARY};
    }}

    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        background-color: {Colors.BG_SUNKEN};
        border-top: 2px solid {Colors.BORDER_DARK};
        border-left: 2px solid {Colors.BORDER_DARK};
        border-right: 2px solid {Colors.BORDER_LIGHT};
        border-bottom: 2px solid {Colors.BORDER_LIGHT};
    }}

    QCheckBox::indicator:checked {{
        background-color: {Colors.ACCENT_GREEN};
        border: 2px solid #ffffff;
    }}

    QRadioButton {{
        spacing: 8px;
        color: {Colors.TEXT_PRIMARY};
        font-size: {body_md};
    }}

    QRadioButton::indicator {{
        width: 16px;
        height: 16px;
        background-color: {Colors.BG_SUNKEN};
        border-top: 2px solid {Colors.BORDER_DARK};
        border-left: 2px solid {Colors.BORDER_DARK};
        border-right: 2px solid {Colors.BORDER_LIGHT};
        border-bottom: 2px solid {Colors.BORDER_LIGHT};
    }}

    QRadioButton::indicator:checked {{
        background-color: {Colors.ACCENT_CYAN};
        border: 2px solid #ffffff;
    }}

    QSlider::groove:horizontal {{
        height: 12px;
        background-color: {Colors.BG_SUNKEN};
        border-top: 2px solid {Colors.BORDER_DARK};
        border-left: 2px solid {Colors.BORDER_DARK};
        border-right: 2px solid {Colors.BORDER_LIGHT};
        border-bottom: 2px solid {Colors.BORDER_LIGHT};
    }}

    QSlider::sub-page:horizontal {{
        background-color: {Colors.ACCENT_GOLD};
        border: 1px solid {Colors.ACCENT_GOLD_DARK};
    }}

    QSlider::handle:horizontal {{
        background-color: {Colors.ACCENT_CYAN};
        border-top: 2px solid #ffffff;
        border-left: 2px solid #ffffff;
        border-right: 2px solid {Colors.ACCENT_CYAN_DARK};
        border-bottom: 2px solid {Colors.ACCENT_CYAN_DARK};
        width: 16px;
        margin: -4px 0px;
    }}

    /* ---------- Beveled 16-bit ComboBox ---------- */
    QComboBox {{
        background-color: {Colors.BG_SUNKEN};
        color: {Colors.ACCENT_GOLD};
        font-family: "{body}", "Consolas", monospace;
        font-size: {body_md};
        padding: 5px 12px;
        border-top: 2px solid {Colors.BORDER_DARK};
        border-left: 2px solid {Colors.BORDER_DARK};
        border-right: 2px solid {Colors.BORDER_LIGHT};
        border-bottom: 2px solid {Colors.BORDER_LIGHT};
    }}

    QComboBox:hover, QComboBox:focus {{
        border: 2px solid {Colors.ACCENT_CYAN};
        color: #ffffff;
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        border-left: 2px solid {Colors.BORDER_MID};
        width: 28px;
        background-color: {Colors.BG_RAISED};
    }}

    QComboBox::down-arrow {{
        width: 0px;
        height: 0px;
        border-left: 5px solid transparent;
        border-right: 5px solid transparent;
        border-top: 6px solid {Colors.ACCENT_GOLD};
    }}

    QComboBox QAbstractItemView {{
        background-color: {Colors.BG_PANEL};
        color: {Colors.TEXT_PRIMARY};
        selection-background-color: {Colors.BG_HOVER};
        selection-color: {Colors.ACCENT_CYAN};
        border: 2px solid {Colors.ACCENT_CYAN};
        padding: 4px;
    }}

    /* ---------- Beveled 16-bit Text Input ---------- */
    QLineEdit {{
        background-color: {Colors.BG_SUNKEN};
        color: {Colors.TEXT_PRIMARY};
        selection-background-color: {Colors.ACCENT_CYAN_DARK};
        selection-color: #ffffff;
        font-family: "{body}", "Consolas", monospace;
        font-size: {body_md};
        padding: 5px 10px;
        border-top: 2px solid {Colors.BORDER_DARK};
        border-left: 2px solid {Colors.BORDER_DARK};
        border-right: 2px solid {Colors.BORDER_LIGHT};
        border-bottom: 2px solid {Colors.BORDER_LIGHT};
    }}

    QLineEdit:hover {{
        border: 2px solid {Colors.BORDER_LIGHT};
    }}

    QLineEdit:focus {{
        border: 2px solid {Colors.ACCENT_CYAN};
        color: #ffffff;
    }}

    QLineEdit:disabled {{
        background-color: {Colors.BG_CRT};
        color: {Colors.TEXT_MUTED};
        border: 2px solid {Colors.BORDER_DARK};
    }}

    /* ---------- Console Log & Scroll Areas ---------- */
    QPlainTextEdit#DspLogConsole {{
        background-color: #08080f;
        color: {Colors.ACCENT_GREEN};
        border-top: 2px solid {Colors.BORDER_DARK};
        border-left: 2px solid {Colors.BORDER_DARK};
        border-right: 2px solid {Colors.BORDER_LIGHT};
        border-bottom: 2px solid {Colors.BORDER_LIGHT};
        font-family: "{body}", "Consolas", monospace;
        font-size: {body_sm};
        padding: 6px;
    }}

    QScrollArea {{
        background-color: transparent;
        border: none;
    }}

    QScrollBar:vertical {{
        background-color: {Colors.BG_SUNKEN};
        width: 14px;
        border: 2px solid {Colors.BORDER_DARK};
    }}

    QScrollBar::handle:vertical {{
        background-color: {Colors.BORDER_MID};
        border-top: 2px solid {Colors.BORDER_LIGHT};
        border-left: 2px solid {Colors.BORDER_LIGHT};
        border-right: 2px solid {Colors.BORDER_DARK};
        border-bottom: 2px solid {Colors.BORDER_DARK};
        min-height: 28px;
    }}

    QScrollBar::handle:vertical:hover {{
        background-color: {Colors.ACCENT_CYAN_DARK};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """
