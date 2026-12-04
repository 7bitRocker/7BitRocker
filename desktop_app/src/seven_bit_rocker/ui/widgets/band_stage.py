"""Animated 7-Bit Rocker Band stage widgets powered by transparent PNGs and QMovie GIFs."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QMovie, QPainter, QPaintEvent, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout

from ...runtime.paths import asset_path
from ..theme import Colors

# Canonical 7-member stadium stage roster (matching the 7BR concert intro video)
BAND_LINEUP: tuple[tuple[str, str, str], ...] = (
    ("keys", "KEYS", Colors.ACCENT_CYAN),
    ("bass", "BASS", Colors.ACCENT_RED),
    ("guitar_lead", "LEAD GTR", Colors.ACCENT_GREEN),
    ("drums", "7BR DRUMS", Colors.ACCENT_GOLD),
    ("vocals_pop", "POP VOX", Colors.ACCENT_ORANGE),
    ("vocals_punk", "PUNK VOX", Colors.ACCENT_ORANGE),
    ("guitar_rhythm", "RHYTHM", Colors.ACCENT_GREEN),
)

BAND_STAGE_CYCLE: tuple[tuple[str, str], ...] = (
    ("drums", "7BR DRUMS"),
    ("guitar_lead", "LEAD GUITAR"),
    ("guitar_rhythm", "RHYTHM GUITAR"),
    ("bass", "BASS GROOVE"),
    ("keys", "SYNTH & KEYS"),
    ("vocals_punk", "PUNK VOCALS"),
    ("vocals_pop", "POP VOCALS"),
    ("bass_celebrate", "ROCK ON!"),
)

INSTRUMENT_TO_BAND_ROLE: dict[str, str] = {
    "guitar": "guitar_lead",
    "bass": "bass",
    "drums": "drums",
    "keys": "keys",
    "vocals": "vocals_punk",
}


def resolve_band_role_for_stage(stage_text: str) -> tuple[str, str]:
    """Map plain-English DSP stage text to the matching animated band member."""
    lower = stage_text.lower()
    if "rhythm" in lower:
        return "guitar_rhythm", "RHYTHM GUITAR"
    if "guitar" in lower or "solo" in lower or "viterbi" in lower:
        return "guitar_lead", "LEAD GUITAR"
    if "bass" in lower:
        return "bass", "BASS GROOVE"
    if "drum" in lower or "tempo" in lower or "beat" in lower or "kick" in lower or "meter" in lower:
        return "drums", "7BR DRUMS"
    if "key" in lower or "synth" in lower or "piano" in lower:
        return "keys", "SYNTH & KEYS"
    if "vocal" in lower or "melody" in lower or "sing" in lower or "encoding" in lower:
        return "vocals_punk", "VOCALS"
    if "chart" in lower or "writing" in lower or "clear" in lower or "exporting" in lower or "audit" in lower:
        return "bass_celebrate", "FINALIZING CHART"
    if "separating" in lower or "stem" in lower or "spectral" in lower or "onset" in lower:
        return "guitar_rhythm", "AUDIO STEMS"
    return "drums", "7BR BAND"


class BandSpriteWidget(QLabel):
    """Displays a transparent 7BR band member as either a live looping GIF or static PNG."""

    def __init__(self, size: int = 148, parent=None) -> None:
        super().__init__(parent)
        self._display_size = size
        self._role = "drums"
        self._movie: QMovie | None = None
        self._playing = False
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(size + 8, size + 8)
        self.setStyleSheet("background-color: transparent; border: none;")

    @property
    def current_role(self) -> str:
        return self._role

    def set_role(self, role: str, animated: bool = True, start_frame: int = 0) -> None:
        """Switch to a band member sprite, optionally playing their looping GIF."""
        self.stop()
        self._role = role

        if animated:
            gif_path = asset_path("band", f"{role}_anim.gif")
            if gif_path.is_file():
                movie = QMovie(str(gif_path))
                if movie.isValid():
                    movie.setCacheMode(QMovie.CacheMode.CacheAll)
                    movie.setScaledSize(QSize(self._display_size, self._display_size))
                    self._movie = movie
                    self.setMovie(movie)
                    if start_frame > 0:
                        movie.jumpToFrame(start_frame)
                    movie.start()
                    self._playing = True
                    return

        # Static crisp PNG fallback (or non-animated portrait mode)
        png_path = asset_path("band", f"{role}.png")
        if not png_path.is_file():
            png_path = asset_path("sprites", "rocker_frame_0.png")
        if png_path.is_file():
            pix = QPixmap(str(png_path)).scaled(
                self._display_size,
                self._display_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.setPixmap(pix)

    def jump_to_peak_frame(self) -> None:
        """Jump an active animation to its mid-clip action burst (handy for static previews)."""
        if self._movie is not None and self._movie.frameCount() > 4:
            self._movie.jumpToFrame(self._movie.frameCount() // 2)

    def stop(self) -> None:
        if self._movie is not None:
            self._movie.stop()
            self.setMovie(None)
            self._movie.deleteLater()
            self._movie = None
        self._playing = False


class BandLineupStage(QFrame):
    """Retro neon-lit SNES concert stage showing the full 7-member 7BR band lineup."""

    def __init__(
        self,
        sprite_size: int = 72,
        show_labels: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("panelStyle", "sunken")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 8)
        layout.setSpacing(4)
        layout.addStretch(1)

        for role, label_text, accent in BAND_LINEUP:
            col = QVBoxLayout()
            col.setSpacing(2)
            col.setAlignment(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter)

            # Give the center 7BR drummer a slight hero scale boost on the stage!
            sz = int(sprite_size * 1.14) if role == "drums" else sprite_size
            img_lbl = QLabel()
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter)
            img_lbl.setStyleSheet("border: none; background: transparent;")
            png = asset_path("band", f"{role}.png")
            if png.is_file():
                pix = QPixmap(str(png)).scaled(
                    sz,
                    sz,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                img_lbl.setPixmap(pix)
            col.addWidget(img_lbl)

            if show_labels:
                tag = QLabel(label_text)
                tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
                tag.setStyleSheet(
                    f"border: none; background: transparent; color: {accent}; font-size: 14px;"
                )
                col.addWidget(tag)

            layout.addLayout(col)

        layout.addStretch(1)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        w, h = self.width(), self.height()

        # Subtle 5-fret arcade stage spotlight dots across the top truss
        lights = (
            Colors.ACCENT_GREEN,
            Colors.ACCENT_RED,
            Colors.ACCENT_GOLD,
            Colors.ACCENT_CYAN,
            Colors.ACCENT_ORANGE,
        )
        n_lights = 10
        for i in range(n_lights):
            lx = int((w - 28) * (i + 0.5) / n_lights) + 14
            painter.fillRect(lx - 4, 4, 8, 3, QColor(lights[i % len(lights)]))

        # Subtle pixel stage floor strip along bottom edge
        painter.fillRect(4, h - 7, w - 8, 3, QColor("#2a2c48"))
        painter.end()
