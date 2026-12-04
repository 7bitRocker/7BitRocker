"""Console-style multi-clip startup intro video player with smooth fade-out to black.

Plays the startup sequence seamlessly inside one frameless 16-bit CRT bezel:
  1. assets/video/7br_intro.mp4       (CRT dedication + TV power-off collapse)
  2. assets/video/7br_band_intro.mp4  (7BR pixel band stage intro -> fade out to black)

Uses PySide6 QtMultimedia's native Windows Media Foundation backend (lean & synced
stereo audio), painting frames onto a crisp QWidget via QVideoSink with a hardware-
smooth alpha fade-to-black overlay + matching audio volume fade-out.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
)
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..runtime.paths import asset_path
from ..version import APP_TITLE_DISPLAY
from .theme import Colors

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoFrame, QVideoSink

    _HAS_MULTIMEDIA = True
except Exception:  # pragma: no cover - defensive fallback if multimedia unavailable
    _HAS_MULTIMEDIA = False


def default_intro_playlist() -> list[Path]:
    """Return all available bundled startup intro videos in playback order."""
    candidates = [
        asset_path("video", "7br_intro.mp4"),
        asset_path("video", "7br_band_intro.mp4"),
    ]
    return [p for p in candidates if p.is_file()]


class _VideoCanvas(QWidget):
    """Lightweight QWidget that paints decoded QVideoFrame images + smooth black fade overlay."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._frame_image: QImage | None = None
        self._fade_black: float = 0.0  # 0.0 = fully visible, 1.0 = solid pitch black
        self.setMinimumSize(864, 486)
        self.setFixedSize(928, 522)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def fade_black(self) -> float:
        return self._fade_black

    def set_fade_black(self, alpha: float) -> None:
        clamped = max(0.0, min(1.0, float(alpha)))
        if abs(clamped - self._fade_black) > 0.002:
            self._fade_black = clamped
            self.update()

    def set_image(self, image: QImage | None) -> None:
        self._frame_image = image
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#000000"))

        if self._frame_image is not None and not self._frame_image.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            scaled = self._frame_image.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawImage(x, y, scaled)

        if self._fade_black > 0.001:
            painter.fillRect(self.rect(), QColor(0, 0, 0, int(round(self._fade_black * 255))))

        painter.end()


class IntroVideoDialog(QDialog):
    """Frameless retro console boot video sequence with fade-to-black finale & skip controls."""

    BASE_VOLUME = 0.85
    OUTRO_FADE_MS = 1200  # Smooth video + audio fade-out over the last 1.2s of the final clip

    def __init__(
        self,
        video_paths: Sequence[Path] | None = None,
        muted: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._playlist: list[Path] = (
            [Path(p) for p in video_paths if Path(p).is_file()]
            if video_paths is not None
            else default_intro_playlist()
        )
        self._clip_index = 0
        self._clip_generation = 0
        self._muted = muted
        self._received_frame = False
        self._clip_duration_ms = 0
        self._advancing = False
        self._finishing_fade = False
        self._multimedia_ready = self._probe_multimedia()

        self._player: QMediaPlayer | None = None
        self._audio: QAudioOutput | None = None
        self._sink: QVideoSink | None = None

        self.setWindowTitle(f"{APP_TITLE_DISPLAY} — Intro")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        bezel = QFrame()
        bezel.setObjectName("IntroBezel")
        bezel.setStyleSheet(
            f"QFrame#IntroBezel {{ background-color: #08080f; "
            f"border-top: 4px solid {Colors.ACCENT_GOLD}; "
            f"border-left: 4px solid {Colors.ACCENT_GOLD}; "
            f"border-right: 4px solid {Colors.ACCENT_GOLD_DARK}; "
            f"border-bottom: 4px solid {Colors.ACCENT_GOLD_DARK}; }}"
        )
        outer.addWidget(bezel)

        layout = QVBoxLayout(bezel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self._canvas = _VideoCanvas()
        layout.addWidget(self._canvas)

        # Compact arcade bottom control bar
        bar = QFrame()
        bar.setStyleSheet(
            f"QFrame {{ background-color: {Colors.BG_CRT}; "
            f"border-top: 2px solid {Colors.BORDER_MID}; }}"
        )
        bar_lay = QHBoxLayout(bar)
        bar_lay.setContentsMargins(10, 6, 10, 6)
        bar_lay.setSpacing(10)

        self._hint_lbl = QLabel("")
        self._hint_lbl.setStyleSheet(
            f"border: none; color: {Colors.TEXT_MUTED}; font-size: 16px;"
        )
        bar_lay.addWidget(self._hint_lbl)
        bar_lay.addStretch(1)

        self._mute_btn = QPushButton("AUDIO: OFF" if muted else "AUDIO: ON")
        self._mute_btn.setProperty("btnVariant", "compact")
        self._mute_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mute_btn.clicked.connect(self._toggle_mute)
        bar_lay.addWidget(self._mute_btn)

        self._skip_btn = QPushButton("SKIP INTRO ▶▶")
        self._skip_btn.setProperty("btnVariant", "gold")
        self._skip_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._skip_btn.clicked.connect(lambda: self.finish_intro(fade=True))
        bar_lay.addWidget(self._skip_btn)

        layout.addWidget(bar)

        # Subtle blinking hint timer
        self._blink_bright = True
        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(550)
        self._blink_timer.timeout.connect(self._pulse_hint)

        # Per-clip safety watchdog: if a clip fails to decode a frame within 3s, advance cleanly
        self._watchdog = QTimer(self)
        self._watchdog.setSingleShot(True)
        self._watchdog.setInterval(3000)
        self._watchdog.timeout.connect(self._check_clip_health)

        # Smooth fade-to-black timer used on skip or post-clip finish
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(25)
        self._fade_timer.timeout.connect(self._step_manual_fade)
        self._fade_step_delta = 0.08
        self._black_hold_ticks = 0

        self._refresh_hint_text()

    @staticmethod
    def _probe_multimedia() -> bool:
        if not _HAS_MULTIMEDIA:
            return False
        try:
            probe = QMediaPlayer()
            ok = probe.isAvailable()
            probe.deleteLater()
            return ok
        except Exception:
            return False

    @property
    def playlist(self) -> list[Path]:
        return list(self._playlist)

    @property
    def current_clip_index(self) -> int:
        return self._clip_index

    @property
    def is_final_clip(self) -> bool:
        return self._clip_index >= len(self._playlist) - 1

    @property
    def has_video_frame(self) -> bool:
        return self._received_frame

    @property
    def fade_black_alpha(self) -> float:
        return self._canvas.fade_black

    def is_playable(self) -> bool:
        """Return True if QtMultimedia and at least one intro .mp4 are ready."""
        return self._multimedia_ready and bool(self._playlist)

    def _teardown_player(self) -> None:
        """Disconnect and destroy the current QMediaPlayer so Media Foundation resets cleanly."""
        if self._player is not None:
            try:
                self._player.mediaStatusChanged.disconnect()
                self._player.durationChanged.disconnect()
                self._player.positionChanged.disconnect()
                self._player.errorOccurred.disconnect()
            except Exception:
                pass
            self._player.stop()
            self._player.setVideoSink(None)
            self._player.setAudioOutput(None)
            self._player.deleteLater()
            self._player = None
        if self._sink is not None:
            try:
                self._sink.videoFrameChanged.disconnect()
            except Exception:
                pass
            self._sink.deleteLater()
            self._sink = None
        if self._audio is not None:
            self._audio.deleteLater()
            self._audio = None

    def _create_player_for_clip(self, generation: int) -> bool:
        """Create a fresh QMediaPlayer/QAudioOutput/QVideoSink bound to a clip generation."""
        self._teardown_player()
        try:
            player = QMediaPlayer(self)
            if not player.isAvailable():
                player.deleteLater()
                return False

            audio = QAudioOutput(self)
            audio.setVolume(self.BASE_VOLUME)
            audio.setMuted(self._muted)
            player.setAudioOutput(audio)

            sink = QVideoSink(self)
            sink.videoFrameChanged.connect(
                lambda f, g=generation: self._on_video_frame(f, g)
            )
            player.setVideoSink(sink)

            player.durationChanged.connect(
                lambda d, g=generation: self._on_duration_changed(d, g)
            )
            player.positionChanged.connect(
                lambda p, g=generation: self._on_position_changed(p, g)
            )
            player.mediaStatusChanged.connect(
                lambda s, g=generation: self._on_media_status(s, g)
            )
            player.errorOccurred.connect(
                lambda e, m="", g=generation: self._on_media_error(e, m, g)
            )

            self._player = player
            self._audio = audio
            self._sink = sink
            return True
        except Exception:
            self._teardown_player()
            return False

    def _refresh_hint_text(self) -> None:
        total = max(1, len(self._playlist))
        idx = min(self._clip_index + 1, total)
        if total > 1:
            self._hint_lbl.setText(
                f"CARTRIDGE BOOT ({idx}/{total}) · CLICK OR PRESS ANY KEY TO SKIP"
            )
        else:
            self._hint_lbl.setText("CARTRIDGE BOOT SEQUENCE · CLICK OR PRESS ANY KEY TO SKIP")

    def _start_clip(self, index: int) -> None:
        if self._finishing_fade or index >= len(self._playlist):
            self.finish_intro(fade=False)
            return

        self._advancing = False
        self._clip_index = index
        self._clip_generation += 1
        gen = self._clip_generation
        self._clip_duration_ms = 0
        self._received_frame = False
        self._canvas.set_fade_black(0.0)
        self._refresh_hint_text()

        if not self._create_player_for_clip(gen):
            self.finish_intro(fade=False)
            return

        assert self._player is not None
        self._watchdog.start()
        self._player.setSource(QUrl.fromLocalFile(str(self._playlist[index])))
        self._player.play()

    def _schedule_next_clip(self) -> None:
        """Advance to the next clip asynchronously to avoid Qt Media Foundation re-entrancy."""
        if self._advancing or self._finishing_fade:
            return
        self._advancing = True
        self._watchdog.stop()
        next_idx = self._clip_index + 1
        if next_idx < len(self._playlist):
            self._canvas.set_image(None)
            QTimer.singleShot(0, lambda idx=next_idx: self._start_clip(idx))
        else:
            self._begin_fade_to_black(duration_ms=260, hold_ticks=5)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self.is_playable():
            QTimer.singleShot(0, lambda: self.finish_intro(fade=False))
            return
        self._blink_timer.start()
        self._start_clip(0)

    def _on_video_frame(self, frame: QVideoFrame, generation: int) -> None:
        if generation != self._clip_generation or not frame.isValid():
            return
        image = frame.toImage()
        if not image.isNull():
            self._received_frame = True
            self._canvas.set_image(image)

    def _on_duration_changed(self, duration_ms: int, generation: int) -> None:
        if generation != self._clip_generation:
            return
        self._clip_duration_ms = max(0, int(duration_ms))

    def _on_position_changed(self, position_ms: int, generation: int) -> None:
        """During the final clip's outro window, smoothly fade video to black & audio to 0."""
        if generation != self._clip_generation or self._finishing_fade or not self.is_final_clip:
            return
        if self._clip_duration_ms <= self.OUTRO_FADE_MS:
            return
        fade_start = self._clip_duration_ms - self.OUTRO_FADE_MS
        if position_ms >= fade_start:
            progress = min(1.0, max(0.0, (position_ms - fade_start) / float(self.OUTRO_FADE_MS)))
            self._canvas.set_fade_black(progress)
            if self._audio is not None:
                self._audio.setVolume(self.BASE_VOLUME * (1.0 - progress))

    def _on_media_status(self, status, generation: int) -> None:
        if not _HAS_MULTIMEDIA or generation != self._clip_generation or self._finishing_fade:
            return
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._schedule_next_clip()
        elif status == QMediaPlayer.MediaStatus.InvalidMedia:
            self._schedule_next_clip()

    def _on_media_error(self, _error, _msg: str, generation: int) -> None:
        if generation != self._clip_generation:
            return
        self._schedule_next_clip()

    def _check_clip_health(self) -> None:
        if not self._received_frame and not self._finishing_fade:
            self._schedule_next_clip()

    def _pulse_hint(self) -> None:
        self._blink_bright = not self._blink_bright
        color = Colors.ACCENT_CYAN if self._blink_bright else Colors.TEXT_MUTED
        self._hint_lbl.setStyleSheet(f"border: none; color: {color}; font-size: 16px;")

    def _toggle_mute(self) -> None:
        self._muted = not self._muted
        if self._audio is not None:
            self._audio.setMuted(self._muted)
        self._mute_btn.setText("AUDIO: OFF" if self._muted else "AUDIO: ON")

    def _begin_fade_to_black(self, duration_ms: int = 240, hold_ticks: int = 4) -> None:
        if self._finishing_fade:
            return
        self._finishing_fade = True
        self._blink_timer.stop()
        self._watchdog.stop()
        self._black_hold_ticks = hold_ticks
        remaining = max(0.0, 1.0 - self._canvas.fade_black)
        if remaining <= 0.01:
            self._canvas.set_fade_black(1.0)
            self._fade_step_delta = 1.0
        else:
            steps = max(1, int(round(duration_ms / 25.0)))
            self._fade_step_delta = max(0.05, remaining / steps)
        self._fade_timer.start()

    def _step_manual_fade(self) -> None:
        current = self._canvas.fade_black
        if current < 1.0:
            nxt = min(1.0, current + self._fade_step_delta)
            self._canvas.set_fade_black(nxt)
            if self._audio is not None:
                self._audio.setVolume(self.BASE_VOLUME * (1.0 - nxt))
            return
        if self._black_hold_ticks > 0:
            self._black_hold_ticks -= 1
            return
        self._fade_timer.stop()
        self._stop_and_accept()

    def _stop_and_accept(self) -> None:
        self._blink_timer.stop()
        self._watchdog.stop()
        self._fade_timer.stop()
        self._teardown_player()
        if self.isVisible():
            self.accept()

    def finish_intro(self, fade: bool = False) -> None:
        """Finish playback cleanly (with optional snappy fade-out to black) and advance."""
        if fade and self.isVisible():
            self._begin_fade_to_black(duration_ms=220, hold_ticks=2)
        else:
            self._stop_and_accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._canvas.geometry().contains(event.position().toPoint()):
            self.finish_intro(fade=True)
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (
            Qt.Key.Key_Escape,
            Qt.Key.Key_Space,
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
        ):
            self.finish_intro(fade=True)
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self._blink_timer.stop()
        self._watchdog.stop()
        self._fade_timer.stop()
        self._teardown_player()
        super().closeEvent(event)
