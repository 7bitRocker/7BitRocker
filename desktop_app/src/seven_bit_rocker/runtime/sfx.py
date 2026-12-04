"""Lightweight non-blocking retro 16-bit sound effects player."""

from __future__ import annotations

import sys

from .paths import asset_path

try:
    import winsound  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None


class SoundEffects:
    """Plays bundled retro WAV cues asynchronously without heavy multimedia DLLs."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def play(self, cue_name: str) -> None:
        """Play assets/sfx/<cue_name>.wav asynchronously if sound is enabled."""
        if not self.enabled or winsound is None or sys.platform != "win32":
            return
        wav_path = asset_path("sfx", f"{cue_name}.wav")
        if not wav_path.is_file():
            return
        try:
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
            winsound.PlaySound(str(wav_path), flags)
        except Exception:
            # Never let an audio device quirk interrupt the UI
            pass
