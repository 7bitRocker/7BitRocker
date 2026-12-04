"""7-Bit Rocker (7BR) desktop UI package."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

from .version import APP_NAME, APP_VERSION


def ensure_windows_qt_icu() -> None:
    """Preload Windows System32 ICU DLLs so Conda-forge Library/bin/icuuc.dll cannot shadow Qt6Core."""
    if sys.platform != "win32":
        return
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for dll_name in ("icuuc.dll", "icuin.dll"):
        dll_path = sys32 / dll_name
        if dll_path.is_file():
            try:
                ctypes.WinDLL(str(dll_path))
            except OSError:
                pass


ensure_windows_qt_icu()

__all__ = ["APP_NAME", "APP_VERSION", "ensure_windows_qt_icu"]
