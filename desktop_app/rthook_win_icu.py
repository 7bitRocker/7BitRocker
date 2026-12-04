"""PyInstaller runtime hook preloading Windows System32 ICU DLLs before PySide6 loads."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    _sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for _dll_name in ("icuuc.dll", "icuin.dll"):
        _dll_path = _sys32 / _dll_name
        if _dll_path.is_file():
            try:
                ctypes.WinDLL(str(_dll_path))
            except OSError:
                pass
