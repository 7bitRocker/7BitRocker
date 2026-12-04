"""Pytest configuration ensuring src/ is on sys.path and Windows System32 ICU loads before PySide6."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_MEDIA_BACKEND", "windows")

TESTS_DIR = Path(__file__).resolve().parent
DESKTOP_ROOT = TESTS_DIR.parent
REPO_ROOT = DESKTOP_ROOT.parent
SRC = DESKTOP_ROOT / "src"

for _p in (SRC, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import seven_bit_rocker  # noqa: E402, F401  (preloads System32 icuuc.dll before PySide6)
