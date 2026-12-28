"""Output format writers for Clone Hero / YARG and Rock Band 3 CON / Packs."""

from __future__ import annotations

import re

_WIN_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_filename(name: str, fallback: str = "song") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not cleaned:
        cleaned = fallback
    stem_upper = cleaned.split(".")[0].upper()
    if stem_upper in _WIN_RESERVED:
        cleaned = f"_{cleaned}"
    return cleaned[:120]
