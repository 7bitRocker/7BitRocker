"""Auto-detection for rhythm game input files and folders."""

from __future__ import annotations

import zipfile
from pathlib import Path

from seven_bit_rocker.converter.models import SourceFormat


def detect_source_format(path: Path) -> SourceFormat | None:
    """Detect whether a path is an RB3 CON, CH/YARG folder, CH ZIP, or YARG .sng."""
    if not path.exists():
        return None

    if path.is_dir():
        names = {p.name.lower() for p in path.iterdir() if p.is_file()}
        if any(n in names for n in ("song.ini", "notes.mid", "notes.chart")):
            return SourceFormat.CLONE_HERO_FOLDER
        return None

    # File checks by magic bytes
    try:
        with open(path, "rb") as f:
            magic = f.read(6)
    except OSError:
        return None

    if magic[:4] in (b"CON ", b"LIVE", b"PIRS"):
        return SourceFormat.RB3_CON
    if magic == b"SNGPKG":
        return SourceFormat.YARG_SNG
    if magic[:2] == b"PK" and zipfile.is_zipfile(path):
        return SourceFormat.CLONE_HERO_ZIP
    return None


def discover_inputs(paths: list[Path]) -> list[tuple[Path, SourceFormat]]:
    """Expand parent folders one or two levels deep if needed and return detected song sources."""
    results: list[tuple[Path, SourceFormat]] = []
    seen: set[Path] = set()

    def add_if_valid(p: Path) -> None:
        rp = p.resolve()
        if rp in seen:
            return
        fmt = detect_source_format(rp)
        if fmt is not None:
            seen.add(rp)
            results.append((rp, fmt))

    for p in paths:
        if not p.exists():
            continue
        fmt = detect_source_format(p)
        if fmt is not None:
            add_if_valid(p)
        elif p.is_dir():
            # Scan immediate children (and 1 level deeper for pack-of-folders)
            for child in sorted(p.iterdir()):
                cfmt = detect_source_format(child)
                if cfmt is not None:
                    add_if_valid(child)
                elif child.is_dir():
                    for grand in sorted(child.iterdir()):
                        add_if_valid(grand)
    return results
