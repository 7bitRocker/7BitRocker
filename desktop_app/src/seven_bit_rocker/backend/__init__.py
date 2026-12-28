"""Backend package for 7-Bit Rocker Desktop App (`AutoCharterEngine` + `MockDSPEngine`)."""

from __future__ import annotations

import importlib.util
import os
from typing import TYPE_CHECKING, Any

from ..runtime.paths import autocharter_repo_root
from .autochart_engine import AutoCharterEngine
from .exporters import (
    DEFAULT_EXPORT_FORMAT,
    EXPORT_FORMAT_BY_KEY,
    EXPORT_FORMATS,
    ExportFormatSpec,
    apply_export_format,
    midi_to_moonscraper_chart,
    normalize_export_format,
    pack_sng_archive,
    read_sng_metadata,
    unpack_sng_archive,
)
from .interface import (
    VALID_BASS_COMPANION_MODES,
    AlbumStitchConfig,
    CancelCheck,
    ChartCancelledError,
    ChartEngine,
    ChartJobConfig,
    ChartResult,
    ProgressCallback,
    ProgressUpdate,
    resolve_platform_guitar_bass_routing,
)
from .mock_engine import MockDSPEngine

if TYPE_CHECKING:
    from .worker import ChartWorker, UpdateCheckWorker, UpdateInfo

__all__ = [
    "AlbumStitchConfig",
    "AutoCharterEngine",
    "CancelCheck",
    "ChartCancelledError",
    "ChartEngine",
    "ChartJobConfig",
    "ChartResult",
    "ChartWorker",
    "DEFAULT_EXPORT_FORMAT",
    "EXPORT_FORMATS",
    "EXPORT_FORMAT_BY_KEY",
    "ExportFormatSpec",
    "MockDSPEngine",
    "ProgressCallback",
    "ProgressUpdate",
    "UpdateCheckWorker",
    "UpdateInfo",
    "VALID_BASS_COMPANION_MODES",
    "apply_export_format",
    "create_default_engine",
    "is_autocharter_runtime_available",
    "midi_to_moonscraper_chart",
    "normalize_export_format",
    "pack_sng_archive",
    "read_sng_metadata",
    "resolve_platform_guitar_bass_routing",
    "unpack_sng_archive",
]


def is_autocharter_runtime_available() -> bool:
    """Return True when the AutoCharter pipeline modules and core DSP packages are installed."""
    if os.environ.get("SEVENBR_FORCE_MOCK", "").strip() == "1":
        return False
    repo = autocharter_repo_root()
    if not (repo / "autocharter.py").is_file():
        return False
    for pkg in ("numpy", "scipy", "librosa", "soundfile", "pytakt", "mido"):
        if importlib.util.find_spec(pkg) is None:
            return False
    return True


def create_default_engine() -> ChartEngine:
    """Return `AutoCharterEngine` when DSP packages are present, falling back to `MockDSPEngine`."""
    if is_autocharter_runtime_available():
        return AutoCharterEngine()
    return MockDSPEngine()


def __getattr__(name: str) -> Any:
    if name in ("ChartWorker", "UpdateCheckWorker", "UpdateInfo"):
        from . import worker as _worker_mod

        return getattr(_worker_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
