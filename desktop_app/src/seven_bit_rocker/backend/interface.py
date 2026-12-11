"""Strict decoupled backend contract between the 7BR desktop shell and the charting engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .exporters import DEFAULT_EXPORT_FORMAT


class ChartCancelledError(Exception):
    """Raised cleanly when the user cancels an active auto-charting job."""


@dataclass(frozen=True)
class ChartJobConfig:
    """Complete job specification collected by the GUI and passed to the backend."""

    input_path: Path
    output_dir: Path
    input_mode: str  # "full_mix" or "stems_folder"
    instruments: tuple[str, ...] = ("guitar", "bass", "drums", "keys", "vocals")
    export_format: str = DEFAULT_EXPORT_FORMAT  # "yarg_folder" | "clonehero_chart" | "sng_package" | "rb3_authoring"
    auto_dial: bool = True
    auto_polish: bool = True
    global_difficulty: int = 5  # 1..10 (used when auto_dial is False)
    per_instrument_difficulty: dict[str, int] = field(default_factory=dict)
    lyrics_path: Path | None = None
    local_stem_mode: str = "auto"  # "auto" (GPU->BS-Roformer-SW, CPU->htdemucs_6s) | "roformer" | "6s"
    use_cloud_stem_endpoint: bool = False
    cloud_stem_endpoint_url: str = ""
    cloud_stem_auth_token: str = ""
    cloud_stem_model: str = "bs_roformer_sw"

    def difficulty_for(self, instrument: str) -> int:
        """Return effective 1..10 difficulty for a specific instrument."""
        return int(self.per_instrument_difficulty.get(instrument, self.global_difficulty))


@dataclass(frozen=True)
class ProgressUpdate:
    """Plain-English stage and percentage update emitted to the GUI."""

    percent: int  # 0..100
    stage: str
    detail: str = ""


@dataclass(frozen=True)
class ChartResult:
    """Outcome payload returned when an auto-charting job completes."""

    output_dir: Path
    chart_file: Path
    generated_files: tuple[Path, ...]
    instruments_charted: tuple[str, ...]
    elapsed_seconds: float
    summary: str
    export_format: str = DEFAULT_EXPORT_FORMAT
    bpm: float = 0.0
    carv_passed: bool = True
    human_flow_pct: float | None = None
    charter_notes_path: Path | None = None
    audit_report_path: Path | None = None
    is_mock_preview: bool = False


ProgressCallback = Callable[[ProgressUpdate], None]
CancelCheck = Callable[[], bool]


class ChartEngine(Protocol):
    """Protocol satisfied by both `AutoCharterEngine` (`v7.0.0`) and `MockDSPEngine`."""

    engine_name: str
    is_mock: bool

    def run(
        self,
        config: ChartJobConfig,
        on_progress: ProgressCallback,
        is_cancelled: CancelCheck,
    ) -> ChartResult:
        """Execute auto-charting synchronously (called inside a background QThread)."""
        ...
