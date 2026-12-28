"""Strict decoupled backend contract between the 7BR desktop shell and the charting engine."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .exporters import DEFAULT_EXPORT_FORMAT, normalize_export_format

VALID_BASS_COMPANION_MODES: tuple[str, ...] = ("platform", "auto", "mid_only", "off")


def resolve_platform_guitar_bass_routing(
    export_format: str,
    instruments: Sequence[str],
    *,
    rhythm_track: bool | None = None,
    bass_companion_mode: str = "platform",
) -> tuple[bool, str]:
    """
    Resolve effective `(rhythm_track, bass_companion_mode)` for a job:
      - Clone Hero / YARG / `.sng` (`pipeline_target in ('yarg', 'clonehero')`):
          Default to Lead Guitar (`PART GUITAR`) + Pure-Stereo Auto-Gated Rhythm Guitar (`PART RHYTHM`)
          + Authentic Bass (`bass_companion_mode='off'`).
      - Rock Band 3 (`pipeline_target == 'rb3'`):
          Strict RB3 / Magma does not support `PART RHYTHM` (`rhythm_track=False`), so `PART BASS`
          uses combined parts (`bass_companion_mode='auto'`, Long-Drought Companion / Velvet Handoff).
    """
    fmt_spec = normalize_export_format(export_format)
    is_rb3 = fmt_spec.pipeline_target == "rb3"
    has_guitar = "guitar" in set(instruments or ())

    if is_rb3 or not has_guitar:
        eff_rhythm = False
    elif rhythm_track is None:
        eff_rhythm = True
    else:
        eff_rhythm = bool(rhythm_track)

    raw_bm = str(bass_companion_mode or "platform").strip().lower()
    if raw_bm not in VALID_BASS_COMPANION_MODES:
        raw_bm = "platform"
    if raw_bm == "platform":
        # When CH/YARG emits dedicated PART RHYTHM, keep PART BASS authentic (`off`);
        # on RB3 (or when PART RHYTHM is turned off), allow combined parts in bass (`auto`).
        eff_bass_mode = "off" if eff_rhythm else "auto"
    else:
        eff_bass_mode = raw_bm

    return eff_rhythm, eff_bass_mode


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
    rhythm_track: bool | None = None  # None -> platform default (True on YARG/CH, False on RB3)
    bass_companion_mode: str = "platform"  # "platform" | "auto" | "mid_only" | "off"
    ensemble_mode: bool = False  # Orchestral / Non-Traditional Ensemble stem routing
    group_play_drums: bool = False  # Group-Play Percussion Assist on sparse/drumless songs

    def difficulty_for(self, instrument: str) -> int:
        """Return effective 1..10 difficulty for a specific instrument."""
        return int(self.per_instrument_difficulty.get(instrument, self.global_difficulty))

    def resolved_guitar_bass_routing(self) -> tuple[bool, str]:
        """Return effective `(rhythm_track, bass_companion_mode)` for this job."""
        return resolve_platform_guitar_bass_routing(
            export_format=self.export_format,
            instruments=self.instruments,
            rhythm_track=self.rhythm_track,
            bass_companion_mode=self.bass_companion_mode,
        )


@dataclass(frozen=True)
class AlbumStitchConfig:
    """Configuration for stitching 2+ compiled song packages into a continuous full album."""

    package_paths: tuple[Path, ...]
    output_dir: Path
    name: str = ""
    artist: str = ""
    album: str = ""
    genre: str = ""
    year: str = ""
    export_format: str = DEFAULT_EXPORT_FORMAT
    trim_lead_in: bool = True
    reuse_audio: bool = False
    run_audit: bool = True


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
    stitched_output_dir: Path | None = None
    succeeded_count: int = 1
    failed_tracks: tuple[tuple[str, str], ...] = ()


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

    def stitch_album(
        self,
        config: AlbumStitchConfig,
        on_progress: ProgressCallback,
        is_cancelled: CancelCheck,
    ) -> ChartResult:
        """Stitch 2+ compiled song packages into a continuous full album synchronously."""
        ...
