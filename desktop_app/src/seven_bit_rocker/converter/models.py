"""Canonical data models for the 7-Bit Rocker Format Converter."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class SourceFormat(str, Enum):
    RB3_CON = "rb3_con"
    CLONE_HERO_FOLDER = "ch_folder"
    CLONE_HERO_ZIP = "ch_zip"
    YARG_SNG = "yarg_sng"


class OutputTarget(str, Enum):
    YARG_FOLDER = "yarg_folder"
    CLONE_HERO = "clone_hero"
    SNG_PACKAGE = "sng_package"
    RB3_SINGLE = "rb3_single"


class AudioOutputMode(str, Enum):
    STEMS = "stems"
    MIXED = "mixed"


@dataclass
class StemSpec:
    """Represents a single instrument/backing stem or channel mapping."""

    role: str  # drum, bass, guitar, vocals, keys, backing, crowd, song
    file_path: Path | None = None
    channels: list[int] = field(default_factory=list)
    pans: list[float] = field(default_factory=list)
    vols: list[float] = field(default_factory=list)
    cores: list[int] = field(default_factory=list)
    channel_count: int = 2


@dataclass
class SongMetadata:
    """Unified song metadata across RB3 and Clone Hero / YARG."""

    name: str
    artist: str = "Unknown Artist"
    album: str = ""
    genre: str = "Rock"
    sub_genre: str = ""
    year: int = 2000
    track_number: int = 1
    charter: str = ""
    shortname: str = ""
    song_id: int = 0
    song_length_ms: int = 0
    preview_start_ms: int = 30000
    preview_end_ms: int = 60000
    vocal_parts: int = 1
    vocal_gender: str = "male"
    drum_bank: str = "sfx/kit01_bank.milo"
    hopo_threshold: int = 170
    mute_volume: float = -96.0
    # RB3 ranks (0 = unranked / absent, 1..600+)
    rank_band: int = 0
    rank_guitar: int = 0
    rank_bass: int = 0
    rank_drum: int = 0
    rank_vocals: int = 0
    rank_keys: int = 0
    rank_real_keys: int = 0
    rank_real_guitar: int = 0
    rank_real_bass: int = 0
    # Clone Hero 0..6 difficulty tiers (-1 = not charted)
    diff_band: int = -1
    diff_guitar: int = -1
    diff_bass: int = -1
    diff_drums: int = -1
    diff_vocals: int = -1
    diff_keys: int = -1
    diff_guitarghl: int = -1
    diff_bassghl: int = -1
    rating: int = 2  # 1=FF, 2=SR, 3=M, 4=NR
    encoding: str = "utf8"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SongSource:
    """Identifies where a song came from on disk."""

    format: SourceFormat
    path: Path
    display_label: str = ""


@dataclass
class LoadedSong:
    """Canonical in-memory representation of a loaded rhythm game song."""

    uid: str
    source: SongSource
    metadata: SongMetadata
    instruments: list[str] = field(default_factory=list)
    stems: list[StemSpec] = field(default_factory=list)
    chart_path: Path | None = None
    midi_path: Path | None = None
    mogg_bytes: bytes | None = None
    midi_bytes: bytes | None = None
    art_png_bytes: bytes | None = None
    art_path: Path | None = None
    # Raw RB3 assets keyed by relative path inside songs/<shortname>/...
    rb3_raw_files: dict[str, bytes] = field(default_factory=dict)
    rb3_dta_node: Any = None
    rb3_shortname: str = ""
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "name": self.metadata.name,
            "artist": self.metadata.artist,
            "album": self.metadata.album,
            "year": self.metadata.year,
            "genre": self.metadata.genre,
            "charter": self.metadata.charter,
            "shortname": self.metadata.shortname,
            "song_id": self.metadata.song_id,
            "song_length_ms": self.metadata.song_length_ms,
            "source_format": self.source.format.value,
            "source_path": str(self.source.path),
            "source_label": self.source.display_label or self.source.path.name,
            "instruments": list(self.instruments),
            "has_art": bool(self.art_png_bytes or self.art_path),
            "warnings": list(self.warnings),
            "error": self.error,
        }


@dataclass
class ConvertOptions:
    output_dir: Path
    target: OutputTarget = OutputTarget.YARG_FOLDER
    audio_mode: AudioOutputMode = AudioOutputMode.STEMS
    keep_chart_if_present: bool = False
    kv_path: Path | None = None
    overwrite: bool = True


@dataclass
class SongJobResult:
    uid: str
    song_name: str
    success: bool
    output_path: str = ""
    message: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class JobStatus:
    job_id: str
    status: str = "queued"  # queued, running, completed, cancelled, failed
    total: int = 0
    completed: int = 0
    current_song: str = ""
    message: str = ""
    output_dir: str = ""
    output_files: list[str] = field(default_factory=list)
    results: list[SongJobResult] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "total": self.total,
            "completed": self.completed,
            "current_song": self.current_song,
            "message": self.message,
            "output_dir": self.output_dir,
            "output_files": list(self.output_files),
            "results": [
                {
                    "uid": r.uid,
                    "song_name": r.song_name,
                    "success": r.success,
                    "output_path": r.output_path,
                    "message": r.message,
                    "warnings": list(r.warnings),
                }
                for r in self.results
            ],
            "error": self.error,
        }
