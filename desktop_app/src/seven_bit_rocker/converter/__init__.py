"""Built-in rhythm game format converter (YARG / Clone Hero / .sng / RB3 Single CON)."""

from .formats.audio import find_ffmpeg, find_ffprobe
from .formats.stfs import RB3_TITLE_ID, StfsBuilder, StfsReader, verify_con_signature
from .models import (
    AudioOutputMode,
    ConvertOptions,
    JobStatus,
    LoadedSong,
    OutputTarget,
    SongJobResult,
    SongMetadata,
    SongSource,
    SourceFormat,
    StemSpec,
)
from .pipeline import convert_songs_sync, load_songs_from_paths

__all__ = [
    "AudioOutputMode",
    "ConvertOptions",
    "JobStatus",
    "LoadedSong",
    "OutputTarget",
    "RB3_TITLE_ID",
    "SongJobResult",
    "SongMetadata",
    "SongSource",
    "SourceFormat",
    "StemSpec",
    "StfsBuilder",
    "StfsReader",
    "convert_songs_sync",
    "find_ffmpeg",
    "find_ffprobe",
    "load_songs_from_paths",
    "verify_con_signature",
]
