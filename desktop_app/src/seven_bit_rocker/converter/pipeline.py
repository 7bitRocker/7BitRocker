"""High-level song loading and format conversion orchestration for 7-Bit Rocker."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path

from .models import (
    ConvertOptions,
    JobStatus,
    LoadedSong,
    OutputTarget,
    SongJobResult,
    SourceFormat,
)
from .readers.clone_hero import read_clone_hero
from .readers.detect import discover_inputs
from .readers.rb3_con import read_rb3_con
from .writers.clone_hero import write_clone_hero_folder
from .writers.rb3_con import write_single_rb3_con

ProgressCallback = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


def load_songs_from_paths(
    paths: list[Path],
    scratch_root: Path | None = None,
) -> tuple[list[LoadedSong], list[str]]:
    """Inspect files/folders and return (loaded_songs, errors)."""
    discovered = discover_inputs(paths)
    loaded: list[LoadedSong] = []
    errors: list[str] = []

    if not discovered:
        for p in paths:
            errors.append(f"No supported rhythm game files found in: {p}")
        return loaded, errors

    for path, fmt in discovered:
        try:
            if fmt == SourceFormat.RB3_CON:
                loaded.extend(read_rb3_con(path))
            else:
                loaded.extend(read_clone_hero(path, scratch_root=scratch_root))
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")

    return loaded, errors


def convert_songs_sync(
    songs: list[LoadedSong],
    options: ConvertOptions,
    job: JobStatus | None = None,
    progress_cb: ProgressCallback | None = None,
    is_cancelled: CancelCheck | None = None,
) -> JobStatus:
    """Convert each song individually to YARG folder, Clone Hero folder, .sng, or RB3 Single CON."""
    if job is None:
        job = JobStatus(job_id=uuid.uuid4().hex[:10])
    job.status = "running"
    job.total = len(songs)
    job.completed = 0
    job.output_dir = str(options.output_dir)

    try:
        options.output_dir.mkdir(parents=True, exist_ok=True)
        for song in songs:
            if is_cancelled is not None and is_cancelled():
                job.status = "cancelled"
                job.current_song = ""
                ok_count = sum(1 for r in job.results if r.success)
                job.message = f"Cancelled after {ok_count}/{job.total} song(s)."
                return job

            label = f"{song.metadata.artist} - {song.metadata.name}"
            job.current_song = label
            if progress_cb is not None:
                progress_cb(job.completed, job.total, label)

            try:
                if options.target in (
                    OutputTarget.YARG_FOLDER,
                    OutputTarget.CLONE_HERO,
                    OutputTarget.SNG_PACKAGE,
                ):
                    out_path = write_clone_hero_folder(song, options)
                elif options.target == OutputTarget.RB3_SINGLE:
                    out_path = write_single_rb3_con(
                        song,
                        options.output_dir,
                        overwrite=options.overwrite,
                        kv_path=options.kv_path,
                    )
                else:
                    raise ValueError(f"Unsupported conversion target: {options.target}")
                job.output_files.append(str(out_path))
                job.results.append(
                    SongJobResult(
                        uid=song.uid,
                        song_name=label,
                        success=True,
                        output_path=str(out_path),
                        message="Converted successfully",
                        warnings=list(song.warnings),
                    )
                )
            except Exception as exc:
                job.results.append(
                    SongJobResult(
                        uid=song.uid,
                        song_name=label,
                        success=False,
                        message=str(exc),
                        warnings=list(song.warnings),
                    )
                )

            job.completed += 1
            if progress_cb is not None:
                progress_cb(job.completed, job.total, label)

        ok_count = sum(1 for r in job.results if r.success)
        job.status = "completed" if ok_count > 0 or not songs else "failed"
        job.current_song = ""
        job.message = f"Converted {ok_count}/{job.total} song(s)."
        if ok_count == 0 and songs:
            job.error = job.results[0].message
    except Exception as exc:
        job.status = "failed"
        job.error = str(exc)
        job.message = f"Conversion failed: {exc}"
    return job
