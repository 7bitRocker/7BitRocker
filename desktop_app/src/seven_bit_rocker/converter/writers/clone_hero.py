"""Writers for YARG folders, Clone Hero folders, and single-file .sng packages."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from ...backend.exporters import midi_to_moonscraper_chart, pack_sng_archive
from ..formats.audio import export_mogg_ogg_to_ch_audio, mux_stems_to_multichannel_ogg
from ..formats.chart import chart_bytes_to_midi_bytes
from ..formats.mogg import extract_ogg_from_mogg
from ..formats.song_ini import build_song_ini
from ..models import AudioOutputMode, ConvertOptions, LoadedSong, OutputTarget
from . import sanitize_filename


def _unique_dir(parent: Path, base_name: str, overwrite: bool) -> Path:
    target = parent / base_name
    if target.exists() and not overwrite:
        idx = 2
        while (parent / f"{base_name} ({idx})").exists():
            idx += 1
        target = parent / f"{base_name} ({idx})"
    return target


def _unique_file(parent: Path, stem: str, suffix: str, overwrite: bool) -> Path:
    target = parent / f"{stem}{suffix}"
    if target.exists() and not overwrite:
        idx = 2
        while (parent / f"{stem} ({idx}){suffix}").exists():
            idx += 1
        target = parent / f"{stem} ({idx}){suffix}"
    return target


def _write_song_assets(
    song: LoadedSong,
    target_dir: Path,
    audio_mode: AudioOutputMode,
    *,
    write_midi: bool,
    write_chart: bool,
    keep_chart_if_present: bool,
) -> None:
    """Populate `target_dir` with `song.ini`, chart/MIDI files, album art, and audio."""
    meta = song.metadata
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. song.ini
    ini_bytes = build_song_ini(meta, active_instruments=song.instruments)
    ini_path = target_dir / "song.ini"
    ini_path.write_bytes(ini_bytes)

    # 2. MIDI / Chart
    midi_out = target_dir / "notes.mid"
    chart_out = target_dir / "notes.chart"
    has_source_chart = bool(song.chart_path and song.chart_path.exists())
    has_midi = False

    if write_midi:
        if song.midi_bytes:
            midi_out.write_bytes(song.midi_bytes)
            has_midi = True
        elif song.midi_path and song.midi_path.exists():
            shutil.copy2(song.midi_path, midi_out)
            has_midi = True
        elif has_source_chart:
            midi_bytes, _, _ = chart_bytes_to_midi_bytes(
                song.chart_path.read_bytes(),  # type: ignore[union-attr]
                fallback_duration_ms=meta.song_length_ms,
            )
            midi_out.write_bytes(midi_bytes)
            has_midi = True

    if write_chart:
        if has_source_chart and (keep_chart_if_present or not has_midi):
            shutil.copy2(song.chart_path, chart_out)  # type: ignore[arg-type]
        elif has_midi:
            midi_to_moonscraper_chart(
                midi_path=midi_out,
                song_ini_path=ini_path,
                out_chart_path=chart_out,
            )
        elif has_source_chart:
            shutil.copy2(song.chart_path, chart_out)  # type: ignore[arg-type]

    # 3. Album art
    if song.art_png_bytes:
        (target_dir / "album.png").write_bytes(song.art_png_bytes)
    elif song.art_path and song.art_path.exists():
        ext = song.art_path.suffix.lower() or ".png"
        shutil.copy2(song.art_path, target_dir / f"album{ext}")

    # 4. Audio
    if song.mogg_bytes:
        ogg_bytes = extract_ogg_from_mogg(song.mogg_bytes)
        tracks_map: dict[str, list[int]] = {}
        pans: list[float] = []
        vols: list[float] = []
        max_ch = 0
        for st in song.stems:
            for c in st.channels:
                max_ch = max(max_ch, c + 1)
            if st.role != "backing":
                tracks_map[st.role] = list(st.channels)
        if max_ch > 0:
            pans = [0.0] * max_ch
            vols = [0.0] * max_ch
            for st in song.stems:
                for i, c in enumerate(st.channels):
                    if i < len(st.pans):
                        pans[c] = st.pans[i]
                    if i < len(st.vols):
                        vols[c] = st.vols[i]

        export_mogg_ogg_to_ch_audio(
            ogg_bytes=ogg_bytes,
            output_dir=target_dir,
            tracks_map=tracks_map,
            pans=pans,
            vols=vols,
            mode=audio_mode.value,
        )
    elif song.stems:
        if audio_mode == AudioOutputMode.STEMS:
            role_name = {
                "drum": "drums",
                "bass": "bass",
                "guitar": "guitar",
                "vocals": "vocals",
                "keys": "keys",
                "backing": "song",
                "crowd": "crowd",
            }
            used_names: set[str] = set()
            for st in song.stems:
                if st.file_path and st.file_path.exists():
                    base = role_name.get(st.role, st.role)
                    ext = st.file_path.suffix.lower()
                    out_name = f"{base}{ext}"
                    n = 2
                    while out_name in used_names:
                        out_name = f"{base}_{n}{ext}"
                        n += 1
                    used_names.add(out_name)
                    shutil.copy2(st.file_path, target_dir / out_name)
        else:
            ogg_bytes, tracks, pans, vols, _, _ = mux_stems_to_multichannel_ogg(song.stems)
            export_mogg_ogg_to_ch_audio(
                ogg_bytes=ogg_bytes,
                output_dir=target_dir,
                tracks_map=dict(tracks),
                pans=pans,
                vols=vols,
                mode="mixed",
            )


def write_clone_hero_folder(song: LoadedSong, options: ConvertOptions) -> Path:
    """Write a LoadedSong out as a YARG folder, Clone Hero folder, or single-file .sng package."""
    meta = song.metadata
    folder_name = sanitize_filename(
        f"{meta.artist} - {meta.name}",
        fallback=meta.shortname or "song",
    )

    if options.target == OutputTarget.SNG_PACKAGE:
        options.output_dir.mkdir(parents=True, exist_ok=True)
        out_sng = _unique_file(options.output_dir, folder_name, ".sng", options.overwrite)
        with tempfile.TemporaryDirectory(prefix="7br_sng_stage_") as stage_str:
            stage_dir = Path(stage_str)
            _write_song_assets(
                song,
                stage_dir,
                options.audio_mode,
                write_midi=True,
                write_chart=False,
                keep_chart_if_present=False,
            )
            pack_sng_archive(
                song_dir=stage_dir,
                out_sng_path=out_sng,
                remove_bundled_sources=False,
            )
        return out_sng

    target_dir = _unique_dir(options.output_dir, folder_name, options.overwrite)
    if options.target == OutputTarget.CLONE_HERO:
        _write_song_assets(
            song,
            target_dir,
            options.audio_mode,
            write_midi=True,
            write_chart=True,
            keep_chart_if_present=options.keep_chart_if_present,
        )
    else:
        # YARG_FOLDER
        _write_song_assets(
            song,
            target_dir,
            options.audio_mode,
            write_midi=True,
            write_chart=False,
            keep_chart_if_present=False,
        )
    return target_dir
