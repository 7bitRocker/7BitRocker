"""Reader for Clone Hero / YARG song folders, ZIP archives, and .sng files."""

from __future__ import annotations

import struct
import tempfile
import uuid
import zipfile
from pathlib import Path

from seven_bit_rocker.converter.formats.audio import probe_audio
from seven_bit_rocker.converter.formats.chart import parse_chart
from seven_bit_rocker.converter.formats.dta import generate_numeric_song_id, sanitize_shortname
from seven_bit_rocker.converter.formats.midi import detect_instruments_from_midi, estimate_midi_duration_ms, parse_midi
from seven_bit_rocker.converter.formats.song_ini import parse_song_ini, song_ini_to_metadata
from seven_bit_rocker.converter.models import LoadedSong, SongMetadata, SongSource, SourceFormat, StemSpec

_AUDIO_EXTS = (".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a")
_STEM_FILENAMES: dict[str, str] = {
    "drums": "drum",
    "drums_1": "drum",
    "drums_2": "drum",
    "drums_3": "drum",
    "drums_4": "drum",
    "bass": "bass",
    "rhythm": "guitar",
    "guitar": "guitar",
    "vocals": "vocals",
    "vocals_1": "vocals",
    "vocals_2": "vocals",
    "keys": "keys",
    "song": "backing",
    "backing": "backing",
    "crowd": "crowd",
}
_ART_CANDIDATES = ("album.png", "album.jpg", "album.jpeg", "cover.png", "cover.jpg", "background.png", "background.jpg")


def _extract_sng(sng_path: Path, target_dir: Path) -> None:
    """Extract a YARG / Clone Hero .sng container (SNGPKG) into target_dir."""
    with open(sng_path, "rb") as f:
        magic = f.read(6)
        if magic != b"SNGPKG":
            raise ValueError(f"Not a valid .sng file: {sng_path.name}")
        _version = struct.unpack("<I", f.read(4))[0]
        xor_mask = f.read(16)

        meta_len = struct.unpack("<Q", f.read(8))[0]
        meta_count = struct.unpack("<Q", f.read(8))[0]
        ini_lines = ["[song]"]
        meta_end = f.tell() + meta_len - 8
        for _ in range(meta_count):
            if f.tell() >= meta_end:
                break
            klen = struct.unpack("<i", f.read(4))[0]
            key = f.read(klen).decode("utf-8", errors="replace")
            vlen = struct.unpack("<i", f.read(4))[0]
            val = f.read(vlen).decode("utf-8", errors="replace")
            ini_lines.append(f"{key} = {val}")

        if len(ini_lines) > 1:
            (target_dir / "song.ini").write_text("\n".join(ini_lines) + "\n", encoding="utf-8")

        file_meta_len = struct.unpack("<Q", f.read(8))[0]
        file_count = struct.unpack("<Q", f.read(8))[0]
        file_entries: list[tuple[str, int, int]] = []
        for _ in range(file_count):
            flen = f.read(1)[0]
            fname = f.read(flen).decode("utf-8", errors="replace").replace("\\", "/")
            fsize, foffset = struct.unpack("<QQ", f.read(16))
            file_entries.append((fname, fsize, foffset))

        _data_len = struct.unpack("<Q", f.read(8))[0]
        for fname, fsize, foffset in file_entries:
            safe_rel = Path(*[p for p in fname.split("/") if p and p not in (".", "..")])
            out_path = target_dir / safe_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            f.seek(foffset)
            raw = bytearray(f.read(fsize))
            for idx in range(len(raw)):
                raw[idx] ^= xor_mask[idx & 0x0F]
            out_path.write_bytes(bytes(raw))


def _load_folder(
    folder: Path,
    orig_source: SongSource,
) -> LoadedSong:
    warnings: list[str] = []
    files_lower = {p.name.lower(): p for p in folder.iterdir() if p.is_file()}

    ini_path = files_lower.get("song.ini")
    chart_path = files_lower.get("notes.chart")
    midi_path = files_lower.get("notes.mid")

    if ini_path:
        ini_props = parse_song_ini(ini_path.read_bytes())
        meta = song_ini_to_metadata(ini_props, fallback_name=folder.name)
    else:
        meta = SongMetadata(name=folder.name)

    instruments: list[str] = []
    if midi_path:
        try:
            midi = parse_midi(midi_path.read_bytes())
            instruments = detect_instruments_from_midi(midi)
            if meta.song_length_ms <= 0:
                meta.song_length_ms = estimate_midi_duration_ms(midi)
        except Exception as exc:
            warnings.append(f"Could not inspect notes.mid: {exc}")

    if chart_path:
        try:
            parsed_chart = parse_chart(chart_path.read_bytes())
            for inst in parsed_chart.instruments:
                if inst not in instruments:
                    instruments.append(inst)
            # Fill missing metadata from [Song] section
            sp = parsed_chart.song_props
            if meta.name == folder.name and sp.get("Name"):
                meta.name = sp["Name"]
            if meta.artist == "Unknown Artist" and sp.get("Artist"):
                meta.artist = sp["Artist"]
            if not meta.album and sp.get("Album"):
                meta.album = sp["Album"]
            if not meta.genre and sp.get("Genre"):
                meta.genre = sp["Genre"]
            if not meta.charter and sp.get("Charter"):
                meta.charter = sp["Charter"]
        except Exception as exc:
            warnings.append(f"Could not inspect notes.chart: {exc}")

    if not chart_path and not midi_path:
        raise ValueError(f"No notes.mid or notes.chart found in {folder.name}")

    # Collect audio stems
    stems: list[StemSpec] = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in _AUDIO_EXTS:
            continue
        stem_base = p.stem.lower()
        if stem_base == "preview":
            continue
        role = _STEM_FILENAMES.get(stem_base)
        if role:
            stems.append(StemSpec(role=role, file_path=p))

    if not stems:
        # Fallback: pick any audio file that isn't preview
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in _AUDIO_EXTS and p.stem.lower() != "preview":
                stems.append(StemSpec(role="backing", file_path=p))
                break

    if not stems:
        warnings.append("No audio files (.ogg/.opus/.mp3/.wav/.flac) found")
    elif meta.song_length_ms <= 0:
        try:
            dur, _ = probe_audio(stems[0].file_path)  # type: ignore[arg-type]
            meta.song_length_ms = dur
        except Exception:
            pass

    # Album art -> store path lazily; decode/convert only during RB3 export or UI art request
    art_path: Path | None = None
    art_png_bytes: bytes | None = None
    for cand in _ART_CANDIDATES:
        if cand in files_lower:
            art_path = files_lower[cand]
            break

    shortname = sanitize_shortname(f"{meta.artist}_{meta.name}" if meta.artist != "Unknown Artist" else meta.name)
    meta.shortname = shortname
    if not meta.song_id:
        meta.song_id = generate_numeric_song_id(shortname, meta.artist, meta.name)

    return LoadedSong(
        uid=uuid.uuid4().hex[:12],
        source=orig_source,
        metadata=meta,
        instruments=instruments,
        stems=stems,
        chart_path=chart_path,
        midi_path=midi_path,
        art_png_bytes=art_png_bytes,
        art_path=art_path,
        warnings=warnings,
    )


def read_clone_hero(path: Path, scratch_root: Path | None = None) -> list[LoadedSong]:
    """Read a Clone Hero folder, ZIP archive, or YARG .sng file into LoadedSong list."""
    if path.is_dir():
        src = SongSource(format=SourceFormat.CLONE_HERO_FOLDER, path=path, display_label=path.name)
        return [_load_folder(path, src)]

    if path.suffix.lower() == ".sng":
        if scratch_root is not None:
            scratch_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="7br_sng_", dir=scratch_root))
        _extract_sng(path, work_dir)
        src = SongSource(format=SourceFormat.YARG_SNG, path=path, display_label=path.name)
        return [_load_folder(work_dir, src)]

    if zipfile.is_zipfile(path):
        if scratch_root is not None:
            scratch_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="7br_zip_", dir=scratch_root))
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(work_dir)
        # Find all song folders inside extracted zip
        song_dirs: list[Path] = []
        for candidate in [work_dir, *work_dir.rglob("*")]:
            if candidate.is_dir():
                names = {p.name.lower() for p in candidate.iterdir() if p.is_file()}
                if "notes.mid" in names or "notes.chart" in names:
                    song_dirs.append(candidate)
        if not song_dirs:
            raise ValueError(f"No song folders (notes.mid / notes.chart) found inside {path.name}")
        out: list[LoadedSong] = []
        for sdir in song_dirs:
            src = SongSource(
                format=SourceFormat.CLONE_HERO_ZIP,
                path=path,
                display_label=f"{path.name} ({sdir.name})" if sdir != work_dir else path.name,
            )
            out.append(_load_folder(sdir, src))
        return out

    raise ValueError(f"Unsupported Clone Hero / YARG input: {path}")
