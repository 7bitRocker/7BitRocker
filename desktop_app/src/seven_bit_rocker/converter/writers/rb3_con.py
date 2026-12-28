"""Writer for single-song Rock Band 3 Xbox 360 CON containers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ..formats.audio import mux_stems_to_multichannel_ogg
from ..formats.chart import chart_bytes_to_midi_bytes
from ..formats.dta import (
    build_dta_entry,
    deduplicate_dta_entry,
    sanitize_shortname,
    serialize_dta,
)
from ..formats.midi import detect_instruments_from_midi, estimate_midi_duration_ms, parse_midi
from ..formats.mogg import build_mogg_v10
from ..formats.png_xbox import encode_png_xbox
from ..formats.stfs import RB3_TITLE_ID, StfsBuilder
from ..models import LoadedSong
from . import sanitize_filename


def _generate_fallback_cover_png(title: str, artist: str) -> bytes:
    """Create a clean 256x256 cover art PNG if a source song has no album art."""
    img = Image.new("RGBA", (256, 256), (22, 24, 38, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, 248, 248), outline=(99, 102, 241, 255), width=4)
    draw.rectangle((16, 16, 240, 48), fill=(55, 48, 163, 255))
    draw.text((26, 26), "7-BIT ROCKER CUSTOM", fill=(224, 231, 255, 255))
    draw.text((24, 108), title[:26], fill=(255, 255, 255, 255))
    draw.text((24, 138), artist[:28], fill=(165, 180, 252, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _prepare_rb3_song_assets(
    song: LoadedSong,
    used_shortnames: set[str],
    used_song_ids: set[int],
) -> tuple[list[Any], str, dict[str, bytes], bytes | None]:
    """Prepare (dta_entry, shortname, files_dict, preview_png_bytes) for one song inside an RB3 CON."""
    # Case 1: Song already came from an RB3 CON -> lossless preservation
    if song.rb3_dta_node is not None and song.rb3_raw_files:
        orig_short = song.rb3_shortname or sanitize_shortname(song.metadata.shortname or song.metadata.name)
        patched_entry, final_short, _ = deduplicate_dta_entry(
            song.rb3_dta_node,
            orig_short,
            used_shortnames,
            used_song_ids,
        )
        out_files: dict[str, bytes] = {}
        for rel_path, fbytes in song.rb3_raw_files.items():
            new_rel = rel_path
            if final_short != orig_short:
                parts = rel_path.replace("\\", "/").split("/")
                fname = parts[-1]
                if fname.startswith(orig_short):
                    fname = final_short + fname[len(orig_short) :]
                parts[-1] = fname
                new_rel = "/".join(parts)
            out_files[f"songs/{final_short}/{new_rel}"] = fbytes
        return patched_entry, final_short, out_files, song.art_png_bytes

    # Case 2: Clone Hero / YARG -> build RB3 assets
    meta = song.metadata
    base_short = sanitize_shortname(
        meta.shortname or (f"{meta.artist}_{meta.name}" if meta.artist != "Unknown Artist" else meta.name)
    )
    short = base_short
    suffix = 2
    while short in used_shortnames:
        tail = f"_{suffix}"
        short = f"{base_short[: 28 - len(tail)]}{tail}"
        suffix += 1
    used_shortnames.add(short)

    # Audio -> multi-channel OGG -> MOGG 0x0A
    if song.mogg_bytes:
        mogg_bytes = song.mogg_bytes
        tracks_mapping = [(st.role, st.channels) for st in song.stems if st.role != "backing"]
        pans = [p for st in song.stems for p in st.pans]
        vols = [v for st in song.stems for v in st.vols]
        cores = [c for st in song.stems for c in st.cores]
        audio_dur_ms = meta.song_length_ms
    else:
        ogg_bytes, tracks_mapping, pans, vols, cores, audio_dur_ms = mux_stems_to_multichannel_ogg(
            song.stems
        )
        mogg_bytes = build_mogg_v10(ogg_bytes)

    crowd_chs = [c for st in song.stems if st.role == "crowd" for c in st.channels] or None

    # MIDI (.mid directly or .chart -> .mid)
    if song.midi_bytes:
        midi_bytes = song.midi_bytes
        midi_obj = parse_midi(midi_bytes)
        midi_dur_ms = estimate_midi_duration_ms(midi_obj)
        if not song.instruments:
            song.instruments = detect_instruments_from_midi(midi_obj)
    elif song.midi_path and song.midi_path.exists():
        midi_bytes = song.midi_path.read_bytes()
        midi_obj = parse_midi(midi_bytes)
        midi_dur_ms = estimate_midi_duration_ms(midi_obj)
        if not song.instruments:
            song.instruments = detect_instruments_from_midi(midi_obj)
    elif song.chart_path and song.chart_path.exists():
        midi_bytes, midi_dur_ms, _ = chart_bytes_to_midi_bytes(
            song.chart_path.read_bytes(), fallback_duration_ms=audio_dur_ms
        )
    else:
        raise ValueError(f"Song '{meta.name}' has neither notes.mid nor notes.chart")

    meta.song_length_ms = max(meta.song_length_ms, audio_dur_ms, midi_dur_ms, 1000)

    # Ensure active instruments have non-zero RB3 rank so they appear in RB3 song list
    inst_set = set(song.instruments)
    if "guitar" in inst_set and meta.rank_guitar <= 0:
        meta.rank_guitar = 221
    if "bass" in inst_set and meta.rank_bass <= 0:
        meta.rank_bass = 228
    if "drums" in inst_set and meta.rank_drum <= 0:
        meta.rank_drum = 242
    if "vocals" in inst_set and meta.rank_vocals <= 0:
        meta.rank_vocals = 218
    if "keys" in inst_set and meta.rank_keys <= 0:
        meta.rank_keys = 211
    if meta.rank_band <= 0:
        meta.rank_band = 215

    # Album art -> .png_xbox
    art_png = song.art_png_bytes
    if not art_png and song.art_path and song.art_path.exists():
        art_png = song.art_path.read_bytes()
    if not art_png:
        art_png = _generate_fallback_cover_png(meta.name, meta.artist)
    png_xbox_bytes = encode_png_xbox(art_png, size=256)

    entry = build_dta_entry(
        meta=meta,
        shortname=short,
        tracks_mapping=tracks_mapping,
        pans=pans,
        vols=vols,
        cores=cores,
        crowd_channels=crowd_chs,
    )
    entry, short, _ = deduplicate_dta_entry(entry, short, used_shortnames - {short}, used_song_ids)

    out_files = {
        f"songs/{short}/{short}.mid": midi_bytes,
        f"songs/{short}/{short}.mogg": mogg_bytes,
        f"songs/{short}/gen/{short}_keep.png_xbox": png_xbox_bytes,
    }
    return entry, short, out_files, art_png


def write_single_rb3_con(
    song: LoadedSong,
    output_dir: Path,
    overwrite: bool = True,
    kv_path: Path | None = None,
) -> Path:
    """Export one LoadedSong as an individual Xbox 360 RB3 CON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = song.metadata
    base_name = sanitize_filename(
        f"{meta.artist} - {meta.name}_rb3con",
        fallback=meta.shortname or "rb3_song",
    )
    out_path = output_dir / base_name
    if out_path.exists() and not overwrite:
        idx = 2
        while (output_dir / f"{base_name}_{idx}").exists():
            idx += 1
        out_path = output_dir / f"{base_name}_{idx}"

    used_shorts: set[str] = set()
    used_ids: set[int] = set()
    entry, _, files, thumb_png = _prepare_rb3_song_assets(song, used_shorts, used_ids)

    builder = StfsBuilder(
        display_name=f"{meta.name} - {meta.artist}"[:120],
        display_description=f"RB3 Custom ({meta.charter or '7-Bit Rocker'})"[:120],
        title_name="Rock Band 3",
        title_id=RB3_TITLE_ID,
        thumbnail_png=thumb_png,
        title_thumbnail_png=thumb_png,
        kv_path=kv_path,
    )
    builder.add_file("songs/songs.dta", serialize_dta([entry]))
    for vpath, fbytes in files.items():
        builder.add_file(vpath, fbytes)
    builder.write(out_path)
    return out_path
