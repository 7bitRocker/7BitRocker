"""Reader for Xbox 360 Rock Band 3 CON / LIVE / PIRS packages (single songs and packs)."""

from __future__ import annotations

import uuid
from pathlib import Path

from seven_bit_rocker.converter.formats.dta import dta_entry_to_metadata, parse_dta
from seven_bit_rocker.converter.formats.midi import detect_instruments_from_midi, parse_midi
from seven_bit_rocker.converter.formats.mogg import EncryptedMoggError, extract_ogg_from_mogg
from seven_bit_rocker.converter.formats.png_xbox import decode_png_xbox
from seven_bit_rocker.converter.formats.stfs import StfsReader
from seven_bit_rocker.converter.models import LoadedSong, SongSource, SourceFormat, StemSpec


def read_rb3_con(con_path: Path) -> list[LoadedSong]:
    """Read an RB3 CON/LIVE/PIRS file (single song or pack) into LoadedSong objects."""
    songs: list[LoadedSong] = []
    with StfsReader(con_path) as stfs:
        all_files = stfs.list_files()
        dta_path = next((f for f in all_files if f.lower() == "songs/songs.dta"), None)
        if not dta_path:
            raise ValueError(f"No songs/songs.dta found inside {con_path.name}")

        dta_bytes = stfs.read_file(dta_path)
        entries = parse_dta(dta_bytes)
        if not entries:
            raise ValueError(f"songs/songs.dta in {con_path.name} contains no song entries")

        for entry in entries:
            meta, audio_info = dta_entry_to_metadata(entry)
            shortname = meta.shortname
            song_base = audio_info["song_base_path"].strip("/")
            # Typical base: songs/<shortname>/<shortname> -> folder songs/<shortname>
            song_folder = "/".join(song_base.split("/")[:-1]) if "/" in song_base else f"songs/{shortname}"
            prefix_lower = song_folder.lower() + "/"

            raw_files: dict[str, bytes] = {}
            for fpath in all_files:
                if fpath.lower().startswith(prefix_lower):
                    rel = fpath[len(prefix_lower) :]
                    raw_files[rel] = stfs.read_file(fpath)

            # Locate MIDI, MOGG, and album art inside raw_files
            midi_bytes: bytes | None = None
            mogg_bytes: bytes | None = None
            art_png_bytes: bytes | None = None
            warnings: list[str] = []

            for rel, fbytes in raw_files.items():
                low = rel.lower()
                if low.endswith(".mid"):
                    midi_bytes = fbytes
                elif low.endswith(".mogg"):
                    mogg_bytes = fbytes
                elif low.endswith("_keep.png_xbox") or low.endswith(".png_xbox"):
                    if art_png_bytes is None:
                        try:
                            art_png_bytes = decode_png_xbox(fbytes)
                        except Exception as exc:
                            warnings.append(f"Could not decode album art ({rel}): {exc}")

            # Fallback to STFS package thumbnail if song had no .png_xbox
            if art_png_bytes is None and stfs.metadata.thumbnail_bytes:
                art_png_bytes = stfs.metadata.thumbnail_bytes

            instruments: list[str] = []
            if midi_bytes:
                try:
                    midi = parse_midi(midi_bytes)
                    instruments = detect_instruments_from_midi(midi)
                except Exception as exc:
                    warnings.append(f"MIDI parse warning: {exc}")

            # Check MOGG encryption upfront so UI can warn user clearly
            error_msg: str | None = None
            if mogg_bytes:
                try:
                    # Only inspect header without copying full stream if unencrypted
                    if mogg_bytes[:4] != b"OggS":
                        import struct

                        ver = struct.unpack_from("<I", mogg_bytes, 0)[0]
                        if ver != 0x0A:
                            extract_ogg_from_mogg(mogg_bytes[:64])
                except EncryptedMoggError as exc:
                    warnings.append(str(exc))
            else:
                warnings.append("No .mogg audio file found for this song")

            # Build StemSpecs from songs.dta channel mapping
            stems: list[StemSpec] = []
            pans = audio_info["pans"]
            vols = audio_info["vols"]
            cores = audio_info["cores"]
            assigned: set[int] = set()
            for role, chs in audio_info["tracks"].items():
                assigned.update(chs)
                stems.append(
                    StemSpec(
                        role=role,
                        channels=chs,
                        pans=[pans[c] if c < len(pans) else 0.0 for c in chs],
                        vols=[vols[c] if c < len(vols) else 0.0 for c in chs],
                        cores=[cores[c] if c < len(cores) else -1 for c in chs],
                        channel_count=len(chs),
                    )
                )
            backing_chs = [c for c in range(len(pans)) if c not in assigned]
            if backing_chs:
                stems.append(
                    StemSpec(
                        role="backing",
                        channels=backing_chs,
                        pans=[pans[c] if c < len(pans) else 0.0 for c in backing_chs],
                        vols=[vols[c] if c < len(vols) else 0.0 for c in backing_chs],
                        cores=[cores[c] if c < len(cores) else -1 for c in backing_chs],
                        channel_count=len(backing_chs),
                    )
                )

            songs.append(
                LoadedSong(
                    uid=uuid.uuid4().hex[:12],
                    source=SongSource(
                        format=SourceFormat.RB3_CON,
                        path=con_path,
                        display_label=con_path.name,
                    ),
                    metadata=meta,
                    instruments=instruments,
                    stems=stems,
                    mogg_bytes=mogg_bytes,
                    midi_bytes=midi_bytes,
                    art_png_bytes=art_png_bytes,
                    rb3_raw_files=raw_files,
                    rb3_dta_node=entry,
                    rb3_shortname=shortname,
                    warnings=warnings,
                    error=error_msg,
                )
            )
    return songs
