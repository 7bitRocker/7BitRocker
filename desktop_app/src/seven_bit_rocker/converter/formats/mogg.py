"""Harmonix MOGG container reader (0x0A & raw OggS) and unencrypted 0x0A writer."""

from __future__ import annotations

import struct


class MoggError(Exception):
    """Base error for MOGG parsing or building."""


class EncryptedMoggError(MoggError):
    """Raised when encountering an encrypted MOGG (version >= 0x0B)."""


def extract_ogg_from_mogg(data: bytes) -> bytes:
    """Extract the raw Ogg Vorbis stream from an unencrypted MOGG (0x0A or raw OggS)."""
    if len(data) < 16:
        raise MoggError("MOGG file is too small")

    if data[:4] == b"OggS":
        return data

    version = struct.unpack_from("<I", data, 0)[0]
    if version == 0x0A:
        ogg_offset = struct.unpack_from("<I", data, 4)[0]
        if ogg_offset >= len(data) or data[ogg_offset : ogg_offset + 4] != b"OggS":
            idx = data.find(b"OggS")
            if idx == -1:
                raise MoggError("MOGG v0x0A header does not contain an OggS stream")
            return data[idx:]
        return data[ogg_offset:]

    if version in (0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11):
        raise EncryptedMoggError(
            f"Encrypted MOGG (version 0x{version:02X}) detected. "
            "Decrypt it first (e.g. with C3/Nautilus or Onyx) before converting."
        )

    idx = data.find(b"OggS")
    if idx != -1 and idx < 65536:
        return data[idx:]
    raise MoggError(f"Unrecognized MOGG header version: 0x{version:08X}")


def _scan_ogg_pages(ogg_bytes: bytes) -> list[tuple[int, int]]:
    """Scan OggS page headers and return [(byte_offset, granule_pos), ...]."""
    pages: list[tuple[int, int]] = []
    pos = 0
    n = len(ogg_bytes)
    while pos + 27 <= n:
        if ogg_bytes[pos : pos + 4] != b"OggS":
            nxt = ogg_bytes.find(b"OggS", pos + 1)
            if nxt == -1:
                break
            pos = nxt
            continue
        granule = struct.unpack_from("<q", ogg_bytes, pos + 6)[0]
        num_segments = ogg_bytes[pos + 26]
        if pos + 27 + num_segments > n:
            break
        lacing = ogg_bytes[pos + 27 : pos + 27 + num_segments]
        body_size = sum(lacing)
        pages.append((pos, max(0, granule)))
        pos += 27 + num_segments + body_size
    return pages


def build_mogg_v10(ogg_bytes: bytes, chunk_size: int = 0x5000) -> bytes:
    """Wrap a standard Ogg Vorbis stream into an unencrypted Harmonix MOGG (version 0x0A)."""
    if not ogg_bytes.startswith(b"OggS"):
        raise MoggError("Input audio is not a valid Ogg Vorbis stream (missing OggS header)")

    pages = _scan_ogg_pages(ogg_bytes)
    if not pages:
        raise MoggError("No OggS pages found in Ogg stream")

    # Build seek table: entry at byte 0 (sample 0), then every >= chunk_size bytes
    entries: list[tuple[int, int]] = [(0, 0)]
    last_offset = 0
    for byte_off, granule in pages:
        if granule <= 0:
            continue
        if byte_off - last_offset >= chunk_size:
            entries.append((byte_off, granule))
            last_offset = byte_off

    num_entries = len(entries)
    ogg_offset = 16 + 8 * num_entries
    header = bytearray(ogg_offset)
    struct.pack_into("<IIII", header, 0, 0x0A, ogg_offset, chunk_size, num_entries)
    for i, (byte_off, sample_pos) in enumerate(entries):
        struct.pack_into("<II", header, 16 + i * 8, byte_off, sample_pos)

    return bytes(header) + ogg_bytes
