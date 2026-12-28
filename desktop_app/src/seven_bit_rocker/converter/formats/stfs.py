"""Xbox 360 STFS (CON / LIVE / PIRS) container reader and CON writer."""

from __future__ import annotations

import hashlib
import io
import math
import os
import struct
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

BLOCK_SIZE = 0x1000
L0_COUNT = 0xAA  # 170 entries per hash table block
L1_COUNT = 0x70E4  # 170 * 170 = 28,900
L2_COUNT = 0x4AF768  # 170^3 = 4,913,000
RB3_TITLE_ID = 0x45410914


class StfsError(Exception):
    """Raised when an STFS package is invalid or corrupted."""


@dataclass
class StfsEntry:
    name: str
    is_dir: bool
    consecutive: bool
    valid_data_blocks: int
    allocated_blocks: int
    starting_block: int
    path_indicator: int
    file_size: int
    full_path: str = ""
    index: int = 0


@dataclass
class StfsMetadata:
    magic: str = "CON "
    header_size: int = 0x971A
    content_type: int = 0x00000001
    metadata_version: int = 2
    content_size: int = 0
    title_id: int = RB3_TITLE_ID
    display_name: str = ""
    display_description: str = ""
    title_name: str = "Rock Band 3"
    transfer_flags: int = 0xC0
    thumbnail_bytes: bytes = b""
    title_thumbnail_bytes: bytes = b""
    block_sep: int = 0x01
    table_shift: int = 0
    file_table_block_count: int = 0
    file_table_block_number: int = 0
    top_hash_table_hash: bytes = b"\x00" * 20
    total_allocated_blocks: int = 0
    total_unallocated_blocks: int = 0
    first_table_offset: int = 0xA000


def _read_be24(buf: bytes, offset: int) -> int:
    return (buf[offset] << 16) | (buf[offset + 1] << 8) | buf[offset + 2]


def _write_be24(val: int) -> bytes:
    return bytes([(val >> 16) & 0xFF, (val >> 8) & 0xFF, val & 0xFF])


def _read_le24(buf: bytes, offset: int) -> int:
    return buf[offset] | (buf[offset + 1] << 8) | (buf[offset + 2] << 16)


def _write_le24(val: int) -> bytes:
    return bytes([val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF])


def _dos_timestamp(dt: datetime | None = None) -> int:
    dt = dt or datetime.now()
    year = max(1980, min(2107, dt.year)) - 1980
    dos_date = (year << 9) | (dt.month << 5) | dt.day
    dos_time = (dt.hour << 11) | (dt.minute << 5) | (dt.second // 2)
    return (dos_date << 16) | dos_time


def _decode_utf16be_str(raw: bytes) -> str:
    # Each slot is up to 0x100 bytes (128 UTF-16BE chars); stop at double-null
    chars = []
    for i in range(0, len(raw) - 1, 2):
        code = (raw[i] << 8) | raw[i + 1]
        if code == 0:
            break
        chars.append(chr(code))
    return "".join(chars)


def _encode_utf16be_str(text: str, slot_bytes: int) -> bytes:
    max_chars = (slot_bytes // 2) - 1
    encoded = text[:max_chars].encode("utf-16-be")
    if len(encoded) > slot_bytes:
        encoded = encoded[:slot_bytes]
    return encoded.ljust(slot_bytes, b"\x00")


def data_block_to_backing(block_num: int, table_shift: int) -> int:
    """Map logical data block index to physical backing block index after first_table_offset."""
    s = 1 << table_shift
    l0 = (block_num // L0_COUNT) + 1
    l1 = ((block_num // L1_COUNT) + 1) if block_num >= L0_COUNT else 0
    l2 = ((block_num // L2_COUNT) + 1) if block_num >= L1_COUNT else 0
    return block_num + (l0 + l1 + l2) * s


def l0_table_backing(l0_index: int, table_shift: int) -> int:
    s = 1 << table_shift
    return data_block_to_backing(l0_index * L0_COUNT, table_shift) - s


def l1_table_backing(l1_index: int, table_shift: int) -> int:
    s = 1 << table_shift
    if l1_index == 0:
        return l0_table_backing(1, table_shift) - s
    return l0_table_backing(l1_index * L0_COUNT, table_shift) - s


def l2_table_backing(l2_index: int, table_shift: int) -> int:
    s = 1 << table_shift
    if l2_index == 0:
        return l1_table_backing(1, table_shift) - s
    return l1_table_backing(l2_index * L0_COUNT, table_shift) - s


def peek_stfs_header(path: Path) -> StfsMetadata | None:
    """Quickly read STFS header metadata (first 0x1720 bytes) without parsing the file table."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(0x1720)
    except OSError:
        return None
    if len(hdr) < 0x1720:
        return None
    magic = hdr[0:4].decode("ascii", errors="replace")
    if magic not in ("CON ", "LIVE", "PIRS"):
        return None

    header_size = struct.unpack_from(">I", hdr, 0x340)[0]
    first_table_offset = (header_size + 0xFFF) & ~0xFFF if header_size else 0xA000
    if first_table_offset < 0xA000:
        first_table_offset = 0xA000
    content_type = struct.unpack_from(">I", hdr, 0x344)[0]
    metadata_version = struct.unpack_from(">I", hdr, 0x348)[0]
    content_size = struct.unpack_from(">Q", hdr, 0x34C)[0]
    title_id = struct.unpack_from(">I", hdr, 0x360)[0]

    vol = hdr[0x379 : 0x379 + 0x24]
    block_sep = vol[2]
    table_shift = 0 if (block_sep & 1) == 1 else 1
    file_table_block_count = struct.unpack_from("<H", vol, 3)[0]
    file_table_block_number = _read_le24(vol, 5)
    top_hash = vol[8:28]
    total_alloc = struct.unpack_from(">I", vol, 28)[0]
    total_unalloc = struct.unpack_from(">I", vol, 32)[0]

    return StfsMetadata(
        magic=magic,
        header_size=header_size,
        content_type=content_type,
        metadata_version=metadata_version,
        content_size=content_size,
        title_id=title_id,
        display_name=_decode_utf16be_str(hdr[0x411 : 0x411 + 0x100]),
        display_description=_decode_utf16be_str(hdr[0xD11 : 0xD11 + 0x100]),
        title_name=_decode_utf16be_str(hdr[0x1691 : 0x1691 + 0x80]),
        transfer_flags=hdr[0x1711],
        block_sep=block_sep,
        table_shift=table_shift,
        file_table_block_count=file_table_block_count,
        file_table_block_number=file_table_block_number,
        top_hash_table_hash=top_hash,
        total_allocated_blocks=total_alloc,
        total_unallocated_blocks=total_unalloc,
        first_table_offset=first_table_offset,
    )


class StfsReader:
    """Reader for Xbox 360 STFS containers (CON, LIVE, PIRS)."""

    def __init__(self, source: Path | bytes | bytearray) -> None:
        if isinstance(source, (bytes, bytearray)):
            self._stream = io.BytesIO(source)
            self._owns_stream = True
            self._file_size = len(source)
        else:
            self._stream = open(source, "rb")
            self._owns_stream = True
            self._file_size = Path(source).stat().st_size

        self.metadata = self._parse_header()
        self.entries: list[StfsEntry] = []
        self._path_map: dict[str, StfsEntry] = {}
        self._parse_file_table()

    def close(self) -> None:
        if self._owns_stream and not self._stream.closed:
            self._stream.close()

    def __enter__(self) -> "StfsReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _read_at(self, offset: int, size: int) -> bytes:
        self._stream.seek(offset)
        data = self._stream.read(size)
        if len(data) < size:
            raise StfsError(f"Unexpected EOF reading {size} bytes at 0x{offset:X}")
        return data

    def _parse_header(self) -> StfsMetadata:
        if self._file_size < 0xA000:
            raise StfsError("File is too small to be a valid STFS container")
        hdr = self._read_at(0, 0x971A)
        magic = hdr[0:4].decode("ascii", errors="replace")
        if magic not in ("CON ", "LIVE", "PIRS"):
            raise StfsError(f"Invalid STFS magic: {magic!r}")

        header_size = struct.unpack_from(">I", hdr, 0x340)[0]
        first_table_offset = (header_size + 0xFFF) & ~0xFFF if header_size else 0xA000
        if first_table_offset < 0xA000:
            first_table_offset = 0xA000

        content_type = struct.unpack_from(">I", hdr, 0x344)[0]
        metadata_version = struct.unpack_from(">I", hdr, 0x348)[0]
        content_size = struct.unpack_from(">Q", hdr, 0x34C)[0]
        title_id = struct.unpack_from(">I", hdr, 0x360)[0]

        vol = hdr[0x379 : 0x379 + 0x24]
        block_sep = vol[2]
        file_table_block_count = struct.unpack_from("<H", vol, 3)[0]
        file_table_block_number = _read_le24(vol, 5)
        top_hash = vol[8:28]
        total_alloc = struct.unpack_from(">I", vol, 28)[0]
        total_unalloc = struct.unpack_from(">I", vol, 32)[0]

        table_shift = 0 if (block_sep & 1) == 1 else 1

        display_name = _decode_utf16be_str(hdr[0x411 : 0x411 + 0x100])
        display_desc = _decode_utf16be_str(hdr[0xD11 : 0xD11 + 0x100])
        title_name = _decode_utf16be_str(hdr[0x1691 : 0x1691 + 0x80])
        transfer_flags = hdr[0x1711]

        thumb_size = struct.unpack_from(">I", hdr, 0x1712)[0]
        title_thumb_size = struct.unpack_from(">I", hdr, 0x1716)[0]
        thumb_bytes = hdr[0x171A : 0x171A + min(thumb_size, 0x4000)] if thumb_size else b""
        title_thumb_bytes = (
            hdr[0x571A : 0x571A + min(title_thumb_size, 0x4000)] if title_thumb_size else b""
        )

        return StfsMetadata(
            magic=magic,
            header_size=header_size,
            content_type=content_type,
            metadata_version=metadata_version,
            content_size=content_size,
            title_id=title_id,
            display_name=display_name,
            display_description=display_desc,
            title_name=title_name,
            transfer_flags=transfer_flags,
            thumbnail_bytes=thumb_bytes,
            title_thumbnail_bytes=title_thumb_bytes,
            block_sep=block_sep,
            table_shift=table_shift,
            file_table_block_count=file_table_block_count,
            file_table_block_number=file_table_block_number,
            top_hash_table_hash=top_hash,
            total_allocated_blocks=total_alloc,
            total_unallocated_blocks=total_unalloc,
            first_table_offset=first_table_offset,
        )

    def _backing_offset(self, backing_block: int) -> int:
        return self.metadata.first_table_offset + backing_block * BLOCK_SIZE

    def _read_backing_block(self, backing_block: int) -> bytes:
        return self._read_at(self._backing_offset(backing_block), BLOCK_SIZE)

    def _read_data_block(self, block_num: int) -> bytes:
        backing = data_block_to_backing(block_num, self.metadata.table_shift)
        return self._read_backing_block(backing)

    def _get_l0_entry(self, block_num: int) -> tuple[bytes, int, int]:
        """Return (sha1, status, next_block) for logical data block_num."""
        s = 1 << self.metadata.table_shift
        l0_idx = block_num // L0_COUNT
        entry_idx = block_num % L0_COUNT

        secondary_offset = 0
        if s == 2 and self.metadata.total_allocated_blocks > L0_COUNT:
            # Check parent L1 entry bit 6 (0x40) to pick primary vs secondary L0 block
            l1_idx = l0_idx // L0_COUNT
            l1_entry_idx = l0_idx % L0_COUNT
            l1_sec = 0
            if self.metadata.total_allocated_blocks > L1_COUNT:
                l2_block = self._read_backing_block(l2_table_backing(0, self.metadata.table_shift))
                l2_status = l2_block[l1_idx * 0x18 + 0x14]
                if l2_status & 0x40:
                    l1_sec = 1
            l1_block = self._read_backing_block(
                l1_table_backing(l1_idx, self.metadata.table_shift) + l1_sec
            )
            l1_status = l1_block[l1_entry_idx * 0x18 + 0x14]
            if l1_status & 0x40:
                secondary_offset = 1
        elif s == 2:
            # Root is L0[0], check block_sep bit 1 (0x02) for active block
            if (self.metadata.block_sep & 0x02) != 0:
                secondary_offset = 1

        l0_backing = l0_table_backing(l0_idx, self.metadata.table_shift) + secondary_offset
        l0_block = self._read_backing_block(l0_backing)
        off = entry_idx * 0x18
        sha = l0_block[off : off + 20]
        status = l0_block[off + 20]
        nxt = _read_be24(l0_block, off + 21)
        return sha, status, nxt

    def _iter_chain(self, start_block: int, count: int, consecutive: bool) -> list[int]:
        if count <= 0:
            return []
        if consecutive:
            return [start_block + i for i in range(count)]
        blocks: list[int] = []
        cur = start_block
        seen: set[int] = set()
        for _ in range(count):
            if cur == 0xFFFFFF or cur in seen:
                break
            seen.add(cur)
            blocks.append(cur)
            _, _, cur = self._get_l0_entry(cur)
        return blocks

    def _parse_file_table(self) -> None:
        ft_blocks = self._iter_chain(
            self.metadata.file_table_block_number,
            self.metadata.file_table_block_count,
            consecutive=False,
        )
        # Some packages store file table consecutively without L0 next pointers
        if len(ft_blocks) < self.metadata.file_table_block_count:
            ft_blocks = [
                self.metadata.file_table_block_number + i
                for i in range(self.metadata.file_table_block_count)
            ]

        raw_table = b"".join(self._read_data_block(b) for b in ft_blocks)
        entries: list[StfsEntry] = []
        for idx in range(0, len(raw_table) // 0x40):
            rec = raw_table[idx * 0x40 : (idx + 1) * 0x40]
            if rec[0] == 0:
                break
            flags = rec[0x28]
            name_len = flags & 0x3F
            if name_len == 0 or name_len > 40:
                break
            name = rec[0:name_len].decode("utf-8", errors="replace")
            consecutive = bool(flags & 0x40)
            is_dir = bool(flags & 0x80)
            valid_blocks = _read_le24(rec, 0x29)
            alloc_blocks = _read_le24(rec, 0x2C)
            start_block = _read_le24(rec, 0x2F)
            path_ind = struct.unpack_from(">h", rec, 0x32)[0]
            file_size = struct.unpack_from(">I", rec, 0x34)[0]
            entries.append(
                StfsEntry(
                    name=name,
                    is_dir=is_dir,
                    consecutive=consecutive,
                    valid_data_blocks=valid_blocks,
                    allocated_blocks=alloc_blocks,
                    starting_block=start_block,
                    path_indicator=path_ind,
                    file_size=file_size,
                    index=idx,
                )
            )

        # Resolve full POSIX-like paths
        for e in entries:
            parts = [e.name]
            parent = e.path_indicator
            guard = 0
            while parent != -1 and 0 <= parent < len(entries) and guard < 64:
                parts.append(entries[parent].name)
                parent = entries[parent].path_indicator
                guard += 1
            e.full_path = "/".join(reversed(parts))
            self._path_map[e.full_path.lower()] = e

        self.entries = entries

    def list_files(self) -> list[str]:
        return [e.full_path for e in self.entries if not e.is_dir]

    def has_file(self, path: str) -> bool:
        norm = path.strip("/").lower()
        entry = self._path_map.get(norm)
        return entry is not None and not entry.is_dir

    def read_file(self, path: str) -> bytes:
        norm = path.strip("/").lower()
        entry = self._path_map.get(norm)
        if entry is None or entry.is_dir:
            raise FileNotFoundError(f"File not found in STFS package: {path}")
        if entry.file_size == 0:
            return b""
        needed_blocks = math.ceil(entry.file_size / BLOCK_SIZE)
        blocks = self._iter_chain(entry.starting_block, needed_blocks, entry.consecutive)
        if len(blocks) < needed_blocks:
            raise StfsError(
                f"Truncated block chain for {path}: expected {needed_blocks}, got {len(blocks)}"
            )
        chunks = [self._read_data_block(b) for b in blocks]
        return b"".join(chunks)[: entry.file_size]

    def verify_integrity(self) -> tuple[bool, list[str]]:
        """Verify header hash, top hash, and every allocated data block SHA-1."""
        errors: list[str] = []
        hdr = self._read_at(0, self.metadata.first_table_offset)
        expected_hdr_hash = hdr[0x32C:0x340]
        actual_hdr_hash = hashlib.sha1(hdr[0x344:]).digest()
        if expected_hdr_hash != actual_hdr_hash:
            errors.append("Header SHA-1 mismatch at 0x32C")

        total = self.metadata.total_allocated_blocks
        if total == 0:
            return len(errors) == 0, errors

        s = 1 << self.metadata.table_shift
        num_l0 = math.ceil(total / L0_COUNT)

        # Verify L0 block hashes for every active data block
        l0_hashes: list[bytes] = []
        for l0_idx in range(num_l0):
            l0_blk = self._read_backing_block(l0_table_backing(l0_idx, self.metadata.table_shift))
            l0_hashes.append(hashlib.sha1(l0_blk).digest())
            start_b = l0_idx * L0_COUNT
            end_b = min(total, start_b + L0_COUNT)
            for b in range(start_b, end_b):
                entry_idx = b % L0_COUNT
                expected_sha = l0_blk[entry_idx * 0x18 : entry_idx * 0x18 + 20]
                actual_sha = hashlib.sha1(self._read_data_block(b)).digest()
                if expected_sha != actual_sha:
                    errors.append(f"Data block {b} SHA-1 mismatch")
                    break

        if total <= L0_COUNT:
            if l0_hashes[0] != self.metadata.top_hash_table_hash:
                errors.append("Top hash (L0[0]) mismatch")
        elif total <= L1_COUNT:
            num_l1 = math.ceil(num_l0 / L0_COUNT)
            l1_hashes: list[bytes] = []
            for l1_idx in range(num_l1):
                l1_blk = self._read_backing_block(
                    l1_table_backing(l1_idx, self.metadata.table_shift)
                )
                l1_hashes.append(hashlib.sha1(l1_blk).digest())
                for k in range(l1_idx * L0_COUNT, min(num_l0, (l1_idx + 1) * L0_COUNT)):
                    off = (k % L0_COUNT) * 0x18
                    if l1_blk[off : off + 20] != l0_hashes[k]:
                        errors.append(f"L1[{l1_idx}] -> L0[{k}] hash mismatch")
                        break
            if l1_hashes[0] != self.metadata.top_hash_table_hash:
                errors.append("Top hash (L1[0]) mismatch")
        else:
            num_l1 = math.ceil(num_l0 / L0_COUNT)
            l1_hashes = []
            for l1_idx in range(num_l1):
                l1_blk = self._read_backing_block(
                    l1_table_backing(l1_idx, self.metadata.table_shift)
                )
                l1_hashes.append(hashlib.sha1(l1_blk).digest())
                for k in range(l1_idx * L0_COUNT, min(num_l0, (l1_idx + 1) * L0_COUNT)):
                    off = (k % L0_COUNT) * 0x18
                    if l1_blk[off : off + 20] != l0_hashes[k]:
                        errors.append(f"L1[{l1_idx}] -> L0[{k}] hash mismatch")
                        break
            l2_blk = self._read_backing_block(l2_table_backing(0, self.metadata.table_shift))
            for j in range(num_l1):
                off = j * 0x18
                if l2_blk[off : off + 20] != l1_hashes[j]:
                    errors.append(f"L2[0] -> L1[{j}] hash mismatch")
                    break
            if hashlib.sha1(l2_blk).digest() != self.metadata.top_hash_table_hash:
                errors.append("Top hash (L2[0]) mismatch")

        return len(errors) == 0, errors


def _default_con_icon_png() -> bytes:
    """Create a minimal 64x64 PNG icon for CON packages."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (64, 64), (24, 24, 34, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((4, 4, 60, 60), outline=(99, 102, 241, 255), width=3)
    draw.text((14, 24), "7BR", fill=(244, 244, 248, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _normalize_icon_png(raw: bytes | None) -> bytes:
    if not raw:
        return _default_con_icon_png()
    from PIL import Image

    img = Image.open(io.BytesIO(raw)).convert("RGBA").resize((64, 64), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    if len(data) > 0x4000:
        img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
    return data[:0x4000]


def _rev_quadwords(buf: bytes) -> bytes:
    chunks = [buf[i : i + 8] for i in range(0, len(buf), 8)]
    return b"".join(reversed(chunks))


def verify_con_signature(source: Path | bytes | bytearray) -> bool:
    """Verify the RSA-1024 public-key signature (0x1AC..0x22C) of a CON package."""
    if isinstance(source, (bytes, bytearray)):
        hdr = bytes(source[:0x344])
    else:
        with open(source, "rb") as f:
            hdr = f.read(0x344)
    if len(hdr) < 0x344 or hdr[0:4] != b"CON ":
        return False

    cert = hdr[0x04:0x1AC]
    sig = hdr[0x1AC:0x22C]
    if struct.unpack_from(">H", cert, 0)[0] != 0x01A8:
        return False

    e = struct.unpack_from(">I", cert, 0x24)[0]
    n = int.from_bytes(_rev_quadwords(cert[0x28:0xA8]), "big")
    if e < 3 or n <= 0:
        return False

    s = int.from_bytes(sig[::-1], "big")
    if s <= 0 or s >= n:
        return False

    dec = pow(s, e, n).to_bytes(128, "big")
    sha = hashlib.sha1(hdr[0x22C:0x344]).digest()
    asn1_prefix = bytes.fromhex("3021300906052b0e03021a05000414")
    expected = b"\x00\x01" + (b"\xff" * (128 - 3 - len(asn1_prefix) - len(sha))) + b"\x00" + asn1_prefix + sha
    return dec == expected


def _sign_con_header_with_kv(hdr: bytearray, kv_path: Path) -> None:
    """Copy cert and RSA-1024 sign a CON header using a user-supplied KV.bin."""
    try:
        kv_data = kv_path.read_bytes()
    except OSError:
        return

    cert_off = next(
        (
            off
            for off in (0x9C8, 0x9B8, 0x000)
            if len(kv_data) >= off + 0x1A8 and struct.unpack_from(">H", kv_data, off)[0] == 0x01A8
        ),
        None,
    )
    if cert_off is None:
        return

    cert = kv_data[cert_off : cert_off + 0x1A8]
    hdr[0x04:0x1AC] = cert

    rsa_off = next(
        (
            off
            for off in (0x298, 0x288, 0x1A8)
            if len(kv_data) >= off + 0x1C8
            and struct.unpack_from(">II", kv_data, off) == (16, 0x10001)
        ),
        None,
    )
    if rsa_off is None:
        return

    def _xecrypt_to_int(buf: bytes) -> int:
        return int.from_bytes(_rev_quadwords(buf), "big")

    n = _xecrypt_to_int(kv_data[rsa_off + 0x08 : rsa_off + 0x88])
    p = _xecrypt_to_int(kv_data[rsa_off + 0x88 : rsa_off + 0xC8])
    q = _xecrypt_to_int(kv_data[rsa_off + 0xC8 : rsa_off + 0x108])
    dp = _xecrypt_to_int(kv_data[rsa_off + 0x108 : rsa_off + 0x148])
    dq = _xecrypt_to_int(kv_data[rsa_off + 0x148 : rsa_off + 0x188])
    qi = _xecrypt_to_int(kv_data[rsa_off + 0x188 : rsa_off + 0x1C8])
    if p * q != n or p <= 1 or q <= 1:
        return

    try:
        # Pure-Python PKCS#1 v1.5 + SHA-1 RSA-1024 signing (no cryptography wheel needed)
        e = 0x10001
        phi = (p - 1) * (q - 1)
        d = pow(e, -1, phi)
        sha = hashlib.sha1(bytes(hdr[0x22C:0x344])).digest()
        asn1_prefix = bytes.fromhex("3021300906052b0e03021a05000414")
        em = (
            b"\x00\x01"
            + (b"\xff" * (128 - 3 - len(asn1_prefix) - len(sha)))
            + b"\x00"
            + asn1_prefix
            + sha
        )
        m = int.from_bytes(em, "big")
        sig = pow(m, d, n).to_bytes(128, "big")
        # Retail Xbox 360 CON stores the 128-byte RSA signature in full reversed byte order
        hdr[0x1AC:0x22C] = sig[::-1]
    except Exception:
        return


class StfsBuilder:
    """Builds a valid Type 1 Female (Read-Only) Xbox 360 STFS CON container."""

    def __init__(
        self,
        display_name: str = "7BR Mixer Package",
        display_description: str = "Created by 7BR Mixer",
        title_name: str = "Rock Band 3",
        title_id: int = RB3_TITLE_ID,
        content_type: int = 0x00000001,
        thumbnail_png: bytes | None = None,
        title_thumbnail_png: bytes | None = None,
        kv_path: Path | None = None,
    ) -> None:
        self.display_name = display_name
        self.display_description = display_description
        self.title_name = title_name
        self.title_id = title_id
        self.content_type = content_type
        self.thumbnail_png = _normalize_icon_png(thumbnail_png)
        self.title_thumbnail_png = _normalize_icon_png(title_thumbnail_png or thumbnail_png)
        self.kv_path = kv_path
        self._files: list[tuple[str, bytes | None, Path | None]] = []

    def add_file(self, virtual_path: str, data: bytes) -> None:
        clean = "/".join(p for p in virtual_path.replace("\\", "/").split("/") if p)
        if not clean:
            raise ValueError("Empty virtual path")
        self._files.append((clean, data, None))

    def add_file_path(self, virtual_path: str, file_path: Path) -> None:
        clean = "/".join(p for p in virtual_path.replace("\\", "/").split("/") if p)
        if not clean:
            raise ValueError("Empty virtual path")
        self._files.append((clean, None, Path(file_path)))

    def build_to_bytes(self) -> bytes:
        buf = io.BytesIO()
        self.write(buf)
        return buf.getvalue()

    def write(
        self,
        target: Path | io.IOBase,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> None:
        """Compile and stream all added files into a complete STFS Type 1 (0xAD0E/0xB000) CON image."""
        # 1. Build deterministic directory tree (directories in parent-first order)
        dirs_seen: dict[str, int] = {}
        raw_entries: list[dict] = []

        all_dir_paths: list[str] = []
        for vpath, _, _ in self._files:
            parts = vpath.split("/")
            for i in range(1, len(parts)):
                dpath = "/".join(parts[:i])
                if dpath not in dirs_seen:
                    dirs_seen[dpath] = -1
                    all_dir_paths.append(dpath)

        for dpath in all_dir_paths:
            parts = dpath.split("/")
            name = parts[-1][:40]
            parent_path = "/".join(parts[:-1])
            parent_idx = dirs_seen[parent_path] if parent_path else -1
            idx = len(raw_entries)
            dirs_seen[dpath] = idx
            raw_entries.append(
                {
                    "name": name,
                    "is_dir": True,
                    "parent_idx": parent_idx,
                    "file_size": 0,
                    "start_block": 0,
                    "num_blocks": 0,
                }
            )

        sorted_files = sorted(self._files, key=lambda x: x[0].lower())
        total_entries = len(raw_entries) + len(sorted_files)
        ft_start_block = 0
        ft_block_count = max(1, math.ceil(max(0x40, total_entries * 0x40) / BLOCK_SIZE))

        # Assign file blocks immediately AFTER the File Table (which sits at Data Block 0)
        next_block = ft_block_count
        chain_ends: set[int] = {ft_block_count - 1}
        planned_files: list[tuple[bytes | None, Path | None, int, int]] = []
        for vpath, fdata, fpath in sorted_files:
            parts = vpath.split("/")
            name = parts[-1][:40]
            parent_path = "/".join(parts[:-1])
            parent_idx = dirs_seen[parent_path] if parent_path else -1
            if fdata is not None:
                fsize = len(fdata)
            elif fpath is not None:
                fsize = fpath.stat().st_size
            else:
                fsize = 0
            nblocks = math.ceil(fsize / BLOCK_SIZE) if fsize > 0 else 0
            start_b = next_block if nblocks > 0 else 0
            if nblocks > 0:
                chain_ends.add(start_b + nblocks - 1)
            planned_files.append((fdata, fpath, start_b, nblocks))
            next_block += nblocks
            raw_entries.append(
                {
                    "name": name,
                    "is_dir": False,
                    "parent_idx": parent_idx,
                    "file_size": fsize,
                    "start_block": start_b,
                    "num_blocks": nblocks,
                }
            )

        # 2. Pack directory entries into 0x40-byte records, padded to ft_block_count * 0x1000
        dos_ts = _dos_timestamp()
        dir_buf = bytearray()
        for e in raw_entries:
            rec = bytearray(0x40)
            name_bytes = e["name"].encode("ascii", errors="replace")[:40]
            rec[0 : len(name_bytes)] = name_bytes
            flags = len(name_bytes) & 0x3F
            if e["is_dir"]:
                flags |= 0x80
            rec[0x28] = flags
            rec[0x29:0x2C] = _write_le24(e["num_blocks"])
            rec[0x2C:0x2F] = _write_le24(e["num_blocks"])
            rec[0x2F:0x32] = _write_le24(e["start_block"])
            struct.pack_into(">h", rec, 0x32, e["parent_idx"])
            struct.pack_into(">I", rec, 0x34, e["file_size"])
            struct.pack_into(">II", rec, 0x38, dos_ts, dos_ts)
            dir_buf.extend(rec)

        if not dir_buf:
            dir_buf.extend(b"\x00" * 0x40)
        padded_dir = bytes(dir_buf).ljust(ft_block_count * BLOCK_SIZE, b"\x00")

        total_data_blocks = next_block
        table_shift = 0  # Female / Type 1
        first_table_offset = 0xB000
        last_backing = data_block_to_backing(total_data_blocks - 1, table_shift)
        total_backing_blocks = last_backing + 1
        backing_size = total_backing_blocks * BLOCK_SIZE

        owns_stream = isinstance(target, (str, os.PathLike))
        if owns_stream:
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            out_f: io.IOBase = open(target, "wb")
        else:
            out_f = target

        try:
            # 3. Stream File Table (blocks 0..ft_block_count-1) + file data blocks to disk
            data_hashes: list[bytes] = []
            written_blocks = 0

            def write_data_block(b_idx: int, blk_bytes: bytes) -> None:
                nonlocal written_blocks
                data_hashes.append(hashlib.sha1(blk_bytes).digest())
                pos = first_table_offset + data_block_to_backing(b_idx, table_shift) * BLOCK_SIZE
                out_f.seek(pos)
                out_f.write(blk_bytes)
                written_blocks += 1
                if progress_cb and (written_blocks % 256 == 0 or written_blocks == total_data_blocks):
                    progress_cb(written_blocks, total_data_blocks)

            for i in range(ft_block_count):
                write_data_block(
                    ft_start_block + i, padded_dir[i * BLOCK_SIZE : (i + 1) * BLOCK_SIZE]
                )

            for fdata, fpath, start_b, nblocks in planned_files:
                if nblocks == 0:
                    continue
                if fdata is not None:
                    for i in range(nblocks):
                        chunk = fdata[i * BLOCK_SIZE : (i + 1) * BLOCK_SIZE]
                        if len(chunk) < BLOCK_SIZE:
                            chunk = chunk.ljust(BLOCK_SIZE, b"\x00")
                        write_data_block(start_b + i, chunk)
                elif fpath is not None:
                    with open(fpath, "rb") as src_f:
                        for i in range(nblocks):
                            chunk = src_f.read(BLOCK_SIZE)
                            if len(chunk) < BLOCK_SIZE:
                                chunk = chunk.ljust(BLOCK_SIZE, b"\x00")
                            write_data_block(start_b + i, chunk)

            # 4. Compute & write L0, L1, L2 hash tables
            num_l0 = math.ceil(total_data_blocks / L0_COUNT)
            l0_hashes: list[bytes] = []

            for l0_idx in range(num_l0):
                blk = bytearray(BLOCK_SIZE)
                start_b = l0_idx * L0_COUNT
                end_b = min(total_data_blocks, start_b + L0_COUNT)
                for b in range(start_b, end_b):
                    entry_idx = b % L0_COUNT
                    off = entry_idx * 0x18
                    blk[off : off + 20] = data_hashes[b]
                    blk[off + 20] = 0x80
                    nxt = 0xFFFFFF if b in chain_ends else (b + 1)
                    blk[off + 21 : off + 24] = _write_be24(nxt)
                bbytes = bytes(blk)
                l0_hashes.append(hashlib.sha1(bbytes).digest())
                out_f.seek(first_table_offset + l0_table_backing(l0_idx, table_shift) * BLOCK_SIZE)
                out_f.write(bbytes)

            if total_data_blocks <= L0_COUNT:
                top_hash = l0_hashes[0]
            else:
                num_l1 = math.ceil(num_l0 / L0_COUNT)
                l1_hashes: list[bytes] = []
                for l1_idx in range(num_l1):
                    blk = bytearray(BLOCK_SIZE)
                    start_k = l1_idx * L0_COUNT
                    end_k = min(num_l0, start_k + L0_COUNT)
                    for k in range(start_k, end_k):
                        off = (k % L0_COUNT) * 0x18
                        blk[off : off + 20] = l0_hashes[k]
                        blk[off + 20] = 0x00
                        blk[off + 21 : off + 24] = b"\x00\x00\x00"
                    bbytes = bytes(blk)
                    l1_hashes.append(hashlib.sha1(bbytes).digest())
                    out_f.seek(
                        first_table_offset + l1_table_backing(l1_idx, table_shift) * BLOCK_SIZE
                    )
                    out_f.write(bbytes)

                if total_data_blocks <= L1_COUNT:
                    top_hash = l1_hashes[0]
                else:
                    blk = bytearray(BLOCK_SIZE)
                    for j, h in enumerate(l1_hashes):
                        off = j * 0x18
                        blk[off : off + 20] = h
                        blk[off + 20] = 0x00
                    l2_block = bytes(blk)
                    top_hash = hashlib.sha1(l2_block).digest()
                    out_f.seek(first_table_offset + l2_table_backing(0, table_shift) * BLOCK_SIZE)
                    out_f.write(l2_block)

            # 5. Assemble and write 0xB000 header at offset 0
            hdr = bytearray(first_table_offset)
            hdr[0:4] = b"CON "
            struct.pack_into(">H", hdr, 0x04, 0x01A8)  # Console Cert size

            # Unrestricted License entry 0: LicenseID=-1, LicenseBits=1, LicenseFlags=0
            struct.pack_into(">QII", hdr, 0x22C, 0xFFFFFFFFFFFFFFFF, 1, 0)

            struct.pack_into(">I", hdr, 0x340, 0xAD0E)
            struct.pack_into(">I", hdr, 0x344, self.content_type)
            struct.pack_into(">I", hdr, 0x348, 2)
            struct.pack_into(">Q", hdr, 0x34C, backing_size)
            struct.pack_into(">I", hdr, 0x360, self.title_id)
            # Platform/ExecType/Disc/DiscInSet = 0 (matches standard RB3 CONs)

            vol = bytearray(0x24)
            vol[0] = 0x24
            vol[1] = 0x00
            vol[2] = 0x01  # Female / Read-Only block separation
            struct.pack_into("<H", vol, 3, ft_block_count)
            vol[5:8] = _write_le24(ft_start_block)
            vol[8:28] = top_hash
            struct.pack_into(">I", vol, 28, total_data_blocks)
            struct.pack_into(">I", vol, 32, 0)
            hdr[0x379 : 0x379 + 0x24] = vol

            # Display Name, Description, Title Name
            hdr[0x411 : 0x411 + 0x100] = _encode_utf16be_str(self.display_name, 0x100)
            hdr[0xD11 : 0xD11 + 0x100] = _encode_utf16be_str(self.display_description, 0x100)
            hdr[0x1691 : 0x1691 + 0x80] = _encode_utf16be_str(self.title_name, 0x80)
            hdr[0x1711] = 0xC0

            struct.pack_into(">I", hdr, 0x1712, len(self.thumbnail_png))
            struct.pack_into(">I", hdr, 0x1716, len(self.title_thumbnail_png))
            hdr[0x171A : 0x171A + len(self.thumbnail_png)] = self.thumbnail_png
            hdr[0x571A : 0x571A + len(self.title_thumbnail_png)] = self.title_thumbnail_png

            # Header SHA-1 at 0x32C..0x33F covers 0x344..first_table_offset (0xB000) — MUST be computed BEFORE RSA signing!
            hdr[0x32C:0x340] = hashlib.sha1(hdr[0x344:]).digest()

            # Optional KV.bin RSA-1024 signing over 0x22C..0x344
            kv_candidate = self.kv_path if self.kv_path else (Path.cwd() / "KV.bin")
            if kv_candidate and kv_candidate.is_file():
                _sign_con_header_with_kv(hdr, kv_candidate)

            out_f.seek(0)
            out_f.write(hdr)
            if progress_cb:
                progress_cb(total_data_blocks, total_data_blocks)
        finally:
            if owns_stream:
                out_f.close()
