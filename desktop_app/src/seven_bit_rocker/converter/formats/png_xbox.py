"""Harmonix .png_xbox <-> PNG texture codec (32-byte HMX header + 16-bit swapped DXT1/DXT5)."""

from __future__ import annotations

import io
import struct
import numpy as np
from PIL import Image


class PngXboxError(Exception):
    """Raised on invalid .png_xbox texture data."""


# HMX 32-byte header: version(u8), bpp(u8), encoding(u32), mipmaps(u8), width(u16), height(u16), bpl(u16), pad(19B)
_HMX_HEADER_FMT = "<BBIBHHH19x"
_ENC_DXT1 = 8
_ENC_DXT5 = 24
_ENC_RGBA = 3


def _swap_16bit_words(data: bytes) -> bytes:
    if len(data) % 2 != 0:
        data = data + b"\x00"
    arr = np.frombuffer(data, dtype=np.uint8).reshape(-1, 2)
    return arr[:, ::-1].tobytes()


def _rgb888_to_rgb565(rgb: np.ndarray) -> np.ndarray:
    r = (rgb[..., 0].astype(np.uint16) >> 3) << 11
    g = (rgb[..., 1].astype(np.uint16) >> 2) << 5
    b = rgb[..., 2].astype(np.uint16) >> 3
    return r | g | b


def _rgb565_to_rgb888(c: np.ndarray) -> np.ndarray:
    r = ((c >> 11) & 0x1F).astype(np.uint8)
    g = ((c >> 5) & 0x3F).astype(np.uint8)
    b = (c & 0x1F).astype(np.uint8)
    r8 = (r << 3) | (r >> 2)
    g8 = (g << 2) | (g >> 4)
    b8 = (b << 3) | (b >> 2)
    return np.stack([r8, g8, b8], axis=-1)


def _encode_dxt1_blocks(rgba: np.ndarray) -> bytes:
    """Vectorized DXT1 (BC1) encoder for RGBA image with dimensions divisible by 4."""
    h, w, _ = rgba.shape
    bh, bw = h // 4, w // 4
    # Reshape into (N_blocks, 16, 3)
    rgb = rgba[:, :, :3].reshape(bh, 4, bw, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
    n_blocks = rgb.shape[0]

    # Luminance-based min/max endpoint selection per 4x4 block (fast & clean for album art)
    lum = (
        rgb[:, :, 0].astype(np.float32) * 0.299
        + rgb[:, :, 1].astype(np.float32) * 0.587
        + rgb[:, :, 2].astype(np.float32) * 0.114
    )
    min_idx = np.argmin(lum, axis=1)
    max_idx = np.argmax(lum, axis=1)
    ar = np.arange(n_blocks)
    c_min_rgb = rgb[ar, min_idx]
    c_max_rgb = rgb[ar, max_idx]

    c0 = _rgb888_to_rgb565(c_max_rgb)
    c1 = _rgb888_to_rgb565(c_min_rgb)

    # Ensure 4-color mode (c0 > c1) unless c0 == c1
    swap_mask = c0 < c1
    c0_fixed = np.where(swap_mask, c1, c0)
    c1_fixed = np.where(swap_mask, c0, c1)
    c0, c1 = c0_fixed, c1_fixed

    # Reconstruct 4-color palette per block: (N, 4, 3)
    p0 = _rgb565_to_rgb888(c0).astype(np.int32)
    p1 = _rgb565_to_rgb888(c1).astype(np.int32)
    p2 = (2 * p0 + p1) // 3
    p3 = (p0 + 2 * p1) // 3
    palette = np.stack([p0, p1, p2, p3], axis=1)  # (N, 4, 3)

    # Compute squared distance of each pixel to the 4 palette entries -> (N, 16, 4)
    diff = rgb[:, :, None, :].astype(np.int32) - palette[:, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    best = np.argmin(dist2, axis=-1).astype(np.uint32)  # (N, 16) in 0..3

    # When c0 == c1, force index 0
    eq_mask = (c0 == c1)[:, None]
    best = np.where(eq_mask, 0, best)

    # Pack 16 2-bit indices per block into uint32 little-endian
    shifts = (np.arange(16, dtype=np.uint32) * 2)[None, :]
    packed_idx = np.bitwise_or.reduce(best << shifts, axis=1)

    out = np.empty(n_blocks, dtype=np.dtype([("c0", "<u2"), ("c1", "<u2"), ("idx", "<u4")]))
    out["c0"] = c0
    out["c1"] = c1
    out["idx"] = packed_idx
    return out.tobytes()


def _decode_dxt1_blocks(raw_dxt1: bytes, width: int, height: int) -> Image.Image:
    """Vectorized DXT1 (BC1) decoder."""
    bh, bw = height // 4, width // 4
    n_blocks = bh * bw
    expected = n_blocks * 8
    if len(raw_dxt1) < expected:
        raise PngXboxError(f"Truncated DXT1 payload: got {len(raw_dxt1)}, expected {expected}")

    blk_dtype = np.dtype([("c0", "<u2"), ("c1", "<u2"), ("idx", "<u4")])
    blocks = np.frombuffer(raw_dxt1[:expected], dtype=blk_dtype)
    c0 = blocks["c0"]
    c1 = blocks["c1"]
    idx_u32 = blocks["idx"]

    p0 = _rgb565_to_rgb888(c0).astype(np.int32)
    p1 = _rgb565_to_rgb888(c1).astype(np.int32)

    opaque = c0 > c1
    p2 = np.where(opaque[:, None], (2 * p0 + p1) // 3, (p0 + p1) // 2)
    p3 = np.where(opaque[:, None], (p0 + 2 * p1) // 3, np.zeros_like(p0))

    palette = np.stack([p0, p1, p2, p3], axis=1).astype(np.uint8)  # (N, 4, 3)
    alpha_pal = np.full((n_blocks, 4, 1), 255, dtype=np.uint8)
    alpha_pal[~opaque, 3, 0] = 0
    palette_rgba = np.concatenate([palette, alpha_pal], axis=-1)  # (N, 4, 4)

    shifts = (np.arange(16, dtype=np.uint32) * 2)[None, :]
    indices = ((idx_u32[:, None] >> shifts) & 0x3).astype(np.intp)
    pixels = palette_rgba[np.arange(n_blocks)[:, None], indices]  # (N, 16, 4)

    img_arr = pixels.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(height, width, 4)
    return Image.fromarray(img_arr, mode="RGBA")


def _wrap_dds_header(width: int, height: int, fourcc: bytes, payload_size: int) -> bytes:
    # Standard 128-byte DDS header for DXT1/DXT5 Pillow fallback
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000, height, width, payload_size, 0, 1)
    struct.pack_into("<II", hdr, 76, 32, 0x4)  # DDPF_FOURCC
    hdr[84:88] = fourcc
    struct.pack_into("<I", hdr, 108, 0x1000)  # DDSCAPS_TEXTURE
    return bytes(hdr)


def encode_png_xbox(png_or_image: bytes | Image.Image, size: int = 256) -> bytes:
    """Convert any PNG/image into a 256x256 RB3 .png_xbox (DXT1 + 16-bit byte-swapped)."""
    if isinstance(png_or_image, (bytes, bytearray)):
        img = Image.open(io.BytesIO(png_or_image))
    else:
        img = png_or_image

    img = img.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    rgba = np.asarray(img, dtype=np.uint8)
    dxt1_le = _encode_dxt1_blocks(rgba)
    dxt1_xbox = _swap_16bit_words(dxt1_le)

    bpl = (size * 4) // 8  # 128 for 256px DXT1
    header = struct.pack(_HMX_HEADER_FMT, 1, 4, _ENC_DXT1, 0, size, size, bpl)
    return header + dxt1_xbox


def decode_png_xbox(data: bytes) -> bytes:
    """Decode a Harmonix .png_xbox texture to standard PNG bytes."""
    if len(data) < 32:
        raise PngXboxError("File too small to be a .png_xbox texture")

    version, bpp, encoding, mipmaps, width, height, bpl = struct.unpack_from(_HMX_HEADER_FMT, data, 0)
    if width == 0 or height == 0 or width > 4096 or height > 4096:
        raise PngXboxError(f"Invalid .png_xbox dimensions: {width}x{height}")

    payload = data[32:]
    if encoding == _ENC_DXT1 or (bpp == 4 and encoding not in (_ENC_DXT5, _ENC_RGBA)):
        swapped = _swap_16bit_words(payload)
        img = _decode_dxt1_blocks(swapped, width, height)
    elif encoding == _ENC_DXT5 or bpp == 8:
        swapped = _swap_16bit_words(payload)
        expected = (width // 4) * (height // 4) * 16
        dds = _wrap_dds_header(width, height, b"DXT5", expected) + swapped[:expected]
        img = Image.open(io.BytesIO(dds)).convert("RGBA")
    elif encoding == _ENC_RGBA or bpp == 32:
        expected = width * height * 4
        arr = np.frombuffer(payload[:expected], dtype=np.uint8).reshape(height, width, 4)
        img = Image.fromarray(arr, mode="RGBA")
    else:
        raise PngXboxError(f"Unsupported .png_xbox encoding={encoding}, bpp={bpp}")

    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()
