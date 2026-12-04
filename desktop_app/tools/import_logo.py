"""Import the official 7-Bit Rocker circular pixel logo into transparent sprite & multi-res .ico."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
_ENV_LOGO_SRC = os.environ.get("SEVENBR_LOGO_SRC", "").strip()
SRC_UPLOAD = Path(_ENV_LOGO_SRC) if _ENV_LOGO_SRC else Path()
LOCAL_COPY = ROOT / "Visual Elements" / "7br_logo_source.jpg"
SPRITES_DIR = ROOT / "assets" / "sprites"
ICONS_DIR = ROOT / "assets" / "icons"


def extract_logo(src_path: Path) -> Image.Image:
    """Remove only the exterior dark midnight backdrop via perimeter flood-fill."""
    rgb = np.array(Image.open(src_path).convert("RGB"))
    h, w, _ = rgb.shape

    # Sample exterior backdrop from all four corners
    corners = np.concatenate(
        [
            rgb[4:24, 4:24].reshape(-1, 3),
            rgb[4:24, w - 24 : w - 4].reshape(-1, 3),
            rgb[h - 24 : h - 4, 4:24].reshape(-1, 3),
            rgb[h - 24 : h - 4, w - 24 : w - 4].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(corners, axis=0).astype(np.float32)

    diff = rgb.astype(np.float32) - bg[None, None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))

    # Perimeter-connected exterior backdrop only — preserves dark interior inside the gold ring!
    cand = (dist <= 28.0).astype(np.uint8)
    _, labels = cv2.connectedComponents(cand, connectivity=4)
    border_labels = set(np.unique(labels[0, :]))
    border_labels.update(np.unique(labels[h - 1, :]))
    border_labels.update(np.unique(labels[:, 0]))
    border_labels.update(np.unique(labels[:, w - 1]))
    border_labels.discard(0)
    bg_mask = np.isin(labels, list(border_labels))

    # Gentle 1px dark-JPEG-halo cleanup strictly on outer edges
    kernel = np.ones((3, 3), np.uint8)
    edge = cv2.dilate(bg_mask.astype(np.uint8), kernel, iterations=1).astype(bool) & (~bg_mask)
    bg_mask |= edge & (dist <= 44.0)

    alpha = np.where(bg_mask, 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb, alpha])

    ys, xs = np.where(alpha > 0)
    x0, x1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 5)
    y0, y1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 5)
    cropped = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")

    # Fit cleanly onto a square transparent canvas
    side = max(cropped.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2), cropped)
    return square


def main() -> None:
    src = SRC_UPLOAD if (_ENV_LOGO_SRC and SRC_UPLOAD.is_file()) else LOCAL_COPY
    if not src.is_file():
        raise FileNotFoundError(f"Logo source not found: {src}")

    if src == SRC_UPLOAD:
        LOCAL_COPY.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, LOCAL_COPY)

    SPRITES_DIR.mkdir(parents=True, exist_ok=True)
    ICONS_DIR.mkdir(parents=True, exist_ok=True)

    logo_sq = extract_logo(src)

    # 512x512 crisp transparent emblem for Start Screen & About/Credits
    logo_512 = logo_sq.resize((512, 512), Image.Resampling.LANCZOS)
    logo_512.save(SPRITES_DIR / "7br_logo.png", optimize=True)

    # Multi-resolution Windows .ico (16, 32, 48, 256) + 256px PNG for taskbar & header bar
    img_256 = logo_sq.resize((256, 256), Image.Resampling.LANCZOS)
    img_48 = logo_sq.resize((48, 48), Image.Resampling.LANCZOS)
    img_32 = logo_sq.resize((32, 32), Image.Resampling.LANCZOS)
    img_16 = logo_sq.resize((16, 16), Image.Resampling.LANCZOS)

    img_256.save(ICONS_DIR / "7br_icon_256.png", optimize=True)
    img_256.save(
        ICONS_DIR / "7br_icon.ico",
        format="ICO",
        append_images=[img_48, img_32, img_16],
        sizes=[(256, 256), (48, 48), (32, 32), (16, 16)],
    )
    print("Exported 7br_logo.png, 7br_icon_256.png, and multi-res 7br_icon.ico successfully.")


if __name__ == "__main__":
    main()
