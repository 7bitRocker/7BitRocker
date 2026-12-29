"""Import and process custom 7-Bit Rocker band artwork & animations from 'Visual Elements'.

Produces crisp transparent-background RGBA PNG portraits and compact looping
transparent GIFs in `assets/band/` ready for dark CRT backgrounds and PyInstaller.

Run with a Python environment that has opencv-python, numpy, and pillow:
    python tools/import_visual_elements.py
"""

from __future__ import annotations

import argparse
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "Visual Elements"
OUT_DIR = ROOT / "assets" / "band"
SCRATCH_DIR = Path(os.environ.get("SEVENBR_SCRATCH_DIR", "") or (ROOT / "build" / "scratch"))

# Mapped cast from Visual Elements -> semantic band roles
STILL_MAP: dict[str, tuple[str, bool]] = {
    # role_name: (filename, remove_interior_bg_pockets)
    "guitar_lead": ("2a7ac16c-036b-4e2d-921d-469b459d3614.jpg", True),
    "guitar_rhythm": ("15841742988732756512.png", True),
    "bass": ("2821c51f-18ed-4316-aad7-7e8c65a660ed.jpg", True),
    "bass_thumbs_up": ("17635730163166504666.png", True),
    "drums": ("34b6c495-c49e-4705-9593-0d712cb3e29c.jpg", True),
    "keys": ("5b07e1e6-5c4f-45e5-8137-186cb79dee1a.jpg", True),
    "vocals_punk": ("50626519-7e8c-48be-ab3c-f8ca95d136ac.jpg", True),
    "vocals_pop": ("747334ca-74f7-4ba6-a122-f24c59949cb2.jpg", True),
}

ANIM_MAP: dict[str, tuple[str, bool]] = {
    # role_name: (mp4 filename, remove_interior_bg_pockets)
    "guitar_lead": ("gemini_generated_video_5fe963e3.mp4", True),
    "guitar_rhythm": ("gemini_generated_video_5e141a58.mp4", True),
    "bass": ("gemini_generated_video_5da42bfa.mp4", True),
    "bass_celebrate": ("gemini_generated_video_22daf5e3.mp4", True),
    "drums": ("gemini_generated_video_ae3d1145.mp4", True),
    "keys": ("gemini_generated_video_b19ddc1a.mp4", True),
    "vocals_punk": ("gemini_generated_video_9931b686.mp4", True),
    "vocals_pop": ("gemini_generated_video_31202efb.mp4", True),
}


def _crop_video_square(frame_rgb: np.ndarray) -> np.ndarray:
    """Crop black pillarbox bars from 1280x720 Veo clips to the central square stage."""
    h, w, _ = frame_rgb.shape
    if w <= h + 20:
        return frame_rgb
    col_mean = frame_rgb.mean(axis=(0, 2))
    active = np.where(col_mean > 35)[0]
    if len(active) < h // 2:
        margin = (w - h) // 2
        return frame_rgb[:, margin : margin + h]
    x0 = int(active[0]) + 4
    x1 = int(active[-1]) - 4
    return frame_rgb[:, x0:x1]


def _key_out_background(
    rgb: np.ndarray,
    remove_interior_pockets: bool = True,
    tol_outer: float = 34.0,
    tol_inner: float = 16.0,
) -> np.ndarray:
    """Extract clean transparent RGBA sprite using perimeter flood-fill + dark-CRT fringe cleanup."""
    h, w, _ = rgb.shape
    work = rgb.copy()

    # Sample uniform backdrop color from neutral pixels across the entire 4-edge perimeter
    # band (resisting bright VFX like yellow/pink lightning covering small corner patches).
    wm_y0 = int(h * 0.89)
    wm_x0 = int(w * 0.89)
    band = min(12, max(4, min(h, w) // 25))
    perim_mask = np.zeros((h, w), dtype=bool)
    perim_mask[:band, :] = True
    perim_mask[h - band :, :] = True
    perim_mask[:, :band] = True
    perim_mask[:, w - band :] = True
    perim_mask[wm_y0:, wm_x0:] = False
    perim_px = work[perim_mask]
    perim_sat = perim_px.max(axis=1).astype(np.int16) - perim_px.min(axis=1).astype(np.int16)
    perim_luma = perim_px.mean(axis=1)
    neutral_px = perim_px[(perim_sat <= 18) & (perim_luma >= 140)]
    if len(neutral_px) >= 100:
        bg = np.median(neutral_px, axis=0).astype(np.float32)
    else:
        corners = np.concatenate(
            [
                work[4:20, 4:20].reshape(-1, 3),
                work[4:20, w - 20 : w - 4].reshape(-1, 3),
                work[h - 24 : h - 8, 4:20].reshape(-1, 3),
            ],
            axis=0,
        )
        bg = np.median(corners, axis=0).astype(np.float32)

    # Erase faint bottom-right 'ai' corner watermark cleanly to bg color before flood-fill
    work[wm_y0:, wm_x0:] = bg.astype(np.uint8)

    # Compute Euclidean color distance to sampled backdrop
    diff = work.astype(np.float32) - bg[None, None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))

    # Perimeter-connected flood fill for exterior backdrop
    candidate_outer = (dist <= tol_outer).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(candidate_outer, connectivity=4)

    border_labels = set(np.unique(labels[0, :]))
    border_labels.update(np.unique(labels[h - 1, :]))
    border_labels.update(np.unique(labels[:, 0]))
    border_labels.update(np.unique(labels[:, w - 1]))
    border_labels.discard(0)

    bg_mask = np.isin(labels, list(border_labels))

    # Optional cleanup of enclosed background pockets (e.g. between legs / drum stands)
    if remove_interior_pockets:
        is_bright_bg = float(bg.mean()) >= 232.0
        inner_tol = 13.0 if is_bright_bg else tol_inner
        inner_cand = (dist <= inner_tol) & (~bg_mask)
        sat = work.max(axis=2).astype(np.int16) - work.min(axis=2).astype(np.int16)
        inner_cand &= sat <= 14
        if is_bright_bg:
            # On bright/cream backdrops, protect small white facial details (eyes/teeth/skull),
            # while still removing large neutral backdrop pockets trapped behind lightning VFX.
            large_pocket_cand = (dist <= tol_outer * 0.85) & (~bg_mask) & (sat <= 16)
            n_lg, lbl_lg, stats_lg, _ = cv2.connectedComponentsWithStats(
                large_pocket_cand.astype(np.uint8), connectivity=4
            )
            min_large_pocket = max(160, int((h * w) * 0.0015))
            for cid in range(1, n_lg):
                if stats_lg[cid, cv2.CC_STAT_AREA] >= min_large_pocket:
                    bg_mask |= lbl_lg == cid
            inner_cand[: int(h * 0.48), :] = False
        n_in, lbl_in, stats, _ = cv2.connectedComponentsWithStats(
            inner_cand.astype(np.uint8), connectivity=4
        )
        min_pocket = max(6, int((h * w) * 0.00018))
        for cid in range(1, n_in):
            if stats[cid, cv2.CC_STAT_AREA] >= min_pocket:
                bg_mask |= lbl_in == cid

    # Dark-CRT matte decontamination: trim 1px light-gray JPEG halo touching transparency
    kernel = np.ones((3, 3), np.uint8)
    dilated_bg = cv2.dilate(bg_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    edge_ring = dilated_bg & (~bg_mask)
    edge_sat = work.max(axis=2).astype(np.int16) - work.min(axis=2).astype(np.int16)
    # Any edge pixel that is fairly close to bg and low-saturation is JPEG fringe -> remove
    fringe = edge_ring & (dist <= tol_outer * 1.95) & (edge_sat <= 26)
    bg_mask |= fringe

    # Second subtle 1px pass for soft outer JPEG halos strictly brighter than dark outlines
    dilated_bg2 = cv2.dilate(bg_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    edge_ring2 = dilated_bg2 & (~bg_mask)
    luma = work.mean(axis=2)
    bright_fringe = edge_ring2 & (luma > 135) & (edge_sat <= 22) & (dist <= tol_outer * 2.2)
    bg_mask |= bright_fringe

    alpha = np.where(bg_mask, 0, 255).astype(np.uint8)
    rgba = np.dstack([work, alpha])
    return rgba


def _trim_and_fit(
    rgba: np.ndarray,
    target_size: tuple[int, int],
    pad: int = 4,
    bbox: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Crop tightly around opaque pixels (or a shared bbox) and center-fit onto target canvas."""
    h, w, _ = rgba.shape
    if bbox is None:
        ys, xs = np.where(rgba[:, :, 3] > 0)
        if len(xs) == 0:
            return Image.new("RGBA", target_size, (0, 0, 0, 0))
        x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
        y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
    else:
        x0, y0, x1, y1 = bbox

    cropped = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")
    tw, th = target_size
    inner_w = max(1, tw - pad * 2)
    inner_h = max(1, th - pad * 2)

    cw, ch = cropped.size
    scale = min(inner_w / cw, inner_h / ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    # LANCZOS preserves clean pixel-art shapes when downscaling 1000px -> 220px without staircasing,
    # then threshold alpha sharply so edges stay 100% crisp 16-bit with zero translucent gray haze!
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)
    arr = np.array(resized)
    arr[:, :, 3] = np.where(arr[:, :, 3] >= 145, 255, 0).astype(np.uint8)
    crisp = Image.fromarray(arr, mode="RGBA")

    canvas = Image.new("RGBA", target_size, (0, 0, 0, 0))
    # Bottom-align characters slightly so band lineups stand on the same stage floor!
    ox = (tw - nw) // 2
    oy = th - pad - nh
    canvas.paste(crisp, (ox, oy), crisp)
    return canvas


def _rgba_to_gif_frame(img: Image.Image) -> Image.Image:
    """Convert RGBA image to palette-indexed GIF frame with reserved transparent index 0."""
    rgba = np.array(img)
    alpha = rgba[:, :, 3]
    rgb_img = Image.fromarray(rgba[:, :, :3], mode="RGB")
    # Quantize to 255 colors using MEDIANCUT, leaving index 255 for pure transparency
    quant = rgb_img.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = quant.getpalette()[: 255 * 3]
    pal.extend([20, 20, 31])  # Transparent index color matches CRT dark bg
    q_arr = np.array(quant, dtype=np.uint8)
    q_arr[alpha < 128] = 255
    out = Image.fromarray(q_arr, mode="P")
    out.putpalette(pal)
    out.info["transparency"] = 255
    return out


def process_stills() -> dict[str, Image.Image]:
    """Process all 8 static character portraits into crisp transparent PNGs."""
    portraits: dict[str, Image.Image] = {}
    for role, (fname, rm_inner) in STILL_MAP.items():
        path = SRC_DIR / fname
        if not path.is_file():
            print(f"[WARN] Missing still: {path}")
            continue
        rgb = np.array(Image.open(path).convert("RGB"))
        rgba = _key_out_background(rgb, remove_interior_pockets=rm_inner)
        # Save high-res transparent portrait (240x240)
        img_240 = _trim_and_fit(rgba, (240, 240), pad=6)
        img_240.save(OUT_DIR / f"{role}.png", optimize=True)
        portraits[role] = img_240
        print(f"[STILL] Exported {role}.png")
    return portraits


def process_animations(only_role: str | None = None) -> dict[str, list[Image.Image]]:
    """Sample & extract transparent looping animated GIFs from all 9 Veo MP4 clips."""
    sample_frames: dict[str, list[Image.Image]] = {}
    for role, (fname, rm_inner) in ANIM_MAP.items():
        if only_role and role != only_role:
            continue
        path = SRC_DIR / fname
        if not path.is_file():
            print(f"[WARN] Missing animation: {path}")
            continue

        cap = cv2.VideoCapture(str(path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Sample 38 evenly spaced frames across the 7.8s clip (~10-12fps lively arcade playback!)
        n_samples = 38
        indices = np.linspace(2, max(3, total_frames - 4), n_samples, dtype=int)

        raw_rgbas: list[np.ndarray] = []
        # Compute shared bounding box across all sampled frames so character stays rock-steady!
        gx0, gy0, gx1, gy1 = 99999, 99999, 0, 0
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sq = _crop_video_square(rgb)
            # Downscale moderately before flood-fill for speed + cleaner JPEG smoothing
            sq_small = cv2.resize(sq, (360, 360), interpolation=cv2.INTER_AREA)
            rgba = _key_out_background(sq_small, remove_interior_pockets=rm_inner)
            ys, xs = np.where(rgba[:, :, 3] > 0)
            if len(xs) > 0:
                gx0 = min(gx0, max(0, int(xs.min()) - 2))
                gy0 = min(gy0, max(0, int(ys.min()) - 2))
                gx1 = max(gx1, min(360, int(xs.max()) + 3))
                gy1 = max(gy1, min(360, int(ys.max()) + 3))
            raw_rgbas.append(rgba)
        cap.release()

        if not raw_rgbas or gx1 <= gx0:
            continue

        shared_bbox = (gx0, gy0, gx1, gy1)
        rgba_frames = [_trim_and_fit(r, (168, 168), pad=4, bbox=shared_bbox) for r in raw_rgbas]
        gif_frames = [_rgba_to_gif_frame(f) for f in rgba_frames]

        gif_path = OUT_DIR / f"{role}_anim.gif"
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=95,  # ~10.5 FPS snappy 16-bit arcade feel
            loop=0,
            disposal=2,  # Restore to transparent background each frame!
            transparency=255,
            optimize=False,
        )
        size_kb = gif_path.stat().st_size / 1024.0
        print(f"[ANIM ] Exported {gif_path.name} ({len(gif_frames)} frames, {size_kb:.1f} KB)")

        # Save 3 preview frames for dark-CRT visual inspection
        sample_frames[role] = [
            rgba_frames[0],
            rgba_frames[len(rgba_frames) // 2],
            rgba_frames[-2],
        ]

    # Also export a static portrait for vocals_mini from its cleanest intro frame!
    if "vocals_mini" in sample_frames:
        # Grab high-res first frame for crisp portrait
        cap = cv2.VideoCapture(str(SRC_DIR / ANIM_MAP["vocals_mini"][0]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 6)
        ok, bgr = cap.read()
        cap.release()
        if ok:
            sq = _crop_video_square(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            rgba = _key_out_background(sq, remove_interior_pockets=True)
            _trim_and_fit(rgba, (240, 240), pad=6).save(OUT_DIR / "vocals_mini.png", optimize=True)
            print("[STILL] Exported vocals_mini.png from clip")

    return sample_frames


def build_verification_sheet(
    portraits: dict[str, Image.Image],
    anim_samples: dict[str, list[Image.Image]],
) -> None:
    """Render all cutouts onto a dark #14141f CRT sheet to verify zero halos or artifacts."""
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    # Sheet 1: All 9 static cutouts on dark CRT grid
    roles = list(portraits.keys())
    if (OUT_DIR / "vocals_mini.png").is_file():
        portraits["vocals_mini"] = Image.open(OUT_DIR / "vocals_mini.png")
        roles.append("vocals_mini")

    cols = 5
    rows_n = (len(roles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 220, rows_n * 240), (20, 20, 31))
    draw = ImageDraw.Draw(sheet)
    for idx, role in enumerate(roles):
        r, c = divmod(idx, cols)
        x, y = c * 220, r * 240
        draw.rectangle([x + 6, y + 6, x + 214, y + 234], outline=(84, 88, 130), fill=(13, 13, 22))
        im = portraits[role].resize((188, 188), Image.Resampling.LANCZOS)
        sheet.paste(im, (x + 16, y + 14), im)
        draw.text((x + 14, y + 210), role, fill=(255, 215, 0))
    sheet.save(SCRATCH_DIR / "band_cutouts_dark_check.png")

    # Sheet 2: Animation frames on dark CRT grid (3 key frames per GIF)
    anim_roles = list(anim_samples.keys())
    asheet = Image.new("RGB", (600, len(anim_roles) * 186), (20, 20, 31))
    adraw = ImageDraw.Draw(asheet)
    for row_i, role in enumerate(anim_roles):
        y = row_i * 186
        adraw.text((10, y + 4), role, fill=(0, 240, 255))
        for j, frame in enumerate(anim_samples[role]):
            fx = 10 + j * 190
            adraw.rectangle([fx, y + 22, fx + 172, y + 182], outline=(57, 60, 94), fill=(13, 13, 22))
            asheet.paste(frame, (fx + 2, y + 20), frame)
    asheet.save(SCRATCH_DIR / "band_anims_dark_check.png")
    print("Saved dark-CRT verification sheets.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import 7-Bit Rocker band assets.")
    parser.add_argument("--only-role", default=None, help="Only regenerate animation for this role.")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.only_role:
        anim_samples = process_animations(only_role=args.only_role)
        portraits = {}
    else:
        portraits = process_stills()
        anim_samples = process_animations()
    if portraits:
        build_verification_sheet(portraits, anim_samples)
    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*")) / (1024 * 1024)
    print(f"Total assets/band/ size: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
