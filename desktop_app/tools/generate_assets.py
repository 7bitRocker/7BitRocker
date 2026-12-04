"""Generate crisp 16-bit SNES pixel-art sprites, multi-res .ico, and chiptune WAV SFX.

Run with the project's virtual environment:
    .venv\\Scripts\\python.exe tools/generate_assets.py
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ICONS_DIR = ROOT / "assets" / "icons"
SPRITES_DIR = ROOT / "assets" / "sprites"
SFX_DIR = ROOT / "assets" / "sfx"

# 7-Bit Rocker SNES 16-bit Palette (RGBA)
PALETTE: dict[str, tuple[int, int, int, int]] = {
    ".": (0, 0, 0, 0),            # Transparent
    "K": (12, 12, 20, 255),       # Deep pixel outline
    "D": (24, 24, 40, 255),       # Dark indigo shadow
    "S": (48, 50, 78, 255),       # Slate cartridge body
    "M": (74, 78, 114, 255),      # Mid slate highlight
    "L": (126, 134, 174, 255),    # Light metallic edge
    "W": (244, 246, 255, 255),    # Crisp white highlight
    "G": (255, 215, 0, 255),      # Arcade gold (#ffd700)
    "g": (186, 134, 0, 255),      # Gold shadow
    "Y": (255, 242, 130, 255),    # Bright gold specular
    "C": (0, 240, 255, 255),      # Electric cyan (#00f0ff)
    "c": (0, 140, 178, 255),      # Cyan shadow
    "E": (57, 255, 20, 255),      # Pixel green (#39ff14)
    "e": (24, 152, 16, 255),      # Green shadow
    "R": (255, 56, 96, 255),      # Arcade crimson/red
    "r": (166, 24, 56, 255),      # Red shadow
    "O": (255, 140, 0, 255),      # Arcade orange
    "o": (176, 82, 0, 255),       # Orange shadow
    "B": (40, 148, 255, 255),     # Fret blue
    "P": (255, 206, 166, 255),    # Warm skin tone
    "p": (214, 152, 112, 255),    # Skin shadow
    "H": (44, 28, 72, 255),       # Purple shadow
    "V": (132, 68, 255, 255),     # Synth purple
}


def render_grid(rows: list[str], scale: int = 1) -> Image.Image:
    """Render an ASCII pixel grid into a crisp nearest-neighbor RGBA image."""
    height = len(rows)
    width = max(len(r) for r in rows)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    px = img.load()
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch in PALETTE:
                px[x, y] = PALETTE[ch]
    if scale > 1:
        img = img.resize((width * scale, height * scale), Image.Resampling.NEAREST)
    return img


def build_app_icon() -> None:
    """Create a bold 32x32 SNES cartridge + electric lightning pick icon, saved as multi-res .ico."""
    # 32x32 pixel grid: SNES cartridge shell, glowing cyan/gold lightning bolt, 5 fret gems
    grid = [
        "....KKKKKKKKKKKKKKKKKKKKKKKK....",
        "...KLLLLLLLLLLLLLLLLLLLLLLLLK...",
        "..KLMMMMMMMMMMMMMMMMMMMMMMMMDK..",
        "..KLMSSSSSSSSSSSSSSSSSSSSSSMDK..",
        "..KLMSSKKKKKKKKKKKKKKKKKKSSMDK..",
        "..KLMSSKDDDDDDDDDDDDDDDDKSSMDK..",
        "..KLMSSKDDDDDDDYYYYDDDDDKSSMDK..",
        "..KLMSSKDDDDDDYGGGDDDDDDKSSMDK..",
        "..KLMSSKDDDDDYGGGKDDDDDDKSSMDK..",
        "..KLMSSKDDDDYGGGKDDCCDDDKSSMDK..",
        "..KLMSSKDDDYGGGGKDCWCDDDKSSMDK..",
        "..KLMSSKDDDGGGGGGGCcDDDDKSSMDK..",
        "..KLMSSKDDDKggggGGCcDDDDKSSMDK..",
        "..KLMSSKDDDDDDKGGGKDDDDDKSSMDK..",
        "..KLMSSKDDDDDKGGGKDDDDDDKSSMDK..",
        "..KLMSSKDDDDKGGGKDDDDDDDKSSMDK..",
        "..KLMSSKDDDKGGgKDDDDDDDDKSSMDK..",
        "..KLMSSKDDDKggKDDDDDDDDDKSSMDK..",
        "..KLMSSKDDDKKKDDDDDDDDDDKSSMDK..",
        "..KLMSSKDDDDDDDDDDDDDDDDKSSMDK..",
        "..KLMSSKKEEKRRKGGKBBKOOKKSSMDK..",
        "..KLMSSKKEEKRRKGGKBBKOOKKSSMDK..",
        "..KLMSSKKKKKKKKKKKKKKKKKKSSMDK..",
        "..KLMSSSSSSSSSSSSSSSSSSSSSSMDK..",
        "..KLMMSSSSSSSSSSSSSSSSSSSSMMDK..",
        "...KDDKKKKKKKKKKKKKKKKKKKKDDK...",
        "...KDDKGGKGGKGGKGGKGGKGGKKDDK...",
        "...KDDKggKggKggKggKggKggKKDDK...",
        "...KDDKKKKKKKKKKKKKKKKKKKKDDK...",
        "....KKKKKKKKKKKKKKKKKKKKKKKK....",
        "................................",
        "................................",
    ]
    base_32 = render_grid(grid, scale=1)

    # Generate crisp multi-resolution images for .ico
    img_256 = base_32.resize((256, 256), Image.Resampling.NEAREST)
    img_256.save(ICONS_DIR / "7br_icon_256.png")

    # Build a dedicated 16x16 crisp icon so taskbar small icons stay razor-sharp
    grid_16 = [
        "..KKKKKKKKKKKK..",
        ".KLMMMMMMMMMMDK.",
        ".KMKKKKKKKKKKDK.",
        ".KMKDDDDDDDDKDK.",
        ".KMKDDDDYYDDKDK.",
        ".KMKDDDYGGDDKDK.",
        ".KMKDDYGGGCCKDK.",
        ".KMKDDGGGGCDKDK.",
        ".KMKDDDDGGKDKDK.",
        ".KMKDDDGgKDDKDK.",
        ".KMKKERGBOOKKDK.",
        ".KMKKKKKKKKKKDK.",
        ".KMMSSSSSSSSMDK.",
        "..KGGKGGKGGKGK..",
        "..KKKKKKKKKKKK..",
        "................",
    ]
    img_16 = render_grid(grid_16, scale=1)
    img_32 = base_32
    img_48 = base_32.resize((48, 48), Image.Resampling.NEAREST)

    # Save multi-resolution Windows ICO (16, 32, 48, 256)
    img_256.save(
        ICONS_DIR / "7br_icon.ico",
        format="ICO",
        append_images=[img_48, img_32, img_16],
        sizes=[(256, 256), (48, 48), (32, 32), (16, 16)],
    )


def build_cartridge_slot_sprite() -> None:
    """Create a 32x24 SNES cartridge icon for the drag-and-drop bay."""
    grid = [
        "....KKKKKKKKKKKKKKKKKKKKKKKK....",
        "...KLLLLLLLLLLLLLLLLLLLLLLLLK...",
        "..KLMMMMMMMMMMMMMMMMMMMMMMMMDK..",
        "..KLMSSSSKKKKKKKKKKKKKKSSSSMDK..",
        "..KLMSSSKDDDDDDDDDDDDDDKSSSMDK..",
        "..KLMSSSKDDCCCCCCCCCCDDKSSSMDK..",
        "..KLMSSSKDDCWWWWWWWWCDDKSSSMDK..",
        "..KLMSSSKDDCCCCCCCCCCDDKSSSMDK..",
        "..KLMSSSKDDGGGGDDGGGGDDKSSSMDK..",
        "..KLMSSSKDDGDDGDDGDDGDDKSSSMDK..",
        "..KLMSSSKDDEDRDGDBDODDDKSSSMDK..",
        "..KLMSSSKDDDDDDDDDDDDDDKSSSMDK..",
        "..KLMSSSSKKKKKKKKKKKKKKSSSSMDK..",
        "..KLMSSSSSSSSSSSSSSSSSSSSSSMDK..",
        "..KLMMSSKDDKDDKDDKDDKDDKSSMMDK..",
        "..KLMSSSKKKKKKKKKKKKKKKKSSSMDK..",
        "..KLMSSSSSSSSSSSSSSSSSSSSSSMDK..",
        "...KDDDDKKKKKKKKKKKKKKKKDDDDK...",
        "...KDDDKGKGKGKGKGKGKGKGKDDDK...",
        "...KDDDKgKgKgKgKgKgKgKgKDDDK...",
        "...KDDDDKKKKKKKKKKKKKKKKDDDDK...",
        "....KKKKKKKKKKKKKKKKKKKKKKKK....",
        "................................",
        "................................",
    ]
    # Normalize each row to exact 32 chars just in case
    norm = [r.ljust(32, ".")[:32] for r in grid]
    render_grid(norm, scale=3).save(SPRITES_DIR / "cartridge_slot.png")


def build_logo_badge() -> None:
    """Create a crisp 48x24 SNES guitar-pick & soundwave crest for the splash screen."""
    w, h = 64, 28
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = img.load()

    def rect(x0: int, y0: int, x1: int, y1: int, color: str) -> None:
        c = PALETTE[color]
        for y in range(y0, y1):
            for x in range(x0, x1):
                if 0 <= x < w and 0 <= y < h:
                    px[x, y] = c

    # Outer cartridge banner frame
    rect(2, 2, 62, 26, "K")
    rect(3, 3, 61, 25, "L")
    rect(4, 4, 60, 24, "S")
    rect(5, 5, 59, 23, "D")

    # Left equalizer bars (5-fret colors)
    left_bars = [(7, 9, "E"), (10, 6, "R"), (13, 12, "G"), (16, 8, "C"), (19, 10, "O")]
    for bx, bh, col in left_bars:
        rect(bx, 21 - bh, bx + 2, 21, col)

    # Right equalizer bars (mirrored)
    right_bars = [(43, 10, "O"), (46, 8, "C"), (49, 12, "G"), (52, 6, "R"), (55, 9, "E")]
    for bx, bh, col in right_bars:
        rect(bx, 21 - bh, bx + 2, 21, col)

    # Center pixel guitar lightning crest (24..40)
    bolt = [
        "......KKKKK.....",
        ".....KYYYYK.....",
        "....KYGGGGK.....",
        "...KYGGGGK.KK...",
        "..KYGGGGK.KCCK..",
        "..KGGGGGGKCWWK..",
        "..KggggGGKCCK...",
        ".....KGGGKCK....",
        "....KGGGK.......",
        "...KGGGK........",
        "..KGGgK.........",
        "..KggK..........",
        "..KKK...........",
    ]
    for dy, row in enumerate(bolt):
        for dx, ch in enumerate(row):
            if ch != "." and ch in PALETTE:
                px[24 + dx, 7 + dy] = PALETTE[ch]

    # Gold corner rivets
    for rx, ry in [(4, 4), (58, 4), (4, 22), (58, 22)]:
        px[rx, ry] = PALETTE["G"]
        px[rx + 1, ry] = PALETTE["Y"]

    img.resize((w * 3, h * 3), Image.Resampling.NEAREST).save(SPRITES_DIR / "logo_badge.png")


def build_rocker_frames() -> None:
    """Create 4 crisp 32x32 pixel-art frames of a 16-bit SNES guitarist jamming."""
    def draw_rocker(frame_idx: int) -> Image.Image:
        img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        px = img.load()

        def put(x: int, y: int, ch: str) -> None:
            if 0 <= x < 32 and 0 <= y < 32:
                px[x, y] = PALETTE[ch]

        def box(x0: int, y0: int, x1: int, y1: int, ch: str) -> None:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    put(x, y, ch)

        # Bounce offset per beat
        bob_y = [0, 1, -1, 1][frame_idx]
        neck_tilt = [0, 1, -2, -1][frame_idx]

        # Stage floor shadow
        box(7, 29, 24, 31, "D")
        box(9, 28, 22, 30, "H")

        # Boots & wide rock stance legs
        if frame_idx in (0, 2):
            # Left leg
            box(10, 21, 14, 28, "K")
            box(11, 21, 13, 27, "S")
            box(8, 26, 14, 29, "K")
            box(9, 27, 13, 28, "M")
            # Right leg
            box(17, 21, 21, 28, "K")
            box(18, 21, 20, 27, "S")
            box(17, 26, 23, 29, "K")
            box(18, 27, 22, 28, "M")
        else:
            # Slightly wider power stance
            box(9, 21, 13, 28, "K")
            box(10, 21, 12, 27, "S")
            box(7, 26, 13, 29, "K")
            box(8, 27, 12, 28, "M")
            box(18, 21, 22, 28, "K")
            box(19, 21, 21, 27, "S")
            box(18, 26, 24, 29, "K")
            box(19, 27, 23, 28, "M")

        # Torso (dark retro leather jacket + cyan tee stripe + gold belt buckle)
        ty = 13 + bob_y
        box(10, ty, 21, ty + 9, "K")
        box(11, ty + 1, 20, ty + 8, "D")
        box(14, ty + 1, 17, ty + 7, "C")  # Electric cyan shirt center
        box(11, ty + 1, 13, ty + 7, "S")  # Left jacket lapel
        box(18, ty + 1, 20, ty + 7, "S")  # Right jacket lapel
        box(14, ty + 7, 17, ty + 8, "G")  # Gold belt buckle

        # Head + spiky arcade hair + red headband + retro shades
        hy = 5 + bob_y
        # Hair spikes
        hair_spikes = [
            (10, hy), (11, hy - 1), (12, hy - 2), (13, hy - 1),
            (14, hy - 2), (15, hy - 2), (16, hy - 1), (17, hy - 2),
            (18, hy - 1), (19, hy - 1), (20, hy),
        ]
        box(10, hy, 21, hy + 8, "K")
        for sx, sy in hair_spikes:
            put(sx, sy, "K")
            put(sx, sy + 1, "G" if frame_idx == 2 else "O")
        box(11, hy, 20, hy + 2, "O")  # Bright rocker hair
        put(13, hy, "G")
        put(16, hy, "G")
        # Red arcade headband
        box(11, hy + 2, 20, hy + 3, "R")
        # Headband tail fluttering on left
        tail_y = hy + 2 + (1 if frame_idx % 2 == 1 else 0)
        put(9, tail_y, "R")
        put(8, tail_y + 1, "r")

        # Face
        box(11, hy + 3, 20, hy + 7, "P")
        box(11, hy + 6, 20, hy + 7, "p")
        # Cool pixel shades
        box(12, hy + 3, 15, hy + 5, "K")
        box(16, hy + 3, 19, hy + 5, "K")
        put(13, hy + 3, "C")  # Lens glint
        put(17, hy + 3, "C")
        # Rock grin (open shout on frame 2!)
        if frame_idx == 2:
            box(14, hy + 6, 17, hy + 7, "K")
            put(15, hy + 6, "W")
        else:
            box(14, hy + 6, 17, hy + 7, "K")

        # Electric Flying-V Guitar (drawn diagonally across body)
        gy = 16 + bob_y
        # Guitar body (left lower hip, crimson/gold V-wings)
        box(5, gy + 1, 13, gy + 6, "K")
        box(6, gy + 2, 12, gy + 5, "R")
        put(6, gy + 1, "K")
        put(5, gy + 5, "K")
        box(7, gy + 2, 10, gy + 4, "W")  # Pickguard
        put(9, gy + 3, "G")  # Bridge pickup
        put(11, gy + 3, "G")

        # Guitar neck angled up-right toward fretboard hand
        for i in range(13):
            nx = 12 + i
            ny = gy + 2 - int(round((i * (4 - neck_tilt)) / 12.0))
            put(nx, ny - 1, "K")
            put(nx, ny, "G" if i % 3 == 0 else "L")
            put(nx, ny + 1, "K")
        # Headstock
        hx_end = 25
        hy_end = gy + 2 - int(round((12 * (4 - neck_tilt)) / 12.0))
        box(hx_end, hy_end - 2, hx_end + 3, hy_end + 2, "K")
        put(hx_end + 1, hy_end - 1, "R")
        put(hx_end + 1, hy_end, "C")

        # Strumming hand (animated up/down)
        strum_y = gy + (1 if frame_idx in (0, 3) else 4)
        box(10, strum_y, 13, strum_y + 2, "P")
        # Fretting hand on neck
        fret_x = 20 + (1 if frame_idx in (1, 2) else 0)
        fret_y = gy + 2 - int(round(((fret_x - 12) * (4 - neck_tilt)) / 12.0))
        box(fret_x, fret_y, fret_x + 2, fret_y + 2, "P")

        # Floating 16-bit musical notes & cyan/gold sparks
        if frame_idx == 0:
            # Green pixel eighth note top-right
            put(26, 6, "E")
            put(27, 6, "E")
            put(26, 7, "E")
            put(26, 8, "E")
            put(25, 8, "E")
        elif frame_idx == 1:
            # Gold spark burst near strum
            put(4, 15, "Y")
            put(3, 17, "G")
            put(27, 4, "C")
            put(28, 4, "C")
            put(27, 5, "C")
            put(27, 6, "C")
            put(26, 6, "C")
        elif frame_idx == 2:
            # Big solo lightning sparks!
            for sx, sy, ch in [
                (4, 7, "C"), (5, 8, "W"), (6, 9, "C"),
                (26, 5, "Y"), (27, 4, "G"), (28, 6, "E"),
                (29, 9, "C"), (3, 13, "G"),
            ]:
                put(sx, sy, ch)
        else:
            # Magenta/gold beat pulse note
            put(5, 8, "G")
            put(6, 8, "G")
            put(5, 9, "G")
            put(5, 10, "G")
            put(4, 10, "G")
            put(27, 7, "E")
            put(28, 8, "C")

        return img.resize((128, 128), Image.Resampling.NEAREST)

    for idx in range(4):
        draw_rocker(idx).save(SPRITES_DIR / f"rocker_frame_{idx}.png")


def build_stage_clear_star() -> None:
    """Create a crisp 24x24 16-bit gold arcade trophy star with green sparkles."""
    grid = [
        "...........KK...........",
        "..........KYYK..........",
        "...E......KGGK.....C....",
        "..EEE....KYGGGK.........",
        "...E.....KGGGGK.........",
        "........KYGGGGGK........",
        "..KKKKKKKGGGGGGKKKKKKK..",
        ".KYYYYYYGGGGGGGGGGGGGGK.",
        "..KGGGGGGGGWWGGGGGGggK..",
        "...KGGGGGGWWWWGGGGggK...",
        "....KGGGGGGWWGGGGggK....",
        ".....KGGGGGGGGGGggK.....",
        ".....KGGGGGGGGGGggK.....",
        "....KGGGGGGKKGGGGggK....",
        "....KGGGGKK..KKGGggK....",
        "...KGGGGK......KGGggK...",
        "...KGGGgK......KgGggK...",
        "..KGGggK........KgggGK..",
        "..KKKKK..........KKKKK..",
        "........................",
        ".....C...........E......",
        "................EEE.....",
        ".................E......",
        "........................",
    ]
    norm = [r.ljust(24, ".")[:24] for r in grid]
    render_grid(norm, scale=3).save(SPRITES_DIR / "stage_clear_star.png")


def build_barricade_studio() -> None:
    """Create a rich 96x44 pixel-art SNES 'UNDER CONSTRUCTION' barricade + guitar wrench graphic."""
    w, h = 96, 44
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = img.load()

    def rect(x0: int, y0: int, x1: int, y1: int, ch: str) -> None:
        c = PALETTE[ch]
        for y in range(y0, y1):
            for x in range(x0, x1):
                if 0 <= x < w and 0 <= y < h:
                    px[x, y] = c

    # Floor horizon shadow
    rect(4, 39, 92, 42, "D")
    rect(8, 40, 88, 41, "K")

    # Left & Right barricade support legs
    for lx in (16, 74):
        rect(lx, 12, lx + 6, 40, "K")
        rect(lx + 1, 13, lx + 5, 39, "S")
        rect(lx + 1, 13, lx + 2, 39, "M")
        # Foot pads
        rect(lx - 2, 37, lx + 8, 40, "K")
        rect(lx - 1, 38, lx + 7, 39, "L")

    # Blinking amber/gold warning beacons on top of barricade posts
    for lx in (16, 74):
        rect(lx, 5, lx + 6, 12, "K")
        rect(lx + 1, 6, lx + 5, 11, "O")
        rect(lx + 2, 7, lx + 4, 9, "Y")
        # Light rays
        px[lx + 2, 3] = PALETTE["Y"]
        px[lx + 3, 3] = PALETTE["Y"]
        px[lx - 2, 7] = PALETTE["G"]
        px[lx + 7, 7] = PALETTE["G"]

    # Main horizontal hazard plank (top & bottom beams)
    for by in (14, 26):
        rect(8, by, 88, by + 9, "K")
        for y in range(by + 1, by + 8):
            for x in range(9, 87):
                stripe = ((x + y) // 6) % 2
                if stripe == 0:
                    px[x, y] = PALETTE["Y" if y == by + 1 else ("g" if y == by + 7 else "G")]
                else:
                    px[x, y] = PALETTE["D" if y < by + 7 else "K"]

    # Center shield badge with crossed pixel wrench & fretboard
    rect(36, 10, 60, 36, "K")
    rect(37, 11, 59, 35, "C")
    rect(38, 12, 58, 34, "D")
    # 5-fret mini fretboard inside center emblem
    fret_colors = ["E", "R", "G", "B", "O"]
    for i, fc in enumerate(fret_colors):
        fx = 41 + i * 3
        rect(fx, 15, fx + 2, 31, "S")
        rect(fx, 20 + (i % 3) * 3, fx + 2, 22 + (i % 3) * 3, fc)
    # Crossed pixel wrench glint
    for d in range(14):
        px[41 + d, 16 + d] = PALETTE["L"]
        px[42 + d, 16 + d] = PALETTE["W"]
        px[41 + d, 17 + d] = PALETTE["K"]

    # Pixel traffic cone on far left
    rect(4, 37, 14, 40, "K")
    rect(5, 38, 13, 39, "O")
    for row_i, half in enumerate([4, 4, 3, 3, 2, 2, 1, 1]):
        cy = 36 - row_i
        rect(9 - half, cy, 9 + half, cy + 1, "W" if row_i in (2, 5) else "O")
        px[9 - half - 1, cy] = PALETTE["K"]
        px[9 + half, cy] = PALETTE["K"]

    # Arcade coin slot emblem on far right
    rect(83, 28, 93, 40, "K")
    rect(84, 29, 92, 39, "S")
    rect(85, 30, 91, 34, "R")  # Glowing red 25c coin insert window
    rect(86, 31, 90, 33, "O")
    rect(87, 35, 89, 38, "K")  # Coin slot

    img.resize((w * 4, h * 4), Image.Resampling.NEAREST).save(SPRITES_DIR / "barricade_studio.png")


def _write_wav(path: Path, samples: list[float], sample_rate: int = 22050) -> None:
    """Write normalized mono 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for s in samples:
            clamped = max(-1.0, min(1.0, s))
            frames.extend(struct.pack("<h", int(clamped * 32767)))
        wf.writeframes(bytes(frames))


def _square_note(
    freq: float,
    duration: float,
    volume: float = 0.22,
    duty: float = 0.25,
    sample_rate: int = 22050,
) -> list[float]:
    """Synthesize a crisp 8/16-bit square wave note with gentle retro decay."""
    n = int(sample_rate * duration)
    out: list[float] = []
    for i in range(n):
        t = i / sample_rate
        phase = (freq * t) % 1.0
        raw = 1.0 if phase < duty else -1.0
        # Fast attack + retro envelope decay
        attack = min(1.0, i / max(1, int(sample_rate * 0.005)))
        decay = 1.0 - 0.65 * (i / max(1, n))
        out.append(raw * volume * attack * decay)
    return out


def build_sfx() -> None:
    """Synthesize lightweight retro 16-bit chiptune WAV sound effects."""
    # 1. Press Start: ascending arcade power chord arpeggio (C5-E5-G5-C6)
    press_start: list[float] = []
    for freq, dur in [(523.25, 0.065), (659.25, 0.065), (783.99, 0.065), (1046.50, 0.20)]:
        press_start.extend(_square_note(freq, dur, volume=0.20, duty=0.25))
    _write_wav(SFX_DIR / "press_start.wav", press_start)

    # 2. Cartridge Load: tactile click + power-up double blip
    cart_load: list[float] = []
    for freq, dur in [(220.0, 0.03), (440.0, 0.05), (659.25, 0.09)]:
        cart_load.extend(_square_note(freq, dur, volume=0.18, duty=0.5))
    _write_wav(SFX_DIR / "cart_load.wav", cart_load)

    # 3. Stage Clear: classic upbeat victory fanfare
    stage_clear: list[float] = []
    melody = [
        (523.25, 0.09), (659.25, 0.09), (783.99, 0.09),
        (1046.50, 0.16), (783.99, 0.08), (1046.50, 0.32),
    ]
    for freq, dur in melody:
        stage_clear.extend(_square_note(freq, dur, volume=0.22, duty=0.25))
    _write_wav(SFX_DIR / "stage_clear.wav", stage_clear)

    # 4. Coin Insert: iconic B5 -> E6 two-tone arcade coin chime
    coin = _square_note(987.77, 0.075, volume=0.20, duty=0.25) + _square_note(
        1318.51, 0.24, volume=0.20, duty=0.25
    )
    _write_wav(SFX_DIR / "coin_insert.wav", coin)

    # 5. Subtle button blip
    blip = _square_note(587.33, 0.035, volume=0.12, duty=0.25)
    _write_wav(SFX_DIR / "button_blip.wav", blip)


def main() -> None:
    ICONS_DIR.mkdir(parents=True, exist_ok=True)
    SPRITES_DIR.mkdir(parents=True, exist_ok=True)
    SFX_DIR.mkdir(parents=True, exist_ok=True)

    build_app_icon()
    build_cartridge_slot_sprite()
    build_logo_badge()
    build_rocker_frames()
    build_stage_clear_star()
    build_barricade_studio()
    build_sfx()
    print("Generated all 7-Bit Rocker pixel-art sprites, multi-res .ico, and SFX successfully.")


if __name__ == "__main__":
    main()
