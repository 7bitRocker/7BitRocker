"""
Compact ASCII Drum Highway & Sticking Strip Renderer (`drum_qa.highway_strip`).

Renders a monospace 16th-note grid per bar (`Cym`, `Pad`, `Kick`, `Stick`, and `Flags`)
so flagged bars can be visually inspected in `CHARTER_NOTES.md`, `DRUM_PLAYABILITY_REPORT.md`,
and `7br.py drum-audit` without opening Moonscraper.
"""

from __future__ import annotations

from typing import Any

from charting_rules_and_profiles import TICKS_16TH, TICKS_BAR_4_4
from drum_qa.midi_utils import (
    ZONE_CRASH_G,
    ZONE_HAT_Y,
    ZONE_IS_CYMBAL,
    ZONE_LABELS,
    ZONE_RIDE_B,
)


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(float(sec))))
    return f"{s // 60:02d}:{s % 60:02d}"


def render_drum_highway_strip(
    per_onset_sticking: list[dict[str, Any]],
    ticks_per_measure: int = TICKS_BAR_4_4,
    bar_start: int = 1,
    bar_end: int = 4,
    title: str = "",
) -> str:
    """
    Render a compact ASCII 16th-note drum highway & sticking grid for bars `[bar_start..bar_end]`.
    """
    bar_t = max(TICKS_16TH * 4, int(ticks_per_measure or TICKS_BAR_4_4))
    n_cols = max(8, min(32, int(round(float(bar_t) / float(TICKS_16TH)))))
    b0 = max(1, int(bar_start))
    b1 = max(b0, int(bar_end))

    by_bar: dict[int, list[dict[str, Any]]] = {}
    for o in per_onset_sticking:
        b = int(o.get("bar", 1))
        if b0 <= b <= b1:
            by_bar.setdefault(b, []).append(o)

    lines: list[str] = []
    if title:
        lines.append(title)

    # Beat header labels every 4 columns
    hdr_slots: list[str] = []
    sub_names = ("1", "e", "&", "a")
    for c_i in range(n_cols):
        if (c_i % 4) == 0:
            hdr_slots.append(str((c_i // 4) + 1).ljust(2))
        else:
            hdr_slots.append(sub_names[c_i % 4].ljust(2))

    def _fmt_row(slots: list[str]) -> str:
        groups = [" ".join(slots[i : i + 4]) for i in range(0, len(slots), 4)]
        return " | ".join(groups)

    hdr_grid = _fmt_row(hdr_slots)
    sep_line = "-" * (18 + len(hdr_grid) + 22)

    for b_num in range(b0, b1 + 1):
        b_ons = by_bar.get(b_num, [])
        bar_sec = float(b_ons[0]["sec"]) if b_ons else 0.0
        cym_slots = [". "] * n_cols
        pad_slots = [". "] * n_cols
        kick_slots = [". "] * n_cols
        stk_slots = [". "] * n_cols
        bar_flags: list[str] = []
        has_triplet = False

        base_t = (b_num - 1) * bar_t
        for o in b_ons:
            rel_t = max(0, int(o["tick"]) - base_t)
            if (rel_t % TICKS_16TH) != 0:
                has_triplet = True
            col = min(n_cols - 1, max(0, int(round(float(rel_t) / float(TICKS_16TH)))))
            cyms = [ZONE_LABELS[z] for z in o["hand_zones"] if ZONE_IS_CYMBAL.get(z, False)]
            pads = [ZONE_LABELS[z] for z in o["hand_zones"] if not ZONE_IS_CYMBAL.get(z, False)]
            if cyms:
                cym_slots[col] = (cyms[0] if len(cyms) == 1 else "2C").ljust(2)
            if pads:
                pad_slots[col] = (pads[0] if len(pads) == 1 else "2P").ljust(2)
            if o.get("has_kick"):
                kick_slots[col] = "K ".ljust(2)
            st = str(o.get("sticking", "-"))
            if st in ("L", "R", "B"):
                stk_slots[col] = st.ljust(2)
            for fl in o.get("flags", []):
                tag = f"!{fl}"
                if tag not in bar_flags:
                    bar_flags.append(tag)

        if has_triplet:
            bar_flags.append("+trip")
        flag_str = " ".join(bar_flags) if bar_flags else "ok"
        mmss = _fmt_mmss(bar_sec) if b_ons else "--:--"

        lines.append(f"Bar {b_num:<3} ({mmss})  | {hdr_grid} | Flags")
        lines.append(sep_line)
        lines.append(f"  Cym (Yh/Br/Gc) | {_fmt_row(cym_slots)} | {flag_str}")
        lines.append(f"  Pad(S/Yt/Bt/Gt)| {_fmt_row(pad_slots)} |")
        lines.append(f"  Kick (RF)      | {_fmt_row(kick_slots)} |")
        lines.append(f"  Stick (L/R/B)  | {_fmt_row(stk_slots)} |")
        if b_num < b1:
            lines.append("")

    return "\n".join(lines)
