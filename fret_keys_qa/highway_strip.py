"""
Compact ASCII Highway & Fingering Strip Renderers (`fret_keys_qa.highway_strip`).

Renders pure-ASCII monospace 16th-note grids per bar for:
  - 5-Lane Guitar / Bass (`Gems`, `Fing`, `Act/Box`, and `Flags`)
  - 5-Lane Keys (`Gems`, `Fing`, `Held`, and `Flags`)
  - 25-Key Pro Keys (`Notes`, `Fing`, `VP`, and `Flags`)
"""

from __future__ import annotations

from typing import Any

from charting_rules_and_profiles import TICKS_16TH, TICKS_BAR_4_4
from fret_keys_qa.midi_utils import fmt_mmss


def _fmt_row(slots: list[str]) -> str:
    groups = [" ".join(slots[i : i + 4]) for i in range(0, len(slots), 4)]
    return " | ".join(groups)


def _cell(txt: str, width: int = 3) -> str:
    s = str(txt)
    if len(s) > width:
        s = s[:width]
    return s.ljust(width)


def render_5lane_highway_strip(
    per_onset_fingering: list[dict[str, Any]],
    track_name: str = "PART GUITAR",
    ticks_per_measure: int = TICKS_BAR_4_4,
    bar_start: int = 1,
    bar_end: int = 4,
    title: str = "",
) -> str:
    """Render a compact ASCII 16th-note highway & fingering grid for 5-lane tracks."""
    bar_t = max(TICKS_16TH * 4, int(ticks_per_measure or TICKS_BAR_4_4))
    n_cols = max(8, min(32, int(round(float(bar_t) / float(TICKS_16TH)))))
    b0 = max(1, int(bar_start))
    b1 = max(b0, int(bar_end))
    is_keys = "KEY" in str(track_name).upper()

    by_bar: dict[int, list[dict[str, Any]]] = {}
    for o in per_onset_fingering:
        b = int(o.get("bar", 1))
        if b0 <= b <= b1:
            by_bar.setdefault(b, []).append(o)

    lines: list[str] = []
    if title:
        lines.append(title)

    sub_names = ("1", "e", "&", "a")
    hdr_slots = [
        _cell(str((c_i // 4) + 1) if (c_i % 4) == 0 else sub_names[c_i % 4], 3)
        for c_i in range(n_cols)
    ]
    hdr_grid = _fmt_row(hdr_slots)
    sep_line = "-" * (18 + len(hdr_grid) + 22)

    for b_num in range(b0, b1 + 1):
        b_ons = by_bar.get(b_num, [])
        bar_sec = float(b_ons[0]["sec"]) if b_ons else 0.0
        gem_slots = [_cell(".", 3)] * n_cols
        fing_slots = [_cell(".", 3)] * n_cols
        act_slots = [_cell(".", 3)] * n_cols
        bar_flags: list[str] = []
        has_triplet = False

        base_t = (b_num - 1) * bar_t
        for o in b_ons:
            rel_t = max(0, int(o["tick"]) - base_t)
            if (rel_t % TICKS_16TH) != 0:
                has_triplet = True
            col = min(n_cols - 1, max(0, int(round(float(rel_t) / float(TICKS_16TH)))))

            l_str = str(o.get("lanes_str", "-"))
            if l_str == "OPEN":
                l_str = "OPN"
            elif l_str.startswith("OPEN+"):
                l_str = "O+" + l_str[5:]
            gem_slots[col] = _cell(l_str, 3)

            f_str = str(o.get("finger_str", "-"))
            fing_slots[col] = _cell(f_str, 3)

            if is_keys:
                h_n = int(o.get("held_count", 0))
                act_slots[col] = _cell(f"H{h_n}", 3)
            else:
                sm = str(o.get("strum_mode", "S"))
                bx = int(o.get("box_anchor", 0))
                act_slots[col] = _cell(f"{sm}{bx}", 3)

            for fl in o.get("flags", []):
                tag = f"!{fl}"
                if tag not in bar_flags:
                    bar_flags.append(tag)

        if has_triplet:
            bar_flags.append("+trip")
        flag_str = " ".join(bar_flags) if bar_flags else "ok"
        mmss = fmt_mmss(bar_sec) if b_ons else "--:--"

        lines.append(f"Bar {b_num:<3} ({mmss})  | {hdr_grid} | Flags")
        lines.append(sep_line)
        lines.append(f"  Gems (GRYBO)   | {_fmt_row(gem_slots)} | {flag_str}")
        lines.append(f"  Fing (1-5)     | {_fmt_row(fing_slots)} |")
        if is_keys:
            lines.append(f"  Held Sustains  | {_fmt_row(act_slots)} |")
        else:
            lines.append(f"  Strm/Box (S/H) | {_fmt_row(act_slots)} |")
        if b_num < b1:
            lines.append("")

    return "\n".join(lines)


def render_pro_keys_strip(
    per_onset_fingering: list[dict[str, Any]],
    ticks_per_measure: int = TICKS_BAR_4_4,
    bar_start: int = 1,
    bar_end: int = 4,
    title: str = "",
) -> str:
    """Render a compact ASCII 16th-note 25-key Pro Keys strip for bars `[bar_start..bar_end]`."""
    bar_t = max(TICKS_16TH * 4, int(ticks_per_measure or TICKS_BAR_4_4))
    n_cols = max(8, min(32, int(round(float(bar_t) / float(TICKS_16TH)))))
    b0 = max(1, int(bar_start))
    b1 = max(b0, int(bar_end))

    by_bar: dict[int, list[dict[str, Any]]] = {}
    for o in per_onset_fingering:
        b = int(o.get("bar", 1))
        if b0 <= b <= b1:
            by_bar.setdefault(b, []).append(o)

    lines: list[str] = []
    if title:
        lines.append(title)

    sub_names = ("1", "e", "&", "a")
    hdr_slots = [
        _cell(str((c_i // 4) + 1) if (c_i % 4) == 0 else sub_names[c_i % 4], 4)
        for c_i in range(n_cols)
    ]
    hdr_grid = _fmt_row(hdr_slots)
    sep_line = "-" * (18 + len(hdr_grid) + 22)

    for b_num in range(b0, b1 + 1):
        b_ons = by_bar.get(b_num, [])
        bar_sec = float(b_ons[0]["sec"]) if b_ons else 0.0
        note_slots = [_cell(".", 4)] * n_cols
        fing_slots = [_cell(".", 4)] * n_cols
        vp_slots = [_cell(".", 4)] * n_cols
        bar_flags: list[str] = []

        base_t = (b_num - 1) * bar_t
        for o in b_ons:
            rel_t = max(0, int(o["tick"]) - base_t)
            col = min(n_cols - 1, max(0, int(round(float(rel_t) / float(TICKS_16TH)))))
            note_slots[col] = _cell(str(o.get("notes_label", "-")), 4)
            fing_slots[col] = _cell(str(o.get("finger_str", "-")), 4)
            vp_raw = str(o.get("vp_str", "NONE")).replace("-", "")
            vp_slots[col] = _cell(vp_raw, 4)
            for fl in o.get("flags", []):
                tag = f"!{fl}"
                if tag not in bar_flags:
                    bar_flags.append(tag)

        flag_str = " ".join(bar_flags) if bar_flags else "ok"
        mmss = fmt_mmss(bar_sec) if b_ons else "--:--"

        lines.append(f"Bar {b_num:<3} ({mmss})  | {hdr_grid} | Flags")
        lines.append(sep_line)
        lines.append(f"  Notes (C2-C4)  | {_fmt_row(note_slots)} | {flag_str}")
        lines.append(f"  Fing (1-5)     | {_fmt_row(fing_slots)} |")
        lines.append(f"  Viewport       | {_fmt_row(vp_slots)} |")
        if b_num < b1:
            lines.append("")

    return "\n".join(lines)


__all__ = [
    "render_5lane_highway_strip",
    "render_pro_keys_strip",
]
