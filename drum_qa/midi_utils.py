"""
Shared MIDI Drum, Tempo, Meter & Pro-Drums Zone Parser (`drum_qa.midi_utils`).

Pure leaf utility: imports only Python stdlib, `mido`, `numpy`, and `charting_rules_and_profiles`.
"""

from __future__ import annotations

import bisect
import io
import os
import struct
from typing import Any, Callable

import mido
import numpy as np

from charting_rules_and_profiles import (
    DEFAULT_VELOCITY,
    TICKS_BAR_4_4,
    TICKS_QUARTER,
    TPQN,
)

# Canonical 7-zone Pro Drums hand layout + Kick (lane 0)
ZONE_SNARE: int = 0
ZONE_TOM_Y: int = 1
ZONE_TOM_B: int = 2
ZONE_TOM_G: int = 3
ZONE_HAT_Y: int = 4
ZONE_RIDE_B: int = 5
ZONE_CRASH_G: int = 6

ALL_HAND_ZONES: tuple[int, ...] = (
    ZONE_SNARE,
    ZONE_TOM_Y,
    ZONE_TOM_B,
    ZONE_TOM_G,
    ZONE_HAT_Y,
    ZONE_RIDE_B,
    ZONE_CRASH_G,
)

ZONE_COORDS: dict[int, tuple[float, float]] = {
    ZONE_SNARE: (0.0, 0.0),
    ZONE_TOM_Y: (1.0, 0.0),
    ZONE_TOM_B: (2.0, 0.0),
    ZONE_TOM_G: (3.0, 0.0),
    ZONE_HAT_Y: (0.6, 1.0),
    ZONE_RIDE_B: (2.2, 1.0),
    ZONE_CRASH_G: (3.2, 1.0),
}

ZONE_LABELS: dict[int, str] = {
    ZONE_SNARE: "S",
    ZONE_TOM_Y: "Yt",
    ZONE_TOM_B: "Bt",
    ZONE_TOM_G: "Gt",
    ZONE_HAT_Y: "Yh",
    ZONE_RIDE_B: "Br",
    ZONE_CRASH_G: "Gc",
}

ZONE_IS_CYMBAL: dict[int, bool] = {
    ZONE_SNARE: False,
    ZONE_TOM_Y: False,
    ZONE_TOM_B: False,
    ZONE_TOM_G: False,
    ZONE_HAT_Y: True,
    ZONE_RIDE_B: True,
    ZONE_CRASH_G: True,
}

# Physical color lane index on RB3 kit (1=Red, 2=Yellow, 3=Blue, 4=Green)
ZONE_COLOR_LANE: dict[int, int] = {
    ZONE_SNARE: 1,
    ZONE_TOM_Y: 2,
    ZONE_HAT_Y: 2,
    ZONE_TOM_B: 3,
    ZONE_RIDE_B: 3,
    ZONE_TOM_G: 4,
    ZONE_CRASH_G: 4,
}

DIFF_PITCH_BASES: dict[str, int] = {
    "Expert": 96,
    "Hard": 84,
    "Medium": 72,
    "Easy": 60,
}


def _build_tempo_and_meter(mf: mido.MidiFile) -> dict[str, Any]:
    """Build exact piecewise-linear Track-0 `tick_to_sec` and `tick_to_bpm` converters."""
    tpqn = max(1, int(getattr(mf, "ticks_per_beat", TPQN) or TPQN))
    tempo_changes: list[tuple[int, int]] = [(0, 500000)]
    ts_num = 4
    ts_den = 4
    found_ts = False
    end_tick: int | None = None
    max_tick_seen = 0

    for idx_trk, trk in enumerate(mf.tracks):
        abs_t = 0
        trk_name = ""
        for msg in trk:
            abs_t += int(msg.time)
            if abs_t > max_tick_seen:
                max_tick_seen = abs_t
            if msg.type == "track_name":
                trk_name = str(msg.name).strip()
            elif idx_trk == 0 and msg.type == "set_tempo":
                tempo_changes.append((abs_t, max(1, int(msg.tempo))))
            elif idx_trk == 0 and msg.type == "time_signature" and not found_ts:
                n_v = max(1, int(getattr(msg, "numerator", 4)))
                d_v = max(1, int(getattr(msg, "denominator", 4)))
                if n_v >= 2 and d_v in (2, 4, 8, 16):
                    ts_num = n_v
                    ts_den = d_v
                    found_ts = True
            elif msg.type == "text":
                txt = str(getattr(msg, "text", "")).strip()
                if txt == "[end]" and (trk_name == "EVENTS" or end_tick is None):
                    end_tick = abs_t

    bar_ticks = max(tpqn, int(round(ts_num * (4.0 * float(tpqn) / float(ts_den)))))
    tempo_changes.sort(key=lambda x: x[0])

    # Coalesce duplicate ticks keeping latest tempo at that tick
    dedup_tempos: list[tuple[int, int]] = []
    for t_ev, us_ev in tempo_changes:
        if dedup_tempos and dedup_tempos[-1][0] == t_ev:
            dedup_tempos[-1] = (t_ev, us_ev)
        else:
            dedup_tempos.append((t_ev, us_ev))

    seg_ticks: list[int] = []
    seg_secs: list[float] = []
    seg_us_per_qn: list[float] = []
    seg_bpms: list[float] = []
    cur_t = 0
    cur_s = 0.0
    cur_us = 500000
    for t_ev, us_ev in dedup_tempos:
        if t_ev > cur_t:
            cur_s += ((t_ev - cur_t) / float(tpqn)) * (cur_us / 1_000_000.0)
            cur_t = t_ev
        cur_us = max(1, us_ev)
        seg_ticks.append(cur_t)
        seg_secs.append(cur_s)
        seg_us_per_qn.append(float(cur_us))
        seg_bpms.append(float(np.clip(60_000_000.0 / float(cur_us), 40.0, 300.0)))

    seg_ticks_arr = np.asarray(seg_ticks, dtype=np.float64)
    seg_secs_arr = np.asarray(seg_secs, dtype=np.float64)
    seg_us_arr = np.asarray(seg_us_per_qn, dtype=np.float64)

    def tick_to_sec(tick: int | float | np.ndarray) -> float | np.ndarray:
        if np.isscalar(tick):
            tv = float(tick)
            idx = max(0, bisect.bisect_right(seg_ticks, tv) - 1)
            return float(
                seg_secs[idx]
                + ((tv - seg_ticks[idx]) / float(tpqn)) * (seg_us_per_qn[idx] / 1_000_000.0)
            )
        arr = np.asarray(tick, dtype=np.float64)
        idxs = np.clip(np.searchsorted(seg_ticks_arr, arr, side="right") - 1, 0, len(seg_ticks) - 1)
        return seg_secs_arr[idxs] + ((arr - seg_ticks_arr[idxs]) / float(tpqn)) * (
            seg_us_arr[idxs] / 1_000_000.0
        )

    def tick_to_bpm(tick: int) -> float:
        idx = max(0, bisect.bisect_right(seg_ticks, int(tick)) - 1)
        return float(seg_bpms[idx])

    return {
        "tpqn": tpqn,
        "time_sig_num": ts_num,
        "time_sig_den": ts_den,
        "ticks_per_measure": bar_ticks,
        "end_tick": end_tick,
        "max_tick": max_tick_seen,
        "tempo_changes": dedup_tempos,
        "tick_to_sec": tick_to_sec,
        "tick_to_bpm": tick_to_bpm,
    }


def _in_spans(tick: int, spans: list[tuple[int, int]]) -> bool:
    """Return True if `tick` lies inside any `[start, end)` span."""
    return any(s0 <= tick < s1 for s0, s1 in spans)


def _is_tom_at(tick: int, lane: int, tom_spans_by_lane: dict[int, list[tuple[int, int]]], tom_markers_at_tick: dict[int, dict[int, int]]) -> bool:
    """Return True if `(tick, lane)` is marked as a Pro Tom (`110/111/112`)."""
    if lane not in (2, 3, 4):
        return False
    if lane in tom_markers_at_tick.get(tick, {}):
        return True
    return _in_spans(tick, tom_spans_by_lane.get(lane, []))


def decode_difficulty_pro_onsets(
    parsed_midi: dict[str, Any],
    difficulty: str = "Expert",
) -> list[dict[str, Any]]:
    """
    Decode playable drum gems for `difficulty` (`Expert|Hard|Medium|Easy`) into canonical
    Pro-Drums zone onset dicts, unflipping active `[mix 3 drums0d]` Disco Flip spans on Expert.
    """
    diff_key = str(difficulty or "Expert").strip().capitalize()
    if diff_key not in DIFF_PITCH_BASES:
        diff_key = "Expert"

    raw_gems: list[tuple[int, int, int, int]] = parsed_midi["gems_by_diff"].get(diff_key, [])
    if not raw_gems:
        return []

    tom_spans = parsed_midi["tom_spans_by_lane"]
    tom_at_t = parsed_midi["tom_markers_at_tick"]
    all_disco_spans = parsed_midi["disco_flip_spans"]
    disco_spans = all_disco_spans if diff_key == "Expert" else []
    roll_spans = parsed_midi["roll_126_spans"] + parsed_midi["roll_127_spans"]
    fill_spans = parsed_midi["fill_spans"]
    tick_to_sec: Callable[[int], float] = parsed_midi["tick_to_sec"]
    tick_to_bpm: Callable[[int], float] = parsed_midi["tick_to_bpm"]
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi["ticks_per_measure"]))
    tpqn = max(1, int(parsed_midi["tpqn"]))

    by_tick: dict[int, list[tuple[int, int, int]]] = {}
    for t0, lane, dur, vel in raw_gems:
        by_tick.setdefault(t0, []).append((lane, dur, vel))

    onsets: list[dict[str, Any]] = []
    for t0 in sorted(by_tick.keys()):
        items = by_tick[t0]
        raw_lanes = sorted({ln for ln, _, _ in items})
        vel_max = max((v for _, _, v in items), default=DEFAULT_VELOCITY)
        has_kick = 0 in raw_lanes
        in_disco = _in_spans(t0, disco_spans)
        in_roll = _in_spans(t0, roll_spans)
        in_fill = _in_spans(t0, fill_spans)

        zones: list[int] = []
        for ln in raw_lanes:
            if ln == 0:
                continue
            if in_disco:
                if ln == 1:
                    zones.append(ZONE_HAT_Y)
                elif ln == 2:
                    if _is_tom_at(t0, 2, tom_spans, tom_at_t):
                        zones.append(ZONE_SNARE)
                    else:
                        zones.append(ZONE_HAT_Y)
                elif ln == 3:
                    zones.append(ZONE_TOM_B if _is_tom_at(t0, 3, tom_spans, tom_at_t) else ZONE_RIDE_B)
                elif ln == 4:
                    zones.append(ZONE_TOM_G if _is_tom_at(t0, 4, tom_spans, tom_at_t) else ZONE_CRASH_G)
            else:
                if ln == 1:
                    zones.append(ZONE_SNARE)
                elif ln == 2:
                    is_disco_snare_110 = _in_spans(t0, all_disco_spans)
                    zones.append(
                        ZONE_TOM_Y
                        if (not is_disco_snare_110 and _is_tom_at(t0, 2, tom_spans, tom_at_t))
                        else ZONE_HAT_Y
                    )
                elif ln == 3:
                    zones.append(ZONE_TOM_B if _is_tom_at(t0, 3, tom_spans, tom_at_t) else ZONE_RIDE_B)
                elif ln == 4:
                    zones.append(ZONE_TOM_G if _is_tom_at(t0, 4, tom_spans, tom_at_t) else ZONE_CRASH_G)

        hand_zones = sorted(set(zones))
        bar_num = (t0 // bar_ticks) + 1
        beat_in_bar = float(t0 % bar_ticks) / float(tpqn)
        onsets.append(
            {
                "tick": int(t0),
                "sec": float(tick_to_sec(t0)),
                "bpm": float(tick_to_bpm(t0)),
                "bar": int(bar_num),
                "beat_in_bar": float(beat_in_bar),
                "has_kick": bool(has_kick),
                "hand_zones": hand_zones,
                "raw_lanes": raw_lanes,
                "vel": int(vel_max),
                "in_roll": bool(in_roll),
                "in_disco_flip": bool(in_disco),
                "in_od_fill": bool(in_fill),
            }
        )
    return onsets


def is_stfs_con_file(path: str) -> bool:
    """Return True if `path` is an Xbox 360 STFS container (`CON `, `LIVE`, or `PIRS`)."""
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
        return magic in (b"CON ", b"LIVE", b"PIRS")
    except OSError:
        return False


def extract_midi_from_stfs_con(con_path: str) -> tuple[bytes, str] | None:
    """
    Pure-Python Xbox 360 STFS (`CON `/`LIVE`/`PIRS`) reader that extracts the chart `.mid`
    (e.g. `notes.mid` or `<song>.mid`) from an RB3 custom/DLC package without external tools.
    """
    if not is_stfs_con_file(con_path):
        return None
    try:
        with open(con_path, "rb") as f:
            data = f.read()
    except OSError:
        return None

    if len(data) < 0xC000:
        return None

    header_size = struct.unpack(">I", data[0x340:0x344])[0]
    base_offset = (header_size + 0xFFF) & ~0xFFF
    desc = data[0x379 : 0x379 + 0x24]
    if len(desc) < 0x24:
        return None
    block_sep = desc[2] & 1
    shift = 0 if block_sep == 1 else 1
    ft_block_count = max(1, struct.unpack("<H", desc[3:5])[0])
    ft_block_num = desc[5] | (desc[6] << 8) | (desc[7] << 16)

    def _block_to_offset(blk: int) -> int:
        if blk < 0xAA:
            adj = 1 << shift
        else:
            adj = ((blk // 0xAA) + 1) << shift
            adj += ((blk // 0x70E4) + 1) << shift
            if blk >= 0x70E4:
                adj += 1 << shift
        return base_offset + (blk + adj) * 0x1000

    def _next_chained_block(blk: int) -> int:
        l0_table_blk = (blk // 0xAA) * 0xAA
        hash_off = _block_to_offset(l0_table_blk) - (0x1000 << shift)
        ent_off = hash_off + (blk % 0xAA) * 24
        if ent_off + 24 > len(data):
            return 0xFFFFFF
        return (data[ent_off + 21] << 16) | (data[ent_off + 22] << 8) | data[ent_off + 23]

    def _read_file_bytes(start_blk: int, blk_cnt: int, size: int, is_contig: bool) -> bytes:
        buf = bytearray()
        cur_blk = start_blk
        for bi in range(blk_cnt):
            if cur_blk >= 0xFFFFFF:
                break
            off = _block_to_offset(cur_blk)
            if off + 0x1000 <= len(data):
                buf.extend(data[off : off + 0x1000])
            else:
                buf.extend(data[off:])
            cur_blk = (start_blk + bi + 1) if is_contig else _next_chained_block(cur_blk)
        return bytes(buf[:size])

    mid_candidates: list[tuple[int, str, bytes]] = []
    ft_blk = ft_block_num
    for _ in range(ft_block_count):
        ft_off = _block_to_offset(ft_blk)
        if ft_off >= len(data):
            break
        for idx in range(64):
            ent = data[ft_off + idx * 64 : ft_off + (idx + 1) * 64]
            if len(ent) < 64 or ent[0] == 0:
                break
            flags = ent[0x28]
            name_len = flags & 0x3F
            is_dir = bool(flags & 0x80)
            is_contig = bool(flags & 0x40)
            if is_dir or name_len == 0:
                continue
            name = ent[:name_len].decode("ascii", "replace")
            if not name.lower().endswith(".mid"):
                continue
            blk_cnt = ent[0x29] | (ent[0x2A] << 8) | (ent[0x2B] << 16)
            start_blk = ent[0x2F] | (ent[0x30] << 8) | (ent[0x31] << 16)
            size = struct.unpack(">I", ent[0x34:0x38])[0]
            if size >= 14 and blk_cnt > 0:
                raw_mid = _read_file_bytes(start_blk, blk_cnt, size, is_contig)
                if raw_mid[:4] == b"MThd":
                    prio = 0 if name.lower() == "notes.mid" else 1
                    mid_candidates.append((prio, name, raw_mid))
        nxt_ft = _next_chained_block(ft_blk)
        if nxt_ft >= 0xFFFFFF:
            ft_blk += 1
        else:
            ft_blk = nxt_ft

    if not mid_candidates:
        return None
    mid_candidates.sort(key=lambda x: (x[0], x[1]))
    _, chosen_name, chosen_bytes = mid_candidates[0]
    return chosen_bytes, chosen_name


def parse_drum_midi(
    midi_path: str,
    track_name: str = "PART DRUMS",
) -> dict[str, Any]:
    """
    Parse `PART DRUMS` (or `PART DRUMS_2X` fallback) from `midi_path` (supporting `.mid`,
    song folders containing `notes.mid`, and Xbox 360 STFS `CON`/`LIVE`/`PIRS` packages)
    into structured Pro-Drums onsets, difficulty tracks, marker spans, and Track-0 converters.
    """
    resolved_path = os.path.join(midi_path, "notes.mid") if os.path.isdir(midi_path) else midi_path
    if is_stfs_con_file(resolved_path):
        extracted = extract_midi_from_stfs_con(resolved_path)
        if extracted is None:
            raise ValueError(f"Failed to locate a valid .mid inside STFS CON file: {resolved_path}")
        mid_bytes, _inner_name = extracted
        mf = mido.MidiFile(file=io.BytesIO(mid_bytes))
    else:
        mf = mido.MidiFile(resolved_path)
    meta = _build_tempo_and_meter(mf)

    track_by_name: dict[str, mido.MidiTrack] = {}
    for trk in mf.tracks:
        t_nm = ""
        for msg in trk:
            if msg.type == "track_name":
                t_nm = str(msg.name).strip()
                break
        if t_nm:
            track_by_name[t_nm] = trk

    chosen_name = track_name
    if chosen_name not in track_by_name:
        if track_name == "PART DRUMS" and "PART DRUMS_2X" in track_by_name:
            chosen_name = "PART DRUMS_2X"
        elif track_name == "PART DRUMS_2X" and "PART DRUMS" in track_by_name:
            chosen_name = "PART DRUMS"

    gems_by_diff: dict[str, list[tuple[int, int, int, int]]] = {d: [] for d in DIFF_PITCH_BASES}
    tom_spans_by_lane: dict[int, list[tuple[int, int]]] = {2: [], 3: [], 4: []}
    tom_markers_at_tick: dict[int, dict[int, int]] = {}
    fills_by_span: dict[tuple[int, int], set[int]] = {}
    od_spans: list[tuple[int, int]] = []
    solo_spans: list[tuple[int, int]] = []
    roll_126_spans: list[tuple[int, int]] = []
    roll_127_spans: list[tuple[int, int]] = []
    mix_events: list[tuple[int, str]] = []
    disco_flip_spans: list[tuple[int, int]] = []
    unbalanced_mix_errors: list[str] = []

    trk = track_by_name.get(chosen_name)
    if trk is not None:
        abs_t = 0
        active_notes: dict[tuple[int, int], tuple[int, int]] = {}
        for msg in trk:
            abs_t += int(msg.time)
            if msg.type == "text":
                txt = str(getattr(msg, "text", "")).strip()
                if txt.startswith("[mix "):
                    mix_events.append((abs_t, txt))
            elif msg.type == "note_on" and int(msg.velocity) > 0:
                ch = int(getattr(msg, "channel", 0))
                active_notes[(int(msg.note), ch)] = (abs_t, int(msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and int(msg.velocity) == 0):
                ch = int(getattr(msg, "channel", 0))
                key = (int(msg.note), ch)
                started = active_notes.pop(key, None)
                if started is None:
                    # Fallback if channel changed or mismatched
                    for k_cand in list(active_notes.keys()):
                        if k_cand[0] == int(msg.note):
                            started = active_notes.pop(k_cand)
                            break
                if started is None:
                    continue
                t0, vel = started
                dur = max(1, abs_t - t0)
                p = int(msg.note)
                if 110 <= p <= 112:
                    ln = p - 108
                    tom_spans_by_lane[ln].append((t0, t0 + dur))
                    tom_markers_at_tick.setdefault(t0, {})[ln] = dur
                elif 120 <= p <= 124:
                    fills_by_span.setdefault((t0, t0 + dur), set()).add(p)
                elif p == 116:
                    od_spans.append((t0, t0 + dur))
                elif p == 103:
                    solo_spans.append((t0, t0 + dur))
                elif p == 126:
                    roll_126_spans.append((t0, t0 + dur))
                elif p == 127:
                    roll_127_spans.append((t0, t0 + dur))
                else:
                    for d_name, p_base in DIFF_PITCH_BASES.items():
                        if p_base <= p <= p_base + 4:
                            gems_by_diff[d_name].append((t0, p - p_base, dur, vel))
                            break

        # Pair [mix 3 drums0d] ... [mix 3 drums0] spans
        mix_events.sort(key=lambda x: x[0])
        open_disco_tick: int | None = None
        for t_mx, txt_mx in mix_events:
            low_mx = txt_mx.lower()
            if "drums0d" in low_mx:
                if not low_mx.startswith("[mix 3 "):
                    unbalanced_mix_errors.append(
                        f"{chosen_name}: Non-Expert Disco Flip text event '{txt_mx}' at tick {t_mx}"
                    )
                elif open_disco_tick is not None:
                    unbalanced_mix_errors.append(
                        f"{chosen_name}: Nested/unclosed [mix 3 drums0d] at tick {t_mx} (previous opened at {open_disco_tick})"
                    )
                else:
                    open_disco_tick = t_mx
            elif low_mx == "[mix 3 drums0]":
                if open_disco_tick is not None:
                    disco_flip_spans.append((open_disco_tick, max(open_disco_tick + 1, t_mx)))
                    open_disco_tick = None
        if open_disco_tick is not None:
            unbalanced_mix_errors.append(
                f"{chosen_name}: Unclosed [mix 3 drums0d] opened at tick {open_disco_tick} without matching [mix 3 drums0]"
            )

    fill_spans = sorted(fills_by_span.keys())
    parsed: dict[str, Any] = {
        "midi_path": midi_path,
        "track_name": chosen_name if trk is not None else "",
        "has_drums": trk is not None and len(gems_by_diff["Expert"]) > 0,
        "tpqn": meta["tpqn"],
        "time_sig_num": meta["time_sig_num"],
        "time_sig_den": meta["time_sig_den"],
        "ticks_per_measure": meta["ticks_per_measure"],
        "end_tick": meta["end_tick"],
        "max_tick": meta["max_tick"],
        "tempo_changes": meta["tempo_changes"],
        "tick_to_sec": meta["tick_to_sec"],
        "tick_to_bpm": meta["tick_to_bpm"],
        "gems_by_diff": gems_by_diff,
        "tom_spans_by_lane": tom_spans_by_lane,
        "tom_markers_at_tick": tom_markers_at_tick,
        "fills_by_span": fills_by_span,
        "fill_spans": fill_spans,
        "od_spans": sorted(od_spans),
        "solo_spans": sorted(solo_spans),
        "roll_126_spans": sorted(roll_126_spans),
        "roll_127_spans": sorted(roll_127_spans),
        "mix_events": mix_events,
        "disco_flip_spans": disco_flip_spans,
        "unbalanced_mix_errors": unbalanced_mix_errors,
    }
    parsed["pro_onsets_expert"] = decode_difficulty_pro_onsets(parsed, "Expert")
    return parsed
