"""
Shared MIDI Parser for 5-Fret Guitar/Bass, 5-Lane Keys & 25-Key Pro Keys (`fret_keys_qa.midi_utils`).

Pure leaf utility: imports only Python stdlib, `mido`, `numpy`, and `charting_rules_and_profiles`
so the root 17-module DAG remains 100% acyclic.
"""

from __future__ import annotations

import bisect
import os
from typing import Any, Callable

import mido
import numpy as np

from charting_rules_and_profiles import (
    DEFAULT_VELOCITY,
    DIFFICULTY_REDUCTION_PROFILES,
    EXPERT_CHARTING_RULES,
    FORBIDDEN_GO_3NOTE_CHORDS,
    LEGAL_GUITAR_BASS_3NOTE_CHORDS,
    PRO_KEYS_VALID_WHITE_KEY_SHIFTS,
    TICKS_16TH,
    TICKS_32ND,
    TICKS_64TH,
    TICKS_8TH,
    TICKS_BAR_4_4,
    TICKS_HALF,
    TICKS_QUARTER,
    TPQN,
    get_guitar_sustain_gap_ticks,
    get_keys_chord_release_gap_ticks,
    is_legal_5lane_chord,
)

DIFF_PITCH_BASES: dict[str, int] = {
    "Expert": 96,
    "Hard": 84,
    "Medium": 72,
    "Easy": 60,
}

LANE_NAMES: tuple[str, ...] = ("G", "R", "Y", "B", "O")

PRO_KEYS_TRACK_BY_DIFF: dict[str, str] = {
    "Expert": "PART REAL_KEYS_X",
    "Hard": "PART REAL_KEYS_H",
    "Medium": "PART REAL_KEYS_M",
    "Easy": "PART REAL_KEYS_E",
}

ILLEGAL_BLACK_KEY_SHIFTS: set[int] = {1, 3, 6, 8, 10, 11}

_NOTE_PC_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
)


def fmt_mmss(sec: float) -> str:
    """Format seconds as `MM:SS`."""
    s = max(0, int(round(float(sec))))
    return f"{s // 60:02d}:{s % 60:02d}"


def midi_note_name(pitch: int) -> str:
    """Return compact pitch name for Pro Keys (`48 -> C2`, `60 -> C3`, `72 -> C4`)."""
    p = int(pitch)
    octave = (p // 12) - 2
    return f"{_NOTE_PC_NAMES[p % 12]}{octave}"


def _load_midifile(midi_or_path: str | os.PathLike[str] | mido.MidiFile) -> mido.MidiFile:
    if isinstance(midi_or_path, mido.MidiFile):
        return midi_or_path
    return mido.MidiFile(os.fspath(midi_or_path))


def _in_spans(tick: int, spans: list[tuple[int, int]]) -> bool:
    """Return True if `tick` lies inside any `[start, end)` span."""
    return any(s0 <= tick < s1 for s0, s1 in spans)


def build_tempo_and_meter(mf: mido.MidiFile) -> dict[str, Any]:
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


def _find_track_by_name(mf: mido.MidiFile) -> dict[str, mido.MidiTrack]:
    track_by_name: dict[str, mido.MidiTrack] = {}
    for trk in mf.tracks:
        t_nm = ""
        for msg in trk:
            if msg.type == "track_name":
                t_nm = str(msg.name).strip()
                break
        if t_nm:
            track_by_name[t_nm] = trk
    return track_by_name


def _extract_note_spans(trk: mido.MidiTrack) -> list[tuple[int, int, int, int]]:
    """Return list of `(start_tick, pitch, dur, vel)` from a `mido.MidiTrack`."""
    abs_t = 0
    active_notes: dict[tuple[int, int], tuple[int, int]] = {}
    notes: list[tuple[int, int, int, int]] = []

    for msg in trk:
        abs_t += int(msg.time)
        if msg.type == "note_on" and int(msg.velocity) > 0:
            ch = int(getattr(msg, "channel", 0))
            active_notes[(int(msg.note), ch)] = (abs_t, int(msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and int(msg.velocity) == 0):
            ch = int(getattr(msg, "channel", 0))
            key = (int(msg.note), ch)
            started = active_notes.pop(key, None)
            if started is None:
                for k_cand in list(active_notes.keys()):
                    if k_cand[0] == int(msg.note):
                        started = active_notes.pop(k_cand)
                        break
            if started is None:
                continue
            t0, vel = started
            dur = max(1, abs_t - t0)
            notes.append((int(t0), int(msg.note), int(dur), int(vel)))

    notes.sort(key=lambda x: (x[0], x[1]))
    return notes


def parse_5lane_midi(
    midi_or_path: str | os.PathLike[str] | mido.MidiFile,
    track_name: str = "PART GUITAR",
) -> dict[str, Any]:
    """
    Parse a 5-lane instrument track (`PART GUITAR`, `PART BASS`, or `PART KEYS`) into
    difficulty gems, marker spans, raw legality findings, and Track-0 timing converters.
    """
    mf = _load_midifile(midi_or_path)
    meta = build_tempo_and_meter(mf)
    track_by_name = _find_track_by_name(mf)
    midi_path_str = os.fspath(midi_or_path) if not isinstance(midi_or_path, mido.MidiFile) else ""

    norm_name = str(track_name or "PART GUITAR").strip().upper()
    trk = track_by_name.get(norm_name)

    gems_by_diff: dict[str, list[tuple[int, int, int, int]]] = {d: [] for d in DIFF_PITCH_BASES}
    open_notes_exp: list[tuple[int, int, int]] = []  # (tick, dur, vel)
    force_hopo_ticks: dict[str, set[int]] = {"Expert": set(), "Hard": set()}
    force_strum_ticks: dict[str, set[int]] = {"Expert": set(), "Hard": set()}
    tremolo_126_spans: list[tuple[int, int]] = []
    trill_127_spans: list[tuple[int, int]] = []
    od_spans: list[tuple[int, int]] = []
    solo_spans: list[tuple[int, int]] = []
    bre_spans: list[tuple[int, int]] = []
    low_velocity_events: list[tuple[int, int, int]] = []
    illegal_markers: list[tuple[int, int, str]] = []

    is_keys = "KEY" in norm_name
    is_bass = "BASS" in norm_name

    if trk is not None:
        raw_notes = _extract_note_spans(trk)
        markers_at_tick: dict[int, set[int]] = {}
        for t0, p, dur, vel in raw_notes:
            if vel <= 40:
                low_velocity_events.append((t0, p, vel))

            if p == 101:
                if is_keys:
                    illegal_markers.append((t0, p, "Forbidden Force HOPO (101) on PART KEYS"))
                else:
                    force_hopo_ticks["Expert"].add(t0)
                    markers_at_tick.setdefault(t0, set()).add(p)
            elif p == 102:
                if is_keys:
                    illegal_markers.append((t0, p, "Forbidden Force Strum (102) on PART KEYS"))
                elif is_bass:
                    illegal_markers.append((t0, p, "Forbidden Force Strum (102) on PART BASS"))
                else:
                    force_strum_ticks["Expert"].add(t0)
                    markers_at_tick.setdefault(t0, set()).add(p)
            elif p == 89:
                if is_keys:
                    illegal_markers.append((t0, p, "Forbidden Hard Force HOPO (89) on PART KEYS"))
                else:
                    force_hopo_ticks["Hard"].add(t0)
                    markers_at_tick.setdefault(t0, set()).add(p)
            elif p == 90:
                if is_keys:
                    illegal_markers.append((t0, p, "Forbidden Hard Force Strum (90) on PART KEYS"))
                elif is_bass:
                    illegal_markers.append((t0, p, "Forbidden Hard Force Strum (90) on PART BASS"))
                else:
                    force_strum_ticks["Hard"].add(t0)
                    markers_at_tick.setdefault(t0, set()).add(p)
            elif p in (65, 66, 77, 78):
                illegal_markers.append((t0, p, f"Illegal Medium/Easy Forced HOPO/Strum marker ({p})"))
            elif p == 104 and is_bass:
                open_notes_exp.append((t0, dur, vel))
            elif p == 126:
                if is_keys:
                    illegal_markers.append((t0, p, "Forbidden Tremolo lane (126) on PART KEYS"))
                tremolo_126_spans.append((t0, t0 + dur))
            elif p == 127:
                trill_127_spans.append((t0, t0 + dur))
            elif p == 116:
                od_spans.append((t0, t0 + dur))
            elif p == 103:
                solo_spans.append((t0, t0 + dur))
            elif 120 <= p <= 124:
                bre_spans.append((t0, t0 + dur))
            else:
                for d_name, p_base in DIFF_PITCH_BASES.items():
                    if p_base <= p <= p_base + 4:
                        gems_by_diff[d_name].append((t0, p - p_base, dur, vel))
                        break

        for t_mk, m_set in sorted(markers_at_tick.items()):
            if 101 in m_set and 102 in m_set:
                illegal_markers.append((t_mk, 101, "Conflicting Expert Force HOPO (101) and Force Strum (102)"))
            if 89 in m_set and 90 in m_set:
                illegal_markers.append((t_mk, 89, "Conflicting Hard Force HOPO (89) and Force Strum (90)"))

    has_track = trk is not None and (
        any(len(v) > 0 for v in gems_by_diff.values()) or len(open_notes_exp) > 0
    )

    parsed: dict[str, Any] = {
        "midi_path": midi_path_str,
        "track_name": norm_name,
        "has_track": bool(has_track),
        "tpqn": meta["tpqn"],
        "time_sig_num": meta["time_sig_num"],
        "time_sig_den": meta["time_sig_den"],
        "ticks_per_measure": meta["ticks_per_measure"],
        "end_tick": meta["end_tick"],
        "max_tick": meta["max_tick"],
        "tick_to_sec": meta["tick_to_sec"],
        "tick_to_bpm": meta["tick_to_bpm"],
        "gems_by_diff": gems_by_diff,
        "open_notes_exp": open_notes_exp,
        "force_hopo_ticks": force_hopo_ticks,
        "force_strum_ticks": force_strum_ticks,
        "tremolo_126_spans": sorted(tremolo_126_spans),
        "trill_127_spans": sorted(trill_127_spans),
        "od_spans": sorted(od_spans),
        "solo_spans": sorted(solo_spans),
        "bre_spans": sorted(bre_spans),
        "low_velocity_events": low_velocity_events,
        "illegal_markers": illegal_markers,
    }
    parsed["onsets_expert"] = decode_5lane_onsets(parsed, difficulty="Expert")
    return parsed


def decode_5lane_onsets(
    parsed_midi: dict[str, Any],
    difficulty: str = "Expert",
) -> list[dict[str, Any]]:
    """Decode `gems_by_diff[difficulty]` (plus Expert Bass Open notes `104`) into onset dicts."""
    diff_key = str(difficulty or "Expert").strip().capitalize()
    if diff_key not in DIFF_PITCH_BASES:
        diff_key = "Expert"

    raw_gems: list[tuple[int, int, int, int]] = parsed_midi["gems_by_diff"].get(diff_key, [])
    open_exp: list[tuple[int, int, int]] = (
        parsed_midi.get("open_notes_exp", []) if diff_key == "Expert" else []
    )
    if not raw_gems and not open_exp:
        return []

    tick_to_sec: Callable[[int], float] = parsed_midi["tick_to_sec"]
    tick_to_bpm: Callable[[int], float] = parsed_midi["tick_to_bpm"]
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi["ticks_per_measure"]))
    tpqn = max(1, int(parsed_midi["tpqn"]))

    hopo_ticks = parsed_midi.get("force_hopo_ticks", {}).get(diff_key, set())
    strum_ticks = parsed_midi.get("force_strum_ticks", {}).get(diff_key, set())
    trem_spans = parsed_midi.get("tremolo_126_spans", [])
    trill_spans = parsed_midi.get("trill_127_spans", [])
    od_spans = parsed_midi.get("od_spans", [])
    solo_spans = parsed_midi.get("solo_spans", [])
    bre_spans = parsed_midi.get("bre_spans", [])

    by_tick: dict[int, list[tuple[int, int, int]]] = {}
    for t0, lane, dur, vel in raw_gems:
        by_tick.setdefault(int(t0), []).append((int(lane), int(dur), int(vel)))

    open_by_tick: dict[int, list[tuple[int, int]]] = {}
    for t0, dur, vel in open_exp:
        open_by_tick.setdefault(int(t0), []).append((int(dur), int(vel)))

    all_ticks = sorted(set(by_tick.keys()) | set(open_by_tick.keys()))
    onsets: list[dict[str, Any]] = []

    for t0 in all_ticks:
        items = by_tick.get(t0, [])
        open_items = open_by_tick.get(t0, [])

        # Deduplicate same-lane items at identical tick while tracking mismatch
        lane_durs: dict[int, int] = {}
        vels: list[int] = [v for _, v in open_items]
        raw_durs: list[int] = [d for d, _ in open_items]
        for ln, dur, vel in items:
            vels.append(vel)
            raw_durs.append(dur)
            lane_durs[ln] = max(lane_durs.get(ln, 0), dur)

        lanes = sorted(lane_durs.keys())
        durs = [lane_durs[ln] for ln in lanes]
        all_durs = durs if durs else raw_durs
        max_dur = max(all_durs) if all_durs else TICKS_32ND
        min_dur = min(all_durs) if all_durs else TICKS_32ND
        chord_dur_mismatch = (len(items) > 1 and len({d for _, d, _ in items}) > 1)

        end_t = t0 + max_dur
        bar_num = (t0 // bar_ticks) + 1
        beat_in_bar = float(t0 % bar_ticks) / float(tpqn)

        onsets.append(
            {
                "tick": int(t0),
                "end_tick": int(end_t),
                "sec": float(tick_to_sec(t0)),
                "end_sec": float(tick_to_sec(end_t)),
                "bpm": float(tick_to_bpm(t0)),
                "bar": int(bar_num),
                "beat_in_bar": float(beat_in_bar),
                "lanes": lanes,
                "durs": durs,
                "max_dur": int(max_dur),
                "min_dur": int(min_dur),
                "chord_dur_mismatch": bool(chord_dur_mismatch),
                "vel": max(vels) if vels else DEFAULT_VELOCITY,
                "is_sustain": bool(max_dur > TICKS_8TH),
                "has_open": bool(open_items),
                "force_hopo": bool(t0 in hopo_ticks),
                "force_strum": bool(t0 in strum_ticks),
                "in_tremolo": bool(_in_spans(t0, trem_spans)),
                "in_trill": bool(_in_spans(t0, trill_spans)),
                "in_od": bool(_in_spans(t0, od_spans)),
                "in_solo": bool(_in_spans(t0, solo_spans)),
                "in_bre": bool(_in_spans(t0, bre_spans)),
            }
        )
    return onsets


def _resolve_shift_at_tick(
    tick: int,
    shift_events: list[tuple[int, int]],
) -> tuple[int | None, int | None, int | None]:
    """Return `(active_shift, vp_lo, vp_hi)` at `tick`, or `(None, None, None)` if unset."""
    if not shift_events:
        return None, None, None
    shift_ticks = [t for t, _ in shift_events]
    idx = bisect.bisect_right(shift_ticks, int(tick)) - 1
    if idx < 0:
        return None, None, None
    sh = int(shift_events[idx][1])
    vp_lo, vp_hi = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[sh]
    return sh, int(vp_lo), int(vp_hi)


def parse_pro_keys_midi(
    midi_or_path: str | os.PathLike[str] | mido.MidiFile,
    difficulty: str = "Expert",
) -> dict[str, Any]:
    """
    Parse `PART REAL_KEYS_X/H/M/E` for `difficulty` into viewport shifts, marker spans,
    raw rule findings, and grouped onset dicts.
    """
    diff_key = str(difficulty or "Expert").strip().capitalize()
    if diff_key not in PRO_KEYS_TRACK_BY_DIFF:
        diff_key = "Expert"
    track_name = PRO_KEYS_TRACK_BY_DIFF[diff_key]

    mf = _load_midifile(midi_or_path)
    meta = build_tempo_and_meter(mf)
    track_by_name = _find_track_by_name(mf)
    midi_path_str = os.fspath(midi_or_path) if not isinstance(midi_or_path, mido.MidiFile) else ""

    trk = track_by_name.get(track_name)
    valid_shift_notes = set(PRO_KEYS_VALID_WHITE_KEY_SHIFTS.keys())

    shift_events: list[tuple[int, int]] = []
    illegal_shift_markers: list[tuple[int, int]] = []
    playable_raw: list[tuple[int, int, int, int]] = []  # (tick, pitch, dur, vel)
    out_of_range_notes: list[tuple[int, int, int]] = []  # (tick, pitch, dur)
    solo_spans: list[tuple[int, int]] = []
    od_spans: list[tuple[int, int]] = []
    gliss_126_spans: list[tuple[int, int]] = []
    trill_127_spans: list[tuple[int, int]] = []
    low_velocity_events: list[tuple[int, int, int]] = []
    illegal_markers: list[tuple[int, int, str]] = []

    if trk is not None:
        raw_notes = _extract_note_spans(trk)
        for t0, p, dur, vel in raw_notes:
            if vel <= 40:
                low_velocity_events.append((t0, p, vel))
            if p in valid_shift_notes:
                shift_events.append((t0, p))
            elif p in ILLEGAL_BLACK_KEY_SHIFTS:
                illegal_shift_markers.append((t0, p))
            elif 48 <= p <= 72:
                playable_raw.append((t0, p, dur, vel))
            elif p == 115:
                if diff_key != "Expert":
                    illegal_markers.append((t0, p, f"Pro Keys Solo (115) disallowed on {track_name}"))
                solo_spans.append((t0, t0 + dur))
            elif p == 116:
                if diff_key != "Expert":
                    illegal_markers.append((t0, p, f"Pro Keys Overdrive (116) disallowed on {track_name}"))
                od_spans.append((t0, t0 + dur))
            elif p == 126:
                if diff_key != "Expert":
                    illegal_markers.append((t0, p, f"Pro Keys Glissando (126) disallowed on {track_name}"))
                gliss_126_spans.append((t0, t0 + dur))
            elif p == 127:
                if diff_key != "Expert":
                    illegal_markers.append((t0, p, f"Pro Keys Trill (127) disallowed on {track_name}"))
                trill_127_spans.append((t0, t0 + dur))
            else:
                out_of_range_notes.append((t0, p, dur))

    # Coalesce same-tick range shifts keeping the last
    shift_events.sort(key=lambda x: x[0])
    dedup_shifts: list[tuple[int, int]] = []
    for t_sh, p_sh in shift_events:
        if dedup_shifts and dedup_shifts[-1][0] == t_sh:
            dedup_shifts[-1] = (t_sh, p_sh)
        else:
            dedup_shifts.append((t_sh, p_sh))

    tick_to_sec: Callable[[int], float] = meta["tick_to_sec"]
    tick_to_bpm: Callable[[int], float] = meta["tick_to_bpm"]
    bar_ticks = max(TICKS_QUARTER, int(meta["ticks_per_measure"]))
    tpqn = max(1, int(meta["tpqn"]))

    by_tick: dict[int, dict[int, tuple[int, int]]] = {}
    for t0, p, dur, vel in playable_raw:
        prev_d, prev_v = by_tick.setdefault(t0, {}).get(p, (0, vel))
        by_tick[t0][p] = (max(prev_d, dur), max(prev_v, vel))

    onsets: list[dict[str, Any]] = []
    for t0 in sorted(by_tick.keys()):
        pmap = by_tick[t0]
        pitches = sorted(pmap.keys())
        durs = {p: pmap[p][0] for p in pitches}
        max_dur = max(durs.values())
        vel_max = max(pmap[p][1] for p in pitches)
        end_t = t0 + max_dur

        sh_start, vp_lo, vp_hi = _resolve_shift_at_tick(t0, dedup_shifts)
        end_probe = max(t0, end_t - 1)
        sh_end, end_vp_lo, end_vp_hi = _resolve_shift_at_tick(end_probe, dedup_shifts)

        bar_num = (t0 // bar_ticks) + 1
        beat_in_bar = float(t0 % bar_ticks) / float(tpqn)

        onsets.append(
            {
                "tick": int(t0),
                "end_tick": int(end_t),
                "sec": float(tick_to_sec(t0)),
                "end_sec": float(tick_to_sec(end_t)),
                "bpm": float(tick_to_bpm(t0)),
                "bar": int(bar_num),
                "beat_in_bar": float(beat_in_bar),
                "pitches": pitches,
                "durs": durs,
                "max_dur": int(max_dur),
                "vel": int(vel_max),
                "is_sustain": bool(max_dur > TICKS_8TH),
                "in_gliss": bool(_in_spans(t0, gliss_126_spans)),
                "in_trill": bool(_in_spans(t0, trill_127_spans)),
                "in_od": bool(_in_spans(t0, od_spans)),
                "in_solo": bool(_in_spans(t0, solo_spans)),
                "active_shift": sh_start,
                "viewport_lo": vp_lo,
                "viewport_hi": vp_hi,
                "end_shift": sh_end,
                "end_viewport_lo": end_vp_lo,
                "end_viewport_hi": end_vp_hi,
            }
        )

    return {
        "midi_path": midi_path_str,
        "track_name": track_name,
        "difficulty": diff_key,
        "has_track": bool(trk is not None and len(playable_raw) > 0),
        "tpqn": meta["tpqn"],
        "time_sig_num": meta["time_sig_num"],
        "time_sig_den": meta["time_sig_den"],
        "ticks_per_measure": meta["ticks_per_measure"],
        "end_tick": meta["end_tick"],
        "max_tick": meta["max_tick"],
        "tick_to_sec": tick_to_sec,
        "tick_to_bpm": tick_to_bpm,
        "shift_events": dedup_shifts,
        "illegal_shift_markers": illegal_shift_markers,
        "out_of_range_notes": out_of_range_notes,
        "solo_spans": sorted(solo_spans),
        "od_spans": sorted(od_spans),
        "gliss_126_spans": sorted(gliss_126_spans),
        "trill_127_spans": sorted(trill_127_spans),
        "low_velocity_events": low_velocity_events,
        "illegal_markers": illegal_markers,
        "onsets": onsets,
    }


__all__ = [
    "DEFAULT_VELOCITY",
    "DIFFICULTY_REDUCTION_PROFILES",
    "DIFF_PITCH_BASES",
    "EXPERT_CHARTING_RULES",
    "FORBIDDEN_GO_3NOTE_CHORDS",
    "ILLEGAL_BLACK_KEY_SHIFTS",
    "LANE_NAMES",
    "LEGAL_GUITAR_BASS_3NOTE_CHORDS",
    "PRO_KEYS_TRACK_BY_DIFF",
    "PRO_KEYS_VALID_WHITE_KEY_SHIFTS",
    "TICKS_16TH",
    "TICKS_32ND",
    "TICKS_64TH",
    "TICKS_8TH",
    "TICKS_BAR_4_4",
    "TICKS_HALF",
    "TICKS_QUARTER",
    "TPQN",
    "build_tempo_and_meter",
    "decode_5lane_onsets",
    "fmt_mmss",
    "get_guitar_sustain_gap_ticks",
    "get_keys_chord_release_gap_ticks",
    "is_legal_5lane_chord",
    "midi_note_name",
    "parse_5lane_midi",
    "parse_pro_keys_midi",
]
