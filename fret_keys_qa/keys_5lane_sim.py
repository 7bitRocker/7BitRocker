"""
Virtual 5-Lane Keyboardist Biomechanics Simulator (`fret_keys_qa.keys_5lane_sim`).

Models 5 stationary fingers (`1=Thumb` on G .. `5=Pinky` on O) on `PART KEYS`
without guitar strum bars or 4-fret box shifts, tracking:
  - Weak-finger Ring-Pinky (`B <-> O`) trills outside `MIDI 127`
  - Fast Orange (`O`) pinky jackhammers
  - Overlapping broken-chord finger entanglement & sustain cap (`<= 3` on X/H, `<= 1` on M/E)
  - Rapid 3-note / `G+O` chord walls & BPM-scaled no-sustain-pedal chord release gaps
  - RB3 `PART KEYS` marker & chord legality rules
"""

from __future__ import annotations

from typing import Any

import numpy as np

from charting_rules_and_profiles import (
    EXPERT_CHARTING_RULES,
    TICKS_16TH,
    TICKS_64TH,
    TICKS_8TH,
    TICKS_BAR_4_4,
    TICKS_QUARTER,
    get_keys_chord_release_gap_ticks,
    is_legal_5lane_chord,
)
from fret_keys_qa.midi_utils import (
    LANE_NAMES,
    decode_5lane_onsets,
    fmt_mmss,
)


def _lanes_str(lanes: list[int]) -> str:
    if not lanes:
        return "-"
    return "".join(LANE_NAMES[int(l)] for l in lanes if 0 <= int(l) <= 4)


def simulate_5lane_keys_playability(
    parsed_midi: dict[str, Any],
    difficulty: str = "Expert",
) -> dict[str, Any]:
    """
    Run the Virtual 5-Lane Keyboardist Simulator over parsed `PART KEYS` MIDI data.
    """
    diff_key = str(difficulty or "Expert").strip().capitalize()
    if diff_key not in ("Expert", "Hard", "Medium", "Easy"):
        diff_key = "Expert"
    track_name = str(parsed_midi.get("track_name", "PART KEYS"))
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi.get("ticks_per_measure", TICKS_BAR_4_4)))

    onsets = (
        parsed_midi.get("onsets_expert", [])
        if diff_key == "Expert"
        else decode_5lane_onsets(parsed_midi, difficulty=diff_key)
    )

    if not onsets:
        return {
            "status": "no_track",
            "track_name": track_name,
            "difficulty": diff_key,
            "keys_5lane_flow_score": None,
            "flow_score": None,
            "finger_comfort_score": None,
            "chord_flow_score": None,
            "rule_compliance_score": None,
            "flow_cell": f"N/A (no {track_name})",
            "onset_count": 0,
            "chord_count": 0,
            "illegal_chord_count": 0,
            "overlap_count": 0,
            "illegal_marker_count": 0,
            "chord_gap_violation_count": 0,
            "quarter_chord_sustain_count": 0,
            "ring_pinky_trill_count": 0,
            "pinky_jackhammer_count": 0,
            "entanglement_count": 0,
            "chord_wall_count": 0,
            "per_onset_fingering": [],
            "bar_hotspots": [],
            "friction_candidates": [],
            "friction_points": [],
            "recommendations": [],
        }

    allow_cross_ovlp = diff_key in ("Expert", "Hard")
    max_ovlp = (
        int(EXPERT_CHARTING_RULES["KEYS_5LANE"].get("max_overlapping_sustains", 3))
        if allow_cross_ovlp
        else 0
    )

    illegal_marker_by_tick: dict[int, int] = {}
    for t_im, _, _ in parsed_midi.get("illegal_markers", []):
        illegal_marker_by_tick[int(t_im)] = illegal_marker_by_tick.get(int(t_im), 0) + 1
    low_vel_ticks = {int(t_v) for t_v, p_v, _ in parsed_midi.get("low_velocity_events", []) if 60 <= p_v <= 127}

    active_holds: dict[int, int] = {}  # lane -> end_tick
    rp_trill_run: list[int] = []  # consecutive single-note B/O alternation indices
    pinky_run: list[int] = []  # consecutive fast Orange (4) single-note indices

    per_onset_fingering: list[dict[str, Any]] = []
    bar_flags: dict[int, dict[str, Any]] = {}

    chord_count = 0
    illegal_chord_count = 0
    overlap_count = 0
    illegal_marker_count = 0
    chord_gap_violation_count = 0
    quarter_chord_sustain_count = 0
    ring_pinky_trill_count = 0
    pinky_jackhammer_count = 0
    entanglement_count = 0
    chord_wall_count = 0

    for i, o in enumerate(onsets):
        t0 = int(o["tick"])
        b_num = int(o["bar"])
        lanes = [int(l) for l in o["lanes"] if 0 <= int(l) <= 4]
        durs = list(o["durs"])
        bpm = float(o["bpm"])
        flags: list[str] = []

        if len(lanes) >= 2:
            chord_count += 1

        # Expire finished holds (end_tick <= t0 is cleanly released)
        active_holds = {ln: te for ln, te in active_holds.items() if te > t0}
        prev_active_count = len(active_holds)

        # Check same-lane overlap & broken-chord entanglement
        same_lane_ovlp = any(ln in active_holds for ln in lanes)
        if same_lane_ovlp:
            flags.append("OVLP")
            overlap_count += 1

        if i > 0 and active_holds:
            dt_ms_prev = max(1.0, (float(o["sec"]) - float(onsets[i - 1]["sec"])) * 1000.0)
            if dt_ms_prev < 130.0:
                held_lanes = sorted(active_holds.keys())
                min_h, max_h = held_lanes[0], held_lanes[-1]
                trapped_inner = any(min_h < ln < max_h for ln in lanes)
                ring_pinky_pin = (3 in active_holds and 4 in lanes) or (4 in active_holds and 3 in lanes)
                if trapped_inner or ring_pinky_pin:
                    flags.append("TANG")
                    entanglement_count += 1

        # Register current onset holds
        for ln, dv in zip(lanes, durs):
            active_holds[ln] = max(active_holds.get(ln, 0), t0 + int(dv))

        cross_ovlp_violation = (
            (not allow_cross_ovlp and prev_active_count > 0)
            or (allow_cross_ovlp and prev_active_count > 0 and len(active_holds) > max(max_ovlp, len(lanes)))
        )
        if cross_ovlp_violation:
            if "OVLP" not in flags:
                flags.append("OVLP")
                overlap_count += 1
            if "TANG" not in flags:
                flags.append("TANG")
                entanglement_count += 1

        # Rule checks: chord legality, invalid durations, forbidden markers
        if not is_legal_5lane_chord("PART KEYS", diff_key.upper(), lanes):
            flags.append("ILLC")
            illegal_chord_count += 1

        mark_cnt = illegal_marker_by_tick.get(t0, 0)
        bad_dur = any(d < TICKS_64TH or (TICKS_16TH < d <= TICKS_8TH) for d in durs)
        if mark_cnt > 0 or t0 in low_vel_ticks or bad_dur:
            flags.append("ILLM")
            illegal_marker_count += mark_cnt + (1 if (t0 in low_vel_ticks or bad_dur) else 0)

        # Quarter-note chord sustain & BPM-scaled chord release gap
        max_dur = int(o["max_dur"])
        if len(lanes) >= 2:
            if TICKS_8TH < max_dur <= TICKS_QUARTER:
                flags.append("QCHD")
                quarter_chord_sustain_count += 1
            if max_dur > TICKS_8TH and (i + 1) < len(onsets):
                t_nxt = int(onsets[i + 1]["tick"])
                req_gap = get_keys_chord_release_gap_ticks(bpm, diff_key.upper())
                if (t0 + max_dur) > (t_nxt - req_gap):
                    flags.append("CGAP")
                    chord_gap_violation_count += 1

        # Rapid 3-note / G+O chord wall check
        if i > 0:
            o_prev = onsets[i - 1]
            prev_lanes = [int(l) for l in o_prev["lanes"]]
            dt_ms = max(1.0, (float(o["sec"]) - float(o_prev["sec"])) * 1000.0)
            if len(lanes) >= 2 and len(prev_lanes) >= 2 and lanes != prev_lanes:
                has_go = (0 in lanes and 4 in lanes) or (0 in prev_lanes and 4 in prev_lanes)
                if (len(lanes) == 3 and len(prev_lanes) == 3 and dt_ms < 180.0) or (has_go and dt_ms < 220.0):
                    flags.append("CWAL")
                    chord_wall_count += 1

        # Weak-finger Ring-Pinky (B <-> O) trill outside MIDI 127
        if len(lanes) == 1 and lanes[0] in (3, 4) and not o["in_trill"]:
            if rp_trill_run:
                last_o = onsets[rp_trill_run[-1]]
                dt_rp = (float(o["sec"]) - float(last_o["sec"])) * 1000.0
                if last_o["lanes"][0] != lanes[0] and dt_rp < 115.0:
                    rp_trill_run.append(i)
                    if len(rp_trill_run) >= 3:
                        flags.append("RPTR")
                        ring_pinky_trill_count += 1
                else:
                    rp_trill_run = [i]
            else:
                rp_trill_run = [i]
        else:
            rp_trill_run = []

        # Fast Orange (O) pinky jackhammer outside MIDI 127
        if lanes == [4] and not o["in_trill"]:
            if pinky_run:
                last_o = onsets[pinky_run[-1]]
                dt_pk = (float(o["sec"]) - float(last_o["sec"])) * 1000.0
                thresh_ms = 125.0 if bpm >= 140.0 else 110.0
                if dt_pk < thresh_ms:
                    pinky_run.append(i)
                    if len(pinky_run) >= 3:
                        flags.append("PJAK")
                        pinky_jackhammer_count += 1
                else:
                    pinky_run = [i]
            else:
                pinky_run = [i]
        else:
            pinky_run = []

        if flags:
            bf = bar_flags.setdefault(b_num, {"sec": float(o["sec"]), "counts": {}, "total_hits": 0})
            for fl in flags:
                bf["counts"][fl] = bf["counts"].get(fl, 0) + 1
                bf["total_hits"] += 1

        fingers_tup = tuple(ln + 1 for ln in lanes)
        per_onset_fingering.append(
            {
                **o,
                "fingers": fingers_tup,
                "finger_str": "".join(str(f) for f in fingers_tup) if fingers_tup else "-",
                "lanes_str": _lanes_str(lanes),
                "held_count": len(active_holds),
                "flags": flags,
            }
        )

    onset_ticks_set = {int(o["tick"]) for o in onsets}
    illegal_marker_count += sum(
        1 for t_im, _, _ in parsed_midi.get("illegal_markers", []) if int(t_im) not in onset_ticks_set
    )

    n_ons = max(1, len(onsets))
    finger_rate = float(ring_pinky_trill_count + pinky_jackhammer_count + entanglement_count) / float(n_ons)
    finger_comfort_score = float(np.clip(100.0 - 200.0 * finger_rate, 40.0, 100.0))

    n_chd = max(1, chord_count)
    chord_rate = float(chord_wall_count + chord_gap_violation_count + 0.5 * quarter_chord_sustain_count) / float(n_chd)
    chord_flow_score = float(np.clip(100.0 - 150.0 * chord_rate, 40.0, 100.0))

    rule_pen = (
        10.0 * float(illegal_chord_count)
        + 8.0 * float(overlap_count)
        + 6.0 * float(illegal_marker_count)
        + 2.5 * float(chord_gap_violation_count)
    )
    rule_compliance_score = float(np.clip(100.0 - rule_pen, 0.0, 100.0))

    flow_score = round(
        float(np.clip(0.45 * finger_comfort_score + 0.30 * chord_flow_score + 0.25 * rule_compliance_score, 0.0, 100.0)),
        2,
    )
    flow_cell = (
        f"{flow_score:.1f}% (Finger: {finger_comfort_score:.0f}% | "
        f"Chord: {chord_flow_score:.0f}% | Rules: {rule_compliance_score:.0f}%)"
    )

    win_scores: dict[int, dict[str, Any]] = {}
    weights = {
        "ILLC": 10.0,
        "OVLP": 8.0,
        "ILLM": 6.0,
        "CWAL": 5.0,
        "TANG": 4.5,
        "RPTR": 4.0,
        "PJAK": 4.0,
        "CGAP": 3.0,
        "QCHD": 2.0,
    }
    for b_num, bf in bar_flags.items():
        w_id = (b_num - 1) // 4
        ent = win_scores.setdefault(
            w_id,
            {
                "bar_start": w_id * 4 + 1,
                "bar_end": w_id * 4 + 4,
                "sec": bf["sec"],
                "severity": 0.0,
                "counts": {},
            },
        )
        for fl, cnt in bf["counts"].items():
            ent["counts"][fl] = ent["counts"].get(fl, 0) + cnt
            ent["severity"] += float(cnt) * weights.get(fl, 1.0)

    bar_hotspots = sorted(win_scores.values(), key=lambda x: (-x["severity"], x["bar_start"]))
    friction_candidates: list[tuple[float, str]] = []
    for hs in bar_hotspots[:5]:
        if hs["severity"] < 3.0:
            continue
        c_desc = ", ".join(f"{k}={v}" for k, v in sorted(hs["counts"].items()))
        friction_candidates.append(
            (
                float(hs["severity"]),
                f"[Bar {hs['bar_start']}-{hs['bar_end']} | {fmt_mmss(hs['sec'])} | {track_name} ({diff_key})] 5-lane keys friction ({c_desc})",
            )
        )

    recs: list[str] = []
    if illegal_marker_count > 0:
        recs.append(f"Remove forbidden Forced HOPO / Tremolo 126 markers from {track_name}")
    if chord_gap_violation_count > 0 or quarter_chord_sustain_count > 0:
        recs.append(f"Enforce BPM-scaled chord release gaps and trim quarter-note chord sustains on {track_name}")
    if ring_pinky_trill_count > 0 or pinky_jackhammer_count > 0:
        recs.append(f"Wrap fast B<->O trills in MIDI 127 or reduce Orange pinky jackhammers on {track_name}")
    if chord_wall_count > 0 or entanglement_count > 0:
        recs.append(f"Space out rapid G+O chord walls and overlapping inner-finger holds on {track_name}")

    return {
        "status": "ok",
        "track_name": track_name,
        "difficulty": diff_key,
        "keys_5lane_flow_score": flow_score,
        "flow_score": flow_score,
        "finger_comfort_score": round(finger_comfort_score, 2),
        "chord_flow_score": round(chord_flow_score, 2),
        "rule_compliance_score": round(rule_compliance_score, 2),
        "flow_cell": flow_cell,
        "onset_count": len(onsets),
        "chord_count": chord_count,
        "illegal_chord_count": illegal_chord_count,
        "overlap_count": overlap_count,
        "illegal_marker_count": illegal_marker_count,
        "chord_gap_violation_count": chord_gap_violation_count,
        "quarter_chord_sustain_count": quarter_chord_sustain_count,
        "ring_pinky_trill_count": ring_pinky_trill_count,
        "pinky_jackhammer_count": pinky_jackhammer_count,
        "entanglement_count": entanglement_count,
        "chord_wall_count": chord_wall_count,
        "per_onset_fingering": per_onset_fingering,
        "bar_hotspots": bar_hotspots,
        "friction_candidates": friction_candidates,
        "friction_points": [d for _, d in friction_candidates[:5]],
        "recommendations": recs,
    }


__all__ = [
    "simulate_5lane_keys_playability",
]
