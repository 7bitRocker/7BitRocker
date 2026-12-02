"""
Virtual 5-Fret Guitarist & Bassist Biomechanics Simulator (`fret_keys_qa.guitar_sim`).

Models a 4-finger fretting hand (`1=Index` .. `4=Pinky`) across the 5-button
`G R Y B O` neck (`Box 0: GRYB`, `Box 1: RYBO`) + strumming/HOPO economy using
Viterbi Dynamic Programming, plus a sliding strum-fatigue model and a Phase-2
`evaluate_triad_candidate()` helper for safe Expert triad gating.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from charting_rules_and_profiles import (
    DIFFICULTY_REDUCTION_PROFILES,
    LEGAL_GUITAR_BASS_3NOTE_CHORDS,
    TICKS_16TH,
    TICKS_64TH,
    TICKS_8TH,
    TICKS_BAR_4_4,
    TICKS_QUARTER,
    get_guitar_sustain_gap_ticks,
    is_legal_5lane_chord,
)
from fret_keys_qa.midi_utils import (
    LANE_NAMES,
    decode_5lane_onsets,
    fmt_mmss,
)

# State = (box_anchor, tuple_of_(lane, finger))
FretState = tuple[int, tuple[tuple[int, int], ...]]


def _lanes_str(lanes: list[int] | tuple[int, ...], has_open: bool = False) -> str:
    if not lanes:
        return "OPEN" if has_open else "-"
    prefix = "OPEN+" if has_open else ""
    return prefix + "".join(LANE_NAMES[int(l)] for l in lanes if 0 <= int(l) <= 4)


def _candidate_fret_states(
    lanes: list[int] | tuple[int, ...],
    track_name: str,
    difficulty: str,
) -> tuple[list[FretState], bool]:
    """Generate legal `(box_anchor, finger_map)` states for an onset's lanes."""
    uniq = sorted({int(l) for l in lanes if 0 <= int(l) <= 4})
    is_illegal = not is_legal_5lane_chord(track_name, difficulty.upper(), uniq)

    if len(uniq) == 0:
        return [(0, ()), (1, ())], is_illegal

    if len(uniq) == 1:
        ln = uniq[0]
        states: list[FretState] = []
        if ln <= 3:
            states.append((0, ((ln, ln + 1),)))
        else:
            # Box 0 pinky stretch onto Orange
            states.append((0, ((4, 4),)))
        if ln >= 1:
            states.append((1, ((ln, ln),)))
        else:
            # Box 1 index stretch back onto Green
            states.append((1, ((0, 1),)))
        return states, is_illegal

    if len(uniq) == 2:
        a, b = uniq[0], uniq[1]
        states = []
        if b <= 3:
            states.append((0, ((a, a + 1), (b, b + 1))))
        if a >= 1:
            states.append((1, ((a, a), (b, b))))
        if a == 0 and b == 4:
            states.append((0, ((0, 1), (4, 4))))
            states.append((1, ((0, 1), (4, 4))))
        if not states:
            states.append((0, ((a, 1), (b, 4))))
        return states, is_illegal

    if len(uniq) == 3:
        a, b, c = uniq[0], uniq[1], uniq[2]
        states = []
        if c <= 3:
            states.append((0, ((a, a + 1), (b, b + 1), (c, c + 1))))
        if a >= 1:
            states.append((1, ((a, a), (b, b), (c, c))))
        if not states:
            # Illegal G+O 3-note chord fallback so DP stays total
            states.append((0, ((a, 1), (b, 2), (c, 4))))
            is_illegal = True
        return states, is_illegal

    # 4+ note chord (strictly illegal on 5-fret Guitar/Bass)
    fmap = tuple((ln, min(4, idx + 1)) for idx, ln in enumerate(uniq[:4]))
    return [(0, fmap)], True


def _fret_posture_cost(
    state: FretState,
    lanes: list[int] | tuple[int, ...],
    is_illegal: bool,
) -> float:
    """Unary posture cost for a `(box_anchor, finger_map)` state."""
    box, fmap = state
    cost = 0.0
    if is_illegal:
        cost += 25.0

    n = len(lanes)
    if n == 0:
        return cost
    if n == 1:
        ln = int(lanes[0])
        # Out-of-box stretch cost on single notes
        if (box == 0 and ln == 4) or (box == 1 and ln == 0):
            cost += 2.8
        elif box == 1:
            # Slight preference for home box 0 when equally comfortable
            cost += 0.08
        return cost

    if n == 2:
        span = int(lanes[-1]) - int(lanes[0])
        if span == 3:
            cost += 0.75  # 1-4 (GB, RO)
        elif span >= 4:
            cost += 2.20  # 1-5 (GO)
        if box == 1:
            cost += 0.08
        return cost

    # 3-note triad posture cost
    tup = (int(lanes[0]), int(lanes[1]), int(lanes[2]))
    if tup in ((0, 1, 2), (1, 2, 3), (2, 3, 4)):
        cost += 0.60
    elif tup in ((0, 1, 3), (1, 2, 4)):
        cost += 1.10  # 1-2-4 grip
    elif tup in ((0, 2, 3), (1, 3, 4)):
        cost += 1.35  # 1-3-4 ring-pinky grip
    else:
        cost += 4.0
    if box == 1:
        cost += 0.08
    return cost


def _fret_transition_cost(
    prev_state: FretState,
    cur_state: FretState,
    prev_lanes: list[int] | tuple[int, ...],
    cur_lanes: list[int] | tuple[int, ...],
    dt_ms: float,
    release_gap_ms: float,
    prev_is_sustain: bool,
    in_trill_or_trem: bool,
) -> float:
    """Ergonomic transition cost between consecutive fretting-hand states."""
    if prev_state == cur_state and list(prev_lanes) == list(cur_lanes):
        return 0.0

    prev_box, prev_fmap = prev_state
    cur_box, cur_fmap = cur_state
    dt_s = max(float(dt_ms), 25.0) / 1000.0
    cost = 0.0

    # Box anchor shift cost inversely scaled with time
    if prev_box != cur_box:
        cost += 1.4 * ((0.22 / max(dt_s, 0.04)) ** 1.6)

    # Per-finger physical travel speed across shared fingers
    prev_by_f = {f: l for l, f in prev_fmap}
    for l_c, f_c in cur_fmap:
        if f_c in prev_by_f:
            df = abs(int(l_c) - int(prev_by_f[f_c]))
            if df > 0:
                cost += 1.5 * ((float(df) / dt_s) / 14.0) ** 2

    # Single-note wide jump / teleport penalty
    if len(prev_lanes) == 1 and len(cur_lanes) == 1 and not in_trill_or_trem:
        dl = abs(int(cur_lanes[0]) - int(prev_lanes[0]))
        if dl >= 4 and dt_ms < 135.0:
            cost += 12.0
        elif dl >= 3 and dt_ms < 100.0:
            cost += 8.0

    # Chord-to-different-chord re-grip cost
    if len(prev_lanes) >= 2 and len(cur_lanes) >= 2 and list(prev_lanes) != list(cur_lanes):
        root_jump = abs(int(cur_lanes[0]) - int(prev_lanes[0]))
        c_prev = 0.5 * (int(prev_lanes[0]) + int(prev_lanes[-1]))
        c_cur = 0.5 * (int(cur_lanes[0]) + int(cur_lanes[-1]))
        cost += 0.6 * abs(c_cur - c_prev)
        if dt_ms < 145.0 and (prev_box != cur_box or root_jump >= 2 or (int(cur_lanes[-1]) - int(cur_lanes[0]) >= 4)):
            cost += 9.0
        if (len(prev_lanes) >= 3 or len(cur_lanes) >= 3) and dt_ms < 220.0:
            cost += 10.0

    # Sustain-release grip cramp
    if prev_is_sustain and release_gap_ms < 45.0:
        if prev_box != cur_box or (len(cur_lanes) >= 2 and list(cur_lanes) != list(prev_lanes)):
            cost += 8.0

    return cost


def evaluate_triad_candidate(
    prev_lanes: list[int] | tuple[int, ...] | None,
    next_lanes: list[int] | tuple[int, ...] | None,
    dt_prev_ms: float = 500.0,
    dt_next_ms: float = 500.0,
    candidate_triad: list[int] | tuple[int, ...] | None = None,
    preferred_root_lane: int | None = None,
    prev_is_sustain: bool = False,
    prev_release_gap_ms: float = 120.0,
) -> dict[str, Any]:
    """
    Phase-2 foundation helper: score a proposed Expert Guitar 3-note triad (or rank all
    7 legal RB3 triads) in its local `[prev -> triad -> next]` biomechanical context.
    """
    prev_l = sorted({int(x) for x in (prev_lanes or []) if 0 <= int(x) <= 4})
    next_l = sorted({int(x) for x in (next_lanes or []) if 0 <= int(x) <= 4})

    if candidate_triad is not None:
        cand_clean = tuple(sorted({int(x) for x in candidate_triad}))
        if len(cand_clean) != 3 or not is_legal_5lane_chord("PART GUITAR", "EXPERT", cand_clean):
            return {
                "ergonomic": False,
                "best_shape": cand_clean,
                "cost": 999.0,
                "flags": ["ILLC"],
                "ranked_shapes": [(cand_clean, 999.0)],
                "ranked_details": [{"shape": cand_clean, "cost": 999.0, "ergonomic": False, "flags": ["ILLC"]}],
            }
        candidates = (cand_clean,)
    else:
        candidates = LEGAL_GUITAR_BASS_3NOTE_CHORDS

    prev_states, _ = _candidate_fret_states(prev_l, "PART GUITAR", "Expert") if prev_l else ([(0, ())], False)
    next_states, _ = _candidate_fret_states(next_l, "PART GUITAR", "Expert") if next_l else ([(0, ())], False)

    ranked: list[tuple[tuple[int, int, int], float, list[str]]] = []
    for triad in candidates:
        tri_states, ill_tri = _candidate_fret_states(list(triad), "PART GUITAR", "Expert")
        best_tri_cost = 1e12
        best_pair_states: tuple[FretState, FretState, FretState] | None = None

        for st_t in tri_states:
            u_t = _fret_posture_cost(st_t, list(triad), ill_tri)
            if preferred_root_lane is not None and triad[0] != int(preferred_root_lane):
                u_t += 0.35 * abs(int(triad[0]) - int(preferred_root_lane))

            c_prev_min = 0.0
            best_p_st = prev_states[0]
            if prev_l:
                c_prev_min = 1e12
                for st_p in prev_states:
                    tc = _fret_transition_cost(
                        st_p, st_t, prev_l, list(triad),
                        dt_prev_ms, prev_release_gap_ms, prev_is_sustain, False,
                    )
                    if tc < c_prev_min:
                        c_prev_min = tc
                        best_p_st = st_p

            c_next_min = 0.0
            best_n_st = next_states[0]
            if next_l:
                c_next_min = 1e12
                for st_n in next_states:
                    tc = _fret_transition_cost(
                        st_t, st_n, list(triad), next_l,
                        dt_next_ms, dt_next_ms, False, False,
                    )
                    if tc < c_next_min:
                        c_next_min = tc
                        best_n_st = st_n

            tot = u_t + c_prev_min + c_next_min
            if tot < best_tri_cost:
                best_tri_cost = tot
                best_pair_states = (best_p_st, st_t, best_n_st)

        flags: list[str] = []
        if best_pair_states is not None:
            st_p, st_t, st_n = best_pair_states
            if prev_l and list(prev_l) != list(triad):
                if len(prev_l) >= 2 and dt_prev_ms < 220.0:
                    flags.append("TCHN")
                if len(prev_l) >= 2 and dt_prev_ms < 145.0 and (
                    st_p[0] != st_t[0] or abs(triad[0] - prev_l[0]) >= 2
                ):
                    flags.append("REGP")
                if prev_is_sustain and prev_release_gap_ms < 45.0 and (st_p[0] != st_t[0] or len(prev_l) >= 2):
                    flags.append("CRMP")
            if next_l and list(next_l) != list(triad):
                if len(next_l) >= 2 and dt_next_ms < 180.0:
                    if "TCHN" not in flags:
                        flags.append("TCHN")
                if len(next_l) >= 2 and dt_next_ms < 145.0 and (
                    st_t[0] != st_n[0] or abs(next_l[0] - triad[0]) >= 2
                ):
                    if "REGP" not in flags:
                        flags.append("REGP")

        ranked.append((triad, round(float(best_tri_cost), 4), flags))

    ranked.sort(key=lambda x: (len(x[2]) > 0, x[1], x[0]))
    best_shape, best_cost, best_flags = ranked[0]
    return {
        "ergonomic": len(best_flags) == 0,
        "best_shape": best_shape,
        "cost": best_cost,
        "flags": best_flags,
        "ranked_shapes": [(sh, sc) for sh, sc, _ in ranked],
        "ranked_details": [
            {
                "shape": sh,
                "cost": sc,
                "ergonomic": len(fl) == 0,
                "flags": fl,
            }
            for sh, sc, fl in ranked
        ],
    }


def _check_med_easy_fret_boxes(
    onsets: list[dict[str, Any]],
    difficulty: str,
) -> dict[int, list[str]]:
    """Verify Medium (4-fret) and Easy (3-fret) phrase hand-box limits."""
    diff_u = difficulty.upper()
    if diff_u not in ("MEDIUM", "EASY") or len(onsets) < 4:
        return {}

    prof = DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"][diff_u]
    rest_split = int(prof["min_rest_before_window_shift_ticks"])
    max_span = int(prof["active_fret_count"]) - 1

    color_totals: dict[int, int] = {}
    for o in onsets:
        for ln in o["lanes"]:
            color_totals[ln] = color_totals.get(ln, 0) + 1

    phrases: list[list[int]] = []
    for idx, o in enumerate(onsets):
        if not o["lanes"]:
            continue
        if not phrases or (int(o["tick"]) - int(onsets[phrases[-1][-1]]["tick"])) >= rest_split:
            phrases.append([idx])
        else:
            phrases[-1].append(idx)

    flagged_indices: dict[int, list[str]] = {}
    for p_idxs in phrases:
        if len(p_idxs) < 4:
            continue
        p_counts: dict[int, int] = {}
        for idx in p_idxs:
            for ln in onsets[idx]["lanes"]:
                p_counts[ln] = p_counts.get(ln, 0) + 1
        core_lanes = sorted(
            c for c, cnt in p_counts.items() if not (cnt == 1 and color_totals.get(c, 0) <= 2)
        )
        if len(core_lanes) >= 2 and (core_lanes[-1] - core_lanes[0]) > max_span:
            flagged_indices.setdefault(p_idxs[-1], []).append("MBOX")
    return flagged_indices


def simulate_guitar_playability(
    parsed_midi: dict[str, Any],
    difficulty: str = "Expert",
) -> dict[str, Any]:
    """
    Run the Virtual 5-Fret Guitarist / Bassist Biomechanics Simulator over `parsed_midi`.
    """
    diff_key = str(difficulty or "Expert").strip().capitalize()
    if diff_key not in ("Expert", "Hard", "Medium", "Easy"):
        diff_key = "Expert"
    track_name = str(parsed_midi.get("track_name", "PART GUITAR"))
    is_bass = "BASS" in track_name.upper()
    inst_key = "BASS" if is_bass else "GUITAR"
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi.get("ticks_per_measure", TICKS_BAR_4_4)))
    tick_to_sec = parsed_midi["tick_to_sec"]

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
            "guitar_flow_score": None,
            "flow_score": None,
            "fret_flow_score": None,
            "strum_fatigue_score": None,
            "rule_compliance_score": None,
            "flow_cell": f"N/A (no {track_name})",
            "onset_count": 0,
            "chord_count": 0,
            "triad_count": 0,
            "hopo_count": 0,
            "strum_count": 0,
            "illegal_chord_count": 0,
            "overlap_count": 0,
            "sustain_gap_count": 0,
            "illegal_marker_count": 0,
            "teleport_count": 0,
            "whiplash_count": 0,
            "regrip_count": 0,
            "triad_chain_count": 0,
            "sustain_cramp_count": 0,
            "hopo_break_count": 0,
            "chord_strum_spam_count": 0,
            "box_violation_count": 0,
            "strum_fatigue_bars": [],
            "peak_strum_fatigue": 0.0,
            "per_onset_fingering": [],
            "bar_hotspots": [],
            "friction_candidates": [],
            "friction_points": [],
            "recommendations": [],
        }

    # Viterbi DP over (box_anchor, finger_map) states
    cand_lists: list[list[FretState]] = []
    illegal_chord_mask: list[bool] = []
    dp_costs: list[np.ndarray] = []
    back_ptrs: list[np.ndarray] = []

    med_bpm_cap = float(DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"]["MEDIUM"]["retain_hard_chords_below_bpm"])

    for i, o in enumerate(onsets):
        lanes = o["lanes"]
        cands, ill_c = _candidate_fret_states(lanes, track_name, diff_key)
        if o["has_open"] and len(lanes) > 0:
            ill_c = True
        if diff_key == "Medium" and len(lanes) > 1 and float(o["bpm"]) >= med_bpm_cap:
            ill_c = True
        cand_lists.append(cands)
        illegal_chord_mask.append(ill_c)

        if i == 0:
            dp_costs.append(np.array([_fret_posture_cost(st, lanes, ill_c) for st in cands], dtype=np.float64))
            back_ptrs.append(np.full(len(cands), -1, dtype=np.int32))
        else:
            o_prev = onsets[i - 1]
            dt_ms = max(1.0, (float(o["sec"]) - float(o_prev["sec"])) * 1000.0)
            rel_gap_ms = max(0.0, (float(o["sec"]) - float(o_prev["end_sec"])) * 1000.0)
            in_tt = bool(o["in_trill"] or o_prev["in_trill"] or o["in_tremolo"] or o_prev["in_tremolo"])
            prev_dp = dp_costs[-1]
            prev_cands = cand_lists[-2]

            cur_dp = np.full(len(cands), 1e12, dtype=np.float64)
            cur_bp = np.zeros(len(cands), dtype=np.int32)
            for j, st_cur in enumerate(cands):
                u_c = _fret_posture_cost(st_cur, lanes, ill_c)
                best_v = 1e12
                best_p = 0
                for k_p, st_prev in enumerate(prev_cands):
                    tc = _fret_transition_cost(
                        st_prev,
                        st_cur,
                        o_prev["lanes"],
                        lanes,
                        dt_ms,
                        rel_gap_ms,
                        bool(o_prev["is_sustain"]),
                        in_tt,
                    )
                    tot = float(prev_dp[k_p]) + tc + u_c
                    if tot < best_v:
                        best_v = tot
                        best_p = k_p
                cur_dp[j] = best_v
                cur_bp[j] = best_p
            dp_costs.append(cur_dp)
            back_ptrs.append(cur_bp)

    # Backtrack optimal fret assignments
    chosen_states: list[FretState] = [cand_lists[-1][0]] * len(onsets)
    pos = int(np.argmin(dp_costs[-1]))
    for i in range(len(onsets) - 1, -1, -1):
        chosen_states[i] = cand_lists[i][pos]
        pos = int(back_ptrs[i][pos]) if i > 0 else -1

    # Map track-level illegal marker ticks & low velocity ticks
    illegal_marker_by_tick: dict[int, int] = {}
    for t_im, _, _ in parsed_midi.get("illegal_markers", []):
        illegal_marker_by_tick[int(t_im)] = illegal_marker_by_tick.get(int(t_im), 0) + 1
    low_vel_ticks = {int(t_v) for t_v, p_v, _ in parsed_midi.get("low_velocity_events", []) if 60 <= p_v <= 104}
    mbox_flags = _check_med_easy_fret_boxes(onsets, diff_key)

    per_onset_fingering: list[dict[str, Any]] = []
    bar_flags: dict[int, dict[str, Any]] = {}

    illegal_chord_count = 0
    overlap_count = 0
    sustain_gap_count = 0
    illegal_marker_count = 0
    teleport_count = 0
    whiplash_count = 0
    regrip_count = 0
    triad_chain_count = 0
    sustain_cramp_count = 0
    hopo_break_count = 0
    chord_strum_spam_count = 0
    box_violation_count = 0
    hopo_count = 0
    strum_count = 0
    chord_count = 0
    triad_count = 0

    strum_fatigue = 0.0
    peak_strum_fatigue = 0.0
    prev_strum_sec: float | None = None
    strum_fatigue_bars_set: set[int] = set()

    for i, o in enumerate(onsets):
        t0 = int(o["tick"])
        b_num = int(o["bar"])
        lanes = o["lanes"]
        st_cur = chosen_states[i]
        box_cur, fmap_cur = st_cur
        flags: list[str] = []

        if len(lanes) >= 2:
            chord_count += 1
        if len(lanes) >= 3:
            triad_count += 1

        # Determine HOPO vs Strum mode
        if i == 0:
            strum_mode = "S"
        else:
            o_prev = onsets[i - 1]
            dt_ticks = t0 - int(o_prev["tick"])
            is_open_pair = o["has_open"] and o_prev["has_open"] and not lanes and not o_prev["lanes"]
            same_lanes = (lanes == o_prev["lanes"]) and not is_open_pair
            if is_open_pair:
                strum_mode = "H" if o["force_hopo"] else "S"
            elif o["force_strum"]:
                strum_mode = "S"
            elif o["force_hopo"] and not same_lanes:
                strum_mode = "H"
            elif (
                len(lanes) == 1
                and len(o_prev["lanes"]) == 1
                and not same_lanes
                and 0 < dt_ticks <= 170
            ):
                strum_mode = "H"
            else:
                strum_mode = "S"

        if strum_mode == "H":
            hopo_count += 1
        else:
            strum_count += 1

        # Rule checks
        if illegal_chord_mask[i]:
            flags.append("ILLC")
            illegal_chord_count += 1

        mark_cnt = illegal_marker_by_tick.get(t0, 0)
        bad_dur = o["chord_dur_mismatch"] or any(
            d < TICKS_64TH or (TICKS_16TH < d <= TICKS_8TH) for d in o["durs"]
        )
        if mark_cnt > 0 or t0 in low_vel_ticks or bad_dur:
            flags.append("ILLM")
            illegal_marker_count += mark_cnt + (1 if (t0 in low_vel_ticks or bad_dur) else 0)

        if i in mbox_flags:
            flags.append("MBOX")
            box_violation_count += 1

        if i > 0:
            o_prev = onsets[i - 1]
            st_prev = chosen_states[i - 1]
            dt_ticks = t0 - int(o_prev["tick"])
            dt_ms = max(1.0, (float(o["sec"]) - float(o_prev["sec"])) * 1000.0)
            rel_gap_ms = max(0.0, (float(o["sec"]) - float(o_prev["end_sec"])) * 1000.0)
            in_tt = bool(o["in_trill"] or o_prev["in_trill"] or o["in_tremolo"] or o_prev["in_tremolo"])

            # Overlap & CAT sustain gap checks on previous onset
            if int(o_prev["end_tick"]) > t0:
                flags.append("OVLP")
                overlap_count += 1
            elif o_prev["is_sustain"]:
                req_gap = get_guitar_sustain_gap_ticks(float(o_prev["bpm"]), diff_key.upper(), inst_key)
                if int(o_prev["end_tick"]) > (t0 - req_gap):
                    flags.append("SGAP")
                    sustain_gap_count += 1

            # Consecutive Open Note HOPO on Bass
            if (
                is_bass
                and o["has_open"]
                and not lanes
                and o_prev["has_open"]
                and not o_prev["lanes"]
                and o["force_hopo"]
            ):
                flags.append("HBRK")
                hopo_break_count += 1

            # Fast Force Strum breaking natural multi-lane HOPO
            if (
                o["force_strum"]
                and len(lanes) == 1
                and len(o_prev["lanes"]) == 1
                and abs(lanes[0] - o_prev["lanes"][0]) >= 2
                and dt_ticks <= TICKS_16TH
                and dt_ms < 105.0
            ):
                if "HBRK" not in flags:
                    flags.append("HBRK")
                    hopo_break_count += 1

            # Single-note wide teleport
            if len(lanes) == 1 and len(o_prev["lanes"]) == 1 and not in_tt:
                dl = abs(lanes[0] - o_prev["lanes"][0])
                if (dl >= 4 and dt_ms < 135.0) or (dl >= 3 and dt_ms < 100.0):
                    flags.append("TELE")
                    teleport_count += 1

            # Rapid chord-to-different-chord re-grip
            if len(lanes) >= 2 and len(o_prev["lanes"]) >= 2 and lanes != o_prev["lanes"]:
                root_jump = abs(lanes[0] - o_prev["lanes"][0])
                if dt_ms < 145.0 and (
                    st_prev[0] != box_cur
                    or root_jump >= 2
                    or (lanes[-1] - lanes[0] >= 4)
                    or (o_prev["lanes"][-1] - o_prev["lanes"][0] >= 4)
                ):
                    flags.append("REGP")
                    regrip_count += 1
                if (len(lanes) >= 3 or len(o_prev["lanes"]) >= 3) and dt_ms < 220.0:
                    flags.append("TCHN")
                    triad_chain_count += 1

            # Rapid chord strum spam outside tremolo
            if (
                len(lanes) >= 2
                and len(o_prev["lanes"]) >= 2
                and dt_ms < 90.0
                and not o["in_tremolo"]
            ):
                flags.append("CSTR")
                chord_strum_spam_count += 1

            # Sustain-release grip cramp
            if o_prev["is_sustain"] and rel_gap_ms < 45.0:
                if st_prev[0] != box_cur or (len(lanes) >= 2 and lanes != o_prev["lanes"]):
                    flags.append("CRMP")
                    sustain_cramp_count += 1

        # 3-note A -> B -> A anchor whiplash check
        if 0 < i < (len(onsets) - 1):
            o_prev = onsets[i - 1]
            o_next = onsets[i + 1]
            if (
                len(lanes) == 1
                and len(o_prev["lanes"]) == 1
                and len(o_next["lanes"]) == 1
                and o_prev["lanes"] == o_next["lanes"]
                and abs(lanes[0] - o_prev["lanes"][0]) >= 4
            ):
                dt_in = (float(o["sec"]) - float(o_prev["sec"])) * 1000.0
                dt_out = (float(o_next["sec"]) - float(o["sec"])) * 1000.0
                if dt_in < 135.0 and dt_out < 135.0:
                    flags.append("WHIP")
                    whiplash_count += 1

        # Strum-hand sliding impulse/recovery fatigue model
        if strum_mode == "S" and not o["in_tremolo"]:
            cur_s = float(o["sec"])
            if prev_strum_sec is None:
                strum_fatigue = 1.0
            else:
                dt_s = max(0.01, cur_s - prev_strum_sec)
                dt_sms = dt_s * 1000.0
                imp = 1.0 if len(lanes) <= 1 else 1.25
                strum_fatigue = strum_fatigue * math.exp(-dt_s / 1.4) + imp + max(0.0, (140.0 - dt_sms) / 55.0)
            prev_strum_sec = cur_s
            if strum_fatigue > peak_strum_fatigue:
                peak_strum_fatigue = strum_fatigue
            if strum_fatigue >= 14.0:
                strum_fatigue_bars_set.add(b_num)
                if "SFAT" not in flags:
                    flags.append("SFAT")

        if flags:
            bf = bar_flags.setdefault(b_num, {"sec": float(o["sec"]), "counts": {}, "total_hits": 0})
            for fl in flags:
                bf["counts"][fl] = bf["counts"].get(fl, 0) + 1
                bf["total_hits"] += 1

        fingers_tup = tuple(f for _, f in fmap_cur)
        per_onset_fingering.append(
            {
                **o,
                "box_anchor": int(box_cur),
                "fingers": fingers_tup,
                "finger_str": "".join(str(f) for f in fingers_tup) if fingers_tup else "-",
                "lanes_str": _lanes_str(lanes, has_open=bool(o["has_open"])),
                "strum_mode": strum_mode,
                "flags": flags,
            }
        )

    # Extra illegal markers not attached to an onset tick
    onset_ticks_set = {int(o["tick"]) for o in onsets}
    extra_illegal_markers = sum(
        1 for t_im, _, _ in parsed_midi.get("illegal_markers", []) if int(t_im) not in onset_ticks_set
    )
    illegal_marker_count += extra_illegal_markers

    n_ons = max(1, len(onsets))
    tele_rate = float(teleport_count + whiplash_count) / float(n_ons)
    regrip_rate = float(regrip_count + triad_chain_count + sustain_cramp_count) / float(n_ons)
    hbrk_rate = float(hopo_break_count) / float(n_ons)
    illc_rate = float(illegal_chord_count) / float(n_ons)

    fret_flow_score = float(
        np.clip(
            100.0 - 240.0 * tele_rate - 180.0 * regrip_rate - 120.0 * hbrk_rate - 80.0 * illc_rate,
            40.0,
            100.0,
        )
    )
    strum_fatigue_bars = sorted(strum_fatigue_bars_set)
    strum_fatigue_score = float(
        np.clip(
            100.0 - 2.5 * float(len(strum_fatigue_bars)) - 2.0 * float(chord_strum_spam_count),
            40.0,
            100.0,
        )
    )
    rule_pen = (
        15.0 * float(illegal_chord_count)
        + 8.0 * float(overlap_count)
        + 6.0 * float(illegal_marker_count)
        + 5.0 * float(box_violation_count)
        + 2.5 * float(sustain_gap_count)
    )
    rule_compliance_score = float(np.clip(100.0 - rule_pen, 0.0, 100.0))

    flow_score = round(
        float(np.clip(0.50 * fret_flow_score + 0.25 * strum_fatigue_score + 0.25 * rule_compliance_score, 0.0, 100.0)),
        2,
    )
    flow_cell = (
        f"{flow_score:.1f}% (Fret: {fret_flow_score:.0f}% | "
        f"Strum: {strum_fatigue_score:.0f}% | Rules: {rule_compliance_score:.0f}%)"
    )

    # Aggregate 4-bar hotspots
    win_scores: dict[int, dict[str, Any]] = {}
    weights = {
        "ILLC": 10.0,
        "OVLP": 8.0,
        "MBOX": 6.5,
        "ILLM": 6.0,
        "TCHN": 5.0,
        "WHIP": 5.0,
        "REGP": 4.5,
        "TELE": 4.5,
        "CRMP": 4.0,
        "HBRK": 3.5,
        "SGAP": 3.0,
        "CSTR": 3.0,
        "SFAT": 2.5,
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
                f"[Bar {hs['bar_start']}-{hs['bar_end']} | {fmt_mmss(hs['sec'])} | {track_name} ({diff_key})] Playability friction ({c_desc})",
            )
        )

    recs: list[str] = []
    if illegal_chord_count > 0:
        recs.append(f"Fix {illegal_chord_count} illegal chord(s) on {track_name} ({diff_key})")
    if overlap_count > 0 or sustain_gap_count > 0:
        recs.append(f"Enforce zero overlaps and CAT sustain release gaps on {track_name}")
    if teleport_count + whiplash_count >= 2:
        recs.append(f"Smooth fast wide G<->O leaps/whiplash on {track_name}")
    if regrip_count + triad_chain_count >= 2:
        recs.append(f"Simplify rapid chord re-grips / fast triad chains on {track_name}")
    if len(strum_fatigue_bars) >= 2:
        recs.append(f"Ease sustained alt-strum fatigue ({len(strum_fatigue_bars)} hot bar(s)) on {track_name}")

    return {
        "status": "ok",
        "track_name": track_name,
        "difficulty": diff_key,
        "guitar_flow_score": flow_score,
        "flow_score": flow_score,
        "fret_flow_score": round(fret_flow_score, 2),
        "strum_fatigue_score": round(strum_fatigue_score, 2),
        "rule_compliance_score": round(rule_compliance_score, 2),
        "flow_cell": flow_cell,
        "onset_count": len(onsets),
        "chord_count": chord_count,
        "triad_count": triad_count,
        "hopo_count": hopo_count,
        "strum_count": strum_count,
        "illegal_chord_count": illegal_chord_count,
        "overlap_count": overlap_count,
        "sustain_gap_count": sustain_gap_count,
        "illegal_marker_count": illegal_marker_count,
        "teleport_count": teleport_count,
        "whiplash_count": whiplash_count,
        "regrip_count": regrip_count,
        "triad_chain_count": triad_chain_count,
        "sustain_cramp_count": sustain_cramp_count,
        "hopo_break_count": hopo_break_count,
        "chord_strum_spam_count": chord_strum_spam_count,
        "box_violation_count": box_violation_count,
        "strum_fatigue_bars": strum_fatigue_bars,
        "peak_strum_fatigue": round(peak_strum_fatigue, 2),
        "per_onset_fingering": per_onset_fingering,
        "bar_hotspots": bar_hotspots,
        "friction_candidates": friction_candidates,
        "friction_points": [d for _, d in friction_candidates[:5]],
        "recommendations": recs,
    }


__all__ = [
    "evaluate_triad_candidate",
    "simulate_guitar_playability",
]
