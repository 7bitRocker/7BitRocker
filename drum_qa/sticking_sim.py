"""
Virtual Drummer 3-Limb & Pro-Drums Sticking Simulator (`drum_qa.sticking_sim`).

Models a right-handed drummer over the 7-zone RB3 Pro Drums layout (`Snare`,
`Y/B/G Toms`, `Y/B/G Cymbals`) plus the right-foot Kick pedal using Viterbi DP
over `(action, lh_zone, rh_zone)` states.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from charting_rules_and_profiles import TICKS_16TH, TICKS_BAR_4_4, TICKS_QUARTER
from drum_qa.midi_utils import (
    ALL_HAND_ZONES,
    ZONE_COLOR_LANE,
    ZONE_COORDS,
    ZONE_CRASH_G,
    ZONE_HAT_Y,
    ZONE_IS_CYMBAL,
    ZONE_LABELS,
    ZONE_RIDE_B,
    ZONE_SNARE,
    ZONE_TOM_B,
    ZONE_TOM_G,
    ZONE_TOM_Y,
)

TOM_ZONES = {ZONE_TOM_Y, ZONE_TOM_B, ZONE_TOM_G}


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(float(sec))))
    return f"{s // 60:02d}:{s % 60:02d}"


def _zone_dist(za: int, zb: int) -> tuple[float, float]:
    """Return `(dx, dy)` physical separation between two drum zones."""
    xa, ya = ZONE_COORDS[za]
    xb, yb = ZONE_COORDS[zb]
    return abs(xb - xa), abs(yb - ya)


def _posture_cost(action: str, lh_z: int, rh_z: int) -> float:
    """Unary ergonomic posture cost for `(action, lh_zone, rh_zone)` on a right-handed kit."""
    x_l, _ = ZONE_COORDS[lh_z]
    x_r, _ = ZONE_COORDS[rh_z]
    cost = 0.0

    # Natural home posture: LH near Snare, RH near Hi-Hat/Ride/Crash
    if lh_z == ZONE_SNARE:
        cost -= 0.25
    elif lh_z in (ZONE_HAT_Y, ZONE_RIDE_B, ZONE_CRASH_G):
        cost += 0.35

    if rh_z in (ZONE_HAT_Y, ZONE_RIDE_B, ZONE_CRASH_G):
        cost -= 0.25
    elif rh_z == ZONE_SNARE:
        cost += 0.35

    # True arm crossover: Left hand strictly right of Right hand
    if x_l > x_r + 0.25:
        cost += 18.0
    elif lh_z == ZONE_HAT_Y and rh_z == ZONE_SNARE:
        # Un-idiomatic reverse cross (LH on hat, RH on snare)
        cost += 6.0

    return cost


def _transition_cost(
    prev_state: tuple[str, int, int],
    cur_state: tuple[str, int, int],
    dt_ms: float,
    in_roll: bool,
) -> float:
    """Ergonomic transition cost between consecutive hand states."""
    prev_act, prev_lh, prev_rh = prev_state
    cur_act, cur_lh, cur_rh = cur_state

    # Non-striking hand stays anchored during fast grooves, but can return/reset across >= 350 ms rests
    idle_reposition_cost = 0.0
    if cur_act == "L" and cur_rh != prev_rh:
        if dt_ms < 350.0:
            return 1e9
        dx_idle, _ = _zone_dist(prev_rh, cur_rh)
        idle_reposition_cost += 0.4 * dx_idle
    if cur_act == "R" and cur_lh != prev_lh:
        if dt_ms < 350.0:
            return 1e9
        dx_idle, _ = _zone_dist(prev_lh, cur_lh)
        idle_reposition_cost += 0.4 * dx_idle

    dt_s = max(float(dt_ms), 25.0) / 1000.0
    cost = idle_reposition_cost

    if cur_act in ("L", "B"):
        dx_l, dy_l = _zone_dist(prev_lh, cur_lh)
        if dx_l > 0.0:
            cost += 1.8 * ((dx_l / dt_s) / 14.0) ** 2
        if ZONE_COLOR_LANE[prev_lh] == ZONE_COLOR_LANE[cur_lh] and dy_l >= 0.9 and dt_ms < 120.0:
            cost += 12.0
        if dx_l >= 2.0 and dt_ms < 130.0:
            cost += 14.0

    if cur_act in ("R", "B"):
        dx_r, dy_r = _zone_dist(prev_rh, cur_rh)
        if dx_r > 0.0:
            cost += 1.8 * ((dx_r / dt_s) / 14.0) ** 2
        if ZONE_COLOR_LANE[prev_rh] == ZONE_COLOR_LANE[cur_rh] and dy_r >= 0.9 and dt_ms < 120.0:
            cost += 12.0
        if dx_r >= 2.0 and dt_ms < 130.0:
            cost += 14.0

    # Same-hand fast double-stroke penalty outside roll lanes
    if not in_roll and dt_ms < 105.0:
        same_l = (cur_act in ("L", "B")) and (prev_act in ("L", "B"))
        same_r = (cur_act in ("R", "B")) and (prev_act in ("R", "B"))
        if same_l:
            dx_l, dy_l = _zone_dist(prev_lh, cur_lh)
            cost += 5.0 if (dx_l == 0.0 and dy_l == 0.0) else 11.0
        if same_r:
            dx_r, dy_r = _zone_dist(prev_rh, cur_rh)
            cost += 5.0 if (dx_r == 0.0 and dy_r == 0.0) else 11.0

    return cost


def _candidate_states_for_zones(hand_zones: list[int]) -> tuple[list[tuple[str, int, int]], bool]:
    """Generate `(action, lh_zone, rh_zone)` candidate states for an onset's hand zones."""
    illegal_3hand = len(hand_zones) >= 3
    if len(hand_zones) == 1:
        z = hand_zones[0]
        states: list[tuple[str, int, int]] = []
        for rh in ALL_HAND_ZONES:
            states.append(("L", z, rh))
        for lh in ALL_HAND_ZONES:
            states.append(("R", lh, z))
        return states, illegal_3hand
    z1, z2 = hand_zones[0], hand_zones[-1]
    return [("B", z1, z2), ("B", z2, z1)], illegal_3hand


def _detect_pad_micro_stutters(
    pro_onsets: list[dict[str, Any]],
) -> set[tuple[int, int]]:
    """
    Detect isolated `65..110 ms` same-pad micro-stutters on Snare and Pro Toms (`S, Yt, Bt, Gt`),
    excluding roll lanes and multi-pad 16th-note fills. Returns `{(tick, zone)}`.
    """
    pad_zones = (ZONE_SNARE, ZONE_TOM_Y, ZONE_TOM_B, ZONE_TOM_G)
    all_hand_ticks = [int(o["tick"]) for o in pro_onsets if o["hand_zones"]]
    stutters: set[tuple[int, int]] = set()

    for pz in pad_zones:
        hits = [o for o in pro_onsets if pz in o["hand_zones"]]
        if len(hits) < 2:
            continue
        i = 0
        while i < len(hits) - 1:
            o1 = hits[i]
            o2 = hits[i + 1]
            if o1["in_roll"] or o2["in_roll"]:
                i += 1
                continue
            dt_ms = (float(o2["sec"]) - float(o1["sec"])) * 1000.0
            if 65.0 <= dt_ms <= 110.0:
                dt_prev = (float(o1["sec"]) - float(hits[i - 1]["sec"])) * 1000.0 if i > 0 else 9999.0
                dt_next = (float(hits[i + 2]["sec"]) - float(o2["sec"])) * 1000.0 if (i + 2) < len(hits) else 9999.0
                t1 = int(o1["tick"])
                t2 = int(o2["tick"])
                dt_ticks = max(1, t2 - t1)
                nearby = [th for th in all_hand_ticks if (t1 - 2 * dt_ticks) <= th <= (t2 + 2 * dt_ticks)]
                is_fill = False
                if len(nearby) >= 4:
                    gaps = [nearby[k + 1] - nearby[k] for k in range(len(nearby) - 1)]
                    if sum(1 for g in gaps if g <= TICKS_16TH) >= 3:
                        is_fill = True
                if (not is_fill) and dt_prev >= 2.5 * dt_ms and dt_next >= 2.5 * dt_ms:
                    stutters.add((t2, pz))
                    i += 2
                    continue
            i += 1
    return stutters


def _detect_unflipped_disco_bars(
    parsed_midi: dict[str, Any],
    pro_onsets: list[dict[str, Any]],
) -> list[int]:
    """
    Detect contiguous >= 2-bar spans of sustained 16th-note Hi-Hat grooves at >= 110 BPM
    that lack `[mix 3 drums0d]` Disco Flip wrapping.
    """
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi.get("ticks_per_measure", TICKS_BAR_4_4)))
    disco_spans = parsed_midi.get("disco_flip_spans", [])
    bar_stats: dict[int, dict[str, Any]] = {}

    for o in pro_onsets:
        t0 = int(o["tick"])
        if any(s0 <= t0 < s1 for s0, s1 in disco_spans):
            continue
        b = int(o["bar"])
        st = bar_stats.setdefault(
            b,
            {"hat": 0, "hat_off16": 0, "snare": 0, "toms": 0, "crash": 0, "bpms": []},
        )
        st["bpms"].append(float(o["bpm"]))
        for z in o["hand_zones"]:
            if z == ZONE_HAT_Y:
                st["hat"] += 1
                if (t0 % (TICKS_QUARTER // 2)) != 0:
                    st["hat_off16"] += 1
            elif z == ZONE_SNARE:
                st["snare"] += 1
            elif z in TOM_ZONES:
                st["toms"] += 1
            elif z == ZONE_CRASH_G:
                st["crash"] += 1

    qual = sorted(
        b
        for b, st in bar_stats.items()
        if st["hat"] >= 10
        and st["hat_off16"] >= 4
        and st["snare"] >= 2
        and st["toms"] == 0
        and st["crash"] <= 1
        and (float(np.median(st["bpms"])) if st["bpms"] else 120.0) >= 110.0
    )
    if not qual:
        return []

    unflipped: list[int] = []
    run: list[int] = [qual[0]]
    for b in qual[1:]:
        if b == run[-1] + 1:
            run.append(b)
        else:
            if len(run) >= 2:
                unflipped.extend(run)
            run = [b]
    if len(run) >= 2:
        unflipped.extend(run)
    return unflipped


def simulate_drum_sticking(parsed_midi: dict[str, Any]) -> dict[str, Any]:
    """
    Run the 3-limb Virtual Drummer Sticking & Foot-Fatigue Simulator over `parsed_midi`.
    """
    pro_onsets: list[dict[str, Any]] = parsed_midi.get("pro_onsets_expert", [])
    track_name = str(parsed_midi.get("track_name", "PART DRUMS"))
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi.get("ticks_per_measure", TICKS_BAR_4_4)))

    if not pro_onsets:
        return {
            "status": "no_drums",
            "sticking_flow_score": 100.0,
            "foot_fatigue_score": 100.0,
            "hand_onsets": 0,
            "kick_onsets": 0,
            "crossover_count": 0,
            "cym_tom_whip_count": 0,
            "teleport_count": 0,
            "micro_stutter_count": 0,
            "fast_same_hand_count": 0,
            "illegal_3hand_count": 0,
            "awkward_fill_exits": 0,
            "unflipped_disco_bars": [],
            "kick_burst_count": 0,
            "peak_foot_fatigue": 0.0,
            "fatigue_hot_bars": [],
            "per_onset_sticking": [],
            "bar_hotspots": [],
            "friction_candidates": [],
        }

    hand_indices = [idx for idx, o in enumerate(pro_onsets) if len(o["hand_zones"]) > 0]
    chosen_states: dict[int, tuple[str, int, int]] = {}
    illegal_3hand_indices: set[int] = set()

    if hand_indices:
        # Forward Viterbi DP over hand onsets
        cand_lists: list[list[tuple[str, int, int]]] = []
        dp_costs: list[np.ndarray] = []
        back_ptrs: list[np.ndarray] = []

        first_o = pro_onsets[hand_indices[0]]
        c0, ill0 = _candidate_states_for_zones(first_o["hand_zones"])
        if ill0:
            illegal_3hand_indices.add(hand_indices[0])
        cand_lists.append(c0)
        dp_costs.append(np.array([_posture_cost(*st) for st in c0], dtype=np.float64))
        back_ptrs.append(np.full(len(c0), -1, dtype=np.int32))

        for k in range(1, len(hand_indices)):
            o_idx = hand_indices[k]
            prev_idx = hand_indices[k - 1]
            o_cur = pro_onsets[o_idx]
            o_prev = pro_onsets[prev_idx]
            dt_ms = max(1.0, (float(o_cur["sec"]) - float(o_prev["sec"])) * 1000.0)
            in_roll = bool(o_cur["in_roll"] or o_prev["in_roll"])

            c_cur, ill_cur = _candidate_states_for_zones(o_cur["hand_zones"])
            if ill_cur:
                illegal_3hand_indices.add(o_idx)
            c_prev = cand_lists[-1]
            prev_dp = dp_costs[-1]

            cur_dp = np.full(len(c_cur), 1e12, dtype=np.float64)
            cur_bp = np.zeros(len(c_cur), dtype=np.int32)

            for j, st_cur in enumerate(c_cur):
                u_cost = _posture_cost(*st_cur)
                best_val = 1e12
                best_i = 0
                for i, st_prev in enumerate(c_prev):
                    tot = float(prev_dp[i]) + _transition_cost(st_prev, st_cur, dt_ms, in_roll) + u_cost
                    if tot < best_val:
                        best_val = tot
                        best_i = i
                cur_dp[j] = best_val
                cur_bp[j] = best_i

            cand_lists.append(c_cur)
            dp_costs.append(cur_dp)
            back_ptrs.append(cur_bp)

        # Backtrack optimal sticking
        best_last = int(np.argmin(dp_costs[-1]))
        pos = best_last
        for k in range(len(hand_indices) - 1, -1, -1):
            chosen_states[hand_indices[k]] = cand_lists[k][pos]
            pos = int(back_ptrs[k][pos])

    stutter_set = _detect_pad_micro_stutters(pro_onsets)

    # Annotate per-onset sticking & ergonomic flags
    per_onset_sticking: list[dict[str, Any]] = []
    crossover_count = 0
    cym_tom_whip_count = 0
    teleport_count = 0
    micro_stutter_count = 0
    fast_same_hand_count = 0

    bar_flags: dict[int, dict[str, Any]] = {}
    prev_hand_pos: int | None = None
    prev_hand_state: tuple[str, int, int] | None = None

    for idx, o in enumerate(pro_onsets):
        t0 = int(o["tick"])
        b_num = int(o["bar"])
        hz = o["hand_zones"]
        flags: list[str] = []
        stick_lbl = "K" if o["has_kick"] and not hz else "-"

        if idx in chosen_states:
            act, lh_z, rh_z = chosen_states[idx]
            stick_lbl = act
            x_l, _ = ZONE_COORDS[lh_z]
            x_r, _ = ZONE_COORDS[rh_z]

            if idx in illegal_3hand_indices:
                flags.append("3HND")

            # Check true arm crossover (simultaneous 2-hand hit or opposite-hand strike within <= 240 ms)
            both_active_near = act == "B"
            if (
                not both_active_near
                and prev_hand_pos is not None
                and prev_hand_state is not None
                and prev_hand_state[0] != act
            ):
                dt_near_ms = (float(o["sec"]) - float(pro_onsets[prev_hand_pos]["sec"])) * 1000.0
                if dt_near_ms <= 240.0:
                    both_active_near = True
            if both_active_near and x_l > x_r + 0.25:
                flags.append("XOVR")
                crossover_count += 1

            # Check micro-stutters on Snare & Toms
            if any((t0, z) in stutter_set for z in hz):
                flags.append("STUT")
                micro_stutter_count += 1

            # Check transition faults vs previous hand onset
            if prev_hand_state is not None and prev_hand_pos is not None:
                o_prev = pro_onsets[prev_hand_pos]
                dt_ms = max(1.0, (float(o["sec"]) - float(o_prev["sec"])) * 1000.0)
                prev_act, prev_lh, prev_rh = prev_hand_state
                in_roll = bool(o["in_roll"] or o_prev["in_roll"])

                if act in ("L", "B"):
                    dx_l, dy_l = _zone_dist(prev_lh, lh_z)
                    if ZONE_COLOR_LANE[prev_lh] == ZONE_COLOR_LANE[lh_z] and dy_l >= 0.9 and dt_ms < 120.0:
                        flags.append("WHIP")
                        cym_tom_whip_count += 1
                    elif dx_l >= 2.0 and dt_ms < 130.0:
                        flags.append("TELE")
                        teleport_count += 1

                if act in ("R", "B"):
                    dx_r, dy_r = _zone_dist(prev_rh, rh_z)
                    if ZONE_COLOR_LANE[prev_rh] == ZONE_COLOR_LANE[rh_z] and dy_r >= 0.9 and dt_ms < 120.0:
                        if "WHIP" not in flags:
                            flags.append("WHIP")
                            cym_tom_whip_count += 1
                    elif dx_r >= 2.0 and dt_ms < 130.0:
                        if "TELE" not in flags:
                            flags.append("TELE")
                            teleport_count += 1

                if not in_roll and dt_ms < 95.0:
                    same_l = (act in ("L", "B")) and (prev_act in ("L", "B"))
                    same_r = (act in ("R", "B")) and (prev_act in ("R", "B"))
                    if same_l or same_r:
                        flags.append("FSH")
                        fast_same_hand_count += 1

            prev_hand_pos = idx
            prev_hand_state = (act, lh_z, rh_z)
        else:
            act, lh_z, rh_z = ("-", -1, -1)

        if flags:
            bf = bar_flags.setdefault(
                b_num,
                {"sec": float(o["sec"]), "counts": {}, "total_hits": 0},
            )
            for fl in flags:
                bf["counts"][fl] = bf["counts"].get(fl, 0) + 1
                bf["total_hits"] += 1

        per_onset_sticking.append(
            {
                **o,
                "sticking": stick_lbl,
                "lh_zone": lh_z,
                "rh_zone": rh_z,
                "flags": flags,
            }
        )

    # Post-fill Floor Tom (`Tom_G`) exit check
    awkward_fill_exits = 0
    for k in range(1, len(hand_indices) - 1):
        i_prev = hand_indices[k - 1]
        i_cur = hand_indices[k]
        i_nxt = hand_indices[k + 1]
        o_p = pro_onsets[i_prev]
        o_c = pro_onsets[i_cur]
        o_n = pro_onsets[i_nxt]
        if (
            ZONE_TOM_G in o_c["hand_zones"]
            and any(z in TOM_ZONES for z in o_p["hand_zones"])
            and (int(o_c["tick"]) - int(o_p["tick"])) <= TICKS_QUARTER
            and 0 < (int(o_n["tick"]) - int(o_c["tick"])) <= TICKS_QUARTER
            and (int(o_n["tick"]) % bar_ticks) == 0
            and any(z in (ZONE_RIDE_B, ZONE_HAT_Y) for z in o_n["hand_zones"])
            and ZONE_CRASH_G not in o_n["hand_zones"]
        ):
            awkward_fill_exits += 1
            b_ex = int(o_n["bar"])
            bf = bar_flags.setdefault(b_ex, {"sec": float(o_n["sec"]), "counts": {}, "total_hits": 0})
            bf["counts"]["EXIT"] = bf["counts"].get("EXIT", 0) + 1
            bf["total_hits"] += 1

    unflipped_disco_bars = _detect_unflipped_disco_bars(parsed_midi, pro_onsets)
    for b_df in unflipped_disco_bars:
        bf = bar_flags.setdefault(b_df, {"sec": float(parsed_midi["tick_to_sec"]((b_df - 1) * bar_ticks)), "counts": {}, "total_hits": 0})
        bf["counts"]["DISCO"] = bf["counts"].get("DISCO", 0) + 1
        bf["total_hits"] += 1

    # Right-foot 1X kick fatigue & burst model (PART DRUMS only)
    kick_onsets = [o for o in pro_onsets if o["has_kick"]]
    kick_burst_count = 0
    peak_foot_fatigue = 0.0
    fatigue_hot_bars: list[int] = []

    if track_name != "PART DRUMS_2X" and len(kick_onsets) >= 2:
        fatigue = 1.0
        cur_burst_len = 1
        hot_bars_set: set[int] = set()
        for k_i in range(1, len(kick_onsets)):
            o_kp = kick_onsets[k_i - 1]
            o_kc = kick_onsets[k_i]
            dt_sec = max(0.01, float(o_kc["sec"]) - float(o_kp["sec"]))
            dt_ms = dt_sec * 1000.0
            dt_tk = int(o_kc["tick"]) - int(o_kp["tick"])
            fatigue = fatigue * math.exp(-dt_sec / 1.6) + 1.0 + max(0.0, (165.0 - dt_ms) / 65.0)
            if fatigue > peak_foot_fatigue:
                peak_foot_fatigue = fatigue
            if fatigue >= 11.5:
                hot_bars_set.add(int(o_kc["bar"]))
            if dt_ms < 135.0 and dt_tk <= 160:
                cur_burst_len += 1
            else:
                if cur_burst_len >= 3:
                    kick_burst_count += 1
                cur_burst_len = 1
        if cur_burst_len >= 3:
            kick_burst_count += 1
        fatigue_hot_bars = sorted(hot_bars_set)
        for b_ft in fatigue_hot_bars:
            bf = bar_flags.setdefault(b_ft, {"sec": float(parsed_midi["tick_to_sec"]((b_ft - 1) * bar_ticks)), "counts": {}, "total_hits": 0})
            bf["counts"]["KFAT"] = bf["counts"].get("KFAT", 0) + 1
            bf["total_hits"] += 1

    n_hand = max(1, len(hand_indices))
    xovr_rate = float(crossover_count) / float(n_hand)
    tele_rate = float(teleport_count) / float(n_hand)
    whip_rate = float(cym_tom_whip_count) / float(n_hand)
    stut_rate = float(micro_stutter_count) / float(n_hand)

    sticking_flow_score = float(
        np.clip(
            100.0
            - 220.0 * (xovr_rate + tele_rate + 0.8 * whip_rate)
            - 60.0 * stut_rate
            - 2.5 * float(len(unflipped_disco_bars))
            - 1.5 * float(awkward_fill_exits)
            - 4.0 * float(len(illegal_3hand_indices)),
            40.0,
            100.0,
        )
    )
    foot_fatigue_score = float(
        np.clip(100.0 - 4.0 * float(kick_burst_count) - 2.0 * float(len(fatigue_hot_bars)), 40.0, 100.0)
    )

    # Aggregate 4-bar windows for hotspot ranking & friction reporting
    win_scores: dict[int, dict[str, Any]] = {}
    weights = {
        "3HND": 8.0,
        "XOVR": 5.0,
        "WHIP": 4.0,
        "TELE": 4.5,
        "DISCO": 3.5,
        "STUT": 2.5,
        "EXIT": 3.0,
        "KFAT": 3.0,
        "FSH": 1.2,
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
    for hs in bar_hotspots[:4]:
        if hs["severity"] < 4.0:
            continue
        c_desc = ", ".join(f"{k}={v}" for k, v in sorted(hs["counts"].items()))
        friction_candidates.append(
            (
                float(hs["severity"]),
                f"[Bar {hs['bar_start']}–{hs['bar_end']} | {_fmt_mmss(hs['sec'])} | {track_name}] Sticking friction ({c_desc})",
            )
        )

    if unflipped_disco_bars and not any("DISCO" in fc[1] for fc in friction_candidates):
        b0 = unflipped_disco_bars[0]
        s0 = float(parsed_midi["tick_to_sec"]((b0 - 1) * bar_ticks))
        friction_candidates.append(
            (
                6.0,
                f"[Bar {b0}–{unflipped_disco_bars[-1]} | {_fmt_mmss(s0)} | {track_name}] Unflipped 16th-note Disco groove (missing [mix 3 drums0d])",
            )
        )

    return {
        "status": "ok",
        "track_name": track_name,
        "sticking_flow_score": round(sticking_flow_score, 2),
        "foot_fatigue_score": round(foot_fatigue_score, 2),
        "hand_onsets": len(hand_indices),
        "kick_onsets": len(kick_onsets),
        "crossover_count": crossover_count,
        "cym_tom_whip_count": cym_tom_whip_count,
        "teleport_count": teleport_count,
        "micro_stutter_count": micro_stutter_count,
        "fast_same_hand_count": fast_same_hand_count,
        "illegal_3hand_count": len(illegal_3hand_indices),
        "awkward_fill_exits": awkward_fill_exits,
        "unflipped_disco_bars": unflipped_disco_bars,
        "kick_burst_count": kick_burst_count,
        "peak_foot_fatigue": round(peak_foot_fatigue, 2),
        "fatigue_hot_bars": fatigue_hot_bars,
        "per_onset_sticking": per_onset_sticking,
        "bar_hotspots": bar_hotspots,
        "friction_candidates": friction_candidates,
    }
