"""
Virtual 25-Key Pro Keyboardist Biomechanics Simulator (`fret_keys_qa.pro_keys_sim`).

Models real 25-key piano geometry (`C2=48 .. C4=72`) with physical white/black key
coordinates and anatomical inter-finger span constraints via Viterbi DP, plus:
  - Strict 1-hand RB3 mode (`<= 4` notes, `<= 12st` span) vs. `two_hand_mode=True`
  - Thumb-under / finger-over crossings & sustained-note finger traps
  - Fast hand-teleport leaps & difficulty jump caps (`X/H/M/E`)
  - 10-white-key viewport (`0, 2, 4, 5, 7, 9`) bounds, sustain boundary crossings,
    tight shift whips, and unnecessary shift churn
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from charting_rules_and_profiles import (
    DIFFICULTY_REDUCTION_PROFILES,
    EXPERT_CHARTING_RULES,
    PRO_KEYS_VALID_WHITE_KEY_SHIFTS,
    TICKS_8TH,
    TICKS_BAR_4_4,
    TICKS_HALF,
    TICKS_QUARTER,
)
from fret_keys_qa.midi_utils import (
    fmt_mmss,
    midi_note_name,
)

# Physical horizontal white-key coordinates within an octave: (x_white_units, is_black)
_OCTAVE_GEOM: dict[int, tuple[float, bool]] = {
    0: (0.0, False),   # C
    1: (0.55, True),   # C#
    2: (1.0, False),   # D
    3: (1.55, True),   # D#
    4: (2.0, False),   # E
    5: (3.0, False),   # F
    6: (3.55, True),   # F#
    7: (4.0, False),   # G
    8: (4.55, True),   # G#
    9: (5.0, False),   # A
    10: (5.55, True),  # A#
    11: (6.0, False),  # B
}

# Anatomical right-hand inter-finger spans in white-key units: (min_comf, max_comf, max_stretch)
RH_SPAN_WU: dict[tuple[int, int], tuple[float, float, float]] = {
    (1, 2): (0.4, 3.5, 4.6),
    (1, 3): (1.2, 4.8, 5.8),
    (1, 4): (2.0, 5.8, 6.8),
    (1, 5): (2.8, 7.2, 8.0),
    (2, 3): (0.4, 2.0, 2.7),
    (2, 4): (1.2, 3.2, 4.0),
    (2, 5): (2.0, 5.0, 5.8),
    (3, 4): (0.4, 1.7, 2.2),
    (3, 5): (1.2, 3.2, 4.0),
    (4, 5): (0.4, 2.0, 2.6),
}

# State = (hand_mode, finger_map, center_x_wu)
# finger_map = tuple of (pitch, finger_num_1_to_5) in ascending pitch order
ProKeyState = tuple[str, tuple[tuple[int, int], ...], float]


def key_x_wu(pitch: int) -> float:
    """Return physical horizontal position in white-key units relative to `C2=48` (`0.0`)."""
    rel = int(pitch) - 48
    oct_off = rel // 12
    pc = rel % 12
    return 7.0 * float(oct_off) + _OCTAVE_GEOM[pc][0]


def is_black_key(pitch: int) -> bool:
    """Return True if `pitch` is a black key."""
    return _OCTAVE_GEOM[int(pitch) % 12][1]


def _valid_1hand_fingerings(pitches: list[int], max_span_st: int = 12) -> list[tuple[tuple[int, int], ...]]:
    """Return all anatomically feasible 1-hand `(pitch, finger)` assignments for sorted `pitches`."""
    n = len(pitches)
    if n == 0:
        return []
    if n == 1:
        p = pitches[0]
        return [((p, f),) for f in (1, 2, 3, 4, 5)]
    if n > 5 or (pitches[-1] - pitches[0]) > max_span_st:
        return []

    xs = [key_x_wu(p) for p in pitches]
    out: list[tuple[tuple[int, int], ...]] = []
    for f_combo in combinations((1, 2, 3, 4, 5), n):
        ok = True
        for i in range(n):
            for j in range(i + 1, n):
                dx = xs[j] - xs[i]
                _, _, max_st = RH_SPAN_WU[(f_combo[i], f_combo[j])]
                if dx > max_st + 1e-6:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(tuple((pitches[i], f_combo[i]) for i in range(n)))
    return out


def _candidate_pro_keys_states(
    pitches: list[int],
    two_hand_mode: bool = False,
) -> tuple[list[ProKeyState], bool]:
    """Generate candidate `(hand_mode, finger_map, center_x_wu)` states for `pitches`."""
    uniq = sorted({int(p) for p in pitches})
    if not uniq:
        return [("1H", (), 0.0)], False

    xs = [key_x_wu(p) for p in uniq]
    center = 0.5 * (xs[0] + xs[-1])

    one_hand = _valid_1hand_fingerings(uniq, max_span_st=12)
    if one_hand:
        return [("1H", fmap, center) for fmap in one_hand], False

    if two_hand_mode and 2 <= len(uniq) <= 8:
        split_states: list[ProKeyState] = []
        for k_split in range(1, len(uniq)):
            lh_p = uniq[:k_split]
            rh_p = uniq[k_split:]
            if len(lh_p) > 4 or len(rh_p) > 4:
                continue
            if (lh_p[-1] - lh_p[0]) > 12 or (rh_p[-1] - rh_p[0]) > 12:
                continue
            lh_cands = _valid_1hand_fingerings(lh_p, max_span_st=12)
            rh_cands = _valid_1hand_fingerings(rh_p, max_span_st=12)
            if lh_cands and rh_cands:
                # Use lowest-fingered representative LH/RH assignments for 2-hand split
                lh_f = lh_cands[0]
                rh_f = rh_cands[0]
                split_states.append(("2H", lh_f + rh_f, center))
        if split_states:
            return split_states[:4], False

    # Impossible voicing fallback so Viterbi DP stays total
    fallback = tuple((p, min(5, idx + 1)) for idx, p in enumerate(uniq[:5]))
    return [("1H", fallback, center)], True


def _pro_keys_posture_cost(state: ProKeyState, impossible: bool) -> float:
    """Unary ergonomic posture cost for a 25-key fingering state."""
    mode, fmap, _ = state
    cost = 30.0 if impossible else 0.0
    if mode == "2H":
        cost += 0.8

    n = len(fmap)
    all_black = all(is_black_key(p) for p, _ in fmap) if n > 0 else False
    for p, f in fmap:
        if is_black_key(p) and f in (1, 5) and not all_black:
            cost += 1.2 if n == 1 else 2.2

    if mode == "1H" and n >= 2:
        for i in range(n):
            for j in range(i + 1, n):
                pa, fa = fmap[i]
                pb, fb = fmap[j]
                if fa >= fb:
                    continue
                dx = key_x_wu(pb) - key_x_wu(pa)
                min_c, max_c, max_s = RH_SPAN_WU[(fa, fb)]
                if dx > max_c:
                    denom = max(0.3, max_s - max_c)
                    cost += 2.5 * ((dx - max_c) / denom) ** 2
                elif dx < min_c and not (is_black_key(pa) != is_black_key(pb)):
                    cost += 0.6
                # Prefer natural 1-white-key-per-finger spacing (e.g. C-E-G -> 1-3-5 over 1-2-3)
                cost += 0.15 * abs(dx - float(fb - fa))
        if (key_x_wu(fmap[-1][0]) - key_x_wu(fmap[0][0])) >= 3.5 and fmap[-1][1] < 5:
            cost += 0.25

    return cost


def _pro_keys_transition_cost(
    prev_state: ProKeyState,
    cur_state: ProKeyState,
    dt_ms: float,
) -> float:
    """Ergonomic transition cost between consecutive Pro Keys fingering states."""
    prev_mode, prev_fmap, prev_cx = prev_state
    cur_mode, cur_fmap, cur_cx = cur_state
    if prev_fmap == cur_fmap:
        return 0.0

    dt_s = max(float(dt_ms), 25.0) / 1000.0
    cost = 0.0
    dcx = abs(cur_cx - prev_cx)
    if dcx > 0.0:
        cost += 1.2 * ((dcx / dt_s) / 18.0) ** 2

    if prev_mode == "1H" and cur_mode == "1H" and len(prev_fmap) == 1 and len(cur_fmap) == 1:
        p0, f0 = prev_fmap[0]
        p1, f1 = cur_fmap[0]
        dx = key_x_wu(p1) - key_x_wu(p0)
        if p1 > p0 and f1 <= f0:
            # Ascending thumb-under (3/4 -> 1 on white key) vs awkward crossing
            if f0 in (3, 4) and f1 == 1 and (not is_black_key(p1)) and abs(dx) <= 2.6:
                cost += 0.8
            elif f0 == 5 and f1 == 1:
                cost += 8.0
            else:
                cost += 6.5 if dt_ms < 160.0 else 3.0
        elif p1 < p0 and f1 >= f0:
            if f0 == 1 and f1 in (3, 4) and (not is_black_key(p0)) and abs(dx) <= 2.6:
                cost += 0.8
            elif f0 == 1 and f1 == 5:
                cost += 8.0
            else:
                cost += 6.5 if dt_ms < 160.0 else 3.0
        elif p1 != p0:
            # Natural ascending/descending without crossing: check finger spacing consistency
            fa, fb = (f0, f1) if f0 < f1 else (f1, f0)
            if fa != fb:
                _, max_c, max_s = RH_SPAN_WU[(fa, fb)]
                if abs(dx) > max_s and dt_ms < 160.0:
                    cost += 7.0
                elif abs(dx) > max_c:
                    cost += 1.5

    if dcx > 5.5 and dt_ms < 160.0 and not (prev_mode == "2H" or cur_mode == "2H"):
        cost += 11.0

    return cost


def simulate_pro_keys_playability(
    parsed_midi: dict[str, Any],
    difficulty: str = "Expert",
    two_hand_mode: bool = False,
) -> dict[str, Any]:
    """
    Run the Virtual 25-Key Pro Keyboardist Simulator over parsed `PART REAL_KEYS_*` data.
    """
    diff_key = str(difficulty or "Expert").strip().capitalize()
    if diff_key not in ("Expert", "Hard", "Medium", "Easy"):
        diff_key = "Expert"
    track_name = str(parsed_midi.get("track_name", "PART REAL_KEYS_X"))
    onsets: list[dict[str, Any]] = parsed_midi.get("onsets", [])
    shift_events: list[tuple[int, int]] = parsed_midi.get("shift_events", [])
    tick_to_sec = parsed_midi["tick_to_sec"]
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi.get("ticks_per_measure", TICKS_BAR_4_4)))

    if not onsets:
        return {
            "status": "no_track",
            "track_name": track_name,
            "difficulty": diff_key,
            "two_hand_mode": bool(two_hand_mode),
            "pro_keys_flow_score": None,
            "flow_score": None,
            "fingering_score": None,
            "viewport_score": None,
            "rule_compliance_score": None,
            "flow_cell": f"N/A (no {track_name})",
            "onset_count": 0,
            "chord_count": 0,
            "impossible_chord_count": 0,
            "leap_count": 0,
            "crossing_fault_count": 0,
            "sustain_trap_count": 0,
            "out_of_viewport_count": 0,
            "sustain_vp_cross_count": 0,
            "tight_shift_count": 0,
            "shift_churn_count": 0,
            "missing_initial_shift": False,
            "illegal_shift_count": 0,
            "overlap_count": 0,
            "illegal_marker_count": 0,
            "per_onset_fingering": [],
            "bar_hotspots": [],
            "friction_candidates": [],
            "friction_points": [],
            "recommendations": [],
        }

    prof = DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"][diff_key.upper()]
    max_chord_n = int(prof["max_chord_notes"])
    max_jump_st = int(prof["max_melodic_jump_semitones"])
    raw_max_ovlp = int(prof["max_overlapping_sustains"])
    max_concurrent = 1 if raw_max_ovlp <= 0 else raw_max_ovlp

    # Viterbi DP over Pro Keys fingering states
    cand_lists: list[list[ProKeyState]] = []
    impossible_mask: list[bool] = []
    dp_costs: list[np.ndarray] = []
    back_ptrs: list[np.ndarray] = []

    for i, o in enumerate(onsets):
        pitches = o["pitches"]
        cands, is_imp = _candidate_pro_keys_states(pitches, two_hand_mode=two_hand_mode)
        if not two_hand_mode and len(pitches) > max_chord_n:
            is_imp = True
        cand_lists.append(cands)
        impossible_mask.append(is_imp)

        if i == 0:
            dp_costs.append(np.array([_pro_keys_posture_cost(st, is_imp) for st in cands], dtype=np.float64))
            back_ptrs.append(np.full(len(cands), -1, dtype=np.int32))
        else:
            o_prev = onsets[i - 1]
            dt_ms = max(1.0, (float(o["sec"]) - float(o_prev["sec"])) * 1000.0)
            prev_dp = dp_costs[-1]
            prev_cands = cand_lists[-2]
            cur_dp = np.full(len(cands), 1e12, dtype=np.float64)
            cur_bp = np.zeros(len(cands), dtype=np.int32)
            for j, st_cur in enumerate(cands):
                u_c = _pro_keys_posture_cost(st_cur, is_imp)
                best_v = 1e12
                best_p = 0
                for k_p, st_prev in enumerate(prev_cands):
                    tot = float(prev_dp[k_p]) + _pro_keys_transition_cost(st_prev, st_cur, dt_ms) + u_c
                    if tot < best_v:
                        best_v = tot
                        best_p = k_p
                cur_dp[j] = best_v
                cur_bp[j] = best_p
            dp_costs.append(cur_dp)
            back_ptrs.append(cur_bp)

    chosen_states: list[ProKeyState] = [cand_lists[-1][0]] * len(onsets)
    pos = int(np.argmin(dp_costs[-1]))
    for i in range(len(onsets) - 1, -1, -1):
        chosen_states[i] = cand_lists[i][pos]
        pos = int(back_ptrs[i][pos]) if i > 0 else -1

    # Viewport shift hygiene checks
    missing_initial_shift = (not shift_events) or (int(shift_events[0][0]) > 0)
    illegal_shift_count = len(parsed_midi.get("illegal_shift_markers", []))
    if diff_key in ("Medium", "Easy") and len(shift_events) > 1:
        illegal_shift_count += len(shift_events) - 1

    tight_shift_bars: set[int] = set()
    tight_shift_count = 0
    for idx_s in range(1, len(shift_events)):
        t_p, sh_p = shift_events[idx_s - 1]
        t_c, sh_c = shift_events[idx_s]
        if sh_c == sh_p:
            continue
        dt_sh_ms = (float(tick_to_sec(t_c)) - float(tick_to_sec(t_p))) * 1000.0
        if dt_sh_ms < 350.0 or (t_c - t_p) < TICKS_QUARTER:
            tight_shift_count += 1
            tight_shift_bars.add((int(t_c) // bar_ticks) + 1)

    min_shift_notes = int(EXPERT_CHARTING_RULES["PRO_KEYS_25"].get("min_notes_to_justify_shift", 3))
    shift_churn_count = 0
    churn_ticks: set[int] = set()
    if len(shift_events) >= 2:
        for idx_s in range(len(shift_events) - 1):
            t_s0, sh0 = shift_events[idx_s]
            t_s1, sh1 = shift_events[idx_s + 1]
            if sh0 == sh1:
                continue
            seg_onsets = [o for o in onsets if t_s0 <= int(o["tick"]) < t_s1]
            if 0 < len(seg_onsets) < min_shift_notes and idx_s > 0:
                shift_churn_count += 1
                churn_ticks.add(int(seg_onsets[0]["tick"]))

    # Glissando 126 lead-note check (Expert)
    gliss_bad_ticks: set[int] = set()
    onset_ticks = [int(o["tick"]) for o in onsets]
    for g_s, _ in parsed_midi.get("gliss_126_spans", []):
        if g_s in onset_ticks:
            has_lead = any((g_s - TICKS_8TH) <= tx < g_s for tx in onset_ticks)
            if not has_lead:
                gliss_bad_ticks.add(int(g_s))

    illegal_marker_ticks = {int(t_im) for t_im, _, _ in parsed_midi.get("illegal_markers", [])}
    low_vel_ticks = {int(t_v) for t_v, _, _ in parsed_midi.get("low_velocity_events", [])}

    # Per-onset ergonomic & compliance annotation
    active_holds: dict[int, int] = {}  # pitch -> end_tick
    per_onset_fingering: list[dict[str, Any]] = []
    bar_flags: dict[int, dict[str, Any]] = {}

    chord_count = 0
    impossible_chord_count = 0
    leap_count = 0
    crossing_fault_count = 0
    sustain_trap_count = 0
    out_of_viewport_count = 0
    sustain_vp_cross_count = 0
    overlap_count = 0
    illegal_marker_count = len(parsed_midi.get("out_of_range_notes", []))

    for i, o in enumerate(onsets):
        t0 = int(o["tick"])
        b_num = int(o["bar"])
        pitches: list[int] = o["pitches"]
        durs: dict[int, int] = o["durs"]
        st_cur = chosen_states[i]
        mode_cur, fmap_cur, cx_cur = st_cur
        flags: list[str] = []

        if len(pitches) >= 2:
            chord_count += 1

        # Expire released holds
        active_holds = {p: te for p, te in active_holds.items() if te > t0}
        prev_active_count = len(active_holds)

        # Check same-pitch overlap & sustained-note finger traps
        if any(p in active_holds for p in pitches):
            flags.append("OVLP")
            overlap_count += 1

        if active_holds and mode_cur == "1H":
            held_pitches = sorted(active_holds.keys())
            all_concurrent = sorted(set(held_pitches) | set(pitches))
            if (all_concurrent[-1] - all_concurrent[0]) > 12 or any(
                abs(key_x_wu(p_c) - key_x_wu(p_h)) > 8.0
                for p_c in pitches
                for p_h in held_pitches
            ):
                flags.append("TRAP")
                sustain_trap_count += 1

        for p in pitches:
            active_holds[p] = max(active_holds.get(p, 0), t0 + int(durs[p]))

        eff_max_concurrent = (
            max(max_concurrent, max_chord_n, len(pitches) if not impossible_mask[i] else max_concurrent)
            if raw_max_ovlp > 0
            else 0
        )
        cross_ovlp_violation = (
            (raw_max_ovlp <= 0 and prev_active_count > 0)
            or (raw_max_ovlp > 0 and prev_active_count > 0 and len(active_holds) > eff_max_concurrent)
        )
        if cross_ovlp_violation:
            if "OVLP" not in flags:
                flags.append("OVLP")
                overlap_count += 1

        if impossible_mask[i]:
            flags.append("IMPS")
            impossible_chord_count += 1

        # Viewport checks
        vp_lo, vp_hi = o["viewport_lo"], o["viewport_hi"]
        if vp_lo is None or vp_hi is None:
            if "NOSH" not in flags:
                flags.append("NOSH")
        elif any(p < int(vp_lo) or p > int(vp_hi) for p in pitches):
            flags.append("OOVP")
            out_of_viewport_count += 1

        # Sustain crossing a range-shift boundary where the held pitch falls outside the new viewport
        for p in pitches:
            t_end_p = t0 + int(durs[p])
            for t_sh, sh_val in shift_events:
                if t0 < t_sh < t_end_p:
                    n_lo, n_hi = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[sh_val]
                    if p < n_lo or p > n_hi:
                        if "SVPB" not in flags:
                            flags.append("SVPB")
                            sustain_vp_cross_count += 1
                        break

        if t0 in churn_ticks:
            flags.append("SHCH")

        if t0 in illegal_marker_ticks or t0 in low_vel_ticks or t0 in gliss_bad_ticks:
            flags.append("ILLM")
            illegal_marker_count += 1

        if i > 0:
            o_prev = onsets[i - 1]
            st_prev = chosen_states[i - 1]
            dt_ticks = t0 - int(o_prev["tick"])
            dt_ms = max(1.0, (float(o["sec"]) - float(o_prev["sec"])) * 1000.0)
            prev_p = o_prev["pitches"]

            # Melodic jump cap & fast hand-teleport leap
            jump_st = max(abs(pitches[-1] - prev_p[0]), abs(prev_p[-1] - pitches[0]))
            dcx = abs(cx_cur - st_prev[2])
            skip_expert_half_rest = (diff_key == "Expert" and dt_ticks >= TICKS_HALF)
            if (not skip_expert_half_rest and jump_st > max_jump_st) or (
                dcx > 5.5 and dt_ms < 160.0 and mode_cur == "1H" and st_prev[0] == "1H"
            ):
                flags.append("LEAP")
                leap_count += 1

            # Awkward thumb/finger crossing on fast single-note step
            if (
                mode_cur == "1H"
                and st_prev[0] == "1H"
                and len(fmap_cur) == 1
                and len(st_prev[1]) == 1
                and dt_ms < 150.0
            ):
                p_p, f_p = st_prev[1][0]
                p_c, f_c = fmap_cur[0]
                dx = abs(key_x_wu(p_c) - key_x_wu(p_p))
                awk_asc = p_c > p_p and f_c <= f_p and not (f_p in (3, 4) and f_c == 1 and not is_black_key(p_c) and dx <= 2.6)
                awk_dsc = p_c < p_p and f_c >= f_p and not (f_p == 1 and f_c in (3, 4) and not is_black_key(p_p) and dx <= 2.6)
                if awk_asc or awk_dsc:
                    flags.append("XING")
                    crossing_fault_count += 1

        if i == 0 and missing_initial_shift and "NOSH" not in flags:
            flags.append("NOSH")
        if b_num in tight_shift_bars:
            flags.append("TSHF")

        if flags:
            bf = bar_flags.setdefault(b_num, {"sec": float(o["sec"]), "counts": {}, "total_hits": 0})
            for fl in flags:
                bf["counts"][fl] = bf["counts"].get(fl, 0) + 1
                bf["total_hits"] += 1

        sh_val = o["active_shift"]
        if sh_val is not None:
            lo_n, hi_n = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[int(sh_val)]
            vp_str = f"{midi_note_name(lo_n)}-{midi_note_name(hi_n)}"
        else:
            vp_str = "NONE"

        notes_lbl = midi_note_name(pitches[0]) if len(pitches) == 1 else f"{len(pitches)}n"
        f_str = "".join(str(f) for _, f in fmap_cur)
        per_onset_fingering.append(
            {
                **o,
                "hand_mode": mode_cur,
                "fingers": tuple(f for _, f in fmap_cur),
                "finger_str": f_str,
                "notes_label": notes_lbl,
                "vp_str": vp_str,
                "flags": flags,
            }
        )

    onset_ticks_set = set(onset_ticks)
    illegal_marker_count += sum(1 for t_im in illegal_marker_ticks if t_im not in onset_ticks_set)

    n_ons = max(1, len(onsets))
    fing_rate = float(impossible_chord_count * 2 + leap_count + crossing_fault_count + sustain_trap_count) / float(n_ons)
    fingering_score = float(np.clip(100.0 - 220.0 * fing_rate, 40.0, 100.0))

    vp_pen = (
        6.0 * float(out_of_viewport_count)
        + 5.0 * float(sustain_vp_cross_count)
        + 4.0 * float(tight_shift_count)
        + 2.5 * float(shift_churn_count)
        + (10.0 if missing_initial_shift else 0.0)
        + 8.0 * float(illegal_shift_count)
    )
    viewport_score = float(np.clip(100.0 - vp_pen, 40.0, 100.0))

    rule_pen = (
        10.0 * float(impossible_chord_count if not two_hand_mode else 0)
        + 8.0 * float(overlap_count)
        + 7.0 * float(illegal_marker_count)
        + 6.0 * float(illegal_shift_count)
        + (10.0 if missing_initial_shift else 0.0)
    )
    rule_compliance_score = float(np.clip(100.0 - rule_pen, 0.0, 100.0))

    flow_score = round(
        float(np.clip(0.45 * fingering_score + 0.25 * viewport_score + 0.30 * rule_compliance_score, 0.0, 100.0)),
        2,
    )
    flow_cell = (
        f"{flow_score:.1f}% (Finger: {fingering_score:.0f}% | "
        f"Viewport: {viewport_score:.0f}% | Rules: {rule_compliance_score:.0f}%)"
    )

    win_scores: dict[int, dict[str, Any]] = {}
    weights = {
        "IMPS": 10.0,
        "NOSH": 9.0,
        "ILLS": 8.0,
        "OOVP": 7.5,
        "OVLP": 7.5,
        "ILLM": 6.5,
        "TRAP": 6.0,
        "SVPB": 5.5,
        "LEAP": 5.0,
        "TSHF": 4.5,
        "XING": 4.0,
        "SHCH": 3.0,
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
                f"[Bar {hs['bar_start']}-{hs['bar_end']} | {fmt_mmss(hs['sec'])} | {track_name}] Pro Keys friction ({c_desc})",
            )
        )

    if illegal_shift_count > 0:
        friction_candidates.append(
            (
                10.0,
                f"[Bar 1-4 | 00:00 | {track_name}] Illegal Pro Keys range shift marker(s) (count={illegal_shift_count})",
            )
        )
    friction_candidates.sort(key=lambda x: (-x[0], x[1]))

    recs: list[str] = []
    if impossible_chord_count > 0:
        recs.append(f"Reduce {impossible_chord_count} anatomically impossible chord(s) on {track_name}")
    if out_of_viewport_count > 0 or sustain_vp_cross_count > 0 or missing_initial_shift or illegal_shift_count > 0:
        recs.append(f"Align 10-white-key range shifts and sustain releases on {track_name}")
    if leap_count > 0 or sustain_trap_count > 0:
        recs.append(f"Smooth fast >1-octave hand leaps and sustained-note traps on {track_name}")
    if tight_shift_count > 0 or shift_churn_count > 0:
        recs.append(f"Consolidate rapid/short Pro Keys range shifts on {track_name}")

    return {
        "status": "ok",
        "track_name": track_name,
        "difficulty": diff_key,
        "two_hand_mode": bool(two_hand_mode),
        "pro_keys_flow_score": flow_score,
        "flow_score": flow_score,
        "fingering_score": round(fingering_score, 2),
        "viewport_score": round(viewport_score, 2),
        "rule_compliance_score": round(rule_compliance_score, 2),
        "flow_cell": flow_cell,
        "onset_count": len(onsets),
        "chord_count": chord_count,
        "impossible_chord_count": impossible_chord_count,
        "leap_count": leap_count,
        "crossing_fault_count": crossing_fault_count,
        "sustain_trap_count": sustain_trap_count,
        "out_of_viewport_count": out_of_viewport_count,
        "sustain_vp_cross_count": sustain_vp_cross_count,
        "tight_shift_count": tight_shift_count,
        "shift_churn_count": shift_churn_count,
        "missing_initial_shift": missing_initial_shift,
        "illegal_shift_count": illegal_shift_count,
        "overlap_count": overlap_count,
        "illegal_marker_count": illegal_marker_count,
        "per_onset_fingering": per_onset_fingering,
        "bar_hotspots": bar_hotspots,
        "friction_candidates": friction_candidates,
        "friction_points": [d for _, d in friction_candidates[:5]],
        "recommendations": recs,
    }


__all__ = [
    "RH_SPAN_WU",
    "is_black_key",
    "key_x_wu",
    "simulate_pro_keys_playability",
]
