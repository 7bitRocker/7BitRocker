import numpy as np
from pytakt import M_TEXT, MetaEvent, NoteEvent, Pitch

from charting_rules_and_profiles import (
    DEFAULT_INSTRUMENT_DIAL,
    DIFFICULTY_REDUCTION_PROFILES,
    EXPERT_CHARTING_RULES,
    LANE_CONSISTENCY_4TIER_PRIORITY,
    PRO_KEYS_VALID_WHITE_KEY_SHIFTS,
    TICKS_16TH,
    TICKS_32ND,
    TICKS_8TH,
    TICKS_BAR_4_4,
    TICKS_DOTTED_8TH,
    TICKS_HALF,
    TICKS_QUARTER,
    TICKS_TRIPLET_16TH,
    TPQN,
    clamp_instrument_dial,
    get_guitar_sustain_gap_ticks,
    get_guitar_sustain_min_ticks,
    get_keys_chord_release_gap_ticks,
    is_legal_5lane_chord,
    resolve_instrument_dial_params,
)

# ==========================================
# RB3 CUSTOMS DIFFICULTY CONSTANTS (v6.0.0)
# ==========================================
TAP_GATE_TICKS = TICKS_32ND
GRID_16TH_TRIPLET = 80
GRID_16TH = TICKS_16TH
GRID_8TH_TRIPLET = TICKS_TRIPLET_16TH
GRID_8TH = TICKS_8TH
GRID_4TH = TICKS_QUARTER
GRID_HALF = TICKS_HALF
TICKS_PER_MEASURE = TICKS_BAR_4_4
NOTE_VELOCITY = 100

# Base MIDI pitches derived directly from DIFFICULTY_REDUCTION_PROFILES (single source of truth)
DIFF_BASE_PITCH = {
    diff_k.capitalize(): int(DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"][diff_k]["midi_pitch_range"][0])
    for diff_k in ("EXPERT", "HARD", "MEDIUM", "EASY")
}

# Hard HOPO & Force Strum Marker Pitches
PITCH_HARD_HOPO = Pitch(89)
PITCH_HARD_STRUM = Pitch(90)
TICKS_PER_BEAT = TPQN


def compute_cat_sustain_duration(
    raw_dur: int,
    dt_to_next: int | None,
    local_bpm: float,
    difficulty: str = "Expert",
) -> tuple[int, bool, bool]:
    """
    v5.5.0 CAT / RBN 2.0 Sustain Eligibility, 75 ms-Floored Sustain Gap & <= 120-Tick Unsustained Clamp:
      - Pre-Gap Sustain Eligibility (quarter-note sustains preserved on Expert/Hard):
          * BPM < 100.0        : raw_dur >= 240 ticks (post-gap truncated >= 241 ticks)
          * 100.0 <= BPM <= 160: raw_dur >= 360 ticks (post-gap truncated >= max(241, 360 - req_gap))
          * BPM > 160.0        : raw_dur >= 600 ticks (post-gap truncated >= max(241, 600 - req_gap))
        All shorter notes (including unsustained 160-tick triplets) are clamped to [30, 120] ticks.
      - Sustain Gap Truncation (minimum floor = floor(0.075 * (BPM / 60) * 480) ticks):
          * Expert & Hard: 60 (40-70 BPM), 120 (71-160 BPM), 240 (161-300 BPM)
          * Medium & Easy: 480-tick (1/4 note) gap and >= 480-tick post-gap sustain minimum
        Every sustained note is guaranteed strictly > 240 ticks after gap truncation (0 stubby (120, 240] notes).
      Returns: (final_L, is_sustain, was_triplet_160_clamped)
    """
    bpm = float(np.clip(local_bpm if local_bpm and local_bpm > 0 else 120.0, 40.0, 300.0))
    diff_key = str(difficulty).capitalize()
    diff_up = diff_key.upper()
    gb_diff_prof = DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"].get(diff_up, {})

    if diff_key in ("Medium", "Easy"):
        min_elig = int(gb_diff_prof.get("min_sustain_gap_ticks", 480))
    elif bpm <= 100.0:
        min_elig = 240
    elif bpm <= 160.0:
        min_elig = 360
    else:
        min_elig = 600

    floor_75ms = int(np.floor(0.075 * (bpm / 60.0) * float(TICKS_PER_BEAT)))
    base_gap = get_guitar_sustain_gap_ticks(bpm, diff_up)
    req_gap = max(base_gap, floor_75ms)

    dur = int(raw_dur)
    was_triplet_160 = 120 < dur <= 180

    def _clamp_discrete_tap() -> int:
        base_tap = TAP_GATE_TICKS if not was_triplet_160 else min(120, TAP_GATE_TICKS)
        if dt_to_next is not None:
            safe_cap = max(30, min(120, int(dt_to_next) - 15))
            return int(np.clip(min(base_tap, safe_cap), 30, 120))
        return int(np.clip(base_tap, 30, 120))

    if dur < min_elig:
        return _clamp_discrete_tap(), False, was_triplet_160

    if dt_to_next is not None:
        max_allowed = int(dt_to_next) - req_gap
        truncated = min(dur, max_allowed)
    else:
        truncated = dur

    min_post_gap = 480 if diff_key in ("Medium", "Easy") else max(241, min_elig - req_gap)
    if truncated < min_post_gap:
        return _clamp_discrete_tap(), False, (was_triplet_160 or (120 < truncated <= 180))

    return int(truncated), True, False


def _thin_candidates_to_cap(
    candidates: list[dict],
    max_count: int,
    primary_grid: int = GRID_4TH,
    phase_off: int = 0,
) -> list[dict]:
    """Thin `candidates` down to at most `max_count` items by evenly dropping off-grid / non-downbeat notes."""
    if max_count <= 0 or len(candidates) <= max_count:
        return candidates
    n_drop = len(candidates) - max_count
    tier1 = [i for i, e in enumerate(candidates) if ((int(e["tick"]) - phase_off) % primary_grid) != 0]
    tier2 = [
        i
        for i, e in enumerate(candidates)
        if (((int(e["tick"]) - phase_off) % primary_grid) == 0)
        and (((int(e["tick"]) - phase_off) % TICKS_PER_MEASURE) != 0)
    ]
    tier3 = [i for i, e in enumerate(candidates) if ((int(e["tick"]) - phase_off) % TICKS_PER_MEASURE) == 0]

    drop_set = set()
    for pool in (tier1, tier2, tier3):
        rem = n_drop - len(drop_set)
        if rem <= 0 or not pool:
            continue
        if len(pool) <= rem:
            drop_set.update(pool)
        else:
            pick_pos = np.linspace(0, len(pool) - 1, rem, dtype=int)
            for p in pick_pos:
                drop_set.add(pool[int(p)])
            for idx in reversed(pool):
                if len(drop_set) >= n_drop:
                    break
                drop_set.add(idx)

    return [e for i, e in enumerate(candidates) if i not in drop_set]


def _extract_event_pitch_proxy(ev: dict) -> float | None:
    """Return representative pitch (melody_pitch or skyline) if provided in `ev`, else None."""
    mel_p = ev.get("melody_pitch")
    if mel_p is not None and float(mel_p) > 0:
        return float(mel_p)
    pitches = ev.get("pitches")
    if isinstance(pitches, (list, tuple)) and len(pitches) > 0:
        return float(max(pitches))
    p_val = ev.get("pitch")
    if p_val is not None:
        return float(p_val)
    return None


def _compute_unexpanded_expert_dur(
    ev: dict,
    dt_expert: int | None,
    fallback_bpm: float,
) -> int:
    """
    Guarantee lower difficulties NEVER stretch a note longer than its Expert duration
    when subsequent notes are removed on Hard, Medium, or Easy.
    """
    raw_d = int(ev.get("raw_dur", ev.get("L", TAP_GATE_TICKS)))
    if "L" in ev and ev["L"] is not None and int(ev["L"]) > 0:
        return max(30, min(int(ev["L"]), raw_d))
    loc_bpm = float(ev.get("local_bpm", fallback_bpm))
    exp_L, _, _ = compute_cat_sustain_duration(
        raw_dur=raw_d,
        dt_to_next=dt_expert,
        local_bpm=loc_bpm,
        difficulty="Expert",
    )
    return max(30, min(raw_d, int(exp_L)))


def _is_offbeat_triplet_tick(tick: int) -> bool:
    """Return True when `tick` lands on a ternary triplet subdivision (e.g. +80, +160, +320, +400) rather than binary 8th/16th."""
    rem = int(tick) % GRID_4TH
    if rem % GRID_16TH == 0:
        return False
    return (rem % GRID_16TH_TRIPLET == 0) or (rem % GRID_8TH_TRIPLET == 0)


def _rewrap_monotonic_single_notes(
    candidates: list[dict],
    allowed_lanes: list[int],
    max_step_dt: int = GRID_4TH,
    max_jump: int = 2,
) -> None:
    """
    Re-wrap linear monotonic single-note motion after thinning (e.g. 16ths -> 8ths on Hard,
    or 8ths -> quarters on Medium) so unintended same-color repeats (Y -> Y) where pitch
    moved monotonically step cleanly (e.g. O-B-Y-R or G-R-Y-B) without large jumps.
    Mutates `candidates[i]["lanes"]` in place.
    """
    if len(candidates) < 2 or len(allowed_lanes) < 2:
        return
    valid_sorted = sorted(set(int(x) for x in allowed_lanes))
    n_valid = len(valid_sorted)

    for i in range(1, len(candidates)):
        prev_ev = candidates[i - 1]
        cur_ev = candidates[i]
        if len(prev_ev["lanes"]) != 1 or len(cur_ev["lanes"]) != 1:
            continue
        dt = int(cur_ev["tick"]) - int(prev_ev["tick"])
        if dt <= 0 or dt > max_step_dt:
            continue

        prev_l = int(prev_ev["lanes"][0])
        cur_l = int(cur_ev["lanes"][0])
        p_prev = prev_ev.get("pitch_proxy")
        p_cur = cur_ev.get("pitch_proxy")
        dropped_dir = int(cur_ev.get("dropped_contour_dir", 0))

        pitch_dir = 0
        if p_prev is not None and p_cur is not None:
            if p_cur > p_prev + 0.1:
                pitch_dir = 1
            elif p_cur < p_prev - 0.1:
                pitch_dir = -1
        elif dropped_dir != 0:
            pitch_dir = dropped_dir

        if pitch_dir != 0:
            # Eliminate unintended same-color repeat or reverse step during monotonic scale motion
            if cur_l == prev_l or (pitch_dir > 0 and cur_l < prev_l) or (pitch_dir < 0 and cur_l > prev_l):
                if prev_l in valid_sorted:
                    p_idx = valid_sorted.index(prev_l)
                else:
                    p_idx = int(np.argmin([abs(x - prev_l) for x in valid_sorted]))
                nxt_idx = p_idx + (1 if pitch_dir > 0 else -1)
                if 0 <= nxt_idx < n_valid:
                    cur_l = valid_sorted[nxt_idx]
                else:
                    # Clean scale wrap at rail boundary without repeating same color
                    if pitch_dir > 0:
                        cur_l = valid_sorted[min(1, n_valid - 1)] if valid_sorted[0] != prev_l else valid_sorted[-1]
                        if cur_l == prev_l:
                            cur_l = valid_sorted[0]
                    else:
                        cur_l = valid_sorted[max(0, n_valid - 2)] if valid_sorted[-1] != prev_l else valid_sorted[0]
                        if cur_l == prev_l:
                            cur_l = valid_sorted[-1]

        # Enforce max single-note jump bound within max_step_dt
        if abs(cur_l - prev_l) > max_jump:
            step_target = prev_l + (max_jump if cur_l > prev_l else -max_jump)
            cur_l = min(valid_sorted, key=lambda x: (abs(x - step_target), abs(x - prev_l) == 0))

        cur_ev["lanes"] = [int(cur_l)]


def _enforce_rbn_lane_consistency(
    candidates: list[dict],
    expert_used_lanes: list[int],
    lanes_key: str = "lanes",
    max_window_span: int | None = None,
    min_shift_rest_ticks: int = GRID_HALF,
    instrument: str | None = None,
    difficulty: str | None = None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> None:
    """
    RBN / Magma 5-Lane Color Consistency Rule (4-Tier Priority List):
      1. Never emit a lane color unused on Expert.
      2. Ensure every lane color (0..4) used on Expert appears at least once on Hard, Medium, and Easy
         whenever the difficulty has enough events (`len(candidates) >= len(expert_used_lanes)`),
         scoring single-note placement candidates via `LANE_CONSISTENCY_4TIER_PRIORITY`:
           - Tier 1 (`unique_moment`, +40): intro/outro bar, first/last song event, long sustain (`>= 720`t), or solo peak.
           - Tier 2 (`infrequent_section_shift`, +30): phrase after `>= min_shift_rest_ticks` rest whose neighbors stay within `max_window_span`.
           - Tier 3 (`riff_end_variation`, +20): phrase-ending turnaround before a `>= 480`t gap or bar-end turnaround.
           - Tier 4 (`clean_transition`, +10): well-spaced clean transition (`dt_prev >= 480`, `dt_next >= 480`).
    """
    if not candidates or not expert_used_lanes:
        return
    exp_set = sorted(set(int(x) for x in expert_used_lanes if 0 <= int(x) <= 4))
    if not exp_set:
        return

    # Precompute legal 2-note / 3-note chord shapes from `exp_set` when instrument+difficulty are specified
    legal_chords_by_size: dict[int, list[list[int]]] = {}
    if instrument is not None and difficulty is not None:
        pairs = [
            [exp_set[i], exp_set[j]]
            for i in range(len(exp_set))
            for j in range(i + 1, len(exp_set))
            if is_legal_5lane_chord(instrument, difficulty, [exp_set[i], exp_set[j]])
        ]
        if pairs:
            legal_chords_by_size[2] = pairs
        triads = [
            [exp_set[i], exp_set[j], exp_set[k]]
            for i in range(len(exp_set))
            for j in range(i + 1, len(exp_set))
            for k in range(j + 1, len(exp_set))
            if is_legal_5lane_chord(instrument, difficulty, [exp_set[i], exp_set[j], exp_set[k]])
        ]
        if triads:
            legal_chords_by_size[3] = triads

    # 1. Clamp any non-Expert color to nearest Expert color without creating illegal chords
    for ev in candidates:
        cur = ev[lanes_key]
        if isinstance(cur, int):
            if cur not in exp_set:
                ev[lanes_key] = min(exp_set, key=lambda x: abs(x - cur))
        else:
            cur_list = sorted(set(int(x) for x in cur))
            mapped = sorted(set(x if x in exp_set else min(exp_set, key=lambda y: abs(y - x)) for x in cur_list))
            if (
                len(mapped) > 1
                and instrument is not None
                and difficulty is not None
                and not is_legal_5lane_chord(instrument, difficulty, mapped)
            ):
                orig_lo, orig_hi = cur_list[0], cur_list[-1]
                legal_pool = legal_chords_by_size.get(len(mapped)) or legal_chords_by_size.get(2)
                if legal_pool:
                    mapped = list(
                        min(
                            legal_pool,
                            key=lambda ch_l: (
                                abs(ch_l[0] - orig_lo) + abs(ch_l[-1] - orig_hi),
                                abs(ch_l[0] - orig_lo),
                                ch_l[-1] - ch_l[0],
                            ),
                        )
                    )
                else:
                    mapped = [mapped[0]]
            ev[lanes_key] = mapped

    # 2. Inject any missing Expert color onto the best-matching single-note candidate
    def _count_colors() -> dict[int, int]:
        cnts = {c: 0 for c in exp_set}
        for ev in candidates:
            cur = ev[lanes_key]
            vals = [cur] if isinstance(cur, int) else cur
            for v in vals:
                if v in cnts:
                    cnts[v] += 1
        return cnts

    color_counts = _count_colors()
    missing = [c for c in exp_set if color_counts.get(c, 0) == 0]
    if not missing:
        return

    n_cand = len(candidates)
    bar_t_lc = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))
    first_bar = int(candidates[0]["tick"]) // bar_t_lc
    last_bar = int(candidates[-1]["tick"]) // bar_t_lc

    used_override_indices: set[int] = set()
    # Process highest missing colors first (Orange 4, then Blue 3)
    for target_c in sorted(missing, reverse=True):
        best_idx = None
        best_score = -1e9
        for idx, ev in enumerate(candidates):
            if idx in used_override_indices:
                continue
            cur = ev[lanes_key]
            is_single = isinstance(cur, int) or len(cur) == 1
            if not is_single:
                continue
            cur_c = cur if isinstance(cur, int) else cur[0]
            # Do not wipe out the sole occurrence of another Expert color
            if color_counts.get(cur_c, 0) <= 1:
                continue

            t_ev = int(ev["tick"])
            bar_ev = t_ev // bar_t_lc
            src_lanes = ev.get("expert_src_lanes", [cur_c])
            has_exact_src = 1.0 if target_c in src_lanes else 0.0
            src_dist = min(abs(int(sl) - target_c) for sl in src_lanes) if src_lanes else abs(cur_c - target_c)

            dt_prev = (t_ev - int(candidates[idx - 1]["tick"])) if idx > 0 else (2 * bar_t_lc)
            dt_next = (int(candidates[idx + 1]["tick"]) - t_ev) if (idx + 1 < n_cand) else (2 * bar_t_lc)

            # Check active fret-window compatibility with continuous-phrase neighbors (< min_shift_rest_ticks)
            window_compat = True
            window_penalty = 0.0
            if max_window_span is not None:
                if idx > 0 and dt_prev < min_shift_rest_ticks:
                    prv_vals = candidates[idx - 1][lanes_key]
                    prv_list = [prv_vals] if isinstance(prv_vals, int) else list(prv_vals)
                    if any(abs(int(pv) - target_c) > max_window_span for pv in prv_list):
                        window_compat = False
                        window_penalty += 80.0
                if (idx + 1 < n_cand) and dt_next < min_shift_rest_ticks:
                    nxt_vals = candidates[idx + 1][lanes_key]
                    nxt_list = [nxt_vals] if isinstance(nxt_vals, int) else list(nxt_vals)
                    if any(abs(int(nv) - target_c) > max_window_span for nv in nxt_list):
                        window_compat = False
                        window_penalty += 80.0

            # Penalize creating a same-lane repeat across adjacent single notes (dt <= 480) with >= 2st pitch step
            p_ev_list = ev.get("pitches", [])
            if len(p_ev_list) == 1:
                p_ev_val = int(p_ev_list[0])
                if idx > 0 and dt_prev <= 480:
                    prv_v = candidates[idx - 1][lanes_key]
                    prv_l = [prv_v] if isinstance(prv_v, int) else list(prv_v)
                    prv_p = candidates[idx - 1].get("pitches", [])
                    if len(prv_l) == 1 and len(prv_p) == 1 and int(prv_l[0]) == target_c:
                        if abs(int(prv_p[0]) - p_ev_val) >= 2 and ((p_ev_val - int(prv_p[0])) % 12) != 0:
                            window_compat = False
                            window_penalty += 120.0
                if (idx + 1 < n_cand) and dt_next <= 480:
                    nxt_v = candidates[idx + 1][lanes_key]
                    nxt_l = [nxt_v] if isinstance(nxt_v, int) else list(nxt_v)
                    nxt_p = candidates[idx + 1].get("pitches", [])
                    if len(nxt_l) == 1 and len(nxt_p) == 1 and int(nxt_l[0]) == target_c:
                        if abs(int(nxt_p[0]) - p_ev_val) >= 2 and ((int(nxt_p[0]) - p_ev_val) % 12) != 0:
                            window_compat = False
                            window_penalty += 120.0

            # 4-Tier Priority Scoring (`LANE_CONSISTENCY_4TIER_PRIORITY`):
            tier_bonus = 0.0
            is_unique_moment = (
                idx == 0
                or idx == (n_cand - 1)
                or bar_ev == first_bar
                or bar_ev == last_bar
                or int(ev.get("unexp_dur", 0)) >= 720
                or bool(ev.get("is_solo", False))
            )
            is_section_shift = (dt_prev >= min_shift_rest_ticks or dt_next >= min_shift_rest_ticks) and window_compat
            is_riff_end = (dt_next >= GRID_4TH and (t_ev % bar_t_lc) >= max(GRID_4TH, bar_t_lc - GRID_4TH)) or (
                dt_next >= GRID_HALF and dt_prev <= GRID_4TH
            )
            is_clean_transition = dt_prev >= GRID_4TH and dt_next >= GRID_4TH

            if is_unique_moment and window_compat:
                tier_bonus = 40.0
            elif is_section_shift:
                tier_bonus = 30.0
            elif is_riff_end and window_compat:
                tier_bonus = 20.0
            elif is_clean_transition and window_compat:
                tier_bonus = 10.0
            elif is_unique_moment:
                tier_bonus = 8.0

            score = tier_bonus + (12.0 * has_exact_src) - (2.0 * float(src_dist)) - window_penalty
            if score > best_score:
                best_score = score
                best_idx = idx

        # Fallback if no single note had spare occurrences
        if best_idx is None:
            for idx, ev in enumerate(candidates):
                if idx in used_override_indices:
                    continue
                cur = ev[lanes_key]
                vals = [cur] if isinstance(cur, int) else list(cur)
                if len(vals) == 1 and len(candidates) >= len(exp_set):
                    cur_c = vals[0]
                    if color_counts.get(cur_c, 0) > 1:
                        best_idx = idx
                        break

        if best_idx is not None:
            cur = candidates[best_idx][lanes_key]
            old_c = cur if isinstance(cur, int) else cur[0]
            color_counts[old_c] = max(0, color_counts.get(old_c, 1) - 1)
            color_counts[target_c] = color_counts.get(target_c, 0) + 1
            if isinstance(cur, int):
                candidates[best_idx][lanes_key] = int(target_c)
            else:
                candidates[best_idx][lanes_key] = [int(target_c)]
            used_override_indices.add(best_idx)
        elif n_cand >= len(exp_set):
            # Chord-heavy fallback (e.g. PART KEYS Hard): inject missing `target_c` into a legal chord shape
            best_ch_idx: int | None = None
            best_ch_replacement: list[int] | None = None
            best_ch_score = -1e9
            for idx, ev in enumerate(candidates):
                if idx in used_override_indices:
                    continue
                cur = ev[lanes_key]
                vals = [cur] if isinstance(cur, int) else sorted(set(int(x) for x in cur))
                if len(vals) < 2:
                    continue
                pool_ch = [
                    ch_cand
                    for ch_cand in (legal_chords_by_size.get(len(vals)) or legal_chords_by_size.get(2) or [])
                    if target_c in ch_cand
                    and (max_window_span is None or (ch_cand[-1] - ch_cand[0]) <= max_window_span)
                    and all(color_counts.get(old_v, 0) > 1 for old_v in vals if old_v not in ch_cand)
                ]
                if not pool_ch:
                    continue
                src_lanes = ev.get("expert_src_lanes", vals)
                has_src = 1.0 if target_c in src_lanes else 0.0
                chosen_ch = min(
                    pool_ch,
                    key=lambda ch_c: (
                        abs(ch_c[0] - vals[0]) + abs(ch_c[-1] - vals[-1]),
                        ch_c[-1] - ch_c[0],
                    ),
                )
                sc_ch = (20.0 * has_src) - float(abs(chosen_ch[0] - vals[0]) + abs(chosen_ch[-1] - vals[-1]))
                if sc_ch > best_ch_score:
                    best_ch_score = sc_ch
                    best_ch_idx = idx
                    best_ch_replacement = list(chosen_ch)
            if best_ch_idx is not None and best_ch_replacement is not None:
                old_vals = list(candidates[best_ch_idx][lanes_key])
                for ov in old_vals:
                    color_counts[int(ov)] = max(0, color_counts.get(int(ov), 1) - 1)
                for nv in best_ch_replacement:
                    color_counts[int(nv)] = color_counts.get(int(nv), 0) + 1
                candidates[best_ch_idx][lanes_key] = best_ch_replacement
                used_override_indices.add(best_ch_idx)


def reduce_5lane_difficulties(
    resolved_events: list[dict],
    min_sustain_ticks: int = 360,
    sustain_gap_ticks: int = 120,
    tk: int = 1,
    ch: int = 1,
    medium_mode: str = "quarter",
    global_bpm: float | None = None,
    is_bass: bool = False,
    emit_ld_range_shift: bool = False,
    dial: int = DEFAULT_INSTRUMENT_DIAL,
    tick_to_bpm_fn=None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[list[NoteEvent], dict]:
    """
    v5.5.0 Unified RBN / C3 Multi-Difficulty Reducer for PART GUITAR & PART BASS:
      - Never stretches preceding notes when a note is removed on Hard, Medium, or Easy.
      - Hard (84-88):
          * Prohibits 3-note chords and Green+Orange ([0, 4] -> [0, 3] or [1, 4]).
          * Reduces chord-to-chord HOPOs into single-note-to-chord HOPOs.
          * Reduces 8th-note pickup chords before chord changes to single notes.
          * At global_bpm >= 130.0, wraps 8th-note Green <-> Orange (0 <-> 4) single-note jumps to Blue (3).
          * Thins continuous 8th-note runs by removing every 4th 8th note per half-measure (enforced strictly > 160 BPM and on full continuous bars).
          * Drops the 2nd or 3rd note of 16th-note triplets (dt == 80) to preserve triplet groove.
          * Re-wraps linear monotonic motion after thinning 16ths -> 8ths to eliminate unintended same-color repeats.
      - Medium (72-76):
          * Zero forced HOPOs (no MIDI 89/90 markers).
          * Prohibits [0, 3], [0, 4], [1, 4], and 3-note chords (shifts to 1-2 or 1-3 shapes on 0..3) and collapses rapid chord changes (dt < 480 or >= 170 BPM) to single notes.
          * Keeps only the downbeat of triplet patterns.
          * Pulls back sustains to leave a full 480-tick gap, stripping sustains < 480 ticks into 60-tick taps.
          * Smoothly re-wraps quarter-note monotonic runs without 3- or 4-lane jumps.
      - Easy (60-64):
          * Zero chords, zero forced HOPOs, 960-tick target spacing on strong beats, 480-tick sustain gaps (stripping < 480 ticks).
      - RBN Lane Consistency: Every lane color (0..4) used on Expert appears at least once on Hard, Medium, and Easy.
    """
    all_reduced_events = []
    counts = {
        "Hard": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0, "hopos": 0, "force_strums": 0},
        "Medium": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0, "orange_gems": 0},
        "Easy": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
    }

    if not resolved_events:
        return all_reduced_events, counts

    if global_bpm is None:
        if min_sustain_ticks <= 240 and sustain_gap_ticks <= 60:
            inferred_bpm = 65.0
        elif min_sustain_ticks <= 240:
            inferred_bpm = 90.0
        elif min_sustain_ticks >= 600:
            inferred_bpm = 175.0
        else:
            inferred_bpm = 120.0
    else:
        inferred_bpm = float(global_bpm)

    is_bass_track = bool(int(tk) == 2 or int(ch) == 2 or is_bass)
    dial_params = resolve_instrument_dial_params("BASS" if is_bass_track else "GUITAR", dial)
    hard_8th_thin_bpm = float(dial_params["hard_8th_thin_bpm"])
    hard_max_ratio = float(dial_params["hard_max_ratio"])
    med_max_ratio = float(dial_params["med_max_ratio"])
    easy_max_ratio = float(dial_params["easy_max_ratio"])
    expert_used_lanes = sorted(
        set(
            int(l)
            for ev in resolved_events
            for l in ev.get("lanes", [])
            if 0 <= int(l) <= 4
        )
    )

    bar_t_gb = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))

    def _bpm_for_ev(t_val: int, ev_fallback_bpm: float) -> float:
        if tick_to_bpm_fn is not None:
            try:
                return float(tick_to_bpm_fn(int(t_val)))
            except Exception:
                return float(ev_fallback_bpm)
        return float(ev_fallback_bpm)

    def _gap_bpm(t_start: int, dt_next_v: int | None, ev_fallback_bpm: float) -> float:
        b0 = _bpm_for_ev(t_start, ev_fallback_bpm)
        if dt_next_v is not None and tick_to_bpm_fn is not None:
            b1 = _bpm_for_ev(max(t_start, t_start + int(dt_next_v) - GRID_16TH), ev_fallback_bpm)
            return max(b0, b1)
        return b0

    # Pre-annotate unexpanded Expert durations & pitch proxies
    exp_annotated = []
    n_exp = len(resolved_events)
    for idx_e, ev in enumerate(resolved_events):
        t_e0 = int(ev["tick"])
        dt_exp = (int(resolved_events[idx_e + 1]["tick"]) - t_e0) if (idx_e + 1 < n_exp) else None
        ev_loc_bpm = _bpm_for_ev(t_e0, float(ev.get("local_bpm", inferred_bpm)))
        unexp_dur = _compute_unexpanded_expert_dur(ev, dt_exp, _gap_bpm(t_e0, dt_exp, ev_loc_bpm))
        exp_annotated.append((ev, unexp_dur, _extract_event_pitch_proxy(ev)))

    # Pre-identify 16th-note triplet groups (dt == 80, e.g. t0, t0+80, t0+160):
    # Drop the 2nd note (t0+80) when clearance to next note >= 160 ticks, else drop the 3rd note (t0+160).
    triplet_drop_indices: set[int] = set()
    triplet_keep_indices: set[int] = set()
    idx_t = 0
    while idx_t + 2 < n_exp:
        t0 = int(resolved_events[idx_t]["tick"])
        t1 = int(resolved_events[idx_t + 1]["tick"])
        t2 = int(resolved_events[idx_t + 2]["tick"])
        if (t1 - t0) == GRID_16TH_TRIPLET and (t2 - t1) == GRID_16TH_TRIPLET:
            t_after = int(resolved_events[idx_t + 3]["tick"]) if (idx_t + 3 < n_exp) else (t2 + GRID_4TH)
            triplet_keep_indices.add(idx_t)
            if (t_after - t2) >= GRID_8TH_TRIPLET:
                triplet_drop_indices.add(idx_t + 1)
                triplet_keep_indices.add(idx_t + 2)
            else:
                triplet_keep_indices.add(idx_t + 1)
                triplet_drop_indices.add(idx_t + 2)
            idx_t += 3
        else:
            idx_t += 1

    # ------------------------------------------
    # 1. HARD (MIDI 84-88)
    # ------------------------------------------
    HAND_BOX_WINDOW = 2 * bar_t_gb
    box_lanes: dict[int, list[int]] = {}
    for ev, _, _ in exp_annotated:
        b_idx = int(ev["tick"]) // HAND_BOX_WINDOW
        ev_l = [min(ev["lanes"])] if (is_bass_track and ev.get("lanes")) else ev["lanes"]
        box_lanes.setdefault(b_idx, []).extend(ev_l)
    box_bounds = {}
    for b_idx, l_list in box_lanes.items():
        if float(np.mean(l_list)) >= 2.25:
            box_bounds[b_idx] = (1, 4)
        else:
            box_bounds[b_idx] = (0, 3)

    hard_candidates = []
    last_hard_tick = -999999
    last_kept_exp_idx = -1
    for idx_e, (ev, unexp_dur, p_proxy) in enumerate(exp_annotated):
        if idx_e in triplet_drop_indices:
            continue
        t = int(ev["tick"])
        is_explicit_fs = bool(ev.get("is_force_strum", False)) or bool(ev.get("is_force_strum_leadin", False))
        is_triplet_survivor = idx_e in triplet_keep_indices
        if (
            is_triplet_survivor
            or (t % GRID_8TH == 0 and t > last_hard_tick)
            or (t - last_hard_tick >= GRID_8TH)
            or (is_explicit_fs and 0 < (t - last_hard_tick) <= int(ev.get("hopo_threshold_ticks", 120)))
        ):
            b_min, b_max = box_bounds.get(t // HAND_BOX_WINDOW, (0, 3))
            src_lanes = sorted(
                set(
                    int(x)
                    for x in ([min(ev["lanes"])] if (is_bass_track and ev.get("lanes")) else ev["lanes"])
                )
            )
            lanes = list(src_lanes)
            # Prohibit 3+ note chords on Hard
            if len(lanes) > 2:
                lanes = [lanes[0], lanes[-1]]
            # Prohibit Green + Orange ([0, 4]) on Hard -> replace with [0, 3] or [1, 4]
            if len(lanes) >= 2 and lanes[0] == 0 and lanes[-1] == 4:
                lanes = [1, 4] if b_min >= 1 else [0, 3]
            if len(lanes) >= 2 and lanes[0] == lanes[-1]:
                lanes = [lanes[0]]

            # Detect monotonic contour across dropped intermediate 16th note(s) when pitch_proxy is absent
            dropped_dir = 0
            if last_kept_exp_idx >= 0 and (idx_e - last_kept_exp_idx) == 2 and len(src_lanes) == 1:
                prev_src = resolved_events[last_kept_exp_idx]["lanes"]
                mid_src = resolved_events[last_kept_exp_idx + 1]["lanes"]
                if len(prev_src) == 1 and len(mid_src) == 1:
                    l_a, l_b, l_c = int(prev_src[0]), int(mid_src[0]), int(src_lanes[0])
                    if l_a == l_c and l_b != l_a:
                        # Classic wrapped 16th scale: e.g. Y(2) -> R(1) -> Y(2) or Y(2) -> B(3) -> Y(2)
                        dropped_dir = -1 if l_b < l_a else 1

            hard_candidates.append(
                {
                    "tick": t,
                    "lanes": lanes,
                    "expert_src_lanes": src_lanes,
                    "pitches": list(ev.get("pitches", [])),
                    "hand_box": (b_min, b_max),
                    "unexp_dur": unexp_dur,
                    "pitch_proxy": p_proxy,
                    "dropped_contour_dir": dropped_dir,
                    "attack_rms": float(ev.get("attack_rms", 1.0)),
                    "was_hopo": bool(ev.get("is_hopo", False)),
                    "was_force_strum": bool(ev.get("is_force_strum", False)),
                    "was_force_strum_leadin": bool(ev.get("is_force_strum_leadin", False)),
                    "is_palm_mute": bool(ev.get("is_palm_mute", False)),
                    "has_sharp_flux": bool(ev.get("has_sharp_flux", False)),
                    "env_trough_ratio": float(ev.get("env_trough_ratio", 0.0)),
                    "hopo_threshold_ticks": int(ev.get("hopo_threshold_ticks", 120)),
                    "local_bpm": _bpm_for_ev(t, float(ev.get("local_bpm", inferred_bpm))),
                    "is_legato_shift": bool(ev.get("is_legato_shift", False)),
                    "is_trill": bool(ev.get("is_trill", False)),
                    "is_triplet_survivor": is_triplet_survivor,
                }
            )
            last_hard_tick = t
            last_kept_exp_idx = idx_e

    # Strip fast 16th single-note pickups before chords (preserving explicit triplet survivors)
    pickup_filtered = []
    for i, hev in enumerate(hard_candidates):
        t = hev["tick"]
        if (not hev.get("is_triplet_survivor", False)) and (i + 1 < len(hard_candidates)):
            dt_next = hard_candidates[i + 1]["tick"] - t
            if dt_next <= GRID_16TH and len(hard_candidates[i + 1]["lanes"]) > 1 and len(hev["lanes"]) == 1:
                continue
        pickup_filtered.append(hev)

    by_measure: dict[int, list[dict]] = {}
    meas_med_rms: dict[int, float] = {}
    for hev in pickup_filtered:
        m = hev["tick"] // bar_t_gb
        by_measure.setdefault(m, []).append(hev)
    for m, m_evs in by_measure.items():
        meas_med_rms[m] = float(np.median([float(e.get("attack_rms", 1.0)) for e in m_evs]))

    # Thin continuous 8th-note runs by removing every 4th 8th note per half-measure:
    # - Always active on full continuous 8th bars (>= 6 notes in 4/4, >= 5 in 3/4 or 6/8)
    # - At global_bpm > hard_8th_thin_bpm (160.0 at dial=5), active on ANY continuous 4-note half-measure 8th run
    filtered_hard_candidates = []
    min_full_8th_bar = max(4, int(round(6.0 * float(bar_t_gb) / float(TICKS_PER_MEASURE))))
    for m in sorted(by_measure.keys()):
        m_events = by_measure[m]
        fast_bpm_bar = any(
            float(e.get("local_bpm", inferred_bpm)) > hard_8th_thin_bpm for e in m_events
        ) or (inferred_bpm > hard_8th_thin_bpm)
        if len(m_events) >= min_full_8th_bar and bar_t_gb >= TICKS_PER_MEASURE:
            for idx_m, mev in enumerate(m_events):
                offset = mev["tick"] % bar_t_gb
                # Thin the 4th 8th-note per half-measure (720, 1680) without ever deleting Beat 3 (offset 960) or strong beats
                if offset in (720, 1680) or (idx_m in (3, 7) and offset not in (0, 480, 960, 1440)):
                    if len(mev["lanes"]) == 1 or offset in (720, 1680):
                        continue
                filtered_hard_candidates.append(mev)
        elif len(m_events) >= min_full_8th_bar:
            for idx_m, mev in enumerate(m_events):
                offset = mev["tick"] % bar_t_gb
                if (offset % GRID_4TH != 0) and (offset == bar_t_gb - GRID_8TH or idx_m == 3):
                    if len(mev["lanes"]) == 1:
                        continue
                filtered_hard_candidates.append(mev)
        elif fast_bpm_bar and len(m_events) >= 4 and bar_t_gb >= TICKS_PER_MEASURE:
            # Check each half-measure (0..959 and 960..1919) for 4 continuous 8th notes
            for half_start in (0, GRID_HALF):
                half_evs = [
                    e for e in m_events
                    if half_start <= (e["tick"] % bar_t_gb) < (half_start + GRID_HALF)
                ]
                is_cont_4 = (
                    len(half_evs) == 4
                    and all(
                        (half_evs[k + 1]["tick"] - half_evs[k]["tick"]) == GRID_8TH
                        for k in range(3)
                    )
                )
                for k_h, hev_h in enumerate(half_evs):
                    if is_cont_4 and k_h == 3:
                        continue
                    filtered_hard_candidates.append(hev_h)
        else:
            filtered_hard_candidates.extend(m_events)

    # No Orphaned 8th Double-Taps on Hard
    if len(filtered_hard_candidates) > 4:
        no_orphan_hard = []
        n_hc = len(filtered_hard_candidates)
        for idx_h, hev in enumerate(filtered_hard_candidates):
            t = hev["tick"]
            if (
                (not hev.get("is_triplet_survivor", False))
                and (t % GRID_4TH) == GRID_8TH
                and idx_h > 0
            ):
                prev_t = filtered_hard_candidates[idx_h - 1]["tick"]
                next_t = filtered_hard_candidates[idx_h + 1]["tick"] if (idx_h + 1) < n_hc else 99999999
                if (t - prev_t) == GRID_8TH and (next_t - t) >= GRID_4TH:
                    m_med = meas_med_rms.get(t // bar_t_gb, 1.0)
                    if float(hev.get("attack_rms", 1.0)) < 1.35 * m_med:
                        continue
            no_orphan_hard.append(hev)
        filtered_hard_candidates = no_orphan_hard

    # Goldilocks Hard density cap at hard_max_ratio (0.84 at dial=5) * Expert when Expert has > 60 onsets
    if len(resolved_events) > 60:
        max_hard = int(round(len(resolved_events) * hard_max_ratio))
        filtered_hard_candidates = _thin_candidates_to_cap(
            filtered_hard_candidates, max_hard, primary_grid=GRID_4TH
        )
    elif len(resolved_events) > 2 and len(filtered_hard_candidates) >= len(resolved_events):
        drop_idx = next(
            (
                idx
                for idx in range(len(filtered_hard_candidates) - 1, -1, -1)
                if filtered_hard_candidates[idx]["tick"] % GRID_4TH != 0
                and not filtered_hard_candidates[idx].get("is_triplet_survivor", False)
                and not filtered_hard_candidates[idx].get("was_force_strum", False)
                and not filtered_hard_candidates[idx].get("was_force_strum_leadin", False)
                and not filtered_hard_candidates[idx].get("was_hopo", False)
            ),
            next(
                (
                    idx
                    for idx in range(len(filtered_hard_candidates) - 1, -1, -1)
                    if filtered_hard_candidates[idx]["tick"] % GRID_4TH != 0
                ),
                len(filtered_hard_candidates) - 1,
            ),
        )
        filtered_hard_candidates.pop(drop_idx)

    hard_candidates = filtered_hard_candidates

    # Post-thinning Hard chord & single-note ergonomic rules:
    # 1) Reduce chord-to-chord HOPOs into single-note-to-chord HOPOs (collapse preceding chord to single note)
    # 2) Reduce 8th-note pickup chords before chord changes to single notes
    for i in range(len(hard_candidates) - 1):
        cur_ev = hard_candidates[i]
        nxt_ev = hard_candidates[i + 1]
        cur_l = cur_ev["lanes"]
        nxt_l = nxt_ev["lanes"]
        dt_h = int(nxt_ev["tick"]) - int(cur_ev["tick"])
        hopo_th = int(nxt_ev.get("hopo_threshold_ticks", 160))
        if len(cur_l) > 1 and len(nxt_l) > 1 and cur_l != nxt_l:
            is_chord_to_chord_hopo = bool(nxt_ev.get("was_hopo", False)) or (0 < dt_h <= hopo_th)
            is_8th_pickup_chord = 0 < dt_h <= GRID_8TH
            if is_chord_to_chord_hopo or is_8th_pickup_chord:
                cur_ev["lanes"] = [int(nxt_l[0]) if is_8th_pickup_chord and not is_chord_to_chord_hopo else int(cur_l[0])]

    _gb_hard_prof = DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"]["HARD"]
    _gb_med_prof = DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"]["MEDIUM"]
    _gb_easy_prof = DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"]["EASY"]
    hard_wrap_go_bpm = float(_gb_hard_prof["wrap_8th_go_jump_to_gb_at_bpm"])
    med_retain_chords_below_bpm = float(_gb_med_prof["retain_hard_chords_below_bpm"])
    med_min_rest_shift = int(_gb_med_prof["min_rest_before_window_shift_ticks"])
    med_active_span = int(_gb_med_prof["active_fret_count"]) - 1
    easy_min_rest_shift = int(_gb_easy_prof["min_rest_before_window_shift_ticks"])
    easy_active_span = int(_gb_easy_prof["active_fret_count"]) - 1

    # 3) At global_bpm >= 130.0 (from DIFFICULTY_REDUCTION_PROFILES), wrap 8th-note Green <-> Orange jumps to Blue (3)
    for i in range(1, len(hard_candidates)):
        prev_ev = hard_candidates[i - 1]
        cur_ev = hard_candidates[i]
        if len(prev_ev["lanes"]) == 1 and len(cur_ev["lanes"]) == 1:
            dt_h = int(cur_ev["tick"]) - int(prev_ev["tick"])
            loc_bpm = max(inferred_bpm, float(cur_ev.get("local_bpm", inferred_bpm)))
            if loc_bpm >= hard_wrap_go_bpm and 0 < dt_h <= GRID_8TH:
                pl, cl = int(prev_ev["lanes"][0]), int(cur_ev["lanes"][0])
                if pl == 0 and cl == 4:
                    cur_ev["lanes"] = [3]
                elif pl == 4 and cl == 0:
                    prev_ev["lanes"] = [3]

    # 4) Re-Wrap Linear Motion on Hard after thinning 16th notes to 8th notes
    _rewrap_monotonic_single_notes(
        hard_candidates,
        allowed_lanes=expert_used_lanes if expert_used_lanes else [0, 1, 2, 3, 4],
        max_step_dt=GRID_8TH,
        max_jump=3 if inferred_bpm >= hard_wrap_go_bpm else 4,
    )

    # Re-verify >= 130 BPM 0 <-> 4 single-note wrap after linear re-wrap
    for i in range(1, len(hard_candidates)):
        prev_ev = hard_candidates[i - 1]
        cur_ev = hard_candidates[i]
        if len(prev_ev["lanes"]) == 1 and len(cur_ev["lanes"]) == 1:
            dt_h = int(cur_ev["tick"]) - int(prev_ev["tick"])
            loc_bpm = max(inferred_bpm, float(cur_ev.get("local_bpm", inferred_bpm)))
            if loc_bpm >= hard_wrap_go_bpm and 0 < dt_h <= GRID_8TH:
                pl, cl = int(prev_ev["lanes"][0]), int(cur_ev["lanes"][0])
                if pl == 0 and cl == 4:
                    cur_ev["lanes"] = [3]
                elif pl == 4 and cl == 0:
                    cur_ev["lanes"] = [3] if i > 1 and int(hard_candidates[i - 2]["lanes"][0]) == 3 else [0]
                    if prev_ev["lanes"] == [4] and cur_ev["lanes"] == [0]:
                        prev_ev["lanes"] = [3]

    # 5) Enforce RBN Lane Consistency on Hard
    _enforce_rbn_lane_consistency(
        hard_candidates,
        expert_used_lanes,
        lanes_key="lanes",
        instrument=("PART BASS" if is_bass else "PART GUITAR"),
        difficulty="HARD",
        ticks_per_measure=bar_t_gb,
    )
    # Re-guard >= 130 BPM 8th-note 0 <-> 4 single-note jumps if lane consistency touched an endpoint
    hard_color_counts: dict[int, int] = {}
    for hev_c in hard_candidates:
        for ln_c in hev_c["lanes"]:
            hard_color_counts[int(ln_c)] = hard_color_counts.get(int(ln_c), 0) + 1
    for i in range(1, len(hard_candidates)):
        prev_ev = hard_candidates[i - 1]
        cur_ev = hard_candidates[i]
        if len(prev_ev["lanes"]) == 1 and len(cur_ev["lanes"]) == 1:
            dt_h = int(cur_ev["tick"]) - int(prev_ev["tick"])
            loc_bpm = max(inferred_bpm, float(cur_ev.get("local_bpm", inferred_bpm)))
            if loc_bpm >= hard_wrap_go_bpm and 0 < dt_h <= GRID_8TH:
                pl, cl = int(prev_ev["lanes"][0]), int(cur_ev["lanes"][0])
                if pl == 0 and cl == 4 and hard_color_counts.get(4, 0) > 1:
                    cur_ev["lanes"] = [3]
                    hard_color_counts[4] -= 1
                    hard_color_counts[3] = hard_color_counts.get(3, 0) + 1
                elif pl == 4 and cl == 0 and hard_color_counts.get(4, 0) > 1:
                    prev_ev["lanes"] = [3]
                    hard_color_counts[4] -= 1
                    hard_color_counts[3] = hard_color_counts.get(3, 0) + 1

    prev_hard_t = -999999
    prev_hard_lanes: list[int] = []
    prev_hard_sharp = False
    prev_hard_pm = False
    prev_hard_rms = 1.0
    consec_hard_hopos = 0
    for i, hev in enumerate(hard_candidates):
        t = int(hev["tick"])
        lanes = list(hev["lanes"])
        dur = int(hev["unexp_dur"])
        loc_bpm = float(hev.get("local_bpm", inferred_bpm))
        dt_next_h = (int(hard_candidates[i + 1]["tick"]) - t) if (i + 1 < len(hard_candidates)) else None

        final_L, is_sus, _ = compute_cat_sustain_duration(
            raw_dur=dur,
            dt_to_next=dt_next_h,
            local_bpm=_gap_bpm(t, dt_next_h, loc_bpm),
            difficulty="Hard",
        )

        # Single-note-to-single-note or single-note-to-chord HOPOs allowed on Hard (never chord-to-chord HOPOs)
        can_hard_hopo = (
            i > 0
            and len(prev_hard_lanes) == 1
            and (
                (len(lanes) == 1 and lanes != prev_hard_lanes)
                or (len(lanes) > 1 and bool(hev.get("was_hopo", False)) and prev_hard_lanes[0] not in lanes)
            )
        )
        if can_hard_hopo:
            dt_h = t - prev_hard_t
            hopo_thresh = int(hev.get("hopo_threshold_ticks", 160))
            attack_ratio_h = float(hev.get("attack_rms", 1.0)) / max(prev_hard_rms, 1e-6)
            is_repick_gallop = (
                (not is_bass_track)
                and len(lanes) == 1
                and bool(hev.get("has_sharp_flux", False))
                and prev_hard_sharp
                and bool(hev.get("is_palm_mute", False))
                and prev_hard_pm
            )
            is_offbeat_to_downbeat = (
                (not is_bass_track)
                and len(lanes) == 1
                and (not bool(hev.get("is_trill", False)))
                and ((prev_hard_t % TICKS_PER_BEAT) != 0)
                and ((t % bar_t_gb) == 0)
                and (bool(hev.get("has_sharp_flux", False)) or attack_ratio_h >= 1.20)
            )
            if 0 < dt_h <= hopo_thresh and (is_repick_gallop or is_offbeat_to_downbeat):
                all_reduced_events.append(
                    NoteEvent(t=t, n=PITCH_HARD_STRUM, L=final_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                counts["Hard"]["force_strums"] += 1
                consec_hard_hopos = 0
            elif (
                (0 < dt_h <= hopo_thresh and (bool(hev.get("was_hopo", False)) or attack_ratio_h < 1.35))
                or (
                    hopo_thresh < dt_h <= GRID_8TH
                    and (
                        (
                            loc_bpm < 115.0
                            and float(hev.get("env_trough_ratio", 0.0)) >= 0.45
                            and not bool(hev.get("has_sharp_flux", False))
                        )
                        or bool(hev.get("is_legato_shift", False))
                        or bool(hev.get("was_hopo", False))
                    )
                )
            ) and consec_hard_hopos < 3:
                all_reduced_events.append(
                    NoteEvent(t=t, n=PITCH_HARD_HOPO, L=final_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                counts["Hard"]["hopos"] += 1
                consec_hard_hopos += 1
            else:
                consec_hard_hopos = 0
        else:
            consec_hard_hopos = 0

        for lane in lanes:
            all_reduced_events.append(
                NoteEvent(
                    t=t,
                    n=Pitch(DIFF_BASE_PITCH["Hard"] + int(lane)),
                    L=final_L,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )

        counts["Hard"]["onsets"] += 1
        counts["Hard"]["gems"] += len(lanes)
        if len(lanes) > 1:
            counts["Hard"]["chords"] += 1
        if is_sus:
            counts["Hard"]["sustains"] += 1

        prev_hard_t = t
        prev_hard_lanes = lanes
        prev_hard_sharp = bool(hev.get("has_sharp_flux", False))
        prev_hard_pm = bool(hev.get("is_palm_mute", False))
        prev_hard_rms = float(hev.get("attack_rms", 1.0))

    # ------------------------------------------
    # Auto-detect dominant beat phase (`phase_off` in {0, 120, 160, 240, 320, 360}) across Expert onsets
    # ------------------------------------------
    exp_ticks = [int(ev["tick"]) for ev in resolved_events]
    candidate_phases = (0, 120, 240, 360, 160, 320)
    best_phase_score = -1
    phase_off = 0
    for cp in candidate_phases:
        q_hits = sum(1 for tk_e in exp_ticks if ((tk_e - cp) % GRID_4TH) == 0)
        e_hits = sum(1 for tk_e in exp_ticks if ((tk_e - cp) % GRID_8TH) == 0)
        score = 2 * q_hits + e_hits
        if cp == 0:
            best_phase_score = score
            phase_off = 0
        elif score > int(1.15 * max(best_phase_score, 1)):
            best_phase_score = score
            phase_off = cp

    h0_hits = sum(1 for tk_e in exp_ticks if ((tk_e - phase_off) % GRID_HALF) == 0)
    h1_hits = sum(1 for tk_e in exp_ticks if ((tk_e - (phase_off + GRID_4TH)) % GRID_HALF) == 0)
    half_phase_off = (phase_off + GRID_4TH) if (h1_hits > int(1.15 * max(h0_hits, 1))) else phase_off

    def _to_med_lanes(src_l: list[int], win_lo: int = 0) -> list[int]:
        win_hi = min(4, int(win_lo) + 3)
        if len(src_l) > 1:
            raw_span = src_l[-1] - src_l[0]
            target_span = 1 if raw_span == 1 else 2
            l_lo = int(np.clip(src_l[0], win_lo, win_hi - target_span))
            l_hi = min(win_hi, l_lo + target_span)
            return [int(l_lo), int(l_hi)]
        return [int(np.clip(int(src_l[0]), win_lo, win_hi))]

    # ------------------------------------------
    # 2. MEDIUM & 3. EASY Candidate Selection (Phase-Aligned + Elapsed-Tick Retention + Floor/Monotonicity)
    # ------------------------------------------
    filtered_med_candidates = []
    last_med_tick_filter = -999999
    eighths_in_measure: dict[int, int] = {}
    occupied_quarter_ticks = set(
        int(ev["tick"]) for ev in resolved_events if ((int(ev["tick"]) - phase_off) % GRID_4TH) == 0
    )

    for i, (ev, unexp_dur, p_proxy) in enumerate(exp_annotated):
        t = int(ev["tick"])
        t_rel = t - phase_off
        dt_since_med = t - last_med_tick_filter
        dt_next = int(resolved_events[i + 1]["tick"]) - t if i + 1 < len(resolved_events) else 999999
        next_is_imminent_quarter = (
            (i + 1 < len(resolved_events))
            and (dt_next <= GRID_16TH)
            and (((int(resolved_events[i + 1]["tick"]) - phase_off) % GRID_4TH) == 0)
        )
        # Elapsed-tick melodic retention: never drop a note solely for off-phase grid alignment after >= 480 ticks
        elapsed_quarter_due = (dt_since_med >= GRID_4TH) and (not next_is_imminent_quarter)

        # Keep ONLY the downbeat of triplet patterns on Medium unless >= 480 ticks have elapsed
        if _is_offbeat_triplet_tick(t_rel) and not elapsed_quarter_due:
            continue

        src_lanes = sorted(
            set(
                int(x)
                for x in ([min(ev["lanes"])] if (is_bass_track and ev.get("lanes")) else ev["lanes"])
            )
        )
        orig_lanes = list(src_lanes)
        meas_idx = max(0, t_rel) // bar_t_gb

        is_quarter_slot = (((t_rel % GRID_4TH) == 0) and (dt_since_med >= GRID_8TH)) or elapsed_quarter_due

        is_riff_or_hook_8th = False
        if (
            not is_quarter_slot
            and ((t_rel % GRID_8TH) == 0)
            and (dt_since_med >= GRID_8TH)
            and eighths_in_measure.get(meas_idx, 0) < 1
            and ((t + GRID_8TH) in occupied_quarter_ticks)
        ):
            has_riff_priority = (
                (ev.get("riff_cluster_id") is not None)
                or bool(ev.get("is_hopo", False))
                or bool(ev.get("is_banjo", False))
                or bool(ev.get("is_hook", False))
                or (dt_next <= GRID_8TH)
                or (len(orig_lanes) == 1)
            )
            if has_riff_priority:
                is_riff_or_hook_8th = True

        if is_quarter_slot or is_riff_or_hook_8th:
            force_single_8th = False
            if is_riff_or_hook_8th and not is_quarter_slot:
                eighths_in_measure[meas_idx] = eighths_in_measure.get(meas_idx, 0) + 1
                force_single_8th = True
                if len(orig_lanes) > 1:
                    orig_lanes = [orig_lanes[0]]

            orig_lanes = _to_med_lanes(orig_lanes)
            filtered_med_candidates.append(
                {
                    "tick": t,
                    "lanes": orig_lanes,
                    "expert_src_lanes": src_lanes,
                    "pitches": list(ev.get("pitches", [])),
                    "force_single_8th": force_single_8th,
                    "unexp_dur": unexp_dur,
                    "pitch_proxy": p_proxy,
                    "local_bpm": _bpm_for_ev(t, float(ev.get("local_bpm", inferred_bpm))),
                    "is_solo": bool(ev.get("is_solo", False)),
                }
            )
            last_med_tick_filter = t

    easy_candidates = []
    last_easy_tick = -999999
    for i, (ev, unexp_dur, p_proxy) in enumerate(exp_annotated):
        t = int(ev["tick"])
        dt_since_easy = t - last_easy_tick
        dt_next = int(resolved_events[i + 1]["tick"]) - t if i + 1 < len(resolved_events) else 999999
        next_is_imminent_half = (
            (i + 1 < len(resolved_events))
            and (dt_next <= GRID_8TH)
            and (((int(resolved_events[i + 1]["tick"]) - half_phase_off) % GRID_HALF) == 0)
        )
        # Elapsed-tick melodic retention on Easy: never drop an onset after >= 960 ticks (1/2 note)
        elapsed_half_due = (dt_since_easy >= GRID_HALF) and (not next_is_imminent_half)
        if _is_offbeat_triplet_tick(t - phase_off) and not elapsed_half_due:
            continue

        is_half_slot = (((t - half_phase_off) % GRID_HALF == 0) and (dt_since_easy >= GRID_4TH)) or elapsed_half_due
        if is_half_slot:
            src_lanes = sorted(
                set(
                    int(x)
                    for x in ([min(ev["lanes"])] if (is_bass_track and ev.get("lanes")) else ev["lanes"])
                )
            )
            lowest_lane = src_lanes[0]
            easy_lane = min(lowest_lane, 2)
            easy_candidates.append(
                {
                    "tick": t,
                    "lanes": [int(easy_lane)],
                    "expert_src_lanes": src_lanes,
                    "pitches": list(ev.get("pitches", [])),
                    "unexp_dur": unexp_dur,
                    "pitch_proxy": p_proxy,
                    "local_bpm": _bpm_for_ev(t, float(ev.get("local_bpm", inferred_bpm))),
                    "is_solo": bool(ev.get("is_solo", False)),
                }
            )
            last_easy_tick = t

    n_hard = len(hard_candidates)

    # Cap & Floor Easy (`25%-easy_max_ratio` of Hard, floor >= int(0.28 * len(hard_candidates)))
    if n_hard > 20:
        max_easy_cap = max(int(0.28 * n_hard) + 1, int(round(easy_max_ratio * n_hard)))
        easy_candidates = _thin_candidates_to_cap(
            easy_candidates, max_easy_cap, primary_grid=GRID_HALF, phase_off=half_phase_off
        )
    if n_hard >= 4:
        min_easy_floor = min(max(1, n_hard - 2), int(0.28 * n_hard))
        if len(easy_candidates) < min_easy_floor:
            easy_ticks_set = {int(e["tick"]) for e in easy_candidates}
            for min_gap_e in (GRID_HALF, GRID_4TH, GRID_8TH):
                if len(easy_candidates) >= min_easy_floor:
                    break
                ordered_hard_e = sorted(
                    hard_candidates,
                    key=lambda h: (
                        0
                        if ((int(h["tick"]) - half_phase_off) % GRID_HALF == 0)
                        else (1 if ((int(h["tick"]) - phase_off) % GRID_4TH == 0) else 2),
                        int(h["tick"]),
                    ),
                )
                for hev in ordered_hard_e:
                    if len(easy_candidates) >= min_easy_floor:
                        break
                    ht = int(hev["tick"])
                    if ht in easy_ticks_set:
                        continue
                    if all(abs(ht - et) >= min_gap_e for et in easy_ticks_set):
                        src_l = list(hev.get("expert_src_lanes") or hev["lanes"])
                        easy_candidates.append(
                            {
                                "tick": ht,
                                "lanes": [min(int(src_l[0]), 2)],
                                "expert_src_lanes": src_l,
                                "unexp_dur": int(hev["unexp_dur"]),
                                "pitch_proxy": hev.get("pitch_proxy"),
                                "local_bpm": float(hev.get("local_bpm", inferred_bpm)),
                            }
                        )
                        easy_ticks_set.add(ht)
            easy_candidates.sort(key=lambda e: int(e["tick"]))

    # Cap, De-Orphan, & Floor Medium (`45%-med_max_ratio` of Hard, floor >= max(int(0.48 * Hard), int(1.35 * Easy)), < Hard)
    med_candidates = filtered_med_candidates
    if n_hard > 20:
        max_med = min(
            n_hard - 1,
            max(int(0.48 * n_hard), int(1.35 * len(easy_candidates)), int(round(med_max_ratio * n_hard))),
        )
        med_candidates = _thin_candidates_to_cap(
            med_candidates, max_med, primary_grid=GRID_4TH, phase_off=phase_off
        )
    elif n_hard > 2 and len(med_candidates) >= n_hard:
        n_excess = (len(med_candidates) - n_hard) + 1
        offbeat_indices = [idx for idx, e in enumerate(med_candidates) if ((int(e["tick"]) - phase_off) % GRID_4TH) != 0]
        if len(offbeat_indices) < n_excess:
            offbeat_indices = [
                idx for idx, e in enumerate(med_candidates) if ((int(e["tick"]) - phase_off) % bar_t_gb) != 0
            ]
        drop_set = set(offbeat_indices[-n_excess:]) if offbeat_indices else {len(med_candidates) - 1}
        med_candidates = [e for idx, e in enumerate(med_candidates) if idx not in drop_set]

    if len(med_candidates) > 2:
        no_orphan_med = []
        n_mc = len(med_candidates)
        for idx_m, mev in enumerate(med_candidates):
            t = int(mev["tick"])
            prev_t = int(med_candidates[idx_m - 1]["tick"]) if idx_m > 0 else -999999
            next_t = int(med_candidates[idx_m + 1]["tick"]) if (idx_m + 1) < n_mc else 99999999
            if (((t - phase_off) % GRID_4TH) == GRID_8TH) and (t - prev_t == GRID_8TH) and (next_t - t >= GRID_4TH):
                continue
            no_orphan_med.append(mev)
        med_candidates = no_orphan_med

    if n_hard >= 3:
        min_med_floor = min(n_hard - 1, max(int(0.48 * n_hard), int(1.35 * len(easy_candidates))))
        if len(med_candidates) < min_med_floor:
            med_ticks_set = {int(e["tick"]) for e in med_candidates}
            for min_gap_m in (GRID_4TH, GRID_8TH, GRID_16TH):
                if len(med_candidates) >= min_med_floor:
                    break
                ordered_hard_m = sorted(
                    hard_candidates,
                    key=lambda h: (
                        0
                        if ((int(h["tick"]) - phase_off) % GRID_4TH == 0)
                        else (1 if ((int(h["tick"]) - phase_off) % GRID_8TH == 0) else 2),
                        int(h["tick"]),
                    ),
                )
                for hev in ordered_hard_m:
                    if len(med_candidates) >= min_med_floor:
                        break
                    ht = int(hev["tick"])
                    if ht in med_ticks_set:
                        continue
                    if all(abs(ht - mt) >= min_gap_m for mt in med_ticks_set):
                        src_l = list(hev.get("expert_src_lanes") or hev["lanes"])
                        force_s = ((ht - phase_off) % GRID_4TH) != 0
                        med_l = _to_med_lanes([src_l[0]] if force_s else src_l)
                        med_candidates.append(
                            {
                                "tick": ht,
                                "lanes": med_l,
                                "expert_src_lanes": src_l,
                                "force_single_8th": force_s,
                                "unexp_dur": int(hev["unexp_dur"]),
                                "pitch_proxy": hev.get("pitch_proxy"),
                                "local_bpm": float(hev.get("local_bpm", inferred_bpm)),
                            }
                        )
                        med_ticks_set.add(ht)
            med_candidates.sort(key=lambda e: int(e["tick"]))

    # Final strict monotonicity guard across Hard >= Medium >= Easy onsets
    if n_hard >= 1 and len(med_candidates) > n_hard:
        med_candidates = _thin_candidates_to_cap(
            med_candidates, n_hard, primary_grid=GRID_4TH, phase_off=phase_off
        )
    if len(med_candidates) > 1 and len(easy_candidates) >= len(med_candidates):
        max_easy_mono = max(1, len(med_candidates) - 1)
        easy_candidates = _thin_candidates_to_cap(
            easy_candidates, max_easy_mono, primary_grid=GRID_HALF, phase_off=half_phase_off
        )
    elif len(med_candidates) == 1 and len(easy_candidates) > 1:
        easy_candidates = easy_candidates[:1]

    # Medium 4-fret active window assignment (`G-R-Y-B` 0..3 or `R-Y-B-O` 1..4 after >= 1/2-bar rest)
    med_phrases: list[list[dict]] = []
    for mev in med_candidates:
        if not med_phrases or (int(mev["tick"]) - int(med_phrases[-1][-1]["tick"])) >= med_min_rest_shift:
            med_phrases.append([mev])
        else:
            med_phrases[-1].append(mev)

    for p_evs in med_phrases:
        p_src = [int(l) for e in p_evs for l in e.get("expert_src_lanes", e["lanes"])]
        if p_src and (4 in p_src) and ((0 not in p_src) or float(np.mean(p_src)) >= 2.65):
            win_lo_m = 1
        else:
            win_lo_m = 0
        for e in p_evs:
            raw_src = list(e.get("expert_src_lanes") or e["lanes"])
            use_src = [raw_src[0]] if e.get("force_single_8th", False) else raw_src
            e["lanes"] = _to_med_lanes(use_src, win_lo=win_lo_m)
            e["active_win_lo"] = win_lo_m
        win_allowed_m = [c for c in expert_used_lanes if win_lo_m <= c <= (win_lo_m + med_active_span)] or list(
            range(win_lo_m, win_lo_m + med_active_span + 1)
        )
        _rewrap_monotonic_single_notes(
            p_evs,
            allowed_lanes=win_allowed_m,
            max_step_dt=GRID_4TH,
            max_jump=2,
        )

    # Retain Hard 2-note chords below `med_retain_chords_below_bpm`; collapse chords at >= threshold or dt < 480t
    prev_med_chord_t = -999999
    prev_med_chord_lanes: list[int] | None = None
    for mev in med_candidates:
        t = int(mev["tick"])
        lanes = mev["lanes"]
        loc_bpm = max(inferred_bpm, float(mev.get("local_bpm", inferred_bpm)))
        if len(lanes) > 1:
            dt_c = t - prev_med_chord_t
            if loc_bpm >= med_retain_chords_below_bpm or dt_c < GRID_4TH:
                mev["lanes"] = [int(lanes[0])]
            elif (
                loc_bpm >= 135.0
                and prev_med_chord_lanes is not None
                and list(lanes) != prev_med_chord_lanes
                and dt_c < GRID_HALF
            ):
                mev["lanes"] = [int(lanes[0])]
            else:
                prev_med_chord_t = t
                prev_med_chord_lanes = list(lanes)

    # Cap Medium chord count to never exceed Hard chord count
    hard_chord_cap = int(counts["Hard"]["chords"])
    med_chord_indices = [idx_mc for idx_mc, mev in enumerate(med_candidates) if len(mev["lanes"]) > 1]
    if len(med_chord_indices) > hard_chord_cap:
        hard_chord_ticks = {int(hev["tick"]) for hev in hard_candidates if len(hev["lanes"]) > 1}
        ranked_drop_mc = sorted(
            med_chord_indices,
            key=lambda idx_mc: (
                0 if int(med_candidates[idx_mc]["tick"]) not in hard_chord_ticks else 1,
                0 if (int(med_candidates[idx_mc]["tick"]) % bar_t_gb != 0) else 1,
                -idx_mc,
            ),
        )
        for idx_drop_mc in ranked_drop_mc[: len(med_chord_indices) - hard_chord_cap]:
            med_candidates[idx_drop_mc]["lanes"] = [int(med_candidates[idx_drop_mc]["lanes"][0])]

    # Enforce 4-Tier RBN Lane Consistency on Medium
    _enforce_rbn_lane_consistency(
        med_candidates,
        expert_used_lanes,
        lanes_key="lanes",
        max_window_span=med_active_span,
        min_shift_rest_ticks=med_min_rest_shift,
        instrument=("PART BASS" if is_bass else "PART GUITAR"),
        difficulty="MEDIUM",
        ticks_per_measure=bar_t_gb,
    )

    MED_SUSTAIN_GAP = int(_gb_med_prof["min_sustain_gap_ticks"])
    MED_SUSTAIN_PULLBACK = int(_gb_med_prof["sustain_pullback_ticks"])
    MED_MIN_SUSTAIN = int(_gb_med_prof["min_surviving_sustain_ticks"])
    med_ld_template = str(_gb_med_prof["yarg_ld_range_shift_template"])
    prev_med_win_lo: int | None = None
    for i, mev in enumerate(med_candidates):
        t = int(mev["tick"])
        lanes = list(mev["lanes"])
        dur = int(mev["unexp_dur"])
        dt_next_m = (int(med_candidates[i + 1]["tick"]) - t) if (i + 1 < len(med_candidates)) else None

        cur_win_m = 1 if (max(lanes) >= 4) else int(mev.get("active_win_lo", 0))
        if min(lanes) == 0:
            cur_win_m = 0
        if emit_ld_range_shift and cur_win_m != prev_med_win_lo:
            all_reduced_events.append(
                MetaEvent(t, M_TEXT, med_ld_template.format(pos=cur_win_m), tk=tk)
            )
            prev_med_win_lo = cur_win_m

        loc_bpm_m_sus = _gap_bpm(t, dt_next_m, float(mev.get("local_bpm", inferred_bpm)))
        req_min_m = max(MED_MIN_SUSTAIN, get_guitar_sustain_min_ticks(loc_bpm_m_sus) - get_guitar_sustain_gap_ticks(loc_bpm_m_sus, "MEDIUM"))
        pulled = dur - MED_SUSTAIN_PULLBACK
        if dt_next_m is not None:
            trimmed = min(pulled, dt_next_m - MED_SUSTAIN_GAP)
        else:
            trimmed = pulled

        if trimmed >= req_min_m:
            final_L = int(trimmed)
            is_sus = True
        else:
            safe_tap = min(TAP_GATE_TICKS, max(30, dt_next_m - 15)) if dt_next_m is not None else TAP_GATE_TICKS
            final_L = int(safe_tap)
            is_sus = False

        for lane in lanes:
            if int(lane) == 4:
                counts["Medium"]["orange_gems"] += 1
            all_reduced_events.append(
                NoteEvent(
                    t=t,
                    n=Pitch(DIFF_BASE_PITCH["Medium"] + int(lane)),
                    L=final_L,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )

        counts["Medium"]["onsets"] += 1
        counts["Medium"]["gems"] += len(lanes)
        if len(lanes) > 1:
            counts["Medium"]["chords"] += 1
        if is_sus:
            counts["Medium"]["sustains"] += 1

    # Easy 3-fret active window assignment (`G-R-Y` 0..2, `R-Y-B` 1..3, or `Y-B-O` 2..4 after >= 1-bar rest)
    easy_phrases: list[list[dict]] = []
    for eev in easy_candidates:
        if not easy_phrases or (int(eev["tick"]) - int(easy_phrases[-1][-1]["tick"])) >= easy_min_rest_shift:
            easy_phrases.append([eev])
        else:
            easy_phrases[-1].append(eev)

    for ep_evs in easy_phrases:
        ep_src = [int(l) for e in ep_evs for l in e.get("expert_src_lanes", e["lanes"])]
        if ep_src and (4 in ep_src) and (min(ep_src) >= 2 or float(np.mean(ep_src)) >= 2.8):
            win_lo_e = 2
        elif ep_src and (3 in ep_src) and (0 not in ep_src) and float(np.mean(ep_src)) >= 1.8:
            win_lo_e = 1
        else:
            win_lo_e = 0
        for e in ep_evs:
            raw_root = int((e.get("expert_src_lanes") or e["lanes"])[0])
            e["lanes"] = [int(np.clip(raw_root, win_lo_e, win_lo_e + easy_active_span))]
            e["active_win_lo"] = win_lo_e

    # Enforce 4-Tier RBN Lane Consistency on Easy (every color used on Expert appears at least once on Easy)
    _enforce_rbn_lane_consistency(
        easy_candidates,
        expert_used_lanes,
        lanes_key="lanes",
        max_window_span=easy_active_span,
        min_shift_rest_ticks=easy_min_rest_shift,
        instrument=("PART BASS" if is_bass else "PART GUITAR"),
        difficulty="EASY",
        ticks_per_measure=bar_t_gb,
    )

    EASY_SUSTAIN_GAP = int(_gb_easy_prof["min_sustain_gap_ticks"])
    EASY_SUSTAIN_PULLBACK = int(_gb_easy_prof["sustain_pullback_ticks"])
    EASY_MIN_SUSTAIN = int(_gb_easy_prof["min_surviving_sustain_ticks"])
    easy_ld_template = str(_gb_easy_prof["yarg_ld_range_shift_template"])
    prev_easy_win_lo: int | None = None
    for i, eev in enumerate(easy_candidates):
        t = int(eev["tick"])
        lane = int(eev["lanes"][0])
        dur = int(eev["unexp_dur"])
        dt_next_e = (int(easy_candidates[i + 1]["tick"]) - t) if (i + 1 < len(easy_candidates)) else None

        cur_win_e = int(eev.get("active_win_lo", 0))
        if lane > cur_win_e + easy_active_span:
            cur_win_e = max(0, min(easy_active_span, lane - easy_active_span))
        elif lane < cur_win_e:
            cur_win_e = max(0, min(easy_active_span, lane))
        if emit_ld_range_shift and cur_win_e != prev_easy_win_lo:
            all_reduced_events.append(
                MetaEvent(t, M_TEXT, easy_ld_template.format(pos=cur_win_e), tk=tk)
            )
            prev_easy_win_lo = cur_win_e

        pulled_e = dur - EASY_SUSTAIN_PULLBACK
        if dt_next_e is not None:
            trimmed = min(pulled_e, dt_next_e - EASY_SUSTAIN_GAP)
        else:
            trimmed = pulled_e

        if trimmed >= EASY_MIN_SUSTAIN:
            final_L = int(trimmed)
            is_sus = True
        else:
            safe_tap = min(TAP_GATE_TICKS, max(30, dt_next_e - 15)) if dt_next_e is not None else TAP_GATE_TICKS
            final_L = int(safe_tap)
            is_sus = False

        all_reduced_events.append(
            NoteEvent(
                t=t,
                n=Pitch(DIFF_BASE_PITCH["Easy"] + lane),
                L=final_L,
                v=NOTE_VELOCITY,
                tk=tk,
                ch=ch,
            )
        )

        counts["Easy"]["onsets"] += 1
        counts["Easy"]["gems"] += 1
        if is_sus:
            counts["Easy"]["sustains"] += 1

    return all_reduced_events, counts


def _reduce_keys_hard(
    resolved_events: list[dict],
    exp_annotated: list[tuple],
    exp_ticks: list[int],
    n_exp: int,
    bpm_val: float,
    tk: int,
    ch: int,
    is_rbn_keys_mode: bool,
    hard_8th_thin_bpm_k: float,
    expert_used_lanes: list[int],
    clamp_to_expert_lanes,
    local_2bar_nps: list[float],
    triplet_drop_indices: set[int],
    triplet_keep_indices: set[int],
    burst_16th_indices: set[int],
    all_reduced_events: list[NoteEvent],
    counts: dict,
    tick_to_bpm_fn=None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> list[dict]:
    """Reduce 5-lane PART KEYS events to Hard (MIDI 84-88)."""
    bar_t_k = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))

    def _bpm_k_at(t_q: int) -> float:
        if tick_to_bpm_fn is not None:
            try:
                return max(40.0, float(tick_to_bpm_fn(int(t_q))))
            except Exception:
                return bpm_val
        return bpm_val
    # ------------------------------------------
    # 1. HARD KEYS (MIDI 84-88)
    # ------------------------------------------
    hard_raw = []
    last_hard_tick = -999999
    last_kept_exp_idx = -1
    for idx_e, (ev, unexp_dur, p_proxy) in enumerate(exp_annotated):
        if idx_e in triplet_drop_indices:
            continue
        t = exp_ticks[idx_e]
        dt_h = t - last_hard_tick
        next_exp_t = exp_ticks[idx_e + 1] if (idx_e + 1 < n_exp) else (t + bar_t_k)
        dt_to_next_exp = next_exp_t - t
        is_triplet_survivor = idx_e in triplet_keep_indices
        loc_bpm_e = max(bpm_val, _bpm_k_at(t))

        keep_hard = False
        if is_triplet_survivor:
            keep_hard = True
        elif dt_h < GRID_16TH:
            # Drop <120t micro-subdivisions
            keep_hard = False
        else:
            # Lookahead: if an off-8th 16th pickup inside a 16th burst (or fast >hard_8th_thin_bpm_k cluster)
            # immediately precedes an 8th/quarter grid note within <=120t, yield to the grid note
            is_fast_16th_cluster = (idx_e in burst_16th_indices) or (
                loc_bpm_e > hard_8th_thin_bpm_k and (dt_to_next_exp <= GRID_16TH or dt_h <= GRID_16TH) and local_2bar_nps[idx_e] > 1.8
            )
            if (
                is_fast_16th_cluster
                and (t % GRID_8TH != 0)
                and (dt_to_next_exp <= GRID_16TH)
                and (next_exp_t % GRID_8TH == 0)
            ):
                keep_hard = False
            elif dt_h < GRID_8TH_TRIPLET:
                # 120t 16th subdivision after a kept Hard note: keep isolated expressive 16ths,
                # thin only inside 3+ consecutive 16th bursts or fast >hard_8th_thin_bpm_k clusters
                if (idx_e in burst_16th_indices) or (
                    loc_bpm_e > hard_8th_thin_bpm_k and (dt_to_next_exp <= GRID_8TH or local_2bar_nps[idx_e] > 1.8)
                ):
                    keep_hard = False
                else:
                    keep_hard = True
            else:
                # Always keep >=160t triplets, >=240t 8ths, and >=480t quarters/halves
                keep_hard = True

        if keep_hard:
            src_lanes = sorted(set(clamp_to_expert_lanes(int(l)) for l in ev["lanes"]))
            dropped_dir = 0
            if last_kept_exp_idx >= 0 and (idx_e - last_kept_exp_idx) == 2 and len(src_lanes) == 1:
                prev_src = resolved_events[last_kept_exp_idx]["lanes"]
                mid_src = resolved_events[last_kept_exp_idx + 1]["lanes"]
                if len(prev_src) == 1 and len(mid_src) == 1:
                    l_a, l_b, l_c = int(prev_src[0]), int(mid_src[0]), int(src_lanes[0])
                    if l_a == l_c and l_b != l_a:
                        dropped_dir = -1 if l_b < l_a else 1
            hard_raw.append(
                {
                    "tick": t,
                    "lanes": src_lanes[:3],
                    "expert_src_lanes": src_lanes,
                    "unexp_dur": unexp_dur,
                    "pitch_proxy": p_proxy,
                    "attack_rms": float(ev.get("attack_rms", 0.5)),
                    "local_nps": local_2bar_nps[idx_e],
                    "dropped_contour_dir": dropped_dir,
                    "was_hopo": bool(ev.get("is_hopo", False)),
                    "is_triplet_survivor": is_triplet_survivor,
                }
            )
            last_hard_tick = t
            last_kept_exp_idx = idx_e

    # > hard_8th_thin_bpm_k every-4th-8th thinning per half-measure ONLY when local 2-measure density > 3.2 NPS
    if hard_raw and (bpm_val > hard_8th_thin_bpm_k or tick_to_bpm_fn is not None):
        by_measure: dict[int, list[dict]] = {}
        for hev in hard_raw:
            by_measure.setdefault(hev["tick"] // bar_t_k, []).append(hev)

        hard_candidates = []
        for m in sorted(by_measure.keys()):
            m_events = by_measure[m]
            bar_fast_k = bpm_val > hard_8th_thin_bpm_k or any(_bpm_k_at(int(e["tick"])) > hard_8th_thin_bpm_k for e in m_events)
            mean_m_nps = float(np.mean([e["local_nps"] for e in m_events]))
            if bar_fast_k and len(m_events) >= 4 and mean_m_nps > 3.2 and bar_t_k >= TICKS_PER_MEASURE:
                for half_start in (0, GRID_HALF):
                    half_evs = [
                        e for e in m_events
                        if half_start <= (e["tick"] % bar_t_k) < (half_start + GRID_HALF)
                    ]
                    is_cont_4 = (
                        len(half_evs) == 4
                        and all((half_evs[k + 1]["tick"] - half_evs[k]["tick"]) == GRID_8TH for k in range(3))
                    )
                    for k_h, hev_h in enumerate(half_evs):
                        if is_cont_4 and k_h == 3:
                            continue
                        hard_candidates.append(hev_h)
            else:
                hard_candidates.extend(m_events)
    else:
        hard_candidates = list(hard_raw)

    def _triad_or_wide_to_comfortable_dyad(src_l: list[int], avoid_pinky: bool = False) -> list[int]:
        s_u = sorted(set(clamp_to_expert_lanes(int(x)) for x in src_l))
        if len(s_u) <= 1:
            return s_u
        pool_lanes = [x for x in expert_used_lanes if (not avoid_pinky or x <= 3)]
        if len(pool_lanes) < 2:
            pool_lanes = list(expert_used_lanes)
        if len(s_u) >= 3:
            # Prefer inner or top comfortable 1-2 / 1-3 dyad avoiding [3, 4] Ring+Pinky
            hi_pair = [s_u[-2], s_u[-1]]
            lo_pair = [s_u[0], s_u[1]]
            outer_compact = [s_u[0], s_u[-1]]
            for cand in (hi_pair, lo_pair, outer_compact):
                if 1 <= (cand[1] - cand[0]) <= 2 and cand != [3, 4] and (not avoid_pinky or cand[1] <= 3):
                    return cand
            if 1 <= (lo_pair[1] - lo_pair[0]) <= 2 and lo_pair != [3, 4]:
                return lo_pair
        top_l = min(s_u[-1], max(pool_lanes))
        if top_l not in pool_lanes:
            top_l = min(pool_lanes, key=lambda x: abs(x - top_l))
        low_cands = [x for x in pool_lanes if x < top_l and 1 <= (top_l - x) <= 2 and not (x == 3 and top_l == 4)]
        if low_cands:
            pref = [x for x in low_cands if (top_l - x) == 2]
            return [pref[0] if pref else low_cands[-1], top_l]
        bot_l = s_u[0] if s_u[0] in pool_lanes else pool_lanes[0]
        hi_cands = [x for x in pool_lanes if x > bot_l and 1 <= (x - bot_l) <= 2 and not (bot_l == 3 and x == 4)]
        if hi_cands:
            return [bot_l, hi_cands[-1]]
        return [s_u[-1]]

    def _to_compact_inner_hard_triad(src_l: list[int]) -> list[int] | None:
        """
        Return a compact inner-hand Hard triad ([0,1,2], [0,1,3], [0,2,3], or [1,2,3])
        if valid under `expert_used_lanes`; convert all [0,x,4] and outer-finger [1,3,4]/[2,3,4]
        triads cleanly (returning None when the triad must collapse to a 2-note dyad).
        """
        s_u = sorted(set(clamp_to_expert_lanes(int(x)) for x in src_l))
        if len(s_u) != 3:
            return None
        tup = tuple(s_u)
        # Strictly convert wide 1-5 [0, x, 4] and weak outer-finger [1, 3, 4] / [2, 3, 4] triads into 2-note dyads
        if (s_u[0] == 0 and s_u[-1] == 4) or tup in ((1, 3, 4), (2, 3, 4)):
            return None
        if tup in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            return list(s_u)
        if tup == (1, 2, 4):
            for cand in ([0, 1, 3], [1, 2, 3], [0, 1, 2]):
                if all(c in expert_used_lanes for c in cand):
                    return cand
        return None


    if is_rbn_keys_mode:
        # Strict RBN KEYS_5LANE Hard profile:
        #   - All 5 lanes remain active.
        #   - All 6 chord types allowed (including 1-5 [0, 4] and wide G+O 3-note [0,1,4], [0,2,4], [0,3,4]).
        #   - Thin dense 3+ consecutive triad runs, weak outer-finger [1, 3, 4] / [2, 3, 4] spam, and <240t back-to-back chords.
        n_hc = len(hard_candidates)
        consec_triads = 0
        last_hard_chord_t = -999999
        for idx_h, hev in enumerate(hard_candidates):
            t = int(hev["tick"])
            lanes = sorted(set(int(x) for x in hev["lanes"]))
            if len(lanes) > 3:
                lanes = [lanes[0], lanes[len(lanes) // 2], lanes[-1]]
            if len(lanes) == 3:
                consec_triads += 1
                is_weak_outer = tuple(lanes) in ((1, 3, 4), (2, 3, 4))
                if (consec_triads >= 3 and (consec_triads % 2 == 1)) or is_weak_outer:
                    lanes = _triad_or_wide_to_comfortable_dyad(lanes, avoid_pinky=False)
            else:
                consec_triads = 0
            if len(lanes) >= 2 and (t - last_hard_chord_t) < GRID_8TH:
                lanes = [int(lanes[-1])]
            if len(lanes) >= 2:
                last_hard_chord_t = t
            hev["lanes"] = lanes
    else:
        # Ergonomic Hard Keys chord reduction & outer-finger (Ring=3, Pinky=4) relief:
        #   1) Convert all [0, x, 4], [1, 3, 4], [2, 3, 4] triads into 2-note dyads.
        #   2) Thin remaining compact triads by ~50% (and <= 45% of Expert's triads) with >=480t clearance & >=960t triad spacing.
        #   3) Collapse fast back-to-back chords (dt < 240t) to their single melody note.
        #   4) Shift [3, 4] (B+O) -> [2, 3] (Y+B) / [1, 3] (R+B), [0, 4] -> [0, 3]/[1, 3], and moving [2, 4]/[1, 4] inward.
        expert_triad_count = sum(1 for ev in resolved_events if len(set(ev["lanes"])) >= 3)

        triad_eligible: list[tuple[float, int, list[int]]] = []
        n_hc = len(hard_candidates)
        for idx_h, hev in enumerate(hard_candidates):
            if len(hev["lanes"]) >= 3:
                compact_tri = _to_compact_inner_hard_triad(hev["lanes"])
                dt_next_h = (int(hard_candidates[idx_h + 1]["tick"]) - int(hev["tick"])) if (idx_h + 1 < n_hc) else 1920
                if compact_tri is not None and dt_next_h >= GRID_4TH:
                    t_h = int(hev["tick"])
                    is_bar = 2.0 if (t_h % bar_t_k == 0) else (1.0 if (t_h % GRID_4TH == 0) else 0.0)
                    is_gry = 1.0 if compact_tri in ([0, 1, 2], [0, 1, 3]) else 0.3
                    score_t = is_bar + is_gry + 0.5 * float(hev.get("attack_rms", 0.5))
                    triad_eligible.append((score_t, idx_h, compact_tri))

        hard_50pct_cap = int(round(len(triad_eligible) * 0.50)) if len(triad_eligible) >= 2 else len(triad_eligible)
        max_hard_triads = (
            min(int(np.ceil(expert_triad_count * 0.45)), hard_50pct_cap)
            if expert_triad_count >= 2
            else min(expert_triad_count, hard_50pct_cap)
        )

        # Select well-spaced (>=960t) compact triads up to max_hard_triads
        triad_eligible.sort(key=lambda x: (-x[0], x[1]))
        chosen_triads: dict[int, list[int]] = {}
        chosen_triad_ticks: list[int] = []
        for _, idx_h, compact_tri in triad_eligible:
            if len(chosen_triads) >= max_hard_triads:
                break
            t_h = int(hard_candidates[idx_h]["tick"])
            if all(abs(t_h - tc) >= GRID_HALF for tc in chosen_triad_ticks):
                chosen_triads[idx_h] = compact_tri
                chosen_triad_ticks.append(t_h)

        last_hard_chord_t = -999999
        last_hard_chord_lanes: list[int] = []
        for idx_h, hev in enumerate(hard_candidates):
            t = int(hev["tick"])
            dt_prev_h = (t - int(hard_candidates[idx_h - 1]["tick"])) if idx_h > 0 else 1920
            dt_next_h = (int(hard_candidates[idx_h + 1]["tick"]) - t) if (idx_h + 1 < n_hc) else 1920
            lanes = sorted(set(int(x) for x in hev["lanes"]))

            if len(lanes) >= 3:
                if idx_h in chosen_triads:
                    lanes = list(chosen_triads[idx_h])
                else:
                    lanes = _triad_or_wide_to_comfortable_dyad(lanes, avoid_pinky=(dt_next_h < GRID_4TH))

            # Collapse fast back-to-back chords (dt < 240 ticks) to their single melody note
            if len(lanes) >= 2 and (t - last_hard_chord_t) < GRID_8TH:
                lanes = [int(lanes[-1])]

            # Shift weak outer-finger dyads inward
            if len(lanes) == 2:
                a, b = lanes[0], lanes[1]
                is_moving_dyad = (
                    (dt_prev_h < GRID_4TH)
                    or (dt_next_h < GRID_4TH)
                    or (bool(last_hard_chord_lanes) and last_hard_chord_lanes != [a, b] and (t - last_hard_chord_t) <= GRID_HALF)
                )
                if [a, b] == [3, 4]:
                    if 2 in expert_used_lanes and 3 in expert_used_lanes:
                        lanes = [2, 3]
                    elif 1 in expert_used_lanes and 3 in expert_used_lanes:
                        lanes = [1, 3]
                    elif 1 in expert_used_lanes and 2 in expert_used_lanes:
                        lanes = [1, 2]
                    else:
                        lanes = _triad_or_wide_to_comfortable_dyad(lanes, avoid_pinky=True)
                elif [a, b] == [0, 4]:
                    if 0 in expert_used_lanes and 3 in expert_used_lanes:
                        lanes = [0, 3]
                    elif 1 in expert_used_lanes and 3 in expert_used_lanes:
                        lanes = [1, 3]
                    else:
                        lanes = _triad_or_wide_to_comfortable_dyad(lanes, avoid_pinky=True)
                elif b == 4 and is_moving_dyad:
                    if a == 2 and 1 in expert_used_lanes and 3 in expert_used_lanes:
                        lanes = [1, 3]
                    elif a == 2 and 2 in expert_used_lanes and 3 in expert_used_lanes:
                        lanes = [2, 3]
                    elif a == 1 and 0 in expert_used_lanes and 3 in expert_used_lanes:
                        lanes = [0, 3]
                    elif a == 1 and 1 in expert_used_lanes and 3 in expert_used_lanes:
                        lanes = [1, 3]

            if len(lanes) >= 2:
                last_hard_chord_t = t
                last_hard_chord_lanes = list(lanes)
            hev["lanes"] = lanes

    # Post-thinning linear monotonic re-wrapping on Hard Keys
    _rewrap_monotonic_single_notes(
        hard_candidates,
        allowed_lanes=expert_used_lanes,
        max_step_dt=GRID_8TH,
        max_jump=3,
    )
    _enforce_rbn_lane_consistency(
        hard_candidates,
        expert_used_lanes,
        lanes_key="lanes",
        instrument="PART KEYS",
        difficulty="HARD",
        ticks_per_measure=bar_t_k,
    )

    for i, hev in enumerate(hard_candidates):
        t = int(hev["tick"])
        lanes = list(hev["lanes"])
        final_L = int(hev["unexp_dur"])
        is_ch_h = len(lanes) > 1
        if i + 1 < len(hard_candidates):
            next_t = int(hard_candidates[i + 1]["tick"])
            next_is_ch = len(hard_candidates[i + 1]["lanes"]) > 1
            dt_n = next_t - t
            loc_bpm_kh = max(_bpm_k_at(t), _bpm_k_at(max(t, next_t - GRID_16TH)))
            hard_chord_gap = get_keys_chord_release_gap_ticks(loc_bpm_kh, "HARD")
            hard_single_gap = max(
                GRID_16TH,
                get_guitar_sustain_gap_ticks(loc_bpm_kh, "HARD"),
                int(np.floor(0.075 * (loc_bpm_kh / 60.0) * float(TICKS_PER_BEAT))),
            )
            if final_L > TAP_GATE_TICKS:
                can_broken_overlap = (
                    (not is_ch_h)
                    and (not next_is_ch)
                    and (lanes[0] not in hard_candidates[i + 1]["lanes"])
                    and ((t + final_L - next_t) >= GRID_8TH)
                )
                if can_broken_overlap:
                    limit_end = t + final_L
                    for j_f in range(i + 1, min(len(hard_candidates), i + 4)):
                        fut_h = hard_candidates[j_f]
                        fut_t = int(fut_h["tick"])
                        if len(fut_h["lanes"]) > 1:
                            limit_end = min(limit_end, fut_t - hard_chord_gap)
                            break
                        if lanes[0] in fut_h["lanes"]:
                            limit_end = min(limit_end, fut_t - hard_single_gap)
                            break
                        if j_f == i + 3:
                            limit_end = min(limit_end, fut_t - hard_single_gap)
                            break
                    final_L = max(TAP_GATE_TICKS, limit_end - t)
                else:
                    req_gap = hard_chord_gap if (is_ch_h or next_is_ch) else hard_single_gap
                    max_allowed = max(TAP_GATE_TICKS, dt_n - req_gap)
                    final_L = min(final_L, max_allowed)
            else:
                final_L = min(final_L, max(30, dt_n - 15))
        if (120 < final_L <= 240) or (is_ch_h and final_L <= GRID_4TH):
            final_L = TAP_GATE_TICKS

        is_sus = final_L > 240
        for lane in lanes:
            all_reduced_events.append(
                NoteEvent(
                    t=t,
                    n=Pitch(DIFF_BASE_PITCH["Hard"] + int(lane)),
                    L=final_L,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )

        counts["Hard"]["onsets"] += 1
        counts["Hard"]["gems"] += len(lanes)
        if len(lanes) > 1:
            counts["Hard"]["chords"] += 1
        if len(lanes) == 3:
            counts["Hard"]["triads"] += 1
        if is_sus:
            counts["Hard"]["sustains"] += 1

    return hard_candidates


def _reduce_keys_medium(
    exp_annotated: list[tuple],
    exp_ticks: list[int],
    n_exp: int,
    bpm_val: float,
    tk: int,
    ch: int,
    is_rbn_keys_mode: bool,
    expert_used_lanes: list[int],
    clamp_to_expert_lanes,
    local_2bar_nps: list[float],
    global_active_nps: float,
    hard_candidates: list[dict],
    all_reduced_events: list[NoteEvent],
    counts: dict,
    tick_to_bpm_fn=None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> list[dict]:
    """Reduce 5-lane PART KEYS events to Medium (MIDI 72-76)."""
    bar_t_k = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))

    def _bpm_m_at(t_q: int) -> float:
        if tick_to_bpm_fn is not None:
            try:
                return max(40.0, float(tick_to_bpm_fn(int(t_q))))
            except Exception:
                return bpm_val
        return bpm_val
    # ------------------------------------------
    # 2. MEDIUM KEYS (MIDI 72-76)
    # ------------------------------------------
    med_candidates = []
    last_med_tick = -999999
    for idx_e, (ev, unexp_dur, p_proxy) in enumerate(exp_annotated):
        t = exp_ticks[idx_e]
        dt_m = t - last_med_tick
        next_exp_t = exp_ticks[idx_e + 1] if (idx_e + 1 < n_exp) else (t + bar_t_k)
        dt_to_next_exp = next_exp_t - t
        gap_if_skipped = (next_exp_t - last_med_tick) if last_med_tick >= 0 else 999999
        loc_nps = local_2bar_nps[idx_e]

        if is_rbn_keys_mode:
            # Strict RBN KEYS_5LANE Medium: 1/4-note core across all 5 active lanes
            keep_med = (
                (t % GRID_4TH == 0 and dt_m >= GRID_8TH)
                or (dt_m >= GRID_4TH and not ((t % GRID_4TH != 0) and (dt_to_next_exp < GRID_4TH) and (next_exp_t % GRID_4TH == 0)))
            )
        else:
            # Lookahead: if an off-8th 16th pickup immediately precedes an 8th/quarter grid note within <160t,
            # skip the 16th pickup so Medium lands squarely on the strong grid beat
            if (
                (t % GRID_8TH != 0)
                and (not _is_offbeat_triplet_tick(t))
                and (dt_to_next_exp < GRID_8TH_TRIPLET)
                and (next_exp_t % GRID_8TH == 0)
            ):
                continue

            keep_med = False
            is_trip_med = _is_offbeat_triplet_tick(t)
            if dt_m < GRID_8TH_TRIPLET:
                keep_med = False
            elif dt_m < GRID_8TH:
                keep_med = (loc_nps <= 2.2) or (gap_if_skipped > GRID_4TH)
            elif (t % GRID_8TH == 0) or is_trip_med:
                keep_med = (
                    (loc_nps <= 2.2)
                    or (gap_if_skipped > GRID_4TH)
                    or (t % GRID_4TH == 0)
                    or (dt_m >= GRID_4TH)
                )
            else:
                keep_med = (gap_if_skipped > GRID_4TH) or (dt_m >= GRID_4TH)

        if keep_med:
            src_lanes = sorted(set(clamp_to_expert_lanes(int(l)) for l in ev["lanes"]))
            med_candidates.append(
                {
                    "tick": t,
                    "lanes": list(src_lanes),
                    "expert_src_lanes": src_lanes,
                    "pitches": list(ev.get("pitches", [])),
                    "unexp_dur": unexp_dur,
                    "pitch_proxy": p_proxy,
                    "attack_rms": float(ev.get("attack_rms", 0.5)),
                }
            )
            last_med_tick = t

    if not med_candidates and exp_annotated:
        ev0, dur0, p0 = exp_annotated[0]
        src0 = sorted(set(clamp_to_expert_lanes(int(l)) for l in ev0["lanes"]))
        med_candidates.append(
            {
                "tick": int(ev0["tick"]),
                "lanes": [src0[-1]],
                "expert_src_lanes": src0,
                "unexp_dur": dur0,
                "pitch_proxy": p0,
                "attack_rms": float(ev0.get("attack_rms", 0.5)),
            }
        )

    med_single_lanes = list(expert_used_lanes)

    if is_rbn_keys_mode:
        # Strict RBN KEYS_5LANE Medium:
        #   - All 5 lanes (G-R-Y-B-O, 0..4) remain active for single notes.
        #   - All 2-note chord spans (1-2, 1-3, 1-4, 1-5 including G-O) allowed on strong beats
        #     (tick % 480 == 0 with >= 960t cooldown) when bpm_val < 160.0; no 3-note chords;
        #     single notes ONLY at >= 160.0 BPM.
        prev_rbn_dyad_t = -999999
        for mev in med_candidates:
            t_m = int(mev["tick"])
            src_l = sorted(set(int(x) for x in mev["expert_src_lanes"]))
            can_rbn_dyad = (
                bpm_val < 160.0
                and len(src_l) >= 2
                and (t_m % GRID_4TH == 0)
                and ((t_m - prev_rbn_dyad_t) >= GRID_HALF)
            )
            if not can_rbn_dyad:
                mev["lanes"] = [int(src_l[-1])]
            elif len(src_l) == 2:
                mev["lanes"] = list(src_l)
                prev_rbn_dyad_t = t_m
            else:
                mev["lanes"] = [int(src_l[0]), int(src_l[-1])]
                prev_rbn_dyad_t = t_m
        _rewrap_monotonic_single_notes(
            med_candidates,
            allowed_lanes=med_single_lanes,
            max_step_dt=bar_t_k,
            max_jump=3,
        )
        _enforce_rbn_lane_consistency(
            med_candidates,
            expert_used_lanes,
            lanes_key="lanes",
            instrument="PART KEYS",
            difficulty="MEDIUM",
            ticks_per_measure=bar_t_k,
        )
    else:
        # Soft multi-note-bar thinning so Medium stays cleanly differentiated below Hard (~90% cap on ballads)
        if n_exp > 16 and len(hard_candidates) > 4:
            target_med_cap = min(len(hard_candidates) - 1, int(round(n_exp * 0.90)))
        elif len(hard_candidates) > 2:
            target_med_cap = len(hard_candidates) - 1
        else:
            target_med_cap = len(med_candidates)

        if len(med_candidates) > target_med_cap:
            med_bar_cnts: dict[int, int] = {}
            for mc in med_candidates:
                mb = int(mc["tick"]) // bar_t_k
                med_bar_cnts[mb] = med_bar_cnts.get(mb, 0) + 1
            med_drop_tiers = [
                [i for i, mc in enumerate(med_candidates) if (int(mc["tick"]) % GRID_8TH != 0) and not _is_offbeat_triplet_tick(int(mc["tick"]))],
                [i for i, mc in enumerate(med_candidates) if (int(mc["tick"]) % GRID_4TH != 0)],
                [i for i, mc in enumerate(med_candidates) if (int(mc["tick"]) % GRID_HALF != 0)],
            ]
            drop_med_set: set[int] = set()
            need_med_drop = len(med_candidates) - target_med_cap
            for pool_m in med_drop_tiers:
                if len(drop_med_set) >= need_med_drop or not pool_m:
                    break
                rem_m = need_med_drop - len(drop_med_set)
                ord_m = (
                    list(np.linspace(0, len(pool_m) - 1, min(len(pool_m), rem_m * 2), dtype=int))
                    + list(range(len(pool_m) - 1, -1, -1))
                )
                seen_m: set[int] = set()
                for pm in ord_m:
                    ci = pool_m[int(pm)]
                    if ci in seen_m or ci in drop_med_set:
                        continue
                    seen_m.add(ci)
                    mb = int(med_candidates[ci]["tick"]) // bar_t_k
                    prev_tm = int(med_candidates[ci - 1]["tick"]) if ci > 0 else -999999
                    next_tm = int(med_candidates[ci + 1]["tick"]) if (ci + 1 < len(med_candidates)) else 99999999
                    if med_bar_cnts.get(mb, 0) >= 2 and (next_tm - prev_tm) <= (GRID_HALF + GRID_8TH):
                        drop_med_set.add(ci)
                        med_bar_cnts[mb] -= 1
                        if len(drop_med_set) >= need_med_drop:
                            break
            if drop_med_set:
                med_candidates = [mc for i, mc in enumerate(med_candidates) if i not in drop_med_set]

        # Finger 1-2-3 (G=0, R=1, Y=2) priority dyad pool & full 5-lane (0..4) active single-note pool
        med_gry_lanes = [l for l in (0, 1, 2) if l in expert_used_lanes]
        valid_med_dyads = [
            [a, b]
            for (a, b) in ((0, 1), (0, 2), (1, 2))
            if (a in med_gry_lanes and b in med_gry_lanes)
        ]

        def _map_expert_chord_to_gry_dyad(
            src_l: list[int],
            p_cur: float | None,
            prev_dyad: list[int] | None,
            prev_dyad_p: float | None,
        ) -> list[int]:
            if not valid_med_dyads:
                return [min(med_single_lanes, key=lambda x: abs(x - src_l[-1]))]
            if len(valid_med_dyads) == 1:
                return list(valid_med_dyads[0])
            span = src_l[-1] - src_l[0]
            mean_l = float(np.mean(src_l))
            if span >= 2 and [0, 2] in valid_med_dyads and src_l[0] <= 1 and mean_l <= 2.1:
                cand = [0, 2]
            elif mean_l <= 1.35 and [0, 1] in valid_med_dyads:
                cand = [0, 1]
            elif mean_l >= 2.0 and [1, 2] in valid_med_dyads:
                cand = [1, 2]
            elif [0, 2] in valid_med_dyads:
                cand = [0, 2]
            else:
                cand = list(valid_med_dyads[-1])

            if (
                prev_dyad is not None
                and cand == prev_dyad
                and p_cur is not None
                and prev_dyad_p is not None
                and abs(p_cur - prev_dyad_p) > 0.5
            ):
                ordered = [d for d in ([0, 1], [0, 2], [1, 2]) if d in valid_med_dyads]
                if cand in ordered and len(ordered) >= 2:
                    c_idx = ordered.index(cand)
                    if p_cur > prev_dyad_p and c_idx + 1 < len(ordered):
                        cand = ordered[c_idx + 1]
                    elif p_cur < prev_dyad_p and c_idx - 1 >= 0:
                        cand = ordered[c_idx - 1]
                    elif p_cur > prev_dyad_p:
                        cand = ordered[-1] if ordered[-1] != prev_dyad else ordered[0]
                    else:
                        cand = ordered[0] if ordered[0] != prev_dyad else ordered[-1]
            return list(cand)

        n_mc = len(med_candidates)
        max_med_dyads = max(1, int(n_mc * 0.25)) if (n_mc >= 4 and valid_med_dyads) else (1 if valid_med_dyads else 0)
        dyad_indices: list[int] = []
        prev_dyad_t = -999999
        for idx_m, mev in enumerate(med_candidates):
            t = int(mev["tick"])
            dt_next_m = (int(med_candidates[idx_m + 1]["tick"]) - t) if (idx_m + 1 < n_mc) else 1920
            if (
                (bpm_val < 160.0 or global_active_nps <= 2.6)
                and valid_med_dyads
                and len(mev["expert_src_lanes"]) >= 2
                and (t % GRID_4TH == 0)
                and ((t - prev_dyad_t) >= GRID_HALF)
                and (dt_next_m >= GRID_8TH)
            ):
                dyad_indices.append(idx_m)
                prev_dyad_t = t

        if len(dyad_indices) > max_med_dyads:
            ranked_dyads = sorted(
                dyad_indices,
                key=lambda i_m: (
                    1 if (int(med_candidates[i_m]["tick"]) % bar_t_k == 0) else 0,
                    len(med_candidates[i_m]["expert_src_lanes"]),
                    float(med_candidates[i_m].get("attack_rms", 0.5)),
                ),
                reverse=True,
            )[:max_med_dyads]
            dyad_index_set = set(ranked_dyads)
        else:
            dyad_index_set = set(dyad_indices)

        prev_dyad_lanes: list[int] | None = None
        prev_dyad_pitch: float | None = None
        for idx_m, mev in enumerate(med_candidates):
            src_l = mev["expert_src_lanes"]
            if idx_m in dyad_index_set:
                d_lanes = _map_expert_chord_to_gry_dyad(
                    src_l, mev.get("pitch_proxy"), prev_dyad_lanes, prev_dyad_pitch
                )
                mev["lanes"] = d_lanes
                prev_dyad_lanes = list(d_lanes)
                prev_dyad_pitch = mev.get("pitch_proxy")
            else:
                target_single = int(src_l[-1])
                if target_single not in med_single_lanes:
                    target_single = min(med_single_lanes, key=lambda x: abs(x - target_single))
                mev["lanes"] = [int(target_single)]

        _rewrap_monotonic_single_notes(
            med_candidates,
            allowed_lanes=med_single_lanes,
            max_step_dt=bar_t_k,
            max_jump=2,
        )

        if 4 in expert_used_lanes and n_mc >= len(expert_used_lanes):
            target_orange_cnt = min(4, max(2 if n_mc >= 40 else 1, n_mc // 55))
            orange_cands: list[tuple[float, int]] = []
            for idx_m, mev in enumerate(med_candidates):
                if len(mev["lanes"]) != 1:
                    continue
                t_m = int(med_candidates[idx_m]["tick"])
                dt_p = (t_m - int(med_candidates[idx_m - 1]["tick"])) if idx_m > 0 else 1920
                dt_n = (int(med_candidates[idx_m + 1]["tick"]) - t_m) if (idx_m + 1 < n_mc) else 1920
                if dt_p >= GRID_4TH and dt_n >= GRID_4TH:
                    has_4 = 1.0 if (4 in mev["expert_src_lanes"] or mev["lanes"] == [4]) else 0.0
                    p_val = float(mev["pitch_proxy"]) if mev.get("pitch_proxy") is not None else 60.0
                    sc = (25.0 * has_4) + p_val + (2.0 if (t_m % GRID_4TH == 0) else 0.0)
                    orange_cands.append((sc, idx_m))
            orange_cands.sort(key=lambda x: (-x[0], x[1]))
            chosen_o_indices: set[int] = set()
            chosen_o_ticks: list[int] = []
            for _, idx_m in orange_cands:
                if len(chosen_o_ticks) >= target_orange_cnt:
                    break
                t_m = int(med_candidates[idx_m]["tick"])
                if all(abs(t_m - to) >= (4 * bar_t_k) for to in chosen_o_ticks):
                    chosen_o_indices.add(idx_m)
                    chosen_o_ticks.append(t_m)
            fallback_inner = max([l for l in med_single_lanes if l < 4], default=4)
            for idx_m, mev in enumerate(med_candidates):
                if len(mev["lanes"]) != 1:
                    continue
                if idx_m in chosen_o_indices:
                    mev["lanes"] = [4]
                elif mev["lanes"] == [4] and fallback_inner < 4:
                    mev["lanes"] = [int(fallback_inner)]

        _enforce_rbn_lane_consistency(
            med_candidates,
            expert_used_lanes,
            lanes_key="lanes",
            instrument="PART KEYS",
            difficulty="MEDIUM",
            ticks_per_measure=bar_t_k,
        )

    _k5_med_prof = DIFFICULTY_REDUCTION_PROFILES["KEYS_5LANE"]["MEDIUM"]
    MED_SUSTAIN_GAP = int(_k5_med_prof["min_sustain_gap_ticks"])
    MED_SUSTAIN_PULLBACK_K = int(_k5_med_prof["sustain_pullback_ticks"])
    MED_MIN_SUS_K = int(_k5_med_prof["min_surviving_sustain_ticks"])
    for i, mev in enumerate(med_candidates):
        t = int(mev["tick"])
        lanes = list(mev["lanes"])
        dur = int(mev["unexp_dur"])
        if is_rbn_keys_mode and dur > TAP_GATE_TICKS:
            dur = dur - MED_SUSTAIN_PULLBACK_K
        dt_next_m = (int(med_candidates[i + 1]["tick"]) - t) if (i + 1 < len(med_candidates)) else None
        loc_bpm_km = max(_bpm_m_at(t), _bpm_m_at(max(t, t + dt_next_m - GRID_16TH))) if dt_next_m is not None else _bpm_m_at(t)
        med_chord_gap = max(MED_SUSTAIN_GAP, get_keys_chord_release_gap_ticks(loc_bpm_km, "MEDIUM"))
        req_m_gap = med_chord_gap if len(lanes) > 1 else MED_SUSTAIN_GAP
        if dt_next_m is not None:
            trimmed = min(dur, dt_next_m - req_m_gap)
        else:
            trimmed = dur

        if trimmed >= MED_MIN_SUS_K and not (len(lanes) > 1 and trimmed <= GRID_4TH):
            final_L = int(trimmed)
            is_sus = True
        else:
            safe_tap = min(TAP_GATE_TICKS, max(30, dt_next_m - 15)) if dt_next_m is not None else TAP_GATE_TICKS
            final_L = int(safe_tap)
            is_sus = False

        for lane in lanes:
            all_reduced_events.append(
                NoteEvent(
                    t=t,
                    n=Pitch(DIFF_BASE_PITCH["Medium"] + int(lane)),
                    L=final_L,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )

        counts["Medium"]["onsets"] += 1
        counts["Medium"]["gems"] += len(lanes)
        if len(lanes) > 1:
            counts["Medium"]["chords"] += 1
        if is_sus:
            counts["Medium"]["sustains"] += 1

    return med_candidates


def _reduce_keys_easy(
    exp_annotated: list[tuple],
    exp_ticks: list[int],
    n_exp: int,
    bpm_val: float,
    tk: int,
    ch: int,
    is_rbn_keys_mode: bool,
    expert_used_lanes: list[int],
    clamp_to_expert_lanes,
    active_exp_measures: list[int],
    global_active_nps: float,
    med_candidates: list[dict],
    all_reduced_events: list[NoteEvent],
    counts: dict,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> list[dict]:
    """Reduce 5-lane PART KEYS events to Easy (MIDI 60-64)."""
    bar_t_k = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))
    # ------------------------------------------
    # 3. EASY KEYS (MIDI 60-64: 100% single notes, all 5 lanes active, 480-tick sustain gap)
    # ------------------------------------------
    if is_rbn_keys_mode:
        min_easy_dt = GRID_HALF
    elif global_active_nps <= 1.5:
        min_easy_dt = GRID_4TH if bpm_val < 160.0 else (GRID_4TH + GRID_8TH)
    else:
        min_easy_dt = (GRID_4TH + GRID_8TH) if bpm_val < 115.0 else GRID_HALF

    easy_candidates = []
    last_easy_tick = -999999
    for idx_e, (ev, unexp_dur, p_proxy) in enumerate(exp_annotated):
        t = exp_ticks[idx_e]
        if (t - last_easy_tick) < min_easy_dt:
            continue
        if (t % GRID_4TH != 0) and (idx_e + 1 < n_exp):
            t_nxt = exp_ticks[idx_e + 1]
            if (
                (t_nxt - t) <= (GRID_4TH - GRID_16TH)
                and (t_nxt % GRID_4TH == 0)
            ):
                continue
        src_lanes = sorted(set(clamp_to_expert_lanes(int(l)) for l in ev["lanes"]))
        easy_candidates.append(
            {
                "tick": t,
                "lanes": [int(src_lanes[-1])],
                "expert_src_lanes": src_lanes,
                "pitches": list(ev.get("pitches", [])),
                "unexp_dur": unexp_dur,
                "pitch_proxy": p_proxy,
                "attack_rms": float(ev.get("attack_rms", 0.5)),
            }
        )
        last_easy_tick = t

    # Guarantee every active Expert measure has >= 1 playable Easy note (maintaining >=480t spacing)
    by_exp_bar: dict[int, list[tuple[dict, int, float | None]]] = {}
    for item_e in exp_annotated:
        by_exp_bar.setdefault(int(item_e[0]["tick"]) // bar_t_k, []).append(item_e)

    covered_easy_bars = {int(e["tick"]) // bar_t_k for e in easy_candidates}
    for m_bar in active_exp_measures:
        if m_bar in covered_easy_bars:
            continue
        bar_items = sorted(
            by_exp_bar[m_bar],
            key=lambda it: (
                1 if (int(it[0]["tick"]) % bar_t_k == 0) else (0.5 if (int(it[0]["tick"]) % GRID_4TH == 0) else 0.0),
                float(it[0].get("attack_rms", 0.5)),
            ),
            reverse=True,
        )
        inserted = False
        for ev_b, dur_b, p_b in bar_items:
            t_b = int(ev_b["tick"])
            if all(abs(t_b - int(ec["tick"])) >= GRID_4TH for ec in easy_candidates):
                src_b = sorted(set(clamp_to_expert_lanes(int(l)) for l in ev_b["lanes"]))
                easy_candidates.append(
                    {
                        "tick": t_b,
                        "lanes": [int(src_b[-1])],
                        "expert_src_lanes": src_b,
                        "unexp_dur": dur_b,
                        "pitch_proxy": p_b,
                        "attack_rms": float(ev_b.get("attack_rms", 0.5)),
                    }
                )
                covered_easy_bars.add(m_bar)
                inserted = True
                break
        if not inserted and bar_items:
            ev_b, dur_b, p_b = bar_items[0]
            t_b = int(ev_b["tick"])
            conflicts = [idx_c for idx_c, ec in enumerate(easy_candidates) if abs(t_b - int(ec["tick"])) < GRID_4TH]
            if len(conflicts) == 1:
                c_idx = conflicts[0]
                c_bar = int(easy_candidates[c_idx]["tick"]) // bar_t_k
                c_bar_cnt = sum(1 for ec in easy_candidates if (int(ec["tick"]) // bar_t_k) == c_bar)
                if c_bar_cnt >= 2:
                    src_b = sorted(set(clamp_to_expert_lanes(int(l)) for l in ev_b["lanes"]))
                    easy_candidates[c_idx] = {
                        "tick": t_b,
                        "lanes": [int(src_b[-1])],
                        "expert_src_lanes": src_b,
                        "unexp_dur": dur_b,
                        "pitch_proxy": p_b,
                        "attack_rms": float(ev_b.get("attack_rms", 0.5)),
                    }
                    covered_easy_bars.add(m_bar)

    easy_candidates.sort(key=lambda e: int(e["tick"]))

    if len(med_candidates) > 12:
        target_easy_cap = min(len(med_candidates) - 1, int(round(len(med_candidates) * 0.76)))
    elif len(med_candidates) > 2:
        target_easy_cap = len(med_candidates) - 1
    else:
        target_easy_cap = len(easy_candidates)

    if len(easy_candidates) > target_easy_cap:
        bar_counts: dict[int, int] = {}
        for ec in easy_candidates:
            mb = int(ec["tick"]) // bar_t_k
            bar_counts[mb] = bar_counts.get(mb, 0) + 1
        droppable_tiers = [
            [i for i, ec in enumerate(easy_candidates) if (int(ec["tick"]) % GRID_4TH != 0)],
            [i for i, ec in enumerate(easy_candidates) if (int(ec["tick"]) % GRID_4TH == 0) and (int(ec["tick"]) % GRID_HALF != 0)],
            [i for i, ec in enumerate(easy_candidates) if (int(ec["tick"]) % GRID_HALF == 0) and (int(ec["tick"]) % bar_t_k != 0)],
            [i for i, ec in enumerate(easy_candidates) if (int(ec["tick"]) % bar_t_k == 0)],
        ]
        drop_easy_set: set[int] = set()
        n_need_drop = len(easy_candidates) - target_easy_cap
        for pool in droppable_tiers:
            if len(drop_easy_set) >= n_need_drop or not pool:
                break
            rem_need = n_need_drop - len(drop_easy_set)
            order_indices = (
                list(np.linspace(0, len(pool) - 1, min(len(pool), rem_need * 2), dtype=int))
                + list(range(len(pool) - 1, -1, -1))
            )
            seen_ord: set[int] = set()
            for p_pos in order_indices:
                cand_i = pool[int(p_pos)]
                if cand_i in seen_ord or cand_i in drop_easy_set:
                    continue
                seen_ord.add(cand_i)
                mb = int(easy_candidates[cand_i]["tick"]) // bar_t_k
                if bar_counts.get(mb, 0) >= 2:
                    drop_easy_set.add(cand_i)
                    bar_counts[mb] -= 1
                    if len(drop_easy_set) >= n_need_drop:
                        break
        if drop_easy_set:
            easy_candidates = [ec for i, ec in enumerate(easy_candidates) if i not in drop_easy_set]

    if is_rbn_keys_mode:
        # Strict RBN KEYS_5LANE Easy: 1/2-note core distributed across ALL 5 active lanes (0..4)
        _rewrap_monotonic_single_notes(
            easy_candidates,
            allowed_lanes=expert_used_lanes,
            max_step_dt=2 * bar_t_k,
            max_jump=3,
        )
        _enforce_rbn_lane_consistency(
            easy_candidates,
            expert_used_lanes,
            lanes_key="lanes",
            instrument="PART KEYS",
            difficulty="EASY",
            ticks_per_measure=bar_t_k,
        )
    else:
        # Wrap >=90% of Easy single notes smoothly across Fingers 1-2-3 (G=0, R=1, Y=2) following melodic contour
        easy_gry_lanes = [l for l in (0, 1, 2) if l in expert_used_lanes]
        if not easy_gry_lanes:
            easy_gry_lanes = list(expert_used_lanes[:3])

        valid_pitches = [float(ec["pitch_proxy"]) for ec in easy_candidates if ec.get("pitch_proxy") is not None]
        p_lo = float(np.percentile(valid_pitches, 35)) if valid_pitches else 58.0
        p_hi = float(np.percentile(valid_pitches, 68)) if valid_pitches else 66.0

        def _anchor_easy_gry(p_val: float | None, src_top: int) -> int:
            if len(easy_gry_lanes) == 1:
                return easy_gry_lanes[0]
            if p_val is None:
                return min(easy_gry_lanes, key=lambda x: abs(x - min(2, src_top)))
            if p_val <= p_lo:
                return easy_gry_lanes[0]
            if p_val >= p_hi:
                return easy_gry_lanes[-1]
            return easy_gry_lanes[len(easy_gry_lanes) // 2]

        prev_e_lane: int | None = None
        prev_e_pitch: float | None = None
        prev_e_t = -999999
        n_eg = len(easy_gry_lanes)
        for ec in easy_candidates:
            t_ec = int(ec["tick"])
            p_cur = ec.get("pitch_proxy")
            src_top = int(ec["expert_src_lanes"][-1])
            if prev_e_lane is None or (t_ec - prev_e_t) >= (2 * bar_t_k) or n_eg <= 1:
                cur_l = _anchor_easy_gry(p_cur, src_top)
            elif p_cur is not None and prev_e_pitch is not None:
                cur_idx = easy_gry_lanes.index(prev_e_lane) if prev_e_lane in easy_gry_lanes else 0
                if abs(p_cur - prev_e_pitch) <= 0.1:
                    cur_l = prev_e_lane
                elif p_cur > prev_e_pitch:
                    cur_l = easy_gry_lanes[cur_idx + 1] if (cur_idx + 1 < n_eg) else easy_gry_lanes[0]
                else:
                    cur_l = easy_gry_lanes[cur_idx - 1] if (cur_idx - 1 >= 0) else easy_gry_lanes[-1]
            else:
                cur_l = _anchor_easy_gry(p_cur, src_top)
            ec["lanes"] = [int(cur_l)]
            prev_e_lane = int(cur_l)
            prev_e_pitch = p_cur
            prev_e_t = t_ec

        # Place Blue (3) and Orange (4) strictly on 1-2 isolated (>=960t clearance) climax single notes
        n_ec = len(easy_candidates)
        if n_ec >= len(expert_used_lanes):
            used_climax_idx: set[int] = set()
            for target_outer in (4, 3):
                if target_outer not in expert_used_lanes:
                    continue
                target_cnt = 2 if n_ec >= 80 else 1
                cands_outer: list[tuple[float, int]] = []
                for idx_ec, ec in enumerate(easy_candidates):
                    if idx_ec in used_climax_idx:
                        continue
                    t_ec = int(ec["tick"])
                    dt_p = (t_ec - int(easy_candidates[idx_ec - 1]["tick"])) if idx_ec > 0 else 1920
                    dt_n = (int(easy_candidates[idx_ec + 1]["tick"]) - t_ec) if (idx_ec + 1 < n_ec) else 1920
                    if dt_p >= GRID_HALF and dt_n >= GRID_HALF:
                        has_exact = 1.0 if (target_outer in ec["expert_src_lanes"]) else 0.0
                        p_v = float(ec["pitch_proxy"]) if ec.get("pitch_proxy") is not None else 60.0
                        cands_outer.append(((20.0 * has_exact) + p_v, idx_ec))
                cands_outer.sort(key=lambda x: (-x[0], x[1]))
                picked_ticks: list[int] = []
                for _, idx_ec in cands_outer:
                    if len(picked_ticks) >= target_cnt:
                        break
                    t_ec = int(easy_candidates[idx_ec]["tick"])
                    if all(abs(t_ec - tp) >= (6 * bar_t_k) for tp in picked_ticks):
                        easy_candidates[idx_ec]["lanes"] = [target_outer]
                        used_climax_idx.add(idx_ec)
                        picked_ticks.append(t_ec)

        _enforce_rbn_lane_consistency(
            easy_candidates,
            expert_used_lanes,
            lanes_key="lanes",
            instrument="PART KEYS",
            difficulty="EASY",
            ticks_per_measure=bar_t_k,
        )

    _k5_easy_prof = DIFFICULTY_REDUCTION_PROFILES["KEYS_5LANE"]["EASY"]
    EASY_SUSTAIN_GAP = int(_k5_easy_prof["min_sustain_gap_ticks"])
    EASY_MIN_SUS_K = int(_k5_easy_prof["min_surviving_sustain_ticks"])
    for i, eev in enumerate(easy_candidates):
        t = int(eev["tick"])
        lane = int(eev["lanes"][0])
        dur = int(eev["unexp_dur"])
        dt_next_e = (int(easy_candidates[i + 1]["tick"]) - t) if (i + 1 < len(easy_candidates)) else None

        if dt_next_e is not None:
            trimmed = min(dur, dt_next_e - EASY_SUSTAIN_GAP)
        else:
            trimmed = dur

        if trimmed >= EASY_MIN_SUS_K:
            final_L = int(trimmed)
            is_sus = True
        else:
            safe_tap = min(TAP_GATE_TICKS, max(30, dt_next_e - 15)) if dt_next_e is not None else TAP_GATE_TICKS
            final_L = int(safe_tap)
            is_sus = False

        all_reduced_events.append(
            NoteEvent(
                t=t,
                n=Pitch(DIFF_BASE_PITCH["Easy"] + lane),
                L=final_L,
                v=NOTE_VELOCITY,
                tk=tk,
                ch=ch,
            )
        )

        counts["Easy"]["onsets"] += 1
        counts["Easy"]["gems"] += 1
        if is_sus:
            counts["Easy"]["sustains"] += 1
    return easy_candidates


def reduce_keys_difficulties(
    resolved_events: list[dict],
    global_bpm: float,
    tk: int = 4,
    ch: int = 3,
    profile_mode: str = "ergonomic",
    dial: int = DEFAULT_INSTRUMENT_DIAL,
    tick_to_bpm_fn=None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[list[NoteEvent], dict]:
    """
    v5.5.3 Biomechanical & Rhythm-Preserving RBN / C3 5-Lane PART KEYS Multi-Difficulty Reducer:
      - Keeps the song's rhythmic/melodic pulse alive on moderate piano tracks instead of wiping out
        syncopated or rubato phrases, while progressively reducing polyphony (Triads -> Dyads -> Single Notes)
        and shifting physical load off weak outer fingers (Ring=3/Blue, Pinky=4/Orange) onto strong inner
        fingers (Thumb=0/Green, Index=1/Red, Middle=2/Yellow).
      - Hard (84-88): Retains ~95%+ of onsets on moderate ballads (keeping all 8th, triplet, and quarter pulses;
        thinning only 80t 16th-triplets, 3+ consecutive 16th bursts, fast >160 BPM clustered 16ths, and >160 BPM
        continuous 8th streams above 3.2 NPS). Converts all [0, x, 4] and outer-finger [1, 3, 4]/[2, 3, 4] triads
        to dyads, caps compact triads at ~40% of Expert, collapses <240t back-to-back chords, and shifts [3, 4]
        (B+O) and moving [2, 4]/[1, 4] dyads inward.
      - Medium (72-76): Preserves 8th/triplet/quarter melodic rhythm where local 2-bar density <= 2.2-2.4 NPS or
        skipping would leave a >480t gap. 0 triads; keeps 2-note dyads ONLY on strong beats (tick % 480 == 0,
        >=960t cooldown, <=25% of onsets) strictly on Fingers 1-2-3 ([0, 1] G+R, [1, 2] R+Y, [0, 2] G+Y;
        ZERO Blue/Orange chords), while wrapping single notes across Fingers 1-4 (0..3) with isolated climax Orange.
      - Easy (60-64): 100% single notes (0 chords), dt-driven retention (>=480-960t) guaranteeing >=1 playable
        note in every active Expert measure, with >=90% of single notes wrapped smoothly on Fingers 1-2-3 (G, R, Y).
    """
    all_reduced_events = []
    counts = {
        "Hard": {"gems": 0, "onsets": 0, "chords": 0, "triads": 0, "sustains": 0, "hopos": 0},
        "Medium": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
        "Easy": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
    }

    if not resolved_events:
        return all_reduced_events, counts

    bpm_val = max(40.0, float(global_bpm))
    bar_t_k = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))
    keys_dial_params = resolve_instrument_dial_params("KEYS_5LANE", dial)
    hard_8th_thin_bpm_k = float(keys_dial_params["hard_8th_thin_bpm"])
    sec_per_tick = 60.0 / (bpm_val * float(GRID_4TH))
    two_bar_sec = max(0.5, float(2 * bar_t_k) * sec_per_tick)

    expert_used_lanes = sorted(set(int(l) for ev in resolved_events for l in ev["lanes"] if 0 <= int(l) <= 4))
    if not expert_used_lanes:
        expert_used_lanes = [0, 1, 2, 3, 4]

    def clamp_to_expert_lanes(lane: int) -> int:
        if lane in expert_used_lanes:
            return int(lane)
        return int(min(expert_used_lanes, key=lambda x: abs(x - lane)))

    n_exp = len(resolved_events)
    exp_ticks = [int(ev["tick"]) for ev in resolved_events]
    active_exp_measures = sorted(set(t // bar_t_k for t in exp_ticks))
    active_song_sec = max(1.0, float(len(active_exp_measures) * bar_t_k) * sec_per_tick)
    global_active_nps = float(n_exp) / active_song_sec

    # Centered 2-measure [t - bar_t_k, t + bar_t_k) sliding window Expert onset density (NPS)
    local_2bar_nps = [0.0] * n_exp
    lo_ptr = 0
    hi_ptr = 0
    for idx_e, t_c in enumerate(exp_ticks):
        while lo_ptr < n_exp and exp_ticks[lo_ptr] < (t_c - bar_t_k):
            lo_ptr += 1
        while hi_ptr < n_exp and exp_ticks[hi_ptr] < (t_c + bar_t_k):
            hi_ptr += 1
        local_2bar_nps[idx_e] = float(max(1, hi_ptr - lo_ptr)) / two_bar_sec

    exp_annotated = []
    for idx_e, ev in enumerate(resolved_events):
        dt_exp = (exp_ticks[idx_e + 1] - exp_ticks[idx_e]) if (idx_e + 1 < n_exp) else None
        ev_bpm_k = bpm_val
        if tick_to_bpm_fn is not None:
            try:
                ev_bpm_k = max(40.0, float(tick_to_bpm_fn(int(exp_ticks[idx_e]))))
            except Exception:
                ev_bpm_k = bpm_val
        if "L" in ev and ev["L"] is not None and int(ev["L"]) > 0:
            unexp_dur = int(ev["L"])
        else:
            unexp_dur = _compute_unexpanded_expert_dur(ev, dt_exp, ev_bpm_k)
        exp_annotated.append((ev, unexp_dur, _extract_event_pitch_proxy(ev)))

    # 16th-note triplet (dt == 80) reduction on Hard Keys
    triplet_drop_indices: set[int] = set()
    triplet_keep_indices: set[int] = set()
    idx_t = 0
    while idx_t + 2 < n_exp:
        t0 = exp_ticks[idx_t]
        t1 = exp_ticks[idx_t + 1]
        t2 = exp_ticks[idx_t + 2]
        if (t1 - t0) == GRID_16TH_TRIPLET and (t2 - t1) == GRID_16TH_TRIPLET:
            t_after = exp_ticks[idx_t + 3] if (idx_t + 3 < n_exp) else (t2 + GRID_4TH)
            triplet_keep_indices.add(idx_t)
            if (t_after - t2) >= GRID_8TH_TRIPLET:
                triplet_drop_indices.add(idx_t + 1)
                triplet_keep_indices.add(idx_t + 2)
            else:
                triplet_keep_indices.add(idx_t + 1)
                triplet_drop_indices.add(idx_t + 2)
            idx_t += 3
        else:
            idx_t += 1

    # Detect rapid 16th-note bursts (3+ consecutive 16th-spaced notes, i.e., >=2 consecutive <=120t steps)
    burst_16th_indices: set[int] = set()
    run_start = 0
    for idx_b in range(1, n_exp + 1):
        if idx_b < n_exp and (exp_ticks[idx_b] - exp_ticks[idx_b - 1]) <= GRID_16TH:
            continue
        if (idx_b - run_start) >= 3:
            for k_b in range(run_start, idx_b):
                burst_16th_indices.add(k_b)
        run_start = idx_b


    is_rbn_keys_mode = str(profile_mode).strip().lower() == "rbn"
    hard_candidates = _reduce_keys_hard(
        resolved_events=resolved_events,
        exp_annotated=exp_annotated,
        exp_ticks=exp_ticks,
        n_exp=n_exp,
        bpm_val=bpm_val,
        tk=tk,
        ch=ch,
        is_rbn_keys_mode=is_rbn_keys_mode,
        hard_8th_thin_bpm_k=hard_8th_thin_bpm_k,
        expert_used_lanes=expert_used_lanes,
        clamp_to_expert_lanes=clamp_to_expert_lanes,
        local_2bar_nps=local_2bar_nps,
        triplet_drop_indices=triplet_drop_indices,
        triplet_keep_indices=triplet_keep_indices,
        burst_16th_indices=burst_16th_indices,
        all_reduced_events=all_reduced_events,
        counts=counts,
        tick_to_bpm_fn=tick_to_bpm_fn,
        ticks_per_measure=bar_t_k,
    )
    med_candidates = _reduce_keys_medium(
        exp_annotated=exp_annotated,
        exp_ticks=exp_ticks,
        n_exp=n_exp,
        bpm_val=bpm_val,
        tk=tk,
        ch=ch,
        is_rbn_keys_mode=is_rbn_keys_mode,
        expert_used_lanes=expert_used_lanes,
        clamp_to_expert_lanes=clamp_to_expert_lanes,
        local_2bar_nps=local_2bar_nps,
        global_active_nps=global_active_nps,
        hard_candidates=hard_candidates,
        all_reduced_events=all_reduced_events,
        counts=counts,
        tick_to_bpm_fn=tick_to_bpm_fn,
        ticks_per_measure=bar_t_k,
    )
    _reduce_keys_easy(
        exp_annotated=exp_annotated,
        exp_ticks=exp_ticks,
        n_exp=n_exp,
        bpm_val=bpm_val,
        tk=tk,
        ch=ch,
        is_rbn_keys_mode=is_rbn_keys_mode,
        expert_used_lanes=expert_used_lanes,
        clamp_to_expert_lanes=clamp_to_expert_lanes,
        active_exp_measures=active_exp_measures,
        global_active_nps=global_active_nps,
        med_candidates=med_candidates,
        all_reduced_events=all_reduced_events,
        counts=counts,
        ticks_per_measure=bar_t_k,
    )

    return all_reduced_events, counts


def reduce_drum_difficulties(
    expert_note_events: list[NoteEvent],
    tk: int = 3,
    ch: int = 10,
    global_bpm: float = 120.0,
    dial: int = DEFAULT_INSTRUMENT_DIAL,
    tick_to_bpm_fn=None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[list[NoteEvent], dict]:
    """
    RBN / C3 Multi-Difficulty Reducer for PART DRUMS:
      - Hard (84-88):
          * Un-flips `[mix 3 drums0d]` Disco Beats to Yellow 8th Hi-Hats (86) + Red Snares (85).
          * Thins kicks halfway between Medium and Expert (removing adjacent 8th/16th kicks).
          * Removes ALL kicks during drum fills; drops 50% of off-beat ghost snares (v <= 75).
          * Caps 16th-note rolls at < 140 BPM (trimming uneven roll starts to 8th/quarter grid lines).
          * Caps continuous 8th-note right-hand timekeeping at <= 170 BPM.
          * Collapses pre-crash R+Y snare/tom flams into single hits, and consolidates multi-pad crashes
            to Green (88), preserving G+Y (86+88) double crashes only after >= 1/4-note rest.
      - Medium (72-76):
          * Zero 3-limb hits (max 2 simultaneous gems).
          * Zero kicks or snares on off-beats between right-hand timekeeping gems.
          * Removes ALL kicks from fills.
          * Reduces right-hand 8th notes to quarter notes at >= 140 BPM.
          * Only quarter-note kicks at > 105 BPM (max 1 kick per bar at >= 170 BPM).
          * Pairs downbeat crashes with a kick (leaving off-beat crashes without a kick).
          * Clears the 8th note immediately after a crash at >= 120 BPM for hand recovery.
      - Easy (60-64):
          * Max 2 limbs per section: quiet/verse bars = Kick + Snare (no hats); loud/chorus bars = Hat + Snare (no kicks).
          * NEVER pairs any hand/pad gem with a Kick on the same tick; max 1 kick/bar at >= 170 BPM.
          * Single crashes (64) with ZERO kick or snare underneath.
          * Reduces fills to 1/4 notes (on Yellow Tom in quiet Kick+Snare sections).
    """
    bpm = float(global_bpm if global_bpm and global_bpm > 0 else 120.0)
    by_tick: dict[int, set[int]] = {}
    tom_ticks_by_measure: dict[int, int] = {}
    off16_snare_by_measure: dict[int, int] = {}
    cymbal_hits_by_measure: dict[int, int] = {}
    crash_measures: set[int] = set()
    ride_measures: set[int] = set()
    tom_y_ticks: set[int] = set()
    tom_b_ticks: set[int] = set()
    tom_g_ticks: set[int] = set()
    raw_98_cymbal_ticks: set[int] = set()
    raw_110_ticks: set[int] = set()
    explicit_fill_spans: list[tuple[int, int]] = []

    # Parse `[mix 3 drums0d]` ... `[mix 3 drums0]` Disco Flip text events so Hard/Med/Easy un-flip cleanly
    disco_events: list[tuple[int, bool]] = []
    max_ev_tick = 0
    for ev in expert_note_events:
        t_ev = int(getattr(ev, "t", 0))
        if t_ev > max_ev_tick:
            max_ev_tick = t_ev
        if getattr(ev, "mtype", None) == M_TEXT or isinstance(ev, MetaEvent):
            txt = (
                ev.value.decode("utf-8", "ignore")
                if isinstance(getattr(ev, "value", None), bytes)
                else str(getattr(ev, "value", ""))
            ).strip().lower()
            if "drums0d" in txt:
                disco_events.append((t_ev, True))
            elif "drums0" in txt:
                disco_events.append((t_ev, False))
    disco_events.sort(key=lambda x: x[0])
    disco_flip_spans: list[tuple[int, int]] = []
    open_disco_t: int | None = None
    for t_d, is_on in disco_events:
        if is_on and open_disco_t is None:
            open_disco_t = t_d
        elif (not is_on) and open_disco_t is not None:
            if t_d > open_disco_t:
                disco_flip_spans.append((open_disco_t, t_d))
            open_disco_t = None
    bar_t = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))
    if open_disco_t is not None:
        disco_flip_spans.append((open_disco_t, max_ev_tick + bar_t))

    def _is_disco_flipped(tick_q: int) -> bool:
        return any(d0 <= tick_q < d1 for (d0, d1) in disco_flip_spans)

    for ev in expert_note_events:
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            t_ev = int(ev.t)
            if p == 110:
                raw_110_ticks.add(t_ev)
                if not _is_disco_flipped(t_ev):
                    tom_y_ticks.add(t_ev)
            elif p == 111:
                tom_b_ticks.add(t_ev)
            elif p == 112:
                tom_g_ticks.add(t_ev)
            elif 120 <= p <= 124:
                explicit_fill_spans.append((t_ev, t_ev + int(ev.L)))

    snare_vel_by_tick: dict[int, int] = {}
    bar_has_kick_or_snare: set[int] = set()
    for ev in expert_note_events:
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            t_ev = int(ev.t)
            m_idx = t_ev // bar_t
            in_disco = _is_disco_flipped(t_ev)
            if 96 <= p <= 100:
                if p == 98 and (t_ev not in raw_110_ticks) and (not in_disco):
                    raw_98_cymbal_ticks.add(t_ev)
                if in_disco and p == 97:
                    # Un-flip Disco Red (97) -> Yellow Hi-Hat Cymbal (lane 2)
                    lane = 2
                    by_tick.setdefault(t_ev, set()).add(lane)
                    cymbal_hits_by_measure[m_idx] = cymbal_hits_by_measure.get(m_idx, 0) + 1
                elif in_disco and p == 98:
                    # Un-flip Disco Yellow (98) -> Red Snare (lane 1)
                    lane = 1
                    by_tick.setdefault(t_ev, set()).add(lane)
                    bar_has_kick_or_snare.add(m_idx)
                    snare_vel_by_tick[t_ev] = max(snare_vel_by_tick.get(t_ev, 0), int(getattr(ev, "v", NOTE_VELOCITY)))
                    if t_ev % GRID_8TH != 0:
                        off16_snare_by_measure[m_idx] = off16_snare_by_measure.get(m_idx, 0) + 1
                else:
                    lane = p - 96
                    by_tick.setdefault(t_ev, set()).add(lane)
                    if lane in (0, 1):
                        bar_has_kick_or_snare.add(m_idx)
                    if p == 97:
                        snare_vel_by_tick[t_ev] = max(snare_vel_by_tick.get(t_ev, 0), int(getattr(ev, "v", NOTE_VELOCITY)))
                        if t_ev % GRID_8TH != 0:
                            off16_snare_by_measure[m_idx] = off16_snare_by_measure.get(m_idx, 0) + 1
                    elif p == 98 and t_ev not in tom_y_ticks:
                        cymbal_hits_by_measure[m_idx] = cymbal_hits_by_measure.get(m_idx, 0) + 1
                    elif p == 99 and t_ev not in tom_b_ticks:
                        cymbal_hits_by_measure[m_idx] = cymbal_hits_by_measure.get(m_idx, 0) + 1
                        ride_measures.add(m_idx)
                    elif p == 100 and t_ev not in tom_g_ticks:
                        cymbal_hits_by_measure[m_idx] = cymbal_hits_by_measure.get(m_idx, 0) + 1
                        crash_measures.add(m_idx)
            elif p in (110, 111, 112):
                if not (p == 110 and in_disco):
                    tom_ticks_by_measure[m_idx] = tom_ticks_by_measure.get(m_idx, 0) + 1

    # Detect cached +120t beat-grid phase offset BEFORE classifying off-16th snare fills
    sorted_ticks = sorted(by_tick.keys())
    n_mod120 = sum(1 for t in sorted_ticks if (t % GRID_8TH) == GRID_16TH)
    n_mod0 = sum(1 for t in sorted_ticks if (t % GRID_8TH) == 0)
    eight_phase = GRID_16TH if (n_mod120 >= 3 * max(n_mod0, 1)) else 0
    if eight_phase == GRID_16TH:
        n_p120 = sum(1 for t in sorted_ticks if (t % GRID_4TH) == 120)
        n_p360 = sum(1 for t in sorted_ticks if (t % GRID_4TH) == 360)
        quarter_phase = 120 if n_p120 >= n_p360 else 360
    else:
        quarter_phase = 0

    # Sub-bar musical fill span detection (v5.7.0, phase-aware):
    # Instead of marking the ENTIRE bar as a fill whenever `>= 2` toms or `>= 3` off-16th snares appear
    # (which wiped Beats 1-2 groove kicks before a Beat 3-4 tom fill!), detect contiguous sub-bar fill
    # bursts `[burst_start, burst_end + GRID_16TH)` inside each fill measure.
    all_tom_ticks = sorted(tom_y_ticks | tom_b_ticks | tom_g_ticks)
    off16_snare_ticks = sorted(t_s for t_s in snare_vel_by_tick if ((t_s - eight_phase) % GRID_8TH) != 0)
    off16_snare_by_measure = {}
    for t_s in off16_snare_ticks:
        m_s = t_s // bar_t
        off16_snare_by_measure[m_s] = off16_snare_by_measure.get(m_s, 0) + 1
    fill_measures = {
        m
        for m in set(tom_ticks_by_measure.keys()) | set(off16_snare_by_measure.keys())
        if tom_ticks_by_measure.get(m, 0) >= 2 or off16_snare_by_measure.get(m, 0) >= 3
    }
    subbar_fill_spans: list[tuple[int, int]] = []
    for m_f in sorted(fill_measures):
        b_lo = m_f * bar_t
        b_hi = b_lo + bar_t
        m_tom_t = [t for t in all_tom_ticks if b_lo <= t < b_hi]
        m_sn16_t = [t for t in off16_snare_ticks if b_lo <= t < b_hi]
        burst_pts = sorted(set(m_tom_t + (m_sn16_t if len(m_sn16_t) >= 3 else [])))
        if len(burst_pts) >= 2:
            c_start = burst_pts[0]
            c_end = burst_pts[0]
            for pt_f in burst_pts[1:]:
                if pt_f - c_end <= GRID_4TH:
                    c_end = pt_f
                else:
                    if c_end > c_start:
                        subbar_fill_spans.append((c_start, min(b_hi, c_end + GRID_16TH)))
                    c_start = pt_f
                    c_end = pt_f
            if c_end > c_start:
                subbar_fill_spans.append((c_start, min(b_hi, c_end + GRID_16TH)))

    def _is_in_fill(tick_val: int) -> bool:
        if any(fs <= tick_val < fe for (fs, fe) in subbar_fill_spans):
            return True
        return any(fs <= tick_val < fe for (fs, fe) in explicit_fill_spans)

    def _is_cymbal(tick_val: int, lane_val: int) -> bool:
        if lane_val == 2:
            return tick_val not in tom_y_ticks
        if lane_val == 3:
            return tick_val not in tom_b_ticks
        if lane_val == 4:
            return tick_val not in tom_g_ticks
        return False

    crash_ticks = sorted(
        t for t, lset in by_tick.items() if (4 in lset) and (t not in tom_g_ticks)
    )
    expert_kick_count = sum(1 for t in sorted_ticks if 0 in by_tick[t])

    reduced_events: list[NoteEvent] = []
    counts = {
        "Hard": {"gems": 0, "onsets": 0, "kicks": 0},
        "Medium": {"gems": 0, "onsets": 0, "kicks": 0},
        "Easy": {"gems": 0, "onsets": 0, "kicks": 0},
    }

    if not sorted_ticks:
        return reduced_events, counts

    _dr_hard_prof = DIFFICULTY_REDUCTION_PROFILES["DRUMS"]["HARD"]
    _dr_med_prof = DIFFICULTY_REDUCTION_PROFILES["DRUMS"]["MEDIUM"]
    _dr_easy_prof = DIFFICULTY_REDUCTION_PROFILES["DRUMS"]["EASY"]
    hard_max_roll_bpm = float(_dr_hard_prof["max_16th_roll_bpm"])
    hard_double_crash_rest = int(_dr_hard_prof["allow_gy_double_crash_after_rest_ticks"])
    med_crash_rec_bpm = float(_dr_med_prof["post_crash_rh_recovery_delete_at_or_above_bpm"])
    med_crash_rec_win = int(_dr_med_prof["post_crash_rh_recovery_window_ticks"])
    med_quarter_kick_bpm = float(_dr_med_prof["quarter_only_kicks_above_bpm"])
    med_single_kick_bpm = float(_dr_med_prof["single_kick_per_bar_at_or_above_bpm"])
    easy_single_kick_bpm = float(_dr_easy_prof["single_kick_per_bar_at_or_above_bpm"])
    easy_fill_subdiv = int(_dr_easy_prof["fill_subdivision_ticks"])

    drum_dial_val = clamp_instrument_dial(dial)
    drum_dial_params = resolve_instrument_dial_params("DRUMS", drum_dial_val)
    hard_rh_8th_max_bpm = float(drum_dial_params["hard_rh_8th_max_bpm"])
    med_rh_8th_max_bpm = float(drum_dial_params["med_rh_8th_max_bpm"])
    hard_ghost_drop_ratio = float(drum_dial_params["hard_ghost_drop_ratio"])

    # Identify off-beat ghost snares (velocity <= 75) and drop hard_ghost_drop_ratio (50% at dial=5) on Hard
    ghost_snare_list = sorted(
        t for t, v_sn in snare_vel_by_tick.items()
        if v_sn <= 75 and ((t - quarter_phase) % GRID_4TH != 0) and not (_is_disco_flipped(t) and (t in raw_110_ticks))
    )
    if drum_dial_val == DEFAULT_INSTRUMENT_DIAL:
        dropped_hard_ghost_snares: set[int] = {
            t_gs for idx_gs, t_gs in enumerate(ghost_snare_list) if (idx_gs % 2 == 1)
        }
    elif not ghost_snare_list:
        dropped_hard_ghost_snares = set()
    else:
        n_gs = len(ghost_snare_list)
        n_drop_gs = int(round(float(n_gs) * hard_ghost_drop_ratio))
        if n_drop_gs <= 0:
            dropped_hard_ghost_snares = set()
        elif n_drop_gs >= n_gs:
            dropped_hard_ghost_snares = set(ghost_snare_list)
        else:
            dropped_hard_ghost_snares = {
                ghost_snare_list[int(np.floor((float(k_gs) + 0.5) * float(n_gs) / float(n_drop_gs)))]
                for k_gs in range(n_drop_gs)
            }

    # ------------------------------------------
    # 2. MEDIUM DRUMS (computed first so Hard kick target can sit halfway between Medium and Expert)
    # ------------------------------------------
    def _bpm_at(tick_q: int) -> float:
        if tick_to_bpm_fn is not None:
            try:
                return max(bpm, float(tick_to_bpm_fn(int(tick_q))))
            except Exception:
                return bpm
        return bpm

    def _bar_max_bpm(m_q: int) -> float:
        if tick_to_bpm_fn is None:
            return bpm
        b0 = int(m_q) * bar_t
        n_q_bar = max(1, bar_t // GRID_4TH)
        return max(_bpm_at(b0 + k_b * GRID_4TH) for k_b in range(n_q_bar))

    med_rows: list[tuple[int, list[int]]] = []
    last_med_t = -999999
    last_med_crash_t = -999999
    med_kicks_per_bar: dict[int, int] = {}
    allow_med_8th_rh = bpm < med_rh_8th_max_bpm

    # Determine measures that have continuous 8th-note right-hand timekeeping on Expert
    rh_8th_ticks_by_bar: dict[int, set[int]] = {}
    for t in sorted_ticks:
        if (t - eight_phase) % GRID_8TH == 0:
            if any(_is_cymbal(t, l) and l in (2, 3) for l in by_tick[t]):
                rh_8th_ticks_by_bar.setdefault(t // bar_t, set()).add(t)

    for t in sorted_ticks:
        m_idx = t // bar_t
        in_fill = _is_in_fill(t)
        loc_bpm_t = _bpm_at(t)
        bar_bpm_m = _bar_max_bpm(m_idx)
        allow_med_8th_t = allow_med_8th_rh and (loc_bpm_t < med_rh_8th_max_bpm)

        # Clear the 8th note immediately after a crash at >= med_crash_rec_bpm
        if loc_bpm_t >= med_crash_rec_bpm and 0 < (t - last_med_crash_t) <= med_crash_rec_win:
            continue

        lanes = sorted(by_tick[t])
        has_kick = 0 in lanes
        hand_lanes = [l for l in lanes if l > 0]
        if _is_disco_flipped(t) and (t in raw_110_ticks):
            hand_lanes = [l for l in hand_lanes if l != 2]
        rh_timekeeping_lanes = [l for l in hand_lanes if _is_cymbal(t, l) and l in (2, 3)]
        is_crash = (4 in hand_lanes) and (t not in tom_g_ticks)

        is_quarter = ((t - quarter_phase) % GRID_4TH == 0) and (t > last_med_t)
        is_offbeat_8th = (
            not is_quarter
            and ((t - eight_phase) % GRID_8TH == 0)
            and (t - last_med_t >= GRID_8TH)
            and (
                (allow_med_8th_t and bool(rh_timekeeping_lanes))
                or (allow_med_8th_t and in_fill and bool(hand_lanes))
                or (is_crash and loc_bpm_t < med_rh_8th_max_bpm)
            )
        )

        if not (is_quarter or is_offbeat_8th):
            continue

        # Remove ALL kicks from fills
        if in_fill:
            has_kick = False
            if hand_lanes:
                hand_lanes = [hand_lanes[0]]

        # Zero kicks or snares on off-beats between right-hand timekeeping gems,
        # and enforce quarter-note kicks only above med_quarter_kick_bpm.
        if (t - quarter_phase) % GRID_4TH != 0:
            if loc_bpm_t > med_quarter_kick_bpm or not rh_timekeeping_lanes:
                has_kick = False
            if not rh_timekeeping_lanes and not in_fill and not is_crash:
                hand_lanes = [l for l in hand_lanes if l != 1]
            elif rh_timekeeping_lanes and 1 in hand_lanes:
                # Never place snares on off-beats between RH timekeeping gems on Medium
                hand_lanes = [l for l in hand_lanes if l != 1]

        # At >= med_single_kick_bpm, cap kicks to at most 1 kick per bar
        if has_kick and bar_bpm_m >= med_single_kick_bpm and med_kicks_per_bar.get(m_idx, 0) >= 1:
            has_kick = False

        if is_crash:
            hand_lanes = [l for l in hand_lanes if not (_is_cymbal(t, l) and l in (2, 3))]
            if 4 not in hand_lanes:
                hand_lanes.append(4)
            hand_lanes = sorted(set(hand_lanes))
            if (t - quarter_phase) % GRID_4TH != 0:
                has_kick = False
                out_lanes = [4]
            else:
                can_pair_kick = (
                    (not in_fill)
                    and not (bar_bpm_m >= med_single_kick_bpm and med_kicks_per_bar.get(m_idx, 0) >= 1)
                )
                if (has_kick or ((t - quarter_phase) % bar_t == 0)) and can_pair_kick:
                    has_kick = True
                    out_lanes = [0, 4]
                else:
                    has_kick = False
                    out_lanes = hand_lanes[:2]
            last_med_crash_t = t
        else:
            # Zero 3-limb hits (max 2 simultaneous gems)
            if has_kick and len(hand_lanes) >= 2:
                if 1 in hand_lanes:
                    has_kick = False
                    out_lanes = hand_lanes[:2]
                else:
                    out_lanes = [0, hand_lanes[-1]]
            elif has_kick and len(hand_lanes) == 1:
                if ((t - quarter_phase) % bar_t == 0) or (1 not in hand_lanes and (t - quarter_phase) % GRID_4TH == 0):
                    out_lanes = [0, hand_lanes[0]]
                elif 1 in hand_lanes:
                    has_kick = False
                    out_lanes = [1]
                else:
                    out_lanes = [0, hand_lanes[0]]
            elif has_kick:
                out_lanes = [0]
            else:
                out_lanes = hand_lanes[:2]

        if not out_lanes:
            continue

        med_rows.append((t, out_lanes))
        if 0 in out_lanes:
            med_kicks_per_bar[m_idx] = med_kicks_per_bar.get(m_idx, 0) + 1
        last_med_t = t

    med_kick_count = sum(1 for _, ol in med_rows if 0 in ol)

    # ------------------------------------------
    # 1. HARD DRUMS (MIDI 84-88)
    # ------------------------------------------
    allowed_hard_16th_ticks: set[int] = set()
    suppressed_hard_roll_exit_ticks: set[int] = set()

    def _finalize_hard_16th_roll(rc_raw: list[int]) -> None:
        rc = list(rc_raw)
        if len(rc) < 3:
            return
        if (rc[0] - eight_phase) % GRID_8TH != 0:
            rc = rc[1:]
        if len(rc) > 8:
            rc = rc[:8]
        if len(rc) % 2 == 1:
            rc = rc[:-1]
        if len(rc) < 2:
            return
        next_8th_t = rc[-1] + GRID_16TH
        next_has_hand = any(l > 0 for l in by_tick.get(next_8th_t, ()))
        if next_has_hand:
            next_is_crash = (4 in by_tick.get(next_8th_t, ())) and (next_8th_t not in tom_g_ticks)
            if next_is_crash:
                if len(rc) >= 4:
                    rc = rc[:-2]
                    suppressed_hard_roll_exit_ticks.add(rc[-1] + GRID_16TH)
                else:
                    return
            else:
                suppressed_hard_roll_exit_ticks.add(next_8th_t)
        allowed_hard_16th_ticks.update(rc)

    if bpm < hard_max_roll_bpm:
        hand_ticks = [
            t
            for t in sorted_ticks
            if (not _is_disco_flipped(t))
            and any(l > 0 for l in by_tick[t])
            and _bpm_at(t) < hard_max_roll_bpm
        ]
        run_cur: list[int] = []
        for ht in hand_ticks:
            if not run_cur or (ht - run_cur[-1]) == GRID_16TH:
                run_cur.append(ht)
            else:
                _finalize_hard_16th_roll(run_cur)
                run_cur = [ht]
        _finalize_hard_16th_roll(run_cur)

    hard_rows: list[tuple[int, list[int]]] = []
    last_hard_t = -999999
    last_hard_kick_t = -999999
    for t in sorted_ticks:
        is_roll_16th = t in allowed_hard_16th_ticks
        if not (is_roll_16th or (((t - eight_phase) % GRID_8TH == 0) and t > last_hard_t) or (t - last_hard_t >= GRID_8TH)):
            continue

        m_idx = t // bar_t
        in_fill = _is_in_fill(t)
        loc_bpm_t = _bpm_at(t)
        lanes = sorted(by_tick[t])
        has_kick = 0 in lanes
        hand_lanes = [] if (t in suppressed_hard_roll_exit_ticks) else [l for l in lanes if l > 0]
        if _is_disco_flipped(t) and (t in raw_110_ticks):
            hand_lanes = [l for l in hand_lanes if l != 2]

        # Drop 50% of off-beat ghost snares on Hard
        if t in dropped_hard_ghost_snares and 1 in hand_lanes:
            hand_lanes = [l for l in hand_lanes if l != 1]

        # Remove ALL kicks during drum fills (and on 16th roll subdivisions)
        if in_fill or (is_roll_16th and (t - eight_phase) % GRID_8TH != 0):
            has_kick = False

        # Remove adjacent 8th/16th kicks (< 480 ticks); 3-limb hits (Kick + 2 hands) are legal on RB3 Hard Drums
        if has_kick and (t - last_hard_kick_t) < GRID_4TH:
            has_kick = False

        # Cap continuous 8th-note right-hand timekeeping at <= hard_rh_8th_max_bpm (170.0 at dial=5)
        if loc_bpm_t > hard_rh_8th_max_bpm and ((t - quarter_phase) % GRID_4TH != 0) and len(rh_8th_ticks_by_bar.get(m_idx, set())) >= 4:
            hand_lanes = [l for l in hand_lanes if not (_is_cymbal(t, l) and l in (2, 3))]

        # Consolidate multi-pad crashes to Green (lane 4), allowing G+Y ([2, 4]) ONLY after >= 1/4 rest
        cymbal_lanes = [l for l in hand_lanes if _is_cymbal(t, l)]
        if len(cymbal_lanes) >= 2 and (4 in cymbal_lanes or t not in tom_g_ticks):
            non_cym = [l for l in hand_lanes if not _is_cymbal(t, l)]
            if (
                2 in cymbal_lanes
                and 4 in cymbal_lanes
                and not non_cym
                and (t - last_hard_t) >= hard_double_crash_rest
                and last_hard_t >= 0
            ):
                hand_lanes = [2, 4]
                has_kick = False
            else:
                hand_lanes = sorted(set(non_cym + [4]))

        if len(hand_lanes) > 2:
            hand_lanes = [hand_lanes[0], hand_lanes[-1]]

        # Collapse pre-crash R+Y snare/tom flams into single hits
        if (
            len(hand_lanes) >= 2
            and not all(_is_cymbal(t, l) for l in hand_lanes)
            and any(0 < (ct - t) <= GRID_4TH for ct in crash_ticks)
        ):
            hand_lanes = [1] if (1 in hand_lanes) else [hand_lanes[0]]

        out_lanes = ([0] if has_kick else []) + hand_lanes
        if not out_lanes:
            continue

        hard_rows.append((t, out_lanes))
        if has_kick:
            last_hard_kick_t = t
        last_hard_t = t

    # Thin Hard kicks halfway between Medium and Expert when Expert has > 4 kicks (while strictly preserving Hard > Medium gems)
    if expert_kick_count > 4:
        target_hard_kicks = max(med_kick_count, int(round(0.5 * (expert_kick_count + med_kick_count))))
        cur_hard_kick_indices = [idx for idx, (_, ol) in enumerate(hard_rows) if 0 in ol]
        cur_hard_gems = sum(len(ol) for _, ol in hard_rows)
        cur_med_gems = sum(len(ol) for _, ol in med_rows)
        max_safe_drop = max(0, cur_hard_gems - cur_med_gems - 1)
        max_solo_onset_drop = max(0, len(hard_rows) - len(med_rows))
        if len(cur_hard_kick_indices) > target_hard_kicks and max_safe_drop > 0:
            n_drop_k = min(len(cur_hard_kick_indices) - target_hard_kicks, max_safe_drop)
            off_q_multi = [
                idx for idx in cur_hard_kick_indices
                if ((hard_rows[idx][0] - quarter_phase) % GRID_4TH != 0) and len(hard_rows[idx][1]) > 1
            ]
            non_db_multi = [
                idx for idx in cur_hard_kick_indices
                if ((hard_rows[idx][0] - quarter_phase) % GRID_4TH == 0)
                and ((hard_rows[idx][0] - quarter_phase) % bar_t != 0)
                and len(hard_rows[idx][1]) > 1
            ]
            db_multi = [
                idx for idx in cur_hard_kick_indices
                if ((hard_rows[idx][0] - quarter_phase) % bar_t == 0) and len(hard_rows[idx][1]) > 1
            ]
            off_q_solo = [
                idx for idx in cur_hard_kick_indices
                if ((hard_rows[idx][0] - quarter_phase) % GRID_4TH != 0) and len(hard_rows[idx][1]) == 1
            ]
            non_db_solo = [
                idx for idx in cur_hard_kick_indices
                if ((hard_rows[idx][0] - quarter_phase) % GRID_4TH == 0)
                and ((hard_rows[idx][0] - quarter_phase) % bar_t != 0)
                and len(hard_rows[idx][1]) == 1
            ]
            drop_k_set: set[int] = set()
            solo_drops_used = 0
            for pool, is_solo_pool in (
                (off_q_multi, False),
                (non_db_multi, False),
                (db_multi, False),
                (off_q_solo, True),
                (non_db_solo, True),
            ):
                rem = n_drop_k - len(drop_k_set)
                if is_solo_pool:
                    rem = min(rem, max(0, max_solo_onset_drop - solo_drops_used))
                if rem <= 0 or not pool:
                    continue
                if len(pool) <= rem:
                    drop_k_set.update(pool)
                    if is_solo_pool:
                        solo_drops_used += len(pool)
                else:
                    picks = np.linspace(0, len(pool) - 1, rem, dtype=int)
                    for p in picks:
                        idx_p = pool[int(p)]
                        if idx_p not in drop_k_set:
                            drop_k_set.add(idx_p)
                            if is_solo_pool:
                                solo_drops_used += 1
            if drop_k_set:
                new_hard_rows: list[tuple[int, list[int]]] = []
                for idx, (t_h, ol_h) in enumerate(hard_rows):
                    if idx in drop_k_set:
                        ol_h = [x for x in ol_h if x != 0]
                    if ol_h:
                        new_hard_rows.append((t_h, ol_h))
                hard_rows = new_hard_rows

    for t_h, ol_h in hard_rows:
        for l in ol_h:
            reduced_events.append(
                NoteEvent(
                    t=t_h,
                    n=Pitch(DIFF_BASE_PITCH["Hard"] + l),
                    L=TAP_GATE_TICKS,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )
        counts["Hard"]["onsets"] += 1
        counts["Hard"]["gems"] += len(ol_h)
        if 0 in ol_h:
            counts["Hard"]["kicks"] += 1

    # ------------------------------------------
    # 3. EASY DRUMS (MIDI 60-64: Max 2 limbs/section; 0 Kick+Hand pairs; single crashes; 1/4 fills on Y_TOM in verse)
    # ------------------------------------------
    easy_rows: list[tuple[int, list[int]]] = []
    easy_extra_110_ticks: set[int] = set()
    last_easy_t = -999999
    easy_kicks_per_bar: dict[int, int] = {}
    for t in sorted_ticks:
        m_idx = t // bar_t
        in_fill = _is_in_fill(t)
        bar_bpm_m = _bar_max_bpm(m_idx)
        is_loud_bar = (
            (m_idx in crash_measures)
            or (m_idx in ride_measures)
            or (cymbal_hits_by_measure.get(m_idx, 0) >= 6)
        )
        lanes = sorted(by_tick[t])
        is_half = ((t - quarter_phase) % GRID_HALF == 0 and t > last_easy_t) or (
            not in_fill and ((t - quarter_phase) % GRID_4TH == 0) and (t - last_easy_t >= GRID_HALF)
        )
        is_quarter_fill = in_fill and ((t - quarter_phase) % easy_fill_subdiv == 0) and (t - last_easy_t >= easy_fill_subdiv)
        is_quarter_backbeat = (
            not is_half
            and ((t - quarter_phase) % GRID_4TH == 0)
            and (t - last_easy_t >= GRID_4TH)
            and (1 in lanes or (is_loud_bar and (4 in lanes and t not in tom_g_ticks)))
        )
        if not (is_half or is_quarter_backbeat or is_quarter_fill):
            continue

        hand_lanes = [l for l in lanes if l > 0]
        if _is_disco_flipped(t) and (t in raw_110_ticks):
            hand_lanes = [l for l in hand_lanes if l != 2]
        cym_lanes = [l for l in hand_lanes if _is_cymbal(t, l)]
        is_crash = (4 in cym_lanes)

        out_easy: list[int] = []
        if in_fill:
            # Reduce fills to 1/4 notes only; in quiet Kick+Snare sections NEVER emit Hat/Ride cymbals
            # (lanes 2/3 without Pro Tom markers) because Easy strictly bans mixing Kick + Hat/Ride (>2 limbs).
            if ((t - quarter_phase) % GRID_4TH == 0) and hand_lanes:
                has_tom_hit = (t in tom_y_ticks) or (t in tom_b_ticks) or (t in tom_g_ticks)
                if not is_loud_bar:
                    if has_tom_hit and (t not in raw_98_cymbal_ticks) and (not _is_disco_flipped(t)):
                        out_easy = [2]
                        if t not in raw_110_ticks:
                            easy_extra_110_ticks.add(t)
                    elif 1 in hand_lanes:
                        out_easy = [1]
                    else:
                        safe_toms = [l for l in hand_lanes if not _is_cymbal(t, l)]
                        if safe_toms:
                            out_easy = [safe_toms[0]]
                        elif 4 in cym_lanes:
                            out_easy = [4]
                else:
                    out_easy = [1 if 1 in hand_lanes else hand_lanes[0]]
        elif is_crash:
            # Single crashes with ZERO kick or snare underneath on Easy
            out_easy = [4]
        elif is_loud_bar:
            # Loud chorus bar: 2-Hand (Hat/Ride + Snare) groove with ZERO kicks
            primary_cym = cym_lanes[0] if cym_lanes else None
            if (1 in hand_lanes) and (primary_cym is not None):
                out_easy = sorted([1, primary_cym])
            elif 1 in hand_lanes:
                out_easy = [1]
            elif primary_cym is not None:
                out_easy = [primary_cym]
            elif hand_lanes:
                out_easy = [hand_lanes[0]]
        else:
            # Quieter verse bar: strictly 2-limb Kick + Snare on SEPARATE beats (no hats/cymbals!)
            if is_quarter_backbeat and (1 in lanes):
                out_easy = [1]
            elif 0 in lanes and not (1 in lanes and (t - quarter_phase) % GRID_HALF != 0):
                if bar_bpm_m >= easy_single_kick_bpm and easy_kicks_per_bar.get(m_idx, 0) >= 1:
                    if 1 in lanes:
                        out_easy = [1]
                else:
                    out_easy = [0]
            elif 1 in lanes:
                out_easy = [1]
            elif (m_idx not in bar_has_kick_or_snare) and hand_lanes:
                # Only if an entire intro/count-in bar has zero kicks and zero snares on Expert
                safe_easy_toms = [l for l in hand_lanes if not _is_cymbal(t, l)]
                if safe_easy_toms:
                    out_easy = [safe_easy_toms[0]]
                else:
                    out_easy = [2 if any(l >= 2 for l in hand_lanes) else hand_lanes[0]]

        # Universal Easy Invariant: NEVER pair Kick (0) with any hand gem!
        if 0 in out_easy and len(out_easy) > 1:
            out_easy = [0]

        if not out_easy:
            continue

        easy_rows.append((t, out_easy))
        if 0 in out_easy:
            easy_kicks_per_bar[m_idx] = easy_kicks_per_bar.get(m_idx, 0) + 1
        last_easy_t = t

    # ------------------------------------------
    # 3b. HARD >= MEDIUM DRUM ONSET MONOTONICITY GUARD
    # ------------------------------------------
    if len(med_rows) > len(hard_rows) and hard_rows:
        hard_tick_set = {t_h for t_h, _ in hard_rows}
        drop_med_n = len(med_rows) - len(hard_rows)
        med_drop_order = sorted(
            range(len(med_rows)),
            key=lambda i_m: (
                0 if (med_rows[i_m][0] not in hard_tick_set) else 1,
                0 if ((med_rows[i_m][0] - quarter_phase) % GRID_4TH != 0) else 1,
                0 if ((med_rows[i_m][0] - quarter_phase) % bar_t != 0) else 1,
                len(med_rows[i_m][1]),
                -i_m,
            ),
        )
        drop_m_idx = set(med_drop_order[:drop_med_n])
        for i_d in drop_m_idx:
            t_d, ol_d = med_rows[i_d]
            if 0 in ol_d:
                m_d = t_d // bar_t
                if med_kicks_per_bar.get(m_d, 0) > 0:
                    med_kicks_per_bar[m_d] -= 1
        med_rows = [row for i_m, row in enumerate(med_rows) if i_m not in drop_m_idx]

    # ------------------------------------------
    # 4. MEDIUM >= EASY DRUM MONOTONICITY GUARD (v5.5.5)
    # ------------------------------------------
    hard_gem_count = sum(len(ol) for _, ol in hard_rows)
    med_gem_count = sum(len(ol) for _, ol in med_rows)
    easy_gem_count = sum(len(ol) for _, ol in easy_rows)

    if easy_gem_count > 0 and (
        med_gem_count < easy_gem_count
        or (len(sorted_ticks) >= 24 and med_gem_count <= easy_gem_count)
    ):
        med_by_tick: dict[int, list[int]] = {t_m: list(ol_m) for t_m, ol_m in med_rows}
        hard_by_tick: dict[int, list[int]] = {t_h: list(ol_h) for t_h, ol_h in hard_rows}
        med_crash_set: set[int] = {
            t_m for t_m, ol_m in med_rows if (4 in ol_m) and (t_m not in tom_g_ticks)
        }
        max_med_cap = (
            max(1, min(hard_gem_count - 1, int(0.85 * hard_gem_count)))
            if hard_gem_count >= 10
            else max(1, hard_gem_count - 1)
        )

        def _med_target_ok() -> bool:
            req = max(
                easy_gem_count + (1 if (easy_gem_count > 0 and hard_gem_count > easy_gem_count) else 0),
                int(1.15 * easy_gem_count),
            )
            return med_gem_count >= req

        # Pass A1: Restore dropped on-beat quarter-note 2nd limbs (cymbals or kicks) from Hard onto existing Medium ticks
        for t_m in sorted(med_by_tick.keys()):
            if _med_target_ok() or med_gem_count >= max_med_cap:
                break
            if ((t_m - quarter_phase) % GRID_4TH != 0) or _is_in_fill(t_m):
                continue
            cur_ol = med_by_tick[t_m]
            h_ol = hard_by_tick.get(t_m, [])
            if len(cur_ol) != 1 or len(h_ol) < 2:
                continue
            cur_l = cur_ol[0]
            m_idx = t_m // bar_t
            loc_bpm_m = _bpm_at(t_m)
            bar_bpm_m = _bar_max_bpm(m_idx)
            added_l: int | None = None
            for cand_l in h_ol:
                if cand_l == cur_l:
                    continue
                if cand_l == 0:
                    if bar_bpm_m >= 170.0 and med_kicks_per_bar.get(m_idx, 0) >= 1:
                        continue
                    added_l = 0
                    break
                if _is_cymbal(t_m, cand_l):
                    if cand_l == 4 and loc_bpm_m >= 120.0 and any(0 < (tn - t_m) <= GRID_8TH for tn in med_by_tick):
                        continue
                    added_l = cand_l
                    break
            if added_l is not None:
                med_by_tick[t_m] = sorted([cur_l, added_l])
                if added_l == 0:
                    med_kicks_per_bar[m_idx] = med_kicks_per_bar.get(m_idx, 0) + 1
                if added_l == 4 and (t_m not in tom_g_ticks):
                    med_crash_set.add(t_m)
                med_gem_count += 1

        # Pass A2: Retain additional quarter-spaced (>= 480t) groove hits from Hard not yet present in Medium
        if not _med_target_ok() and med_gem_count < max_med_cap:
            on_beat_hard = [
                (t_h, ol_h)
                for t_h, ol_h in hard_rows
                if (t_h not in med_by_tick) and ((t_h - quarter_phase) % GRID_4TH == 0)
            ]
            shifted_quarter_hard = [
                (t_h, ol_h)
                for t_h, ol_h in hard_rows
                if (t_h not in med_by_tick) and ((t_h - quarter_phase) % GRID_4TH != 0) and (t_h % GRID_16TH == 0)
            ]
            for t_h, ol_h in (on_beat_hard + shifted_quarter_hard):
                if _med_target_ok() or med_gem_count >= max_med_cap or len(med_by_tick) >= len(hard_rows):
                    break
                if any(abs(t_h - t_prev) < GRID_4TH for t_prev in med_by_tick):
                    continue
                loc_bpm_h = _bpm_at(t_h)
                if loc_bpm_h >= 120.0 and any(0 < (t_h - ct) <= GRID_8TH for ct in med_crash_set):
                    continue
                m_idx = t_h // bar_t
                bar_bpm_m = _bar_max_bpm(m_idx)
                in_f = _is_in_fill(t_h)
                h_hands = [x for x in ol_h if x > 0]
                h_kick = (
                    (0 in ol_h)
                    and (not in_f)
                    and not (loc_bpm_h > 105.0 and ((t_h - quarter_phase) % GRID_4TH != 0))
                    and not (bar_bpm_m >= 170.0 and med_kicks_per_bar.get(m_idx, 0) >= 1)
                )
                is_cr = (4 in h_hands) and (t_h not in tom_g_ticks)
                if in_f:
                    cand_ol = [h_hands[0]] if h_hands else []
                elif is_cr:
                    if loc_bpm_h >= 120.0 and any(0 < (tn - t_h) <= GRID_8TH for tn in med_by_tick):
                        continue
                    if (t_h - quarter_phase) % GRID_4TH != 0:
                        cand_ol = [4]
                    else:
                        cand_ol = [0, 4] if h_kick else [4]
                else:
                    if h_kick and h_hands:
                        cand_ol = [0, h_hands[-1]] if ((t_h - quarter_phase) % GRID_4TH == 0) else [h_hands[-1]]
                    elif h_kick:
                        cand_ol = [0]
                    else:
                        cand_ol = h_hands[:2]
                if not cand_ol:
                    continue
                if len(cand_ol) > 2:
                    cand_ol = cand_ol[:2]
                if med_gem_count + len(cand_ol) > max_med_cap and len(cand_ol) == 2:
                    cand_ol = [cand_ol[-1]]
                if med_gem_count + len(cand_ol) > max_med_cap:
                    continue
                med_by_tick[t_h] = sorted(cand_ol)
                if 0 in cand_ol:
                    med_kicks_per_bar[m_idx] = med_kicks_per_bar.get(m_idx, 0) + 1
                if (4 in cand_ol) and (t_h not in tom_g_ticks):
                    med_crash_set.add(t_h)
                med_gem_count += len(cand_ol)

        med_rows = sorted(med_by_tick.items(), key=lambda x: x[0])

        # Pass B: If Medium still trails 1.15 * Easy, thin Easy 2-hand pairs to single snare/cymbal hits
        if not _med_target_ok():
            for idx_e in range(len(easy_rows)):
                if _med_target_ok():
                    break
                t_e, ol_e = easy_rows[idx_e]
                if len(ol_e) > 1:
                    kept_l = 1 if (1 in ol_e) else ol_e[0]
                    easy_gem_count -= len(ol_e) - 1
                    easy_rows[idx_e] = (t_e, [kept_l])

        # Pass C: Final safety thin on non-downbeat multi-hit Easy measures if Hard ceiling constrained Medium
        if not _med_target_ok() and len(easy_rows) > 1:
            bar_counts: dict[int, int] = {}
            for t_e, _ in easy_rows:
                b_e = t_e // bar_t
                bar_counts[b_e] = bar_counts.get(b_e, 0) + 1
            kept_easy: list[tuple[int, list[int]]] = []
            for idx_e, (t_e, ol_e) in enumerate(easy_rows):
                b_e = t_e // bar_t
                if (
                    (not _med_target_ok())
                    and (t_e % bar_t != 0)
                    and bar_counts.get(b_e, 0) >= 2
                ):
                    bar_counts[b_e] -= 1
                    easy_gem_count -= len(ol_e)
                    continue
                kept_easy.append((t_e, ol_e))
            easy_rows = kept_easy

    # Final Medium RH-cymbal off-beat kick/snare guard (ensures zero off-beat [0]/[1] between RH cymbal hits <= 480t)
    if len(med_rows) >= 3:
        med_cym_ticks = [
            t_m for t_m, ol_m in med_rows if any(_is_cymbal(t_m, l) for l in ol_m)
        ]
        if len(med_cym_ticks) >= 2:
            between_spans = [
                (med_cym_ticks[k_c], med_cym_ticks[k_c + 1])
                for k_c in range(len(med_cym_ticks) - 1)
                if 0 < (med_cym_ticks[k_c + 1] - med_cym_ticks[k_c]) <= GRID_4TH
            ]
            if between_spans:
                cleaned_med_rows: list[tuple[int, list[int]]] = []
                for t_m, ol_m in med_rows:
                    if not any(_is_cymbal(t_m, l) for l in ol_m) and any(ta < t_m < tb for ta, tb in between_spans):
                        ol_m = [l for l in ol_m if l not in (0, 1)]
                    if ol_m:
                        cleaned_med_rows.append((t_m, ol_m))
                med_rows = cleaned_med_rows

    # Re-verify Medium >= Easy (both gems AND onsets) after final Medium RH-cymbal off-beat guard so Easy can never exceed Medium
    med_gem_final = sum(len(ol_m) for _, ol_m in med_rows)
    easy_gem_final = sum(len(ol_e) for _, ol_e in easy_rows)
    if (easy_gem_final > med_gem_final or len(easy_rows) > len(med_rows)) and len(easy_rows) > 1:
        med_tick_set_final = {t_m for t_m, _ in med_rows}
        # Pass 1: drop non-downbeat Easy onsets (preferring ticks not present on Medium) when Easy onsets or gems exceed Medium
        for prefer_non_med in (True, False):
            if easy_gem_final <= med_gem_final and len(easy_rows) <= len(med_rows):
                break
            next_easy: list[tuple[int, list[int]]] = []
            for t_e, ol_e in easy_rows:
                need_drop_onset = len(easy_rows) - len(med_rows)
                if (
                    (easy_gem_final > med_gem_final or (len(next_easy) + 1 > len(med_rows)))
                    and ((t_e - quarter_phase) % bar_t != 0)
                    and (not prefer_non_med or (t_e not in med_tick_set_final))
                    and len(next_easy) + 1 <= max(1, len(easy_rows))
                ):
                    if len(ol_e) > 1 and easy_gem_final > med_gem_final and len(easy_rows) <= len(med_rows):
                        ol_e = [ol_e[0]]
                        easy_gem_final -= 1
                        next_easy.append((t_e, ol_e))
                    elif need_drop_onset > 0 or easy_gem_final > med_gem_final:
                        easy_gem_final -= len(ol_e)
                        continue
                next_easy.append((t_e, ol_e))
            if next_easy:
                easy_rows = next_easy
        # Pass 2: if Easy still exceeds Medium on downbeat-only charts, trim from the tail keeping >= 1 note when Medium has >= 1
        while len(easy_rows) > max(1, len(med_rows)) and len(med_rows) > 0:
            _, dropped_ol = easy_rows.pop()
            easy_gem_final -= len(dropped_ol)
        if easy_gem_final > med_gem_final and easy_rows:
            for idx_ef in range(len(easy_rows) - 1, -1, -1):
                if easy_gem_final <= med_gem_final:
                    break
                te_f, ole_f = easy_rows[idx_ef]
                if len(ole_f) > 1:
                    easy_rows[idx_ef] = (te_f, [ole_f[0]])
                    easy_gem_final -= len(ole_f) - 1

    for t_m, ol_m in med_rows:
        for l in ol_m:
            reduced_events.append(
                NoteEvent(
                    t=t_m,
                    n=Pitch(DIFF_BASE_PITCH["Medium"] + l),
                    L=TAP_GATE_TICKS,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )
        counts["Medium"]["onsets"] += 1
        counts["Medium"]["gems"] += len(ol_m)
        if 0 in ol_m:
            counts["Medium"]["kicks"] += 1

    kept_easy_y_ticks: set[int] = set()
    for t_e, ol_e in easy_rows:
        for l in ol_e:
            if l == 2:
                kept_easy_y_ticks.add(t_e)
            reduced_events.append(
                NoteEvent(
                    t=t_e,
                    n=Pitch(DIFF_BASE_PITCH["Easy"] + l),
                    L=TAP_GATE_TICKS,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )
        counts["Easy"]["onsets"] += 1
        counts["Easy"]["gems"] += len(ol_e)
        if 0 in ol_e:
            counts["Easy"]["kicks"] += 1

    # NEVER emit track-wide Pro Tom marker `MIDI 110` on ticks where Expert has a Yellow Cymbal (`raw_98_cymbal_ticks`)
    # or Disco Flip is active, because `110` applies across ALL difficulties and would flip Expert's Hi-Hat into a Tom!
    for t_y110 in sorted(easy_extra_110_ticks & kept_easy_y_ticks):
        if (t_y110 not in raw_98_cymbal_ticks) and (not _is_disco_flipped(t_y110)) and (t_y110 not in raw_110_ticks):
            reduced_events.append(
                NoteEvent(
                    t=t_y110,
                    n=Pitch(110),
                    L=TAP_GATE_TICKS,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )

    return reduced_events, counts


def reduce_pro_keys_difficulties(
    work_evs: list,
    shifts_x: list[tuple[int, int]],
    max_tick: int,
    global_bpm: float,
    tick_to_bpm_fn=None,
    ch: int = 3,
    viewport_table: dict[int, tuple[int, int]] | None = None,
    dial: int = DEFAULT_INSTRUMENT_DIAL,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[dict[str, list[NoteEvent]], dict[str, dict]]:
    """
    RBN / C3 25-Key Pro Keys Multi-Difficulty Reducer (`PRO_KEYS_25` -> `PART REAL_KEYS_H/M/E`):
      - `PART REAL_KEYS_H`:
          * Strips 16ths, grace notes, LH helper notes, and ALL Solo (115), Glissando (126),
            Trill (127), Overdrive (116), and text markers.
          * 2-3 note chords within a 7th (<= 11 semitones); max melodic jump <= 11 semitones
            (double release gap pullback when jump > 7 semitones); up to 3 overlapping notes.
          * Prunes infrequent shifts (requiring >= 1-bar stay and >= 3 notes to justify a mid-song shift).
      - `PART REAL_KEYS_M`:
          * Zero Expert markers (115/116/126/127) and zero mid-song shifts (single optimal static
            10-key window in {0, 5, 9} at tick 0).
          * Max 2-note chords within a 6th (<= 9 semitones); max melodic jump <= 9 semitones (6th);
            zero overlapping notes; >= 1/4-note (480t) sustain gap (< 360t collapsed to tap).
      - `PART REAL_KEYS_E`:
          * Zero Expert markers and single static 10-key window matching Medium's exact tick-0 shift.
          * ZERO CHORDS (single notes only); max melodic jump <= 7 semitones (5th); zero overlaps;
            >= 1/4-note (480t) sustain gap.
    """
    if tick_to_bpm_fn is None:
        tick_to_bpm_fn = lambda _t: float(global_bpm)

    _pk_hard_prof = DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"]["HARD"]
    _pk_med_prof = DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"]["MEDIUM"]
    _pk_easy_prof = DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"]["EASY"]
    pk_pitch_lo, pk_pitch_hi = (int(x) for x in _pk_hard_prof["pitch_range"])
    pk_hard_max_span = int(_pk_hard_prof["max_chord_span_semitones"])
    pk_hard_max_jump = int(_pk_hard_prof["max_melodic_jump_semitones"])
    pk_hard_dbl_jump = int(_pk_hard_prof["large_jump_double_rest_threshold_semitones"])
    pk_med_max_span = int(_pk_med_prof["max_chord_span_semitones"])
    pk_med_max_jump = int(_pk_med_prof["max_melodic_jump_semitones"])
    pk_med_sus_gap = int(_pk_med_prof["sustain_gap_ticks"])
    pk_med_min_sus = int(_pk_med_prof["min_surviving_sustain_ticks"])
    pk_easy_max_jump = int(_pk_easy_prof["max_melodic_jump_semitones"])
    pk_easy_sus_gap = int(_pk_easy_prof["sustain_gap_ticks"])
    pk_easy_min_sus = int(_pk_easy_prof["min_surviving_sustain_ticks"])

    pk_dial_params = resolve_instrument_dial_params("PRO_KEYS_25", dial)
    hard_max_notes_pk = int(pk_dial_params["hard_max_notes"])
    med_max_notes_pk = int(pk_dial_params["med_max_notes"])

    def _cap_hard_pk_chord(p_list: list[int]) -> list[int]:
        if len(p_list) <= hard_max_notes_pk:
            return p_list
        if hard_max_notes_pk <= 1:
            return [p_list[-1]]
        if hard_max_notes_pk == 2:
            return [p_list[0], p_list[-1]]
        return [p_list[0], p_list[len(p_list) // 2], p_list[-1]]

    vp_bounds: dict[int, tuple[int, int]] = {}
    src_vp_map = viewport_table if viewport_table is not None else PRO_KEYS_VALID_WHITE_KEY_SHIFTS
    for k_vp, val_vp in src_vp_map.items():
        vp_bounds[int(k_vp)] = (int(val_vp[0]), int(val_vp[1]))

    if not work_evs:
        return (
            {"PART REAL_KEYS_H": [], "PART REAL_KEYS_M": [], "PART REAL_KEYS_E": []},
            {
                "PART REAL_KEYS_H": {"onsets": 0, "gems": 0, "chords": 0, "shifts": 0},
                "PART REAL_KEYS_M": {"onsets": 0, "gems": 0, "chords": 0, "shifts": 0, "fixed_viewport": 5},
                "PART REAL_KEYS_E": {"onsets": 0, "gems": 0, "chords": 0, "shifts": 0, "fixed_viewport": 5},
            },
        )

    def _vp_at_tick(shifts_list: list[tuple[int, int]], tick_q: int) -> int:
        active_v = int(shifts_list[0][1]) if shifts_list else 5
        for st_t, st_v in shifts_list:
            if int(st_t) <= tick_q:
                active_v = int(st_v)
            else:
                break
        return active_v if active_v in vp_bounds else 5

    def _fold_pitch_to_window(p_val: int, lo_w: int, hi_w: int) -> int:
        pf = int(p_val)
        while pf > hi_w and pf - 12 >= pk_pitch_lo:
            pf -= 12
        while pf < lo_w and pf + 12 <= pk_pitch_hi:
            pf += 12
        return int(np.clip(pf, lo_w, hi_w))

    # ------------------------------------------------------------------
    # 1. PART REAL_KEYS_H (0 Expert markers, <=3-note chords <=11st, max jump <=11st, pruned shifts)
    # ------------------------------------------------------------------
    hard_src: list[dict] = []
    last_h_tick = -999999
    for ev in work_evs:
        if getattr(ev, "is_grace_note", False) or getattr(ev, "is_lh_filler", False):
            continue
        t_start = int(ev.tick_start)
        dt_h = t_start - last_h_tick
        # Strip 16th subdivisions (dt_h <= 120) and fast > 150 BPM off-8th subdivisions
        if dt_h <= GRID_16TH or ((t_start % GRID_8TH != 0) and (global_bpm > 150.0 and dt_h < GRID_8TH)):
            continue
        vp_h = _vp_at_tick(shifts_x, t_start)
        lo_h, hi_h = vp_bounds[vp_h]
        p_h = sorted(set(int(np.clip(p, lo_h, hi_h)) for p in ev.pitches))
        while len(p_h) > 1 and (p_h[-1] - p_h[0]) > pk_hard_max_span:
            p_h = p_h[1:]
        p_h = _cap_hard_pk_chord(p_h)
        pe_map_h = getattr(ev, "pro_pitch_ends", None)
        if isinstance(pe_map_h, dict) and pe_map_h:
            pe_vals_h = [int(pe_map_h[int(p)]) for p in p_h if int(p) in pe_map_h]
            clamped_end_h = max(pe_vals_h) if pe_vals_h else max(int(v) for v in pe_map_h.values())
        else:
            clamped_end_h = int(ev.tick_end)
        hard_src.append(
            {
                "tick_start": t_start,
                "tick_end": int(min(int(ev.tick_end), max(t_start + 30, clamped_end_h))),
                "pitches": p_h,
                "vp": vp_h,
                "lo": lo_h,
                "hi": hi_h,
            }
        )
        last_h_tick = t_start

    if not hard_src and work_evs:
        ev0 = work_evs[0]
        vp0 = _vp_at_tick(shifts_x, int(ev0.tick_start))
        lo0, hi0 = vp_bounds[vp0]
        pe0 = getattr(ev0, "pro_pitch_ends", None)
        end0 = max(int(v) for v in pe0.values()) if (isinstance(pe0, dict) and pe0) else int(ev0.tick_end)
        hard_src.append(
            {
                "tick_start": int(ev0.tick_start),
                "tick_end": int(min(int(ev0.tick_end), max(int(ev0.tick_start) + 30, end0))),
                "pitches": [int(np.clip(ev0.pitches[-1], lo0, hi0))],
                "vp": vp0,
                "lo": lo0,
                "hi": hi0,
            }
        )

    bar_t_pk = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))
    # Prune Hard Lane Shifts: only shift when notes step outside current viewport AND new shift
    # covers >= 3 notes and stays active for >= 1 bar; fold 1-2 isolated notes instead!
    evs_h: list[NoteEvent] = []
    if hard_src:
        cur_vp_h = int(hard_src[0]["vp"])
        evs_h.append(NoteEvent(t=0, n=Pitch(cur_vp_h), L=GRID_16TH, v=NOTE_VELOCITY, tk=1, ch=ch))
        last_sh_h = 0
        n_hsrc = len(hard_src)
        for idx_h in range(n_hsrc):
            lo_prev, hi_prev = vp_bounds[cur_vp_h]
            if all(lo_prev <= p <= hi_prev for p in hard_src[idx_h]["pitches"]):
                hard_src[idx_h]["vp"] = cur_vp_h
                hard_src[idx_h]["lo"] = lo_prev
                hard_src[idx_h]["hi"] = hi_prev
                continue

            vp_c = int(hard_src[idx_h]["vp"])
            lo_n, hi_n = vp_bounds[vp_c]
            # Count how many upcoming Hard events fit in `vp_c` and how long the span lasts before leaving `vp_c`
            run_cnt = 0
            last_fit_t = int(hard_src[idx_h]["tick_start"])
            for fwd_i in range(idx_h, n_hsrc):
                if all(lo_n <= p <= hi_n for p in hard_src[fwd_i]["pitches"]):
                    run_cnt += 1
                    last_fit_t = max(last_fit_t, int(hard_src[fwd_i]["tick_end"]))
                else:
                    break
            stay_ticks = (
                (max_tick - int(hard_src[idx_h]["tick_start"]))
                if (idx_h + run_cnt >= n_hsrc and max_tick > int(hard_src[idx_h]["tick_start"]))
                else (last_fit_t - int(hard_src[idx_h]["tick_start"]))
            )
            if idx_h == 0 or (
                run_cnt >= 3
                and stay_ticks >= bar_t_pk
                and (int(hard_src[idx_h]["tick_start"]) - last_sh_h) >= bar_t_pk
            ):
                t_chg = int(hard_src[idx_h]["tick_start"])
                earliest_h = max(last_sh_h + bar_t_pk, t_chg - bar_t_pk)
                earliest_floor_h = int((earliest_h // GRID_8TH) * GRID_8TH)
                incomp_req_h = earliest_h
                saw_incomp_h = False
                for b_k in range(idx_h - 1, -1, -1):
                    bt_s = int(hard_src[b_k]["tick_start"])
                    bt_e = int(hard_src[b_k]["tick_end"])
                    if not all(lo_n <= p <= hi_n for p in hard_src[b_k]["pitches"]):
                        if bt_e > earliest_floor_h or (bt_s + 30) > earliest_floor_h:
                            saw_incomp_h = True
                            after_prev_end = max(bt_s + GRID_8TH, bt_e) if bt_e <= t_chg else max(bt_s + 60, earliest_h)
                            incomp_req_h = max(incomp_req_h, min(t_chg, after_prev_end))
                if saw_incomp_h and incomp_req_h > earliest_h:
                    sh_t = int(min(t_chg, ((incomp_req_h + GRID_16TH - 1) // GRID_16TH) * GRID_16TH))
                    sh_t = max(sh_t, min(t_chg, incomp_req_h))
                else:
                    sh_t = int(min(t_chg, earliest_floor_h))
                # Hard safety guard: never let `sh_t` land on or within 30t of any earlier incompatible note onset
                for b_k in range(idx_h - 1, -1, -1):
                    bt_s = int(hard_src[b_k]["tick_start"])
                    if not all(lo_n <= p <= hi_n for p in hard_src[b_k]["pitches"]):
                        if bt_s >= sh_t or (bt_s + 30) > sh_t:
                            sh_t = max(sh_t, min(t_chg, bt_s + 60))
                if sh_t > t_chg or sh_t <= last_sh_h:
                    sh_t = t_chg
                evs_h.append(NoteEvent(t=sh_t, n=Pitch(vp_c), L=GRID_16TH, v=NOTE_VELOCITY, tk=1, ch=ch))
                last_sh_h = sh_t
                cur_vp_h = vp_c
                for b_k in range(idx_h, -1, -1):
                    if int(hard_src[b_k]["tick_start"]) < sh_t:
                        break
                    hard_src[b_k]["vp"] = cur_vp_h
                    hard_src[b_k]["lo"] = lo_n
                    hard_src[b_k]["hi"] = hi_n
            else:
                # Fold isolated 1-2 out-of-range notes cleanly into the active Hard viewport
                folded_h = sorted({_fold_pitch_to_window(p, lo_prev, hi_prev) for p in hard_src[idx_h]["pitches"]})
                while len(folded_h) > 1 and (folded_h[-1] - folded_h[0]) > pk_hard_max_span:
                    folded_h = folded_h[1:]
                hard_src[idx_h]["pitches"] = _cap_hard_pk_chord(folded_h)
                hard_src[idx_h]["vp"] = cur_vp_h
                hard_src[idx_h]["lo"] = lo_prev
                hard_src[idx_h]["hi"] = hi_prev

    pre_jump_shifts: list[NoteEvent] = [ev_s for ev_s in evs_h if int(ev_s.n) in vp_bounds]
    pre_jump_shifts.sort(key=lambda e: int(e.t))

    # Enforce Hard max melodic jump <= pk_hard_max_jump semitones (2x gap pullback when jump > pk_hard_dbl_jump),
    # constraining adjusted pitches to stay compatible with any imminent shift within < 60 ticks.
    for idx_h in range(1, len(hard_src)):
        cur_h = hard_src[idx_h]
        prv_h = hard_src[idx_h - 1]
        t_cur_h = int(cur_h["tick_start"])
        lo_c, hi_c = int(cur_h["lo"]), int(cur_h["hi"])
        eff_lo_c, eff_hi_c = lo_c, hi_c
        for ev_s in pre_jump_shifts:
            sh_t_chk = int(ev_s.t)
            if t_cur_h < sh_t_chk < t_cur_h + 60:
                s_lo, s_hi = vp_bounds[int(ev_s.n)]
                if max(eff_lo_c, s_lo) <= min(eff_hi_c, s_hi):
                    eff_lo_c = max(eff_lo_c, s_lo)
                    eff_hi_c = min(eff_hi_c, s_hi)
        prv_p = prv_h["pitches"]
        prv_center = float(np.mean(prv_p))
        cur_p = list(cur_h["pitches"])
        jump_st = max(abs(cur_p[-1] - prv_p[0]), abs(prv_p[-1] - cur_p[0]))
        if jump_st > pk_hard_max_jump:
            adjusted: list[int] = []
            for p_v in cur_p:
                cands = [cand for cand in (p_v - 12, p_v, p_v + 12) if eff_lo_c <= cand <= eff_hi_c]
                if not cands:
                    cands = [cand for cand in (p_v - 12, p_v, p_v + 12) if lo_c <= cand <= hi_c]
                if not cands:
                    cands = [int(np.clip(p_v, eff_lo_c, eff_hi_c))]
                best_c = min(cands, key=lambda c: abs(float(c) - prv_center))
                if max(abs(best_c - prv_p[0]), abs(prv_p[-1] - best_c)) > pk_hard_max_jump:
                    hi_lim = min(eff_hi_c, prv_p[0] + pk_hard_max_jump)
                    lo_lim = max(eff_lo_c, prv_p[-1] - pk_hard_max_jump)
                    if lo_lim <= hi_lim:
                        best_c = int(np.clip(best_c, lo_lim, hi_lim))
                    else:
                        hi_lim2 = min(hi_c, prv_p[0] + pk_hard_max_jump)
                        lo_lim2 = max(lo_c, prv_p[-1] - pk_hard_max_jump)
                        if lo_lim2 <= hi_lim2:
                            best_c = int(np.clip(best_c, lo_lim2, hi_lim2))
                        else:
                            best_c = int(np.clip(int(round(prv_center)), eff_lo_c, eff_hi_c))
                adjusted.append(int(best_c))
            adjusted = sorted(set(adjusted))
            while len(adjusted) > 1 and (adjusted[-1] - adjusted[0]) > pk_hard_max_span:
                adjusted = adjusted[1:]
            cur_h["pitches"] = _cap_hard_pk_chord(adjusted)
            prv_h["double_gap"] = True
        elif jump_st > pk_hard_dbl_jump:
            prv_h["double_gap"] = True

    # Post-jump-mutation shift safety pass: if any note at `t_n` still has a pitch outside a shift `ev_s`
    # within `t_n < ev_s.t < t_n + 45`, push `ev_s.t` forward past `t_n + 45` (clamped to the first note requiring `ev_s`).
    for idx_sh, ev_s in enumerate(pre_jump_shifts):
        if idx_sh == 0 or int(ev_s.t) == 0:
            continue
        sh_vp = int(ev_s.n)
        sh_lo, sh_hi = vp_bounds[sh_vp]
        prv_vp = int(pre_jump_shifts[idx_sh - 1].n)
        prv_lo, prv_hi = vp_bounds[prv_vp]
        next_sh_t = int(pre_jump_shifts[idx_sh + 1].t) if (idx_sh + 1) < len(pre_jump_shifts) else (max_tick or 10**9)
        req_by_t = next_sh_t
        for hs_chk in hard_src:
            t_chk = int(hs_chk["tick_start"])
            if t_chk >= int(ev_s.t) and t_chk < next_sh_t:
                if not all(prv_lo <= int(p) <= prv_hi for p in hs_chk["pitches"]):
                    req_by_t = min(req_by_t, t_chk)
                    break
        cur_sh_t = int(ev_s.t)
        for hs_chk in hard_src:
            t_chk = int(hs_chk["tick_start"])
            if t_chk < cur_sh_t < t_chk + 45 and not all(sh_lo <= int(p) <= sh_hi for p in hs_chk["pitches"]):
                pushed_t = min(req_by_t, t_chk + 60)
                if pushed_t > cur_sh_t:
                    cur_sh_t = pushed_t
        if cur_sh_t != int(ev_s.t):
            ev_s.t = int(cur_sh_t)

    hard_shifts_list: list[tuple[int, int]] = [
        (int(ev_s.t), int(ev_s.n))
        for ev_s in evs_h
        if int(ev_s.n) in vp_bounds
    ]
    hard_shifts_list.sort(key=lambda x: (x[0], x[1]))

    h_gems = 0
    h_chords = 0
    for idx_h, hs in enumerate(hard_src):
        t0 = int(hs["tick_start"])
        if max_tick > 0 and t0 >= max_tick:
            continue
        nxt_t = int(hard_src[idx_h + 1]["tick_start"]) if (idx_h + 1) < len(hard_src) else (int(hs["tick_end"]) + 960)
        is_ch = len(hs["pitches"]) > 1
        bpm_h = float(tick_to_bpm_fn(t0))
        base_gap = get_keys_chord_release_gap_ticks(bpm_h, "HARD") if is_ch else GRID_16TH
        req_gap = 2 * base_gap if hs.get("double_gap") else base_gap
        max_end = nxt_t - req_gap
        if max_tick > 0:
            max_end = min(max_end, max_tick - 15)
        base_dur = min(int(hs["tick_end"]), max_end) - t0
        min_sus = 360 if bpm_h > 100.0 else 240
        if is_ch:
            h_chords += 1
        for p in hs["pitches"]:
            p_max_end = t0 + base_dur
            for sh_t_h, sh_vp_h in hard_shifts_list:
                if sh_t_h <= t0:
                    continue
                sh_lo_h, sh_hi_h = vp_bounds[sh_vp_h]
                if not (sh_lo_h <= int(p) <= sh_hi_h):
                    p_max_end = min(p_max_end, sh_t_h - 30)
                    break
            dur = p_max_end - t0
            if dur <= max(min_sus, 240) or (is_ch and dur <= GRID_4TH):
                tap_lim = nxt_t - t0 - 15
                if max_tick > 0:
                    tap_lim = min(tap_lim, max_tick - t0 - 15)
                for sh_t_h, sh_vp_h in hard_shifts_list:
                    if sh_t_h > t0 and not (vp_bounds[sh_vp_h][0] <= int(p) <= vp_bounds[sh_vp_h][1]):
                        tap_lim = min(tap_lim, sh_t_h - t0 - 15)
                        break
                dur = max(30, min(TAP_GATE_TICKS, tap_lim))
            evs_h.append(NoteEvent(t=t0, n=Pitch(int(p)), L=int(dur), v=NOTE_VELOCITY, tk=1, ch=ch))
            h_gems += 1
    evs_h.sort(key=lambda e: (int(e.t), int(e.n)))

    # ------------------------------------------------------------------
    # 2. PART REAL_KEYS_M (Single optimal fixed range 0, 5, or 9 at tick 0;
    #    0 dynamic shifts, 0 overlaps, <=2-note chords <=9st, max jump <=9st, 480t gaps)
    # ------------------------------------------------------------------
    best_fixed_vp = 5
    best_cov = -1
    for cand_vp in (0, 5, 9):
        if cand_vp not in vp_bounds:
            continue
        lo_f, hi_f = vp_bounds[cand_vp]
        cov = sum(1 for ev in work_evs for p in ev.pitches if lo_f <= p <= hi_f)
        if cov > best_cov:
            best_cov = cov
            best_fixed_vp = cand_vp
    lo_m, hi_m = vp_bounds[best_fixed_vp]

    def _fold_into_fixed(p_val: int) -> int:
        return _fold_pitch_to_window(p_val, lo_m, hi_m)

    bpm_pk = max(40.0, float(global_bpm))
    sec_per_tick_pk = 60.0 / (bpm_pk * float(GRID_4TH))
    two_bar_sec_pk = max(0.5, float(2 * TICKS_PER_MEASURE) * sec_per_tick_pk)

    m_pool = [ev for ev in work_evs if not (getattr(ev, "is_grace_note", False) or getattr(ev, "is_lh_filler", False))]
    n_mp = len(m_pool)
    mp_ticks = [int(ev.tick_start) for ev in m_pool]
    mp_local_nps = [0.0] * n_mp
    lo_p = 0
    hi_p = 0
    for idx_p, tc_p in enumerate(mp_ticks):
        while lo_p < n_mp and mp_ticks[lo_p] < (tc_p - TICKS_PER_MEASURE):
            lo_p += 1
        while hi_p < n_mp and mp_ticks[hi_p] < (tc_p + TICKS_PER_MEASURE):
            hi_p += 1
        mp_local_nps[idx_p] = float(max(1, hi_p - lo_p)) / two_bar_sec_pk

    med_candidates_pk = []
    last_m_tick = -999999
    for idx_p, ev in enumerate(m_pool):
        t0 = mp_ticks[idx_p]
        dt_m = t0 - last_m_tick
        nxt_exp_t = mp_ticks[idx_p + 1] if (idx_p + 1 < n_mp) else (t0 + TICKS_PER_MEASURE)
        dt_to_nxt_exp = nxt_exp_t - t0
        gap_if_skip = (nxt_exp_t - last_m_tick) if last_m_tick >= 0 else 999999
        loc_nps_pk = mp_local_nps[idx_p]
        rem_q = t0 % GRID_4TH
        is_triplet_tk = (rem_q % GRID_16TH != 0) and (
            (rem_q % GRID_16TH_TRIPLET == 0) or (rem_q % GRID_8TH_TRIPLET == 0)
        )

        if (
            (t0 % GRID_8TH != 0)
            and (not is_triplet_tk)
            and (dt_to_nxt_exp < GRID_8TH_TRIPLET)
            and (nxt_exp_t % GRID_8TH == 0)
        ):
            continue

        keep_m_pk = False
        if dt_m < GRID_8TH_TRIPLET:
            keep_m_pk = False
        elif dt_m < GRID_8TH:
            keep_m_pk = (loc_nps_pk <= 2.2) or (gap_if_skip > GRID_4TH)
        elif (t0 % GRID_8TH == 0) or is_triplet_tk:
            keep_m_pk = (
                (loc_nps_pk <= 2.2)
                or (gap_if_skip > GRID_4TH)
                or (t0 % GRID_4TH == 0)
                or (dt_m >= GRID_4TH)
            )
        else:
            keep_m_pk = (gap_if_skip > GRID_4TH) or (dt_m >= GRID_4TH)

        if keep_m_pk:
            med_candidates_pk.append(ev)
            last_m_tick = t0

    if not med_candidates_pk and work_evs:
        med_candidates_pk.append(work_evs[0])

    n_hard_pk_onsets = len({int(hs["tick_start"]) for hs in hard_src})
    if n_mp > 16 and n_hard_pk_onsets > 4:
        cap_m_pk = min(n_hard_pk_onsets - 1, int(round(n_mp * 0.90)))
    elif n_hard_pk_onsets > 2:
        cap_m_pk = n_hard_pk_onsets - 1
    else:
        cap_m_pk = len(med_candidates_pk)

    if len(med_candidates_pk) > cap_m_pk:
        mb_cnts_pk: dict[int, int] = {}
        for ev_m in med_candidates_pk:
            mb = int(ev_m.tick_start) // TICKS_PER_MEASURE
            mb_cnts_pk[mb] = mb_cnts_pk.get(mb, 0) + 1
        m_tiers_pk = [
            [i for i, ev_m in enumerate(med_candidates_pk) if (int(ev_m.tick_start) % GRID_8TH != 0)],
            [i for i, ev_m in enumerate(med_candidates_pk) if (int(ev_m.tick_start) % GRID_4TH != 0)],
            [i for i, ev_m in enumerate(med_candidates_pk) if (int(ev_m.tick_start) % GRID_HALF != 0)],
        ]
        drop_m_pk: set[int] = set()
        need_m_pk = len(med_candidates_pk) - cap_m_pk
        for pool_mpk in m_tiers_pk:
            if len(drop_m_pk) >= need_m_pk or not pool_mpk:
                break
            for i_cm in reversed(pool_mpk):
                mb = int(med_candidates_pk[i_cm].tick_start) // TICKS_PER_MEASURE
                prev_t_mpk = int(med_candidates_pk[i_cm - 1].tick_start) if i_cm > 0 else -999999
                next_t_mpk = int(med_candidates_pk[i_cm + 1].tick_start) if (i_cm + 1 < len(med_candidates_pk)) else 99999999
                if mb_cnts_pk.get(mb, 0) >= 2 and (next_t_mpk - prev_t_mpk) <= (GRID_HALF + GRID_8TH):
                    drop_m_pk.add(i_cm)
                    mb_cnts_pk[mb] -= 1
                    if len(drop_m_pk) >= need_m_pk:
                        break
        if drop_m_pk:
            med_candidates_pk = [ev_m for i, ev_m in enumerate(med_candidates_pk) if i not in drop_m_pk]

    med_src: list[dict] = []
    last_m_chord_tick = -999999
    prev_m_pitches: list[int] | None = None
    n_mcpk = len(med_candidates_pk)
    for idx_mc, ev in enumerate(med_candidates_pk):
        t0 = int(ev.tick_start)
        dt_nxt_mc = (int(med_candidates_pk[idx_mc + 1].tick_start) - t0) if (idx_mc + 1 < n_mcpk) else 1920
        folded_m = sorted({_fold_into_fixed(p) for p in ev.pitches})
        mel_pref = _fold_into_fixed(int(ev.melody_pitch)) if (getattr(ev, "melody_pitch", None) or 0) > 0 else folded_m[-1]
        if mel_pref not in folded_m:
            folded_m = sorted(set(folded_m + [mel_pref]))

        # Enforce Medium max melodic jump <= pk_med_max_jump semitones on melody anchor first
        if prev_m_pitches is not None:
            prv_lo, prv_hi = prev_m_pitches[0], prev_m_pitches[-1]
            prv_ref = int(round(0.5 * (prv_lo + prv_hi)))
            if max(abs(mel_pref - prv_lo), abs(prv_hi - mel_pref)) > pk_med_max_jump:
                cands_m = [
                    c for c in (mel_pref - 12, mel_pref, mel_pref + 12)
                    if lo_m <= c <= hi_m and max(abs(c - prv_lo), abs(prv_hi - c)) <= pk_med_max_jump
                ]
                if cands_m:
                    mel_pref = int(min(cands_m, key=lambda c: abs(c - prv_ref)))
                else:
                    pc_m = [
                        p_cand for p_cand in range(lo_m, hi_m + 1)
                        if (p_cand % 12) == (mel_pref % 12) and max(abs(p_cand - prv_lo), abs(prv_hi - p_cand)) <= pk_med_max_jump
                    ]
                    if pc_m:
                        mel_pref = int(min(pc_m, key=lambda c: abs(c - prv_ref)))
                    else:
                        hi_lim_m = min(hi_m, prv_lo + pk_med_max_jump)
                        lo_lim_m = max(lo_m, prv_hi - pk_med_max_jump)
                        if lo_lim_m <= hi_lim_m:
                            mel_pref = int(np.clip(mel_pref, lo_lim_m, hi_lim_m))
                        else:
                            mel_pref = int(np.clip(prv_ref, lo_m, hi_m))

        chosen_pitches = [int(mel_pref)]
        if (
            med_max_notes_pk >= 2
            and len(folded_m) >= 2
            and (t0 % GRID_4TH == 0)
            and ((t0 - last_m_chord_tick) >= GRID_HALF)
            and (dt_nxt_mc >= GRID_8TH)
        ):
            def _jump_ok_m(cand_pair: list[int]) -> bool:
                if (cand_pair[-1] - cand_pair[0]) > pk_med_max_span:
                    return False
                if prev_m_pitches is None:
                    return True
                return max(abs(cand_pair[-1] - prev_m_pitches[0]), abs(prev_m_pitches[-1] - cand_pair[0])) <= pk_med_max_jump

            low_partners = [p for p in folded_m if p < mel_pref and 1 <= (mel_pref - p) <= pk_med_max_span and _jump_ok_m([p, mel_pref])]
            hi_partners = [p for p in folded_m if p > mel_pref and 1 <= (p - mel_pref) <= pk_med_max_span and _jump_ok_m([mel_pref, p])]
            if low_partners:
                chosen_pitches = [int(low_partners[-1]), int(mel_pref)]
                last_m_chord_tick = t0
            elif hi_partners:
                chosen_pitches = [int(mel_pref), int(hi_partners[0])]
                last_m_chord_tick = t0

        prev_m_pitches = list(chosen_pitches)
        pe_map_m = getattr(ev, "pro_pitch_ends", None)
        clamped_end_m = (
            max(int(v) for v in pe_map_m.values())
            if (isinstance(pe_map_m, dict) and pe_map_m)
            else int(ev.tick_end)
        )
        med_src.append(
            {
                "tick_start": t0,
                "tick_end": int(min(int(ev.tick_end), max(t0 + 30, clamped_end_m))),
                "pitches": chosen_pitches,
                "mel_pitch": int(mel_pref),
                "attack_rms": float(getattr(ev, "attack_rms", 0.5)),
            }
        )

    evs_m: list[NoteEvent] = [NoteEvent(t=0, n=Pitch(best_fixed_vp), L=GRID_16TH, v=NOTE_VELOCITY, tk=1, ch=ch)]
    m_gems = 0
    m_chords = 0
    for idx_m, ms in enumerate(med_src):
        t0 = int(ms["tick_start"])
        if max_tick > 0 and t0 >= max_tick:
            continue
        nxt_t = int(med_src[idx_m + 1]["tick_start"]) if (idx_m + 1) < len(med_src) else (int(ms["tick_end"]) + 960)
        max_end = nxt_t - pk_med_sus_gap
        if max_tick > 0:
            max_end = min(max_end, max_tick - 15)
        dur = min(int(ms["tick_end"]), max_end) - t0
        if dur < pk_med_min_sus:
            tap_lim_m = nxt_t - t0 - 15
            if max_tick > 0:
                tap_lim_m = min(tap_lim_m, max_tick - t0 - 15)
            dur = max(30, min(TAP_GATE_TICKS, tap_lim_m))
        if len(ms["pitches"]) > 1:
            m_chords += 1
        for p in ms["pitches"]:
            evs_m.append(NoteEvent(t=t0, n=Pitch(int(p)), L=int(dur), v=NOTE_VELOCITY, tk=1, ch=ch))
            m_gems += 1
    evs_m.sort(key=lambda e: (int(e.t), int(e.n)))

    # ------------------------------------------------------------------
    # 3. PART REAL_KEYS_E (Exact same tick-0 fixed range as Medium, 0 dynamic shifts,
    #    ZERO CHORDS, 0 overlaps, max jump <= 7st, active-measure retention & 480t gaps)
    # ------------------------------------------------------------------
    active_pk_bars = sorted(set(int(ms["tick_start"]) // TICKS_PER_MEASURE for ms in med_src))
    active_pk_sec = max(1.0, float(len(active_pk_bars) * TICKS_PER_MEASURE) * sec_per_tick_pk)
    global_pk_nps = float(max(1, n_mp)) / active_pk_sec
    if global_pk_nps <= 1.5:
        min_e_pk_dt = GRID_4TH if bpm_pk < 160.0 else (GRID_4TH + GRID_8TH)
    else:
        min_e_pk_dt = (GRID_4TH + GRID_8TH) if bpm_pk < 115.0 else GRID_HALF

    easy_raw_pk: list[dict] = []
    last_e_tick = -999999
    n_msrc = len(med_src)
    for idx_ms, ms in enumerate(med_src):
        t0 = int(ms["tick_start"])
        if (t0 - last_e_tick) < min_e_pk_dt:
            continue
        if (t0 % GRID_4TH != 0) and (idx_ms + 1 < n_msrc):
            t_nxt_ms = int(med_src[idx_ms + 1]["tick_start"])
            if (
                (t_nxt_ms - t0) <= (GRID_4TH - GRID_16TH)
                and (t_nxt_ms % GRID_4TH == 0)
            ):
                continue
        easy_raw_pk.append(ms)
        last_e_tick = t0

    by_ms_bar: dict[int, list[dict]] = {}
    for ms in med_src:
        by_ms_bar.setdefault(int(ms["tick_start"]) // TICKS_PER_MEASURE, []).append(ms)
    cov_e_pk = {int(es["tick_start"]) // TICKS_PER_MEASURE for es in easy_raw_pk}
    for mbar in active_pk_bars:
        if mbar in cov_e_pk:
            continue
        cands_b = sorted(
            by_ms_bar[mbar],
            key=lambda x: (
                1 if (int(x["tick_start"]) % TICKS_PER_MEASURE == 0) else (0.5 if (int(x["tick_start"]) % GRID_4TH == 0) else 0.0),
                float(x.get("attack_rms", 0.5)),
            ),
            reverse=True,
        )
        for cb in cands_b:
            tb = int(cb["tick_start"])
            if all(abs(tb - int(er["tick_start"])) >= GRID_4TH for er in easy_raw_pk):
                easy_raw_pk.append(cb)
                cov_e_pk.add(mbar)
                break
    easy_raw_pk.sort(key=lambda x: int(x["tick_start"]))

    if len(med_src) > 12:
        cap_e_pk = min(len(med_src) - 1, int(round(len(med_src) * 0.76)))
    elif len(med_src) > 2:
        cap_e_pk = len(med_src) - 1
    else:
        cap_e_pk = len(easy_raw_pk)

    if len(easy_raw_pk) > cap_e_pk:
        b_cnts: dict[int, int] = {}
        for er in easy_raw_pk:
            mb = int(er["tick_start"]) // TICKS_PER_MEASURE
            b_cnts[mb] = b_cnts.get(mb, 0) + 1
        tiers_pk = [
            [i for i, er in enumerate(easy_raw_pk) if (int(er["tick_start"]) % GRID_4TH != 0)],
            [i for i, er in enumerate(easy_raw_pk) if (int(er["tick_start"]) % GRID_4TH == 0) and (int(er["tick_start"]) % GRID_HALF != 0)],
            [i for i, er in enumerate(easy_raw_pk) if (int(er["tick_start"]) % GRID_HALF == 0) and (int(er["tick_start"]) % TICKS_PER_MEASURE != 0)],
            [i for i, er in enumerate(easy_raw_pk) if (int(er["tick_start"]) % TICKS_PER_MEASURE == 0)],
        ]
        drop_pk: set[int] = set()
        need_d = len(easy_raw_pk) - cap_e_pk
        for pool in tiers_pk:
            if len(drop_pk) >= need_d or not pool:
                break
            for i_cand in reversed(pool):
                mb = int(easy_raw_pk[i_cand]["tick_start"]) // TICKS_PER_MEASURE
                if b_cnts.get(mb, 0) >= 2:
                    drop_pk.add(i_cand)
                    b_cnts[mb] -= 1
                    if len(drop_pk) >= need_d:
                        break
        if drop_pk:
            easy_raw_pk = [er for i, er in enumerate(easy_raw_pk) if i not in drop_pk]

    easy_src: list[dict] = []
    prev_e_pitch: int | None = None
    for ms in easy_raw_pk:
        t0 = int(ms["tick_start"])
        p_e = int(ms.get("mel_pitch", ms["pitches"][-1]))
        if prev_e_pitch is not None and abs(p_e - prev_e_pitch) > pk_easy_max_jump:
            cands_e = [c for c in (p_e - 12, p_e, p_e + 12) if lo_m <= c <= hi_m]
            if cands_e:
                p_e = min(cands_e, key=lambda c: abs(c - prev_e_pitch))
            if abs(p_e - prev_e_pitch) > pk_easy_max_jump:
                pc_matches = [
                    p_cand for p_cand in range(lo_m, hi_m + 1)
                    if (p_cand % 12) == (p_e % 12) and abs(p_cand - prev_e_pitch) <= pk_easy_max_jump
                ]
                if pc_matches:
                    p_e = pc_matches[0]
                else:
                    p_e = int(np.clip(prev_e_pitch + (pk_easy_max_jump if p_e > prev_e_pitch else -pk_easy_max_jump), lo_m, hi_m))
        easy_src.append({"tick_start": t0, "tick_end": int(ms["tick_end"]), "pitch": int(p_e)})
        prev_e_pitch = int(p_e)

    if not easy_src and med_src:
        easy_src.append(
            {
                "tick_start": int(med_src[0]["tick_start"]),
                "tick_end": int(med_src[0]["tick_end"]),
                "pitch": int(med_src[0]["pitches"][-1]),
            }
        )

    evs_e: list[NoteEvent] = [NoteEvent(t=0, n=Pitch(best_fixed_vp), L=GRID_16TH, v=NOTE_VELOCITY, tk=1, ch=ch)]
    e_gems = 0
    for idx_e, es in enumerate(easy_src):
        t0 = int(es["tick_start"])
        if max_tick > 0 and t0 >= max_tick:
            continue
        nxt_t = int(easy_src[idx_e + 1]["tick_start"]) if (idx_e + 1) < len(easy_src) else (int(es["tick_end"]) + 960)
        max_end = nxt_t - pk_easy_sus_gap
        if max_tick > 0:
            max_end = min(max_end, max_tick - 15)
        dur = min(int(es["tick_end"]), max_end) - t0
        if dur < pk_easy_min_sus:
            tap_lim_m = nxt_t - t0 - 15
            if max_tick > 0:
                tap_lim_m = min(tap_lim_m, max_tick - t0 - 15)
            dur = max(30, min(TAP_GATE_TICKS, tap_lim_m))
        evs_e.append(NoteEvent(t=t0, n=Pitch(int(es["pitch"])), L=int(dur), v=NOTE_VELOCITY, tk=1, ch=ch))
        e_gems += 1
    evs_e.sort(key=lambda e: (int(e.t), int(e.n)))

    return (
        {
            "PART REAL_KEYS_H": evs_h,
            "PART REAL_KEYS_M": evs_m,
            "PART REAL_KEYS_E": evs_e,
        },
        {
            "PART REAL_KEYS_H": {
                "onsets": len(hard_src),
                "gems": h_gems,
                "chords": h_chords,
                "shifts": sum(1 for e in evs_h if int(e.n) in vp_bounds),
            },
            "PART REAL_KEYS_M": {
                "onsets": len(med_src),
                "gems": m_gems,
                "chords": m_chords,
                "shifts": 1,
                "fixed_viewport": best_fixed_vp,
            },
            "PART REAL_KEYS_E": {
                "onsets": len(easy_src),
                "gems": e_gems,
                "chords": 0,
                "shifts": 1,
                "fixed_viewport": best_fixed_vp,
            },
        },
    )
