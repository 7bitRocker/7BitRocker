import numpy as np
import pytakt as pt
from pytakt import Pitch, NoteEvent

# ==========================================
# RB3 CUSTOMS DIFFICULTY CONSTANTS
# ==========================================
TAP_GATE_TICKS = 60
GRID_16TH = 120
GRID_8TH = 240
GRID_4TH = 480
GRID_HALF = 960
TICKS_PER_MEASURE = 1920
NOTE_VELOCITY = 100

# Base MIDI pitches for Lane 0 (Green/Kick) through Lane 4 (Orange/GreenDrum)
DIFF_BASE_PITCH = {
    "Expert": 96,
    "Hard": 84,
    "Medium": 72,
    "Easy": 60,
}

# Hard HOPO & Force Strum Marker Pitches
PITCH_HARD_HOPO = Pitch(89)
PITCH_HARD_STRUM = Pitch(90)


def _thin_candidates_to_cap(
    candidates: list[dict], max_count: int, primary_grid: int = GRID_4TH
) -> list[dict]:
    """Thin `candidates` down to at most `max_count` items by evenly dropping off-grid / non-downbeat notes."""
    if max_count <= 0 or len(candidates) <= max_count:
        return candidates
    n_drop = len(candidates) - max_count
    tier1 = [i for i, e in enumerate(candidates) if e["tick"] % primary_grid != 0]
    tier2 = [
        i
        for i, e in enumerate(candidates)
        if (e["tick"] % primary_grid == 0) and (e["tick"] % TICKS_PER_MEASURE != 0)
    ]
    tier3 = [i for i, e in enumerate(candidates) if e["tick"] % TICKS_PER_MEASURE == 0]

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
            # If rounding duplicates left us short, fill from the end of pool
            for idx in reversed(pool):
                if len(drop_set) >= n_drop:
                    break
                drop_set.add(idx)

    return [e for i, e in enumerate(candidates) if i not in drop_set]


def reduce_5lane_difficulties(
    resolved_events: list[dict],
    min_sustain_ticks: int,
    sustain_gap_ticks: int,
    tk: int,
    ch: int,
    medium_mode: str = "quarter",
) -> tuple[list[NoteEvent], dict]:
    """
    Generate Hard (MIDI 84-88), Medium (MIDI 72-76), and Easy (MIDI 60-64) NoteEvents
    for 5-lane Guitar/Bass tracks (PART GUITAR / PART BASS) following RB3 Customs rules:
      - Hard (84-88): 8th-note skeleton (240 ticks), 4-fret hand-box locking per 2-measure phrase
        (G-R-Y-B [0..3] or R-Y-B-O [1..4]) so the hand never teleports across all 5 frets,
        and capped 2-3 note HOPO (89) trips.
      - Medium (72-76): Quarter-note skeleton (480 ticks) by default ("quarter" for Indie Rock/Campus),
        or "folk_balanced" (quarter-note backbone + 1 signature 8th-note banjo pickup per measure on Guitar),
        mapped onto 4 lanes (GRYB) + 1 isolated Orange (76) gem.
      - Easy (60-64): Half-note skeleton (960 ticks) on 3 lanes (GRY: 60-62) with no chords.
    """
    all_reduced_events = []
    counts = {
        "Hard": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0, "hopos": 0},
        "Medium": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0, "orange_gems": 0},
        "Easy": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
    }

    if not resolved_events:
        return all_reduced_events, counts

    # ------------------------------------------
    # 1. HARD (MIDI 84-88, 8th-note skeleton, 4-Fret Hand-Box Locking, capped HOPO trips <= 3)
    # ------------------------------------------
    # Determine 2-measure (3840-tick) 4-fret hand boxes: Low [0..3] (GRYB) vs High [1..4] (RYBO)
    HAND_BOX_WINDOW = 2 * TICKS_PER_MEASURE
    box_lanes = {}
    for ev in resolved_events:
        b_idx = ev["tick"] // HAND_BOX_WINDOW
        box_lanes.setdefault(b_idx, []).extend(ev["lanes"])
    box_bounds = {}
    for b_idx, l_list in box_lanes.items():
        if float(np.mean(l_list)) >= 2.25:
            box_bounds[b_idx] = (1, 4)  # High 4-fret hand position: Red-Yellow-Blue-Orange
        else:
            box_bounds[b_idx] = (0, 3)  # Home 4-fret hand position: Green-Red-Yellow-Blue

    hard_candidates = []
    last_hard_tick = -999999
    prev_h_single_lane = None
    for ev in resolved_events:
        t = ev["tick"]
        if (t % GRID_8TH == 0 and t > last_hard_tick) or (t - last_hard_tick >= GRID_8TH):
            b_min, b_max = box_bounds.get(t // HAND_BOX_WINDOW, (0, 3))
            lanes = sorted(list(set(int(np.clip(l, b_min, b_max)) for l in ev["lanes"])))
            if len(lanes) > 2:
                lanes = [lanes[0], lanes[-1]]
            if len(lanes) >= 2 and lanes[0] == 0 and lanes[-1] == 4:
                lanes = [0, 3]
            # Smooth fast single-note fret jumps on Hard to adjacent +/-1 finger movement
            if len(lanes) == 1:
                cur_l = lanes[0]
                if prev_h_single_lane is not None and (t - last_hard_tick) <= GRID_8TH:
                    diff_l = cur_l - prev_h_single_lane
                    if abs(diff_l) > 1:
                        cur_l = prev_h_single_lane + (1 if diff_l > 0 else -1)
                lanes = [int(np.clip(cur_l, b_min, b_max))]
                prev_h_single_lane = lanes[0]
            else:
                prev_h_single_lane = lanes[0]

            hard_candidates.append(
                {
                    "tick": t,
                    "lanes": lanes,
                    "raw_dur": ev.get("raw_dur", ev.get("L", 0)),
                    "attack_rms": float(ev.get("attack_rms", 1.0)),
                    "was_hopo": ev.get("is_hopo", False),
                }
            )
            last_hard_tick = t

    # Enforce RB3 continuous 8th-note rule (in any bar with >= 6 eighth notes, drop the 4th and 8th eighth-notes)
    # and strip fast 16th pickup notes before chords
    pickup_filtered = []
    for i, hev in enumerate(hard_candidates):
        t = hev["tick"]
        if i + 1 < len(hard_candidates):
            dt_next = hard_candidates[i + 1]["tick"] - t
            if dt_next <= 120 and len(hard_candidates[i + 1]["lanes"]) > 1 and len(hev["lanes"]) == 1:
                continue
        pickup_filtered.append(hev)

    by_measure = {}
    meas_med_rms = {}
    for hev in pickup_filtered:
        m = hev["tick"] // TICKS_PER_MEASURE
        by_measure.setdefault(m, []).append(hev)
    for m, m_evs in by_measure.items():
        meas_med_rms[m] = float(np.median([float(e.get("attack_rms", 1.0)) for e in m_evs]))

    filtered_hard_candidates = []
    for m in sorted(by_measure.keys()):
        m_events = by_measure[m]
        if len(m_events) >= 6:
            for idx_m, mev in enumerate(m_events):
                offset = mev["tick"] % TICKS_PER_MEASURE
                if offset in (720, 1680) or idx_m in (3, 7):
                    if len(mev["lanes"]) == 1 or offset in (720, 1680):
                        continue
                filtered_hard_candidates.append(mev)
        else:
            filtered_hard_candidates.extend(m_events)

    # No Orphaned 8th Double-Taps on Hard: drop trailing off-beat 8th (t % 480 == 240) after an occupied
    # quarter beat (t - 240) when the next quarter beat (t + 240) is empty (next_tick - t >= 480),
    # unless prominence >= 1.35x median measure RMS
    if len(filtered_hard_candidates) > 4:
        no_orphan_hard = []
        n_hc = len(filtered_hard_candidates)
        for idx_h, hev in enumerate(filtered_hard_candidates):
            t = hev["tick"]
            if (t % GRID_4TH) == GRID_8TH and idx_h > 0:
                prev_t = filtered_hard_candidates[idx_h - 1]["tick"]
                next_t = filtered_hard_candidates[idx_h + 1]["tick"] if (idx_h + 1) < n_hc else 99999999
                if (t - prev_t) == GRID_8TH and (next_t - t) >= GRID_4TH:
                    m_med = meas_med_rms.get(t // TICKS_PER_MEASURE, 1.0)
                    if float(hev.get("attack_rms", 1.0)) < 1.35 * m_med:
                        continue
            no_orphan_hard.append(hev)
        filtered_hard_candidates = no_orphan_hard

    # Apply gentle Goldilocks Hard cap at 0.84 * Expert when Expert has > 60 onsets
    if len(resolved_events) > 60:
        max_hard = int(round(len(resolved_events) * 0.84))
        filtered_hard_candidates = _thin_candidates_to_cap(
            filtered_hard_candidates, max_hard, primary_grid=GRID_4TH
        )
    elif len(resolved_events) > 2 and len(filtered_hard_candidates) >= len(resolved_events):
        drop_idx = next(
            (idx for idx in range(len(filtered_hard_candidates) - 1, -1, -1) if filtered_hard_candidates[idx]["tick"] % GRID_4TH != 0),
            len(filtered_hard_candidates) - 1,
        )
        filtered_hard_candidates.pop(drop_idx)

    hard_candidates = filtered_hard_candidates

    prev_hard_t = -999999
    prev_hard_lanes = []
    consec_hard_hopos = 0
    for i, hev in enumerate(hard_candidates):
        t = hev["tick"]
        lanes = hev["lanes"]
        dur = hev["raw_dur"]

        if dur < min_sustain_ticks:
            final_L = TAP_GATE_TICKS
            is_sus = False
        else:
            if i + 1 < len(hard_candidates):
                max_allowed = (hard_candidates[i + 1]["tick"] - t) - sustain_gap_ticks
                if max_allowed < min_sustain_ticks - sustain_gap_ticks:
                    final_L = TAP_GATE_TICKS
                    is_sus = False
                else:
                    final_L = max(TAP_GATE_TICKS, min(dur, max_allowed))
                    is_sus = True
            else:
                final_L = dur
                is_sus = True

        if i > 0 and (t - prev_hard_t) <= GRID_8TH:
            if (
                len(lanes) == 1
                and len(prev_hard_lanes) == 1
                and lanes != prev_hard_lanes
                and hev["was_hopo"]
                and consec_hard_hopos < 3
            ):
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
                    n=Pitch(DIFF_BASE_PITCH["Hard"] + lane),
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

    # ------------------------------------------
    # 2. MEDIUM (MIDI 72-76, Quarter-Note Backbone + at most 1 Signature 8th-Note Riff Hook/Bar, GRYB + 1 isolated Orange)
    # ------------------------------------------
    MED_SUSTAIN_GAP = 240
    prev_med_single_lane = None
    prev_med_t = -999999

    filtered_med_candidates = []
    last_med_tick_filter = -999999
    last_med_chord_tick = -999999
    eighths_in_measure = {}
    occupied_quarter_ticks = set(ev["tick"] for ev in resolved_events if ev["tick"] % GRID_4TH == 0)

    for i, ev in enumerate(resolved_events):
        t = ev["tick"]
        orig_lanes = sorted(list(set(ev["lanes"])))
        meas_idx = t // TICKS_PER_MEASURE

        is_quarter_slot = (t % GRID_4TH == 0 and t > last_med_tick_filter) or (t - last_med_tick_filter >= GRID_4TH)

        # Bridge-Only Rule for Medium 8th Notes: allow at most 1 off-beat 8th-note pickup per measure
        # ONLY if it bridges directly into an occupied quarter beat ((t + 240) in occupied_quarter_ticks)
        is_riff_or_hook_8th = False
        if (
            not is_quarter_slot
            and (t % GRID_8TH == 0)
            and (t - last_med_tick_filter >= GRID_8TH)
            and eighths_in_measure.get(meas_idx, 0) < 1
            and ((t + GRID_8TH) in occupied_quarter_ticks)
        ):
            dt_next = resolved_events[i + 1]["tick"] - t if i + 1 < len(resolved_events) else 9999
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
            if is_riff_or_hook_8th and not is_quarter_slot:
                eighths_in_measure[meas_idx] = eighths_in_measure.get(meas_idx, 0) + 1
                if len(orig_lanes) > 1 and dt_next < GRID_4TH:
                    orig_lanes = [orig_lanes[0]]

            if len(orig_lanes) > 2:
                orig_lanes = [orig_lanes[0], orig_lanes[-1]]
            if len(orig_lanes) >= 2:
                if orig_lanes[0] == 0 and orig_lanes[-1] == 4:
                    orig_lanes = [0, 2]
                if orig_lanes[-1] - orig_lanes[0] >= 3:
                    orig_lanes = [orig_lanes[0], orig_lanes[0] + 2]

            if len(orig_lanes) > 1 and (t - last_med_chord_tick) < GRID_4TH:
                orig_lanes = [orig_lanes[0]]
            elif len(orig_lanes) > 1:
                last_med_chord_tick = t

            filtered_med_candidates.append(
                {
                    "tick": t,
                    "orig_lanes": orig_lanes,
                    "raw_dur": ev.get("raw_dur", ev.get("L", 0)),
                }
            )
            last_med_tick_filter = t

    med_candidates = filtered_med_candidates
    if len(hard_candidates) > 20:
        max_med = int(round(len(hard_candidates) * 0.80))
        med_candidates = _thin_candidates_to_cap(med_candidates, max_med, primary_grid=GRID_4TH)
    elif len(hard_candidates) > 2 and len(med_candidates) >= len(hard_candidates):
        n_excess = (len(med_candidates) - len(hard_candidates)) + 1
        offbeat_indices = [idx for idx, e in enumerate(med_candidates) if e["tick"] % GRID_4TH != 0]
        if len(offbeat_indices) < n_excess:
            offbeat_indices = [idx for idx, e in enumerate(med_candidates) if e["tick"] % TICKS_PER_MEASURE != 0]
        drop_set = set(offbeat_indices[-n_excess:]) if offbeat_indices else {len(med_candidates) - 1}
        med_candidates = [e for idx, e in enumerate(med_candidates) if idx not in drop_set]

    # Enforce Bridge-Only invariant after thinning: never keep an off-beat 8th double-tap (dt_prev == 240)
    # that is followed by >= 480 ticks of empty space
    if len(med_candidates) > 2:
        no_orphan_med = []
        n_mc = len(med_candidates)
        for idx_m, mev in enumerate(med_candidates):
            t = mev["tick"]
            prev_t = med_candidates[idx_m - 1]["tick"] if idx_m > 0 else -999999
            next_t = med_candidates[idx_m + 1]["tick"] if (idx_m + 1) < n_mc else 99999999
            if (t % GRID_4TH == GRID_8TH) and (t - prev_t == GRID_8TH) and (next_t - t >= GRID_4TH):
                continue
            no_orphan_med.append(mev)
        med_candidates = no_orphan_med
    
    # Re-find orange
    isolated_orange_idx = None
    for idx, mev in enumerate(med_candidates):
        if mev["orig_lanes"] == [4]:
            prev_ok = idx == 0 or (mev["tick"] - med_candidates[idx - 1]["tick"]) >= GRID_4TH
            next_ok = (
                idx + 1 == len(med_candidates)
                or (med_candidates[idx + 1]["tick"] - mev["tick"]) >= GRID_4TH
            )
            if prev_ok and next_ok:
                isolated_orange_idx = idx
                break
    if isolated_orange_idx is None and len(med_candidates) >= 4:
        mid_start = len(med_candidates) // 3
        for idx in range(mid_start, len(med_candidates)):
            if med_candidates[idx]["orig_lanes"] == [3]:
                isolated_orange_idx = idx
                break

    for i, mev in enumerate(med_candidates):
        t = mev["tick"]
        orig = mev["orig_lanes"]
        dur = mev["raw_dur"]


        if i == isolated_orange_idx:
            lanes = [4]
            counts["Medium"]["orange_gems"] += 1
            prev_med_single_lane = 3
        elif len(orig) == 1:
            mapped_l = min(orig[0], 3)
            # Smooth consecutive steps on Medium to adjacent +/-1 fret movement
            if prev_med_single_lane is not None and (t - prev_med_t) <= GRID_4TH:
                diff_l = mapped_l - prev_med_single_lane
                if abs(diff_l) > 1:
                    mapped_l = prev_med_single_lane + (1 if diff_l > 0 else -1)
            lanes = [int(np.clip(mapped_l, 0, 3))]
            prev_med_single_lane = lanes[0]
        else:
            l1 = min(orig[0], 2)
            l2 = min(orig[-1], 3)
            if l2 <= l1:
                l2 = min(3, l1 + 1)
            if l1 == 0 and l2 == 3:
                l2 = 2
            lanes = [l1, l2]
            prev_med_single_lane = l1
        prev_med_t = t

        if dur < min_sustain_ticks:
            final_L = TAP_GATE_TICKS
            is_sus = False
        else:
            if i + 1 < len(med_candidates):
                max_allowed = (med_candidates[i + 1]["tick"] - t) - MED_SUSTAIN_GAP
                if max_allowed < min_sustain_ticks:
                    final_L = TAP_GATE_TICKS
                    is_sus = False
                else:
                    final_L = max(TAP_GATE_TICKS, min(dur, max_allowed))
                    is_sus = True
            else:
                final_L = dur
                is_sus = True

        for lane in lanes:
            all_reduced_events.append(
                NoteEvent(
                    t=t,
                    n=Pitch(DIFF_BASE_PITCH["Medium"] + lane),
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

    # ------------------------------------------
    # 3. EASY (MIDI 60-64, Clean Half-Note Skeleton on GRY: 60-62, Beats 1 & 3 only, no chords)
    # ------------------------------------------
    easy_candidates = []
    last_easy_tick = -999999
    for ev in resolved_events:
        t = ev["tick"]
        is_half_slot = (t % GRID_HALF == 0 and t > last_easy_tick) or (t - last_easy_tick >= GRID_HALF)
        if is_half_slot:
            lowest_lane = min(ev["lanes"])
            easy_lane = min(lowest_lane, 2)
            easy_candidates.append(
                {
                    "tick": t,
                    "lane": easy_lane,
                    "raw_dur": ev.get("raw_dur", ev.get("L", 0)),
                }
            )
            last_easy_tick = t

    EASY_SUSTAIN_GAP = 480

    if len(med_candidates) > 15:
        max_easy = int(round(len(med_candidates) * 0.72))
        easy_candidates = _thin_candidates_to_cap(easy_candidates, max_easy, primary_grid=GRID_HALF)
    elif len(med_candidates) > 2 and len(easy_candidates) >= len(med_candidates):
        n_excess = (len(easy_candidates) - len(med_candidates)) + 1
        q_indices = [idx for idx, e in enumerate(easy_candidates) if e["tick"] % GRID_HALF != 0]
        if len(q_indices) < n_excess:
            q_indices = [idx for idx, e in enumerate(easy_candidates) if e["tick"] % TICKS_PER_MEASURE != 0]
        drop_set = set(q_indices[-n_excess:]) if q_indices else {len(easy_candidates) - 1}
        easy_candidates = [e for idx, e in enumerate(easy_candidates) if idx not in drop_set]

    for i, eev in enumerate(easy_candidates):
        t = eev["tick"]
        lane = eev["lane"]
        dur = eev["raw_dur"]

        if dur < min_sustain_ticks:
            final_L = TAP_GATE_TICKS
            is_sus = False
        else:
            if i + 1 < len(easy_candidates):
                max_allowed = (easy_candidates[i + 1]["tick"] - t) - EASY_SUSTAIN_GAP
                if max_allowed < min_sustain_ticks:
                    final_L = TAP_GATE_TICKS
                    is_sus = False
                else:
                    final_L = max(TAP_GATE_TICKS, min(dur, max_allowed))
                    is_sus = True
            else:
                final_L = dur
                is_sus = True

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


def reduce_keys_difficulties(
    resolved_events: list[dict],
    global_bpm: float,
    tk: int = 4,
    ch: int = 3,
) -> tuple[list[NoteEvent], dict]:
    """
    Generate Hard (MIDI 84-88), Medium (MIDI 72-76), and Easy (MIDI 60-64) NoteEvents
    for 5-Lane PART KEYS following Chapter 15 of the Rock Band 3 Customs Book:
      - 5-Lane Focus on ALL Difficulties: Keep all 5 lanes (0..4, G R Y B O) available on Hard,
        Medium, and Easy, restricted only to lanes that appeared in Expert.
      - Hard (84-88): 8th-note skeleton (tick % 240 == 0); allow 3-note chords (thinning consecutive
        3-note chords if spaced <= 240 ticks); at >= 160 BPM drop the last 8th note of continuous
        8th-note measures; keep Expert sustain lengths.
      - Medium (72-76): Quarter-note skeleton (tick % 480 == 0); reduce 3-note chords to 2-note chords;
        convert fast quarter-note chord changes at >= 160 BPM to single notes; enforce 480-tick sustain
        gap and strip sustains < 480 ticks to 60-tick tap gems; no overlapping notes.
      - Easy (60-64): Half-note skeleton (tick % 960 == 0); collapse all chords to single notes wrapped
        across the 5 lanes used in Expert; enforce 480-tick sustain gap and no overlapping notes.
    """
    all_reduced_events = []
    counts = {
        "Hard": {"gems": 0, "onsets": 0, "chords": 0, "triads": 0, "sustains": 0, "hopos": 0},
        "Medium": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
        "Easy": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
    }

    if not resolved_events:
        return all_reduced_events, counts

    expert_used_lanes = sorted(set(l for ev in resolved_events for l in ev["lanes"]))
    if not expert_used_lanes:
        expert_used_lanes = [0, 1, 2, 3, 4]

    def clamp_to_expert_lanes(lane: int) -> int:
        if lane in expert_used_lanes:
            return lane
        return min(expert_used_lanes, key=lambda x: abs(x - lane))

    # ------------------------------------------
    # 1. HARD KEYS (MIDI 84-88, 8th-note skeleton, 3-note chords allowed)
    # ------------------------------------------
    hard_raw = []
    last_hard_tick = -999999
    for ev in resolved_events:
        t = ev["tick"]
        if (t % GRID_8TH == 0 and t > last_hard_tick) or (t - last_hard_tick >= GRID_8TH):
            lanes = sorted(set(clamp_to_expert_lanes(l) for l in ev["lanes"]))
            hard_raw.append(
                {
                    "tick": t,
                    "lanes": lanes[:3],
                    "L": ev["L"],
                    "was_hopo": ev.get("is_hopo", False),
                }
            )
            last_hard_tick = t

    # In any measure with >= 6 eighth notes, drop the 4th and 8th eighth-notes (offsets 720 and 1680)
    if hard_raw:
        by_measure = {}
        for hev in hard_raw:
            m = hev["tick"] // TICKS_PER_MEASURE
            by_measure.setdefault(m, []).append(hev)

        hard_candidates = []
        for m in sorted(by_measure.keys()):
            m_events = by_measure[m]
            if len(m_events) >= 6:
                for idx_m, mev in enumerate(m_events):
                    offset = mev["tick"] % TICKS_PER_MEASURE
                    if offset in (720, 1680) or idx_m in (3, 7):
                        continue
                    hard_candidates.append(mev)
            else:
                hard_candidates.extend(m_events)
    else:
        hard_candidates = hard_raw

    if len(resolved_events) > 60:
        max_hard = int(round(len(resolved_events) * 0.84))
        hard_candidates = _thin_candidates_to_cap(hard_candidates, max_hard, primary_grid=GRID_4TH)
    elif len(resolved_events) > 2 and len(hard_candidates) >= len(resolved_events):
        drop_idx = next(
            (idx for idx in range(len(hard_candidates) - 1, -1, -1) if hard_candidates[idx]["tick"] % GRID_4TH != 0),
            len(hard_candidates) - 1,
        )
        hard_candidates.pop(drop_idx)

    prev_hard_t = -999999
    prev_hard_lanes = []
    for i, hev in enumerate(hard_candidates):
        t = hev["tick"]
        lanes = list(hev["lanes"])

        # Thin consecutive 3-note chords if spaced <= 240 ticks
        if len(lanes) == 3 and len(prev_hard_lanes) == 3 and (t - prev_hard_t) <= GRID_8TH:
            lanes = [lanes[0], lanes[-1]]

        # Keep Expert sustain lengths (trimmed to avoid same-lane overlap with next Hard event)
        final_L = int(hev["L"])
        if i + 1 < len(hard_candidates) and final_L > TAP_GATE_TICKS:
            next_t = hard_candidates[i + 1]["tick"]
            if len(lanes) > 1:
                max_allowed = max(TAP_GATE_TICKS, (next_t - t) - GRID_8TH)
                final_L = min(final_L, max_allowed)
            else:
                max_allowed = max(TAP_GATE_TICKS, (next_t - t) - GRID_16TH)
                final_L = min(final_L, max_allowed)

        is_sus = final_L > TAP_GATE_TICKS

        for lane in lanes:
            all_reduced_events.append(
                NoteEvent(
                    t=t,
                    n=Pitch(DIFF_BASE_PITCH["Hard"] + lane),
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

        prev_hard_t = t
        prev_hard_lanes = lanes

    # ------------------------------------------
    # 2. MEDIUM KEYS (MIDI 72-76, Quarter-note skeleton + at most 1 off-beat 8th melody hit/bar across all 5 Expert lanes)
    # ------------------------------------------
    med_candidates = []
    last_med_tick = -999999
    eighths_in_measure = {}
    occupied_q_keys = set(ev["tick"] for ev in resolved_events if ev["tick"] % GRID_4TH == 0)
    for ev in resolved_events:
        t = ev["tick"]
        m_idx = t // TICKS_PER_MEASURE
        is_q = (t % GRID_4TH == 0 and t > last_med_tick) or (t - last_med_tick >= GRID_4TH)
        is_e = (
            not is_q
            and (t % GRID_8TH == 0)
            and (t - last_med_tick >= GRID_8TH)
            and len(ev["lanes"]) == 1
            and eighths_in_measure.get(m_idx, 0) < 1
            and ((t + GRID_8TH) in occupied_q_keys)
        )
        if is_q or is_e:
            if is_e and not is_q:
                eighths_in_measure[m_idx] = eighths_in_measure.get(m_idx, 0) + 1
            lanes = sorted(set(clamp_to_expert_lanes(l) for l in ev["lanes"]))
            # Reduce all 3-note chords to 2-note chords
            if len(lanes) >= 3:
                lanes = [lanes[0], lanes[-1]]
            med_candidates.append(
                {
                    "tick": t,
                    "lanes": lanes,
                    "raw_dur": ev.get("raw_dur", ev.get("L", 0)),
                }
            )
            last_med_tick = t

    if len(hard_candidates) > 20:
        max_med = int(round(len(hard_candidates) * 0.80))
        med_candidates = _thin_candidates_to_cap(med_candidates, max_med, primary_grid=GRID_4TH)
    elif len(hard_candidates) > 2 and len(med_candidates) >= len(hard_candidates):
        n_excess = (len(med_candidates) - len(hard_candidates)) + 1
        off_idx = [idx for idx, e in enumerate(med_candidates) if e["tick"] % GRID_4TH != 0]
        if len(off_idx) < n_excess:
            off_idx = [idx for idx, e in enumerate(med_candidates) if e["tick"] % TICKS_PER_MEASURE != 0]
        drop_set = set(off_idx[-n_excess:]) if off_idx else {len(med_candidates) - 1}
        med_candidates = [e for idx, e in enumerate(med_candidates) if idx not in drop_set]

    if len(med_candidates) > 2:
        no_orphan_med_k = []
        n_mck = len(med_candidates)
        for idx_m, mev in enumerate(med_candidates):
            t = mev["tick"]
            prev_t = med_candidates[idx_m - 1]["tick"] if idx_m > 0 else -999999
            next_t = med_candidates[idx_m + 1]["tick"] if (idx_m + 1) < n_mck else 99999999
            if (t % GRID_4TH == GRID_8TH) and (t - prev_t == GRID_8TH) and (next_t - t >= GRID_4TH):
                continue
            no_orphan_med_k.append(mev)
        med_candidates = no_orphan_med_k

    MED_SUSTAIN_GAP = 480
    prev_med_t = -999999
    prev_med_lanes = []
    for i, mev in enumerate(med_candidates):
        t = mev["tick"]
        lanes = list(mev["lanes"])
        dur = int(mev["raw_dur"])

        # Convert fast quarter-note chord changes at >= 160 BPM to single notes
        if (
            global_bpm >= 160.0
            and len(lanes) > 1
            and len(prev_med_lanes) > 1
            and (t - prev_med_t) <= GRID_4TH
            and lanes != prev_med_lanes
        ):
            lanes = [lanes[-1]]

        # Enforce 480-tick sustain gap and strip sustains < 480 ticks to 60-tick tap gems
        if i + 1 < len(med_candidates):
            max_allowed = (med_candidates[i + 1]["tick"] - t) - MED_SUSTAIN_GAP
            trimmed = min(dur, max_allowed)
        else:
            trimmed = dur

        if trimmed >= 480:
            final_L = trimmed
            is_sus = True
        else:
            final_L = TAP_GATE_TICKS
            is_sus = False

        for lane in lanes:
            all_reduced_events.append(
                NoteEvent(
                    t=t,
                    n=Pitch(DIFF_BASE_PITCH["Medium"] + lane),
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

        prev_med_t = t
        prev_med_lanes = lanes

    # ------------------------------------------
    # 3. EASY KEYS (MIDI 60-64, Clean Half-Note Skeleton across all 5 Expert lanes, no chords)
    # ------------------------------------------
    easy_candidates = []
    last_easy_tick = -999999
    for ev in resolved_events:
        t = ev["tick"]
        is_half = (t % GRID_HALF == 0 and t > last_easy_tick) or (t - last_easy_tick >= GRID_HALF)
        if is_half:
            # Collapse chords to single note wrapped across the 5 lanes used in Expert
            top_lane = clamp_to_expert_lanes(max(ev["lanes"]))
            easy_candidates.append(
                {
                    "tick": t,
                    "lane": top_lane,
                    "raw_dur": ev.get("raw_dur", ev.get("L", 0)),
                }
            )
            last_easy_tick = t

    EASY_SUSTAIN_GAP = 480

    if len(med_candidates) > 15:
        max_easy = int(round(len(med_candidates) * 0.72))
        easy_candidates = _thin_candidates_to_cap(easy_candidates, max_easy, primary_grid=GRID_HALF)
    elif len(med_candidates) > 2 and len(easy_candidates) >= len(med_candidates):
        n_excess = (len(easy_candidates) - len(med_candidates)) + 1
        q_idx = [idx for idx, e in enumerate(easy_candidates) if e["tick"] % GRID_HALF != 0]
        if len(q_idx) < n_excess:
            q_idx = [idx for idx, e in enumerate(easy_candidates) if e["tick"] % TICKS_PER_MEASURE != 0]
        drop_set = set(q_idx[-n_excess:]) if q_idx else {len(easy_candidates) - 1}
        easy_candidates = [e for idx, e in enumerate(easy_candidates) if idx not in drop_set]

    for i, eev in enumerate(easy_candidates):
        t = eev["tick"]
        lane = eev["lane"]
        dur = int(eev["raw_dur"])

        if i + 1 < len(easy_candidates):
            max_allowed = (easy_candidates[i + 1]["tick"] - t) - EASY_SUSTAIN_GAP
            trimmed = min(dur, max_allowed)
        else:
            trimmed = dur

        if trimmed >= 480:
            final_L = trimmed
            is_sus = True
        else:
            final_L = TAP_GATE_TICKS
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


def reduce_drum_difficulties(
    expert_note_events: list[NoteEvent],
    tk: int = 3,
    ch: int = 10,
    global_bpm: float = 120.0,
) -> tuple[list[NoteEvent], dict]:
    """
    Generate Hard (MIDI 84-88), Medium (MIDI 72-76), and Easy (MIDI 60-64) NoteEvents
    for PART DRUMS following RB3 Customs rules:
      - Hard (84-88): 8th-note skeleton, max 2 limbs per tick (never Kick + 2 hand gems),
        remove Kicks during drum fills, and strip secondary pad on pre-crash flams.
      - Medium (72-76): Quarter-note skeleton (strictly quarter-note right hand at >= 140 BPM),
        zero limb-independent off-beat kicks/snares, no kicks in fills, and Kick only paired
        with a hand gem on beat 1 downbeats.
      - Easy (60-64): Half-note skeleton on 3 lanes (60=Kick, 61=Red, 62=Yellow), no chords,
        NEVER pairing Kick with any hand gem, and max 1 kick/measure at >= 170 BPM.
    """
    by_tick = {}
    tom_ticks_by_measure: dict[int, int] = {}
    off16_snare_by_measure: dict[int, int] = {}
    tom_g_ticks = set()

    for ev in expert_note_events:
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            t_ev = int(ev.t)
            m_idx = t_ev // TICKS_PER_MEASURE
            if 96 <= p <= 100:
                by_tick.setdefault(t_ev, set()).add(p - 96)  # lane 0..4
                if p == 97 and (t_ev % GRID_8TH != 0):
                    off16_snare_by_measure[m_idx] = off16_snare_by_measure.get(m_idx, 0) + 1
            elif p in (110, 111, 112):
                tom_ticks_by_measure[m_idx] = tom_ticks_by_measure.get(m_idx, 0) + 1
                if p == 112:
                    tom_g_ticks.add(t_ev)

    # Identify drum fill measures (>= 2 Pro Toms or >= 3 off-beat 16th snares in the bar)
    fill_measures = {
        m
        for m in set(tom_ticks_by_measure.keys()) | set(off16_snare_by_measure.keys())
        if tom_ticks_by_measure.get(m, 0) >= 2 or off16_snare_by_measure.get(m, 0) >= 3
    }
    crash_ticks = sorted(
        t for t, lset in by_tick.items() if (4 in lset) and (t not in tom_g_ticks)
    )

    sorted_ticks = sorted(by_tick.keys())
    reduced_events = []
    counts = {
        "Hard": {"gems": 0, "onsets": 0, "kicks": 0},
        "Medium": {"gems": 0, "onsets": 0, "kicks": 0},
        "Easy": {"gems": 0, "onsets": 0, "kicks": 0},
    }

    # ------------------------------------------
    # 1. HARD DRUMS (MIDI 84-88, 8th-note skeleton, max 2 limbs, no kicks in fills, pre-crash flam relief)
    # ------------------------------------------
    last_hard_t = -999999
    last_hard_kick_t = -999999
    for t in sorted_ticks:
        if (t % GRID_8TH == 0 and t > last_hard_t) or (t - last_hard_t >= GRID_8TH):
            m_idx = t // TICKS_PER_MEASURE
            lanes = sorted(by_tick[t])
            has_kick = 0 in lanes
            hand_lanes = [l for l in lanes if l > 0]

            # Remove kicks during drum fills (unless kick is the only note on this tick)
            if has_kick and m_idx in fill_measures and hand_lanes:
                has_kick = False

            if has_kick and (t - last_hard_kick_t < GRID_8TH or len(hand_lanes) >= 2):
                has_kick = False
            if len(hand_lanes) > 2:
                hand_lanes = [hand_lanes[0], hand_lanes[-1]]

            # Pre-crash flam relief on Hard: strip secondary hand pad if a crash follows within <= 240 ticks
            if len(hand_lanes) >= 2 and any(0 < (ct - t) <= GRID_8TH for ct in crash_ticks):
                hand_lanes = [hand_lanes[0]]

            out_lanes = ([0] if has_kick else []) + hand_lanes
            if not out_lanes:
                continue

            for l in out_lanes:
                reduced_events.append(
                    NoteEvent(
                        t=t,
                        n=Pitch(DIFF_BASE_PITCH["Hard"] + l),
                        L=TAP_GATE_TICKS,
                        v=NOTE_VELOCITY,
                        tk=tk,
                        ch=ch,
                    )
                )
            counts["Hard"]["onsets"] += 1
            counts["Hard"]["gems"] += len(out_lanes)
            if has_kick:
                counts["Hard"]["kicks"] += 1
                last_hard_kick_t = t
            last_hard_t = t

    # ------------------------------------------
    # 2. MEDIUM DRUMS (MIDI 72-76, Quarter-note skeleton, 140 BPM right-hand cap, <= 2 limbs)
    # ------------------------------------------
    last_med_t = -999999
    med_eighths_per_bar = {}
    med_kicks_per_bar = {}
    allow_med_8th = float(global_bpm) < 140.0

    for t in sorted_ticks:
        m_idx = t // TICKS_PER_MEASURE
        lanes = sorted(by_tick[t])
        has_kick = 0 in lanes
        hand_lanes = [l for l in lanes if l > 0]
        right_hand_lanes = [l for l in hand_lanes if l >= 2]

        is_quarter = (t % GRID_4TH == 0 and t > last_med_t) or (t - last_med_t >= GRID_4TH)
        # Only allow an off-beat 8th-note hand hit when < 140 BPM and a right-hand timekeeping gem is present
        is_extra_8th = (
            allow_med_8th
            and not is_quarter
            and (t % GRID_8TH == 0)
            and (t - last_med_t >= GRID_8TH)
            and bool(right_hand_lanes)
            and med_eighths_per_bar.get(m_idx, 0) < 1
        )

        if is_quarter or is_extra_8th:
            if is_extra_8th and not is_quarter:
                med_eighths_per_bar[m_idx] = med_eighths_per_bar.get(m_idx, 0) + 1
                has_kick = False  # No kicks on off-beat 8th notes on Medium
                # Eliminate limb-independent off-beat snares unless paired with right-hand gem
                if 1 in hand_lanes and not right_hand_lanes:
                    hand_lanes = [l for l in hand_lanes if l != 1]

            # Remove kicks in fills, and cap kicks at >= 170 BPM to at most 1 per measure
            if has_kick and m_idx in fill_measures and hand_lanes:
                has_kick = False
            if has_kick and float(global_bpm) >= 170.0 and med_kicks_per_bar.get(m_idx, 0) >= 1 and hand_lanes:
                has_kick = False

            # Veto 3-limb hits
            if has_kick and len(hand_lanes) >= 2:
                has_kick = False

            if has_kick and hand_lanes:
                if t % TICKS_PER_MEASURE == 0 and (1 not in hand_lanes):
                    out_lanes = [0, hand_lanes[0]]
                elif 1 in hand_lanes:
                    out_lanes = [1]
                    has_kick = False
                else:
                    out_lanes = [0]
            elif has_kick:
                out_lanes = [0]
            else:
                out_lanes = hand_lanes[:2]

            if not out_lanes:
                continue

            for l in out_lanes:
                reduced_events.append(
                    NoteEvent(
                        t=t,
                        n=Pitch(DIFF_BASE_PITCH["Medium"] + l),
                        L=TAP_GATE_TICKS,
                        v=NOTE_VELOCITY,
                        tk=tk,
                        ch=ch,
                    )
                )
            counts["Medium"]["onsets"] += 1
            counts["Medium"]["gems"] += len(out_lanes)
            if has_kick:
                counts["Medium"]["kicks"] += 1
                med_kicks_per_bar[m_idx] = med_kicks_per_bar.get(m_idx, 0) + 1
            last_med_t = t

    # ------------------------------------------
    # 3. EASY DRUMS (MIDI 60-64, Half-note skeleton + Beat 2/4 Snare backbeats on GRY 60-62, 1 limb, 0 chords)
    # ------------------------------------------
    last_easy_t = -999999
    easy_kicks_per_bar = {}
    for t in sorted_ticks:
        m_idx = t // TICKS_PER_MEASURE
        lanes = sorted(by_tick[t])
        is_half = (t % GRID_HALF == 0 and t > last_easy_t) or (t - last_easy_t >= GRID_HALF)
        is_snare_backbeat = (
            not is_half
            and (t % GRID_4TH == 0)
            and (t - last_easy_t >= GRID_4TH)
            and (1 in lanes)
        )
        if is_half or is_snare_backbeat:
            # Never pair any gem with a Kick (strictly 1 limb at a time, 0 chords)
            if is_snare_backbeat:
                chosen_lane = 1  # Snare backbeat (Red, 61)
            elif 0 in lanes:
                if len(lanes) > 1 and 1 in lanes:
                    chosen_lane = 1
                elif len(lanes) > 1:
                    chosen_lane = 2
                else:
                    chosen_lane = 0
            elif 1 in lanes:
                chosen_lane = 1  # Snare (Red, 61)
            elif any(l >= 2 for l in lanes):
                chosen_lane = 2  # Cymbal/Tom collapsed to Yellow (62) alone
            else:
                chosen_lane = 0  # Isolated Kick (60) alone

            # At >= 170 BPM, cap Easy kicks to at most 1 kick per measure
            if chosen_lane == 0 and float(global_bpm) >= 170.0 and easy_kicks_per_bar.get(m_idx, 0) >= 1:
                if 1 in lanes:
                    chosen_lane = 1
                elif any(l >= 2 for l in lanes):
                    chosen_lane = 2
                else:
                    continue

            reduced_events.append(
                NoteEvent(
                    t=t,
                    n=Pitch(DIFF_BASE_PITCH["Easy"] + chosen_lane),
                    L=TAP_GATE_TICKS,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )
            counts["Easy"]["onsets"] += 1
            counts["Easy"]["gems"] += 1
            if chosen_lane == 0:
                counts["Easy"]["kicks"] += 1
                easy_kicks_per_bar[m_idx] = easy_kicks_per_bar.get(m_idx, 0) + 1
            last_easy_t = t

    return reduced_events, counts
