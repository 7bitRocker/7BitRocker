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
    for hev in pickup_filtered:
        m = hev["tick"] // TICKS_PER_MEASURE
        by_measure.setdefault(m, []).append(hev)

    filtered_hard_candidates = []
    for m in sorted(by_measure.keys()):
        m_events = by_measure[m]
        if len(m_events) >= 6:
            for idx_m, mev in enumerate(m_events):
                offset = mev["tick"] % TICKS_PER_MEASURE
                if offset in (720, 1680) or idx_m in (3, 7):
                    if len(mev["lanes"]) == 1 or offset == 1680:
                        continue
                filtered_hard_candidates.append(mev)
        else:
            filtered_hard_candidates.extend(m_events)

    # Actively target 75-80% of Expert onsets (strictly <= 82% whenever Expert has > 150 onsets)
    if len(resolved_events) > 20:
        target_hard_max = int(round(len(resolved_events) * 0.78))
        if len(resolved_events) > 150:
            target_hard_max = min(target_hard_max, int(len(resolved_events) * 0.80))
        if len(filtered_hard_candidates) > target_hard_max:
            n_drop = len(filtered_hard_candidates) - target_hard_max
            # Prioritize dropping: (1) off-beat single 8th notes, (2) weak-beat single quarter notes,
            # (3) other non-downbeat single notes, (4) any non-downbeat note
            tier1 = [idx for idx, e in enumerate(filtered_hard_candidates) if len(e["lanes"]) == 1 and (e["tick"] % GRID_4TH != 0)]
            tier2 = [idx for idx, e in enumerate(filtered_hard_candidates) if len(e["lanes"]) == 1 and (e["tick"] % GRID_4TH == 0) and (e["tick"] % GRID_HALF != 0)]
            tier3 = [idx for idx, e in enumerate(filtered_hard_candidates) if len(e["lanes"]) == 1 and (e["tick"] % TICKS_PER_MEASURE != 0) and idx not in set(tier1 + tier2)]
            tier4 = [idx for idx, e in enumerate(filtered_hard_candidates) if (e["tick"] % TICKS_PER_MEASURE != 0) and idx not in set(tier1 + tier2 + tier3)]

            drop_indices = set()
            for pool in (tier1, tier2, tier3, tier4):
                rem = n_drop - len(drop_indices)
                if rem <= 0 or not pool:
                    continue
                if len(pool) <= rem:
                    drop_indices.update(pool)
                else:
                    pick_pos = np.round(np.linspace(0, len(pool) - 1, rem)).astype(int)
                    for p_idx in pick_pos:
                        drop_indices.add(pool[int(p_idx)])
            filtered_hard_candidates = [
                e for idx, e in enumerate(filtered_hard_candidates) if idx not in drop_indices
            ]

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
                and lanes != prev_hard_lanes
                and hev["was_hopo"]
                and consec_hard_hopos < 3
            ):
                all_reduced_events.append(
                    NoteEvent(t=t, n=PITCH_HARD_HOPO, L=final_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                counts["Hard"]["hopos"] += 1
                consec_hard_hopos += 1
            elif len(lanes) > 1 or lanes == prev_hard_lanes:
                all_reduced_events.append(
                    NoteEvent(t=t, n=PITCH_HARD_STRUM, L=final_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                consec_hard_hopos = 0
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
    # 2. MEDIUM (MIDI 72-76, Genre-Aware Rhythm Skeleton, GRYB + 1 isolated Orange)
    # ------------------------------------------
    import pytakt as pt
    MED_SUSTAIN_GAP = 480 if medium_mode == "quarter" else 240
    prev_med_single_lane = None
    prev_med_t = -999999

    current_med_shift = None
    all_reduced_events.append(pt.MetaEvent(0, pt.M_TEXT, "[ld_range_shift 1 1]", tk=tk, ch=ch))

    filtered_med_candidates = []
    last_med_tick_filter = -999999
    last_med_chord_tick = -999999
    eighths_in_measure = {}

    for i, ev in enumerate(resolved_events):
        t = ev["tick"]
        orig_lanes = sorted(list(set(ev["lanes"])))
        meas_idx = t // TICKS_PER_MEASURE

        is_quarter_slot = (t % GRID_4TH == 0 and t > last_med_tick_filter) or (t - last_med_tick_filter >= GRID_4TH)
        # In "folk_balanced" mode on PART GUITAR (tk==1), allow at most 2 off-beat 8th-note banjo pickups per measure
        is_folk_banjo_pickup = (
            medium_mode == "folk_balanced"
            and tk == 1
            and ev.get("is_banjo", False)
            and len(orig_lanes) == 1
            and (t % GRID_8TH == 0)
            and (t - last_med_tick_filter >= GRID_8TH)
            and eighths_in_measure.get(meas_idx, 0) < 2
        )

        # Preserve prominent syncopated 8th-note upbeats (and off-beat chords) when followed by >= quarter-note rest
        is_syncopated_8th = False
        if not is_quarter_slot and (t % GRID_8TH == 0) and (t - last_med_tick_filter >= GRID_8TH):
            dt_next = resolved_events[i + 1]["tick"] - t if i + 1 < len(resolved_events) else 9999
            if dt_next >= GRID_4TH or (len(orig_lanes) > 1 and (t - last_med_chord_tick) >= GRID_4TH):
                is_syncopated_8th = True

        if is_quarter_slot or is_folk_banjo_pickup or is_syncopated_8th:
            if is_folk_banjo_pickup and not is_quarter_slot:
                eighths_in_measure[meas_idx] = eighths_in_measure.get(meas_idx, 0) + 1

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
    if len(hard_candidates) > 20 and len(med_candidates) > int(round(len(hard_candidates) * 0.85)):
        target_med_max = int(round(len(hard_candidates) * 0.85))
        n_drop_med = len(med_candidates) - target_med_max
        pool_med = [
            idx for idx, e in enumerate(med_candidates)
            if len(e["orig_lanes"]) == 1 and e["tick"] % GRID_HALF != 0
        ]
        if len(pool_med) < n_drop_med:
            pool_med = [
                idx for idx, e in enumerate(med_candidates)
                if len(e["orig_lanes"]) == 1 and e["tick"] % TICKS_PER_MEASURE != 0
            ]
        if pool_med and n_drop_med > 0:
            if len(pool_med) <= n_drop_med:
                drop_med = set(pool_med)
            else:
                pick_pos = np.round(np.linspace(0, len(pool_med) - 1, n_drop_med)).astype(int)
                drop_med = set(pool_med[int(p)] for p in pick_pos)
            med_candidates = [e for idx, e in enumerate(med_candidates) if idx not in drop_med]
    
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

        lanes_check = orig
        if lanes_check == [4] or (len(lanes_check) > 0 and min(lanes_check) >= 1 and max(lanes_check) <= 4):
            new_shift = 2
        else:
            new_shift = 1
            
        if new_shift != current_med_shift and t > 0:
            import pytakt as pt
            all_reduced_events.append(pt.MetaEvent(t, pt.M_TEXT, f"[ld_range_shift 1 {new_shift}]", tk=tk, ch=ch))
            current_med_shift = new_shift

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
    # 3. EASY (MIDI 60-64, Half-note skeleton on 3 lanes GRY: 60-62, no chords)
    # ------------------------------------------
    easy_candidates = []
    last_easy_tick = -999999
    for ev in resolved_events:
        t = ev["tick"]
        if (t % GRID_HALF == 0 and t > last_easy_tick) or (t - last_easy_tick >= GRID_HALF):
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

    import pytakt as pt
    EASY_SUSTAIN_GAP = 480

    if len(med_candidates) > 10 and len(easy_candidates) > int(round(len(med_candidates) * 0.80)):
        target_easy_max = int(round(len(med_candidates) * 0.80))
        n_drop_easy = len(easy_candidates) - target_easy_max
        pool_easy = [idx for idx, e in enumerate(easy_candidates) if e["tick"] % TICKS_PER_MEASURE != 0]
        if len(pool_easy) < n_drop_easy:
            pool_easy = list(range(len(easy_candidates)))
        if pool_easy and n_drop_easy > 0:
            pick_pos = np.round(np.linspace(0, len(pool_easy) - 1, n_drop_easy)).astype(int)
            drop_easy = set(pool_easy[int(p)] for p in pick_pos)
            easy_candidates = [e for idx, e in enumerate(easy_candidates) if idx not in drop_easy]

    current_easy_shift = None
    all_reduced_events.append(pt.MetaEvent(0, pt.M_TEXT, "[ld_range_shift 0 1]", tk=tk, ch=ch))
    
    for i, eev in enumerate(easy_candidates):
        t = eev["tick"]
        lane = eev["lane"]
        dur = eev["raw_dur"]

        if eev["lane"] >= 2:
            new_shift = 3
        else:
            new_shift = 1
            
        if new_shift != current_easy_shift and t > 0:
            import pytakt as pt
            all_reduced_events.append(pt.MetaEvent(t, pt.M_TEXT, f"[ld_range_shift 0 {new_shift}]", tk=tk, ch=ch))
            current_easy_shift = new_shift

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

    # In any measure with >= 6 eighth notes, drop the 4th and 8th eighth-notes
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

    # Actively target 75-80% of Expert onsets on Hard Keys (strictly <= 82% whenever Expert has > 150 onsets)
    if len(resolved_events) > 20:
        target_hard_max = int(round(len(resolved_events) * 0.78))
        if len(resolved_events) > 150:
            target_hard_max = min(target_hard_max, int(len(resolved_events) * 0.80))
        if len(hard_candidates) > target_hard_max:
            n_drop = len(hard_candidates) - target_hard_max
            tier1 = [idx for idx, e in enumerate(hard_candidates) if e["tick"] % GRID_4TH != 0]
            tier2 = [idx for idx, e in enumerate(hard_candidates) if (e["tick"] % GRID_4TH == 0) and (e["tick"] % GRID_HALF != 0)]
            tier3 = [idx for idx, e in enumerate(hard_candidates) if (e["tick"] % TICKS_PER_MEASURE != 0) and idx not in set(tier1 + tier2)]
            drop_indices = set()
            for pool in (tier1, tier2, tier3):
                rem = n_drop - len(drop_indices)
                if rem <= 0 or not pool:
                    continue
                if len(pool) <= rem:
                    drop_indices.update(pool)
                else:
                    pick_pos = np.round(np.linspace(0, len(pool) - 1, rem)).astype(int)
                    for p_idx in pick_pos:
                        drop_indices.add(pool[int(p_idx)])
            hard_candidates = [
                e for idx, e in enumerate(hard_candidates) if idx not in drop_indices
            ]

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

        if i > 0 and (t - prev_hard_t) <= GRID_8TH:
            if len(lanes) == 1 and lanes != prev_hard_lanes and hev["was_hopo"]:
                all_reduced_events.append(
                    NoteEvent(t=t, n=PITCH_HARD_HOPO, L=final_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                counts["Hard"]["hopos"] += 1
            elif len(lanes) > 1 or lanes == prev_hard_lanes:
                all_reduced_events.append(
                    NoteEvent(t=t, n=PITCH_HARD_STRUM, L=final_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )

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
    # 2. MEDIUM KEYS (MIDI 72-76, Quarter-note skeleton across all 5 Expert lanes)
    # ------------------------------------------
    med_candidates = []
    last_med_tick = -999999
    for ev in resolved_events:
        t = ev["tick"]
        if (t % GRID_4TH == 0 and t > last_med_tick) or (t - last_med_tick >= GRID_4TH):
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

    if len(hard_candidates) > 20 and len(med_candidates) > int(round(len(hard_candidates) * 0.85)):
        target_med_max = int(round(len(hard_candidates) * 0.85))
        n_drop_med = len(med_candidates) - target_med_max
        pool_med = [idx for idx, e in enumerate(med_candidates) if e["tick"] % GRID_HALF != 0]
        if not pool_med:
            pool_med = [idx for idx, e in enumerate(med_candidates) if e["tick"] % TICKS_PER_MEASURE != 0]
        if pool_med and n_drop_med > 0:
            if len(pool_med) <= n_drop_med:
                drop_med = set(pool_med)
            else:
                pick_pos = np.round(np.linspace(0, len(pool_med) - 1, n_drop_med)).astype(int)
                drop_med = set(pool_med[int(p)] for p in pick_pos)
            med_candidates = [e for idx, e in enumerate(med_candidates) if idx not in drop_med]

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
    # 3. EASY KEYS (MIDI 60-64, Half-note skeleton across all 5 Expert lanes, no chords)
    # ------------------------------------------
    easy_candidates = []
    last_easy_tick = -999999
    for ev in resolved_events:
        t = ev["tick"]
        if (t % GRID_HALF == 0 and t > last_easy_tick) or (t - last_easy_tick >= GRID_HALF):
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

    import pytakt as pt
    EASY_SUSTAIN_GAP = 480

    if len(med_candidates) > 10 and len(easy_candidates) > int(round(len(med_candidates) * 0.80)):
        target_easy_max = int(round(len(med_candidates) * 0.80))
        n_drop_easy = len(easy_candidates) - target_easy_max
        pool_easy = [idx for idx, e in enumerate(easy_candidates) if e["tick"] % TICKS_PER_MEASURE != 0]
        if len(pool_easy) < n_drop_easy:
            pool_easy = list(range(len(easy_candidates)))
        if pool_easy and n_drop_easy > 0:
            pick_pos = np.round(np.linspace(0, len(pool_easy) - 1, n_drop_easy)).astype(int)
            drop_easy = set(pool_easy[int(p)] for p in pick_pos)
            easy_candidates = [e for idx, e in enumerate(easy_candidates) if idx not in drop_easy]

    current_easy_shift = None
    all_reduced_events.append(pt.MetaEvent(0, pt.M_TEXT, "[ld_range_shift 0 1]", tk=tk, ch=ch))
    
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
) -> tuple[list[NoteEvent], dict]:
    """
    Generate Hard (MIDI 84-88), Medium (MIDI 72-76), and Easy (MIDI 60-64) NoteEvents
    for PART DRUMS following RB3 Customs rules:
      - Hard (84-88): 8th-note skeleton, max 2 limbs per tick (never Kick + 2 hand gems).
      - Medium (72-76): Quarter-note skeleton, Kick only paired with a hand gem on beat 1 downbeats.
      - Easy (60-64): Half-note skeleton on 3 lanes (60=Kick, 61=Red, 62=Yellow), no chords and
        NEVER pairing Kick with any hand gem.
    """
    by_tick = {}
    for ev in expert_note_events:
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            if 96 <= p <= 100:
                by_tick.setdefault(int(ev.t), set()).add(p - 96)  # lane 0..4

    sorted_ticks = sorted(by_tick.keys())
    reduced_events = []
    counts = {
        "Hard": {"gems": 0, "onsets": 0, "kicks": 0},
        "Medium": {"gems": 0, "onsets": 0, "kicks": 0},
        "Easy": {"gems": 0, "onsets": 0, "kicks": 0},
    }

    # ------------------------------------------
    # 1. HARD DRUMS (MIDI 84-88, 8th-note skeleton, max 2 limbs)
    # ------------------------------------------
    last_hard_t = -999999
    last_hard_kick_t = -999999
    for t in sorted_ticks:
        if (t % GRID_8TH == 0 and t > last_hard_t) or (t - last_hard_t >= GRID_8TH):
            lanes = sorted(by_tick[t])
            has_kick = 0 in lanes
            hand_lanes = [l for l in lanes if l > 0]

            if has_kick and (t - last_hard_kick_t < GRID_8TH or len(hand_lanes) >= 2):
                has_kick = False
            if len(hand_lanes) > 2:
                hand_lanes = [hand_lanes[0], hand_lanes[-1]]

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
    # 2. MEDIUM DRUMS (MIDI 72-76, Quarter-note skeleton, limited Kick+Hand pairing)
    # ------------------------------------------
    last_med_t = -999999
    for t in sorted_ticks:
        if (t % GRID_4TH == 0 and t > last_med_t) or (t - last_med_t >= GRID_4TH):
            lanes = sorted(by_tick[t])
            has_kick = 0 in lanes
            hand_lanes = [l for l in lanes if l > 0]
            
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
            last_med_t = t

    # ------------------------------------------
    # 3. EASY DRUMS (MIDI 60-64, Half-note skeleton on GRY 60-62, NO chords & NO kick+gem pairing)
    # ------------------------------------------
    last_easy_t = -999999
    for t in sorted_ticks:
        if (t % GRID_HALF == 0 and t > last_easy_t) or (t - last_easy_t >= GRID_HALF):
            lanes = sorted(by_tick[t])
            
            # Never pair any gem with a Kick
            if 0 in lanes:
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
            last_easy_t = t

    return reduced_events, counts
