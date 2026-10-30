import sys
import numpy as np
import pytakt as pt

TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920
GRID_16TH = 120
GRID_8TH = 240
MIN_BPM = 40.0
MAX_BPM = 300.0
FIRST_GEM_MIN_SEC = 2.50

DIFF_RANGES = {
    "Expert": (96, 100),
    "Hard": (84, 88),
    "Medium": (72, 76),
    "Easy": (60, 64),
}

INSTRUMENT_NAMES = ("PART GUITAR", "PART BASS", "PART DRUMS", "PART KEYS")


def _build_tick_to_sec_converter(score: pt.EventList):
    """Build piecewise-linear tick -> seconds mapping from Track 0 TempoEvents."""
    tempo_events = sorted(
        [ev for ev in score.stream() if getattr(ev, "mtype", None) == pt.M_TEMPO],
        key=lambda e: int(e.t),
    )
    if not tempo_events:
        def default_conv(ticks):
            arr = np.asarray(ticks, dtype=np.float64)
            res = (arr / float(TICKS_PER_BEAT)) * (60.0 / 120.0)
            return float(res) if np.isscalar(ticks) else res
        return default_conv, [120.0]

    tempos_bpm = [float(ev.value) for ev in tempo_events]
    anchor_ticks = [0]
    anchor_secs = [0.0]
    cur_tick = 0
    cur_sec = 0.0
    cur_bpm = float(tempo_events[0].value)

    for ev in tempo_events:
        t_ev = int(ev.t)
        if t_ev > cur_tick:
            dt_beats = (t_ev - cur_tick) / float(TICKS_PER_BEAT)
            cur_sec += dt_beats * (60.0 / max(cur_bpm, 1e-6))
            cur_tick = t_ev
            anchor_ticks.append(cur_tick)
            anchor_secs.append(cur_sec)
        cur_bpm = float(ev.value)

    max_score_tick = max([int(getattr(ev, "t", 0)) + int(getattr(ev, "L", 0)) for ev in score.stream()] + [cur_tick]) + TICKS_PER_MEASURE * 4
    if max_score_tick > cur_tick:
        dt_beats = (max_score_tick - cur_tick) / float(TICKS_PER_BEAT)
        cur_sec += dt_beats * (60.0 / max(cur_bpm, 1e-6))
        anchor_ticks.append(max_score_tick)
        anchor_secs.append(cur_sec)

    a_ticks = np.asarray(anchor_ticks, dtype=np.float64)
    a_secs = np.asarray(anchor_secs, dtype=np.float64)

    def ticks_to_sec(ticks):
        arr = np.asarray(ticks, dtype=np.float64)
        res = np.interp(arr, a_ticks, a_secs)
        return float(res) if np.isscalar(ticks) else res

    return ticks_to_sec, tempos_bpm


def _discover_tracks(score: pt.EventList) -> dict[int, str]:
    """Map track index `tk` to track name."""
    track_map = {}
    for ev in score.stream():
        if getattr(ev, "mtype", None) == pt.M_TRACKNAME:
            name = str(getattr(ev, "value", "")).strip()
            tk_num = int(getattr(ev, "tk", 0))
            if name:
                track_map[tk_num] = name

    # Fallback inference if a synthetic test score omitted M_TRACKNAME
    for ev in score.stream():
        if isinstance(ev, pt.NoteEvent):
            tk_num = int(getattr(ev, "tk", 0))
            ch_num = int(getattr(ev, "ch", 1))
            p = int(ev.n)
            if tk_num not in track_map and 60 <= p <= 100:
                if ch_num == 10 or tk_num == 3:
                    track_map[tk_num] = "PART DRUMS"
                elif tk_num == 2 or ch_num == 2:
                    track_map[tk_num] = "PART BASS"
                elif tk_num == 4 or ch_num == 3:
                    track_map[tk_num] = "PART KEYS"
                else:
                    track_map[tk_num] = "PART GUITAR"
    return track_map


def _find_track_idx(score: pt.EventList, trk_name: str) -> int:
    """Return the track index `tk` matching `trk_name`, or -1 if not present."""
    for ev in score.stream():
        if getattr(ev, "mtype", None) == pt.M_TRACKNAME:
            if str(getattr(ev, "value", "")).strip() == trk_name:
                return int(getattr(ev, "tk", -1))
    return -1


def audit_vocal_tracks(score: pt.EventList) -> list[str]:
    """Verifies RB3 / YARG Magma compliance on PART VOCALS, HARM1, and HARM2."""
    errors = []
    for trk_name in ("PART VOCALS", "HARM1", "HARM2"):
        trk_evs = [ev for ev in score.stream() if getattr(ev, "tk", -1) == _find_track_idx(score, trk_name)]
        if not trk_evs:
            continue

        notes = [
            ev for ev in trk_evs
            if isinstance(ev, pt.NoteEvent) and 36 <= int(ev.n) <= 84
        ]
        phrases = sorted(
            [ev for ev in trk_evs if isinstance(ev, pt.NoteEvent) and int(ev.n) == 105],
            key=lambda e: int(e.t),
        )
        lyric_by_tick: dict[int, str] = {}
        for ev in trk_evs:
            if isinstance(ev, pt.MetaEvent) and getattr(ev, "mtype", None) == pt.M_LYRIC:
                val = ev.value.decode("utf-8", "ignore") if isinstance(ev.value, bytes) else str(ev.value)
                lyric_by_tick[int(ev.t)] = val
        lyric_ticks = set(lyric_by_tick.keys())

        # 1. Every vocal note (36-83) must have a matching M_LYRIC at the exact same tick
        for n in notes:
            if int(n.n) == 84:
                errors.append(f"{trk_name}: Pitch 84 (C5) detected at tick {int(n.t)} (clamp to 36-83)")
            if int(n.t) not in lyric_ticks:
                errors.append(f"{trk_name}: Vocal note at tick {int(n.t)} missing M_LYRIC MetaEvent")
            # 2. Every vocal note must be covered by a MIDI 105 Phrase Marker
            if not any(int(p.t) <= int(n.t) and (int(n.t) + int(n.L)) <= (int(p.t) + int(p.L)) for p in phrases):
                errors.append(f"{trk_name}: Orphan vocal note at tick {int(n.t)} outside MIDI 105 phrase")

        # 2b. Consecutive vocal notes on the same track must never overlap
        notes_sorted = sorted(notes, key=lambda e: (int(e.t), int(e.n)))
        for i in range(len(notes_sorted) - 1):
            if int(notes_sorted[i].t) + int(notes_sorted[i].L) > int(notes_sorted[i + 1].t):
                errors.append(
                    f"{trk_name}: Overlapping vocal notes at tick {int(notes_sorted[i].t)} and {int(notes_sorted[i + 1].t)}"
                )

        # 2c. Every Vocal Overdrive (116) must match a MIDI 105 phrase marker tick-for-tick
        phrase_spans_set = {(int(p.t), int(p.L)) for p in phrases}
        for ev in trk_evs:
            if isinstance(ev, pt.NoteEvent) and int(ev.n) == 116:
                if (int(ev.t), int(ev.L)) not in phrase_spans_set:
                    errors.append(
                        f"{trk_name}: Vocal Overdrive (116) at tick {int(ev.t)} (L={int(ev.L)}) does not match any MIDI 105 phrase marker"
                    )

        # 3. Phrase markers must not overlap, must be >= 480 ticks, and must leave >= 120 ticks before talkie phrases
        for i, p in enumerate(phrases):
            if int(p.L) < 480:
                errors.append(f"{trk_name}: MIDI 105 phrase at tick {int(p.t)} shorter than 480 ticks")
            if i + 1 < len(phrases):
                p_next = phrases[i + 1]
                if (int(p.t) + int(p.L)) > int(p_next.t):
                    errors.append(f"{trk_name}: Overlapping MIDI 105 phrases at tick {int(p.t)}")
                else:
                    notes_in_p = [
                        n for n in notes if int(p.t) <= int(n.t) and (int(n.t) + int(n.L)) <= (int(p.t) + int(p.L))
                    ]
                    notes_in_next = [
                        n
                        for n in notes
                        if int(p_next.t) <= int(n.t) and (int(n.t) + int(n.L)) <= (int(p_next.t) + int(p_next.L))
                    ]
                    if notes_in_p and notes_in_next:
                        last_n = max(notes_in_p, key=lambda e: (int(e.t) + int(e.L), int(e.t)))
                        first_nxt = min(notes_in_next, key=lambda e: (int(e.t), int(e.t) + int(e.L)))
                        last_lyr = lyric_by_tick.get(int(last_n.t), "").rstrip("%$")
                        first_nxt_lyr = lyric_by_tick.get(int(first_nxt.t), "").rstrip("%$")
                        if (not last_lyr.endswith(("#", "^"))) and first_nxt_lyr.endswith(("#", "^")):
                            if int(p_next.t) - (int(p.t) + int(p.L)) < 120:
                                errors.append(
                                    f"{trk_name}: Pitched-to-talkie MIDI 105 phrase gap < 120 ticks at tick {int(p.t)}"
                                )

    return errors


def _compute_instrument_cge_metrics(
    expert_onsets: dict[int, list[int]],
    ticks_to_sec,
    is_drums: bool = False,
) -> dict:
    """Compute ChartGenEval playability metrics for a single instrument's Expert track."""
    sorted_ticks = sorted(expert_onsets.keys())
    if not sorted_ticks:
        return {
            "grid_phase_offset_ms": 0.0,
            "grid_phase_p95_ms": 0.0,
            "grid_8th_offset_ms": 0.0,
            "timing_clean_rate": 1.0,
            "timing_error_p99_ms": 0.0,
            "transition_familiarity": 1.0,
            "density_spike_ratio": 1.0,
            "density_spike_limit": 1.0,
            "peak_nps": 0.0,
            "median_active_nps": 0.0,
        }

    ticks_arr = np.asarray(sorted_ticks, dtype=np.float64)
    nearest_16th = np.round(ticks_arr / float(GRID_16TH)) * float(GRID_16TH)
    nearest_24th = np.round(ticks_arr / 80.0) * 80.0
    nearest_8th = np.round(ticks_arr / float(GRID_8TH)) * float(GRID_8TH)

    sec_actual = ticks_to_sec(ticks_arr)
    sec_16th = ticks_to_sec(nearest_16th)
    sec_24th = ticks_to_sec(nearest_24th)
    sec_8th = ticks_to_sec(nearest_8th)

    err_16th_ms = np.abs(sec_actual - sec_16th) * 1000.0
    err_24th_ms = np.abs(sec_actual - sec_24th) * 1000.0
    err_multigrid_ms = np.minimum(err_16th_ms, err_24th_ms)
    err_8th_ms = np.abs(sec_actual - sec_8th) * 1000.0

    grid_phase_offset_ms = float(np.mean(err_multigrid_ms))
    grid_phase_p95_ms = float(np.percentile(err_multigrid_ms, 95))
    timing_error_p99_ms = float(np.percentile(err_multigrid_ms, 99))
    timing_clean_rate = float(np.mean(err_multigrid_ms <= 5.0))
    grid_8th_offset_ms = float(np.mean(err_8th_ms))

    # Transition familiarity: % of step/repeat/wrap or well-spaced fret transitions vs. rapid large jumps
    if len(sorted_ticks) < 2:
        transition_familiarity = 1.0
    else:
        familiar_count = 0
        total_trans = len(sorted_ticks) - 1
        for i in range(1, len(sorted_ticks)):
            t_prev = sorted_ticks[i - 1]
            t_cur = sorted_ticks[i]
            dt = t_cur - t_prev
            lanes_prev = expert_onsets[t_prev]
            lanes_cur = expert_onsets[t_cur]

            if is_drums:
                # On drums, familiar transitions avoid >2 simultaneous limbs and impossible fast hand crossovers
                if len(lanes_cur) <= 2 or dt >= GRID_8TH:
                    familiar_count += 1
            else:
                l_prev = min(lanes_prev)
                l_cur = min(lanes_cur)
                jump = abs(l_cur - l_prev)
                is_wrap = (l_prev == 4 and l_cur in (1, 2)) or (l_prev == 0 and l_cur in (2, 3))
                if jump <= 2 or is_wrap or dt >= TICKS_PER_BEAT:
                    familiar_count += 1
        transition_familiarity = float(familiar_count) / float(total_trans)

    # Density spike ratio: peak 1-second NPS vs. median active 1-second NPS
    if len(sec_actual) >= 2 and (sec_actual[-1] > sec_actual[0]):
        t_min = float(sec_actual[0])
        t_max = float(sec_actual[-1])
        n_bins = max(1, int(np.ceil(t_max - t_min)))
        bin_edges = t_min + np.arange(n_bins + 1, dtype=np.float64)
        counts_per_sec, _ = np.histogram(sec_actual, bins=bin_edges)
        active_bins = counts_per_sec[counts_per_sec > 0]
        if active_bins.size > 0:
            peak_nps = float(np.max(active_bins))
            median_active_nps = float(np.median(active_bins))
            density_spike_ratio = peak_nps / max(median_active_nps, 1.0)
        else:
            peak_nps = float(len(sec_actual))
            median_active_nps = float(len(sec_actual))
            density_spike_ratio = 1.0
    else:
        peak_nps = float(len(sec_actual))
        median_active_nps = float(len(sec_actual))
        density_spike_ratio = 1.0

    return {
        "grid_phase_offset_ms": grid_phase_offset_ms,
        "grid_phase_p95_ms": grid_phase_p95_ms,
        "grid_8th_offset_ms": grid_8th_offset_ms,
        "timing_clean_rate": timing_clean_rate,
        "timing_error_p99_ms": timing_error_p99_ms,
        "transition_familiarity": transition_familiarity,
        "density_spike_ratio": density_spike_ratio,
        "density_spike_limit": density_spike_ratio,
        "peak_nps": peak_nps,
        "median_active_nps": median_active_nps,
    }


def get_chart_gen_eval_metrics(score_or_path) -> dict:
    """
    Compute ChartGenEval playability metrics across all active Expert tracks in `score_or_path`:
      - grid_phase_offset_ms (mean & p95 distance to nearest 16th/8th grid)
      - timing_clean_rate & timing_error_p99_ms
      - transition_familiarity (% of step/wrap fret transitions vs. large jumps)
      - density_spike_ratio / density_spike_limit (peak 1-second NPS vs. median active NPS)
    """
    score = pt.readsmf(score_or_path) if isinstance(score_or_path, str) else score_or_path
    ticks_to_sec, _ = _build_tick_to_sec_converter(score)
    track_map = _discover_tracks(score)

    inst_expert_onsets = {}
    for ev in score.stream():
        if isinstance(ev, pt.NoteEvent):
            tk_num = int(getattr(ev, "tk", 0))
            t_name = track_map.get(tk_num, "")
            p = int(ev.n)
            if t_name in INSTRUMENT_NAMES and 96 <= p <= 100:
                inst_expert_onsets.setdefault(t_name, {}).setdefault(int(ev.t), []).append(p - 96)

    for t_name, onset_dict in inst_expert_onsets.items():
        for t in onset_dict:
            onset_dict[t] = sorted(set(onset_dict[t]))

    per_track = {}
    for t_name in INSTRUMENT_NAMES:
        if t_name in inst_expert_onsets:
            per_track[t_name] = _compute_instrument_cge_metrics(
                inst_expert_onsets[t_name],
                ticks_to_sec,
                is_drums=(t_name == "PART DRUMS"),
            )

    if not per_track:
        return {
            "grid_phase_offset_ms": 0.0,
            "grid_phase_p95_ms": 0.0,
            "timing_clean_rate": 1.0,
            "timing_error_p99_ms": 0.0,
            "transition_familiarity": 1.0,
            "density_spike_ratio": 1.0,
            "density_spike_limit": 1.0,
            "peak_nps": 0.0,
            "median_active_nps": 0.0,
            "per_track": {},
        }

    # Prefer melodic tracks for aggregate transition familiarity if present, else all tracks
    melodic_tracks = [m for k, m in per_track.items() if k != "PART DRUMS"]
    fam_source = melodic_tracks if melodic_tracks else list(per_track.values())
    all_tracks = list(per_track.values())

    mean_offset = float(np.mean([m["grid_phase_offset_ms"] for m in all_tracks]))
    p95_offset = float(np.max([m["grid_phase_p95_ms"] for m in all_tracks]))
    p99_offset = float(np.max([m["timing_error_p99_ms"] for m in all_tracks]))
    clean_rate = float(np.mean([m["timing_clean_rate"] for m in all_tracks]))
    trans_fam = float(np.mean([m["transition_familiarity"] for m in fam_source]))
    spike_ratio = float(np.max([m["density_spike_ratio"] for m in all_tracks]))
    peak_nps = float(np.max([m["peak_nps"] for m in all_tracks]))
    med_nps = float(np.median([m["median_active_nps"] for m in all_tracks]))

    return {
        "grid_phase_offset_ms": mean_offset,
        "grid_phase_p95_ms": p95_offset,
        "timing_clean_rate": clean_rate,
        "timing_error_p99_ms": p99_offset,
        "transition_familiarity": trans_fam,
        "density_spike_ratio": spike_ratio,
        "density_spike_limit": spike_ratio,
        "peak_nps": peak_nps,
        "median_active_nps": med_nps,
        "per_track": per_track,
    }


def _is_illegal_chord(inst_name: str, diff_name: str, lanes: list[int]) -> bool:
    """Check RB3 CARV / Magma chord & limb legality for (inst_name, diff_name, lanes)."""
    k = len(lanes)
    if k <= 1:
        return False

    if inst_name == "PART BASS":
        # PART BASS is strictly monophonic across all difficulties (0 chords allowed)
        return k >= 2

    elif inst_name == "PART GUITAR":
        if diff_name == "Expert":
            # Forbidden on Guitar/Bass: 4+ note chords, or 3-note chords containing BOTH Green (0) and Orange (4)
            if k >= 4:
                return True
            if k == 3 and (0 in lanes and 4 in lanes):
                return True
            return False
        elif diff_name == "Hard":
            # Forbidden on Hard: 3+ note chords, or 1-5 Green+Orange ([0, 4]) chords
            if k >= 3:
                return True
            if 0 in lanes and 4 in lanes:
                return True
            return False
        elif diff_name == "Medium":
            # Forbidden on Medium: 3+ note chords, 1-5 ([0, 4]), or 1-4 chords (span >= 3, e.g. G+B [0,3] or R+O [1,4])
            if k >= 3:
                return True
            if (lanes[-1] - lanes[0]) >= 3:
                return True
            return False
        elif diff_name == "Easy":
            # Easy allows 0 chords
            return True

    elif inst_name == "PART KEYS":
        if diff_name in ("Expert", "Hard"):
            return k > 3
        elif diff_name == "Medium":
            return k > 2
        elif diff_name == "Easy":
            return k > 1

    elif inst_name == "PART DRUMS":
        if diff_name == "Expert":
            hand_gems = [l for l in lanes if l > 0]
            return len(hand_gems) > 2
        elif diff_name in ("Hard", "Medium"):
            # No 3-limb hits allowed on Hard or Medium Drums
            return k >= 3
        elif diff_name == "Easy":
            # Easy Drums: 0 chords and 0 kick-paired gems
            return k >= 2

    return False


def compute_carv_scorecard(score: pt.EventList) -> dict:
    """Compute comprehensive RB3 CARV/Magma & ChartGenEval scorecard data from `score`."""
    ticks_to_sec, tempos_bpm = _build_tick_to_sec_converter(score)
    track_map = _discover_tracks(score)

    bpm_min = float(min(tempos_bpm)) if tempos_bpm else 120.0
    bpm_max = float(max(tempos_bpm)) if tempos_bpm else 120.0
    bpm_ok = (bpm_min >= MIN_BPM - 1e-3) and (bpm_max <= MAX_BPM + 1e-3)

    end_tick = None
    for ev in score.stream():
        if getattr(ev, "mtype", None) == pt.M_TEXT and str(getattr(ev, "value", "")).strip() == "[end]":
            end_tick = int(ev.t)
            break

    events_after_end = 0
    beat_ticks_list = []
    playable_gem_ticks = []

    # Per-instrument structures
    inst_notes = {name: [] for name in INSTRUMENT_NAMES if name in track_map.values()}
    inst_od_starts = {name: [] for name in INSTRUMENT_NAMES if name in track_map.values()}
    drum_od_intervals = []
    drum_fill_intervals = set()
    forbidden_5lane_pitches = 0
    range_shift_events = 0
    inst_forbidden_5lane = {name: 0 for name in INSTRUMENT_NAMES}
    inst_marker_ticks: dict[tuple[str, int], set[int]] = {}

    for ev in score.stream():
        tk_num = int(getattr(ev, "tk", 0))
        t_name = track_map.get(tk_num, "")
        t_ev = int(getattr(ev, "t", 0))

        if end_tick is not None:
            if isinstance(ev, pt.NoteEvent):
                if t_ev > end_tick or (t_ev + int(ev.L)) > end_tick:
                    events_after_end += 1
            elif getattr(ev, "mtype", None) == pt.M_TEXT and t_ev > end_tick:
                events_after_end += 1

        if t_name in ("PART GUITAR", "PART BASS", "PART KEYS"):
            if getattr(ev, "mtype", None) == pt.M_TEXT or getattr(ev, "htype", None) == pt.M_TEXT:
                if "ld_range_shift" in str(getattr(ev, "value", "")):
                    range_shift_events += 1
                    inst_forbidden_5lane[t_name] += 1

        if isinstance(ev, pt.NoteEvent):
            p = int(ev.n)
            dur = int(ev.L)
            if t_name == "BEAT" and p in (12, 13):
                beat_ticks_list.append(t_ev)
            elif t_name in ("PART VOCALS", "HARM1", "HARM2") and 36 <= p <= 83:
                playable_gem_ticks.append(t_ev)
            elif t_name in inst_notes:
                if t_name in ("PART GUITAR", "PART BASS") and p in (120, 121, 122, 123, 124, 126, 127):
                    forbidden_5lane_pitches += 1
                    inst_forbidden_5lane[t_name] += 1
                elif t_name == "PART KEYS" and p in (89, 90, 102, 120, 121, 122, 123, 124, 126, 127):
                    forbidden_5lane_pitches += 1
                    inst_forbidden_5lane[t_name] += 1
                if t_name in ("PART GUITAR", "PART BASS") and p in (89, 90, 101, 102):
                    inst_marker_ticks.setdefault((t_name, t_ev), set()).add(p)
                if 60 <= p <= 100:
                    playable_gem_ticks.append(t_ev)
                    inst_notes[t_name].append((t_ev, p, dur))
                elif p == 116:
                    inst_od_starts[t_name].append(t_ev)
                    if t_name == "PART DRUMS":
                        drum_od_intervals.append((t_ev, t_ev + dur))
                elif t_name == "PART DRUMS" and p == 103:
                    drum_od_intervals.append((t_ev, t_ev + dur))
                elif t_name == "PART DRUMS" and 120 <= p <= 124:
                    drum_fill_intervals.add((t_ev, t_ev + dur))

    for (m_tname, _m_tick), m_pitches in inst_marker_ticks.items():
        if (101 in m_pitches and 102 in m_pitches) or (89 in m_pitches and 90 in m_pitches):
            forbidden_5lane_pitches += 1
            inst_forbidden_5lane[m_tname] += 1

    endgame_od_violations = 0
    if end_tick is not None and (end_tick // TICKS_PER_MEASURE) >= 20:
        total_measures = end_tick // TICKS_PER_MEASURE
        solo_od_cutoff = (total_measures - 8) * TICKS_PER_MEASURE
        unison_od_cutoff = (total_measures - 12) * TICKS_PER_MEASURE
        od_by_measure: dict[int, set[str]] = {}
        for i_name, od_ticks in inst_od_starts.items():
            for t_od in od_ticks:
                if t_od >= solo_od_cutoff:
                    endgame_od_violations += 1
                od_by_measure.setdefault(t_od // TICKS_PER_MEASURE, set()).add(i_name)
        for m_idx, i_set in od_by_measure.items():
            if len(i_set) >= 2 and (m_idx * TICKS_PER_MEASURE) >= unison_od_cutoff:
                endgame_od_violations += 1

    if playable_gem_ticks:
        first_gem_tick = int(min(playable_gem_ticks))
        first_gem_sec = float(ticks_to_sec(first_gem_tick))
        first_gem_ok = first_gem_sec >= (FIRST_GEM_MIN_SEC - 1e-3)
    else:
        first_gem_tick = 0
        first_gem_sec = 0.0
        first_gem_ok = True

    has_final_tracks = ("EVENTS" in track_map.values()) or ("BEAT" in track_map.values())
    max_beat_tick = int(max(beat_ticks_list)) if beat_ticks_list else 0
    if end_tick is not None and beat_ticks_list:
        beat_end_aligned = (max_beat_tick <= end_tick - TICKS_PER_BEAT) and (events_after_end == 0)
    elif has_final_tracks:
        beat_end_aligned = False
    else:
        beat_end_aligned = events_after_end == 0

    # Check Drum Fill / Overdrive overlaps
    drum_fill_od_overlaps = 0
    for f_start, f_end in sorted(drum_fill_intervals):
        for od_start, od_end in drum_od_intervals:
            if not (f_end <= od_start or f_start >= od_end):
                drum_fill_od_overlaps += 1

    # Check Per-Instrument & Per-Difficulty CARV Invariants
    carv_rows = []
    total_illegal_chords = 0
    total_illegal_go_triads = 0
    total_invalid_nonsustain = 0
    total_same_lane_overlaps = 0
    total_note_overlaps = 0

    for inst_name in INSTRUMENT_NAMES:
        if inst_name not in inst_notes:
            continue
        notes = inst_notes[inst_name]
        for diff_name, (p_low, p_high) in DIFF_RANGES.items():
            diff_notes = [(t, p - p_low, dur) for (t, p, dur) in notes if p_low <= p <= p_high]
            by_tick = {}
            durs_by_tick = {}
            by_lane = {}
            for t, lane, dur in diff_notes:
                by_tick.setdefault(t, []).append(lane)
                durs_by_tick.setdefault(t, []).append(dur)
                by_lane.setdefault(lane, []).append((t, dur))

            onset_count = len(by_tick)
            gem_count = len(diff_notes)
            chord_count = 0
            illegal_chord_count = 0
            illegal_go_triad_count = 0
            nonsustain_gt_120 = 0
            kick_paired_easy = 0
            same_lane_overlaps = 0
            cross_lane_overlaps = 0

            if inst_name in ("PART GUITAR", "PART BASS", "PART KEYS"):
                for lane, l_notes in by_lane.items():
                    l_sorted = sorted(l_notes, key=lambda x: x[0])
                    for idx_l in range(len(l_sorted) - 1):
                        t_cur, dur_cur = l_sorted[idx_l]
                        t_nxt, _ = l_sorted[idx_l + 1]
                        if t_cur + dur_cur > t_nxt:
                            same_lane_overlaps += 1

            sorted_diff_ticks = sorted(by_tick.keys())
            if inst_name in ("PART GUITAR", "PART BASS") or (
                inst_name == "PART KEYS" and diff_name in ("Medium", "Easy")
            ):
                for idx_t in range(len(sorted_diff_ticks) - 1):
                    t_cur = sorted_diff_ticks[idx_t]
                    t_nxt = sorted_diff_ticks[idx_t + 1]
                    max_end_cur = t_cur + max(durs_by_tick[t_cur])
                    if max_end_cur > t_nxt:
                        cross_lane_overlaps += 1
            elif inst_name == "PART KEYS" and diff_name in ("Expert", "Hard"):
                # Broken chords on PART KEYS allow up to 3 overlapping active lanes maximum
                active_ends: list[int] = []
                for t_cur in sorted_diff_ticks:
                    active_ends = [te for te in active_ends if te > t_cur]
                    for d_v in durs_by_tick[t_cur]:
                        active_ends.append(t_cur + d_v)
                    if len(active_ends) > 3:
                        cross_lane_overlaps += 1

            for t in sorted_diff_ticks:
                lanes = sorted(set(by_tick[t]))
                durs = durs_by_tick[t]
                if len(lanes) > 1:
                    chord_count += 1
                    if inst_name in ("PART GUITAR", "PART BASS") and len(set(durs)) > 1:
                        cross_lane_overlaps += 1
                if inst_name in ("PART GUITAR", "PART BASS") and len(lanes) == 3 and (0 in lanes and 4 in lanes):
                    illegal_go_triad_count += 1
                if _is_illegal_chord(inst_name, diff_name, lanes):
                    illegal_chord_count += 1
                if inst_name == "PART DRUMS" and diff_name == "Easy" and (0 in lanes and len(lanes) > 1):
                    kick_paired_easy += 1

                for d_val in durs:
                    if inst_name == "PART DRUMS":
                        if d_val > GRID_16TH or d_val < 30:
                            nonsustain_gt_120 += 1
                    else:
                        # Non-sustained tap gems must be in [30, 120]; sustains are strictly > 240 ticks
                        if (GRID_16TH < d_val <= 240) or d_val < 30:
                            nonsustain_gt_120 += 1

            row_overlaps = same_lane_overlaps + cross_lane_overlaps
            total_illegal_chords += illegal_chord_count
            total_illegal_go_triads += illegal_go_triad_count
            total_invalid_nonsustain += nonsustain_gt_120
            total_same_lane_overlaps += same_lane_overlaps
            total_note_overlaps += row_overlaps

            fill_overlaps = drum_fill_od_overlaps if (inst_name == "PART DRUMS" and diff_name == "Expert") else 0
            forb_count = inst_forbidden_5lane.get(inst_name, 0) if diff_name == "Expert" else 0
            row_ok = (
                (illegal_chord_count == 0)
                and (nonsustain_gt_120 == 0)
                and (fill_overlaps == 0)
                and (row_overlaps == 0)
                and (forb_count == 0)
            )

            carv_rows.append(
                {
                    "instrument": inst_name,
                    "difficulty": diff_name,
                    "onsets": onset_count,
                    "gems": gem_count,
                    "chords": chord_count,
                    "illegal_chords": illegal_chord_count,
                    "illegal_go_triads": illegal_go_triad_count,
                    "kick_paired_easy": kick_paired_easy,
                    "nonsustain_gt_120": nonsustain_gt_120,
                    "same_lane_overlaps": same_lane_overlaps,
                    "note_overlaps": row_overlaps,
                    "drum_fill_od_overlaps": fill_overlaps,
                    "ok": row_ok,
                }
            )

    cge_metrics = get_chart_gen_eval_metrics(score)
    vocal_errors = audit_vocal_tracks(score)

    vocal_rows = []
    for v_name in ("PART VOCALS", "HARM1", "HARM2"):
        v_tk = _find_track_idx(score, v_name)
        if v_tk < 0:
            continue
        v_evs = [ev for ev in score.stream() if getattr(ev, "tk", -1) == v_tk]
        v_notes = [ev for ev in v_evs if isinstance(ev, pt.NoteEvent) and 36 <= int(ev.n) <= 84]
        if not v_notes:
            continue
        v_phrases = [ev for ev in v_evs if isinstance(ev, pt.NoteEvent) and int(ev.n) == 105]
        v_od = [ev for ev in v_evs if isinstance(ev, pt.NoteEvent) and int(ev.n) == 116]
        v_lyrics = {}
        for ev in v_evs:
            if isinstance(ev, pt.MetaEvent) and getattr(ev, "mtype", None) == pt.M_LYRIC:
                val = ev.value.decode("utf-8", "ignore") if isinstance(ev.value, bytes) else str(ev.value)
                v_lyrics[int(ev.t)] = val
        melisma_cnt = sum(1 for n in v_notes if v_lyrics.get(int(n.t)) == "+")
        talkie_cnt = sum(1 for n in v_notes if v_lyrics.get(int(n.t), "").rstrip("%$").endswith(("#", "^")))
        trk_errs = [e for e in vocal_errors if e.startswith(f"{v_name}:")]
        vocal_rows.append(
            {
                "track": v_name,
                "notes": len(v_notes),
                "phrases": len(v_phrases),
                "od": len(v_od),
                "melismas": melisma_cnt,
                "talkies": talkie_cnt,
                "errors": len(trk_errs),
                "ok": len(trk_errs) == 0,
            }
        )

    all_ok = (
        bpm_ok
        and first_gem_ok
        and beat_end_aligned
        and (events_after_end == 0)
        and (total_illegal_chords == 0)
        and (total_illegal_go_triads == 0)
        and (total_invalid_nonsustain == 0)
        and (total_same_lane_overlaps == 0)
        and (total_note_overlaps == 0)
        and (forbidden_5lane_pitches == 0)
        and (range_shift_events == 0)
        and (drum_fill_od_overlaps == 0)
        and (endgame_od_violations == 0)
        and (len(vocal_errors) == 0)
    )

    return {
        "all_ok": all_ok,
        "tempo_stats": {
            "bpm_min": bpm_min,
            "bpm_max": bpm_max,
            "bpm_ok": bpm_ok,
            "first_gem_tick": first_gem_tick,
            "first_gem_sec": first_gem_sec,
            "first_gem_ok": first_gem_ok,
            "end_tick": end_tick,
            "events_after_end": events_after_end,
            "beat_count": len(beat_ticks_list),
            "max_beat_tick": max_beat_tick,
            "beat_end_aligned": beat_end_aligned,
        },
        "carv_rows": carv_rows,
        "total_illegal_chords": total_illegal_chords,
        "total_illegal_go_triads": total_illegal_go_triads,
        "total_invalid_nonsustain": total_invalid_nonsustain,
        "total_same_lane_overlaps": total_same_lane_overlaps,
        "total_note_overlaps": total_note_overlaps,
        "forbidden_5lane_pitches": forbidden_5lane_pitches,
        "range_shift_events": range_shift_events,
        "drum_fill_od_overlaps": drum_fill_od_overlaps,
        "endgame_od_violations": endgame_od_violations,
        "vocal_rows": vocal_rows,
        "vocal_errors": vocal_errors,
        "cge_metrics": cge_metrics,
    }


def audit_chart(midi_path: str) -> bool:
    """
    Run the comprehensive RB3 CARV/Magma + ChartGenEval Playability Scorecard on `midi_path`,
    print a formatted summary table, and return True if all CARV/Magma invariants pass.
    """
    print(f"Auditing {midi_path}...")
    try:
        score = pt.readsmf(midi_path)
    except Exception as e:
        print(f"Failed to read MIDI: {e}")
        return False

    report = compute_carv_scorecard(score)
    ts = report["tempo_stats"]
    cge = report["cge_metrics"]

    print("\n" + "=" * 98)
    print("  RB3 CARV / MAGMA & CHARTGENEVAL PLAYABILITY SCORECARD")
    print("=" * 98)

    # 1. Track 0 Tempo Map & Global Sync Stats
    bpm_status = "PASS" if ts["bpm_ok"] else "FAIL"
    gem_status = "PASS" if ts["first_gem_ok"] else "FAIL"
    end_str = f"tick {ts['end_tick']}" if ts["end_tick"] is not None else "N/A"
    align_status = "PASS" if ts["beat_end_aligned"] else "FAIL"

    print("1. Track 0 Tempo Map & Global Sync Invariants:")
    print(f"   - Tempo Range [40.0, 300.0] BPM : min={ts['bpm_min']:.2f} BPM, max={ts['bpm_max']:.2f} BPM [{bpm_status}]")
    print(f"   - First Playable Gem (>= 2.50s) : {ts['first_gem_sec']:.2f}s (tick {ts['first_gem_tick']}) [{gem_status}]")
    print(
        f"   - BEAT / [end] Alignment        : [end]={end_str}, last BEAT=tick {ts['max_beat_tick']} "
        f"({ts['beat_count']} beats, {ts['events_after_end']} post-[end] events) [{align_status}]"
    )

    if not ts["bpm_ok"]:
        print("ERROR: BPM outside [40.0, 300.0]")
    if not ts["first_gem_ok"]:
        print(f"ERROR: First playable gem at {ts['first_gem_sec']:.2f}s (< 2.50s gamertag rule)")
    if ts["events_after_end"] > 0:
        print(f"ERROR: {ts['events_after_end']} events found after [end] at {ts['end_tick']}")

    # 2. Per-Instrument & Per-Difficulty CARV Invariants Table
    print("\n2. Per-Instrument & Per-Difficulty CARV Invariants:")
    print(
        f"   {'Instrument':<13} | {'Diff':<6} | {'Onsets':>6} | {'Gems':>6} | {'Chords':>6} | "
        f"{'IllegalChd':>10} | {'NonSus>120t':>11} | {'Fill/OD Ovlp':>12} | {'Status':<6}"
    )
    print("   " + "-" * 92)
    for row in report["carv_rows"]:
        st = "PASS" if row["ok"] else "FAIL"
        print(
            f"   {row['instrument']:<13} | {row['difficulty']:<6} | {row['onsets']:>6} | {row['gems']:>6} | "
            f"{row['chords']:>6} | {row['illegal_chords']:>10} | {row['nonsustain_gt_120']:>11} | "
            f"{row['drum_fill_od_overlaps']:>12} | {st:<6}"
        )

    if report.get("vocal_rows"):
        print("\n2b. Stage 5 Vocal & Harmony Invariants (RB3 / YARG / Magma):")
        print(
            f"   {'Track':<13} | {'Notes':>6} | {'Phrases(105)':>12} | {'OD(116)':>7} | "
            f"{'Melismas(+)':>11} | {'Talkies(#/^)':>12} | {'Errors':>6} | {'Status':<6}"
        )
        print("   " + "-" * 92)
        for vrow in report["vocal_rows"]:
            vst = "PASS" if vrow["ok"] else "FAIL"
            print(
                f"   {vrow['track']:<13} | {vrow['notes']:>6} | {vrow['phrases']:>12} | {vrow['od']:>7} | "
                f"{vrow['melismas']:>11} | {vrow['talkies']:>12} | {vrow['errors']:>6} | {vst:<6}"
            )

    # 3. ChartGenEval Playability Metrics Table
    print("\n3. ChartGenEval Playability Metrics (Expert):")
    print(
        f"   {'Track':<13} | {'grid_phase_offset_ms (mean / p95)':<33} | "
        f"{'transition_familiarity':<22} | {'density_spike_ratio (peak/med NPS)':<34}"
    )
    print("   " + "-" * 92)
    for inst_name, m in cge.get("per_track", {}).items():
        phase_col = f"{m['grid_phase_offset_ms']:.3f} ms / {m['grid_phase_p95_ms']:.3f} ms"
        fam_col = f"{m['transition_familiarity'] * 100.0:6.2f}% ({m['transition_familiarity']:.3f})"
        spike_col = f"{m['density_spike_ratio']:.2f}x ({m['peak_nps']:.1f} / {m['median_active_nps']:.1f} NPS)"
        print(f"   {inst_name:<13} | {phase_col:<33} | {fam_col:<22} | {spike_col:<34}")

    agg_phase = f"{cge['grid_phase_offset_ms']:.3f} ms / {cge['grid_phase_p95_ms']:.3f} ms"
    agg_fam = f"{cge['transition_familiarity'] * 100.0:6.2f}% ({cge['transition_familiarity']:.3f})"
    agg_spike = f"{cge['density_spike_ratio']:.2f}x ({cge['peak_nps']:.1f} / {cge['median_active_nps']:.1f} NPS)"
    print("   " + "-" * 92)
    print(f"   {'AGGREGATE':<13} | {agg_phase:<33} | {agg_fam:<22} | {agg_spike:<34}")
    if report.get("vocal_errors"):
        for v_err in report["vocal_errors"]:
            print(f"ERROR (Vocals): {v_err}")
    print("=" * 98)

    if report["all_ok"]:
        print("Audit passed.")
    print(f"transition_familiarity: {cge['transition_familiarity']:.4f}")
    return bool(report["all_ok"])


def print_audit_metrics(midi_path: str):
    """Backwards-compatible helper to print key-value ChartGenEval metrics for `midi_path`."""
    try:
        score = pt.readsmf(midi_path)
        metrics = get_chart_gen_eval_metrics(score)
        for k, v in metrics.items():
            if k != "per_track":
                print(f"{k}: {v}")
    except Exception:
        pass


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ok = audit_chart(sys.argv[1])
        sys.exit(0 if ok else 1)
    else:
        print("Usage: python auditor.py notes.mid")
