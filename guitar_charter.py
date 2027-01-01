"""
Stage 3a -- Dedicated Pure-DSP Guitar Charter & Shared 5-Lane Primitives (v5.4.2).

100% deterministic DSP (`numpy`, `scipy`, `librosa`, `pytakt`) with zero neural networks
and zero circular dependencies (does not import `bass_charter` or `guitar_and_bass`).
"""

import math
import os
from typing import Callable
import numpy as np
import soundfile as _sf
if not hasattr(_sf, "SoundFileRuntimeError"):
    _sf.SoundFileRuntimeError = getattr(_sf, "LibsndfileError", RuntimeError)  # type: ignore[attr-defined]
import librosa
from scipy.signal import butter, sosfiltfilt
from pytakt import Pitch, NoteEvent, MetaEvent, EventList, M_TEXT

from charting_rules_and_profiles import (
    DEFAULT_INSTRUMENT_DIAL,
    DEFAULT_VELOCITY,
    EXPERT_CHARTING_RULES,
    FORBIDDEN_GO_3NOTE_CHORDS,
    HARD_LANE_VELOCITY,
    HARD_MIN_FIRST_GEM_SEC,
    TICKS_16TH,
    TICKS_24TH_TRIPLET,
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
    resolve_instrument_dial_params,
)
from fret_keys_qa import evaluate_triad_candidate
from tempo_and_drums import (
    DEFAULT_MIX_WAV,
    load_full_mix_audibility_gate,
    is_onset_audible,
    generate_overdrive_phrases,
)
from difficulty_reducer import (
    reduce_5lane_difficulties,
    compute_cat_sustain_duration,
)
from human_feel_coach import apply_auto_polish_pass, load_cached_audio_2d

# ==========================================
# DEFAULT CONSTANTS & PATHS (RB3 CUSTOMS SPEC)
# ==========================================
DEFAULT_OUTPUT_MID = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes.mid")

CQT_SR = 22050
DRUMS_SR = 44100
HOP_LENGTH = 512
BINS_PER_OCTAVE = 12

TICKS_PER_BEAT = TPQN
TICKS_PER_MEASURE = TICKS_BAR_4_4  # 4 beats * 480 ticks
SECTION_WINDOW_TICKS = 4 * TICKS_BAR_4_4  # 4-measure phrase window (7680 ticks) so banjo & guitar phrases map across all 5 lanes
GRID_24TH = TICKS_24TH_TRIPLET     # 1/24th-note ternary shuffle subdivision (80 ticks)
GRID_16TH = TICKS_16TH             # 16th-note binary quantization grid (120 ticks)
GRID_12TH = TICKS_TRIPLET_16TH     # 1/12th-note ternary shuffle triplet grid (160 ticks)
GRID_8TH = TICKS_8TH               # 8th-note grid (240 ticks)
GRID_4TH = TICKS_QUARTER           # Quarter-note grid (480 ticks)
GRID_HALF = TICKS_HALF             # Half-note grid (960 ticks)
TAP_GATE_TICKS = TICKS_32ND        # 32nd-note tap gem (between 30 and 120 ticks)
FIRST_GEM_MIN_SEC = round(HARD_MIN_FIRST_GEM_SEC + 0.10, 2)  # No playable gems before 2.50s (+0.10s quantization margin)
NOTE_VELOCITY = 100
FREEFORM_LANE_VELOCITY = HARD_LANE_VELOCITY  # v=45 (41..50) so Trill (127) and Strum (126) apply to Expert & Hard

EXPERT_PITCHES = [Pitch(96), Pitch(97), Pitch(98), Pitch(99), Pitch(100)]
PITCH_FORCE_HOPO = Pitch(101)
PITCH_FORCE_STRUM = Pitch(102)
PITCH_SOLO = Pitch(103)
PITCH_OVERDRIVE = Pitch(116)
PITCH_STRUM_LANE = Pitch(126)
PITCH_TRILL_LANE = Pitch(127)


def map_pitch_to_fretboard_anim(pitches: list[int] | tuple[int, ...], is_bass: bool = False) -> int:
    """
    Map detected MIDI pitch(es) onto the RB3 Left-Hand Fretboard Animation range
    (`MIDI 40..59`, `E1..B2` representing Frets 1..12+).
    """
    if not pitches:
        return 44
    p_low = float(min(int(p) for p in pitches))
    if is_bass:
        norm = (p_low - 28.0) / 30.0
    else:
        norm = (p_low - 40.0) / 36.0
    return int(np.clip(round(40.0 + norm * 19.0), 40, 59))


def generate_fretboard_anim_and_handmaps(
    resolved_events: list[dict],
    max_tick: int,
    tk: int,
    ch: int,
    is_bass: bool = False,
) -> list:
    """
    Emit RB3 Left-Hand Fretboard Animation notes (`MIDI 40..59`) for each event
    plus `[map HandMap_Default]` (and `[map StrumMap_Default]` on Bass) after bar 3 (`>= 5760` ticks).
    """
    out: list = []
    if not resolved_events:
        return out

    first_ev_t = int(resolved_events[0]["tick"])
    min_map_tick = 3 * TICKS_PER_MEASURE  # 5760 ticks (after bar 3)
    if max_tick <= 0 or max_tick > min_map_tick:
        map_tick = max(min_map_tick, first_ev_t)
        if max_tick > min_map_tick and map_tick >= max_tick:
            map_tick = min_map_tick
        out.append(MetaEvent(t=int(map_tick), mtype=M_TEXT, value="[map HandMap_Default]", tk=tk))
        if is_bass:
            out.append(MetaEvent(t=int(map_tick), mtype=M_TEXT, value="[map StrumMap_Default]", tk=tk))

    n_res = len(resolved_events)
    for idx_r, rev in enumerate(resolved_events):
        t_ev = int(rev["tick"])
        if max_tick > 0 and t_ev >= max_tick:
            continue
        p_list = rev.get("pitches") or [40 if is_bass else 52]
        anim_n = map_pitch_to_fretboard_anim(p_list, is_bass=is_bass)
        base_L = max(30, int(rev.get("L", TAP_GATE_TICKS)))
        if idx_r + 1 < n_res:
            dt_nxt = int(resolved_events[idx_r + 1]["tick"]) - t_ev
            anim_L = max(30, min(base_L, max(30, dt_nxt - 15)))
            if anim_L >= dt_nxt and dt_nxt > 1:
                anim_L = max(1, dt_nxt - 1)
        else:
            anim_L = base_L
        if max_tick > 0 and (t_ev + anim_L) > max_tick:
            anim_L = max(1, max_tick - t_ev)
        out.append(
            NoteEvent(
                t=t_ev,
                n=Pitch(anim_n),
                L=int(anim_L),
                v=96,
                tk=tk,
                ch=ch,
            )
        )
    return out


def generate_5lane_trill_and_tremolo_lanes(
    resolved_events: list[dict],
    max_tick: int,
    tk: int,
    ch: int,
    allow_tremolo: bool = True,
    vel: int = FREEFORM_LANE_VELOCITY,
) -> tuple[list[NoteEvent], int, int]:
    """
    Emit RB3 Free-Form Tremolo/Strum (`MIDI 126`) and Trill (`MIDI 127`) lanes with velocity `45`:
      - `MIDI 126` (Tremolo): >= 7 consecutive fast (`dt <= 120` ticks) hits on identical lane(s),
        ending strictly BEFORE the final note (`last_note_tick - 15`) so exiting never drops combo.
      - `MIDI 127` (Trill): >= 7 consecutive fast (`dt <= 120`, or `dt <= 160` if `is_trill`) single-note
        hits alternating strictly between 2 distinct lanes (`A <-> B`), extending to `last_note_tick + 15`.
    """
    lane_events: list[NoteEvent] = []
    trill_count = 0
    strum_count = 0
    n_ev = len(resolved_events)
    if n_ev < 7:
        return lane_events, 0, 0

    occupied_ranges: list[tuple[int, int]] = []

    # 1. Trill Lanes (MIDI 127): strict 2-lane single-note alternation
    i = 0
    while i < n_ev - 1:
        if len(resolved_events[i]["lanes"]) != 1:
            i += 1
            continue
        lane_a = int(resolved_events[i]["lanes"][0])
        j = i + 1
        if len(resolved_events[j]["lanes"]) != 1:
            i += 1
            continue
        lane_b = int(resolved_events[j]["lanes"][0])
        dt0 = int(resolved_events[j]["tick"]) - int(resolved_events[i]["tick"])
        max_dt0 = GRID_12TH if (resolved_events[i].get("is_trill") and resolved_events[j].get("is_trill")) else GRID_16TH
        if lane_a == lane_b or dt0 <= 0 or dt0 > max_dt0:
            i += 1
            continue
        j += 1
        while j < n_ev:
            if len(resolved_events[j]["lanes"]) != 1:
                break
            dt_step = int(resolved_events[j]["tick"]) - int(resolved_events[j - 1]["tick"])
            max_dt_s = GRID_12TH if (resolved_events[j].get("is_trill") and resolved_events[j - 1].get("is_trill")) else GRID_16TH
            expected_lane = lane_a if ((j - i) % 2 == 0) else lane_b
            if dt_step <= 0 or dt_step > max_dt_s or int(resolved_events[j]["lanes"][0]) != expected_lane:
                break
            j += 1
        run_len = j - i
        if run_len >= 7:
            t_first = int(resolved_events[i]["tick"])
            t_last = int(resolved_events[j - 1]["tick"])
            t_end = t_last + 15
            if max_tick > 0:
                t_end = min(int(max_tick), t_end)
            if t_end - t_first >= GRID_4TH:
                lane_events.append(
                    NoteEvent(
                        t=t_first,
                        n=PITCH_TRILL_LANE,
                        L=int(t_end - t_first),
                        v=int(vel),
                        tk=tk,
                        ch=ch,
                    )
                )
                occupied_ranges.append((t_first, t_end))
                trill_count += 1
            i = j
        else:
            i += 1

    # 2. Tremolo / Strum Lanes (MIDI 126): rapid repeated hits on identical lane(s)
    if allow_tremolo:
        i = 0
        while i < n_ev - 1:
            target_lanes = list(resolved_events[i]["lanes"])
            j = i + 1
            while j < n_ev:
                dt_step = int(resolved_events[j]["tick"]) - int(resolved_events[j - 1]["tick"])
                if dt_step <= 0 or dt_step > GRID_16TH or list(resolved_events[j]["lanes"]) != target_lanes:
                    break
                j += 1
            run_len = j - i
            if run_len >= 7:
                t_first = int(resolved_events[i]["tick"])
                t_last = int(resolved_events[j - 1]["tick"])
                t_end = t_last - 15
                if max_tick > 0:
                    t_end = min(int(max_tick) - 15, t_end)
                overlaps_trill = any(not (t_end <= r0 or t_first >= r1) for r0, r1 in occupied_ranges)
                if not overlaps_trill and (t_end - t_first) >= GRID_8TH:
                    lane_events.append(
                        NoteEvent(
                            t=t_first,
                            n=PITCH_STRUM_LANE,
                            L=int(t_end - t_first),
                            v=int(vel),
                            tk=tk,
                            ch=ch,
                        )
                    )
                    strum_count += 1
                i = j
            else:
                i += 1

    return lane_events, trill_count, strum_count


def generate_5lane_solo_markers(
    resolved_events: list[dict],
    max_tick: int,
    tk: int,
    ch: int,
    solo_pitch: Pitch = PITCH_SOLO,
) -> tuple[list[NoteEvent], int]:
    """
    Emit Solo markers (`MIDI 103`), terminating any solo near the end of the song at least
    2 measures (`3840` ticks) prior to `max_tick` so the solo bonus banner has time to display.
    """
    if not resolved_events:
        return [], 0

    safe_end_cap = (int(max_tick) - 2 * TICKS_PER_MEASURE) if int(max_tick) > 2 * TICKS_PER_MEASURE else int(max_tick)
    spans: list[tuple[int, int, bool]] = []

    # 1. Explicit `is_solo=True` spans
    explicit_evs = [ev for ev in resolved_events if bool(ev.get("is_solo", False))]
    if explicit_evs:
        cur_s = int(explicit_evs[0]["tick"])
        cur_e = cur_s + max(TAP_GATE_TICKS, int(explicit_evs[0].get("L", TAP_GATE_TICKS)))
        for ev in explicit_evs[1:]:
            t_ev = int(ev["tick"])
            e_ev = t_ev + max(TAP_GATE_TICKS, int(ev.get("L", TAP_GATE_TICKS)))
            if t_ev - cur_e <= 2 * TICKS_PER_MEASURE:
                cur_e = max(cur_e, e_ev)
            else:
                spans.append((cur_s, cur_e, True))
                cur_s, cur_e = t_ev, e_ev
        spans.append((cur_s, cur_e, True))

    # 2. High-density lead solo measures (>= 4 consecutive bars with >= 10 onsets/bar and >= 80% single notes)
    by_bar: dict[int, list[dict]] = {}
    for ev in resolved_events:
        by_bar.setdefault(int(ev["tick"]) // TICKS_PER_MEASURE, []).append(ev)

    qualifying_bars = sorted(
        b_idx
        for b_idx, b_evs in by_bar.items()
        if len(b_evs) >= 10 and (sum(1 for e in b_evs if len(e["lanes"]) == 1) / float(len(b_evs))) >= 0.80
    )
    if qualifying_bars:
        run_b = [qualifying_bars[0]]
        for b_idx in qualifying_bars[1:]:
            if b_idx <= run_b[-1] + 1:
                run_b.append(b_idx)
            else:
                if len(run_b) >= 4:
                    first_ev = by_bar[run_b[0]][0]
                    last_ev = by_bar[run_b[-1]][-1]
                    spans.append(
                        (
                            int(first_ev["tick"]),
                            int(last_ev["tick"]) + max(TAP_GATE_TICKS, int(last_ev.get("L", TAP_GATE_TICKS))),
                            False,
                        )
                    )
                run_b = [b_idx]
        if len(run_b) >= 4:
            first_ev = by_bar[run_b[0]][0]
            last_ev = by_bar[run_b[-1]][-1]
            spans.append(
                (
                    int(first_ev["tick"]),
                    int(last_ev["tick"]) + max(TAP_GATE_TICKS, int(last_ev.get("L", TAP_GATE_TICKS))),
                    False,
                )
            )

    if not spans:
        return [], 0

    spans.sort(key=lambda x: (x[0], x[1]))
    merged_spans: list[tuple[int, int, bool]] = [spans[0]]
    for s0, s1, is_exp in spans[1:]:
        p0, p1, p_exp = merged_spans[-1]
        if s0 <= p1 + TICKS_PER_MEASURE:
            merged_spans[-1] = (p0, max(p1, s1), p_exp or is_exp)
        else:
            merged_spans.append((s0, s1, is_exp))

    solo_notes: list[NoteEvent] = []
    for s0, s1, is_exp in merged_spans:
        clamped_end = min(int(s1), int(safe_end_cap)) if int(max_tick) > 0 else int(s1)
        min_len = GRID_4TH if is_exp else TICKS_PER_MEASURE
        if clamped_end - int(s0) >= min_len:
            solo_notes.append(
                NoteEvent(
                    t=int(s0),
                    n=solo_pitch,
                    L=int(clamped_end - int(s0)),
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )
    return solo_notes, len(solo_notes)


def bandpass_filter(y: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    """Apply 4th-order zero-phase Butterworth bandpass filter with Nyquist & short-buffer guards."""
    if y is None or len(y) <= 27:
        return np.asarray(y, dtype=np.float32) if y is not None else np.zeros(0, dtype=np.float32)
    nyq_limit = 0.485 * float(sr)
    safe_lo = max(1.0, min(float(low_hz), nyq_limit * 0.90))
    safe_hi = max(safe_lo + 10.0, min(float(high_hz), nyq_limit))
    sos = butter(4, [safe_lo, safe_hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def highpass_filter(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Apply 4th-order zero-phase Butterworth highpass filter with Nyquist & short-buffer guards."""
    if y is None or len(y) <= 27:
        return np.asarray(y, dtype=np.float32) if y is not None else np.zeros(0, dtype=np.float32)
    nyq_limit = 0.485 * float(sr)
    safe_cutoff = max(1.0, min(float(cutoff_hz), nyq_limit))
    sos = butter(4, safe_cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def get_tempo_sustain_params(global_bpm: float) -> tuple[int, int]:
    """
    Compute tempo-scaled (min_sustain_ticks, sustain_gap_ticks) per RB3 Customs rules
    (`EXPERT_CHARTING_RULES["GUITAR"]`):
      - 40–70 BPM:    min_sustain = 240 (1/8 note),  sustain_gap = 60  (1/32 note)
      - 71–99.9 BPM:  min_sustain = 240 (1/8 note),  sustain_gap = 120 (1/16 note)
      - 100–160 BPM:  min_sustain = 360 (3/16 note), sustain_gap = 120 (1/16 note)
      - 161–300 BPM:  min_sustain = 600 (5/16 note), sustain_gap = 240 (1/8 note)
    """
    gap_t = get_guitar_sustain_gap_ticks(global_bpm, difficulty="EXPERT", instrument="GUITAR")
    if float(global_bpm) < 100.0:
        min_s = TICKS_8TH
    elif float(global_bpm) <= 160.0:
        min_s = TICKS_DOTTED_8TH
    else:
        min_s = get_guitar_sustain_min_ticks(global_bpm, instrument="GUITAR")
    return int(min_s), int(gap_t)


def sanitize_guitar_chord_lanes(
    lanes: list[int] | tuple[int, ...],
    is_bass: bool = False,
) -> list[int]:
    """
    Enforce `EXPERT_CHARTING_RULES["GUITAR"]` / `["BASS"]` chord legality invariants:
      - Clamp all lanes into `0..4`, deduplicate, and sort ascending.
      - Never allow 4-note or 5-note chords.
      - On `PART GUITAR`, when `forbid_go_3note_chords` is True, strictly ban `G-R-O` `(0,1,4)`,
        `G-Y-O` `(0,2,4)`, and `G-B-O` `(0,3,4)`, mapping them to legal 3-note voicings
        (`(0,1,3)`, `(0,2,3)`, `(1,3,4)`).
      - On `PART BASS`, cap chord size at `max_chord_notes` (`2`) and avoid `1-5` `(0,4)` spans.
    """
    uniq = sorted({int(np.clip(int(x), 0, 4)) for x in lanes})
    if not uniq:
        return [0]
    if is_bass:
        max_n = int(EXPERT_CHARTING_RULES["BASS"].get("max_chord_notes", 2))
        if len(uniq) > max_n:
            uniq = uniq[:max_n]
        if uniq == [0, 4]:
            return [0, 3]
        return uniq

    max_g = int(EXPERT_CHARTING_RULES["GUITAR"].get("max_chord_notes", 3))
    if len(uniq) > max_g:
        uniq = [uniq[0], uniq[1], uniq[-1]]
    if len(uniq) == 3 and bool(EXPERT_CHARTING_RULES["GUITAR"].get("forbid_go_3note_chords", True)):
        tup = (uniq[0], uniq[1], uniq[2])
        if tup in FORBIDDEN_GO_3NOTE_CHORDS:
            if tup == (0, 1, 4):
                return [0, 1, 3]
            if tup == (0, 2, 4):
                return [0, 2, 3]
            return [1, 3, 4]
    return uniq


def apply_discrete_pitch_bend_leading_16ths(
    events: list[dict],
    pre_resolved_lanes: list[list[int]],
    min_first_gem_tick: int = 0,
) -> tuple[list[dict], list[list[int]]]:
    """
    Enforce `EXPERT_CHARTING_RULES["GUITAR"]["pitch_bend_leading_16th"]`:
      When an event carries discrete pitch-bend metadata (`is_pitch_bend=True` or
      `bend_semitones >= 1`) on a single-note target fret `lane > 0` with unoccupied
      16th-note lead-in clearance (`t_cur - 120`), insert a leading 16th note 1 fret
      lower (`lane - 1`) at `t_cur - 120` and mark the target bent note with
      `_force_bend_hopo = True` so it receives Forced HOPO (`MIDI 101`).
    """
    if not bool(EXPERT_CHARTING_RULES["GUITAR"].get("pitch_bend_leading_16th", True)):
        return events, pre_resolved_lanes
    if not events or len(events) != len(pre_resolved_lanes):
        return events, pre_resolved_lanes

    min_lead_t = max(0, int(min_first_gem_tick))
    out_evs: list[dict] = []
    out_lanes: list[list[int]] = []
    for idx, (ev, lanes) in enumerate(zip(events, pre_resolved_lanes)):
        is_bend = bool(ev.get("is_pitch_bend", False)) or int(ev.get("bend_semitones", 0)) >= 1
        t_cur = int(ev["tick"])
        if is_bend and len(lanes) == 1 and int(lanes[0]) > 0 and (t_cur - GRID_16TH) >= min_lead_t:
            t_lead = t_cur - GRID_16TH
            prev_end = -999999
            if out_evs:
                prev_t = int(out_evs[-1]["tick"])
                prev_end = prev_t + max(TAP_GATE_TICKS, int(out_evs[-1].get("raw_dur", TAP_GATE_TICKS)))
            if not out_evs or (int(out_evs[-1]["tick"]) <= t_lead - GRID_16TH and prev_end <= t_lead):
                base_p = min(int(p) for p in ev.get("pitches", [60]))
                bend_st = max(1, int(ev.get("bend_semitones", 1)))
                lead_p = max(24, base_p - bend_st)
                lead_ev = dict(
                    ev,
                    tick=int(t_lead),
                    pitches=[lead_p],
                    _orig_pitches=[lead_p],
                    raw_dur=int(TAP_GATE_TICKS),
                    is_pitch_bend=False,
                    bend_semitones=0,
                    _is_bend_lead_16th=True,
                )
                out_evs.append(lead_ev)
                out_lanes.append([int(lanes[0]) - 1])
                ev_target = dict(ev, _force_bend_hopo=True)
                out_evs.append(ev_target)
                out_lanes.append(list(lanes))
                continue
        out_evs.append(ev)
        out_lanes.append(list(lanes))
    return out_evs, out_lanes


def _detect_discrete_cqt_string_bend(
    cqt_mag: np.ndarray,
    b0: int,
    f_on: int,
    f_end: int,
) -> tuple[bool, int]:
    """
    Detect discrete audible string bends on single-note sustains (`>= 6` frames where the
    dominant CQT bin glides monotonically upward by `1..2` semitones after the attack frame).
    Returns `(is_pitch_bend, bend_semitones)`.
    """
    n_bins, n_frames = cqt_mag.shape
    f_start = max(0, int(f_on))
    f_stop = min(n_frames, int(f_end) + 1)
    if (f_stop - f_start) < 6 or b0 < 0 or (b0 + 1) >= n_bins:
        return False, 0

    lo_b = max(0, b0 - 1)
    hi_b = min(n_bins, b0 + 3)
    base_rel = b0 - lo_b
    sub = cqt_mag[lo_b:hi_b, f_start:f_stop]
    if sub.size == 0:
        return False, 0

    m0 = float(sub[base_rel, 0])
    if m0 <= 1e-6 or int(np.argmax(sub[:, 0])) != base_rel:
        return False, 0

    act_offsets: list[int] = [0]
    bent_ratios: list[float] = []
    for k in range(1, sub.shape[1]):
        col = sub[:, k]
        pk_idx = int(np.argmax(col))
        pk_val = float(col[pk_idx])
        if pk_val < 0.25 * m0:
            break
        rel_st = pk_idx - base_rel
        act_offsets.append(rel_st)
        if rel_st in (1, 2):
            bent_ratios.append(pk_val / max(float(col[base_rel]), 1e-9))

    if len(act_offsets) < 6:
        return False, 0
    if any(act_offsets[k] < act_offsets[k - 1] for k in range(1, len(act_offsets))):
        return False, 0
    peak_st = int(act_offsets[-1])
    if peak_st not in (1, 2):
        return False, 0
    if sum(1 for st in act_offsets if st >= 1) < 2:
        return False, 0
    min_bend_ratio = 2.0 if peak_st == 1 else 1.65
    if not bent_ratios or max(bent_ratios) < min_bend_ratio:
        return False, 0
    return True, peak_st


def enforce_chord_alignment_and_zero_overlaps(
    note_events: list,
    global_bpm: float = 120.0,
    tick_to_bpm_fn=None,
) -> list:
    """
    Enforce `EXPERT_CHARTING_RULES["GUITAR"]` / `["BASS"]` MIDI note geometry across EMHX:
      - `require_identical_chord_start_end_ticks`: All playable gems (and Forced HOPO / Strum
        markers) sharing an onset tick `t` within the same difficulty band MUST have identical
        start and end ticks (`L = min(L)` across the chord slice).
      - `allow_overlapping_gems == False`: Zero overlapping notes within any difficulty band,
        zero `< 30t` onset collisions, and zero `(120, 240]t` dead-zone sustain stubs via
        `compute_cat_sustain_duration`.
    """
    diff_bands = (
        (96, 102, "Expert"),
        (84, 90, "Hard"),
        (72, 78, "Medium"),
        (60, 66, "Easy"),
    )
    dropped_objs: set[int] = set()
    for lo_p, hi_p, diff_name in diff_bands:
        by_tick: dict[int, list] = {}
        for ev in note_events:
            if isinstance(ev, NoteEvent) and lo_p <= int(ev.n) <= hi_p:
                by_tick.setdefault(int(ev.t), []).append(ev)
        if not by_tick:
            continue
        sorted_ticks_raw = sorted(by_tick.keys())
        kept_ticks: list[int] = []
        for t_cand in sorted_ticks_raw:
            if kept_ticks and (t_cand - kept_ticks[-1]) < 30:
                for e_drop in by_tick[t_cand]:
                    dropped_objs.add(id(e_drop))
                continue
            kept_ticks.append(t_cand)
        for idx_t, t_cur in enumerate(kept_ticks):
            grp = by_tick[t_cur]
            shared_L = min(max(30, int(e.L)) for e in grp)
            dt_next = (kept_ticks[idx_t + 1] - t_cur) if (idx_t + 1 < len(kept_ticks)) else None
            if shared_L > 120:
                eff_bpm = float(global_bpm if global_bpm and global_bpm > 0 else 120.0)
                if tick_to_bpm_fn is not None:
                    try:
                        b0 = float(tick_to_bpm_fn(int(t_cur)))
                        b1 = (
                            float(tick_to_bpm_fn(max(int(t_cur), int(t_cur + dt_next - GRID_16TH))))
                            if dt_next is not None
                            else b0
                        )
                        eff_bpm = max(b0, b1)
                    except Exception:
                        pass
                shared_L, _, _ = compute_cat_sustain_duration(
                    raw_dur=shared_L,
                    dt_to_next=dt_next,
                    local_bpm=eff_bpm,
                    difficulty=diff_name,
                )
            elif dt_next is not None and shared_L >= dt_next:
                shared_L = max(30, min(120, dt_next - 15))
            for e in grp:
                e.L = int(shared_L)
    if dropped_objs:
        note_events[:] = [ev for ev in note_events if id(ev) not in dropped_objs]
    return note_events


def harmonic_sieve(mag_slice: np.ndarray) -> np.ndarray:
    """
    Suppress harmonic overtones in a 12-bins-per-octave CQT magnitude vector:
      - Subtract 0.55x fundamental energy at +12 semitones (2nd harmonic / octave)
      - Subtract 0.40x fundamental energy at +19 semitones (3rd harmonic / octave + fifth)
    """
    sieved = mag_slice.copy()
    n_bins = len(sieved)
    if n_bins > 12:
        sieved[12:] -= 0.55 * mag_slice[:-12]
    if n_bins > 19:
        sieved[19:] -= 0.40 * mag_slice[:-19]
    return np.maximum(sieved, 0.0)


def measure_rms_attack_and_release(
    rms: np.ndarray,
    start_frame: int,
    limit_frame: int,
    sustain_floor: float | None = None,
) -> tuple[float, int]:
    """
    Measure peak attack RMS and note release frame between consecutive onsets
    using the RMS envelope (releasing when energy drops below 30% of peak attack
    or an optional local `sustain_floor`).
    """
    if limit_frame <= start_frame + 1:
        f_idx = min(start_frame, len(rms) - 1)
        return float(rms[f_idx]), min(start_frame + 1, len(rms) - 1)

    seg = rms[start_frame:limit_frame]
    attack_window = min(len(seg), 5)
    peak_rel = int(np.argmax(seg[:attack_window]))
    peak_rms = float(seg[peak_rel])

    if peak_rms <= 1e-8:
        return 0.0, min(start_frame + 1, len(rms) - 1)

    threshold = 0.30 * peak_rms
    if sustain_floor is not None:
        threshold = max(threshold, float(sustain_floor))
    post_attack = seg[peak_rel + 1 :]
    below_idx = np.where(post_attack < threshold)[0]

    if below_idx.size > 0:
        release_frame = start_frame + peak_rel + 1 + int(below_idx[0])
    else:
        release_frame = limit_frame

    return peak_rms, release_frame


# ==========================================
# v5.4.1 PURE-DSP CQT HYGIENE & ERGONOMIC 5-FRET RULE ENGINE (ZERO NEURAL NETWORKS)
# ==========================================


def clamp_guitar_frequency_window(
    notes: list[dict],
    midi_min: int = 36,
    midi_max: int = 88,
) -> tuple[list[dict], int]:
    """
    Section 1.1 — Frequency Window Clamping:
      Restrict guitar pitch extraction strictly to MIDI notes 36 (C2 ~ 65.4 Hz) through
      88 (E6 ~ 1318.5 Hz), discarding out-of-bounds overtone or sub-bass artifacts.
    """
    kept: list[dict] = []
    clamped = 0
    for n in notes:
        p = int(n["pitch"])
        if midi_min <= p <= midi_max:
            kept.append(dict(n))
        else:
            clamped += 1
    return kept, clamped


def prune_simultaneous_harmonic_ghosts(
    notes: list[dict],
    window_sec: float = 0.050,
    max_amp_ratio: float = 0.50,
) -> tuple[list[dict], int]:
    """
    Section 1.2 — Simultaneous Harmonic Ghost Pruning:
      If a predicted note starts within +/- 50 ms of a lower note located exactly 12, 19,
      or 24 semitones below it (2nd, 3rd, or 4th harmonic) and has amplitude/confidence
      <= 0.5x the lower fundamental note, delete the upper harmonic ghost.
    """
    if len(notes) < 2:
        return [dict(n) for n in notes], 0

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda d: (int(d["pitch"]), float(d["start_sec"])),
    )
    kept_by_pitch: dict[int, list[dict]] = {}
    kept_all: list[dict] = []
    pruned = 0

    for cand in ordered:
        u_p = int(cand["pitch"])
        u_s = float(cand["start_sec"])
        u_a = float(cand.get("amp", cand.get("confidence", 1.0)))
        is_ghost = False
        for iv in (12, 19, 24):
            low_list = kept_by_pitch.get(u_p - iv)
            if not low_list:
                continue
            for low_n in low_list:
                l_s = float(low_n["start_sec"])
                if abs(u_s - l_s) <= float(window_sec) + 1e-9:
                    l_a = float(low_n.get("amp", low_n.get("confidence", 1.0)))
                    if u_a <= float(max_amp_ratio) * l_a + 1e-9:
                        is_ghost = True
                        break
            if is_ghost:
                break
        if is_ghost:
            pruned += 1
        else:
            kept_by_pitch.setdefault(u_p, []).append(cand)
            kept_all.append(cand)

    kept_all.sort(key=lambda d: (float(d["start_sec"]), int(d["pitch"])))
    return kept_all, pruned


def prune_decay_tail_harmonic_ghosts(
    notes: list[dict],
    min_delay_sec: float = 0.100,
    end_tol_sec: float = 0.030,
    max_amp_ratio: float = 0.70,
) -> tuple[list[dict], int]:
    """
    Section 1.3 — Decay-Tail Harmonic Ghost Pruning:
      If a predicted note at +12, +19, or +24 semitones above an active lower note initiates
      >= 100 ms after the lower note's onset, has amplitude/confidence <= 0.7x the lower note,
      and terminates within +/- 30 ms of the lower note's offset, delete the upper note as a
      string-decay overtone. High octave notes that outlive the lower note are preserved.
    """
    if len(notes) < 2:
        return [dict(n) for n in notes], 0

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda d: (int(d["pitch"]), float(d["start_sec"])),
    )
    kept_by_pitch: dict[int, list[dict]] = {}
    kept_all: list[dict] = []
    pruned = 0

    for cand in ordered:
        u_p = int(cand["pitch"])
        u_s = float(cand["start_sec"])
        u_e = float(cand["end_sec"])
        u_a = float(cand.get("amp", cand.get("confidence", 1.0)))
        is_decay_ghost = False
        for iv in (12, 19, 24):
            low_list = kept_by_pitch.get(u_p - iv)
            if not low_list:
                continue
            for low_n in low_list:
                l_s = float(low_n["start_sec"])
                l_e = float(low_n["end_sec"])
                l_a = float(low_n.get("amp", low_n.get("confidence", 1.0)))
                # Active lower note, initiates >= 100 ms after l_s, amp <= 0.7x, ends within +/- 30 ms of l_e
                if (
                    (u_s - l_s) >= float(min_delay_sec) - 1e-9
                    and u_s < l_e + float(end_tol_sec)
                    and u_a <= float(max_amp_ratio) * l_a + 1e-9
                    and abs(u_e - l_e) <= float(end_tol_sec) + 1e-9
                ):
                    is_decay_ghost = True
                    break
            if is_decay_ghost:
                break
        if is_decay_ghost:
            pruned += 1
        else:
            kept_by_pitch.setdefault(u_p, []).append(cand)
            kept_all.append(cand)

    kept_all.sort(key=lambda d: (float(d["start_sec"]), int(d["pitch"])))
    return kept_all, pruned


def _compute_section_flux_medians(
    onset_env: np.ndarray | None,
    sr: int,
    hop_length: int,
    section_bounds_sec: list[tuple[float, float]] | None = None,
) -> tuple[list[tuple[float, float, float]], float]:
    """Compute per-section median spectral flux onset strength for pick-attack transient checks."""
    if onset_env is None or len(onset_env) == 0:
        return [], 1.0

    pos_all = onset_env[onset_env > 1e-6]
    global_med = float(np.median(pos_all)) if pos_all.size > 0 else float(np.median(onset_env))
    global_med = max(global_med, 1e-6)

    total_dur = float(librosa.frames_to_time(len(onset_env), sr=sr, hop_length=hop_length))
    bounds = section_bounds_sec
    if not bounds:
        bounds = [(t0, min(total_dur + 1.0, t0 + 8.0)) for t0 in np.arange(0.0, max(total_dur, 0.1), 8.0)]

    sec_medians: list[tuple[float, float, float]] = []
    for s0, s1 in bounds:
        f0 = int(np.clip(librosa.time_to_frames(s0, sr=sr, hop_length=hop_length), 0, len(onset_env) - 1))
        f1 = max(f0 + 1, int(np.clip(librosa.time_to_frames(s1, sr=sr, hop_length=hop_length), 0, len(onset_env))))
        seg = onset_env[f0:f1]
        pos_seg = seg[seg > 1e-6]
        med_v = float(np.median(pos_seg)) if pos_seg.size >= 4 else global_med
        sec_medians.append((float(s0), float(s1), max(med_v, 1e-6)))
    return sec_medians, global_med


def _lookup_flux_peak_and_section_median(
    t_sec: float,
    onset_env: np.ndarray | None,
    sr: int,
    hop_length: int,
    sec_medians: list[tuple[float, float, float]],
    global_med: float,
    note_dict: dict | None = None,
) -> tuple[float, float]:
    """Return `(local_flux_peak, section_median_flux)` around `t_sec`."""
    if note_dict is not None and "onset_flux" in note_dict:
        pk = float(note_dict["onset_flux"])
        med = float(note_dict.get("section_median_flux", global_med))
        return pk, max(med, 1e-6)

    if onset_env is None or len(onset_env) == 0:
        return global_med, global_med

    f_on = int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=hop_length), 0, len(onset_env) - 1))
    w0 = max(0, f_on - 1)
    w1 = min(len(onset_env), f_on + 2)
    pk = float(np.max(onset_env[w0:w1]))

    sec_med = global_med
    for s0, s1, m_val in sec_medians:
        if s0 <= t_sec < s1:
            sec_med = m_val
            break
    return pk, sec_med


def mask_vocal_guitar_bleed(
    notes: list[dict],
    y_vocals: np.ndarray | None = None,
    guitar_onset_env: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    section_bounds_sec: list[tuple[float, float]] | None = None,
    vocal_contour: list[dict] | dict | None = None,
    y_guitar: np.ndarray | None = None,
) -> tuple[list[dict], int]:
    """
    Pure-DSP CQT Hygiene — Vocal-Guitar Bleed Masking:
      In the overlapping 300 Hz to 3000 Hz band (MIDI 60 to 84), cross-check guitar note
      candidates against the isolated vocal stem's active pitch/RMS contour. If a guitar
      candidate coincides with a high-confidence vocal syllable (where vocals dominate the
      300-3000 Hz band) and the guitar stem lacks a distinct pick-attack transient
      (local spectral flux onset peak < section median), suppress the bled note.
    """
    if not notes:
        return [], 0
    if y_vocals is None and vocal_contour is None:
        return [dict(n) for n in notes], 0

    sec_medians, global_med = _compute_section_flux_medians(
        guitar_onset_env, sr=sr, hop_length=hop_length, section_bounds_sec=section_bounds_sec
    )

    voc_rms = None
    gtr_band_rms = None
    voc_high_thresh = 1e9
    voc_cqt = None
    voc_midi_min = 58
    voc_n_bins = 29  # MIDI 58..86 covering 60..84 +/- 2 semitones
    if y_vocals is not None and y_vocals.size > 512 and float(np.max(np.abs(y_vocals))) > 1e-4:
        yv_band = bandpass_filter(y_vocals, sr, 280.0, 3100.0)
        voc_rms = librosa.feature.rms(y=yv_band, hop_length=hop_length)[0]
        if y_guitar is not None and y_guitar.size > 512:
            yg_band = bandpass_filter(y_guitar, sr, 280.0, 3100.0)
            gtr_band_rms = librosa.feature.rms(y=yg_band, hop_length=hop_length)[0]
        pos_v = voc_rms[voc_rms > 1e-4]
        if pos_v.size > 0:
            p90_v = float(np.percentile(pos_v, 90))
            voc_high_thresh = max(0.0045, 0.35 * p90_v)
            if p90_v >= 0.0045:
                try:
                    voc_cqt = np.abs(
                        librosa.cqt(
                            y=librosa.util.normalize(yv_band),
                            sr=sr,
                            hop_length=hop_length,
                            fmin=float(librosa.midi_to_hz(voc_midi_min)),
                            n_bins=voc_n_bins,
                            bins_per_octave=BINS_PER_OCTAVE,
                        )
                    )
                except Exception:
                    voc_cqt = None

    def _coincides_with_high_conf_vocal(t_s: float, t_e: float, pitch_m: int) -> bool:
        if isinstance(vocal_contour, list):
            for seg in vocal_contour:
                vs0 = float(seg.get("start_sec", 0.0))
                vs1 = float(seg.get("end_sec", vs0))
                v_conf = float(seg.get("confidence", seg.get("rms", 1.0)))
                if v_conf < float(seg.get("min_confidence", 0.60)):
                    continue
                if (vs0 - 0.035) <= t_s <= (vs1 + 0.035):
                    vp = seg.get("pitch")
                    if vp is None or abs(int(vp) - pitch_m) <= 2 or abs(abs(int(vp) - pitch_m) - 12) <= 1:
                        return True
            return False

        if isinstance(vocal_contour, dict):
            v_times = np.asarray(vocal_contour.get("times", []), dtype=np.float64)
            v_rms_arr = np.asarray(vocal_contour.get("rms", []), dtype=np.float64)
            v_pitches = vocal_contour.get("pitches")
            v_thr = float(vocal_contour.get("rms_thresh", 0.50))
            if v_times.size > 0 and v_rms_arr.size == v_times.size:
                idx_v = int(np.argmin(np.abs(v_times - t_s)))
                if abs(float(v_times[idx_v]) - t_s) <= 0.06 and float(v_rms_arr[idx_v]) >= v_thr:
                    if v_pitches is None:
                        return True
                    vp_val = float(v_pitches[idx_v])
                    if vp_val > 0 and (abs(vp_val - pitch_m) <= 2.0 or abs(abs(vp_val - pitch_m) - 12.0) <= 1.5):
                        return True
            return False

        if voc_rms is not None and len(voc_rms) > 0:
            f_v = int(np.clip(librosa.time_to_frames(t_s, sr=sr, hop_length=hop_length), 0, len(voc_rms) - 1))
            f_v_end = min(len(voc_rms), max(f_v + 2, int(librosa.time_to_frames(min(t_e, t_s + 0.12), sr=sr, hop_length=hop_length))))
            loc_v_rms = float(np.mean(voc_rms[f_v:f_v_end]))
            if loc_v_rms < voc_high_thresh:
                return False
            if gtr_band_rms is not None and len(gtr_band_rms) > f_v:
                fg1 = min(len(gtr_band_rms), max(f_v + 2, f_v_end))
                loc_g_rms = float(np.mean(gtr_band_rms[f_v:fg1]))
                if loc_v_rms < 1.50 * max(loc_g_rms, 1e-7):
                    return False
            if voc_cqt is not None and voc_cqt.shape[1] > f_v:
                fc1 = min(voc_cqt.shape[1], f_v + 3)
                v_slice = np.mean(voc_cqt[:, f_v:fc1], axis=1)
                v_pk = float(np.max(v_slice))
                if v_pk <= 1e-6:
                    return False
                b_cand = pitch_m - voc_midi_min
                b_lo = max(0, b_cand - 1)
                b_hi = min(voc_n_bins, b_cand + 2)
                if b_lo < b_hi and float(np.max(v_slice[b_lo:b_hi])) >= 0.48 * v_pk:
                    return True
                return False
            return True
        return False

    # Compute peak-relative 35th-percentile onset flux across detected notes so soft vocal bleed
    # on `onset_detect` peaks is compared against real guitar pick strengths (not raw background floor).
    note_flux_vals: list[float] = []
    for n in notes:
        fp, _sm = _lookup_flux_peak_and_section_median(
            float(n["start_sec"]), guitar_onset_env, sr, hop_length, sec_medians, global_med, note_dict=n
        )
        if np.isfinite(fp) and fp > 0.0:
            note_flux_vals.append(float(fp))
    note_flux_p35 = float(np.percentile(note_flux_vals, 35)) if len(note_flux_vals) >= 6 else 0.0

    kept: list[dict] = []
    pruned = 0
    for n in notes:
        p = int(n["pitch"])
        t_s = float(n["start_sec"])
        t_e = float(n["end_sec"])
        is_skank_protected = bool(
            n.get("is_backbeat_skank", False)
            and (
                bool(n.get("has_polyphonic_chord", False))
                or float(n.get("fresh_transient_ratio", 0.0)) >= 1.25
            )
        )
        if 60 <= p <= 84 and not is_skank_protected:
            flux_pk, sec_med = _lookup_flux_peak_and_section_median(
                t_s, guitar_onset_env, sr, hop_length, sec_medians, global_med, note_dict=n
            )
            soft_bleed_thresh = max(sec_med, note_flux_p35)
            if flux_pk < soft_bleed_thresh and _coincides_with_high_conf_vocal(t_s, t_e, p):
                pruned += 1
                continue
        kept.append(dict(n))

    return kept, pruned


def enforce_polyphony_and_min_duration(
    notes: list[dict],
    guitar_onset_env: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    section_bounds_sec: list[tuple[float, float]] | None = None,
    min_dur_sec: float = 0.128,
    coalesce_sec: float = 0.030,
    max_polyphony: int = 2,
) -> tuple[list[dict], dict]:
    """
    Pure-DSP CQT Candidate Polyphony Cap & Minimum Note Duration Filter:
      - Filter short non-transient CQT contour noise below `min_dur_sec`.
      - Coalesce simultaneous chord notes within `coalesce_sec` (30 ms).
      - Cap simultaneous note starts to `max_polyphony` (default 2-note dyads on PART GUITAR).
    """
    if not notes:
        return [], {"short_pruned": 0, "coalesced_clusters": 0, "polyphony_capped": 0}

    eff_min_dur = 0.1275 if abs(float(min_dur_sec) - 0.128) <= 5e-4 else float(min_dur_sec)
    sec_medians, global_med = _compute_section_flux_medians(
        guitar_onset_env, sr=sr, hop_length=hop_length, section_bounds_sec=section_bounds_sec
    )

    dur_filtered: list[dict] = []
    short_pruned = 0
    for n in notes:
        t_s = float(n["start_sec"])
        t_e = float(n["end_sec"])
        dur = t_e - t_s
        is_trans = bool(n.get("is_transient", False))
        if not is_trans and guitar_onset_env is not None and dur >= 0.058:
            flux_pk, sec_med = _lookup_flux_peak_and_section_median(
                t_s, guitar_onset_env, sr, hop_length, sec_medians, global_med, note_dict=n
            )
            if flux_pk >= 1.85 * sec_med:
                is_trans = True
        if dur < eff_min_dur and not is_trans:
            short_pruned += 1
            continue
        dur_filtered.append(dict(n))

    if not dur_filtered:
        return [], {"short_pruned": short_pruned, "coalesced_clusters": 0, "polyphony_capped": 0}

    dur_filtered.sort(key=lambda d: (float(d["start_sec"]), int(d["pitch"])))

    clusters: list[list[dict]] = []
    cur_cluster: list[dict] = [dur_filtered[0]]
    cluster_anchor = float(dur_filtered[0]["start_sec"])
    for item in dur_filtered[1:]:
        if float(item["start_sec"]) - cluster_anchor <= float(coalesce_sec) + 1e-9:
            cur_cluster.append(item)
        else:
            clusters.append(cur_cluster)
            cur_cluster = [item]
            cluster_anchor = float(item["start_sec"])
    clusters.append(cur_cluster)

    coalesced_notes: list[dict] = []
    coalesced_cluster_cnt = 0
    polyphony_capped = 0

    for cl in clusters:
        if len(cl) > 1:
            unique_starts = {round(float(x["start_sec"]), 6) for x in cl}
            if len(unique_starts) > 1:
                coalesced_cluster_cnt += 1
        best_anchor_note = max(cl, key=lambda x: float(x.get("amp", x.get("confidence", 1.0))))
        aligned_start = float(best_anchor_note["start_sec"])

        by_pitch: dict[int, dict] = {}
        for x in cl:
            p = int(x["pitch"])
            a = float(x.get("amp", x.get("confidence", 1.0)))
            x_copy = dict(x)
            x_copy["start_sec"] = aligned_start
            x_copy["end_sec"] = max(aligned_start + 0.030, float(x["end_sec"]))
            if p not in by_pitch:
                by_pitch[p] = x_copy
            else:
                prev_x = by_pitch[p]
                prev_x["end_sec"] = max(float(prev_x["end_sec"]), float(x_copy["end_sec"]))
                if a > float(prev_x.get("amp", prev_x.get("confidence", 1.0))):
                    prev_x["amp"] = a

        uniq_list = list(by_pitch.values())
        if len(uniq_list) > int(max_polyphony):
            polyphony_capped += len(uniq_list) - int(max_polyphony)
            uniq_list.sort(
                key=lambda x: float(x.get("amp", x.get("confidence", 1.0))),
                reverse=True,
            )
            uniq_list = uniq_list[: int(max_polyphony)]

        uniq_list.sort(key=lambda x: int(x["pitch"]))
        coalesced_notes.extend(uniq_list)

    coalesced_notes.sort(key=lambda d: (float(d["start_sec"]), int(d["pitch"])))
    return coalesced_notes, {
        "short_pruned": short_pruned,
        "coalesced_clusters": coalesced_cluster_cnt,
        "polyphony_capped": polyphony_capped,
    }


def run_guitar_cqt_hygiene(
    cqt_candidates: list[dict],
    y_vocals: np.ndarray | None = None,
    y_guitar: np.ndarray | None = None,
    guitar_onset_env: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    section_bounds_sec: list[tuple[float, float]] | None = None,
    vocal_contour: list[dict] | dict | None = None,
    midi_min: int = 36,
    midi_max: int = 88,
) -> tuple[list[dict], dict]:
    """
    Execute pure-DSP CQT pre-filtering strictly on CQT candidates extracted at calibrated onset frames:
      1. Frequency window clamping (`MIDI 36..88`)
      2. Simultaneous harmonic overtone ghost pruning (`+12`, `+19`, `+24` semitones at `<= 0.50x`)
      3. Decay-tail harmonic overtone ghost pruning (`+12`, `+19`, `+24` semitones at `>= 100 ms`, `<= 0.70x`)
      4. `vocals.wav` RMS/spectral bleed masking (`300-3000 Hz` / `MIDI 60..84` when guitar flux is weak)
    Never injects external onsets or overrides CQT `fresh_attack`.
    """
    n_raw = len(cqt_candidates)
    s1, n_freq = clamp_guitar_frequency_window(cqt_candidates, midi_min=midi_min, midi_max=midi_max)
    s2, n_sim = prune_simultaneous_harmonic_ghosts(s1, window_sec=0.050, max_amp_ratio=0.50)
    s3, n_dec = prune_decay_tail_harmonic_ghosts(
        s2, min_delay_sec=0.100, end_tol_sec=0.030, max_amp_ratio=0.70
    )
    s4, n_voc = mask_vocal_guitar_bleed(
        s3,
        y_vocals=y_vocals,
        guitar_onset_env=guitar_onset_env,
        sr=sr,
        hop_length=hop_length,
        section_bounds_sec=section_bounds_sec,
        vocal_contour=vocal_contour,
        y_guitar=y_guitar,
    )
    stats = {
        "raw_cqt_candidates": n_raw,
        "freq_clamped": n_freq,
        "sim_harmonic_pruned": n_sim,
        "decay_harmonic_pruned": n_dec,
        "harmonic_ghosts_pruned": n_sim + n_dec,
        "vocal_bleed_pruned": n_voc,
        "post_hygiene_candidates": len(s4),
    }
    return s4, stats


def evaluate_palm_mute_flag(
    f0_hz: float,
    decay_12db_sec: float,
    sixteenth_dur_sec: float,
    local_centroid_hz: float,
    mean_unmuted_centroid_hz: float,
) -> bool:
    """
    Palm-Mute Acoustic Detector:
      Flag `is_palm_mute = True` when `f0 < 165.0 Hz`, acoustic envelope `-12 dB` decay time
      `<= min(100 ms, duration of 1/16 note)`, and `local_centroid < 0.75 * mean_unmuted_centroid`.
    """
    if float(f0_hz) >= 165.0 or float(mean_unmuted_centroid_hz) <= 1e-6:
        return False
    max_decay = min(0.100, max(0.015, float(sixteenth_dur_sec)))
    return bool(
        float(decay_12db_sec) <= max_decay + 1e-9
        and float(local_centroid_hz) < 0.75 * float(mean_unmuted_centroid_hz)
    )


_BASE_CHROMA_TRIADS: tuple[tuple[int, int, int], ...] = (
    (0, 4, 7),   # Major
    (0, 3, 7),   # Minor
    (0, 3, 6),   # Diminished
    (0, 4, 8),   # Augmented
    (0, 2, 7),   # Sus2
    (0, 5, 7),   # Sus4
    (0, 4, 10),  # Dom7 (no 5th)
    (0, 3, 10),  # Min7 (no 5th)
    (0, 4, 11),  # Maj7 (no 5th)
    (0, 7, 10),  # 7sus (no 3rd)
    (0, 7, 11),  # Maj7 (no 3rd)
)
_VALID_PC_TRIAD_SHAPES: frozenset[frozenset[int]] = frozenset(
    frozenset((p - r) % 12 for p in tpl)
    for tpl in _BASE_CHROMA_TRIADS
    for r in tpl
)


def _detect_harmonic_chroma_triad_pitch(
    sieved: np.ndarray,
    primary_bin: int,
    sec_bin: int,
    midi_min: int,
    guitar_dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> int | None:
    """
    Detect a genuine 3rd pitch class in `sieved` CQT energy around an already-confirmed
    2-note guitar chord `(primary_bin, sec_bin)` by folding into 12-chroma pitch classes
    and matching canonical triad/sus/7th shapes. Rejects 2-note power-chord octaves.
    """
    n_bins = int(len(sieved))
    if n_bins <= 0:
        return None
    pc1 = (int(midi_min) + int(primary_bin)) % 12
    pc2 = (int(midi_min) + int(sec_bin)) % 12
    if pc1 == pc2:
        return None

    pc_energy = np.zeros(12, dtype=np.float64)
    pc_best_bin: dict[int, tuple[float, int]] = {}
    for b in range(n_bins):
        val = float(sieved[b])
        if val <= 0.0:
            continue
        pc = (int(midi_min) + b) % 12
        d_p = b - int(primary_bin)
        d_s = b - int(sec_bin)
        is_confirmed_member = b in (int(primary_bin), int(sec_bin))
        is_non_overtone = d_p not in (12, 19, 24) and d_s not in (12, 19, 24)
        if is_confirmed_member or is_non_overtone:
            if val > pc_energy[pc]:
                pc_energy[pc] = val
        if (
            abs(d_p) >= 3
            and abs(d_s) >= 3
            and abs(d_p) <= 16
            and is_non_overtone
        ):
            prev_best = pc_best_bin.get(pc)
            if prev_best is None or val > prev_best[0]:
                pc_best_bin[pc] = (val, b)

    ref_e = float(max(pc_energy[pc1], pc_energy[pc2]))
    if ref_e <= 1e-8:
        return None
    med_e = float(np.median(pc_energy))
    chroma_thresh = 0.42 if int(guitar_dial) <= 5 else 0.36
    min_floor = max(chroma_thresh * ref_e, 1.45 * max(med_e, 1e-8))

    best_pc_val = -1.0
    best_bin: int | None = None
    for pc3, (cand_val, cand_bin) in pc_best_bin.items():
        if pc3 == pc1 or pc3 == pc2:
            continue
        if float(pc_energy[pc3]) < min_floor or cand_val < 0.70 * min_floor:
            continue
        rel_set = frozenset(((pc1 - pc1) % 12, (pc2 - pc1) % 12, (pc3 - pc1) % 12))
        if rel_set not in _VALID_PC_TRIAD_SHAPES:
            continue
        if float(pc_energy[pc3]) > best_pc_val:
            best_pc_val = float(pc_energy[pc3])
            best_bin = int(cand_bin)

    if best_bin is None:
        return None
    return int(midi_min) + best_bin


def select_rb3_chord_shape(
    pitches: list[int],
    root_prior_lane: int,
    dt_from_prev: int = 9999,
    allow_triads: bool = False,
) -> list[int]:
    """
    RB3-Safe Chord Voicing Matrix (`max_chord_notes=2` standard guitar dyad cap):
      - Close dyads / fast chord runs (3 <= ds <= 5 semitones) -> `1-2` (`GR`, `RY`, `YB`, `BO`)
      - Standard power/barre chords (6 <= ds <= 9 semitones) -> `1-3` (`GY`, `RB`, `YO`)
      - Octaves / sus2 / pedal riffs (ds >= 10 semitones) -> `1-4` (`GB`, `RO`)
      - When `allow_triads=True`, STRICTLY PROHIBITS any 3-note chord containing both Green (0)
        and Orange (4) (`GRO`, `GYO`, `GBO`) and any 4/5-note chords.
    """
    uniq_p = sorted(set(int(p) for p in pitches))
    r_prior = int(np.clip(root_prior_lane, 0, 4))
    if len(uniq_p) <= 1:
        return [r_prior]

    ds = uniq_p[-1] - uniq_p[0]

    if allow_triads and len(uniq_p) >= 3 and dt_from_prev > GRID_16TH:
        iv1 = uniq_p[1] - uniq_p[0]
        iv2 = uniq_p[2] - uniq_p[1]
        is_pure_power_oct = (len(uniq_p) == 3 and iv1 == 7 and iv2 == 5)
        is_rich_triad_or_7th = (not is_pure_power_oct) and (
            len({p % 12 for p in uniq_p}) >= 3
            or len(uniq_p) >= 4
            or ds in (6, 8, 10, 11)
            or (iv1 in (3, 4) and iv2 in (3, 4))
        )
        if is_rich_triad_or_7th:
            if iv1 in (3, 4) and (uniq_p[2] - uniq_p[0]) >= 8 and r_prior == 0:
                return sanitize_guitar_chord_lanes([0, 1, 3], is_bass=False)  # GBR
            if r_prior <= 0:
                return sanitize_guitar_chord_lanes([0, 1, 2], is_bass=False)  # GRY
            if r_prior == 1:
                return sanitize_guitar_chord_lanes([1, 2, 3], is_bass=False)  # RYB
            return sanitize_guitar_chord_lanes([2, 3, 4], is_bass=False)      # YBO

    # 2-note interval-proportional dyad voicings
    if ds <= 5 or (dt_from_prev <= GRID_16TH and ds < 10):
        r = int(np.clip(r_prior, 0, 3))
        return sanitize_guitar_chord_lanes([r, r + 1], is_bass=False)  # 1-2: GR, RY, YB, BO
    if ds <= 9:
        r = int(np.clip(r_prior, 0, 2))
        return sanitize_guitar_chord_lanes([r, r + 2], is_bass=False)  # 1-3: GY, RB, YO
    r = int(np.clip(r_prior, 0, 1))
    return sanitize_guitar_chord_lanes([r, r + 3], is_bass=False)      # 1-4: GB, RO


def resolve_isolated_16th_pairs(
    events: list[dict],
    min_first_gem_tick: int = 0,
) -> list[dict]:
    """
    Eliminate isolated 'two quick + space' 16th-note double-taps (`dt == 120` ticks preceded by
    `>= 240` ticks and followed by `>= 360` ticks of space, NOT part of a >= 3-note 16th run):
      - If shifting the off-beat 16th note (`tick % 240 == 120`) onto the adjacent unoccupied
        8th-note slot (`+120` ticks, turning `0, 120` into `0, 240`) leaves `>= 240` ticks to the
        next note, shift it to that 8th-note slot.
      - Otherwise merge/drop the weaker off-beat 16th note into the on-beat note.
    """
    if len(events) < 2:
        return events

    evs = sorted(events, key=lambda e: int(e["tick"]))
    drop_indices = set()
    n = len(evs)

    i = 1
    while i < n:
        if (i - 1) in drop_indices:
            i += 1
            continue
        t0 = int(evs[i - 1]["tick"])
        t1 = int(evs[i]["tick"])
        dt = t1 - t0
        is_protected_trill = (
            evs[i - 1].get("is_trill", False)
            or evs[i].get("is_trill", False)
            or evs[i - 1].get("is_periodic_strum", False)
            or evs[i].get("is_periodic_strum", False)
            or (evs[i - 1].get("is_banjo_or_trill", False) and evs[i].get("is_banjo_or_trill", False))
        )
        if dt == GRID_16TH and not is_protected_trill:
            prev_gap = (t0 - int(evs[i - 2]["tick"])) if i >= 2 else 999999
            next_gap = (int(evs[i + 1]["tick"]) - t1) if (i + 1) < n else 999999
            if prev_gap >= GRID_8TH and next_gap >= 360:
                if (t1 % GRID_8TH) == GRID_16TH:
                    target_8th = t1 + GRID_16TH
                    gap_after_shift = (int(evs[i + 1]["tick"]) - target_8th) if (i + 1) < n else 999999
                    if gap_after_shift >= GRID_8TH:
                        evs[i]["tick"] = target_8th
                        evs[i]["tick_raw"] = float(target_8th)
                    else:
                        merged_end = max(
                            t0 + int(evs[i - 1].get("raw_dur", TAP_GATE_TICKS)),
                            t1 + int(evs[i].get("raw_dur", TAP_GATE_TICKS)),
                        )
                        evs[i - 1]["raw_dur"] = max(TAP_GATE_TICKS, merged_end - t0)
                        drop_indices.add(i)
                elif (t0 % GRID_8TH) == GRID_16TH:
                    target_prev_8th = t0 - GRID_16TH
                    gap_before_shift = (
                        (target_prev_8th - int(evs[i - 2]["tick"])) if i >= 2 else 999999
                    )
                    if target_prev_8th >= max(0, int(min_first_gem_tick)) and gap_before_shift >= GRID_8TH:
                        evs[i - 1]["tick"] = target_prev_8th
                        evs[i - 1]["tick_raw"] = float(target_prev_8th)
                    else:
                        merged_end = max(
                            t0 + int(evs[i - 1].get("raw_dur", TAP_GATE_TICKS)),
                            t1 + int(evs[i].get("raw_dur", TAP_GATE_TICKS)),
                        )
                        evs[i]["raw_dur"] = max(TAP_GATE_TICKS, merged_end - t1)
                        drop_indices.add(i - 1)
                i += 2
                continue
        i += 1

    return [e for idx, e in enumerate(evs) if idx not in drop_indices]


def apply_magnetic_grid_gravity(
    raw_events: list[dict],
    is_bass: bool = False,
    ai_mode: bool = False,
    _preserve_legacy_legato: bool = False,
) -> list[dict]:
    """
    Snap isolated off-beat 16th notes (`tick % 240 == 120`) onto the 8th-note grid (`240` ticks)
    when their unquantized tick was within threshold of an 8th-note boundary AND they are not part
    of a consecutive >= 3-note 16th-note run (preserving genuine 16th banjo rolls and trills while
    eliminating off-beat quantization jitter).
    When `ai_mode=True`, also require any off-beat 16th note not in a >= 4-note trill/run to have
    strong transient prominence (`attack_rms >= 1.25 * prev_attack_rms`), otherwise snap it onto
    the nearest 8th-note boundary (`240` ticks).
    """
    if len(raw_events) < 2:
        return raw_events

    raw_Events_sorted = sorted(raw_events, key=lambda e: e["tick_raw"])
    q16_ticks = [int(round(e["tick_raw"] / GRID_16TH) * GRID_16TH) for e in raw_Events_sorted]

    # Identify indices that belong to a genuine >= 3-note (or >= 4-note for AI mode) consecutive 16th-note chain
    in_16th_chain = [False] * len(raw_Events_sorted)
    in_4note_16th_chain = [False] * len(raw_Events_sorted)
    for i in range(len(raw_Events_sorted)):
        prev_is_16th = i > 0 and abs(q16_ticks[i] - q16_ticks[i - 1] - GRID_16TH) <= 10
        next_is_16th = (
            i + 1 < len(raw_Events_sorted)
            and abs(q16_ticks[i + 1] - q16_ticks[i] - GRID_16TH) <= 10
        )
        prev2_is_16th = i > 1 and abs(q16_ticks[i - 1] - q16_ticks[i - 2] - GRID_16TH) <= 10
        next2_is_16th = (
            i + 2 < len(raw_Events_sorted)
            and abs(q16_ticks[i + 2] - q16_ticks[i + 1] - GRID_16TH) <= 10
        )
        prev3_is_16th = i > 2 and abs(q16_ticks[i - 2] - q16_ticks[i - 3] - GRID_16TH) <= 10
        next3_is_16th = (
            i + 3 < len(raw_Events_sorted)
            and abs(q16_ticks[i + 3] - q16_ticks[i + 2] - GRID_16TH) <= 10
        )
        if (prev_is_16th and next_is_16th) or (prev_is_16th and prev2_is_16th) or (next_is_16th and next2_is_16th):
            in_16th_chain[i] = True
        if (
            (prev_is_16th and prev2_is_16th and prev3_is_16th)
            or (prev_is_16th and prev2_is_16th and next_is_16th)
            or (prev_is_16th and next_is_16th and next2_is_16th)
            or (next_is_16th and next2_is_16th and next3_is_16th)
        ):
            in_4note_16th_chain[i] = True

    snap_tol = 46.0 if is_bass else 25.0
    for i, ev in enumerate(raw_Events_sorted):
        q_t = q16_ticks[i]
        if (q_t % GRID_8TH == GRID_16TH) and not (
            ev.get("is_banjo_or_trill", False)
            or ev.get("is_trill", False)
            or ev.get("is_periodic_strum", False)
            or (_preserve_legacy_legato and ev.get("is_legato_shift", False))
        ):
            nearest_8th = int(round(ev["tick_raw"] / GRID_8TH) * GRID_8TH)
            if ai_mode and not in_4note_16th_chain[i]:
                prev_rms = float(raw_Events_sorted[i - 1].get("attack_rms", 1.0)) if i > 0 else 1.0
                if float(ev.get("attack_rms", 1.0)) < 1.25 * prev_rms:
                    q_t = nearest_8th
            elif is_bass:
                if not in_16th_chain[i] and abs(ev["tick_raw"] - nearest_8th) <= snap_tol:
                    q_t = nearest_8th
            else:
                if abs(ev["tick_raw"] - nearest_8th) <= snap_tol and ev.get("attack_rms", 1.0) < 0.8:
                    q_t = nearest_8th
        ev["tick"] = q_t

    return resolve_isolated_16th_pairs(raw_Events_sorted)


def auto_calibrate_onsets(
    onset_env: np.ndarray,
    sr: int,
    hop_length: int,
    beat_times: np.ndarray | None = None,
    role: str = "guitar",
    intensity: str = "standard",
    wait: int = 3,
    rms: np.ndarray | None = None,
    mix_rms: np.ndarray | None = None,
    mix_floor: float = 0.0,
    sub_rms_180: np.ndarray | None = None,
    guitar_target_nps: float | None = None,
    dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> tuple[np.ndarray, float, dict]:
    """
    100% offline, local CPU Auto-Calibrating Stem Profiler:
      - Computes Active Measure Ratio (measures with mean energy >= 15% of 90th-percentile measure energy)
      - Computes stem Crest Factor (`p95 / mean_positive`)
      - For `role == "bass"` (v5.4.2): computes active RMS percentiles strictly over frames with active
        `35-180 Hz` sub-bass fundamental energy (`>= 0.20 * p95_sub_rms`), enforces a hard Active Bass
        Rest Gate (`sub_rms_180 >= 0.18 * median_active_sub_rms`), and calibrates `target_nps` into an
        authentic bass pocket range (`1.15..1.65` NPS, never exceeding `0.85 * guitar_target_nps`).
      - Binary-searches `delta` in `[0.025, 0.35]` (10 steps) to hit role- and intensity-specific
        Active Notes-Per-Second (NPS) targets.
    """
    onset_env = np.asarray(onset_env, dtype=np.float64)
    n_frames = len(onset_env)
    total_dur = max(1.0, float(n_frames * hop_length) / float(sr))
    role_lower = role.lower()

    sub_ref_arr: np.ndarray | None = None
    if role_lower == "bass":
        if sub_rms_180 is not None and len(sub_rms_180) == n_frames:
            sub_ref_arr = np.asarray(sub_rms_180, dtype=np.float64)
        elif rms is not None and len(rms) == n_frames:
            sub_ref_arr = np.asarray(rms, dtype=np.float64)

    median_active_sub_rms = 0.0
    rest_gate_sub_floor = 0.0
    if role_lower == "bass" and sub_ref_arr is not None and np.any(sub_ref_arr > 1e-5):
        pos_sub = sub_ref_arr[sub_ref_arr > 1e-5]
        p95_sub = float(np.percentile(pos_sub, 95))
        act_sub = sub_ref_arr[sub_ref_arr >= 0.20 * p95_sub]
        if act_sub.size == 0:
            act_sub = pos_sub
        median_active_sub_rms = float(np.median(act_sub))
        p25_sub = float(np.percentile(act_sub, 25))
        rest_gate_sub_floor = 0.18 * median_active_sub_rms
    else:
        p25_sub = 0.0

    if role_lower == "bass" and sub_ref_arr is not None:
        raw_ref = sub_ref_arr * onset_env
    else:
        raw_ref = (
            np.asarray(rms, dtype=np.float64) * onset_env
            if (rms is not None and len(rms) == n_frames)
            else np.square(onset_env)
        )
    energy_ref = raw_ref

    # 1. Compute Active Measure Ratio & active_duration_sec (mean energy >= 15% of 90th-percentile measure energy)
    meas_spans = []
    if beat_times is not None and len(beat_times) >= 5:
        for m_start_idx in range(0, len(beat_times) - 1, 4):
            t0 = float(beat_times[m_start_idx])
            t1 = float(beat_times[min(m_start_idx + 4, len(beat_times) - 1)])
            if total_dur > 10.0 and t1 <= FIRST_GEM_MIN_SEC:
                continue
            if t1 > t0:
                meas_spans.append((t0, t1))
    if not meas_spans:
        win_sec = 2.0
        n_wins = max(1, int(np.ceil(total_dur / win_sec)))
        for w in range(n_wins):
            t0 = w * win_sec
            t1 = min(total_dur, (w + 1) * win_sec)
            if t1 > t0:
                meas_spans.append((t0, t1))

    meas_energies = []
    meas_sub_means = []
    for t0, t1 in meas_spans:
        f0 = max(0, min(n_frames - 1, int(librosa.time_to_frames(t0, sr=sr, hop_length=hop_length))))
        f1 = max(f0 + 1, min(n_frames, int(librosa.time_to_frames(t1, sr=sr, hop_length=hop_length))))
        meas_energies.append(float(np.mean(energy_ref[f0:f1])))
        if role_lower == "bass" and sub_ref_arr is not None:
            meas_sub_means.append(float(np.mean(sub_ref_arr[f0:f1])))
        else:
            meas_sub_means.append(0.0)

    pos_m = [e for e in meas_energies if e > 1e-12]
    p90_m = float(np.percentile(pos_m, 90)) if pos_m else 1.0
    active_thresh = 0.15 * p90_m

    active_measures = 0
    active_dur_sum = 0.0
    for idx_m, ((t0, t1), e_val) in enumerate(zip(meas_spans, meas_energies)):
        sub_ok = True
        if role_lower == "bass" and sub_ref_arr is not None and rest_gate_sub_floor > 0.0:
            sub_ok = meas_sub_means[idx_m] >= rest_gate_sub_floor
        if e_val >= active_thresh and sub_ok:
            active_measures += 1
            active_dur_sum += (t1 - t0)

    active_bars_pct = 100.0 * float(active_measures) / float(max(1, len(meas_spans)))
    if role_lower == "bass" and sub_ref_arr is not None and rest_gate_sub_floor > 0.0:
        active_duration_sec = max(1.0, active_dur_sum) if active_measures > 0 else max(1.0, 0.15 * total_dur)
    else:
        active_duration_sec = max(1.0, 0.25 * total_dur, active_dur_sum)

    # 2. Compute Crest Factor
    if role_lower == "bass" and sub_ref_arr is not None and rest_gate_sub_floor > 0.0:
        pos_env = onset_env[(onset_env > 1e-7) & (sub_ref_arr >= rest_gate_sub_floor)]
        if pos_env.size == 0:
            pos_env = onset_env[onset_env > 1e-7]
    else:
        pos_env = onset_env[onset_env > 1e-7]
    if pos_env.size > 0:
        env_for_p95 = pos_env if (role_lower == "bass" and sub_ref_arr is not None and rest_gate_sub_floor > 0.0) else onset_env
        crest_factor = float(np.percentile(env_for_p95, 95) / (float(np.mean(pos_env)) + 1e-6))
    else:
        crest_factor = 1.0

    # 3. Adaptive RMS Floor & Active Bass Rest Gate (< 180 Hz fundamental >= 0.18 * median_active_sub_rms)
    if role_lower == "bass":
        if rms is not None and np.any(rms > 1e-5):
            if sub_rms_180 is not None and len(sub_rms_180) == n_frames and rest_gate_sub_floor > 0.0:
                act_r = rms[sub_ref_arr >= 0.20 * float(np.percentile(sub_ref_arr[sub_ref_arr > 1e-5], 95))]
                if act_r.size == 0:
                    act_r = rms[rms > 1e-5]
                med_r = float(np.median(act_r))
                p25_rms = float(np.percentile(act_r, 25))
                stem_floor = max(p25_rms * 0.18, 0.18 * med_r)
            else:
                stem_floor = max(p25_sub * 0.10, rest_gate_sub_floor)
        else:
            stem_floor = rest_gate_sub_floor
    elif rms is not None and np.any(rms > 1e-5):
        act_rms = rms[rms > 1e-5]
        p25_rms = float(np.percentile(act_rms, 25))
        if role_lower == "guitar":
            p95_rms = float(np.percentile(act_rms, 95))
            active_g = act_rms[act_rms >= max(1e-4, 0.08 * p95_rms)]
            active_p25 = float(np.percentile(active_g, 25)) if active_g.size > 0 else p25_rms
            stem_floor = max(p25_rms * 0.15, active_p25 * 0.10, p95_rms * 0.025)
        else:
            stem_floor = p25_rms * (0.10 if role_lower == "_ai_bass_ref" else 0.15)
    else:
        stem_floor = 0.0

    # 4. Target Active NPS window scaled by intensity
    intensity_scale = {"chill": 0.82, "standard": 1.0, "technical": 1.20}.get(intensity, 1.0)
    if role_lower == "_ai_bass_ref":
        min_nps = 1.55 * intensity_scale
        max_nps = 2.95 * intensity_scale
        alpha_crest = float(np.clip((crest_factor - 1.75) / (3.25 - 1.75), 0.0, 1.0))
        target_nps = (1.85 + alpha_crest * (2.75 - 1.85)) * intensity_scale
    elif role_lower == "bass":
        alpha_crest = float(np.clip((crest_factor - 1.75) / (3.25 - 1.75), 0.0, 1.0))
        raw_bass_target = (1.15 + alpha_crest * (1.65 - 1.15)) * intensity_scale
        if guitar_target_nps is not None and float(guitar_target_nps) > 0.0:
            gtr_cap = 0.85 * float(guitar_target_nps)
        else:
            gtr_ref = (2.02 if active_duration_sec > 180.0 else 2.30) * intensity_scale
            gtr_cap = 0.85 * gtr_ref
        min_nps = 1.00 * intensity_scale
        max_nps = min(1.65 * intensity_scale, gtr_cap)
        target_nps = min(raw_bass_target, max_nps)
    elif role_lower == "keys":
        min_nps = 1.40 * intensity_scale
        max_nps = 2.80 * intensity_scale
        target_nps = 2.05 * intensity_scale
    else:
        min_nps = 2.20 * intensity_scale
        max_nps = 3.80 * intensity_scale
        if crest_factor < 3.10:
            target_nps = 2.30 * intensity_scale
        elif active_duration_sec > 180.0:
            target_nps = 2.02 * intensity_scale
        else:
            target_nps = 2.95 * intensity_scale

    dial_clamped = clamp_instrument_dial(dial)
    lo, hi = 0.025, 0.350
    if dial_clamped != DEFAULT_INSTRUMENT_DIAL:
        dial_inst = (
            "BASS"
            if role_lower in ("bass", "_ai_bass_ref")
            else ("KEYS_5LANE" if role_lower == "keys" else "GUITAR")
        )
        nps_scale_dial = float(resolve_instrument_dial_params(dial_inst, dial_clamped)["nps_scale"])
        min_nps *= nps_scale_dial
        max_nps *= nps_scale_dial
        target_nps *= nps_scale_dial
        if nps_scale_dial > 1.0:
            lo = max(0.012, 0.025 / nps_scale_dial)
        elif nps_scale_dial < 1.0:
            hi = min(0.550, 0.350 / nps_scale_dial)

    def _passes_bass_sub_gate(frame_idx: int) -> bool:
        if role_lower != "bass" or sub_ref_arr is None or rest_gate_sub_floor <= 0.0:
            return True
        w0 = max(0, int(frame_idx) - 1)
        w1 = min(len(sub_ref_arr), int(frame_idx) + 3)
        return float(np.max(sub_ref_arr[w0:w1])) >= rest_gate_sub_floor

    # 5. 10-step binary search on delta in [lo, hi]
    best_delta = 0.5 * (lo + hi)
    best_frames = np.array([], dtype=np.int64)
    best_nps = 0.0
    best_err = float("inf")

    for _ in range(10):
        mid = 0.5 * (lo + hi)
        cand = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=mid,
            wait=wait,
            units="frames",
        )
        cand = np.asarray(cand, dtype=np.int64)
        if cand.size > 0:
            if total_dur > 10.0:
                ts = librosa.frames_to_time(cand, sr=sr, hop_length=hop_length)
                if rms is not None:
                    valid = [
                        int(f)
                        for f, t_val in zip(cand, ts)
                        if is_onset_audible(float(t_val), sr, mix_rms, mix_floor, rms, stem_floor)
                        and _passes_bass_sub_gate(int(f))
                    ]
                else:
                    valid = [
                        int(f)
                        for f, t_val in zip(cand, ts)
                        if float(t_val) >= FIRST_GEM_MIN_SEC and _passes_bass_sub_gate(int(f))
                    ]
                cand = np.asarray(valid, dtype=np.int64)
            elif role_lower == "bass" and sub_ref_arr is not None and rest_gate_sub_floor > 0.0:
                cand = np.asarray([int(f) for f in cand if _passes_bass_sub_gate(int(f))], dtype=np.int64)

        cand_nps = float(len(cand)) / active_duration_sec
        err = abs(cand_nps - target_nps)
        if err < best_err:
            best_err = err
            best_delta = mid
            best_frames = cand
            best_nps = cand_nps

        if cand_nps > target_nps:
            lo = mid
        else:
            hi = mid

    print(
        f"  [AutoProfile] PART {role.upper()}: crest={crest_factor:.2f}, "
        f"active_bars={active_bars_pct:.0f}%, calibrated_delta={best_delta:.3f} -> "
        f"{len(best_frames)} onsets ({best_nps:.2f} active NPS)",
        flush=True,
    )
    profile = {
        "role": role,
        "intensity": intensity,
        "crest_factor": crest_factor,
        "active_bars_pct": active_bars_pct,
        "active_duration_sec": active_duration_sec,
        "calibrated_delta": best_delta,
        "stem_floor": stem_floor,
        "median_active_sub_rms": median_active_sub_rms,
        "rest_gate_sub_floor": rest_gate_sub_floor,
        "active_nps": best_nps,
        "min_nps": min_nps,
        "max_nps": max_nps,
        "target_nps": target_nps,
        "onset_count": int(len(best_frames)),
    }
    return best_frames, best_delta, profile


def route_lead_dominance(
    guitar_events: list[dict],
    hook_events: list[dict],
    beat_times: np.ndarray | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
    min_gap_sec: float = 0.40,
    salience_ratio: float = 1.35,
) -> list[dict]:
    """
    Symbolic Note-Event Lead Dominance Router:
      - Replaces raw audio waveform addition with symbolic note-event splicing (preventing
        phase comb-filtering and CQT chord blurring).
      - In 4-beat measures or inter-onset gaps (>= 0.40s) where `guitar.wav` drops out or plays
        sparse background chops while `piano.wav` or melodic `other.wav` (150-3200 Hz) has
        prominent hook salience (> 1.35x guitar salience), splices the symbolic hook note events
        cleanly into `PART GUITAR` before running the Viterbi solver.
    """
    if not hook_events:
        return list(guitar_events)
    if not guitar_events:
        return [dict(ev, is_hook=True) for ev in sorted(hook_events, key=lambda e: int(e["tick"]))]

    bar_ticks = 4 * int(ticks_per_beat)
    if beat_times is not None and len(beat_times) >= 2:
        med_beat_sec = float(np.median(np.diff(beat_times)))
        sec_per_tick = max(1e-6, med_beat_sec / float(ticks_per_beat))
    else:
        sec_per_tick = 0.5 / float(ticks_per_beat)  # default 120 BPM
    min_gap_ticks = int(round(min_gap_sec / sec_per_tick))

    def _ev_salience(ev: dict) -> float:
        return float(ev.get("strength", ev.get("salience", ev.get("attack_rms", 1.0))))

    g_sorted = [dict(e) for e in sorted(guitar_events, key=lambda e: int(e["tick"]))]
    h_sorted = [dict(e) for e in sorted(hook_events, key=lambda e: int(e["tick"]))]

    g_saliences = [_ev_salience(e) for e in g_sorted]
    g_p80 = float(np.percentile(g_saliences, 80)) if g_saliences else 1.0

    g_by_bar = {}
    for ev in g_sorted:
        b = int(ev["tick"]) // bar_ticks
        g_by_bar.setdefault(b, []).append(ev)

    h_by_bar = {}
    for ev in h_sorted:
        b = int(ev["tick"]) // bar_ticks
        h_by_bar.setdefault(b, []).append(ev)

    spliced_hooks = []
    spliced_ticks = set()
    routed_bars = set()

    # 1. Measure-level routing: where guitar drops out or plays sparse background chops
    for b, h_list in sorted(h_by_bar.items()):
        g_list = g_by_bar.get(b, [])
        g_bar_sal = float(sum(_ev_salience(e) for e in g_list))
        h_bar_sal = float(sum(_ev_salience(e) for e in h_list))
        sparse_guitar = len(g_list) == 0 or (len(g_list) <= 2 and g_bar_sal < 1.25 * g_p80)
        if sparse_guitar and h_bar_sal > salience_ratio * max(g_bar_sal, 1e-6):
            routed_bars.add(b)
            for hev in h_list:
                ht = int(hev["tick"])
                if not any(abs(ht - int(gev["tick"])) < GRID_16TH and _ev_salience(gev) >= _ev_salience(hev) for gev in g_list):
                    h_copy = dict(hev)
                    h_copy["is_hook"] = True
                    spliced_hooks.append(h_copy)
                    spliced_ticks.add(ht)

    # 2. Sub-measure gap routing (>= 0.40s inter-onset/sustain gap in guitar)
    gap_intervals = []
    first_g_tick = int(g_sorted[0]["tick"])
    if first_g_tick >= min_gap_ticks:
        gap_intervals.append((0, first_g_tick, 0.0))

    for idx in range(len(g_sorted) - 1):
        cur_ev = g_sorted[idx]
        nxt_ev = g_sorted[idx + 1]
        t_cur = int(cur_ev["tick"])
        t_nxt = int(nxt_ev["tick"])
        if (t_nxt - t_cur) >= min_gap_ticks:
            local_g_sal = 0.35 * min(_ev_salience(cur_ev), _ev_salience(nxt_ev))
            gap_intervals.append((t_cur + GRID_16TH, t_nxt - GRID_16TH, local_g_sal))

    last_g = g_sorted[-1]
    last_g_end = int(last_g["tick"]) + int(last_g.get("raw_dur", GRID_16TH))
    max_h_tick = int(h_sorted[-1]["tick"])
    if max_h_tick - last_g_end >= min_gap_ticks:
        gap_intervals.append((last_g_end, max_h_tick + GRID_16TH, 0.0))

    for g_start, g_end, local_g_ref in gap_intervals:
        if g_end < g_start:
            continue
        for hev in h_sorted:
            ht = int(hev["tick"])
            if ht in spliced_ticks:
                continue
            if g_start <= ht <= g_end and _ev_salience(hev) > salience_ratio * local_g_ref:
                h_copy = dict(hev)
                h_copy["is_hook"] = True
                spliced_hooks.append(h_copy)
                spliced_ticks.add(ht)
                routed_bars.add(ht // bar_ticks)

    merged_by_tick = {int(ev["tick"]): ev for ev in g_sorted}
    for hev in spliced_hooks:
        ht = int(hev["tick"])
        if ht not in merged_by_tick or _ev_salience(hev) > _ev_salience(merged_by_tick[ht]):
            merged_by_tick[ht] = hev

    merged = [merged_by_tick[t] for t in sorted(merged_by_tick.keys())]
    return merged


def compute_piano_cross_bleed_dominance_mask(
    y_guitar: np.ndarray,
    y_piano: np.ndarray | None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    win_sec: float = 0.5,
    dominance_ratio: float = 2.2,
) -> tuple[np.ndarray, dict]:
    """
    Upgrade 5.1 (v5.4.4): Piano Cross-Bleed Dominance Gate for `PART GUITAR`.
    In each `0.5s` window, compares `piano.wav` RMS and onset correlation against `guitar.wav`.
    If `piano_rms >= 2.2 * guitar_rms` (+7 dB) and `guitar.wav` onsets coincide with `piano.wav`
    hammer attacks without independent mid-band guitar sustain, mutes `PART GUITAR` for that window.
    """
    yg = np.asarray(y_guitar, dtype=np.float32)
    n_est = max(1, 1 + len(yg) // hop_length)
    if y_piano is None or y_piano.size < 512 or yg.size < 512:
        return np.zeros(n_est, dtype=bool), {"muted_windows": 0, "total_windows": 0, "muted_ratio": 0.0}

    yp = np.asarray(y_piano, dtype=np.float32)
    min_len = min(len(yg), len(yp))
    yg_mid = bandpass_filter(yg[:min_len], sr, 180.0, 3200.0)
    yp_mid = bandpass_filter(yp[:min_len], sr, 180.0, 3200.0)

    rms_g = librosa.feature.rms(y=yg_mid, hop_length=hop_length)[0]
    rms_p = librosa.feature.rms(y=yp_mid, hop_length=hop_length)[0]
    n_f = min(len(rms_g), len(rms_p))
    if n_f <= 0:
        return np.zeros(n_est, dtype=bool), {"muted_windows": 0, "total_windows": 0, "muted_ratio": 0.0}

    oenv_g = librosa.onset.onset_strength(y=yg_mid, sr=sr, hop_length=hop_length)[:n_f]
    oenv_p = librosa.onset.onset_strength(y=yp_mid, sr=sr, hop_length=hop_length)[:n_f]
    rms_g = rms_g[:n_f]
    rms_p = rms_p[:n_f]

    win_f = max(4, int(round(float(win_sec) * float(sr) / float(hop_length))))
    muted_mask = np.zeros(n_f, dtype=bool)
    muted_wins = 0
    total_wins = 0

    p_act = rms_p[rms_p > 1e-4]
    p_floor = max(0.0020, 0.08 * float(np.percentile(p_act, 90))) if p_act.size > 0 else 0.0020

    for f0 in range(0, n_f, win_f):
        f1 = min(n_f, f0 + win_f)
        if f1 - f0 < 3:
            continue
        total_wins += 1
        g_w = float(np.sqrt(np.mean(rms_g[f0:f1] ** 2)))
        p_w = float(np.sqrt(np.mean(rms_p[f0:f1] ** 2)))
        if p_w < p_floor or p_w < float(dominance_ratio) * max(g_w, 1e-7):
            continue

        og = oenv_g[f0:f1].astype(np.float64)
        op = oenv_p[f0:f1].astype(np.float64)
        # Allow +/- 1 frame tolerance via 3-tap smoothing before onset correlation
        op_wide = np.convolve(op, np.array([0.35, 1.0, 0.35], dtype=np.float64), mode="same")[: len(og)]
        denom = float(np.linalg.norm(og) * np.linalg.norm(op_wide))
        onset_corr = float(np.dot(og, op_wide) / denom) if denom > 1e-9 else 1.0

        # Check whether guitar has independent mid-band sustain during piano inter-attack decay frames
        op_med = float(np.median(op))
        decay_sel = op <= max(op_med, 1e-6)
        if np.any(decay_sel):
            g_decay = float(np.mean(rms_g[f0:f1][decay_sel]))
            p_decay = float(np.mean(rms_p[f0:f1][decay_sel]))
        else:
            g_decay, p_decay = g_w, p_w
        lacks_indep_sustain = g_decay < 0.55 * max(p_decay, 1e-7)

        rg_w = rms_g[f0:f1].astype(np.float64)
        rp_w = rms_p[f0:f1].astype(np.float64)
        if rg_w.size >= 3 and float(np.std(rg_w)) > 1e-6 and float(np.std(rp_w)) > 1e-6:
            env_corr = float(np.corrcoef(rg_w, rp_w)[0, 1])
            if not np.isfinite(env_corr):
                env_corr = 0.0
        else:
            env_corr = 0.0

        is_indep_audible_gtr = (g_w >= 0.012 and env_corr < 0.45 and onset_corr < 0.65)
        is_loud_band_gtr = (
            g_w >= 0.022
            and not (p_w >= 2.8 * max(g_w, 1e-7) and onset_corr >= 0.65 and env_corr >= 0.55)
        )
        if (
            lacks_indep_sustain
            and not is_indep_audible_gtr
            and not is_loud_band_gtr
            and (
                onset_corr >= 0.38
                or g_w < 0.0045
                or (
                    p_w >= 3.2 * max(g_w, 1e-7)
                    and (g_w < 0.010 or onset_corr >= 0.50 or env_corr >= 0.55)
                )
            )
        ):
            muted_mask[f0:f1] = True
            muted_wins += 1

    if len(muted_mask) < n_est:
        muted_mask = np.pad(muted_mask, (0, n_est - len(muted_mask)), mode="edge")
    muted_ratio = float(muted_wins) / float(max(1, total_wins))
    return muted_mask, {
        "muted_windows": muted_wins,
        "total_windows": total_wins,
        "muted_ratio": round(muted_ratio, 4),
    }


def detect_backbeat_skank_mask(
    y_guitar: np.ndarray,
    beat_times: np.ndarray | None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    beats_per_bar: int = 4,
    guitar_voice: str = "auto",
) -> tuple[np.ndarray, int]:
    """
    Pure-DSP Backbeat / Pocket Comping Detector (Motown, R&B, Funk, Ska, Reggae):
      Inspects `400-3400 Hz` guitar bursts centered on Beats 2 & 4 (`+/- 45 ms`) across 4-bar
      windows in `4/4` or `2/4` meters, flagging short-decay staccato chops (`>= 45%` RMS drop
      within `120 ms` and `>= 1.25x` pre-beat attack rise) whenever a 4-bar span shows consistent
      backbeat pocket comping.
    """
    yg = np.asarray(y_guitar, dtype=np.float32)
    n_est = max(1, 1 + len(yg) // hop_length)
    mask = np.zeros(n_est, dtype=bool)
    if (
        yg.size < 1024
        or beat_times is None
        or len(beat_times) < 9
        or int(beats_per_bar) not in (2, 4)
    ):
        return mask, 0

    y_band = bandpass_filter(yg, sr, 400.0, 3400.0)
    rms_band = librosa.feature.rms(y=y_band, hop_length=hop_length)[0]
    if rms_band.size == 0:
        return mask, 0
    pos_r = rms_band[rms_band > 1e-4]
    if pos_r.size == 0:
        return mask, 0
    aud_floor = max(0.0020, 0.22 * float(np.median(pos_r)))

    gv = str(guitar_voice or "auto").strip().lower()
    win_beats = 16 if int(beats_per_bar) == 4 else 8
    bb_offsets = (1, 3, 5, 7, 9, 11, 13, 15) if int(beats_per_bar) == 4 else (1, 3, 5, 7)
    req_hits = max(2, len(bb_offsets) // 2) if gv == "rhythm_pocket" else max(3, int(round(0.625 * len(bb_offsets))))

    n_beats = len(beat_times)
    skank_windows = 0
    for b0 in range(0, n_beats - 4, win_beats):
        hit_times: list[float] = []
        for off in bb_offsets:
            bi = b0 + off
            if bi >= n_beats:
                break
            t_bb = float(beat_times[bi])
            if t_bb < FIRST_GEM_MIN_SEC - 0.2:
                continue
            pre0 = max(0, int(librosa.time_to_frames(max(0.0, t_bb - 0.140), sr=sr, hop_length=hop_length)))
            pre1 = max(pre0 + 1, int(librosa.time_to_frames(max(0.0, t_bb - 0.055), sr=sr, hop_length=hop_length)))
            atk0 = max(0, int(librosa.time_to_frames(max(0.0, t_bb - 0.045), sr=sr, hop_length=hop_length)))
            atk1 = min(len(rms_band), max(atk0 + 1, int(librosa.time_to_frames(t_bb + 0.050, sr=sr, hop_length=hop_length))))
            tail0 = min(len(rms_band), int(librosa.time_to_frames(t_bb + 0.085, sr=sr, hop_length=hop_length)))
            tail1 = min(len(rms_band), max(tail0 + 1, int(librosa.time_to_frames(t_bb + 0.145, sr=sr, hop_length=hop_length))))
            if atk1 <= atk0 or tail1 <= tail0:
                continue
            r_pre = float(np.mean(rms_band[pre0:pre1])) if pre1 > pre0 else 0.0
            r_atk = float(np.max(rms_band[atk0:atk1]))
            r_tail = float(np.mean(rms_band[tail0:tail1]))
            if r_atk >= aud_floor and r_atk >= 1.25 * max(r_pre, 1e-6) and r_tail <= 0.55 * r_atk:
                hit_times.append(t_bb)

        if len(hit_times) >= req_hits:
            skank_windows += 1
            for t_bb in hit_times:
                f0 = max(0, int(librosa.time_to_frames(max(0.0, t_bb - 0.070), sr=sr, hop_length=hop_length)))
                f1 = min(n_est, int(librosa.time_to_frames(t_bb + 0.075, sr=sr, hop_length=hop_length)))
                if f1 > f0:
                    mask[f0:f1] = True

    return mask, skank_windows


def rescue_windowed_other_guitar_and_strums(
    y_guitar: np.ndarray,
    y_other: np.ndarray | None,
    y_piano: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    win_sec: float = 2.0,
    force_merge_other: bool = False,
    beat_times: np.ndarray | None = None,
    beats_per_bar: int = 4,
    guitar_voice: str = "auto",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Upgrade 5.2 (v5.4.4): Windowed `other.wav` Guitar Rescue & Periodic Acoustic Strum Detector.
      1. In each `2.0s` window, if `guitar.wav` RMS drops low (or `other.wav` carries substantial
         co-active `180–3200 Hz` harmonic/strumming energy) and `piano_rms < other_rms`
         (or `force_merge_other=True`), dynamically blends `other.wav` (`180–3200 Hz`) into guitar.
      2. Detects rhythmic 8th/16th-note periodicity in the onset envelope (typical of fast acoustic
         strumming) and returns `periodic_strum_mask` so pick attacks & 16th strums are preserved.
    """
    yg = np.asarray(y_guitar, dtype=np.float32).copy()
    n_est = max(1, 1 + len(yg) // hop_length)
    win_f = max(8, int(round(float(win_sec) * float(sr) / float(hop_length))))
    rescued_wins = 0
    total_wins = 0

    if y_other is not None and y_other.size >= 512 and yg.size >= 512:
        yo = np.asarray(y_other, dtype=np.float32)
        min_l = min(len(yg), len(yo))
        yg_band = bandpass_filter(yg[:min_l], sr, 180.0, 3200.0)
        yo_band = bandpass_filter(yo[:min_l], sr, 180.0, 3200.0)
        yg_hi = bandpass_filter(yg[:min_l], sr, 900.0, 3200.0)
        yo_hi = bandpass_filter(yo[:min_l], sr, 900.0, 3200.0)
        rms_g = librosa.feature.rms(y=yg_band, hop_length=hop_length)[0]
        rms_o = librosa.feature.rms(y=yo_band, hop_length=hop_length)[0]
        rms_g_hi = librosa.feature.rms(y=yg_hi, hop_length=hop_length)[0]
        rms_o_hi = librosa.feature.rms(y=yo_hi, hop_length=hop_length)[0]
        n_f = min(len(rms_g), len(rms_o), len(rms_g_hi), len(rms_o_hi))

        if y_piano is not None and y_piano.size >= 512:
            yp_l = min(min_l, len(y_piano))
            yp_band = bandpass_filter(np.asarray(y_piano[:yp_l], dtype=np.float32), sr, 180.0, 3200.0)
            rms_p = librosa.feature.rms(y=yp_band, hop_length=hop_length)[0]
            if len(rms_p) < n_f:
                rms_p = np.pad(rms_p, (0, n_f - len(rms_p)))
            else:
                rms_p = rms_p[:n_f]
        else:
            rms_p = np.zeros(n_f, dtype=np.float32)

        g_pos = rms_g[rms_g > 1e-4]
        g_p80 = float(np.percentile(g_pos, 80)) if g_pos.size > 0 else 0.01
        o_pos = rms_o[rms_o > 1e-4]
        o_floor = max(0.0018, 0.10 * float(np.percentile(o_pos, 85))) if o_pos.size > 0 else 0.0018

        frame_weights = np.zeros(n_f, dtype=np.float32)
        duck_weights = np.zeros(n_f, dtype=np.float32)
        for f0 in range(0, n_f, win_f):
            f1 = min(n_f, f0 + win_f)
            if f1 - f0 < 3:
                continue
            total_wins += 1
            gw = float(np.sqrt(np.mean(rms_g[f0:f1] ** 2)))
            ow = float(np.sqrt(np.mean(rms_o[f0:f1] ** 2)))
            pw = float(np.sqrt(np.mean(rms_p[f0:f1] ** 2)))
            gw_hi = float(np.sqrt(np.mean(rms_g_hi[f0:f1] ** 2)))
            ow_hi = float(np.sqrt(np.mean(rms_o_hi[f0:f1] ** 2)))
            if ow < o_floor:
                continue
            piano_allows = force_merge_other or (pw < ow)
            if not piano_allows:
                continue

            is_bright_other_lead = (
                (not force_merge_other)
                and (pw < 0.35 * ow)
                and (ow >= max(o_floor, 0.030))
                and (ow >= 1.25 * max(gw, 1e-6))
                and (ow_hi >= 1.55 * max(gw_hi, 1e-6))
            )
            if is_bright_other_lead:
                w_val = 1.00
                duck_weights[f0:f1] = 0.72
            elif gw < 0.45 * g_p80 and ow >= 0.45 * max(gw, 1e-6):
                w_val = 0.85
            elif (not force_merge_other) and gw < 0.75 * g_p80 and ow >= 0.75 * max(gw, 1e-6):
                w_val = 0.60
            else:
                w_val = 0.0

            if w_val > 0.0:
                frame_weights[f0:f1] = float(w_val)
                rescued_wins += 1

        if rescued_wins > 0:
            ramp_f = max(3, int(round(0.20 * float(sr) / float(hop_length))))
            ramp_kern = np.ones(ramp_f, dtype=np.float32) / float(ramp_f)
            smooth_w = np.convolve(frame_weights, ramp_kern, mode="same")
            smooth_duck = np.convolve(duck_weights, ramp_kern, mode="same")
            samp_w = np.repeat(smooth_w, hop_length)[:min_l]
            samp_duck = np.repeat(smooth_duck, hop_length)[:min_l]
            if len(samp_w) < min_l:
                samp_w = np.pad(samp_w, (0, min_l - len(samp_w)), mode="edge")
            if len(samp_duck) < min_l:
                samp_duck = np.pad(samp_duck, (0, min_l - len(samp_duck)), mode="edge")
            yg[:min_l] = (1.0 - samp_duck) * yg[:min_l] + samp_w * yo_band[:min_l]

    # Detect rhythmic 8th/16th-note periodicity in the pick/strumming envelope (320 - 4500 Hz)
    periodic_strum_mask = np.zeros(n_est, dtype=bool)
    periodic_beat_arpeggio_mask = np.zeros(n_est, dtype=bool)
    strum_wins = 0
    arp_win_cnt = 0
    if yg.size >= 1024:
        y_strum_band = bandpass_filter(yg, sr, 320.0, 4500.0)
        strum_oenv = librosa.onset.onset_strength(y=y_strum_band, sr=sr, hop_length=hop_length)
        strum_rms = librosa.feature.rms(y=y_strum_band, hop_length=hop_length)[0]
        nf_s = min(len(strum_oenv), len(strum_rms))
        act_sr = strum_rms[strum_rms > 1e-4]
        sr_floor = max(0.0015, 0.18 * float(np.percentile(act_sr, 75))) if act_sr.size > 0 else 0.0015

        if beat_times is not None and len(beat_times) >= 4:
            beat_sec = float(np.clip(np.median(np.diff(beat_times)), 0.22, 1.40))
        else:
            beat_sec = 0.50
        beat_frames = float(beat_sec) * float(sr) / float(hop_length)
        lag_8 = max(3, int(round(0.50 * beat_frames)))
        lag_16 = max(2, int(round(0.25 * beat_frames)))
        cand_lags = sorted(
            {
                max(2, lag_16 - 1),
                lag_16,
                lag_16 + 1,
                max(3, lag_8 - 1),
                lag_8,
                lag_8 + 1,
            }
        )
        check_fast_arp = bool(beat_sec <= 0.34)
        lag_1 = max(4, int(round(1.0 * beat_frames)))
        lag_1_cands = [lag_1 - 1, lag_1, lag_1 + 1]
        req_win_len = (max(cand_lags + lag_1_cands) if check_fast_arp else max(cand_lags)) + 4
        arp_win_records: list[tuple[int, int, float]] = []

        for f0 in range(0, nf_s, win_f):
            f1 = min(nf_s, f0 + win_f)
            if (f1 - f0) <= req_win_len:
                continue
            if float(np.mean(strum_rms[f0:f1])) < sr_floor:
                continue
            seg = strum_oenv[f0:f1].astype(np.float64)
            seg_zm = seg - float(np.mean(seg))
            var = float(np.dot(seg_zm, seg_zm))
            if var <= 1e-8:
                continue
            best_ac = 0.0
            for lg in cand_lags:
                if lg < len(seg_zm) - 3:
                    a = seg_zm[:-lg]
                    b = seg_zm[lg:]
                    dn = float(np.linalg.norm(a) * np.linalg.norm(b))
                    if dn > 1e-9:
                        best_ac = max(best_ac, float(np.dot(a, b) / dn))
            if best_ac >= 0.27:
                periodic_strum_mask[f0: min(n_est, f1)] = True
                strum_wins += 1
            if check_fast_arp:
                best_ac_1 = 0.0
                for lg1 in lag_1_cands:
                    if lg1 < len(seg_zm) - 3:
                        a1 = seg_zm[:-lg1]
                        b1 = seg_zm[lg1:]
                        dn1 = float(np.linalg.norm(a1) * np.linalg.norm(b1))
                        if dn1 > 1e-9:
                            best_ac_1 = max(best_ac_1, float(np.dot(a1, b1) / dn1))
                arp_win_records.append((f0, min(n_est, f1), best_ac_1))

        if check_fast_arp and len(arp_win_records) >= 6:
            n_arp_act = len(arp_win_records)
            n_arp_strong = sum(1 for _, _, ac1 in arp_win_records if ac1 >= 0.32)
            if (float(n_arp_strong) / float(n_arp_act)) >= 0.42:
                win_flags = [ac1 >= 0.15 for _, _, ac1 in arp_win_records]
                raw_flags = list(win_flags)
                for idx_w in range(1, len(win_flags) - 1):
                    if (
                        not win_flags[idx_w]
                        and any(raw_flags[max(0, idx_w - 2) : idx_w])
                        and any(raw_flags[idx_w + 1 : min(len(raw_flags), idx_w + 3)])
                    ):
                        win_flags[idx_w] = True
                for (w0, w1, _), is_on in zip(arp_win_records, win_flags):
                    if is_on:
                        periodic_beat_arpeggio_mask[w0:w1] = True
                        arp_win_cnt += 1

    backbeat_skank_mask, skank_wins = detect_backbeat_skank_mask(
        yg,
        beat_times=beat_times,
        sr=sr,
        hop_length=hop_length,
        beats_per_bar=beats_per_bar,
        guitar_voice=guitar_voice,
    )

    return yg, periodic_strum_mask, {
        "rescued_windows": rescued_wins,
        "total_windows": total_wins,
        "periodic_strum_windows": strum_wins,
        "periodic_beat_arpeggio_mask": periodic_beat_arpeggio_mask,
        "periodic_beat_arpeggio_windows": int(arp_win_cnt),
        "backbeat_skank_mask": backbeat_skank_mask,
        "backbeat_skank_windows": skank_wins,
    }


def _extract_symbolic_hook_candidates(
    y_guitar_raw: np.ndarray,
    sr: int,
    beat_times: np.ndarray | None,
    beat_ticks: np.ndarray | None,
    midi_min: int,
    midi_max: int,
    piano_path: str | None,
    other_path: str | None,
    mix_rms: np.ndarray | None,
    mix_floor: float,
    ai_mode: bool = False,
    allow_piano_hooks: bool = True,
    piano_muted_mask: np.ndarray | None = None,
) -> tuple[list[dict], int]:
    """
    Independently extract candidate melodic hook note events (150-3200 Hz) from `piano.wav`
    and `other.wav` for symbolic splicing into `PART GUITAR`.
    When `ai_mode=True`, lowers minimum crest to `1.60` and hook onset `delta` to `0.085`
    to capture soft AI synth/brass/guitar-morph hooks in `other.wav`.
    """
    if beat_times is None or beat_ticks is None or len(beat_times) < 2:
        return [], 0

    yg_mel = bandpass_filter(y_guitar_raw, sr, 150.0, 3200.0)
    rg = librosa.feature.rms(y=yg_mel, hop_length=HOP_LENGTH)[0]
    n_frames = len(rg)
    g_pos = rg[rg > 1e-5]
    g_p85 = float(np.percentile(g_pos, 85)) if g_pos.size > 0 else 1.0

    hook_candidates = []
    active_hook_bars = set()
    n_bins = midi_max - midi_min + 1
    fmin = float(librosa.midi_to_hz(midi_min))

    raw_crest_pairs = (
        [(piano_path, 1.60), (other_path, 1.60)]
        if ai_mode
        else [(piano_path, 2.10), (other_path, 2.35)]
    )
    crest_pairs = [
        (hp, mc)
        for hp, mc in raw_crest_pairs
        if allow_piano_hooks or (hp != piano_path)
    ]
    hook_delta = 0.085 if ai_mode else 0.135
    sal_mult = 0.85 if ai_mode else 1.35
    min_h_rms = 0.0008 if ai_mode else 0.003

    for h_path, min_crest in crest_pairs:
        if not h_path or not os.path.exists(h_path):
            continue
        yh, _ = librosa.load(h_path, sr=sr, mono=True)
        min_l = min(len(y_guitar_raw), len(yh))
        yh_mel = bandpass_filter(yh[:min_l], sr, 150.0, 3200.0)
        if len(yh_mel) < len(y_guitar_raw):
            yh_mel = np.pad(yh_mel, (0, len(y_guitar_raw) - len(yh_mel)))
        rh = librosa.feature.rms(y=yh_mel, hop_length=HOP_LENGTH)[0][:n_frames]
        if float(np.max(rh)) < 0.0004:
            continue

        yh_norm = librosa.util.normalize(yh_mel)
        oenv_h = librosa.onset.onset_strength(y=yh_norm, sr=sr, hop_length=HOP_LENGTH)
        pos_h = oenv_h[oenv_h > 1e-6]
        crest_h = (
            float(np.percentile(oenv_h, 95) / (float(np.mean(pos_h)) + 1e-6))
            if pos_h.size > 0
            else 0.0
        )
        if crest_h < min_crest:
            continue

        # Identify measures and >= 0.40s gaps where hook salience exceeds guitar salience
        hook_frame_mask = np.zeros(n_frames, dtype=bool)
        if len(beat_times) >= 5:
            for m_idx in range(0, len(beat_times) - 1, 4):
                t0 = float(beat_times[m_idx])
                t1 = float(beat_times[min(m_idx + 4, len(beat_times) - 1)])
                f0 = max(0, min(n_frames - 1, int(librosa.time_to_frames(t0, sr=sr, hop_length=HOP_LENGTH))))
                f1 = max(f0 + 1, min(n_frames, int(librosa.time_to_frames(t1, sr=sr, hop_length=HOP_LENGTH))))
                g_bar = float(np.mean(rg[f0:f1]))
                h_bar = float(np.mean(rh[f0:f1]))
                if g_bar < 0.55 * g_p85 and h_bar > sal_mult * g_bar and h_bar > min_h_rms:
                    hook_frame_mask[f0:f1] = True
                    active_hook_bars.add(m_idx // 4)

        raw_gap = (rg < 0.55 * g_p85) & (rh > sal_mult * rg) & (rh > min_h_rms)
        min_gap_frames = max(1, int(round(0.40 * sr / HOP_LENGTH)))
        idx_f = 0
        while idx_f < n_frames:
            if raw_gap[idx_f]:
                j_f = idx_f + 1
                while j_f < n_frames and raw_gap[j_f]:
                    j_f += 1
                if (j_f - idx_f) >= min_gap_frames:
                    hook_frame_mask[idx_f:j_f] = True
                idx_f = j_f
            else:
                idx_f += 1

        if piano_muted_mask is not None and len(piano_muted_mask) > 0:
            pm_n = min(n_frames, len(piano_muted_mask))
            hook_frame_mask[:pm_n] &= ~piano_muted_mask[:pm_n]

        if not np.any(hook_frame_mask):
            continue

        cqt_h = np.abs(
            librosa.cqt(
                y=yh_norm,
                sr=sr,
                hop_length=HOP_LENGTH,
                fmin=fmin,
                n_bins=n_bins,
                bins_per_octave=BINS_PER_OCTAVE,
            )
        )
        rms_h_norm = librosa.feature.rms(y=yh_norm, hop_length=HOP_LENGTH)[0]
        act_rh = rms_h_norm[rms_h_norm > 1e-5]
        h_floor = float(np.percentile(act_rh, 25)) * (0.10 if ai_mode else 0.15) if act_rh.size > 0 else 0.0

        h_frames = librosa.onset.onset_detect(
            onset_envelope=oenv_h,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=hook_delta,
            wait=3,
            units="frames",
        )
        num_cqt = cqt_h.shape[1]
        for idx_on, f_on in enumerate(h_frames):
            f_on = int(np.clip(f_on, 0, min(num_cqt - 1, n_frames - 1)))
            if not hook_frame_mask[f_on]:
                continue
            t_sec = float(librosa.frames_to_time(f_on, sr=sr, hop_length=HOP_LENGTH))
            if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_h_norm, h_floor):
                continue

            f_next = int(h_frames[idx_on + 1]) if idx_on + 1 < len(h_frames) else num_cqt
            f_next = max(f_on + 1, min(f_next, num_cqt))
            f_win_end = min(f_on + 4, f_next)
            mag_slice = np.mean(cqt_h[:, f_on:f_win_end], axis=1)
            sieved = harmonic_sieve(mag_slice)
            p_bin = int(np.argmax(sieved))
            p_val = float(sieved[p_bin])
            if p_val <= 1e-8:
                continue

            p_midi = midi_min + p_bin
            peak_rms, f_rel = measure_rms_attack_and_release(rms_h_norm, f_on, f_next)
            t_rel_sec = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))
            tick_on_raw = float(np.interp(t_sec, beat_times, beat_ticks))
            tick_rel_raw = float(np.interp(t_rel_sec, beat_times, beat_ticks))
            q_tick = int(round(tick_on_raw / GRID_16TH) * GRID_16TH)
            raw_dur = max(TAP_GATE_TICKS, int(round(tick_rel_raw - tick_on_raw)))
            local_ratio = float(rh[f_on]) / max(float(rg[f_on]), 1e-6)

            hook_candidates.append(
                {
                    "tick": q_tick,
                    "tick_raw": tick_on_raw,
                    "pitches": [p_midi],
                    "raw_dur": raw_dur,
                    "rel_offset": int(f_rel - f_on),
                    "strength": p_val * min(3.0, max(1.4, local_ratio)),
                    "attack_rms": float(peak_rms),
                    "is_banjo_or_trill": False,
                    "is_hook": True,
                }
            )
            active_hook_bars.add(q_tick // (4 * TICKS_PER_BEAT))

    return hook_candidates, len(active_hook_bars)


def synthesize_ai_rhythm_pocket(
    guitar_events: list[dict],
    bass_events: list[dict],
    ticks_per_beat: int = TICKS_PER_BEAT,
    beat_times: np.ndarray | None = None,
    kick_ticks: list[int] | None = None,
) -> tuple[list[dict], int, int]:
    """
    Strategy 4 -- "Rhythm Pocket" Root-Chug Fallback for AI Midrange Dropouts:
      In AI-generated songs where midrange stems (`guitar.wav` + `other.wav`) duck out in a
      measure (`<= 1` guitar/hook note and `>= 960` ticks of empty space) while `PART BASS`
      keeps driving (`>= 2` active notes), fills at most 2 to 3 empty beat slots in that measure
      aligned to `GRID_HALF` (`960` ticks) or `GRID_4TH` (`480` ticks, staying `>= 480` ticks clear
      of any existing guitar/hook note) with root/fifth chugs (`bass_pitch + 12` plus a root+fifth
      dyad on phrase downbeats) locked to bass and kick timestamps.
    """
    if not bass_events:
        return list(guitar_events), 0, 0

    bar_ticks = 4 * int(ticks_per_beat)
    g_by_bar = {}
    for ev in guitar_events:
        b = int(ev["tick"]) // bar_ticks
        g_by_bar.setdefault(b, []).append(ev)

    b_by_bar = {}
    for ev in bass_events:
        b = int(ev["tick"]) // bar_ticks
        b_by_bar.setdefault(b, []).append(ev)

    if not b_by_bar:
        return list(guitar_events), 0, 0

    max_bar = max(max(b_by_bar.keys()), max(g_by_bar.keys()) if g_by_bar else 0)
    qualifying_bars = []
    for b in range(0, max_bar + 1):
        if beat_times is not None and (b * 4) < len(beat_times):
            if float(beat_times[b * 4]) < FIRST_GEM_MIN_SEC:
                continue
        g_notes = sorted(g_by_bar.get(b, []), key=lambda e: int(e["tick"]))
        b_notes = b_by_bar.get(b, [])
        if len(g_notes) <= 1 and len(b_notes) >= 2:
            pts = [b * bar_ticks] + [int(e["tick"]) for e in g_notes] + [(b + 1) * bar_ticks]
            max_empty_gap = max(pts[i + 1] - pts[i] for i in range(len(pts) - 1))
            if max_empty_gap >= 960:
                qualifying_bars.append(b)

    if not qualifying_bars:
        return list(guitar_events), 0, 0

    existing_ticks = sorted(set(int(ev["tick"]) for ev in guitar_events))
    kick_set = set(int(k) for k in kick_ticks) if kick_ticks else set()
    pocket_notes = []
    pocket_bars = 0

    for b in qualifying_bars:
        b_notes = sorted(b_by_bar.get(b, []), key=lambda e: int(e["tick"]))
        avail_notes = [
            ev
            for ev in b_notes
            if ((int(ev["tick"]) - b * bar_ticks) % GRID_4TH == 0)
            and all(abs(int(ev["tick"]) - gt) >= GRID_4TH for gt in existing_ticks)
        ]
        if not avail_notes:
            continue

        # Prefer half-note anchors (Beats 1 & 3) plus at most 1 kick/quarter-note anchor (2 to 3 notes/bar)
        half_notes = [ev for ev in avail_notes if ((int(ev["tick"]) - b * bar_ticks) % GRID_HALF == 0)]
        other_quarters = [ev for ev in avail_notes if ((int(ev["tick"]) - b * bar_ticks) % GRID_HALF != 0)]
        kick_quarters = [ev for ev in other_quarters if int(ev["tick"]) in kick_set]
        extra_Pool = kick_quarters if kick_quarters else other_quarters
        ordered_candidates = half_notes + extra_Pool
        max_to_add = max(1, 3 - len(g_by_bar.get(b, [])))
        chosen_notes = sorted(ordered_candidates[:max_to_add], key=lambda e: int(e["tick"]))
        if not chosen_notes:
            continue

        bar_added = False
        for n_idx, b_ev in enumerate(chosen_notes):
            t = int(b_ev["tick"])
            if any(abs(t - gt) < GRID_4TH for gt in existing_ticks):
                continue
            b_pitch = int(min(b_ev.get("pitches", [40])))
            g_root = int(np.clip(b_pitch + 12, 40, 76))
            # Place a root+fifth power chord on the downbeat of every 2nd pocket measure
            if (pocket_bars % 2 == 0) and n_idx == 0 and ((t - b * bar_ticks) == 0):
                pitches = [g_root, min(88, g_root + 7)]
            else:
                pitches = [g_root]
            dur = min(int(b_ev.get("raw_dur", GRID_8TH)), GRID_4TH)
            pocket_notes.append(
                {
                    "tick": t,
                    "tick_raw": float(t),
                    "pitches": pitches,
                    "raw_dur": max(TAP_GATE_TICKS, dur),
                    "rel_offset": 2,
                    "strength": float(b_ev.get("strength", 1.0)),
                    "attack_rms": float(b_ev.get("attack_rms", 0.5)),
                    "is_banjo_or_trill": False,
                    "is_ai_pocket": True,
                }
            )
            existing_ticks.append(t)
            bar_added = True
        if bar_added:
            pocket_bars += 1

    if not pocket_notes:
        return list(guitar_events), 0, 0

    merged = sorted(list(guitar_events) + pocket_notes, key=lambda e: int(e["tick"]))
    return merged, len(pocket_notes), pocket_bars


def enforce_riff_consistency(
    notes: list[dict],
    beat_times: np.ndarray | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
    role: str = "bass",
) -> list[dict]:
    """
    Measure-Level Riff Consistency / Self-Similarity Locking:
      - Segments candidate note events into 1-bar and 2-bar phrases.
      - Computes pairwise phrase similarity combining quantized 16th-note onset rhythm
        and relative pitch-interval contour.
      - When repeating phrases form a riff/ostinato cluster (>= 85% similarity across >= 3
        measures or >= 2 repeats of a 2-bar riff), stabilizes isolated ghost/jitter notes
        toward the cluster consensus and locks the 5-fret lane assignments across all repeats
        of that cluster so identical musical phrases always use the exact same fret colors.
    """
    if not notes or len(notes) < 4:
        return list(notes)

    bar_ticks = 4 * int(ticks_per_beat)
    grid_16th = max(1, int(ticks_per_beat) // 4)
    working_notes = [
        {**dict(n), "_riff_ev_id": ev_uid}
        for ev_uid, n in enumerate(sorted(notes, key=lambda e: int(e["tick"])))
    ]

    def _primary_pitch(ev: dict) -> int:
        p = ev.get("pitches", [60])
        return int(min(p)) if isinstance(p, (list, tuple)) and len(p) > 0 else int(ev.get("pitch", 60))

    def _compute_canonical_lanes(slot_pitches: dict[int, int]) -> dict[int, int]:
        if not slot_pitches:
            return {}
        unique_p = sorted(set(slot_pitches.values()))
        if len(unique_p) == 1:
            return {s: 1 for s in slot_pitches}
        if len(unique_p) <= 5:
            p_to_lane = {p: idx for idx, p in enumerate(unique_p)}
            return {s: p_to_lane[p] for s, p in slot_pitches.items()}
        q_edges = np.quantile(unique_p, [0.20, 0.40, 0.60, 0.80])
        return {
            s: int(np.clip(np.searchsorted(q_edges, p, side="right"), 0, 4))
            for s, p in slot_pitches.items()
        }

    def _phrase_similarity(p1: dict[int, int], p2: dict[int, int]) -> float:
        if not p1 or not p2:
            return 0.0
        s1 = sorted(p1.keys())
        s2 = sorted(p2.keys())
        max_len = float(max(len(s1), len(s2)))
        matched_pairs = []
        used_s2 = set()
        for slot1 in s1:
            best_s2 = None
            best_dist = 999
            for slot2 in s2:
                if slot2 in used_s2:
                    continue
                d = abs(slot1 - slot2)
                if d <= 1 and d < best_dist:
                    best_dist = d
                    best_s2 = slot2
            if best_s2 is not None:
                used_s2.add(best_s2)
                matched_pairs.append((slot1, best_s2, 1.0 if best_dist == 0 else 0.85))

        if not matched_pairs:
            return 0.0

        rhythm_sim = sum(w for _, _, w in matched_pairs) / max_len
        base1 = p1[s1[0]]
        base2 = p2[s2[0]]
        contour_matches = 0.0
        for slot1, slot2, _ in matched_pairs:
            iv1 = p1[slot1] - base1
            iv2 = p2[slot2] - base2
            diff_iv = abs(iv1 - iv2)
            if diff_iv == 0 or diff_iv == 12:
                contour_matches += 1.0
            elif diff_iv <= 2:
                contour_matches += 0.80
        contour_sim = contour_matches / float(len(matched_pairs))
        return 0.55 * rhythm_sim + 0.45 * contour_sim

    locked_bars = set()
    cluster_counter = 0

    # Pass 1: 2-bar phrases (phrase_bars=2, min_repeats=2 -> >= 4 measures)
    # Pass 2: 1-bar phrases (phrase_bars=1, min_repeats=3 -> >= 3 measures)
    for phrase_bars, min_repeats in [(2, 2), (1, 3)]:
        phrase_ticks = phrase_bars * bar_ticks
        phrases_by_idx = {}
        for idx_n, ev in enumerate(working_notes):
            b_idx = int(ev["tick"]) // bar_ticks
            if b_idx in locked_bars:
                continue
            p_idx = int(ev["tick"]) // phrase_ticks
            phrases_by_idx.setdefault(p_idx, []).append((idx_n, ev))

        valid_p_indices = [p_idx for p_idx, items in sorted(phrases_by_idx.items()) if len(items) >= 2]
        if len(valid_p_indices) < min_repeats:
            continue

        slot_maps = {}
        for p_idx in valid_p_indices:
            p_start = p_idx * phrase_ticks
            s_map = {}
            for _, ev in phrases_by_idx[p_idx]:
                slot = int(round((int(ev["tick"]) - p_start) / float(grid_16th)))
                s_map[slot] = _primary_pitch(ev)
            slot_maps[p_idx] = s_map

        assigned = set()
        drop_event_ids: set[int] = set()
        first_note_tick = int(working_notes[0]["tick"]) if working_notes else 0
        for i, p_anchor in enumerate(valid_p_indices):
            if p_anchor in assigned:
                continue
            cluster = [p_anchor]
            for p_cand in valid_p_indices[i + 1 :]:
                if p_cand in assigned:
                    continue
                if _phrase_similarity(slot_maps[p_anchor], slot_maps[p_cand]) >= 0.85:
                    cluster.append(p_cand)

            if len(cluster) >= min_repeats:
                cluster_counter += 1
                c_id = cluster_counter
                assigned.update(cluster)
                for p_idx in cluster:
                    for b_off in range(phrase_bars):
                        locked_bars.add(p_idx * phrase_bars + b_off)

                # Compute consensus slots and consensus pitches across the cluster
                slot_pitch_lists = {}
                for p_idx in cluster:
                    for slot, pitch_val in slot_maps[p_idx].items():
                        slot_pitch_lists.setdefault(slot, []).append(pitch_val)

                consensus_slots = {}
                anchor_smap = slot_maps.get(cluster[0], {})
                for slot, p_vals in sorted(slot_pitch_lists.items()):
                    freq = float(len(p_vals)) / float(len(cluster))
                    if freq >= 0.60:
                        vals, counts = np.unique(p_vals, return_counts=True)
                        max_c = int(np.max(counts))
                        tied_vals = [int(v) for v, c in zip(vals, counts) if int(c) == max_c]
                        if len(tied_vals) > 1 and slot in anchor_smap and int(anchor_smap[slot]) in tied_vals:
                            consensus_slots[slot] = int(anchor_smap[slot])
                        else:
                            consensus_slots[slot] = int(vals[int(np.argmax(counts))])

                canonical_lanes = _compute_canonical_lanes(consensus_slots)
                is_bass_role = str(role).lower() == "bass"
                slots_per_bar = max(1, bar_ticks // grid_16th)
                cons_base_p = (
                    consensus_slots[min(consensus_slots.keys())] if consensus_slots else 40
                )

                def _is_bass_turnaround_bar(
                    p_idx_cur: int, cluster_pos: int, member_list: list[tuple[int, dict]]
                ) -> set[int]:
                    """Return set of bar indices inside `p_idx_cur` exempted as bass turnaround fills."""
                    if not is_bass_role or not consensus_slots:
                        return set()
                    if phrase_bars == 2:
                        target_b_off = 1
                        cons_sub = {
                            s: p for s, p in consensus_slots.items() if s >= slots_per_bar
                        }
                    elif phrase_bars == 1:
                        is_4th = ((cluster_pos + 1) % 4 == 0) or (
                            (p_idx_cur - cluster[0]) % 4 == 3
                        )
                        if not is_4th:
                            return set()
                        target_b_off = 0
                        cons_sub = dict(consensus_slots)
                    else:
                        return set()

                    target_bar = p_idx_cur * phrase_bars + target_b_off
                    bar_t0 = target_bar * bar_ticks
                    bar_t1 = (target_bar + 1) * bar_ticks
                    p_start_cur = p_idx_cur * phrase_ticks
                    bar_evs = [
                        ev
                        for _, ev in member_list
                        if bar_t0 <= int(ev["tick"]) < bar_t1
                    ]
                    mem_sub = {
                        int(round((int(ev["tick"]) - p_start_cur) / float(grid_16th))): _primary_pitch(ev)
                        for ev in bar_evs
                    }
                    # Criterion 1: note count differs from consensus_slots in this bar by >= 2 notes
                    if max(abs(len(bar_evs) - len(cons_sub)), abs(len(mem_sub) - len(cons_sub))) >= 2:
                        return {target_bar}

                    # Criterion 2: >= 2 pitch-interval deviations >= 2 semitones
                    p_smap = slot_maps.get(p_idx_cur, {})
                    mem_base_p = p_smap[min(p_smap.keys())] if p_smap else cons_base_p
                    dev_cnt = 0
                    matched_cons_slots: set[int] = set()
                    for m_slot, m_pitch in sorted(mem_sub.items()):
                        c_slot = None
                        if m_slot in cons_sub:
                            c_slot = m_slot
                        else:
                            for adj_s in (m_slot - 1, m_slot + 1):
                                if adj_s in cons_sub and adj_s not in matched_cons_slots:
                                    c_slot = adj_s
                                    break
                        if c_slot is not None:
                            matched_cons_slots.add(c_slot)
                            c_pitch = cons_sub[c_slot]
                            iv_diff = abs((m_pitch - mem_base_p) - (c_pitch - cons_base_p))
                            p_diff = abs(m_pitch - c_pitch)
                            if max(iv_diff, p_diff) >= 2:
                                dev_cnt += 1
                        elif cons_sub:
                            nearest_cp = min(cons_sub.values(), key=lambda cp: abs(m_pitch - cp))
                            if abs(m_pitch - nearest_cp) >= 2:
                                dev_cnt += 1
                    if dev_cnt >= 2:
                        return {target_bar}
                    return set()

                # Stabilize member notes toward consensus and lock 5-fret lanes
                for cluster_pos, p_idx in enumerate(cluster):
                    p_start = p_idx * phrase_ticks
                    member_items = phrases_by_idx[p_idx]
                    exempt_bars = _is_bass_turnaround_bar(p_idx, cluster_pos, member_items)
                    med_rms = float(np.median([float(ev.get("attack_rms", 1.0)) for _, ev in member_items]))
                    med_strength = float(np.median([float(ev.get("strength", 1.0)) for _, ev in member_items]))
                    occupied_slots = {
                        int(round((int(ev["tick"]) - p_start) / float(grid_16th)))
                        for _, ev in member_items
                    }
                    for _idx_n, ev in member_items:
                        if (int(ev["tick"]) // bar_ticks) in exempt_bars:
                            ev["is_turnaround_exempt"] = True
                            continue
                        slot = int(round((int(ev["tick"]) - p_start) / float(grid_16th)))
                        matched_slot = slot
                        if matched_slot not in consensus_slots:
                            for adj in (slot - 1, slot + 1):
                                if adj in consensus_slots and adj not in occupied_slots:
                                    matched_slot = adj
                                    occupied_slots.discard(slot)
                                    occupied_slots.add(matched_slot)
                                    if len(ev.get("pitches", [60])) == 1:
                                        ev["tick"] = max(first_note_tick, int(p_start + matched_slot * grid_16th))
                                    break
                        if matched_slot in consensus_slots:
                            cons_p = consensus_slots[matched_slot]
                            cur_p = _primary_pitch(ev)
                            p_diff_abs = abs(cur_p - cons_p)
                            has_explicit_low_conf = (
                                ("pitch_confidence" in ev and float(ev["pitch_confidence"]) < 0.55)
                                or ("confidence" in ev and float(ev["confidence"]) < 0.55)
                                or ("prominence" in ev and float(ev["prominence"]) < 0.60)
                                or ("attack_prominence" in ev and float(ev["attack_prominence"]) < 0.60)
                                or ("attack_rms" in ev and float(ev["attack_rms"]) < 0.65 * max(med_rms, 1e-9))
                                or ("strength" in ev and float(ev["strength"]) < 0.60 * max(med_strength, 1e-9))
                            )
                            has_explicit_high_conf = (
                                ("pitch_confidence" in ev or "confidence" in ev)
                                and float(ev.get("pitch_confidence", ev.get("confidence", 0.0))) >= 0.80
                                and float(ev.get("prominence", ev.get("attack_prominence", 1.0))) >= 0.85
                            )
                            if p_diff_abs == 12:
                                should_snap_pitch = not has_explicit_high_conf
                            elif 1 <= p_diff_abs <= 2 and not is_bass_role:
                                should_snap_pitch = has_explicit_low_conf
                            else:
                                should_snap_pitch = False
                            if (
                                not ev.get("is_overtone_step", False)
                                and len(ev.get("pitches", [cur_p])) == 1
                                and should_snap_pitch
                            ):
                                ev["pitches"] = [cons_p]
                            c_lane = canonical_lanes[matched_slot]
                            # Only lock canonical lane when primary pitch matches consensus (preserving turnarounds)
                            can_lock_lane = _primary_pitch(ev) == cons_p
                            if not ev.get("is_overtone_step", False) and can_lock_lane:
                                ev["riff_cluster_id"] = c_id
                                ev["riff_slot"] = matched_slot
                                ev["locked_lane"] = c_lane
                                if "lane" in ev:
                                    ev["lane"] = c_lane
                                if "lanes" in ev and len(ev["lanes"]) == 1:
                                    ev["lanes"] = [c_lane]
                        elif len(cluster) >= 3 and float(len(slot_pitch_lists.get(slot, []))) / float(len(cluster)) <= 0.25:
                            if float(ev.get("attack_rms", 1.0)) < 0.75 * med_rms and len(member_items) > 2:
                                drop_event_ids.add(int(ev["_riff_ev_id"]))

        if drop_event_ids:
            working_notes = [
                ev for ev in working_notes if int(ev["_riff_ev_id"]) not in drop_event_ids
            ]

    for ev_clean in working_notes:
        ev_clean.pop("_riff_ev_id", None)
    working_notes.sort(key=lambda e: int(e["tick"]))
    if beat_times is not None and len(beat_times) >= 2:
        for _ev_b in working_notes:
            _b_idx = int(np.clip(int(_ev_b.get("tick", 0)) // max(1, int(ticks_per_beat)), 0, len(beat_times) - 2))
            _dt_b = float(beat_times[_b_idx + 1] - beat_times[_b_idx])
            if _dt_b > 1e-4:
                _ev_b["local_bpm"] = float(np.clip(60.0 / _dt_b, 40.0, 300.0))
    return working_notes


def detect_and_tag_trill_sequences(
    events: list[dict], max_dt_ticks: int = GRID_8TH
) -> list[dict]:
    """
    Dedicated Trill / Alternating Note Detector (v4.7):
      Scans candidate note events for rapid alternating pitch patterns (`p[i-1] == p[i+1] != p[i]`
      with `1 <= abs(p[i] - p[i-1]) <= 4` semitones across >= 3 notes, `dt <= 240` ticks),
      tags them `"is_trill": True` and `"is_banjo_or_trill": True`, and records `"trill_pair"`
      so they are protected from pitch-shimmer hysteresis and double-tap merging and map to
      alternating adjacent fret lanes (`lane_a <-> lane_b`) with HOPO flags (101).
    """
    if len(events) < 3:
        return list(events)

    evs = [dict(e, pitches=list(e.get("pitches", [60]))) for e in sorted(events, key=lambda x: float(x.get("tick_raw", x["tick"])))]
    n = len(evs)
    q_ticks = [
        int(round(float(e.get("tick_raw", e["tick"])) / float(GRID_16TH)) * GRID_16TH)
        for e in evs
    ]
    top_pitches = [int(max(e.get("pitches", [60]))) for e in evs]

    trill_indices: set[int] = set()
    i = 0
    while i <= n - 3:
        p0, p1 = top_pitches[i], top_pitches[i + 1]
        dt01 = q_ticks[i + 1] - q_ticks[i]
        if 1 <= abs(p1 - p0) <= 4 and 0 < dt01 <= max_dt_ticks:
            run_idx = [i, i + 1]
            j = i + 2
            while j < n:
                dt_step = q_ticks[j] - q_ticks[j - 1]
                expected_p = p0 if (len(run_idx) % 2 == 0) else p1
                if 0 < dt_step <= max_dt_ticks and top_pitches[j] == expected_p:
                    run_idx.append(j)
                    j += 1
                else:
                    break
            if len(run_idx) >= 3:
                pair = (min(p0, p1), max(p0, p1))
                for idx_r in run_idx:
                    trill_indices.add(idx_r)
                    evs[idx_r]["is_trill"] = True
                    evs[idx_r]["is_banjo_or_trill"] = True
                    evs[idx_r]["trill_pair"] = pair
                    evs[idx_r]["pitches"] = [top_pitches[idx_r]]
                    evs[idx_r]["tick"] = q_ticks[idx_r]
                    if int(evs[idx_r].get("raw_dur", GRID_16TH)) > dt01:
                        evs[idx_r]["raw_dur"] = max(TAP_GATE_TICKS, min(GRID_16TH, dt01))
                i = j
                continue
        i += 1

    return evs


def detect_legato_guitar_pitch_shifts(
    cqt_mag: np.ndarray,
    rms_frames: np.ndarray,
    midi_min: int,
    f_start: int,
    f_rel: int,
    f_next: int,
    initial_pitches: list[int],
    q_tick_start: int,
    tick_rel_raw: float,
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    next_onset_tick: int | None = None,
) -> list[dict]:
    """
    Legato Pitch-Shift Sustain Splitter for PART GUITAR:
      - Scans extracted monophonic guitar sustains (`dur >= 0.35s`) after the initial `90 ms` attack settle window.
      - Only splits a sustain when the original note's fundamental CQT bin drops by `>= 65%` (`<= 0.35x` of its
        initial attack energy) AND a single adjacent melodic pitch (`1 <= abs(delta_semi) <= 2` semitones,
        monophonic) rises to `>= 1.8x` the old pitch's current energy for `>= 4` consecutive frames (`>= 140 ms`).
      - Caps sustain splits to at most `1` split per sustain.
    """
    f_end = min(int(f_rel), int(f_next), int(cqt_mag.shape[1]))
    dur_sec = float(max(0, f_end - int(f_start)) * HOP_LENGTH) / float(max(1, sr))
    if dur_sec < 0.35 or cqt_mag.shape[1] == 0 or len(initial_pitches) != 1:
        return []

    settle_frames = max(3, int(round(0.090 * float(sr) / float(HOP_LENGTH))))
    min_hold_frames = max(4, int(np.ceil(0.140 * float(sr) / float(HOP_LENGTH))))
    if (f_end - int(f_start)) < (settle_frames + min_hold_frames):
        return []

    n_bins = int(cqt_mag.shape[0])
    sustain_rms_slice = (
        rms_frames[int(f_start) : min(len(rms_frames), f_end)]
        if (rms_frames is not None and len(rms_frames) > int(f_start))
        else np.array([1.0], dtype=np.float64)
    )
    sustain_med_rms = float(np.median(sustain_rms_slice)) if sustain_rms_slice.size > 0 else 0.0
    if sustain_med_rms <= 1e-7:
        return []

    raw_end_sec = float(librosa.frames_to_time(f_end, sr=sr, hop_length=HOP_LENGTH))
    tick_end_raw = float(np.interp(max(FIRST_GEM_MIN_SEC, raw_end_sec), beat_times, beat_ticks))
    bound_next_tick = float(next_onset_tick) if next_onset_tick is not None else max(tick_rel_raw, tick_end_raw)
    if (bound_next_tick - float(q_tick_start)) < float(2 * GRID_16TH):
        return []

    n_scan = f_end - int(f_start)
    sieved_mat = np.zeros((n_bins, n_scan), dtype=np.float64)
    dom_bins = np.zeros(n_scan, dtype=np.int32)
    for rel_i in range(n_scan):
        u = int(np.clip(int(f_start) + rel_i, 0, cqt_mag.shape[1] - 1))
        sv = harmonic_sieve(cqt_mag[:, u])
        sieved_mat[:, rel_i] = sv
        dom_b = int(np.argmax(sv))
        if dom_b >= 12 and float(sv[dom_b - 12]) >= 0.42 * float(sv[dom_b]):
            dom_b -= 12
        dom_bins[rel_i] = dom_b

    active_midi = int(initial_pitches[0])
    active_bin = int(np.clip(active_midi - midi_min, 0, n_bins - 1))
    init_end = min(n_scan, max(2, settle_frames))
    cur_init_energy = float(np.mean(sieved_mat[active_bin, :init_end])) if 0 <= active_bin < n_bins else 0.0
    if cur_init_energy <= 1e-7:
        return []

    prev_q_tick = int(q_tick_start)
    split_events: list[dict] = []

    rel_idx = settle_frames
    while rel_idx <= n_scan - min_hold_frames:
        cand_bin = int(dom_bins[rel_idx])
        cand_midi = int(np.clip(midi_min + cand_bin, 36, 88))
        semi_diff = abs(cand_midi - active_midi)
        if (
            1 <= semi_diff <= 2
            and all(int(dom_bins[rel_idx + k_h]) == cand_bin for k_h in range(1, min_hold_frames))
        ):
            f_abs = int(f_start) + rel_idx
            hold_rms = [
                float(rms_frames[min(f_abs + k_h, len(rms_frames) - 1)])
                for k_h in range(min_hold_frames)
            ] if (rms_frames is not None and len(rms_frames) > 0) else [sustain_med_rms]
            if min(hold_rms) >= 0.35 * sustain_med_rms:
                hold_slice = np.mean(sieved_mat[:, rel_idx : rel_idx + min_hold_frames], axis=1)
                cand_sal = float(hold_slice[cand_bin])
                act_sal = float(hold_slice[active_bin]) if 0 <= active_bin < n_bins else 0.0
                # Require original note fundamental to drop by >= 65% (<= 0.35x initial energy)
                # and new adjacent melodic pitch to be >= 1.8x old pitch energy and monophonic
                other_bins_mask = np.ones(n_bins, dtype=bool)
                for b_ex in (
                    cand_bin - 1,
                    cand_bin,
                    cand_bin + 1,
                    cand_bin - 12,
                    cand_bin + 12,
                    cand_bin + 19,
                    cand_bin + 24,
                ):
                    if 0 <= b_ex < n_bins:
                        other_bins_mask[b_ex] = False
                sec_competing = float(np.max(hold_slice[other_bins_mask])) if np.any(other_bins_mask) else 0.0
                is_monophonic = sec_competing < 0.55 * cand_sal
                if (
                    cand_sal > 1e-6
                    and act_sal <= 0.35 * cur_init_energy
                    and cand_sal >= 1.80 * max(act_sal, 1e-8)
                    and is_monophonic
                ):
                    t_tr_sec = float(librosa.frames_to_time(f_abs, sr=sr, hop_length=HOP_LENGTH))
                    if t_tr_sec >= FIRST_GEM_MIN_SEC:
                        tk_raw = float(np.interp(t_tr_sec, beat_times, beat_ticks))
                        q_tick = int(round(tk_raw / float(GRID_16TH)) * GRID_16TH)
                        if (q_tick - prev_q_tick) >= GRID_16TH and (bound_next_tick - float(q_tick)) >= float(GRID_16TH):
                            rem_dur = max(
                                TAP_GATE_TICKS,
                                int(round(max(tick_rel_raw, tick_end_raw) - float(q_tick))),
                            )
                            loc_rms = float(np.mean(hold_rms))
                            split_events.append(
                                {
                                    "tick": q_tick,
                                    "tick_raw": tk_raw,
                                    "pitches": [cand_midi],
                                    "raw_dur": rem_dur,
                                    "rel_offset": max(min_hold_frames, int(f_end - f_abs)),
                                    "strength": cand_sal,
                                    "attack_rms": loc_rms,
                                    "sub_rms": loc_rms,
                                    "pluck_ratio": 1.25,
                                    "is_banjo_or_trill": False,
                                    "is_trill": False,
                                    "is_legato_shift": True,
                                    "hopo_threshold_ticks": 160,
                                    "_sieved_vec": sieved_mat[:, rel_idx].copy(),
                                }
                            )
                            break
        rel_idx += 1

    return split_events


def detect_cqt_pitch_trills(
    cqt_mag: np.ndarray,
    midi_min: int,
    f_start: int,
    f_end: int,
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    tick_rel_raw: float | None = None,
) -> list[dict]:
    """
    Scan a sustained note segment [f_start, f_end) for legato CQT pitch oscillations
    (guitar hammer-on / pull-off trills between two pitches 1-4 semitones apart) that
    lack sharp amplitude spikes, and synthesize the alternating trill note events.
    """
    n_frames = f_end - f_start
    if n_frames < 6:
        return []

    frame_bins = []
    frame_strengths = []
    frame_sieved = []
    for f in range(f_start, f_end):
        sieved = harmonic_sieve(cqt_mag[:, f])
        b = int(np.argmax(sieved))
        frame_bins.append(b)
        frame_strengths.append(float(sieved[b]))
        frame_sieved.append(sieved)

    # Smooth 1-frame glitches and detect genuine discrete pitch oscillations of 1 to 4 semitones
    # (rejects 1-semitone vibrato/tremolo CQT bin-boundary shimmer without clear spectral dominance)
    transitions = []
    cur_bin = frame_bins[0]
    for idx in range(1, len(frame_bins)):
        b = frame_bins[idx]
        step_st = abs(b - cur_bin)
        if 1 <= step_st <= 4:
            holds_2frames = (idx + 1 < len(frame_bins) and frame_bins[idx + 1] == b)
            alternates_cleanly = (
                idx + 1 < len(frame_bins)
                and frame_bins[idx + 1] == cur_bin
                and frame_strengths[idx] >= 0.55 * max(frame_strengths[0], 1e-6)
            )
            sv_idx = frame_sieved[idx]
            dom_ratio = float(sv_idx[b]) / max(float(sv_idx[cur_bin]), 1e-8)
            if step_st == 1:
                valid_step = holds_2frames and dom_ratio >= 1.45
            else:
                valid_step = (holds_2frames or alternates_cleanly) and dom_ratio >= 1.25
            if valid_step:
                transitions.append((f_start + idx, b, frame_strengths[idx]))
                cur_bin = b

    # Group transitions into tight rapid trill runs (<= 0.45s gap between adjacent steps)
    max_gap_frames = max(6, int(round(0.45 * float(sr) / float(HOP_LENGTH))))
    trill_runs: list[list[tuple[int, int, float]]] = []
    cur_run: list[tuple[int, int, float]] = []
    for tr_item in transitions:
        if cur_run and (tr_item[0] - cur_run[-1][0]) > max_gap_frames:
            trill_runs.append(cur_run)
            cur_run = [tr_item]
        else:
            cur_run.append(tr_item)
    if cur_run:
        trill_runs.append(cur_run)

    valid_runs: list[tuple[list[tuple[int, int, float]], set[int]]] = []
    for r_tr in trill_runs:
        u_bins = {frame_bins[0], *(t[1] for t in r_tr)} if r_tr[0][0] - f_start <= max_gap_frames else {t[1] for t in r_tr}
        if len(r_tr) >= 3 and len(u_bins) == 2:
            valid_runs.append((r_tr, u_bins))
    if not valid_runs:
        return []

    best_run, unique_bins = max(valid_runs, key=lambda pair_r: len(pair_r[0]))
    pair = (midi_min + min(unique_bins), midi_min + max(unique_bins))
    trill_events = []
    for idx_tr, (f_tr, b_tr, strength) in enumerate(best_run):
        t_sec = float(librosa.frames_to_time(f_tr, sr=sr, hop_length=HOP_LENGTH))
        if t_sec < FIRST_GEM_MIN_SEC:
            continue
        tick_raw = float(np.interp(t_sec, beat_times, beat_ticks))
        q_tick = int(round(tick_raw / GRID_16TH) * GRID_16TH)
        is_last_tr = idx_tr == (len(best_run) - 1)
        tail_hold = (
            int(round(float(tick_rel_raw) - float(q_tick)))
            if (is_last_tr and tick_rel_raw is not None and (float(tick_rel_raw) - float(q_tick)) >= float(GRID_4TH))
            else GRID_16TH
        )
        keep_trill_flag = not (tail_hold >= GRID_4TH)
        trill_events.append(
            {
                "tick": q_tick,
                "tick_raw": tick_raw,
                "pitches": [midi_min + b_tr],
                "raw_dur": tail_hold,
                "rel_offset": max(3, f_end - f_tr) if tail_hold >= GRID_4TH else 3,
                "strength": strength * 1.1,
                "attack_rms": strength * 0.70,  # Legato pull-off/hammer-on transient
                "is_banjo_or_trill": keep_trill_flag,
                "is_trill": keep_trill_flag,
                "trill_pair": pair,
            }
        )
    return trill_events


def compute_macro_bar_rms(
    y_guitar: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    y_drums: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute per-measure RMS combining broadband `guitar.wav` (+ reclaimed `piano.wav`),
    upper-midrange guitar wall-of-sound (`600-4500 Hz`), and `drums.wav`.
    """
    if beat_times is None or len(beat_times) < 5 or y_guitar.size == 0:
        return np.array([], dtype=np.float64)

    n_bars = (len(beat_times) - 1) // 4
    y_hi = bandpass_filter(y_guitar, sr, 600.0, 4500.0) if y_guitar.size > 512 else y_guitar
    bar_vals = []
    for b in range(n_bars):
        t0 = float(beat_times[b * 4])
        t1 = float(beat_times[min((b + 1) * 4, len(beat_times) - 1)])
        s0 = max(0, min(len(y_guitar) - 1, int(round(t0 * sr))))
        s1 = max(s0 + 1, min(len(y_guitar), int(round(t1 * sr))))
        rgp = float(np.sqrt(np.mean(y_guitar[s0:s1] ** 2)))
        rhi = float(np.sqrt(np.mean(y_hi[s0:s1] ** 2)))
        if y_drums is not None and len(y_drums) > s0:
            sd1 = max(s0 + 1, min(len(y_drums), s1))
            rd = float(np.sqrt(np.mean(y_drums[s0:sd1] ** 2)))
        else:
            rd = 0.0
        bar_vals.append(0.15 * rgp + 0.75 * rhi + 0.10 * rd)
    return np.asarray(bar_vals, dtype=np.float64)


def detect_macro_crescendo_arc(
    bar_rms: np.ndarray | list[float],
    beat_times: np.ndarray | None = None,
) -> dict:
    """
    Long-Horizon Macro-Crescendo & 3-Stage Climax Detector (v4.7):
      Smooths per-measure `bar_rms` with a 6-to-8 measure moving window (`smooth_rms`)
      and classifies measures along a long-horizon macro-dynamic crescendo arc:
        - Stage A (`build_bars`, `is_crescendo_build`): Low-valley build starting where
          `smooth_rms < 0.55 * p90_rms` and climbing toward a plateau/climax.
        - Stage B (`plateau_bars`, `is_plateau`): First plateau where
          `0.65 * p90_rms <= bar_rms < 0.82 * p90_rms` (or `0.65 <= smooth_rms < 0.82`)
          between the rising build and the final climax.
        - Stage C (`climax_bars`, `is_climax`): Final climax / apex where
          `bar_rms >= 0.82 * p90_rms` at the peak of the macro-arc.
    """
    arr = np.asarray(bar_rms, dtype=np.float64)
    n_bars = len(arr)
    empty_res = {
        "has_macro_arc": False,
        "p90_rms": 1.0,
        "bar_rms": arr,
        "smooth_rms": arr.copy(),
        "build_bars": [],
        "plateau_bars": [],
        "climax_bars": [],
    }
    if n_bars < 8:
        return empty_res

    pos = arr[arr > 1e-4]
    if pos.size == 0:
        return empty_res

    p90_rms = float(max(np.percentile(pos, 90), 0.92 * np.percentile(pos, 95)))
    first_active_bar = next((m for m in range(n_bars) if arr[m] >= 0.15 * p90_rms), 0)
    win = 6 if n_bars >= 32 else 3
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    smooth_rms = np.convolve(
        np.pad(arr, (pad_l, pad_r), mode="edge"),
        np.ones(win, dtype=np.float64) / float(win),
        mode="valid",
    )[:n_bars]

    # Locate contiguous climax runs where bar_rms >= 0.82 * p90_rms and smooth_rms >= 0.78 * p90_rms
    is_climax_cand = (arr >= 0.82 * p90_rms) & (smooth_rms >= 0.76 * p90_rms)
    climax_runs: list[list[int]] = []
    cur: list[int] = []
    for m in range(n_bars):
        if is_climax_cand[m] or (
            cur
            and m + 1 < n_bars
            and arr[m] >= 0.80 * p90_rms
            and is_climax_cand[m + 1]
        ):
            cur.append(m)
        else:
            if len(cur) >= 2:
                climax_runs.append(cur)
            cur = []
    if len(cur) >= 2:
        climax_runs.append(cur)

    min_climax_bar = (
        max(first_active_bar + 12, int(0.30 * n_bars))
        if n_bars >= 32
        else max(first_active_bar + 4, int(0.30 * n_bars))
    )
    climax_runs = [r for r in climax_runs if r[0] >= min_climax_bar]

    if not climax_runs:
        return empty_res

    # Select the primary late/peak climax run
    best_climax = max(climax_runs, key=lambda r: (len(r), float(np.mean(arr[r])), r[0]))
    climax_start = best_climax[0]
    climax_end = best_climax[-1]
    # Extend climax_end through any immediately adjacent >= 0.82 * p90_rms bars
    while climax_end + 1 < n_bars and arr[climax_end + 1] >= 0.82 * p90_rms:
        climax_end += 1
    climax_bars = list(range(climax_start, climax_end + 1))

    # Scan backward from climax_start - 1 to identify Stage B (First Plateau: 0.65 * p90 <= bar/smooth < 0.82 * p90)
    plateau_start = climax_start
    m_scan = climax_start - 1
    while m_scan >= first_active_bar:
        if arr[m_scan] >= 0.65 * p90_rms and smooth_rms[m_scan] >= 0.65 * p90_rms:
            plateau_start = m_scan
            m_scan -= 1
        else:
            break
    plateau_bars = list(range(plateau_start, climax_start))

    # Scan backward from plateau_start - 1 through the rising build and into the dynamic valley (< 0.55 * p90_rms)
    build_end = plateau_start - 1
    if build_end < first_active_bar:
        return empty_res

    build_start = build_end
    entered_valley = (smooth_rms[build_end] < 0.55 * p90_rms) or (arr[build_end] < 0.45 * p90_rms)
    m_b = build_end - 1
    while m_b >= first_active_bar:
        if not entered_valley:
            if smooth_rms[m_b] <= smooth_rms[m_b + 1] + 0.04 * p90_rms and arr[m_b] < 0.72 * p90_rms:
                build_start = m_b
                if smooth_rms[m_b] < 0.55 * p90_rms or arr[m_b] < 0.40 * p90_rms:
                    entered_valley = True
                m_b -= 1
                continue
            break
        else:
            # Inside the low dynamic valley: continue backward while bar_rms stays in the valley
            # and stop right when the preceding measure rises out of the valley (start of the valley drop),
            # without aborting on gentle clean-guitar swells that remain deep inside the quiet valley
            # (`smooth_rms < 0.35 * p90_rms` keeps steady ~0.38-0.41x verses from being swallowed).
            if arr[m_b] < 0.35 * p90_rms:
                build_start = m_b
                if (
                    m_b > first_active_bar
                    and arr[m_b - 1] >= arr[m_b] + 0.08 * p90_rms
                    and (arr[m_b - 1] >= 0.42 * p90_rms or smooth_rms[m_b - 1] >= 0.35 * p90_rms)
                ):
                    break
                m_b -= 1
                continue
            elif smooth_rms[m_b] < 0.55 * p90_rms and smooth_rms[m_b] <= smooth_rms[m_b + 1] + 0.01 * p90_rms:
                build_start = m_b
                m_b -= 1
                continue
            elif arr[m_b] < 0.42 * p90_rms and smooth_rms[m_b] < 0.35 * p90_rms:
                build_start = m_b
                m_b -= 1
                continue
            break

    build_bars = list(range(build_start, plateau_start))
    min_build_rms = float(np.min(arr[build_bars])) if build_bars else p90_rms
    min_build_smooth = float(np.min(smooth_rms[build_bars])) if build_bars else p90_rms
    min_total_arc = 16 if n_bars >= 60 else 5
    min_climax_len = 6 if n_bars >= 60 else 2
    min_build_len = 6 if n_bars >= 60 else 3

    has_arc = bool(
        len(build_bars) >= min_build_len
        and len(climax_bars) >= min_climax_len
        and (len(build_bars) + len(plateau_bars) + len(climax_bars)) >= min_total_arc
        and (min_build_smooth < 0.55 * p90_rms or min_build_rms < 0.40 * p90_rms)
        and (min_build_rms < 0.32 * p90_rms if n_bars >= 60 else True)
        and (build_start > first_active_bar or min_build_rms >= 0.05 * p90_rms)
    )
    if not has_arc:
        return empty_res

    return {
        "has_macro_arc": True,
        "p90_rms": p90_rms,
        "bar_rms": arr,
        "smooth_rms": smooth_rms,
        "build_bars": build_bars,
        "plateau_bars": plateau_bars,
        "climax_bars": climax_bars,
    }


def apply_macro_crescendo_subdivision(
    events: list[dict],
    arc_info: dict,
    cqt_mag: np.ndarray | None = None,
    cqt_ghost_piano: np.ndarray | None = None,
    midi_min: int = 40,
    sr: int = CQT_SR,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    rms_frames: np.ndarray | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
) -> tuple[list[dict], dict]:
    """
    3-Stage Macro-Crescendo & Climax Subdivision Engine (v4.7):
      - Stage B (First Plateau, `plateau_bars`):
          * Breaks zombie sustains (`>= 480` ticks) and empty gaps (`>= 480` ticks) while local
            RMS remains `>= 0.55 * p90_rms` into steady quarter-note (`480`) and 8th-note (`240`) strums.
          * Promotes downbeat strums (`tick % 960 == 0`, Beats 1 & 3) into 2-note Power Chords (`[root, root + 7]`).
      - Stage C (Final Climax / Apex, `climax_bars`):
          * Subdivides saturated wall-of-sound sustains/gaps (`>= 480` ticks) into driving 8th-note strums (`240` ticks)
            following the CQT pitch contour (guided by reclaimed upper-register `piano.wav` CQT peaks when active).
          * Promotes strong beat strums (`tick % 480 == 0`) into 2-note Power Chords (`[root, root + 7]`).
    """
    if not arc_info or not arc_info.get("has_macro_arc", False):
        return list(events), {"added_strums": 0, "power_chords": 0}

    bar_ticks = 4 * int(ticks_per_beat)
    p90_rms = float(arc_info.get("p90_rms", 1.0))
    bar_rms = np.asarray(arc_info.get("bar_rms", []), dtype=np.float64)
    plateau_set = set(int(b) for b in arc_info.get("plateau_bars", []))
    climax_set = set(int(b) for b in arc_info.get("climax_bars", []))
    active_stage_bars = sorted(plateau_set | climax_set)
    if not active_stage_bars:
        return list(events), {"added_strums": 0, "power_chords": 0}

    first_stage_tick = min(active_stage_bars) * bar_ticks
    working = [dict(e, pitches=list(e.get("pitches", [60]))) for e in sorted(events, key=lambda x: int(x["tick"]))]

    bar_orig_counts: dict[int, int] = {}
    bar_has_zombie: set[int] = set()
    for ev_o in working:
        t0_o = int(ev_o["tick"])
        d_o = int(ev_o.get("raw_dur", TAP_GATE_TICKS))
        b0_o = t0_o // bar_ticks
        bar_orig_counts[b0_o] = bar_orig_counts.get(b0_o, 0) + 1
        if d_o >= 960:
            b1_o = (t0_o + d_o - 1) // bar_ticks
            for b_z in range(b0_o, b1_o + 1):
                bar_has_zombie.add(b_z)

    est_bpm = 120.0
    if beat_times is not None and len(beat_times) >= 2:
        med_bt = float(np.median(np.diff(beat_times)))
        if med_bt > 1e-4:
            est_bpm = float(np.clip(60.0 / med_bt, 40.0, 300.0))

    # 1. Break any zombie sustain that starts in or extends into plateau/climax bars (when sparse or sustained)
    for ev in working:
        t0 = int(ev["tick"])
        dur = int(ev.get("raw_dur", TAP_GATE_TICKS))
        b_idx = t0 // bar_ticks
        if b_idx in plateau_set or b_idx in climax_set:
            if dur >= GRID_4TH and (b_idx in bar_has_zombie or bar_orig_counts.get(b_idx, 0) < 3):
                ev["raw_dur"] = GRID_8TH if (b_idx in plateau_set) else GRID_16TH
        elif t0 < first_stage_tick and (t0 + dur) > first_stage_tick:
            if first_stage_tick // bar_ticks in bar_has_zombie or bar_orig_counts.get(first_stage_tick // bar_ticks, 0) < 3:
                ev["raw_dur"] = max(TAP_GATE_TICKS, (first_stage_tick - GRID_16TH) - t0)

    by_tick: dict[int, dict] = {int(e["tick"]): e for e in working}

    # Precompute frame RMS threshold if rms_frames is provided
    frame_thresh = 0.0
    if rms_frames is not None and len(rms_frames) > 0:
        pos_f = rms_frames[rms_frames > 1e-5]
        if pos_f.size > 0:
            frame_thresh = 0.55 * float(np.percentile(pos_f, 90))

    ghost_p90 = 0.0
    if cqt_ghost_piano is not None and cqt_ghost_piano.size > 0:
        pos_gp = cqt_ghost_piano[cqt_ghost_piano > 1e-6]
        if pos_gp.size > 0:
            ghost_p90 = float(np.percentile(pos_gp, 90))

    def _is_tick_active(t_tick: int, b_idx: int) -> bool:
        if b_idx < len(bar_rms) and float(bar_rms[b_idx]) < 0.55 * p90_rms:
            return False
        if (
            rms_frames is not None
            and beat_times is not None
            and beat_ticks is not None
            and len(beat_times) >= 2
        ):
            t_sec = float(np.interp(t_tick, beat_ticks, beat_times))
            f_idx = int(
                np.clip(
                    librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH),
                    0,
                    len(rms_frames) - 1,
                )
            )
            w0 = max(0, f_idx - 2)
            w1 = min(len(rms_frames), f_idx + 3)
            if float(np.mean(rms_frames[w0:w1])) < 0.75 * frame_thresh:
                return False
        return True

    def _pitch_at_tick(t_tick: int, prev_pitch: int) -> int:
        if (
            cqt_mag is not None
            and beat_times is not None
            and beat_ticks is not None
            and len(beat_times) >= 2
        ):
            t_sec = float(np.interp(t_tick, beat_ticks, beat_times))
            f_idx = int(
                np.clip(
                    librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH),
                    0,
                    cqt_mag.shape[1] - 1,
                )
            )
            f_win = min(cqt_mag.shape[1], f_idx + 4)

            # Check reclaimed high-register ghost piano CQT first during climax/plateau
            chosen_midi = None
            if cqt_ghost_piano is not None and f_idx < cqt_ghost_piano.shape[1]:
                gp_slice = np.mean(cqt_ghost_piano[:, f_idx : min(cqt_ghost_piano.shape[1], f_win)], axis=1)
                gp_sieved = harmonic_sieve(gp_slice)
                if len(gp_sieved) > 15:
                    hi_gp = gp_sieved[15:]  # >= MIDI 55 (G3+)
                    gp_bin_rel = int(np.argmax(hi_gp))
                    if float(hi_gp[gp_bin_rel]) >= max(1e-5, 0.45 * ghost_p90):
                        chosen_midi = midi_min + 15 + gp_bin_rel

            if chosen_midi is None:
                mag_slice = np.mean(cqt_mag[:, f_idx:f_win], axis=1)
                sieved = harmonic_sieve(mag_slice)
                if len(sieved) > 12:
                    # Focus on guitar melodic/chord root register (MIDI 48..76)
                    lo_b = 8
                    hi_b = min(len(sieved), 37)
                    sub_s = sieved[lo_b:hi_b]
                    chosen_midi = midi_min + lo_b + int(np.argmax(sub_s))
                else:
                    chosen_midi = midi_min + int(np.argmax(sieved))

            # Smooth octave jumps relative to prev_pitch so 8th-note strums flow ergonomically
            while chosen_midi - prev_pitch > 7 and chosen_midi - 12 >= 45:
                chosen_midi -= 12
            while prev_pitch - chosen_midi > 7 and chosen_midi + 12 <= 76:
                chosen_midi += 12
            return int(np.clip(chosen_midi, 45, 76))
        return int(np.clip(prev_pitch, 45, 76))

    added_strums = 0
    power_chords = 0
    last_pitch = int(min(working[-1]["pitches"])) if working else 57

    for b_idx in active_stage_bars:
        if b_idx < len(bar_rms) and float(bar_rms[b_idx]) < 0.55 * p90_rms:
            continue
        if bar_orig_counts.get(b_idx, 0) >= 3 and b_idx not in bar_has_zombie:
            continue
        m_start = b_idx * bar_ticks
        m_end = (b_idx + 1) * bar_ticks

        # Find seed pitch from any existing note in or before this bar
        prior_notes = [by_tick[t] for t in sorted(by_tick.keys()) if t <= m_end]
        if prior_notes:
            last_pitch = int(min(prior_notes[-1].get("pitches", [last_pitch])))

        if b_idx in plateau_set:
            # Stage B (First Plateau): Quarter notes (Beats 1, 2, 3, 4) + 8th pickups on Beats 2.5 & 4.5 (6 strums/bar)
            target_offsets = [0, 480, 720, 960, 1440, 1680]
            for off in target_offsets:
                t_slot = m_start + off
                if not _is_tick_active(t_slot, b_idx):
                    continue
                near_existing = [
                    t for t in by_tick.keys() if abs(t - t_slot) < GRID_8TH
                ]
                if not near_existing:
                    p_root = _pitch_at_tick(t_slot, last_pitch)
                    last_pitch = p_root
                    is_downbeat = (off % 960) == 0
                    pitches = [p_root, min(88, p_root + 7)] if is_downbeat else [p_root]
                    by_tick[t_slot] = {
                        "tick": t_slot,
                        "tick_raw": float(t_slot),
                        "pitches": pitches,
                        "raw_dur": GRID_8TH if (off in (0, 960)) else GRID_16TH,
                        "rel_offset": 10,
                        "strength": 1.2,
                        "attack_rms": 0.95 if is_downbeat else 0.80,
                        "is_banjo_or_trill": False,
                        "is_climax_strum": True,
                        "is_climax_chord": is_downbeat,
                    }
                    added_strums += 1
                    if is_downbeat:
                        power_chords += 1
                else:
                    for t_ex in near_existing:
                        ev_ex = by_tick[t_ex]
                        ev_ex["raw_dur"] = min(int(ev_ex.get("raw_dur", GRID_8TH)), GRID_8TH)
                        ev_ex["is_climax_strum"] = True
                        p_root = int(min(ev_ex.get("pitches", [last_pitch])))
                        last_pitch = p_root
                        if ((t_ex - m_start) % 960) == 0:
                            if len(ev_ex["pitches"]) == 1:
                                ev_ex["pitches"] = [p_root, min(88, p_root + 7)]
                            ev_ex["is_climax_chord"] = True
                            ev_ex["rel_offset"] = max(int(ev_ex.get("rel_offset", 10)), 10)
                            power_chords += 1

        elif b_idx in climax_set:
            # Stage C (Final Climax / Apex): Driving 8th-note strums (or quarter strums at >= 155 BPM)
            fast_climax = est_bpm >= 155.0
            target_offsets = [0, 480, 960, 1440] if fast_climax else [step * GRID_8TH for step in range(8)]
            chord_mod = GRID_HALF if fast_climax else GRID_4TH
            for off in target_offsets:
                t_slot = m_start + off
                if not _is_tick_active(t_slot, b_idx):
                    continue
                near_existing = [
                    t for t in by_tick.keys() if abs(t - t_slot) < GRID_16TH
                ]
                is_strong_beat = (off % chord_mod) == 0
                if not near_existing:
                    # Only change pitch on strong beats (every 480 ticks) so 8th strums ride cleanly on the beat chord root
                    if is_strong_beat:
                        p_root = _pitch_at_tick(t_slot, last_pitch)
                        last_pitch = p_root
                    else:
                        p_root = last_pitch
                    pitches = [p_root, min(88, p_root + 7)] if is_strong_beat else [p_root]
                    by_tick[t_slot] = {
                        "tick": t_slot,
                        "tick_raw": float(t_slot),
                        "pitches": pitches,
                        "raw_dur": GRID_16TH,
                        "rel_offset": 10,
                        "strength": 1.35,
                        "attack_rms": 1.05 if is_strong_beat else 0.85,
                        "is_banjo_or_trill": False,
                        "is_climax_strum": True,
                        "is_climax_chord": is_strong_beat,
                    }
                    added_strums += 1
                    if is_strong_beat:
                        power_chords += 1
                else:
                    for t_ex in near_existing:
                        ev_ex = by_tick[t_ex]
                        ev_ex["raw_dur"] = min(int(ev_ex.get("raw_dur", GRID_16TH)), GRID_16TH)
                        ev_ex["is_climax_strum"] = True
                        p_root = int(min(ev_ex.get("pitches", [last_pitch])))
                        last_pitch = p_root
                        if ((t_ex - m_start) % chord_mod) == 0:
                            if len(ev_ex["pitches"]) == 1:
                                ev_ex["pitches"] = [p_root, min(88, p_root + 7)]
                            ev_ex["is_climax_chord"] = True
                            ev_ex["rel_offset"] = max(int(ev_ex.get("rel_offset", 10)), 10)
                            power_chords += 1
                        else:
                            ev_ex["pitches"] = [p_root]
                            ev_ex["is_climax_chord"] = False

    out_events = [by_tick[t] for t in sorted(by_tick.keys())]
    return out_events, {"added_strums": added_strums, "power_chords": power_chords}


def _ai_ref_legato_shifts(
    cqt_mag: np.ndarray,
    rms_sub: np.ndarray,
    midi_min: int,
    n_fund_bins: int,
    f_start: int,
    f_end: int,
    cur_bin: int,
    peak_rms: float,
    q_tick_start: int,
    tick_rel_raw: float,
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    mix_rms: np.ndarray | None = None,
    mix_floor: float = 0.0,
    stem_floor: float = 0.0,
    pluck_valley_ratio: np.ndarray | None = None,
) -> list[dict]:
    """
    Legato Bass Pitch-Shift Scanner (v5.4):
      When a detected bass note spans >= 8 CQT frames (>= 480 ticks / 1 beat) and the sieved CQT
      dominant fundamental pitch shifts by 1..12 semitones (`1 <= abs(new_bin - cur_bin) <= 12`)
      and holds stable for >= 3 consecutive frames with local `rms_sub >= 0.45 * peak_rms`,
      emits legato bass note transitions quantized to `GRID_8TH` (or `GRID_16TH` if `dt >= 240` ticks).
    """
    n_frames = int(f_end - f_start)
    if n_frames < 8 or cqt_mag.shape[1] == 0:
        return []

    raw_end_sec = float(librosa.frames_to_time(f_end, sr=sr, hop_length=HOP_LENGTH))
    t_end_sec = max(FIRST_GEM_MIN_SEC, raw_end_sec - 0.022)
    tick_end_raw = float(np.interp(t_end_sec, beat_times, beat_ticks))
    max_span_ticks = max(tick_end_raw - float(q_tick_start), tick_rel_raw - float(q_tick_start))
    if max_span_ticks < float(GRID_4TH):
        return []

    n_f = max(1, min(int(n_fund_bins), cqt_mag.shape[0]))
    sal_mat = np.zeros((n_f, n_frames), dtype=np.float64)
    dom_bins = np.zeros(n_frames, dtype=np.int32)

    for rel_i in range(n_frames):
        u = int(np.clip(f_start + rel_i, 0, cqt_mag.shape[1] - 1))
        col = cqt_mag[:, u]
        sieved_u = harmonic_sieve(col)
        for b_i in range(n_f):
            v_b = float(sieved_u[b_i])
            h2_u = float(col[b_i + 12]) if (b_i + 12 < len(col)) else 0.0
            if v_b > 1e-7 and float(col[b_i]) >= 0.18 * h2_u:
                v_b += 0.68 * h2_u
                if b_i + 19 < len(col):
                    v_b += 0.30 * float(col[b_i + 19])
            sal_mat[b_i, rel_i] = v_b
        dom_bins[rel_i] = int(np.argmax(sal_mat[:, rel_i]))

    legato_events: list[dict] = []
    active_bin = int(cur_bin)
    active_start_f = int(f_start)
    prev_q_tick = int(q_tick_start)
    req_local_rms = 0.45 * float(peak_rms)

    rel_idx = 2
    while rel_idx <= n_frames - 3:
        cand_bin = int(dom_bins[rel_idx])
        if (
            1 <= abs(cand_bin - active_bin) <= 12
            and int(dom_bins[rel_idx + 1]) == cand_bin
            and int(dom_bins[rel_idx + 2]) == cand_bin
        ):
            f_abs = f_start + rel_idx
            if len(rms_sub) > 0:
                rms_win = [
                    float(rms_sub[min(f_abs + k, len(rms_sub) - 1)])
                    for k in range(3)
                ]
                loc_min_rms = min(rms_win)
                loc_mean_rms = float(np.mean(rms_win))
            else:
                loc_min_rms = float(peak_rms)
                loc_mean_rms = float(peak_rms)

            if loc_min_rms >= req_local_rms:
                cand_sal = float(np.mean(sal_mat[cand_bin, rel_idx : rel_idx + 3]))
                prev_sal = (
                    float(np.mean(sal_mat[active_bin, rel_idx : rel_idx + 3]))
                    if 0 <= active_bin < n_f
                    else 0.0
                )
                is_false_octave_ring = False
                if cand_bin == active_bin + 12 and 0 <= active_bin < cqt_mag.shape[0]:
                    init_fund = float(
                        np.mean(
                            cqt_mag[
                                active_bin,
                                active_start_f : min(cqt_mag.shape[1], active_start_f + 3),
                            ]
                        )
                    )
                    cur_fund = float(
                        np.mean(
                            cqt_mag[
                                active_bin,
                                f_abs : min(cqt_mag.shape[1], f_abs + 3),
                            ]
                        )
                    )
                    if cur_fund >= 0.40 * max(init_fund, 1e-7):
                        is_false_octave_ring = True

                if not is_false_octave_ring and cand_sal > 1e-7 and cand_sal >= 1.15 * prev_sal:
                    raw_t_sec = float(librosa.frames_to_time(f_abs, sr=sr, hop_length=HOP_LENGTH))
                    if is_onset_audible(raw_t_sec, sr, mix_rms, mix_floor, rms_sub, stem_floor):
                        t_shift_sec = max(FIRST_GEM_MIN_SEC, raw_t_sec - 0.022)
                        tick_shift_raw = float(np.interp(t_shift_sec, beat_times, beat_ticks))
                        q8 = int(round(tick_shift_raw / float(GRID_8TH)) * GRID_8TH)
                        q16 = int(round(tick_shift_raw / float(GRID_16TH)) * GRID_16TH)
                        if (q16 - prev_q_tick) >= GRID_8TH and (
                            abs(tick_shift_raw - q16) + 18.0 < abs(tick_shift_raw - q8)
                        ):
                            q_shift = q16
                        else:
                            q_shift = q8

                        if (q_shift - prev_q_tick) >= GRID_8TH and (
                            tick_end_raw - float(q_shift)
                        ) >= float(GRID_16TH):
                            if legato_events:
                                prev_d = int(legato_events[-1]["raw_dur"])
                                legato_events[-1]["raw_dur"] = max(
                                    TAP_GATE_TICKS,
                                    min(prev_d, (q_shift - prev_q_tick) - TAP_GATE_TICKS),
                                )
                            plk_val = (
                                float(pluck_valley_ratio[min(f_abs, len(pluck_valley_ratio) - 1)])
                                if (pluck_valley_ratio is not None and len(pluck_valley_ratio) > 0)
                                else 1.0
                            )
                            leg_dur = max(
                                TAP_GATE_TICKS,
                                int(round(max(tick_rel_raw, tick_end_raw) - float(q_shift))),
                            )
                            legato_events.append(
                                {
                                    "tick": q_shift,
                                    "tick_raw": float(q_shift),
                                    "pitches": [int(midi_min + cand_bin)],
                                    "raw_dur": leg_dur,
                                    "rel_offset": max(3, int(f_end - f_abs)),
                                    "strength": cand_sal,
                                    "attack_rms": loc_mean_rms,
                                    "sub_rms": loc_mean_rms,
                                    "pluck_ratio": plk_val,
                                    "is_banjo_or_trill": False,
                                    "is_trill": False,
                                    "is_legato_shift": True,
                                    "_sieved_vec": sal_mat[:, rel_idx].copy(),
                                }
                            )
                            active_bin = cand_bin
                            active_start_f = f_abs
                            prev_q_tick = q_shift
                            rel_idx += 3
                            continue
        rel_idx += 1

    return legato_events


def _ai_ref_dual_band(
    y_raw: np.ndarray,
    sr: int = CQT_SR,
    stem_floor: float | None = None,
) -> dict:
    """
    Dual-Band Bass Pluck Detection (v4.8):
      - Keeps fundamental pitch tracking (f0) and audibility gating strictly in the 35-280 Hz
        sub-band (`y_sub`) so `PART BASS` only activates when real low-end bass energy is present.
      - Computes a secondary upper-harmonic pick/finger attack onset envelope (`250-1200 Hz` bandpass
        on `bass.wav`) gated by `rms_sub >= stem_floor * 1.15`, and blends it
        (`0.60 * onset_sub + 0.40 * onset_pluck`) so repeated plucks on a ringing bass string
        aren't masked by sub-bass resonance.
      - Computes per-frame `pluck_valley_ratio` measuring local 250-1200 Hz pluck transient peaks
        relative to their preceding valley.
    """
    if y_raw.size == 0 or float(np.max(np.abs(y_raw))) <= 1e-8:
        empty = np.zeros(1, dtype=np.float64)
        return {
            "y_sub": empty,
            "y_pluck": empty,
            "rms_sub": empty,
            "rms_pluck": empty,
            "onset_sub": empty,
            "onset_pluck": empty,
            "onset_blended": empty,
            "pluck_valley_ratio": np.ones(1, dtype=np.float64),
            "stem_floor": 1e-4,
            "gate_mask": np.zeros(1, dtype=bool),
        }

    y_sub_raw = bandpass_filter(y_raw, sr, 35.0, 280.0) if y_raw.size > 256 else y_raw
    y_sub = (
        librosa.util.normalize(y_sub_raw)
        if float(np.max(np.abs(y_sub_raw))) > 1e-6
        else y_sub_raw
    )
    rms_sub = librosa.feature.rms(y=y_sub, hop_length=HOP_LENGTH)[0]
    onset_sub = librosa.onset.onset_strength(y=y_sub, sr=sr, hop_length=HOP_LENGTH)

    if stem_floor is None:
        active_sub = rms_sub[rms_sub > 1e-4]
        stem_floor = (float(np.percentile(active_sub, 20)) * 0.14) if active_sub.size > 0 else 1e-4

    y_pluck_raw = bandpass_filter(y_raw, sr, 250.0, 1200.0) if y_raw.size > 256 else y_raw
    y_pluck = (
        librosa.util.normalize(y_pluck_raw)
        if float(np.max(np.abs(y_pluck_raw))) > 1e-6
        else y_pluck_raw
    )
    rms_pluck = librosa.feature.rms(y=y_pluck, hop_length=HOP_LENGTH)[0]
    onset_pluck = librosa.onset.onset_strength(y=y_pluck, sr=sr, hop_length=HOP_LENGTH)

    n_f = min(len(onset_sub), len(onset_pluck), len(rms_sub), len(rms_pluck))
    rms_sub = rms_sub[:n_f]
    rms_pluck = rms_pluck[:n_f]
    onset_sub = onset_sub[:n_f]
    onset_pluck = onset_pluck[:n_f]

    gate_mask = rms_sub >= (float(stem_floor) * 1.15)
    sub_pos = onset_sub[onset_sub > 1e-6]
    plk_pos = onset_pluck[onset_pluck > 1e-6]
    sub_scale = float(np.percentile(sub_pos, 95)) if sub_pos.size > 0 else 1.0
    plk_scale = float(np.percentile(plk_pos, 95)) if plk_pos.size > 0 else 1.0

    sub_norm = onset_sub / max(sub_scale, 1e-8)
    plk_norm = np.where(gate_mask, onset_pluck / max(plk_scale, 1e-8), 0.0)
    onset_blended = (0.60 * sub_norm + 0.40 * plk_norm) * sub_scale

    pluck_valley_ratio = np.ones(n_f, dtype=np.float64)
    plk_med = float(np.median(rms_pluck[rms_pluck > 1e-5])) if np.any(rms_pluck > 1e-5) else 1e-4
    oenv_med = float(np.median(onset_pluck[onset_pluck > 1e-5])) if np.any(onset_pluck > 1e-5) else 1e-4
    for f_i in range(n_f):
        if not gate_mask[f_i]:
            continue
        w_pre0 = max(0, f_i - 6)
        w_pre1 = max(w_pre0 + 1, f_i)
        w_pk0 = max(0, f_i - 1)
        w_pk1 = min(n_f, f_i + 3)
        r_pk = float(np.max(rms_pluck[w_pk0:w_pk1]))
        r_val = max(float(np.min(rms_pluck[w_pre0:w_pre1])), 0.25 * plk_med, 1e-6)
        o_pk = float(np.max(onset_pluck[w_pk0:w_pk1]))
        o_val = max(float(np.min(onset_pluck[w_pre0:w_pre1])), 0.25 * oenv_med, 1e-6)
        pluck_valley_ratio[f_i] = max(r_pk / r_val, o_pk / o_val)

    return {
        "y_sub": y_sub,
        "y_pluck": y_pluck,
        "rms_sub": rms_sub,
        "rms_pluck": rms_pluck,
        "onset_sub": onset_sub,
        "onset_pluck": onset_pluck,
        "onset_blended": onset_blended,
        "pluck_valley_ratio": pluck_valley_ratio,
        "stem_floor": float(stem_floor),
        "gate_mask": gate_mask,
    }


def _ai_ref_merge_sustain(
    prev_ev: dict,
    cur_ev: dict,
    med_sec_per_tick: float = 0.5 / float(TICKS_PER_BEAT),
) -> bool:
    """
    Sub-Beat / Same-Pitch Sustain Merger Rule for PART BASS (v4.8):
      - Never merge two consecutive same-pitch bass notes (`dt >= 240` ticks) into a single sustain
        if there is a distinct `250-1200 Hz` pluck transient (`>= 1.18x` local valley) or if
        `dt >= 480` ticks (quarter-note or wider re-plucks always remain distinct playable notes).
    """
    p_prev_list = prev_ev.get("pitches", [])
    p_cur_list = cur_ev.get("pitches", [])
    if len(p_prev_list) != 1 or len(p_cur_list) != 1:
        return False

    dt = int(cur_ev["tick"]) - int(prev_ev["tick"])
    if dt <= 0 or dt >= GRID_4TH:
        return False

    dt_sec = float(dt) * float(med_sec_per_tick)
    pluck_ratio = float(cur_ev.get("pluck_ratio", 1.0))
    if dt >= GRID_8TH and pluck_ratio >= 1.18:
        return False

    p_cur = int(p_cur_list[0])
    p_prev = int(p_prev_list[0])
    same_or_oct = (p_cur == p_prev) or (abs(p_cur - p_prev) == 12 and dt <= GRID_8TH)
    if not same_or_oct or not (dt_sec < 0.185 or dt <= GRID_8TH):
        return False

    if dt <= GRID_16TH and pluck_ratio >= 1.35:
        return False

    prom_rms = float(cur_ev.get("attack_rms", 1.0)) / max(float(prev_ev.get("attack_rms", 1.0)), 1e-6)
    prom_str = float(cur_ev.get("strength", 1.0)) / max(float(prev_ev.get("strength", 1.0)), 1e-6)
    prom_ratio = max(prom_rms, prom_str)
    req_ratio = 1.75 if (dt_sec < 0.185 or dt <= GRID_16TH) else 1.45
    return bool(prom_ratio < req_ratio)


def _ai_ref_pocket_subdiv(
    events: list[dict],
    arc_info: dict | None = None,
    kick_ticks: list[int] | np.ndarray | None = None,
    rms_sub: np.ndarray | None = None,
    pluck_valley_ratio: np.ndarray | None = None,
    cqt_mag: np.ndarray | None = None,
    midi_min: int = 28,
    sr: int = CQT_SR,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
) -> tuple[list[dict], dict]:
    """
    Acoustic Pocket Re-Plucking, Macro-Crescendo Bass Subdivision & Harmonic Overtone Engine (v4.8):
      1. Pocket Sustain Re-Plucking (Gated by Active Bass Energy):
         Whenever a PART BASS note sustains across >= 960 ticks (2+ beats) while local 35-280 Hz
         bass RMS stays strong (>= 0.50 * p90_sub_rms), checks quarter/8th slots (`tick % 240 == 0`,
         spaced >= 480 ticks in normal bars or >= 240 ticks in loud bars) inside that sustain where
         `bass.wav` shows a 250-1200 Hz pluck attack (>= 1.18x valley) OR a kick-locked sub-bass
         pulse (`kick_ticks` coinciding with active bass attack), splitting the sustain and
         re-triggering a playable bass note.
      2. Macro-Crescendo Plateau & Climax Bass Pulse:
         - In `plateau_bars` (where bass sub-band RMS >= 0.45 * p90_sub_rms): subdivides passive
           bass sustains or active gaps >= 960 ticks into steady quarter-note (480-tick) bass pulses.
         - In `climax_bars` (where bass sub-band RMS >= 0.50 * p90_sub_rms): subdivides passive
           bass sustains or active gaps >= 480 ticks into driving quarter-note (480) and 8th-note (240)
           bass chugs with crisp 60-120 tick releases instead of wall-to-wall sustains.
      3. Harmonic Octave / Fifth Lane Variation on Held Pedals:
         When PART BASS plays >= 4 consecutive notes on the exact same pitch within a measure during
         active/loud sections (`sub_rms >= 0.55 * p90_sub_rms`), inspects `bass.wav`'s CQT energy at
         the Fifth (`f0 + 7`) and Octave (`f0 + 12`) on accented beats (`tick % 960 == 0`), stepping
         up by `+7` or `+12` semitones only when harmonic overtone energy >= 0.40 * fundamental_energy.
    """
    if not events:
        return [], {"pocket_replucks": 0, "crescendo_pulses": 0, "overtone_steps": 0}

    bar_ticks = 4 * int(ticks_per_beat)
    working = [
        dict(e, pitches=list(e.get("pitches", [40])))
        for e in sorted(events, key=lambda x: int(x["tick"]))
    ]

    # Determine p90_sub_rms from rms_sub array or event attack_rms fallback
    if rms_sub is not None and len(rms_sub) > 0:
        pos_sub = rms_sub[rms_sub > 1e-4]
        p90_sub_rms = float(np.percentile(pos_sub, 90)) if pos_sub.size > 0 else 1.0
    else:
        ev_rms_vals = [float(e.get("sub_rms", e.get("attack_rms", 0.8))) for e in working]
        p90_sub_rms = float(np.percentile(ev_rms_vals, 90)) if ev_rms_vals else 1.0
        p90_sub_rms = max(p90_sub_rms, 1e-4)

    kick_set = [int(k) for k in kick_ticks] if kick_ticks is not None else []
    plateau_set = set(int(b) for b in (arc_info or {}).get("plateau_bars", []))
    climax_set = set(int(b) for b in (arc_info or {}).get("climax_bars", []))

    def _tick_to_frame(t_tick: int, max_f: int) -> int:
        if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2:
            t_sec = float(np.interp(t_tick, beat_ticks, beat_times))
        else:
            t_sec = (float(t_tick) / float(ticks_per_beat)) * 0.5
        return int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH), 0, max(0, max_f - 1)))

    def _local_sub_rms(t_tick: int, fallback_ev: dict | None = None) -> float:
        if rms_sub is not None and len(rms_sub) > 0:
            f_i = _tick_to_frame(t_tick, len(rms_sub))
            w0 = max(0, f_i - 2)
            w1 = min(len(rms_sub), f_i + 3)
            return float(np.mean(rms_sub[w0:w1]))
        if fallback_ev is not None:
            return float(fallback_ev.get("sub_rms", fallback_ev.get("attack_rms", p90_sub_rms * 0.75)))
        return p90_sub_rms * 0.75

    def _bar_sub_rms(b_idx: int, bar_evs: list[dict] | None = None) -> float:
        if rms_sub is not None and len(rms_sub) > 0:
            f0 = _tick_to_frame(b_idx * bar_ticks, len(rms_sub))
            f1 = max(f0 + 1, _tick_to_frame((b_idx + 1) * bar_ticks, len(rms_sub)) + 1)
            return float(np.mean(rms_sub[f0 : min(len(rms_sub), f1)]))
        if bar_evs:
            return float(np.mean([float(e.get("sub_rms", e.get("attack_rms", p90_sub_rms * 0.75))) for e in bar_evs]))
        return p90_sub_rms * 0.75

    def _local_pluck_ratio(t_tick: int, fallback_ev: dict | None = None) -> float:
        if pluck_valley_ratio is not None and len(pluck_valley_ratio) > 0:
            f_i = _tick_to_frame(t_tick, len(pluck_valley_ratio))
            w0 = max(0, f_i - 1)
            w1 = min(len(pluck_valley_ratio), f_i + 2)
            return float(np.max(pluck_valley_ratio[w0:w1]))
        if fallback_ev is not None:
            return float(fallback_ev.get("pluck_ratio", 1.0))
        return 1.0

    def _is_kick_locked(t_tick: int) -> bool:
        return any(abs(t_tick - kt) <= 60 for kt in kick_set)

    pocket_replucks = 0
    crescendo_pulses = 0
    overtone_steps = 0

    def _bass_pitch_at_tick(t_tick: int, fallback_pitch: int) -> int:
        if cqt_mag is not None and cqt_mag.shape[0] >= 12 and cqt_mag.shape[1] > 0:
            if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2:
                t_sec_p = float(np.interp(t_tick, beat_ticks, beat_times))
            else:
                t_sec_p = (float(t_tick) / float(ticks_per_beat)) * 0.5
            f_slot = int(np.clip(round(t_sec_p * float(sr) / float(HOP_LENGTH)), 0, cqt_mag.shape[1] - 1))
            f_w = min(cqt_mag.shape[1], f_slot + 3)
            mag_slice = np.mean(cqt_mag[:, f_slot:f_w], axis=1)
            sieved = harmonic_sieve(mag_slice)
            n_fund = min(35, len(sieved))
            salience = np.zeros(n_fund, dtype=np.float64)
            for b_i in range(n_fund):
                val_b = float(sieved[b_i])
                h2_val = float(mag_slice[b_i + 12]) if (b_i + 12 < len(mag_slice)) else 0.0
                if val_b > 1e-7 and float(mag_slice[b_i]) >= 0.18 * h2_val:
                    val_b += 0.68 * h2_val
                    if b_i + 19 < len(mag_slice):
                        val_b += 0.30 * float(mag_slice[b_i + 19])
                salience[b_i] = val_b
            if float(np.max(salience)) > 1e-6:
                cand_b = int(np.argmax(salience))
                cand_p = midi_min + cand_b
                if (
                    cand_p - fallback_pitch > 7
                    and (cand_b - 12) >= 0
                    and float(mag_slice[cand_b - 12]) >= 0.35 * float(mag_slice[cand_b])
                ):
                    cand_p -= 12
                return int(np.clip(cand_p, 28, 62))
        return int(np.clip(fallback_pitch, 28, 62))

    # --- 1. Pocket Sustain Re-Plucking (Gated by Active Bass Energy >= 0.50 * p90_sub_rms) ---
    by_tick: dict[int, dict] = {int(e["tick"]): e for e in working}
    sorted_ticks = sorted(by_tick.keys())

    for idx_e, t_start in enumerate(sorted_ticks):
        ev = by_tick[t_start]
        if ev.get("is_guitar_crossover", False):
            continue
        raw_dur = int(ev.get("raw_dur", TAP_GATE_TICKS))
        next_t = sorted_ticks[idx_e + 1] if (idx_e + 1 < len(sorted_ticks)) else (t_start + raw_dur)
        span_end = min(t_start + raw_dur, next_t)
        b_cur = t_start // bar_ticks
        if (span_end - t_start) < GRID_HALF and raw_dur < GRID_HALF:
            continue
        # Plateau and Climax bars are handled by Stage 2 below
        if b_cur in plateau_set or b_cur in climax_set:
            continue

        bar_r = _bar_sub_rms(b_cur, [ev])
        min_step = GRID_8TH if (bar_r >= 0.70 * p90_sub_rms) else GRID_4TH
        last_trig = t_start
        p_root = int(min(ev.get("pitches", [40])))

        cand_t = ((t_start // GRID_8TH) + 1) * GRID_8TH
        added_in_span: list[int] = []
        while cand_t <= span_end - GRID_8TH:
            if (cand_t - last_trig) >= min_step and (next_t - cand_t) >= GRID_8TH:
                loc_sub = _local_sub_rms(cand_t, ev)
                if loc_sub >= 0.50 * p90_sub_rms:
                    plk_r = _local_pluck_ratio(cand_t, ev)
                    kick_hit = _is_kick_locked(cand_t) and ((cand_t % GRID_4TH == 0) or plk_r >= 1.08)
                    if plk_r >= 1.18 or kick_hit:
                        if cand_t not in by_tick:
                            p_slot = _bass_pitch_at_tick(cand_t, p_root)
                            p_root = p_slot
                            by_tick[cand_t] = {
                                "tick": cand_t,
                                "tick_raw": float(cand_t),
                                "pitches": [p_slot],
                                "raw_dur": GRID_8TH,
                                "rel_offset": 4,
                                "strength": float(ev.get("strength", 1.0)),
                                "attack_rms": loc_sub,
                                "sub_rms": loc_sub,
                                "pluck_ratio": plk_r,
                                "is_banjo_or_trill": False,
                                "is_pocket_repluck": True,
                            }
                            added_in_span.append(cand_t)
                            last_trig = cand_t
                            pocket_replucks += 1
            cand_t += GRID_8TH

        if added_in_span:
            chain_ticks = [t_start] + added_in_span
            for c_i, ct in enumerate(chain_ticks):
                lim_t = chain_ticks[c_i + 1] if (c_i + 1 < len(chain_ticks)) else span_end
                avail = max(TAP_GATE_TICKS, (lim_t - ct) - GRID_16TH)
                by_tick[ct]["raw_dur"] = min(int(by_tick[ct].get("raw_dur", avail)), avail)

    # --- 2. Macro-Crescendo Plateau & Climax Bass Pulse ---
    active_macro_bars = sorted(plateau_set | climax_set)
    if active_macro_bars:
        first_macro_tick = min(active_macro_bars) * bar_ticks
        # Clamp any pre-plateau sustain extending into the plateau/climax
        for t_k, ev_k in list(by_tick.items()):
            if t_k < first_macro_tick and (t_k + int(ev_k.get("raw_dur", TAP_GATE_TICKS))) > first_macro_tick:
                ev_k["raw_dur"] = max(TAP_GATE_TICKS, (first_macro_tick - GRID_16TH) - t_k)

        last_bass_pitch = 40
        for b_idx in active_macro_bars:
            m_start = b_idx * bar_ticks
            m_end = (b_idx + 1) * bar_ticks
            bar_existing = [by_tick[t] for t in sorted(by_tick.keys()) if m_start <= t < m_end]
            prior_existing = [by_tick[t] for t in sorted(by_tick.keys()) if t < m_end]
            if prior_existing:
                last_bass_pitch = int(min(prior_existing[-1].get("pitches", [last_bass_pitch])))

            bar_r = _bar_sub_rms(b_idx, bar_existing)
            if b_idx in plateau_set:
                if bar_r < 0.45 * p90_sub_rms:
                    continue
                # Stage B (Plateau): Subdivide passive sustains or active gaps >= 960 ticks into steady quarter-note (480-tick) bass pulses
                for off in (0, 480, 960, 1440):
                    t_slot = m_start + off
                    loc_r = _local_sub_rms(t_slot, bar_existing[0] if bar_existing else None)
                    if loc_r < 0.45 * p90_sub_rms:
                        continue
                    near_t = [t for t in by_tick.keys() if abs(t - t_slot) < GRID_8TH]
                    if not near_t:
                        p_cur = _bass_pitch_at_tick(t_slot, last_bass_pitch)
                        last_bass_pitch = p_cur
                        by_tick[t_slot] = {
                            "tick": t_slot,
                            "tick_raw": float(t_slot),
                            "pitches": [p_cur],
                            "raw_dur": GRID_8TH,
                            "rel_offset": 4,
                            "strength": 1.1,
                            "attack_rms": loc_r,
                            "sub_rms": loc_r,
                            "pluck_ratio": _local_pluck_ratio(t_slot),
                            "is_banjo_or_trill": False,
                            "is_bass_crescendo_pulse": True,
                        }
                        crescendo_pulses += 1
                    else:
                        for t_ex in near_t:
                            by_tick[t_ex]["raw_dur"] = min(int(by_tick[t_ex].get("raw_dur", GRID_8TH)), GRID_8TH)
                            last_bass_pitch = int(min(by_tick[t_ex].get("pitches", [last_bass_pitch])))

            elif b_idx in climax_set:
                if bar_r < 0.50 * p90_sub_rms:
                    continue
                # Stage C (Climax): Subdivide passive sustains or active gaps >= 480 ticks into driving quarter-note (480)
                # and 8th-note (240) bass chugs with crisp 60-120 tick releases
                for step in range(8):
                    off = step * GRID_8TH
                    t_slot = m_start + off
                    is_quarter = (off % GRID_4TH) == 0
                    loc_r = _local_sub_rms(t_slot, bar_existing[0] if bar_existing else None)
                    if loc_r < 0.50 * p90_sub_rms:
                        continue
                    if not is_quarter:
                        plk_r = _local_pluck_ratio(t_slot)
                        if not (
                            bar_r >= 0.65 * p90_sub_rms
                            or loc_r >= 0.60 * p90_sub_rms
                            or plk_r >= 1.15
                            or _is_kick_locked(t_slot)
                        ):
                            continue
                    near_t = [t for t in by_tick.keys() if abs(t - t_slot) < GRID_16TH]
                    if not near_t:
                        p_cur = _bass_pitch_at_tick(t_slot, last_bass_pitch)
                        last_bass_pitch = p_cur
                        by_tick[t_slot] = {
                            "tick": t_slot,
                            "tick_raw": float(t_slot),
                            "pitches": [p_cur],
                            "raw_dur": TAP_GATE_TICKS if not is_quarter else GRID_16TH,
                            "rel_offset": 4,
                            "strength": 1.2,
                            "attack_rms": loc_r,
                            "sub_rms": loc_r,
                            "pluck_ratio": _local_pluck_ratio(t_slot),
                            "is_banjo_or_trill": False,
                            "is_bass_crescendo_pulse": True,
                        }
                        crescendo_pulses += 1
                    else:
                        for t_ex in near_t:
                            by_tick[t_ex]["raw_dur"] = min(
                                int(by_tick[t_ex].get("raw_dur", GRID_16TH)),
                                GRID_16TH if is_quarter else TAP_GATE_TICKS,
                            )
                            last_bass_pitch = int(min(by_tick[t_ex].get("pitches", [last_bass_pitch])))

    # --- 3. Harmonic Octave / Fifth Lane Variation on Held Pedals ---
    out_events = [by_tick[t] for t in sorted(by_tick.keys())]
    bars_map: dict[int, list[dict]] = {}
    for ev in out_events:
        if ev.get("is_guitar_crossover", False):
            continue
        bars_map.setdefault(int(ev["tick"]) // bar_ticks, []).append(ev)

    def _overtone_energies(ev: dict, pitch_f0: int) -> tuple[float, float, float]:
        if "f0_energy" in ev or "fifth_energy" in ev or "octave_energy" in ev:
            f0_e = float(ev.get("f0_energy", 1.0))
            fifth_e = float(ev.get("fifth_energy", 0.0))
            oct_e = float(ev.get("octave_energy", 0.0))
            return f0_e, fifth_e, oct_e
        if cqt_mag is not None and cqt_mag.shape[0] > 12 and cqt_mag.shape[1] > 0:
            b0 = int(pitch_f0) - int(midi_min)
            if 0 <= b0 < cqt_mag.shape[0]:
                f_i = _tick_to_frame(int(ev["tick"]), cqt_mag.shape[1])
                f_w = min(cqt_mag.shape[1], f_i + 4)
                ms = cqt_mag[:, f_i:f_w]
                f0_e = float(np.mean(ms[b0]))
                e_p7 = float(np.max(ms[b0 + 7])) if (b0 + 7 < cqt_mag.shape[0]) else 0.0
                e_p19 = float(np.max(ms[b0 + 19])) if (b0 + 19 < cqt_mag.shape[0]) else 0.0
                fifth_e = max(e_p7, 0.85 * e_p19)
                oct_e = float(np.max(ms[b0 + 12])) if (b0 + 12 < cqt_mag.shape[0]) else 0.0
                return f0_e, fifth_e, oct_e
        return 1.0, 0.0, 0.0

    for b_idx, b_evs in sorted(bars_map.items()):
        if len(b_evs) < 4:
            continue
        bar_r = _bar_sub_rms(b_idx, b_evs)
        if bar_r < 0.55 * p90_sub_rms:
            continue

        # Identify runs of >= 4 consecutive notes on the exact same pitch within this measure
        i = 0
        n_b = len(b_evs)
        while i <= n_b - 4:
            p0 = int(min(b_evs[i].get("pitches", [40])))
            j = i + 1
            while j < n_b and int(min(b_evs[j].get("pitches", [40]))) == p0:
                j += 1
            run_len = j - i
            if run_len >= 4:
                for k in range(i, j):
                    ev_k = b_evs[k]
                    t_k = int(ev_k["tick"])
                    if (t_k % 960) == 0:
                        loc_r = _local_sub_rms(t_k, ev_k)
                        if loc_r < 0.55 * p90_sub_rms:
                            continue
                        f0_e, fifth_e, oct_e = _overtone_energies(ev_k, p0)
                        if f0_e > 1e-8 and max(fifth_e, oct_e) >= 0.40 * f0_e:
                            step_semitones = 12 if (oct_e >= fifth_e and oct_e >= 0.40 * f0_e) else 7
                            ev_k["pitches"] = [min(62, p0 + step_semitones)]
                            ev_k["is_overtone_step"] = True
                            ev_k.pop("locked_lane", None)
                            ev_k.pop("riff_cluster_id", None)
                            ev_k.pop("riff_slot", None)
                            overtone_steps += 1
                i = j
            else:
                i += 1

    return out_events, {
        "pocket_replucks": pocket_replucks,
        "crescendo_pulses": crescendo_pulses,
        "overtone_steps": overtone_steps,
    }


def _safe_normalize(sig: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Safely peak-normalize `sig` to `[-1, 1]` without crashing on empty arrays or amplifying `< floor` stopband dust."""
    arr = np.asarray(sig, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    pk = float(np.max(np.abs(clean)))
    if not np.isfinite(pk) or pk < float(floor):
        return np.zeros_like(clean, dtype=np.float32)
    return (clean / pk).astype(np.float32)


def build_stereo_spotlight_guitar_signal(
    wav_path: str,
    sr: int = CQT_SR,
    win_sec: float = 1.0,
    guitar_voice: str = "auto",
    out_stereo_channels: dict | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """
    Stereo Left/Right Riff Spotlight Selector for Dual-Guitar Mixes:
      - Evaluates `300-3800 Hz` melodic pluck flux weighted by spectral tonality and
        `400-2800 Hz` pitch-movement in `1.0s` windows (`50 ms` crossfade) so wet spring-reverb
        or sustained lead lines win over dry percussive rhythm strums.
      - Uses channel-weighted stereo onset strength (`w_L * oenv_L + (1 - w_L) * oenv_R`)
        whenever Left or Right is spotlighted (`>= 0.72` / `<= 0.28`) to prevent opposite-channel
        rhythm strums or bleed from leaking back in via `max(oenv_L, oenv_R)`.
    """
    gv = str(guitar_voice or "auto").strip().lower()
    stats = {
        "is_stereo_split": False,
        "lr_corr": 1.0,
        "left_wins": 0,
        "right_wins": 0,
        "total_wins": 0,
        "panned_lead_isolated": False,
        "lead_side": "",
        "rhythm_alpha": 0.0,
    }
    try:
        y_st, _ = librosa.load(wav_path, sr=sr, mono=False)
    except Exception:
        y_mono, _ = librosa.load(wav_path, sr=sr, mono=True)
        return y_mono, None, stats

    if y_st.ndim < 2 or y_st.shape[0] < 2 or y_st.shape[1] < 2048:
        y_mono = y_st if y_st.ndim == 1 else np.mean(y_st, axis=0)
        return y_mono.astype(np.float32), None, stats

    y_L = y_st[0].astype(np.float32)
    y_R = y_st[1].astype(np.float32)
    if out_stereo_channels is not None:
        out_stereo_channels["y_L"] = y_L
        out_stereo_channels["y_R"] = y_R
    y_M = (0.5 * (y_L + y_R)).astype(np.float32)

    rms_L = float(np.sqrt(np.mean(y_L * y_L)))
    rms_R = float(np.sqrt(np.mean(y_R * y_R)))
    if rms_L < 1e-5 or rms_R < 1e-5:
        return y_M, None, stats

    if float(np.std(y_L)) < 1e-6 or float(np.std(y_R)) < 1e-6:
        corr = 1.0
    else:
        corr = float(np.corrcoef(y_L, y_R)[0, 1])
        if not np.isfinite(corr):
            corr = 1.0
    stats["lr_corr"] = round(corr, 3)

    if gv in ("left", "right") and corr < 0.92:
        stats["is_stereo_split"] = True
        lead_is_left = (gv == "left")
        y_dom, y_sub = (y_L, y_R) if lead_is_left else (y_R, y_L)
        sub_energy = float(np.dot(y_sub, y_sub))
        alpha = float(np.clip(float(np.dot(y_dom, y_sub)) / max(sub_energy, 1e-12), 0.0, 1.0))
        cancel_hi = 0.65
        if alpha >= 0.20:
            y_dom_lo = bandpass_filter(y_dom, sr, 75.0, 600.0)
            y_sub_lo = bandpass_filter(y_sub, sr, 75.0, 600.0)
            y_dom_hi = highpass_filter(y_dom, sr, 600.0)
            y_sub_hi = highpass_filter(y_sub, sr, 600.0)
            y_lead = (
                (y_dom_lo - 0.45 * alpha * y_sub_lo)
                + (y_dom_hi - cancel_hi * alpha * y_sub_hi)
            ).astype(np.float32)
        else:
            y_lead = y_dom.copy()
        if float(np.sqrt(np.mean(y_lead * y_lead))) >= 0.004:
            y_lead_mel = bandpass_filter(y_lead, sr, 85.0, 3800.0)
            oenv_lead = librosa.onset.onset_strength(
                y=_safe_normalize(y_lead_mel), sr=sr, hop_length=HOP_LENGTH
            )
            stats["panned_lead_isolated"] = True
            stats["lead_side"] = "Left" if lead_is_left else "Right"
            stats["rhythm_alpha"] = round(alpha, 3)
            stats["rhythm_cancel_hi"] = cancel_hi
            return y_lead, oenv_lead, stats

    if corr >= 0.85:
        return y_M, None, stats

    stats["is_stereo_split"] = True
    y_L_mel = bandpass_filter(y_L, sr, 300.0, 3800.0)
    y_R_mel = bandpass_filter(y_R, sr, 300.0, 3800.0)
    y_L_hi = bandpass_filter(y_L, sr, 400.0, 2800.0)
    y_R_hi = bandpass_filter(y_R, sr, 400.0, 2800.0)

    oenv_L = librosa.onset.onset_strength(y=_safe_normalize(y_L_mel), sr=sr, hop_length=HOP_LENGTH)
    oenv_R = librosa.onset.onset_strength(y=_safe_normalize(y_R_mel), sr=sr, hop_length=HOP_LENGTH)
    sf_L = librosa.feature.spectral_flatness(y=y_L_mel, hop_length=HOP_LENGTH)[0]
    sf_R = librosa.feature.spectral_flatness(y=y_R_mel, hop_length=HOP_LENGTH)[0]
    cent_L = librosa.feature.spectral_centroid(y=y_L_hi, sr=sr, hop_length=HOP_LENGTH)[0]
    cent_R = librosa.feature.spectral_centroid(y=y_R_hi, sr=sr, hop_length=HOP_LENGTH)[0]

    n_samp = len(y_M)
    win_samp = max(2048, int(round(float(win_sec) * float(sr))))
    fade_samp = min(win_samp // 4, max(64, int(round(0.050 * float(sr)))))
    w_L = np.full(n_samp, 0.50, dtype=np.float32)
    rhy_mute = np.zeros(n_samp, dtype=bool) if gv == "rhythm_counter" else None

    for w0 in range(0, n_samp, win_samp):
        w1 = min(n_samp, w0 + win_samp)
        f0 = int(w0 // HOP_LENGTH)
        f1 = max(f0 + 1, int(w1 // HOP_LENGTH))
        seg_L = y_L_mel[w0:w1]
        seg_R = y_R_mel[w0:w1]
        r_l = float(np.sqrt(np.mean(seg_L * seg_L))) if seg_L.size > 0 else 0.0
        r_r = float(np.sqrt(np.mean(seg_R * seg_R))) if seg_R.size > 0 else 0.0
        if max(r_l, r_r) < 1e-4:
            continue
        stats["total_wins"] += 1
        fl_l = oenv_L[f0 : min(len(oenv_L), f1)]
        fl_r = oenv_R[f0 : min(len(oenv_R), f1)]
        contrast_l = (float(np.percentile(fl_l, 85)) - float(np.median(fl_l))) * (r_l ** 0.5) if fl_l.size > 1 else r_l
        contrast_r = (float(np.percentile(fl_r, 85)) - float(np.median(fl_r))) * (r_r ** 0.5) if fl_r.size > 1 else r_r

        if gv != "rhythm_pocket":
            sf_seg_l = sf_L[f0 : min(len(sf_L), f1)]
            sf_seg_r = sf_R[f0 : min(len(sf_R), f1)]
            ton_l = float(np.clip(1.0 - float(np.median(sf_seg_l)), 0.10, 1.0)) if sf_seg_l.size > 0 else 0.5
            ton_r = float(np.clip(1.0 - float(np.median(sf_seg_r)), 0.10, 1.0)) if sf_seg_r.size > 0 else 0.5
            c_seg_l = cent_L[f0 : min(len(cent_L), f1)]
            c_seg_r = cent_R[f0 : min(len(cent_R), f1)]
            move_l = (
                float(np.clip(float(np.median(np.abs(np.diff(c_seg_l)))) / max(float(np.median(c_seg_l)), 200.0), 0.0, 0.50))
                if c_seg_l.size > 1
                else 0.0
            )
            move_r = (
                float(np.clip(float(np.median(np.abs(np.diff(c_seg_r)))) / max(float(np.median(c_seg_r)), 200.0), 0.0, 0.50))
                if c_seg_r.size > 1
                else 0.0
            )
            mv_w = 0.45 if gv == "lead_priority" else 0.20
            score_l = contrast_l * (0.70 + 0.30 * ton_l + mv_w * move_l)
            score_r = contrast_r * (0.70 + 0.30 * ton_r + mv_w * move_r)
        else:
            score_l = contrast_l
            score_r = contrast_r

        if score_l >= 1.18 * max(score_r, 1e-7):
            if gv == "rhythm_counter":
                w_L[w0:w1] = 0.0 if (r_r < max(0.004, 0.12 * r_l)) else 0.18
                if rhy_mute is not None and r_r < max(0.004, 0.12 * r_l):
                    rhy_mute[w0:w1] = True
                stats["right_wins"] += 1
            else:
                w_L[w0:w1] = 0.82
                stats["left_wins"] += 1
        elif score_r >= 1.18 * max(score_l, 1e-7):
            if gv == "rhythm_counter":
                w_L[w0:w1] = 1.0 if (r_l < max(0.004, 0.12 * r_r)) else 0.82
                if rhy_mute is not None and r_l < max(0.004, 0.12 * r_r):
                    rhy_mute[w0:w1] = True
                stats["left_wins"] += 1
            else:
                w_L[w0:w1] = 0.18
                stats["right_wins"] += 1

    # Conservative whole-stem subtraction when one channel carries a strongly dominant panned lead,
    # with an inversion guard if raw energy/RMS caused a loud dark rhythm wall to win over a brighter melodic opposite channel.
    dom_wins = max(stats["left_wins"], stats["right_wins"])
    sub_wins = min(stats["left_wins"], stats["right_wins"])
    req_dom_frac = 0.60 if gv == "lead_priority" else 0.65
    req_dom_mult = 3.0 if gv == "lead_priority" else 4.0
    req_rms_ratio = 0.88 if gv == "lead_priority" else 0.95
    min_corr_iso = 0.35 if gv == "lead_priority" else 0.40
    if (
        gv not in ("rhythm_pocket", "rhythm_counter")
        and stats["total_wins"] >= 20
        and corr < 0.85
        and (float(dom_wins) / float(stats["total_wins"])) >= req_dom_frac
        and dom_wins >= req_dom_mult * max(sub_wins, 1)
    ):
        cand_left = stats["left_wins"] > stats["right_wins"]
        lead_is_left = cand_left
        inverted_side = False

        def _stereo_ch_spec_feats(sig: np.ndarray) -> tuple[float, float, float]:
            S_ch = np.abs(librosa.stft(sig, n_fft=2048, hop_length=HOP_LENGTH))
            fr_ch = librosa.fft_frequencies(sr=sr, n_fft=2048)
            rms_ch = librosa.feature.rms(S=S_ch)[0]
            act_ch = rms_ch > np.percentile(rms_ch, 40) if rms_ch.size > 4 else np.ones(len(rms_ch), dtype=bool)
            cent_ch = librosa.feature.spectral_centroid(S=S_ch, sr=sr)[0]
            cent_act = cent_ch[act_ch] if np.any(act_ch) else cent_ch
            c_med = float(np.median(cent_act)) if cent_act.size > 0 else 1000.0
            c_std = float(np.std(cent_act)) if cent_act.size > 1 else 0.0
            e_m = float(np.mean(S_ch[(fr_ch >= 300.0) & (fr_ch < 1000.0)] ** 2))
            e_h = float(np.mean(S_ch[(fr_ch >= 1000.0) & (fr_ch < 4000.0)] ** 2))
            return c_med, c_std, e_h / max(e_m, 1e-9)

        cmed_L, cstd_L, hm_L = _stereo_ch_spec_feats(y_L)
        cmed_R, cstd_R, hm_R = _stereo_ch_spec_feats(y_R)
        cmed_dom, cstd_dom, hm_dom = (cmed_L, cstd_L, hm_L) if cand_left else (cmed_R, cstd_R, hm_R)
        cmed_opp, cstd_opp, hm_opp = (cmed_R, cstd_R, hm_R) if cand_left else (cmed_L, cstd_L, hm_L)
        opp_brighter = (
            (cmed_opp >= 1.08 * max(cmed_dom, 1e-6))
            and (hm_opp >= 1.15 * max(hm_dom, 1e-6))
            and (cstd_opp >= 1.12 * max(cstd_dom, 1e-6))
        )
        if opp_brighter:
            lead_is_left = not cand_left
            inverted_side = True
            req_rms_ratio = 0.65
            min_corr_iso = min(min_corr_iso, 0.30)

        if corr >= min_corr_iso:
            y_dom, y_sub = (y_L, y_R) if lead_is_left else (y_R, y_L)
            r_dom, r_sub = (rms_L, rms_R) if lead_is_left else (rms_R, rms_L)
            if r_dom >= req_rms_ratio * max(r_sub, 1e-6):
                sub_energy = float(np.dot(y_sub, y_sub))
                alpha = float(np.clip(float(np.dot(y_dom, y_sub)) / max(sub_energy, 1e-12), 0.0, 1.0))
                if alpha >= 0.25:
                    cancel_hi = 0.65
                    y_dom_lo = bandpass_filter(y_dom, sr, 75.0, 600.0)
                    y_sub_lo = bandpass_filter(y_sub, sr, 75.0, 600.0)
                    y_dom_hi = highpass_filter(y_dom, sr, 600.0)
                    y_sub_hi = highpass_filter(y_sub, sr, 600.0)
                    y_lead = (
                        (y_dom_lo - 0.45 * alpha * y_sub_lo)
                        + (y_dom_hi - cancel_hi * alpha * y_sub_hi)
                    ).astype(np.float32)
                    if float(np.sqrt(np.mean(y_lead * y_lead))) >= 0.005:
                        y_lead_mel = bandpass_filter(y_lead, sr, 85.0, 3800.0)
                        oenv_lead = librosa.onset.onset_strength(
                            y=librosa.util.normalize(y_lead_mel), sr=sr, hop_length=HOP_LENGTH
                        )
                        stats["panned_lead_isolated"] = True
                        stats["lead_side"] = "Left" if lead_is_left else "Right"
                        stats["rhythm_alpha"] = round(alpha, 3)
                        stats["rhythm_cancel_hi"] = cancel_hi
                        stats["inverted_from_loud_rhythm"] = inverted_side
                        return y_lead, oenv_lead, stats

    if fade_samp > 1 and n_samp > 2 * fade_samp:
        kernel = np.ones(fade_samp, dtype=np.float32) / float(fade_samp)
        w_L = np.convolve(w_L, kernel, mode="same").astype(np.float32)

    y_spot = (w_L * y_L + (1.0 - w_L) * y_R).astype(np.float32)
    if rhy_mute is not None and np.any(rhy_mute):
        gain_gate = (~rhy_mute).astype(np.float32)
        if fade_samp > 1 and n_samp > 2 * fade_samp:
            kernel_g = np.ones(fade_samp, dtype=np.float32) / float(fade_samp)
            gain_gate = np.convolve(gain_gate, kernel_g, mode="same").astype(np.float32)
        y_spot = (y_spot * gain_gate).astype(np.float32)
    n_oe = min(len(oenv_L), len(oenv_R))
    if n_oe > 0:
        frame_samps = np.clip(np.arange(n_oe, dtype=np.int64) * HOP_LENGTH + (HOP_LENGTH // 2), 0, n_samp - 1)
        w_f = w_L[frame_samps].astype(np.float64)
        spotlight_mask = (w_f >= 0.72) | (w_f <= 0.28)
        oenv_weighted = np.where(
            spotlight_mask,
            w_f * oenv_L[:n_oe] + (1.0 - w_f) * oenv_R[:n_oe],
            np.maximum(oenv_L[:n_oe], oenv_R[:n_oe]),
        ).astype(oenv_L.dtype)
        if rhy_mute is not None and np.any(rhy_mute):
            oenv_weighted = np.where(rhy_mute[frame_samps], 0.0, oenv_weighted).astype(oenv_L.dtype)
    else:
        oenv_weighted = np.maximum(oenv_L, oenv_R)
    return y_spot, oenv_weighted, stats


def _lag_tolerant_env_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 2) -> float:
    """
    Compute max Pearson correlation between two 1-D onset envelopes across lags
    `[-max_lag, +max_lag]` frames (default +/- 2 frames ~= +/- 46 ms at 11 kHz / hop=256).
    Neutralizes Haas stereo wideners, stereo mic arrival-time offsets, and short slapback
    delays on a single guitar while preserving low correlation between independent guitar parts.
    """
    xa_all = np.asarray(a, dtype=np.float64)
    xb_all = np.asarray(b, dtype=np.float64)
    n = min(xa_all.size, xb_all.size)
    if n < 8:
        return 1.0
    xa_all = xa_all[:n]
    xb_all = xb_all[:n]
    if float(np.std(xa_all)) < 1e-6 or float(np.std(xb_all)) < 1e-6:
        return 1.0
    best = -1.0
    for lag in range(-int(max_lag), int(max_lag) + 1):
        if lag == 0:
            xa, xb = xa_all, xb_all
        elif lag > 0:
            xa, xb = xa_all[lag:], xb_all[:-lag]
        else:
            k = -lag
            xa, xb = xa_all[:-k], xb_all[k:]
        if xa.size >= 6 and float(np.std(xa)) > 1e-6 and float(np.std(xb)) > 1e-6:
            c = float(np.corrcoef(xa, xb)[0, 1])
            if np.isfinite(c) and c > best:
                best = c
    return float(best) if best > -1.0 else 1.0


def _load_decimated_audio_2d(wav_path: str, target_sr: int = 11025) -> tuple[np.ndarray, int]:
    """Load `wav_path` as float32 `(N, C)` via shared song cache and block-mean decimate near `target_sr`."""
    data, sr_in = load_cached_audio_2d(wav_path)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    sr_i = max(1, int(sr_in))
    step = max(1, int(round(float(sr_i) / float(max(2000, int(target_sr))))))
    if step <= 1 or arr.shape[0] < step * 16:
        return arr, sr_i
    n_trim = (arr.shape[0] // step) * step
    dec = arr[:n_trim].reshape((-1, step, arr.shape[1])).mean(axis=1).astype(np.float32)
    return dec, max(1, sr_i // step)


def _phase_safe_mono_2d(arr_2d: np.ndarray) -> np.ndarray:
    """Downmix `(N, C)` stem without Haas comb-filtering when stereo L/R correlation < 0.15."""
    if arr_2d.ndim == 1:
        return arr_2d.astype(np.float32, copy=False)
    if arr_2d.shape[1] >= 2 and arr_2d.shape[0] >= 256:
        cL = arr_2d[:, 0].astype(np.float32, copy=False)
        cR = arr_2d[:, 1].astype(np.float32, copy=False)
        rL = float(np.sqrt(np.mean(cL * cL)))
        rR = float(np.sqrt(np.mean(cR * cR)))
        if rL > 1e-6 and rR > 1e-6:
            c_lr = float(np.corrcoef(cL, cR)[0, 1])
            if np.isfinite(c_lr) and c_lr < 0.15:
                return cL if rL >= rR else cR
        return (0.5 * (cL + cR)).astype(np.float32)
    return arr_2d[:, 0].astype(np.float32, copy=False)


def _analyze_guitar_pair_independence(
    y_a: np.ndarray,
    y_b: np.ndarray,
    sr: int,
    win_sec: float = 1.0,
) -> dict:
    """
    Measure rhythmic, harmonic, and amplitude independence between two candidate guitar channels
    (`L` vs `R` of `guitar.wav`, or `lead_guitar.wav` vs `rhythm_guitar.wav`) in 1.0s windows.
    """
    n = min(len(y_a), len(y_b))
    if n < max(512, int(round(2.0 * sr))):
        return {
            "rms_a": 0.0,
            "rms_b": 0.0,
            "wav_corr": 1.0,
            "onset_corr_lag": 1.0,
            "onset_med_corr": 1.0,
            "onset_div_frac": 0.0,
            "chroma_med_sim": 1.0,
            "chroma_div_frac": 0.0,
            "asym_frac": 0.0,
            "divergent_win_frac": 0.0,
            "divergent_wins": 0,
            "active_wins": 0,
            "a_act_wins": 0,
            "b_act_wins": 0,
            "a_dom_wins": 0,
            "b_dom_wins": 0,
            "both_active_frac": 0.0,
            "sim_when_a": 0.0,
        }

    ya = np.asarray(y_a[:n], dtype=np.float32)
    yb = np.asarray(y_b[:n], dtype=np.float32)
    rms_a = float(np.sqrt(np.mean(ya * ya)))
    rms_b = float(np.sqrt(np.mean(yb * yb)))
    if float(np.std(ya)) > 1e-6 and float(np.std(yb)) > 1e-6:
        wav_corr = float(np.corrcoef(ya, yb)[0, 1])
        if not np.isfinite(wav_corr):
            wav_corr = 1.0
    else:
        wav_corr = 1.0

    hop = max(128, int(round(256.0 * float(sr) / 11025.0)))
    n_fft = 1024 if sr <= 16000 else 2048
    hi_cut = min(3800.0, 0.42 * float(sr))
    lo_cut = min(250.0, 0.25 * hi_cut)
    ya_mel = bandpass_filter(ya, sr, lo_cut, hi_cut)
    yb_mel = bandpass_filter(yb, sr, lo_cut, hi_cut)

    o_a = librosa.onset.onset_strength(y=_safe_normalize(ya_mel), sr=sr, hop_length=hop)
    o_b = librosa.onset.onset_strength(y=_safe_normalize(yb_mel), sr=sr, hop_length=hop)
    f_rms_a = librosa.feature.rms(y=ya_mel, frame_length=n_fft, hop_length=hop)[0]
    f_rms_b = librosa.feature.rms(y=yb_mel, frame_length=n_fft, hop_length=hop)[0]
    nf = min(len(o_a), len(o_b), len(f_rms_a), len(f_rms_b))
    if nf < 12:
        return {
            "rms_a": rms_a,
            "rms_b": rms_b,
            "wav_corr": wav_corr,
            "onset_corr_lag": 1.0,
            "onset_med_corr": 1.0,
            "onset_div_frac": 0.0,
            "chroma_med_sim": 1.0,
            "chroma_div_frac": 0.0,
            "asym_frac": 0.0,
            "divergent_win_frac": 0.0,
            "divergent_wins": 0,
            "active_wins": 0,
            "a_act_wins": 0,
            "b_act_wins": 0,
            "a_dom_wins": 0,
            "b_dom_wins": 0,
            "both_active_frac": 0.0,
            "sim_when_a": 0.0,
        }

    o_a = o_a[:nf]
    o_b = o_b[:nf]
    f_rms_a = f_rms_a[:nf]
    f_rms_b = f_rms_b[:nf]

    # Full-band frame-level simultaneous activity (preserves low-register rhythm guitars < 250 Hz)
    f_rms_raw_a = librosa.feature.rms(y=ya, frame_length=n_fft, hop_length=hop)[0][:nf]
    f_rms_raw_b = librosa.feature.rms(y=yb, frame_length=n_fft, hop_length=hop)[0][:nf]
    a_act_f = f_rms_raw_a >= max(0.012, 0.35 * float(np.percentile(f_rms_raw_a, 85)))
    b_act_f = f_rms_raw_b >= max(0.012, 0.35 * float(np.percentile(f_rms_raw_b, 85)))
    any_act_f = a_act_f | b_act_f
    both_act_f = a_act_f & b_act_f
    both_active_frac = float(np.sum(both_act_f)) / float(max(1, int(np.sum(any_act_f))))
    sim_when_a = float(np.sum(both_act_f)) / float(max(1, int(np.sum(a_act_f))))

    max_rms = np.maximum(f_rms_a, f_rms_b)
    act_thr = max(0.004, 0.25 * float(np.percentile(max_rms, 75)))
    act_mask = (f_rms_a >= act_thr) | (f_rms_b >= act_thr)
    onset_corr_lag = _lag_tolerant_env_corr(o_a[act_mask], o_b[act_mask], max_lag=2) if int(np.sum(act_mask)) > 20 else 1.0

    c_a = librosa.feature.chroma_stft(y=ya_mel, sr=sr, n_fft=n_fft, hop_length=hop)
    c_b = librosa.feature.chroma_stft(y=yb_mel, sr=sr, n_fft=n_fft, hop_length=hop)
    nf_c = min(nf, int(c_a.shape[1]), int(c_b.shape[1]))
    win_f = max(4, int(round(float(win_sec) * float(sr) / float(hop))))

    win_csims: list[float] = []
    win_ocorrs: list[float] = []
    win_asyms: list[float] = []
    divergent_wins = 0
    active_wins = 0
    a_act_wins = 0
    b_act_wins = 0
    a_dom_wins = 0
    b_dom_wins = 0

    for f0 in range(0, nf_c - win_f + 1, win_f):
        f1 = f0 + win_f
        ra_w = float(np.sqrt(np.mean(f_rms_a[f0:f1] ** 2)))
        rb_w = float(np.sqrt(np.mean(f_rms_b[f0:f1] ** 2)))
        if max(ra_w, rb_w) < act_thr:
            continue
        active_wins += 1
        if ra_w >= 0.60 * act_thr:
            a_act_wins += 1
        if rb_w >= 0.60 * act_thr:
            b_act_wins += 1

        win_asyms.append(max(ra_w, rb_w) / max(min(ra_w, rb_w), 1e-5))

        oa_w = o_a[f0:f1]
        ob_w = o_b[f0:f1]
        ca_c = (float(np.percentile(oa_w, 85)) - float(np.median(oa_w))) * (ra_w ** 0.5)
        cb_c = (float(np.percentile(ob_w, 85)) - float(np.median(ob_w))) * (rb_w ** 0.5)
        if ca_c >= 1.18 * max(cb_c, 1e-7):
            a_dom_wins += 1
        elif cb_c >= 1.18 * max(ca_c, 1e-7):
            b_dom_wins += 1

        va = np.mean(c_a[:, f0:f1], axis=1)
        vb = np.mean(c_b[:, f0:f1], axis=1)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        csim = float(np.dot(va, vb) / (na * nb)) if (na > 1e-6 and nb > 1e-6) else 1.0
        if not np.isfinite(csim):
            csim = 1.0
        win_csims.append(csim)

        oc = _lag_tolerant_env_corr(oa_w, ob_w, max_lag=2)
        win_ocorrs.append(oc)

        if (ra_w >= 0.60 * act_thr and rb_w >= 0.60 * act_thr) and (oc < 0.62 or csim < 0.88):
            divergent_wins += 1

    return {
        "rms_a": round(rms_a, 5),
        "rms_b": round(rms_b, 5),
        "wav_corr": round(wav_corr, 4),
        "onset_corr_lag": round(onset_corr_lag, 4),
        "onset_med_corr": round(float(np.median(win_ocorrs)) if win_ocorrs else 1.0, 4),
        "onset_div_frac": round(float(np.mean([o < 0.60 for o in win_ocorrs])) if win_ocorrs else 0.0, 4),
        "chroma_med_sim": round(float(np.median(win_csims)) if win_csims else 1.0, 4),
        "chroma_div_frac": round(float(np.mean([c < 0.88 for c in win_csims])) if win_csims else 0.0, 4),
        "asym_frac": round(float(np.mean([a >= 1.45 for a in win_asyms])) if win_asyms else 0.0, 4),
        "divergent_win_frac": round(float(divergent_wins) / float(max(1, active_wins)), 4),
        "divergent_wins": int(divergent_wins),
        "active_wins": int(active_wins),
        "a_act_wins": int(a_act_wins),
        "b_act_wins": int(b_act_wins),
        "a_dom_wins": int(a_dom_wins),
        "b_dom_wins": int(b_dom_wins),
        "both_active_frac": round(both_active_frac, 4),
        "sim_when_a": round(sim_when_a, 4),
    }


def detect_dual_guitar_presence(
    guitar_wav: str,
    lead_guitar_wav: str | None = None,
    rhythm_guitar_wav: str | None = None,
    target_sr: int = 11025,
    auto_discover_split_stems: bool = False,
) -> dict:
    """
    Pure-DSP Dual-Guitar (Lead + Rhythm) Presence Gate:
      Determines whether the song actually carries two distinct, separable guitar parts
      before Stage 3 emits `PART RHYTHM`, preventing single-guitar songs (mono, narrow stereo,
      Haas/reverb/EQ stereo FX, single-guitar trios with brief solos, or identical L/R
      double-tracked single parts) from generating duplicate or bleed-amplified `PART RHYTHM` tracks.

      1. When explicit `lead_guitar_wav` + `rhythm_guitar_wav` are supplied (e.g., from a
         genuine multi-stem pack or DeFormer `e_guitar` / `ac_guitar` stems), requires BOTH stems
         to carry genuine non-bleed energy (`>= 0.008` RMS, `min/max >= 0.18`), sustained
         simultaneous frame presence (`both_active_frac >= 0.12`), low waveform correlation
         (`|corr| < 0.65`), rhythmic/harmonic independence (`divergent_win_frac >= 0.18` or
         `onset_corr_lag <= 0.72`), AND on mono/narrow-stereo `guitar.wav` (`lr_corr >= 0.85`)
         requires strict rhythmic independence (`onset_corr_lag <= 0.30`).
      2. Otherwise (the default pure-stereo path on `guitar.wav`), requires genuine stereo spread
         (`lr_corr < 0.85`), balanced active L/R channels, and sustained lag-tolerant rhythmic
         or chroma divergence (`divergent_win_frac >= 0.20` with `onset_corr_lag <= 0.88` or
         `chroma_div_frac >= 0.18`, OR asymmetric call-and-response L/R panned guitars).
    """
    base_metrics: dict = {
        "guitar_rms": 0.0,
        "lr_corr": 1.0,
        "onset_corr_lag": 1.0,
        "onset_div_frac": 0.0,
        "chroma_med_sim": 1.0,
        "chroma_div_frac": 0.0,
        "asym_frac": 0.0,
        "divergent_win_frac": 0.0,
        "divergent_wins": 0,
        "active_wins": 0,
        "both_active_frac": 0.0,
        "split_stems_present": False,
        "lead_rms": 0.0,
        "rhythm_rms": 0.0,
        "split_passed": False,
    }
    if not guitar_wav or not os.path.isfile(guitar_wav):
        return {
            "has_dual_guitars": False,
            "source": "none",
            "confidence": 0.0,
            "reason": "missing guitar stem",
            "metrics": base_metrics,
        }

    # Inspect guitar.wav first (cached decimated read) so both split-stem and stereo paths
    # share exact guitar RMS and L/R stereo correlation (`lr_corr`).
    try:
        d_g, sr_g = _load_decimated_audio_2d(guitar_wav, target_sr=target_sr)
    except Exception as exc:
        return {
            "has_dual_guitars": False,
            "source": "none",
            "confidence": 0.0,
            "reason": f"guitar stem unreadable ({exc})",
            "metrics": base_metrics,
        }

    if d_g.shape[0] < max(512, int(round(2.0 * sr_g))):
        return {
            "has_dual_guitars": False,
            "source": "none",
            "confidence": 0.0,
            "reason": "guitar stem too short",
            "metrics": base_metrics,
        }

    is_stereo_g = d_g.shape[1] >= 2
    if is_stereo_g:
        y_L = d_g[:, 0].astype(np.float32, copy=False)
        y_R = d_g[:, 1].astype(np.float32, copy=False)
        r_L = float(np.sqrt(np.mean(y_L * y_L)))
        r_R = float(np.sqrt(np.mean(y_R * y_R)))
        g_rms = float(np.sqrt(np.mean((0.5 * (y_L + y_R)) ** 2)))
        g_rms_eff = max(g_rms, 0.707 * max(r_L, r_R))
        if float(np.std(y_L)) < 1e-6 or float(np.std(y_R)) < 1e-6:
            lr_corr = 1.0
        else:
            lr_corr = float(np.corrcoef(y_L, y_R)[0, 1])
            if not np.isfinite(lr_corr):
                lr_corr = 1.0
    else:
        y_L = d_g[:, 0].astype(np.float32, copy=False)
        y_R = y_L
        r_L = float(np.sqrt(np.mean(y_L * y_L)))
        r_R = r_L
        g_rms_eff = r_L
        lr_corr = 1.0

    base_metrics["guitar_rms"] = round(g_rms_eff, 5)
    base_metrics["lr_corr"] = round(lr_corr, 4)

    if g_rms_eff < 0.010:
        return {
            "has_dual_guitars": False,
            "source": "none",
            "confidence": 0.0,
            "reason": f"near-silent guitar stem (rms={g_rms_eff:.4f})",
            "metrics": base_metrics,
        }

    stem_dir_abs = os.path.dirname(os.path.abspath(guitar_wav))
    if lead_guitar_wav is None and auto_discover_split_stems:
        cand_l = os.path.join(stem_dir_abs, "lead_guitar.wav")
        lead_guitar_wav = cand_l if (os.path.isfile(cand_l) and os.path.getsize(cand_l) > 4096) else ""
    if rhythm_guitar_wav is None and auto_discover_split_stems:
        cand_r = os.path.join(stem_dir_abs, "rhythm_guitar.wav")
        rhythm_guitar_wav = cand_r if (os.path.isfile(cand_r) and os.path.getsize(cand_r) > 4096) else ""

    has_split_files = bool(
        lead_guitar_wav
        and rhythm_guitar_wav
        and os.path.isfile(lead_guitar_wav)
        and os.path.isfile(rhythm_guitar_wav)
        and os.path.getsize(lead_guitar_wav) > 4096
        and os.path.getsize(rhythm_guitar_wav) > 4096
    )
    base_metrics["split_stems_present"] = has_split_files

    split_reject_reason = ""
    if has_split_files:
        try:
            d_l, sr_l = _load_decimated_audio_2d(str(lead_guitar_wav), target_sr=target_sr)
            d_r, sr_r = _load_decimated_audio_2d(str(rhythm_guitar_wav), target_sr=target_sr)
            if sr_l == sr_r and min(d_l.shape[0], d_r.shape[0]) >= max(512, int(round(2.0 * sr_l))):
                y_l = _phase_safe_mono_2d(d_l)
                y_r = _phase_safe_mono_2d(d_r)
                m_lr = _analyze_guitar_pair_independence(y_l, y_r, sr_l)
                l_rms = float(m_lr["rms_a"])
                r_rms = float(m_lr["rms_b"])
                both_f = float(m_lr.get("both_active_frac", 0.0))
                o_lag_lr = float(m_lr["onset_corr_lag"])
                base_metrics["lead_rms"] = round(l_rms, 5)
                base_metrics["rhythm_rms"] = round(r_rms, 5)
                base_metrics["both_active_frac"] = round(both_f, 4)

                act_w = int(m_lr["active_wins"])
                min_side_w = min(8, max(4, int(0.25 * max(1, act_w))))
                min_div_w = min(8, max(4, int(0.18 * max(1, act_w))))
                bal_ratio = min(l_rms, r_rms) / max(l_rms, r_rms, 1e-6)

                energy_ok = (
                    l_rms >= 0.008
                    and r_rms >= 0.008
                    and bal_ratio >= 0.18
                    and int(m_lr["a_act_wins"]) >= min_side_w
                    and int(m_lr["b_act_wins"]) >= min_side_w
                )
                # Require genuine simultaneous dual-guitar playing (>= 12% of active frames)
                # so single-guitar trios with a brief solo (e.g., Rush 'Tom Sawyer' at ~6.3%) are skipped.
                simultaneous_ok = both_f >= 0.12
                wav_indep_ok = abs(float(m_lr["wav_corr"])) < 0.65
                # On mono/narrow-stereo guitar.wav (lr_corr >= 0.85), neural splitters have zero
                # spatial cues and tend to slice a single guitar's upper strings vs lower strings
                # (oLag ~ 0.45-0.75). Require strict rhythmic independence (oLag <= 0.30) in mono,
                # EXCEPT when evaluating timbrally distinct DeFormer e_guitar.wav + ac_guitar.wav.
                is_deformer_timbral_split = {
                    os.path.basename(str(lead_guitar_wav)).lower(),
                    os.path.basename(str(rhythm_guitar_wav)).lower(),
                } == {"e_guitar.wav", "ac_guitar.wav"}
                mono_slicing_ok = is_deformer_timbral_split or (lr_corr < 0.85) or (o_lag_lr <= 0.30)
                sim_div_ok = (
                    float(m_lr["divergent_win_frac"]) >= 0.18
                    and int(m_lr["divergent_wins"]) >= min_div_w
                    and (
                        o_lag_lr <= 0.85
                        or (float(m_lr["chroma_div_frac"]) >= 0.22 and float(m_lr["chroma_med_sim"]) <= 0.92)
                    )
                )
                rhy_indep_ok = (
                    o_lag_lr <= 0.72
                    and int(m_lr["a_act_wins"]) >= min_side_w
                    and int(m_lr["b_act_wins"]) >= min_side_w
                )

                if energy_ok and simultaneous_ok and wav_indep_ok and mono_slicing_ok and (sim_div_ok or rhy_indep_ok):
                    base_metrics.update(
                        {
                            "onset_corr_lag": m_lr["onset_corr_lag"],
                            "onset_div_frac": m_lr["onset_div_frac"],
                            "chroma_med_sim": m_lr["chroma_med_sim"],
                            "chroma_div_frac": m_lr["chroma_div_frac"],
                            "asym_frac": m_lr["asym_frac"],
                            "divergent_win_frac": m_lr["divergent_win_frac"],
                            "divergent_wins": m_lr["divergent_wins"],
                            "active_wins": act_w,
                            "both_active_frac": round(both_f, 4),
                            "split_passed": True,
                        }
                    )
                    conf = float(
                        np.clip(
                            0.55 * float(m_lr["divergent_win_frac"])
                            + 0.45 * max(0.0, 1.0 - o_lag_lr),
                            0.45,
                            0.99,
                        )
                    )
                    return {
                        "has_dual_guitars": True,
                        "source": "split_stems",
                        "confidence": round(conf, 3),
                        "reason": (
                            f"independent lead/rhythm stems (lead_rms={l_rms:.3f}, rhy_rms={r_rms:.3f}, "
                            f"both={both_f * 100:.0f}%, oLag={o_lag_lr:.2f}, "
                            f"div={m_lr['divergent_win_frac'] * 100:.0f}%, "
                            f"cDiv={m_lr['chroma_div_frac'] * 100:.0f}%)"
                        ),
                        "metrics": base_metrics,
                    }
                if not energy_ok:
                    split_reject_reason = (
                        f"split stems unbalanced/quiet (lead_rms={l_rms:.3f}, rhy_rms={r_rms:.3f}, "
                        f"wins={m_lr['a_act_wins']}/{m_lr['b_act_wins']})"
                    )
                elif not simultaneous_ok:
                    split_reject_reason = (
                        f"split stems rarely simultaneous (both={both_f * 100:.1f}% < 12%, "
                        f"lead_rms={l_rms:.3f}, rhy_rms={r_rms:.3f})"
                    )
                elif not mono_slicing_ok:
                    split_reject_reason = (
                        f"mono/narrow-stereo single-guitar register split "
                        f"(lr_corr={lr_corr:+.3f}, oLag={o_lag_lr:.2f} > 0.30)"
                    )
                else:
                    split_reject_reason = (
                        f"split stems correlated (wavC={m_lr['wav_corr']:+.2f}, oLag={o_lag_lr:.2f}, "
                        f"div={m_lr['divergent_win_frac'] * 100:.0f}%, cMed={m_lr['chroma_med_sim']:.2f})"
                    )
        except Exception:
            split_reject_reason = "split stems unreadable"

    # Stereo guitar.wav analysis (local offline path or fallback when split stems didn't qualify)
    if not is_stereo_g:
        return {
            "has_dual_guitars": False,
            "source": "none",
            "confidence": 0.0,
            "reason": "mono guitar stem" + (f"; {split_reject_reason}" if split_reject_reason else ""),
            "metrics": base_metrics,
        }

    if lr_corr >= 0.85:
        return {
            "has_dual_guitars": False,
            "source": "none",
            "confidence": 0.0,
            "reason": (
                f"mono/narrow-stereo guitar (lr_corr={lr_corr:+.3f} >= 0.85)"
                + (f"; {split_reject_reason}" if split_reject_reason else "")
            ),
            "metrics": base_metrics,
        }

    if min(r_L, r_R) < 0.20 * max(r_L, r_R, 1e-6):
        return {
            "has_dual_guitars": False,
            "source": "none",
            "confidence": 0.0,
            "reason": (
                f"single one-sided panned guitar (rms_L={r_L:.4f}, rms_R={r_R:.4f})"
                + (f"; {split_reject_reason}" if split_reject_reason else "")
            ),
            "metrics": base_metrics,
        }

    m_st = _analyze_guitar_pair_independence(y_L, y_R, sr_g)
    base_metrics.update(
        {
            "onset_corr_lag": m_st["onset_corr_lag"],
            "onset_div_frac": m_st["onset_div_frac"],
            "chroma_med_sim": m_st["chroma_med_sim"],
            "chroma_div_frac": m_st["chroma_div_frac"],
            "asym_frac": m_st["asym_frac"],
            "divergent_win_frac": m_st["divergent_win_frac"],
            "divergent_wins": m_st["divergent_wins"],
            "active_wins": m_st["active_wins"],
        }
    )

    act_w = int(m_st["active_wins"])
    if act_w < 8:
        return {
            "has_dual_guitars": False,
            "source": "none",
            "confidence": 0.0,
            "reason": f"too few active guitar windows ({act_w})",
            "metrics": base_metrics,
        }

    min_side_w = min(10, max(4, int(0.30 * act_w)))
    min_div_w = min(12, max(4, int(0.18 * act_w)))
    min_dom_w = min(8, max(3, int(0.15 * act_w)))

    both_sides_active = int(m_st["a_act_wins"]) >= min_side_w and int(m_st["b_act_wins"]) >= min_side_w
    sim_dual_ok = (
        both_sides_active
        and int(m_st["divergent_wins"]) >= min_div_w
        and (
            (
                float(m_st["divergent_win_frac"]) >= 0.20
                and (float(m_st["onset_corr_lag"]) <= 0.88 or float(m_st["chroma_div_frac"]) >= 0.18)
            )
            or (
                float(m_st["onset_corr_lag"]) <= 0.78
                and float(m_st["divergent_win_frac"]) >= 0.15
            )
        )
    )
    alt_dual_ok = (
        both_sides_active
        and float(m_st["asym_frac"]) >= 0.45
        and float(m_st["onset_corr_lag"]) <= 0.82
        and min(int(m_st["a_dom_wins"]), int(m_st["b_dom_wins"])) >= min_dom_w
    )

    if sim_dual_ok or alt_dual_ok:
        conf = float(
            np.clip(
                0.55 * float(m_st["divergent_win_frac"])
                + 0.30 * max(0.0, 1.0 - float(m_st["onset_corr_lag"]))
                + 0.15 * float(m_st["chroma_div_frac"]),
                0.35,
                0.98,
            )
        )
        mode_tag = "simultaneous stereo counterpoint" if sim_dual_ok else "alternating panned dual guitars"
        return {
            "has_dual_guitars": True,
            "source": "stereo_guitar",
            "confidence": round(conf, 3),
            "reason": (
                f"{mode_tag} (lr_corr={lr_corr:+.2f}, oLag={m_st['onset_corr_lag']:.2f}, "
                f"div={m_st['divergent_win_frac'] * 100:.0f}% [{m_st['divergent_wins']}/{act_w}], "
                f"cDiv={m_st['chroma_div_frac'] * 100:.0f}%)"
            ),
            "metrics": base_metrics,
        }

    return {
        "has_dual_guitars": False,
        "source": "none",
        "confidence": 0.0,
        "reason": (
            f"single/unison stereo guitar (lr_corr={lr_corr:+.2f}, oLag={m_st['onset_corr_lag']:.2f}, "
            f"cMed={m_st['chroma_med_sim']:.2f}, div={m_st['divergent_win_frac'] * 100:.0f}%)"
            + (f"; {split_reject_reason}" if split_reject_reason else "")
        ),
        "metrics": base_metrics,
    }


def has_raw_deformer_granular_stems(stem_dir: str | None) -> bool:
    """
    Return True when `stem_dir` holds raw non-Ensemble Meta DeFormer 12-stem granular WAVs
    (`e_guitar.wav`, `ac_guitar.wav`, or `sfx.wav`). Returns False inside `_ensemble_analysis`
    (`.stem_mode` starting with `'ensemble_'`), preserving Ensemble Mode's intentional routing.
    """
    if not stem_dir or not os.path.isdir(stem_dir):
        return False
    mode_p = os.path.join(stem_dir, ".stem_mode")
    if os.path.isfile(mode_p):
        try:
            with open(mode_p, "r", encoding="utf-8") as mf:
                if mf.read().strip().lower().startswith("ensemble_"):
                    return False
        except OSError:
            pass
    return any(
        os.path.isfile(os.path.join(stem_dir, fn))
        for fn in ("e_guitar.wav", "ac_guitar.wav", "sfx.wav")
    )


def resolve_deformer_guitar_pair_mode(stem_dir: str) -> dict:
    """
    Inspect DeFormer's `e_guitar.wav` and `ac_guitar.wav` in `stem_dir` and report
    their active RMS / activity balance for Smart Handoff or Dual-Guitar routing.
    """
    import soundfile as sf

    eg_p = os.path.join(stem_dir, "e_guitar.wav")
    ag_p = os.path.join(stem_dir, "ac_guitar.wav")
    if not (os.path.isfile(eg_p) and os.path.isfile(ag_p)):
        return {"available": False}

    try:
        eg, sr_e = sf.read(eg_p, dtype="float32", always_2d=True)
        ag, sr_a = sf.read(ag_p, dtype="float32", always_2d=True)
    except Exception:
        return {"available": False}
    if sr_e != sr_a or min(len(eg), len(ag)) < max(512, sr_e):
        return {"available": False}

    n = min(len(eg), len(ag))
    em = _phase_safe_mono_2d(eg[:n])
    am = _phase_safe_mono_2d(ag[:n])
    rms_e = float(np.sqrt(np.mean(em * em)))
    rms_a = float(np.sqrt(np.mean(am * am)))
    n_sec = max(1, n // sr_e)
    blk_e = np.sqrt(np.mean(em[: n_sec * sr_e].reshape(n_sec, sr_e) ** 2, axis=1))
    blk_a = np.sqrt(np.mean(am[: n_sec * sr_e].reshape(n_sec, sr_e) ** 2, axis=1))
    act_e = float(np.mean(blk_e >= 0.010))
    act_a = float(np.mean(blk_a >= 0.010))

    # Acoustic-only fallback for dual mode (e.g. More Than Words, MTV Unplugged, Fun Fun Fun)
    ac_only = bool(rms_a >= 0.015 and (rms_e < 0.008 or rms_a >= 3.0 * max(rms_e, 1e-6)))
    no_guitar = bool(max(rms_e, rms_a) < 0.004)
    return {
        "available": True,
        "e_guitar_wav": eg_p,
        "ac_guitar_wav": ag_p,
        "rms_e": round(rms_e, 5),
        "rms_a": round(rms_a, 5),
        "act_e": round(100.0 * act_e, 1),
        "act_a": round(100.0 * act_a, 1),
        "ac_only": ac_only,
        "no_guitar": no_guitar,
    }


def build_deformer_smart_guitar_handoff_wav(
    stem_dir: str,
    beat_times: np.ndarray,
    out_wav: str,
    beats_per_bar: int = 4,
) -> dict:
    """
    v8.0.0 DeFormer Adaptive Smart Single-Guitar Backbone + Bar-Boundary Handoff.

    Composes a single clean analysis WAV from isolated `e_guitar.wav` and `ac_guitar.wav`
    with 25 ms crossfades on barline boundaries so `PART GUITAR` never suffers from
    simultaneous reverb/pad smear or traveling-instrument swaps between Lead & Rhythm:
      1. Quiet / No Guitar (`max(rms_e, rms_a) < 0.004`): passthrough canonical `guitar.wav`.
      2. Acoustic-Dominant (`rms_a >= 1.35 * rms_e` or `act_e < 25% & act_a >= 40%`):
         `ac_guitar.wav` backbone + bar-boundary `e_guitar.wav` handoff ONLY on genuine
         acoustic dropouts or active rhythmic/melodic electric leads (rejecting flat drones).
      3. Electric-Dominant or Balanced:
         `e_guitar.wav` backbone + bar-boundary `ac_guitar.wav` handoff on `>= 4`-bar
         acoustic-led sections OR immediate 1+ bar handoff when `e_guitar.wav` is silent
         (`< 0.0035` RMS) while `ac_guitar.wav` carries an audible intro/break (`>= 0.008` RMS).
    """
    import soundfile as sf

    eg_p = os.path.join(stem_dir, "e_guitar.wav")
    ag_p = os.path.join(stem_dir, "ac_guitar.wav")
    g_canon = os.path.join(stem_dir, "guitar.wav")
    if not (os.path.isfile(eg_p) and os.path.isfile(ag_p)):
        return {"applied": False, "mode": "missing_deformer_stems", "out_wav": g_canon, "spans": []}

    try:
        eg, sr = sf.read(eg_p, dtype="float32", always_2d=True)
        ag, sr_a = sf.read(ag_p, dtype="float32", always_2d=True)
    except Exception:
        return {"applied": False, "mode": "decode_error", "out_wav": g_canon, "spans": []}
    if sr != sr_a or min(len(eg), len(ag)) < max(512, sr):
        return {"applied": False, "mode": "sr_or_len_mismatch", "out_wav": g_canon, "spans": []}

    n = min(len(eg), len(ag))
    eg, ag = eg[:n], ag[:n]
    em, am = _phase_safe_mono_2d(eg), _phase_safe_mono_2d(ag)

    rms_e = float(np.sqrt(np.mean(em * em)))
    rms_a = float(np.sqrt(np.mean(am * am)))
    n_sec = max(1, n // sr)
    blk_e = np.sqrt(np.mean(em[: n_sec * sr].reshape(n_sec, sr) ** 2, axis=1))
    blk_a = np.sqrt(np.mean(am[: n_sec * sr].reshape(n_sec, sr) ** 2, axis=1))
    act_e = float(np.mean(blk_e >= 0.010))
    act_a = float(np.mean(blk_a >= 0.010))

    if max(rms_e, rms_a) < 0.004:
        return {
            "applied": False,
            "mode": "passthrough_quiet",
            "out_wav": g_canon,
            "rms_e": round(rms_e, 4),
            "rms_a": round(rms_a, 4),
            "spans": [],
        }

    bpb = max(2, int(beats_per_bar))
    bt = np.asarray(beat_times, dtype=np.float64) if beat_times is not None else np.array([], dtype=np.float64)
    n_bars = max(0, (len(bt) - 1) // bpb)
    handoff = np.zeros(n_bars, dtype=bool)
    re_bars = np.zeros(n_bars, dtype=np.float64)
    ra_bars = np.zeros(n_bars, dtype=np.float64)

    if rms_a >= 1.35 * max(rms_e, 1e-6) or (act_e < 0.25 and act_a >= 0.40):
        mode = "ac_backbone"
        oe_e = librosa.onset.onset_strength(y=em, sr=sr, hop_length=512)
        oe_a = librosa.onset.onset_strength(y=am, sr=sr, hop_length=512)
        eg_peaks = librosa.onset.onset_detect(
            onset_envelope=oe_e, sr=sr, hop_length=512, units="time", backtrack=False
        )
        cand_drop = np.zeros(n_bars, dtype=bool)
        cand_lead = np.zeros(n_bars, dtype=bool)
        e_strong = np.zeros(n_bars, dtype=bool)
        for m in range(n_bars):
            t0, t1 = float(bt[m * bpb]), float(bt[(m + 1) * bpb])
            s0, s1 = max(0, int(t0 * sr)), min(n, int(t1 * sr))
            f0, f1 = max(0, int(t0 * sr / 512)), min(len(oe_e), int(t1 * sr / 512))
            if s1 <= s0 + 100 or f1 <= f0 + 2:
                continue
            re_m = float(np.sqrt(np.mean(em[s0:s1] ** 2)))
            ra_m = float(np.sqrt(np.mean(am[s0:s1] ** 2)))
            re_bars[m], ra_bars[m] = re_m, ra_m
            fe_m = float(np.mean(oe_e[f0:f1]))
            fa_m = float(np.mean(oe_a[f0:f1]))
            n_epk = int(np.sum((eg_peaks >= t0) & (eg_peaks < t1)))
            if (ra_m < 0.0035 and re_m >= 0.008) or (
                re_m >= 0.018 and (ra_m < 0.014 or (re_m >= 1.80 * ra_m and ra_m < 0.022))
            ):
                cand_drop[m] = True
            if re_m >= 0.025 and re_m >= 1.25 * ra_m and n_epk >= 3 and fe_m >= 1.15 * fa_m:
                cand_lead[m] = True
            if re_m >= 0.020 and re_m >= 1.15 * ra_m and n_epk >= 2:
                e_strong[m] = True

        handoff = cand_drop.copy()
        raw_lead = cand_lead.copy()
        for m in range(1, n_bars - 1):
            if (not raw_lead[m]) and raw_lead[m - 1] and raw_lead[m + 1] and e_strong[m]:
                raw_lead[m] = True
        run = 0
        for m in range(n_bars + 1):
            if m < n_bars and raw_lead[m]:
                run += 1
            else:
                if run >= 2:
                    handoff[m - run : m] = True
                run = 0
        # Only bridge a 1-bar gap when the alternate electric stem is actually audible (never mute an acoustic-only bar)
        for m in range(1, n_bars - 1):
            if (not handoff[m]) and handoff[m - 1] and handoff[m + 1] and re_bars[m] >= 0.006 and re_bars[m] >= 0.45 * max(ra_bars[m], 1e-6):
                handoff[m] = True
        base_sig, alt_sig = ag, eg
    else:
        mode = "e_backbone"
        ac_pref = np.zeros(n_bars, dtype=bool)
        e_dropout = np.zeros(n_bars, dtype=bool)
        for m in range(n_bars):
            t0, t1 = float(bt[m * bpb]), float(bt[(m + 1) * bpb])
            s0, s1 = max(0, int(t0 * sr)), min(n, int(t1 * sr))
            if s1 <= s0 + 100:
                continue
            re_m = float(np.sqrt(np.mean(em[s0:s1] ** 2)))
            ra_m = float(np.sqrt(np.mean(am[s0:s1] ** 2)))
            re_bars[m], ra_bars[m] = re_m, ra_m
            if re_m < 0.0035 and ra_m >= 0.008:
                e_dropout[m] = True
            if ra_m >= 0.020 and ra_m >= 1.25 * max(re_m, 1e-6):
                ac_pref[m] = True
        # Require audible acoustic energy before bridging a 1-bar gap (never mute an electric-only bar!)
        for m in range(1, n_bars - 1):
            if (not ac_pref[m]) and ac_pref[m - 1] and ac_pref[m + 1] and ra_bars[m] >= 0.006 and ra_bars[m] >= 0.45 * max(re_bars[m], 1e-6):
                ac_pref[m] = True
        handoff = e_dropout.copy()
        run = 0
        for m in range(n_bars + 1):
            if m < n_bars and ac_pref[m]:
                run += 1
            else:
                if run >= 4:
                    handoff[m - run : m] = True
                run = 0
        base_sig, alt_sig = eg, ag

    mask = np.zeros(n, dtype=np.float32)
    spans: list[tuple[int, int]] = []
    for m in range(n_bars):
        if handoff[m]:
            t0, t1 = float(bt[m * bpb]), float(bt[(m + 1) * bpb])
            s0, s1 = max(0, int(t0 * sr)), min(n, int(t1 * sr))
            mask[s0:s1] = 1.0
            b1 = m + 1
            if spans and b1 == spans[-1][1] + 1:
                spans[-1] = (spans[-1][0], b1)
            else:
                spans.append((b1, b1))

    # Preserve pre-beat-0 pickups when bar 1 starts on handoff and trailing sustain/outro past the final barline
    if n_bars > 0:
        if handoff[0]:
            s0_first = max(0, min(n, int(float(bt[0]) * sr)))
            mask[:s0_first] = 1.0
        if handoff[n_bars - 1]:
            s1_last = max(0, min(n, int(float(bt[n_bars * bpb]) * sr)))
            mask[s1_last:] = 1.0

    xf = max(1, int(round(0.025 * sr)))
    if xf > 1 and np.any(mask > 0.0):
        kernel = np.ones(xf, dtype=np.float32) / float(xf)
        mask = np.clip(np.convolve(mask, kernel, mode="same").astype(np.float32), 0.0, 1.0)

    out_sig = (1.0 - mask[:, None]) * base_sig + mask[:, None] * alt_sig
    tmp_out = f"{out_wav}.{os.getpid()}.tmp.wav"
    try:
        sf.write(tmp_out, np.clip(out_sig, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
        os.replace(tmp_out, str(out_wav))
    except Exception:
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass
        return {"applied": False, "mode": "write_error", "out_wav": g_canon, "spans": []}
    return {
        "applied": True,
        "mode": mode,
        "out_wav": str(out_wav),
        "rms_e": round(rms_e, 4),
        "rms_a": round(rms_a, 4),
        "act_e": round(100.0 * act_e, 1),
        "act_a": round(100.0 * act_a, 1),
        "spans": spans,
    }


def evaluate_rhythm_guitar_divergence(
    lead_events: list[dict],
    rhythm_events: list[dict],
    tick_tol: int = 60,
) -> dict:
    """
    Post-extraction safety gate comparing extracted `PART RHYTHM` events against `PART GUITAR`
    events. Vetoes `PART RHYTHM` if it is too sparse or is effectively a near-duplicate clone
    of `PART GUITAR` (`onset_match_sym >= 0.82` AND `pitch_match_rate >= 0.80`).
    """
    n_lead = len(lead_events or [])
    n_rhy = len(rhythm_events or [])
    min_req_rhy = min(20, max(8, int(round(0.15 * max(1, n_lead)))))
    if n_rhy == 0 or (n_lead > 0 and n_rhy < min_req_rhy):
        return {
            "is_distinct": False,
            "reason": f"rhythm chart too sparse ({n_rhy} onsets vs {n_lead} lead onsets, min={min_req_rhy})",
            "lead_onsets": n_lead,
            "rhythm_onsets": n_rhy,
            "matched_onsets": 0,
            "onset_match_sym": 0.0,
            "onset_match_rhy": 0.0,
            "pitch_match_rate": 0.0,
            "clone_score": 0.0,
        }
    if n_lead == 0:
        return {
            "is_distinct": True,
            "reason": f"distinct rhythm chart ({n_rhy} onsets, lead empty)",
            "lead_onsets": 0,
            "rhythm_onsets": n_rhy,
            "matched_onsets": 0,
            "onset_match_sym": 0.0,
            "onset_match_rhy": 0.0,
            "pitch_match_rate": 0.0,
            "clone_score": 0.0,
        }

    lead_sorted = sorted(lead_events, key=lambda e: int(e.get("tick", 0)))
    rhy_sorted = sorted(rhythm_events, key=lambda e: int(e.get("tick", 0)))
    tol = max(0, int(tick_tol))

    matched = 0
    pitch_matches = 0
    j = 0
    used_lead: set[int] = set()
    for ev_r in rhy_sorted:
        tr = int(ev_r.get("tick", 0))
        while j < n_lead and int(lead_sorted[j].get("tick", 0)) < tr - tol:
            j += 1
        best_idx = -1
        best_dt = tol + 1
        k = j
        while k < n_lead:
            tl = int(lead_sorted[k].get("tick", 0))
            if tl > tr + tol:
                break
            if k not in used_lead:
                dt = abs(tl - tr)
                if dt < best_dt:
                    best_dt = dt
                    best_idx = k
            k += 1
        if best_idx >= 0:
            used_lead.add(best_idx)
            matched += 1
            pl = sorted(int(p) for p in (lead_sorted[best_idx].get("pitches") or []))
            pr = sorted(int(p) for p in (ev_r.get("pitches") or []))
            if pl and pr:
                same_bounds = abs(pl[0] - pr[0]) <= 1 and abs(pl[-1] - pr[-1]) <= 1
                pcs_l = {p % 12 for p in pl}
                pcs_r = {p % 12 for p in pr}
                pc_jacc = float(len(pcs_l & pcs_r)) / float(max(1, len(pcs_l | pcs_r)))
                if same_bounds or (pc_jacc >= 0.75 and abs(pl[-1] - pr[-1]) <= 2):
                    pitch_matches += 1

    onset_match_rhy = float(matched) / float(max(1, n_rhy))
    onset_match_sym = (2.0 * float(matched)) / float(max(1, n_lead + n_rhy))
    pitch_match_rate = float(pitch_matches) / float(max(1, matched)) if matched > 0 else 0.0
    clone_score = onset_match_sym * pitch_match_rate

    is_clone = bool(
        (onset_match_sym >= 0.82 and pitch_match_rate >= 0.80)
        or (onset_match_rhy >= 0.90 and pitch_match_rate >= 0.85 and n_rhy <= int(1.15 * n_lead))
    )
    return {
        "is_distinct": not is_clone,
        "reason": (
            f"near-duplicate of PART GUITAR (onset_match={onset_match_sym * 100:.0f}%, "
            f"pitch_match={pitch_match_rate * 100:.0f}%, clone_score={clone_score:.2f})"
            if is_clone
            else (
                f"distinct from PART GUITAR (onset_match={onset_match_sym * 100:.0f}%, "
                f"pitch_match={pitch_match_rate * 100:.0f}%, {n_rhy} vs {n_lead} onsets)"
            )
        ),
        "lead_onsets": n_lead,
        "rhythm_onsets": n_rhy,
        "matched_onsets": matched,
        "onset_match_sym": round(onset_match_sym, 4),
        "onset_match_rhy": round(onset_match_rhy, 4),
        "pitch_match_rate": round(pitch_match_rate, 4),
        "clone_score": round(clone_score, 4),
    }


def align_guitar_onsets_to_pick_rising_edge(
    y_guitar_raw: np.ndarray,
    onset_frames: np.ndarray,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    fine_hop: int = 128,
    slope_foot_ratio: float = 0.25,
) -> tuple[np.ndarray, dict]:
    """
    Pick-Attack Rising-Edge Phase-Lock for PART GUITAR:
      - `librosa.onset.onset_detect(..., backtrack=False)` at `hop_length=512` (`23.2 ms`/frame)
        places `onset_frames` at the spectral-flux peak, which lags `+25..45 ms` behind the
        physical pick/pluck attack (while `tempo_and_drums.py` and `bass_charter.py` anchor
        `beat_times` and bass onsets to the `20-25%` rising-edge attack foot).
      - Backtracks each guitar onset from the spectral-flux peak to the `25%` rising-edge foot
        of the `180-4200 Hz` pick envelope at `fine_hop=128` (`5.8 ms`) resolution, bounded
        within `[12 ms, 42 ms]` (`24 ms` fallback), preventing on-beat guitar notes from
        crossing the `+60`-tick midpoint and snapping one 16th-note (`+120` ticks) late.
    """
    frames_arr = np.asarray(onset_frames, dtype=np.int64)
    if frames_arr.size == 0:
        return np.array([], dtype=np.float64), {"aligned_count": 0, "mean_backshift_ms": 0.0}

    nom_times = librosa.frames_to_time(frames_arr, sr=sr, hop_length=hop_length).astype(np.float64)
    if y_guitar_raw is None or y_guitar_raw.size < 512 or float(np.max(np.abs(y_guitar_raw))) <= 1e-7:
        return np.maximum(FIRST_GEM_MIN_SEC, nom_times - 0.024), {
            "aligned_count": 0,
            "mean_backshift_ms": 24.0,
        }

    y_pick = bandpass_filter(y_guitar_raw, sr, 180.0, 4200.0)
    rms_fine = librosa.feature.rms(y=y_pick, frame_length=512, hop_length=fine_hop)[0]
    if rms_fine.size < 4:
        return np.maximum(FIRST_GEM_MIN_SEC, nom_times - 0.024), {
            "aligned_count": 0,
            "mean_backshift_ms": 24.0,
        }

    rms_smooth = np.convolve(rms_fine, np.array([0.25, 0.50, 0.25], dtype=np.float64), mode="same")
    slope = np.zeros_like(rms_smooth, dtype=np.float64)
    slope[1:] = np.maximum(0.0, rms_smooth[1:] - rms_smooth[:-1])

    ratio_h = float(hop_length) / float(max(1, fine_hop))
    max_lookback = max(3, int(round(0.045 * float(sr) / float(fine_hop))))
    max_lookahead = max(1, int(round(0.015 * float(sr) / float(fine_hop))))

    aligned_times = np.zeros(len(frames_arr), dtype=np.float64)
    shifts_ms: list[float] = []
    aligned_cnt = 0

    for idx, (f_on, t_nom) in enumerate(zip(frames_arr, nom_times)):
        k_nom = int(np.clip(round(float(f_on) * ratio_h), 0, len(slope) - 1))
        w0 = max(0, k_nom - max(2, max_lookback // 2))
        w1 = min(len(slope), k_nom + max_lookahead + 1)
        seg_slope = slope[w0:w1]
        if seg_slope.size == 0 or float(np.max(seg_slope)) <= 1e-7:
            aligned_times[idx] = max(FIRST_GEM_MIN_SEC, float(t_nom) - 0.024)
            continue

        k_pk = w0 + int(np.argmax(seg_slope))
        pk_slope = float(slope[k_pk])
        foot_thresh = float(slope_foot_ratio) * pk_slope

        k_foot = k_pk
        k_min = max(0, k_pk - max_lookback)
        k_cur = k_pk
        while k_cur > k_min:
            if float(slope[k_cur - 1]) <= foot_thresh:
                k_foot = k_cur - 1
                break
            k_foot = k_cur - 1
            k_cur -= 1

        t_foot = float(k_foot * fine_hop) / float(sr)
        shift_sec = float(np.clip(float(t_nom) - t_foot, 0.012, 0.042))
        aligned_times[idx] = max(FIRST_GEM_MIN_SEC, float(t_nom) - shift_sec)
        shifts_ms.append(shift_sec * 1000.0)
        aligned_cnt += 1

    mean_shift = float(np.mean(shifts_ms)) if shifts_ms else 24.0
    return aligned_times, {
        "aligned_count": aligned_cnt,
        "mean_backshift_ms": round(mean_shift, 2),
    }


def _prepare_guitar_composite_audio(
    wav_path: str,
    midi_min: int,
    midi_max: int,
    polyphonic_chords: bool,
    bass_emphasis: bool,
    beat_times: np.ndarray | None,
    blend_piano_path: str | None,
    keys_other_blend_path: str | None,
    banjo_other_path: str | None,
    fmin_note: str | None,
    n_bins: int | None,
    mix_wav: str | None,
    other_hook_path: str | None,
    reclaim_ghost_piano: bool,
    reclaim_thumb_bass: bool,
    ghost_detector_fn: Callable[[str], dict] | None,
    acoustic_bleed_detector_fn: Callable[[str], dict] | None,
    guitar_merge_other: bool,
    fold_disabled_keys: bool,
    reclaim_drumless_transients: bool,
    piano_dominance_gate: bool,
    out_rescued_audio: dict | None,
    guitar_voice: str = "auto",
    beats_per_bar: int = 4,
    suppress_other_rescue: bool = False,
) -> dict | None:
    """Prepare composite stem waveforms, dominance masks, CQT magnitude, RMS, and onset strength."""
    if bass_emphasis:
        midi_min = 28  # E1 (41.2 Hz)
        midi_max = 62  # D4 (293.7 Hz)
        n_fund_bins = midi_max - midi_min + 1  # 35 semitone bins in E1-D4
        n_bins = n_fund_bins + 19              # Include +12 and +19 harmonics for sub-harmonic summation
    else:
        if fmin_note is not None:
            midi_min = int(round(librosa.note_to_midi(fmin_note)))
            if n_bins is not None:
                midi_max = midi_min + int(n_bins) - 1
            else:
                n_bins = midi_max - midi_min + 1
        else:
            # Section 1.1: Strictly clamp PART GUITAR frequency window to MIDI 36..88 (C2..E6)
            midi_min = max(36, int(midi_min))
            if n_bins is not None:
                midi_max = min(88, midi_min + int(n_bins) - 1)
            else:
                midi_max = min(88, int(midi_max))
            n_bins = midi_max - midi_min + 1
        n_fund_bins = n_bins

    role_name = "bass" if bass_emphasis else ("keys" if fmin_note is not None else "guitar")

    oenv_stereo_max = None
    panned_lead_isolated = False
    lr_corr = 1.0
    stereo_lr_box: dict = {}
    if role_name == "guitar":
        y_raw, oenv_stereo_max, st_stats = build_stereo_spotlight_guitar_signal(
            wav_path,
            sr=CQT_SR,
            win_sec=1.0,
            guitar_voice=guitar_voice,
            out_stereo_channels=stereo_lr_box,
        )
        sr = CQT_SR
        panned_lead_isolated = bool(st_stats.get("panned_lead_isolated", False))
        lr_corr = float(st_stats.get("lr_corr", 1.0))
        if st_stats.get("is_stereo_split", False):
            lead_iso_suffix = (
                f" | panned lead isolated ({st_stats['lead_side']}, "
                f"rhythm_cancel={float(st_stats.get('rhythm_cancel_hi', 0.65)) * float(st_stats.get('rhythm_alpha', 0.0)):.2f}x"
                f"{', inverted_from_rhythm' if st_stats.get('inverted_from_loud_rhythm') else ''})"
                if panned_lead_isolated
                else ""
            )
            sp_lbl = "PART RHYTHM" if str(guitar_voice or "").strip().lower() == "rhythm_counter" else "PART GUITAR"
            print(
                f"  [StereoSpotlight] {sp_lbl}: L-R corr={st_stats['lr_corr']:.3f} -> "
                f"spotlighted {st_stats['left_wins']} Left / {st_stats['right_wins']} Right "
                f"(of {st_stats['total_wins']}) 1.0s riff windows{lead_iso_suffix}",
                flush=True,
            )
    else:
        y_raw, sr = librosa.load(wav_path, sr=CQT_SR, mono=True)
    stem_dir_abs = os.path.dirname(os.path.abspath(wav_path))
    yv_hygiene = None
    if role_name == "guitar":
        vocals_path_g = os.path.join(stem_dir_abs, "vocals.wav")
        if os.path.exists(vocals_path_g):
            try:
                yv_hygiene, _ = librosa.load(vocals_path_g, sr=sr, mono=True)
            except Exception:
                yv_hygiene = None

    # 0. Reclaim "Ghost Piano" High-Register Lead Guitar Bleed (v4.7), Acoustic Thumb-Bass Bleed (v5.2),
    #    & v5.4.4 Piano Cross-Bleed Dominance Gate + Windowed `other.wav` Guitar Rescue
    y_ghost_piano_raw = None
    piano_muted_mask = None
    periodic_strum_mask = None
    periodic_beat_arpeggio_mask = None
    backbeat_skank_mask = None
    y_piano_probe = None
    y_other_probe = None
    if role_name == "guitar":
        has_deformer_granular = has_raw_deformer_granular_stems(stem_dir_abs)
        if has_deformer_granular and blend_piano_path is None:
            reclaim_ghost_piano = False
        cand_piano_file = blend_piano_path or os.path.join(stem_dir_abs, "piano.wav")
        # On DeFormer 12-stem folders, `other.wav` sums `wind + strings + pitched_perc + sitar + sfx`
        # (brass, orchestral strings, live crowd cheering/singing) — never blend it into PART GUITAR!
        cand_other_file = (
            None
            if (suppress_other_rescue or has_deformer_granular)
            else (other_hook_path or banjo_other_path or os.path.join(stem_dir_abs, "other.wav"))
        )
        if cand_piano_file and os.path.exists(cand_piano_file):
            try:
                if fold_disabled_keys:
                    y_piano_probe, _, _ = build_stereo_spotlight_guitar_signal(cand_piano_file, sr=CQT_SR, win_sec=1.0)
                else:
                    y_piano_probe, _ = librosa.load(cand_piano_file, sr=CQT_SR, mono=True)
            except Exception:
                y_piano_probe = None
        if cand_other_file and os.path.exists(cand_other_file):
            try:
                y_other_probe, _ = librosa.load(cand_other_file, sr=CQT_SR, mono=True)
            except Exception:
                y_other_probe = None

        if not reclaim_ghost_piano and not has_deformer_granular and cand_piano_file and os.path.exists(cand_piano_file):
            gp_check = ghost_detector_fn(stem_dir_abs) if ghost_detector_fn is not None else {}
            reclaim_ghost_piano = bool(gp_check.get("is_ghost_piano", False))

        if fold_disabled_keys:
            # Upgrade 1.3: keys == False (e.g. guitar_band_no_keys) -> disable PianoDominanceGate muting
            # and rescue piano.wav (>= 220 Hz) in 1.0s windows where guitar.wav is quiet OR where piano.wav
            # carries a higher-crest clean melodic lead riff while guitar.wav holds steady rhythm chords
            if y_piano_probe is not None and y_piano_probe.size > 512 and y_raw.size > 512:
                y_p_hp = highpass_filter(y_piano_probe, sr, 220.0)
                y_g_mel = bandpass_filter(y_raw, sr, 300.0, 3800.0)
                min_gp = min(len(y_raw), len(y_p_hp))
                if min_gp > 512:
                    o_g_mel = librosa.onset.onset_strength(y=librosa.util.normalize(y_g_mel[:min_gp]), sr=sr, hop_length=HOP_LENGTH)
                    o_p_mel = librosa.onset.onset_strength(y=librosa.util.normalize(y_p_hp[:min_gp]), sr=sr, hop_length=HOP_LENGTH)
                    win_s = max(512, int(round(1.0 * float(sr))))
                    g_win_rms = [
                        float(np.sqrt(np.mean(y_raw[w0 : min(min_gp, w0 + win_s)] ** 2)))
                        for w0 in range(0, min_gp, win_s)
                    ]
                    pos_gw = [v for v in g_win_rms if v > 1e-4]
                    g_p80_p = float(np.percentile(pos_gw, 80)) if pos_gw else 0.01
                    rescued_p_wins = 0
                    for idx_w, w0 in enumerate(range(0, min_gp, win_s)):
                        w1 = min(min_gp, w0 + win_s)
                        gw_v = g_win_rms[idx_w]
                        pw_v = float(np.sqrt(np.mean(y_p_hp[w0:w1] ** 2)))
                        if pw_v < 0.0020:
                            continue
                        f0_w = int(w0 // HOP_LENGTH)
                        f1_w = max(f0_w + 1, int(w1 // HOP_LENGTH))
                        fg = o_g_mel[f0_w : min(len(o_g_mel), f1_w)]
                        fp = o_p_mel[f0_w : min(len(o_p_mel), f1_w)]
                        g_crest = (float(np.max(fg)) / (float(np.mean(fg)) + 1e-5)) if fg.size > 1 else 1.0
                        p_crest = (float(np.max(fp)) / (float(np.mean(fp)) + 1e-5)) if fp.size > 1 else 1.0
                        is_quiet_gtr = gw_v < 0.42 * g_p80_p and pw_v >= 0.40 * max(gw_v, 1e-6)
                        is_melodic_lead_over_rhythm = (
                            pw_v >= 0.22 * max(gw_v, 1e-6)
                            and p_crest >= 2.15
                            and p_crest >= 1.15 * g_crest
                            and g_crest < 2.45
                        )
                        if is_quiet_gtr or is_melodic_lead_over_rhythm:
                            blend_w = 0.75 if is_quiet_gtr else 0.65
                            y_raw[w0:w1] = y_raw[w0:w1] + blend_w * y_p_hp[w0:w1]
                            rescued_p_wins += 1
                    if rescued_p_wins > 0:
                        print(
                            f"  [PianoLeadRescue] PART GUITAR: rescued {rescued_p_wins}/{len(g_win_rms)} "
                            f"1.0s clean-lead windows from piano.wav",
                            flush=True,
                        )
                y_ghost_piano_raw = y_piano_probe
            piano_dominance_gate = False
        elif reclaim_ghost_piano and y_piano_probe is not None:
            y_ghost_piano_raw = y_piano_probe
            min_gp = min(len(y_raw), len(y_ghost_piano_raw))
            if min_gp > 0:
                y_raw[:min_gp] = y_raw[:min_gp] + y_ghost_piano_raw[:min_gp]
        elif piano_dominance_gate and y_piano_probe is not None:
            # DeFormer 12-stem guard: canonical `piano.wav` sums `piano_acoustic + keys_synth`,
            # where ambient synth pads can play alongside real acoustic guitar without bleeding
            # into `ac_guitar.wav`. Narrow cross-bleed muting to `piano_acoustic.wav` ONLY on
            # acoustic-guitar-dominant songs so electric-guitar songs still mute `keys_synth` bleed.
            y_piano_dom = y_piano_probe
            cand_pa_file = os.path.join(stem_dir_abs, "piano_acoustic.wav")
            cand_eg_file = os.path.join(stem_dir_abs, "e_guitar.wav")
            cand_ag_file = os.path.join(stem_dir_abs, "ac_guitar.wav")
            prefer_pa_only = False
            if (
                blend_piano_path is None
                and os.path.exists(cand_pa_file)
                and os.path.exists(cand_eg_file)
                and os.path.exists(cand_ag_file)
            ):
                try:
                    eg_arr, _ = _sf.read(cand_eg_file, dtype="float32", always_2d=True)
                    ag_arr, _ = _sf.read(cand_ag_file, dtype="float32", always_2d=True)
                    eg_rms = float(np.sqrt(np.mean(eg_arr ** 2))) if eg_arr.size > 0 else 0.0
                    ag_rms = float(np.sqrt(np.mean(ag_arr ** 2))) if ag_arr.size > 0 else 0.0
                    prefer_pa_only = bool(ag_rms > 1.25 * eg_rms and ag_rms >= 0.005)
                except Exception:
                    prefer_pa_only = False
            if prefer_pa_only:
                try:
                    y_piano_dom, _ = librosa.load(cand_pa_file, sr=CQT_SR, mono=True)
                except Exception:
                    y_piano_dom = y_piano_probe
            # Upgrade 5.1: Piano Cross-Bleed Dominance Gate (0.5s windows where piano_rms >= 2.2 * guitar_rms)
            piano_muted_mask, pdom_stats = compute_piano_cross_bleed_dominance_mask(
                y_raw, y_piano_dom, sr=sr, hop_length=HOP_LENGTH, win_sec=0.5, dominance_ratio=2.2
            )
            if pdom_stats["muted_windows"] > 0:
                print(
                    f"  [PianoDominanceGate] PART GUITAR: muted {pdom_stats['muted_windows']}/"
                    f"{pdom_stats['total_windows']} 0.5s solo-piano windows",
                    flush=True,
                )
            if pdom_stats["muted_ratio"] >= 0.90:
                raw_gtr_rms = float(np.sqrt(np.mean(y_raw ** 2))) if y_raw.size > 0 else 0.0
                if raw_gtr_rms < 0.012:
                    return None

        # Upgrade 5.2: Windowed 2.0s other.wav Guitar Rescue, Periodic Strum & Backbeat Pocket Detector
        y_raw, periodic_strum_mask, rescue_stats = rescue_windowed_other_guitar_and_strums(
            y_raw,
            y_other_probe,
            y_piano=(None if (reclaim_ghost_piano or fold_disabled_keys) else y_piano_probe),
            sr=sr,
            hop_length=HOP_LENGTH,
            win_sec=2.0,
            force_merge_other=bool(guitar_merge_other or fold_disabled_keys),
            beat_times=beat_times,
            beats_per_bar=beats_per_bar,
            guitar_voice=guitar_voice,
        )
        periodic_beat_arpeggio_mask = rescue_stats.get("periodic_beat_arpeggio_mask")
        arp_wins = int(rescue_stats.get("periodic_beat_arpeggio_windows", 0))
        backbeat_skank_mask = rescue_stats.get("backbeat_skank_mask")
        skank_wins = int(rescue_stats.get("backbeat_skank_windows", 0))
        if rescue_stats["rescued_windows"] > 0 or rescue_stats["periodic_strum_windows"] > 0 or skank_wins > 0 or arp_wins > 0:
            skank_suffix = f"; backbeat_skank_windows={skank_wins}" if skank_wins > 0 else ""
            arp_suffix = f"; rolling_arpeggio_windows={arp_wins}" if arp_wins > 0 else ""
            print(
                f"  [GuitarRescue] PART GUITAR: blended other.wav in "
                f"{rescue_stats['rescued_windows']}/{rescue_stats['total_windows']} 2.0s windows; "
                f"periodic_strum_windows={rescue_stats['periodic_strum_windows']}{skank_suffix}{arp_suffix}",
                flush=True,
            )

        cand_bass_file = os.path.join(stem_dir_abs, "bass.wav")
        if not reclaim_thumb_bass and cand_bass_file and os.path.exists(cand_bass_file):
            ab_check = acoustic_bleed_detector_fn(stem_dir_abs) if acoustic_bleed_detector_fn is not None else {}
            reclaim_thumb_bass = bool(ab_check.get("is_acoustic_thumb_bass", False))
        if reclaim_thumb_bass and cand_bass_file and os.path.exists(cand_bass_file):
            y_thumb_bass_raw, _ = librosa.load(cand_bass_file, sr=CQT_SR, mono=True)
            min_tb = min(len(y_raw), len(y_thumb_bass_raw))
            if min_tb > 0:
                y_raw[:min_tb] = y_raw[:min_tb] + 0.35 * y_thumb_bass_raw[:min_tb]

        if out_rescued_audio is not None:
            out_rescued_audio["y_guitar_composite"] = y_raw.copy()
            out_rescued_audio["sr"] = sr

    raw_rms_med = float(np.median(np.abs(y_raw))) if y_raw.size > 0 else 0.0
    y = _safe_normalize(y_raw)

    # 1. PART KEYS: Blend 0.5 * other.wav (high-passed > 300 Hz) when piano.wav RMS is low
    if keys_other_blend_path and os.path.exists(keys_other_blend_path):
        y_other, _ = librosa.load(keys_other_blend_path, sr=CQT_SR, mono=True)
        y_other_hp = highpass_filter(y_other, sr, 300.0)
        min_len = min(len(y), len(y_other_hp))
        y = y[:min_len]
        y_other_hp = _safe_normalize(y_other_hp[:min_len], floor=1e-5)

        if raw_rms_med < 0.025:
            y = librosa.util.normalize(y + 0.50 * y_other_hp)
        else:
            rms_p = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
            rms_o = librosa.feature.rms(y=y_other_hp, hop_length=HOP_LENGTH)[0]
            p_med = float(np.median(rms_p[rms_p > 1e-5])) if np.any(rms_p > 1e-5) else 1.0
            o_high = float(np.percentile(rms_o[rms_o > 1e-5], 65)) if np.any(rms_o > 1e-5) else 1.0
            active_other = (rms_o >= o_high) & (rms_p < 0.75 * p_med)
            if np.any(active_other):
                frame_weights = np.where(active_other, 0.50, 0.0)
                sample_weights = np.repeat(frame_weights, HOP_LENGTH)[: len(y)]
                if len(sample_weights) < len(y):
                    sample_weights = np.pad(sample_weights, (0, len(y) - len(sample_weights)))
                y = librosa.util.normalize(y + sample_weights * y_other_hp)

    # 2. PART BASS vs PART GUITAR Sub-Band Filtering
    y_cqt_source = y
    pluck_valley_ratio = None
    if bass_emphasis:
        # v4.8 Dual-Band Bass Pluck Detection: 35-280 Hz fundamental + 250-1200 Hz pick/finger transients
        dual_bass = _ai_ref_dual_band(y_raw, sr=sr)
        y_bass_low = dual_bass["y_sub"]
        # Keep 35 Hz - 900 Hz for CQT so 2nd (+12) and 3rd (+19) harmonics feed sub-harmonic f0 summation
        y_cqt_source = librosa.util.normalize(bandpass_filter(y_raw, sr, 35.0, 900.0))
        y = y_bass_low
        pluck_valley_ratio = dual_bass["pluck_valley_ratio"]
    elif polyphonic_chords and fmin_note is None:
        # Attenuate sub-bass fundamental bleed on PART GUITAR when PART BASS is active while
        # preserving low E2 (82.4 Hz) / G2 (98.0 Hz) / A2 (110.0 Hz) lead guitar fundamentals;
        # extend down to 72 Hz when solo acoustic thumb-bass is reclaimed
        hp_cutoff = 72.0 if reclaim_thumb_bass else 78.0
        y = librosa.util.normalize(highpass_filter(y, sr, hp_cutoff))
        y_cqt_source = y

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)

    fmin = float(librosa.midi_to_hz(midi_min))
    cqt_mag = np.abs(
        librosa.cqt(
            y=y_cqt_source,
            sr=sr,
            hop_length=HOP_LENGTH,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=BINS_PER_OCTAVE,
        )
    )
    if bass_emphasis:
        rms = dual_bass["rms_sub"].copy()
        onset_env = dual_bass["onset_blended"].copy()
    else:
        rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
        if role_name == "guitar":
            if (
                str(guitar_voice or "auto").strip().lower() == "lead_priority"
                and float(lr_corr) >= 0.90
                and y_raw.size >= 512
            ):
                y_lead_hi = bandpass_filter(y_raw, sr, 240.0, 3800.0)
                if float(np.max(np.abs(y_lead_hi))) > 1e-6:
                    oenv_lead_hi = librosa.onset.onset_strength(
                        y=librosa.util.normalize(y_lead_hi), sr=sr, hop_length=HOP_LENGTH
                    )
                    n_hl = min(len(onset_env), len(oenv_lead_hi))
                    o_p90_hl = float(np.percentile(onset_env[onset_env > 0], 90)) if np.any(onset_env > 0) else 1.0
                    hi_p90_hl = float(np.percentile(oenv_lead_hi[oenv_lead_hi > 0], 90)) if np.any(oenv_lead_hi > 0) else 1.0
                    oenv_hi_scaled = (o_p90_hl / max(hi_p90_hl, 1e-6)) * oenv_lead_hi[:n_hl]
                    onset_env[:n_hl] = (0.75 * oenv_hi_scaled + 0.25 * onset_env[:n_hl]).astype(onset_env.dtype)
            if oenv_stereo_max is not None and len(oenv_stereo_max) > 0:
                n_st = min(len(onset_env), len(oenv_stereo_max))
                o_p90_s = float(np.percentile(onset_env[onset_env > 0], 90)) if np.any(onset_env > 0) else 1.0
                st_p90 = float(np.percentile(oenv_stereo_max[oenv_stereo_max > 0], 90)) if np.any(oenv_stereo_max > 0) else 1.0
                onset_env[:n_st] = np.maximum(
                    onset_env[:n_st],
                    0.88 * (o_p90_s / max(st_p90, 1e-6)) * oenv_stereo_max[:n_st],
                )
            # Upgrade 1.2: Reclaim high-frequency pick/body transients from drums.wav when drums == False
            if reclaim_drumless_transients:
                drums_pick_path = os.path.join(stem_dir_abs, "drums.wav")
                if os.path.exists(drums_pick_path):
                    try:
                        yd_pick, _ = librosa.load(drums_pick_path, sr=sr, mono=True)
                        if yd_pick.size > 512:
                            yd_hp = highpass_filter(yd_pick[: len(y_raw)], sr, 800.0)
                            if float(np.max(np.abs(yd_hp))) > 1e-5:
                                d_oenv = librosa.onset.onset_strength(
                                    y=librosa.util.normalize(yd_hp), sr=sr, hop_length=HOP_LENGTH
                                )
                                n_d = min(len(onset_env), len(d_oenv))
                                o_p90 = float(np.percentile(onset_env[onset_env > 0], 90)) if np.any(onset_env > 0) else 1.0
                                d_p90 = float(np.percentile(d_oenv[d_oenv > 0], 90)) if np.any(d_oenv > 0) else 1.0
                                onset_env[:n_d] += 0.28 * (o_p90 / max(d_p90, 1e-6)) * d_oenv[:n_d]
                    except Exception:
                        pass

            # Upgrade 5.2: Spectral-flatness hi-hat bleed penalty, relaxed during periodic strumming or Beat 2&4 skanks
            if y.size > 512:
                spec_flat = librosa.feature.spectral_flatness(y=y, hop_length=HOP_LENGTH)[0]
                nf_fl = min(len(onset_env), len(spec_flat))
                gv_norm = str(guitar_voice or "auto").strip().lower()
                for f_fl in range(nf_fl):
                    is_pstrum = bool(
                        periodic_strum_mask is not None
                        and f_fl < len(periodic_strum_mask)
                        and periodic_strum_mask[f_fl]
                    )
                    is_bskank = bool(
                        backbeat_skank_mask is not None
                        and f_fl < len(backbeat_skank_mask)
                        and backbeat_skank_mask[f_fl]
                    )
                    fl_v = float(spec_flat[f_fl])
                    if is_pstrum:
                        if fl_v > 0.56:
                            onset_env[f_fl] *= 0.88
                        else:
                            onset_env[f_fl] *= 1.15
                    elif is_bskank and fl_v <= 0.55:
                        if gv_norm == "rhythm_pocket":
                            onset_env[f_fl] *= 1.10
                    elif fl_v > 0.34:
                        onset_env[f_fl] *= 0.58

            # Upgrade 5.1: Mute solo-piano cross-bleed windows BEFORE onset calibration
            if piano_muted_mask is not None and np.any(piano_muted_mask):
                n_pm = min(len(onset_env), len(rms), len(piano_muted_mask))
                pm_slice = piano_muted_mask[:n_pm]
                onset_env[:n_pm][pm_slice] = 0.0
                rms[:n_pm][pm_slice] = 0.0

    return {
        "midi_min": midi_min,
        "midi_max": midi_max,
        "n_fund_bins": n_fund_bins,
        "n_bins": n_bins,
        "role_name": role_name,
        "stem_dir_abs": stem_dir_abs,
        "y_raw": y_raw,
        "sr": sr,
        "y": y,
        "yv_hygiene": yv_hygiene,
        "y_ghost_piano_raw": y_ghost_piano_raw,
        "y_other_probe": y_other_probe,
        "periodic_strum_mask": periodic_strum_mask,
        "periodic_beat_arpeggio_mask": periodic_beat_arpeggio_mask,
        "backbeat_skank_mask": backbeat_skank_mask,
        "piano_muted_mask": piano_muted_mask,
        "mix_rms": mix_rms,
        "mix_floor": mix_floor,
        "pluck_valley_ratio": pluck_valley_ratio,
        "fmin": fmin,
        "cqt_mag": cqt_mag,
        "rms": rms,
        "onset_env": onset_env,
        "reclaim_ghost_piano": reclaim_ghost_piano,
        "panned_lead_isolated": panned_lead_isolated,
        "lr_corr": lr_corr,
        "guitar_voice": guitar_voice,
        "y_stereo_L": stereo_lr_box.get("y_L"),
        "y_stereo_R": stereo_lr_box.get("y_R"),
        "beats_per_bar": int(beats_per_bar),
    }


def _rescue_contrast_masked_soft_guitar_onsets(
    onset_frames: np.ndarray,
    onset_env: np.ndarray,
    rms: np.ndarray,
    y_raw: np.ndarray | None,
    cqt_mag: np.ndarray,
    beat_times: np.ndarray | None,
    mix_rms: np.ndarray | None,
    mix_floor: float,
    stem_floor: float,
    piano_muted_mask: np.ndarray | None = None,
    crescendo_plateau_climax_mask: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Recover audible soft-guitar onsets in starved 4-bar windows masked by louder choruses
    using section-normalized peak picking gated by real RMS and CQT `fresh_attack`.
    """
    empty_stats = {"rescued_onsets": 0, "rescued_windows": 0}
    if (
        len(onset_env) <= 16
        or cqt_mag.shape[1] <= 4
        or len(rms) == 0
        or beat_times is None
        or len(beat_times) < 5
    ):
        return onset_frames, empty_stats

    pos_rms = rms[rms > 1e-4]
    if pos_rms.size == 0:
        return onset_frames, empty_stats
    med_active_rms = float(np.median(pos_rms))
    p90_active_rms = float(np.percentile(pos_rms, 90))
    if med_active_rms < 1e-4 or p90_active_rms < 1e-4:
        return onset_frames, empty_stats

    pos_oenv = onset_env[onset_env > 1e-6]
    if pos_oenv.size == 0:
        return onset_frames, empty_stats
    global_oenv_p95 = float(np.percentile(pos_oenv, 95))
    if global_oenv_p95 <= 1e-6:
        return onset_frames, empty_stats

    n_total = min(len(onset_env), len(rms), int(cqt_mag.shape[1]))
    existing_frames = [int(f) for f in onset_frames]
    added_frames: list[int] = []
    rescued_windows = 0
    audible_stem_floor = max(float(stem_floor), 0.35 * med_active_rms)

    for b_i in range(0, len(beat_times) - 4, 16):
        s0 = float(beat_times[b_i])
        s1 = float(beat_times[min(b_i + 16, len(beat_times) - 1)])
        dur = s1 - s0
        if dur < 1.0 or s1 < FIRST_GEM_MIN_SEC + 0.5:
            continue

        f0 = max(0, int(librosa.time_to_frames(s0, sr=sr, hop_length=hop_length)))
        f1 = min(n_total, int(librosa.time_to_frames(s1, sr=sr, hop_length=hop_length)))
        win_frames = f1 - f0
        if win_frames < 8:
            continue

        if crescendo_plateau_climax_mask is not None:
            pc_slice = crescendo_plateau_climax_mask[f0 : min(len(crescendo_plateau_climax_mask), f1)]
            if pc_slice.size > 0 and float(np.mean(pc_slice)) >= 0.20:
                continue

        if piano_muted_mask is not None:
            pm_slice = piano_muted_mask[f0 : min(len(piano_muted_mask), f1)]
            unm = ~pm_slice
            if len(unm) < win_frames:
                unm = np.pad(unm, (0, win_frames - len(unm)), constant_values=True)
            if float(np.mean(unm)) < 0.35:
                continue
        else:
            unm = np.ones(win_frames, dtype=bool)

        r_unm = rms[f0:f1][unm]
        seg_rms = float(np.sqrt(np.mean(r_unm ** 2)))
        seg_med_rms = float(np.median(r_unm))
        if seg_rms < 0.50 * med_active_rms or seg_rms > 1.15 * med_active_rms:
            continue
        if seg_med_rms < 0.45 * med_active_rms:
            continue

        if y_raw is not None and len(y_raw) > 0:
            i0 = max(0, int(round(s0 * sr)))
            i1 = min(len(y_raw), int(round(s1 * sr)))
            if i1 > i0:
                raw_seg_rms = float(np.sqrt(np.mean(y_raw[i0:i1] ** 2)))
                if raw_seg_rms < 0.0055:
                    continue

        cur_in_win = [f for f in existing_frames if f0 <= f < f1]
        cur_nps = float(len(cur_in_win)) / dur
        loc_oenv_p95 = float(np.percentile(onset_env[f0:f1][unm], 95))
        if cur_nps >= 0.65 or loc_oenv_p95 >= 0.50 * global_oenv_p95:
            continue

        seg_o = onset_env[f0:f1].astype(np.float64, copy=True)
        seg_o[~unm] = 0.0
        o_ref = max(float(np.max(seg_o)), 0.12 * global_oenv_p95)
        if o_ref <= 1e-8:
            continue
        seg_o_norm = seg_o / o_ref

        cands = librosa.onset.onset_detect(
            onset_envelope=seg_o_norm,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=0.14,
            wait=8,
            units="frames",
        )
        win_kept: list[int] = []
        for cf in cands:
            gf = f0 + int(cf)
            if gf < 0 or gf >= n_total:
                continue
            if (
                crescendo_plateau_climax_mask is not None
                and gf < len(crescendo_plateau_climax_mask)
                and bool(crescendo_plateau_climax_mask[gf])
            ):
                continue
            if piano_muted_mask is not None and gf < len(piano_muted_mask) and bool(piano_muted_mask[gf]):
                continue
            if any(abs(gf - ex_f) <= 6 for ex_f in existing_frames):
                continue
            if any(abs(gf - kf) <= 6 for kf in added_frames) or any(abs(gf - kf) <= 6 for kf in win_kept):
                continue
            t_gf = float(librosa.frames_to_time(gf, sr=sr, hop_length=hop_length))
            if t_gf < FIRST_GEM_MIN_SEC:
                continue
            if not is_onset_audible(t_gf, sr, mix_rms, mix_floor, rms, audible_stem_floor):
                continue

            sl_cur = np.mean(cqt_mag[:, gf : min(n_total, gf + 4)], axis=1)
            sl_pre = np.mean(cqt_mag[:, max(0, gf - 4) : max(1, gf)], axis=1)
            sv_cur = harmonic_sieve(sl_cur)
            sv_pre = harmonic_sieve(sl_pre)
            fr_cur = harmonic_sieve(np.maximum(sv_cur - 0.72 * sv_pre, 0.0))
            max_sv_cur = float(np.max(sv_cur))
            if max_sv_cur > 1e-6 and float(np.max(fr_cur)) >= 0.36 * max_sv_cur:
                win_kept.append(gf)

        max_add = max(0, int(round(2.2 * dur)) - len(cur_in_win))
        if len(win_kept) > max_add:
            win_kept = sorted(
                sorted(win_kept, key=lambda x: (float(onset_env[x]), -x), reverse=True)[:max_add]
            )
        if win_kept:
            added_frames.extend(win_kept)
            rescued_windows += 1

    if not added_frames:
        return onset_frames, empty_stats

    merged = np.array(sorted(set(existing_frames + added_frames)), dtype=np.int64)
    return merged, {"rescued_onsets": len(added_frames), "rescued_windows": rescued_windows}


def _rescue_starved_bar_strums(
    onset_frames: np.ndarray,
    onset_env: np.ndarray,
    rms: np.ndarray,
    y_raw: np.ndarray | None,
    cqt_mag: np.ndarray,
    beat_times: np.ndarray | None,
    mix_rms: np.ndarray | None,
    mix_floor: float,
    stem_floor: float,
    piano_muted_mask: np.ndarray | None = None,
    crescendo_plateau_climax_mask: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    beats_per_bar: int = 4,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Recover real acoustic/clean guitar strums inside individual starved bars (<= 1 existing onset)
    that were missed by a chorus-calibrated global `delta` — preventing both bar dropouts and
    phantom 3–6 beat `SWALLOWED_STRUMS` sustains from the preceding bar.

    Strict guards ensure true sustained holds / ambient pads (no sharp CQT fresh attacks) and
    silent / piano-muted bars are never falsely populated.
    """
    empty_stats = {"rescued_onsets": 0, "rescued_bars": 0}
    bpb = max(2, int(beats_per_bar))
    if (
        len(onset_env) <= 16
        or cqt_mag.shape[1] <= 4
        or len(rms) == 0
        or beat_times is None
        or len(beat_times) < bpb + 1
    ):
        return onset_frames, empty_stats

    pos_rms = rms[rms > 1e-4]
    pos_oenv = onset_env[onset_env > 1e-6]
    if pos_rms.size == 0 or pos_oenv.size == 0:
        return onset_frames, empty_stats
    med_active_rms = float(np.median(pos_rms))
    global_oenv_p95 = float(np.percentile(pos_oenv, 95))
    if med_active_rms < 1e-4 or global_oenv_p95 <= 1e-6:
        return onset_frames, empty_stats

    n_total = min(len(onset_env), len(rms), int(cqt_mag.shape[1]))
    existing_frames = [int(f) for f in onset_frames]
    added_frames: list[int] = []
    rescued_bars = 0
    audible_stem_floor = max(float(stem_floor), 0.30 * med_active_rms)

    for b_i in range(0, len(beat_times) - bpb, bpb):
        s0 = float(beat_times[b_i])
        s1 = float(beat_times[b_i + bpb])
        dur = s1 - s0
        if dur < 0.6 or s1 < FIRST_GEM_MIN_SEC + 0.3:
            continue

        f0 = max(0, int(librosa.time_to_frames(s0, sr=sr, hop_length=hop_length)))
        f1 = min(n_total, int(librosa.time_to_frames(s1, sr=sr, hop_length=hop_length)))
        win_frames = f1 - f0
        if win_frames < 8:
            continue

        # Only touch genuinely starved bars (0 or 1 onset already detected in this bar)
        cur_in_bar = [f for f in existing_frames if f0 <= f < f1]
        if len(cur_in_bar) > 1:
            continue

        if crescendo_plateau_climax_mask is not None:
            pc_slice = crescendo_plateau_climax_mask[f0 : min(len(crescendo_plateau_climax_mask), f1)]
            if pc_slice.size > 0 and float(np.mean(pc_slice)) >= 0.20:
                continue

        if piano_muted_mask is not None:
            pm_slice = piano_muted_mask[f0 : min(len(piano_muted_mask), f1)]
            unm = ~pm_slice
            if len(unm) < win_frames:
                unm = np.pad(unm, (0, win_frames - len(unm)), constant_values=True)
            if float(np.mean(unm)) < 0.60:
                continue
        else:
            unm = np.ones(win_frames, dtype=bool)

        r_unm = rms[f0:f1][unm]
        seg_rms = float(np.sqrt(np.mean(r_unm ** 2)))
        if seg_rms < max(0.0080, 0.35 * med_active_rms):
            continue

        if y_raw is not None and len(y_raw) > 0:
            i0 = max(0, int(round(s0 * sr)))
            i1 = min(len(y_raw), int(round(s1 * sr)))
            if i1 > i0 and float(np.sqrt(np.mean(y_raw[i0:i1] ** 2))) < 0.0085:
                continue

        seg_o = onset_env[f0:f1].astype(np.float64, copy=True)
        seg_o[~unm] = 0.0
        loc_max_o = float(np.max(seg_o))
        loc_med_o = float(np.median(seg_o[unm])) if np.any(unm) else 0.0
        # Require distinct strum/pick peaks (rejects flat sustained pads or E-bow drones)
        if loc_max_o < max(0.32 * global_oenv_p95, 2.1 * max(loc_med_o, 0.05)):
            continue

        seg_o_norm = seg_o / max(loc_max_o, 1e-8)
        cands = librosa.onset.onset_detect(
            onset_envelope=seg_o_norm,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=0.12,
            wait=5,
            units="frames",
        )
        bar_kept: list[int] = []
        for cf in cands:
            gf = f0 + int(cf)
            if gf < 0 or gf >= n_total:
                continue
            if piano_muted_mask is not None and gf < len(piano_muted_mask) and bool(piano_muted_mask[gf]):
                continue
            if any(abs(gf - ex_f) <= 5 for ex_f in existing_frames):
                continue
            if any(abs(gf - kf) <= 5 for kf in added_frames) or any(abs(gf - kf) <= 5 for kf in bar_kept):
                continue
            t_gf = float(librosa.frames_to_time(gf, sr=sr, hop_length=hop_length))
            if t_gf < FIRST_GEM_MIN_SEC:
                continue
            if not is_onset_audible(t_gf, sr, mix_rms, mix_floor, rms, audible_stem_floor):
                continue
            if float(onset_env[gf]) < max(0.22 * global_oenv_p95, 1.5 * max(loc_med_o, 0.05)):
                continue

            sl_cur = np.mean(cqt_mag[:, gf : min(n_total, gf + 4)], axis=1)
            sl_pre = np.mean(cqt_mag[:, max(0, gf - 4) : max(1, gf)], axis=1)
            sv_cur = harmonic_sieve(sl_cur)
            sv_pre = harmonic_sieve(sl_pre)
            fr_cur = harmonic_sieve(np.maximum(sv_cur - 0.72 * sv_pre, 0.0))
            max_sv_cur = float(np.max(sv_cur))
            if max_sv_cur > 1e-6 and float(np.max(fr_cur)) >= 0.34 * max_sv_cur:
                bar_kept.append(gf)

        # Require at least 2 total strums in the starved bar so a lone harmonic ripple never breaks a true hold,
        # while allowing a 1-onset bar (Beat 1 detected) to recover its missing Beat 3 half-note strum.
        if len(cur_in_bar) + len(bar_kept) < 2:
            continue
        max_add = max(0, 6 - len(cur_in_bar))
        if len(bar_kept) > max_add:
            bar_kept = sorted(
                sorted(bar_kept, key=lambda x: (float(onset_env[x]), -x), reverse=True)[:max_add]
            )
        if bar_kept:
            added_frames.extend(bar_kept)
            rescued_bars += 1

    if not added_frames:
        return onset_frames, empty_stats

    merged = np.array(sorted(set(existing_frames + added_frames)), dtype=np.int64)
    return merged, {"rescued_onsets": len(added_frames), "rescued_bars": rescued_bars}


def _rescue_compressed_loud_guitar_onsets(
    onset_frames: np.ndarray,
    onset_env: np.ndarray,
    rms: np.ndarray,
    y_raw: np.ndarray | None,
    cqt_mag: np.ndarray,
    beat_times: np.ndarray | None,
    mix_rms: np.ndarray | None,
    mix_floor: float,
    stem_floor: float,
    piano_muted_mask: np.ndarray | None = None,
    crescendo_plateau_climax_mask: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    beats_per_bar: int = 4,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Recover compressed/distorted wall-of-sound guitar strums in starved peak-section 4-bar windows
    (`seg_rms >= 0.90 * med_active_rms`, `seg_rms >= 0.82 * p90_active_rms`, `cur_nps < 0.65`,
    sustained RMS envelope `p50/p90 >= 0.72` & `p25/p90 >= 0.50`, compressed waveform
    `raw_seg_rms >= 0.055` & `crest <= 5.5`) where earlier clean-guitar spikes pushed global onset
    max-normalization far above the wall-of-sound flux ceiling (`p98(seg_o) < 0.40 * global_oenv_max`).
    Complements `_rescue_contrast_masked_soft_guitar_onsets` while skipping macro-crescendo bars,
    sparse uncompressed acoustic/ballad passages, and flat held drones/feedback tails.
    """
    empty_stats = {"rescued_onsets": 0, "rescued_windows": 0}
    b_step = max(2, int(beats_per_bar))
    if (
        len(onset_env) <= 16
        or cqt_mag.shape[1] <= 4
        or len(rms) == 0
        or beat_times is None
        or len(beat_times) < b_step + 1
    ):
        return onset_frames, empty_stats

    pos_rms = rms[rms > 1e-4]
    if pos_rms.size == 0:
        return onset_frames, empty_stats
    med_active_rms = float(np.median(pos_rms))
    p90_active_rms = float(np.percentile(pos_rms, 90))
    if med_active_rms < 1e-4 or p90_active_rms < 1e-4:
        return onset_frames, empty_stats

    pos_oenv = onset_env[onset_env > 1e-6]
    if pos_oenv.size == 0:
        return onset_frames, empty_stats
    global_oenv_p95 = float(np.percentile(pos_oenv, 95))
    global_oenv_max = float(np.max(pos_oenv))
    if global_oenv_p95 <= 1e-6 or global_oenv_max <= 1e-6:
        return onset_frames, empty_stats

    n_total = min(len(onset_env), len(rms), int(cqt_mag.shape[1]))
    existing_frames = [int(f) for f in onset_frames]
    added_frames: list[int] = []
    rescued_windows = 0
    audible_stem_floor = max(float(stem_floor), 0.75 * med_active_rms)
    win_beats = 4 * b_step

    for b_i in range(0, len(beat_times) - b_step, win_beats):
        b_end = min(b_i + win_beats, len(beat_times) - 1)
        s0 = float(beat_times[b_i])
        s1 = float(beat_times[b_end])
        dur = s1 - s0
        if dur < 1.0 or s1 < FIRST_GEM_MIN_SEC + 0.5:
            continue

        f0 = max(0, int(librosa.time_to_frames(s0, sr=sr, hop_length=hop_length)))
        f1 = min(n_total, int(librosa.time_to_frames(s1, sr=sr, hop_length=hop_length)))
        win_frames = f1 - f0
        if win_frames < 8:
            continue

        if crescendo_plateau_climax_mask is not None:
            pc_slice = crescendo_plateau_climax_mask[f0 : min(len(crescendo_plateau_climax_mask), f1)]
            if pc_slice.size > 0 and float(np.mean(pc_slice)) >= 0.20:
                continue

        if piano_muted_mask is not None:
            pm_slice = piano_muted_mask[f0 : min(len(piano_muted_mask), f1)]
            unm = ~pm_slice
            if len(unm) < win_frames:
                unm = np.pad(unm, (0, win_frames - len(unm)), constant_values=True)
            if float(np.mean(unm)) < 0.35:
                continue
        else:
            unm = np.ones(win_frames, dtype=bool)

        r_unm = rms[f0:f1][unm]
        seg_rms = float(np.sqrt(np.mean(r_unm ** 2)))
        seg_p25_rms, seg_med_rms, seg_p90_rms = (float(v) for v in np.percentile(r_unm, [25, 50, 90]))
        if (
            seg_rms < 0.90 * med_active_rms
            or seg_med_rms < 0.80 * med_active_rms
            or seg_rms < 0.82 * p90_active_rms
        ):
            continue
        # Require a genuinely sustained wall-of-sound RMS envelope (reject sparse plucked/ballad chords
        # that decay to silence between hits)
        if (
            seg_p90_rms <= 1e-6
            or seg_med_rms < 0.72 * seg_p90_rms
            or seg_p25_rms < 0.50 * seg_p90_rms
        ):
            continue

        if y_raw is not None and len(y_raw) > 0:
            i0 = max(0, int(round(s0 * sr)))
            i1 = min(len(y_raw), int(round(s1 * sr)))
            if i1 > i0:
                y_seg = y_raw[i0:i1]
                raw_seg_rms = float(np.sqrt(np.mean(y_seg ** 2)))
                if raw_seg_rms < 0.055:
                    continue
                seg_crest = float(np.max(np.abs(y_seg))) / max(raw_seg_rms, 1e-6)
                if seg_crest > 5.5:
                    continue

        cur_in_win = [f for f in existing_frames if f0 <= f < f1]
        cur_nps = float(len(cur_in_win)) / dur
        if cur_nps >= 0.65:
            continue

        seg_o_unm = onset_env[f0:f1][unm].astype(np.float64)
        loc_oenv_p95 = float(np.percentile(seg_o_unm, 95))
        loc_oenv_max = float(np.max(seg_o_unm))
        loc_oenv_med = float(np.median(seg_o_unm))
        base_o = float(np.percentile(seg_o_unm, 20))
        top_o = float(np.percentile(seg_o_unm, 98))
        if top_o >= 0.40 * global_oenv_max:
            continue

        # Require genuine rhythmic flux modulation (avoid chopping static held chords / feedback tails)
        span_o = top_o - base_o
        if (
            loc_oenv_p95 < 1.25 * max(loc_oenv_med, 1e-6)
            or loc_oenv_max < 1.50 * max(loc_oenv_med, 1e-6)
            or span_o < 0.35 * max(loc_oenv_med, 1e-6)
        ):
            continue

        seg_o = onset_env[f0:f1].astype(np.float64, copy=True)
        seg_o_norm = np.clip((seg_o - base_o) / max(span_o, 1e-6), 0.0, 1.0)
        seg_o_norm[~unm] = 0.0

        beat_sec_w = float(np.clip(dur / max(1.0, float(b_end - b_i)), 0.22, 1.40))
        wait_frames = max(6, int(round(0.42 * beat_sec_w * float(sr) / float(hop_length))))
        min_sep = max(6, wait_frames - 1)

        cands = librosa.onset.onset_detect(
            onset_envelope=seg_o_norm,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=0.22,
            wait=wait_frames,
            units="frames",
        )
        win_kept: list[int] = []
        for cf in cands:
            gf = f0 + int(cf)
            if gf < 0 or gf >= n_total:
                continue
            if (
                crescendo_plateau_climax_mask is not None
                and gf < len(crescendo_plateau_climax_mask)
                and bool(crescendo_plateau_climax_mask[gf])
            ):
                continue
            if piano_muted_mask is not None and gf < len(piano_muted_mask) and bool(piano_muted_mask[gf]):
                continue
            if any(abs(gf - ex_f) <= min_sep for ex_f in existing_frames):
                continue
            if any(abs(gf - kf) <= min_sep for kf in added_frames) or any(abs(gf - kf) <= min_sep for kf in win_kept):
                continue
            t_gf = float(librosa.frames_to_time(gf, sr=sr, hop_length=hop_length))
            if t_gf < FIRST_GEM_MIN_SEC:
                continue
            if not is_onset_audible(t_gf, sr, mix_rms, mix_floor, rms, audible_stem_floor):
                continue

            o_gf = float(onset_env[gf])
            if o_gf < 1.25 * max(loc_oenv_med, 1e-6):
                continue

            sl_cur = np.mean(cqt_mag[:, gf : min(n_total, gf + 4)], axis=1)
            sl_pre = np.mean(cqt_mag[:, max(0, gf - 4) : max(1, gf)], axis=1)
            sv_cur = harmonic_sieve(sl_cur)
            sv_pre = harmonic_sieve(sl_pre)
            fr_cur = harmonic_sieve(np.maximum(sv_cur - 0.72 * sv_pre, 0.0))
            max_sv_cur = float(np.max(sv_cur))
            if max_sv_cur <= 1e-6:
                continue
            fr_rat = float(np.max(fr_cur)) / max_sv_cur
            if fr_rat >= 0.30 or (o_gf >= 1.55 * max(loc_oenv_med, 1e-6) and fr_rat >= 0.16):
                win_kept.append(gf)

        max_add = max(0, int(round(2.6 * dur)) - len(cur_in_win))
        if len(win_kept) > max_add:
            win_kept = sorted(
                sorted(win_kept, key=lambda x: (float(onset_env[x]), -x), reverse=True)[:max_add]
            )
        if win_kept:
            added_frames.extend(win_kept)
            rescued_windows += 1

    if not added_frames:
        return onset_frames, empty_stats

    merged = np.array(sorted(set(existing_frames + added_frames)), dtype=np.int64)
    return merged, {"rescued_onsets": len(added_frames), "rescued_windows": rescued_windows}


def _detect_and_isolate_stereo_solo_bars(
    y_L: np.ndarray | None,
    y_R: np.ndarray | None,
    y_spot: np.ndarray,
    yv_hygiene: np.ndarray | None,
    beat_times: np.ndarray | None,
    crescendo_plateau_climax_mask: np.ndarray | None = None,
    piano_muted_mask: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    beats_per_bar: int = 4,
    solo_stereo_mode: str = "adaptive",
) -> dict:
    """
    Detect vocal-free stereo guitar solo spans via song-relative L-R upper-mid correlation
    shifts and per-channel surge, then isolate the lead channel only inside those solo bars:
      - "panned": corr_hi <= base_corr_hi - 0.14 and side upper-mid surge >= 1.35x -> isolate L or R
        via phase-invariant STFT Wiener residual masking (`adaptive` shifts per bar with 1.12x
        stickiness; `span_locked` locks per contiguous span unless opposite side wins by >= 1.50x).
      - "center": corr_hi >= base_corr_hi + 0.25 and mid upper-mid surge >= 1.50x -> isolate M=(L+R)/2.
      - "register": hi/lo >= 1.45 * base_hl and side surge >= 1.40x -> isolate surging side or y_spot.
    """
    mode = str(solo_stereo_mode or "adaptive").strip().lower()
    if mode not in ("adaptive", "span_locked"):
        mode = "adaptive"

    n_spot = len(y_spot) if y_spot is not None else 0
    n_frames_base = max(1, int(np.ceil(float(n_spot) / float(max(1, hop_length)))))
    inactive = {
        "active": False,
        "mode": mode,
        "solo_bar_mask": np.zeros(n_frames_base, dtype=bool),
        "long_solo_mask": np.zeros(n_frames_base, dtype=bool),
        "solo_bars": [],
        "spans": [],
        "bar_details": [],
        "y_solo_iso": None,
        "base_corr_hi": 1.0,
    }

    b_step = max(2, int(beats_per_bar))
    if (
        y_L is None
        or y_R is None
        or y_spot is None
        or len(y_L) < 2048
        or len(y_R) != len(y_L)
        or len(y_spot) < 2048
        or beat_times is None
        or len(beat_times) < b_step + 1
        or yv_hygiene is None
        or len(yv_hygiene) < 512
    ):
        return inactive

    n_samp = min(len(y_L), len(y_R), len(y_spot))
    y_L_c = np.asarray(y_L[:n_samp], dtype=np.float32)
    y_R_c = np.asarray(y_R[:n_samp], dtype=np.float32)
    y_spot_c = np.asarray(y_spot[:n_samp], dtype=np.float32)

    rms_L_g = float(np.sqrt(np.mean(y_L_c * y_L_c)))
    rms_R_g = float(np.sqrt(np.mean(y_R_c * y_R_c)))
    if rms_L_g < 1e-5 or rms_R_g < 1e-5:
        return inactive
    lr_corr = float(np.corrcoef(y_L_c, y_R_c)[0, 1])
    if not np.isfinite(lr_corr) or lr_corr >= 0.90:
        return inactive

    v_src = yv_hygiene[:n_samp]
    v_rms = librosa.feature.rms(y=v_src, hop_length=hop_length)[0]
    v_act = v_rms[v_rms > 0.008]
    if v_act.size == 0 or (float(len(v_act)) / float(max(len(v_rms), 1))) < 0.15:
        return inactive
    med_v_rms = float(np.median(v_act))
    if med_v_rms < 0.008:
        return inactive

    y_L_hi = bandpass_filter(y_L_c, sr, 650.0, 3200.0)
    y_R_hi = bandpass_filter(y_R_c, sr, 650.0, 3200.0)
    y_L_lo = bandpass_filter(y_L_c, sr, 110.0, 420.0)
    y_R_lo = bandpass_filter(y_R_c, sr, 110.0, 420.0)
    y_M_hi = 0.5 * (y_L_hi + y_R_hi)

    n_frames = max(n_frames_base, len(v_rms))
    solo_bar_mask = np.zeros(n_frames, dtype=bool)
    long_solo_mask = np.zeros(n_frames, dtype=bool)
    inactive["solo_bar_mask"] = solo_bar_mask
    inactive["long_solo_mask"] = long_solo_mask

    bar_feats: list[dict] = []
    for b_i in range(0, len(beat_times) - b_step, b_step):
        b_idx = b_i // b_step
        s0 = float(beat_times[b_i])
        s1 = float(beat_times[min(b_i + b_step, len(beat_times) - 1)])
        if (s1 - s0) < 0.6 or s1 < FIRST_GEM_MIN_SEC + 0.5:
            continue
        f0 = max(0, int(librosa.time_to_frames(s0, sr=sr, hop_length=hop_length)))
        f1 = min(n_frames, int(librosa.time_to_frames(s1, sr=sr, hop_length=hop_length)))
        i0 = max(0, int(round(s0 * sr)))
        i1 = min(n_samp, int(round(s1 * sr)))
        if (f1 - f0) < 4 or (i1 - i0) < 512:
            continue
        if crescendo_plateau_climax_mask is not None:
            pc_sl = crescendo_plateau_climax_mask[f0 : min(len(crescendo_plateau_climax_mask), f1)]
            if pc_sl.size > 0 and float(np.mean(pc_sl)) >= 0.20:
                continue
        if piano_muted_mask is not None:
            pm_sl = piano_muted_mask[f0 : min(len(piano_muted_mask), f1)]
            if pm_sl.size > 0 and float(np.mean(pm_sl)) >= 0.50:
                continue

        v_sl = v_rms[f0 : min(len(v_rms), f1)]
        bar_v_rms = float(np.sqrt(np.mean(v_sl * v_sl))) if v_sl.size > 0 else 0.0
        is_vocal_bar = bool(bar_v_rms >= 0.35 * med_v_rms)
        is_vocal_free = bool(bar_v_rms <= 0.25 * med_v_rms and bar_v_rms <= 0.015)

        lh_seg = y_L_hi[i0:i1]
        rh_seg = y_R_hi[i0:i1]
        ll_seg = y_L_lo[i0:i1]
        rl_seg = y_R_lo[i0:i1]
        mh_seg = y_M_hi[i0:i1]
        sp_seg = y_spot_c[i0:i1]

        l_hi = float(np.sqrt(np.mean(lh_seg * lh_seg)))
        r_hi = float(np.sqrt(np.mean(rh_seg * rh_seg)))
        l_lo = float(np.sqrt(np.mean(ll_seg * ll_seg)))
        r_lo = float(np.sqrt(np.mean(rl_seg * rl_seg)))
        m_hi = float(np.sqrt(np.mean(mh_seg * mh_seg)))
        spot_r = float(np.sqrt(np.mean(sp_seg * sp_seg)))

        if l_hi > 1e-5 and r_hi > 1e-5:
            corr_hi = float(np.corrcoef(lh_seg, rh_seg)[0, 1])
            if not np.isfinite(corr_hi):
                corr_hi = 1.0
        else:
            corr_hi = 1.0

        bar_feats.append(
            {
                "bar": b_idx,
                "f0": f0,
                "f1": f1,
                "i0": i0,
                "i1": i1,
                "is_vocal_bar": is_vocal_bar,
                "is_vocal_free": is_vocal_free,
                "l_hi": l_hi,
                "r_hi": r_hi,
                "m_hi": m_hi,
                "spot_r": spot_r,
                "corr_hi": corr_hi,
                "l_hl": l_hi / max(l_lo, 1e-6),
                "r_hl": r_hi / max(r_lo, 1e-6),
            }
        )

    vocal_bars = [b for b in bar_feats if b["is_vocal_bar"] and max(b["l_hi"], b["r_hi"]) >= 0.004]
    if len(vocal_bars) < 3:
        return inactive

    base_corr_hi = float(np.median([b["corr_hi"] for b in vocal_bars]))
    base_L_hi = max(float(np.median([b["l_hi"] for b in vocal_bars])), 0.004)
    base_R_hi = max(float(np.median([b["r_hi"] for b in vocal_bars])), 0.004)
    base_M_hi = max(float(np.median([b["m_hi"] for b in vocal_bars])), 0.004)
    base_hl = max(float(np.median([0.5 * (b["l_hl"] + b["r_hl"]) for b in vocal_bars])), 0.25)
    active_spot = [b["spot_r"] for b in bar_feats if b["spot_r"] >= 0.005]
    med_spot_rms = float(np.median(active_spot)) if active_spot else 0.01

    inactive["base_corr_hi"] = round(base_corr_hi, 3)

    by_bar = {b["bar"]: b for b in bar_feats}
    cand_arch: dict[int, str] = {}
    for b in bar_feats:
        l_surge = b["l_hi"] / base_L_hi
        r_surge = b["r_hi"] / base_R_hi
        m_surge = b["m_hi"] / base_M_hi
        b["l_surge"] = l_surge
        b["r_surge"] = r_surge
        b["m_surge"] = m_surge
        b["score_L"] = l_surge * (0.75 + 0.25 * min(b["l_hl"] / max(b["r_hl"], 0.25), 2.0))
        b["score_R"] = r_surge * (0.75 + 0.25 * min(b["r_hl"] / max(b["l_hl"], 0.25), 2.0))

        if (
            not b["is_vocal_free"]
            or b["spot_r"] < 0.65 * med_spot_rms
            or max(b["l_hi"], b["r_hi"]) < 0.012
        ):
            continue

        max_side_surge = max(l_surge, r_surge)
        max_hl = max(b["l_hl"], b["r_hl"])
        if b["corr_hi"] <= (base_corr_hi - 0.14) and max_side_surge >= 1.35:
            cand_arch[b["bar"]] = "panned"
        elif b["corr_hi"] >= (base_corr_hi + 0.25) and m_surge >= 1.50:
            cand_arch[b["bar"]] = "center"
        elif max_hl >= (1.45 * base_hl) and max_side_surge >= 1.40:
            cand_arch[b["bar"]] = "register"

    if not cand_arch:
        return inactive

    # Bridge single-bar vocal-free gaps inside contiguous solos
    sorted_cand_bars = sorted(cand_arch.keys())
    bridged_arch = dict(cand_arch)
    for k_b in range(len(sorted_cand_bars) - 1):
        b_prev = sorted_cand_bars[k_b]
        b_next = sorted_cand_bars[k_b + 1]
        if (b_next - b_prev) == 2:
            b_mid = b_prev + 1
            b_info = by_bar.get(b_mid)
            if (
                b_info is not None
                and b_info["is_vocal_free"]
                and b_info["spot_r"] >= 0.65 * med_spot_rms
            ):
                bridged_arch[b_mid] = cand_arch[b_prev]

    all_bars = sorted(bridged_arch.keys())
    raw_spans: list[list[int]] = []
    for b_idx in all_bars:
        if raw_spans and b_idx <= raw_spans[-1][-1] + 1:
            raw_spans[-1].append(b_idx)
        else:
            raw_spans.append([b_idx])

    kept_spans = [sp for sp in raw_spans if len(sp) >= 2]
    if not kept_spans:
        return inactive

    # Phase-invariant STFT Wiener stereo residual masking when at least one solo span is active
    n_fft = 2048
    SL = librosa.stft(y_L_c, n_fft=n_fft, hop_length=hop_length)
    SR = librosa.stft(y_R_c, n_fft=n_fft, hop_length=hop_length)
    ML, MR = np.abs(SL), np.abs(SR)
    n_stft_f = ML.shape[1]

    v_frame_chunks = [
        np.arange(max(0, b["f0"]), min(n_stft_f, b["f1"]))
        for b in vocal_bars
        if min(n_stft_f, b["f1"]) > max(0, b["f0"])
    ]
    vocal_f_idx = (
        np.unique(np.concatenate(v_frame_chunks))
        if v_frame_chunks
        else np.arange(n_stft_f)
    )
    med_L = np.maximum(np.median(ML[:, vocal_f_idx], axis=1, keepdims=True), 1e-6)
    med_R = np.maximum(np.median(MR[:, vocal_f_idx], axis=1, keepdims=True), 1e-6)
    cal_RL = np.clip(med_R / med_L, 0.35, 1.50)
    cal_LR = np.clip(med_L / med_R, 0.35, 1.50)

    beta = 0.95
    exc_R = np.maximum(MR - beta * cal_RL * ML, 0.0)
    exc_L = np.maximum(ML - beta * cal_LR * MR, 0.0)
    mask_R = (exc_R ** 2) / (exc_R ** 2 + (0.55 * cal_RL * ML) ** 2 + 1e-12)
    mask_L = (exc_L ** 2) / (exc_L ** 2 + (0.55 * cal_LR * MR) ** 2 + 1e-12)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)[:, None]
    lo_taper = np.clip((freqs - 160.0) / 160.0, 0.20, 1.0)
    y_R_lead = librosa.istft(SR * mask_R * lo_taper, hop_length=hop_length, length=n_samp).astype(np.float32)
    y_L_lead = librosa.istft(SL * mask_L * lo_taper, hop_length=hop_length, length=n_samp).astype(np.float32)

    has_center_bars = any(
        bridged_arch.get(b_idx) == "center"
        for sp_c in kept_spans
        for b_idx in sp_c
    )
    if has_center_bars:
        S_M = 0.5 * (SL + SR)
        S_S = 0.5 * (SL - SR)
        M_m, M_s = np.abs(S_M), np.abs(S_S)
        mask_M = (M_m ** 2) / (M_m ** 2 + (1.25 * M_s) ** 2 + 1e-12)
        y_M_lead = librosa.istft(S_M * mask_M * lo_taper, hop_length=hop_length, length=n_samp).astype(np.float32)
    else:
        y_M_lead = None

    for b in bar_feats:
        i0_b, i1_b = b["i0"], b["i1"]
        b["wL_rms"] = float(np.sqrt(np.mean(y_L_lead[i0_b:i1_b] ** 2)))
        b["wR_rms"] = float(np.sqrt(np.mean(y_R_lead[i0_b:i1_b] ** 2)))
        if y_M_lead is not None:
            b["wM_rms"] = float(np.sqrt(np.mean(y_M_lead[i0_b:i1_b] ** 2)))

    base_wL = max(float(np.median([b["wL_rms"] for b in vocal_bars])), 0.004)
    base_wR = max(float(np.median([b["wR_rms"] for b in vocal_bars])), 0.004)
    base_wM = (
        max(float(np.median([b["wM_rms"] for b in vocal_bars])), 0.004)
        if y_M_lead is not None
        else 0.004
    )

    # Extend >=4-bar solos into returning-vocal outro tail (up to 4 bars) while Wiener lead stays >= 1.80x verse
    used_span_bars: set[int] = {b_idx for sp_u in kept_spans for b_idx in sp_u}
    extended_spans: list[tuple[list[int], str, bool]] = []
    for idx_sp, sp in enumerate(kept_spans):
        arch_counts: dict[str, int] = {}
        for b_idx in sp:
            if b_idx in cand_arch:
                a_nm = cand_arch[b_idx]
                arch_counts[a_nm] = arch_counts.get(a_nm, 0) + 1
        span_arch = max(arch_counts.items(), key=lambda kv: kv[1])[0] if arch_counts else bridged_arch[sp[0]]
        is_long = len(sp) >= 4
        sp_ext = list(sp)
        if is_long:
            next_sp_start = kept_spans[idx_sp + 1][0] if (idx_sp + 1) < len(kept_spans) else 10**9
            for step_tail in range(1, 5):
                b_nxt = sp[-1] + step_tail
                if b_nxt >= next_sp_start or b_nxt in used_span_bars:
                    break
                b_info = by_bar.get(b_nxt)
                if b_info is None or b_info["spot_r"] < 0.65 * med_spot_rms:
                    break
                if span_arch == "center" and y_M_lead is not None:
                    w_surge = b_info.get("wM_rms", 0.0) / base_wM
                else:
                    w_surge = max(b_info["wR_rms"] / base_wR, b_info["wL_rms"] / base_wL)
                if w_surge >= 1.80:
                    sp_ext.append(b_nxt)
                    used_span_bars.add(b_nxt)
                else:
                    break
        extended_spans.append((sp_ext, span_arch, is_long))

    y_solo_iso = np.asarray(y_spot, dtype=np.float32).copy()
    fade_samp = min(2048, max(64, int(round(0.035 * float(sr)))))
    internal_fade = min(1024, max(32, int(round(0.015 * float(sr)))))

    spans_meta: list[dict] = []
    bar_details: list[dict] = []
    solo_bars_out: list[int] = []

    for sp, span_arch, is_long in extended_spans:
        span_mean_wL = float(np.mean([by_bar[b_idx]["wL_rms"] for b_idx in sp]))
        span_mean_wR = float(np.mean([by_bar[b_idx]["wR_rms"] for b_idx in sp]))
        span_side = "R" if span_mean_wR >= span_mean_wL else "L"
        prev_side = span_side

        sp_sides = {"L": 0, "R": 0, "M": 0}
        bar_raw_waveforms: list[tuple[dict, str, str, np.ndarray]] = []

        for b_idx in sp:
            b = by_bar[b_idx]
            solo_bars_out.append(b_idx)
            solo_bar_mask[b["f0"] : b["f1"]] = True
            if is_long:
                long_solo_mask[b["f0"] : b["f1"]] = True

            b_arch = bridged_arch.get(b_idx, span_arch)
            use_panned_side = (
                b_arch == "panned"
                or (
                    b_arch == "register"
                    and max(b["wL_rms"], b["wR_rms"]) >= 1.20 * max(min(b["wL_rms"], b["wR_rms"]), 1e-6)
                )
            )

            if b_arch == "center":
                chosen_side = "M"
            elif use_panned_side:
                wL, wR = float(b["wL_rms"]), float(b["wR_rms"])
                if mode == "span_locked":
                    opp_w = wL if span_side == "R" else wR
                    dom_w = wR if span_side == "R" else wL
                    chosen_side = ("L" if span_side == "R" else "R") if opp_w >= 1.50 * max(dom_w, 1e-6) else span_side
                else:
                    raw_side = "R" if wR >= wL else "L"
                    if raw_side != prev_side:
                        cur_w = wR if prev_side == "R" else wL
                        new_w = wL if prev_side == "R" else wR
                        chosen_side = raw_side if new_w >= 1.12 * max(cur_w, 1e-6) else prev_side
                    else:
                        chosen_side = raw_side
                    prev_side = chosen_side
            else:
                chosen_side = "M"

            sp_sides[chosen_side] += 1
            i0, i1 = b["i0"], b["i1"]
            spot_seg = y_spot_c[i0:i1]

            if chosen_side == "L":
                y_bar_raw = y_L_lead[i0:i1].copy()
            elif chosen_side == "R":
                y_bar_raw = y_R_lead[i0:i1].copy()
            elif b_arch == "center" and y_M_lead is not None:
                y_bar_raw = y_M_lead[i0:i1].copy()
            else:
                y_bar_raw = spot_seg.copy()

            bar_raw_waveforms.append((b, b_arch, chosen_side, y_bar_raw))

        # Span-consistent gain preserves within-solo dynamic contrast (loud licks vs. quiet rests)
        span_spot_rms = float(
            np.sqrt(np.mean([float(np.mean(y_spot_c[b["i0"] : b["i1"]] ** 2)) for b, _, _, _ in bar_raw_waveforms]))
        )
        span_bar_rms = float(
            np.sqrt(np.mean([float(np.mean(yb ** 2)) for _, _, _, yb in bar_raw_waveforms]))
        )
        span_gain = (
            float(np.clip(span_spot_rms / span_bar_rms, 0.85, 1.35))
            if (span_bar_rms > 1e-6 and span_spot_rms > 1e-6)
            else 1.0
        )

        bar_waveforms: list[tuple[dict, str, np.ndarray]] = []
        for b, b_arch, chosen_side, y_bar_raw in bar_raw_waveforms:
            b_idx = b["bar"]
            y_bar = (y_bar_raw * span_gain).astype(np.float32)
            bar_waveforms.append((b, chosen_side, y_bar))
            w_surge_val = (
                b.get("wM_rms", 0.0) / base_wM
                if (b_arch == "center" and y_M_lead is not None)
                else max(b["wR_rms"] / base_wR, b["wL_rms"] / base_wL)
            )
            bar_details.append(
                {
                    "bar": b_idx,
                    "archetype": b_arch,
                    "side": chosen_side,
                    "corr_hi": round(b["corr_hi"], 3),
                    "l_surge": round(b["l_surge"], 2),
                    "r_surge": round(b["r_surge"], 2),
                    "m_surge": round(b["m_surge"], 2),
                    "w_surge": round(w_surge_val, 2),
                    "bridged": b_idx not in cand_arch,
                    "is_tail": bool(not b["is_vocal_free"]),
                }
            )

        # Write span seamlessly into y_solo_iso with raised-cosine outer crossfades
        span_i0 = bar_waveforms[0][0]["i0"]
        span_i1 = bar_waveforms[-1][0]["i1"]
        span_len = span_i1 - span_i0
        if span_len > 0:
            span_buf = y_spot_c[span_i0:span_i1].copy()
            for idx_w, (b, c_side, y_bar) in enumerate(bar_waveforms):
                rel0 = b["i0"] - span_i0
                rel1 = b["i1"] - span_i0
                span_buf[rel0:rel1] = y_bar
                if idx_w > 0 and bar_waveforms[idx_w - 1][1] != c_side:
                    prev_side_w = bar_waveforms[idx_w - 1][1]
                    cf = min(internal_fade, (rel1 - rel0) // 4)
                    if cf > 1:
                        bi0 = b["i0"]
                        if prev_side_w == "L":
                            prev_cont = (y_L_lead[bi0 : bi0 + cf] * span_gain).astype(np.float32)
                        elif prev_side_w == "R":
                            prev_cont = (y_R_lead[bi0 : bi0 + cf] * span_gain).astype(np.float32)
                        elif prev_side_w == "M" and y_M_lead is not None:
                            prev_cont = (y_M_lead[bi0 : bi0 + cf] * span_gain).astype(np.float32)
                        else:
                            prev_cont = (y_spot_c[bi0 : bi0 + cf] * span_gain).astype(np.float32)
                        ramp = (0.5 * (1.0 - np.cos(np.pi * np.arange(cf, dtype=np.float32) / float(cf)))).astype(np.float32)
                        span_buf[rel0 : rel0 + cf] = (1.0 - ramp) * prev_cont + ramp * y_bar[:cf]

            f_in = min(fade_samp, span_len // 4)
            f_out = min(fade_samp, span_len // 4)
            if f_in > 1:
                w_in = (0.5 * (1.0 - np.cos(np.pi * np.arange(f_in, dtype=np.float32) / float(f_in)))).astype(np.float32)
                span_buf[:f_in] = (1.0 - w_in) * y_spot_c[span_i0 : span_i0 + f_in] + w_in * span_buf[:f_in]
            if f_out > 1:
                w_out = (0.5 * (1.0 - np.cos(np.pi * np.arange(f_out, dtype=np.float32) / float(f_out)))).astype(np.float32)
                span_buf[-f_out:] = (1.0 - w_out) * span_buf[-f_out:] + w_out * y_spot_c[span_i1 - f_out : span_i1]
            y_solo_iso[span_i0:span_i1] = span_buf

        spans_meta.append(
            {
                "start_bar": sp[0],
                "end_bar": sp[-1],
                "archetype": span_arch,
                "bar_sides": sp_sides,
                "is_long": is_long,
            }
        )

    return {
        "active": True,
        "mode": mode,
        "solo_bar_mask": solo_bar_mask,
        "long_solo_mask": long_solo_mask,
        "solo_bars": solo_bars_out,
        "spans": spans_meta,
        "bar_details": bar_details,
        "y_solo_iso": y_solo_iso,
        "base_corr_hi": round(base_corr_hi, 3),
    }


def _rescue_spotlight_lead_guitar_solo_onsets(
    onset_frames: np.ndarray,
    onset_env: np.ndarray,
    rms: np.ndarray,
    y_raw: np.ndarray | None,
    yv_hygiene: np.ndarray | None,
    cqt_mag: np.ndarray,
    beat_times: np.ndarray | None,
    mix_rms: np.ndarray | None,
    mix_floor: float,
    stem_floor: float,
    piano_muted_mask: np.ndarray | None = None,
    crescendo_plateau_climax_mask: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    lr_corr: float = 1.0,
    guitar_voice: str = "auto",
    external_solo_bar_mask: np.ndarray | None = None,
    solo_lead_oenv: np.ndarray | None = None,
    beats_per_bar: int = 4,
) -> tuple[np.ndarray, dict]:
    """
    Recover compressed or overdriven pick attacks in vocal-free spotlight lead guitar solo bars:
      - Path A (Dynamic RMS Solo): `bar_g_rms >= 1.55 * med_g_rms` and silent vocals.
      - Path B (Vintage Mono Register-Jump Solo): on mono/narrow stems (`lr_corr >= 0.90` or
        `guitar_voice == "lead_priority"`), detects vocal-free bars where upper-midrange
        lead energy (`650-3200 Hz` / `110-420 Hz`) jumps `>= 1.35x` above the verse median
        even when tape compression keeps RMS flat (`bar_g_rms >= 0.80 * med_g_rms`).
    """
    n_cqt_tot = int(cqt_mag.shape[1]) if cqt_mag.ndim >= 2 else 0
    solo_bar_mask = np.zeros(max(len(onset_env), n_cqt_tot), dtype=bool)
    empty_stats: dict = {
        "rescued_onsets": 0,
        "rescued_bars": 0,
        "mono_solo_bars": [],
        "solo_bar_mask": solo_bar_mask,
    }
    b_step = max(2, int(beats_per_bar))
    if (
        len(onset_env) <= 16
        or cqt_mag.shape[1] <= 4
        or len(rms) == 0
        or beat_times is None
        or len(beat_times) < b_step + 1
        or yv_hygiene is None
        or len(yv_hygiene) < 512
    ):
        return onset_frames, empty_stats

    v_src = yv_hygiene[: len(y_raw)] if (y_raw is not None and len(y_raw) > 0) else yv_hygiene
    v_rms = librosa.feature.rms(y=v_src, hop_length=hop_length)[0]
    v_act = v_rms[v_rms > 0.008]
    if v_act.size == 0 or (float(len(v_act)) / float(max(len(v_rms), 1))) < 0.15:
        return onset_frames, empty_stats
    med_v_rms = float(np.median(v_act))
    if med_v_rms < 0.008:
        return onset_frames, empty_stats

    pos_g = rms[rms > 1e-4]
    if pos_g.size == 0:
        return onset_frames, empty_stats
    med_g_rms = float(np.median(pos_g))
    if med_g_rms < 1e-4:
        return onset_frames, empty_stats

    pos_oenv = onset_env[onset_env > 1e-6]
    if pos_oenv.size == 0:
        return onset_frames, empty_stats
    global_oenv_p95 = float(np.percentile(pos_oenv, 95))
    if global_oenv_p95 <= 1e-6:
        return onset_frames, empty_stats

    solo_oenv_p95 = global_oenv_p95
    if solo_lead_oenv is not None and len(solo_lead_oenv) > 0:
        pos_so = solo_lead_oenv[solo_lead_oenv > 1e-6]
        if pos_so.size > 0:
            solo_oenv_p95 = float(np.percentile(pos_so, 95))

    gv_norm = str(guitar_voice or "auto").strip().lower()
    allow_reg_path = bool(float(lr_corr) >= 0.90 or gv_norm == "lead_priority")
    rms_lo_reg = None
    rms_hi_reg = None
    verse_med_reg_ratio = 1.0
    if y_raw is not None and len(y_raw) >= 1024:
        y_lo_reg = bandpass_filter(y_raw, sr, 110.0, 420.0)
        y_hi_reg = bandpass_filter(y_raw, sr, 650.0, 3200.0)
        rms_lo_reg = librosa.feature.rms(y=y_lo_reg, hop_length=hop_length)[0]
        rms_hi_reg = librosa.feature.rms(y=y_hi_reg, hop_length=hop_length)[0]
        verse_ratios: list[float] = []
        n_tot_r = min(len(rms), len(v_rms), len(rms_lo_reg), len(rms_hi_reg))
        for b_v in range(0, len(beat_times) - b_step, b_step):
            s0_v = float(beat_times[b_v])
            s1_v = float(beat_times[min(b_v + b_step, len(beat_times) - 1)])
            if s1_v - s0_v < 0.6 or s1_v < FIRST_GEM_MIN_SEC + 0.5:
                continue
            fv0 = max(0, int(librosa.time_to_frames(s0_v, sr=sr, hop_length=hop_length)))
            fv1 = min(n_tot_r, int(librosa.time_to_frames(s1_v, sr=sr, hop_length=hop_length)))
            if fv1 - fv0 < 4:
                continue
            bv_r = float(np.sqrt(np.mean(v_rms[fv0:fv1] ** 2)))
            bg_r = float(np.sqrt(np.mean(rms[fv0:fv1] ** 2)))
            if bv_r >= 0.45 * med_v_rms and bg_r >= 0.50 * med_g_rms:
                lo_v = float(np.sqrt(np.mean(rms_lo_reg[fv0:fv1] ** 2)))
                hi_v = float(np.sqrt(np.mean(rms_hi_reg[fv0:fv1] ** 2)))
                verse_ratios.append(hi_v / max(lo_v, 1e-6))
        if verse_ratios:
            verse_med_reg_ratio = float(np.median(verse_ratios))

    n_total = min(len(onset_env), len(rms), int(cqt_mag.shape[1]))
    existing_frames = [int(f) for f in onset_frames]
    added_frames: list[int] = []
    rescued_bars = 0
    mono_solo_bars: list[int] = []
    audible_stem_floor = max(float(stem_floor), 0.50 * med_g_rms)

    for b_i in range(0, len(beat_times) - b_step, b_step):
        b_idx = b_i // b_step
        s0 = float(beat_times[b_i])
        s1 = float(beat_times[min(b_i + b_step, len(beat_times) - 1)])
        dur = s1 - s0
        if dur < 0.6 or s1 < FIRST_GEM_MIN_SEC + 0.5:
            continue

        f0 = max(0, int(librosa.time_to_frames(s0, sr=sr, hop_length=hop_length)))
        f1 = min(n_total, int(librosa.time_to_frames(s1, sr=sr, hop_length=hop_length)))
        win_frames = f1 - f0
        if win_frames < 6:
            continue

        if crescendo_plateau_climax_mask is not None:
            pc_slice = crescendo_plateau_climax_mask[f0 : min(len(crescendo_plateau_climax_mask), f1)]
            if pc_slice.size > 0 and float(np.mean(pc_slice)) >= 0.20:
                continue

        if piano_muted_mask is not None:
            pm_slice = piano_muted_mask[f0 : min(len(piano_muted_mask), f1)]
            unm = ~pm_slice
            if len(unm) < win_frames:
                unm = np.pad(unm, (0, win_frames - len(unm)), constant_values=True)
            if float(np.mean(unm)) < 0.50:
                continue
        else:
            unm = np.ones(win_frames, dtype=bool)

        if y_raw is not None and len(y_raw) > 0:
            i0 = max(0, int(round(s0 * sr)))
            i1 = min(len(y_raw), int(round(s1 * sr)))
            if i1 > i0 and float(np.sqrt(np.mean(y_raw[i0:i1] ** 2))) < 0.012:
                continue

        is_ext_solo = bool(
            external_solo_bar_mask is not None
            and f1 <= len(external_solo_bar_mask)
            and float(np.mean(external_solo_bar_mask[f0:f1])) >= 0.50
        )

        v_sl = v_rms[f0 : min(len(v_rms), f1)]
        bar_v_rms = float(np.sqrt(np.mean(v_sl ** 2))) if v_sl.size > 0 else 0.0
        if (not is_ext_solo) and (bar_v_rms > 0.25 * med_v_rms or bar_v_rms > 0.015):
            continue

        r_g = rms[f0:f1][unm]
        bar_g_rms = float(np.sqrt(np.mean(r_g ** 2)))
        bar_g_med = float(np.median(r_g))
        is_rms_solo = bool(bar_g_rms >= 1.55 * med_g_rms and bar_g_med >= 0.85 * med_g_rms)

        bar_reg_ratio = 0.0
        if rms_lo_reg is not None and rms_hi_reg is not None and f1 <= min(len(rms_lo_reg), len(rms_hi_reg)):
            lo_b = float(np.sqrt(np.mean(rms_lo_reg[f0:f1][unm] ** 2)))
            hi_b = float(np.sqrt(np.mean(rms_hi_reg[f0:f1][unm] ** 2)))
            bar_reg_ratio = hi_b / max(lo_b, 1e-6)
        is_reg_jump = bool(bar_reg_ratio >= 1.35 * max(verse_med_reg_ratio, 0.25))
        is_reg_solo = bool(
            allow_reg_path
            and bar_g_rms >= 0.80 * med_g_rms
            and bar_g_med >= 0.55 * med_g_rms
            and is_reg_jump
        )
        if not (is_rms_solo or is_reg_solo or is_ext_solo):
            continue

        if is_reg_solo or is_ext_solo or (allow_reg_path and is_rms_solo and is_reg_jump):
            if is_reg_solo or (allow_reg_path and is_rms_solo and is_reg_jump):
                mono_solo_bars.append(b_idx)
            solo_bar_mask[f0:f1] = True

        cur_in_bar = [f for f in existing_frames if f0 <= f < f1]
        if len(cur_in_bar) >= (8 if is_ext_solo else 7):
            continue

        use_lead_env = bool(is_ext_solo and solo_lead_oenv is not None and f1 <= len(solo_lead_oenv))
        env_src = solo_lead_oenv if use_lead_env else onset_env
        p95_ref = solo_oenv_p95 if use_lead_env else global_oenv_p95
        seg_o = env_src[f0:f1].astype(np.float64, copy=True)
        seg_o[~unm] = 0.0
        o_ref = max(float(np.max(seg_o)), (0.55 if is_ext_solo else 0.20) * p95_ref)
        if o_ref <= 1e-8:
            continue
        seg_o_norm = seg_o / o_ref

        cands = librosa.onset.onset_detect(
            onset_envelope=seg_o_norm,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=(0.13 if is_ext_solo else 0.10),
            wait=3,
            units="frames",
        )
        min_sep = 4
        bar_kept: list[int] = []
        for cf in cands:
            gf = f0 + int(cf)
            if gf < 0 or gf >= n_total:
                continue
            if (
                crescendo_plateau_climax_mask is not None
                and gf < len(crescendo_plateau_climax_mask)
                and bool(crescendo_plateau_climax_mask[gf])
            ):
                continue
            if piano_muted_mask is not None and gf < len(piano_muted_mask) and bool(piano_muted_mask[gf]):
                continue
            if (
                any(abs(gf - ex_f) <= min_sep for ex_f in existing_frames)
                or any(abs(gf - kf) <= min_sep for kf in added_frames)
                or any(abs(gf - kf) <= min_sep for kf in bar_kept)
            ):
                continue
            t_gf = float(librosa.frames_to_time(gf, sr=sr, hop_length=hop_length))
            if t_gf < FIRST_GEM_MIN_SEC:
                continue
            if not is_onset_audible(t_gf, sr, mix_rms, mix_floor, rms, audible_stem_floor):
                continue

            sl_cur = np.mean(cqt_mag[:, gf : min(n_total, gf + 4)], axis=1)
            sl_pre = np.mean(cqt_mag[:, max(0, gf - 3) : max(1, gf)], axis=1)
            sv_cur = harmonic_sieve(sl_cur)
            sv_pre = harmonic_sieve(sl_pre)
            fr_cur = harmonic_sieve(np.maximum(sv_cur - 0.72 * sv_pre, 0.0))
            max_sv_cur = float(np.max(sv_cur))
            if max_sv_cur > 1e-6:
                fr_rat = float(np.max(fr_cur)) / max_sv_cur
                pre_min = float(np.min(env_src[max(0, gf - 3) : gf])) if gf > 0 else 0.0
                val_r = float(env_src[gf]) / max(pre_min, 1e-6)
                if is_ext_solo:
                    b_cur = int(np.argmax(sv_cur))
                    b_pre = int(np.argmax(sv_pre))
                    pitch_changed = abs(b_cur - b_pre) >= 2
                    if (pitch_changed and fr_rat >= 0.32) or (
                        (not pitch_changed)
                        and val_r >= 3.5
                        and fr_rat >= 0.28
                        and float(seg_o_norm[int(cf)]) >= 0.28
                    ):
                        bar_kept.append(gf)
                elif fr_rat >= 0.28 or (
                    val_r >= 4.0 and fr_rat >= 0.18 and float(seg_o_norm[int(cf)]) >= 0.18
                ):
                    bar_kept.append(gf)

        max_add = max(
            0,
            min(9 if is_ext_solo else 8, int(round((5.0 if is_ext_solo else 5.5) * dur))) - len(cur_in_bar),
        )
        if len(bar_kept) > max_add:
            bar_kept = sorted(
                sorted(bar_kept, key=lambda x: (float(env_src[x]), -x), reverse=True)[:max_add]
            )
        if bar_kept:
            added_frames.extend(bar_kept)
            rescued_bars += 1

    if not added_frames:
        return onset_frames, {
            "rescued_onsets": 0,
            "rescued_bars": 0,
            "mono_solo_bars": mono_solo_bars,
            "solo_bar_mask": solo_bar_mask,
        }

    merged = np.array(sorted(set(existing_frames + added_frames)), dtype=np.int64)
    return merged, {
        "rescued_onsets": len(added_frames),
        "rescued_bars": rescued_bars,
        "mono_solo_bars": mono_solo_bars,
        "solo_bar_mask": solo_bar_mask,
    }


def _rescue_isolated_lead_sustain_pitch_changes(
    onset_frames: np.ndarray,
    onset_env: np.ndarray,
    rms: np.ndarray,
    cqt_mag: np.ndarray,
    mix_rms: np.ndarray | None = None,
    mix_floor: float = 0.0,
    stem_floor: float = 0.0,
    midi_min: int = 36,
    piano_muted_mask: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Rescue sustain-embedded melodic/arpeggio pitch changes on panned-isolated single-lead tracks:
      When spring reverb or legato picking flattens raw onset contrast inside >260 ms gaps,
      detects local flux peaks confirmed by a fresh CQT pitch attack on a distinct fret pitch
      while leaving steady single-pitch sustains untouched.
    """
    empty_stats = {"rescued_onsets": 0, "rescued_spans": 0}
    n_cqt = int(cqt_mag.shape[1]) if cqt_mag.ndim >= 2 else 0
    if len(onset_frames) < 2 or len(onset_env) < 16 or n_cqt < 16:
        return onset_frames, empty_stats

    oenv_max = float(np.max(onset_env))
    if oenv_max <= 1e-6:
        return onset_frames, empty_stats
    oenv_norm = onset_env / oenv_max

    n_bins = int(cqt_mag.shape[0])
    lo_clip = max(0, 36 - int(midi_min))
    hi_clip = min(n_bins, (88 - int(midi_min)) + 1)
    min_gap_frames = max(10, int(round(0.26 * float(sr) / float(hop_length))))
    sorted_onsets = sorted({int(np.clip(f, 0, n_cqt - 1)) for f in onset_frames})
    active_rms_vals = rms[rms > max(float(stem_floor), 1e-4)] if len(rms) > 0 else np.array([], dtype=np.float64)
    med_active_rms = float(np.median(active_rms_vals)) if len(active_rms_vals) > 0 else 0.0
    min_rescue_rms = max(float(stem_floor) * 1.15, 0.32 * med_active_rms)

    added_frames: list[int] = []
    rescued_spans = 0

    for idx in range(len(sorted_onsets) - 1):
        f_a = sorted_onsets[idx]
        f_b = sorted_onsets[idx + 1]
        if (f_b - f_a) < min_gap_frames:
            continue

        anchor_sl = np.mean(cqt_mag[:, f_a : min(f_b, f_a + 4)], axis=1)
        sv_anchor, _ = _compute_clamped_guitar_sieved(anchor_sl, lo_clip, hi_clip, n_bins)
        b_cur = int(np.argmax(sv_anchor))
        last_f = f_a

        seg_env = oenv_norm[f_a:f_b]
        if len(seg_env) < 8:
            continue
        pks = librosa.onset.onset_detect(
            onset_envelope=seg_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=0.045,
            wait=3,
            units="frames",
        )
        span_added = 0
        for rel_f in pks:
            f_cand = f_a + int(rel_f)
            if f_cand < (last_f + 4) or f_cand > (f_b - 3):
                continue
            if piano_muted_mask is not None and f_cand < len(piano_muted_mask) and bool(piano_muted_mask[f_cand]):
                continue
            t_cand = float(librosa.frames_to_time(f_cand, sr=sr, hop_length=hop_length))
            if t_cand < FIRST_GEM_MIN_SEC:
                continue
            if not is_onset_audible(t_cand, sr, mix_rms, mix_floor, rms, stem_floor * 0.85):
                continue
            if len(rms) > 0 and float(rms[min(f_cand, len(rms) - 1)]) < min_rescue_rms:
                continue

            sl_cur = np.mean(cqt_mag[:, f_cand : min(n_cqt, f_cand + 3)], axis=1)
            sl_pre = np.mean(cqt_mag[:, max(0, f_cand - 3) : max(1, f_cand)], axis=1)
            sv_cur, _ = _compute_clamped_guitar_sieved(sl_cur, lo_clip, hi_clip, n_bins)
            sv_pre, _ = _compute_clamped_guitar_sieved(sl_pre, lo_clip, hi_clip, n_bins)
            fr = harmonic_sieve(np.maximum(sv_cur - 0.72 * sv_pre, 0.0))
            if len(fr) == 0:
                continue
            b_new = int(np.argmax(fr))
            midi_new = int(midi_min) + b_new
            if not (40 <= midi_new <= 84):
                continue

            pitch_diff = abs(b_new - b_cur)
            if pitch_diff < 2:
                continue
            if pitch_diff == 12 and float(sv_cur[b_new]) <= 1.15 * max(float(sv_cur[b_cur]), 1e-8):
                continue

            max_sv_cur = float(np.max(sv_cur))
            if max_sv_cur <= 1e-8 or float(fr[b_new]) < 0.36 * max_sv_cur:
                continue
            pre_val = max(float(sv_pre[b_new]), 1e-8)
            if float(sv_cur[b_new]) < 1.25 * float(sv_pre[b_new]):
                continue

            flux_val = float(oenv_norm[min(f_cand, len(oenv_norm) - 1)])
            req_flux = 0.070 if float(sv_cur[b_new]) >= 1.75 * pre_val else 0.095
            if flux_val < req_flux:
                continue

            added_frames.append(f_cand)
            b_cur = b_new
            last_f = f_cand
            span_added += 1

        if span_added > 0:
            rescued_spans += 1

    if not added_frames:
        return onset_frames, empty_stats

    merged = np.array(sorted(set(sorted_onsets + added_frames)), dtype=np.int64)
    return merged, {"rescued_onsets": len(added_frames), "rescued_spans": rescued_spans}


def _extract_guitar_cqt_and_onsets(
    audio_ctx: dict,
    wav_path: str,
    wait: int,
    polyphonic_chords: bool,
    beat_times: np.ndarray | None,
    beat_ticks: np.ndarray | None,
    bass_emphasis: bool,
    banjo_other_path: str | None,
    banjo_mode: bool,
    fmin_note: str | None,
    intensity: str,
    ai_mode: bool,
    kick_ticks: list[int] | np.ndarray | None,
    _legacy_ai_bass_ref: bool,
    guitar_dial: int,
    solo_stereo_mode: str | None = None,
    _pre_dial_cache: dict | None = None,
) -> dict:
    """Apply kick-bleed suppression, calibrated onset extraction, build/vocal gating, and banjo priority."""
    n_bins = audio_ctx["n_bins"]
    role_name = audio_ctx["role_name"]
    stem_dir_abs = audio_ctx["stem_dir_abs"]
    y_raw = audio_ctx["y_raw"]
    sr = audio_ctx["sr"]
    y = audio_ctx["y"]
    yv_hygiene = audio_ctx["yv_hygiene"]
    y_ghost_piano_raw = audio_ctx["y_ghost_piano_raw"]
    periodic_strum_mask = audio_ctx["periodic_strum_mask"]
    periodic_beat_arpeggio_mask = audio_ctx.get("periodic_beat_arpeggio_mask")
    piano_muted_mask = audio_ctx["piano_muted_mask"]
    mix_rms = audio_ctx["mix_rms"]
    mix_floor = audio_ctx["mix_floor"]
    pluck_valley_ratio = audio_ctx["pluck_valley_ratio"]
    fmin = audio_ctx["fmin"]
    cqt_mag = audio_ctx["cqt_mag"]
    rms = audio_ctx["rms"]
    onset_env = audio_ctx["onset_env"]
    is_panned_lead_iso = bool(audio_ctx.get("panned_lead_isolated", False))

    cached_pre = _pre_dial_cache.get("pre_onset") if isinstance(_pre_dial_cache, dict) else None
    if isinstance(cached_pre, dict):
        y_raw = cached_pre["y_raw"].copy()
        cqt_mag = cached_pre["cqt_mag"].copy()
        rms = cached_pre["rms"].copy()
        onset_env = cached_pre["onset_env"].copy()
        onset_env_raw = cached_pre["onset_env_raw"].copy()
        rms_g_raw = cached_pre["rms_g_raw"].copy()
        audio_ctx["y_raw"] = y_raw
        audio_ctx["cqt_mag"] = cqt_mag
        audio_ctx["rms"] = rms
        audio_ctx["onset_env"] = onset_env
        rms_v_mid = cached_pre["rms_v_mid"]
        ai_boosted_mask = cached_pre["ai_boosted_mask"]
        st_solo_mask = cached_pre["st_solo_mask"]
        long_solo_mask = cached_pre["long_solo_mask"]
        solo_lead_oenv = cached_pre["solo_lead_oenv"]
        cqt_ghost_piano = cached_pre["cqt_ghost_piano"]
        ghost_p90 = cached_pre["ghost_p90"]
        arc_info = cached_pre["arc_info"]
        crescendo_plateau_climax_mask = cached_pre["crescendo_plateau_climax_mask"]
    else:
        # 3. Bass Kick-Bleed Suppression (40 - 110 Hz kick envelope from drums.wav + +/-1 frame sub-bass CQT de-bleed)
        kick_env_norm = None
        if bass_emphasis:
            if (
                kick_ticks is not None
                and len(kick_ticks) > 0
                and beat_times is not None
                and beat_ticks is not None
                and len(beat_times) >= 2
                and len(beat_ticks) == len(beat_times)
                and cqt_mag.shape[1] > 0
            ):
                kick_arr = np.asarray(kick_ticks, dtype=np.float64)
                kick_secs = np.interp(kick_arr, beat_ticks, beat_times)
                kick_frames = librosa.time_to_frames(kick_secs, sr=sr, hop_length=HOP_LENGTH)
                kick_frame_mask = np.zeros(cqt_mag.shape[1], dtype=bool)
                for kf in kick_frames:
                    kf_i = int(kf)
                    f_lo = max(0, kf_i - 1)
                    f_hi = min(cqt_mag.shape[1], kf_i + 2)
                    if f_lo < f_hi:
                        kick_frame_mask[f_lo:f_hi] = True
                if np.any(kick_frame_mask):
                    kf_indices = np.where(kick_frame_mask)[0]
                    max_debleed_bin = min(11, cqt_mag.shape[0])  # Fundamental bins 0..10 (E1..D2, 41-73 Hz)
                    for b_sub in range(max_debleed_bin):
                        c_fund = cqt_mag[b_sub, kf_indices]
                        if b_sub + 12 < cqt_mag.shape[0]:
                            c_h2 = cqt_mag[b_sub + 12, kf_indices]
                            att_mask = c_h2 < (0.35 * c_fund)
                        else:
                            att_mask = np.ones_like(c_fund, dtype=bool)
                        if np.any(att_mask):
                            cqt_mag[b_sub, kf_indices[att_mask]] *= 0.65

            drums_path = os.path.join(os.path.dirname(os.path.abspath(wav_path)), "drums.wav")
            if os.path.exists(drums_path):
                yd_raw, _ = librosa.load(drums_path, sr=sr, mono=True)
                yd_kick = bandpass_filter(yd_raw[: len(y_raw)], sr, 40.0, 110.0)
                k_env = librosa.onset.onset_strength(
                    y=librosa.util.normalize(yd_kick), sr=sr, hop_length=HOP_LENGTH
                )
                if len(k_env) < len(onset_env):
                    k_env = np.pad(k_env, (0, len(onset_env) - len(k_env)))
                else:
                    k_env = k_env[: len(onset_env)]
                k_max = float(np.max(k_env)) if len(k_env) > 0 else 1.0
                kick_env_norm = k_env / max(k_max, 1e-8)

                # Upper bass harmonic flux (80-280 Hz, bins 12..34): genuine plucked bass notes have upper harmonics,
                # whereas pure kick drum thumps only have sub-100 Hz energy
                if cqt_mag.shape[0] > 14:
                    upper_band = np.mean(cqt_mag[12 : min(35, cqt_mag.shape[0]), :], axis=0)
                    upper_flux = np.zeros_like(upper_band)
                    upper_flux[1:] = np.maximum(0.0, upper_band[1:] - 0.85 * upper_band[:-1])
                    u_p85 = float(np.percentile(upper_flux[upper_flux > 0], 85)) if np.any(upper_flux > 0) else 1.0
                    n_min_f = min(len(onset_env), len(kick_env_norm), len(upper_flux))
                    for f_k in range(n_min_f):
                        if kick_env_norm[f_k] >= 0.30 and upper_flux[f_k] < 0.55 * u_p85:
                            onset_env[f_k] *= max(0.30, 1.0 - 0.65 * float(kick_env_norm[f_k]))

        # 3a. v4.7 Ghost Piano CQT & Long-Horizon Macro-Crescendo Analysis for PART GUITAR
        cqt_ghost_piano = None
        ghost_p90 = 0.0
        if role_name == "guitar" and y_ghost_piano_raw is not None and y_ghost_piano_raw.size > 512:
            y_gp_hp = librosa.util.normalize(highpass_filter(y_ghost_piano_raw, sr, 180.0))
            cqt_ghost_piano = np.abs(
                librosa.cqt(
                    y=y_gp_hp,
                    sr=sr,
                    hop_length=HOP_LENGTH,
                    fmin=fmin,
                    n_bins=n_bins,
                    bins_per_octave=BINS_PER_OCTAVE,
                )
            )
            pos_gp = cqt_ghost_piano[cqt_ghost_piano > 1e-6]
            if pos_gp.size > 0:
                ghost_p90 = float(np.percentile(pos_gp, 90))

        arc_info = {
            "has_macro_arc": False,
            "build_bars": [],
            "plateau_bars": [],
            "climax_bars": [],
        }
        crescendo_plateau_climax_mask = np.zeros(cqt_mag.shape[1], dtype=bool)
        if role_name == "guitar" and beat_times is not None and len(beat_times) >= 33:
            drums_path_arc = os.path.join(stem_dir_abs, "drums.wav")
            yd_arc = None
            if os.path.exists(drums_path_arc):
                yd_arc, _ = librosa.load(drums_path_arc, sr=sr, mono=True)
            macro_bar_rms = compute_macro_bar_rms(y_raw, sr, beat_times, yd_arc)
            arc_info = detect_macro_crescendo_arc(macro_bar_rms, beat_times)
            if arc_info.get("has_macro_arc", False):
                n_cqt_f = cqt_mag.shape[1]
                for b_pc in list(arc_info.get("plateau_bars", [])) + list(arc_info.get("climax_bars", [])):
                    if b_pc * 4 < len(beat_times):
                        t0_pc = float(beat_times[b_pc * 4])
                        t1_pc = float(beat_times[min((b_pc + 1) * 4, len(beat_times) - 1)])
                        f0_pc = max(0, min(n_cqt_f - 1, int(librosa.time_to_frames(t0_pc, sr=sr, hop_length=HOP_LENGTH))))
                        f1_pc = max(f0_pc + 1, min(n_cqt_f, int(librosa.time_to_frames(t1_pc, sr=sr, hop_length=HOP_LENGTH))))
                        crescendo_plateau_climax_mask[f0_pc:f1_pc] = True

        # 3b. AI-Mode Strategy 1 & 2: Anti-Ducking Verse Envelope Compensation + Vocal-Bleed Cross-Gate
        onset_env_raw = onset_env.copy()
        rms_g_raw = librosa.feature.rms(
            y=bandpass_filter(y_raw, sr, 200.0, 3200.0), hop_length=HOP_LENGTH
        )[0] if (ai_mode and role_name == "guitar") else rms
        rms_v_mid = None
        ai_boosted_mask = np.zeros(len(onset_env), dtype=bool)
        if ai_mode and role_name == "guitar":
            if yv_hygiene is not None and yv_hygiene.size > 0:
                yv_raw = yv_hygiene
                yv_mid = bandpass_filter(yv_raw[: len(y_raw)], sr, 200.0, 3200.0)
                rms_v_mid = librosa.feature.rms(y=yv_mid, hop_length=HOP_LENGTH)[0]
                if len(rms_v_mid) < len(onset_env):
                    rms_v_mid = np.pad(rms_v_mid, (0, len(onset_env) - len(rms_v_mid)))
                else:
                    rms_v_mid = rms_v_mid[: len(onset_env)]

                g_energy = np.square(rms)
                v_energy = np.square(rms_v_mid)
                n_f = len(onset_env)
                meas_ranges = []
                if beat_times is not None and len(beat_times) >= 5:
                    for m_idx in range(0, len(beat_times) - 1, 4):
                        t0 = float(beat_times[m_idx])
                        t1 = float(beat_times[min(m_idx + 4, len(beat_times) - 1)])
                        f0 = max(0, min(n_f - 1, int(librosa.time_to_frames(t0, sr=sr, hop_length=HOP_LENGTH))))
                        f1 = max(f0 + 1, min(n_f, int(librosa.time_to_frames(t1, sr=sr, hop_length=HOP_LENGTH))))
                        meas_ranges.append((f0, f1))
                else:
                    step_f = max(1, int(2.0 * sr / HOP_LENGTH))
                    for f0 in range(0, n_f, step_f):
                        meas_ranges.append((f0, min(n_f, f0 + step_f)))

                g_meas_e = [float(np.mean(g_energy[f0:f1])) for f0, f1 in meas_ranges]
                v_meas_e = [float(np.mean(v_energy[f0:f1])) for f0, f1 in meas_ranges]
                g_pos_e = [e for e in g_meas_e if e > 1e-10]
                v_pos_e = [e for e in v_meas_e if e > 1e-10]
                g_p90_e = float(np.percentile(g_pos_e, 90)) if g_pos_e else 1.0
                v_p90_e = float(np.percentile(v_pos_e, 90)) if v_pos_e else 1.0

                for (f0, f1), ge, ve in zip(meas_ranges, g_meas_e, v_meas_e):
                    if ve >= 0.12 * v_p90_e and (0.02 * g_p90_e <= ge <= 0.42 * g_p90_e):
                        boost = min(1.65, max(1.25, float(np.sqrt((0.42 * g_p90_e) / max(ge, 1e-10)))))
                        onset_env[f0:f1] *= boost
                        rms[f0:f1] *= boost
                        ai_boosted_mask[f0:f1] = True

        st_solo_mask = np.zeros(cqt_mag.shape[1], dtype=bool)
        long_solo_mask = np.zeros(cqt_mag.shape[1], dtype=bool)
        solo_lead_oenv: np.ndarray | None = None
        eff_solo_mode = (
            str(solo_stereo_mode).strip().lower()
            if solo_stereo_mode is not None
            else os.environ.get("AUTOCHARTER_SOLO_STEREO_MODE", "adaptive").strip().lower()
        )
        if (
            role_name == "guitar"
            and not banjo_mode
            and not is_panned_lead_iso
            and str(audio_ctx.get("guitar_voice", "auto")).strip().lower() not in ("rhythm_pocket", "rhythm_counter")
        ):
            stereo_solo_info = _detect_and_isolate_stereo_solo_bars(
                y_L=audio_ctx.get("y_stereo_L"),
                y_R=audio_ctx.get("y_stereo_R"),
                y_spot=y_raw,
                yv_hygiene=yv_hygiene,
                beat_times=beat_times,
                crescendo_plateau_climax_mask=crescendo_plateau_climax_mask,
                piano_muted_mask=piano_muted_mask,
                sr=sr,
                hop_length=HOP_LENGTH,
                beats_per_bar=int(audio_ctx.get("beats_per_bar", 4)),
                solo_stereo_mode=eff_solo_mode,
            )
            if stereo_solo_info.get("active", False):
                y_solo_iso = stereo_solo_info["y_solo_iso"]
                raw_st_mask = stereo_solo_info["solo_bar_mask"]
                raw_lg_mask = stereo_solo_info["long_solo_mask"]
                n_m_st = min(len(st_solo_mask), len(raw_st_mask))
                st_solo_mask[:n_m_st] = raw_st_mask[:n_m_st]
                n_m_lg = min(len(long_solo_mask), len(raw_lg_mask))
                long_solo_mask[:n_m_lg] = raw_lg_mask[:n_m_lg]

                audio_ctx["y_raw"] = y_solo_iso
                y_raw = y_solo_iso

                y_lead_bp = bandpass_filter(y_solo_iso, sr, 420.0, 3800.0)
                if float(np.max(np.abs(y_lead_bp))) > 1e-6:
                    oenv_sl_raw = librosa.onset.onset_strength(
                        y=librosa.util.normalize(y_lead_bp), sr=sr, hop_length=HOP_LENGTH
                    )
                    o_p90_cur = float(np.percentile(onset_env[onset_env > 0], 90)) if np.any(onset_env > 0) else 1.0
                    sl_p90 = float(np.percentile(oenv_sl_raw[oenv_sl_raw > 0], 90)) if np.any(oenv_sl_raw > 0) else 1.0
                    oenv_sl_scaled = (o_p90_cur / max(sl_p90, 1e-6)) * oenv_sl_raw
                    n_oe_sl = min(len(onset_env), len(oenv_sl_scaled), len(st_solo_mask))
                    sl_idx = np.where(st_solo_mask[:n_oe_sl])[0]
                    if sl_idx.size > 0:
                        onset_env[sl_idx] = (
                            0.85 * oenv_sl_scaled[sl_idx] + 0.15 * onset_env[sl_idx]
                        ).astype(onset_env.dtype)
                        if len(onset_env_raw) >= n_oe_sl:
                            onset_env_raw[sl_idx] = onset_env[sl_idx]
                    solo_lead_oenv = oenv_sl_scaled

                y_solo_hp = librosa.util.normalize(highpass_filter(y_solo_iso, sr, 78.0))
                cqt_solo = np.abs(
                    librosa.cqt(
                        y=y_solo_hp,
                        sr=sr,
                        hop_length=HOP_LENGTH,
                        fmin=fmin,
                        n_bins=n_bins,
                        bins_per_octave=BINS_PER_OCTAVE,
                    )
                )
                rms_solo = librosa.feature.rms(y=y_solo_hp, hop_length=HOP_LENGTH)[0]
                midi_min_c = int(audio_ctx["midi_min"])
                shelf = np.ones(n_bins, dtype=cqt_mag.dtype)
                for b_sh in range(n_bins):
                    mp_sh = midi_min_c + b_sh
                    if mp_sh <= 51:
                        shelf[b_sh] = 0.35
                    elif mp_sh <= 57:
                        shelf[b_sh] = 0.35 + 0.65 * (float(mp_sh - 51) / 7.0)
                n_cqt_sl = min(cqt_mag.shape[1], cqt_solo.shape[1], len(st_solo_mask))
                sl_cqt_idx = np.where(st_solo_mask[:n_cqt_sl])[0]
                if sl_cqt_idx.size > 0:
                    cqt_mag[:, sl_cqt_idx] = cqt_solo[:, sl_cqt_idx] * shelf[:, None]
                n_rms_sl = min(len(rms), len(rms_solo), len(st_solo_mask))
                sl_rms_idx = np.where(st_solo_mask[:n_rms_sl])[0]
                if sl_rms_idx.size > 0:
                    rms[sl_rms_idx] = rms_solo[sl_rms_idx]

                tot_sides = {"L": 0, "R": 0, "M": 0}
                for sp_m in stereo_solo_info.get("spans", []):
                    for k_s in ("L", "R", "M"):
                        tot_sides[k_s] += int(sp_m.get("bar_sides", {}).get(k_s, 0))
                print(
                    f"  [StereoSoloIso] PART GUITAR (mode={stereo_solo_info['mode']}): isolated "
                    f"{len(stereo_solo_info['solo_bars'])} solo bar(s) across {len(stereo_solo_info['spans'])} span(s) "
                    f"(base_corr_hi={stereo_solo_info['base_corr_hi']:.3f}, "
                    f"L={tot_sides['L']}, R={tot_sides['R']}, M={tot_sides['M']})",
                    flush=True,
                )

        if isinstance(_pre_dial_cache, dict):
            _pre_dial_cache["pre_onset"] = {
                "y_raw": y_raw.copy(),
                "cqt_mag": cqt_mag.copy(),
                "rms": rms.copy(),
                "onset_env": onset_env.copy(),
                "onset_env_raw": onset_env_raw.copy(),
                "rms_g_raw": rms_g_raw.copy(),
                "rms_v_mid": None if rms_v_mid is None else rms_v_mid.copy(),
                "ai_boosted_mask": ai_boosted_mask.copy(),
                "st_solo_mask": st_solo_mask.copy(),
                "long_solo_mask": long_solo_mask.copy(),
                "solo_lead_oenv": None if solo_lead_oenv is None else solo_lead_oenv.copy(),
                "cqt_ghost_piano": None if cqt_ghost_piano is None else cqt_ghost_piano.copy(),
                "ghost_p90": float(ghost_p90),
                "arc_info": dict(arc_info),
                "crescendo_plateau_climax_mask": crescendo_plateau_climax_mask.copy(),
            }

    g_dial_clamped = clamp_instrument_dial(guitar_dial)
    g_dial_params = resolve_instrument_dial_params("GUITAR", g_dial_clamped)
    onset_frames, calibrated_delta, profile_info = auto_calibrate_onsets(
        onset_env=onset_env,
        sr=sr,
        hop_length=HOP_LENGTH,
        beat_times=beat_times,
        role=("_ai_bass_ref" if _legacy_ai_bass_ref else role_name),
        intensity=intensity,
        wait=wait,
        rms=rms,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
        dial=(g_dial_clamped if (role_name == "guitar" and not _legacy_ai_bass_ref) else DEFAULT_INSTRUMENT_DIAL),
    )
    stem_floor = profile_info["stem_floor"]

    # Stage A (Low-Valley Build, `build_bars`): apply local 1.35x onset/RMS sensitivity lift so quiet building guitar notes aren't dropped
    if role_name == "guitar" and arc_info.get("has_macro_arc", False) and arc_info.get("build_bars"):
        n_env_f = len(onset_env)
        build_mask = np.zeros(n_env_f, dtype=bool)
        for b_idx in arc_info["build_bars"]:
            if b_idx * 4 < len(beat_times):
                t0_b = float(beat_times[b_idx * 4])
                t1_b = float(beat_times[min((b_idx + 1) * 4, len(beat_times) - 1)])
                f0_b = max(0, min(n_env_f - 1, int(librosa.time_to_frames(t0_b, sr=sr, hop_length=HOP_LENGTH))))
                f1_b = max(f0_b + 1, min(n_env_f, int(librosa.time_to_frames(t1_b, sr=sr, hop_length=HOP_LENGTH))))
                build_mask[f0_b:f1_b] = True
                rms[f0_b:f1_b] *= 1.35
        if np.any(build_mask):
            oenv_build = onset_env.copy()
            oenv_build[build_mask] *= 1.35
            oenv_max = float(np.max(oenv_build))
            if oenv_max > 0:
                oenv_build_norm = oenv_build / oenv_max
            else:
                oenv_build_norm = oenv_build
            cand_build_frames = librosa.onset.onset_detect(
                onset_envelope=oenv_build_norm,
                sr=sr,
                hop_length=HOP_LENGTH,
                backtrack=False,
                delta=max(0.025, float(calibrated_delta) / 1.35),
                wait=wait,
                units="frames",
            )
            merged_onsets = list(int(f) for f in onset_frames)
            for fb in cand_build_frames:
                fb_i = int(np.clip(fb, 0, n_env_f - 1))
                if build_mask[fb_i] and not any(abs(fb_i - ex_f) <= 2 for ex_f in merged_onsets):
                    t_fb = float(librosa.frames_to_time(fb_i, sr=sr, hop_length=HOP_LENGTH))
                    if is_onset_audible(t_fb, sr, mix_rms, mix_floor, rms, stem_floor):
                        merged_onsets.append(fb_i)
            onset_frames = np.array(sorted(set(merged_onsets)), dtype=np.int64)

    # Upgrade 5.2: Preserve fast 8th/16th rhythmic acoustic strumming picks inside periodic_strum_mask
    # (Skip when a panned lead was isolated over opposite rhythm strums so backup chords aren't re-harvested)
    if (
        role_name == "guitar"
        and not is_panned_lead_iso
        and periodic_strum_mask is not None
        and np.any(periodic_strum_mask)
        and len(onset_env) > 0
    ):
        n_env_p = len(onset_env)
        oenv_max_p = float(np.max(onset_env))
        oenv_norm_p = (onset_env / oenv_max_p) if oenv_max_p > 0 else onset_env
        strum_cand_frames = librosa.onset.onset_detect(
            onset_envelope=oenv_norm_p,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=max(0.025, float(calibrated_delta) * 0.78),
            wait=2,
            units="frames",
        )
        merged_strum_onsets = [int(f) for f in onset_frames]
        for fs in strum_cand_frames:
            fs_i = int(np.clip(fs, 0, n_env_p - 1))
            in_pstrum = fs_i < len(periodic_strum_mask) and bool(periodic_strum_mask[fs_i])
            in_pmute = (
                piano_muted_mask is not None
                and fs_i < len(piano_muted_mask)
                and bool(piano_muted_mask[fs_i])
            )
            if in_pstrum and not in_pmute and not any(abs(fs_i - ex_f) <= 2 for ex_f in merged_strum_onsets):
                t_fs = float(librosa.frames_to_time(fs_i, sr=sr, hop_length=HOP_LENGTH))
                if is_onset_audible(t_fs, sr, mix_rms, mix_floor, rms, stem_floor * 0.85):
                    merged_strum_onsets.append(fs_i)
        onset_frames = np.array(sorted(set(merged_strum_onsets)), dtype=np.int64)

    # Rolling 6/8 Arpeggio Onset Rescue (fast-grid beat-rate plucked arpeggios where p99 spikes starve quieter plucks)
    if (
        role_name == "guitar"
        and not is_panned_lead_iso
        and periodic_beat_arpeggio_mask is not None
        and np.any(periodic_beat_arpeggio_mask)
        and y_raw is not None
        and y_raw.size >= 1024
    ):
        y_arp = bandpass_filter(y_raw, sr, 280.0, 4200.0)
        if float(np.max(np.abs(y_arp))) > 1e-6:
            o_arp = librosa.onset.onset_strength(y=librosa.util.normalize(y_arp), sr=sr, hop_length=HOP_LENGTH)
            pos_o = o_arp[o_arp > 0]
            p99_arp = float(np.percentile(pos_o, 99)) if pos_o.size > 0 else 1.0
            o_arp_clip = np.clip(o_arp, 0.0, p99_arp) / max(p99_arp, 1e-6)
            arp_cand_frames = librosa.onset.onset_detect(
                onset_envelope=o_arp_clip,
                sr=sr,
                hop_length=HOP_LENGTH,
                backtrack=False,
                delta=0.14,
                wait=4,
                units="frames",
            )
            merged_arp_onsets = [int(f) for f in onset_frames]
            added_arp = 0
            for fa in arp_cand_frames:
                fa_i = int(np.clip(fa, 0, len(o_arp_clip) - 1))
                if not (fa_i < len(periodic_beat_arpeggio_mask) and bool(periodic_beat_arpeggio_mask[fa_i])):
                    continue
                if piano_muted_mask is not None and fa_i < len(piano_muted_mask) and bool(piano_muted_mask[fa_i]):
                    continue
                if any(abs(fa_i - ex_f) <= 3 for ex_f in merged_arp_onsets):
                    continue
                t_fa = float(librosa.frames_to_time(fa_i, sr=sr, hop_length=HOP_LENGTH))
                if t_fa < FIRST_GEM_MIN_SEC:
                    continue
                if is_onset_audible(t_fa, sr, mix_rms, mix_floor, rms, stem_floor * 0.85):
                    merged_arp_onsets.append(fa_i)
                    added_arp += 1
            if added_arp > 0:
                onset_frames = np.array(sorted(set(merged_arp_onsets)), dtype=np.int64)
                print(
                    f"  [RollingArpeggioRescue] PART GUITAR: rescued +{added_arp} beat-rate rolling arpeggio onsets",
                    flush=True,
                )

    # Upgrade 5.6.1: Local Intro & Dynamic Melodic Pluck Rescue on PART GUITAR
    # Prevents descending/arpeggiated 8th-note plucks in opening/melodic bars from being starved
    # when global `calibrated_delta` is anchored to louder climax sections or when a ringing pedal
    # string keeps the onset envelope trough elevated between consecutive 8th-note plucks.
    if role_name == "guitar" and len(onset_env) > 0 and cqt_mag.shape[1] > 4:
        n_env_m = len(onset_env)
        oenv_max_m = float(np.max(onset_env))
        oenv_norm_m = (onset_env / oenv_max_m) if oenv_max_m > 0 else onset_env
        intro_limit_sec = (
            float(beat_times[min(64, len(beat_times) - 1)])
            if (beat_times is not None and len(beat_times) >= 5)
            else 35.0
        )
        melodic_delta_scale = 0.62 if is_panned_lead_iso else 0.48
        melodic_cand_frames = librosa.onset.onset_detect(
            onset_envelope=oenv_norm_m,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=max(0.032, float(calibrated_delta) * melodic_delta_scale),
            wait=3,
            units="frames",
        )
        merged_mel_onsets = [int(f) for f in onset_frames]
        num_cqt_m = cqt_mag.shape[1]
        for fm in melodic_cand_frames:
            fm_i = int(np.clip(fm, 0, min(n_env_m - 1, num_cqt_m - 1)))
            if any(abs(fm_i - ex_f) <= 2 for ex_f in merged_mel_onsets):
                continue
            in_pmute_m = (
                piano_muted_mask is not None
                and fm_i < len(piano_muted_mask)
                and bool(piano_muted_mask[fm_i])
            )
            if in_pmute_m:
                continue
            t_fm = float(librosa.frames_to_time(fm_i, sr=sr, hop_length=HOP_LENGTH))
            plk_r_fm = (
                float(pluck_valley_ratio[min(fm_i, len(pluck_valley_ratio) - 1)])
                if (pluck_valley_ratio is not None and len(pluck_valley_ratio) > 0)
                else 1.0
            )
            allow_periodic_bypass = (
                not is_panned_lead_iso
                and periodic_strum_mask is not None
                and fm_i < len(periodic_strum_mask)
                and bool(periodic_strum_mask[fm_i])
            )
            if t_fm > intro_limit_sec and not allow_periodic_bypass and plk_r_fm < 1.32:
                continue
            if not is_onset_audible(t_fm, sr, mix_rms, mix_floor, rms, stem_floor * 0.85):
                continue
            # Require a distinct fresh CQT pluck or clear pick-valley re-articulation inside sustain/reverb tail
            sl_cur = np.mean(cqt_mag[:, fm_i : min(num_cqt_m, fm_i + 4)], axis=1)
            sl_pre = np.mean(cqt_mag[:, max(0, fm_i - 3) : max(1, fm_i)], axis=1)
            sv_cur = harmonic_sieve(sl_cur)
            sv_pre = harmonic_sieve(sl_pre)
            fr_cur = harmonic_sieve(np.maximum(sv_cur - 0.75 * sv_pre, 0.0))
            max_sv_cur = float(np.max(sv_cur))
            max_sv_pre = float(np.max(sv_pre))
            if max_sv_cur > 1e-6 and (
                float(np.max(fr_cur)) >= 0.38 * max_sv_cur
                or (plk_r_fm >= 1.35 and max_sv_cur >= 0.92 * max_sv_pre)
            ):
                merged_mel_onsets.append(fm_i)
        onset_frames = np.array(sorted(set(merged_mel_onsets)), dtype=np.int64)

    solo_bar_mask = np.zeros(cqt_mag.shape[1], dtype=bool)
    if role_name == "guitar" and not banjo_mode:
        onset_frames, soft_stats = _rescue_contrast_masked_soft_guitar_onsets(
            onset_frames=onset_frames,
            onset_env=onset_env,
            rms=rms,
            y_raw=y_raw,
            cqt_mag=cqt_mag,
            beat_times=beat_times,
            mix_rms=mix_rms,
            mix_floor=mix_floor,
            stem_floor=stem_floor,
            piano_muted_mask=piano_muted_mask,
            crescendo_plateau_climax_mask=crescendo_plateau_climax_mask,
            sr=sr,
            hop_length=HOP_LENGTH,
        )
        if soft_stats["rescued_onsets"] > 0:
            print(
                f"  [SoftGuitarRescue] PART GUITAR: rescued +{soft_stats['rescued_onsets']} "
                f"contrast-masked soft onsets across {soft_stats['rescued_windows']} starved 4-bar window(s)",
                flush=True,
            )
        onset_frames, starved_stats = _rescue_starved_bar_strums(
            onset_frames=onset_frames,
            onset_env=onset_env,
            rms=rms,
            y_raw=y_raw,
            cqt_mag=cqt_mag,
            beat_times=beat_times,
            mix_rms=mix_rms,
            mix_floor=mix_floor,
            stem_floor=stem_floor,
            piano_muted_mask=piano_muted_mask,
            crescendo_plateau_climax_mask=crescendo_plateau_climax_mask,
            sr=sr,
            hop_length=HOP_LENGTH,
            beats_per_bar=int(audio_ctx.get("beats_per_bar", 4)),
        )
        if starved_stats["rescued_onsets"] > 0:
            print(
                f"  [StarvedBarStrumRescue] PART GUITAR: rescued +{starved_stats['rescued_onsets']} "
                f"pick/strum onsets across {starved_stats['rescued_bars']} starved bar(s)",
                flush=True,
            )
        onset_frames, loud_stats = _rescue_compressed_loud_guitar_onsets(
            onset_frames=onset_frames,
            onset_env=onset_env,
            rms=rms,
            y_raw=y_raw,
            cqt_mag=cqt_mag,
            beat_times=beat_times,
            mix_rms=mix_rms,
            mix_floor=mix_floor,
            stem_floor=stem_floor,
            piano_muted_mask=piano_muted_mask,
            crescendo_plateau_climax_mask=crescendo_plateau_climax_mask,
            sr=sr,
            hop_length=HOP_LENGTH,
            beats_per_bar=int(audio_ctx.get("beats_per_bar", 4)),
        )
        if loud_stats["rescued_onsets"] > 0:
            print(
                f"  [LoudWallGuitarRescue] PART GUITAR: rescued +{loud_stats['rescued_onsets']} "
                f"compressed loud-wall onsets across {loud_stats['rescued_windows']} starved 4-bar window(s)",
                flush=True,
            )
        lr_corr_val = float(audio_ctx.get("lr_corr", 1.0))
        gv_val = str(audio_ctx.get("guitar_voice", "auto") or "auto").strip().lower()
        onset_frames, solo_stats = _rescue_spotlight_lead_guitar_solo_onsets(
            onset_frames=onset_frames,
            onset_env=onset_env,
            rms=rms,
            y_raw=y_raw,
            yv_hygiene=yv_hygiene,
            cqt_mag=cqt_mag,
            beat_times=beat_times,
            mix_rms=mix_rms,
            mix_floor=mix_floor,
            stem_floor=stem_floor,
            piano_muted_mask=piano_muted_mask,
            crescendo_plateau_climax_mask=crescendo_plateau_climax_mask,
            sr=sr,
            hop_length=HOP_LENGTH,
            lr_corr=lr_corr_val,
            guitar_voice=gv_val,
            external_solo_bar_mask=st_solo_mask,
            solo_lead_oenv=solo_lead_oenv,
            beats_per_bar=int(audio_ctx.get("beats_per_bar", 4)),
        )
        raw_sb_mask = solo_stats.get("solo_bar_mask")
        if raw_sb_mask is not None and len(raw_sb_mask) > 0:
            n_sb = min(len(solo_bar_mask), len(raw_sb_mask))
            solo_bar_mask[:n_sb] = raw_sb_mask[:n_sb]
        if np.any(st_solo_mask):
            n_sm = min(len(solo_bar_mask), len(st_solo_mask))
            solo_bar_mask[:n_sm] |= st_solo_mask[:n_sm]
        mono_solo_bars = list(solo_stats.get("mono_solo_bars") or [])
        y_other_probe = audio_ctx.get("y_other_probe")
        if (
            mono_solo_bars
            and beat_times is not None
            and len(beat_times) >= 5
            and (lr_corr_val >= 0.90 or gv_val == "lead_priority")
            and y_other_probe is not None
            and len(y_other_probe) >= 1024
            and y_raw is not None
            and len(y_raw) >= 1024
        ):
            # Sliced HPSS harmonic narrowband `other.wav` reinforcement strictly inside vocal-free mono solo bars
            spans: list[tuple[int, int]] = []
            for sb in sorted(set(mono_solo_bars)):
                if spans and sb <= spans[-1][1] + 1:
                    spans[-1] = (spans[-1][0], sb)
                else:
                    spans.append((sb, sb))
            g_norm_scale = max(float(np.max(np.abs(y_raw))), 1e-6)
            hi_bin_55 = max(0, 55 - int(audio_ctx["midi_min"]))
            hpss_bars_ok = 0
            bpb_hpss = max(2, int(audio_ctx.get("beats_per_bar", 4)))
            if hi_bin_55 < cqt_mag.shape[0]:
                for b_start, b_end in spans:
                    if b_start * bpb_hpss >= len(beat_times):
                        continue
                    t0_s = float(beat_times[b_start * bpb_hpss])
                    t1_s = float(beat_times[min((b_end + 1) * bpb_hpss, len(beat_times) - 1)])
                    pad_i0 = max(0, int(round(max(0.0, t0_s - 0.25) * sr)))
                    pad_i1 = min(len(y_other_probe), int(round((t1_s + 0.25) * sr)))
                    if pad_i1 - pad_i0 < 1024:
                        continue
                    y_o_seg = bandpass_filter(y_other_probe[pad_i0:pad_i1], sr, 350.0, 2800.0)
                    if float(np.sqrt(np.mean(y_o_seg ** 2))) < 0.0020:
                        continue
                    try:
                        y_o_harm, _ = librosa.effects.hpss(y_o_seg, margin=2.0)
                    except Exception:
                        continue
                    if float(np.max(np.abs(y_o_harm))) < 1e-4:
                        continue
                    sf_o = librosa.feature.spectral_flatness(y=y_o_harm, hop_length=HOP_LENGTH)[0]
                    cqt_o = np.abs(
                        librosa.cqt(
                            y=(y_o_harm / g_norm_scale).astype(np.float32),
                            sr=sr,
                            hop_length=HOP_LENGTH,
                            fmin=float(audio_ctx["fmin"]),
                            n_bins=int(audio_ctx["n_bins"]),
                            bins_per_octave=BINS_PER_OCTAVE,
                        )
                    )
                    f_off = int(round(pad_i0 / float(HOP_LENGTH)))
                    f_lo_bar = max(0, int(librosa.time_to_frames(t0_s, sr=sr, hop_length=HOP_LENGTH)))
                    f_hi_bar = min(cqt_mag.shape[1], int(librosa.time_to_frames(t1_s, sr=sr, hop_length=HOP_LENGTH)))
                    applied_any = False
                    for gf in range(f_lo_bar, f_hi_bar):
                        lf = gf - f_off
                        if 0 <= lf < cqt_o.shape[1] and lf < len(sf_o) and float(sf_o[lf]) < 0.25:
                            cqt_mag[hi_bin_55:, gf] = np.maximum(
                                cqt_mag[hi_bin_55:, gf],
                                0.70 * cqt_o[hi_bin_55:, lf],
                            )
                            applied_any = True
                    if applied_any:
                        hpss_bars_ok += (b_end - b_start + 1)
            if hpss_bars_ok > 0:
                print(
                    f"  [MonoSoloHPSS] PART GUITAR: reinforced upper-register harmonics (>= MIDI 55) "
                    f"across {hpss_bars_ok} mono solo bar(s) (sf < 0.25 gate)",
                    flush=True,
                )
        if solo_stats["rescued_onsets"] > 0:
            print(
                f"  [LeadSoloRescue] PART GUITAR: rescued +{solo_stats['rescued_onsets']} "
                f"spotlight lead-solo onsets across {solo_stats['rescued_bars']} vocal-free bar(s)",
                flush=True,
            )
        if is_panned_lead_iso:
            onset_frames, arp_stats = _rescue_isolated_lead_sustain_pitch_changes(
                onset_frames=onset_frames,
                onset_env=onset_env,
                rms=rms,
                cqt_mag=cqt_mag,
                mix_rms=mix_rms,
                mix_floor=mix_floor,
                stem_floor=stem_floor,
                midi_min=int(audio_ctx["midi_min"]),
                piano_muted_mask=piano_muted_mask,
                sr=sr,
                hop_length=HOP_LENGTH,
            )
            if arp_stats["rescued_onsets"] > 0:
                print(
                    f"  [LeadArpeggioRescue] PART GUITAR: rescued +{arp_stats['rescued_onsets']} "
                    f"sustain-embedded melodic/arpeggio onsets across {arp_stats['rescued_spans']} sustained span(s)",
                    flush=True,
                )

    if role_name == "guitar" and piano_muted_mask is not None and len(onset_frames) > 0:
        onset_frames = np.array(
            [
                int(f)
                for f in onset_frames
                if not bool(piano_muted_mask[min(int(f), len(piano_muted_mask) - 1)])
            ],
            dtype=np.int64,
        )

    # Strategy 2: Vocal-Bleed Cross-Gate during boosted vocal-heavy measures
    if ai_mode and role_name == "guitar" and rms_v_mid is not None and len(onset_frames) > 0:
        kept_frames = []
        n_raw = len(onset_env_raw)
        for f_cand in onset_frames:
            fc = int(np.clip(f_cand, 0, n_raw - 1))
            if ai_boosted_mask[fc]:
                v_e = float(rms_v_mid[min(fc, len(rms_v_mid) - 1)]) ** 2
                g_e = float(rms_g_raw[min(fc, len(rms_g_raw) - 1)]) ** 2
                w0 = max(0, fc - 8)
                w1 = min(n_raw, fc + 9)
                loc_med = float(np.median(onset_env_raw[w0:w1])) + 1e-6
                has_gtr_spike = float(onset_env_raw[fc]) >= 1.55 * loc_med
                if v_e > 3.5 * max(g_e, 1e-12) and not has_gtr_spike:
                    continue
            kept_frames.append(fc)
        onset_frames = np.array(kept_frames, dtype=np.int64)

    # 4. Banjo-Lead Priority Mode (550 - 5000 Hz with Local AGC) for PART GUITAR:
    #    ONLY enabled when `banjo_mode=True` (e.g. `folk_banjo` genre preset for Agape), so
    #    Indie Rock / Pop Rock tracks (like Campus) are never polluted by `other.wav` or Banjo AGC.
    banjo_onset_set = set()
    banjo_active_mask = np.zeros(cqt_mag.shape[1], dtype=bool)
    cqt_banjo_mag = None
    if banjo_mode and polyphonic_chords and fmin_note is None:
        y_banjo = bandpass_filter(y, sr, 600.0, 5000.0)
        _banjo_df_raw = has_raw_deformer_granular_stems(os.path.dirname(os.path.abspath(wav_path)))
        if banjo_other_path and os.path.exists(banjo_other_path) and not _banjo_df_raw:
            yo_b, _ = librosa.load(banjo_other_path, sr=CQT_SR, mono=True)
            min_b = min(len(y_banjo), len(yo_b))
            y_banjo = y_banjo[:min_b] + 0.40 * bandpass_filter(yo_b[:min_b], sr, 600.0, 4800.0)
        y_banjo = librosa.util.normalize(y_banjo)

        # Apply local 2-second rolling AGC to y_banjo so quiet fingerpicked banjo rolls (15s-90s in Agape)
        # aren't squashed by loud late-song strums
        rms_b_raw = librosa.feature.rms(y=y_banjo, hop_length=HOP_LENGTH)[0]
        smooth_win = 86  # ~2.0 seconds at hop=512, sr=22050
        kernel = np.ones(smooth_win, dtype=np.float64) / smooth_win
        local_env = np.convolve(rms_b_raw, kernel, mode="same")
        env_floor = float(np.percentile(rms_b_raw[rms_b_raw > 1e-5], 20)) if np.any(rms_b_raw > 1e-5) else 0.01
        frame_gain = 1.0 / np.maximum(local_env, env_floor)
        sample_gain = np.repeat(frame_gain, HOP_LENGTH)[: len(y_banjo)]
        if len(sample_gain) < len(y_banjo):
            sample_gain = np.pad(sample_gain, (0, len(y_banjo) - len(sample_gain)), mode="edge")
        y_banjo_agc = librosa.util.normalize(y_banjo * sample_gain)

        oenv_banjo = librosa.onset.onset_strength(y=y_banjo_agc, sr=sr, hop_length=HOP_LENGTH)
        banjo_frames = librosa.onset.onset_detect(
            onset_envelope=oenv_banjo,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=0.135,
            wait=3,
            units="frames",
        )

        # High-passed CQT (>= 210 Hz / G#3+) including other.wav high harmonics so low guitar chords cannot mask banjo
        y_banjo_lead = librosa.util.normalize(highpass_filter(y, sr, 210.0) + 0.40 * y_banjo)
        cqt_banjo_mag = np.abs(
            librosa.cqt(
                y=y_banjo_lead,
                sr=sr,
                hop_length=HOP_LENGTH,
                fmin=fmin,
                n_bins=n_bins,
                bins_per_octave=BINS_PER_OCTAVE,
            )
        )

        rms_low_body = librosa.feature.rms(
            y=bandpass_filter(y, sr, 95.0, 360.0), hop_length=HOP_LENGTH
        )[0]
        rms_hi_banjo = rms_b_raw
        med_low = float(np.median(rms_low_body[rms_low_body > 1e-5])) if np.any(rms_low_body > 1e-5) else 1.0
        med_hi = float(np.median(rms_hi_banjo[rms_hi_banjo > 1e-5])) if np.any(rms_hi_banjo > 1e-5) else 1.0

        # Build rolling Banjo-Active phrase mask (+/- 22 frames = +/- 0.51s around high-band plucks)
        n_cqt_frames = cqt_mag.shape[1]
        banjo_density = np.zeros(n_cqt_frames, dtype=np.int32)
        qualified_banjo_frames = []
        for bf in banjo_frames:
            bf_int = int(np.clip(bf, 0, n_cqt_frames - 1))
            f_clamped = min(bf_int, len(rms_low_body) - 1)
            norm_hi = float(rms_hi_banjo[f_clamped]) / max(med_hi, 1e-8)
            norm_lo = float(rms_low_body[f_clamped]) / max(med_low, 1e-8)
            # Accept pluck if high-band transient is prominent
            if norm_hi >= 0.48 and norm_hi >= 0.65 * norm_lo:
                qualified_banjo_frames.append(bf_int)
                banjo_density[max(0, bf_int - 22) : min(n_cqt_frames, bf_int + 23)] += 1

        banjo_active_mask = banjo_density >= 3

        # During Banjo-Active phrases, prioritize banjo plucks and drop low-only accompanying guitar strums
        existing_list = [int(f) for f in onset_frames]
        filtered_broadband = []
        for ef in existing_list:
            ef_c = int(np.clip(ef, 0, n_cqt_frames - 1))
            if banjo_active_mask[ef_c]:
                has_banjo_match = any(abs(ef_c - bf_int) <= 1 for bf_int in qualified_banjo_frames)
                f_cl = min(ef_c, len(rms_low_body) - 1)
                norm_hi = float(rms_hi_banjo[f_cl]) / max(med_hi, 1e-8)
                norm_lo = float(rms_low_body[f_cl]) / max(med_low, 1e-8)
                if has_banjo_match or norm_hi >= 0.85 * norm_lo:
                    filtered_broadband.append(ef_c)
                    banjo_onset_set.add(ef_c)
            else:
                filtered_broadband.append(ef_c)

        merged_frames = list(filtered_broadband)
        for bf_int in qualified_banjo_frames:
            if not any(abs(bf_int - ef) <= 1 for ef in merged_frames):
                merged_frames.append(bf_int)
                banjo_onset_set.add(bf_int)
            else:
                for ef in merged_frames:
                    if abs(bf_int - ef) <= 1:
                        banjo_onset_set.add(ef)

        onset_frames = np.array(sorted(set(merged_frames)), dtype=np.int64)

    return {
        "onset_frames": onset_frames,
        "onset_env_raw": onset_env_raw,
        "stem_floor": stem_floor,
        "arc_info": arc_info,
        "crescendo_plateau_climax_mask": crescendo_plateau_climax_mask,
        "solo_bar_mask": solo_bar_mask,
        "long_solo_mask": long_solo_mask,
        "cqt_ghost_piano": cqt_ghost_piano,
        "cqt_banjo_mag": cqt_banjo_mag,
        "banjo_active_mask": banjo_active_mask,
        "banjo_onset_set": banjo_onset_set,
        "ghost_p90": ghost_p90,
        "g_dial_clamped": g_dial_clamped,
        "g_dial_params": g_dial_params,
    }


def _compute_clamped_guitar_sieved(
    mag_slice: np.ndarray,
    lo_clip: int,
    hi_clip: int,
    n_bins: int,
) -> tuple[np.ndarray, int]:
    """Clamp CQT bins outside guitar MIDI range [36..88], sieve harmonics, and suppress 4th-harmonic ghosts."""
    clamped = mag_slice.copy()
    clamped_cnt = 0
    if lo_clip > 0:
        clamped_cnt += int(np.sum(clamped[:lo_clip] > 1e-8))
        clamped[:lo_clip] = 0.0
    if hi_clip < n_bins:
        clamped_cnt += int(np.sum(clamped[hi_clip:] > 1e-8))
        clamped[hi_clip:] = 0.0
    sieved = harmonic_sieve(clamped)
    if n_bins > 24:
        sieved[24:] = np.where(
            clamped[24:] <= 0.50 * clamped[:-24],
            0.0,
            np.maximum(sieved[24:] - 0.25 * clamped[:-24], 0.0),
        )
    return sieved, clamped_cnt


def _decode_melodic_guitar_pitch_voice(
    sieved_slices: list[np.ndarray],
    times_sec: list[float],
    midi_min: int = 36,
    max_k: int = 6,
    solo_flags: list[bool] | None = None,
    mono_lead_priority: bool = False,
) -> list[int]:
    """Decode a phrase-continuous melodic guitar pitch trajectory via Viterbi DP over top-K local CQT peaks."""
    n_onsets = len(sieved_slices)
    if n_onsets == 0:
        return []

    cands: list[list[tuple[int, float]]] = []
    for idx_s, sv in enumerate(sieved_slices):
        n_b = len(sv)
        mx = float(np.max(sv)) if n_b > 0 else 0.0
        if mx <= 1e-8:
            cands.append([(0, 0.0)])
            continue
        pks: list[tuple[float, int]] = []
        for b in range(n_b):
            if sv[b] >= 0.25 * mx:
                if (b == 0 or sv[b] >= sv[b - 1]) and (b == n_b - 1 or sv[b] >= sv[b + 1]):
                    pks.append((float(sv[b]), b))
        if not pks:
            pks = [(mx, int(np.argmax(sv)))]
        pks.sort(reverse=True)
        pks = pks[:max_k]
        top_b = int(np.argmax(sv))
        if all(b != top_b for _, b in pks):
            pks.append((float(sv[top_b]), top_b))
        is_solo_pos = bool(solo_flags is not None and idx_s < len(solo_flags) and solo_flags[idx_s])
        has_lo_comp = any((midi_min + b_k) < 52 for _, b_k in pks)
        row: list[tuple[int, float]] = []
        for val, b in pks:
            midi_p = midi_min + b
            emit = -math.log(max(val / mx, 1e-3))
            if midi_p >= 76 and not is_solo_pos:
                has_fund = (b >= 12 and float(sv[b - 12]) >= 0.30 * mx) or (
                    b >= 19 and float(sv[b - 19]) >= 0.30 * mx
                )
                if has_fund:
                    emit += 0.90
            if has_lo_comp and 55 <= midi_p <= (86 if is_solo_pos else 82):
                if is_solo_pos:
                    emit -= 0.55 if mono_lead_priority else 0.35
                elif mono_lead_priority:
                    emit -= 0.25
            row.append((b, emit))
        cands.append(row)

    dp: list[list[float]] = [[c[1] for c in cands[0]]]
    ptr: list[list[int]] = [[-1 for _ in cands[0]]]
    for t in range(1, n_onsets):
        dt = max(0.01, float(times_sec[t]) - float(times_sec[t - 1]))
        prev_row = cands[t - 1]
        cur_row = cands[t]
        dp_t = [1e18] * len(cur_row)
        ptr_t = [0] * len(cur_row)
        is_solo_entry = bool(
            solo_flags is not None
            and t < len(solo_flags)
            and solo_flags[t]
            and not solo_flags[t - 1]
        )
        speed = 1.25 if dt <= 0.35 else (0.75 if dt >= 0.70 else 1.0)
        for j, (b_cur, emit_cur) in enumerate(cur_row):
            for i, (b_prv, _) in enumerate(prev_row):
                if dt > 1.25 or (is_solo_entry and b_cur > b_prv and (midi_min + b_cur) >= 55):
                    tr = 0.0
                else:
                    dist = abs(b_cur - b_prv)
                    if dist <= 5:
                        tr = 0.0
                    elif dist <= 9:
                        tr = 0.05 * float(dist - 5)
                    else:
                        tr = 0.20 + 0.16 * float(dist - 9)
                    tr *= speed
                cost = dp[t - 1][i] + emit_cur + tr
                if cost < dp_t[j]:
                    dp_t[j] = cost
                    ptr_t[j] = i
        dp.append(dp_t)
        ptr.append(ptr_t)

    best_j = int(np.argmin(dp[-1]))
    chosen = [0] * n_onsets
    for t in range(n_onsets - 1, -1, -1):
        chosen[t] = cands[t][best_j][0]
        best_j = ptr[t][best_j]
    return chosen


def _assemble_and_hygiene_guitar_events(
    audio_ctx: dict,
    onset_ctx: dict,
    wav_path: str,
    beat_times: np.ndarray | None,
    beat_ticks: np.ndarray | None,
    bass_emphasis: bool,
    blend_piano_path: str | None,
    banjo_other_path: str | None,
    banjo_mode: bool,
    fmin_note: str | None,
    polyphonic_chords: bool,
    max_chord_notes: int,
    other_hook_path: str | None,
    ai_mode: bool,
    macro_arc: dict | None,
    kick_ticks: list[int] | np.ndarray | None,
    ghost_detector_fn: Callable[[str], dict] | None,
    _legacy_ai_bass_ref: bool,
    fold_disabled_keys: bool,
    suppress_other_rescue: bool = False,
) -> list[dict]:
    """Assemble CQT pitch/chord events, enforce hygiene/palm-mute/trill/voice-lock, and return deduped events."""
    midi_min = audio_ctx["midi_min"]
    midi_max = audio_ctx["midi_max"]
    n_fund_bins = audio_ctx["n_fund_bins"]
    n_bins = audio_ctx["n_bins"]
    role_name = audio_ctx["role_name"]
    stem_dir_abs = audio_ctx["stem_dir_abs"]
    y_raw = audio_ctx["y_raw"]
    sr = audio_ctx["sr"]
    yv_hygiene = audio_ctx["yv_hygiene"]
    periodic_strum_mask = audio_ctx["periodic_strum_mask"]
    periodic_beat_arpeggio_mask = audio_ctx.get("periodic_beat_arpeggio_mask")
    backbeat_skank_mask = audio_ctx.get("backbeat_skank_mask")
    piano_muted_mask = audio_ctx["piano_muted_mask"]
    mix_rms = audio_ctx["mix_rms"]
    mix_floor = audio_ctx["mix_floor"]
    pluck_valley_ratio = audio_ctx["pluck_valley_ratio"]
    cqt_mag = audio_ctx["cqt_mag"]
    rms = audio_ctx["rms"]
    reclaim_ghost_piano = audio_ctx["reclaim_ghost_piano"]
    onset_frames = onset_ctx["onset_frames"]
    onset_env_raw = onset_ctx["onset_env_raw"]
    stem_floor = onset_ctx["stem_floor"]
    arc_info = onset_ctx["arc_info"]
    crescendo_plateau_climax_mask = onset_ctx["crescendo_plateau_climax_mask"]
    solo_bar_mask = onset_ctx.get("solo_bar_mask")
    long_solo_mask = onset_ctx.get("long_solo_mask")
    cqt_ghost_piano = onset_ctx["cqt_ghost_piano"]
    cqt_banjo_mag = onset_ctx["cqt_banjo_mag"]
    banjo_active_mask = onset_ctx["banjo_active_mask"]
    banjo_onset_set = onset_ctx["banjo_onset_set"]
    ghost_p90 = onset_ctx["ghost_p90"]
    g_dial_clamped = onset_ctx["g_dial_clamped"]
    g_dial_params = onset_ctx["g_dial_params"]
    # 5. v5.4.1 Pure-DSP CQT Hygiene Setup (Zero Neural Networks, 100% Authoritative Calibrated Onsets)
    sec_flux_medians: list[tuple[float, float, float]] = []
    global_flux_med = 1.0
    spec_centroid_frames = np.zeros(max(1, cqt_mag.shape[1]), dtype=np.float64)
    sec_bounds_sec: list[tuple[float, float]] = []
    freq_clamped_bins = 0

    if (
        role_name == "guitar"
        and beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
    ):
        max_b_tk = int(beat_ticks[-1])
        for t0_tk in range(0, max_b_tk + 1, SECTION_WINDOW_TICKS):
            t1_tk = min(max_b_tk, t0_tk + SECTION_WINDOW_TICKS)
            s0_sec = float(np.interp(t0_tk, beat_ticks, beat_times))
            s1_sec = float(np.interp(t1_tk, beat_ticks, beat_times))
            if s1_sec > s0_sec:
                sec_bounds_sec.append((s0_sec, s1_sec))
        sec_flux_medians, global_flux_med = _compute_section_flux_medians(
            onset_env_raw, sr=sr, hop_length=HOP_LENGTH, section_bounds_sec=sec_bounds_sec
        )
        if y_raw.size > 512:
            spec_centroid_frames = librosa.feature.spectral_centroid(
                y=y_raw, sr=sr, hop_length=HOP_LENGTH
            )[0]

    raw_events = []
    trill_injected_events = []
    num_frames = cqt_mag.shape[1]
    prev_sieved_slice = np.zeros(n_bins, dtype=np.float64)
    prev_banjo_sieved = np.zeros(n_bins, dtype=np.float64)
    prev_banjo_bin = -1
    prev_banjo_frame = -999
    prev_chosen_bin = -1
    prev_chosen_frame = -999
    prev_valid_f_on = -1
    prev_valid_peak_rms = 0.0

    aligned_guitar_times: np.ndarray | None = None
    if role_name == "guitar" and len(onset_frames) > 0:
        aligned_guitar_times, g_phase_stats = align_guitar_onsets_to_pick_rising_edge(
            y_guitar_raw=y_raw,
            onset_frames=onset_frames,
            sr=sr,
            hop_length=HOP_LENGTH,
        )
        if g_phase_stats["aligned_count"] > 0:
            print(
                f"  [GuitarPhaseLock] PART GUITAR: aligned {g_phase_stats['aligned_count']} pick-attack "
                f"rising-edge onsets (mean backshift={g_phase_stats['mean_backshift_ms']:.1f} ms)",
                flush=True,
            )

    decoded_primary_bins: dict[int, int] = {}
    cached_guitar_sieved: dict[int, tuple[np.ndarray, int]] = {}
    if role_name == "guitar" and len(onset_frames) > 0:
        lo_clip_g = max(0, 36 - int(midi_min))
        hi_clip_g = min(n_bins, (88 - int(midi_min)) + 1)
        voice_idxs: list[int] = []
        voice_slices: list[np.ndarray] = []
        voice_times: list[float] = []
        voice_solo_flags: list[bool] = []
        for idx_p, f_on_raw in enumerate(onset_frames):
            f_p = int(np.clip(f_on_raw, 0, num_frames - 1))
            t_p = float(librosa.frames_to_time(f_p, sr=sr, hop_length=HOP_LENGTH))
            if not is_onset_audible(t_p, sr, mix_rms, mix_floor, rms, stem_floor):
                continue
            if bool(banjo_active_mask[f_p]) or (f_p in banjo_onset_set):
                continue
            f_nx = int(onset_frames[idx_p + 1]) if idx_p + 1 < len(onset_frames) else num_frames
            f_nx = max(f_p + 1, min(f_nx, num_frames))
            m_sl = np.mean(cqt_mag[:, f_p : min(f_p + 4, f_nx)], axis=1)
            sv_p, cl_p = _compute_clamped_guitar_sieved(m_sl, lo_clip_g, hi_clip_g, n_bins)
            cached_guitar_sieved[idx_p] = (sv_p, cl_p)
            voice_idxs.append(idx_p)
            voice_slices.append(sv_p)
            voice_times.append(t_p)
            voice_solo_flags.append(bool(solo_bar_mask is not None and f_p < len(solo_bar_mask) and solo_bar_mask[f_p]))
        if voice_slices:
            gv_viterbi = str(audio_ctx.get("guitar_voice", "auto") or "auto").strip().lower()
            is_mono_lp = bool(gv_viterbi == "lead_priority" and float(audio_ctx.get("lr_corr", 1.0)) >= 0.90)
            dec_bins = _decode_melodic_guitar_pitch_voice(
                voice_slices,
                voice_times,
                midi_min=midi_min,
                solo_flags=voice_solo_flags,
                mono_lead_priority=is_mono_lp,
            )
            decoded_primary_bins = dict(zip(voice_idxs, dec_bins))

    for idx, f_on in enumerate(onset_frames):
        f_on = int(np.clip(f_on, 0, num_frames - 1))
        raw_t_start_sec = float(librosa.frames_to_time(f_on, sr=sr, hop_length=HOP_LENGTH))
        # Apply -22 ms acoustic group-delay compensation on PART BASS and rising-edge phase-lock on PART GUITAR
        if bass_emphasis:
            t_start_sec = max(FIRST_GEM_MIN_SEC, raw_t_start_sec - 0.022)
        elif aligned_guitar_times is not None and idx < len(aligned_guitar_times):
            t_start_sec = float(aligned_guitar_times[idx])
        else:
            t_start_sec = raw_t_start_sec

        if not is_onset_audible(raw_t_start_sec, sr, mix_rms, mix_floor, rms, stem_floor):
            continue

        f_next = int(onset_frames[idx + 1]) if idx + 1 < len(onset_frames) else num_frames
        f_next = max(f_on + 1, min(f_next, num_frames))

        f_win_end = min(f_on + 4, f_next)
        mag_slice = np.mean(cqt_mag[:, f_on:f_win_end], axis=1).copy()
        lo_clip = max(0, 36 - int(midi_min))
        hi_clip = min(n_bins, (88 - int(midi_min)) + 1)
        if role_name == "guitar":
            if idx in cached_guitar_sieved:
                sieved, cl_cnt = cached_guitar_sieved[idx]
            else:
                sieved, cl_cnt = _compute_clamped_guitar_sieved(mag_slice, lo_clip, hi_clip, n_bins)
            freq_clamped_bins += cl_cnt
        else:
            sieved = harmonic_sieve(mag_slice)

        is_banjo_active = bool(banjo_active_mask[f_on]) or (f_on in banjo_onset_set)
        is_fresh_arpeggio_pluck = False
        if bass_emphasis:
            # Harmonic Summation Fundamental (f0) Pitch Tracking restricted strictly to E1-D4 (0..n_fund_bins-1)
            salience = np.zeros(n_fund_bins, dtype=np.float64)
            for b_idx in range(n_fund_bins):
                val_b = float(mag_slice[b_idx])
                if b_idx + 12 < len(mag_slice):
                    val_b += 0.68 * float(mag_slice[b_idx + 12])
                if b_idx + 19 < len(mag_slice):
                    val_b += 0.30 * float(mag_slice[b_idx + 19])
                salience[b_idx] = val_b
            primary_bin = int(np.argmax(salience))
            primary_val = float(salience[primary_bin])
            bin_vec_for_hyst = salience
        elif is_banjo_active and cqt_banjo_mag is not None and n_bins > 20:
            # Whenever the banjo is playing, extract pitch from the high-passed banjo CQT (ignoring low guitar accompaniment)
            b_slice = np.mean(cqt_banjo_mag[:, f_on:f_win_end], axis=1)
            b_sieved = harmonic_sieve(b_slice)
            b_sieved[:14] *= 0.08  # Suppress accompanying guitar roots below F#3 (MIDI 54)
            b_sieved[15:] *= 1.35  # Emphasize banjo string register (G3 - E6)
            fresh_b = np.maximum(b_sieved - 0.65 * prev_banjo_sieved, 0.0)
            banjo_score = 0.35 * b_sieved + 0.65 * fresh_b
            primary_bin = int(np.argmax(banjo_score))

            # 3-Finger Banjo Roll String Alternation: if consecutive fast banjo plucks (<= 6 frames)
            # land on the same ringing string bin, switch to the strongest secondary freshly-plucked banjo string
            if (f_on - prev_banjo_frame) <= 6 and primary_bin == prev_banjo_bin:
                alt_mask = (np.arange(n_bins) >= 15) & (np.abs(np.arange(n_bins) - primary_bin) >= 2)
                if np.any(alt_mask):
                    alt_scores = np.where(alt_mask, banjo_score, -1.0)
                    alt_bin = int(np.argmax(alt_scores))
                    if alt_scores[alt_bin] >= 0.42 * banjo_score[primary_bin]:
                        primary_bin = alt_bin

            prev_banjo_sieved = b_sieved
            prev_banjo_bin = primary_bin
            prev_banjo_frame = f_on
            primary_val = float(max(b_sieved[primary_bin], sieved[primary_bin]))
            bin_vec_for_hyst = b_sieved
        else:
            primary_bin = decoded_primary_bins.get(idx, int(np.argmax(sieved))) if role_name == "guitar" else int(np.argmax(sieved))
            primary_val = float(sieved[primary_bin])
            pre_sieved: np.ndarray | None = None
            # Upgrade 5.6.1: Fresh-Pluck Melodic Voice Tracking over Ringing Pedal Strings
            # When a lower pedal string (or previous harmonic bin) rings continuously into a new pluck,
            # static argmax(sieved) pins onto the ringing pedal instead of the freshly plucked melody note.
            if role_name == "guitar" and f_on >= 3:
                pre_slice = np.mean(cqt_mag[:, max(0, f_on - 3) : max(1, f_on)], axis=1)
                pre_sieved, _ = _compute_clamped_guitar_sieved(pre_slice, lo_clip, hi_clip, n_bins)
                if pre_sieved[primary_bin] >= 0.42 * max(primary_val, 1e-8):
                    fresh_pluck = np.maximum(sieved - 0.88 * pre_sieved, 0.0)
                    fresh_sieved = harmonic_sieve(fresh_pluck)
                    if n_bins > 24:
                        fresh_sieved[24:] = np.where(
                            fresh_pluck[24:] <= 0.50 * fresh_pluck[:-24],
                            0.0,
                            np.maximum(fresh_sieved[24:] - 0.25 * fresh_pluck[:-24], 0.0),
                        )
                    pre_max = float(np.max(pre_sieved)) if len(pre_sieved) else 0.0
                    if pre_max > 1e-8:
                        for b_r in range(n_bins):
                            if (
                                pre_sieved[b_r] >= 0.45 * pre_max
                                and pre_sieved[b_r] >= 0.42 * max(float(sieved[b_r]), 1e-8)
                            ):
                                for nb in (b_r - 1, b_r + 1):
                                    if 0 <= nb < n_bins and fresh_sieved[nb] < 0.70 * float(sieved[b_r]):
                                        fresh_sieved[nb] *= 0.25
                    b_fr = int(np.argmax(fresh_sieved))
                    is_same_root_reattack = bool(
                        prev_chosen_bin >= 0
                        and abs(primary_bin - prev_chosen_bin) <= 1
                        and (f_on - prev_chosen_frame) <= 14
                        and float(sieved[primary_bin]) >= 1.12 * float(pre_sieved[primary_bin])
                    )
                    req_fresh_ratio = 0.90 if is_same_root_reattack else 0.50
                    req_sieved_ratio = 0.65 if is_same_root_reattack else 0.28
                    orig_primary = primary_bin
                    if (
                        2 <= abs(b_fr - primary_bin) <= 7
                        and float(sieved[b_fr]) >= 1.15 * float(pre_sieved[b_fr])
                        and float(fresh_sieved[b_fr]) >= req_fresh_ratio * max(float(fresh_sieved[primary_bin]), 1e-8)
                        and float(sieved[b_fr]) >= req_sieved_ratio * max(primary_val, 1e-8)
                    ):
                        primary_bin = b_fr
                        primary_val = float(sieved[primary_bin])
                        if float(sieved[orig_primary]) < 1.00 * float(pre_sieved[orig_primary]):
                            is_fresh_arpeggio_pluck = True
                    elif (
                        2 <= (b_fr - primary_bin) <= 19
                        and not is_same_root_reattack
                        and float(sieved[primary_bin]) < 1.00 * float(pre_sieved[primary_bin])
                        and float(sieved[b_fr]) >= 1.50 * max(float(pre_sieved[b_fr]), 1e-8)
                        and (
                            (b_fr - primary_bin) != 12
                            or float(pre_sieved[b_fr]) < 0.35 * max(float(sieved[b_fr]), 1e-8)
                        )
                        and float(fresh_sieved[b_fr]) >= 1.50 * max(float(fresh_sieved[primary_bin]), 1e-8)
                        and float(sieved[b_fr]) >= 0.14 * max(primary_val, 1e-8)
                    ):
                        primary_bin = b_fr
                        primary_val = float(sieved[primary_bin])
                        is_fresh_arpeggio_pluck = True
                    elif (
                        solo_bar_mask is not None
                        and f_on < len(solo_bar_mask)
                        and bool(solo_bar_mask[f_on])
                        and (midi_min + primary_bin) < 52
                        and 55 <= (midi_min + b_fr) <= 84
                        and 2 <= (b_fr - primary_bin) <= 14
                        and float(sieved[b_fr]) >= 1.20 * float(pre_sieved[b_fr])
                        and float(sieved[b_fr]) >= 0.35 * max(primary_val, 1e-8)
                    ):
                        primary_bin = b_fr
                        primary_val = float(sieved[primary_bin])
                    elif (
                        periodic_beat_arpeggio_mask is not None
                        and f_on < len(periodic_beat_arpeggio_mask)
                        and bool(periodic_beat_arpeggio_mask[f_on])
                        and float(sieved[primary_bin]) <= 1.20 * float(pre_sieved[primary_bin])
                    ):
                        lo_arp = max(primary_bin + 2, 52 - int(midi_min))
                        hi_arp = min(n_bins, primary_bin + 20, 77 - int(midi_min))
                        if hi_arp > lo_arp:
                            raw_fr = np.maximum(mag_slice - 0.88 * pre_slice, 0.0)
                            arp_fr_seg = raw_fr[lo_arp:hi_arp]
                            hi_peak = float(np.max(mag_slice[lo_arp:hi_arp]))
                            b_arp = lo_arp + int(np.argmax(arp_fr_seg))
                            if (
                                prev_chosen_bin >= 0
                                and abs(b_arp - prev_chosen_bin) <= 1
                                and (f_on - prev_chosen_frame) <= 16
                            ):
                                alt_scores = arp_fr_seg.copy()
                                for k_rel in range(len(alt_scores)):
                                    if abs((lo_arp + k_rel) - prev_chosen_bin) < 2:
                                        alt_scores[k_rel] = -1.0
                                alt_rel = int(np.argmax(alt_scores))
                                if alt_scores[alt_rel] >= 0.45 * max(float(raw_fr[b_arp]), 1e-8):
                                    b_arp = lo_arp + alt_rel
                            if (
                                float(raw_fr[b_arp]) > 0.0
                                and float(mag_slice[b_arp]) >= 1.04 * max(float(pre_slice[b_arp]), 1e-8)
                                and float(raw_fr[b_arp]) >= 0.08 * max(hi_peak, 1e-8)
                            ):
                                primary_bin = b_arp
                                primary_val = float(max(sieved[primary_bin], mag_slice[primary_bin]))
                                is_fresh_arpeggio_pluck = True
            prev_chosen_bin = primary_bin
            prev_chosen_frame = f_on
            # Guide lead contour during plateau/climax with upper-register ghost piano CQT peaks when active
            if (
                cqt_ghost_piano is not None
                and crescendo_plateau_climax_mask[f_on]
                and f_on < cqt_ghost_piano.shape[1]
                and n_bins > 28
            ):
                gp_slice = np.mean(cqt_ghost_piano[:, f_on : min(cqt_ghost_piano.shape[1], f_win_end)], axis=1)
                gp_sieved = harmonic_sieve(gp_slice)
                min_gp_bin = 28 if fold_disabled_keys else 15  # >= MIDI 64 (E4) when fold_disabled_keys
                hi_gp = gp_sieved[min_gp_bin:]
                gp_rel = int(np.argmax(hi_gp))
                gp_val = float(hi_gp[gp_rel])
                if fold_disabled_keys:
                    # Only rescue when a single clear upper-register lead melody (>= MIDI 64) has >= 2.2x dominance
                    other_gp_mask = np.ones(len(hi_gp), dtype=bool)
                    for k_adj in (gp_rel - 1, gp_rel, gp_rel + 1, gp_rel - 12, gp_rel + 12):
                        if 0 <= k_adj < len(hi_gp):
                            other_gp_mask[k_adj] = False
                    sec_gp = float(np.max(hi_gp[other_gp_mask])) if np.any(other_gp_mask) else 0.0
                    if gp_val >= max(1e-5, 0.55 * ghost_p90, 2.2 * float(primary_val)) and sec_gp < 0.65 * gp_val:
                        primary_bin = min_gp_bin + gp_rel
                        primary_val = float(max(primary_val, gp_val))
                elif gp_val >= max(1e-5, 0.45 * ghost_p90):
                    primary_bin = min_gp_bin + gp_rel
                    primary_val = float(max(primary_val, gp_val))
            bin_vec_for_hyst = sieved

        if primary_val <= 1e-8:
            continue

        primary_midi = midi_min + primary_bin
        pitches = [primary_midi]

        # Only allow chords when NOT in an active monophonic banjo picking phrase
        allow_guitar_triads_ext = bool(
            role_name == "guitar" and polyphonic_chords and bool(g_dial_params["allow_triads"])
        )
        if role_name == "guitar":
            eff_max_chord_notes = max(int(max_chord_notes), 3) if allow_guitar_triads_ext else min(int(max_chord_notes), 2)
        else:
            eff_max_chord_notes = int(max_chord_notes)

        if polyphonic_chords and not is_banjo_active and not is_fresh_arpeggio_pluck:
            # Subtract decaying sustain from previous frame so ringing strings don't trigger false chord walls
            ringing_ref = (
                np.maximum(0.55 * prev_sieved_slice, 0.78 * pre_sieved)
                if (not bass_emphasis and pre_sieved is not None)
                else (0.55 * prev_sieved_slice)
            )
            fresh_attack = np.maximum(sieved - ringing_ref, 0.0)
            bin_indices = np.arange(n_bins)
            overtone_diff = bin_indices - primary_bin
            if role_name == "guitar":
                # Keep playable guitar dyad/power-chord intervals (minor 3rd..major 6th, 3..9 semitones)
                # so wide cross-voice/overtone artifacts cannot form painful 1-4 stretch chords.
                valid_mask = (np.abs(overtone_diff) >= 3) & (np.abs(overtone_diff) <= 9)
            else:
                valid_mask = (np.abs(overtone_diff) >= 3) & (~np.isin(overtone_diff, [12, 19, 24, 27, 28]))
            if np.any(valid_mask):
                masked_vals = np.where(valid_mask, fresh_attack, -1.0)
                sec_bin = int(np.argmax(masked_vals))
                sec_val = float(masked_vals[sec_bin])
                # Stricter 0.74 chord threshold on Guitar at dial=5 (scaled by guitar_dial when dial != 5)
                if role_name == "guitar" and g_dial_clamped != DEFAULT_INSTRUMENT_DIAL:
                    chord_thresh = float(g_dial_params["cqt_chord_thresh"])
                else:
                    chord_thresh = 0.68 if max_chord_notes >= 3 else 0.74
                if role_name == "guitar" and (
                    bool(audio_ctx.get("panned_lead_isolated", False))
                    or (solo_bar_mask is not None and f_on < len(solo_bar_mask) and bool(solo_bar_mask[f_on]))
                ):
                    chord_thresh = float(np.clip(chord_thresh * (0.85 / 0.74), 0.72, 0.92))
                if sec_val >= chord_thresh * float(max(fresh_attack[primary_bin], primary_val * 0.70)):
                    sec_midi = midi_min + sec_bin
                    pitches = sorted([primary_midi, sec_midi])

                    is_solo_frame = bool(
                        role_name == "guitar"
                        and (
                            bool(audio_ctx.get("panned_lead_isolated", False))
                            or (solo_bar_mask is not None and f_on < len(solo_bar_mask) and bool(solo_bar_mask[f_on]))
                        )
                    )
                    if eff_max_chord_notes >= 3 and not is_solo_frame:
                        triad_mask = (
                            (np.abs(bin_indices - primary_bin) >= 3)
                            & (np.abs(bin_indices - sec_bin) >= 3)
                            & (np.abs(bin_indices - primary_bin) <= 16)
                            & (~np.isin(bin_indices - primary_bin, [12, 19, 24]))
                        )
                        if np.any(triad_mask):
                            triad_vals = np.where(triad_mask, fresh_attack, -1.0)
                            third_bin = int(np.argmax(triad_vals))
                            third_val = float(triad_vals[third_bin])
                            third_ref = float(max(fresh_attack[primary_bin], primary_val * 0.70))
                            third_thresh = 0.50 if g_dial_clamped <= 5 else 0.44
                            if third_val >= third_thresh * third_ref:
                                third_midi = midi_min + third_bin
                                if len({primary_midi % 12, sec_midi % 12, third_midi % 12}) == 3:
                                    pitches = sorted([primary_midi, sec_midi, third_midi])
                        if len(pitches) == 2:
                            chroma_third = _detect_harmonic_chroma_triad_pitch(
                                sieved,
                                primary_bin,
                                sec_bin,
                                midi_min,
                                guitar_dial=g_dial_clamped,
                            )
                            if chroma_third is not None and len({primary_midi % 12, sec_midi % 12, chroma_third % 12}) == 3:
                                pitches = sorted([primary_midi, sec_midi, chroma_third])

        prev_sieved_slice = sieved
        peak_rms, f_rel = measure_rms_attack_and_release(rms, f_on, f_next)
        rel_offset = int(f_rel - f_on)
        t_rel_sec = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))

        if role_name == "guitar":
            pitches = sorted(set(int(np.clip(int(p), 36, 88)) for p in pitches))[: int(eff_max_chord_notes)]
            if not pitches:
                pitches = [int(np.clip(primary_midi, 36, 88))]

        tick_on_raw = float(np.interp(t_start_sec, beat_times, beat_ticks))
        tick_rel_raw = float(np.interp(t_rel_sec, beat_times, beat_ticks))

        q_tick_on = int(round(tick_on_raw / float(GRID_16TH)) * GRID_16TH)
        hopo_thresh_ev = 160
        raw_dur = max(TAP_GATE_TICKS, int(round(tick_rel_raw - tick_on_raw)))
        # During active banjo picking rolls, prevent background rhythm guitar chords from inflating sustain tails
        if is_banjo_active and (f_next - f_on) <= 10:
            raw_dur = TAP_GATE_TICKS

        plk_r_val = (
            float(pluck_valley_ratio[min(f_on, len(pluck_valley_ratio) - 1)])
            if (pluck_valley_ratio is not None and len(pluck_valley_ratio) > 0)
            else 1.0
        )
        sub_r_val = float(rms[min(f_on, len(rms) - 1)]) if len(rms) > 0 else float(peak_rms)

        # Measure per-event guitar articulation & palm-mute acoustic features
        loc_bpm_ev = 120.0
        if beat_times is not None and len(beat_times) >= 2:
            b_pos = int(np.clip(np.searchsorted(beat_times, t_start_sec, side="right") - 1, 0, len(beat_times) - 2))
            dt_b = float(beat_times[b_pos + 1] - beat_times[b_pos])
            if dt_b > 1e-4:
                loc_bpm_ev = float(np.clip(60.0 / dt_b, 40.0, 300.0))

        has_sharp_flux_ev = False
        fl_pk_ev = global_flux_med
        fl_med_ev = global_flux_med
        loc_cent_hz = 1500.0
        decay_12db_s = 0.250
        env_trough_r = 0.0
        f0_hz_ev = float(librosa.midi_to_hz(int(min(pitches))))
        sixteenth_s_ev = 15.0 / max(40.0, loc_bpm_ev)
        if role_name == "guitar":
            fl_pk_ev, fl_med_ev = _lookup_flux_peak_and_section_median(
                raw_t_start_sec, onset_env_raw, sr, HOP_LENGTH, sec_flux_medians, global_flux_med
            )
            has_sharp_flux_ev = bool(fl_pk_ev >= 1.35 * fl_med_ev)
            if len(spec_centroid_frames) > 0:
                c0 = min(f_on, len(spec_centroid_frames) - 1)
                c1 = min(len(spec_centroid_frames), c0 + 3)
                loc_cent_hz = float(np.mean(spec_centroid_frames[c0:c1]))
            s_on_samp = int(f_on * HOP_LENGTH)
            s_lim_samp = min(len(y_raw), int(f_next * HOP_LENGTH), s_on_samp + int(0.25 * sr))
            if s_lim_samp - s_on_samp >= 256:
                y_sub_seg = y_raw[s_on_samp:s_lim_samp]
                step_h = 128
                n_st = max(1, (len(y_sub_seg) - 256) // step_h + 1)
                st_rms = np.array(
                    [
                        float(np.sqrt(np.mean(y_sub_seg[k_s * step_h : k_s * step_h + 256] ** 2)))
                        for k_s in range(n_st)
                    ],
                    dtype=np.float64,
                )
                pk_k = int(np.argmax(st_rms[: min(len(st_rms), 7)]))
                pk_v = float(st_rms[pk_k])
                if pk_v > 1e-7:
                    below_12db = np.where(st_rms[pk_k + 1 :] <= 0.25118864 * pk_v)[0]
                    if below_12db.size > 0:
                        decay_12db_s = float((int(below_12db[0]) + 1) * step_h) / float(sr)
                    else:
                        decay_12db_s = float(s_lim_samp - s_on_samp) / float(sr)
            if prev_valid_f_on >= 0 and f_on > prev_valid_f_on and prev_valid_peak_rms > 1e-7:
                trough_rms = float(np.min(rms[prev_valid_f_on : min(len(rms), f_on + 1)]))
                env_trough_r = float(trough_rms / max(prev_valid_peak_rms, 1e-7))

        prev_valid_f_on = f_on
        prev_valid_peak_rms = float(peak_rms)

        is_bend_ev = False
        bend_st_ev = 0
        if role_name == "guitar" and (not is_banjo_active) and len(pitches) == 1 and (f_rel - f_on) >= 6:
            b0_cand = int(np.clip(int(pitches[0]) - midi_min, 0, n_bins - 1))
            is_bend_ev, bend_st_ev = _detect_discrete_cqt_string_bend(cqt_mag, b0_cand, f_on, f_rel)
            if is_bend_ev and bend_st_ev >= 1:
                pitches = [int(np.clip(int(pitches[0]) + int(bend_st_ev), 36, 88))]

        pitch_amp_map = {
            int(p_m): float(mag_slice[int(np.clip(int(p_m) - midi_min, 0, n_bins - 1))])
            for p_m in pitches
        }
        dom_b_ev = int(np.clip(int(pitches[0]) - midi_min, 0, n_bins - 1))
        dom_e_ev = float(bin_vec_for_hyst[dom_b_ev]) if 0 <= dom_b_ev < len(bin_vec_for_hyst) else float(primary_val)
        adj_e_ev = max(
            (
                float(bin_vec_for_hyst[b_adj])
                for b_adj in (dom_b_ev - 2, dom_b_ev - 1, dom_b_ev + 1, dom_b_ev + 2)
                if 0 <= b_adj < len(bin_vec_for_hyst)
            ),
            default=0.0,
        )
        pitch_conf_ev = float(dom_e_ev / max(dom_e_ev + adj_e_ev, 1e-12))
        attack_prom_ev = (
            float(fl_pk_ev / max(fl_med_ev, 1e-9))
            if role_name == "guitar"
            else float(peak_rms / max(stem_floor * 2.0, 1e-7))
        )

        fresh_transient_ratio_ev = 2.0
        if (
            role_name == "guitar"
            and not bass_emphasis
            and not is_banjo_active
            and pre_sieved is not None
            and 0 <= primary_bin < len(pre_sieved)
        ):
            fresh_transient_ratio_ev = float(sieved[primary_bin]) / max(float(pre_sieved[primary_bin]), 1e-6)
        raw_events.append(
            {
                "tick": q_tick_on,
                "tick_raw": tick_on_raw,
                "pitches": pitches,
                "raw_dur": raw_dur,
                "rel_offset": rel_offset,
                "strength": primary_val,
                "attack_rms": float(peak_rms),
                "pitch_confidence": pitch_conf_ev,
                "attack_prominence": attack_prom_ev,
                "sub_rms": sub_r_val,
                "pluck_ratio": plk_r_val,
                "is_banjo_or_trill": is_banjo_active,
                "is_periodic_strum": bool(
                    periodic_strum_mask is not None
                    and f_on < len(periodic_strum_mask)
                    and periodic_strum_mask[f_on]
                ),
                "is_backbeat_skank": bool(
                    backbeat_skank_mask is not None
                    and f_on < len(backbeat_skank_mask)
                    and backbeat_skank_mask[f_on]
                ),
                "is_trill": False,
                "is_solo": bool(
                    long_solo_mask is not None and f_on < len(long_solo_mask) and bool(long_solo_mask[f_on])
                ),
                "_in_solo_bar": bool(
                    solo_bar_mask is not None and f_on < len(solo_bar_mask) and bool(solo_bar_mask[f_on])
                ),
                "is_fresh_arpeggio_pluck": bool(is_fresh_arpeggio_pluck),
                "is_pitch_bend": bool(is_bend_ev),
                "bend_semitones": int(bend_st_ev),
                "hopo_threshold_ticks": hopo_thresh_ev,
                "local_bpm": loc_bpm_ev,
                "has_sharp_flux": has_sharp_flux_ev,
                "env_trough_ratio": env_trough_r,
                "f0_hz": f0_hz_ev,
                "decay_12db_sec": decay_12db_s,
                "sixteenth_dur_sec": sixteenth_s_ev,
                "local_centroid_hz": loc_cent_hz,
                "is_palm_mute": False,
                "_cqt_start_sec": raw_t_start_sec,
                "_cqt_end_sec": max(raw_t_start_sec + 0.030, t_rel_sec),
                "_cqt_pitch_amps": pitch_amp_map,
                "_cqt_flux_pk": fl_pk_ev,
                "_cqt_sec_med_flux": fl_med_ev,
                "_cqt_fresh_ratio": fresh_transient_ratio_ev,
                "_sieved_vec": bin_vec_for_hyst.copy(),
            }
        )

        # Scan longer sustained Guitar windows for legato CQT hammer-on/pull-off trills
        trill_notes = []
        if polyphonic_chords and max_chord_notes == 2 and (min(f_rel, f_next) - f_on) >= 8:
            trill_notes = detect_cqt_pitch_trills(
                cqt_mag,
                midi_min,
                f_on,
                min(f_rel, f_next),
                sr,
                beat_times,
                beat_ticks,
                tick_rel_raw=tick_rel_raw,
            )
            if trill_notes:
                raw_events[-1]["pitches"] = [raw_events[-1]["pitches"][-1]]
                raw_events[-1]["raw_dur"] = GRID_16TH
                raw_events[-1]["is_banjo_or_trill"] = True
                raw_events[-1]["is_trill"] = True
                trill_injected_events.extend(trill_notes)

        # Legato Pitch-Shift Sustain Splitter on PART GUITAR (catches >= 1st pitch movements inside sustains >= 0.22s)
        if (
            role_name == "guitar"
            and not bass_emphasis
            and not is_banjo_active
            and not trill_notes
            and (min(f_rel, f_next) - f_on) >= 9
        ):
            next_q_gtr: int | None = None
            if idx + 1 < len(onset_frames):
                if aligned_guitar_times is not None and (idx + 1) < len(aligned_guitar_times):
                    next_t_g = float(aligned_guitar_times[idx + 1])
                else:
                    next_f_g = int(np.clip(onset_frames[idx + 1], 0, num_frames - 1))
                    next_t_g = float(librosa.frames_to_time(next_f_g, sr=sr, hop_length=HOP_LENGTH))
                next_tk_g = float(np.interp(max(FIRST_GEM_MIN_SEC, next_t_g), beat_times, beat_ticks))
                next_q_gtr = int(round(next_tk_g / float(GRID_16TH)) * GRID_16TH)
            gtr_legato_notes = detect_legato_guitar_pitch_shifts(
                cqt_mag=cqt_mag,
                rms_frames=rms,
                midi_min=midi_min,
                f_start=f_on,
                f_rel=f_rel,
                f_next=f_next,
                initial_pitches=pitches,
                q_tick_start=q_tick_on,
                tick_rel_raw=tick_rel_raw,
                sr=sr,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                next_onset_tick=next_q_gtr,
            )
            if gtr_legato_notes:
                first_gl_t = int(gtr_legato_notes[0]["tick"])
                raw_events[-1]["raw_dur"] = max(
                    TAP_GATE_TICKS,
                    min(int(raw_events[-1]["raw_dur"]), (first_gl_t - q_tick_on) - TAP_GATE_TICKS),
                )
                for gl_ev in gtr_legato_notes:
                    gl_ev["local_bpm"] = loc_bpm_ev
                trill_injected_events.extend(gtr_legato_notes)

        # Scan sustained Bass windows (>= 8 CQT frames & >= 480 ticks) for legato fingerstyle slides & walking shifts
        if bass_emphasis and (f_next - f_on) >= 8:
            legato_notes = _ai_ref_legato_shifts(
                cqt_mag=cqt_mag,
                rms_sub=rms,
                midi_min=midi_min,
                n_fund_bins=n_fund_bins,
                f_start=f_on,
                f_end=f_next,
                cur_bin=primary_bin,
                peak_rms=float(peak_rms),
                q_tick_start=q_tick_on,
                tick_rel_raw=tick_rel_raw,
                sr=sr,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                mix_rms=mix_rms,
                mix_floor=mix_floor,
                stem_floor=stem_floor,
                pluck_valley_ratio=pluck_valley_ratio,
            )
            if legato_notes:
                first_leg_t = int(legato_notes[0]["tick"])
                raw_events[-1]["raw_dur"] = max(
                    TAP_GATE_TICKS,
                    min(int(raw_events[-1]["raw_dur"]), (first_leg_t - q_tick_on) - TAP_GATE_TICKS),
                )
                trill_injected_events.extend(legato_notes)

    raw_events.extend(trill_injected_events)

    # Pure-DSP CQT Hygiene Pre-Filter & Palm-Mute Acoustic Evaluation on PART GUITAR (Zero Added Onsets)
    if role_name == "guitar" and raw_events:
        before_hygiene_onsets = len(raw_events)
        cqt_cands: list[dict] = []
        for idx_ev, ev in enumerate(raw_events):
            if ev.get("is_trill", False) or ev.get("is_banjo_or_trill", False) or "_cqt_start_sec" not in ev:
                continue
            p_amps = ev.get("_cqt_pitch_amps", {})
            for p_m in ev["pitches"]:
                cqt_cands.append(
                    {
                        "ev_idx": idx_ev,
                        "start_sec": float(ev["_cqt_start_sec"]),
                        "end_sec": float(ev["_cqt_end_sec"]),
                        "pitch": int(p_m),
                        "amp": float(p_amps.get(int(p_m), ev.get("strength", 1.0))),
                        "onset_flux": float(ev.get("_cqt_flux_pk", global_flux_med)),
                        "section_median_flux": float(ev.get("_cqt_sec_med_flux", global_flux_med)),
                        "is_backbeat_skank": bool(ev.get("is_backbeat_skank", False)),
                        "has_polyphonic_chord": len(ev["pitches"]) >= 2,
                        "fresh_transient_ratio": float(ev.get("_cqt_fresh_ratio", 2.0)),
                    }
                )
        if cqt_cands:
            kept_cands, cqt_h_stats = run_guitar_cqt_hygiene(
                cqt_cands,
                y_vocals=yv_hygiene,
                y_guitar=y_raw,
                guitar_onset_env=onset_env_raw,
                sr=sr,
                hop_length=HOP_LENGTH,
                section_bounds_sec=sec_bounds_sec,
                midi_min=36,
                midi_max=88,
            )
            surviving_by_ev: dict[int, list[int]] = {}
            for kc in kept_cands:
                surviving_by_ev.setdefault(int(kc["ev_idx"]), []).append(int(kc["pitch"]))
            hygiene_events: list[dict] = []
            max_keep_p = (
                3
                if (role_name == "guitar" and polyphonic_chords and bool(g_dial_params["allow_triads"]))
                else int(max_chord_notes)
            )
            for idx_ev, ev in enumerate(raw_events):
                if ev.get("is_trill", False) or ev.get("is_banjo_or_trill", False) or "_cqt_start_sec" not in ev:
                    hygiene_events.append(ev)
                    continue
                kept_p = sorted(set(surviving_by_ev.get(idx_ev, [])))[: max_keep_p]
                if kept_p:
                    ev["pitches"] = kept_p
                    ev["f0_hz"] = float(librosa.midi_to_hz(int(min(kept_p))))
                    hygiene_events.append(ev)
            raw_events = hygiene_events
            print(
                f"  [GuitarHygiene] PART GUITAR (Pure CQT): calibrated_onsets={before_hygiene_onsets}, "
                f"post_hygiene_onsets={len(raw_events)}, "
                f"freq_clamped={freq_clamped_bins + cqt_h_stats['freq_clamped']}, "
                f"harmonic_ghosts_pruned={cqt_h_stats['harmonic_ghosts_pruned']} "
                f"(sim={cqt_h_stats['sim_harmonic_pruned']}, decay={cqt_h_stats['decay_harmonic_pruned']}), "
                f"vocal_bleed_pruned={cqt_h_stats['vocal_bleed_pruned']}",
                flush=True,
            )

        unmuted_c = [
            float(ev.get("local_centroid_hz", 1500.0))
            for ev in raw_events
            if float(ev.get("decay_12db_sec", 0.25)) > 0.100
        ]
        if unmuted_c:
            mean_unmuted_cent = float(np.mean(unmuted_c))
        else:
            all_c = [float(ev.get("local_centroid_hz", 1500.0)) for ev in raw_events]
            mean_unmuted_cent = float(np.percentile(all_c, 65)) if all_c else 1500.0
        for ev in raw_events:
            ev["is_palm_mute"] = evaluate_palm_mute_flag(
                f0_hz=float(ev.get("f0_hz", 220.0)),
                decay_12db_sec=float(ev.get("decay_12db_sec", 0.25)),
                sixteenth_dur_sec=float(ev.get("sixteenth_dur_sec", 0.125)),
                local_centroid_hz=float(ev.get("local_centroid_hz", mean_unmuted_cent)),
                mean_unmuted_centroid_hz=mean_unmuted_cent,
            )

    for ev in raw_events:
        for tmp_k in ("_cqt_start_sec", "_cqt_end_sec", "_cqt_pitch_amps", "_cqt_flux_pk", "_cqt_sec_med_flux", "_cqt_fresh_ratio"):
            ev.pop(tmp_k, None)

    # Dual-Guitar Rhythm vs. Overdub Voice-Continuity Lock (prevents A -> B -> A ping-pong on >= 5st voice jumps)
    if role_name == "guitar" and not bass_emphasis and len(raw_events) >= 3:
        for _pass_vc in range(2):
            for idx_vc in range(1, len(raw_events) - 1):
                ev_cur = raw_events[idx_vc]
                if (
                    ev_cur.get("is_trill", False)
                    or ev_cur.get("is_banjo_or_trill", False)
                    or ev_cur.get("is_legato_shift", False)
                    or ev_cur.get("is_fresh_arpeggio_pluck", False)
                ):
                    continue
                ev_prev = raw_events[idx_vc - 1]
                ev_next = raw_events[idx_vc + 1]
                dt_prev = int(ev_cur["tick"]) - int(ev_prev["tick"])
                dt_next = int(ev_next["tick"]) - int(ev_cur["tick"])
                if not (0 < dt_prev <= 480 and 0 < dt_next <= 480):
                    continue
                p_prev = int(min(ev_prev["pitches"]))
                p_cur = int(min(ev_cur["pitches"]))
                p_next = int(min(ev_next["pitches"]))
                if p_prev != p_next or p_cur == p_prev:
                    continue
                # Only preserve A -> B -> A when dt >= 240 ticks AND 1 <= abs(pitch_B - pitch_A) <= 2 semitones;
                # flatten rapid 8th/16th Guitar 1 / Guitar 2 harmony ping-pongs (2..4+ semitones)
                if 1 <= abs(p_cur - p_prev) <= 2 and dt_prev >= 240 and dt_next >= 240:
                    continue
                s_vec = ev_cur.get("_sieved_vec")
                if s_vec is not None:
                    b_prev = p_prev - midi_min
                    b_cur = p_cur - midi_min
                    if 0 <= b_prev < len(s_vec) and 0 <= b_cur < len(s_vec):
                        req_r = 0.35 if abs(p_cur - p_prev) <= 2 else 0.48
                        if float(s_vec[b_prev]) >= req_r * max(float(s_vec[b_cur]), 1e-12):
                            ev_cur["pitches"] = list(ev_prev["pitches"])

    # Dedicated Trill / Alternating Note Detector (v4.7): tag rapid (<= 160-tick) alternating pitch patterns BEFORE
    # 1-semitone pitch-shimmer hysteresis or sub-beat sustain merging can flatten them!
    raw_events = detect_and_tag_trill_sequences(raw_events, max_dt_ticks=160)

    # CQT 1-Semitone Pitch-Shimmer Hysteresis (Guitar/Keys only; disabled on Bass so 1-semitone bass steps stay distinct):
    if not bass_emphasis:
        prev_single_bin = -1
        prev_single_tick = -999999
        hyst_ratio = 0.82 if ai_mode else 0.78
        for ev in raw_events:
            s_vec = ev.pop("_sieved_vec", None)
            if (
                ev.get("is_trill", False)
                or ev.get("is_banjo_or_trill", False)
                or ev.get("is_legato_shift", False)
            ):
                prev_single_bin = (
                    (int(ev["pitches"][0]) - midi_min)
                    if (ev.get("is_legato_shift", False) and len(ev.get("pitches", [])) == 1)
                    else -1
                )
                prev_single_tick = int(ev["tick"])
                continue
            if len(ev["pitches"]) == 1 and s_vec is not None:
                cur_bin = int(ev["pitches"][0]) - midi_min
                q_t = int(ev["tick"])
                if (
                    prev_single_bin >= 0
                    and 0 < (q_t - prev_single_tick) <= GRID_8TH
                    and abs(cur_bin - prev_single_bin) == 1
                ):
                    prev_e = float(s_vec[prev_single_bin]) if 0 <= prev_single_bin < len(s_vec) else 0.0
                    cur_e = float(s_vec[cur_bin]) if 0 <= cur_bin < len(s_vec) else 0.0
                    if prev_e >= hyst_ratio * max(cur_e, 1e-12):
                        cur_bin = prev_single_bin
                        ev["pitches"] = [midi_min + cur_bin]
                prev_single_bin = cur_bin
                prev_single_tick = q_t
            else:
                prev_single_bin = -1
    else:
        for ev in raw_events:
            ev.pop("_sieved_vec", None)

    raw_events = apply_magnetic_grid_gravity(
        raw_events, is_bass=bass_emphasis, ai_mode=ai_mode, _preserve_legacy_legato=_legacy_ai_bass_ref
    )

    # Symbolic Lead Dominance Routing for PART GUITAR: splice melodic hook notes from piano.wav / other.wav
    if polyphonic_chords and fmin_note is None and not bass_emphasis:
        _sym_stem_dir = os.path.dirname(os.path.abspath(wav_path))
        _sym_df_raw = has_raw_deformer_granular_stems(_sym_stem_dir)
        if suppress_other_rescue or _sym_df_raw:
            cand_other = None
        else:
            cand_other = other_hook_path or banjo_other_path
            if cand_other is None:
                cand_other = os.path.join(_sym_stem_dir, "other.wav")
        cand_piano = blend_piano_path
        if cand_piano is None:
            cand_piano = os.path.join(os.path.dirname(os.path.abspath(wav_path)), "piano.wav")
        hook_candidates, hook_bars = _extract_symbolic_hook_candidates(
            y_raw,
            sr,
            beat_times,
            beat_ticks,
            midi_min,
            midi_max,
            cand_piano,
            cand_other,
            mix_rms,
            mix_floor,
            ai_mode=ai_mode,
            allow_piano_hooks=bool(reclaim_ghost_piano or fold_disabled_keys),
            piano_muted_mask=piano_muted_mask,
        )
        if hook_candidates:
            before_cnt = len(raw_events)
            raw_events = route_lead_dominance(
                raw_events,
                hook_candidates,
                beat_times=beat_times,
                ticks_per_beat=TICKS_PER_BEAT,
                salience_ratio=(1.10 if ai_mode else 1.35),
            )
            # Strip isolated 1-note hook interjections sandwiched tightly inside a steady guitar rhythm chug
            if len(raw_events) >= 3:
                cleaned_routed: list[dict] = [raw_events[0]]
                for idx_h in range(1, len(raw_events) - 1):
                    ev_h = raw_events[idx_h]
                    ev_p = cleaned_routed[-1]
                    ev_n = raw_events[idx_h + 1]
                    if (
                        ev_h.get("is_hook", False)
                        and not ev_p.get("is_hook", False)
                        and not ev_n.get("is_hook", False)
                        and 0 < (int(ev_h["tick"]) - int(ev_p["tick"])) <= 360
                        and 0 < (int(ev_n["tick"]) - int(ev_h["tick"])) <= 360
                        and abs(int(min(ev_p["pitches"])) - int(min(ev_n["pitches"]))) <= 2
                        and abs(int(min(ev_h["pitches"])) - int(min(ev_p["pitches"]))) >= 2
                    ):
                        continue
                    cleaned_routed.append(ev_h)
                cleaned_routed.append(raw_events[-1])
                raw_events = cleaned_routed
            spliced_cnt = max(0, len(raw_events) - before_cnt)
            print(
                f"  [LeadRouter] PART GUITAR: symbolically spliced {spliced_cnt} melodic hook notes "
                f"(150-3200 Hz) across {hook_bars} measures",
                flush=True,
            )

    thinned_events = []
    if raw_events:
        thinned_events.append(raw_events[0])
        consecutive_16ths = 0
        med_sec_per_tick = (
            float(np.median(np.diff(beat_times))) / float(TICKS_PER_BEAT)
            if (beat_times is not None and len(beat_times) >= 2)
            else (0.5 / float(TICKS_PER_BEAT))
        )
        for i in range(1, len(raw_events)):
            ev = raw_events[i]
            prev_ev = thinned_events[-1]
            dt = ev["tick"] - prev_ev["tick"]
            dt_sec = float(dt) * med_sec_per_tick
            is_protected_trill = bool(
                ev.get("is_trill", False)
                or ev.get("is_banjo_or_trill", False)
                or ev.get("is_legato_shift", False)
                or ev.get("is_pitch_bend", False)
            )

            # Sub-Beat Sustain Protection & Kick-Bleed Merger on PART BASS (v4.8):
            # Never merge two consecutive same-pitch bass notes (dt >= 240 ticks) into a single sustain
            # if there is a distinct 250-1200 Hz pluck transient (>= 1.18x local valley) or if dt >= 480 ticks.
            if (
                bass_emphasis
                and not is_protected_trill
                and _ai_ref_merge_sustain(prev_ev, ev, med_sec_per_tick=med_sec_per_tick)
            ):
                merged_end = max(
                    int(prev_ev["tick"]) + int(prev_ev["raw_dur"]),
                    int(ev["tick"]) + int(ev["raw_dur"]),
                )
                prev_ev["raw_dur"] = max(TAP_GATE_TICKS, merged_end - int(prev_ev["tick"]))
                continue

            # Solo Sustain-Continuation Merger: coalesce vibrato / sustain-ripple re-triggers inside solo bars
            if (
                role_name == "guitar"
                and not bass_emphasis
                and not is_protected_trill
                and bool(ev.get("_in_solo_bar", False))
                and bool(prev_ev.get("_in_solo_bar", False))
                and len(ev.get("pitches", [])) == 1
                and len(prev_ev.get("pitches", [])) == 1
                and 0 < dt <= GRID_8TH
                and abs(int(ev["pitches"][0]) - int(prev_ev["pitches"][0])) <= 1
                and float(ev.get("env_trough_ratio", 0.0)) >= 0.58
                and (
                    not bool(ev.get("has_sharp_flux", False))
                    or float(ev.get("attack_rms", 1.0)) < 0.82 * float(prev_ev.get("attack_rms", 1.0))
                )
            ):
                merged_end = max(
                    int(prev_ev["tick"]) + int(prev_ev["raw_dur"]),
                    int(ev["tick"]) + int(ev["raw_dur"]),
                )
                prev_ev["raw_dur"] = max(TAP_GATE_TICKS, merged_end - int(prev_ev["tick"]))
                continue

            if (
                ai_mode
                and (ev["tick"] % GRID_8TH == GRID_16TH)
                and not is_protected_trill
            ):
                if float(ev.get("attack_rms", 1.0)) < 1.25 * float(prev_ev.get("attack_rms", 1.0)):
                    if dt == GRID_16TH:
                        merged_end = max(
                            int(prev_ev["tick"]) + int(prev_ev["raw_dur"]),
                            int(ev["tick"]) + int(ev["raw_dur"]),
                        )
                        prev_ev["raw_dur"] = max(TAP_GATE_TICKS, merged_end - int(prev_ev["tick"]))
                        continue
                    else:
                        ev["tick"] = int(round(ev["tick_raw"] / GRID_8TH) * GRID_8TH)
                        dt = ev["tick"] - prev_ev["tick"]

            if dt == GRID_16TH and not is_protected_trill:
                consecutive_16ths += 1
                min_16th_ratio = 0.26 if ev.get("is_periodic_strum", False) else 0.60
                if (
                    consecutive_16ths >= 2
                    and ev.get("attack_rms", 1.0) < min_16th_ratio * prev_ev.get("attack_rms", 1.0)
                ):
                    consecutive_16ths = 0
                    continue
            else:
                consecutive_16ths = 0
            thinned_events.append(ev)
    raw_events = thinned_events

    by_tick = {}
    for ev in raw_events:
        t = ev["tick"]
        if t not in by_tick:
            by_tick[t] = ev
        else:
            prev_ev = by_tick[t]
            ev_is_lead = (
                ev.get("is_trill", False)
                or ev.get("is_banjo_or_trill", False)
                or ev.get("is_hook", False)
            )
            prev_is_lead = (
                prev_ev.get("is_trill", False)
                or prev_ev.get("is_banjo_or_trill", False)
                or prev_ev.get("is_hook", False)
            )
            if (ev_is_lead and not prev_is_lead) or (
                ev_is_lead == prev_is_lead and ev["strength"] > prev_ev["strength"]
            ):
                if not ev_is_lead:
                    ev["raw_dur"] = max(ev["raw_dur"], prev_ev["raw_dur"])
                ev["rel_offset"] = max(ev["rel_offset"], prev_ev["rel_offset"])
                ev["attack_rms"] = max(ev["attack_rms"], prev_ev["attack_rms"])
                ev["is_banjo_or_trill"] = ev.get("is_banjo_or_trill", False) or prev_ev.get("is_banjo_or_trill", False)
                ev["is_trill"] = ev.get("is_trill", False) or prev_ev.get("is_trill", False)
                by_tick[t] = ev

    min_fg_g = (
        int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
        if len(beat_times) >= 2 and float(beat_times[-1]) > HARD_MIN_FIRST_GEM_SEC
        else 0
    )
    max_tk_g = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    deduped_events = [
        by_tick[t]
        for t in sorted(by_tick.keys())
        if t >= min_fg_g and (max_tk_g <= 0 or t < max_tk_g)
    ]
    deduped_events = detect_and_tag_trill_sequences(deduped_events, max_dt_ticks=160)
    deduped_events = resolve_isolated_16th_pairs(deduped_events, min_first_gem_tick=min_fg_g)
    deduped_events = enforce_riff_consistency(
        deduped_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role=role_name
    )

    if role_name == "guitar" and (not banjo_mode) and arc_info.get("has_macro_arc", False):
        deduped_events, arc_stats = apply_macro_crescendo_subdivision(
            deduped_events,
            arc_info=arc_info,
            cqt_mag=cqt_mag,
            cqt_ghost_piano=cqt_ghost_piano,
            midi_min=midi_min,
            sr=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            rms_frames=rms,
            ticks_per_beat=TICKS_PER_BEAT,
        )
        def _fmt_bar_span(b_list: list[int]) -> str:
            if not b_list:
                return "None"
            b0, b1 = b_list[0], b_list[-1]
            if beat_times is not None and len(beat_times) > b0 * 4:
                t0_s = float(beat_times[b0 * 4])
                t1_s = float(beat_times[min((b1 + 1) * 4, len(beat_times) - 1)])
                m0, s0 = int(t0_s // 60), t0_s % 60.0
                m1, s1 = int(t1_s // 60), t1_s % 60.0
                return f"Bars {b0}-{b1} ({m0}:{s0:04.1f}-{m1}:{s1:04.1f})"
            return f"Bars {b0}-{b1}"

        print(
            f"  [MacroCrescendo] PART GUITAR: Build={_fmt_bar_span(arc_info['build_bars'])} | "
            f"Plateau={_fmt_bar_span(arc_info['plateau_bars'])} | "
            f"Climax={_fmt_bar_span(arc_info['climax_bars'])} -> "
            f"+{arc_stats['added_strums']} subdivided strums, {arc_stats['power_chords']} power chords",
            flush=True,
        )
    elif role_name == "bass":
        bass_arc = macro_arc
        if bass_arc is None and beat_times is not None and len(beat_times) >= 33:
            gtr_path_arc = os.path.join(stem_dir_abs, "guitar.wav")
            drums_path_arc = os.path.join(stem_dir_abs, "drums.wav")
            if os.path.exists(gtr_path_arc):
                yg_arc, _ = librosa.load(gtr_path_arc, sr=sr, mono=True)
                gp_arc_check = ghost_detector_fn(stem_dir_abs) if ghost_detector_fn is not None else {'is_ghost_piano': reclaim_ghost_piano}
                pno_path_arc = os.path.join(stem_dir_abs, "piano.wav")
                if gp_arc_check.get("is_ghost_piano", False) and os.path.exists(pno_path_arc):
                    yp_arc, _ = librosa.load(pno_path_arc, sr=sr, mono=True)
                    min_gp_a = min(len(yg_arc), len(yp_arc))
                    yg_arc[:min_gp_a] = yg_arc[:min_gp_a] + yp_arc[:min_gp_a]
                yd_arc = None
                if os.path.exists(drums_path_arc):
                    yd_arc, _ = librosa.load(drums_path_arc, sr=sr, mono=True)
                bass_arc = detect_macro_crescendo_arc(
                    compute_macro_bar_rms(yg_arc, sr, beat_times, yd_arc), beat_times
                )
        deduped_events, bass_v48_stats = _ai_ref_pocket_subdiv(
            deduped_events,
            arc_info=bass_arc,
            kick_ticks=kick_ticks,
            rms_sub=rms,
            pluck_valley_ratio=pluck_valley_ratio,
            cqt_mag=cqt_mag,
            midi_min=midi_min,
            sr=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            ticks_per_beat=TICKS_PER_BEAT,
        )
        if any(bass_v48_stats.values()):
            print(
                f"  [BassPulse] PART BASS: +{bass_v48_stats['pocket_replucks']} pocket re-plucks, "
                f"+{bass_v48_stats['crescendo_pulses']} plateau/climax pulses, "
                f"{bass_v48_stats['overtone_steps']} harmonic overtone (+7/+12) steps",
                flush=True,
            )

    if beat_times is not None and len(beat_times) >= 2:
        for _ev_b in deduped_events:
            _b_idx = int(np.clip(int(_ev_b.get("tick", 0)) // TICKS_PER_BEAT, 0, len(beat_times) - 2))
            _dt_b = float(beat_times[_b_idx + 1] - beat_times[_b_idx])
            if _dt_b > 1e-4:
                _ev_b["local_bpm"] = float(np.clip(60.0 / _dt_b, 40.0, 300.0))

    return deduped_events


def extract_guitar_cqt_notes(
    wav_path: str,
    midi_min: int = 40,
    midi_max: int = 88,
    delta: float = 0.14,
    wait: int = 3,
    polyphonic_chords: bool = True,
    beat_times: np.ndarray = None,
    beat_ticks: np.ndarray = None,
    bass_emphasis: bool = False,
    blend_piano_path: str | None = None,
    lead_blend_piano: bool = False,
    keys_other_blend_path: str | None = None,
    banjo_other_path: str | None = None,
    banjo_mode: bool = False,
    fmin_note: str | None = None,
    n_bins: int | None = None,
    max_chord_notes: int = 2,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    intensity: str = "standard",
    other_hook_path: str | None = None,
    ai_mode: bool = False,
    reclaim_ghost_piano: bool = False,
    reclaim_thumb_bass: bool = False,
    macro_arc: dict | None = None,
    kick_ticks: list[int] | np.ndarray | None = None,
    ghost_detector_fn: Callable[[str], dict] | None = None,
    acoustic_bleed_detector_fn: Callable[[str], dict] | None = None,
    _legacy_ai_bass_ref: bool = False,
    guitar_merge_other: bool = False,
    fold_disabled_keys: bool = False,
    reclaim_drumless_transients: bool = False,
    piano_dominance_gate: bool = True,
    out_rescued_audio: dict | None = None,
    guitar_dial: int = DEFAULT_INSTRUMENT_DIAL,
    guitar_voice: str = "auto",
    beats_per_bar: int = 4,
    solo_stereo_mode: str | None = None,
    suppress_other_rescue: bool = False,
    _pre_dial_cache: dict | None = None,
) -> list[dict]:
    """
    Extract CQT note events with:
      - Offline Auto-Calibrating Onset Profiler (`auto_calibrate_onsets`)
      - Ghost-Piano Lead Guitar Reclamation (`detect_ghost_piano_bleed`)
      - Long-Horizon Macro-Crescendo & 3-Stage Climax Engine (`detect_macro_crescendo_arc`)
      - Dynamic Measure-by-Measure Lead Dominance Router (`guitar.wav` + `piano.wav` + `other.wav` 150-3200 Hz)
      - Dedicated Sub-Band Bass Fundamental (`f0`) Tracker (`35-280 Hz` onset filter, `-22 ms` lag compensation,
        `E1-D4` sub-harmonic summation `salience[b] = cqt[b] + 0.55*cqt[b+12] + 0.30*cqt[b+19]`)
      - Dual-Band Guitar + Banjo/High-Lead extraction (`600-5000 Hz` rolling AGC pluck tracker)
      - Dedicated Trill / Alternating Note Detector (`detect_and_tag_trill_sequences` + `detect_cqt_pitch_trills`)
    """
    if isinstance(_pre_dial_cache, dict) and "audio_ctx" in _pre_dial_cache:
        audio_ctx = _pre_dial_cache["audio_ctx"]
    else:
        audio_ctx = _prepare_guitar_composite_audio(
            wav_path=wav_path,
            midi_min=midi_min,
            midi_max=midi_max,
            polyphonic_chords=polyphonic_chords,
            bass_emphasis=bass_emphasis,
            beat_times=beat_times,
            blend_piano_path=blend_piano_path,
            keys_other_blend_path=keys_other_blend_path,
            banjo_other_path=banjo_other_path,
            fmin_note=fmin_note,
            n_bins=n_bins,
            mix_wav=mix_wav,
            other_hook_path=other_hook_path,
            reclaim_ghost_piano=reclaim_ghost_piano,
            reclaim_thumb_bass=reclaim_thumb_bass,
            ghost_detector_fn=ghost_detector_fn,
            acoustic_bleed_detector_fn=acoustic_bleed_detector_fn,
            guitar_merge_other=guitar_merge_other,
            fold_disabled_keys=fold_disabled_keys,
            reclaim_drumless_transients=reclaim_drumless_transients,
            piano_dominance_gate=piano_dominance_gate,
            out_rescued_audio=out_rescued_audio,
            guitar_voice=guitar_voice,
            beats_per_bar=beats_per_bar,
            suppress_other_rescue=suppress_other_rescue,
        )
        if isinstance(_pre_dial_cache, dict):
            _pre_dial_cache["audio_ctx"] = audio_ctx
    if audio_ctx is None:
        return []
    onset_ctx = _extract_guitar_cqt_and_onsets(
        audio_ctx=audio_ctx,
        wav_path=wav_path,
        wait=wait,
        polyphonic_chords=polyphonic_chords,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        bass_emphasis=bass_emphasis,
        banjo_other_path=banjo_other_path,
        banjo_mode=banjo_mode,
        fmin_note=fmin_note,
        intensity=intensity,
        ai_mode=ai_mode,
        kick_ticks=kick_ticks,
        _legacy_ai_bass_ref=_legacy_ai_bass_ref,
        guitar_dial=guitar_dial,
        solo_stereo_mode=solo_stereo_mode,
        _pre_dial_cache=_pre_dial_cache,
    )
    return _assemble_and_hygiene_guitar_events(
        audio_ctx=audio_ctx,
        onset_ctx=onset_ctx,
        wav_path=wav_path,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        bass_emphasis=bass_emphasis,
        blend_piano_path=blend_piano_path,
        banjo_other_path=banjo_other_path,
        banjo_mode=banjo_mode,
        fmin_note=fmin_note,
        polyphonic_chords=polyphonic_chords,
        max_chord_notes=max_chord_notes,
        other_hook_path=other_hook_path,
        ai_mode=ai_mode,
        macro_arc=macro_arc,
        kick_ticks=kick_ticks,
        ghost_detector_fn=ghost_detector_fn,
        _legacy_ai_bass_ref=_legacy_ai_bass_ref,
        fold_disabled_keys=fold_disabled_keys,
        suppress_other_rescue=suppress_other_rescue,
    )




def extract_ai_guitar_pocket_anchors(
    bass_wav: str,
    delta: float,
    wait: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    intensity: str = "standard",
    kick_ticks: list[int] | np.ndarray | None = None,
    reclaim_ghost_piano: bool = False,
) -> list[dict]:
    """
    Internal Guitar-only helper for `synthesize_ai_rhythm_pocket` (`ai_mode=True`):
    Extracts steady root/beat anchor timings from `bass.wav` silently so `PART GUITAR`
    preserves 100% bit-for-bit non-regression with `v5.4.1` without depending on `bass_charter`.
    """
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return extract_guitar_cqt_notes(
            wav_path=bass_wav,
            midi_min=28,
            midi_max=62,
            delta=delta,
            wait=wait,
            polyphonic_chords=False,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            bass_emphasis=True,
            mix_wav=mix_wav,
            intensity=intensity,
            ai_mode=True,
            reclaim_ghost_piano=reclaim_ghost_piano,
            kick_ticks=kick_ticks,
            _legacy_ai_bass_ref=True,
        )


def _collapse_weak_same_lane_tail_chatter(
    events: list[dict],
    pre_resolved_lanes: list[list[int]],
    global_bpm: float,
) -> tuple[list[dict], list[list[int]]]:
    """Thin weak (low-RMS) 10+ NPS same-lane 16th-note sustain-tail bursts into crisp 8th-note steps."""
    if len(events) < 3 or len(events) != len(pre_resolved_lanes):
        return events, pre_resolved_lanes

    pos_rms = [float(e.get("attack_rms", 0.0)) for e in events if float(e.get("attack_rms", 0.0)) > 1e-6]
    if not pos_rms:
        return events, pre_resolved_lanes
    med_rms = float(np.median(pos_rms))
    weak_thresh = 0.38 * med_rms

    drop_indices: set[int] = set()
    i = 0
    n = len(events)
    while i < n:
        if len(pre_resolved_lanes[i]) != 1:
            i += 1
            continue
        run = [i]
        lane_run = int(pre_resolved_lanes[i][0])
        j = i + 1
        while j < n:
            if len(pre_resolved_lanes[j]) != 1 or int(pre_resolved_lanes[j][0]) != lane_run:
                break
            if bool(events[j].get("is_trill", False)) or bool(events[j].get("is_banjo_or_trill", False)):
                break
            dt = int(events[j]["tick"]) - int(events[j - 1]["tick"])
            loc_bpm = float(events[j].get("local_bpm", global_bpm))
            dt_ms = (dt / float(TICKS_PER_BEAT)) * (60000.0 / max(loc_bpm, 40.0))
            if not (0 < dt <= GRID_16TH and dt_ms < 100.0):
                break
            run.append(j)
            j += 1
        if len(run) >= 3:
            last_kept = run[0]
            for idx_k in run[1:]:
                is_chord_pickup = (
                    idx_k + 1 < n
                    and len(pre_resolved_lanes[idx_k + 1]) > 1
                    and 0 < (int(events[idx_k + 1]["tick"]) - int(events[idx_k]["tick"])) <= GRID_8TH
                    and int(pre_resolved_lanes[idx_k][0]) == int(pre_resolved_lanes[idx_k + 1][0])
                )
                att_k = float(events[idx_k].get("attack_rms", med_rms))
                if (
                    not is_chord_pickup
                    and (idx_k - last_kept) == 1
                    and att_k < weak_thresh
                ):
                    drop_indices.add(idx_k)
                else:
                    last_kept = idx_k
        i = j

    if not drop_indices:
        return events, pre_resolved_lanes
    kept_events = [ev for idx, ev in enumerate(events) if idx not in drop_indices]
    kept_lanes = [ln for idx, ln in enumerate(pre_resolved_lanes) if idx not in drop_indices]
    return kept_events, kept_lanes


def _clamp_fast_single_note_lane_jumps(
    events: list[dict],
    pre_resolved_lanes: list[list[int]],
    global_bpm: float,
) -> None:
    """Cap fast (<= 120t and < 105 ms) Expert single-note jumps to at most 2 lanes while preserving contour."""
    n = len(events)
    if n < 2 or n != len(pre_resolved_lanes):
        return
    for i_erg in range(1, n):
        if len(pre_resolved_lanes[i_erg]) != 1 or len(pre_resolved_lanes[i_erg - 1]) != 1:
            continue
        if (
            i_erg + 1 < n
            and len(pre_resolved_lanes[i_erg + 1]) > 1
            and 0 < (int(events[i_erg + 1]["tick"]) - int(events[i_erg]["tick"])) <= GRID_8TH
            and pre_resolved_lanes[i_erg][0] == pre_resolved_lanes[i_erg + 1][0]
        ):
            continue
        dt_erg = int(events[i_erg]["tick"]) - int(events[i_erg - 1]["tick"])
        loc_bpm_erg = float(events[i_erg].get("local_bpm", global_bpm))
        dt_ms_erg = (dt_erg / float(TICKS_PER_BEAT)) * (60000.0 / max(loc_bpm_erg, 40.0))
        if not (0 < dt_erg <= GRID_16TH and dt_ms_erg < 105.0):
            continue
        l_prv = int(pre_resolved_lanes[i_erg - 1][0])
        l_cur = int(pre_resolved_lanes[i_erg][0])
        if abs(l_cur - l_prv) < 3:
            continue
        clamped_l = min(4, l_prv + 2) if l_cur > l_prv else max(0, l_prv - 2)
        pre_resolved_lanes[i_erg] = [clamped_l]
        p_list_c = events[i_erg].get("pitches", [])
        if len(p_list_c) != 1:
            continue
        p_anchor = int(p_list_c[0])
        k_eq = i_erg + 1
        while k_eq < n and len(pre_resolved_lanes[k_eq]) == 1:
            p_k = events[k_eq].get("pitches", [])
            if len(p_k) != 1 or int(p_k[0]) != p_anchor:
                break
            if int(events[k_eq]["tick"]) - int(events[k_eq - 1]["tick"]) > 480:
                break
            if (
                k_eq + 1 < n
                and len(pre_resolved_lanes[k_eq + 1]) > 1
                and 0 < (int(events[k_eq + 1]["tick"]) - int(events[k_eq]["tick"])) <= GRID_8TH
                and pre_resolved_lanes[k_eq][0] == pre_resolved_lanes[k_eq + 1][0]
            ):
                break
            if int(pre_resolved_lanes[k_eq][0]) == l_cur:
                pre_resolved_lanes[k_eq] = [clamped_l]
                k_eq += 1
            else:
                break


_SPREAD_124_TRIADS = frozenset({(0, 1, 3), (1, 2, 4)})  # GRB, RBO
_SPREAD_134_TRIADS = frozenset({(0, 2, 3), (1, 3, 4)})  # GYB, RYO
_ALL_SPREAD_TRIADS = _SPREAD_124_TRIADS | _SPREAD_134_TRIADS


def _choose_musical_triad_shape(
    ranked_details: list[dict],
    *,
    pitches: tuple[int, ...],
    base_lanes: list[int],
    prev_triad_info: dict | None,
    t_cur: int,
    progression_window_ticks: int,
    consec_spread_count: int = 0,
    max_cost: float = 3.5,
) -> tuple[tuple[int, int, int] | None, float]:
    """Select an ergonomic RB3 triad shape balancing acoustic spread and progression motion."""
    ergo_cands: list[dict] = []
    for d in ranked_details:
        sh = tuple(int(x) for x in (d.get("shape") or ()))
        bio_c = float(d.get("cost", 999.0))
        if (
            d.get("ergonomic") is True
            and bio_c <= max_cost
            and len(sh) == 3
            and not ({0, 4}.issubset(sh))
        ):
            ergo_cands.append({"shape": (sh[0], sh[1], sh[2]), "cost": bio_c})
    if not ergo_cands:
        return None, 999.0

    uniq_p = sorted(set(int(p) for p in pitches))
    pc_set = frozenset(p % 12 for p in uniq_p)
    root_midi = uniq_p[0]
    top_midi = uniq_p[-1]
    mean_midi = float(sum(uniq_p)) / float(len(uniq_p))
    ds = top_midi - root_midi
    pc_ivs = frozenset((p - root_midi) % 12 for p in uniq_p)
    iv1 = (uniq_p[1] - uniq_p[0]) if len(uniq_p) >= 2 else 4
    iv2 = (uniq_p[2] - uniq_p[1]) if len(uniq_p) >= 3 else 3
    is_wide_base = len(base_lanes) == 2 and (int(base_lanes[-1]) - int(base_lanes[0])) >= 3
    is_extended_or_sus = bool(pc_ivs & {2, 5, 9, 10, 11})
    is_wide_acoustic = (ds >= 9) or is_wide_base or is_extended_or_sus

    in_progression = (
        prev_triad_info is not None
        and 0 < (int(t_cur) - int(prev_triad_info["tick"])) <= int(progression_window_ticks)
    )
    same_harmony = False
    harmony_shifted = False
    prev_shape: tuple[int, int, int] = (-1, -1, -1)
    shift_dir = 0
    c_prev = 2.0
    target_c_step = 0.0
    prev_in_box0 = False
    prev_in_box1 = False

    if in_progression and prev_triad_info is not None:
        prev_shape = tuple(prev_triad_info["shape"])  # type: ignore[assignment]
        prev_pc_set = prev_triad_info["pc_set"]
        prev_root_midi = int(prev_triad_info["root_midi"])
        prev_mean_midi = float(prev_triad_info["mean_midi"])
        same_harmony = (pc_set == prev_pc_set) and abs(root_midi - prev_root_midi) <= 2
        harmony_shifted = (pc_set != prev_pc_set) or abs(root_midi - prev_root_midi) >= 3
        delta_mean = mean_midi - prev_mean_midi
        delta_root = root_midi - prev_root_midi
        if delta_mean > 0.75 or (abs(delta_mean) <= 0.75 and delta_root > 0):
            shift_dir = 1
        elif delta_mean < -0.75 or (abs(delta_mean) <= 0.75 and delta_root < 0):
            shift_dir = -1
        c_prev = sum(prev_shape) / 3.0
        target_c_step = float(np.clip(delta_mean / 4.5, -1.6, 1.6))
        prev_in_box0 = max(prev_shape) <= 3
        prev_in_box1 = min(prev_shape) >= 1

    best_key: tuple[float, float, tuple[int, int, int]] | None = None
    best_shape: tuple[int, int, int] | None = None
    best_bio_cost = 999.0

    for d in ergo_cands:
        shape: tuple[int, int, int] = d["shape"]
        a, b, c = shape
        bio_c = float(d["cost"])
        score = bio_c

        if base_lanes and a == int(base_lanes[0]):
            score -= 0.15
        if is_wide_base and (a, c) == (int(base_lanes[0]), int(base_lanes[-1])):
            score -= 0.25

        if is_wide_acoustic:
            if shape in _SPREAD_124_TRIADS and iv1 <= iv2:
                score -= 0.65
            elif shape in _SPREAD_134_TRIADS and iv1 > iv2:
                score -= 0.90
            elif shape in _ALL_SPREAD_TRIADS:
                score -= 0.45

        if in_progression:
            if same_harmony:
                if shape == prev_shape:
                    score -= 1.25
            elif harmony_shifted:
                if shape == prev_shape:
                    score += 1.45
                c_cand = float(a + b + c) / 3.0
                if shift_dir > 0 and c_cand > c_prev:
                    score -= 0.65
                elif shift_dir < 0 and c_cand < c_prev:
                    score -= 0.65
                elif shift_dir != 0 and (c_cand - c_prev) * float(shift_dir) < 0.0:
                    score += 0.55
                score += 0.65 * abs((c_cand - c_prev) - target_c_step)

                cand_in_box0 = c <= 3
                cand_in_box1 = a >= 1
                if shape != prev_shape and ((prev_in_box0 and cand_in_box0) or (prev_in_box1 and cand_in_box1)):
                    score -= 0.25

        if consec_spread_count >= 2 and shape in _ALL_SPREAD_TRIADS:
            score += 0.85

        k_cmp = (score, bio_c, shape)
        if best_key is None or k_cmp < best_key:
            best_key = k_cmp
            best_shape = shape
            best_bio_cost = bio_c

    return best_shape, best_bio_cost


def _apply_ergonomic_expert_triads(
    events: list[dict],
    pre_resolved_lanes: list[list[int]],
    guitar_phrase_ids: list[int],
    *,
    allow_guitar_triads: bool,
    triad_cooldown_ticks: int,
    triad_beat_mod: int,
    ticks_per_measure: int,
    global_bpm: float,
    med_attack_rms: float,
    guitar_dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> int:
    """
    Phase-2 biomechanically-gated Expert triad promoter:
      - Only promotes genuine 2-lane chords whose acoustic `pitches` hold >= 3 distinct
        pitch classes (excluding R-5-R power-chord octaves, solos, banjo/trills, and
        collapsed pickups/palm-mutes).
      - Evaluates all 7 legal RB3 triads (`LEGAL_GUITAR_BASS_3NOTE_CHORDS`) via
        `fret_keys_qa.evaluate_triad_candidate` against `[prev -> triad -> next]`
        and selects compact or spread triads musically while rejecting ergonomics or cost (`<= 3.5`) failures.
    """
    if (not allow_guitar_triads) or (not events) or len(pre_resolved_lanes) != len(events):
        return 0

    eff_bar_ticks = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))
    eff_mod = max(GRID_4TH, int(triad_beat_mod or eff_bar_ticks))
    is_dial_5_plus = int(guitar_dial) >= 5
    eff_cooldown = min(int(triad_cooldown_ticks), TICKS_HALF) if is_dial_5_plus else int(triad_cooldown_ticks)
    cap_ratio = (0.35 if int(guitar_dial) <= 5 else 0.45) if is_dial_5_plus else 0.20
    total_chords_base = sum(1 for ln in pre_resolved_lanes if len(ln) >= 2)
    max_triads_cap = max(3 if is_dial_5_plus else 2, int(round(cap_ratio * float(total_chords_base))))
    progression_window_ticks = 2 * eff_bar_ticks
    phrase_triad_mem: dict[tuple[int, frozenset[int], int], tuple[int, int, int]] = {}
    prev_triad_info: dict | None = None
    consec_spread_count = 0
    last_triad_tick = -999999
    promoted = 0

    for i, ev in enumerate(events):
        if promoted >= max_triads_cap:
            break
        cur_lanes = pre_resolved_lanes[i]
        if len(cur_lanes) != 2:
            continue
        if ev.get("_collapse_mode") is not None:
            continue
        if ev.get("is_solo", False) or ev.get("_in_solo_bar", False) or ev.get("is_banjo_or_trill", False) or ev.get("is_trill", False):
            continue

        p_sig = tuple(sorted(set(int(p) for p in ev.get("pitches", []))))
        pc_set = frozenset(p % 12 for p in p_sig)
        if len(p_sig) < 3 or len(pc_set) < 3:
            continue

        t_cur = int(ev["tick"])
        loc_bpm = max(40.0, float(ev.get("local_bpm", global_bpm) or global_bpm))
        ms_per_tick = 60000.0 / (float(TPQN) * loc_bpm)
        dt_last_triad_t = t_cur - last_triad_tick
        dt_last_triad_ms = float(dt_last_triad_t) * ms_per_tick
        is_prog_shift = (
            is_dial_5_plus
            and prev_triad_info is not None
            and pc_set != prev_triad_info["pc_set"]
            and dt_last_triad_t >= GRID_4TH
            and dt_last_triad_ms >= 320.0
        )
        if dt_last_triad_t < eff_cooldown and (not is_prog_shift):
            continue

        if is_dial_5_plus:
            if (t_cur % GRID_8TH) != 0:
                continue
        else:
            raw_dur = int(ev.get("raw_dur", TAP_GATE_TICKS))
            is_bar_downbeat = (t_cur % eff_mod) == 0
            is_anticipated_downbeat = (eff_mod >= TICKS_BAR_4_4) and ((t_cur % eff_mod) == (eff_mod - GRID_8TH))
            is_long_sustain_beat = (raw_dur >= TICKS_HALF) and ((t_cur % GRID_4TH) == 0)
            if not (is_bar_downbeat or is_anticipated_downbeat or is_long_sustain_beat):
                continue

        if med_attack_rms > 0.0 and float(ev.get("attack_rms", med_attack_rms)) < 0.72 * med_attack_rms:
            continue

        dt_prev_t = (t_cur - int(events[i - 1]["tick"])) if i > 0 else 999999
        dt_next_t = (int(events[i + 1]["tick"]) - t_cur) if (i + 1 < len(events)) else 999999
        if dt_prev_t < GRID_8TH or dt_next_t < GRID_8TH:
            continue

        dt_prev_ms = float(dt_prev_t) * ms_per_tick if i > 0 else 500.0
        dt_next_ms = float(dt_next_t) * ms_per_tick if (i + 1 < len(events)) else 500.0

        prev_l = pre_resolved_lanes[i - 1] if i > 0 else None
        next_l = pre_resolved_lanes[i + 1] if (i + 1 < len(events)) else None
        prev_is_sust = False
        prev_rel_gap_ms = 120.0
        if i > 0:
            prev_t_i = int(events[i - 1]["tick"])
            prev_dur = int(events[i - 1].get("raw_dur", TAP_GATE_TICKS))
            min_s_loc = get_guitar_sustain_min_ticks(loc_bpm, "GUITAR")
            gap_loc = get_guitar_sustain_gap_ticks(loc_bpm, "EXPERT", "GUITAR")
            eff_avail = min(prev_dur, max(0, (t_cur - prev_t_i) - gap_loc))
            prev_is_sust = eff_avail >= min_s_loc
            prev_end_t = (prev_t_i + eff_avail) if prev_is_sust else (prev_t_i + TAP_GATE_TICKS)
            prev_rel_gap_ms = max(0.0, float(t_cur - prev_end_t) * ms_per_tick)

        pid = guitar_phrase_ids[i] if i < len(guitar_phrase_ids) else 0
        mem_k = (int(pid), pc_set, int(cur_lanes[0]))
        cached_shape = phrase_triad_mem.get(mem_k)

        in_progression = (
            prev_triad_info is not None
            and 0 < (t_cur - int(prev_triad_info["tick"])) <= progression_window_ticks
        )
        harmony_shifted = bool(
            in_progression
            and prev_triad_info is not None
            and (
                pc_set != prev_triad_info["pc_set"]
                or abs(p_sig[0] - int(prev_triad_info["root_midi"])) >= 3
            )
        )

        chosen_shape: tuple[int, int, int] | None = None
        if cached_shape is not None:
            res_c = evaluate_triad_candidate(
                prev_lanes=prev_l,
                next_lanes=next_l,
                dt_prev_ms=dt_prev_ms,
                dt_next_ms=dt_next_ms,
                candidate_triad=cached_shape,
                preferred_root_lane=int(cur_lanes[0]),
                prev_is_sustain=prev_is_sust,
                prev_release_gap_ms=prev_rel_gap_ms,
            )
            if (
                res_c.get("ergonomic")
                and float(res_c.get("cost", 999.0)) <= 3.5
                and (not harmony_shifted or prev_triad_info is None or tuple(cached_shape) != tuple(prev_triad_info["shape"]))
            ):
                chosen_shape = tuple(cached_shape)  # type: ignore[assignment]

        if chosen_shape is None:
            res = evaluate_triad_candidate(
                prev_lanes=prev_l,
                next_lanes=next_l,
                dt_prev_ms=dt_prev_ms,
                dt_next_ms=dt_next_ms,
                candidate_triad=None,
                preferred_root_lane=int(cur_lanes[0]),
                prev_is_sustain=prev_is_sust,
                prev_release_gap_ms=prev_rel_gap_ms,
            )
            chosen_shape, _ = _choose_musical_triad_shape(
                res.get("ranked_details", []),
                pitches=p_sig,
                base_lanes=cur_lanes,
                prev_triad_info=prev_triad_info,
                t_cur=t_cur,
                progression_window_ticks=progression_window_ticks,
                consec_spread_count=consec_spread_count,
                max_cost=3.5,
            )

        if chosen_shape is not None and len(chosen_shape) == 3:
            clean_tri = sanitize_guitar_chord_lanes(list(chosen_shape), is_bass=False)
            if len(clean_tri) == 3:
                tri_tup = (clean_tri[0], clean_tri[1], clean_tri[2])
                pre_resolved_lanes[i] = clean_tri
                phrase_triad_mem.setdefault(mem_k, tri_tup)
                prev_triad_info = {
                    "tick": t_cur,
                    "shape": tri_tup,
                    "pc_set": pc_set,
                    "root_midi": p_sig[0],
                    "mean_midi": float(sum(p_sig)) / float(len(p_sig)),
                }
                consec_spread_count = (consec_spread_count + 1) if tri_tup in _ALL_SPREAD_TRIADS else 0
                last_triad_tick = t_cur
                promoted += 1

    return promoted


def build_guitar_5lane_track(
    events: list[dict],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int,
    ch: int,
    medium_mode: str = "quarter",
    guitar_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    emit_ld_range_shift: bool = False,
    emit_solo_markers: bool = False,
    audio_chroma: np.ndarray | None = None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    tick_to_bpm_fn=None,
    min_first_gem_tick: int = 0,
):
    """
    Build 5-lane PART GUITAR / PART BASS track with upgraded playability:
      - Fast-Chord Cooldown (eliminates back-to-back 16th-note "chord walls" & collapses banjo/trill runs to single notes)
      - Smooth Fret Jump Clamping & 1-semitone hysteresis deadband
      - Old-School Capped HOPO Trips (max 3 consecutive HOPOs before a fresh strum)
    """
    g_dial_clamped = clamp_instrument_dial(guitar_dial)
    g_dial_params = resolve_instrument_dial_params("GUITAR", g_dial_clamped)
    allow_guitar_triads = bool(g_dial_params["allow_triads"])
    triad_cooldown_ticks = int(g_dial_params["triad_cooldown_ticks"])
    triad_beat_mod = int(g_dial_params["triad_beat_mod"])
    min_sustain_ticks, sustain_gap_ticks = get_tempo_sustain_params(global_bpm)
    if events:
        events = detect_and_tag_trill_sequences(events)
    if events and not any("riff_cluster_id" in e for e in events):
        events = enforce_riff_consistency(
            events, beat_times=None, ticks_per_beat=TICKS_PER_BEAT, role="guitar"
        )
    if events:
        dedup_by_tick: dict[int, dict] = {}
        for ev_d in sorted(events, key=lambda x: int(x["tick"])):
            t_d = int(ev_d["tick"])
            p_list_d = [int(p) for p in ev_d.get("pitches", [60])]
            if t_d not in dedup_by_tick:
                dedup_by_tick[t_d] = dict(ev_d, pitches=p_list_d)
            else:
                prev_d = dedup_by_tick[t_d]
                cur_sc = (
                    len(p_list_d),
                    float(ev_d.get("attack_rms", 0.0)),
                    int(ev_d.get("raw_dur", 0)),
                )
                prv_sc = (
                    len(prev_d.get("pitches", [])),
                    float(prev_d.get("attack_rms", 0.0)),
                    int(prev_d.get("raw_dur", 0)),
                )
                if cur_sc > prv_sc:
                    dedup_by_tick[t_d] = dict(ev_d, pitches=p_list_d)
        events = [dedup_by_tick[t_k] for t_k in sorted(dedup_by_tick.keys())]

    # 1. Collapse unconditional 120-tick neighbor chords (v5.3.2), palm-muted chords, 8th pickup strums, and banjo/trills
    collapsed_chord_count = 0
    palm_mute_collapsed_count = 0
    pickup_collapsed_count = 0
    last_kept_chord_tick = -999999
    last_kept_chord_pitches = None
    last_kept_chord_idx: int | None = None

    # Allow callers/tests to pass raw acoustic fields without pre-computed `is_palm_mute`
    unmuted_c_track = [
        float(e["local_centroid_hz"])
        for e in events
        if "local_centroid_hz" in e and float(e.get("decay_12db_sec", 0.25)) > 0.100
    ]
    mean_unmuted_c_track = (
        float(np.mean(unmuted_c_track))
        if unmuted_c_track
        else float(
            np.mean([float(e["mean_unmuted_centroid_hz"]) for e in events if "mean_unmuted_centroid_hz" in e] or [0.0])
        )
    )

    orig_is_chord = [len(e["pitches"]) > 1 for e in events]
    orig_pitches = [list(e["pitches"]) for e in events]

    for i, ev in enumerate(events):
        if not ev.get("is_palm_mute", False) and "local_centroid_hz" in ev and "decay_12db_sec" in ev:
            ref_c = float(ev.get("mean_unmuted_centroid_hz", mean_unmuted_c_track))
            f0_cand = float(ev.get("f0_hz", librosa.midi_to_hz(int(min(ev["pitches"])))))
            loc_b = float(ev.get("local_bpm", global_bpm))
            s16_cand = float(ev.get("sixteenth_dur_sec", 15.0 / max(40.0, loc_b)))
            ev["is_palm_mute"] = evaluate_palm_mute_flag(
                f0_hz=f0_cand,
                decay_12db_sec=float(ev["decay_12db_sec"]),
                sixteenth_dur_sec=s16_cand,
                local_centroid_hz=float(ev["local_centroid_hz"]),
                mean_unmuted_centroid_hz=ref_c,
            )

        if orig_is_chord[i]:
            t_cur = int(ev["tick"])
            dt_prev_chord = t_cur - last_kept_chord_tick
            dt_prev = (t_cur - int(events[i - 1]["tick"])) if i > 0 else 999999
            dt_next = (int(events[i + 1]["tick"]) - t_cur) if (i + 1 < len(events)) else 999999

            is_climax_chord = bool(ev.get("is_climax_chord", False))
            is_banjo_or_trill = bool(ev.get("is_banjo_or_trill", False) or ev.get("is_trill", False))
            is_explicit_pm = bool(ev.get("is_palm_mute", False))

            # Unconditional v5.3.2 120-tick neighbor chord collapse using pre-mutation chord state
            is_fast_16th_transition = (dt_next <= GRID_16TH) or (dt_prev <= GRID_16TH)

            next_is_chord = (i + 1 < len(events)) and orig_is_chord[i + 1]
            next_chord_changes = next_is_chord and (
                sorted(set(orig_pitches[i + 1])) != sorted(set(orig_pitches[i]))
                or int(events[i + 1].get("raw_dur", TAP_GATE_TICKS)) >= min_sustain_ticks
            )
            is_pickup_strum = (
                int(ev.get("raw_dur", TAP_GATE_TICKS)) < min_sustain_ticks
                and next_is_chord
                and next_chord_changes
                and GRID_16TH < dt_next <= GRID_8TH
            )
            is_changing_fast_chord = (
                dt_prev_chord <= GRID_8TH and orig_pitches[i] != last_kept_chord_pitches
            )
            is_protected_skank_dyad = bool(
                ev.get("is_backbeat_skank", False)
                and dt_prev >= GRID_4TH
                and dt_next >= GRID_4TH
            )
            is_rapidly_damped = (
                (not is_protected_skank_dyad)
                and int(ev.get("raw_dur", TAP_GATE_TICKS)) < min_sustain_ticks
                and int(ev.get("rel_offset", 99)) <= 5
            )

            p_low_cur = min(orig_pitches[i])
            p_high_cur = max(orig_pitches[i])
            upper_is_moving_melody = bool(
                p_high_cur > p_low_cur
                and (
                    (
                        i > 0
                        and p_low_cur == min(orig_pitches[i - 1])
                        and p_high_cur != max(orig_pitches[i - 1])
                    )
                    or (
                        i + 1 < len(events)
                        and p_low_cur == min(orig_pitches[i + 1])
                        and p_high_cur != max(orig_pitches[i + 1])
                    )
                )
            )
            collapse_single_pitch = p_high_cur if upper_is_moving_melody else p_low_cur

            if not is_climax_chord and is_banjo_or_trill:
                ev["pitches"] = [p_high_cur]
                collapsed_chord_count += 1
            elif not is_climax_chord and is_explicit_pm:
                ev["pitches"] = [p_low_cur]
                ev["_collapse_mode"] = "palm_mute"
                ev["_active_chord_idx"] = last_kept_chord_idx
                collapsed_chord_count += 1
                palm_mute_collapsed_count += 1
            elif not is_climax_chord and is_fast_16th_transition:
                ev["pitches"] = [collapse_single_pitch]
                if next_is_chord and dt_next <= GRID_16TH and not upper_is_moving_melody:
                    ev["_collapse_mode"] = "pickup"
                    ev["_pickup_target_idx"] = i + 1
                    pickup_collapsed_count += 1
                collapsed_chord_count += 1
            elif not is_climax_chord and is_pickup_strum:
                ev["pitches"] = [collapse_single_pitch]
                if not upper_is_moving_melody:
                    ev["_collapse_mode"] = "pickup"
                    ev["_pickup_target_idx"] = i + 1
                    pickup_collapsed_count += 1
                collapsed_chord_count += 1
            elif not is_climax_chord and (is_changing_fast_chord or is_rapidly_damped):
                ev["pitches"] = [collapse_single_pitch if not is_rapidly_damped else p_low_cur]
                collapsed_chord_count += 1
                if is_rapidly_damped and not upper_is_moving_melody:
                    ev["_collapse_mode"] = "palm_mute"
                    ev["_active_chord_idx"] = last_kept_chord_idx
                    palm_mute_collapsed_count += 1
            else:
                last_kept_chord_tick = t_cur
                last_kept_chord_pitches = list(orig_pitches[i])
                last_kept_chord_idx = i

    # 2. Compute ergonomic hand-position quantiles ([0.18, 0.40, 0.64, 0.85] centers melody on Red/Yellow/Blue)
    all_pitches = [p for ev in events for p in ev["pitches"]]
    q_probs = [0.18, 0.40, 0.64, 0.85]
    global_quantiles = (
        np.quantile(all_pitches, q_probs)
        if all_pitches
        else np.array([45.0, 52.0, 59.0, 66.0])
    )
    global_median_pitch = float(np.median(all_pitches)) if all_pitches else 45.0

    section_pitches = {}
    for ev in events:
        sec_idx = ev["tick"] // SECTION_WINDOW_TICKS
        section_pitches.setdefault(sec_idx, []).extend(ev["pitches"])

    section_quantiles = {}
    narrow_section_maps: dict[int, dict[int, int]] = {}
    for sec_idx, p_list in section_pitches.items():
        if len(p_list) >= 4:
            p10_s, p90_s = float(np.percentile(p_list, 10)), float(np.percentile(p_list, 90))
            uniq_s = sorted(set(int(p) for p in p_list))
            if (p90_s - p10_s) <= 5.0 and 1 <= len(uniq_s) <= 4:
                # Compact 2-to-3 lane window anchored on this section's global pitch rank
                # (prevents stretching a narrow <= 5st pedal/riff across all 5 lanes G..O!)
                sec_med_p = float(np.median(p_list))
                anchor_l = int(np.clip(np.searchsorted(global_quantiles, sec_med_p, side="right"), 1, 3))
                win_w = min(3, max(1, len(uniq_s)))
                lo_l = max(0, min(4 - (win_w - 1), anchor_l - (win_w // 2)))
                if len(uniq_s) == 1:
                    narrow_section_maps[sec_idx] = {uniq_s[0]: anchor_l}
                else:
                    p_lo_u, p_hi_u = uniq_s[0], uniq_s[-1]
                    narrow_section_maps[sec_idx] = {
                        p_u: int(np.clip(round(lo_l + (win_w - 1) * float(p_u - p_lo_u) / max(1.0, float(p_hi_u - p_lo_u))), 0, 4))
                        for p_u in uniq_s
                    }
                section_quantiles[sec_idx] = global_quantiles
            else:
                section_quantiles[sec_idx] = np.quantile(p_list, q_probs)
        else:
            section_quantiles[sec_idx] = global_quantiles

    # Guitar 4-Measure (`SECTION_WINDOW_TICKS`) / `> 1.0 s` Bounded Phrase Memory
    ignore_gap_flags = [False] * len(events)
    guitar_phrase_ids = [0] * len(events)

    if events:
        gtr_ignore_gap_ticks = max(
            GRID_4TH,
            int(round(1.0 * (max(40.0, float(global_bpm)) / 60.0) * float(TICKS_PER_BEAT))),
        )
        cur_g_pid = 0
        guitar_phrase_ids[0] = 0
        for idx_g in range(1, len(events)):
            prev_t = int(events[idx_g - 1]["tick"])
            prev_rel_t = prev_t + max(
                TAP_GATE_TICKS, int(events[idx_g - 1].get("raw_dur", TAP_GATE_TICKS))
            )
            cur_t = int(events[idx_g]["tick"])
            has_1s_rest_gap = (cur_t - prev_rel_t) > gtr_ignore_gap_ticks
            crossed_4bar_window = (cur_t // SECTION_WINDOW_TICKS) != (prev_t // SECTION_WINDOW_TICKS)
            if has_1s_rest_gap or crossed_4bar_window:
                cur_g_pid += 1
                if has_1s_rest_gap:
                    ignore_gap_flags[idx_g] = True
            guitar_phrase_ids[idx_g] = cur_g_pid

    def pitch_to_section_lane(midi_p: int, sec_idx: int) -> int:
        if sec_idx in narrow_section_maps:
            nm = narrow_section_maps[sec_idx]
            if int(midi_p) in nm:
                return nm[int(midi_p)]
            closest_k = min(nm.keys(), key=lambda k_p: abs(k_p - int(midi_p)))
            return nm[closest_k]
        q_edges = section_quantiles.get(sec_idx, global_quantiles)
        return int(np.clip(np.searchsorted(q_edges, midi_p, side="right"), 0, 4))

    def get_lane_prior_fn(midi_p, tick, ev_idx: int | None = None):
        return pitch_to_section_lane(midi_p, tick // SECTION_WINDOW_TICKS)

    # Apply Beat-Normalized Viterbi Ergonomics (v5.7.0)
    n_events = len(events)
    if n_events > 0:
        dp = np.full((n_events, 5), np.inf)
        ptr = np.zeros((n_events, 5), dtype=int)
        alpha_beat = 0.85
        wrap_beat = 1.85
        epsilon = 60.0

        for s in range(5):
            pitches = events[0]["pitches"]
            if len(pitches) == 1:
                dp[0, s] = abs(s - get_lane_prior_fn(pitches[0], events[0]["tick"], 0))
            else:
                p_low = min(pitches)
                p_high = max(pitches)
                span = 1 if (p_high - p_low) <= 5 else (2 if (p_high - p_low) <= 9 else 3)
                if s + span <= 4:
                    dp[0, s] = abs(s - get_lane_prior_fn(p_low, events[0]["tick"], 0))

        for t in range(1, n_events):
            dt = events[t]["tick"] - events[t-1]["tick"]
            dt_beats = max(float(dt), epsilon) / float(TICKS_PER_BEAT)
            is_ignore_gap = ignore_gap_flags[t]
            
            pitches = events[t]["pitches"]
            prev_pitches = events[t-1]["pitches"]
            
            is_single = len(pitches) == 1
            prev_is_single = len(prev_pitches) == 1
            
            if is_single:
                p_t = pitches[0]
                span_t = 0
                prior_s = get_lane_prior_fn(p_t, events[t]["tick"], t)
            else:
                p_low = min(pitches)
                p_high = max(pitches)
                p_t = p_low
                span_t = 1 if (p_high - p_low) <= 5 else (2 if (p_high - p_low) <= 9 else 3)
                prior_s = get_lane_prior_fn(p_low, events[t]["tick"], t)
                
            if prev_is_single:
                p_prev = prev_pitches[0]
            else:
                p_prev = min(prev_pitches)
                
            dp_pitch = p_t - p_prev
            local_span = abs(p_t - p_prev)
            is_trill_step = (
                bool(events[t].get("is_trill", False))
                and bool(events[t - 1].get("is_trill", False))
                and is_single
                and prev_is_single
                and dt <= GRID_8TH
                and 1 <= local_span <= 4
            )
            
            for s in range(5):
                if s + span_t > 4:
                    continue
                    
                unary_cost = 0.25 * abs(s - prior_s) if is_trill_step else abs(s - prior_s)
                
                for prev_s in range(5):
                    if dp[t-1, prev_s] == np.inf:
                        continue
                        
                    dist_scale = 0.25 if is_ignore_gap else 1.0
                    trans_cost = (dist_scale * alpha_beat) * ((s - prev_s) ** 2) / dt_beats
                    is_clean_wrap = (
                        local_span <= 5
                        and (
                            (dp_pitch > 0 and prev_s == 4 and s in (1, 2))
                            or (dp_pitch < 0 and prev_s == 0 and s in (2, 3))
                        )
                    )
                    
                    if is_ignore_gap:
                        if dp_pitch != 0 and is_single and prev_is_single and s == prev_s:
                            trans_cost += 1e6
                    elif is_trill_step:
                        target_step = 1 if dp_pitch > 0 else -1
                        if (s - prev_s) == target_step:
                            trans_cost = 0.0
                        else:
                            trans_cost += 800.0
                    elif dp_pitch == 0:
                        if s == prev_s:
                            trans_cost = 0.0
                        else:
                            trans_cost += 1000.0
                    elif dp_pitch > 0:
                        if s <= prev_s:
                            if prev_s == 4 and s in [1, 2] and local_span <= 5:
                                trans_cost = wrap_beat * float(abs(s - prev_s)) / max(dt_beats, 0.25)
                            else:
                                trans_cost += 50.0 
                                if s == prev_s:
                                    trans_cost += 500.0
                    elif dp_pitch < 0:
                        if s >= prev_s:
                            if prev_s == 0 and s in [2, 3] and local_span <= 5:
                                trans_cost = wrap_beat * float(abs(s - prev_s)) / max(dt_beats, 0.25)
                            else:
                                trans_cost += 50.0
                                if s == prev_s:
                                    trans_cost += 500.0

                    if not is_ignore_gap and not is_trill_step and not is_clean_wrap and dp_pitch != 0:
                        if local_span <= 3 and abs(s - prev_s) > 1:
                            trans_cost += 200.0
                        elif local_span <= 7 and abs(s - prev_s) >= 3:
                            trans_cost += 120.0

                    cost = dp[t-1, prev_s] + unary_cost + trans_cost
                    if cost < dp[t, s]:
                        dp[t, s] = cost
                        ptr[t, s] = prev_s

        best_last_s = int(np.argmin(dp[n_events-1]))
        path = []
        curr_s = best_last_s
        for t in range(n_events-1, -1, -1):
            path.append(curr_s)
            curr_s = ptr[t, curr_s]
        path.reverse()
        viterbi_lanes = path

        # Lock Viterbi 5-fret lanes across repeating 1-bar/2-bar riff clusters from enforce_riff_consistency
        cluster_slot_lanes = {}
        is_locked_mask = [False] * len(events)
        for idx_e, ev in enumerate(events):
            if (
                ev.get("is_trill", False)
                or ev.get("is_overtone_step", False)
                or ev.get("is_turnaround_exempt", False)
            ):
                continue
            c_id = ev.get("riff_cluster_id")
            r_slot = ev.get("riff_slot")
            if c_id is not None and r_slot is not None and len(ev["pitches"]) == 1:
                key = (int(c_id), int(r_slot))
                if key not in cluster_slot_lanes:
                    cluster_slot_lanes[key] = int(viterbi_lanes[idx_e])
                viterbi_lanes[idx_e] = cluster_slot_lanes[key]
                is_locked_mask[idx_e] = True
            elif ev.get("locked_lane") is not None and len(ev["pitches"]) == 1:
                viterbi_lanes[idx_e] = int(ev["locked_lane"])
                is_locked_mask[idx_e] = True

        # Enforce 4-measure (`SECTION_WINDOW_TICKS`) / `> 1.0 s` bounded phrase pitch memory
        # while never pinning two consecutive different single-note pitches onto the same fret lane.
        if events:
            phrase_pitch_mem: dict[tuple[int, int], int] = {}
            phrase_lane_owner: dict[tuple[int, int], int] = {}
            for idx_e, ev in enumerate(events):
                if is_locked_mask[idx_e] and len(ev["pitches"]) == 1:
                    pid = guitar_phrase_ids[idx_e]
                    pv = int(ev["pitches"][0])
                    ln = int(viterbi_lanes[idx_e])
                    phrase_pitch_mem.setdefault((pid, pv), ln)
                    phrase_lane_owner.setdefault((pid, ln), pv)

            for idx_e, ev in enumerate(events):
                if ev.get("is_trill", False) or len(ev["pitches"]) != 1 or is_locked_mask[idx_e]:
                    continue
                pid = guitar_phrase_ids[idx_e]
                pv = int(ev["pitches"][0])
                key_pp = (pid, pv)
                orig_vit_l = int(viterbi_lanes[idx_e])
                if key_pp in phrase_pitch_mem:
                    cand_l = phrase_pitch_mem[key_pp]
                else:
                    cand_l = orig_vit_l
                    owner_p = phrase_lane_owner.get((pid, cand_l))
                    if owner_p is not None and owner_p != pv and abs(pv - owner_p) <= 4:
                        step_dir = 1 if pv > owner_p else -1
                        alt_l = int(np.clip(cand_l + step_dir, 0, 4))
                        if alt_l in (1, 2, 3) and phrase_lane_owner.get((pid, alt_l)) is None:
                            cand_l = alt_l
                    phrase_pitch_mem[key_pp] = cand_l
                    phrase_lane_owner.setdefault((pid, cand_l), pv)

                if idx_e > 0 and len(events[idx_e - 1]["pitches"]) == 1:
                    prev_pv = int(events[idx_e - 1]["pitches"][0])
                    prev_ln = int(viterbi_lanes[idx_e - 1])
                    dt_pm = int(events[idx_e]["tick"]) - int(events[idx_e - 1]["tick"])
                    dp_pm = pv - prev_pv
                    if key_pp in phrase_pitch_mem and 0 < dt_pm <= 480 and dp_pm != 0:
                        is_inv_dir = (
                            (dp_pm > 0 and cand_l < prev_ln and not (prev_ln == 4 and cand_l in (1, 2) and abs(dp_pm) <= 5))
                            or (dp_pm < 0 and cand_l > prev_ln and not (prev_ln == 0 and cand_l in (2, 3) and abs(dp_pm) <= 5))
                        )
                        is_tight_jump = (
                            (
                                (abs(dp_pm) <= 3 and abs(cand_l - prev_ln) > 1)
                                or (abs(dp_pm) <= 7 and abs(cand_l - prev_ln) >= 3)
                            )
                            and not (
                                (dp_pm > 0 and prev_ln == 4 and cand_l in (1, 2))
                                or (dp_pm < 0 and prev_ln == 0 and cand_l in (2, 3))
                            )
                        )
                        if is_inv_dir or is_tight_jump:
                            cand_l = orig_vit_l
                            phrase_pitch_mem[key_pp] = cand_l
                    if prev_pv != pv and cand_l == prev_ln:
                        if orig_vit_l != prev_ln:
                            cand_l = orig_vit_l
                        elif pv > prev_pv:
                            cand_l = (prev_ln + 1) if prev_ln < 4 else 1
                        else:
                            cand_l = (prev_ln - 1) if prev_ln > 0 else 3
                viterbi_lanes[idx_e] = cand_l
    else:
        viterbi_lanes = []

    # Pre-resolve base 1-note / 2-note 5-fret lanes first for clean neighbor lookahead
    pre_resolved_lanes: list[list[int]] = []
    phrase_chord_mem: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    med_attack_rms = (
        float(np.median([float(e.get("attack_rms", 0.5)) for e in events]))
        if events
        else 0.5
    )
    for i, note in enumerate(events):
        t_cur = int(note["tick"])
        dt_prev_ev = (t_cur - int(events[i - 1]["tick"])) if i > 0 else 999999
        pitches = note["pitches"]
        s_lane = int(viterbi_lanes[i]) if i < len(viterbi_lanes) else 0
        if len(pitches) == 1:
            pre_resolved_lanes.append([s_lane])
        else:
            p_sig = tuple(sorted(set(int(p) for p in pitches)))
            pid = guitar_phrase_ids[i]
            mem_key = (pid, p_sig)
            if mem_key in phrase_chord_mem and dt_prev_ev > GRID_16TH:
                c_lanes = sanitize_guitar_chord_lanes(phrase_chord_mem[mem_key], is_bass=False)
            else:
                c_lanes = sanitize_guitar_chord_lanes(
                    select_rb3_chord_shape(
                        pitches,
                        root_prior_lane=s_lane,
                        dt_from_prev=dt_prev_ev,
                        allow_triads=False,
                    ),
                    is_bass=False,
                )
                if dt_prev_ev > GRID_16TH:
                    phrase_chord_mem[mem_key] = list(c_lanes)
            pre_resolved_lanes.append(c_lanes)

    eff_triad_mod = (
        max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))
        if g_dial_clamped <= 7
        else max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE) // 2)
    )
    _apply_ergonomic_expert_triads(
        events,
        pre_resolved_lanes,
        guitar_phrase_ids,
        allow_guitar_triads=allow_guitar_triads,
        triad_cooldown_ticks=triad_cooldown_ticks,
        triad_beat_mod=eff_triad_mod,
        ticks_per_measure=int(ticks_per_measure or TICKS_PER_MEASURE),
        global_bpm=global_bpm,
        med_attack_rms=med_attack_rms,
        guitar_dial=g_dial_clamped,
    )

    # Snap collapsed palm-mute and pick-up single notes onto the lowest fret (`lanes[0]`) of their active or upcoming target chord
    for i, note in enumerate(events):
        c_mode = note.pop("_collapse_mode", None)
        act_idx = note.pop("_active_chord_idx", None)
        pck_idx = note.pop("_pickup_target_idx", None)
        if c_mode is None or len(pre_resolved_lanes[i]) != 1:
            continue
        target_chord_lanes: list[int] | None = None
        if c_mode == "pickup":
            for k_c in range(pck_idx if pck_idx is not None else (i + 1), min(len(events), i + 4)):
                if len(pre_resolved_lanes[k_c]) > 1 and (int(events[k_c]["tick"]) - int(note["tick"])) <= GRID_4TH:
                    target_chord_lanes = pre_resolved_lanes[k_c]
                    break
        elif c_mode == "palm_mute":
            if (
                act_idx is not None
                and 0 <= act_idx < len(pre_resolved_lanes)
                and len(pre_resolved_lanes[act_idx]) > 1
                and (int(note["tick"]) - int(events[act_idx]["tick"])) <= SECTION_WINDOW_TICKS
            ):
                target_chord_lanes = pre_resolved_lanes[act_idx]
            else:
                best_dist = SECTION_WINDOW_TICKS + 1
                t_i = int(note["tick"])
                for k_c in range(len(events)):
                    if len(pre_resolved_lanes[k_c]) > 1:
                        d_c = abs(int(events[k_c]["tick"]) - t_i)
                        if d_c <= SECTION_WINDOW_TICKS and d_c < best_dist:
                            best_dist = d_c
                            target_chord_lanes = pre_resolved_lanes[k_c]
                if target_chord_lanes is None and len(orig_pitches[i]) > 1:
                    target_chord_lanes = select_rb3_chord_shape(
                        orig_pitches[i],
                        root_prior_lane=int(pre_resolved_lanes[i][0]),
                        dt_from_prev=GRID_4TH,
                        allow_triads=False,
                    )
        if target_chord_lanes:
            pre_resolved_lanes[i] = [int(target_chord_lanes[0])]

    # Part 3.1: Destination-Root Chord Pickup Notes (`palm_mute_and_pickup_to_single_root`):
    # When an 8th or 16th-note pickup (dt <= 240) immediately precedes a chord change to a
    # different chord voicing (next_lanes != cur_lanes), align/collapse pickup to [next_lanes[0]].
    pm_pickup_rule = bool(EXPERT_CHARTING_RULES["GUITAR"].get("palm_mute_and_pickup_to_single_root", True))
    if pm_pickup_rule:
        for i in range(len(events) - 1):
            dt_next_ev = int(events[i + 1]["tick"]) - int(events[i]["tick"])
            if 0 < dt_next_ev <= GRID_8TH and len(pre_resolved_lanes[i + 1]) > 1:
                if len(pre_resolved_lanes[i]) > 1 and pre_resolved_lanes[i + 1] != pre_resolved_lanes[i]:
                    pre_resolved_lanes[i] = [int(pre_resolved_lanes[i + 1][0])]
                    collapsed_chord_count += 1
                    pickup_collapsed_count += 1
                elif (
                    len(pre_resolved_lanes[i]) == 1
                    and (int(events[i]["tick"]) % GRID_4TH != 0)
                    and ("locked_lane" not in events[i])
                    and (not is_locked_mask[i])
                ):
                    pre_resolved_lanes[i] = [int(pre_resolved_lanes[i + 1][0])]

    # Sanitize every pre-resolved chord slice against `forbid_go_3note_chords` and preserve pre-collapse pitches
    for idx_orig, ev_orig in enumerate(events):
        if idx_orig < len(orig_pitches):
            ev_orig.setdefault("_orig_pitches", list(orig_pitches[idx_orig]))
    pre_resolved_lanes = [
        sanitize_guitar_chord_lanes(ln_list, is_bass=False)
        for ln_list in pre_resolved_lanes
    ]

    # Discrete pitch bends (`pitch_bend_leading_16th`): leading 16th note 1 fret lower + Forced HOPO
    events, pre_resolved_lanes = apply_discrete_pitch_bend_leading_16ths(
        events, pre_resolved_lanes, min_first_gem_tick=min_first_gem_tick
    )

    # Strict Melodic Pitch-Step Differentiation on Expert single-note sequences:
    # Whenever two consecutive single notes within `dt <= 480` ticks have a genuine whole-step or larger
    # pitch change (`abs(pitch_curr - pitch_prev) >= 2` semitones, `(pitch_curr - pitch_prev) % 12 != 0`),
    # step the lane by `+1` or `-1` so distinct melodic steps do not map to the identical fret, while keeping
    # 1-semitone CQT shimmer/delay jitter anchored on the same fret.
    if len(events) >= 2:
        for i_step in range(1, len(events)):
            if len(pre_resolved_lanes[i_step]) != 1 or len(pre_resolved_lanes[i_step - 1]) != 1:
                continue
            # Preserve destination-root chord pickup alignment when i_step immediately precedes a chord
            if (
                i_step + 1 < len(events)
                and len(pre_resolved_lanes[i_step + 1]) > 1
                and 0 < (int(events[i_step + 1]["tick"]) - int(events[i_step]["tick"])) <= GRID_8TH
                and pre_resolved_lanes[i_step][0] == pre_resolved_lanes[i_step + 1][0]
            ):
                continue
            dt_step = int(events[i_step]["tick"]) - int(events[i_step - 1]["tick"])
            if not (0 < dt_step <= 480):
                continue
            p_list_cur = events[i_step].get("pitches", [])
            p_list_prv = events[i_step - 1].get("pitches", [])
            if len(p_list_cur) != 1 or len(p_list_prv) != 1:
                continue
            p_cur_s = int(p_list_cur[0])
            p_prv_s = int(p_list_prv[0])
            if abs(p_cur_s - p_prv_s) >= 2 and ((p_cur_s - p_prv_s) % 12) != 0:
                l_prv_s = int(pre_resolved_lanes[i_step - 1][0])
                l_cur_s = int(pre_resolved_lanes[i_step][0])
                if l_cur_s == l_prv_s:
                    if p_cur_s > p_prv_s:
                        new_l_s = (l_prv_s + 1) if l_prv_s < 4 else 1
                    else:
                        new_l_s = (l_prv_s - 1) if l_prv_s > 0 else 3
                    pre_resolved_lanes[i_step] = [new_l_s]
                    # Propagate across contiguous repeated-pitch single notes so same-pitch lane lock holds
                    k_eq = i_step + 1
                    while k_eq < len(events):
                        if len(pre_resolved_lanes[k_eq]) != 1:
                            break
                        p_k = events[k_eq].get("pitches", [])
                        if len(p_k) != 1 or int(p_k[0]) != p_cur_s:
                            break
                        if int(events[k_eq]["tick"]) - int(events[k_eq - 1]["tick"]) > 480:
                            break
                        if (
                            k_eq + 1 < len(events)
                            and len(pre_resolved_lanes[k_eq + 1]) > 1
                            and 0 < (int(events[k_eq + 1]["tick"]) - int(events[k_eq]["tick"])) <= GRID_8TH
                            and pre_resolved_lanes[k_eq][0] == pre_resolved_lanes[k_eq + 1][0]
                        ):
                            break
                        if int(pre_resolved_lanes[k_eq][0]) == l_cur_s:
                            pre_resolved_lanes[k_eq] = [new_l_s]
                            k_eq += 1
                        else:
                            break

    events, pre_resolved_lanes = _collapse_weak_same_lane_tail_chatter(
        events, pre_resolved_lanes, global_bpm=global_bpm
    )
    _clamp_fast_single_note_lane_jumps(
        events, pre_resolved_lanes, global_bpm=global_bpm
    )

    note_events = []
    resolved_events = []
    single_note_count = 0
    chord_count = 0
    playable_gem_count = 0
    sustain_event_count = 0
    sustain_note_count = 0
    hopo_count = 0
    force_strum_count = 0
    triplet_160_clamped_count = 0

    prev_tick = 0
    prev_lanes = []
    prev_sharp_flux = False
    prev_palm_mute = False
    prev_attack_rms = 1.0
    prev_was_hopo = False
    consec_hopos = 0
    MAX_CONSECUTIVE_HOPOS = 3

    bar_t_g = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))

    def _eff_gtr_bpm(t_q: int, fallback_b: float) -> float:
        if tick_to_bpm_fn is not None:
            try:
                return float(tick_to_bpm_fn(int(t_q)))
            except Exception:
                return float(fallback_b)
        return float(fallback_b)

    def _eff_gtr_gap_bpm(t_q: int, dt_nxt: int | None, fallback_b: float) -> float:
        b0 = _eff_gtr_bpm(t_q, fallback_b)
        if dt_nxt is not None and tick_to_bpm_fn is not None:
            b1 = _eff_gtr_bpm(max(t_q, t_q + int(dt_nxt) - GRID_16TH), fallback_b)
            return max(b0, b1)
        if dt_nxt is not None:
            return float(fallback_b)
        return b0

    for i, note in enumerate(events):
        t_cur = int(note["tick"])
        dur = int(note.get("raw_dur", TAP_GATE_TICKS))
        loc_bpm = _eff_gtr_bpm(t_cur, float(note.get("local_bpm", global_bpm)))
        dt_to_next = (int(events[i + 1]["tick"]) - t_cur) if (i + 1 < len(events)) else None
        gap_bpm = _eff_gtr_gap_bpm(t_cur, dt_to_next, loc_bpm)
        if dt_to_next is not None and (i + 1 < len(events)):
            gap_bpm = max(gap_bpm, float(events[i + 1].get("local_bpm", loc_bpm)))

        # Restored v5.3.2 sustain eligibility + 75ms-floored CAT sustain gaps + <= 120-tick unsustained clamp
        final_L, is_sustain, was_trip160 = compute_cat_sustain_duration(
            raw_dur=dur,
            dt_to_next=dt_to_next,
            local_bpm=gap_bpm,
            difficulty="Expert",
        )
        if was_trip160:
            triplet_160_clamped_count += 1

        lanes = list(pre_resolved_lanes[i])
        if len(lanes) == 1:
            single_note_count += 1
        else:
            chord_count += 1
        playable_gem_count += len(lanes)

        if is_sustain:
            sustain_event_count += 1
            sustain_note_count += len(lanes)

        # Restored v5.3.2 explicit HOPO (MIDI 101) emission + surgical Guitar-only Force Strum (MIDI 102)
        is_hopo = False
        is_force_strum = False
        hopo_thresh = int(note.get("hopo_threshold_ticks", 160))
        cur_sharp_flux = bool(note.get("has_sharp_flux", False))
        cur_palm_mute = bool(note.get("is_palm_mute", False))
        cur_env_trough = float(note.get("env_trough_ratio", 0.0))
        cur_attack_rms = float(note.get("attack_rms", 1.0))
        force_bend_hopo = bool(note.get("_force_bend_hopo", False))

        if i > 0:
            dt = t_cur - prev_tick
            is_chord = len(lanes) > 1 or len(prev_lanes) > 1
            same_lane = lanes == prev_lanes
            attack_ratio = cur_attack_rms / max(prev_attack_rms, 1e-6)
            dp_semitones = int(min(note["pitches"])) - int(min(events[i - 1]["pitches"]))
            is_trill_note = bool(note.get("is_trill", False) and events[i - 1].get("is_trill", False))
            is_trill_or_banjo = bool(note.get("is_banjo_or_trill", False) or is_trill_note)
            is_climax_strum = bool(
                note.get("is_climax_strum", False)
                or note.get("is_bass_crescendo_pulse", False)
                or note.get("is_pocket_repluck", False)
            )

            if force_bend_hopo and not is_chord and not same_lane and dt > 0:
                is_hopo = True
                consec_hopos += 1
                note_events.append(
                    NoteEvent(
                        t=t_cur,
                        n=PITCH_FORCE_HOPO,
                        L=final_L,
                        v=NOTE_VELOCITY,
                        tk=tk,
                        ch=ch,
                    )
                )
                hopo_count += 1
            elif is_chord or same_lane or dt <= 0 or dt > GRID_8TH:
                is_hopo = False
                consec_hopos = 0
            elif dt <= hopo_thresh:
                dt_ms_cur = (dt / float(TICKS_PER_BEAT)) * (60000.0 / max(loc_bpm, 40.0))
                lane_jump = abs(int(lanes[0]) - int(prev_lanes[0]))
                is_fast_wide_step = (dt <= GRID_16TH) and (dt_ms_cur < 105.0) and (lane_jump >= 2)
                is_repick_gallop = (
                    (not is_fast_wide_step)
                    and cur_palm_mute
                    and prev_palm_mute
                    and cur_sharp_flux
                    and prev_sharp_flux
                )
                is_offbeat_pickup_to_downbeat = (
                    (not is_trill_note)
                    and (not is_fast_wide_step)
                    and ((prev_tick % TICKS_PER_BEAT) != 0)
                    and ((t_cur % bar_t_g) == 0)
                    and (cur_sharp_flux or attack_ratio >= 1.20)
                )
                if is_repick_gallop or is_offbeat_pickup_to_downbeat:
                    is_force_strum = True
                    consec_hopos = 0
                    note_events.append(
                        NoteEvent(
                            t=t_cur,
                            n=PITCH_FORCE_STRUM,
                            L=final_L,
                            v=NOTE_VELOCITY,
                            tk=tk,
                            ch=ch,
                        )
                    )
                    force_strum_count += 1
                    if resolved_events:
                        resolved_events[-1]["is_force_strum_leadin"] = True
                elif (not is_fast_wide_step) and (
                    is_climax_strum
                    or consec_hopos >= MAX_CONSECUTIVE_HOPOS
                    or (not is_trill_or_banjo and attack_ratio >= 1.35)
                ):
                    is_hopo = False
                    consec_hopos = 0
                    # Emit explicit Force Strum (`MIDI 102`) inside RB3's <= 160t auto-HOPO window
                    # so the game engine honors the broken HOPO chain instead of re-forcing a HOPO!
                    if dt <= 160:
                        is_force_strum = True
                        note_events.append(
                            NoteEvent(
                                t=t_cur,
                                n=PITCH_FORCE_STRUM,
                                L=final_L,
                                v=NOTE_VELOCITY,
                                tk=tk,
                                ch=ch,
                            )
                        )
                        force_strum_count += 1
                else:
                    is_hopo = True
                    consec_hopos += 1
                    note_events.append(
                        NoteEvent(
                            t=t_cur,
                            n=PITCH_FORCE_HOPO,
                            L=final_L,
                            v=NOTE_VELOCITY,
                            tk=tk,
                            ch=ch,
                        )
                    )
                    hopo_count += 1
            else:
                # hopo_thresh < dt <= 240 ticks (1/8 note): legato 8th HOPO (101)
                can_force_8th_hopo = (
                    not is_climax_strum
                    and consec_hopos < MAX_CONSECUTIVE_HOPOS
                    and (
                        (
                            abs(dp_semitones) <= 4
                            and (
                                attack_ratio <= 0.88
                                or (is_trill_or_banjo and attack_ratio <= 1.12)
                                or (prev_was_hopo and consec_hopos < 2 and attack_ratio <= 1.05)
                            )
                        )
                        or (loc_bpm < 115.0 and cur_env_trough >= 0.45 and not cur_sharp_flux)
                        or is_trill_note
                    )
                )
                if can_force_8th_hopo:
                    is_hopo = True
                    consec_hopos += 1
                    note_events.append(
                        NoteEvent(
                            t=t_cur,
                            n=PITCH_FORCE_HOPO,
                            L=final_L,
                            v=NOTE_VELOCITY,
                            tk=tk,
                            ch=ch,
                        )
                    )
                    hopo_count += 1
                else:
                    consec_hopos = 0

        for lane in lanes:
            note_events.append(
                NoteEvent(
                    t=t_cur,
                    n=EXPERT_PITCHES[lane],
                    L=final_L,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )

        resolved_events.append(
            {
                "tick": t_cur,
                "lanes": lanes,
                "L": final_L,
                "raw_dur": dur,
                "attack_rms": cur_attack_rms,
                "is_hopo": is_hopo,
                "is_force_strum": is_force_strum,
                "is_force_strum_leadin": False,
                "is_palm_mute": cur_palm_mute,
                "has_sharp_flux": cur_sharp_flux,
                "env_trough_ratio": cur_env_trough,
                "hopo_threshold_ticks": hopo_thresh,
                "local_bpm": loc_bpm,
                "is_legato_shift": False,
                "is_trill": bool(note.get("is_trill", False)),
                "is_banjo": note.get("is_banjo_or_trill", False),
                "is_hook": note.get("is_hook", False),
                "is_solo": bool(note.get("is_solo", False)),
                "pitches": list(note.get("_orig_pitches", note["pitches"])),
                "riff_cluster_id": note.get("riff_cluster_id"),
            }
        )
        prev_tick = t_cur
        prev_lanes = lanes
        prev_sharp_flux = cur_sharp_flux
        prev_palm_mute = cur_palm_mute
        prev_attack_rms = cur_attack_rms
        prev_was_hopo = is_hopo

    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    freeform_evs, trill_count, strum_lane_count = generate_5lane_trill_and_tremolo_lanes(
        resolved_events,
        max_tick=max_tick,
        tk=tk,
        ch=ch,
        allow_tremolo=True,
        vel=FREEFORM_LANE_VELOCITY,
    )
    guitar_polish_log = {
        "instrument": "GUITAR",
        "locked_windows_count": 0,
        "snapped_notes_count": 0,
        "smoothed_notes_count": 0,
        "details": [],
    }
    if auto_polish and resolved_events:
        prot_r = [(int(fe.t), int(fe.t + fe.L)) for fe in freeform_evs]
        solo_s0: int | None = None
        solo_s1: int | None = None
        for rev_p in resolved_events:
            if bool(rev_p.get("is_solo", False)):
                t_p0 = int(rev_p["tick"])
                t_p1 = t_p0 + max(TAP_GATE_TICKS, int(rev_p.get("L", TAP_GATE_TICKS)))
                if solo_s0 is None:
                    solo_s0, solo_s1 = t_p0, t_p1
                elif t_p0 <= int(solo_s1) + 2 * int(ticks_per_measure):
                    solo_s1 = max(int(solo_s1), t_p1)
                else:
                    prot_r.append((solo_s0, int(solo_s1)))
                    solo_s0, solo_s1 = t_p0, t_p1
        if solo_s0 is not None and solo_s1 is not None:
            prot_r.append((solo_s0, solo_s1))
        resolved_events, guitar_polish_log = apply_auto_polish_pass(
            resolved_events,
            tempo_bpm=global_bpm,
            total_ticks=max_tick,
            instrument="GUITAR",
            audio_chroma=audio_chroma,
            protected_ranges=prot_r,
            ticks_per_measure=ticks_per_measure,
        )
        if guitar_polish_log["locked_windows_count"] > 0 or guitar_polish_log["smoothed_notes_count"] > 0:
            rebuilt_note_evs = []
            hopo_count = 0
            force_strum_count = 0
            playable_gem_count = 0
            single_note_count = 0
            chord_count = 0
            sustain_event_count = 0
            sustain_note_count = 0
            for idx_r, rev in enumerate(resolved_events):
                clean_l = sanitize_guitar_chord_lanes(rev["lanes"], is_bass=False)
                t_r = int(rev["tick"])
                dt_next_r = (
                    (int(resolved_events[idx_r + 1]["tick"]) - t_r)
                    if (idx_r + 1 < len(resolved_events))
                    else None
                )
                raw_dur_r = max(int(rev.get("L", TAP_GATE_TICKS)), int(rev.get("raw_dur", TAP_GATE_TICKS)))
                loc_bpm_r0 = _eff_gtr_bpm(t_r, float(rev.get("local_bpm", global_bpm)))
                gap_bpm_r = _eff_gtr_gap_bpm(t_r, dt_next_r, loc_bpm_r0)
                if dt_next_r is not None and (idx_r + 1 < len(resolved_events)):
                    gap_bpm_r = max(gap_bpm_r, float(resolved_events[idx_r + 1].get("local_bpm", loc_bpm_r0)))
                dur_r, is_sus_r, _ = compute_cat_sustain_duration(
                    raw_dur=raw_dur_r,
                    dt_to_next=dt_next_r,
                    local_bpm=gap_bpm_r,
                    difficulty="Expert",
                )
                rev["L"] = dur_r
                rev["local_bpm"] = loc_bpm_r0
                if idx_r > 0 and len(clean_l) == 1 and len(resolved_events[idx_r - 1]["lanes"]) == 1:
                    prev_l_r = int(resolved_events[idx_r - 1]["lanes"][0])
                    dt_r = t_r - int(resolved_events[idx_r - 1]["tick"])
                    loc_bpm_r = loc_bpm_r0
                    dt_r_ms = (dt_r / float(TICKS_PER_BEAT)) * (60000.0 / max(loc_bpm_r, 40.0))
                    if 0 < dt_r <= GRID_16TH and dt_r_ms < 105.0:
                        if abs(clean_l[0] - prev_l_r) >= 3:
                            clean_l = [min(4, prev_l_r + 2) if clean_l[0] > prev_l_r else max(0, prev_l_r - 2)]
                        if abs(clean_l[0] - prev_l_r) >= 2 and not bool(rev.get("is_palm_mute", False)):
                            rev["is_hopo"] = True
                            rev["is_force_strum"] = False
                rev["lanes"] = clean_l
                if is_sus_r:
                    sustain_event_count += 1
                    sustain_note_count += len(clean_l)
                prev_l_full = resolved_events[idx_r - 1]["lanes"] if idx_r > 0 else []
                dt_prev_r = (t_r - int(resolved_events[idx_r - 1]["tick"])) if idx_r > 0 else 999999
                if (
                    idx_r == 0
                    or len(clean_l) > 1
                    or len(prev_l_full) > 1
                    or clean_l == prev_l_full
                    or dt_prev_r > GRID_8TH
                ):
                    rev["is_hopo"] = False
                    rev["is_force_strum"] = False
                elif dt_prev_r <= int(rev.get("hopo_threshold_ticks", 160)):
                    if not rev.get("is_hopo", False) and not rev.get("is_force_strum", False):
                        rev["is_force_strum"] = True
                if rev.get("is_hopo", False):
                    rebuilt_note_evs.append(
                        NoteEvent(t=t_r, n=PITCH_FORCE_HOPO, L=dur_r, v=NOTE_VELOCITY, tk=tk, ch=ch)
                    )
                    hopo_count += 1
                elif rev.get("is_force_strum", False):
                    rebuilt_note_evs.append(
                        NoteEvent(t=t_r, n=PITCH_FORCE_STRUM, L=dur_r, v=NOTE_VELOCITY, tk=tk, ch=ch)
                    )
                    force_strum_count += 1
                for ln_r in clean_l:
                    rebuilt_note_evs.append(
                        NoteEvent(t=t_r, n=EXPERT_PITCHES[int(ln_r)], L=dur_r, v=NOTE_VELOCITY, tk=tk, ch=ch)
                    )
                playable_gem_count += len(clean_l)
                if len(clean_l) == 1:
                    single_note_count += 1
                else:
                    chord_count += 1
            note_events = rebuilt_note_evs

    reduced_events, diff_counts = reduce_5lane_difficulties(
        resolved_events,
        min_sustain_ticks=min_sustain_ticks,
        sustain_gap_ticks=sustain_gap_ticks,
        tk=tk,
        ch=ch,
        medium_mode=medium_mode,
        global_bpm=global_bpm,
        dial=g_dial_clamped,
        emit_ld_range_shift=emit_ld_range_shift,
        tick_to_bpm_fn=tick_to_bpm_fn,
        ticks_per_measure=bar_t_g,
    )
    note_events.extend(reduced_events)
    if not bool(EXPERT_CHARTING_RULES["GUITAR"].get("allow_overlapping_gems", False)):
        enforce_chord_alignment_and_zero_overlaps(
            note_events, global_bpm=global_bpm, tick_to_bpm_fn=tick_to_bpm_fn
        )

    od_events, od_count = generate_overdrive_phrases(
        [ev["tick"] for ev in resolved_events],
        max_tick=max_tick,
        tk=tk,
        ch=ch,
        ticks_per_measure=bar_t_g,
    )
    note_events.extend(od_events)
    note_events.extend(freeform_evs)

    if emit_solo_markers:
        solo_evs, solo_count = generate_5lane_solo_markers(
            resolved_events, max_tick=max_tick, tk=tk, ch=ch
        )
        note_events.extend(solo_evs)
    else:
        solo_evs, solo_count = [], 0

    anim_evs = generate_fretboard_anim_and_handmaps(
        resolved_events, max_tick=max_tick, tk=tk, ch=ch, is_bass=False
    )
    note_events.extend(anim_evs)

    note_events.sort(
        key=lambda e: (int(e.t), 0 if isinstance(e, MetaEvent) else 1, int(getattr(e, "n", 0)))
    )
    track_score = EventList(note_events, duration=max_tick)

    stats = {
        "onset_events": len(events),
        "single_notes": single_note_count,
        "chords": chord_count,
        "collapsed_chords": collapsed_chord_count,
        "palm_mute_collapsed": palm_mute_collapsed_count,
        "pickup_collapsed": pickup_collapsed_count,
        "triplet_160_clamped": triplet_160_clamped_count,
        "playable_gems": playable_gem_count,
        "total_midi_events": len(note_events),
        "sustain_events": sustain_event_count,
        "sustain_gems": sustain_note_count,
        "hopo_count": hopo_count,
        "force_strum_count": force_strum_count,
        "overdrive_phrases": od_count,
        "solo_sections": solo_count,
        "trill_lanes": trill_count,
        "strum_lanes": strum_lane_count,
        "min_sustain_ticks": min_sustain_ticks,
        "sustain_gap_ticks": sustain_gap_ticks,
        "section_count": len(section_quantiles),
        "difficulties": diff_counts,
        "polish_summary": guitar_polish_log,
    }
    return track_score, hopo_count, force_strum_count, stats


