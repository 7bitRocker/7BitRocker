import bisect
import json
import os
import struct
import sys
import numpy as np
import pytakt as pt

from charting_rules_and_profiles import (
    DEFAULT_INSTRUMENT_DIAL,
    DEFAULT_OUTPUT_TARGET,
    DEFAULT_VELOCITY,
    DIFFICULTY_REDUCTION_PROFILES,
    EXPERT_CHARTING_RULES,
    HARD_MIN_FIRST_GEM_SEC,
    MAX_BPM as PROFILE_MAX_BPM,
    MIN_BPM as PROFILE_MIN_BPM,
    OUTPUT_TARGET_PROFILES,
    PRO_KEYS_VALID_WHITE_KEY_SHIFTS,
    RECOMMENDED_FIRST_GEM_SEC,
    TICKS_16TH,
    TICKS_32ND,
    TICKS_64TH,
    TICKS_8TH,
    TICKS_BAR_4_4,
    TICKS_HALF,
    TICKS_QUARTER,
    TPQN,
    VALID_OUTPUT_TARGETS,
    clamp_instrument_dial,
    get_guitar_sustain_gap_ticks,
    get_guitar_sustain_min_ticks,
    get_keys_chord_release_gap_ticks,
    is_legal_5lane_chord,
    normalize_output_target,
    resolve_instrument_dial_params,
)
from drum_qa import evaluate_drum_playability
from fret_keys_qa import evaluate_fret_and_keys_playability
from human_feel_coach import evaluate_human_feel_and_triage, write_charter_notes_md

TICKS_PER_BEAT = TPQN
TICKS_PER_MEASURE = TICKS_BAR_4_4
GRID_16TH = TICKS_16TH
GRID_8TH = TICKS_8TH
MIN_BPM = PROFILE_MIN_BPM
MAX_BPM = PROFILE_MAX_BPM
FIRST_GEM_MIN_SEC = HARD_MIN_FIRST_GEM_SEC

DIFF_RANGES = {
    diff_k.capitalize(): tuple(DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"][diff_k]["midi_pitch_range"])
    for diff_k in ("EXPERT", "HARD", "MEDIUM", "EASY")
}

INSTRUMENT_NAMES = ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART KEYS")
AUDIT_INSTRUMENT_NAMES = ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART DRUMS_2X", "PART KEYS")
PRO_KEYS_TRACKS = ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E")
PRO_KEYS_ANIM_TRACKS = ("PART KEYS_ANIM_RH", "PART KEYS_ANIM_LH")
PRO_KEYS_RANGE_SHIFTS = dict(PRO_KEYS_VALID_WHITE_KEY_SHIFTS)


def _read_midi_tpqn_fast(midi_path: str) -> int:
    """Read ticks-per-quarter-note directly from the 14-byte SMF MThd header (avoiding full mido parse)."""
    try:
        with open(midi_path, "rb") as f_mid:
            hdr = f_mid.read(14)
        if len(hdr) == 14 and hdr[:4] == b"MThd":
            div = struct.unpack(">H", hdr[12:14])[0]
            if (div & 0x8000) == 0 and div > 0:
                return int(div)
    except Exception:
        pass
    try:
        import mido

        return int(mido.MidiFile(midi_path).ticks_per_beat)
    except Exception:
        return TPQN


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
    """Verifies RB3 / YARG Magma compliance on PART VOCALS, HARM1, HARM2, and HARM3."""
    errors = []
    ticks_to_sec, _ = _build_tick_to_sec_converter(score)
    phrases_by_trk: dict[str, list[pt.NoteEvent]] = {}
    notes_by_trk: dict[str, list[pt.NoteEvent]] = {}
    od_spans_by_trk: dict[str, list[tuple[int, int]]] = {}

    for trk_name in ("PART VOCALS", "HARM1", "HARM2", "HARM3"):
        tk_idx = _find_track_idx(score, trk_name)
        if tk_idx < 0:
            continue
        trk_evs = [ev for ev in score.stream() if getattr(ev, "tk", -1) == tk_idx]
        if not trk_evs:
            continue

        for ev in trk_evs:
            if isinstance(ev, pt.NoteEvent):
                vel = int(getattr(ev, "v", DEFAULT_VELOCITY))
                if vel <= 40:
                    errors.append(
                        f"{trk_name}: Velocity {vel} <= 40 on MIDI pitch {int(ev.n)} at tick {int(ev.t)}"
                    )

        notes = [
            ev for ev in trk_evs
            if isinstance(ev, pt.NoteEvent) and 36 <= int(ev.n) <= 84
        ]
        phrases = sorted(
            [ev for ev in trk_evs if isinstance(ev, pt.NoteEvent) and int(ev.n) == 105],
            key=lambda e: int(e.t),
        )
        od_evs = sorted(
            [ev for ev in trk_evs if isinstance(ev, pt.NoteEvent) and int(ev.n) == 116],
            key=lambda e: int(e.t),
        )
        phrases_by_trk[trk_name] = phrases
        notes_by_trk[trk_name] = notes
        od_spans_by_trk[trk_name] = [(int(ev.t), int(ev.L)) for ev in od_evs]

        if trk_name == "HARM3" and phrases:
            errors.append(
                f"HARM3: Illegal MIDI 105 phrase marker at tick {int(phrases[0].t)} (HARM3 uses HARM1/HARM2 phrases)"
            )
        if trk_name in ("HARM2", "HARM3") and od_evs:
            errors.append(
                f"{trk_name}: Illegal Vocal Overdrive (116) marker at tick {int(od_evs[0].t)} (allowed only on PART VOCALS and HARM1)"
            )

        lyric_by_tick: dict[int, str] = {}
        for ev in trk_evs:
            if isinstance(ev, pt.MetaEvent) and getattr(ev, "mtype", None) == pt.M_LYRIC:
                val = ev.value.decode("utf-8", "ignore") if isinstance(ev.value, bytes) else str(ev.value)
                lyric_by_tick[int(ev.t)] = val
        lyric_ticks = set(lyric_by_tick.keys())
        note_ticks = {int(n.t) for n in notes}
        for t_lyr in sorted(lyric_ticks):
            if t_lyr not in note_ticks:
                errors.append(
                    f"{trk_name}: Orphan M_LYRIC '{lyric_by_tick[t_lyr]}' at tick {t_lyr} without matching vocal note"
                )

        # 1. Every vocal note (36-83) must have a matching M_LYRIC at the exact same tick and length >= 15 ticks
        for n in notes:
            if int(n.n) == 84:
                errors.append(f"{trk_name}: Pitch 84 (C5) detected at tick {int(n.t)} (clamp to 36-83)")
            if int(n.L) < 15:
                errors.append(f"{trk_name}: Vocal note at tick {int(n.t)} shorter than 15 ticks (L={int(n.L)})")
            if int(n.t) not in lyric_ticks:
                errors.append(f"{trk_name}: Vocal note at tick {int(n.t)} missing M_LYRIC MetaEvent")
            # 2. Every vocal note on PART VOCALS / HARM1 / HARM2 must be covered by a MIDI 105 Phrase Marker
            if trk_name != "HARM3" and not any(
                int(p.t) <= int(n.t) and (int(n.t) + int(n.L)) <= (int(p.t) + int(p.L)) for p in phrases
            ):
                errors.append(f"{trk_name}: Orphan vocal note at tick {int(n.t)} outside MIDI 105 phrase")

        # 2b. Consecutive vocal notes on the same track must never overlap
        notes_sorted = sorted(notes, key=lambda e: (int(e.t), int(e.n)))
        for i in range(len(notes_sorted) - 1):
            if int(notes_sorted[i].t) + int(notes_sorted[i].L) > int(notes_sorted[i + 1].t):
                errors.append(
                    f"{trk_name}: Overlapping vocal notes at tick {int(notes_sorted[i].t)} and {int(notes_sorted[i + 1].t)}"
                )

        # 2c. Every Vocal Overdrive (116) must match a MIDI 105 phrase marker tick-for-tick AND leave >= 0.60s rest gap
        phrase_spans_set = {(int(p.t), int(p.L)) for p in phrases}
        phrase_end_by_start = {int(p.t): (idx_p, int(p.t) + int(p.L)) for idx_p, p in enumerate(phrases)}
        for ev in trk_evs:
            if isinstance(ev, pt.NoteEvent) and int(ev.n) == 116:
                if (int(ev.t), int(ev.L)) not in phrase_spans_set:
                    errors.append(
                        f"{trk_name}: Vocal Overdrive (116) at tick {int(ev.t)} (L={int(ev.L)}) does not match any MIDI 105 phrase marker"
                    )
                else:
                    idx_p, p_end_t = phrase_end_by_start[int(ev.t)]
                    if idx_p + 1 < len(phrases):
                        nxt_start_t = int(phrases[idx_p + 1].t)
                        rest_gap_sec = float(ticks_to_sec(nxt_start_t)) - float(ticks_to_sec(p_end_t))
                        if rest_gap_sec < 0.595:
                            errors.append(
                                f"{trk_name}: Vocal Overdrive (116) at tick {int(ev.t)} leaves only {rest_gap_sec:.3f}s rest before next phrase (< 0.60s RB3 rule)"
                            )
            elif isinstance(ev, pt.NoteEvent) and int(ev.n) == 0:
                # MIDI 0 Vocal Range Shift marker must sit cleanly in an inter-phrase gap (never overlapping MIDI 105)
                rs_t0 = int(ev.t)
                rs_t1 = int(ev.t) + int(ev.L)
                if int(ev.L) < 15:
                    errors.append(
                        f"{trk_name}: MIDI 0 Vocal Range Shift at tick {rs_t0} shorter than 15 ticks (L={int(ev.L)})"
                    )
                for p in phrases:
                    if int(p.t) < rs_t1 and rs_t0 < (int(p.t) + int(p.L)):
                        errors.append(
                            f"{trk_name}: MIDI 0 Vocal Range Shift at tick {rs_t0} overlaps MIDI 105 phrase at tick {int(p.t)}"
                        )
                        break

        # 3. Phrase markers must not overlap, must be >= 480 ticks, must not be empty on PART VOCALS / HARM2,
        #    and must leave >= 120 ticks before talkie phrases
        for i, p in enumerate(phrases):
            if int(p.L) < 480:
                errors.append(f"{trk_name}: MIDI 105 phrase at tick {int(p.t)} shorter than 480 ticks")
            notes_in_p = [
                n for n in notes if int(p.t) <= int(n.t) and (int(n.t) + int(n.L)) <= (int(p.t) + int(p.L))
            ]
            if trk_name in ("PART VOCALS", "HARM2") and not notes_in_p:
                errors.append(f"{trk_name}: Empty MIDI 105 phrase at tick {int(p.t)} contains 0 vocal notes")
            if i + 1 < len(phrases):
                p_next = phrases[i + 1]
                if (int(p.t) + int(p.L)) > int(p_next.t):
                    errors.append(f"{trk_name}: Overlapping MIDI 105 phrases at tick {int(p.t)}")
                else:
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

    # 4. Cross-track Harmony ensemble checks:
    #    - HARM1 phrases must cover every HARM2 & HARM3 note; HARM2 phrases must cover every HARM3 note
    #    - PART VOCALS and HARM1 Overdrive (116) must stay synchronized when both tracks exist
    if "HARM1" in phrases_by_trk and "HARM2" in notes_by_trk and notes_by_trk["HARM2"]:
        h1_phrases = phrases_by_trk["HARM1"]
        for hn in notes_by_trk["HARM2"]:
            if not any(int(p.t) <= int(hn.t) and (int(hn.t) + int(hn.L)) <= (int(p.t) + int(p.L)) for p in h1_phrases):
                errors.append(
                    f"HARM1: HARM2 note at tick {int(hn.t)} is not covered by any HARM1 MIDI 105 phrase"
                )
    if "HARM3" in notes_by_trk and notes_by_trk["HARM3"]:
        for cov_trk in ("HARM1", "HARM2"):
            cov_phrases = phrases_by_trk.get(cov_trk, [])
            for h3n in notes_by_trk["HARM3"]:
                if not any(
                    int(p.t) <= int(h3n.t) and (int(h3n.t) + int(h3n.L)) <= (int(p.t) + int(p.L))
                    for p in cov_phrases
                ):
                    errors.append(
                        f"{cov_trk}: HARM3 note at tick {int(h3n.t)} is not covered by any {cov_trk} MIDI 105 phrase"
                    )
    if "PART VOCALS" in od_spans_by_trk and "HARM1" in od_spans_by_trk:
        pv_od = od_spans_by_trk["PART VOCALS"]
        h1_od = od_spans_by_trk["HARM1"]
        if pv_od != h1_od:
            errors.append(
                f"HARM1: Overdrive (116) spans ({len(h1_od)}) do not match PART VOCALS ({len(pv_od)})"
            )

    return errors


def _detect_pro_keys_accuracy_mode(score: pt.EventList) -> bool:
    """Return True if `PART REAL_KEYS_X` carries a `pro_keys_accuracy_mode` M_TEXT marker (`pro_keys_dial >= 8`)."""
    rkx_tk = _find_track_idx(score, "PART REAL_KEYS_X")
    if rkx_tk < 0:
        return False
    for ev in score.stream():
        if getattr(ev, "tk", -1) != rkx_tk:
            continue
        if getattr(ev, "mtype", None) == pt.M_TEXT or getattr(ev, "htype", None) == pt.M_TEXT:
            raw_val = getattr(ev, "value", "")
            txt = raw_val.decode("utf-8", "ignore").strip() if isinstance(raw_val, bytes) else str(raw_val).strip()
            if txt == "pro_keys_accuracy_mode":
                return True
    return False


def _detect_drums_dial_from_tracks(by_track: dict[str, list]) -> int | None:
    """Extract `drums_dial=<1..10>` M_TEXT metadata from `PART DRUMS` / `PART DRUMS_2X` if present."""
    for d_name in ("PART DRUMS", "PART DRUMS_2X"):
        for ev in by_track.get(d_name, []):
            if getattr(ev, "mtype", None) == pt.M_TEXT or getattr(ev, "htype", None) == pt.M_TEXT:
                raw_val = getattr(ev, "value", "")
                txt = raw_val.decode("utf-8", "ignore").strip() if isinstance(raw_val, bytes) else str(raw_val).strip()
                if txt.startswith("drums_dial="):
                    try:
                        return clamp_instrument_dial(int(txt.split("=", 1)[1].strip()))
                    except Exception:
                        pass
    return None


def audit_pro_keys_tracks(
    score: pt.EventList,
    rbn_strict_expert: bool | None = None,
) -> tuple[list[dict], list[str]]:
    """
    Validate RB3 / Magma / C3 Pro Keys tracks (`PART REAL_KEYS_X/H/M/E` & `PART KEYS_ANIM_RH/LH`):
      - Notes strictly in C2..C4 (`48..72`), velocity > 40, duration >= 30 ticks.
      - Legal 10-white-key Lane Shift markers (`0, 2, 4, 5, 7, 9`) with mandatory initial marker at tick 0;
        zero dynamic lane shifts on Medium/Easy (single fixed marker in `{0, 5, 9}` at tick 0);
        every playable note inside the active 10-key viewport.
      - Difficulty chord/span/overlap/marker invariants (`X: <=4 notes/<=12st` when `rbn_strict_expert=True`,
        `H: <=3/<=11st/0 markers`, `M: <=2/<=9st/0 overlaps/0 markers`, `E: <=1/0 chords/0 overlaps/0 markers`).
      - `PART REAL_KEYS_X` Overdrive (`116`) tick-identical to `PART KEYS` Overdrive (`116`), and Solo (`115`)
        ending >= 2 bars (`3840` ticks) before `[end]`.
    """
    rows: list[dict] = []
    errors: list[str] = []
    eff_rbn_strict = (not _detect_pro_keys_accuracy_mode(score)) if rbn_strict_expert is None else bool(rbn_strict_expert)

    end_tick = None
    for ev in score.stream():
        if getattr(ev, "mtype", None) == pt.M_TEXT and str(getattr(ev, "value", "")).strip() == "[end]":
            end_tick = int(ev.t)
            break

    keys_5lane_tk = _find_track_idx(score, "PART KEYS")
    keys_5lane_od: set[tuple[int, int]] = set()
    if keys_5lane_tk >= 0:
        for ev in score.stream():
            if getattr(ev, "tk", -1) == keys_5lane_tk and isinstance(ev, pt.NoteEvent) and int(ev.n) == 116:
                keys_5lane_od.add((int(ev.t), int(ev.L)))

    legal_all_pitches = set(PRO_KEYS_RANGE_SHIFTS.keys()) | set(range(48, 73)) | {115, 116, 126, 127}

    for trk_name in PRO_KEYS_TRACKS:
        tk_idx = _find_track_idx(score, trk_name)
        if tk_idx < 0:
            continue
        trk_evs = [ev for ev in score.stream() if getattr(ev, "tk", -1) == tk_idx]
        trk_err_start = len(errors)

        notes: list[tuple[int, int, int]] = []
        shifts: list[tuple[int, int]] = []
        od_set: set[tuple[int, int]] = set()
        solos: list[tuple[int, int]] = []
        expert_markers = 0

        for ev in trk_evs:
            if getattr(ev, "mtype", None) == pt.M_TEXT or getattr(ev, "htype", None) == pt.M_TEXT:
                if trk_name != "PART REAL_KEYS_X":
                    errors.append(f"{trk_name}: Unexpected text event '{getattr(ev, 'value', '')}' at tick {int(ev.t)}")
            elif isinstance(ev, pt.NoteEvent):
                t_ev = int(ev.t)
                p = int(ev.n)
                dur = int(ev.L)
                vel = int(getattr(ev, "v", 96))
                if p not in legal_all_pitches:
                    errors.append(f"{trk_name}: Illegal MIDI pitch {p} at tick {t_ev}")
                    continue
                if vel <= 40:
                    errors.append(f"{trk_name}: Velocity {vel} <= 40 on pitch {p} at tick {t_ev}")
                if p in PRO_KEYS_RANGE_SHIFTS:
                    shifts.append((t_ev, p))
                elif 48 <= p <= 72:
                    if dur < 30:
                        errors.append(f"{trk_name}: Playable note {p} at tick {t_ev} shorter than 30 ticks ({dur})")
                    notes.append((t_ev, p, dur))
                elif p in (115, 116, 126, 127):
                    expert_markers += 1
                    if p == 116:
                        od_set.add((t_ev, dur))
                    elif p == 115:
                        solos.append((t_ev, dur))

        shifts.sort(key=lambda x: (x[0], x[1]))
        notes.sort(key=lambda x: (x[0], x[1]))

        if notes:
            if not any(t_s == 0 for (t_s, _) in shifts):
                errors.append(f"{trk_name}: Missing initial Pro Keys range shift marker at tick 0")
            if trk_name in ("PART REAL_KEYS_M", "PART REAL_KEYS_E"):
                if len(shifts) != 1 or shifts[0][0] != 0 or shifts[0][1] not in (0, 5, 9):
                    errors.append(
                        f"{trk_name}: Must have exactly 1 fixed range shift in {{0, 5, 9}} at tick 0, got {shifts}"
                    )

        # Verify every playable note lies within the active 10-white-key viewport across its full [t_n, t_n + d_n) span
        if shifts:
            s_idx = 0
            for t_n, p_n, d_n in notes:
                end_n = int(t_n) + max(1, int(d_n))
                while s_idx + 1 < len(shifts) and shifts[s_idx + 1][0] <= t_n:
                    s_idx += 1
                vp_lo, vp_hi = PRO_KEYS_RANGE_SHIFTS[shifts[s_idx][1]]
                if not (vp_lo <= p_n <= vp_hi):
                    errors.append(
                        f"{trk_name}: Note {p_n} at tick {t_n} outside active viewport [{vp_lo}, {vp_hi}] (shift {shifts[s_idx][1]})"
                    )
                    continue
                k_sh = s_idx + 1
                while k_sh < len(shifts) and shifts[k_sh][0] < end_n:
                    sh_tick, sh_note = shifts[k_sh]
                    n_lo, n_hi = PRO_KEYS_RANGE_SHIFTS[sh_note]
                    if not (n_lo <= p_n <= n_hi):
                        errors.append(
                            f"{trk_name}: Sustained note {p_n} [{t_n}, {end_n}) crosses range shift {sh_note} at tick {sh_tick} outside viewport [{n_lo}, {n_hi}]"
                        )
                        break
                    k_sh += 1

        by_tick: dict[int, list[tuple[int, int]]] = {}
        by_pitch: dict[int, list[tuple[int, int]]] = {}
        for t_n, p_n, d_n in notes:
            by_tick.setdefault(t_n, []).append((p_n, d_n))
            by_pitch.setdefault(p_n, []).append((t_n, d_n))

        for p_n, p_list in by_pitch.items():
            p_sorted = sorted(p_list, key=lambda x: x[0])
            for idx_p in range(len(p_sorted) - 1):
                if p_sorted[idx_p][0] + p_sorted[idx_p][1] > p_sorted[idx_p + 1][0]:
                    errors.append(f"{trk_name}: Same-pitch overlap on MIDI {p_n} at tick {p_sorted[idx_p][0]}")

        if trk_name == "PART REAL_KEYS_X":
            pk_exp_prof = DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"]["EXPERT"]
            if eff_rbn_strict:
                max_simul = int(pk_exp_prof["max_chord_notes"])
                max_span = int(pk_exp_prof["max_chord_span_semitones"])
                allow_overlap = int(pk_exp_prof["max_overlapping_sustains"]) > 0
            else:
                max_simul, max_span, allow_overlap = 10, 16, True
        elif trk_name == "PART REAL_KEYS_H":
            pk_h_prof = DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"]["HARD"]
            max_simul = int(pk_h_prof["max_chord_notes"])
            max_span = int(pk_h_prof["max_chord_span_semitones"])
            allow_overlap = int(pk_h_prof["max_overlapping_sustains"]) > 0
        elif trk_name == "PART REAL_KEYS_M":
            pk_m_prof = DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"]["MEDIUM"]
            max_simul = int(pk_m_prof["max_chord_notes"])
            max_span = int(pk_m_prof["max_chord_span_semitones"])
            allow_overlap = int(pk_m_prof["max_overlapping_sustains"]) > 0
        else:
            pk_e_prof = DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"]["EASY"]
            max_simul = int(pk_e_prof["max_chord_notes"])
            max_span = int(pk_e_prof["max_chord_span_semitones"])
            allow_overlap = int(pk_e_prof["max_overlapping_sustains"]) > 0

        if trk_name != "PART REAL_KEYS_X" and expert_markers > 0:
            errors.append(f"{trk_name}: Contains {expert_markers} Expert-only marker(s) (115/116/126/127)")

        chord_count = 0
        sorted_ticks = sorted(by_tick.keys())
        active_notes: list[tuple[int, int]] = []  # (end_t, pitch)
        for idx_t, t_cur in enumerate(sorted_ticks):
            p_items = by_tick[t_cur]
            p_vals = sorted(set(p for (p, _) in p_items))
            if len(p_vals) > 1:
                chord_count += 1
            if len(p_vals) > max_simul:
                errors.append(f"{trk_name}: {len(p_vals)}-note chord exceeds max {max_simul} at tick {t_cur}")
            if len(p_vals) >= 2 and (p_vals[-1] - p_vals[0]) > max_span:
                errors.append(
                    f"{trk_name}: Chord span {p_vals[-1] - p_vals[0]}st exceeds max {max_span}st at tick {t_cur}"
                )
            if not allow_overlap and idx_t + 1 < len(sorted_ticks):
                t_nxt = sorted_ticks[idx_t + 1]
                max_end = t_cur + max(d for (_, d) in p_items)
                if max_end > t_nxt:
                    errors.append(f"{trk_name}: Overlapping sustain across ticks {t_cur} -> {t_nxt}")
            elif allow_overlap:
                active_notes = [(te, pp) for (te, pp) in active_notes if te > t_cur]
                for p_v, d_v in p_items:
                    active_notes.append((t_cur + d_v, p_v))
                act_pitches = sorted(set(pp for (_, pp) in active_notes))
                if len(act_pitches) > max_simul:
                    errors.append(
                        f"{trk_name}: {len(act_pitches)} overlapping active notes exceed max {max_simul} at tick {t_cur}"
                    )
                if len(act_pitches) >= 2 and (act_pitches[-1] - act_pitches[0]) > max_span:
                    errors.append(
                        f"{trk_name}: Overlapping active span {act_pitches[-1] - act_pitches[0]}st exceeds {max_span}st at tick {t_cur}"
                    )

        if trk_name == "PART REAL_KEYS_X":
            if keys_5lane_tk >= 0 and od_set != keys_5lane_od:
                errors.append(
                    f"PART REAL_KEYS_X: Overdrive (116) mismatch vs PART KEYS ({sorted(od_set)} != {sorted(keys_5lane_od)})"
                )
            if end_tick is not None and end_tick >= 7680:
                for s_t, s_d in solos:
                    if (s_t + s_d) > (end_tick - 3840):
                        errors.append(
                            f"PART REAL_KEYS_X: Solo marker (115) ends at {s_t + s_d}, < 2 bars before [end]={end_tick}"
                        )

        trk_err_cnt = len(errors) - trk_err_start
        rows.append(
            {
                "track": trk_name,
                "onsets": len(by_tick),
                "gems": len(notes),
                "chords": chord_count,
                "shifts": len(shifts),
                "od": len(od_set),
                "errors": trk_err_cnt,
                "ok": trk_err_cnt == 0,
            }
        )

    for anim_name in PRO_KEYS_ANIM_TRACKS:
        tk_idx = _find_track_idx(score, anim_name)
        if tk_idx < 0:
            continue
        anim_evs = [ev for ev in score.stream() if getattr(ev, "tk", -1) == tk_idx and isinstance(ev, pt.NoteEvent)]
        anim_err_start = len(errors)
        for ev in anim_evs:
            p = int(ev.n)
            vel = int(getattr(ev, "v", 96))
            if not (48 <= p <= 72):
                errors.append(f"{anim_name}: Animation pitch {p} outside C2..C4 [48, 72] at tick {int(ev.t)}")
            if vel <= 40:
                errors.append(f"{anim_name}: Animation velocity {vel} <= 40 at tick {int(ev.t)}")
        anim_err_cnt = len(errors) - anim_err_start
        rows.append(
            {
                "track": anim_name,
                "onsets": len(set(int(ev.t) for ev in anim_evs)),
                "gems": len(anim_evs),
                "chords": 0,
                "shifts": 0,
                "od": 0,
                "errors": anim_err_cnt,
                "ok": anim_err_cnt == 0,
            }
        )

    return rows, errors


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
                # Evaluate real drum sticking ergonomics: flag rapid (< 8th-note) wide pad leaps
                # (e.g. Red(1) <-> Green(4)) or rapid back-to-back 3-limb stacks
                hands_prev = [l for l in lanes_prev if l > 0]
                hands_cur = [l for l in lanes_cur if l > 0]
                is_awkward_drum = False
                if dt < GRID_8TH:
                    if len(lanes_prev) >= 3 and len(lanes_cur) >= 3:
                        is_awkward_drum = True
                    elif hands_prev and hands_cur:
                        if len(hands_prev) == 1 and len(hands_cur) == 1 and abs(hands_cur[0] - hands_prev[0]) >= 3:
                            is_awkward_drum = True
                        elif len(hands_cur) >= 2 and len(hands_prev) >= 2 and hands_cur != hands_prev:
                            is_awkward_drum = True
                if not is_awkward_drum:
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
        if diff_name == "Expert":
            # v5.4.4: Allow comfortable 2-note long-sustain chords on Expert PART BASS
            # ([0,1], [1,2], [2,3], [3,4], [0,2], [1,3], [2,4] -> k == 2 and span <= 2).
            if k == 2:
                s_lanes = sorted(int(x) for x in lanes)
                return (s_lanes[-1] - s_lanes[0]) > 2
            return k >= 3
        # Hard, Medium, and Easy PART BASS remain strictly monophonic (0 chords allowed)
        return k >= 2

    elif inst_name in ("PART GUITAR", "PART RHYTHM", "PART KEYS"):
        return not is_legal_5lane_chord(inst_name, diff_name.upper(), lanes)

    elif inst_name in ("PART DRUMS", "PART DRUMS_2X"):
        drm_prof = DIFFICULTY_REDUCTION_PROFILES["DRUMS"].get(diff_name.upper(), {})
        if diff_name in ("Expert", "Hard"):
            max_hands = int(DIFFICULTY_REDUCTION_PROFILES["DRUMS"]["EXPERT"].get("max_simultaneous_hand_gems", 2))
            hand_gems = [l for l in lanes if l > 0]
            return len(hand_gems) > max_hands
        elif diff_name == "Medium":
            max_sim_m = int(drm_prof.get("max_simultaneous_gems", 2))
            return k > max_sim_m
        elif diff_name == "Easy":
            forbid_kp = bool(drm_prof.get("forbid_kick_paired_with_any_hand_gem", True))
            max_limbs_e = int(drm_prof.get("max_limbs_per_section", 2))
            return (forbid_kp and 0 in lanes and k >= 2) or (k > max_limbs_e)

    return False


def _measure_audio_transient_sync(midi_path: str, score: pt.EventList) -> dict | None:
    """
    Measure real audio-to-MIDI transient alignment (`median_ms`, `p95_ms`) against `drums.ogg` (or `song.ogg`)
    located alongside `midi_path`. Returns `None` when no local audio exists (synthetic MIDI tests).
    """
    if not midi_path or not os.path.isfile(midi_path):
        return None
    out_dir = os.path.dirname(os.path.abspath(midi_path))
    audio_cand = None
    for fn in ("drums.ogg", "song.ogg", "guitar.ogg"):
        p_c = os.path.join(out_dir, fn)
        if os.path.isfile(p_c) and os.path.getsize(p_c) > 4096:
            audio_cand = p_c
            break
    if not audio_cand:
        return None
    try:
        import soundfile as sf

        info = sf.info(audio_cand)
        sr = int(info.samplerate)
        if sr < 8000 or int(info.frames) < sr * 4:
            return None
        # Read decimated mono envelope fast (block-wise RMS/diff flux at ~100 Hz)
        step = max(1, sr // 4000)
        eff_sr = float(sr) / float(step)
        chunks = []
        carry = np.empty(0, dtype=np.float32)
        for blk in sf.blocks(audio_cand, blocksize=max(4096, sr * 8), dtype="float32", always_2d=True):
            if blk.size == 0:
                continue
            mono_b = np.mean(blk, axis=1)
            if carry.size > 0:
                mono_b = np.concatenate([carry, mono_b])
            n_b = len(mono_b) // step
            rem = len(mono_b) - (n_b * step)
            if n_b > 0:
                chunks.append(np.mean(mono_b[: n_b * step].reshape(n_b, step), axis=1))
            carry = mono_b[n_b * step :] if rem > 0 else np.empty(0, dtype=np.float32)
        if not chunks:
            return None
        y = np.concatenate(chunks)
        # First-order high-pass diff emphasizes percussive attack transients
        y_hp = np.abs(np.diff(y, prepend=0.0))
        hop = max(1, int(round(eff_sr * 0.005)))  # 5 ms resolution
        n_fr = len(y_hp) // hop
        if n_fr < 40:
            return None
        env = np.mean(y_hp[: n_fr * hop].reshape(n_fr, hop), axis=1)
        flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
        nz = flux[flux > 1e-6]
        if nz.size < 20:
            return None
        thresh = float(np.percentile(nz, 88))
        # Local maxima separated by >= 180 ms
        min_dist = max(1, int(round(0.180 / (hop / eff_sr))))
        peaks = []
        last_pk = -min_dist
        for i in range(1, len(flux) - 1):
            if flux[i] >= thresh and flux[i] >= flux[i - 1] and flux[i] > flux[i + 1]:
                if i - last_pk >= min_dist:
                    peaks.append(i * (hop / eff_sr))
                    last_pk = i
        if len(peaks) < 8:
            return None

        ticks_to_sec, _ = _build_tick_to_sec_converter(score)
        end_tk = max((int(getattr(e, "t", 0)) for e in score.stream()), default=0)
        if end_tk < TICKS_PER_BEAT * 4:
            return None
        # Compare audio transients against Track-0 Expert 16th-note grid (120t)
        grid_ticks = np.arange(0, end_tk + 1, GRID_16TH, dtype=np.float64)
        grid_secs = np.asarray(ticks_to_sec(grid_ticks), dtype=np.float64)
        if grid_secs.size < 8:
            return None
        pk_arr = np.asarray(peaks, dtype=np.float64)
        pk_arr = pk_arr[(pk_arr >= 3.0) & (pk_arr <= float(grid_secs[-1]) - 1.0)]
        if pk_arr.size < 6:
            return None
        idx_r = np.searchsorted(grid_secs, pk_arr)
        idx_r = np.clip(idx_r, 0, len(grid_secs) - 1)
        idx_l = np.clip(idx_r - 1, 0, len(grid_secs) - 1)
        d_r = np.abs(pk_arr - grid_secs[idx_r])
        d_l = np.abs(pk_arr - grid_secs[idx_l])
        d_ms = np.minimum(d_r, d_l) * 1000.0
        signed_ms = np.where(d_r < d_l, pk_arr - grid_secs[idx_r], pk_arr - grid_secs[idx_l]) * 1000.0
        return {
            "source_audio": os.path.basename(audio_cand),
            "grid_subdiv": "16th",
            "n_transients": int(pk_arr.size),
            "median_ms": round(float(np.median(d_ms)), 2),
            "bias_ms": round(float(np.median(signed_ms)), 2),
            "p95_ms": round(float(np.percentile(d_ms, 95)), 2),
        }
    except Exception:
        return None


def compute_carv_scorecard(score: pt.EventList, target: str = DEFAULT_OUTPUT_TARGET) -> dict:
    """Compute comprehensive RB3 CARV/Magma & ChartGenEval scorecard data from `score`."""
    out_target = normalize_output_target(target)
    target_prof = OUTPUT_TARGET_PROFILES[out_target]
    allow_yarg_ld = bool(target_prof["emit_yarg_ld_range_shift"])
    require_strict_rb3_events = bool(target_prof["require_strict_rb3_events"])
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
    beat_pitches_list: list[tuple[int, int, int]] = []
    events_texts: list[tuple[int, str]] = []
    playable_gem_ticks = []

    # Per-instrument structures (PART DRUMS_2X audited for CARV rows, while primary INSTRUMENT_NAMES drive unison OD counting)
    inst_notes = {name: [] for name in AUDIT_INSTRUMENT_NAMES if name in track_map.values()}
    inst_od_starts = {name: [] for name in INSTRUMENT_NAMES if name in track_map.values()}
    drum_od_intervals = []
    drum_solo_intervals = []
    drum_fill_intervals = set()
    forbidden_5lane_pitches = 0
    range_shift_events = 0
    inst_forbidden_5lane = {name: 0 for name in AUDIT_INSTRUMENT_NAMES}
    inst_marker_ticks: dict[tuple[str, int], set[int]] = {}

    for ev in score.stream():
        tk_num = int(getattr(ev, "tk", 0))
        t_name = track_map.get(tk_num, "")
        t_ev = int(getattr(ev, "t", 0))

        if end_tick is not None:
            if isinstance(ev, pt.NoteEvent):
                if t_ev >= end_tick or (t_ev + int(ev.L)) > end_tick:
                    events_after_end += 1
            elif getattr(ev, "mtype", None) == pt.M_TEXT and t_ev > end_tick:
                events_after_end += 1
            elif getattr(ev, "mtype", None) in (pt.M_TEMPO, pt.M_TIMESIG, pt.M_LYRIC):
                if (end_tick > 0 and t_ev >= end_tick) or t_ev > end_tick:
                    events_after_end += 1

        if t_name == "EVENTS" and (getattr(ev, "mtype", None) == pt.M_TEXT or getattr(ev, "htype", None) == pt.M_TEXT):
            raw_v = getattr(ev, "value", "")
            ev_txt = raw_v.decode("utf-8", "ignore").strip() if isinstance(raw_v, bytes) else str(raw_v).strip()
            events_texts.append((t_ev, ev_txt))

        if t_name in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART KEYS"):
            if getattr(ev, "mtype", None) == pt.M_TEXT or getattr(ev, "htype", None) == pt.M_TEXT:
                if "ld_range_shift" in str(getattr(ev, "value", "")) and not allow_yarg_ld:
                    range_shift_events += 1
                    inst_forbidden_5lane[t_name] += 1

        if isinstance(ev, pt.NoteEvent):
            p = int(ev.n)
            dur = int(ev.L)
            vel = int(getattr(ev, "v", 96))
            if t_name == "BEAT" and p in (12, 13):
                beat_ticks_list.append(t_ev)
                beat_pitches_list.append((t_ev, p, vel))
            elif t_name in ("PART VOCALS", "HARM1", "HARM2", "HARM3") and 36 <= p <= 83:
                playable_gem_ticks.append(t_ev)
            elif t_name in PRO_KEYS_TRACKS and 48 <= p <= 72:
                playable_gem_ticks.append(t_ev)
            elif t_name in inst_notes:
                if t_name in ("PART GUITAR", "PART RHYTHM", "PART BASS"):
                    if (
                        p in (65, 66, 77, 78, 120, 121, 122, 123, 124)
                        or (t_name == "PART BASS" and p in (90, 102))
                        or (p in (126, 127) and vel <= 40)
                        or (60 <= p <= 100 and vel <= 40)
                    ):
                        forbidden_5lane_pitches += 1
                        inst_forbidden_5lane[t_name] += 1
                elif t_name == "PART KEYS":
                    if (
                        p in (65, 66, 77, 78, 89, 90, 101, 102, 120, 121, 122, 123, 124, 126)
                        or (p == 127 and vel <= 40)
                        or (60 <= p <= 100 and vel <= 40)
                    ):
                        forbidden_5lane_pitches += 1
                        inst_forbidden_5lane[t_name] += 1
                elif t_name in ("PART DRUMS", "PART DRUMS_2X"):
                    if (p in (126, 127) and vel <= 40) or (60 <= p <= 100 and vel <= 40):
                        forbidden_5lane_pitches += 1
                        inst_forbidden_5lane[t_name] += 1
                if t_name in ("PART GUITAR", "PART RHYTHM", "PART BASS") and p in (89, 90, 101, 102):
                    inst_marker_ticks.setdefault((t_name, t_ev), set()).add(p)
                if 60 <= p <= 100:
                    playable_gem_ticks.append(t_ev)
                    inst_notes[t_name].append((t_ev, p, dur))
                elif p == 116:
                    if t_name in inst_od_starts:
                        inst_od_starts[t_name].append(t_ev)
                    if t_name in ("PART DRUMS", "PART DRUMS_2X"):
                        drum_od_intervals.append((t_name, t_ev, t_ev + dur))
                elif t_name in ("PART DRUMS", "PART DRUMS_2X") and p == 103:
                    drum_solo_intervals.append((t_name, t_ev, t_ev + dur))
                elif t_name in ("PART DRUMS", "PART DRUMS_2X") and 120 <= p <= 124:
                    drum_fill_intervals.add((t_name, t_ev, t_ev + dur))

    for (m_tname, _m_tick), m_pitches in inst_marker_ticks.items():
        if (101 in m_pitches and 102 in m_pitches) or (89 in m_pitches and 90 in m_pitches):
            forbidden_5lane_pitches += 1
            inst_forbidden_5lane[m_tname] += 1

    # Extract Track-0 time signature segments dynamically so 3/4, 6/8, 2/4, 4/4, and stitched multi-meter charts validate on true barlines
    ts_num_aud, ts_den_aud, bar_ticks_aud = 4, 4, TICKS_PER_MEASURE
    raw_ts_list_aud: list[tuple[int, int, int, int]] = []
    for ev in score.stream():
        if getattr(ev, "mtype", None) == pt.M_TIMESIG:
            try:
                n_ts: int | None = None
                d_ts: int | None = None
                if callable(getattr(ev, "numerator", None)) and callable(getattr(ev, "denominator", None)):
                    n_ts = int(ev.numerator())
                    d_ts = int(ev.denominator())
                else:
                    val_ts = getattr(ev, "value", None)
                    if isinstance(val_ts, (bytes, bytearray)) and len(val_ts) >= 2:
                        n_ts = int(val_ts[0])
                        d_ts = 1 << int(val_ts[1])
                    elif isinstance(val_ts, (tuple, list)) and len(val_ts) >= 2:
                        n_ts = int(val_ts[0])
                        rd_ts = int(val_ts[1])
                        d_ts = (
                            (1 << rd_ts)
                            if (0 <= rd_ts <= 5 and len(val_ts) >= 4)
                            else (rd_ts if rd_ts in (2, 4, 8, 16) else (1 << max(0, min(5, rd_ts))))
                        )
                if n_ts is not None and d_ts is not None and n_ts >= 2 and d_ts in (2, 4, 8, 16):
                    bt_seg = max(2 * TICKS_PER_BEAT, int(round(n_ts * (4.0 * TICKS_PER_BEAT / float(d_ts)))))
                    raw_ts_list_aud.append((max(0, int(getattr(ev, "t", 0))), n_ts, d_ts, bt_seg))
            except Exception:
                pass
    raw_ts_list_aud.sort(key=lambda x: x[0])
    if raw_ts_list_aud:
        ts_num_aud, ts_den_aud, bar_ticks_aud = raw_ts_list_aud[0][1], raw_ts_list_aud[0][2], raw_ts_list_aud[0][3]
    dedup_ts_aud: list[tuple[int, int]] = []
    for t_s, _n_s, _d_s, bt_s in raw_ts_list_aud:
        if dedup_ts_aud and dedup_ts_aud[-1][0] == t_s:
            dedup_ts_aud[-1] = (t_s, bt_s)
        else:
            dedup_ts_aud.append((t_s, bt_s))
    if not dedup_ts_aud or dedup_ts_aud[0][0] > 0:
        dedup_ts_aud.insert(0, (0, bar_ticks_aud))
    ts_seg_ticks_aud: list[int] = []
    ts_seg_bars_aud: list[int] = []
    ts_seg_bt_aud: list[int] = []
    acc_bar_aud = 0
    for idx_ts_a, (t_s, bt_s) in enumerate(dedup_ts_aud):
        if idx_ts_a > 0:
            prev_t_s = ts_seg_ticks_aud[-1]
            prev_bt_s = ts_seg_bt_aud[-1]
            acc_bar_aud += max(0, (t_s - prev_t_s) // prev_bt_s)
        ts_seg_ticks_aud.append(t_s)
        ts_seg_bars_aud.append(acc_bar_aud)
        ts_seg_bt_aud.append(bt_s)

    def _aud_bar_idx_at_tick(t_val: int) -> int:
        tv = max(0, int(t_val))
        idx_b = max(0, bisect.bisect_right(ts_seg_ticks_aud, tv) - 1)
        return ts_seg_bars_aud[idx_b] + ((tv - ts_seg_ticks_aud[idx_b]) // ts_seg_bt_aud[idx_b])

    def _aud_bar_start_tick(bar_idx: int) -> int:
        bi = max(0, int(bar_idx))
        idx_b = max(0, bisect.bisect_right(ts_seg_bars_aud, bi) - 1)
        return ts_seg_ticks_aud[idx_b] + (bi - ts_seg_bars_aud[idx_b]) * ts_seg_bt_aud[idx_b]

    endgame_od_violations = 0
    if end_tick is not None and _aud_bar_idx_at_tick(end_tick) >= 20:
        total_measures = _aud_bar_idx_at_tick(end_tick)
        solo_od_cutoff = _aud_bar_start_tick(total_measures - 8)
        unison_od_cutoff = _aud_bar_start_tick(total_measures - 12)
        od_by_measure: dict[int, set[str]] = {}
        for i_name, od_ticks in inst_od_starts.items():
            for t_od in od_ticks:
                if t_od >= solo_od_cutoff:
                    endgame_od_violations += 1
                od_by_measure.setdefault(_aud_bar_idx_at_tick(t_od), set()).add(i_name)
        for m_idx, i_set in od_by_measure.items():
            if len(i_set) >= 2 and _aud_bar_start_tick(m_idx) >= unison_od_cutoff:
                endgame_od_violations += 1

    if playable_gem_ticks:
        first_gem_tick = int(min(playable_gem_ticks))
        first_gem_sec = float(ticks_to_sec(first_gem_tick))
        first_gem_ok = first_gem_sec >= (FIRST_GEM_MIN_SEC - 1e-6)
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

    # Validate BEAT track velocity (> 40) and every measure having >= 1 downbeat (12) AND >= 1 upbeat (13)
    beat_measure_errors: list[str] = []
    if beat_pitches_list:
        sorted_bp = sorted(beat_pitches_list, key=lambda x: (x[0], x[1]))
        for bt_t, bt_p, bt_v in sorted_bp:
            if bt_v <= 40:
                beat_measure_errors.append(f"BEAT: Note {bt_p} at tick {bt_t} has illegal velocity {bt_v} <= 40")
        cur_bar_12_tick: int | None = None
        cur_bar_has_13 = False
        for bt_t, bt_p, _bt_v in sorted_bp:
            if bt_p == 12:
                if cur_bar_12_tick is not None and not cur_bar_has_13:
                    beat_measure_errors.append(
                        f"BEAT: Measure starting at tick {cur_bar_12_tick} has Downbeat (12) with 0 Upbeats (13)"
                    )
                cur_bar_12_tick = bt_t
                cur_bar_has_13 = False
            elif bt_p == 13:
                cur_bar_has_13 = True
        if cur_bar_12_tick is not None and not cur_bar_has_13:
            beat_measure_errors.append(
                f"BEAT: Final measure starting at tick {cur_bar_12_tick} has lone Downbeat (12) with 0 Upbeats (13)"
            )

    # Validate EVENTS track RB3/Magma invariants
    events_errors: list[str] = []
    if "EVENTS" in track_map.values():
        ms_ticks = [t_e for t_e, txt in events_texts if txt == "[music_start]"]
        me_ticks = [t_e for t_e, txt in events_texts if txt == "[music_end]"]
        en_ticks = [t_e for t_e, txt in events_texts if txt == "[end]"]
        if not ms_ticks:
            events_errors.append("EVENTS: Missing [music_start] marker")
        elif playable_gem_ticks and min(ms_ticks) > first_gem_tick:
            events_errors.append(
                f"EVENTS: [music_start] at tick {min(ms_ticks)} occurs after first playable gem at tick {first_gem_tick}"
            )
        if not me_ticks:
            events_errors.append("EVENTS: Missing [music_end] marker")
        if not en_ticks:
            events_errors.append("EVENTS: Missing [end] marker")
        if ms_ticks and me_ticks and en_ticks:
            if not (min(ms_ticks) <= max(me_ticks) <= max(en_ticks)):
                events_errors.append(
                    f"EVENTS: Out-of-order lifecycle markers [music_start]={min(ms_ticks)}, [music_end]={max(me_ticks)}, [end]={max(en_ticks)}"
                )
        if require_strict_rb3_events:
            ch_events = [
                (t_e, txt)
                for t_e, txt in events_texts
                if txt in ("[phrase_start]", "[phrase_end]") or txt.startswith("[lyric ")
            ]
            if ch_events:
                events_errors.append(
                    f"EVENTS: {len(ch_events)} Clone Hero lyric/phrase event(s) (e.g. '{ch_events[0][1]}') disallowed in '{out_target}' target"
                )

    # Check Drum Fill / Overdrive (no overlap OR touching) & Solo (no overlap) per drum track
    drum_fill_od_by_track: dict[str, int] = {"PART DRUMS": 0, "PART DRUMS_2X": 0}
    for f_trk, f_start, f_end in sorted(drum_fill_intervals):
        for od_trk, od_start, od_end in drum_od_intervals:
            if od_trk == f_trk and not (f_end < od_start or f_start > od_end):
                drum_fill_od_by_track[f_trk] = drum_fill_od_by_track.get(f_trk, 0) + 1
        for so_trk, so_start, so_end in drum_solo_intervals:
            if so_trk == f_trk and not (f_end <= so_start or f_start >= so_end):
                drum_fill_od_by_track[f_trk] = drum_fill_od_by_track.get(f_trk, 0) + 1
    drum_fill_od_overlaps = sum(drum_fill_od_by_track.values())

    # Check Per-Instrument & Per-Difficulty CARV Invariants
    carv_rows = []
    total_illegal_chords = 0
    total_illegal_go_triads = 0
    total_invalid_nonsustain = 0
    total_same_lane_overlaps = 0
    total_note_overlaps = 0

    for inst_name in AUDIT_INSTRUMENT_NAMES:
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

            if inst_name in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART KEYS"):
                for lane, l_notes in by_lane.items():
                    l_sorted = sorted(l_notes, key=lambda x: x[0])
                    for idx_l in range(len(l_sorted) - 1):
                        t_cur, dur_cur = l_sorted[idx_l]
                        t_nxt, _ = l_sorted[idx_l + 1]
                        if t_cur + dur_cur > t_nxt:
                            same_lane_overlaps += 1

            sorted_diff_ticks = sorted(by_tick.keys())
            if inst_name in ("PART GUITAR", "PART RHYTHM", "PART BASS") or (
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
                    if inst_name in ("PART GUITAR", "PART RHYTHM", "PART BASS") and len(set(durs)) > 1:
                        cross_lane_overlaps += 1
                if inst_name in ("PART GUITAR", "PART RHYTHM", "PART BASS") and len(lanes) == 3 and (0 in lanes and 4 in lanes):
                    illegal_go_triad_count += 1
                if _is_illegal_chord(inst_name, diff_name, lanes):
                    illegal_chord_count += 1
                if inst_name in ("PART DRUMS", "PART DRUMS_2X") and diff_name == "Easy" and (0 in lanes and len(lanes) > 1):
                    kick_paired_easy += 1

                for d_val in durs:
                    if inst_name in ("PART DRUMS", "PART DRUMS_2X"):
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

            fill_overlaps = (
                drum_fill_od_by_track.get(inst_name, 0)
                if (inst_name in ("PART DRUMS", "PART DRUMS_2X") and diff_name == "Expert")
                else 0
            )
            forb_count = inst_forbidden_5lane.get(inst_name, 0) if diff_name == "Expert" else 0
            row_ok = (
                (illegal_chord_count == 0)
                and (illegal_go_triad_count == 0)
                and (kick_paired_easy == 0)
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
    pro_keys_rows, pro_keys_errors = audit_pro_keys_tracks(score)
    if out_target == "rb3" and "PART RHYTHM" in track_map.values():
        events_errors.append("PART RHYTHM track is forbidden on strict RB3/Magma target (--target rb3)")

    vocal_rows = []
    for v_name in ("PART VOCALS", "HARM1", "HARM2", "HARM3"):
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
        and (len(pro_keys_errors) == 0)
        and (len(events_errors) == 0)
        and (len(beat_measure_errors) == 0)
    )

    return {
        "all_ok": all_ok,
        "target": out_target,
        "tempo_stats": {
            "time_signature": f"{ts_num_aud}/{ts_den_aud}",
            "ticks_per_measure": bar_ticks_aud,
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
        "pro_keys_rows": pro_keys_rows,
        "pro_keys_errors": pro_keys_errors,
        "events_errors": events_errors,
        "beat_measure_errors": beat_measure_errors,
        "cge_metrics": cge_metrics,
    }


def _resolve_audit_target(midi_path: str | None, explicit_target: str | None) -> str:
    """Resolve output target from explicit flag, `.build_manifest.json`, or `_resolved_chart_hints.json`."""
    if explicit_target:
        return normalize_output_target(explicit_target)
    if midi_path and os.path.isfile(midi_path):
        d = os.path.dirname(os.path.abspath(midi_path))
        for fn in (".build_manifest.json", "_resolved_chart_hints.json", ".polish_summary.json"):
            fp = os.path.join(d, fn)
            if os.path.isfile(fp):
                try:
                    with open(fp, "r", encoding="utf-8") as fh:
                        obj = json.load(fh)
                    if isinstance(obj, dict):
                        b_opts = obj.get("build_options") if isinstance(obj.get("build_options"), dict) else obj
                        if b_opts.get("target"):
                            return normalize_output_target(b_opts["target"])
                except Exception:
                    pass
    return DEFAULT_OUTPUT_TARGET


def audit_chart(midi_path: str, target: str | None = None) -> bool:
    """
    Run the comprehensive RB3 CARV/Magma + ChartGenEval Playability Scorecard on `midi_path`,
    print a formatted summary table, and return True if all CARV/Magma invariants pass.
    """
    out_target = _resolve_audit_target(midi_path, target)
    print(f"Auditing {midi_path} (target={out_target})...")
    try:
        score = pt.readsmf(midi_path)
    except Exception as e:
        print(f"Failed to read MIDI: {e}")
        return False

    report = compute_carv_scorecard(score, target=out_target)
    inst_rep = audit_instrument_chart_and_difficulties(
        midi_path,
        target=out_target,
        _preloaded_score=score,
        _precomputed_carv=report,
    )
    audio_sync = _measure_audio_transient_sync(midi_path, score)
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
        f"   {'Instrument':<14} | {'Diff':<6} | {'Onsets':>6} | {'Gems':>6} | {'Chords':>6} | "
        f"{'IllegalChd':>10} | {'NonSus>120t':>11} | {'Fill/OD Ovlp':>12} | {'Status':<6}"
    )
    print("   " + "-" * 93)
    for row in report["carv_rows"]:
        st = "PASS" if row["ok"] else "FAIL"
        print(
            f"   {row['instrument']:<14} | {row['difficulty']:<6} | {row['onsets']:>6} | {row['gems']:>6} | "
            f"{row['chords']:>6} | {row['illegal_chords']:>10} | {row['nonsustain_gt_120']:>11} | "
            f"{row['drum_fill_od_overlaps']:>12} | {st:<6}"
        )

    if report.get("pro_keys_rows"):
        print("\n2b. Pro Keys & Avatar Hand Animation Invariants (RB3 / YARG / Magma):")
        print(
            f"   {'Track':<18} | {'Onsets':>6} | {'Gems':>6} | {'Chords':>6} | "
            f"{'Shifts':>6} | {'OD(116)':>7} | {'Errors':>6} | {'Status':<6}"
        )
        print("   " + "-" * 93)
        for pkrow in report["pro_keys_rows"]:
            pkst = "PASS" if pkrow["ok"] else "FAIL"
            print(
                f"   {pkrow['track']:<18} | {pkrow['onsets']:>6} | {pkrow['gems']:>6} | {pkrow['chords']:>6} | "
                f"{pkrow['shifts']:>6} | {pkrow['od']:>7} | {pkrow['errors']:>6} | {pkst:<6}"
            )

    if report.get("vocal_rows"):
        print("\n2c. Stage 5 Vocal & Harmony Invariants (RB3 / YARG / Magma):")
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
    if audio_sync:
        print(
            f"   - Real Audio Sync ({audio_sync['source_audio']}, n={audio_sync['n_transients']}, {audio_sync.get('grid_subdiv', '16th')}-grid): "
            f"median={audio_sync['median_ms']:.2f} ms (bias={audio_sync.get('bias_ms', 0.0):+.2f} ms), p95={audio_sync['p95_ms']:.2f} ms"
        )

    tiers = inst_rep.get("song_ini_tiers", {})
    if tiers:
        tiers_str = ", ".join(f"{k}={v}" for k, v in tiers.items())
        print(f"\n4. Computed song.ini Difficulty Tiers (0..6):\n   {tiers_str}")

    feel_rep = inst_rep.get("human_feel") or evaluate_human_feel_and_triage(
        midi_path, out_dir=os.path.dirname(os.path.abspath(midi_path))
    )
    hf_cell = str(feel_rep.get("human_flow_cell") or feel_rep.get("status") or "unavailable")
    rl_cell = str(feel_rep.get("riff_lock_cell") or feel_rep.get("status") or "unavailable")
    print(f"\n5. Human-Feel Coach & Riff-Lock Diagnostics:")
    print(f"   - Human Flow % : {hf_cell}")
    print(f"   - Riff Lock    : {rl_cell}")
    for fp_str in feel_rep.get("friction_points", [])[:4]:
        print(f"   - Friction     : {fp_str}")
    for rec_str in feel_rep.get("recommended_adjustments", [])[:3]:
        print(f"   - Coach Advice : {rec_str}")

    drum_rep = inst_rep.get("drum_playability") or {}
    df_cell = str(drum_rep.get("drum_flow_cell") or inst_rep.get("drum_flow_cell") or "unavailable")
    if drum_rep.get("status") == "ok":
        stk_d = drum_rep.get("sticking", {})
        grv_d = drum_rep.get("groove", {})
        aud_d = drum_rep.get("audio_fidelity", {})
        print(f"\n5b. Virtual Drummer & Audio-Fidelity Playability Audit:")
        print(f"   - Drum Flow %  : {df_cell}")
        print(
            f"   - Sticking     : Xovr={stk_d.get('crossover_count', 0)}, Whip={stk_d.get('cym_tom_whip_count', 0)}, "
            f"Tele={stk_d.get('teleport_count', 0)}, Stut={stk_d.get('micro_stutter_count', 0)}, "
            f"KickBursts={stk_d.get('kick_burst_count', 0)}, UnflippedDisco={len(stk_d.get('unflipped_disco_bars', []))}"
        )
        print(
            f"   - Groove       : Crashes={grv_d.get('crash_count', 0)} ({grv_d.get('crashes_per_min', 0.0):.1f}/min), "
            f"JitterBars={len(grv_d.get('cymbal_jitter_bars', []))}, BackbeatDrops={len(grv_d.get('backbeat_drop_bars', []))}"
        )
        if aud_d.get("status") == "ok":
            print(
                f"   - Audio Match  : Kick F1={aud_d.get('kick_f1', 0.0)*100:.1f}%, "
                f"Snare F1={aud_d.get('snare_f1', 0.0)*100:.1f}%, "
                f"Crash Prec={aud_d.get('crash_acoustic_precision', 0.0)*100:.1f}%"
            )
        for dfp in drum_rep.get("friction_points", [])[:3]:
            print(f"   - Drum Friction: {dfp}")

    fk_rep = inst_rep.get("fret_keys_playability") or {}
    fk_cells = fk_rep.get("flow_cells") or inst_rep.get("fret_keys_flow_cells") or {}
    if fk_rep.get("status") == "ok":
        g_fk = fk_rep.get("guitar") or {}
        b_fk = fk_rep.get("bass") or {}
        k5_fk = fk_rep.get("keys_5lane") or {}
        pk_fk = fk_rep.get("pro_keys") or {}
        print(f"\n5c. Virtual Guitarist & Keyboardist Playability Audit:")
        if g_fk.get("status") == "ok":
            print(
                f"   - Guitar Flow %: {fk_cells.get('guitar', 'unavailable')} "
                f"(Triads={g_fk.get('triad_count', 0)}, Tele={g_fk.get('teleport_count', 0)}, IllC={g_fk.get('illegal_chord_count', 0)})"
            )
        if b_fk.get("status") == "ok":
            print(
                f"   - Bass Flow %  : {fk_cells.get('bass', 'unavailable')} "
                f"(Tele={b_fk.get('teleport_count', 0)}, IllC={b_fk.get('illegal_chord_count', 0)})"
            )
        if k5_fk.get("status") == "ok":
            print(
                f"   - 5L Keys %    : {fk_cells.get('keys_5lane', 'unavailable')} "
                f"(RPTrill={k5_fk.get('ring_pinky_trill_count', 0)}, PinkyJack={k5_fk.get('pinky_jackhammer_count', 0)})"
            )
        if pk_fk.get("status") == "ok":
            print(
                f"   - Pro Keys %   : {fk_cells.get('pro_keys', 'unavailable')} "
                f"(Imps={pk_fk.get('impossible_chord_count', 0)}, Leaps={pk_fk.get('leap_count', 0)})"
            )
        for fkp in fk_rep.get("friction_points", [])[:3]:
            print(f"   - F/K Friction : {fkp}")

    out_dir_abs = os.path.dirname(os.path.abspath(midi_path))
    if os.path.basename(midi_path).lower() == "notes.mid" and os.path.isdir(out_dir_abs):
        try:
            pol_meta = None
            pol_p = os.path.join(out_dir_abs, ".polish_summary.json")
            if os.path.isfile(pol_p):
                with open(pol_p, "r", encoding="utf-8") as pf:
                    pol_meta = json.load(pf)
            song_folder_title = os.path.basename(out_dir_abs)
            write_charter_notes_md(
                out_dir=out_dir_abs,
                song_title=song_folder_title,
                polish_summary=pol_meta,
                feel_report=feel_rep,
                song_ini_tiers=tiers,
            )
        except Exception:
            pass

    if inst_rep.get("warnings"):
        for p_warn in inst_rep["warnings"]:
            print(f"WARN (Profile): {p_warn}")
    if inst_rep.get("errors"):
        for p_err in inst_rep["errors"]:
            print(f"ERROR (Profile): {p_err}")
    if report.get("pro_keys_errors"):
        for pk_err in report["pro_keys_errors"]:
            print(f"ERROR (Pro Keys): {pk_err}")
    if report.get("vocal_errors"):
        for v_err in report["vocal_errors"]:
            print(f"ERROR (Vocals): {v_err}")
    if report.get("events_errors"):
        for ev_err in report["events_errors"]:
            print(f"ERROR (EVENTS): {ev_err}")
    if report.get("beat_measure_errors"):
        for bm_err in report["beat_measure_errors"]:
            print(f"ERROR (BEAT): {bm_err}")
    if report.get("endgame_od_violations", 0) > 0:
        print(f"ERROR (CARV): {report['endgame_od_violations']} endgame Overdrive/Unison cutoff violation(s)")
    if report.get("forbidden_5lane_pitches", 0) > 0:
        print(f"ERROR (CARV): {report['forbidden_5lane_pitches']} forbidden 5-lane pitch/velocity violation(s)")
    if report.get("range_shift_events", 0) > 0:
        print(f"ERROR (CARV): {report['range_shift_events']} disallowed [ld_range_shift] event(s) for target='{out_target}'")
    if report.get("drum_fill_od_overlaps", 0) > 0:
        print(f"ERROR (CARV): {report['drum_fill_od_overlaps']} Drum Fill / Overdrive / Solo overlap(s)")
    if report.get("total_note_overlaps", 0) > 0:
        print(f"ERROR (CARV): {report['total_note_overlaps']} overlapping gem violation(s)")
    if report.get("total_illegal_chords", 0) > 0:
        print(f"ERROR (CARV): {report['total_illegal_chords']} illegal chord/limb hit(s)")
    if report.get("total_invalid_nonsustain", 0) > 0:
        print(f"ERROR (CARV): {report['total_invalid_nonsustain']} invalid non-sustained gem duration(s)")
    print("=" * 98)

    all_passed = bool(report["all_ok"] and inst_rep["all_ok"])
    if all_passed:
        print("Audit passed.")
    print(f"transition_familiarity: {cge['transition_familiarity']:.4f}")
    print(f"human_flow_cell: {hf_cell}")
    print(f"riff_lock_cell: {rl_cell}")
    if drum_rep.get("status") == "ok":
        print(f"drum_flow_cell: {df_cell}")
    if fk_rep.get("status") == "ok":
        for ck_k, ck_lbl in (
            ("guitar", "guitar_flow_cell"),
            ("bass", "bass_flow_cell"),
            ("keys_5lane", "keys_5lane_flow_cell"),
            ("pro_keys", "pro_keys_flow_cell"),
        ):
            sub_r = fk_rep.get(ck_k) or {}
            if sub_r.get("status") == "ok":
                print(f"{ck_lbl}: {fk_cells.get(ck_k, 'unavailable')}")
    return all_passed


def _map_difficulty_score_to_tier(score_val: float) -> int:
    """Map continuous instrument complexity score onto calibrated 0..6 song.ini tier."""
    s = float(score_val)
    if s < 1.8:
        return 0
    if s < 3.0:
        return 1
    if s < 4.4:
        return 2
    if s < 5.8:
        return 3
    if s < 7.5:
        return 4
    if s < 9.5:
        return 5
    return 6


def _sliding_window_nps_95(onset_secs: list[float], window_sec: float = 2.0) -> float:
    """Compute 95th-percentile notes-per-second across active 2-second sliding windows."""
    if not onset_secs:
        return 0.0
    arr = np.sort(np.asarray(onset_secs, dtype=np.float64))
    if arr.size == 1:
        return 0.5
    win_nps: list[float] = []
    right = 0
    n = int(arr.size)
    for left in range(n):
        t0 = arr[left]
        while right < n and arr[right] < (t0 + window_sec):
            right += 1
        cnt = right - left
        if cnt > 0:
            win_nps.append(float(cnt) / float(window_sec))
    return float(np.percentile(win_nps, 95)) if win_nps else 0.0


def map_csc_score_to_tier(score_val: float) -> int:
    """Map continuous instrument complexity score onto calibrated 0..6 song.ini tier."""
    return _map_difficulty_score_to_tier(score_val)


def compute_csc_5lane_difficulty(
    score: pt.EventList,
    track_name: str,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
) -> tuple[int, dict]:
    """
    Unified Multi-Factor CSC & RBN 5-Lane Tier Calculator (`PART GUITAR`, `PART BASS`, `PART KEYS`):
      Evaluates active 2-second sliding windows of the Expert chart (MIDI 96-100 + 101/102)
      plus chord density (`dyad_ratio`, `triad_ratio`) and broken-chord sustain overlaps (`PART KEYS`),
      guaranteeing 100% identical `0..6` tier ratings across `song.ini` and `audit_report.txt`.
    """
    target_tk = None
    for ev in score.stream():
        if getattr(ev, "mtype", None) == pt.M_TRACKNAME and str(getattr(ev, "value", "")).strip() == track_name:
            target_tk = int(getattr(ev, "tk", 0))
            break
    empty_det = {
        "score": 0.0,
        "nps_95": 0.0,
        "anchor_vel": 0.0,
        "alt_strum_density": 0.0,
        "hopo_entropy": 0.0,
        "dyad_ratio": 0.0,
        "triad_ratio": 0.0,
    }
    if target_tk is None:
        return -1, empty_det

    gems_by_tick: dict[int, list[int]] = {}
    durs_by_tick: dict[int, list[int]] = {}
    hopo_101_ticks: set[int] = set()
    strum_102_ticks: set[int] = set()
    for ev in score.stream():
        if isinstance(ev, pt.NoteEvent) and int(getattr(ev, "tk", -1)) == target_tk:
            p = int(ev.n)
            t = int(ev.t)
            if 96 <= p <= 100:
                gems_by_tick.setdefault(t, []).append(p - 96)
                durs_by_tick.setdefault(t, []).append(int(ev.L))
            elif p == 101:
                hopo_101_ticks.add(t)
            elif p == 102:
                strum_102_ticks.add(t)

    if not gems_by_tick:
        return -1, empty_det

    ticks_sorted = sorted(gems_by_tick.keys())
    lanes_list = [sorted(set(gems_by_tick[t])) for t in ticks_sorted]
    ticks_arr = np.asarray(ticks_sorted, dtype=np.float64)

    if (
        beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
        and len(beat_ticks) >= 2
    ):
        bt_ticks = np.asarray(beat_ticks, dtype=np.float64)
        bt_secs = np.asarray(beat_times, dtype=np.float64)
        secs_arr = np.interp(ticks_arr, bt_ticks, bt_secs)
        over = ticks_arr > bt_ticks[-1]
        if np.any(over):
            slope = (bt_secs[-1] - bt_secs[-2]) / max(bt_ticks[-1] - bt_ticks[-2], 1.0)
            secs_arr[over] = bt_secs[-1] + (ticks_arr[over] - bt_ticks[-1]) * slope
    else:
        t2s, _ = _build_tick_to_sec_converter(score)
        secs_arr = np.asarray(t2s(ticks_arr), dtype=np.float64)

    n_on = len(ticks_sorted)
    dyads = sum(1 for lns in lanes_list if len(lns) == 2)
    triads = sum(1 for lns in lanes_list if len(lns) >= 3)
    dyad_ratio = float(dyads) / float(n_on)
    triad_ratio = float(triads) / float(n_on)

    overlap_events = 0
    if track_name == "PART KEYS":
        active_ends: list[int] = []
        for t in ticks_sorted:
            active_ends = [te for te in active_ends if te > t]
            if active_ends:
                overlap_events += 1
            for dv in durs_by_tick.get(t, []):
                active_ends.append(t + dv)
    overlap_ratio = float(overlap_events) / float(n_on)

    is_hopo = [False] * n_on
    is_strum = [True] * n_on
    allow_auto_hopo = track_name != "PART KEYS"
    for k in range(1, n_on):
        dt_t = ticks_sorted[k] - ticks_sorted[k - 1]
        single_diff = len(lanes_list[k]) == 1 and len(lanes_list[k - 1]) == 1 and lanes_list[k] != lanes_list[k - 1]
        if single_diff and (
            ticks_sorted[k] in hopo_101_ticks
            or (allow_auto_hopo and dt_t <= 160 and ticks_sorted[k] not in strum_102_ticks)
        ):
            is_hopo[k] = True
            is_strum[k] = False

    win_sec = 2.0
    step_sec = 0.5
    t_min = float(secs_arr[0])
    t_max = float(secs_arr[-1])
    starts = np.arange(t_min, max(t_min + 0.01, t_max - 0.25), step_sec)
    if starts.size == 0:
        starts = np.array([t_min], dtype=np.float64)

    win_nps = []
    win_anchor_vel = []
    win_alt_strum = []
    win_hopo_ent = []

    min_active = 2 if n_on >= 2 else 1
    is_mono_secs = bool(secs_arr.size <= 1 or np.all(secs_arr[1:] >= secs_arr[:-1]))
    if is_mono_secs:
        starts_lo = np.searchsorted(secs_arr, starts, side="left")
        starts_hi = np.searchsorted(secs_arr, starts + win_sec, side="left")
    for wi_idx, w0 in enumerate(starts):
        if is_mono_secs:
            lo_i = int(starts_lo[wi_idx])
            hi_i = int(starts_hi[wi_idx])
            if (hi_i - lo_i) < min_active:
                continue
            idxs = range(lo_i, hi_i)
        else:
            w1 = w0 + win_sec
            idxs = [int(i) for i in np.where((secs_arr >= w0) & (secs_arr < w1))[0]]
            if len(idxs) < min_active:
                continue
        win_nps.append(float(len(idxs)) / win_sec)

        anchor_disp = 0.0
        fast_strums = 0
        hopo_transitions = []
        first_lanes = lanes_list[idxs[0]]
        hand_anchor = 1 if max(first_lanes) >= 4 and min(first_lanes) >= 1 else 0
        for pos in range(1, len(idxs)):
            k_cur = idxs[pos]
            k_prv = idxs[pos - 1]
            cur_l = lanes_list[k_cur]
            prv_l = lanes_list[k_prv]
            new_anchor = hand_anchor
            if max(cur_l) > hand_anchor + 3:
                new_anchor = max(cur_l) - 3
            if min(cur_l) < new_anchor:
                new_anchor = min(cur_l)
            box_shift = float(abs(new_anchor - hand_anchor))
            hand_anchor = new_anchor
            root_diff = abs(min(cur_l) - min(prv_l))
            if len(cur_l) >= 2 and len(prv_l) >= 2:
                anchor_disp += max(box_shift, 0.50 * float(root_diff))
            elif root_diff >= 3:
                anchor_disp += max(box_shift, 0.35 * float(root_diff - 1))
            else:
                anchor_disp += box_shift

            dt_t = ticks_sorted[k_cur] - ticks_sorted[k_prv]
            dt_s = float(secs_arr[k_cur] - secs_arr[k_prv])
            if is_strum[k_cur] and is_strum[k_prv] and dt_t <= 160 and 0.0 < dt_s <= 0.155:
                fast_strums += 1
            if is_hopo[k_cur]:
                hopo_transitions.append((min(prv_l), min(cur_l)))

        win_anchor_vel.append(anchor_disp / win_sec)
        win_alt_strum.append(float(fast_strums) / float(max(1, len(idxs))))
        if len(hopo_transitions) >= 2:
            _, cnts = np.unique(np.asarray(hopo_transitions, dtype=np.int32), axis=0, return_counts=True)
            probs = cnts.astype(np.float64) / float(np.sum(cnts))
            ent = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
            hopo_ratio = float(len(hopo_transitions)) / float(max(1, len(idxs) - 1))
            win_hopo_ent.append(ent * hopo_ratio)
        else:
            win_hopo_ent.append(0.0)

    if not win_nps:
        dur_span = max(win_sec, t_max - t_min)
        nps_95 = float(n_on) / dur_span
        anchor_vel = 0.0
        alt_strum_density = 0.0
        hopo_entropy = 0.0
    else:
        nps_95 = float(np.percentile(win_nps, 95))
        anchor_vel = float(np.percentile(win_anchor_vel, 90))
        alt_strum_density = float(np.percentile(win_alt_strum, 95))
        hopo_entropy = float(np.percentile(win_hopo_ent, 90))

    score_val = (
        0.45 * nps_95
        + 0.80 * anchor_vel
        + 2.50 * alt_strum_density
        + 0.65 * hopo_entropy
        + 1.40 * dyad_ratio
        + 2.60 * triad_ratio
        + 0.90 * overlap_ratio
    )
    tier = _map_difficulty_score_to_tier(score_val)
    return tier, {
        "score": round(float(score_val), 3),
        "nps_95": round(nps_95, 3),
        "anchor_vel": round(anchor_vel, 3),
        "alt_strum_density": round(alt_strum_density, 3),
        "hopo_entropy": round(hopo_entropy, 3),
        "dyad_ratio": round(dyad_ratio, 3),
        "triad_ratio": round(triad_ratio, 3),
    }


def compute_song_ini_difficulty_tiers(
    score_or_path,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    diff_overrides: dict[str, int] | None = None,
) -> dict[str, int]:
    """
    Calculate dynamic 0..6 `song.ini` tier ratings (`-1` when track is absent or empty):
      - `diff_guitar`, `diff_bass`, `diff_drums`, `diff_drums_real`,
      - `diff_keys`, `diff_keys_real`, `diff_vocals`, `diff_vocals_harm`, `diff_band`.
    """
    score = pt.readsmf(score_or_path) if isinstance(score_or_path, str) else score_or_path
    if (
        beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
        and len(beat_ticks) == len(beat_times)
    ):
        bt_ticks = np.asarray(beat_ticks, dtype=np.float64)
        bt_secs = np.asarray(beat_times, dtype=np.float64)

        def ticks_to_sec(ticks):
            arr = np.asarray(ticks, dtype=np.float64)
            if arr.ndim == 0:
                val = float(arr)
                if val <= bt_ticks[-1]:
                    return float(np.interp(val, bt_ticks, bt_secs))
                slope = (bt_secs[-1] - bt_secs[-2]) / max(bt_ticks[-1] - bt_ticks[-2], 1.0)
                return float(bt_secs[-1] + (val - bt_ticks[-1]) * slope)
            res = np.interp(arr, bt_ticks, bt_secs)
            over = arr > bt_ticks[-1]
            if np.any(over):
                slope = (bt_secs[-1] - bt_secs[-2]) / max(bt_ticks[-1] - bt_ticks[-2], 1.0)
                res[over] = bt_secs[-1] + (arr[over] - bt_ticks[-1]) * slope
            return res
    else:
        ticks_to_sec, _ = _build_tick_to_sec_converter(score)

    track_map = _discover_tracks(score)
    by_track_evs: dict[str, list] = {}
    for ev in score.stream():
        t_name = track_map.get(int(getattr(ev, "tk", 0)), "")
        if t_name:
            by_track_evs.setdefault(t_name, []).append(ev)

    def _rate_5lane_melodic(trk_name: str) -> int:
        tier_val, _ = compute_csc_5lane_difficulty(
            score, trk_name, beat_times=beat_times, beat_ticks=beat_ticks
        )
        return int(tier_val)

    def _rate_drums() -> tuple[int, int]:
        evs = by_track_evs.get("PART DRUMS", [])
        onsets: dict[int, set[int]] = {}
        tom_markers: dict[int, set[int]] = {}
        for ev in evs:
            if isinstance(ev, pt.NoteEvent):
                p = int(ev.n)
                t_ev = int(ev.t)
                if 96 <= p <= 100:
                    onsets.setdefault(t_ev, set()).add(p - 96)
                elif 110 <= p <= 112:
                    tom_markers.setdefault(t_ev, set()).add(p)
        if not onsets:
            return -1, -1
        s_ticks = sorted(onsets.keys())
        s_secs = [float(ticks_to_sec(t)) for t in s_ticks]
        kick_secs = [float(ticks_to_sec(t)) for t in s_ticks if 0 in onsets[t]]
        nps_95 = _sliding_window_nps_95(s_secs)
        # Keep PART DRUMS 1x tier calibrated to 1x kicks (never mixing PART DRUMS_2X double-bass kicks into diff_drums)
        kick_nps_95 = _sliding_window_nps_95(kick_secs)
        n_ons = float(len(s_ticks))
        two_limb = sum(1 for t in s_ticks if len(onsets[t]) == 2) / n_ons
        three_limb = sum(1 for t in s_ticks if len(onsets[t]) >= 3) / n_ons

        cym_tom_switches = 0
        prev_is_tom: bool | None = None
        for t in s_ticks:
            ybg = [l for l in onsets[t] if l >= 2]
            if not ybg:
                continue
            tm = tom_markers.get(t, set())
            cur_is_tom = any((108 + l) in tm for l in ybg)
            if prev_is_tom is not None and cur_is_tom != prev_is_tom:
                cym_tom_switches += 1
            prev_is_tom = cur_is_tom
        span_sec = max(1.0, s_secs[-1] - s_secs[0]) if len(s_secs) >= 2 else 1.0
        switch_rate = float(cym_tom_switches) / span_sec

        base_score = 0.48 * nps_95 + 0.35 * kick_nps_95 + 1.80 * two_limb + 3.60 * three_limb
        real_score = base_score + min(0.85, 0.55 * switch_rate)
        return _map_difficulty_score_to_tier(base_score), _map_difficulty_score_to_tier(real_score)

    def _rate_pro_keys() -> int:
        evs = by_track_evs.get("PART REAL_KEYS_X", [])
        onsets: dict[int, list[int]] = {}
        shifts = 0
        for ev in evs:
            if isinstance(ev, pt.NoteEvent):
                p = int(ev.n)
                if 48 <= p <= 72:
                    onsets.setdefault(int(ev.t), []).append(p)
                elif p in PRO_KEYS_RANGE_SHIFTS:
                    shifts += 1
        if not onsets:
            return -1
        s_ticks = sorted(onsets.keys())
        s_secs = [float(ticks_to_sec(t)) for t in s_ticks]
        nps_95 = _sliding_window_nps_95(s_secs)
        n_ons = float(len(s_ticks))
        dyad_ratio = sum(1 for t in s_ticks if len(set(onsets[t])) == 2) / n_ons
        triad_ratio = sum(1 for t in s_ticks if len(set(onsets[t])) >= 3) / n_ons
        spans = [max(onsets[t]) - min(onsets[t]) for t in s_ticks if len(set(onsets[t])) >= 2]
        mean_span = float(np.mean(spans)) if spans else 0.0
        raw_score = (
            0.52 * nps_95
            + 1.65 * dyad_ratio
            + 3.10 * triad_ratio
            + 0.12 * mean_span
            + 0.35 * float(max(0, shifts - 1))
        )
        return _map_difficulty_score_to_tier(raw_score)

    def _rate_vocals(trk_name: str) -> int:
        evs = by_track_evs.get(trk_name, [])
        talkie_ticks_v: set[int] = set()
        for ev in evs:
            mt_v = getattr(ev, "mtype", None)
            if mt_v in (pt.M_LYRIC, pt.M_TEXT):
                lyr_s = str(getattr(ev, "value", "")).strip()
                if lyr_s and not lyr_s.startswith("[") and lyr_s.endswith(("#", "^")):
                    talkie_ticks_v.add(int(getattr(ev, "t", 0)))
        notes = sorted(
            [(int(ev.t), int(ev.n)) for ev in evs if isinstance(ev, pt.NoteEvent) and 36 <= int(ev.n) <= 83],
            key=lambda x: x[0],
        )
        if not notes:
            return -1
        secs = [float(ticks_to_sec(t)) for t, _ in notes]
        nps_95 = _sliding_window_nps_95(secs)
        pitched_notes = [(t, p) for t, p in notes if t not in talkie_ticks_v]
        pitched_secs = [float(ticks_to_sec(t)) for t, _ in pitched_notes]
        pitch_jumps = [
            abs(pitched_notes[i][1] - pitched_notes[i - 1][1])
            for i in range(1, len(pitched_notes))
            if (pitched_secs[i] - pitched_secs[i - 1]) <= 1.2
        ]
        mean_jump = float(np.mean(pitch_jumps)) if pitch_jumps else 0.0
        raw_score = 0.75 * nps_95 + 0.35 * mean_jump
        return _map_difficulty_score_to_tier(raw_score)

    overrides = diff_overrides or {}
    diff_guitar = (
        int(overrides["diff_guitar"])
        if overrides.get("diff_guitar") is not None
        else _rate_5lane_melodic("PART GUITAR")
    )
    diff_rhythm = (
        int(overrides["diff_rhythm"])
        if overrides.get("diff_rhythm") is not None
        else _rate_5lane_melodic("PART RHYTHM")
    )
    diff_bass = (
        int(overrides["diff_bass"])
        if overrides.get("diff_bass") is not None
        else _rate_5lane_melodic("PART BASS")
    )
    diff_drums, diff_drums_real = _rate_drums()
    diff_keys = _rate_5lane_melodic("PART KEYS")
    diff_keys_real = _rate_pro_keys()
    diff_vocals = _rate_vocals("PART VOCALS")
    diff_h1 = _rate_vocals("HARM1")
    diff_h2 = _rate_vocals("HARM2")
    diff_vocals_harm = max(diff_h1, diff_h2) if diff_h2 >= 0 else -1

    # Represent Keys once via max(5-lane, Pro Keys) so Keys is never double-weighted in diff_band
    diff_keys_band = max(diff_keys, diff_keys_real)
    active_band = [
        t_val
        for t_val in (diff_guitar, diff_bass, diff_drums, diff_keys_band, diff_vocals)
        if t_val >= 0
    ]
    if active_band:
        band_float = 0.65 * float(np.mean(active_band)) + 0.35 * float(max(active_band))
        diff_band = int(np.clip(int(round(band_float)), 0, 6))
    else:
        diff_band = -1

    tiers_out = {
        "diff_guitar": diff_guitar,
        "diff_bass": diff_bass,
        "diff_drums": diff_drums,
        "diff_drums_real": diff_drums_real,
        "diff_keys": diff_keys,
        "diff_keys_real": diff_keys_real,
        "diff_vocals": diff_vocals,
        "diff_vocals_harm": diff_vocals_harm,
        "diff_band": diff_band,
    }
    if diff_rhythm >= 0:
        tiers_out["diff_rhythm"] = diff_rhythm
    return tiers_out


def audit_instrument_chart_and_difficulties(
    score_or_path,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    rbn_strict_pro_keys: bool | None = None,
    allow_yarg_ld_range_shift: bool = False,
    drums_dial: int | None = None,
    pro_keys_dial: int | None = None,
    target: str | None = None,
    _preloaded_score: pt.EventList | None = None,
    _precomputed_carv: dict | None = None,
) -> dict:
    """
    Comprehensive per-instrument & EMHX difficulty validator checking generated charts against
    `EXPERT_CHARTING_RULES` and `DIFFICULTY_REDUCTION_PROFILES` (`charting_rules_and_profiles.py`),
    plus dynamic `0..6` `song.ini` tier computation (`compute_song_ini_difficulty_tiers`).
    """
    out_target = _resolve_audit_target(score_or_path if isinstance(score_or_path, str) else None, target)
    if OUTPUT_TARGET_PROFILES[out_target]["emit_yarg_ld_range_shift"]:
        allow_yarg_ld_range_shift = True
    global_errors: list[str] = []
    warnings: list[str] = []
    instrument_errors: dict[str, list[str]] = {}

    def _add_inst_err(inst: str, msg: str) -> None:
        instrument_errors.setdefault(inst, []).append(f"{inst}: {msg}")

    tpqn = TPQN
    manifest_drums_dial: int | None = None
    manifest_pro_keys_dial: int | None = None
    if isinstance(score_or_path, str):
        if drums_dial is None or pro_keys_dial is None:
            manifest_cand = os.path.join(os.path.dirname(os.path.abspath(score_or_path)), ".build_manifest.json")
            if os.path.isfile(manifest_cand):
                try:
                    with open(manifest_cand, "r", encoding="utf-8") as mf_f:
                        m_obj = json.load(mf_f)
                    b_opts = (
                        m_obj.get("build_options")
                        if (isinstance(m_obj, dict) and isinstance(m_obj.get("build_options"), dict))
                        else (m_obj if isinstance(m_obj, dict) else None)
                    )
                    if isinstance(b_opts, dict):
                        if b_opts.get("drums_dial") is not None:
                            manifest_drums_dial = clamp_instrument_dial(b_opts.get("drums_dial"))
                        if b_opts.get("pro_keys_dial") is not None:
                            manifest_pro_keys_dial = clamp_instrument_dial(b_opts.get("pro_keys_dial"))
                except Exception:
                    pass
        tpqn = _read_midi_tpqn_fast(score_or_path)
        score = _preloaded_score if _preloaded_score is not None else pt.readsmf(score_or_path)
    else:
        score = score_or_path
        raw_tpqn = getattr(score, "ticks_per_quarter", getattr(score, "tpqn", None))
        if raw_tpqn is not None:
            tpqn = int(raw_tpqn)

    if tpqn != TPQN:
        global_errors.append(f"TPQN must be strictly {TPQN} ticks per quarter note, got {tpqn}")

    ticks_to_sec, tempos_bpm = _build_tick_to_sec_converter(score)
    tempo_evs = sorted(
        [(int(ev.t), float(ev.value)) for ev in score.stream() if getattr(ev, "mtype", None) == pt.M_TEMPO],
        key=lambda x: x[0],
    )

    def _bpm_at_tick(tick_q: int) -> float:
        cur = tempo_evs[0][1] if tempo_evs else 120.0
        for t_ev, b_val in tempo_evs:
            if t_ev <= tick_q:
                cur = b_val
            else:
                break
        return float(cur)

    bpm_min = float(min(tempos_bpm)) if tempos_bpm else 120.0
    bpm_max = float(max(tempos_bpm)) if tempos_bpm else 120.0
    if bpm_min < MIN_BPM - 1e-3 or bpm_max > MAX_BPM + 1e-3:
        global_errors.append(
            f"Tempo outside [{MIN_BPM:.1f}, {MAX_BPM:.1f}] BPM bounds (min={bpm_min:.2f}, max={bpm_max:.2f})"
        )

    track_map = _discover_tracks(score)
    if out_target == "rb3" and "PART RHYTHM" in track_map.values():
        global_errors.append("PART RHYTHM track is forbidden on strict RB3/Magma target (--target rb3)")
    by_track: dict[str, list] = {}
    playable_gem_ticks: list[int] = []
    for ev in score.stream():
        tk_num = int(getattr(ev, "tk", 0))
        t_name = track_map.get(tk_num, "")
        if not t_name:
            continue
        by_track.setdefault(t_name, []).append(ev)
        if isinstance(ev, pt.NoteEvent):
            p = int(ev.n)
            if (
                (t_name in AUDIT_INSTRUMENT_NAMES and 60 <= p <= 100)
                or (t_name in PRO_KEYS_TRACKS and 48 <= p <= 72)
                or (t_name in ("PART VOCALS", "HARM1", "HARM2", "HARM3") and 36 <= p <= 83)
            ):
                playable_gem_ticks.append(int(ev.t))

    if playable_gem_ticks:
        first_gem_tick = int(min(playable_gem_ticks))
        first_gem_sec = float(ticks_to_sec(first_gem_tick))
        if first_gem_sec < (HARD_MIN_FIRST_GEM_SEC - 1e-6):
            global_errors.append(
                f"First playable gem at {first_gem_sec:.4f}s (tick {first_gem_tick}) violates hard {HARD_MIN_FIRST_GEM_SEC:.2f}s floor"
            )
        elif first_gem_sec < RECOMMENDED_FIRST_GEM_SEC:
            warnings.append(
                f"First playable gem at {first_gem_sec:.2f}s is below recommended {RECOMMENDED_FIRST_GEM_SEC:.2f}s RB3 Audition Mode safety buffer"
            )

    # ------------------------------------------------------------------
    # 1. PART GUITAR, PART RHYTHM & PART BASS
    # ------------------------------------------------------------------
    for gb_name in ("PART GUITAR", "PART RHYTHM", "PART BASS"):
        if gb_name not in by_track:
            continue
        evs = by_track[gb_name]
        is_bass = gb_name == "PART BASS"
        notes_by_diff: dict[str, list[tuple[int, int, int]]] = {d: [] for d in DIFF_RANGES}
        open_notes_exp: list[int] = []
        hopo_101_ticks: set[int] = set()
        markers_by_tick: dict[int, set[int]] = {}

        for ev in evs:
            t_ev = int(getattr(ev, "t", 0))
            if getattr(ev, "mtype", None) == pt.M_TEXT or getattr(ev, "htype", None) == pt.M_TEXT:
                txt = str(getattr(ev, "value", "")).strip()
                if "ld_range_shift" in txt and not allow_yarg_ld_range_shift:
                    _add_inst_err(gb_name, f"Disallowed [ld_range_shift] text event '{txt}' at tick {t_ev} in strict RB3 mode")
            elif isinstance(ev, pt.NoteEvent):
                p = int(ev.n)
                dur = int(ev.L)
                vel = int(getattr(ev, "v", DEFAULT_VELOCITY))
                if vel <= 40:
                    _add_inst_err(gb_name, f"Velocity {vel} <= 40 on MIDI pitch {p} at tick {t_ev}")
                if p in (65, 66, 77, 78):
                    _add_inst_err(gb_name, f"Illegal Medium/Easy Forced HOPO/Strum marker (MIDI {p}) at tick {t_ev}")
                if is_bass and p in (90, 102):
                    _add_inst_err(gb_name, f"Forbidden Force Strum marker (MIDI {p}) on PART BASS at tick {t_ev}")
                if p in (89, 90, 101, 102):
                    markers_by_tick.setdefault(t_ev, set()).add(p)
                    if p == 101:
                        hopo_101_ticks.add(t_ev)
                if p == 104:
                    open_notes_exp.append(t_ev)
                for d_name, (p_lo, p_hi) in DIFF_RANGES.items():
                    if p_lo <= p <= p_hi:
                        notes_by_diff[d_name].append((t_ev, p - p_lo, dur))

        exp_by_tick: dict[int, list[int]] = {}
        for t_ev, ln, _ in notes_by_diff["Expert"]:
            exp_by_tick.setdefault(t_ev, []).append(ln)
        hard_by_tick: dict[int, list[int]] = {}
        for t_ev, ln, _ in notes_by_diff["Hard"]:
            hard_by_tick.setdefault(t_ev, []).append(ln)
        open_exp_set = set(open_notes_exp)
        hopo_89_ticks = {t_mk for t_mk, m_set in markers_by_tick.items() if 89 in m_set}

        for t_mk, m_set in sorted(markers_by_tick.items()):
            if (101 in m_set and 102 in m_set) or (89 in m_set and 90 in m_set):
                _add_inst_err(gb_name, f"Conflicting Force HOPO and Force Strum markers at tick {t_mk}")
            if (m_set & {101, 102}) and (t_mk not in exp_by_tick) and (t_mk not in open_exp_set):
                _add_inst_err(
                    gb_name,
                    f"Orphaned Expert Force HOPO/Strum marker {sorted(m_set & {101, 102})} without Expert gem at tick {t_mk}",
                )
            if (m_set & {89, 90}) and (t_mk not in hard_by_tick):
                _add_inst_err(
                    gb_name,
                    f"Orphaned Hard Force HOPO/Strum marker {sorted(m_set & {89, 90})} without Hard gem at tick {t_mk}",
                )

        # EMHX onset monotonicity check on PART GUITAR & PART BASS across populated difficulties
        gb_onset_counts = {
            d_nm: len({t_v for t_v, _, _ in notes_by_diff[d_nm]} | (open_exp_set if d_nm == "Expert" else set()))
            for d_nm in ("Expert", "Hard", "Medium", "Easy")
        }
        for hi_d, lo_d in (("Expert", "Hard"), ("Hard", "Medium"), ("Medium", "Easy")):
            if gb_onset_counts[hi_d] > 0 and gb_onset_counts[lo_d] > 0 and gb_onset_counts[hi_d] < gb_onset_counts[lo_d]:
                _add_inst_err(
                    gb_name,
                    f"EMHX onset count inversion ({hi_d}={gb_onset_counts[hi_d]} < {lo_d}={gb_onset_counts[lo_d]})",
                )

        if is_bass and open_notes_exp:
            for t_op in open_notes_exp:
                if t_op in exp_by_tick:
                    _add_inst_err(gb_name, f"Forbidden Open Note (104) stacked with colored fret(s) at tick {t_op}")
            all_exp_events = sorted(
                [(t_op, -1) for t_op in set(open_notes_exp)]
                + [(t_f, exp_by_tick[t_f][0]) for t_f in exp_by_tick if t_f not in set(open_notes_exp)],
                key=lambda x: x[0],
            )
            for idx_o in range(1, len(all_exp_events)):
                t_prev_o, l_prev_o = all_exp_events[idx_o - 1]
                t_cur_o, l_cur_o = all_exp_events[idx_o]
                if l_prev_o == -1 and l_cur_o == -1 and t_cur_o in hopo_101_ticks:
                    _add_inst_err(
                        gb_name,
                        f"Consecutive Open Note HOPO (101) without intervening fretted note at ticks {t_prev_o} -> {t_cur_o}",
                    )

        expert_colors = sorted({ln for _, ln, _ in notes_by_diff["Expert"]})
        for d_name, d_notes in notes_by_diff.items():
            if not d_notes:
                continue
            by_t: dict[int, list[int]] = {}
            durs_t: dict[int, list[int]] = {}
            for t_ev, ln, dur in d_notes:
                by_t.setdefault(t_ev, []).append(ln)
                durs_t.setdefault(t_ev, []).append(dur)
            s_ticks = sorted(by_t.keys())
            diff_colors = sorted({ln for _, ln, _ in d_notes})

            # RBN Lane Consistency check (when difficulty has enough onsets to represent every Expert color)
            if d_name != "Expert" and len(s_ticks) >= len(expert_colors):
                missing_c = sorted(set(expert_colors) - set(diff_colors))
                if missing_c:
                    _add_inst_err(gb_name, f"{d_name} violates RBN Lane Consistency; missing Expert lane(s) {missing_c}")

            for idx_t, t_cur in enumerate(s_ticks):
                lanes = sorted(set(by_t[t_cur]))
                durs = durs_t[t_cur]
                if d_name == "Expert" and t_cur in hopo_101_ticks:
                    has_earlier_open = any(t_op < t_cur for t_op in open_exp_set)
                    if idx_t == 0 and not has_earlier_open:
                        _add_inst_err(gb_name, f"Expert Force HOPO (101) placed on first gem at tick {t_cur}")
                    elif idx_t > 0:
                        t_prv = s_ticks[idx_t - 1]
                        has_between_open = any(t_prv < t_op < t_cur for t_op in open_exp_set)
                        if not has_between_open and lanes == sorted(set(by_t[t_prv])):
                            _add_inst_err(
                                gb_name,
                                f"Expert Force HOPO (101) on consecutive identical lane(s) {lanes} at tick {t_cur}",
                            )
                elif d_name == "Hard" and t_cur in hopo_89_ticks:
                    if idx_t == 0:
                        _add_inst_err(gb_name, f"Hard Force HOPO (89) placed on first gem at tick {t_cur}")
                    elif lanes == sorted(set(by_t[s_ticks[idx_t - 1]])):
                        _add_inst_err(
                            gb_name,
                            f"Hard Force HOPO (89) on consecutive identical lane(s) {lanes} at tick {t_cur}",
                        )
                if len(lanes) > 1 and len(set(durs)) > 1:
                    _add_inst_err(gb_name, f"{d_name} chord at tick {t_cur} has mismatched member durations {durs}")
                if idx_t + 1 < len(s_ticks):
                    t_nxt = s_ticks[idx_t + 1]
                    max_d = max(durs)
                    if t_cur + max_d > t_nxt:
                        _add_inst_err(gb_name, f"{d_name} overlapping gem across ticks {t_cur} -> {t_nxt}")
                    elif max_d > TICKS_8TH:
                        gap_sec_gb = float(ticks_to_sec(t_nxt)) - float(ticks_to_sec(t_cur + max_d))
                        if gap_sec_gb < 0.073:
                            _add_inst_err(
                                gb_name,
                                f"{d_name} sustain at tick {t_cur} (L={max_d}) leaves {gap_sec_gb * 1000.0:.1f} ms (< 75 ms floor) before {t_nxt}",
                            )
                        loc_bpm_s = max(_bpm_at_tick(t_cur), _bpm_at_tick(max(t_cur, t_nxt - TICKS_16TH)))
                        req_gap_gb = get_guitar_sustain_gap_ticks(loc_bpm_s, d_name.upper())
                        if t_cur + max_d > t_nxt - req_gap_gb:
                            warnings.append(
                                f"{gb_name}: {d_name} sustain at tick {t_cur} (L={max_d}) leaves < {req_gap_gb}t CAT gap before {t_nxt}"
                            )
                        req_min_gb = get_guitar_sustain_min_ticks(loc_bpm_s)
                        min_post_gap_gb = max(241, req_min_gb - req_gap_gb)
                        if max_d < min_post_gap_gb - 1:
                            warnings.append(
                                f"{gb_name}: {d_name} sustain at tick {t_cur} (L={max_d}) below {min_post_gap_gb}t post-gap CAT floor at {loc_bpm_s:.0f} BPM"
                            )
                if len(lanes) == 3 and (0 in lanes and 4 in lanes):
                    _add_inst_err(gb_name, f"{d_name} forbidden G+O 3-note chord {lanes} at tick {t_cur}")
                if _is_illegal_chord(gb_name, d_name, lanes):
                    _add_inst_err(gb_name, f"{d_name} illegal chord {lanes} at tick {t_cur}")
                gb_med_bpm_cap = float(DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"]["MEDIUM"]["retain_hard_chords_below_bpm"])
                if d_name == "Medium" and len(lanes) > 1 and _bpm_at_tick(t_cur) >= gb_med_bpm_cap:
                    _add_inst_err(
                        gb_name,
                        f"Medium retains chord {lanes} at tick {t_cur} at {_bpm_at_tick(t_cur):.1f} BPM (>= {gb_med_bpm_cap:.0f} BPM single-note cap)",
                    )
                for dv in durs:
                    if dv < TICKS_64TH or (TICKS_16TH < dv <= TICKS_8TH):
                        _add_inst_err(
                            gb_name,
                            f"{d_name} invalid non-sustained/triplet gem duration {dv} ticks at tick {t_cur} (must be 30..120 or >240 sustain)",
                        )

            # Active Fret Window checks derived from DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"]
            if d_name in ("Medium", "Easy") and len(s_ticks) >= 6:
                gb_d_prof = DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"][d_name.upper()]
                rest_split = int(gb_d_prof["min_rest_before_window_shift_ticks"])
                max_span = int(gb_d_prof["active_fret_count"]) - 1
                color_totals: dict[int, int] = {}
                for t_c in s_ticks:
                    for ln in set(by_t[t_c]):
                        color_totals[ln] = color_totals.get(ln, 0) + 1
                phrases: list[list[int]] = []
                for t_c in s_ticks:
                    if not phrases or (t_c - phrases[-1][-1]) >= rest_split:
                        phrases.append([t_c])
                    else:
                        phrases[-1].append(t_c)
                for p_ticks in phrases:
                    if len(p_ticks) < 4:
                        continue
                    p_counts: dict[int, int] = {}
                    for pt_i in p_ticks:
                        for ln in set(by_t[pt_i]):
                            p_counts[ln] = p_counts.get(ln, 0) + 1
                    # Exclude single isolated Lane-Consistency anchor occurrences (`color_totals[c] <= 2` and `p_counts[c] == 1`)
                    core_lanes = sorted(
                        c for c, cnt in p_counts.items() if not (cnt == 1 and color_totals.get(c, 0) <= 2)
                    )
                    if len(core_lanes) >= 2 and (core_lanes[-1] - core_lanes[0]) > max_span:
                        _add_inst_err(
                            gb_name,
                            f"{d_name} phrase [{p_ticks[0]}..{p_ticks[-1]}] spans lanes {core_lanes} (exceeds {max_span + 1}-fret active window)",
                        )

    # ------------------------------------------------------------------
    # 2. PART DRUMS & PART DRUMS_2X
    # ------------------------------------------------------------------
    for drm_name in ("PART DRUMS", "PART DRUMS_2X"):
        if drm_name not in by_track:
            continue
        evs = by_track[drm_name]
        notes_by_diff: dict[str, list[tuple[int, int, int]]] = {d: [] for d in DIFF_RANGES}
        tom_spans: dict[int, list[tuple[int, int]]] = {2: [], 3: [], 4: []}
        tom_exact: dict[tuple[int, int], int] = {}
        mix_texts: list[tuple[int, str]] = []
        fills_by_span: dict[tuple[int, int], set[int]] = {}
        od_spans: list[tuple[int, int]] = []
        solo_spans: list[tuple[int, int]] = []
        roll_126_spans: list[tuple[int, int]] = []
        roll_127_spans: list[tuple[int, int]] = []

        for ev in evs:
            if getattr(ev, "mtype", None) == pt.M_TEXT or getattr(ev, "htype", None) == pt.M_TEXT:
                raw_tx = getattr(ev, "value", "")
                tx_str = raw_tx.decode("utf-8", "ignore").strip() if isinstance(raw_tx, bytes) else str(raw_tx).strip()
                if tx_str.startswith("[mix "):
                    mix_texts.append((int(getattr(ev, "t", 0)), tx_str))
            elif isinstance(ev, pt.NoteEvent):
                t_ev = int(ev.t)
                p = int(ev.n)
                dur = int(ev.L)
                vel = int(getattr(ev, "v", DEFAULT_VELOCITY))
                if vel <= 40:
                    _add_inst_err(drm_name, f"Velocity {vel} <= 40 on MIDI pitch {p} at tick {t_ev}")
                if 110 <= p <= 112:
                    tom_spans[p - 108].append((t_ev, t_ev + max(dur, 1)))
                    tom_exact[(t_ev, p - 108)] = dur
                elif 120 <= p <= 124:
                    fills_by_span.setdefault((t_ev, t_ev + dur), set()).add(p)
                elif p == 116:
                    od_spans.append((t_ev, t_ev + dur))
                elif p == 103:
                    solo_spans.append((t_ev, t_ev + dur))
                elif p == 126:
                    roll_126_spans.append((t_ev, t_ev + dur))
                elif p == 127:
                    roll_127_spans.append((t_ev, t_ev + dur))
                for d_name, (p_lo, p_hi) in DIFF_RANGES.items():
                    if p_lo <= p <= p_hi:
                        if dur < TICKS_64TH or dur > TICKS_16TH:
                            _add_inst_err(
                                drm_name,
                                f"{d_name} drum gem duration {dur} ticks at tick {t_ev} violates [30, 120] cap",
                            )
                        notes_by_diff[d_name].append((t_ev, p - p_lo, dur))

        # Pro Tom marker hygiene: zero orphan markers & exact duration (or valid multi-gem span) match against gems
        diff_gem_durs: dict[str, dict[tuple[int, int], int]] = {}
        lane_gem_ends: dict[int, set[int]] = {2: set(), 3: set(), 4: set()}
        lane_gem_starts: dict[int, list[int]] = {2: [], 3: [], 4: []}
        for d_name, d_list in notes_by_diff.items():
            diff_gem_durs[d_name] = {(t_g, l_g): dur_g for t_g, l_g, dur_g in d_list}
            for t_g, l_g, dur_g in d_list:
                if l_g in lane_gem_ends:
                    lane_gem_ends[l_g].add(t_g + dur_g)
                    lane_gem_starts[l_g].append(t_g)
        for l_k in lane_gem_starts:
            lane_gem_starts[l_k] = sorted(set(lane_gem_starts[l_k]))
        for (t_tm, ln_tm), d_tm in sorted(tom_exact.items()):
            covered_starts = [
                ts for ts in lane_gem_starts.get(ln_tm, ()) if t_tm <= ts < (t_tm + max(d_tm, 1))
            ]
            has_any_gem = any((t_tm, ln_tm) in diff_gem_durs[df] for df in DIFF_RANGES) or bool(covered_starts)
            if not has_any_gem:
                _add_inst_err(
                    drm_name,
                    f"Orphan Pro Tom marker ({108 + ln_tm}) at tick {t_tm} without matching gem",
                )
            elif (t_tm, ln_tm) in diff_gem_durs["Expert"]:
                d_exp = diff_gem_durs["Expert"][(t_tm, ln_tm)]
                if d_exp != d_tm:
                    is_valid_span = (
                        d_tm > d_exp
                        and len(covered_starts) >= 2
                        and (t_tm + d_tm) in lane_gem_ends.get(ln_tm, set())
                    )
                    if not is_valid_span:
                        _add_inst_err(
                            drm_name,
                            f"Pro Tom marker ({108 + ln_tm}) duration {d_tm}t != Expert gem duration {d_exp}t at tick {t_tm}",
                        )

        # Disco Flip [mix 3 drums0d] / [mix 3 drums0] pairing check
        mix_texts.sort(key=lambda x: x[0])
        open_disco_t: int | None = None
        for t_mx, tx_mx in mix_texts:
            low_mx = tx_mx.lower()
            if "drums0d" in low_mx:
                if not low_mx.startswith("[mix 3 "):
                    _add_inst_err(drm_name, f"Non-Expert Disco Flip marker '{tx_mx}' at tick {t_mx}")
                elif open_disco_t is not None:
                    _add_inst_err(drm_name, f"Nested/unclosed [mix 3 drums0d] at tick {t_mx} (previous opened at {open_disco_t})")
                else:
                    open_disco_t = t_mx
            elif low_mx == "[mix 3 drums0]":
                if open_disco_t is not None:
                    open_disco_t = None
        if open_disco_t is not None:
            _add_inst_err(drm_name, f"Unclosed [mix 3 drums0d] opened at tick {open_disco_t} without matching [mix 3 drums0]")

        # EMHX onset monotonicity check (compare adjacent populated difficulties)
        diff_onset_counts = {
            df: len({t_g for t_g, _, _ in notes_by_diff[df]})
            for df in ("Expert", "Hard", "Medium", "Easy")
        }
        for hi_df, lo_df in (("Expert", "Hard"), ("Hard", "Medium"), ("Medium", "Easy")):
            if diff_onset_counts[hi_df] > 0 and diff_onset_counts[lo_df] > 0:
                if diff_onset_counts[hi_df] < diff_onset_counts[lo_df]:
                    _add_inst_err(
                        drm_name,
                        f"EMHX onset count inversion ({hi_df}={diff_onset_counts[hi_df]} < {lo_df}={diff_onset_counts[lo_df]})",
                    )
                    break

        fill_intervals = sorted(fills_by_span.keys())
        bar_ticks_fill = int(
            (_precomputed_carv or {}).get("tempo_stats", {}).get("ticks_per_measure")
            or TICKS_PER_MEASURE
        )
        if bar_ticks_fill <= 0:
            bar_ticks_fill = TICKS_PER_MEASURE
        exp_gem_ticks_sorted = sorted({t_g for t_g, _, _ in notes_by_diff["Expert"]})
        for f_start, f_end in fill_intervals:
            if len(fills_by_span[(f_start, f_end)]) != 5:
                _add_inst_err(drm_name, f"Incomplete Drum Fill at [{f_start}, {f_end}): pitches {sorted(fills_by_span[(f_start, f_end)])}")
            for od_s, od_e in od_spans:
                if not (f_end < od_s or f_start > od_e):
                    _add_inst_err(drm_name, f"Drum Fill [{f_start}, {f_end}) overlaps/touches Overdrive [{od_s}, {od_e})")
            for so_s, so_e in solo_spans:
                if not (f_end <= so_s or f_start >= so_e):
                    _add_inst_err(drm_name, f"Drum Fill [{f_start}, {f_end}) overlaps Drum Solo [{so_s}, {so_e})")
            if exp_gem_ticks_sorted and f_end < exp_gem_ticks_sorted[-1]:
                nxt_idx = bisect.bisect_left(exp_gem_ticks_sorted, f_end)
                if nxt_idx < len(exp_gem_ticks_sorted):
                    rest_after = exp_gem_ticks_sorted[nxt_idx] - f_end
                    if rest_after >= 2 * bar_ticks_fill:
                        warnings.append(
                            f"{drm_name}: Drum Fill [{f_start}, {f_end}) precedes a >=2-bar full drum rest ({rest_after}t)"
                        )

        def _in_fill(tick_q: int) -> bool:
            return any(fs <= tick_q < fe for fs, fe in fill_intervals)

        def _is_cym(tick_q: int, lane_q: int) -> bool:
            if lane_q not in (2, 3, 4):
                return False
            return not any(s_t <= tick_q < e_t for s_t, e_t in tom_spans.get(lane_q, ()))

        # Expert roll-lane subdivision cap (>= 60t = 32nd note) & single-pad invariant on MIDI 126
        exp_hand_by_t: dict[int, set[int]] = {}
        for t_ev, ln, _ in notes_by_diff["Expert"]:
            if ln > 0:
                exp_hand_by_t.setdefault(t_ev, set()).add(ln)
        exp_hand_ticks = sorted(exp_hand_by_t.keys())
        for r_s, r_e in roll_126_spans:
            in_r = [t for t in exp_hand_ticks if r_s <= t < r_e]
            pads = {ln for t in in_r for ln in exp_hand_by_t[t]}
            if len(pads) > 1:
                _add_inst_err(drm_name, f"Single-pad roll lane (126) [{r_s}, {r_e}) spans multiple pads {sorted(pads)}")
            for i_r in range(1, len(in_r)):
                if (in_r[i_r] - in_r[i_r - 1]) < TICKS_32ND:
                    _add_inst_err(
                        drm_name,
                        f"Roll lane (126) [{r_s}, {r_e}) contains sub-32nd subdivision ({in_r[i_r] - in_r[i_r - 1]} ticks < 60)",
                    )
                    break
        for r_s, r_e in roll_127_spans:
            in_r = [t for t in exp_hand_ticks if r_s <= t < r_e]
            for i_r in range(1, len(in_r)):
                if (in_r[i_r] - in_r[i_r - 1]) < TICKS_32ND:
                    _add_inst_err(
                        drm_name,
                        f"Special roll lane (127) [{r_s}, {r_e}) contains sub-32nd subdivision ({in_r[i_r] - in_r[i_r - 1]} ticks < 60)",
                    )
                    break

        # Detect dominant quarter-note phase on Expert for off-phase grid compatibility
        # (Use PART DRUMS 1x Expert ticks for PART DRUMS_2X so 2x 16th-note double-bass kicks do not skew phase)
        phase_src_evs = by_track.get("PART DRUMS", evs) if drm_name == "PART DRUMS_2X" else evs
        exp_all_t = sorted(
            {
                int(e_p.t)
                for e_p in phase_src_evs
                if isinstance(e_p, pt.NoteEvent) and 96 <= int(e_p.n) <= 100
            }
        )
        mod0 = sum(1 for t in exp_all_t if (t % TICKS_8TH) == 0)
        mod120 = sum(1 for t in exp_all_t if (t % TICKS_8TH) == TICKS_16TH)
        drum_8th_phase = TICKS_16TH if (mod120 >= 3 * max(mod0, 1)) else 0
        if drum_8th_phase == TICKS_16TH:
            q120 = sum(1 for t in exp_all_t if (t % TICKS_QUARTER) == 120)
            q360 = sum(1 for t in exp_all_t if (t % TICKS_QUARTER) == 360)
            quarter_phase = 120 if q120 >= q360 else 360
        else:
            quarter_phase = 0

        # Build musical tom-fill spans (>= 3 consecutive Pro Tom hits with dt <= 240t) for Hard kick warnings
        all_tom_ticks = sorted({t_tm for t_tm, _ln_tm in tom_exact.keys()})
        musical_tom_fill_spans: list[tuple[int, int]] = []
        if len(all_tom_ticks) >= 3:
            run_tf = [all_tom_ticks[0]]
            for tt_i in all_tom_ticks[1:]:
                if (tt_i - run_tf[-1]) <= TICKS_8TH:
                    run_tf.append(tt_i)
                else:
                    if len(run_tf) >= 3:
                        musical_tom_fill_spans.append((run_tf[0], run_tf[-1]))
                    run_tf = [tt_i]
            if len(run_tf) >= 3:
                musical_tom_fill_spans.append((run_tf[0], run_tf[-1]))

        det_d_dial_h = _detect_drums_dial_from_tracks(by_track)
        eff_d_dial_h = clamp_instrument_dial(
            drums_dial
            if drums_dial is not None
            else (
                det_d_dial_h
                if det_d_dial_h is not None
                else (manifest_drums_dial if manifest_drums_dial is not None else DEFAULT_INSTRUMENT_DIAL)
            )
        )

        for d_name, d_notes in notes_by_diff.items():
            if not d_notes:
                continue
            by_t: dict[int, list[int]] = {}
            for t_ev, ln, _ in d_notes:
                by_t.setdefault(t_ev, []).append(ln)
            s_ticks = sorted(by_t.keys())
            for t_cur in s_ticks:
                lanes = sorted(set(by_t[t_cur]))
                if _is_illegal_chord(drm_name, d_name, lanes):
                    _add_inst_err(drm_name, f"{d_name} illegal simultaneous limb hit {lanes} at tick {t_cur}")

            if d_name == "Hard":
                hard_prof = DIFFICULTY_REDUCTION_PROFILES["DRUMS"]["HARD"]
                hard_rh_8th_max_bpm = float(resolve_instrument_dial_params("DRUMS", eff_d_dial_h).get("hard_rh_8th_max_bpm", hard_prof["continuous_rh_8th_max_bpm"]))
                hard_roll_max_bpm = float(hard_prof["max_16th_roll_bpm"])
                rh_cym_h = [
                    t_c for t_c in s_ticks if (not _in_fill(t_c)) and any(_is_cym(t_c, l) for l in by_t[t_c])
                ]
                consec_h8 = 0
                for idx_h in range(1, len(rh_cym_h)):
                    dt_h = rh_cym_h[idx_h] - rh_cym_h[idx_h - 1]
                    if dt_h <= TICKS_8TH and _bpm_at_tick(rh_cym_h[idx_h]) >= hard_rh_8th_max_bpm:
                        consec_h8 += 1
                        if consec_h8 >= 8:
                            warnings.append(
                                f"{drm_name}: Hard continuous RH 8ths >= {hard_rh_8th_max_bpm:.0f} BPM around tick {rh_cym_h[idx_h]}"
                            )
                            break
                    else:
                        consec_h8 = 0

                # Hard 16th-note hand rolls (dt <= 120t, >= 4 hits): check BPM < 140, <= 2 beats, even count
                hand_h = [t_c for t_c in s_ticks if any(l > 0 for l in by_t[t_c])]
                if len(hand_h) >= 4:
                    roll_run = [hand_h[0]]
                    for t_hr in hand_h[1:]:
                        if (t_hr - roll_run[-1]) <= TICKS_16TH:
                            roll_run.append(t_hr)
                        else:
                            if len(roll_run) >= 4:
                                r_bpm = _bpm_at_tick(roll_run[0])
                                r_span = roll_run[-1] - roll_run[0]
                                if r_bpm >= hard_roll_max_bpm or r_span > (2 * TICKS_QUARTER) or (len(roll_run) % 2) != 0:
                                    warnings.append(
                                        f"{drm_name}: Hard 16th roll [{roll_run[0]}..{roll_run[-1]}] ({len(roll_run)} hits at {r_bpm:.0f} BPM) exceeds Hard roll cap"
                                    )
                                    break
                            roll_run = [t_hr]

                # Hard kicks strictly inside fast musical tom fills (not 120-124 OD lanes)
                if musical_tom_fill_spans:
                    for t_cur in s_ticks:
                        if 0 in by_t[t_cur] and any(tf0 < t_cur < tf1 for tf0, tf1 in musical_tom_fill_spans):
                            warnings.append(
                                f"{drm_name}: Hard kick (84) inside musical tom fill at tick {t_cur}"
                            )
                            break

            if d_name == "Medium":
                kicks_by_bar: dict[int, int] = {}
                rh_cym_ticks = [
                    t_c for t_c in s_ticks if (not _in_fill(t_c)) and any(_is_cym(t_c, l) for l in by_t[t_c])
                ]
                # Check continuous RH 8ths >= med_rh_8th_max_bpm (140.0 BPM at dial=5)
                # Prioritize explicit caller arg > MIDI-embedded `drums_dial=<N>` (reflects post-AutoDial!) > manifest > default
                det_d_dial = _detect_drums_dial_from_tracks(by_track)
                eff_d_dial = clamp_instrument_dial(
                    drums_dial
                    if drums_dial is not None
                    else (
                        det_d_dial
                        if det_d_dial is not None
                        else (manifest_drums_dial if manifest_drums_dial is not None else DEFAULT_INSTRUMENT_DIAL)
                    )
                )
                med_rh_8th_max_bpm = float(resolve_instrument_dial_params("DRUMS", eff_d_dial)["med_rh_8th_max_bpm"])
                consec_8th = 0
                for idx_r in range(1, len(rh_cym_ticks)):
                    dt_r = rh_cym_ticks[idx_r] - rh_cym_ticks[idx_r - 1]
                    if dt_r <= TICKS_8TH and _bpm_at_tick(rh_cym_ticks[idx_r]) >= med_rh_8th_max_bpm:
                        consec_8th += 1
                        if consec_8th >= 4:
                            _add_inst_err(
                                drm_name,
                                f"Medium continuous RH 8th-note timekeeping at >= {med_rh_8th_max_bpm:.0f} BPM around tick {rh_cym_ticks[idx_r]}",
                            )
                            break
                    else:
                        consec_8th = 0

                # Check off-beat kicks/snares strictly between consecutive RH timekeeping hits
                for idx_r in range(len(rh_cym_ticks) - 1):
                    t_a = rh_cym_ticks[idx_r]
                    t_b = rh_cym_ticks[idx_r + 1]
                    if 0 < (t_b - t_a) <= TICKS_QUARTER:
                        m_idx_start = bisect.bisect_right(s_ticks, t_a)
                        for m_i in range(m_idx_start, len(s_ticks)):
                            t_mid = s_ticks[m_i]
                            if t_mid >= t_b:
                                break
                            if not _in_fill(t_mid):
                                mid_l = set(by_t[t_mid])
                                if (0 in mid_l or 1 in mid_l) and not any(_is_cym(t_mid, l) for l in mid_l):
                                    _add_inst_err(
                                        drm_name,
                                        f"Medium off-beat kick/snare {sorted(mid_l)} at tick {t_mid} between RH timekeeping ({t_a}..{t_b})",
                                    )
                                    break

                dr_med_prof = DIFFICULTY_REDUCTION_PROFILES["DRUMS"]["MEDIUM"]
                dr_med_q_kick_bpm = float(dr_med_prof["quarter_only_kicks_above_bpm"])
                dr_med_1kick_bpm = float(dr_med_prof["single_kick_per_bar_at_or_above_bpm"])
                bar_ticks_inst = int(
                    (_precomputed_carv or {}).get("tempo_stats", {}).get("ticks_per_measure")
                    or TICKS_PER_MEASURE
                )
                if bar_ticks_inst <= 0:
                    bar_ticks_inst = TICKS_PER_MEASURE
                ts_segs_d: list[tuple[int, int]] = []
                for _ev_ts in score.stream():
                    if getattr(_ev_ts, "tk", 0) == 0 and getattr(_ev_ts, "mtype", None) == pt.M_TIMESIG:
                        if callable(getattr(_ev_ts, "numerator", None)) and callable(getattr(_ev_ts, "denominator", None)):
                            _n_ts = int(_ev_ts.numerator())
                            _d_ts = max(1, int(_ev_ts.denominator()))
                            ts_segs_d.append(
                                (max(0, int(getattr(_ev_ts, "t", 0))), max(TICKS_QUARTER, int(round(_n_ts * (4.0 * TPQN / float(_d_ts))))))
                            )
                ts_segs_d.sort(key=lambda x: x[0])
                dedup_d_ts: list[tuple[int, int]] = []
                for _t_s, _bt_s in ts_segs_d:
                    if dedup_d_ts and dedup_d_ts[-1][0] == _t_s:
                        dedup_d_ts[-1] = (_t_s, _bt_s)
                    else:
                        dedup_d_ts.append((_t_s, _bt_s))
                if not dedup_d_ts or dedup_d_ts[0][0] > 0:
                    dedup_d_ts.insert(0, (0, bar_ticks_inst))
                _d_seg_t: list[int] = []
                _d_seg_b: list[int] = []
                _d_seg_bt: list[int] = []
                _acc_b = 0
                for _i_s, (_t_s, _bt_s) in enumerate(dedup_d_ts):
                    if _i_s > 0:
                        _acc_b += max(0, (_t_s - _d_seg_t[-1]) // _d_seg_bt[-1])
                    _d_seg_t.append(_t_s)
                    _d_seg_b.append(_acc_b)
                    _d_seg_bt.append(_bt_s)

                def _drm_bar_at(t_q: int) -> int:
                    _ix = max(0, bisect.bisect_right(_d_seg_t, max(0, int(t_q))) - 1)
                    return _d_seg_b[_ix] + ((max(0, int(t_q)) - _d_seg_t[_ix]) // _d_seg_bt[_ix])

                for t_cur in s_ticks:
                    lanes = set(by_t[t_cur])
                    if 0 in lanes and not _in_fill(t_cur):
                        loc_bpm = _bpm_at_tick(t_cur)
                        m_idx = _drm_bar_at(t_cur)
                        kicks_by_bar[m_idx] = kicks_by_bar.get(m_idx, 0) + 1
                        if loc_bpm > dr_med_q_kick_bpm and ((t_cur - quarter_phase) % TICKS_QUARTER) != 0:
                            _add_inst_err(
                                drm_name,
                                f"Medium off-quarter kick at tick {t_cur} at {loc_bpm:.1f} BPM (> {dr_med_q_kick_bpm:.0f} BPM cap)",
                            )
                        if loc_bpm >= dr_med_1kick_bpm and kicks_by_bar[m_idx] > 1:
                            _add_inst_err(
                                drm_name,
                                f"Medium exceeds 1 kick/measure in bar {m_idx} at {loc_bpm:.1f} BPM (>= {dr_med_1kick_bpm:.0f} BPM cap)",
                            )

            elif d_name == "Easy":
                dr_easy_1kick_bpm = float(DIFFICULTY_REDUCTION_PROFILES["DRUMS"]["EASY"]["single_kick_per_bar_at_or_above_bpm"])
                bar_ticks_easy = int(
                    (_precomputed_carv or {}).get("tempo_stats", {}).get("ticks_per_measure")
                    or TICKS_PER_MEASURE
                )
                if bar_ticks_easy <= 0:
                    bar_ticks_easy = TICKS_PER_MEASURE
                ts_segs_e: list[tuple[int, int]] = []
                for _ev_ts in score.stream():
                    if getattr(_ev_ts, "tk", 0) == 0 and getattr(_ev_ts, "mtype", None) == pt.M_TIMESIG:
                        if callable(getattr(_ev_ts, "numerator", None)) and callable(getattr(_ev_ts, "denominator", None)):
                            _n_ts = int(_ev_ts.numerator())
                            _d_ts = max(1, int(_ev_ts.denominator()))
                            ts_segs_e.append(
                                (max(0, int(getattr(_ev_ts, "t", 0))), max(TICKS_QUARTER, int(round(_n_ts * (4.0 * TPQN / float(_d_ts))))))
                            )
                ts_segs_e.sort(key=lambda x: x[0])
                dedup_e_ts: list[tuple[int, int]] = []
                for _t_s, _bt_s in ts_segs_e:
                    if dedup_e_ts and dedup_e_ts[-1][0] == _t_s:
                        dedup_e_ts[-1] = (_t_s, _bt_s)
                    else:
                        dedup_e_ts.append((_t_s, _bt_s))
                if not dedup_e_ts or dedup_e_ts[0][0] > 0:
                    dedup_e_ts.insert(0, (0, bar_ticks_easy))
                _e_seg_t: list[int] = []
                _e_seg_b: list[int] = []
                _e_seg_bt: list[int] = []
                _acc_be = 0
                for _i_s, (_t_s, _bt_s) in enumerate(dedup_e_ts):
                    if _i_s > 0:
                        _acc_be += max(0, (_t_s - _e_seg_t[-1]) // _e_seg_bt[-1])
                    _e_seg_t.append(_t_s)
                    _e_seg_b.append(_acc_be)
                    _e_seg_bt.append(_bt_s)

                def _drm_easy_bar_at(t_q: int) -> int:
                    _ix = max(0, bisect.bisect_right(_e_seg_t, max(0, int(t_q))) - 1)
                    return _e_seg_b[_ix] + ((max(0, int(t_q)) - _e_seg_t[_ix]) // _e_seg_bt[_ix])

                kicks_by_bar_e: dict[int, int] = {}
                bar_has_kick_e: set[int] = set()
                bar_has_hat_ride_e: set[int] = set()
                for t_cur in s_ticks:
                    lanes = sorted(set(by_t[t_cur]))
                    m_idx = _drm_easy_bar_at(t_cur)
                    if 0 in lanes and len(lanes) > 1:
                        _add_inst_err(drm_name, f"Easy pairs Kick with hand gem {lanes} at tick {t_cur}")
                    if 4 in lanes and _is_cym(t_cur, 4) and len(lanes) > 1:
                        _add_inst_err(drm_name, f"Easy pairs Crash (4) with extra limb {lanes} at tick {t_cur}")
                    if not _in_fill(t_cur):
                        if 0 in lanes:
                            bar_has_kick_e.add(m_idx)
                            kicks_by_bar_e[m_idx] = kicks_by_bar_e.get(m_idx, 0) + 1
                            if _bpm_at_tick(t_cur) >= dr_easy_1kick_bpm and kicks_by_bar_e[m_idx] > 1:
                                _add_inst_err(
                                    drm_name,
                                    f"Easy exceeds 1 kick/measure in bar {m_idx} at {_bpm_at_tick(t_cur):.1f} BPM",
                                )
                        if any(_is_cym(t_cur, l) and l in (2, 3) for l in lanes):
                            bar_has_hat_ride_e.add(m_idx)
                mixed_bars = sorted(bar_has_kick_e & bar_has_hat_ride_e)
                if mixed_bars:
                    _add_inst_err(
                        drm_name,
                        f"Easy mixes Kick and Hat/Ride timekeeping (>2 limbs) in measure(s) {mixed_bars[:5]}",
                    )

    # ------------------------------------------------------------------
    # 3. PART KEYS (5-Lane Keys)
    # ------------------------------------------------------------------
    if "PART KEYS" in by_track:
        evs = by_track["PART KEYS"]
        notes_by_diff_k: dict[str, list[tuple[int, int, int]]] = {d: [] for d in DIFF_RANGES}
        for ev in evs:
            if isinstance(ev, pt.NoteEvent):
                t_ev = int(ev.t)
                p = int(ev.n)
                dur = int(ev.L)
                vel = int(getattr(ev, "v", DEFAULT_VELOCITY))
                if vel <= 40:
                    _add_inst_err("PART KEYS", f"Velocity {vel} <= 40 on MIDI pitch {p} at tick {t_ev}")
                if p in (65, 66, 77, 78, 89, 90, 101, 102):
                    _add_inst_err("PART KEYS", f"Forbidden Forced HOPO/Strum marker (MIDI {p}) at tick {t_ev}")
                elif p == 126:
                    _add_inst_err("PART KEYS", f"Forbidden Tremolo lane (MIDI 126) on PART KEYS at tick {t_ev}")
                for d_name, (p_lo, p_hi) in DIFF_RANGES.items():
                    if p_lo <= p <= p_hi:
                        notes_by_diff_k[d_name].append((t_ev, p - p_lo, dur))

        exp_colors_k = sorted({ln for _, ln, _ in notes_by_diff_k["Expert"]})
        k_onset_counts = {
            d_nm: len({t_v for t_v, _, _ in notes_by_diff_k[d_nm]})
            for d_nm in ("Expert", "Hard", "Medium", "Easy")
        }
        for hi_d, lo_d in (("Expert", "Hard"), ("Hard", "Medium"), ("Medium", "Easy")):
            if k_onset_counts[hi_d] > 0 and k_onset_counts[lo_d] > 0 and k_onset_counts[hi_d] < k_onset_counts[lo_d]:
                _add_inst_err(
                    "PART KEYS",
                    f"EMHX onset count inversion ({hi_d}={k_onset_counts[hi_d]} < {lo_d}={k_onset_counts[lo_d]})",
                )
        for d_name, d_notes in notes_by_diff_k.items():
            if not d_notes:
                continue
            by_t: dict[int, list[int]] = {}
            durs_t: dict[int, list[int]] = {}
            by_lane: dict[int, list[tuple[int, int]]] = {}
            for t_ev, ln, dur in d_notes:
                by_t.setdefault(t_ev, []).append(ln)
                durs_t.setdefault(t_ev, []).append(dur)
                by_lane.setdefault(ln, []).append((t_ev, dur))
            s_ticks = sorted(by_t.keys())
            diff_colors_k = sorted({ln for _, ln, _ in d_notes})
            if d_name != "Expert" and len(s_ticks) >= len(exp_colors_k):
                missing_k = sorted(set(exp_colors_k) - set(diff_colors_k))
                if missing_k:
                    _add_inst_err("PART KEYS", f"{d_name} violates RBN Lane Consistency; missing lane(s) {missing_k}")

            for ln, l_list in by_lane.items():
                ls = sorted(l_list, key=lambda x: x[0])
                for i_l in range(len(ls) - 1):
                    if ls[i_l][0] + ls[i_l][1] > ls[i_l + 1][0]:
                        _add_inst_err("PART KEYS", f"{d_name} same-lane overlap on lane {ln} at tick {ls[i_l][0]}")

            active_ends_k: list[int] = []
            max_ovlp = EXPERT_CHARTING_RULES["KEYS_5LANE"]["max_overlapping_sustains"] if d_name in ("Expert", "Hard") else 1
            for idx_t, t_cur in enumerate(s_ticks):
                lanes = sorted(set(by_t[t_cur]))
                durs = durs_t[t_cur]
                if not is_legal_5lane_chord("PART KEYS", d_name.upper(), lanes):
                    _add_inst_err("PART KEYS", f"{d_name} illegal chord {lanes} at tick {t_cur}")
                for dv in durs:
                    if dv < TICKS_64TH or (TICKS_16TH < dv <= TICKS_8TH):
                        _add_inst_err("PART KEYS", f"{d_name} invalid non-sustained gem duration {dv} at tick {t_cur}")
                if len(lanes) >= 2:
                    max_chd_dur = max(durs)
                    if TICKS_8TH < max_chd_dur <= TICKS_QUARTER:
                        warnings.append(
                            f"PART KEYS: {d_name} quarter-note chord at tick {t_cur} carries sustain (L={max_chd_dur} <= 480t)"
                        )
                    if idx_t + 1 < len(s_ticks) and max_chd_dur > TICKS_8TH:
                        req_gap = get_keys_chord_release_gap_ticks(_bpm_at_tick(t_cur), d_name.upper())
                        if t_cur + max_chd_dur > s_ticks[idx_t + 1] - req_gap:
                            _add_inst_err(
                                "PART KEYS",
                                f"{d_name} sustained chord at tick {t_cur} lacks {req_gap}t release gap before {s_ticks[idx_t + 1]}",
                            )
                if d_name in ("Expert", "Hard"):
                    active_ends_k = [te for te in active_ends_k if te > t_cur]
                    for dv in durs:
                        active_ends_k.append(t_cur + dv)
                    if len(active_ends_k) > max_ovlp:
                        _add_inst_err(
                            "PART KEYS",
                            f"{d_name} exceeds max {max_ovlp} overlapping broken-chord sustains at tick {t_cur}",
                        )
                elif idx_t + 1 < len(s_ticks):
                    if t_cur + max(durs) > s_ticks[idx_t + 1]:
                        _add_inst_err(
                            "PART KEYS",
                            f"{d_name} overlapping sustain across ticks {t_cur} -> {s_ticks[idx_t + 1]}",
                        )

    # ------------------------------------------------------------------
    # 4. PART REAL_KEYS_X/H/M/E (25-Key Pro Keys)
    # ------------------------------------------------------------------
    # Prioritize explicit caller arg > MIDI-embedded `pro_keys_accuracy_mode` > `.build_manifest.json`
    _pk_acc_mode = _detect_pro_keys_accuracy_mode(score)
    if rbn_strict_pro_keys is not None:
        eff_rbn_strict_pk = bool(rbn_strict_pro_keys)
    elif pro_keys_dial is not None:
        eff_rbn_strict_pk = bool(clamp_instrument_dial(pro_keys_dial) < 8)
    elif _pk_acc_mode:
        eff_rbn_strict_pk = False
    elif manifest_pro_keys_dial is not None:
        eff_rbn_strict_pk = bool(clamp_instrument_dial(manifest_pro_keys_dial) < 8)
    else:
        eff_rbn_strict_pk = True

    _carv_pk_strict = not _pk_acc_mode
    if (
        _precomputed_carv is not None
        and "pro_keys_errors" in _precomputed_carv
        and eff_rbn_strict_pk == _carv_pk_strict
    ):
        pk_errors = list(_precomputed_carv["pro_keys_errors"])
    else:
        _, pk_errors = audit_pro_keys_tracks(score, rbn_strict_expert=eff_rbn_strict_pk)
    for pk_e in pk_errors:
        prefix = pk_e.split(":", 1)[0].strip() if ":" in pk_e else "PRO_KEYS"
        instrument_errors.setdefault(prefix, []).append(pk_e)

    pk_shifts: dict[str, list[tuple[int, int]]] = {}
    pk_onsets: dict[str, dict[int, list[int]]] = {}
    pk_gliss_x: list[tuple[int, int]] = []
    for pk_name in PRO_KEYS_TRACKS:
        if pk_name not in by_track:
            continue
        for ev in by_track[pk_name]:
            if isinstance(ev, pt.NoteEvent):
                p = int(ev.n)
                t_ev = int(ev.t)
                if p in PRO_KEYS_RANGE_SHIFTS:
                    pk_shifts.setdefault(pk_name, []).append((t_ev, p))
                elif 48 <= p <= 72:
                    pk_onsets.setdefault(pk_name, {}).setdefault(t_ev, []).append(p)
                elif pk_name == "PART REAL_KEYS_X" and p == 126:
                    pk_gliss_x.append((t_ev, t_ev + int(ev.L)))

    if (
        pk_onsets.get("PART REAL_KEYS_M")
        and pk_onsets.get("PART REAL_KEYS_E")
        and pk_shifts.get("PART REAL_KEYS_M")
        and pk_shifts.get("PART REAL_KEYS_E")
    ):
        sh_m = sorted(pk_shifts["PART REAL_KEYS_M"])[0][1]
        sh_e = sorted(pk_shifts["PART REAL_KEYS_E"])[0][1]
        if sh_m != sh_e:
            _add_inst_err(
                "PART REAL_KEYS_E",
                f"Easy static shift marker ({sh_e}) must match Medium static shift marker ({sh_m})",
            )

    jump_caps = {
        pk_prof["track_name"]: (
            (int(pk_prof["max_melodic_jump_semitones"]) if eff_rbn_strict_pk else None)
            if pk_diff == "EXPERT"
            else int(pk_prof["max_melodic_jump_semitones"])
        )
        for pk_diff, pk_prof in DIFFICULTY_REDUCTION_PROFILES["PRO_KEYS_25"].items()
    }
    for pk_name, max_j in jump_caps.items():
        if max_j is None or pk_name not in pk_onsets:
            continue
        s_t = sorted(pk_onsets[pk_name].keys())
        for idx_j in range(1, len(s_t)):
            t_p, t_c = s_t[idx_j - 1], s_t[idx_j]
            if pk_name == "PART REAL_KEYS_X" and (t_c - t_p) >= TICKS_HALF:
                continue
            prv_p = sorted(set(pk_onsets[pk_name][t_p]))
            cur_p = sorted(set(pk_onsets[pk_name][t_c]))
            jump_st = max(abs(cur_p[-1] - prv_p[0]), abs(prv_p[-1] - cur_p[0]))
            if jump_st > max_j:
                _add_inst_err(
                    pk_name,
                    f"Melodic jump {jump_st}st exceeds {max_j}st cap across ticks {t_p} -> {t_c}",
                )

    if pk_gliss_x and "PART REAL_KEYS_X" in pk_onsets:
        x_ticks = sorted(pk_onsets["PART REAL_KEYS_X"].keys())
        for g_s, _g_e in pk_gliss_x:
            if g_s in pk_onsets["PART REAL_KEYS_X"]:
                has_uncovered_lead = any((g_s - TICKS_8TH) <= tx < g_s for tx in x_ticks)
                if not has_uncovered_lead:
                    _add_inst_err(
                        "PART REAL_KEYS_X",
                        f"Glissando marker (126) at tick {g_s} covers first note of run instead of leaving leading note uncovered",
                    )

    carv_rep = _precomputed_carv if _precomputed_carv is not None else compute_carv_scorecard(score, target=out_target)
    for v_err in carv_rep.get("vocal_errors", []):
        v_head = str(v_err).split(":", 1)[0].strip()
        if v_head in ("PART VOCALS", "HARM1", "HARM2", "HARM3"):
            instrument_errors.setdefault(v_head, [])
            if v_err not in instrument_errors[v_head]:
                instrument_errors[v_head].append(v_err)
        elif v_err not in global_errors:
            global_errors.append(v_err)
    if "EVENTS" in by_track:
        for ev_err in carv_rep.get("events_errors", []):
            if ev_err not in global_errors:
                global_errors.append(ev_err)
        ev_after = int(carv_rep.get("tempo_stats", {}).get("events_after_end", 0))
        if ev_after > 0:
            after_msg = f"EVENTS: {ev_after} event(s) found at or after [end]"
            if after_msg not in global_errors:
                global_errors.append(after_msg)
        eg_od = int(carv_rep.get("endgame_od_violations", 0))
        if eg_od > 0:
            eg_msg = f"OVERDRIVE: {eg_od} endgame Overdrive/Unison cutoff violation(s) near [end]"
            if eg_msg not in global_errors:
                global_errors.append(eg_msg)
    if "BEAT" in by_track:
        for bt_err in carv_rep.get("beat_measure_errors", []):
            if bt_err not in global_errors:
                global_errors.append(bt_err)
        if (
            "EVENTS" in by_track
            and not bool(carv_rep.get("tempo_stats", {}).get("beat_end_aligned", True))
            and int(carv_rep.get("tempo_stats", {}).get("events_after_end", 0)) == 0
        ):
            bt_align_msg = "BEAT: Final BEAT note must end >= 1 beat before [end]"
            if bt_align_msg not in global_errors:
                global_errors.append(bt_align_msg)

    tiers = compute_song_ini_difficulty_tiers(score, beat_times=beat_times, beat_ticks=beat_ticks)
    all_errors = list(global_errors)
    for trk_k in sorted(instrument_errors.keys()):
        all_errors.extend(instrument_errors[trk_k])

    feel_rep: dict = {
        "status": "unavailable",
        "human_flow_score": None,
        "riff_consistency_score": None,
        "riff_consistency_status": "unavailable",
        "strain_score": None,
        "analyzed_notes": 0,
        "musical_coverage": 0.0,
        "total_repeating_riffs": 0,
        "human_flow_cell": "unavailable",
        "riff_lock_cell": "unavailable",
        "friction_points": [],
        "recommended_adjustments": [],
    }
    if isinstance(score_or_path, str):
        try:
            out_dir_eval = (
                os.path.dirname(os.path.abspath(score_or_path))
                if os.path.isfile(score_or_path)
                else None
            )
            feel_rep = evaluate_human_feel_and_triage(
                score_or_path, out_dir=out_dir_eval
            )
        except Exception as exc:
            feel_rep = {
                **feel_rep,
                "status": "evaluation_failed",
                "riff_consistency_status": "evaluation_failed",
                "human_flow_cell": "evaluation_failed",
                "riff_lock_cell": "evaluation_failed",
                "error": str(exc),
            }
    else:
        score_iter = score.stream() if hasattr(score, "stream") else score
        has_playable_notes = any(
            isinstance(ev, pt.NoteEvent) and getattr(ev, "tk", 0) > 0 and 36 <= int(ev.n) <= 100
            for ev in score_iter
        )
        if not has_playable_notes:
            feel_rep = {
                **feel_rep,
                "status": "insufficient_data",
                "riff_consistency_status": "insufficient_data",
                "human_flow_cell": "insufficient_data",
                "riff_lock_cell": "insufficient_data",
            }

    drum_rep: dict = {
        "status": "no_drums" if ("PART DRUMS" not in by_track and "PART DRUMS_2X" not in by_track) else "unavailable",
        "drum_flow_score": None,
        "drum_flow_cell": "N/A (no drums)" if ("PART DRUMS" not in by_track and "PART DRUMS_2X" not in by_track) else "unavailable",
        "friction_points": [],
        "recommendations": [],
        "highway_strips": [],
    }
    if isinstance(score_or_path, str) and ("PART DRUMS" in by_track or "PART DRUMS_2X" in by_track):
        try:
            out_dir_d = (
                os.path.dirname(os.path.abspath(score_or_path))
                if os.path.isfile(score_or_path)
                else None
            )
            drum_rep = evaluate_drum_playability(score_or_path, out_dir=out_dir_d)
        except Exception as exc_d:
            drum_rep = {
                **drum_rep,
                "status": "evaluation_failed",
                "drum_flow_cell": "evaluation_failed",
                "error": str(exc_d),
            }

    has_fk_tracks = any(
        k in by_track
        for k in (
            "PART GUITAR",
            "PART BASS",
            "PART KEYS",
            "PART REAL_KEYS_X",
            "PART REAL_KEYS_H",
            "PART REAL_KEYS_M",
            "PART REAL_KEYS_E",
        )
    )
    fk_rep: dict = {
        "status": "no_tracks" if not has_fk_tracks else "unavailable",
        "guitar_flow_score": None,
        "bass_flow_score": None,
        "keys_5lane_flow_score": None,
        "pro_keys_flow_score": None,
        "flow_cells": {},
        "friction_points": [],
        "recommendations": [],
        "highway_strips": [],
    }
    if isinstance(score_or_path, str) and has_fk_tracks:
        try:
            fk_rep = evaluate_fret_and_keys_playability(score_or_path)
        except Exception as exc_fk:
            fk_rep = {
                **fk_rep,
                "status": "evaluation_failed",
                "error": str(exc_fk),
            }

    hf_val = feel_rep.get("human_flow_score")
    rc_val = feel_rep.get("riff_consistency_score")
    df_val = drum_rep.get("drum_flow_score")
    return {
        "all_ok": len(all_errors) == 0,
        "tpqn": tpqn,
        "tpqn_ok": tpqn == TPQN,
        "global_errors": global_errors,
        "instrument_errors": instrument_errors,
        "errors": all_errors,
        "warnings": warnings,
        "song_ini_tiers": tiers,
        "carv_scorecard": carv_rep,
        "human_feel": feel_rep,
        "human_feel_status": str(feel_rep.get("status", "unavailable")),
        "human_flow_score": float(hf_val) if hf_val is not None else None,
        "riff_consistency_score": float(rc_val) if rc_val is not None else None,
        "human_flow_cell": str(feel_rep.get("human_flow_cell", "unavailable")),
        "riff_lock_cell": str(feel_rep.get("riff_lock_cell", "unavailable")),
        "drum_playability": drum_rep,
        "drum_flow_score": float(df_val) if df_val is not None else None,
        "drum_flow_cell": str(drum_rep.get("drum_flow_cell", "unavailable")),
        "fret_keys_playability": fk_rep,
        "guitar_flow_score": fk_rep.get("guitar_flow_score"),
        "bass_flow_score": fk_rep.get("bass_flow_score"),
        "keys_5lane_flow_score": fk_rep.get("keys_5lane_flow_score"),
        "pro_keys_flow_score": fk_rep.get("pro_keys_flow_score"),
        "fret_keys_flow_cells": fk_rep.get("flow_cells", {}),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse as _ap

    _p = _ap.ArgumentParser(description="7-Bit Rocker RB3 CARV / Magma & ChartGenEval Auditor")
    _p.add_argument("midi_path", nargs="?", default="", help="Path to notes.mid to audit")
    _p.add_argument(
        "--target",
        default=None,
        choices=list(VALID_OUTPUT_TARGETS),
        help="Optional target override ('rb3', 'yarg', 'clonehero'); auto-detected from .build_manifest.json if omitted",
    )
    _ns = _p.parse_args(argv)
    if _ns.midi_path:
        ok = audit_chart(_ns.midi_path, target=_ns.target)
        return 0 if ok else 1
    print("Usage: python auditor.py notes.mid [--target rb3|yarg|clonehero]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
