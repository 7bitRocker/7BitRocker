"""
Group-Play Percussion Assist & Pro-Drums Groove Smoother (`ensemble_routing.drum_assist`).

Designed for orchestral, holiday, jazz, film-score, and ballad tracks where real drum kits
are sparse or absent across long sections:
  1. Classifies track drum activity (`full_kit_adtof`, `orchestral_perc`, `ballad_assist`).
  2. Tames orchestral false crash spam (`>= 1..2` bar spacing).
  3. Recovers missed soft jazz/brushed snare backbeats & sleigh-bell/hi-hat timekeeping on
     full-kit tracks (including adjacent-bar backbeat continuity rescue).
  4. Rescues missed loud orchestral percussion swells (timpani / suspended cymbal / snare).
  5. Generates tasteful, section-locked meter- & tempo-aware brush/ride/bell grooves across
     `>= 3`-bar active drum-silent orchestral stretches:
       - Uses section-level median BPM with hysteresis (`144..156 BPM`) so rubato songs
         hovering near 152 BPM never flip backbeat feel mid-phrase.
       - Keeps `pitched_perc` chime/bell accents on the active cymbal lane (or at most one
         canonical RB3 Beat-4& Open Hi-Hat bark) to prevent mid-bar Hat<->Ride jitter.
  6. Applies a deterministic Pro-Drums groove & sticking edge smoother to clean up intra-bar
     cymbal jitter, rapid vertical cymbal-to-tom whips (`< 125 ms`), and awkward Floor Tom
     downbeat fill exits.
"""

from __future__ import annotations

import os
from typing import Any, Callable

import librosa
import numpy as np
from pytakt import NoteEvent, Pitch
from scipy.signal import butter, sosfiltfilt

from charting_rules_and_profiles import (
    DEFAULT_VELOCITY as NOTE_VELOCITY,
    HARD_MIN_FIRST_GEM_SEC,
    TICKS_8TH as GRID_8TH,
    TICKS_16TH as GRID_16TH,
    TICKS_32ND as TAP_GATE_TICKS,
    TICKS_QUARTER as TICKS_PER_BEAT,
)

DRUMS_TRACK = 1
DRUMS_CHANNEL = 10
ANALYSIS_SR = 22050


def _filter_mono(
    arr: np.ndarray, btype: str, cutoff: float | list[float], sr: int = ANALYSIS_SR, order: int = 4
) -> np.ndarray:
    if arr.size < 64:
        return arr.astype(np.float32, copy=True)
    nyq = 0.5 * float(sr)
    if isinstance(cutoff, (list, tuple)):
        wn = [max(1e-4, min(0.94, float(cutoff[0]) / nyq)), max(2e-4, min(0.96, float(cutoff[1]) / nyq))]
    else:
        wn = max(1e-4, min(0.96, float(cutoff) / nyq))
    sos = butter(order, wn, btype=btype, output="sos")
    return sosfiltfilt(sos, arr).astype(np.float32)


def _stereo_to_phase_safe_mono(arr_np: np.ndarray) -> np.ndarray:
    """Downmix 2-D stereo audio without cancelling opposite-polarity / Haas-widened channels."""
    a = np.asarray(arr_np, dtype=np.float32)
    if a.ndim != 2:
        return a
    if a.shape[1] > 4 and a.shape[0] <= 4:
        a = a.T
    if a.shape[1] < 2:
        return a[:, 0] if a.shape[1] == 1 else np.zeros(a.shape[0], dtype=np.float32)
    ch0, ch1 = a[:, 0], a[:, 1]
    mid = 0.5 * (ch0 + ch1)
    r0 = float(np.sqrt(np.mean(ch0 * ch0))) if ch0.size else 0.0
    r1 = float(np.sqrt(np.mean(ch1 * ch1))) if ch1.size else 0.0
    rm = float(np.sqrt(np.mean(mid * mid))) if mid.size else 0.0
    if max(r0, r1) > 1e-6 and rm < 0.35 * max(r0, r1):
        return (ch0 if r0 >= r1 else ch1).astype(np.float32, copy=True)
    return mid.astype(np.float32, copy=False)


def classify_drum_activity(
    drums_audio: np.ndarray | str,
    sr: int = 44100,
) -> dict[str, Any]:
    """
    Classify a track's isolated `drums.wav` into one of three routing modes:
      - `'full_kit_adtof'`: real drum kit active (`>= 25%` of 0.5s windows >= 0.010 RMS or RMS >= 0.014)
      - `'orchestral_perc'`: intermittent timpani / cymbals / sleigh bells (`>= 3%` active or p95 >= 0.0045)
      - `'ballad_assist'`: virtually drumless ballad / choral / chamber piece
    """
    if isinstance(drums_audio, str):
        if not os.path.isfile(drums_audio):
            return {
                "drum_mode": "ballad_assist",
                "use_orchestral_drums": False,
                "recommended_dial": 6,
                "drums_act_pct": 0.0,
                "drums_rms": 0.0,
            }
        import soundfile as sf

        try:
            arr, sr = sf.read(drums_audio, dtype="float32", always_2d=True)
        except Exception:
            return {
                "drum_mode": "ballad_assist",
                "use_orchestral_drums": False,
                "recommended_dial": 6,
                "drums_act_pct": 0.0,
                "drums_rms": 0.0,
            }
        mono = _stereo_to_phase_safe_mono(arr)
    else:
        mono = _stereo_to_phase_safe_mono(np.asarray(drums_audio, dtype=np.float32))

    if mono.size == 0:
        return {
            "drum_mode": "ballad_assist",
            "use_orchestral_drums": False,
            "recommended_dial": 6,
            "drums_act_pct": 0.0,
            "drums_rms": 0.0,
        }

    win_samp = max(512, int(round(0.5 * float(sr))))
    n_w = mono.size // win_samp
    if n_w > 0:
        blk = mono[: n_w * win_samp].reshape((n_w, win_samp))
        r_win = np.sqrt(np.mean(blk ** 2, axis=1))
        d_act_pct = float(100.0 * np.mean(r_win >= 0.010))
        d_p95 = float(np.percentile(r_win, 95))
    else:
        d_act_pct = 0.0
        d_p95 = float(np.sqrt(np.mean(mono ** 2)))
    d_rms_all = float(np.sqrt(np.mean(mono ** 2)))

    if d_act_pct >= 25.0 or d_rms_all >= 0.014:
        mode = "full_kit_adtof"
        use_orch = False
        dial = 7
    elif d_act_pct >= 3.0 or d_p95 >= 0.0045:
        mode = "orchestral_perc"
        use_orch = True
        dial = 6
    else:
        mode = "ballad_assist"
        use_orch = False
        dial = 6

    return {
        "drum_mode": mode,
        "use_orchestral_drums": use_orch,
        "recommended_dial": dial,
        "drums_act_pct": round(d_act_pct, 1),
        "drums_rms": round(d_rms_all, 5),
    }


def _enforce_2hand_1kick(hits_by_tick: dict[int, dict[int, bool]]) -> None:
    """Ensure every tick has at most 2 hand gems (97..100) + optional Kick (96)."""
    priority = {97: 4, 100: 3, 99: 2, 98: 1}
    for t, pmap in list(hits_by_tick.items()):
        hands = [p for p in pmap if p in (97, 98, 99, 100)]
        if len(hands) > 2:
            hands.sort(key=lambda p: (1 if pmap[p] else 0, priority.get(p, 0)), reverse=True)
            for drop_p in hands[2:]:
                pmap.pop(drop_p, None)


def smooth_cymbal_jitter_and_sticking_edges(
    hits_by_tick: dict[int, dict[int, bool]],
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    bar_ticks: int,
    roll_spans: list[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
) -> dict[str, int]:
    """
    Deterministic Pro-Drums groove & physical sticking edge smoother:
      1. Stabilizes intra-bar Yellow Hi-Hat (`98`) <-> Blue Ride (`99`) jitter (`>= 3`
         switches in non-fill bars) onto the bar's dominant cymbal lane while preserving
         canonical RB3 Open Hi-Hat single-hit barks (`hat >= 3*ride`, non-consecutive rides).
      2. Eliminates rapid (`< 125 ms`) vertical Cymbal <-> Tom whips on the same color lane
         (`98`, `99`, `100`) outside roll lanes by shifting the tom to an open adjacent tom lane.
      3. Eliminates awkward post-fill Floor Tom (`100` tom) -> bar-downbeat Ride/Hat exits
         by landing the downbeat on Green Crash (`100` cymbal) when no crash is already present.
    Mutates `hits_by_tick` in place and returns repair counts.
    """
    repairs = {"jitter_bars_smoothed": 0, "whips_fixed": 0, "fill_exits_fixed": 0}
    if not hits_by_tick or bar_ticks <= 0:
        return repairs

    def _tk_to_sec(tk_v: int) -> float:
        if len(beat_ticks) >= 2 and len(beat_times) == len(beat_ticks):
            return float(np.interp(float(tk_v), beat_ticks, beat_times))
        return float(tk_v) / 960.0

    def _in_roll(tk_v: int) -> bool:
        return any(s0 <= tk_v < s1 for s0, s1 in roll_spans)

    # 1. Intra-bar Cymbal Jitter Smoother (Yellow Hi-Hat 98 <-> Blue Ride 99)
    by_bar: dict[int, list[int]] = {}
    for t in sorted(hits_by_tick.keys()):
        by_bar.setdefault(int(t) // bar_ticks, []).append(int(t))

    for b_idx, b_ticks in by_bar.items():
        tom_cnt = sum(
            1
            for t in b_ticks
            for p, is_tom in hits_by_tick[t].items()
            if is_tom and p in (98, 99, 100)
        )
        if tom_cnt >= 3:
            continue
        hr_seq: list[tuple[int, int]] = []
        for t in b_ticks:
            pm = hits_by_tick[t]
            # Order matches drum_qa (98 before 99)
            for p in (98, 99):
                if p in pm and not pm[p]:
                    hr_seq.append((t, p))
        if len(hr_seq) < 4:
            continue

        switches = sum(1 for i in range(1, len(hr_seq)) if hr_seq[i][1] != hr_seq[i - 1][1])
        hat_cnt = sum(1 for _, p in hr_seq if p == 98)
        ride_cnt = sum(1 for _, p in hr_seq if p == 99)
        has_consec_ride = any(
            hr_seq[i][1] == 99 and hr_seq[i - 1][1] == 99 for i in range(1, len(hr_seq))
        )
        # Preserve canonical RB3 Open Hi-Hat bark pattern
        if hat_cnt >= 3 * max(1, ride_cnt) and ride_cnt > 0 and not has_consec_ride:
            continue

        if switches >= 3:
            # Prefer dominant cymbal lane in this bar; break ties by downbeat / Beat-1 cymbal
            first_cym = hr_seq[0][1]
            dom_p = 99 if ride_cnt > hat_cnt else (98 if hat_cnt > ride_cnt else first_cym)
            alt_p = 98 if dom_p == 99 else 99
            changed = False
            for t, p in hr_seq:
                if p == alt_p:
                    pm = hits_by_tick[t]
                    if dom_p not in pm:
                        pm.pop(alt_p, None)
                        pm[dom_p] = False
                        changed = True
                    else:
                        # Simultaneous Hat+Ride (2C) causing mid-bar jitter: drop minority cymbal
                        pm.pop(alt_p, None)
                        changed = True
            if changed:
                repairs["jitter_bars_smoothed"] += 1

    # 2. Rapid Vertical Cymbal <-> Tom Whip Guard (< 125 ms on same color lane 98/99/100)
    #    Inspects consecutive hand onsets and moves the tom hit to an open adjacent tom lane
    #    (or demotes an isolated 1-hit tom bounce) so right/left hands never whip vertically.
    hand_ticks = [
        t for t in sorted(hits_by_tick.keys()) if any(p in (97, 98, 99, 100) for p in hits_by_tick[t])
    ]
    for k in range(1, len(hand_ticks)):
        t_prev = hand_ticks[k - 1]
        t_cur = hand_ticks[k]
        if _in_roll(t_prev) or _in_roll(t_cur):
            continue
        dt_ms = (_tk_to_sec(t_cur) - _tk_to_sec(t_prev)) * 1000.0
        if dt_ms >= 128.0:
            continue
        pm_prev = hits_by_tick[t_prev]
        pm_cur = hits_by_tick[t_cur]
        for lane_p in (98, 99, 100):
            if lane_p in pm_prev and lane_p in pm_cur and bool(pm_prev[lane_p]) != bool(pm_cur[lane_p]):
                # Identify which side is the tom and shift that tom to a nearby free lane
                if pm_cur[lane_p]:
                    target_pm = pm_cur
                    other_pm = pm_prev
                    outer_pm = (
                        hits_by_tick[hand_ticks[k + 1]]
                        if (k + 1 < len(hand_ticks) and (_tk_to_sec(hand_ticks[k + 1]) - _tk_to_sec(t_cur)) * 1000.0 < 128.0)
                        else {}
                    )
                else:
                    target_pm = pm_prev
                    other_pm = pm_cur
                    outer_pm = (
                        hits_by_tick[hand_ticks[k - 2]]
                        if (k >= 2 and (_tk_to_sec(t_prev) - _tk_to_sec(hand_ticks[k - 2])) * 1000.0 < 128.0)
                        else {}
                    )
                adj_cands = (99, 100) if lane_p == 98 else ((98, 100) if lane_p == 99 else (99, 98))
                moved = False
                for alt_tom in adj_cands:
                    if (
                        alt_tom not in target_pm
                        and not (alt_tom in other_pm and not other_pm[alt_tom])
                        and not (alt_tom in outer_pm and not outer_pm[alt_tom])
                    ):
                        target_pm.pop(lane_p, None)
                        target_pm[alt_tom] = True
                        moved = True
                        break
                if not moved:
                    # Fallback: shift to Snare (97) if unoccupied, else align cymbal/tom
                    if 97 not in target_pm:
                        target_pm.pop(lane_p, None)
                        target_pm[97] = False
                    else:
                        target_pm[lane_p] = False
                repairs["whips_fixed"] += 1

    # 3. Post-Fill Floor Tom (100+tom) -> Bar-Downbeat Ride/Hat Awkward Exit Guard
    #    Matches drum_qa.sticking_sim's exact EXIT detector: tom -> Floor Tom -> downbeat Yh/Br (no Gc).
    hand_ticks = [
        t for t in sorted(hits_by_tick.keys()) if any(p in (97, 98, 99, 100) for p in hits_by_tick[t])
    ]
    for k in range(1, len(hand_ticks) - 1):
        t_p, t_c, t_n = hand_ticks[k - 1], hand_ticks[k], hand_ticks[k + 1]
        pm_p, pm_c, pm_n = hits_by_tick[t_p], hits_by_tick[t_c], hits_by_tick[t_n]
        has_prev_tom = any(pm_p.get(tp) is True for tp in (98, 99, 100))
        has_cur_gt = pm_c.get(100) is True
        has_nxt_hr = (pm_n.get(98) is False) or (pm_n.get(99) is False)
        has_nxt_gc = pm_n.get(100) is False
        if (
            has_cur_gt
            and has_prev_tom
            and (t_c - t_p) <= TICKS_PER_BEAT
            and 0 < (t_n - t_c) <= TICKS_PER_BEAT
            and (t_n % bar_ticks) == 0
            and has_nxt_hr
            and not has_nxt_gc
        ):
            # Replace the downbeat Ride/Hat with a clean Green Crash (or if 100 tom is already there, move fill hit to Blue Tom)
            if 100 not in pm_n:
                for drop_c in (99, 98):
                    if pm_n.get(drop_c) is False:
                        pm_n.pop(drop_c, None)
                        break
                pm_n[100] = False
                repairs["fill_exits_fixed"] += 1
            elif 99 not in pm_c:
                pm_c.pop(100, None)
                pm_c[99] = True
                repairs["fill_exits_fixed"] += 1

    _enforce_2hand_1kick(hits_by_tick)
    return repairs


def _compute_section_halftime_map(
    assist_bars: set[int],
    bar_ticks: int,
    tick_to_bpm_fn: Callable[[int], float],
    global_bpm: float,
    beats_per_bar: int,
) -> dict[int, bool]:
    """
    Decide half-time (Beat 3 snare) vs standard 4/4 (Beats 2 & 4 snare) at **contiguous
    section granularity** with BPM hysteresis (`enter >= 156`, `stay >= 144`) instead of a
    per-bar hard `152.0 BPM` cutoff. Prevents rubato tracks hovering near 152 BPM from
    flipping backbeat feel for isolated single measures!
    """
    if beats_per_bar != 4 or not assist_bars:
        return {b: False for b in assist_bars}

    sorted_b = sorted(assist_bars)
    runs: list[list[int]] = []
    cur_run = [sorted_b[0]]
    for b in sorted_b[1:]:
        if b <= cur_run[-1] + 2:
            cur_run.append(b)
        else:
            runs.append(cur_run)
            cur_run = [b]
    runs.append(cur_run)

    # Seed initial mode from the track's overall median assist tempo
    all_bpms = [float(tick_to_bpm_fn(b * bar_ticks)) for b in sorted_b]
    track_med_bpm = float(np.median(all_bpms)) if all_bpms else float(global_bpm)
    in_halftime = bool(track_med_bpm >= 156.0)

    out_map: dict[int, bool] = {}
    for run in runs:
        run_bpms = [float(tick_to_bpm_fn(b * bar_ticks)) for b in run]
        sec_med = float(np.median(run_bpms)) if run_bpms else track_med_bpm
        if in_halftime:
            if sec_med < 144.0:
                in_halftime = False
        else:
            if sec_med >= 156.0:
                in_halftime = True
        for b in run:
            out_map[b] = in_halftime
    return out_map


def apply_group_play_drum_assist(
    expert_events: list[NoteEvent],
    y_drums: np.ndarray,
    sr_drums: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
    tick_to_bpm_fn: Callable[[int], float],
    bar_ticks: int,
    mix_wav: str,
    *,
    bass_wav: str | None = None,
    pitched_perc_wav: str | None = None,
    drum_mode: str = "auto",
    use_orchestral_drums: bool = False,
    roll_spans: list[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
) -> tuple[list[NoteEvent], dict[str, Any]]:
    """
    Apply Group-Play Percussion Assist and Pro-Drums Groove Smoothing to Expert drum
    `NoteEvent`s (`96..100` + Pro Tom markers `110..112`).

    Returns `(updated_expert_events, diag_dict)`.
    """
    if len(beat_ticks) < 4 or len(beat_times) != len(beat_ticks):
        return list(expert_events), {"applied": False, "reason": "insufficient_beat_grid"}

    max_tick = int(beat_ticks[-1])
    beats_per_bar = max(2, int(round(float(bar_ticks) / float(TICKS_PER_BEAT))))

    # Unpack existing Expert gems (96..100) + span-aware Pro Tom markers (110..112),
    # while preserving any non-core NoteEvents (e.g. 103 solo, 116 OD, 126/127 roll, 95 2x kick).
    tom_spans_by_lane: dict[int, list[tuple[int, int]]] = {98: [], 99: [], 100: []}
    passthrough_events: list[Any] = []
    for ev in expert_events:
        if isinstance(ev, NoteEvent):
            p_ev = int(ev.n)
            if p_ev in (110, 111, 112):
                t0_m = int(ev.t)
                tom_spans_by_lane[p_ev - 12].append((t0_m, t0_m + max(1, int(ev.L))))
            elif not (96 <= p_ev <= 100):
                passthrough_events.append(ev)
        else:
            passthrough_events.append(ev)

    def _is_tom_at(tick_v: int, lane_v: int) -> bool:
        if lane_v not in tom_spans_by_lane:
            return False
        return any(s0 <= tick_v < s1 for s0, s1 in tom_spans_by_lane[lane_v])

    hits_by_tick: dict[int, dict[int, bool]] = {}
    for ev in expert_events:
        if not isinstance(ev, NoteEvent):
            continue
        p = int(ev.n)
        t = int(ev.t)
        if 96 <= p <= 100:
            hits_by_tick.setdefault(t, {})[p] = _is_tom_at(t, p)

    if drum_mode == "auto":
        cls_info = classify_drum_activity(y_drums, sr=sr_drums)
        drum_mode = str(cls_info["drum_mode"])
        if not use_orchestral_drums:
            use_orchestral_drums = bool(cls_info["use_orchestral_drums"])

    base_gem_count = sum(len(pm) for pm in hits_by_tick.values())
    ballad_backup_hits: dict[int, dict[int, bool]] = {}
    # On true drumless ballads (`ballad_assist`), clear residual bleed hits before generating clean groove
    if drum_mode == "ballad_assist":
        ballad_backup_hits = {t_k: dict(pm_v) for t_k, pm_v in hits_by_tick.items()}
        hits_by_tick.clear()

    # Prepare 22.05 kHz phase-safe mono analysis waveforms
    sr_a = ANALYSIS_SR
    y_drm_mono = _stereo_to_phase_safe_mono(np.asarray(y_drums, dtype=np.float32))
    y_drm_a = (
        librosa.resample(y_drm_mono, orig_sr=int(sr_drums), target_sr=sr_a).astype(np.float32)
        if (int(sr_drums) != sr_a and y_drm_mono.size > 0)
        else y_drm_mono.astype(np.float32, copy=False)
    )

    has_mix_file = bool(mix_wav and os.path.isfile(mix_wav))
    if has_mix_file:
        y_mix_a, _ = librosa.load(mix_wav, sr=sr_a, mono=True)
    else:
        y_mix_a = y_drm_a.copy()

    if has_mix_file and len(y_mix_a) > len(y_drm_a):
        y_drm_a = np.pad(y_drm_a, (0, len(y_mix_a) - len(y_drm_a)))

    if bass_wav and os.path.isfile(bass_wav):
        y_bass_a, _ = librosa.load(bass_wav, sr=sr_a, mono=True)
    else:
        y_bass_a = np.zeros_like(y_mix_a)

    if pitched_perc_wav and os.path.isfile(pitched_perc_wav):
        y_pp_a, _ = librosa.load(pitched_perc_wav, sr=sr_a, mono=True)
    else:
        y_pp_a = np.zeros_like(y_mix_a)

    n_a = min(len(y_drm_a), len(y_mix_a))
    if n_a < 512:
        return list(expert_events), {"applied": False, "reason": "short_audio"}

    y_drm_a = y_drm_a[:n_a]
    y_mix_a = y_mix_a[:n_a]
    y_bass_a = y_bass_a[:n_a] if len(y_bass_a) >= n_a else np.pad(y_bass_a, (0, n_a - len(y_bass_a)))
    y_pp_a = y_pp_a[:n_a] if len(y_pp_a) >= n_a else np.pad(y_pp_a, (0, n_a - len(y_pp_a)))

    def _tick_to_sec(tk_v: int) -> float:
        return float(np.interp(float(tk_v), beat_ticks, beat_times))

    def _sec_to_tick(s_v: float, grid: int = GRID_16TH) -> int:
        raw = float(np.interp(float(s_v), beat_times, beat_ticks))
        return int(round(raw / float(grid)) * grid)

    def _rms_span(arr: np.ndarray, t0_s: float, t1_s: float) -> float:
        i0 = max(0, min(len(arr), int(round(t0_s * sr_a))))
        i1 = max(i0, min(len(arr), int(round(t1_s * sr_a))))
        if i1 - i0 < 16:
            return 0.0
        return float(np.sqrt(np.mean(arr[i0:i1] ** 2)))

    min_gem_tick = int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
    min_assist_tick = int(np.ceil(float(np.interp(3.60, beat_times, beat_ticks))))

    y_drm_low = _filter_mono(y_drm_a, "bandpass", [40.0, 180.0], sr_a)
    y_drm_mid = _filter_mono(y_drm_a, "bandpass", [180.0, 2400.0], sr_a)
    y_drm_hi = _filter_mono(y_drm_a, "bandpass", [3200.0, 10000.0], sr_a)

    # 1. Crash-Spam Tamer for orchestral_perc tracks
    crashes_tamed = 0
    if use_orchestral_drums and hits_by_tick:
        last_crash_t = -999999
        for t in sorted(hits_by_tick.keys()):
            pm = hits_by_tick[t]
            if 100 in pm and (not pm[100]):
                is_bar_downbeat = (t % bar_ticks) <= 60 or (bar_ticks - (t % bar_ticks)) <= 60
                min_sp = bar_ticks if is_bar_downbeat else (2 * bar_ticks)
                if (t - last_crash_t) < min_sp:
                    pm.pop(100, None)
                    if 99 not in pm:
                        pm[99] = False
                    elif 98 not in pm:
                        pm[98] = False
                    crashes_tamed += 1
                else:
                    last_crash_t = t

    total_bars = max(1, max_tick // bar_ticks)

    # 2. Full-Kit Soft Snare Backbeat & Sleigh-Bell/Hi-Hat Recall Rescue
    kit_rescued = 0
    backbeat_continuity_rescued = 0
    if drum_mode == "full_kit_adtof":
        for b in range(total_bars):
            b0 = b * bar_ticks
            b1 = min(max_tick, (b + 1) * bar_ticks)
            if b0 < min_gem_tick:
                continue
            s0, s1 = _tick_to_sec(b0), _tick_to_sec(b1)
            bar_drm_rms = _rms_span(y_drm_a, s0, s1)
            if bar_drm_rms < 0.011:
                continue
            bar_mid_rms = _rms_span(y_drm_mid, s0, s1)
            bar_hi_rms = _rms_span(y_drm_hi, s0, s1)
            loc_bpm = float(tick_to_bpm_fn(b0))

            snare_beats = [1, 3] if beats_per_bar >= 4 else ([1] if beats_per_bar == 2 else [2])
            for sb in snare_beats:
                st_tk = b0 + sb * TICKS_PER_BEAT
                if st_tk >= b1 or st_tk < min_gem_tick:
                    continue
                has_snare_near = any(
                    abs(tt - st_tk) <= 120 and (97 in pm_near)
                    for tt, pm_near in hits_by_tick.items()
                )
                if not has_snare_near:
                    ts_s = _tick_to_sec(st_tk)
                    atk_mid = _rms_span(y_drm_mid, ts_s - 0.015, ts_s + 0.065)
                    pre_mid = _rms_span(y_drm_mid, max(0.0, ts_s - 0.14), max(0.0, ts_s - 0.03))
                    if atk_mid >= max(0.008, 0.85 * bar_mid_rms) and atk_mid >= 1.20 * max(pre_mid, 0.002):
                        hits_by_tick.setdefault(st_tk, {})[97] = False
                        kit_rescued += 1

            step_tk = GRID_8TH if loc_bpm <= 165.0 else TICKS_PER_BEAT
            for gt in range(b0, b1, step_tk):
                if gt < min_gem_tick:
                    continue
                has_cym_near = any(
                    abs(tt - gt) <= 90 and any(p in (98, 99, 100) for p in pm_near)
                    for tt, pm_near in hits_by_tick.items()
                )
                if not has_cym_near:
                    tg_s = _tick_to_sec(gt)
                    atk_hi = _rms_span(y_drm_hi, tg_s - 0.015, tg_s + 0.055)
                    if atk_hi >= max(0.0055, 0.65 * bar_hi_rms):
                        hits_by_tick.setdefault(gt, {})[98] = False
                        kit_rescued += 1

        # Adjacent-bar soft brushed-snare continuity pass (eliminates isolated 1-bar 4/4 backbeat dropouts)
        if beats_per_bar == 4:
            def _bar_has_backbeat(b_i: int) -> bool:
                bb0 = b_i * bar_ticks
                for sb in (1, 3):
                    st = bb0 + sb * TICKS_PER_BEAT
                    if any(abs(tt - st) <= 35 and (97 in pm_near) for tt, pm_near in hits_by_tick.items()):
                        return True
                return False

            for b in range(1, total_bars - 1):
                b0 = b * bar_ticks
                b1 = min(max_tick, (b + 1) * bar_ticks)
                if b0 < min_gem_tick or _bar_has_backbeat(b):
                    continue
                if not (_bar_has_backbeat(b - 1) and _bar_has_backbeat(b + 1)):
                    continue
                bar_onsets = [t for t in hits_by_tick if b0 <= t < b1]
                tom_cnt = sum(
                    1 for t in bar_onsets for p, is_t in hits_by_tick[t].items() if is_t and p in (98, 99, 100)
                )
                if len(bar_onsets) < 4 or tom_cnt >= 2:
                    continue
                # Check if Beat 2 or Beat 4 has a soft brushed snare attack in drums.wav
                for sb in (1, 3):
                    st_tk = b0 + sb * TICKS_PER_BEAT
                    if st_tk >= b1 or st_tk < min_gem_tick:
                        continue
                    ts_s = _tick_to_sec(st_tk)
                    atk_mid = _rms_span(y_drm_mid, ts_s - 0.015, ts_s + 0.065)
                    if atk_mid >= 0.0050:
                        hits_by_tick.setdefault(st_tk, {})[97] = False
                        backbeat_continuity_rescued += 1

    # 3. Missed Loud Percussion Swell Rescue
    swell_rescued = 0
    for b in range(total_bars):
        b0 = b * bar_ticks
        b1 = min(max_tick, (b + 1) * bar_ticks)
        if b0 < min_gem_tick:
            continue
        existing_in_bar = sum(len(pm) for t, pm in hits_by_tick.items() if b0 <= t < b1)
        if existing_in_bar > 0:
            continue
        s0, s1 = _tick_to_sec(b0), _tick_to_sec(b1)
        b_drm = _rms_span(y_drm_a, s0, s1)
        if b_drm >= 0.012:
            i0 = max(0, int(round(s0 * sr_a)))
            i1 = min(n_a, int(round(s1 * sr_a)))
            seg = y_drm_a[i0:i1]
            if seg.size >= 512:
                oenv = librosa.onset.onset_strength(y=seg, sr=sr_a, hop_length=256)
                pks = librosa.util.peak_pick(
                    oenv, pre_max=3, post_max=3, pre_avg=4, post_avg=4, delta=0.18, wait=6
                )
                if len(pks) == 0:
                    pks = np.array([int(np.argmax(oenv))]) if oenv.size > 0 else np.array([], dtype=int)
                bar_crash_used = False
                for pk in pks[:4]:
                    t_hit_s = s0 + float(pk * 256) / float(sr_a)
                    tk_h = max(min_gem_tick, min(max_tick - TAP_GATE_TICKS, _sec_to_tick(t_hit_s, GRID_8TH)))
                    lo_e = _rms_span(y_drm_low, t_hit_s, t_hit_s + 0.08)
                    mid_e = _rms_span(y_drm_mid, t_hit_s, t_hit_s + 0.08)
                    hi_e = _rms_span(y_drm_hi, t_hit_s, t_hit_s + 0.12)
                    if lo_e >= max(mid_e, hi_e) * 0.9:
                        hits_by_tick.setdefault(tk_h, {})[96] = False
                        if hi_e >= 0.008 and not bar_crash_used:
                            hits_by_tick[tk_h][100] = False
                            bar_crash_used = True
                        elif mid_e >= 0.008:
                            hits_by_tick[tk_h][99] = True
                    elif hi_e >= mid_e:
                        if not bar_crash_used and hi_e >= 0.012:
                            hits_by_tick.setdefault(tk_h, {})[100] = False
                            bar_crash_used = True
                        else:
                            hits_by_tick.setdefault(tk_h, {})[99] = False
                    else:
                        hits_by_tick.setdefault(tk_h, {})[97] = False
                    swell_rescued += 1

    # 4. Group-Play Percussion Assist across >= 3-bar active drum-silent stretches
    bar_mix_rms = np.zeros(total_bars, dtype=np.float32)
    bar_bass_rms = np.zeros(total_bars, dtype=np.float32)
    bar_pp_rms = np.zeros(total_bars, dtype=np.float32)
    bar_has_real = np.zeros(total_bars, dtype=bool)
    for b in range(total_bars):
        b0 = b * bar_ticks
        b1 = min(max_tick, (b + 1) * bar_ticks)
        s0, s1 = _tick_to_sec(b0), _tick_to_sec(b1)
        bar_mix_rms[b] = _rms_span(y_mix_a, s0, s1)
        bar_bass_rms[b] = _rms_span(y_bass_a, s0, s1)
        bar_pp_rms[b] = _rms_span(y_pp_a, s0, s1)
        bar_has_real[b] = any(b0 <= t < b1 for t in hits_by_tick)

    active_bars_mask = np.array(
        [(_tick_to_sec(b * bar_ticks) >= 3.60) and (bar_mix_rms[b] >= 0.0075) for b in range(total_bars)],
        dtype=bool,
    )
    active_vals = bar_mix_rms[active_bars_mask]
    med_mix = float(np.median(active_vals)) if active_vals.size > 0 else 0.025
    active_indices = np.where(active_bars_mask)[0]
    last_music_bar = int(active_indices[-1]) if active_indices.size > 0 else -1

    assist_bars: set[int] = set()
    b_i = 0
    while b_i <= last_music_bar:
        if active_bars_mask[b_i] and (not bar_has_real[b_i]):
            b_j = b_i
            while b_j <= last_music_bar and active_bars_mask[b_j] and (not bar_has_real[b_j]):
                b_j += 1
            run_len = b_j - b_i
            if run_len >= 3:
                start_b = b_i + 1 if (b_i > 0 and bar_has_real[b_i - 1] and run_len >= 4) else b_i
                for bk in range(start_b, b_j):
                    assist_bars.add(bk)
            b_i = b_j
        else:
            b_i += 1

    # Section-locked half-time map with hysteresis (eliminates 152-BPM rubato backbeat flips!)
    halftime_by_bar = _compute_section_halftime_map(
        assist_bars, bar_ticks, tick_to_bpm_fn, global_bpm, beats_per_bar
    )

    assist_gems_added = 0
    last_assist_crash_bar = -999
    real_crash_bars = {
        int(t) // bar_ticks for t, pm in hits_by_tick.items() if (100 in pm and not pm[100])
    }

    for b in sorted(assist_bars):
        b0 = b * bar_ticks
        b1 = min(max_tick, (b + 1) * bar_ticks)
        if b0 < min_assist_tick or (b1 - b0) < 2 * TICKS_PER_BEAT:
            continue
        loc_bpm = float(tick_to_bpm_fn(b0))
        ratio = float(bar_mix_rms[b]) / max(med_mix, 1e-4)
        next_ratio = float(bar_mix_rms[b + 1]) / max(med_mix, 1e-4) if (b + 1) < total_bars else ratio
        prev_ratio = float(bar_mix_rms[b - 1]) / max(med_mix, 1e-4) if b > 0 else ratio
        has_bass_pulse = float(bar_bass_rms[b]) >= 0.0085

        near_real_crash = any(abs(b - rcb) < 6 for rcb in real_crash_bars)
        use_entry_crash = bool(
            ratio >= 1.25
            and (prev_ratio < 1.12 or (b - 1) not in assist_bars)
            and (b - last_assist_crash_bar) >= 8
            and (not near_real_crash)
        )
        # Lock cymbal choice to genuine 4-bar musical dynamics (verses -> Hi-Hat 98, chorus swells -> Ride 99)
        phrase_b = (b // 4) * 4
        phrase_ratios = [
            float(bar_mix_rms[pb]) / max(med_mix, 1e-4)
            for pb in range(phrase_b, min(total_bars, phrase_b + 4))
        ]
        phrase_med_ratio = float(np.median(phrase_ratios)) if phrase_ratios else ratio
        use_ride = bool(phrase_med_ratio >= 1.10)
        cym_p = 99 if use_ride else 98

        def _add_assist(tk_pos: int, pitch_v: int, is_tom: bool = False) -> None:
            nonlocal assist_gems_added
            if tk_pos < max(b0, min_assist_tick) or tk_pos >= min(b1, max_tick - TAP_GATE_TICKS):
                return
            pm = hits_by_tick.setdefault(tk_pos, {})
            if pitch_v not in pm:
                pm[pitch_v] = is_tom
                assist_gems_added += 1

        if beats_per_bar == 2:
            _add_assist(b0, 96, False)
            if use_entry_crash:
                _add_assist(b0, 100, False)
                last_assist_crash_bar = b
            else:
                _add_assist(b0, cym_p, False)
            _add_assist(b0 + TICKS_PER_BEAT, 97, False)
            if ratio >= 0.78:
                _add_assist(b0 + TICKS_PER_BEAT, cym_p, False)
        elif beats_per_bar == 3:
            _add_assist(b0, 96, False)
            if use_entry_crash:
                _add_assist(b0, 100, False)
                last_assist_crash_bar = b
            else:
                _add_assist(b0, cym_p, False)
            _add_assist(b0 + TICKS_PER_BEAT, cym_p, False)
            _add_assist(b0 + 2 * TICKS_PER_BEAT, 97, False)
            if ratio >= 0.78:
                _add_assist(b0 + 2 * TICKS_PER_BEAT, cym_p, False)
        elif halftime_by_bar.get(b, False):
            # Section-locked half-time lush ballad feel (snare on Beat 3)
            _add_assist(b0, 96, False)
            if use_entry_crash:
                _add_assist(b0, 100, False)
                last_assist_crash_bar = b
            else:
                _add_assist(b0, cym_p, False)
            if ratio >= 1.05:
                _add_assist(b0 + TICKS_PER_BEAT, cym_p, False)
            b3 = b0 + 2 * TICKS_PER_BEAT
            _add_assist(b3, 97, False)
            _add_assist(b3, cym_p, False)
            if ratio >= 1.05 and (b0 + 3 * TICKS_PER_BEAT) < b1:
                _add_assist(b0 + 3 * TICKS_PER_BEAT, cym_p, False)
        else:
            # Standard 4/4 orchestral ballad / pop brush groove
            _add_assist(b0, 96, False)
            if use_entry_crash:
                _add_assist(b0, 100, False)
                last_assist_crash_bar = b
            else:
                _add_assist(b0, cym_p, False)

            if ratio < 0.78:
                _add_assist(b0 + TICKS_PER_BEAT, cym_p, False)
                _add_assist(b0 + 2 * TICKS_PER_BEAT, cym_p, False)
                _add_assist(b0 + 3 * TICKS_PER_BEAT, 97, False)
                _add_assist(b0 + 3 * TICKS_PER_BEAT, cym_p, False)
            else:
                _add_assist(b0 + TICKS_PER_BEAT, 97, False)
                _add_assist(b0 + TICKS_PER_BEAT, cym_p, False)
                if has_bass_pulse or ratio >= 1.12:
                    _add_assist(b0 + 2 * TICKS_PER_BEAT, 96, False)
                _add_assist(b0 + 2 * TICKS_PER_BEAT, cym_p, False)

                is_turnaround = bool(
                    (b % 4 == 3)
                    and (next_ratio >= max(1.05, ratio * 1.14))
                    and (loc_bpm <= 138.0)
                    and ((b + 1) in assist_bars or ((b + 1) < total_bars and bar_has_real[b + 1]))
                )
                if is_turnaround:
                    _add_assist(b0 + 3 * TICKS_PER_BEAT, 98, True)
                    _add_assist(b0 + 3 * TICKS_PER_BEAT + GRID_8TH, 99, True)
                else:
                    _add_assist(b0 + 3 * TICKS_PER_BEAT, 97, False)
                    _add_assist(b0 + 3 * TICKS_PER_BEAT, cym_p, False)

                # Smooth 8th-note cymbal pulse on big moderate-tempo swells (stays on active `cym_p`!)
                if ratio >= 1.25 and loc_bpm <= 122.0 and not is_turnaround:
                    for off_b in range(beats_per_bar):
                        _add_assist(b0 + off_b * TICKS_PER_BEAT + GRID_8TH, cym_p, False)

        # Overlay genuine pitched_perc chime/bell accents on the ACTIVE cymbal lane (zero jitter!)
        # Allow at most ONE canonical RB3 Open Hi-Hat bark (Blue 99) on Beat 4& inside a Hi-Hat bar.
        if float(bar_pp_rms[b]) >= 0.0085:
            s0, s1 = _tick_to_sec(b0), _tick_to_sec(b1)
            i0, i1 = max(0, int(round(s0 * sr_a))), min(n_a, int(round(s1 * sr_a)))
            seg_pp = y_pp_a[i0:i1]
            if seg_pp.size >= 512:
                o_pp = librosa.onset.onset_strength(y=seg_pp, sr=sr_a, hop_length=256)
                pp_pks = librosa.util.peak_pick(
                    o_pp, pre_max=3, post_max=3, pre_avg=4, post_avg=4, delta=0.22, wait=8
                )
                used_open_hat_bark = False
                beat_4_and = b0 + (beats_per_bar - 1) * TICKS_PER_BEAT + GRID_8TH
                for pk in pp_pks[:3]:
                    tp_s = s0 + float(pk * 256) / float(sr_a)
                    tk_p = _sec_to_tick(tp_s, GRID_8TH)
                    if b0 <= tk_p < b1 and tk_p not in hits_by_tick:
                        if cym_p == 98 and (not used_open_hat_bark) and tk_p == beat_4_and:
                            _add_assist(tk_p, 99, False)
                            used_open_hat_bark = True
                        else:
                            _add_assist(tk_p, cym_p, False)

    if drum_mode == "ballad_assist" and assist_gems_added == 0 and ballad_backup_hits and not hits_by_tick:
        hits_by_tick.update(ballad_backup_hits)

    # 5. Enforce physical cap + smooth cymbal jitter, vertical whips, and awkward fill exits
    _enforce_2hand_1kick(hits_by_tick)
    smooth_repairs = smooth_cymbal_jitter_and_sticking_edges(
        hits_by_tick,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        bar_ticks=bar_ticks,
        roll_spans=roll_spans,
    )

    valid_ticks = [t for t in sorted(hits_by_tick.keys()) if min_gem_tick <= t < max_tick]
    ticks_by_pitch: dict[int, list[int]] = {}
    for t in valid_ticks:
        pm = hits_by_tick[t]
        for p, is_t in pm.items():
            ticks_by_pitch.setdefault(p, []).append(t)
            if is_t and p in (98, 99, 100):
                ticks_by_pitch.setdefault(p + 12, []).append(t)
    next_tick_for_pitch: dict[tuple[int, int], int] = {}
    for p_k, t_list in ticks_by_pitch.items():
        for idx_t in range(len(t_list) - 1):
            next_tick_for_pitch[(p_k, t_list[idx_t])] = t_list[idx_t + 1]

    def _clamped_gate_len(pitch_k: int, tick_k: int) -> int:
        nxt_t = next_tick_for_pitch.get((pitch_k, tick_k))
        cap = TAP_GATE_TICKS
        if nxt_t is not None:
            cap = min(cap, max(1, nxt_t - tick_k - 1))
        cap = min(cap, max(1, max_tick - tick_k))
        return max(1, int(cap))

    out_events: list[NoteEvent] = list(passthrough_events)
    for t in valid_ticks:
        pm = hits_by_tick[t]
        for p in sorted(pm.keys()):
            g_len = _clamped_gate_len(p, t)
            out_events.append(
                NoteEvent(t=t, n=Pitch(p), L=g_len, v=NOTE_VELOCITY, tk=tk, ch=ch)
            )
            if pm[p] and p in (98, 99, 100):
                t_len = _clamped_gate_len(p + 12, t)
                out_events.append(
                    NoteEvent(t=t, n=Pitch(p + 12), L=t_len, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
    out_events.sort(key=lambda ev: (int(getattr(ev, "t", 0)), int(getattr(ev, "n", 0))))

    final_gems = sum(1 for e in out_events if 96 <= int(e.n) <= 100)
    diag = {
        "applied": True,
        "drum_mode": drum_mode,
        "use_orchestral_drums": bool(use_orchestral_drums),
        "base_gems": base_gem_count,
        "crashes_tamed": crashes_tamed,
        "kit_rescued": kit_rescued,
        "backbeat_continuity_rescued": backbeat_continuity_rescued,
        "swell_rescued": swell_rescued,
        "assist_bars": len(assist_bars),
        "total_bars": total_bars,
        "assist_gems_added": assist_gems_added,
        "final_expert_gems": final_gems,
        **smooth_repairs,
    }
    return out_events, diag
