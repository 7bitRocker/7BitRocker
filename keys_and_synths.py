import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import librosa
import numpy as np
import pytakt as pt
from pytakt import EventList, NoteEvent, Pitch
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from difficulty_reducer import reduce_keys_difficulties

PPQN = 480
TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920
SECTION_WINDOW_TICKS = 4 * TICKS_PER_MEASURE  # 4-bar phrase window for pitch hashing
GRID_12TH = 160
GRID_16TH = 120
GRID_8TH = 240
GRID_4TH = 480
TAP_GATE_TICKS = 60
FIRST_GEM_MIN_SEC = 2.60
NOTE_VELOCITY = 100
HOP_LENGTH = 512
SR = 22050

EXPERT_PITCHES = [Pitch(96), Pitch(97), Pitch(98), Pitch(99), Pitch(100)]
PITCH_FORCE_HOPO = Pitch(101)
PITCH_OVERDRIVE = Pitch(116)


@dataclass
class KeyEvent:
    tick_start: int
    tick_end: int
    pitches: List[int]                                        # Pro Keys MIDI pitches (48..72)
    raw_pitches: List[int] = field(default_factory=list)      # Unfolded Skyline-Shell right-hand pitches (36..107)
    lanes_5: List[int] = field(default_factory=list)          # 5-Lane buttons (0..4)
    lane_ends_5: Dict[int, int] = field(default_factory=dict) # Per-lane sustain end ticks for broken chords
    attack_rms: float = 0.1
    riff_cluster_id: Optional[int] = None
    riff_slot: Optional[int] = None
    locked_lane: Optional[int] = None


def _bandpass_keys(y: np.ndarray, sr: int, low_hz: float = 110.0, high_hz: float = 4200.0) -> np.ndarray:
    if y.size < 32:
        return y
    nyq = 0.485 * float(sr)
    lo = max(20.0, min(float(low_hz), nyq * 0.85))
    hi = max(lo + 50.0, min(float(high_hz), nyq))
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def make_tempo_interpolators(
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float = 120.0,
) -> Tuple[Callable[[float], int], Callable[[int], float]]:
    """
    Build `time_to_tick_fn(sec) -> int` and `tick_to_bpm_fn(tick) -> float`
    anchored directly to the Stage 1/2 dynamic tempo map (`beat_times`, `beat_ticks`).
    """
    bt_sec = np.asarray(beat_times, dtype=np.float64)
    bt_tks = np.asarray(beat_ticks, dtype=np.float64)

    def time_to_tick_fn(t_sec: float) -> int:
        if bt_sec.size < 2:
            return int(round(float(t_sec) * (global_bpm / 60.0) * TICKS_PER_BEAT))
        return int(round(float(np.interp(float(t_sec), bt_sec, bt_tks))))

    def tick_to_bpm_fn(tick: int) -> float:
        if bt_sec.size < 2:
            return float(global_bpm)
        idx = int(np.clip(np.searchsorted(bt_tks, float(tick), side="right") - 1, 0, len(bt_sec) - 2))
        dt = float(bt_sec[idx + 1] - bt_sec[idx])
        dticks = float(bt_tks[idx + 1] - bt_tks[idx])
        if dt <= 1e-4 or dticks <= 0:
            return float(global_bpm)
        local_bpm = (60.0 / dt) * (dticks / float(TICKS_PER_BEAT))
        return float(np.clip(local_bpm, 40.0, 300.0))

    return time_to_tick_fn, tick_to_bpm_fn


def extract_playable_keys_cqt(
    y_keys: np.ndarray,
    sr: int,
    time_to_tick_fn: Callable[[float], int],
    tick_to_bpm_fn: Callable[[int], float],
    y_guitar: Optional[np.ndarray] = None,
    y_other: Optional[np.ndarray] = None,
    mix_rms: Optional[np.ndarray] = None,
    mix_floor: float = 0.0,
    delta: float = 0.16,
    wait: int = 3,
    active_bass_pitches_by_bar: Optional[Dict[int, List[int]]] = None,
) -> List[KeyEvent]:
    """
    Fast, zero-TensorFlow polyphonic keyboard extractor built on librosa CQT:
      1. Computes 6-octave CQT from C2 (MIDI 36) to B7 (MIDI 107), plus phase-free CQT magnitude
         arbitrage of upper-register (`>= 260 Hz` Middle C4+, bins 24:) `y_other` when `piano.wav` drops out.
      2. Applies Dominance-Aware Cross-Stem Guitar Subtraction (`0.50 * C_gtr` where `C_gtr > 1.25 * C_keys`,
         else `0.22 * C_gtr` where keyboard/synth harmonic energy is co-active).
      3. Uses a 4-second sliding local onset ceiling so a loud solo piano intro never deafens verse/chorus chords.
      4. Detects polyphonic chord voicings via `scipy.signal.find_peaks` + Overtone Suppression (+12, +19, +24)
         and Clustered Skyline-Shell 1-Hand Filtering.
      5. Measures per-note acoustic sustain duration until CQT energy decays below 25% of attack peak.
    """
    has_piano_sig = (y_keys is not None) and (y_keys.size > 0) and (float(np.sqrt(np.mean(y_keys**2))) >= 1e-4)
    has_other_sig = (y_other is not None) and (y_other.size > 0) and (float(np.sqrt(np.mean(y_other**2))) >= 1e-4)
    if not has_piano_sig and not has_other_sig:
        return []

    if not has_piano_sig and y_other is not None:
        y_keys = np.zeros_like(y_other, dtype=np.float32)

    hop_length = HOP_LENGTH
    C_piano = np.abs(
        librosa.cqt(
            y=y_keys,
            sr=sr,
            hop_length=hop_length,
            fmin=float(librosa.note_to_hz("C2")),
            n_bins=72,
            bins_per_octave=12,
        )
    )
    C_keys = C_piano.copy()

    # Phase-free CQT magnitude arbitrage from upper-register (>= 260 Hz / Middle C4+, bins 24:) other.wav
    if has_other_sig and y_other is not None:
        if len(y_other) != len(y_keys):
            yo_pad = np.zeros(len(y_keys), dtype=np.float32)
            copy_no = min(len(y_keys), len(y_other))
            yo_pad[:copy_no] = y_other[:copy_no]
            y_other_use = yo_pad
        else:
            y_other_use = y_other
        C_other = np.abs(
            librosa.cqt(
                y=y_other_use,
                sr=sr,
                hop_length=hop_length,
                fmin=float(librosa.note_to_hz("C2")),
                n_bins=72,
                bins_per_octave=12,
            )
        )
        # Strictly restrict other.wav arbitrage to Middle C4 (MIDI 60 = bin 24, >= 261.6 Hz) and above
        C_other[:24, :] = 0.0
        nf_o = min(C_piano.shape[1], C_other.shape[1])
        if nf_o > 0:
            win_1s = max(3, int(round(1.0 * sr / hop_length)))
            kernel_1s = np.ones(win_1s, dtype=np.float64) / float(win_1s)
            p_col = np.max(C_piano[12:, :nf_o], axis=0)
            o_col = np.max(C_other[24:, :nf_o], axis=0)
            p_env = np.convolve(p_col, kernel_1s, mode="same")
            o_env = np.convolve(o_col, kernel_1s, mode="same")
            p_act_floor = max(1e-3, 0.06 * float(np.max(p_env))) if p_env.size > 0 else 1e-3
            o_act_floor = max(1e-3, 0.06 * float(np.max(o_env))) if o_env.size > 0 else 1e-3
            act_p = p_env[p_env >= p_act_floor]
            if act_p.size == 0:
                act_p = p_env[p_env > 1e-4]
            act_o = o_env[o_env >= o_act_floor]
            if act_o.size == 0:
                act_o = o_env[o_env > 1e-4]
            if act_o.size > 0:
                p_ref = float(np.percentile(act_p, 75)) if act_p.size > 0 else float(np.percentile(act_o, 75))
                o_ref = float(np.percentile(act_o, 75))
                gain_match = float(np.clip(p_ref / max(o_ref, 1e-4), 0.55, 1.15))
                p_thresh = max(0.45 * p_ref, 1e-4)
                p_ratio = np.clip(p_env / p_thresh, 0.0, 1.0)
                alpha_raw = 0.75 - 0.60 * p_ratio  # 0.15 when piano active -> 0.75 when piano drops out
                win_half = max(3, win_1s // 2)
                alpha_frames = np.convolve(
                    alpha_raw, np.ones(win_half, dtype=np.float64) / float(win_half), mode="same"
                )
                alpha_frames = np.clip(alpha_frames, 0.15, 0.75)
                C_keys[:, :nf_o] = np.maximum(
                    C_piano[:, :nf_o],
                    (alpha_frames * gain_match)[None, :] * C_other[:, :nf_o],
                )

    if y_guitar is not None and y_guitar.size > 0:
        if len(y_guitar) != len(y_keys):
            target_len = len(y_keys)
            yg_pad = np.zeros(target_len, dtype=np.float32)
            copy_n = min(target_len, len(y_guitar))
            yg_pad[:copy_n] = y_guitar[:copy_n]
            y_guitar_use = yg_pad
        else:
            y_guitar_use = y_guitar
        C_gtr = np.abs(
            librosa.cqt(
                y=y_guitar_use,
                sr=sr,
                hop_length=hop_length,
                fmin=float(librosa.note_to_hz("C2")),
                n_bins=72,
                bins_per_octave=12,
            )
        )
        nf = min(C_keys.shape[1], C_gtr.shape[1])
        # Dominance-aware guitar subtraction: 0.50x where guitar dominates (>1.25x), 0.22x where keys co-active
        gtr_sub = np.where(C_gtr[:, :nf] > 1.25 * C_keys[:, :nf], 0.50, 0.22)
        C_keys[:, :nf] = np.maximum(0.0, C_keys[:, :nf] - gtr_sub * C_gtr[:, :nf])

    # Left-Hand Keys / Synth-Bass De-Duplication (< MIDI 55 / G3, bins < 19):
    # Whenever PART BASS is active in a measure, attenuate low bins < 16 (< 165 Hz) by 0.35x and
    # suppress C_keys bins < 19 (< MIDI 55) matching the active bass pitch class so PART BASS and
    # PART KEYS never double-chart the same low synth-bass drone while preserving >= MIDI 55 voicings.
    active_bass_pcs_by_bar: Dict[int, set[int]] = {}
    if active_bass_pitches_by_bar:
        for b_idx, p_list in active_bass_pitches_by_bar.items():
            if p_list:
                active_bass_pcs_by_bar[int(b_idx)] = {int(p) % 12 for p in p_list}

    if active_bass_pcs_by_bar and C_keys.shape[1] > 0:
        bar_ticks = 4 * TICKS_PER_BEAT
        frame_times_all = librosa.frames_to_time(np.arange(C_keys.shape[1]), sr=sr, hop_length=hop_length)
        frame_bars = np.array(
            [int(time_to_tick_fn(float(ts))) // bar_ticks for ts in frame_times_all],
            dtype=np.int64,
        )
        for b_idx, bass_pcs in active_bass_pcs_by_bar.items():
            f_mask = frame_bars == b_idx
            if not np.any(f_mask):
                continue
            n_att = min(16, C_keys.shape[0])
            C_keys[:n_att, f_mask] *= 0.35
            n_sup = min(19, C_keys.shape[0])
            for bin_i in range(n_sup):
                if ((36 + bin_i) % 12) in bass_pcs:
                    C_keys[bin_i, f_mask] *= 0.05

    if float(np.max(C_keys)) < 1e-5:
        return []

    # Compute onset envelope from C3-B7 (bins 12:) using a 4-second sliding local ceiling so a loud
    # solo piano intro doesn't deafen verse/chorus keyboard onsets, floored so rest bars never blow up
    cqt_for_onset = C_keys[12:, :] if float(np.max(C_keys[12:, :])) > 1e-5 else C_keys
    col_max = np.max(cqt_for_onset, axis=0)
    col_act_floor = max(1e-3, 0.05 * float(np.max(col_max))) if col_max.size > 0 else 1e-3
    active_cols = col_max[col_max >= col_act_floor]
    if active_cols.size == 0:
        active_cols = col_max[col_max > 1e-4]
    if active_cols.size > 0:
        ref_floor = max(
            1e-4,
            float(np.percentile(active_cols, 25)),
            0.35 * float(np.percentile(active_cols, 85)),
        )
    else:
        ref_floor = 1e-3
    win_4s = max(5, int(round(4.0 * sr / hop_length)))
    sliding_max = maximum_filter1d(col_max, size=win_4s, mode="nearest")
    win_smooth = max(3, int(round(1.0 * sr / hop_length)))
    sliding_smooth = np.convolve(
        sliding_max, np.ones(win_smooth, dtype=np.float64) / float(win_smooth), mode="same"
    )
    local_ref = np.maximum(ref_floor, sliding_smooth)
    cqt_norm = cqt_for_onset / local_ref[None, :]

    onset_env = librosa.onset.onset_strength(
        S=librosa.amplitude_to_db(cqt_norm, ref=1.0, top_db=80.0),
        sr=sr,
        hop_length=hop_length,
    )
    # Winsorize extreme 1-frame staccato flux outliers so librosa.onset.onset_detect's global max()
    # scaling cannot crush legato verse/chorus keyboard chord changes across a 4-minute arrangement
    if onset_env.size > 16:
        p995_oenv = float(np.percentile(onset_env, 99.5))
        if p995_oenv > 1e-5:
            onset_env = np.minimum(onset_env, 2.25 * p995_oenv)

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        backtrack=False,
        delta=delta,
        wait=wait,
        units="frames",
    )
    if len(onset_frames) == 0:
        return []

    times = librosa.frames_to_time(np.arange(C_keys.shape[1]), sr=sr, hop_length=hop_length)
    frame_energy = np.max(C_keys, axis=0)
    fe_act_floor = max(1e-3, 0.05 * float(np.max(frame_energy))) if frame_energy.size > 0 else 1e-3
    active_fe = frame_energy[frame_energy >= fe_act_floor]
    if active_fe.size == 0:
        active_fe = frame_energy[frame_energy > 1e-4]
    spec_floor = float(np.percentile(active_fe, 12)) * 0.28 if active_fe.size > 0 else 1e-3

    events: List[KeyEvent] = []
    prev_rh_skyline: Optional[int] = None
    prev_rh_tick: int = -999999

    for idx, f_raw in enumerate(onset_frames):
        f_start = int(np.clip(f_raw, 0, C_keys.shape[1] - 1))
        raw_t_start = float(times[f_start])
        if raw_t_start < FIRST_GEM_MIN_SEC:
            continue

        if mix_rms is not None and len(mix_rms) > 0:
            mf0 = max(0, min(f_start, len(mix_rms) - 1))
            mf1 = min(len(mix_rms), mf0 + 4)
            if float(np.max(mix_rms[mf0:mf1])) < mix_floor * 1.15:
                continue

        f_end_search = (
            int(onset_frames[idx + 1])
            if (idx + 1) < len(onset_frames)
            else min(C_keys.shape[1], f_start + 80)
        )
        if f_end_search <= f_start:
            f_end_search = min(C_keys.shape[1], f_start + 4)
        if f_end_search <= f_start:
            continue

        attack_spec = np.percentile(C_keys[:, f_start : min(f_end_search, f_start + 5)], 80, axis=1)
        max_energy = float(np.max(attack_spec))
        if max_energy < max(1e-4, spec_floor):
            continue

        melodic_max = float(np.max(attack_spec[12:])) if len(attack_spec) > 12 else max_energy
        ref_energy = melodic_max if melodic_max >= 0.25 * max_energy else max_energy
        peaks, _ = find_peaks(attack_spec, height=ref_energy * 0.35, distance=2)
        if len(peaks) == 0:
            peaks = np.array([int(np.argmax(attack_spec))], dtype=int)

        # Overtone suppression: remove +12 (octave), +19 (twelfth), and +24 (2-octave) harmonics
        peaks_sorted_by_amp = sorted((int(b) for b in peaks), key=lambda b: float(attack_spec[b]), reverse=True)
        true_bins: List[int] = []
        for b in peaks_sorted_by_amp:
            is_harmonic = any(
                (b - root_b in (12, 19, 24)) and (attack_spec[b] < 0.65 * attack_spec[root_b])
                for root_b in true_bins
            )
            if not is_harmonic:
                true_bins.append(b)

        raw_tick = float(time_to_tick_fn(raw_t_start))
        s16 = round(raw_tick / float(GRID_16TH)) * GRID_16TH
        s12 = round(raw_tick / float(GRID_12TH)) * GRID_12TH
        t_start = int(s12 if (abs(raw_tick - s12) + 12.0 < abs(raw_tick - s16)) else s16)

        if active_bass_pcs_by_bar:
            bass_pcs_here = active_bass_pcs_by_bar.get(t_start // (4 * TICKS_PER_BEAT))
            if bass_pcs_here:
                true_bins = [
                    b for b in true_bins
                    if not ((36 + b) < 55 and ((36 + b) % 12) in bass_pcs_here)
                ]
                if not true_bins:
                    continue

        midi_pitches = sorted(36 + b for b in true_bins)
        p_max = midi_pitches[-1]

        # Left-Hand Bass Hijacking Guard ("Sawtooth Highway" suppression):
        # If the right hand was recently active (prev_rh_skyline >= 60 within < 2 beats = 960 ticks)
        # and this transient only contains low left-hand bass notes (< 55 and > 14 semitones below prev_rh_skyline),
        # ignore the left-hand bass thumb hit unless the right hand has rested for >= 2 beats.
        if (
            prev_rh_skyline is not None
            and prev_rh_skyline >= 60
            and (t_start - prev_rh_tick) < 2 * TICKS_PER_BEAT
            and p_max < 55
            and (prev_rh_skyline - p_max) > 14
        ):
            continue

        # Skyline-Shell 1-Hand Filter: lock to highest note (skyline) & keep notes within 12 semitones
        rh_pitches = [p for p in midi_pitches if (p_max - p) <= 12]
        if len(rh_pitches) > 4:
            inner = sorted(
                rh_pitches[1:-1],
                key=lambda p: 0 if (p_max - p) in (3, 4, 7, 8, 9, 10) else 1,
            )
            rh_pitches = sorted([rh_pitches[0]] + inner[:2] + [p_max])

        prev_rh_skyline = p_max
        prev_rh_tick = t_start

        # Fold into Pro Keys 25-key range C2 (48) to C4 (72)
        if rh_pitches[-1] > 72:
            shift = -12 * ((rh_pitches[-1] - 72 + 11) // 12)
        elif rh_pitches[0] < 48:
            shift = 12 * ((48 - rh_pitches[0] + 11) // 12)
        else:
            shift = 0
        folded = sorted({min(72, max(48, p + shift)) for p in rh_pitches})

        # Measure actual acoustic sustain duration until dominant bin drops below 25% of attack peak
        top_bin = true_bins[0]
        sustain_frames = f_start + 1
        max_sustain_frame = min(C_keys.shape[1], f_start + int(round(4.0 * sr / hop_length)))
        while (
            sustain_frames < max_sustain_frame
            and C_keys[top_bin, sustain_frames] > 0.25 * attack_spec[top_bin]
        ):
            sustain_frames += 1

        raw_t_end = float(times[min(C_keys.shape[1] - 1, sustain_frames)])
        raw_end_tick = float(time_to_tick_fn(raw_t_end))
        t_end = max(t_start + TAP_GATE_TICKS, int(round(raw_end_tick / 60.0) * 60))

        # Keep at most 3 distinct chord tones for 5-Lane Keys (lowest, middle/characteristic, skyline)
        if len(rh_pitches) > 3:
            rh_3 = [rh_pitches[0], rh_pitches[len(rh_pitches) // 2], rh_pitches[-1]]
        else:
            rh_3 = list(rh_pitches)

        if events and events[-1].tick_start == t_start:
            merged_pro = sorted(set(events[-1].pitches + folded))[:4]
            merged_raw = sorted(set(events[-1].raw_pitches + rh_3))
            if len(merged_raw) > 3:
                merged_raw = [merged_raw[0], merged_raw[len(merged_raw) // 2], merged_raw[-1]]
            events[-1].pitches = merged_pro
            events[-1].raw_pitches = merged_raw
            events[-1].tick_end = max(events[-1].tick_end, t_end)
            events[-1].attack_rms = max(events[-1].attack_rms, max_energy)
        else:
            events.append(
                KeyEvent(
                    tick_start=t_start,
                    tick_end=t_end,
                    pitches=folded,
                    raw_pitches=rh_3,
                    attack_rms=max_energy,
                )
            )

    return events


def map_pro_to_5lane_keys(events: List[KeyEvent]) -> None:
    """
    Map polyphonic right-hand `KeyEvent` voicings onto 5-Lane Keys (`0..4`) using:
      1. Phrase-Locked Linear Pitch Hashing (`(pitch - phrase_min) / max(phrase_span, 4) * 4.0`)
         so identical pitches and repeating synth/piano riffs within a 4-bar phrase always land
         on the exact same gem colors (RBN Note & Chord Consistency rule).
      2. Stateful Viterbi Dynamic Programming for smooth melodic contour, clean scale wrapping
         (`4 -> 1, 2` ascending and `0 -> 2, 3` descending), and zero rail-pinning.
      3. Interval-driven polyphonic chord voicing (`1-2`, `1-3`, `1-4`, `1-5` dyads and
         narrow `[s, s+1, s+2]` or wide `[0, 1, 4]`, `[0, 2, 4]`, `[0, 3, 4]` triads).
    """
    n_events = len(events)
    if n_events == 0:
        return

    # 1. Build 4-bar phrase pitch bounds for Phrase-Locked Pitch Hashing
    phrase_pitches: Dict[int, List[int]] = {}
    for ev in events:
        p_list = ev.raw_pitches if ev.raw_pitches else ev.pitches
        sec_idx = int(ev.tick_start // SECTION_WINDOW_TICKS)
        phrase_pitches.setdefault(sec_idx, []).extend(p_list)

    all_p = [p for plist in phrase_pitches.values() for p in plist]
    global_min = min(all_p) if all_p else 60
    global_max = max(all_p) if all_p else 72

    phrase_bounds: Dict[int, Tuple[int, int]] = {}
    for sec_idx, plist in phrase_pitches.items():
        if len(plist) >= 2:
            phrase_bounds[sec_idx] = (min(plist), max(plist))
        else:
            phrase_bounds[sec_idx] = (global_min, global_max)

    def get_phrase_locked_lane(midi_p: int, tick: int) -> float:
        sec_idx = int(tick // SECTION_WINDOW_TICKS)
        p_min, p_max = phrase_bounds.get(sec_idx, (global_min, global_max))
        span = max(p_max - p_min, 4)
        norm = float(midi_p - p_min) / float(span)
        return float(np.clip(round(norm * 4.0), 0.0, 4.0))

    def chord_span_for_pitches(pitches: List[int]) -> int:
        if len(pitches) <= 1:
            return 0
        if len(pitches) == 2:
            interval = abs(pitches[-1] - pitches[0])
            return 1 if interval <= 4 else (2 if interval <= 7 else (3 if interval <= 10 else 4))
        total_span = abs(pitches[-1] - pitches[0])
        return 4 if total_span >= 7 else 2

    dp = np.full((n_events, 5), np.inf, dtype=np.float64)
    ptr = np.zeros((n_events, 5), dtype=int)
    alpha = 1.5
    wrap_discount = 0.4
    epsilon = 60.0

    p0 = events[0].raw_pitches if events[0].raw_pitches else events[0].pitches
    span0 = chord_span_for_pitches(p0)
    prior0 = get_phrase_locked_lane(min(p0), events[0].tick_start)
    for s in range(5):
        if s + span0 <= 4:
            dp[0, s] = abs(float(s) - prior0)

    for t in range(1, n_events):
        dt = max(events[t].tick_start - events[t - 1].tick_start, 1)
        dt_pen = max(float(dt), epsilon)

        p_cur_list = events[t].raw_pitches if events[t].raw_pitches else events[t].pitches
        p_prev_list = events[t - 1].raw_pitches if events[t - 1].raw_pitches else events[t - 1].pitches

        p_t = min(p_cur_list) if len(p_cur_list) > 1 else p_cur_list[0]
        p_prev = min(p_prev_list) if len(p_prev_list) > 1 else p_prev_list[0]
        span_t = chord_span_for_pitches(p_cur_list)
        prior_s = get_phrase_locked_lane(p_t, events[t].tick_start)

        dp_pitch = p_t - p_prev
        local_span = abs(dp_pitch)

        for s in range(5):
            if s + span_t > 4:
                continue
            unary_cost = 1.35 * abs(float(s) - prior_s)

            for prev_s in range(5):
                if dp[t - 1, prev_s] == np.inf:
                    continue

                trans_cost = alpha * ((s - prev_s) ** 2) / dt_pen
                if dp_pitch == 0:
                    if s == prev_s:
                        trans_cost = 0.0
                    else:
                        trans_cost += 1000.0
                elif dp_pitch > 0:
                    if s <= prev_s:
                        if prev_s == 4 and s in (1, 2):
                            trans_cost = wrap_discount * ((s - prev_s) ** 2) / dt_pen
                        else:
                            trans_cost += 50.0
                            if s == prev_s:
                                trans_cost += 500.0
                elif dp_pitch < 0:
                    if s >= prev_s:
                        if prev_s == 0 and s in (2, 3):
                            trans_cost = wrap_discount * ((s - prev_s) ** 2) / dt_pen
                        else:
                            trans_cost += 50.0
                            if s == prev_s:
                                trans_cost += 500.0

                if local_span <= 3 and dp_pitch != 0 and abs(s - prev_s) > 1:
                    trans_cost += 200.0

                cost = dp[t - 1, prev_s] + unary_cost + trans_cost
                if cost < dp[t, s]:
                    dp[t, s] = cost
                    ptr[t, s] = prev_s

    best_last_s = int(np.argmin(dp[n_events - 1]))
    viterbi_lanes = [0] * n_events
    curr_s = best_last_s
    for t in range(n_events - 1, -1, -1):
        viterbi_lanes[t] = int(curr_s)
        curr_s = int(ptr[t, curr_s])

    # Lock repeating 1-bar/2-bar riff clusters AND identical pitch voicings within each 4-bar phrase
    cluster_slot_lanes: Dict[Tuple[int, int], int] = {}
    phrase_voicing_cache: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}

    for idx_e, ev in enumerate(events):
        p_list = sorted(ev.raw_pitches if ev.raw_pitches else ev.pitches)
        s_lane = viterbi_lanes[idx_e]
        if ev.riff_cluster_id is not None and ev.riff_slot is not None and len(p_list) == 1:
            ckey = (int(ev.riff_cluster_id), int(ev.riff_slot))
            if ckey not in cluster_slot_lanes:
                cluster_slot_lanes[ckey] = int(ev.locked_lane if ev.locked_lane is not None else s_lane)
            s_lane = cluster_slot_lanes[ckey]
        elif ev.locked_lane is not None and len(p_list) == 1:
            s_lane = int(ev.locked_lane)

        sec_idx = int(ev.tick_start // SECTION_WINDOW_TICKS)
        v_key = (sec_idx, tuple(p_list))

        if len(p_list) == 1:
            lanes = [int(np.clip(s_lane, 0, 4))]
        elif len(p_list) == 2:
            if v_key in phrase_voicing_cache:
                lanes = list(phrase_voicing_cache[v_key])
            else:
                span = chord_span_for_pitches(p_list)
                s_clamped = min(int(s_lane), 4 - span)
                lanes = [s_clamped, s_clamped + span]
                phrase_voicing_cache[v_key] = list(lanes)
        else:
            if v_key in phrase_voicing_cache:
                lanes = list(phrase_voicing_cache[v_key])
            else:
                p1, p2, p3 = p_list[0], p_list[1], p_list[-1]
                total_span = p3 - p1
                if total_span >= 7:
                    s_clamped = 0
                    ratio = float(p2 - p1) / max(float(total_span), 1.0)
                    if ratio < 0.38:
                        lanes = [s_clamped, s_clamped + 1, s_clamped + 4]
                    elif ratio > 0.62:
                        lanes = [s_clamped, s_clamped + 3, s_clamped + 4]
                    else:
                        lanes = [s_clamped, s_clamped + 2, s_clamped + 4]
                else:
                    s_clamped = min(int(s_lane), 2)
                    lanes = [s_clamped, s_clamped + 1, s_clamped + 2]
                phrase_voicing_cache[v_key] = list(lanes)

        ev.lanes_5 = sorted(set(int(np.clip(l, 0, 4)) for l in lanes))


def apply_broken_chord_and_sustain_rules(
    events: List[KeyEvent],
    tick_to_bpm_fn: Callable[[int], float],
    allow_broken_chords: bool = True,
) -> None:
    """
    Preserves broken chords (holding a root note while arpeggiating upper lanes)
    up to 3 overlapping lanes in 5-Lane Keys, while enforcing strict RBN/CARV invariants:
      - Zero same-lane overlaps (`lane in events[j].lanes_5` cuts off `120` ticks prior).
      - At least an 8th-note (`240` ticks) gap before/after any sustained chord on `PART KEYS`.
      - Never sustains quarter-note chords (`dur <= 480` ticks) on `PART KEYS`.
      - At most 3 simultaneous overlapping single-note lanes (`cutoff at events[i + 3]`).
    """
    n_events = len(events)
    if n_events == 0:
        return

    for i, ev in enumerate(events):
        if not ev.lanes_5:
            map_pro_to_5lane_keys(events)
            break

    single_gap = GRID_16TH  # 120 ticks
    for i, ev in enumerate(events):
        bpm = float(tick_to_bpm_fn(ev.tick_start))
        next_start = events[i + 1].tick_start if (i + 1) < n_events else (ev.tick_end + 960)
        next_is_chord = (len(events[i + 1].lanes_5) > 1) if (i + 1) < n_events else False
        is_chord = len(ev.lanes_5) > 1

        # RBN BPM-scaled chord release gap (always >= 240 ticks on PART KEYS per Chapter 15)
        chord_gap = max(
            GRID_8TH,
            120 if bpm <= 60 else (240 if bpm <= 120 else (360 if bpm <= 160 else (480 if bpm < 240 else 720))),
        )
        min_sustain_len = 360 if bpm > 100.0 else 240

        for lane in ev.lanes_5:
            can_overlap_next = (
                allow_broken_chords
                and (not is_chord)
                and (not next_is_chord)
                and ((i + 1) < n_events)
                and (lane not in events[i + 1].lanes_5)
                and ((ev.tick_end - next_start) >= GRID_8TH)
            )
            if can_overlap_next:
                # Scan up to 3 subsequent events: stop before same-lane re-strike, chord arrival, or 4th overlapping note
                limit_end = ev.tick_end
                for j in range(i + 1, min(n_events, i + 4)):
                    fut_ev = events[j]
                    if len(fut_ev.lanes_5) > 1:
                        limit_end = min(limit_end, fut_ev.tick_start - chord_gap)
                        break
                    if lane in fut_ev.lanes_5:
                        limit_end = min(limit_end, fut_ev.tick_start - single_gap)
                        break
                    if j == i + 3:
                        limit_end = min(limit_end, fut_ev.tick_start - single_gap)
                        break
                max_end = limit_end
            else:
                req_gap = chord_gap if (is_chord or next_is_chord) else single_gap
                max_end = next_start - req_gap

            actual_end = min(ev.tick_end, max_end)
            dur = actual_end - ev.tick_start

            # Strip stubby sustains (<= 240 ticks or <= min_sustain_len) and quarter-note chord tails (<= 480 ticks on PART KEYS)
            if dur <= max(min_sustain_len, 240) or (is_chord and dur <= GRID_4TH):
                tap_end = min(next_start - 30, ev.tick_start + TAP_GATE_TICKS)
                ev.lane_ends_5[lane] = max(ev.tick_start + 30, tap_end)
            else:
                ev.lane_ends_5[lane] = actual_end


def generate_keys_overdrive_phrases(
    onset_ticks: List[int],
    max_tick: int,
    tk: int,
    ch: int,
) -> Tuple[List[NoteEvent], int]:
    """
    Place Unison-Safe Overdrive phrases (`MIDI 116`) on `PART KEYS` only in measures
    containing `>= 2` playable keyboard notes.
    """
    total_measures = max_tick // TICKS_PER_MEASURE
    safe_limit_measure = max(0, total_measures - 8)
    if safe_limit_measure <= 0 or len(onset_ticks) < 2:
        return [], 0

    measure_counts: Dict[int, int] = {}
    for t in onset_ticks:
        m = int(t // TICKS_PER_MEASURE)
        if m < safe_limit_measure:
            measure_counts[m] = measure_counts.get(m, 0) + 1

    # Require >= 2 playable keyboard notes in the measure (Unison-Safe rule)
    active_measures = sorted(m for m, c in measure_counts.items() if c >= 2)
    if not active_measures:
        return [], 0

    n_active = len(active_measures)
    if n_active <= 10:
        target_phrases = 1
    elif n_active < 32:
        target_phrases = max(2, min(4, int(round(n_active / 9.0))))
    else:
        target_phrases = int(np.clip(round(n_active / 11.0), 4, 7))

    windows = np.array_split(active_measures, target_phrases)
    od_events: List[NoteEvent] = []
    last_end_measure = -999

    for win_idx, win in enumerate(windows):
        if len(win) == 0:
            continue
        best_m = None
        best_count = 0
        for m in win:
            m_int = int(m)
            if m_int < last_end_measure + 6:
                continue
            c = measure_counts.get(m_int, 0)
            if c >= 2 and c > best_count:
                best_count = c
                best_m = m_int

        if best_m is not None and best_count >= 2:
            next_win_first = (
                int(windows[win_idx + 1][0])
                if (win_idx + 1 < len(windows) and len(windows[win_idx + 1]) > 0)
                else safe_limit_measure
            )
            use_two_bars = (
                measure_counts.get(best_m + 1, 0) >= 2
                and (best_m + 2) <= safe_limit_measure
                and (best_m + 2) < next_win_first - 2
            )
            phrase_bars = 2 if use_two_bars else 1
            od_events.append(
                NoteEvent(
                    t=best_m * TICKS_PER_MEASURE,
                    n=PITCH_OVERDRIVE,
                    L=phrase_bars * TICKS_PER_MEASURE,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )
            last_end_measure = best_m + phrase_bars

    return od_events, len(od_events)


def compile_key_events_to_5lane_track(
    key_events: List[KeyEvent],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tick_to_bpm_fn: Optional[Callable[[int], float]] = None,
    tk: int = 4,
    ch: int = 3,
) -> Tuple[EventList, int, int, dict]:
    """
    Compile a list of `KeyEvent` objects into a 4-difficulty RB3/YARG `PART KEYS` Pytakt `EventList`
    with Phrase-Locked Viterbi 5-Lane mapping, 3-Lane Broken-Chord sustains, and Unison-Safe Overdrive.
    """
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    if tick_to_bpm_fn is None:
        def _default_bpm(_t: int) -> float:
            return float(global_bpm)
        tick_to_bpm_fn = _default_bpm

    if not key_events:
        empty_diff = {
            "Hard": {"gems": 0, "onsets": 0, "chords": 0, "triads": 0, "sustains": 0, "hopos": 0},
            "Medium": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
            "Easy": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
        }
        return EventList([], duration=max_tick), 0, 0, {
            "onset_events": 0,
            "single_notes": 0,
            "chords": 0,
            "dyads": 0,
            "triads": 0,
            "broken_chords": 0,
            "playable_gems": 0,
            "total_midi_events": 0,
            "sustain_events": 0,
            "sustain_gems": 0,
            "hopo_count": 0,
            "force_strum_count": 0,
            "overdrive_phrases": 0,
            "trill_lanes": 0,
            "difficulties": empty_diff,
        }

    map_pro_to_5lane_keys(key_events)
    apply_broken_chord_and_sustain_rules(key_events, tick_to_bpm_fn, allow_broken_chords=True)

    note_events: List[NoteEvent] = []
    resolved_events: List[dict] = []

    single_note_count = 0
    dyad_count = 0
    triad_count = 0
    broken_chord_count = 0
    sustain_event_count = 0
    sustain_note_count = 0
    hopo_count = 0
    force_strum_count = 0

    prev_tick = 0
    prev_lanes: List[int] = []
    prev_attack_rms = 0.0
    prev_was_hopo = False

    for i, ev in enumerate(key_events):
        t_cur = int(ev.tick_start)
        lanes = sorted(set(ev.lanes_5))
        if len(lanes) == 1:
            single_note_count += 1
        elif len(lanes) == 2:
            dyad_count += 1
        elif len(lanes) >= 3:
            lanes = lanes[:3]
            triad_count += 1

        next_t = key_events[i + 1].tick_start if (i + 1) < len(key_events) else (ev.tick_end + 960)
        lane_durs = [max(30, int(ev.lane_ends_5.get(l, t_cur + TAP_GATE_TICKS) - t_cur)) for l in lanes]
        max_L = max(lane_durs) if lane_durs else TAP_GATE_TICKS
        is_sustain = any(d > 240 for d in lane_durs)

        if is_sustain:
            sustain_event_count += 1
            sustain_note_count += sum(1 for d in lane_durs if d > 240)
            if len(lanes) == 1 and (i + 1) < len(key_events) and (t_cur + max_L) > next_t:
                broken_chord_count += 1

        is_hopo = False
        if i > 0:
            dt = t_cur - prev_tick
            is_chord = len(lanes) > 1 or len(prev_lanes) > 1
            same_lane = lanes == prev_lanes
            attack_ratio = float(ev.attack_rms) / max(float(prev_attack_rms), 1e-6)

            if is_chord or same_lane or dt > 240:
                is_hopo = False
            elif dt <= 160 and attack_ratio < 1.35:
                is_hopo = True
                hopo_L = TAP_GATE_TICKS if (120 < max_L <= 240) else max_L
                note_events.append(
                    NoteEvent(t=t_cur, n=PITCH_FORCE_HOPO, L=hopo_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                hopo_count += 1
            elif 160 < dt <= 240 and (attack_ratio <= 0.78 or (prev_was_hopo and attack_ratio <= 1.10)):
                is_hopo = True
                hopo_L = TAP_GATE_TICKS if (120 < max_L <= 240) else max_L
                note_events.append(
                    NoteEvent(t=t_cur, n=PITCH_FORCE_HOPO, L=hopo_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                hopo_count += 1

        for lane in lanes:
            l_end = int(ev.lane_ends_5.get(lane, t_cur + TAP_GATE_TICKS))
            l_dur = max(30, l_end - t_cur)
            if 120 < l_dur <= 240:
                l_dur = TAP_GATE_TICKS
            note_events.append(
                NoteEvent(
                    t=t_cur,
                    n=EXPERT_PITCHES[lane],
                    L=l_dur,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )

        resolved_events.append(
            {
                "tick": t_cur,
                "lanes": lanes,
                "L": max_L,
                "raw_dur": max(TAP_GATE_TICKS, int(ev.tick_end - t_cur)),
                "attack_rms": float(ev.attack_rms),
                "is_hopo": is_hopo,
                "is_banjo": False,
                "is_hook": False,
                "riff_cluster_id": ev.riff_cluster_id,
            }
        )
        prev_tick = t_cur
        prev_lanes = lanes
        prev_attack_rms = float(ev.attack_rms)
        prev_was_hopo = is_hopo

    reduced_events, diff_counts = reduce_keys_difficulties(
        resolved_events, global_bpm=global_bpm, tk=tk, ch=ch
    )
    note_events.extend(reduced_events)

    od_events, od_count = generate_keys_overdrive_phrases(
        [ev["tick"] for ev in resolved_events], max_tick=max_tick, tk=tk, ch=ch
    )
    note_events.extend(od_events)

    note_events.sort(key=lambda e: (int(e.t), int(getattr(e, "n", 0))))
    track_score = EventList(note_events, duration=max_tick)

    total_chords = dyad_count + triad_count
    playable_gems = single_note_count + 2 * dyad_count + 3 * triad_count
    stats = {
        "onset_events": len(key_events),
        "single_notes": single_note_count,
        "chords": total_chords,
        "dyads": dyad_count,
        "triads": triad_count,
        "broken_chords": broken_chord_count,
        "playable_gems": playable_gems,
        "total_midi_events": len(note_events),
        "sustain_events": sustain_event_count,
        "sustain_gems": sustain_note_count,
        "hopo_count": hopo_count,
        "force_strum_count": force_strum_count,
        "overdrive_phrases": od_count,
        "trill_lanes": 0,
        "difficulties": diff_counts,
    }
    return track_score, hopo_count, force_strum_count, stats


def transcribe_and_build_keys_track(
    piano_wav: str,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int = 4,
    ch: int = 3,
    other_wav: Optional[str] = None,
    guitar_wav: Optional[str] = None,
    mix_wav: Optional[str] = None,
    intensity: str = "standard",
    kick_ticks: Optional[List[int]] = None,
    snare_ticks: Optional[List[int]] = None,
    y_guitar_cached: Optional[np.ndarray] = None,
    active_bass_pitches_by_bar: Optional[Dict[int, List[int]]] = None,
) -> Tuple[EventList, int, int, dict, List[KeyEvent]]:
    """
    End-to-end Stage 3 Polyphonic Keyboard Pipeline:
      - Loads `piano.wav` (blending synth/pad gaps from `other.wav` when appropriate),
      - Subtracts cross-stem guitar bleed (`guitar.wav` or `y_guitar_cached`) in the CQT domain,
      - Extracts right-hand polyphonic voicings via Skyline-Shell + Overtone Pruning,
      - Enforces Phrase-Locked Pitch Hashing & 3-Lane Broken Chords, and
      - Compiles the 4-difficulty `PART KEYS` track.
    """
    time_to_tick_fn, tick_to_bpm_fn = make_tempo_interpolators(beat_times, beat_ticks, global_bpm)

    if not piano_wav or not os.path.exists(piano_wav):
        trk, h_cnt, fs_cnt, stats = compile_key_events_to_5lane_track(
            [], beat_ticks=beat_ticks, global_bpm=global_bpm, tick_to_bpm_fn=tick_to_bpm_fn, tk=tk, ch=ch
        )
        return trk, h_cnt, fs_cnt, stats, []

    stem_parent = os.path.dirname(os.path.abspath(piano_wav))
    if not other_wav or not os.path.exists(other_wav):
        cand_other = os.path.join(stem_parent, "other.wav")
        if os.path.isfile(cand_other):
            other_wav = cand_other
    if not guitar_wav or not os.path.exists(guitar_wav):
        cand_guitar = os.path.join(stem_parent, "guitar.wav")
        if os.path.isfile(cand_guitar):
            guitar_wav = cand_guitar

    y_piano, sr = librosa.load(piano_wav, sr=SR, mono=True)
    y_keys = _bandpass_keys(y_piano, sr, 110.0, 4200.0)

    # Load upper-register (>= 260 Hz Middle C4+) other.wav for phase-free CQT magnitude arbitrage
    y_other_bp: Optional[np.ndarray] = None
    if other_wav and os.path.exists(other_wav):
        try:
            y_other_raw, _ = librosa.load(other_wav, sr=sr, mono=True)
            y_other_bp = _bandpass_keys(y_other_raw, sr, 260.0, 4200.0)
        except Exception:
            y_other_bp = None

    y_gtr = None
    if y_guitar_cached is not None and y_guitar_cached.size > 0:
        y_gtr = _bandpass_keys(np.asarray(y_guitar_cached, dtype=np.float32), sr, 110.0, 4200.0)
    elif guitar_wav and os.path.exists(guitar_wav):
        try:
            y_gtr_raw, _ = librosa.load(guitar_wav, sr=sr, mono=True)
            y_gtr = _bandpass_keys(y_gtr_raw, sr, 110.0, 4200.0)
        except Exception:
            y_gtr = None

    mix_rms = None
    mix_floor = 0.0
    if mix_wav and os.path.exists(mix_wav):
        try:
            y_mix, _ = librosa.load(mix_wav, sr=sr, mono=True)
            mix_rms = librosa.feature.rms(y=y_mix, hop_length=HOP_LENGTH)[0]
            act_m = mix_rms[mix_rms > 1e-5]
            mix_floor = float(np.percentile(act_m, 10)) * 0.25 if act_m.size > 0 else 0.0
        except Exception:
            mix_rms, mix_floor = None, 0.0

    delta_map = {
        "chill": 0.20,
        "relaxed": 0.20,
        "standard": 0.16,
        "balanced": 0.16,
        "technical": 0.12,
        "dense": 0.12,
    }
    delta_val = delta_map.get(str(intensity).lower(), 0.16)

    key_events = extract_playable_keys_cqt(
        y_keys=y_keys,
        sr=sr,
        time_to_tick_fn=time_to_tick_fn,
        tick_to_bpm_fn=tick_to_bpm_fn,
        y_guitar=y_gtr,
        y_other=y_other_bp,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
        delta=delta_val,
        wait=3,
        active_bass_pitches_by_bar=active_bass_pitches_by_bar,
    )

    trk, h_cnt, fs_cnt, stats = compile_key_events_to_5lane_track(
        key_events=key_events,
        beat_ticks=beat_ticks,
        global_bpm=global_bpm,
        tick_to_bpm_fn=tick_to_bpm_fn,
        tk=tk,
        ch=ch,
    )
    return trk, h_cnt, fs_cnt, stats, key_events
