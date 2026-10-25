import os
import sys
import argparse
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt
import pytakt as pt
from pytakt import Pitch, NoteEvent, EventList, tempo, timesig, title, trackname

from difficulty_reducer import reduce_drum_difficulties

# ==========================================
# DEFAULT CONSTANTS & PATHS (RB3 CUSTOMS SPEC)
# ==========================================
DEFAULT_STEM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stems_demucs", "htdemucs_6s", "01 - Agape")
DEFAULT_MIX_WAV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Test Songs", "agape_fixed.wav")
DEFAULT_GRID_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agape_beat_grid.npz")
DEFAULT_OUTPUT_MID = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agape_drums_and_tempo.mid")
DEFAULT_TITLE = "01 - Agape"

SR = 44100
HOP_LENGTH = 512
TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920  # 4 beats * 480 ticks
GRID_16TH = 120           # 480 / 4

TAP_GATE_TICKS = 60       # 32nd-note tap gem (safely between 30 and 120 ticks)
FIRST_GEM_MIN_SEC = 2.60  # No playable gems before 2.50s (+0.10s quantization margin for gamertag clearance rule)
MIN_BPM = 40.0
MAX_BPM = 300.0

NOTE_VELOCITY = 100
DRUMS_TRACK = 3
DRUMS_CHANNEL = 10

# Expert Drum Gems & Pro Drum / Overdrive Markers
PITCH_KICK = Pitch(96)
PITCH_SNARE = Pitch(97)
PITCH_HIHAT = Pitch(98)
PITCH_TOM_Y_GEM = Pitch(98)
PITCH_TOM_B_GEM = Pitch(99)
PITCH_TOM_G_GEM = Pitch(100)
PITCH_CRASH = Pitch(100)

PITCH_TOM_Y = Pitch(110)
PITCH_TOM_B = Pitch(111)
PITCH_TOM_G = Pitch(112)
PITCH_OVERDRIVE = Pitch(116)


def select_beat_tracking_audio(
    y_drums: np.ndarray,
    sr: int,
    stem_dir: str | None = None,
    mix_wav: str | None = None,
    y_fallback: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Drumless / Sparse-Drum Beat-Grid Fallback (v4.9):
      Inspects `y_drums` RMS (`drums_rms`) and 2-second window activity ratio (`active_win_ratio`).
      When `drums_rms < 0.005` or `active_win_ratio < 0.30`, blends `guitar.wav` (or `mix_wav` /
      `y_fallback`) with `y_drums` so acoustic guitar strums anchor an accurate beat grid from
      start to finish on unplugged or late-drum-entry songs.
    """
    drums_rms = float(np.sqrt(np.mean(y_drums**2))) if y_drums.size > 0 else 0.0
    win_len = max(1, 2 * int(sr))
    n_wins = max(1, len(y_drums) // win_len)
    win_rms = np.array(
        [
            float(np.sqrt(np.mean(y_drums[w * win_len : (w + 1) * win_len] ** 2)))
            for w in range(n_wins)
        ],
        dtype=np.float64,
    )
    pos_w = win_rms[win_rms > 1e-5]
    p90_w = float(np.percentile(pos_w, 90)) if pos_w.size > 0 else 0.0
    win_thresh = max(0.0025, 0.15 * p90_w)
    active_win_ratio = float(np.mean(win_rms >= win_thresh)) if win_rms.size > 0 else 0.0

    needs_fallback = (drums_rms < 0.005) or (active_win_ratio < 0.30)
    info = {
        "drums_rms": drums_rms,
        "active_win_ratio": active_win_ratio,
        "used_fallback": False,
        "fallback_source": "drums.wav",
    }
    if not needs_fallback:
        return y_drums, info

    fb_sig = None
    fb_label = ""
    if y_fallback is not None and y_fallback.size > 0:
        fb_sig = np.asarray(y_fallback, dtype=np.float32)
        fb_label = "y_fallback"
    else:
        cand_paths = []
        if stem_dir:
            cand_paths.append(("guitar.wav", os.path.join(stem_dir, "guitar.wav")))
        if mix_wav:
            cand_paths.append(("mix_wav", mix_wav))
        if stem_dir:
            cand_paths.append(("other.wav", os.path.join(stem_dir, "other.wav")))
        for lbl, cp in cand_paths:
            if cp and os.path.exists(cp):
                try:
                    y_c, _ = librosa.load(cp, sr=sr, mono=True)
                    if y_c.size > 0 and float(np.sqrt(np.mean(y_c**2))) >= 0.002:
                        fb_sig = y_c
                        fb_label = lbl
                        break
                except Exception:
                    continue

    if fb_sig is None or fb_sig.size == 0:
        return y_drums, info

    target_len = max(len(y_drums), len(fb_sig))
    d_pad = np.zeros(target_len, dtype=np.float32)
    f_pad = np.zeros(target_len, dtype=np.float32)
    d_pad[: len(y_drums)] = y_drums
    f_pad[: len(fb_sig)] = fb_sig

    f_pk = float(np.max(np.abs(f_pad)))
    if f_pk > 1e-6:
        f_pad = f_pad / f_pk
    d_pk = float(np.max(np.abs(d_pad)))
    if d_pk > 1e-6 and drums_rms >= 0.002:
        d_pad = d_pad / d_pk
        blended = (0.70 * f_pad + 0.30 * d_pad).astype(np.float32)
    else:
        blended = f_pad.astype(np.float32)

    info["used_fallback"] = True
    info["fallback_source"] = fb_label
    return blended, info


def extract_beat_grid(
    y: np.ndarray,
    sr: int,
    grid_out: str = DEFAULT_GRID_NPZ,
    stem_dir: str | None = None,
    mix_wav: str | None = None,
    y_fallback: np.ndarray | None = None,
):
    """
    Extract beat grid with start_bpm=148.0, fix half-time detection (<90 BPM -> double BPM
    and insert midpoint beats), refine BPM and beat phase via circular statistics on the
    percussive onset envelope, extrapolate bar-aligned lead-in beats to 0.0s (so the first
    musical downbeat lands on tick % 1920 == 0) and trailing beats past track end, and save .npz.
    Automatically falls back to blending `guitar.wav` / `mix_wav` when `drums.wav` is silent or sparse.
    """
    if stem_dir is not None or mix_wav is not None or y_fallback is not None:
        y_track, fb_info = select_beat_tracking_audio(
            y, sr=sr, stem_dir=stem_dir, mix_wav=mix_wav, y_fallback=y_fallback
        )
        if fb_info["used_fallback"]:
            print(
                f"  [BeatGrid] Low/sparse drum energy (rms={fb_info['drums_rms']:.4f}, "
                f"active_windows={fb_info['active_win_ratio']*100.0:.0f}%); "
                f"blending '{fb_info['fallback_source']}' for beat tracking",
                flush=True,
            )
    else:
        y_track = y

    tempo_est, beat_times = librosa.beat.beat_track(
        y=y_track, sr=sr, start_bpm=148.0, units="time", trim=False
    )
    global_bpm = float(np.atleast_1d(tempo_est)[0])
    core_beats = np.asarray(beat_times, dtype=np.float64)
    track_duration = float(len(y_track)) / float(sr)

    # 1. Fix half-time tempo (< 90 BPM -> double BPM and subdivide beat intervals with midpoints)
    if global_bpm < 90.0 and len(core_beats) >= 2:
        global_bpm *= 2.0
        midpoints = 0.5 * (core_beats[:-1] + core_beats[1:])
        doubled = np.empty(2 * len(core_beats) - 1, dtype=np.float64)
        doubled[0::2] = core_beats
        doubled[1::2] = midpoints
        core_beats = doubled

    # 2. Circular-Statistics BPM & Phase Refinement against percussive transient peaks
    oenv = librosa.onset.onset_strength(y=y_track, sr=sr, hop_length=HOP_LENGTH)
    env_times = librosa.times_like(oenv, sr=sr, hop_length=HOP_LENGTH)
    peak_frames = librosa.onset.onset_detect(
        onset_envelope=oenv,
        sr=sr,
        hop_length=HOP_LENGTH,
        backtrack=False,
        delta=0.12,
        wait=3,
        units="frames",
    )

    if len(peak_frames) >= 4:
        peak_times = env_times[peak_frames]
        peak_weights = oenv[peak_frames].astype(np.float64)
        w_sum = float(np.sum(peak_weights))
        if w_sum > 1e-8:
            cand_bpms = np.arange(
                max(MIN_BPM, global_bpm - 5.0),
                min(MAX_BPM, global_bpm + 5.0) + 1e-6,
                0.1,
            )
            phases = 2.0 * np.pi * np.outer(cand_bpms / 60.0, peak_times)
            resultant = np.abs(np.sum((peak_weights / w_sum) * np.exp(1j * phases), axis=1))
            prior = np.exp(-0.5 * ((cand_bpms - global_bpm) / 3.5) ** 2)
            best_idx = int(np.argmax(resultant * prior))
            global_bpm = round(float(cand_bpms[best_idx]), 2)

            if len(core_beats) >= 2:
                in_span = (peak_times >= core_beats[0]) & (peak_times <= core_beats[-1])
                if np.any(in_span):
                    pt_span = peak_times[in_span]
                    pw_span = peak_weights[in_span]
                    beat_pos = np.interp(
                        pt_span, core_beats, np.arange(len(core_beats), dtype=np.float64)
                    )
                    frac_err = beat_pos - np.round(beat_pos)
                    near_beat = np.abs(frac_err) <= 0.22
                    if np.any(near_beat) and float(np.sum(pw_span[near_beat])) > 1e-8:
                        angles = 2.0 * np.pi * frac_err[near_beat]
                        w_nb = pw_span[near_beat]
                        mean_angle = float(
                            np.arctan2(np.sum(w_nb * np.sin(angles)), np.sum(w_nb * np.cos(angles)))
                        )
                        med_period = float(np.median(np.diff(core_beats)))
                        phase_shift_sec = (mean_angle / (2.0 * np.pi)) * med_period
                        core_beats = np.clip(
                            core_beats + phase_shift_sec, 1e-4, max(1e-3, track_duration - 1e-4)
                        )

                # Snap individual beats toward local transient peaks within +/- 30ms
                snapped = core_beats.copy()
                min_dt = 60.0 / MAX_BPM
                for idx_b, bt_val in enumerate(core_beats):
                    cand_mask = np.abs(peak_times - bt_val) <= 0.030
                    if np.any(cand_mask):
                        c_times = peak_times[cand_mask]
                        c_weights = peak_weights[cand_mask]
                        best_peak_t = float(c_times[int(np.argmax(c_weights))])
                        snapped[idx_b] = 0.70 * best_peak_t + 0.30 * bt_val
                if np.all(np.diff(snapped) >= min_dt):
                    core_beats = snapped

                target_period = 60.0 / global_bpm
                min_period_allowed = target_period / 1.12
                max_period_allowed = target_period / 0.88

                periods = np.diff(core_beats)
                smoothed_periods = np.convolve(periods, np.ones(4) / 4.0, mode="same")
                clamped_periods = np.clip(smoothed_periods, min_period_allowed, max_period_allowed)

                new_core_beats = np.zeros_like(core_beats)
                new_core_beats[0] = core_beats[0]
                for i in range(1, len(core_beats)):
                    new_core_beats[i] = new_core_beats[i - 1] + clamped_periods[i - 1]

                for i in range(1, len(core_beats)):
                    new_core_beats[i] = 0.8 * new_core_beats[i] + 0.2 * core_beats[i]

                final_periods = np.diff(new_core_beats)
                final_periods = np.clip(final_periods, min_period_allowed, max_period_allowed)

                for i in range(1, len(core_beats)):
                    new_core_beats[i] = new_core_beats[i - 1] + final_periods[i - 1]

                core_beats = new_core_beats

    # 3. Proper Bar-Aligned Lead-In (to 0.0s) & Outro Extrapolation (past track_duration)
    min_period = 60.0 / MAX_BPM
    max_period = 60.0 / MIN_BPM
    default_period = float(np.clip(60.0 / max(global_bpm, 1e-6), min_period, max_period))
    min_period_allowed = max(min_period, default_period / 1.12)
    max_period_allowed = min(max_period, default_period / 0.88)

    if core_beats.size == 0:
        n_total = max(4, int(np.ceil(track_duration / default_period)) + 1)
        full_beat_times = np.arange(n_total, dtype=np.float64) * default_period
    else:
        lead_Slice = core_beats[: min(len(core_beats), 9)]
        lead_period = (
            float(np.clip(np.median(np.diff(lead_Slice)), min_period_allowed, max_period_allowed))
            if len(lead_Slice) >= 2
            else default_period
        )

        # Find the first 4-beat downbeat anchor in core_beats that accommodates an integer number of
        # 4-beat lead-in measures with a beat period strictly within [min_period_allowed, max_period_allowed]
        anchor_idx = 0
        chosen_n_measures = 1
        found_anchor = False
        for cand_idx in range(0, len(core_beats), 4):
            a_time = float(core_beats[cand_idx])
            if a_time < 4.0 * min_period_allowed:
                continue
            n_meas = max(1, int(round(a_time / (4.0 * lead_period))))
            p_lead = a_time / (4.0 * n_meas)
            if min_period_allowed <= p_lead <= max_period_allowed:
                anchor_idx = cand_idx
                chosen_n_measures = n_meas
                found_anchor = True
                break

        if not found_anchor:
            while anchor_idx + 4 < len(core_beats) and core_beats[anchor_idx] < 4.0 * min_period_allowed:
                anchor_idx += 4
            a_time = float(core_beats[anchor_idx])
            chosen_n_measures = max(1, int(round(a_time / (4.0 * lead_period))))

        anchor_time = float(core_beats[anchor_idx])
        if anchor_time > 0.0:
            n_lead_beats = 4 * chosen_n_measures
            lead_in_beats = np.linspace(0.0, anchor_time, n_lead_beats, endpoint=False, dtype=np.float64)
            full_beat_times = np.concatenate([lead_in_beats, core_beats[anchor_idx:]])
        else:
            full_beat_times = core_beats.copy()
            full_beat_times[0] = 0.0

        tail_slice = full_beat_times[-min(len(full_beat_times), 9) :]
        tail_period = (
            float(np.clip(np.median(np.diff(tail_slice)), min_period_allowed, max_period_allowed))
            if len(tail_slice) >= 2
            else default_period
        )
        if full_beat_times[-1] < track_duration:
            rem_sec = track_duration - float(full_beat_times[-1])
            n_tail = max(1, int(np.ceil(rem_sec / tail_period)))
            tail_beats = float(full_beat_times[-1]) + np.arange(1, n_tail + 1, dtype=np.float64) * tail_period
            full_beat_times = np.concatenate([full_beat_times, tail_beats])

    # Enforce strict [0.88 * global_bpm, 1.12 * global_bpm] beat period bounds across all beats
    if len(full_beat_times) >= 2:
        diffs = np.diff(full_beat_times)
        if np.any((diffs < min_period_allowed) | (diffs > max_period_allowed)):
            clamped_diffs = np.clip(diffs, min_period_allowed, max_period_allowed)
            full_beat_times = np.concatenate([[0.0], np.cumsum(clamped_diffs)])

    # Quantize beat timestamps to exact integer microseconds so SMF 24-bit integer tempo events integrate with 0 drift
    full_beat_times = np.round(full_beat_times * 1e6) / 1e6
    full_beat_times[0] = 0.0
    for i in range(1, len(full_beat_times)):
        if full_beat_times[i] <= full_beat_times[i - 1]:
            full_beat_times[i] = full_beat_times[i - 1] + 0.001
    full_beat_ticks = np.arange(len(full_beat_times), dtype=np.int64) * TICKS_PER_BEAT

    os.makedirs(os.path.dirname(os.path.abspath(grid_out)), exist_ok=True)
    np.savez(
        grid_out,
        beat_times=full_beat_times,
        beat_ticks=full_beat_ticks,
        global_bpm=global_bpm,
    )
    return full_beat_times, full_beat_ticks, global_bpm


# Alias for backwards compatibility
extract_and_save_beat_grid = extract_beat_grid


def build_dynamic_conductor(
    beat_times: np.ndarray,
    global_bpm: float,
    song_title: str = DEFAULT_TITLE,
    track_headers: list[tuple[str, int, int]] | None = None,
) -> EventList:
    """
    Build Pytakt Track 0 conductor score with headers and exact integrable tempo events
    computed directly from the microsecond-aligned dt of beat_times (60.0 / dt) so that
    integrating Track 0's tempo map matches np.interp(t_sec, beat_times, beat_ticks) with <1ms drift.
    """
    if track_headers is None:
        track_headers = [
            ("PART GUITAR", 1, 1),
            ("PART BASS", 2, 2),
            ("PART DRUMS", 3, 10),
            ("PART KEYS", 4, 3),
        ]
    headers = title(song_title) & timesig(4, 4)
    for t_name, tk_num, ch_num in track_headers:
        headers = headers & trackname(t_name, tk=tk_num, ch=ch_num)

    tempo_score = EventList()
    num_intervals = len(beat_times) - 1
    clamped_global = float(np.clip(global_bpm, MIN_BPM, MAX_BPM))
    low_bpm = max(MIN_BPM, 0.88 * clamped_global)
    high_bpm = min(MAX_BPM, 1.12 * clamped_global)
    min_us = int(round(6e7 / high_bpm))
    max_us = int(round(6e7 / low_bpm))

    # Track cumulative SMF integer microseconds across beats so even 1us rounding never accumulates
    cum_target_us = 0
    cum_actual_us = 0
    for i in range(num_intervals):
        dt = float(beat_times[i + 1] - beat_times[i])
        target_step_us = int(round(dt * 1e6))
        cum_target_us += target_step_us
        needed_us = cum_target_us - cum_actual_us

        step_us = int(np.clip(needed_us, min_us, max_us))
        cum_actual_us += step_us

        local_bpm = 6e7 / float(step_us) if step_us > 0 else clamped_global
        tempo_score += tempo(local_bpm, duration=TICKS_PER_BEAT)

    return headers & tempo_score


def filter_drum_band(y: np.ndarray, sr: int, btype: str, cutoff):
    """Apply 4th-order zero-phase Butterworth filter (butter + sosfiltfilt)."""
    sos = butter(4, cutoff, btype=btype, fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def load_full_mix_audibility_gate(sr: int = SR, mix_wav: str | None = DEFAULT_MIX_WAV):
    """Load full-mix WAV (if present) and compute RMS envelope and audibility floor."""
    if not mix_wav or not os.path.exists(mix_wav):
        return None, 0.0
    y_mix, _ = librosa.load(mix_wav, sr=sr, mono=True)
    mix_rms = librosa.feature.rms(y=y_mix, hop_length=HOP_LENGTH)[0]
    active = mix_rms[mix_rms > 1e-5]
    floor = float(np.percentile(active, 10)) * 0.25 if active.size > 0 else 0.0
    return mix_rms, floor


def is_onset_audible(
    t_sec: float,
    sr: int,
    mix_rms: np.ndarray | None,
    mix_floor: float,
    band_rms: np.ndarray | None = None,
    band_floor: float = 0.0,
) -> bool:
    """Enforce 2.50s First-Gem Rule and Full-Mix Audibility Gate."""
    if t_sec < FIRST_GEM_MIN_SEC:
        return False
    frame = int(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH))
    if mix_rms is not None and len(mix_rms) > 0:
        f_start = max(0, min(frame, len(mix_rms) - 1))
        f_end = min(len(mix_rms), f_start + 4)
        if float(np.max(mix_rms[f_start:f_end])) < mix_floor * 1.15:
            return False
    if band_rms is not None and len(band_rms) > 0:
        f_start = max(0, min(frame, len(band_rms) - 1))
        f_end = min(len(band_rms), f_start + 4)
        if float(np.max(band_rms[f_start:f_end])) < band_floor * 1.25:
            return False
    return True


def generate_overdrive_phrases(
    onset_ticks: list[int],
    max_tick: int,
    tk: int,
    ch: int,
) -> tuple[list[NoteEvent], int]:
    """
    Place 1- to 2-measure Overdrive phrases (Pitch 116) following classic Harmonix cadence:
      - At most 1 phrase every 8 to 12 active measures (4 to 7 phrases total per song,
        and strictly <= 8 phrases per track), avoiding the final 8 measures of the song.
    """
    total_measures = max_tick // TICKS_PER_MEASURE
    safe_limit_measure = max(0, total_measures - 8)
    if safe_limit_measure <= 0 or not onset_ticks:
        return [], 0

    measure_counts = {}
    for t in onset_ticks:
        m = int(t // TICKS_PER_MEASURE)
        if m < safe_limit_measure:
            measure_counts[m] = measure_counts.get(m, 0) + 1

    active_measures = sorted(m for m, c in measure_counts.items() if c > 0)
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
    od_events = []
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
            if c > best_count:
                best_count = c
                best_m = m_int

        if best_m is not None and best_count > 0:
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


def detect_multiband_drums(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    ai_mode: bool = False,
):
    """
    Filter drums into Kick (<120 Hz), Snare (180-2500 Hz), Toms (110-600 Hz),
    and Cymbals (>5000 Hz) with attack backtracking, 2.50s & full-mix audibility gate,
    Pro Drum Tom/Cymbal separation, Crash placement, single-pedal kick fatigue protection,
    Overdrive phrases, and Hard/Medium/Easy difficulty reduction.
    """
    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)
    drums_rms = float(np.sqrt(np.mean(y**2))) if y.size > 0 else 0.0
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    if drums_rms < 0.0035:
        empty_diff = {
            "Hard": {"gems": 0, "onsets": 0, "kicks": 0},
            "Medium": {"gems": 0, "onsets": 0, "kicks": 0},
            "Easy": {"gems": 0, "onsets": 0, "kicks": 0},
        }
        return EventList([], duration=max_tick), {
            "Onsets": 0,
            "Drums_RMS": drums_rms,
            "Kick": 0,
            "Kick_Fatigue_Dropped": 0,
            "Snare": 0,
            "Hi-Hat": 0,
            "Crash": 0,
            "Toms_Total": 0,
            "Tom_Y": 0,
            "Tom_B": 0,
            "Tom_G": 0,
            "Overdrive_Phrases": 0,
            "Playable_Gems": 0,
            "Kick_Ticks": [],
            "Difficulties": empty_diff,
        }

    y_kick = filter_drum_band(y, sr, "lowpass", 120.0)
    y_snare = filter_drum_band(y, sr, "bandpass", [180.0, 2500.0])
    y_tom = filter_drum_band(y, sr, "bandpass", [110.0, 600.0])
    y_cym = filter_drum_band(y, sr, "highpass", 5000.0)

    rms_kick = librosa.feature.rms(y=y_kick, hop_length=HOP_LENGTH)[0]
    rms_snare = librosa.feature.rms(y=y_snare, hop_length=HOP_LENGTH)[0]
    rms_tom = librosa.feature.rms(y=y_tom, hop_length=HOP_LENGTH)[0]
    rms_cym = librosa.feature.rms(y=y_cym, hop_length=HOP_LENGTH)[0]
    centroid_tom = librosa.feature.spectral_centroid(y=y_tom, sr=sr, hop_length=HOP_LENGTH)[0]

    def band_floor(r: np.ndarray, mult: float = 0.30, pct: float = 15.0) -> float:
        pos = r[r > 1e-5]
        return float(np.percentile(pos, pct)) * mult if pos.size > 0 else 0.0

    # Auto-detect high-frequency AI codec cymbal hiss / wash (> 65% active duty cycle in >5kHz band)
    cym_pos = rms_cym[rms_cym > 1e-5]
    cym_p90 = float(np.percentile(cym_pos, 90)) if cym_pos.size > 0 else 0.0
    cym_duty = float(np.mean(cym_pos >= 0.25 * cym_p90)) if (cym_pos.size > 0 and cym_p90 > 1e-6) else 0.0
    use_cym_hiss_gate = bool(ai_mode or (cym_duty > 0.65))

    floor_kick = max(band_floor(rms_kick), 0.0015)
    floor_snare = max(band_floor(rms_snare), 0.0012)
    floor_tom = max(band_floor(rms_tom), 0.0015)
    floor_cym = max(
        band_floor(rms_cym, mult=(0.45 if use_cym_hiss_gate else 0.30), pct=(25.0 if use_cym_hiss_gate else 15.0)),
        0.0008,
    )

    def snap_to_grid(times: np.ndarray) -> np.ndarray:
        raw_t = np.interp(times, beat_times, beat_ticks)
        return np.round(raw_t / GRID_16TH).astype(np.int64) * GRID_16TH

    # 1. KICK (< 120 Hz) + Single-Pedal Fatigue Filter (drop 4th consecutive 16th-note kick)
    kick_times = librosa.onset.onset_detect(
        y=y_kick, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.28, wait=4
    )
    kick_times = np.array(
        [t for t in kick_times if is_onset_audible(float(t), sr, mix_rms, mix_floor, rms_kick, floor_kick)]
    )
    raw_kick_ticks = sorted(set(int(t) for t in snap_to_grid(kick_times))) if kick_times.size > 0 else []

    filtered_kick_ticks = []
    consec_16th_kicks = 0
    fatigue_dropped = 0
    for idx, kt in enumerate(raw_kick_ticks):
        if idx == 0:
            consec_16th_kicks = 1
            filtered_kick_ticks.append(kt)
        else:
            if kt - raw_kick_ticks[idx - 1] == GRID_16TH:
                consec_16th_kicks += 1
            else:
                consec_16th_kicks = 1

            if consec_16th_kicks == 4:
                fatigue_dropped += 1
                consec_16th_kicks = 0
            else:
                filtered_kick_ticks.append(kt)

    # 2. SNARE (180 - 2500 Hz)
    snare_times = librosa.onset.onset_detect(
        y=y_snare, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.25, wait=4
    )
    snare_times = np.array(
        [t for t in snare_times if is_onset_audible(float(t), sr, mix_rms, mix_floor, rms_snare, floor_snare)]
    )
    snare_ticks = sorted(set(int(t) for t in snap_to_grid(snare_times))) if snare_times.size > 0 else []
    snare_tick_set = set(snare_ticks)

    # 3. CYMBALS (> 5000 Hz) & PRO DRUM TOMS (110 - 600 Hz tonal band)
    cym_delta = 0.28 if use_cym_hiss_gate else 0.22
    cym_wait = 4 if use_cym_hiss_gate else 3
    cym_times = librosa.onset.onset_detect(
        y=y_cym, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=cym_delta, wait=cym_wait
    )
    cym_by_tick = {}
    for t_sec in cym_times:
        t_sec = float(t_sec)
        if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_cym, floor_cym):
            continue
        frame = int(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH))
        f0 = max(0, min(frame, len(rms_cym) - 1))
        f1 = min(len(rms_cym), f0 + 4)
        e_cym = float(np.max(rms_cym[f0:f1]))
        q_tick = int(round(float(np.interp(t_sec, beat_times, beat_ticks)) / GRID_16TH) * GRID_16TH)
        if q_tick not in cym_by_tick or e_cym > cym_by_tick[q_tick]:
            cym_by_tick[q_tick] = e_cym

    kick_tick_set = set(filtered_kick_ticks)
    med_tom = float(np.median(rms_tom[rms_tom > 1e-5])) if np.any(rms_tom > 1e-5) else 1.0
    med_cym = float(np.median(rms_cym[rms_cym > 1e-5])) if np.any(rms_cym > 1e-5) else 1.0
    tom_prominence_thresh = (
        float(np.percentile(rms_tom[rms_tom > 1e-5], 75)) if np.any(rms_tom > 1e-5) else 0.0
    )

    tom_cand_times = librosa.onset.onset_detect(
        y=y_tom, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.25, wait=4
    )
    tom_hits = []
    for t_sec in tom_cand_times:
        t_sec = float(t_sec)
        if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_tom, floor_tom):
            continue
        frame = int(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH))
        f0 = max(0, min(frame, len(rms_tom) - 1))
        f1 = min(len(rms_tom), f0 + 4)

        e_tom = float(np.max(rms_tom[f0:f1]))
        e_cym = float(np.max(rms_cym[f0:f1])) if len(rms_cym) > 0 else 0.0
        q_tick = int(round(float(np.interp(t_sec, beat_times, beat_ticks)) / GRID_16TH) * GRID_16TH)

        if q_tick in snare_tick_set or q_tick in kick_tick_set:
            continue

        norm_tom = e_tom / max(med_tom, 1e-8)
        norm_cym = e_cym / max(med_cym, 1e-8)

        if e_tom >= tom_prominence_thresh and norm_tom > 1.35 * norm_cym:
            c_hz = float(np.mean(centroid_tom[f0:f1]))
            tom_hits.append((q_tick, c_hz, e_tom))

    tom_by_tick = {}
    for q_tick, c_hz, e_tom in tom_hits:
        if q_tick not in tom_by_tick or e_tom > tom_by_tick[q_tick][1]:
            tom_by_tick[q_tick] = (c_hz, e_tom)

    tom_ticks_sorted = sorted(tom_by_tick.keys())
    if len(tom_ticks_sorted) >= 3:
        c_vals = [tom_by_tick[t][0] for t in tom_ticks_sorted]
        low_cut, high_cut = np.quantile(c_vals, [0.33, 0.67])
    else:
        low_cut, high_cut = 220.0, 310.0

    tom_assignments = {}
    for t in tom_ticks_sorted:
        c_hz = tom_by_tick[t][0]
        if c_hz >= high_cut:
            tom_assignments[t] = (PITCH_TOM_Y_GEM, PITCH_TOM_Y, "Tom_Y")
        elif c_hz >= low_cut:
            tom_assignments[t] = (PITCH_TOM_B_GEM, PITCH_TOM_B, "Tom_B")
        else:
            tom_assignments[t] = (PITCH_TOM_G_GEM, PITCH_TOM_G, "Tom_G")

    tom_tick_set = set(tom_assignments.keys())

    for tt in tom_tick_set:
        cym_by_tick.pop(tt, None)

    cym_ticks_sorted = sorted(cym_by_tick.keys())
    crash_energy_thresh = (
        float(np.percentile(list(cym_by_tick.values()), 85)) if cym_by_tick else float("inf")
    )

    hihat_ticks = []
    crash_ticks = []
    for t in cym_ticks_sorted:
        e_cym = cym_by_tick[t]
        follows_tom_fill = any(0 < (t - tt) <= TICKS_PER_BEAT for tt in tom_tick_set)
        is_downbeat_accent = (t % TICKS_PER_MEASURE == 0) and (e_cym >= crash_energy_thresh)
        if follows_tom_fill or is_downbeat_accent:
            crash_ticks.append(t)
        else:
            hihat_ticks.append(t)

    # 5. Assemble Expert NoteEvents and Deduplicate (tick, pitch)
    seen_pairs = set()
    expert_note_events = []

    def emit(tick_val: int, pitch_obj: Pitch):
        key = (int(tick_val), int(pitch_obj))
        if key not in seen_pairs:
            seen_pairs.add(key)
            expert_note_events.append(
                NoteEvent(
                    t=int(tick_val),
                    n=pitch_obj,
                    L=TAP_GATE_TICKS,
                    v=NOTE_VELOCITY,
                    tk=DRUMS_TRACK,
                    ch=DRUMS_CHANNEL,
                )
            )

    for kt in filtered_kick_ticks:
        emit(kt, PITCH_KICK)
    for st in snare_ticks:
        emit(st, PITCH_SNARE)
    tom_filtered = {}
    for tt, (gem_p, marker_p, label) in tom_assignments.items():
        if tt in filtered_kick_ticks and label == "Tom_G":
            continue
        tom_filtered[tt] = (gem_p, marker_p, label)
    tom_assignments = tom_filtered

    final_hihats = []
    for ht in hihat_ticks:
        if ht in crash_ticks:
            continue
        final_hihats.append(ht)
    hihat_ticks = final_hihats

    for ht in hihat_ticks:
        emit(ht, PITCH_HIHAT)
    for ct in crash_ticks:
        emit(ct, PITCH_CRASH)

    tom_counts = {"Tom_Y": 0, "Tom_B": 0, "Tom_G": 0}
    for tt, (gem_p, marker_p, label) in tom_assignments.items():
        emit(tt, gem_p)
        emit(tt, marker_p)
        tom_counts[label] += 1

    # 6. Generate Hard (84-88), Medium (72-76), and Easy (60-64) Drum Difficulties
    reduced_drum_events, diff_counts = reduce_drum_difficulties(
        expert_note_events, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
    )

    # 7. Drum Overdrive Phrases (Pitch 116) once every 10 measures, avoiding final 8 measures
    all_playable_ticks = sorted(
        set(filtered_kick_ticks) | set(snare_ticks) | set(hihat_ticks) | set(crash_ticks) | tom_tick_set
    )
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    od_events, od_count = generate_overdrive_phrases(
        all_playable_ticks, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
    )

    all_events = expert_note_events + reduced_drum_events + od_events
    all_events.sort(key=lambda ev: (ev.t, int(ev.n)))
    drums_track = EventList(all_events, duration=max_tick)

    gem_counts = {
        "Onsets": len(all_playable_ticks),
        "Drums_RMS": drums_rms,
        "Kick": len(filtered_kick_ticks),
        "Kick_Fatigue_Dropped": fatigue_dropped,
        "Snare": len(snare_ticks),
        "Hi-Hat": len(hihat_ticks),
        "Crash": len(crash_ticks),
        "Toms_Total": len(tom_assignments),
        "Tom_Y": tom_counts["Tom_Y"],
        "Tom_B": tom_counts["Tom_B"],
        "Tom_G": tom_counts["Tom_G"],
        "Overdrive_Phrases": od_count,
        "Playable_Gems": (
            len(filtered_kick_ticks)
            + len(snare_ticks)
            + len(hihat_ticks)
            + len(crash_ticks)
            + len(tom_assignments)
        ),
        "Kick_Ticks": [int(t) for t in filtered_kick_ticks],
        "Difficulties": diff_counts,
    }
    return drums_track, gem_counts


def save_drums_to_grid_npz(
    grid_out: str,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
    drums_track: EventList,
    gem_counts: dict,
):
    """Save Stage 2 detected drum note events and summary counts directly inside `<song>_beat_grid.npz`."""
    import json

    if not grid_out:
        return
    rows = []
    for ev in drums_track:
        if isinstance(ev, NoteEvent):
            rows.append([int(ev.t), int(ev.n), int(ev.L), int(ev.v)])
    drum_events_arr = np.array(rows, dtype=np.int64) if rows else np.zeros((0, 4), dtype=np.int64)
    kick_ticks_arr = np.array(gem_counts.get("Kick_Ticks", []), dtype=np.int64)
    counts_json = json.dumps(gem_counts)
    os.makedirs(os.path.dirname(os.path.abspath(grid_out)), exist_ok=True)
    np.savez(
        grid_out,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        global_bpm=np.float64(global_bpm),
        drum_events_arr=drum_events_arr,
        drum_counts_json=np.array(counts_json),
        kick_ticks=kick_ticks_arr,
    )


def load_cached_drums_from_npz(
    grid_out: str,
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
) -> tuple[EventList | None, dict | None]:
    """Load cached Stage 2 drum NoteEvents and counts from `<song>_beat_grid.npz` in < 5 ms."""
    import json

    if not grid_out or not os.path.exists(grid_out):
        return None, None
    try:
        data = np.load(grid_out, allow_pickle=False)
        if "drum_events_arr" not in data or "drum_counts_json" not in data:
            return None, None
        arr = data["drum_events_arr"]
        counts = json.loads(str(data["drum_counts_json"].item()))
        beat_ticks = data["beat_ticks"]
        max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
        evs = [
            NoteEvent(t=int(r[0]), n=Pitch(int(r[1])), L=int(r[2]), v=int(r[3]), tk=tk, ch=ch)
            for r in arr
        ]
        return EventList(evs, duration=max_tick), counts
    except Exception:
        return None, None


# Backwards-compatible aliases
build_conductor_track = build_dynamic_conductor
detect_and_quantize_drums = detect_multiband_drums


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 2: Beat Grid Extraction, Dynamic Conductor & Multiband Pro Drums"
    )
    parser.add_argument(
        "--stem-dir",
        default=DEFAULT_STEM_DIR,
        help="Path to separated Demucs 6-stem directory",
    )
    parser.add_argument(
        "--mix-wav",
        default=DEFAULT_MIX_WAV,
        help="Path to full-mix WAV for audibility gating",
    )
    parser.add_argument(
        "--grid-out",
        default=DEFAULT_GRID_NPZ,
        help="Output .npz path for beat_times, beat_ticks, and global_bpm",
    )
    parser.add_argument(
        "--midi-out",
        default=None,
        help="Output MIDI path for conductor + drums SMF (defaults to <song_slug>_drums_and_tempo.mid)",
    )
    parser.add_argument(
        "--title",
        default=DEFAULT_TITLE,
        help="Song title for Track 0 metadata",
    )
    parser.add_argument(
        "--lead-blend-piano",
        action="store_true",
        help="Accepted for unified CLI compatibility with guitar_and_bass.py",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open Pytakt Piano Roll viewer after writing MIDI",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.midi_out:
        if args.grid_out and args.grid_out.endswith("_beat_grid.npz"):
            args.midi_out = args.grid_out[: -len("_beat_grid.npz")] + "_drums_and_tempo.mid"
        else:
            import re
            slug = re.sub(r"[^a-z0-9]+", "_", args.title.lower()).strip("_") or "song"
            args.midi_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{slug}_drums_and_tempo.mid")
    drums_wav = os.path.join(args.stem_dir, "drums.wav")

    print(f"Loading '{drums_wav}' at {SR} Hz mono...", flush=True)
    y, sr = librosa.load(drums_wav, sr=SR, mono=True)

    print("Extracting beat grid (start_bpm=148.0, half-time auto-doubling)...", flush=True)
    beat_times, beat_ticks, global_bpm = extract_beat_grid(
        y, sr, grid_out=args.grid_out, stem_dir=args.stem_dir, mix_wav=args.mix_wav
    )
    print(
        f"Saved beat grid to '{args.grid_out}' ({len(beat_times)} beat anchors, Global BPM: {global_bpm:.2f})",
        flush=True,
    )

    print(f"Building Track 0 dynamic conductor score for '{args.title}'...", flush=True)
    conductor_track = build_dynamic_conductor(beat_times, global_bpm, song_title=args.title)

    print("Filtering drum bands, separating Pro Toms/Cymbals, and reducing difficulties...", flush=True)
    # Check if stem_dir has AI stem dominance signature so Stage 2 drums apply AI cymbal hiss gate
    stage2_ai_mode = False
    try:
        g_p = os.path.join(args.stem_dir, "guitar.wav")
        b_p = os.path.join(args.stem_dir, "bass.wav")
        pi_p = os.path.join(args.stem_dir, "piano.wav")
        o_p = os.path.join(args.stem_dir, "other.wav")
        if os.path.exists(g_p) and os.path.exists(b_p):
            yg, _ = librosa.load(g_p, sr=11025, mono=True)
            yb, _ = librosa.load(b_p, sr=11025, mono=True)
            yp = librosa.load(pi_p, sr=11025, mono=True)[0] if os.path.exists(pi_p) else np.zeros(1)
            yo = librosa.load(o_p, sr=11025, mono=True)[0] if os.path.exists(o_p) else np.zeros(1)
            g_r = float(np.sqrt(np.mean(yg**2)))
            b_r = float(np.sqrt(np.mean(yb**2)))
            p_r = float(np.sqrt(np.mean(yp**2)))
            o_r = float(np.sqrt(np.mean(yo**2)))
            if b_r >= 1.55 * max(g_r, 1e-4) and (p_r + o_r) < 0.30 * max(g_r + b_r, 1e-6) and (p_r + o_r) < 0.14 * max(g_r + b_r, 1e-6):
                stage2_ai_mode = True
    except Exception:
        stage2_ai_mode = False

    drums_track, gem_counts = detect_multiband_drums(
        y, sr, beat_times, beat_ticks, mix_wav=args.mix_wav, ai_mode=stage2_ai_mode
    )
    save_drums_to_grid_npz(args.grid_out, beat_times, beat_ticks, global_bpm, drums_track, gem_counts)
    d_diff = gem_counts["Difficulties"]

    print(f"\n=== STAGE 2 DRUMS & TEMPO SUMMARY ({args.title}) ===", flush=True)
    print(f"Detected Global BPM: {global_bpm:.2f}", flush=True)
    print(
        f"PART DRUMS [Expert (96-100)]: {gem_counts['Playable_Gems']} gems "
        f"(Kick={gem_counts['Kick']} [-{gem_counts['Kick_Fatigue_Dropped']} fatigue], "
        f"Snare={gem_counts['Snare']}, Hi-Hat={gem_counts['Hi-Hat']}, Crash={gem_counts['Crash']}, "
        f"Pro Toms={gem_counts['Toms_Total']} [Y={gem_counts['Tom_Y']}, B={gem_counts['Tom_B']}, G={gem_counts['Tom_G']}]) | "
        f"Overdrive (116): {gem_counts['Overdrive_Phrases']}",
        flush=True,
    )
    print(
        f"PART DRUMS [Hard   (84-88) ]: {d_diff['Hard']['gems']} gems ({d_diff['Hard']['onsets']} onsets, {d_diff['Hard']['kicks']} kicks) | "
        f"[Medium (72-76)]: {d_diff['Medium']['gems']} gems ({d_diff['Medium']['onsets']} onsets, {d_diff['Medium']['kicks']} kicks) | "
        f"[Easy (60-62)]: {d_diff['Easy']['gems']} gems ({d_diff['Easy']['onsets']} onsets, {d_diff['Easy']['kicks']} kicks)",
        flush=True,
    )

    full_score = conductor_track & drums_track
    os.makedirs(os.path.dirname(os.path.abspath(args.midi_out)), exist_ok=True)
    full_score.writesmf(args.midi_out)
    print(f"Wrote Format-1 SMF to '{args.midi_out}'.", flush=True)

    if args.show:
        print("Launching Pytakt viewer (--show)...", flush=True)
        full_score.show()


if __name__ == "__main__":
    main()
