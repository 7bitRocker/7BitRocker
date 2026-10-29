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
DEFAULT_GRID_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "beat_grids", "agape_beat_grid.npz")
DEFAULT_OUTPUT_MID = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "beat_grids", "agape_drums_and_tempo.mid")
DEFAULT_TITLE = "01 - Agape"

SR = 44100
HOP_LENGTH = 512
TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920  # 4 beats * 480 ticks
GRID_12TH = 160           # 480 / 3 (8th-note triplet)
GRID_16TH = 120           # 480 / 4 (16th note)
GRID_24TH = 80            # 480 / 6 (16th-note triplet)

TAP_GATE_TICKS = 60       # 32nd-note tap gem (safely between 30 and 120 ticks)
FIRST_GEM_MIN_SEC = 2.60  # No playable gems before 2.50s (+0.10s quantization margin for gamertag clearance rule)
MIN_BPM = 40.0
MAX_BPM = 300.0

VEL_GHOST = 64            # Magma-safe ghost note velocity (> 40 floor per RB3 spec)
NOTE_VELOCITY = 100       # Standard RB3/YARG gem velocity
VEL_ACCENT = 120          # Accented snare backbeat / crash velocity
VEL_ROLL_LANE = 45        # Velocity 41-50 activates roll lanes on both Expert and Hard
DRUMS_TRACK = 3
DRUMS_CHANNEL = 10

# Expert Drum Gems & Pro Drum / Overdrive Markers
DRUM_ENGINE_VERSION = "v5.0"

PITCH_KICK = Pitch(96)
PITCH_SNARE = Pitch(97)
PITCH_HIHAT = Pitch(98)
PITCH_RIDE = Pitch(99)
PITCH_TOM_Y_GEM = Pitch(98)
PITCH_TOM_B_GEM = Pitch(99)
PITCH_TOM_G_GEM = Pitch(100)
PITCH_CRASH = Pitch(100)

PITCH_TOM_Y = Pitch(110)
PITCH_TOM_B = Pitch(111)
PITCH_TOM_G = Pitch(112)
PITCH_OVERDRIVE = Pitch(116)
PITCH_ROLL_1LANE = Pitch(126)
PITCH_ROLL_2LANE = Pitch(127)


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


def verify_half_time_via_snare(
    y_drums: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    global_bpm: float,
) -> bool:
    """
    Snare Backbeat Half-Time Verification (v5.2):
      - When `librosa.beat.beat_track` locks onto half-time (`70-118 BPM` instead of `140-236 BPM`),
        the true backbeat snares (Beats 2 & 4) fall on half-beat subdivisions (`beat % 1.0 ~= 0.5`).
      - Conversely, a genuine slow ballad (`< 90 BPM`) has its backbeat snares on integer beats
        (`beat % 1.0 ~= 0.0`).
      - Returns True when the beat grid should be doubled (`global_bpm *= 2.0` + midpoint beats).
    """
    if global_bpm < 68.0 and len(beat_times) >= 2:
        return True
    if len(beat_times) < 4 or (global_bpm * 2.0) > 240.0 or global_bpm > 118.0:
        return False

    y_snare = filter_drum_band(y_drums, sr, "bandpass", [180.0, 2500.0])
    snare_times = librosa.onset.onset_detect(
        y=y_snare, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.25, wait=4
    )
    if len(snare_times) < 8:
        return bool(global_bpm < 88.0)

    beat_pos = np.interp(snare_times, beat_times, np.arange(len(beat_times), dtype=np.float64))
    frac = beat_pos % 1.0
    on_beat = int(np.sum((frac <= 0.18) | (frac >= 0.82)))
    half_beat = int(np.sum((frac >= 0.32) & (frac <= 0.68)))

    if global_bpm < 90.0:
        # True slow ballad only if integer-beat snares strongly outnumber half-beat snares
        return not (on_beat >= 1.8 * max(half_beat, 1) and on_beat >= 6)
    if 90.0 <= global_bpm <= 118.0:
        # Fast punk/emo half-time lock: backbeat snares cluster on half-beats (0.5, 1.5, 2.5...)
        return (half_beat >= 1.35 * max(on_beat, 1)) and (half_beat >= 6)
    return False


def quantize_tick_adaptive(raw_tick: float, allow_triplets: bool = True) -> int:
    """
    Adaptive Dual-Grid Quantizer (`1/16` = 120 ticks vs `1/24` triplet = 80 ticks):
      - Selects the 24th-note triplet grid (`80/160/320/400` mod `480`) when a transient
        aligns strictly closer to a triplet subdivision by more than `12` ticks (`~10-12 ms`).
    """
    q16 = int(round(float(raw_tick) / GRID_16TH)) * GRID_16TH
    if not allow_triplets:
        return q16
    q24 = int(round(float(raw_tick) / GRID_24TH)) * GRID_24TH
    if abs(float(raw_tick) - q24) + 12.0 < abs(float(raw_tick) - q16):
        return q24
    return q16


def extract_beat_grid(
    y: np.ndarray,
    sr: int,
    grid_out: str = DEFAULT_GRID_NPZ,
    stem_dir: str | None = None,
    mix_wav: str | None = None,
    y_fallback: np.ndarray | None = None,
):
    """
    Extract beat grid with start_bpm=148.0, verify half-time vs slow ballad via snare backbeat
    phase (`verify_half_time_via_snare`), refine BPM and beat phase via circular statistics on the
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
    track_duration = max(float(len(y_track)) / float(sr), float(len(y)) / float(sr))
    if stem_dir and os.path.isdir(stem_dir):
        try:
            import soundfile as sf

            for _s_fn in ("drums.wav", "guitar.wav", "vocals.wav", "other.wav", "bass.wav", "piano.wav"):
                _sp = os.path.join(stem_dir, _s_fn)
                if os.path.isfile(_sp):
                    track_duration = max(track_duration, float(sf.info(_sp).duration))
        except Exception:
            pass

    # 1. Fix half-time tempo via snare backbeat phase verification (subdivide beat intervals with midpoints)
    if len(core_beats) >= 2 and verify_half_time_via_snare(y, sr, core_beats, global_bpm):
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
        target_end_sec = track_duration + 1.0
        if full_beat_times[-1] < target_end_sec:
            rem_sec = target_end_sec - float(full_beat_times[-1])
            n_tail = max(1, int(np.ceil(rem_sec / tail_period)))
            tail_beats = float(full_beat_times[-1]) + np.arange(1, n_tail + 1, dtype=np.float64) * tail_period
            full_beat_times = np.concatenate([full_beat_times, tail_beats])

    # Enforce strict [0.88 * global_bpm, 1.12 * global_bpm] beat period bounds across all beats
    if len(full_beat_times) >= 2:
        diffs = np.diff(full_beat_times)
        if np.any((diffs < min_period_allowed) | (diffs > max_period_allowed)):
            clamped_diffs = np.clip(diffs, min_period_allowed, max_period_allowed)
            full_beat_times = np.concatenate([[0.0], np.cumsum(clamped_diffs)])

    # Re-verify tail coverage after period clamping so `full_beat_times[-1] >= full_stem_duration_sec + 1.0s`
    target_end_sec = track_duration + 1.0
    if len(full_beat_times) >= 1 and float(full_beat_times[-1]) < target_end_sec:
        rem_sec = target_end_sec - float(full_beat_times[-1])
        n_tail = max(1, int(np.ceil(rem_sec / default_period)))
        tail_beats = float(full_beat_times[-1]) + np.arange(1, n_tail + 1, dtype=np.float64) * default_period
        full_beat_times = np.concatenate([full_beat_times, tail_beats])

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
    """Apply 4th-order zero-phase Butterworth filter (butter + sosfiltfilt) with Nyquist clamping."""
    nyq_limit = 0.485 * float(sr)
    if isinstance(cutoff, (list, tuple, np.ndarray)):
        low = min(float(cutoff[0]), nyq_limit * 0.90)
        high = max(low + 50.0, min(float(cutoff[1]), nyq_limit))
        safe_cutoff = [low, high]
    else:
        safe_cutoff = min(float(cutoff), nyq_limit)
    sos = butter(4, safe_cutoff, btype=btype, fs=sr, output="sos")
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


def filter_snare_ghost_notes(
    snare_by_tick: dict[int, float],
    tom_tick_set: set[int],
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[list[int], int]:
    """
    Context-Aware Snare Ghost-Note Filter (v5.0):
      - Computes the local measure's primary backbeat Snare RMS (`backbeat_snare_rms`,
        from quarter/8th snare hits on Beats 2 & 4 or `tick % 240 == 0`).
      - In standard groove measures (outside of drum fills, `< 2` tom hits and not a
        high-density phrase-ending fill bar), suppresses faint off-beat 16th-note snare
        ghost taps (`tick % 240 != 0`) whose snare envelope peak is `< 0.48 * backbeat_snare_rms`.
      - In Drum Fill measures (`>= 2` tom hits or high snare/tom density at phrase endings),
        lowers the off-beat 16th snare threshold to `0.28 * backbeat_snare_rms` so fast
        16th-note snare fills are preserved.
    Returns `(kept_snare_ticks, ghost_dropped_count)`.
    """
    if not snare_by_tick:
        return [], 0

    b24_all = [
        float(v)
        for t, v in snare_by_tick.items()
        if (int(t) % ticks_per_measure) in (TICKS_PER_BEAT, 3 * TICKS_PER_BEAT)
    ]
    grid8_all = [float(v) for t, v in snare_by_tick.items() if int(t) % 240 == 0]
    global_backbeat_rms = float(
        np.median(b24_all if b24_all else (grid8_all if grid8_all else list(snare_by_tick.values())))
    )

    by_measure: dict[int, list[int]] = {}
    for t in sorted(snare_by_tick.keys()):
        m = int(t) // ticks_per_measure
        by_measure.setdefault(m, []).append(int(t))

    toms_by_measure: dict[int, int] = {}
    for tt in tom_tick_set:
        tm = int(tt) // ticks_per_measure
        toms_by_measure[tm] = toms_by_measure.get(tm, 0) + 1

    kept_ticks: list[int] = []
    ghost_dropped = 0

    for m in sorted(by_measure.keys()):
        bar_ticks = by_measure[m]
        bar_b24 = [
            float(snare_by_tick[t])
            for t in bar_ticks
            if (t % ticks_per_measure) in (TICKS_PER_BEAT, 3 * TICKS_PER_BEAT)
        ]
        bar_g8 = [float(snare_by_tick[t]) for t in bar_ticks if t % 240 == 0]
        if bar_b24:
            backbeat_snare_rms = float(np.median(bar_b24))
        elif bar_g8:
            backbeat_snare_rms = float(np.median(bar_g8))
        else:
            near_g8 = [
                float(snare_by_tick[t])
                for dm in range(m - 2, m + 3)
                for t in by_measure.get(dm, [])
                if t % 240 == 0
            ]
            backbeat_snare_rms = float(np.median(near_g8)) if near_g8 else global_backbeat_rms

        n_toms = toms_by_measure.get(m, 0)
        off16_ticks = [t for t in bar_ticks if t % 240 != 0]
        is_phrase_end = ((m + 1) % 4 == 0)
        is_fill_measure = (
            (n_toms >= 2)
            or (is_phrase_end and (len(bar_ticks) + n_toms >= 4 or len(off16_ticks) >= 2))
            or (len(off16_ticks) >= 3 and len(bar_ticks) >= 4)
        )
        off16_thresh = (0.28 if is_fill_measure else 0.48) * backbeat_snare_rms

        for t in bar_ticks:
            if t % 240 == 0 or float(snare_by_tick[t]) >= off16_thresh:
                kept_ticks.append(t)
            else:
                ghost_dropped += 1

    return sorted(kept_ticks), ghost_dropped


def classify_3way_cymbals(
    cym_candidates: dict[int, dict],
    tom_tick_set: set[int],
    kick_tick_set: set[int],
    snare_by_tick: dict[int, float],
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> dict:
    """
    3-Way Pro Cymbal Classifier (`Hi-Hat 98` vs `Ride 99` vs `Crash 100`) +
    Snare-Wire Rattle De-Bleed & Measure-Level Right-Hand Cohesion (`v5.0`):
      1. Crash Cymbal (`Green Cymbal`, `MIDI 100`):
         Triggers when broadband cymbal energy (`rms_ride + rms_hat`) spikes
         `>= 1.55 * local_median_cymbal_rms` with sustained tail decay
         (`post_80ms_rms >= 0.45 * peak_rms`), especially on downbeats (`tick % 480 == 0`),
         synced with Kick/Snare accents, or following a tom fill (`<= 480` ticks).
      2. Snare-Wire Rattle De-Bleed on Simultaneous Cymbal Hits:
         When a non-crash cymbal candidate (`98` or `99`) lands at the exact same tick
         as a Snare hit (`MIDI 97`), requires `peak_rms >= 0.85 * median_measure_cymbal_peak`
         AND `peak_rms / max(snare_rms, 1e-6) >= 0.22` to confirm a genuine two-hand
         `Snare + Cymbal` hit rather than bottom-snare wire rattle.
      3. Ride Cymbal (`Blue Cymbal`, `MIDI 99`) vs Hi-Hat (`Yellow Cymbal`, `MIDI 98`):
         Per-hit Ride trigger: `rms_ride / (rms_hat + 1e-6) >= 0.78` AND `tail_ratio >= 0.35`.
         Measure-Level Right-Hand Cohesion (Anti-Ping-Pong Rule):
         - Within each measure, if `>= 45%` of the non-crash cymbal pulses classify as Ride (`99`),
           locks all non-crash timekeeping cymbal hits in that measure to Blue Ride (`99`).
         - If `< 25%` classify as Ride, locks that measure's timekeeping to Yellow Hi-Hat (`98`).
         - Between `25%` and `45%`, maintains the previous measure's timekeeping cymbal (`98` or `99`)
           so adjacent 8th notes never ping-pong `Y-B-Y-B`.
    """
    if not cym_candidates:
        return {
            "hihat_ticks": [],
            "ride_ticks": [],
            "crash_ticks": [],
            "wire_debleed_dropped": 0,
        }

    # Normalize candidate dictionary fields and remove any Pro Tom ticks
    norm_cands: dict[int, dict] = {}
    for raw_t, cand in cym_candidates.items():
        t = int(raw_t)
        if t in tom_tick_set:
            continue
        r_ride = float(cand.get("rms_ride", 0.0))
        r_hat = float(cand.get("rms_hat", 0.0))
        pk = float(cand.get("peak_rms", r_ride + r_hat))
        post80 = float(cand.get("post_80ms_rms", cand.get("tail_rms", 0.0)))
        t_rms = float(cand.get("tail_rms", post80))
        t_ratio = float(cand.get("tail_ratio", t_rms / max(pk, 1e-6)))
        norm_cands[t] = {
            "rms_ride": r_ride,
            "rms_hat": r_hat,
            "peak_rms": pk,
            "post_80ms_rms": post80,
            "tail_rms": t_rms,
            "tail_ratio": t_ratio,
        }

    if not norm_cands:
        return {
            "hihat_ticks": [],
            "ride_ticks": [],
            "crash_ticks": [],
            "wire_debleed_dropped": 0,
        }

    sorted_ticks = sorted(norm_cands.keys())
    all_peaks = [norm_cands[t]["peak_rms"] for t in sorted_ticks]
    global_med_cym = float(np.median(all_peaks)) if all_peaks else 1e-4
    non_snare_peaks = [
        norm_cands[t]["peak_rms"] for t in sorted_ticks if t not in snare_by_tick
    ]
    global_non_snare_med = (
        float(np.median(non_snare_peaks)) if non_snare_peaks else global_med_cym
    )

    by_measure: dict[int, list[int]] = {}
    for t in sorted_ticks:
        by_measure.setdefault(t // ticks_per_measure, []).append(t)

    crash_ticks: list[int] = []
    non_crash_ticks: list[int] = []
    wire_debleed_dropped = 0
    last_crash_tick = -999999

    for t in sorted_ticks:
        c = norm_cands[t]
        pk = c["peak_rms"]
        post80 = c["post_80ms_rms"]
        m = t // ticks_per_measure

        # Local neighborhood median cymbal RMS (+/- 2 measures)
        local_pks = [
            norm_cands[nt]["peak_rms"]
            for dm in range(m - 2, m + 3)
            for nt in by_measure.get(dm, [])
        ]
        local_med_cym = float(np.median(local_pks)) if local_pks else global_med_cym

        follows_tom_fill = any(0 < (t - tt) <= TICKS_PER_BEAT for tt in tom_tick_set)
        is_beat_or_accent = (
            (t % TICKS_PER_BEAT == 0)
            or (t in kick_tick_set)
            or (t in snare_by_tick)
            or follows_tom_fill
        )
        is_crash_spike = (
            (pk >= 1.55 * local_med_cym)
            and (post80 >= 0.45 * pk)
            and is_beat_or_accent
        )
        is_post_fill_crash = follows_tom_fill and (post80 >= 0.35 * pk) and (pk >= 0.90 * local_med_cym)

        if (is_crash_spike or is_post_fill_crash) and (
            (t - last_crash_tick >= TICKS_PER_BEAT) or (pk >= 1.85 * local_med_cym and t % 240 == 0)
        ):
            crash_ticks.append(t)
            last_crash_tick = t
            continue

        # Snare-Wire Rattle De-Bleed on simultaneous Snare + non-crash Cymbal hits
        if t in snare_by_tick:
            bar_non_snare = [
                norm_cands[bt]["peak_rms"]
                for bt in by_measure.get(m, [])
                if bt not in snare_by_tick
            ]
            bar_onbeat_non_snare = [
                norm_cands[bt]["peak_rms"]
                for bt in by_measure.get(m, [])
                if bt not in snare_by_tick and (bt % TICKS_PER_BEAT == 0)
            ]
            if bar_non_snare and bar_onbeat_non_snare:
                med_measure_cym = min(
                    float(np.median(bar_non_snare)),
                    float(np.median(bar_onbeat_non_snare)),
                )
            elif bar_non_snare:
                med_measure_cym = float(np.median(bar_non_snare))
            else:
                near_non_snare = [
                    norm_cands[bt]["peak_rms"]
                    for dm in range(m - 1, m + 2)
                    for bt in by_measure.get(dm, [])
                    if bt not in snare_by_tick
                ]
                med_measure_cym = (
                    float(np.median(near_non_snare))
                    if near_non_snare
                    else global_non_snare_med
                )
            snare_rms_t = float(snare_by_tick.get(t, 0.0))
            cym_to_snare_ratio = pk / max(snare_rms_t, 1e-6)
            if (pk < 0.85 * med_measure_cymbal_floor(med_measure_cym)) or (cym_to_snare_ratio < 0.22):
                wire_debleed_dropped += 1
                continue

        non_crash_ticks.append(t)

    # Per-hit Ride (99) vs Hi-Hat (98) acoustic classification + Measure-Level Right-Hand Cohesion
    raw_is_ride: dict[int, bool] = {}
    for t in non_crash_ticks:
        c = norm_cands[t]
        ride_bell_ratio = c["rms_ride"] / (c["rms_hat"] + 1e-6)
        raw_is_ride[t] = (ride_bell_ratio >= 0.78) and (c["tail_ratio"] >= 0.35)

    non_crash_by_measure: dict[int, list[int]] = {}
    for t in non_crash_ticks:
        non_crash_by_measure.setdefault(t // ticks_per_measure, []).append(t)

    hihat_ticks: list[int] = []
    ride_ticks: list[int] = []
    prev_bar_cym = 98  # Default right-hand timekeeping to Yellow Hi-Hat (98)

    for m in sorted(non_crash_by_measure.keys()):
        bar_hits = non_crash_by_measure[m]
        # Prefer non-snare cymbal hits for the measure's Ride vs Hi-Hat vote so 2.4-4.8 kHz snare crack doesn't bias Ride ratio
        clean_bar_hits = [t for t in bar_hits if t not in snare_by_tick]
        vote_hits = clean_bar_hits if clean_bar_hits else bar_hits
        ride_frac = sum(1 for t in vote_hits if raw_is_ride.get(t, False)) / float(len(vote_hits))
        if ride_frac >= 0.45:
            bar_cym = 99
        elif ride_frac < 0.25:
            bar_cym = 98
        else:
            bar_cym = prev_bar_cym

        prev_bar_cym = bar_cym
        if bar_cym == 99:
            ride_ticks.extend(bar_hits)
        else:
            hihat_ticks.extend(bar_hits)

    return {
        "hihat_ticks": sorted(hihat_ticks),
        "ride_ticks": sorted(ride_ticks),
        "crash_ticks": sorted(crash_ticks),
        "wire_debleed_dropped": wire_debleed_dropped,
    }


def med_measure_cymbal_floor(val: float) -> float:
    return max(float(val), 1e-6)


def assign_pro_toms_locally(
    tom_by_tick: dict[int, tuple[float, float]],
    kick_tick_set: set[int],
) -> dict[int, tuple[Pitch, Pitch, str]]:
    """
    Local Fill-Window Tom Centroid Sorting + Anti-Crossover & Kick-Bleed Veto (v5.2):
      - Groups detected tom hits into contiguous fill windows (`dt <= 1920` ticks).
      - Sorts spectral centroids locally within each fill window (>= 3 toms) so a
        3-tom descending fill always maps cleanly across High (`98+110`) -> Mid (`99+111`) -> Floor (`100+112`)
        regardless of global song-wide EQ drift.
      - Enforces monotonic left-to-right pad progression (`Y -> B -> G`) when raw spectral
        centroids descend across rapid fill steps (`dt <= 480` ticks).
      - Suppresses Floor Tom (`100+112`) hits that co-occur on the same tick as a Kick (`96`)
        (Kick-Suppresses-Floor-Tom bleed veto).
    """
    if not tom_by_tick:
        return {}

    tom_ticks_sorted = sorted(int(t) for t in tom_by_tick.keys())
    all_c_vals = [float(tom_by_tick[t][0]) for t in tom_ticks_sorted]
    if len(tom_ticks_sorted) >= 3:
        global_low, global_high = (float(x) for x in np.quantile(all_c_vals, [0.33, 0.67]))
    else:
        global_low, global_high = 220.0, 310.0

    # Filter obvious low-frequency kick-bleed tom candidates before computing local fill quantiles
    clean_ticks = [
        t for t in tom_ticks_sorted
        if not (t in kick_tick_set and float(tom_by_tick[t][0]) <= global_low)
    ]
    if not clean_ticks:
        return {}

    # Group into contiguous fill windows (gap <= 1 measure)
    windows: list[list[int]] = []
    for t in clean_ticks:
        if not windows or (t - windows[-1][-1]) > TICKS_PER_MEASURE:
            windows.append([t])
        else:
            windows[-1].append(t)

    rank_to_spec = {
        0: (PITCH_TOM_Y_GEM, PITCH_TOM_Y, "Tom_Y"),
        1: (PITCH_TOM_B_GEM, PITCH_TOM_B, "Tom_B"),
        2: (PITCH_TOM_G_GEM, PITCH_TOM_G, "Tom_G"),
    }

    tom_assignments: dict[int, tuple[Pitch, Pitch, str]] = {}
    for win in windows:
        win_c = [float(tom_by_tick[t][0]) for t in win]
        if len(win) >= 3 and (max(win_c) - min(win_c)) >= 20.0:
            low_cut, high_cut = (float(x) for x in np.quantile(win_c, [0.33, 0.67]))
        else:
            low_cut, high_cut = global_low, global_high

        win_ranks: list[int] = []
        for idx, t in enumerate(win):
            c_hz = win_c[idx]
            if c_hz >= high_cut:
                r = 0
            elif c_hz >= low_cut:
                r = 1
            else:
                r = 2

            # Anti-crossover & descending contour progression during rapid tom runs
            if idx > 0 and (t - win[idx - 1]) <= TICKS_PER_BEAT:
                if c_hz < win_c[idx - 1] - 15.0:
                    r = max(r, min(2, win_ranks[idx - 1] + 1))
                elif c_hz < win_c[idx - 1] - 8.0 and r < win_ranks[idx - 1]:
                    r = win_ranks[idx - 1]
            win_ranks.append(r)

        for t, r in zip(win, win_ranks):
            gem_p, marker_p, label = rank_to_spec[r]
            if t in kick_tick_set and label == "Tom_G":
                continue
            tom_assignments[t] = (gem_p, marker_p, label)

    return tom_assignments


def apply_expert_drum_playability_vetoes(
    snare_ticks: list[int],
    hihat_ticks: list[int],
    ride_ticks: list[int],
    crash_ticks: list[int],
    tom_assignments: dict[int, tuple[Pitch, Pitch, str]],
) -> tuple[list[int], list[int], list[int], list[int], dict[int, tuple[Pitch, Pitch, str]], dict[str, int]]:
    """
    Enforce the 5 Deterministic STRUM / RBN 2.0 Expert Drum Playability Rules (v5.2):
      1. Crash/Ride Co-Stack Veto: Never stack Blue Ride (`99`) + Green Crash (`100`) on the same tick.
      2. Tom/Cymbal Same-Lane Veto: Ensure no cymbal (`98/99/100`) shares a tick with a Pro Tom on the same lane.
      3. Snare/Hi-Hat Fast Roll Veto: Reclassify isolated off-beat Hi-Hat (`98`) hits flanked on both sides
         by 16th-note Snare (`97`) hits (`dt <= 120` ticks) into Snare (`97`).
      4. Pre-Crash Flam Relief: Within `<= 240` ticks (`1/8` note) before a Crash (`100`), strip secondary
         hand pads from two-hand flams (`97+98`, `97+99`, `97+Tom`) so the right hand can reach the Crash.
      5. Two-Hand Physical Cap: Cap simultaneous hand gems (`97..100`) to at most 2 per tick.
    """
    snare_set = {int(t) for t in snare_ticks}
    hihat_set = {int(t) for t in hihat_ticks}
    ride_set = {int(t) for t in ride_ticks}
    crash_set = {int(t) for t in crash_ticks}
    toms = dict(tom_assignments)

    veto_stats = {
        "crash_ride_costack_vetoed": 0,
        "snare_roll_hat_converted": 0,
        "pre_crash_flam_relieved": 0,
        "three_hand_capped": 0,
    }

    # 1. Crash/Ride Co-Stack Veto & Tom/Cymbal Same-Lane Veto
    for ct in list(crash_set):
        if ct in ride_set:
            ride_set.discard(ct)
            veto_stats["crash_ride_costack_vetoed"] += 1
        if ct in hihat_set:
            hihat_set.discard(ct)

    for tt in list(toms.keys()):
        hihat_set.discard(tt)
        ride_set.discard(tt)
        if tt in crash_set:
            # Post-fill downbeat crash takes priority over a simultaneous tom bleed hit
            toms.pop(tt, None)

    # 2. Snare / Hi-Hat Fast Roll Veto
    for ht in sorted(list(hihat_set)):
        if ht % TICKS_PER_BEAT == 0:
            continue
        has_prev_snare = any(0 < (ht - st) <= GRID_16TH for st in snare_set)
        has_next_snare = any(0 < (st - ht) <= GRID_16TH for st in snare_set)
        if has_prev_snare and has_next_snare:
            hihat_set.discard(ht)
            snare_set.add(ht)
            veto_stats["snare_roll_hat_converted"] += 1

    # 3. Pre-Crash Flam Relief (<= 240 ticks before a Crash)
    sorted_crashes = sorted(crash_set)
    if sorted_crashes:
        all_hand_ticks = sorted(snare_set | hihat_set | ride_set | set(toms.keys()))
        for t in all_hand_ticks:
            if any(0 < (ct - t) <= 240 for ct in sorted_crashes):
                if t in snare_set and (t in hihat_set or t in ride_set or t in toms):
                    hihat_set.discard(t)
                    ride_set.discard(t)
                    toms.pop(t, None)
                    veto_stats["pre_crash_flam_relieved"] += 1

    # 4. Strict Two-Hand Physical Cap (<= 2 hand pads per tick)
    all_ticks = sorted(snare_set | hihat_set | ride_set | crash_set | set(toms.keys()))
    for t in all_ticks:
        active_hands = []
        if t in snare_set:
            active_hands.append("snare")
        if t in crash_set:
            active_hands.append("crash")
        if t in toms:
            active_hands.append("tom")
        if t in ride_set:
            active_hands.append("ride")
        if t in hihat_set:
            active_hands.append("hihat")
        if len(active_hands) > 2:
            for drop_kind in active_hands[2:]:
                if drop_kind == "hihat":
                    hihat_set.discard(t)
                elif drop_kind == "ride":
                    ride_set.discard(t)
                elif drop_kind == "tom":
                    toms.pop(t, None)
                elif drop_kind == "crash":
                    crash_set.discard(t)
            veto_stats["three_hand_capped"] += 1

    return (
        sorted(snare_set),
        sorted(hihat_set),
        sorted(ride_set),
        sorted(crash_set),
        toms,
        veto_stats,
    )


def generate_drum_roll_lanes(
    expert_note_events: list[NoteEvent],
    max_tick: int,
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
) -> list[NoteEvent]:
    """
    Detect sustained 16th-note (or faster, `dt <= 120` ticks) drum rolls of `>= 8` hits
    and emit RB3 Standard Roll (`126`, 1-pad) or Special Roll (`127`, 2-pad alternating)
    free-form lane markers with velocity `50` (active on both Expert and Hard).
    """
    by_tick: dict[int, list[int]] = {}
    for ev in expert_note_events:
        p = int(ev.n)
        if 97 <= p <= 100:
            by_tick.setdefault(int(ev.t), []).append(p)

    sorted_ticks = sorted(by_tick.keys())
    if len(sorted_ticks) < 8:
        return []

    roll_events: list[NoteEvent] = []
    run_ticks: list[int] = [sorted_ticks[0]]

    def _flush_run(ticks_seq: list[int]):
        if len(ticks_seq) < 8:
            return
        start_t = ticks_seq[0]
        end_t = min(max_tick, ticks_seq[-1] + 15)
        if (ticks_seq[-1] - start_t + GRID_16TH) < 2 * TICKS_PER_BEAT:
            return
        pads = {p for t in ticks_seq for p in by_tick.get(t, [])}
        if len(pads) == 1:
            roll_events.append(
                NoteEvent(t=start_t, n=PITCH_ROLL_1LANE, L=end_t - start_t, v=VEL_ROLL_LANE, tk=tk, ch=ch)
            )
        elif len(pads) == 2:
            roll_events.append(
                NoteEvent(t=start_t, n=PITCH_ROLL_2LANE, L=end_t - start_t, v=VEL_ROLL_LANE, tk=tk, ch=ch)
            )

    for t in sorted_ticks[1:]:
        if (t - run_ticks[-1]) <= GRID_16TH and len(by_tick[t]) == 1:
            run_ticks.append(t)
        else:
            _flush_run(run_ticks)
            run_ticks = [t]
    _flush_run(run_ticks)
    return roll_events


def build_drums_2x_track(
    drums_track: EventList,
    gem_counts: dict,
    tk: int,
    ch: int = DRUMS_CHANNEL,
) -> EventList | None:
    """
    Build `PART DRUMS_2X` (RB3/C3 Double-Bass Drum Track) when 2x 16th-note kicks
    were thinned by the single-pedal fatigue filter (`Kick_Fatigue_Dropped > 0`):
      - Restores all un-thinned Expert kicks (`Kick_Ticks_2X`) on `MIDI 96`.
      - Keeps Hard (`84-88`), Medium (`72-76`), and Easy (`60-64`) identical (1x pedal per RB3 spec).
    """
    kicks_1x = set(int(t) for t in gem_counts.get("Kick_Ticks", []))
    kicks_2x = sorted(set(int(t) for t in gem_counts.get("Kick_Ticks_2X", [])))
    if len(kicks_2x) <= len(kicks_1x):
        return None

    evs_2x: list[NoteEvent] = []
    seen_kicks: set[int] = set()
    for ev in drums_track:
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            t = int(ev.t)
            if p == int(PITCH_KICK):
                seen_kicks.add(t)
            evs_2x.append(
                NoteEvent(t=t, n=Pitch(p), L=int(ev.L), v=int(ev.v), tk=tk, ch=ch)
            )

    for kt in kicks_2x:
        if kt not in seen_kicks:
            evs_2x.append(
                NoteEvent(t=int(kt), n=PITCH_KICK, L=TAP_GATE_TICKS, v=NOTE_VELOCITY, tk=tk, ch=ch)
            )

    evs_2x.sort(key=lambda e: (int(e.t), int(e.n)))
    return EventList(evs_2x, duration=int(getattr(drums_track, "duration", 0)))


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
    Ride Bell/Bow (2400-4800 Hz), and Hi-Hat Sizzle/Air (5500-12000 Hz) with attack backtracking,
    2.50s & full-mix audibility gate, Pro Drum Tom/Cymbal separation, 3-Way Cymbal routing
    (Yellow Hi-Hat 98 vs Blue Ride 99 vs Green Crash 100), Measure-Level Right-Hand Cohesion,
    Context-Aware Snare Ghost-Note & Snare-Wire De-Bleed filtering, Local Fill-Window Tom Sorting,
    5 Deterministic STRUM/RBN Playability Vetoes, single-pedal kick fatigue protection (plus 2X cache),
    Overdrive phrases, and Tempo-Aware Hard/Medium/Easy difficulty reduction (v5.0 / v5.2).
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
            "Drum_Engine_Version": DRUM_ENGINE_VERSION,
            "Onsets": 0,
            "Drums_RMS": drums_rms,
            "Kick": 0,
            "Kick_Fatigue_Dropped": 0,
            "Snare": 0,
            "Snare_Ghost_Dropped": 0,
            "Hi-Hat": 0,
            "HiHat_Y": 0,
            "Ride": 0,
            "Ride_B": 0,
            "Crash": 0,
            "Crash_G": 0,
            "Snare_Wire_Debleed_Dropped": 0,
            "Toms_Total": 0,
            "Tom_Y": 0,
            "Tom_B": 0,
            "Tom_G": 0,
            "Overdrive_Phrases": 0,
            "Playable_Gems": 0,
            "Kick_Ticks": [],
            "Kick_Ticks_2X": [],
            "Difficulties": empty_diff,
        }

    global_bpm_est = (
        float(60.0 / max(float(np.median(np.diff(beat_times))), 1e-3))
        if len(beat_times) >= 2
        else 120.0
    )

    y_kick = filter_drum_band(y, sr, "lowpass", 120.0)
    y_snare = filter_drum_band(y, sr, "bandpass", [180.0, 2500.0])
    y_tom = filter_drum_band(y, sr, "bandpass", [110.0, 600.0])
    y_ride = filter_drum_band(y, sr, "bandpass", [2400.0, 4800.0])
    y_hat = filter_drum_band(y, sr, "bandpass", [5500.0, 12000.0])
    y_cym = (0.45 * y_ride + y_hat).astype(np.float32)

    rms_kick = librosa.feature.rms(y=y_kick, hop_length=HOP_LENGTH)[0]
    rms_snare = librosa.feature.rms(y=y_snare, hop_length=HOP_LENGTH)[0]
    rms_tom = librosa.feature.rms(y=y_tom, hop_length=HOP_LENGTH)[0]
    # Short-window (11.6 ms) sub-band RMS envelopes so 50-180 ms decay tails are free of attack-window smearing
    short_win = max(256, HOP_LENGTH)
    rms_ride_short = librosa.feature.rms(y=y_ride, frame_length=short_win, hop_length=HOP_LENGTH)[0]
    rms_hat_short = librosa.feature.rms(y=y_hat, frame_length=short_win, hop_length=HOP_LENGTH)[0]
    rms_cym = rms_ride_short + rms_hat_short
    centroid_tom = librosa.feature.spectral_centroid(y=y_tom, sr=sr, hop_length=HOP_LENGTH)[0]
    flatness_snare = librosa.feature.spectral_flatness(y=y_snare, hop_length=HOP_LENGTH)[0]

    def band_floor(r: np.ndarray, mult: float = 0.30, pct: float = 15.0) -> float:
        pos = r[r > 1e-5]
        return float(np.percentile(pos, pct)) * mult if pos.size > 0 else 0.0

    use_cym_hiss_gate = bool(ai_mode)

    floor_kick = max(band_floor(rms_kick), 0.0015)
    floor_snare = max(band_floor(rms_snare), 0.0012)
    floor_tom = max(band_floor(rms_tom), 0.0015)
    floor_cym = band_floor(
        rms_cym,
        mult=(0.45 if use_cym_hiss_gate else 0.30),
        pct=(25.0 if use_cym_hiss_gate else 15.0),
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
    raw_snare_by_tick: dict[int, float] = {}
    for t_sec in snare_times:
        t_sec = float(t_sec)
        if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_snare, floor_snare):
            continue
        frame = int(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH))
        f0 = max(0, min(frame, len(rms_snare) - 1))
        f1 = min(len(rms_snare), f0 + 4)
        e_snare = float(np.max(rms_snare[f0:f1]))
        q_tick = int(round(float(np.interp(t_sec, beat_times, beat_ticks)) / GRID_16TH) * GRID_16TH)
        if q_tick not in raw_snare_by_tick or e_snare > raw_snare_by_tick[q_tick]:
            raw_snare_by_tick[q_tick] = e_snare

    # 3. CYMBALS (Ride 2.4-4.8 kHz + Hi-Hat 5.5-12 kHz) & PRO DRUM TOMS (110 - 600 Hz tonal band)
    hat_delta = 0.24 if use_cym_hiss_gate else 0.16
    ride_delta = 0.26 if use_cym_hiss_gate else 0.18
    cym_wait = 4 if use_cym_hiss_gate else 3
    hat_times = librosa.onset.onset_detect(
        y=y_hat, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=hat_delta, wait=cym_wait
    )
    ride_times = librosa.onset.onset_detect(
        y=y_ride, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=ride_delta, wait=cym_wait
    )
    n_short = len(rms_ride_short)
    f_80_off0 = max(1, int(round(0.065 * sr / HOP_LENGTH)))
    f_80_off1 = max(f_80_off0 + 1, int(round(0.110 * sr / HOP_LENGTH)))
    f_tail_off0 = max(1, int(round(0.050 * sr / HOP_LENGTH)))
    f_tail_off1 = max(f_tail_off0 + 1, int(round(0.180 * sr / HOP_LENGTH)))

    cym_candidates: dict[int, dict] = {}
    for is_ride_band, cand_times in ((False, hat_times), (True, ride_times)):
        for t_sec in cand_times:
            t_sec = float(t_sec)
            if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_cym, floor_cym):
                continue
            frame = int(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH))
            f0 = max(0, min(frame, n_short - 1))
            f_att = min(n_short, f0 + 4)
            r_ride = float(np.max(rms_ride_short[f0:f_att]))
            r_hat = float(np.max(rms_hat_short[f0:f_att]))
            pk_rms = r_ride + r_hat

            t80_0 = min(n_short - 1, f0 + f_80_off0)
            t80_1 = min(n_short, f0 + f_80_off1)
            post80_rms = (
                float(np.median(rms_ride_short[t80_0:t80_1] + rms_hat_short[t80_0:t80_1]))
                if t80_1 > t80_0
                else 0.0
            )

            tl_0 = min(n_short - 1, f0 + f_tail_off0)
            tl_1 = min(n_short, f0 + f_tail_off1)
            tail_rms = (
                float(np.median(rms_ride_short[tl_0:tl_1] + rms_hat_short[tl_0:tl_1]))
                if tl_1 > tl_0
                else 0.0
            )
            tail_ratio = tail_rms / max(pk_rms, 1e-6)
            q_tick = int(round(float(np.interp(t_sec, beat_times, beat_ticks)) / GRID_16TH) * GRID_16TH)

            # For candidates coming ONLY from the 2.4-4.8 kHz Ride band, ignore Snare ticks (where snare snap lives)
            # and require genuine Ride bell ratio & decay tail
            if is_ride_band and q_tick not in cym_candidates:
                if q_tick in raw_snare_by_tick:
                    continue
                if (r_ride / (r_hat + 1e-6) < 0.78) or (tail_ratio < 0.35):
                    continue

            if q_tick not in cym_candidates or pk_rms > cym_candidates[q_tick]["peak_rms"]:
                cym_candidates[q_tick] = {
                    "rms_ride": r_ride,
                    "rms_hat": r_hat,
                    "peak_rms": pk_rms,
                    "post_80ms_rms": post80_rms,
                    "tail_rms": tail_rms,
                    "tail_ratio": tail_ratio,
                }

    kick_tick_set = set(filtered_kick_ticks)
    med_tom = float(np.median(rms_tom[rms_tom > 1e-5])) if np.any(rms_tom > 1e-5) else 1.0
    med_cym = float(np.median(rms_cym[rms_cym > 1e-5])) if np.any(rms_cym > 1e-5) else 1.0
    tom_prominence_thresh = (
        float(np.percentile(rms_tom[rms_tom > 1e-5], 75)) if np.any(rms_tom > 1e-5) else 0.0
    )

    # Strong snare reference so faint off-beat 16th ghost taps don't block real tom hits
    g8_snare_vals = [v for t, v in raw_snare_by_tick.items() if t % 240 == 0]
    med_backbeat_snare = (
        float(np.median(g8_snare_vals))
        if g8_snare_vals
        else (float(np.median(list(raw_snare_by_tick.values()))) if raw_snare_by_tick else 0.0)
    )
    strong_snare_ticks = {
        t for t, v in raw_snare_by_tick.items() if (t % 240 == 0) or (v >= 0.48 * med_backbeat_snare)
    }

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
        e_hat = float(np.max(rms_hat_short[f0:f1])) if len(rms_hat_short) > 0 else 0.0
        flat_val = float(np.mean(flatness_snare[f0:f1])) if len(flatness_snare) > 0 else 0.0
        q_tick = int(round(float(np.interp(t_sec, beat_times, beat_ticks)) / GRID_16TH) * GRID_16TH)

        if q_tick in kick_tick_set:
            continue

        # Snare vs. Tom Wire-Sizzle & Spectral Flatness Disambiguation (v5.2):
        # Allow a resonant rack/floor tom to override a false-positive snare trigger when tonal
        # energy (`110-600 Hz`) dominates snare band energy and lacks high-frequency wire sizzle.
        if q_tick in strong_snare_ticks:
            sn_e = float(raw_snare_by_tick.get(q_tick, 0.0))
            if not (e_tom >= 1.85 * sn_e and e_hat < 0.35 * e_tom and flat_val < 0.12):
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

    tom_assignments = assign_pro_toms_locally(tom_by_tick, kick_tick_set)
    tom_tick_set = set(tom_assignments.keys())

    # 4. Context-Aware Snare Ghost-Note Filter + 3-Way Pro Cymbal Classification
    for tt in tom_tick_set:
        raw_snare_by_tick.pop(tt, None)

    snare_ticks, snare_ghost_dropped = filter_snare_ghost_notes(
        raw_snare_by_tick, tom_tick_set, ticks_per_measure=TICKS_PER_MEASURE
    )
    kept_snare_by_tick = {t: raw_snare_by_tick[t] for t in snare_ticks if t in raw_snare_by_tick}

    cym_res = classify_3way_cymbals(
        cym_candidates,
        tom_tick_set=tom_tick_set,
        kick_tick_set=kick_tick_set,
        snare_by_tick=kept_snare_by_tick,
        ticks_per_measure=TICKS_PER_MEASURE,
    )
    hihat_ticks = [ht for ht in cym_res["hihat_ticks"] if ht not in cym_res["crash_ticks"]]
    ride_ticks = [
        rt for rt in cym_res["ride_ticks"] if rt not in cym_res["crash_ticks"] and rt not in set(hihat_ticks)
    ]
    crash_ticks = cym_res["crash_ticks"]
    wire_debleed_dropped = int(cym_res["wire_debleed_dropped"])

    # 4b. Apply 5 Deterministic STRUM / RBN Playability Vetoes
    (
        snare_ticks,
        hihat_ticks,
        ride_ticks,
        crash_ticks,
        tom_assignments,
        veto_stats,
    ) = apply_expert_drum_playability_vetoes(
        snare_ticks=snare_ticks,
        hihat_ticks=hihat_ticks,
        ride_ticks=ride_ticks,
        crash_ticks=crash_ticks,
        tom_assignments=tom_assignments,
    )
    tom_tick_set = set(tom_assignments.keys())

    # 5. Assemble Expert NoteEvents with Magma-Safe Dynamic Velocities (64 / 100 / 120) and Deduplicate (tick, pitch)
    seen_pairs = set()
    expert_note_events = []

    def emit(tick_val: int, pitch_obj: Pitch, vel: int = NOTE_VELOCITY):
        key = (int(tick_val), int(pitch_obj))
        if key not in seen_pairs:
            seen_pairs.add(key)
            expert_note_events.append(
                NoteEvent(
                    t=int(tick_val),
                    n=pitch_obj,
                    L=TAP_GATE_TICKS,
                    v=int(max(41, min(127, vel))),
                    tk=DRUMS_TRACK,
                    ch=DRUMS_CHANNEL,
                )
            )

    for kt in filtered_kick_ticks:
        emit(kt, PITCH_KICK, NOTE_VELOCITY)
    for st in snare_ticks:
        sn_e = float(kept_snare_by_tick.get(st, med_backbeat_snare))
        if (st % 240 != 0) and (sn_e < 0.65 * max(med_backbeat_snare, 1e-6)):
            sn_vel = VEL_GHOST
        elif ((st % TICKS_PER_MEASURE) in (TICKS_PER_BEAT, 3 * TICKS_PER_BEAT)) and (
            sn_e >= 1.25 * max(med_backbeat_snare, 1e-6)
        ):
            sn_vel = VEL_ACCENT
        else:
            sn_vel = NOTE_VELOCITY
        emit(st, PITCH_SNARE, sn_vel)
    for ht in hihat_ticks:
        emit(ht, PITCH_HIHAT, NOTE_VELOCITY)
    for rt in ride_ticks:
        emit(rt, PITCH_RIDE, NOTE_VELOCITY)
    for ct in crash_ticks:
        emit(ct, PITCH_CRASH, VEL_ACCENT)

    tom_counts = {"Tom_Y": 0, "Tom_B": 0, "Tom_G": 0}
    for tt, (gem_p, marker_p, label) in tom_assignments.items():
        emit(tt, gem_p, NOTE_VELOCITY)
        emit(tt, marker_p, NOTE_VELOCITY)
        tom_counts[label] += 1

    # 6. Generate Hard (84-88), Medium (72-76), and Easy (60-64) Drum Difficulties (with Tempo-Aware Caps)
    reduced_drum_events, diff_counts = reduce_drum_difficulties(
        expert_note_events, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL, global_bpm=global_bpm_est
    )

    # 7. Drum Overdrive Phrases (Pitch 116) and Drum Roll Lanes (126 / 127)
    all_playable_ticks = sorted(
        set(filtered_kick_ticks)
        | set(snare_ticks)
        | set(hihat_ticks)
        | set(ride_ticks)
        | set(crash_ticks)
        | tom_tick_set
    )
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    od_events, od_count = generate_overdrive_phrases(
        all_playable_ticks, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
    )
    roll_events = generate_drum_roll_lanes(
        expert_note_events, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
    )

    all_events = expert_note_events + reduced_drum_events + od_events + roll_events
    all_events.sort(key=lambda ev: (ev.t, int(ev.n)))
    drums_track = EventList(all_events, duration=max_tick)

    gem_counts = {
        "Drum_Engine_Version": DRUM_ENGINE_VERSION,
        "Onsets": len(all_playable_ticks),
        "Drums_RMS": drums_rms,
        "Kick": len(filtered_kick_ticks),
        "Kick_Fatigue_Dropped": fatigue_dropped,
        "Snare": len(snare_ticks),
        "Snare_Ghost_Dropped": snare_ghost_dropped,
        "Hi-Hat": len(hihat_ticks),
        "HiHat_Y": len(hihat_ticks),
        "Ride": len(ride_ticks),
        "Ride_B": len(ride_ticks),
        "Crash": len(crash_ticks),
        "Crash_G": len(crash_ticks),
        "Snare_Wire_Debleed_Dropped": wire_debleed_dropped,
        "Toms_Total": len(tom_assignments),
        "Tom_Y": tom_counts["Tom_Y"],
        "Tom_B": tom_counts["Tom_B"],
        "Tom_G": tom_counts["Tom_G"],
        "Overdrive_Phrases": od_count,
        "Roll_Lanes": len(roll_events),
        "Veto_Stats": veto_stats,
        "Playable_Gems": (
            len(filtered_kick_ticks)
            + len(snare_ticks)
            + len(hihat_ticks)
            + len(ride_ticks)
            + len(crash_ticks)
            + len(tom_assignments)
        ),
        "Kick_Ticks": [int(t) for t in filtered_kick_ticks],
        "Kick_Ticks_2X": [int(t) for t in raw_kick_ticks],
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
    """Save Stage 2 detected drum note events, `drum_engine_version`, and summary counts inside `<song>_beat_grid.npz`."""
    import json

    if not grid_out:
        return
    rows = []
    for ev in drums_track:
        if isinstance(ev, NoteEvent):
            rows.append([int(ev.t), int(ev.n), int(ev.L), int(ev.v)])
    drum_events_arr = np.array(rows, dtype=np.int64) if rows else np.zeros((0, 4), dtype=np.int64)
    kick_ticks_arr = np.array(gem_counts.get("Kick_Ticks", []), dtype=np.int64)
    counts_copy = dict(gem_counts)
    counts_copy["Drum_Engine_Version"] = DRUM_ENGINE_VERSION
    counts_json = json.dumps(counts_copy)
    os.makedirs(os.path.dirname(os.path.abspath(grid_out)), exist_ok=True)
    np.savez(
        grid_out,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        global_bpm=np.float64(global_bpm),
        drum_engine_version=np.array(DRUM_ENGINE_VERSION),
        drum_events_arr=drum_events_arr,
        drum_counts_json=np.array(counts_json),
        kick_ticks=kick_ticks_arr,
    )


def load_cached_drums_from_npz(
    grid_out: str,
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
    required_version: str | None = DRUM_ENGINE_VERSION,
) -> tuple[EventList | None, dict | None]:
    """Load cached Stage 2 drum NoteEvents and counts from `<song>_beat_grid.npz` if `drum_engine_version == required_version`."""
    import json

    if not grid_out or not os.path.exists(grid_out):
        return None, None
    try:
        data = np.load(grid_out, allow_pickle=False)
        if "drum_events_arr" not in data or "drum_counts_json" not in data:
            return None, None
        counts = json.loads(str(data["drum_counts_json"].item()))
        cached_ver = (
            str(data["drum_engine_version"].item())
            if "drum_engine_version" in data
            else str(counts.get("Drum_Engine_Version", ""))
        )
        if required_version is not None and cached_ver != required_version:
            return None, None
        arr = data["drum_events_arr"]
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
        "--refresh-drums",
        action="store_true",
        help="Reuse cached beat_times from --grid-out and re-run only v5.0 detect_multiband_drums",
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
            args.midi_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "beat_grids", f"{slug}_drums_and_tempo.mid")
    drums_wav = os.path.join(args.stem_dir, "drums.wav")

    print(f"Loading '{drums_wav}' at {SR} Hz mono...", flush=True)
    y, sr = librosa.load(drums_wav, sr=SR, mono=True)

    reused_beats = False
    if args.refresh_drums and args.grid_out and os.path.exists(args.grid_out):
        try:
            gdata = np.load(args.grid_out, allow_pickle=False)
            if "beat_times" in gdata and "beat_ticks" in gdata and "global_bpm" in gdata:
                beat_times = gdata["beat_times"]
                beat_ticks = gdata["beat_ticks"]
                global_bpm = float(gdata["global_bpm"])
                reused_beats = True
                print(
                    f"Reused cached beat grid from '{args.grid_out}' ({len(beat_times)} beat anchors, Global BPM: {global_bpm:.2f})",
                    flush=True,
                )
        except Exception:
            reused_beats = False

    if not reused_beats:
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

    print("Filtering drum bands, separating Pro Toms/Cymbals (3-Way v5.0), and reducing difficulties...", flush=True)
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

    print(f"\n=== STAGE 2 DRUMS & TEMPO SUMMARY ({args.title} | {DRUM_ENGINE_VERSION}) ===", flush=True)
    print(f"Detected Global BPM: {global_bpm:.2f}", flush=True)
    print(
        f"PART DRUMS [Expert (96-100)]: {gem_counts['Playable_Gems']} gems "
        f"(Kick(96)={gem_counts['Kick']} [-{gem_counts['Kick_Fatigue_Dropped']} fatigue], "
        f"Snare(97)={gem_counts['Snare']} [-{gem_counts.get('Snare_Ghost_Dropped', 0)} ghost], "
        f"HiHat_Y(98)={gem_counts['Hi-Hat']}, Ride_B(99)={gem_counts.get('Ride', 0)}, Crash_G(100)={gem_counts['Crash']}, "
        f"Pro Toms={gem_counts['Toms_Total']} [Tom_Y(110)={gem_counts['Tom_Y']}, Tom_B(111)={gem_counts['Tom_B']}, Tom_G(112)={gem_counts['Tom_G']}]) | "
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
