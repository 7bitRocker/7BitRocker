import os
import re
import shutil
import subprocess
import sys
import threading
import argparse
import mido
import numpy as np
import soundfile as _sf
if not hasattr(_sf, "SoundFileRuntimeError"):
    _sf.SoundFileRuntimeError = getattr(_sf, "LibsndfileError", RuntimeError)  # type: ignore[attr-defined]
import librosa
from scipy.signal import butter, sosfiltfilt
from pytakt import Pitch, NoteEvent, MetaEvent, M_TEXT, EventList, tempo, timesig, title, trackname

from charting_rules_and_profiles import (
    DEFAULT_INSTRUMENT_DIAL,
    EXPERT_CHARTING_RULES,
    HARD_LANE_VELOCITY,
    HARD_MIN_FIRST_GEM_SEC,
    MAX_BPM as RULES_MAX_BPM,
    MIN_BPM as RULES_MIN_BPM,
    TICKS_16TH,
    TICKS_24TH_TRIPLET,
    TICKS_32ND,
    TICKS_8TH,
    TICKS_BAR_4_4,
    TICKS_TRIPLET_16TH,
    TPQN,
    clamp_instrument_dial,
    resolve_instrument_dial_params,
)
from difficulty_reducer import reduce_drum_difficulties
from human_feel_coach import (
    get_audio_cache_aux,
    set_audio_cache_aux,
    smooth_biomechanical_micro_stutters,
)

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
TICKS_PER_BEAT = TPQN
TICKS_PER_MEASURE = TICKS_BAR_4_4  # 4 beats * 480 ticks
GRID_8TH = TICKS_8TH               # 480 / 2 (8th note)
GRID_12TH = TICKS_TRIPLET_16TH     # 480 / 3 (8th-note triplet)
GRID_16TH = TICKS_16TH             # 480 / 4 (16th note)
GRID_24TH = TICKS_24TH_TRIPLET     # 480 / 6 (16th-note triplet)

TAP_GATE_TICKS = TICKS_32ND        # 32nd-note tap gem (safely between 30 and 120 ticks)
FIRST_GEM_MIN_SEC = round(HARD_MIN_FIRST_GEM_SEC + 0.10, 2)  # No playable gems before 2.50s (+0.10s quantization margin for gamertag clearance rule)
MIN_BPM = RULES_MIN_BPM
MAX_BPM = RULES_MAX_BPM

VEL_GHOST = 64            # Magma-safe ghost note velocity (> 40 floor per RB3 spec)
NOTE_VELOCITY = 100       # Standard RB3/YARG gem velocity
VEL_ACCENT = 120          # Accented snare backbeat / crash velocity
VEL_ROLL_LANE = HARD_LANE_VELOCITY  # Velocity 41-50 activates roll lanes on both Expert and Hard
DRUMS_TRACK = 3
DRUMS_CHANNEL = 10

# Expert Drum Gems & Pro Drum / Overdrive Markers
DRUM_ENGINE_VERSION = "v6.0.1"
BEAT_GRID_VERSION = "v5.8.0"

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

# RB3 Drummer Avatar Animation Pitches (MIDI 24-51)
PITCH_ANIM_KICK_RF = Pitch(24)
PITCH_ANIM_SNARE_LH = Pitch(26)
PITCH_ANIM_SNARE_RH = Pitch(27)
PITCH_ANIM_HIHAT_LH = Pitch(30)
PITCH_ANIM_HIHAT_RH = Pitch(31)
PITCH_ANIM_CRASH1 = Pitch(36)
PITCH_ANIM_CRASH2 = Pitch(38)
PITCH_ANIM_RIDE_RH = Pitch(42)
PITCH_ANIM_TOM1_LH = Pitch(46)
PITCH_ANIM_TOM1_RH = Pitch(47)
PITCH_ANIM_TOM2_LH = Pitch(48)
PITCH_ANIM_TOM2_RH = Pitch(49)
PITCH_ANIM_FTOM_LH = Pitch(50)
PITCH_ANIM_FTOM_RH = Pitch(51)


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
    stem_dir: str | None = None,
    mix_wav: str | None = None,
) -> bool:
    """
    Snare Backbeat Half-Time Verification (v5.2 / v5.6.3):
      - When `librosa.beat.beat_track` locks onto half-time (`70-118 BPM` instead of `140-236 BPM`),
        the true backbeat snares (Beats 2 & 4) fall on half-beat subdivisions (`beat % 1.0 ~= 0.5`).
      - Conversely, a genuine slow ballad (`< 90 BPM`) has its backbeat snares on integer beats
        (`beat % 1.0 ~= 0.0`).
      - For half-time indie/folk stomps (`68-90 BPM` on `drums.wav` where floor-tom/snare lands on Beat 3
        of `2x` tempo = integer beats of `1x`), cross-checks `guitar.wav` / `mix_wav` at the unbiased
        log-midpoint prior `global_bpm * sqrt(2)` and doubles when harmonic pulse locks near `2x`.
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
        # Guard against blindly doubling slow drumless acoustic/piano ballads (`< 88 BPM`):
        # require clear half-beat onset clustering on `y_drums` (which is `y_track` when called from `extract_beat_grid`)
        if global_bpm >= 88.0:
            return False
        oenv_fb = librosa.onset.onset_strength(y=y_drums, sr=sr, hop_length=HOP_LENGTH)
        fb_times = librosa.onset.onset_detect(
            onset_envelope=oenv_fb, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=False, delta=0.14, wait=3
        )
        if len(fb_times) < 8:
            return bool(global_bpm < 68.0)
        fb_pos = np.interp(fb_times, beat_times, np.arange(len(beat_times), dtype=np.float64))
        fb_frac = fb_pos % 1.0
        fb_on = int(np.sum((fb_frac <= 0.18) | (fb_frac >= 0.82)))
        fb_half = int(np.sum((fb_frac >= 0.32) & (fb_frac <= 0.68)))
        return bool(fb_half >= 0.85 * max(fb_on, 1) and fb_half >= 6)

    beat_pos = np.interp(snare_times, beat_times, np.arange(len(beat_times), dtype=np.float64))
    frac = beat_pos % 1.0
    on_beat = int(np.sum((frac <= 0.18) | (frac >= 0.82)))
    half_beat = int(np.sum((frac >= 0.32) & (frac <= 0.68)))

    if global_bpm < 90.0:
        # True slow ballad only if integer-beat snares strongly outnumber half-beat snares
        if not (on_beat >= 1.8 * max(half_beat, 1) and on_beat >= 6):
            return True
        # Half-time folk/indie drum stomp check: verify against harmonic pulse at unbiased log-midpoint prior
        harm_paths = []
        if stem_dir:
            harm_paths.append(os.path.join(stem_dir, "guitar.wav"))
        if mix_wav:
            harm_paths.append(mix_wav)
        mid_prior = float(global_bpm * np.sqrt(2.0))
        for hp in harm_paths:
            if hp and os.path.isfile(hp):
                try:
                    y_h, _ = librosa.load(hp, sr=sr, mono=True)
                    if y_h.size > 0 and float(np.sqrt(np.mean(y_h**2))) >= 0.005:
                        t_h, _ = librosa.beat.beat_track(
                            y=y_h, sr=sr, start_bpm=mid_prior, tightness=100, units="time", trim=False
                        )
                        harm_bpm = float(np.atleast_1d(t_h)[0])
                        if 1.80 * global_bpm <= harm_bpm <= 2.20 * global_bpm:
                            return True
                        break
                except Exception:
                    continue
        return False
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


def refine_onset_attack_times(
    y_track: np.ndarray,
    sr: int,
    oenv: np.ndarray,
    peak_frames: np.ndarray,
) -> np.ndarray:
    """
    Locate the causal rising-edge transient attack timestamp for each `onset_detect` peak
    so beat anchors align to the physical drum/percussion attack rather than delayed STFT flux peaks.
    """
    if len(peak_frames) == 0:
        return np.zeros(0, dtype=np.float64)
    hop_fast = max(32, sr // 1000)  # ~1.0 ms resolution
    win_fast = hop_fast * 4         # ~4.0 ms strictly causal backward window [t - win_fast, t]
    sq = np.pad(np.asarray(y_track, dtype=np.float64) ** 2, (win_fast, 0), mode="constant")
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    ends = np.arange(win_fast, len(sq), hop_fast, dtype=np.int64)
    fast_rms = np.sqrt(np.maximum(0.0, csum[ends] - csum[ends - win_fast]) / float(win_fast))
    fast_flux = np.maximum(0.0, np.diff(fast_rms, prepend=fast_rms[0]))
    env_times = librosa.times_like(oenv, sr=sr, hop_length=HOP_LENGTH)

    refined = np.empty(len(peak_frames), dtype=np.float64)
    search_back_sec = 0.028
    search_fwd_sec = 0.014
    for i, pf in enumerate(peak_frames):
        t_pk = float(env_times[int(pf)])
        i0 = max(0, int(np.floor((t_pk - search_back_sec) * sr / hop_fast)))
        i1 = min(len(fast_rms), int(np.ceil((t_pk + search_fwd_sec) * sr / hop_fast)) + 1)
        if i1 <= i0 + 1:
            refined[i] = t_pk
            continue
        seg_rms = fast_rms[i0:i1]
        seg_flux = fast_flux[i0:i1]
        pre_i0 = max(0, i0 - int(round(0.025 * sr / hop_fast)))
        base_rms = float(np.percentile(fast_rms[pre_i0 : max(pre_i0 + 1, i0 + 2)], 25)) if i0 > 0 else 0.0
        pk_local_idx = int(np.argmax(seg_rms))
        pk_rms = float(seg_rms[pk_local_idx])
        if pk_rms <= base_rms + 1e-5:
            refined[i] = t_pk
            continue
        thresh = base_rms + 0.20 * (pk_rms - base_rms)
        att_idx = pk_local_idx
        while att_idx > 0 and seg_rms[att_idx - 1] >= thresh:
            att_idx -= 1
        flux_pk_idx = int(np.argmax(seg_flux[: pk_local_idx + 1]))
        chosen_idx = (
            min(att_idx, flux_pk_idx)
            if seg_flux[flux_pk_idx] >= 0.35 * float(np.max(seg_flux))
            else att_idx
        )
        s_lo = max(0, (i0 + max(0, chosen_idx - 2)) * hop_fast)
        s_hi = min(len(y_track), max(int(round((t_pk + 0.010) * sr)), (i0 + pk_local_idx + 2) * hop_fast))
        abs_seg = np.abs(y_track[s_lo:s_hi])
        s_pk = float(np.max(abs_seg)) if len(abs_seg) > 0 else 0.0
        pre_s0 = max(0, s_lo - int(0.015 * sr))
        s_base = (
            float(np.percentile(np.abs(y_track[pre_s0 : max(pre_s0 + 1, s_lo + 1)]), 50))
            if s_lo > 0
            else 0.0
        )
        if s_pk > max(3.0 * s_base, 1e-4):
            above = np.where(abs_seg >= s_base + 0.18 * (s_pk - s_base))[0]
            if len(above) > 0:
                refined[i] = float(s_lo + int(above[0])) / float(sr)
                continue
        refined[i] = float((i0 + chosen_idx) * hop_fast) / float(sr)
    return refined


def measure_transient_to_grid_alignment(
    y_audio: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    conductor_score: EventList | None = None,
    true_transient_times: np.ndarray | None = None,
) -> dict:
    """
    Measure source-transient-to-grid alignment (`ms`) separately from Track 0 conductor-to-grid
    agreement (`ms`) so beat-grid smoothing offsets are never masked by conductor self-consistency.
    """
    bt = np.asarray(beat_times, dtype=np.float64)
    if true_transient_times is not None and len(true_transient_times) > 0:
        trans_times = np.asarray(true_transient_times, dtype=np.float64)
    else:
        oenv = librosa.onset.onset_strength(y=y_audio, sr=sr, hop_length=HOP_LENGTH)
        pf = librosa.onset.onset_detect(
            onset_envelope=oenv,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=0.12,
            wait=3,
            units="frames",
        )
        trans_times = refine_onset_attack_times(y_audio, sr, oenv, pf)

    beat_signed_ms: list[float] = []
    if len(bt) >= 2 and len(trans_times) > 0:
        med_p = float(np.median(np.diff(bt)))
        tol_beat = 0.22 * med_p
        for t_tr in trans_times:
            idx = int(np.argmin(np.abs(bt - float(t_tr))))
            diff_s = float(bt[idx] - float(t_tr))
            if true_transient_times is not None or abs(diff_s) <= tol_beat:
                beat_signed_ms.append(diff_s * 1000.0)

    arr_ms = np.asarray(beat_signed_ms, dtype=np.float64)
    if arr_ms.size > 0:
        tr_signed = float(np.mean(arr_ms))
        tr_abs = float(np.mean(np.abs(arr_ms)))
        tr_p95 = float(np.percentile(np.abs(arr_ms), 95))
        tr_max = float(np.max(np.abs(arr_ms)))
    else:
        tr_signed = tr_abs = tr_p95 = tr_max = 0.0

    cond_abs_ms = 0.0
    cond_max_ms = 0.0
    if conductor_score is not None and len(bt) >= 2:
        from pytakt import M_TEMPO

        t_evs = sorted(
            [(int(ev.t), float(ev.value)) for ev in conductor_score.stream() if getattr(ev, "mtype", None) == M_TEMPO],
            key=lambda x: x[0],
        )
        if t_evs:
            integ_sec = np.zeros(len(bt), dtype=np.float64)
            cur_s = 0.0
            ev_i = 0
            cur_bpm = t_evs[0][1]
            for b_i in range(1, len(bt)):
                t0_tk = (b_i - 1) * TICKS_PER_BEAT
                t1_tk = b_i * TICKS_PER_BEAT
                pos_tk = t0_tk
                while ev_i < len(t_evs) and t_evs[ev_i][0] <= pos_tk:
                    cur_bpm = t_evs[ev_i][1]
                    ev_i += 1
                while ev_i < len(t_evs) and t_evs[ev_i][0] < t1_tk:
                    nxt_tk = t_evs[ev_i][0]
                    cur_s += ((nxt_tk - pos_tk) / float(TICKS_PER_BEAT)) * (60.0 / max(cur_bpm, 1e-6))
                    pos_tk = nxt_tk
                    cur_bpm = t_evs[ev_i][1]
                    ev_i += 1
                cur_s += ((t1_tk - pos_tk) / float(TICKS_PER_BEAT)) * (60.0 / max(cur_bpm, 1e-6))
                integ_sec[b_i] = cur_s
            c_err_ms = np.abs(integ_sec - bt) * 1000.0
            cond_abs_ms = float(np.mean(c_err_ms))
            cond_max_ms = float(np.max(c_err_ms))

    return {
        "evaluated_transients": int(arr_ms.size),
        "transient_signed_mean_ms": tr_signed,
        "transient_abs_mean_ms": tr_abs,
        "transient_p95_ms": tr_p95,
        "transient_max_ms": tr_max,
        "conductor_abs_mean_ms": cond_abs_ms,
        "conductor_max_ms": cond_max_ms,
    }


def _subdivide_isolated_single_beat_dropouts(
    beats: np.ndarray,
    min_period: float,
) -> np.ndarray:
    """
    Subdivide isolated `1.75 * loc_per .. 2.25 * loc_per` single-beat dropouts with midpoints so
    drumless bridges or single missed beats never drop a quarter note and shift 4/4 barlines.
    """
    if len(beats) < 4:
        return beats
    out: list[float] = [float(beats[0])]
    diffs = np.diff(beats)
    n_d = len(diffs)
    med_all = float(np.median(diffs))
    for i in range(n_d):
        dt = float(diffs[i])
        lo_n = max(0, i - 4)
        hi_n = min(n_d, i + 5)
        neigh = [float(diffs[j]) for j in range(lo_n, hi_n) if j != i]
        loc_per = float(np.median(neigh)) if neigh else med_all
        prev_ok = (i == 0) or (float(diffs[i - 1]) < 1.45 * loc_per)
        next_ok = (i + 1 >= n_d) or (float(diffs[i + 1]) < 1.45 * loc_per)
        if (
            prev_ok
            and next_ok
            and (1.75 * loc_per <= dt <= 2.25 * loc_per)
            and (0.5 * dt >= min_period)
        ):
            out.append(0.5 * (float(beats[i]) + float(beats[i + 1])))
        out.append(float(beats[i + 1]))
    return np.asarray(out, dtype=np.float64)


def detect_meter_and_downbeats(
    y_track: np.ndarray,
    sr: int,
    core_beats: np.ndarray,
    global_bpm: float = 120.0,
    stem_dir: str | None = None,
    mix_wav: str | None = None,
) -> dict:
    """
    Pure-DSP Dynamic Meter & Downbeat Phase Estimator (v5.7.0):
      - Evaluates beat-synchronous low-band kick/bass punch (`<= 145 Hz`), mid-band snare
        backbeat (`200-2200 Hz`), total transient energy, and harmonic chroma chord-change
        novelty across candidate meters (`4/4`, `3/4`, `6/8`, `2/4`).
      - Returns `{time_sig_num, time_sig_den, beats_per_bar, downbeat_offset, meter_confidence,
        meter_scores}` with zero hardcoded `4/4` assumptions while keeping conservative priors
        so standard 4/4 rock/pop songs never false-flip to 3/4.
    """
    default_res = {
        "time_sig_num": 4,
        "time_sig_den": 4,
        "beats_per_bar": 4,
        "downbeat_offset": 0,
        "meter_confidence": 0.0,
        "meter_scores": {"4/4": 1.0, "3/4": 0.0, "6/8": 0.0, "2/4": 0.0},
    }
    cb = np.asarray(core_beats, dtype=np.float64)
    n_b = len(cb)
    if n_b < 8 or y_track is None or len(y_track) < max(sr // 2, 1024):
        return default_res

    y_arr = np.asarray(y_track, dtype=np.float32)
    if y_arr.ndim > 1:
        y_arr = np.mean(y_arr, axis=1).astype(np.float32)

    y_low_src = y_arr
    y_harm_src = y_arr
    harm_sr = sr
    if stem_dir and os.path.isdir(stem_dir):
        bass_p = os.path.join(stem_dir, "bass.wav")
        if os.path.isfile(bass_p):
            try:
                yb, _ = librosa.load(bass_p, sr=sr, mono=True)
                if yb.size > 0 and float(np.sqrt(np.mean(yb ** 2))) > 1e-4:
                    m_len = min(len(y_arr), len(yb))
                    y_low_src = y_arr.copy()
                    y_low_src[:m_len] = (
                        0.65 * (y_arr[:m_len] / max(float(np.max(np.abs(y_arr[:m_len]))), 1e-5))
                        + 0.35 * (yb[:m_len] / max(float(np.max(np.abs(yb[:m_len]))), 1e-5))
                    ).astype(np.float32)
            except Exception:
                pass
    if mix_wav and os.path.isfile(mix_wav):
        try:
            ym, _ = librosa.load(mix_wav, sr=min(sr, 22050), mono=True)
            if ym.size > 0 and float(np.sqrt(np.mean(ym ** 2))) > 1e-4:
                y_harm_src = ym
                harm_sr = min(sr, 22050)
        except Exception:
            pass

    y_low = filter_drum_band(y_low_src, sr, "lowpass", 145.0)
    y_snare = filter_drum_band(y_arr, sr, "bandpass", [200.0, 2200.0])

    med_per = float(np.median(np.diff(cb))) if n_b >= 2 else 0.5
    win_low = min(0.22, max(0.08, 0.52 * med_per))
    win_sn = min(0.10, max(0.05, 0.25 * med_per))
    pre_pad = min(0.035, 0.12 * med_per)

    e_low = np.zeros(n_b, dtype=np.float64)
    e_snare = np.zeros(n_b, dtype=np.float64)
    e_tot = np.zeros(n_b, dtype=np.float64)
    n_y = min(len(y_arr), len(y_low), len(y_snare))
    for k in range(n_b):
        t0 = float(cb[k])
        s0 = max(0, int(round((t0 - pre_pad) * sr)))
        if s0 >= n_y:
            continue
        s1_low = min(n_y, max(s0 + 1, int(round((t0 + win_low) * sr))))
        s1_sn = min(n_y, max(s0 + 1, int(round((t0 + win_sn) * sr))))
        if s1_low > s0:
            e_low[k] = float(np.sqrt(np.mean(y_low[s0:s1_low] ** 2)))
            e_tot[k] = float(np.sqrt(np.mean(y_arr[s0:s1_low] ** 2)))
        if s1_sn > s0:
            e_snare[k] = float(np.sqrt(np.mean(y_snare[s0:s1_sn] ** 2)))

    chroma_nov = np.zeros(n_b, dtype=np.float64)
    try:
        hop_c = 1024 if harm_sr >= 22050 else 512
        chroma = librosa.feature.chroma_stft(y=y_harm_src, sr=harm_sr, n_fft=4096, hop_length=hop_c)
        if chroma.shape[1] >= 4:
            beat_fr = np.clip(
                librosa.time_to_frames(cb, sr=harm_sr, hop_length=hop_c), 0, chroma.shape[1] - 1
            )
            b_chr = np.zeros((12, n_b), dtype=np.float64)
            for k in range(n_b):
                f0 = int(beat_fr[k])
                f1 = (
                    int(beat_fr[k + 1])
                    if (k + 1 < n_b)
                    else min(chroma.shape[1], f0 + max(2, int(round(med_per * harm_sr / hop_c))))
                )
                f1 = max(f0 + 1, min(chroma.shape[1], f1))
                vec = np.mean(chroma[:, f0:f1], axis=1)
                nrm = float(np.linalg.norm(vec))
                b_chr[:, k] = vec / nrm if nrm > 1e-8 else 0.0
            for k in range(1, n_b):
                chroma_nov[k] = float(np.linalg.norm(b_chr[:, k] - b_chr[:, k - 1]))
            if n_b >= 2:
                chroma_nov[0] = float(np.median(chroma_nov[1:]))
    except Exception:
        pass

    def _zpos(vec: np.ndarray) -> np.ndarray:
        v_clean = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        s = float(np.std(v_clean))
        if not np.isfinite(s) or s <= 1e-8:
            return np.zeros_like(v_clean)
        return np.clip((v_clean - float(np.mean(v_clean))) / s, -2.5, 4.0)

    z_low = _zpos(e_low)
    z_sn = _zpos(e_snare)
    z_tot = _zpos(e_tot)
    z_chr = _zpos(chroma_nov)

    accent = 0.50 * z_low + 0.30 * z_chr + 0.20 * z_tot
    if float(np.std(accent)) < 0.08 and float(np.std(z_sn)) < 0.08:
        return default_res

    def _lag_corr(sig: np.ndarray, lag: int) -> float:
        if lag <= 0 or len(sig) <= lag + 2:
            return 0.0
        a = sig[:-lag] - float(np.mean(sig[:-lag]))
        b = sig[lag:] - float(np.mean(sig[lag:]))
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0

    def _meter_profile(period: int) -> tuple[float, int, float, float]:
        ac1 = _lag_corr(accent, period)
        ac2 = _lag_corr(accent, 2 * period) if n_b > 2 * period + 3 else ac1
        sn1 = _lag_corr(z_sn, period)
        phase_acc = np.array(
            [float(np.mean(accent[phi::period])) for phi in range(period)], dtype=np.float64
        )
        phase_chr = np.array(
            [float(np.mean(z_chr[phi::period])) for phi in range(period)], dtype=np.float64
        )
        phase_sn = np.array(
            [float(np.mean(z_sn[phi::period])) for phi in range(period)], dtype=np.float64
        )
        phase_low = np.array(
            [float(np.mean(z_low[phi::period])) for phi in range(period)], dtype=np.float64
        )

        phase_scores = np.zeros(period, dtype=np.float64)
        for phi in range(period):
            base_s = 0.50 * phase_acc[phi] + 0.30 * phase_chr[phi] + 0.20 * phase_low[phi]
            if period == 4:
                bb = 0.5 * (phase_sn[(phi + 1) % 4] + phase_sn[(phi + 3) % 4]) - 0.5 * (
                    phase_sn[phi] + phase_sn[(phi + 2) % 4]
                )
                base_s += 0.22 * max(0.0, bb)
            elif period == 3:
                waltz_sep = phase_low[phi] - 0.5 * (phase_low[(phi + 1) % 3] + phase_low[(phi + 2) % 3])
                base_s += 0.18 * max(0.0, waltz_sep)
            phase_scores[phi] = base_s

        best_phi = int(np.argmax(phase_scores))
        other_acc = [phase_acc[p] for p in range(period) if p != best_phi]
        contrast = float(phase_acc[best_phi] - (float(np.mean(other_acc)) if other_acc else 0.0))
        comp = 0.45 * ac1 + 0.20 * ac2 + 0.15 * sn1 + 0.35 * max(0.0, contrast)
        return float(comp), best_phi, float(ac1), float(contrast)

    sc4, phi4, ac4, con4 = _meter_profile(4)
    sc3, phi3, ac3, con3 = _meter_profile(3)
    sc2, phi2, ac2, con2 = _meter_profile(2)

    ac6 = _lag_corr(accent, 6) if n_b > 10 else 0.0
    sn6 = _lag_corr(z_sn, 6) if n_b > 10 else 0.0
    is_compound_68 = False
    best_p6 = 0
    if n_b >= 14:
        p6_low = np.array([float(np.mean(z_low[phi::6])) for phi in range(6)])
        p6_sn = np.array([float(np.mean(z_sn[phi::6])) for phi in range(6)])
        best_p6 = int(np.argmax(p6_low))
        backbeat_4_contrast = float(
            p6_sn[(best_p6 + 3) % 6] - np.mean([p6_sn[(best_p6 + o) % 6] for o in (0, 1, 2, 4, 5)])
        )
        if (
            sc3 > sc4 + 0.15
            and ac6 >= ac3 - 0.05
            and backbeat_4_contrast >= 0.45
            and sn6 > 0.25
            and float(global_bpm) >= 145.0
        ):
            is_compound_68 = True

    time_sig_num, time_sig_den, beats_per_bar = 4, 4, 4
    chosen_phi = phi4
    chosen_score = sc4
    runner_up = max(sc3, sc2)

    if (
        sc3 > sc4 + 0.32
        and sc3 >= 2.00 * max(sc4, 0.05)
        and ac3 > ac4 + 0.10
        and con3 > con4 + 0.12
    ):
        if is_compound_68:
            time_sig_num, time_sig_den, beats_per_bar = 6, 8, 3
        else:
            time_sig_num, time_sig_den, beats_per_bar = 3, 4, 3
        chosen_phi = phi3
        chosen_score = sc3
        runner_up = max(sc4, sc2)
    else:
        p4_acc = [float(np.mean(accent[p::4])) for p in range(4)]
        b1_vs_b3 = abs(p4_acc[phi4] - p4_acc[(phi4 + 2) % 4])
        if sc2 > sc4 + 0.24 and ac2 > max(0.35, ac4 + 0.14) and b1_vs_b3 < 0.08:
            time_sig_num, time_sig_den, beats_per_bar = 2, 4, 2
            chosen_phi = phi2
            chosen_score = sc2
            runner_up = max(sc4, sc3)

    p_acc_final = np.array(
        [float(np.mean(accent[phi::beats_per_bar])) for phi in range(beats_per_bar)], dtype=np.float64
    )
    p_chr_final = np.array(
        [float(np.mean(z_chr[phi::beats_per_bar])) for phi in range(beats_per_bar)], dtype=np.float64
    )
    p_comb = 0.65 * p_acc_final + 0.35 * p_chr_final
    if chosen_phi != 0 and float(p_comb[chosen_phi] - p_comb[0]) < 0.22:
        chosen_phi = 0

    conf = float(np.clip(chosen_score - runner_up, 0.0, 1.0))
    return {
        "time_sig_num": int(time_sig_num),
        "time_sig_den": int(time_sig_den),
        "beats_per_bar": int(beats_per_bar),
        "downbeat_offset": int(chosen_phi % beats_per_bar),
        "compound_68_phase": int(best_p6 % 6),
        "meter_confidence": round(conf, 4),
        "meter_scores": {
            "4/4": round(sc4, 4),
            "3/4": round(sc3, 4),
            "6/8": round(0.5 * (sc3 + ac6), 4),
            "2/4": round(sc2, 4),
        },
    }


def load_beat_grid_meter(grid_out: str | None) -> tuple[int, int, int]:
    """Read `(time_sig_num, time_sig_den, beats_per_bar)` from `<song>_beat_grid.npz` (default `(4, 4, 4)`)."""
    if not grid_out or not os.path.isfile(grid_out):
        return 4, 4, 4
    try:
        with np.load(grid_out, allow_pickle=False) as gdata:
            num = int(gdata["time_sig_num"].item()) if "time_sig_num" in gdata else 4
            den = int(gdata["time_sig_den"].item()) if "time_sig_den" in gdata else 4
            bpb = (
                int(gdata["beats_per_bar"].item())
                if "beats_per_bar" in gdata
                else max(2, int(round(num * 4 / max(1, den))))
            )
            if num < 2 or den not in (2, 4, 8):
                return 4, 4, 4
            return num, den, max(2, bpb)
    except Exception:
        return 4, 4, 4


def extract_beat_grid(
    y: np.ndarray,
    sr: int,
    grid_out: str | None = None,
    stem_dir: str | None = None,
    mix_wav: str | None = None,
    y_fallback: np.ndarray | None = None,
):
    """
    Extract beat grid with start_bpm=148.0, verify half-time via snare backbeat phase + native 2x
    re-tracking (`tightness=180`), refine BPM and beat phase via causal percussive attack
    timestamps, smooth beat periods with strictly bounded anchor pinning, detect dynamic meter
    and downbeat phase (`4/4`, `3/4`, `6/8`, `2/4`), generate exact-tempo bar-aligned count-in
    beats to 0.0s and trailing beats past track end, and save `.npz` tagged with `BEAT_GRID_VERSION`.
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

    oenv_beat = librosa.onset.onset_strength(y=y_track, sr=sr, hop_length=512, aggregate=np.median)
    tempo_est, beat_times = librosa.beat.beat_track(
        onset_envelope=oenv_beat, sr=sr, hop_length=512, start_bpm=148.0, tightness=100, units="time", trim=False
    )
    raw_tempo_est = float(np.atleast_1d(tempo_est)[0])
    global_bpm = raw_tempo_est
    if not np.isfinite(global_bpm) or global_bpm <= 0.0:
        global_bpm = 120.0
    core_beats = np.asarray(beat_times, dtype=np.float64)

    # Sparse single-hit-per-bar waltz / triple-meter rescue:
    # When drums.wav only strikes once per 3/4 bar (e.g. country waltz heartbeat kick at ~38 BPM),
    # librosa locks onto the bar rate (< 58 BPM) and 2x half-time doubling would force a 3:2 hemiola
    # onto a 4/4 grid. Cross-check mix_wav for a high-confidence 3x triple-meter pulse.
    if (
        np.isfinite(raw_tempo_est)
        and 25.0 <= raw_tempo_est < 58.0
        and mix_wav
        and os.path.isfile(mix_wav)
    ):
        try:
            y_mix_tr, _ = librosa.load(mix_wav, sr=sr, mono=True)
            if y_mix_tr.size > sr and float(np.sqrt(np.mean(y_mix_tr ** 2))) >= 0.002:
                oenv_mix = librosa.onset.onset_strength(y=y_mix_tr, sr=sr, hop_length=512, aggregate=np.median)
                t_mix, bt_mix = librosa.beat.beat_track(
                    onset_envelope=oenv_mix, sr=sr, hop_length=512, start_bpm=148.0, tightness=100, units="time", trim=False
                )
                bpm_mix = float(np.atleast_1d(t_mix)[0])
                bt_mix_arr = np.asarray(bt_mix, dtype=np.float64)
                if (
                    np.isfinite(bpm_mix)
                    and 90.0 <= bpm_mix <= 210.0
                    and (2.65 * raw_tempo_est <= bpm_mix <= 3.35 * raw_tempo_est)
                    and len(bt_mix_arr) >= int(2.2 * max(1, len(core_beats)))
                ):
                    m_chk = detect_meter_and_downbeats(
                        y_mix_tr, sr, bt_mix_arr, global_bpm=bpm_mix, stem_dir=stem_dir, mix_wav=mix_wav
                    )
                    if int(m_chk.get("beats_per_bar", 4)) == 3 and float(m_chk.get("meter_confidence", 0.0)) >= 0.35:
                        n_len = max(len(y_track), len(y_mix_tr))
                        d_p = np.zeros(n_len, dtype=np.float32)
                        m_p = np.zeros(n_len, dtype=np.float32)
                        d_p[: len(y_track)] = y_track
                        m_p[: len(y_mix_tr)] = y_mix_tr
                        m_pk = float(np.max(np.abs(m_p)))
                        d_pk = float(np.max(np.abs(d_p)))
                        if m_pk > 1e-6:
                            m_p = m_p / m_pk
                        if d_pk > 1e-6:
                            d_p = d_p / d_pk
                            y_track = (0.70 * m_p + 0.30 * d_p).astype(np.float32)
                        else:
                            y_track = m_p.astype(np.float32)
                        oenv_beat = librosa.onset.onset_strength(y=y_track, sr=sr, hop_length=HOP_LENGTH)
                        global_bpm = bpm_mix
                        core_beats = bt_mix_arr
                        print(
                            f"  [BeatGrid] Ultra-sparse drum pulse ({raw_tempo_est:.1f} BPM) resolved via mix_wav "
                            f"to {global_bpm:.2f} BPM ({m_chk['time_sig_num']}/{m_chk['time_sig_den']}, "
                            f"conf={m_chk['meter_confidence']:.3f})",
                            flush=True,
                        )
        except Exception:
            pass

    global_bpm = float(np.clip(global_bpm, MIN_BPM, MAX_BPM))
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

    # 1. Fix half-time tempo via snare backbeat phase verification (fed `y_track`, not silent `y`):
    #    Re-track natively at `2 * global_bpm` (`tightness=180`) to eliminate paired-midpoint sawtooths!
    if len(core_beats) >= 2 and verify_half_time_via_snare(
        y_track, sr, core_beats, global_bpm, stem_dir=stem_dir, mix_wav=mix_wav
    ):
        target_2x_bpm = float(min(MAX_BPM, global_bpm * 2.0))
        retracked_ok = False
        try:
            t_2x, bt_2x = librosa.beat.beat_track(
                onset_envelope=oenv_beat, sr=sr, hop_length=512, start_bpm=target_2x_bpm, tightness=180, units="time", trim=False
            )
            bpm_2x = float(np.atleast_1d(t_2x)[0])
            bt_2x_arr = np.asarray(bt_2x, dtype=np.float64)
            if (
                np.isfinite(bpm_2x)
                and (0.85 * target_2x_bpm <= bpm_2x <= 1.15 * target_2x_bpm)
                and len(bt_2x_arr) >= int(1.60 * len(core_beats))
            ):
                global_bpm = float(np.clip(bpm_2x, MIN_BPM, MAX_BPM))
                core_beats = bt_2x_arr
                retracked_ok = True
        except Exception:
            retracked_ok = False
        if not retracked_ok:
            global_bpm = target_2x_bpm
            midpoints = 0.5 * (core_beats[:-1] + core_beats[1:])
            doubled = np.empty(2 * len(core_beats) - 1, dtype=np.float64)
            doubled[0::2] = core_beats
            doubled[1::2] = midpoints
            core_beats = doubled

    # 2. Causal Attack-Onset BPM, Phase & Anchor-Pinned Centered Smoothing
    oenv = librosa.onset.onset_strength(y=y_track, sr=sr, hop_length=HOP_LENGTH)
    peak_frames = librosa.onset.onset_detect(
        onset_envelope=oenv,
        sr=sr,
        hop_length=HOP_LENGTH,
        backtrack=False,
        delta=0.12,
        wait=3,
        units="frames",
    )
    min_period = 60.0 / MAX_BPM
    max_period = 60.0 / MIN_BPM
    first_transient_sec: float | None = None

    if len(peak_frames) >= 4:
        peak_times = refine_onset_attack_times(y_track, sr, oenv, peak_frames)
        peak_weights = oenv[peak_frames].astype(np.float64)
        if len(peak_times) > 0:
            first_transient_sec = float(peak_times[0])

        active_lo = float(peak_times[0]) - 0.12
        active_hi = float(peak_times[-1]) + 0.12
        trimmed = core_beats[(core_beats >= active_lo) & (core_beats <= active_hi)]
        if len(trimmed) >= 2:
            core_beats = trimmed

        core_beats = _subdivide_isolated_single_beat_dropouts(core_beats, min_period)

        w_sum = float(np.sum(peak_weights))
        if w_sum > 1e-8:
            lo_bpm = np.floor(max(MIN_BPM, global_bpm - 5.0) * 20.0) / 20.0
            hi_bpm = np.ceil(min(MAX_BPM, global_bpm + 5.0) * 20.0) / 20.0
            cand_bpms = np.round(np.arange(lo_bpm, hi_bpm + 1e-6, 0.05), 2)
            phases = 2.0 * np.pi * np.outer(cand_bpms / 60.0, peak_times)
            resultant = np.abs(np.sum((peak_weights / w_sum) * np.exp(1j * phases), axis=1))
            prior = np.exp(-0.5 * ((cand_bpms - global_bpm) / 3.5) ** 2)
            best_idx = int(np.argmax(resultant * prior))
            global_bpm = round(float(cand_bpms[best_idx]), 2)

            if len(core_beats) >= 2:
                in_span = (peak_times >= core_beats[0] - 0.08) & (peak_times <= core_beats[-1] + 0.08)
                if np.any(in_span):
                    pt_span = peak_times[in_span]
                    pw_span = peak_weights[in_span]
                    beat_pos = np.interp(
                        pt_span, core_beats, np.arange(len(core_beats), dtype=np.float64)
                    )
                    frac_err = beat_pos - np.round(beat_pos)
                    near_beat = np.abs(frac_err) <= 0.20
                    if np.any(near_beat) and float(np.sum(pw_span[near_beat])) > 1e-8:
                        angles = 2.0 * np.pi * frac_err[near_beat]
                        w_nb = pw_span[near_beat]
                        mean_angle = float(
                            np.arctan2(np.sum(w_nb * np.sin(angles)), np.sum(w_nb * np.cos(angles)))
                        )
                        med_period = float(np.median(np.diff(core_beats)))
                        phase_shift_sec = (mean_angle / (2.0 * np.pi)) * med_period
                        core_beats = np.clip(
                            core_beats + phase_shift_sec, 0.0, max(1e-3, track_duration)
                        )

                med_pw = float(np.median(peak_weights))
                snapped = core_beats.copy()
                anchor_mask = np.zeros(len(core_beats), dtype=bool)
                drift_offset = 0.0
                for idx_b in range(len(core_beats)):
                    loc_per = (
                        float(snapped[idx_b - 1] - snapped[idx_b - 2])
                        if idx_b >= 2
                        else float(core_beats[min(1, len(core_beats) - 1)] - core_beats[0])
                    )
                    loc_per = float(np.clip(loc_per, min_period, max_period))
                    max_drift = 0.12 * loc_per
                    drift_offset = float(np.clip(drift_offset, -max_drift, max_drift))
                    expected_t = float(core_beats[idx_b]) + drift_offset
                    win_tol = min(0.052, 0.125 * loc_per)
                    cand_mask = np.abs(peak_times - expected_t) <= win_tol
                    if np.any(cand_mask):
                        c_times = peak_times[cand_mask]
                        c_weights = peak_weights[cand_mask]
                        best_i = int(np.argmax(c_weights))
                        best_peak_t = float(c_times[best_i])
                        best_w = float(c_weights[best_i])
                        if best_w >= 0.30 * med_pw:
                            snapped[idx_b] = best_peak_t
                            anchor_mask[idx_b] = True
                            drift_offset = float(
                                np.clip(
                                    0.65 * drift_offset + 0.35 * (best_peak_t - float(core_beats[idx_b])),
                                    -max_drift,
                                    max_drift,
                                )
                            )
                        else:
                            snapped[idx_b] = 0.75 * best_peak_t + 0.25 * expected_t
                            drift_offset = float(np.clip(drift_offset * 0.90, -max_drift, max_drift))
                    else:
                        snapped[idx_b] = expected_t
                        drift_offset = float(np.clip(drift_offset * 0.90, -max_drift, max_drift))

                if np.all(np.diff(snapped) >= min_period):
                    core_beats = snapped
                else:
                    anchor_mask[:] = False

                subdivided_post = _subdivide_isolated_single_beat_dropouts(core_beats, min_period)
                if len(subdivided_post) != len(core_beats):
                    new_anchor_mask = np.zeros(len(subdivided_post), dtype=bool)
                    for old_i in np.where(anchor_mask)[0]:
                        t_anc = float(core_beats[int(old_i)])
                        j_anc = int(np.argmin(np.abs(subdivided_post - t_anc)))
                        if abs(float(subdivided_post[j_anc]) - t_anc) <= 1e-6:
                            new_anchor_mask[j_anc] = True
                    core_beats = subdivided_post
                    anchor_mask = new_anchor_mask

                target_period = 60.0 / max(global_bpm, 1e-6)
                rubato_min_period = max(min_period, target_period / 1.25)
                rubato_max_period = min(max_period, target_period / 0.78)

                periods = np.diff(core_beats)
                n_p = len(periods)
                smooth_p = np.clip(periods.copy(), rubato_min_period, rubato_max_period)
                if n_p >= 3:
                    step_breaks = [0]
                    for k_p in range(1, n_p):
                        if abs(float(periods[k_p] - periods[k_p - 1])) > max(0.022, 0.055 * float(periods[k_p - 1])):
                            step_breaks.append(k_p)
                    step_breaks.append(n_p)
                    kernel_c = np.array([0.25, 0.50, 0.25], dtype=np.float64)
                    for sb_i in range(len(step_breaks) - 1):
                        s0_p, s1_p = step_breaks[sb_i], step_breaks[sb_i + 1]
                        seg = np.clip(periods[s0_p:s1_p], rubato_min_period, rubato_max_period)
                        if len(seg) >= 3:
                            left_pad = float(np.clip(2.0 * seg[0] - seg[1], rubato_min_period, rubato_max_period))
                            right_pad = float(np.clip(2.0 * seg[-1] - seg[-2], rubato_min_period, rubato_max_period))
                            padded_seg = np.concatenate([[left_pad], seg, [right_pad]])
                            smooth_p[s0_p:s1_p] = np.convolve(padded_seg, kernel_c, mode="valid")
                        else:
                            smooth_p[s0_p:s1_p] = seg
                smooth_p = np.clip(smooth_p, rubato_min_period, rubato_max_period)

                # Accept phase-pinning anchors ONLY when mean span period stays inside rubato bounds
                # (prevents unclamped single-beat spikes on `a1 - a0 == 1`!).
                pin_mask = np.zeros(len(core_beats), dtype=bool)
                raw_anchors = np.where(anchor_mask)[0]
                if len(raw_anchors) >= 2:
                    pin_mask[int(raw_anchors[0])] = True
                    last_pin = int(raw_anchors[0])
                    for a_idx in raw_anchors[1:]:
                        ai = int(a_idx)
                        span_n = ai - last_pin
                        if span_n <= 0:
                            continue
                        mean_span_p = float(core_beats[ai] - core_beats[last_pin]) / float(span_n)
                        if not (rubato_min_period <= mean_span_p <= rubato_max_period):
                            continue
                        is_last_anc = (ai == int(raw_anchors[-1]))
                        p_prev_clean = abs(float(periods[ai - 1] - smooth_p[ai - 1])) <= 0.0035
                        p_next_clean = (ai >= n_p) or (abs(float(periods[ai] - smooth_p[ai])) <= 0.0035)
                        is_step_edge = (ai < n_p and abs(float(periods[ai] - periods[ai - 1])) > 0.022)
                        if is_last_anc or (span_n >= 4) or (is_step_edge and span_n >= 2) or (p_prev_clean and p_next_clean):
                            pin_mask[ai] = True
                            last_pin = ai

                reconstructed = core_beats.copy()
                pin_indices = np.where(pin_mask)[0]
                if len(pin_indices) >= 2:
                    first_a = int(pin_indices[0])
                    for k in range(first_a - 1, -1, -1):
                        reconstructed[k] = reconstructed[k + 1] - smooth_p[k]
                    for ai_pos in range(len(pin_indices) - 1):
                        a0 = int(pin_indices[ai_pos])
                        a1 = int(pin_indices[ai_pos + 1])
                        reconstructed[a0] = core_beats[a0]
                        reconstructed[a1] = core_beats[a1]
                        if a1 - a0 > 1:
                            span_sec = float(core_beats[a1] - core_beats[a0])
                            seg_p = smooth_p[a0:a1]
                            seg_sum = float(np.sum(seg_p))
                            if seg_sum > 1e-9:
                                scaled_p = seg_p * (span_sec / seg_sum)
                                if np.all((scaled_p >= rubato_min_period) & (scaled_p <= rubato_max_period)):
                                    reconstructed[a0 + 1 : a1] = core_beats[a0] + np.cumsum(scaled_p[:-1])
                                else:
                                    uniform_p = span_sec / float(a1 - a0)
                                    reconstructed[a0 + 1 : a1] = core_beats[a0] + np.arange(1, a1 - a0, dtype=np.float64) * uniform_p
                    last_a = int(pin_indices[-1])
                    for k in range(last_a + 1, len(reconstructed)):
                        reconstructed[k] = reconstructed[k - 1] + smooth_p[k - 1]
                else:
                    reconstructed[0] = core_beats[0]
                    reconstructed[1:] = core_beats[0] + np.cumsum(smooth_p)

                if np.all(np.diff(reconstructed) >= min_period) and reconstructed[0] >= 0.0:
                    core_beats = reconstructed
    else:
        core_beats = _subdivide_isolated_single_beat_dropouts(core_beats, min_period)

    # 2b. Pure-DSP Dynamic Meter & Downbeat Phase Detection (4/4, 3/4, 6/8, 2/4)
    meter_info = detect_meter_and_downbeats(
        y_track, sr, core_beats, global_bpm=global_bpm, stem_dir=stem_dir, mix_wav=mix_wav
    )
    time_sig_num = int(meter_info["time_sig_num"])
    time_sig_den = int(meter_info["time_sig_den"])
    beats_per_bar = max(2, int(meter_info["beats_per_bar"]))
    downbeat_offset = int(meter_info["downbeat_offset"]) % beats_per_bar
    if (time_sig_num, time_sig_den) == (6, 8) and global_bpm >= 140.0 and len(core_beats) >= 6:
        p6_phi = int(meter_info.get("compound_68_phase", downbeat_offset)) % 6
        sub_phi = p6_phi % 2
        coalesced_68 = core_beats[sub_phi::2]
        if len(coalesced_68) >= 3:
            core_beats = coalesced_68
            global_bpm = round(
                float(np.clip(60.0 / max(float(np.median(np.diff(core_beats))), 1e-6), MIN_BPM, MAX_BPM)),
                2,
            )
            downbeat_offset = int((p6_phi // 2) % beats_per_bar)
    if (time_sig_num, time_sig_den) != (4, 4) or downbeat_offset != 0:
        print(
            f"  [MeterDSP] Detected {time_sig_num}/{time_sig_den} ({beats_per_bar} beats/bar, "
            f"downbeat_offset={downbeat_offset}, conf={meter_info['meter_confidence']:.3f}, "
            f"scores={meter_info['meter_scores']})",
            flush=True,
        )

    # 3. Exact-Tempo Bar-Aligned Count-In (to 0.0s) & Outro Extrapolation (past track_duration)
    default_period = float(np.clip(60.0 / max(global_bpm, 1e-6), min_period, max_period))
    rubato_min_out = max(min_period, default_period / 1.25)
    rubato_max_out = min(max_period, default_period / 0.78)
    rem_pickup = (beats_per_bar - downbeat_offset) % beats_per_bar

    if core_beats.size == 0:
        n_total = max(beats_per_bar, int(np.ceil(track_duration / default_period)) + 1)
        full_beat_times = np.arange(n_total, dtype=np.float64) * default_period
    else:
        lead_slice = core_beats[: min(len(core_beats), 9)]
        lead_period = (
            float(np.clip(np.median(np.diff(lead_slice)), rubato_min_out, rubato_max_out))
            if len(lead_slice) >= 2
            else default_period
        )

        anchor_time = float(core_beats[0])
        if abs(anchor_time) <= 0.025 and rem_pickup == 0:
            full_beat_times = core_beats.copy()
            full_beat_times[0] = 0.0
        else:
            lead_in_beats: np.ndarray | None = None
            max_k_cand = max(1, int(np.ceil(anchor_time / max(beats_per_bar * min_period, 1e-6))) + 1)

            # Case A: `anchor_time` already within <= 4% of an exact bar-aligned count-in
            best_exact_n: int | None = None
            best_exact_rel = 1e9
            for k_b in range(0, max_k_cand + 1):
                n_cand = k_b * beats_per_bar + rem_pickup
                if n_cand <= 0:
                    continue
                per_c = anchor_time / float(n_cand)
                if min_period <= per_c <= max_period:
                    rel_err = abs(per_c - lead_period) / max(lead_period, 1e-6)
                    if rel_err <= 0.04 and rel_err < best_exact_rel:
                        best_exact_rel = rel_err
                        best_exact_n = n_cand

            if best_exact_n is not None:
                lead_in_beats = np.linspace(0.0, anchor_time, best_exact_n, endpoint=False, dtype=np.float64)
            else:
                # Case B: Run the final count-in bar(s) leading into `anchor_time` at EXACT `lead_period`
                # (0.00 BPM jump on song entry) while silent Bar 1 `[0.0, bar1_dur)` absorbs fractional pad.
                best_split: tuple[int, float] | None = None
                best_log_err = 1e9
                for k_exact in range(1, max_k_cand + 1):
                    n_tail_ex = k_exact * beats_per_bar + rem_pickup
                    tail_dur = float(n_tail_ex) * lead_period
                    bar1_dur = anchor_time - tail_dur
                    if bar1_dur <= 0.0:
                        break
                    bar1_per = bar1_dur / float(beats_per_bar)
                    if min_period <= bar1_per <= max_period:
                        log_err = abs(float(np.log(bar1_per / max(lead_period, 1e-6))))
                        if log_err < best_log_err:
                            best_log_err = log_err
                            best_split = (n_tail_ex, bar1_dur)

                if best_split is not None:
                    n_tail_ex, bar1_dur = best_split
                    bar1_beats = np.linspace(0.0, bar1_dur, beats_per_bar, endpoint=False, dtype=np.float64)
                    exact_beats = bar1_dur + np.arange(n_tail_ex, dtype=np.float64) * lead_period
                    lead_in_beats = np.concatenate([bar1_beats, exact_beats])
                else:
                    best_short_n = 0
                    best_short_err = 1e9
                    for k_b in range(0, max_k_cand + 1):
                        n_cand = k_b * beats_per_bar + rem_pickup
                        if n_cand <= 0:
                            continue
                        per_c = anchor_time / float(n_cand)
                        if min_period <= per_c <= max_period:
                            err_c = abs(per_c - lead_period)
                            if err_c < best_short_err:
                                best_short_err = err_c
                                best_short_n = n_cand
                    if best_short_n == 0 and anchor_time >= min_period:
                        best_short_n = max(1, int(np.floor((anchor_time / min_period) + 1e-9)))
                    if best_short_n > 0:
                        lead_in_beats = np.linspace(0.0, anchor_time, best_short_n, endpoint=False, dtype=np.float64)

            if lead_in_beats is not None and len(lead_in_beats) > 0 and anchor_time > 0.0:
                full_beat_times = np.concatenate([lead_in_beats, core_beats])
            else:
                full_beat_times = core_beats.copy()
                full_beat_times[0] = 0.0

        tail_slice = full_beat_times[-min(len(full_beat_times), 9) :]
        tail_period = (
            float(np.clip(np.median(np.diff(tail_slice)), rubato_min_out, rubato_max_out))
            if len(tail_slice) >= 2
            else default_period
        )
        target_end_sec = track_duration + 1.0
        if full_beat_times[-1] < target_end_sec:
            rem_sec = target_end_sec - float(full_beat_times[-1])
            n_tail = max(1, int(np.ceil(rem_sec / tail_period)))
            tail_beats = float(full_beat_times[-1]) + np.arange(1, n_tail + 1, dtype=np.float64) * tail_period
            full_beat_times = np.concatenate([full_beat_times, tail_beats])

    if len(full_beat_times) >= 2:
        diffs = np.diff(full_beat_times)
        if np.any((diffs < min_period) | (diffs > max_period)):
            rebuilt_bt: list[float] = [0.0]
            for idx_bt in range(1, len(full_beat_times)):
                b_prev = rebuilt_bt[-1]
                b_cur = float(full_beat_times[idx_bt])
                dt_b = b_cur - b_prev
                if dt_b < min_period:
                    if idx_bt == len(full_beat_times) - 1:
                        rebuilt_bt.append(b_prev + min_period)
                    continue
                if dt_b > max_period:
                    n_sub = max(2, int(np.ceil(dt_b / max_period)))
                    sub_pts = np.linspace(b_prev, b_cur, n_sub + 1, endpoint=False, dtype=np.float64)[1:]
                    rebuilt_bt.extend(float(x) for x in sub_pts)
                rebuilt_bt.append(b_cur)
            full_beat_times = np.asarray(rebuilt_bt, dtype=np.float64)

    target_end_sec = track_duration + 1.0
    if len(full_beat_times) >= 1 and float(full_beat_times[-1]) < target_end_sec:
        rem_sec = target_end_sec - float(full_beat_times[-1])
        n_tail = max(1, int(np.ceil(rem_sec / default_period)))
        tail_beats = float(full_beat_times[-1]) + np.arange(1, n_tail + 1, dtype=np.float64) * default_period
        full_beat_times = np.concatenate([full_beat_times, tail_beats])

    full_beat_times = np.round(full_beat_times * 1e6) / 1e6
    full_beat_times[0] = 0.0
    for i in range(1, len(full_beat_times)):
        if full_beat_times[i] < full_beat_times[i - 1] + min_period - 1e-6:
            full_beat_times[i] = round(full_beat_times[i - 1] + min_period, 6)
    full_beat_ticks = np.arange(len(full_beat_times), dtype=np.int64) * TICKS_PER_BEAT
    downbeat_beat_indices = np.arange(0, len(full_beat_times), beats_per_bar, dtype=np.int64)

    if grid_out:
        import json as _bg_json

        align_stats = {}
        try:
            align_stats = measure_transient_to_grid_alignment(y_track, sr, full_beat_times)
        except Exception:
            align_stats = {}
        drum_wav_sig = _compute_drum_stem_signature(stem_dir, only_wav=True)
        os.makedirs(os.path.dirname(os.path.abspath(grid_out)), exist_ok=True)
        np.savez(
            grid_out,
            beat_times=full_beat_times,
            beat_ticks=full_beat_ticks,
            global_bpm=np.float64(global_bpm),
            beat_grid_version=np.array(BEAT_GRID_VERSION),
            time_sig_num=np.int64(time_sig_num),
            time_sig_den=np.int64(time_sig_den),
            beats_per_bar=np.int64(beats_per_bar),
            downbeat_offset=np.int64(downbeat_offset),
            downbeat_beat_indices=downbeat_beat_indices,
            transient_align_json=np.array(_bg_json.dumps(align_stats)),
            drum_wav_sig_json=np.array(_bg_json.dumps(drum_wav_sig, sort_keys=True)),
        )
    return full_beat_times, full_beat_ticks, global_bpm


# Alias for backwards compatibility
extract_and_save_beat_grid = extract_beat_grid


def build_dynamic_conductor(
    beat_times: np.ndarray,
    global_bpm: float,
    song_title: str = DEFAULT_TITLE,
    track_headers: list[tuple[str, int, int]] | None = None,
    time_sig_num: int = 4,
    time_sig_den: int = 4,
) -> EventList:
    """
    Build Pytakt Track 0 conductor score with dynamic `timesig(num, den)` and exact integrable
    coalesced tempo events computed directly from microsecond-aligned `beat_times` (`6e7 / step_us`)
    so integrating Track 0's tempo map matches `np.interp(t_sec, beat_times, beat_ticks)` with <1ms drift.
    """
    if track_headers is None:
        track_headers = [
            ("PART GUITAR", 1, 1),
            ("PART BASS", 2, 2),
            ("PART DRUMS", 3, 10),
            ("PART KEYS", 4, 3),
        ]
    ts_num = max(2, int(time_sig_num))
    ts_den = int(time_sig_den) if int(time_sig_den) in (2, 4, 8) else 4
    headers = title(song_title) & timesig(ts_num, ts_den)
    for t_name, tk_num, ch_num in track_headers:
        headers = headers & trackname(t_name, tk=tk_num, ch=ch_num)

    tempo_score = EventList()
    num_intervals = len(beat_times) - 1
    clamped_global = float(np.clip(global_bpm, MIN_BPM, MAX_BPM))
    low_bpm = MIN_BPM
    high_bpm = MAX_BPM
    min_us = int(round(6e7 / high_bpm))
    max_us = int(round(6e7 / low_bpm))

    cum_target_us = 0
    cum_actual_us = 0
    runs: list[tuple[int, int]] = []
    for i in range(num_intervals):
        dt = float(beat_times[i + 1] - beat_times[i])
        target_step_us = int(round(dt * 1e6))
        cum_target_us += target_step_us
        needed_us = cum_target_us - cum_actual_us

        step_us = int(np.clip(needed_us, min_us, max_us))
        cum_actual_us += step_us
        if runs and runs[-1][0] == step_us:
            runs[-1] = (step_us, runs[-1][1] + 1)
        else:
            runs.append((step_us, 1))

    for step_us, beat_cnt in runs:
        local_bpm = 6e7 / float(step_us) if step_us > 0 else clamped_global
        tempo_score += tempo(local_bpm, duration=beat_cnt * TICKS_PER_BEAT)

    return headers & tempo_score


def make_track0_tick_to_bpm_fn(beat_times: np.ndarray | None, global_bpm: float):
    """Build a callable `tick -> local_bpm` matching `build_dynamic_conductor` beat-for-beat."""
    clamped_global = float(np.clip(global_bpm if global_bpm and global_bpm > 0 else 120.0, MIN_BPM, MAX_BPM))
    if beat_times is None or len(beat_times) < 2:
        return lambda _t: clamped_global
    num_intervals = len(beat_times) - 1
    low_bpm = MIN_BPM
    high_bpm = MAX_BPM
    min_us = int(round(6e7 / high_bpm))
    max_us = int(round(6e7 / low_bpm))
    beat_bpms: list[float] = []
    cum_target_us = 0
    cum_actual_us = 0
    for i in range(num_intervals):
        dt = float(beat_times[i + 1] - beat_times[i])
        target_step_us = int(round(dt * 1e6))
        cum_target_us += target_step_us
        needed_us = cum_target_us - cum_actual_us
        step_us = int(np.clip(needed_us, min_us, max_us))
        cum_actual_us += step_us
        beat_bpms.append(6e7 / float(step_us) if step_us > 0 else clamped_global)
    if not beat_bpms:
        return lambda _t: clamped_global

    def _tick_to_bpm(tick_val: int | float) -> float:
        b_idx = int(max(0, int(tick_val) // TICKS_PER_BEAT))
        if b_idx >= len(beat_bpms):
            b_idx = len(beat_bpms) - 1
        return float(beat_bpms[b_idx])

    return _tick_to_bpm


def filter_drum_band(y: np.ndarray, sr: int, btype: str, cutoff):
    """Apply 4th-order zero-phase Butterworth filter (butter + sosfiltfilt) with Nyquist & short-buffer guards."""
    if y is None or len(y) <= 27:
        return np.asarray(y, dtype=np.float32) if y is not None else np.zeros(0, dtype=np.float32)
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
    aux_key = None
    try:
        st = os.stat(mix_wav)
        aux_key = ("full_mix_gate", os.path.normcase(os.path.abspath(mix_wav)), int(st.st_mtime_ns), int(st.st_size), int(sr))
        hit, cached_val = get_audio_cache_aux(aux_key)
        if hit and cached_val is not None:
            return cached_val[0].copy(), float(cached_val[1])
    except OSError:
        aux_key = None
    y_mix, _ = librosa.load(mix_wav, sr=sr, mono=True)
    mix_rms = librosa.feature.rms(y=y_mix, hop_length=HOP_LENGTH)[0]
    active = mix_rms[mix_rms > 1e-5]
    floor = float(np.percentile(active, 10)) * 0.25 if active.size > 0 else 0.0
    if aux_key is not None:
        set_audio_cache_aux(aux_key, (mix_rms.copy(), float(floor)))
    return mix_rms, floor


def is_onset_audible(
    t_sec: float,
    sr: int,
    mix_rms: np.ndarray | None,
    mix_floor: float,
    band_rms: np.ndarray | None = None,
    band_floor: float = 0.0,
) -> bool:
    """Enforce 2.50s First-Gem Rule and Full-Mix Audibility Gate (with unmasked solo-stem allowance)."""
    if t_sec < FIRST_GEM_MIN_SEC:
        return False
    frame = int(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH))
    max_mix = None
    if mix_rms is not None and len(mix_rms) > 0:
        f_start = max(0, min(frame, len(mix_rms) - 1))
        f_end = min(len(mix_rms), f_start + 4)
        max_mix = float(np.max(mix_rms[f_start:f_end]))
    max_band = None
    if band_rms is not None and len(band_rms) > 0:
        fb_start = max(0, min(frame, len(band_rms) - 1))
        fb_end = min(len(band_rms), fb_start + 4)
        max_band = float(np.max(band_rms[fb_start:fb_end]))

    is_solo_stem_passage = bool(
        max_band is not None
        and max_mix is not None
        and max_band >= max(0.004, band_floor * 1.05)
        and max_band >= 0.45 * max(max_mix, 1e-6)
    )
    if max_mix is not None:
        req_mix = max(0.004, mix_floor * 0.50) if is_solo_stem_passage else (mix_floor * 1.15)
        if max_mix < req_mix:
            return False
    if max_band is not None:
        req_band = (band_floor * 1.05) if is_solo_stem_passage else (band_floor * 1.25)
        if max_band < req_band:
            return False
    return True


def generate_overdrive_phrases(
    onset_ticks: list[int],
    max_tick: int,
    tk: int,
    ch: int,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[list[NoteEvent], int]:
    """
    Place 1- to 2-measure Overdrive phrases (Pitch 116) following classic Harmonix cadence:
      - At most 1 phrase every 8 to 12 active measures (4 to 7 phrases total per song,
        and strictly <= 8 phrases per track), avoiding the final 8 measures of the song.
    """
    bar_t = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    total_measures = max_tick // bar_t
    safe_limit_measure = max(0, total_measures - 8)
    if safe_limit_measure <= 0 or not onset_ticks:
        return [], 0

    measure_counts = {}
    for t in onset_ticks:
        m = int(t // bar_t)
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
                    t=best_m * bar_t,
                    n=PITCH_OVERDRIVE,
                    L=phrase_bars * bar_t,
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
    drums_dial: int = DEFAULT_INSTRUMENT_DIAL,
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

    drum_dial_params = resolve_instrument_dial_params("DRUMS", drums_dial)
    groove_ghost_ratio = float(drum_dial_params["groove_ghost_snare_ratio"])
    fill_ghost_ratio = float(drum_dial_params["fill_ghost_snare_ratio"])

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
        off16_thresh = (fill_ghost_ratio if is_fill_measure else groove_ghost_ratio) * backbeat_snare_rms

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
    drums_dial: int = DEFAULT_INSTRUMENT_DIAL,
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
    raw_non_crash_ticks: list[int] = []
    wire_debleed_dropped = 0
    offbeat_16th_dropped = 0
    quarter_groove_8th_dropped = 0
    syncopated_downbeat_dropped = 0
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

        raw_non_crash_ticks.append(t)

    # v5.5 Part 2.1: De-Emphasized Off-Beat Hit Gate (Soloed Stem vs. Full Mix)
    #   a) Off-beat 16th-note Hi-Hat/Ride candidates (tick % 240 != 0) require peak_rms >= 0.65 * measure_8th_cymbal_median.
    #   b) If a measure's quarter-note downbeat cymbals (tick % 480 == 0) are >= 2.2x louder than the
    #      in-between 8th-note taps (tick % 480 == 240), suppress the faint in-between 8th taps.
    raw_nc_by_measure: dict[int, list[int]] = {}
    for t in raw_non_crash_ticks:
        raw_nc_by_measure.setdefault(t // ticks_per_measure, []).append(t)

    non_crash_ticks: list[int] = []
    off16_cym_ratio = float(resolve_instrument_dial_params("DRUMS", drums_dial)["off16_cym_ratio"])
    for m in sorted(raw_nc_by_measure.keys()):
        m_hits = raw_nc_by_measure[m]
        m_8th_pks = [norm_cands[bt]["peak_rms"] for bt in m_hits if (bt % 240 == 0)]
        if not m_8th_pks:
            m_8th_pks = [
                norm_cands[bt]["peak_rms"]
                for dm in (m - 1, m + 1)
                for bt in raw_nc_by_measure.get(dm, [])
                if (bt % 240 == 0)
            ]
        med_8th_cym = float(np.median(m_8th_pks)) if m_8th_pks else global_non_snare_med

        stage_a_hits: list[int] = []
        for bt in m_hits:
            if (bt % 240 != 0) and (norm_cands[bt]["peak_rms"] < off16_cym_ratio * med_measure_cymbal_floor(med_8th_cym)):
                offbeat_16th_dropped += 1
                continue
            stage_a_hits.append(bt)

        q_pks = [norm_cands[bt]["peak_rms"] for bt in stage_a_hits if (bt % TICKS_PER_BEAT == 0)]
        inbetween_8th_pks = [norm_cands[bt]["peak_rms"] for bt in stage_a_hits if (bt % TICKS_PER_BEAT == 240)]
        suppress_inbetween_8ths = False
        if q_pks and inbetween_8th_pks:
            if float(np.median(q_pks)) >= 2.2 * max(float(np.median(inbetween_8th_pks)), 1e-6):
                suppress_inbetween_8ths = True

        for bt in stage_a_hits:
            if suppress_inbetween_8ths and (bt % TICKS_PER_BEAT == 240):
                quarter_groove_8th_dropped += 1
                continue
            non_crash_ticks.append(bt)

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
            # v5.5 Part 2.4: Syncopated Upbeat Open Hi-Hats
            # In measures where upbeat 8th hi-hats (tick % 480 == 240) have >= 1.75x the RMS
            # and >= 1.45x the decay tail of downbeat hi-hats (tick % 480 == 0), drop quiet foot-closed downbeats.
            upbeat_hats = [bt for bt in bar_hits if (bt % TICKS_PER_BEAT == 240)]
            downbeat_hats = [bt for bt in bar_hits if (bt % TICKS_PER_BEAT == 0)]
            if upbeat_hats and downbeat_hats:
                up_rms = float(np.median([norm_cands[bt]["peak_rms"] for bt in upbeat_hats]))
                dn_rms = float(np.median([norm_cands[bt]["peak_rms"] for bt in downbeat_hats]))
                up_tail_r = float(np.median([norm_cands[bt]["tail_ratio"] for bt in upbeat_hats]))
                dn_tail_r = float(np.median([norm_cands[bt]["tail_ratio"] for bt in downbeat_hats]))
                up_tail_e = float(np.median([norm_cands[bt]["tail_rms"] for bt in upbeat_hats]))
                dn_tail_e = float(np.median([norm_cands[bt]["tail_rms"] for bt in downbeat_hats]))
                tail_ok = (up_tail_r >= 1.45 * max(dn_tail_r, 1e-6)) or (
                    (up_tail_e >= 1.45 * max(dn_tail_e, 1e-6)) and (up_tail_r > dn_tail_r * 1.05)
                )
                if (up_rms >= 1.75 * max(dn_rms, 1e-6)) and tail_ok:
                    kept_bar_hats = [bt for bt in bar_hits if (bt % TICKS_PER_BEAT != 0)]
                    syncopated_downbeat_dropped += len(bar_hits) - len(kept_bar_hats)
                    hihat_ticks.extend(kept_bar_hats)
                    continue
            hihat_ticks.extend(bar_hits)

    return {
        "hihat_ticks": sorted(hihat_ticks),
        "ride_ticks": sorted(ride_ticks),
        "crash_ticks": sorted(crash_ticks),
        "wire_debleed_dropped": wire_debleed_dropped,
        "offbeat_16th_dropped": offbeat_16th_dropped,
        "quarter_groove_8th_dropped": quarter_groove_8th_dropped,
        "syncopated_downbeat_dropped": syncopated_downbeat_dropped,
    }


def med_measure_cymbal_floor(val: float) -> float:
    return max(float(val), 1e-6)


def wrap_descending_tom_fill_ranks(
    ranks: list[int],
    centroids: list[float],
    ticks: list[int],
) -> list[int]:
    """
    Enforce `EXPERT_CHARTING_RULES["DRUMS"]["forbid_arm_crossovers"]` on 4–6 tom rapid descending
    fills (`dt <= 240` ticks):
      When a 4–6 tom descending cascade across a multi-tom kit pins >= 2 trailing hits onto
      Green Floor Tom (`2`), wrap the second group by sending the Left Hand to Yellow (`0`) first
      so right-handed sticking (`RLRL...`) never crosses arms:
        - 4-tom descending fill: `[0, 1, 0, 2]` (hit 3 = LH -> Yellow 0, hit 4 = RH -> Green 2)
        - 5-tom descending fill: `[0, 1, 0, 1, 2]` (hit 3 = LH -> Yellow 0 -> Blue 1 -> Green 2)
        - 6-tom descending fill: `[0, 1, 2, 0, 1, 2]` (hit 4 = LH -> Yellow 0 -> Blue 1 -> Green 2)
    """
    if not bool(EXPERT_CHARTING_RULES["DRUMS"].get("forbid_arm_crossovers", True)):
        return list(ranks)
    n = len(ranks)
    if n < 4 or len(centroids) != n or len(ticks) != n:
        return list(ranks)

    out = list(ranks)
    i = 0
    while i < n:
        j = i + 1
        while j < n and (int(ticks[j]) - int(ticks[j - 1])) <= GRID_8TH:
            j += 1
        run_len = j - i
        if 4 <= run_len <= 6:
            c_slice = centroids[i:j]
            r_slice = out[i:j]
            strict_drops = sum(1 for k in range(1, run_len) if c_slice[k] < c_slice[k - 1] - 5.0)
            non_rising = all(c_slice[k] <= c_slice[k - 1] + 5.0 for k in range(1, run_len))
            pinned_floor = sum(1 for k in range(1, run_len) if r_slice[k] == 2 and r_slice[k - 1] == 2) >= 1
            if non_rising and strict_drops >= 3 and pinned_floor:
                if run_len == 4:
                    out[i:j] = [0, 1, 0, 2]
                elif run_len == 5:
                    out[i:j] = [0, 1, 0, 1, 2]
                else:
                    out[i:j] = [0, 1, 2, 0, 1, 2]
        i = j
    return out


def assign_pro_toms_locally(
    tom_by_tick: dict[int, tuple[float, float]],
    kick_tick_set: set[int],
    ticks_per_measure: int = TICKS_PER_MEASURE,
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
    bar_t = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    windows: list[list[int]] = []
    for t in clean_ticks:
        if not windows or (t - windows[-1][-1]) > bar_t:
            windows.append([t])
        else:
            windows[-1].append(t)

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

        win_ranks = wrap_descending_tom_fill_ranks(win_ranks, win_c, win)
        rank_to_spec = {
            0: (PITCH_TOM_Y_GEM, PITCH_TOM_Y, "Tom_Y"),
            1: (PITCH_TOM_B_GEM, PITCH_TOM_B, "Tom_B"),
            2: (PITCH_TOM_G_GEM, PITCH_TOM_G, "Tom_G"),
        }
        for t, r in zip(win, win_ranks):
            gem_p, marker_p, label = rank_to_spec[r]
            if t in kick_tick_set and label == "Tom_G":
                continue
            tom_assignments[t] = (gem_p, marker_p, label)

    return tom_assignments


def pace_single_pedal_kicks(
    raw_kick_ticks: list[int],
    tom_tick_set: set[int] | None = None,
    global_bpm: float = 120.0,
    drums_dial: int = DEFAULT_INSTRUMENT_DIAL,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[list[int], int]:
    """
    v5.5.5 Balanced Single-Pedal (1x) Kick Pacing & No Kicks in Fast Tom Fills:
      - Keeps 100% of detected kicks in `Kick_Ticks_2X` (`PART DRUMS_2X`), while returning paced 1x kicks:
      - Strips standard-track kicks (MIDI 96) inside rapid tom fills
        (any beat `480t` or half-bar `960t` containing `>= 3` tom hits or `dt <= 120` tom rolls).
      - Always strips rapid `dt <= 120` (`16th`-note) double-kick bursts on `1x` at `global_bpm >= 105.0`
        down to `>= 240`-tick (8th-note) spacing.
      - Thins **3+ consecutive 8th-note kick chains** (`k1 -> k2 -> k3` with `dt <= 240`) by dropping every
        3rd kick in the chain at `global_bpm >= 130.0` while preserving 100% of isolated single 8th-note kicks
        and standard 2-hit 8th-note rock kick pairs (`Beat 1 + & of 1`).
      - Enforces a sanity floor `len(Kick_1X) >= int(0.65 * len(non_16th_Kick_2X))` (unless the extra `2X` kicks
        are strictly `dt <= 120` 16th-note double-bass rolls).
    """
    if not raw_kick_ticks:
        return [], 0

    drum_dial_params = resolve_instrument_dial_params("DRUMS", drums_dial)
    kick_16th_collapse_bpm = float(drum_dial_params["kick_16th_collapse_bpm"])
    kick_8th_chain_thin_bpm = float(drum_dial_params["kick_8th_chain_thin_bpm"])
    kick_max_8th_chain = int(drum_dial_params["kick_max_8th_chain"])

    sorted_raw = sorted(set(int(t) for t in raw_kick_ticks))
    toms = sorted(set(int(t) for t in (tom_tick_set or set())))
    bpm = float(global_bpm if global_bpm and global_bpm > 0 else 120.0)

    n_mod_120 = sum(1 for kt in sorted_raw if (kt % 240) == GRID_16TH)
    n_mod_0 = sum(1 for kt in sorted_raw if (kt % 240) == 0)
    kick_phase_8th = GRID_16TH if (n_mod_120 > int(1.25 * max(n_mod_0, 1))) else 0

    def _collapse_16th_bursts(k_list: list[int], phase_8: int) -> list[int]:
        if not k_list:
            return []
        runs_loc: list[list[int]] = []
        for kt in k_list:
            if not runs_loc or (kt - runs_loc[-1][-1]) > GRID_16TH:
                runs_loc.append([kt])
            else:
                runs_loc[-1].append(kt)
        out_loc: list[int] = []
        for run in runs_loc:
            prev_k = out_loc[-1] if out_loc else -999999
            if len(run) == 1:
                if (run[0] - prev_k) > GRID_16TH:
                    out_loc.append(run[0])
            elif len(run) == 2:
                k0, k1 = run[0], run[1]
                # At moderate tempos (< 115 BPM, e.g. 108 BPM) with drums_dial >= 5, preserve isolated
                # 2-kick ba-dum pickups that are preceded by >= 480 ticks of pedal rest.
                if (
                    bpm < 115.0
                    and clamp_instrument_dial(drums_dial) >= DEFAULT_INSTRUMENT_DIAL
                    and (k0 - prev_k) >= 480
                ):
                    out_loc.append(k0)
                    out_loc.append(k1)
                elif ((k0 - phase_8) % 240 == 0) and ((k0 - prev_k) >= 240):
                    out_loc.append(k0)
                elif (k1 - prev_k) >= 240:
                    out_loc.append(k1)
                elif (k0 - prev_k) > GRID_16TH:
                    out_loc.append(k0)
            else:
                start_idx = 0
                if (
                    ((run[0] - phase_8) % 240 != 0)
                    and ((run[1] - phase_8) % 240 == 0)
                    and ((run[1] - prev_k) >= 240)
                ):
                    start_idx = 1
                last_in_run = prev_k
                for kt in run[start_idx:]:
                    if (kt - last_in_run) >= 240:
                        out_loc.append(kt)
                        last_in_run = kt
        return out_loc

    all_non_16th_raw = _collapse_16th_bursts(sorted_raw, kick_phase_8th)
    floor_ratio = 0.45 if kick_max_8th_chain <= 1 else 0.65
    min_gap_floor = 480 if kick_max_8th_chain <= 1 else 240
    min_1x_floor = int(floor_ratio * len(all_non_16th_raw))

    # Identify rapid tom-fill half-bars / beats (>= 3 tom hits in half-bar/beat or dt <= 120 tom roll)
    rapid_fill_halfbars: set[int] = set()
    rapid_fill_beats: set[int] = set()
    roll_tom_beats: set[int] = set()
    if toms:
        toms_by_hb: dict[int, list[int]] = {}
        toms_by_beat: dict[int, list[int]] = {}
        for tt in toms:
            toms_by_hb.setdefault(tt // 960, []).append(tt)
            toms_by_beat.setdefault(tt // TICKS_PER_BEAT, []).append(tt)
        for hb, hb_toms in toms_by_hb.items():
            has_16th_roll = any((hb_toms[i + 1] - hb_toms[i]) <= GRID_16TH for i in range(len(hb_toms) - 1))
            if has_16th_roll:
                roll_tom_beats.update(t // TICKS_PER_BEAT for t in hb_toms)
            if len(hb_toms) >= 3 or has_16th_roll:
                rapid_fill_halfbars.add(hb)
        for bt_idx, bt_toms in toms_by_beat.items():
            has_16th_roll = any((bt_toms[i + 1] - bt_toms[i]) <= GRID_16TH for i in range(len(bt_toms) - 1))
            if has_16th_roll:
                roll_tom_beats.add(bt_idx)
            if len(bt_toms) >= 3 or has_16th_roll:
                rapid_fill_beats.add(bt_idx)
        for i in range(len(toms) - 1):
            if (toms[i + 1] - toms[i]) <= GRID_16TH:
                rapid_fill_beats.add(toms[i] // TICKS_PER_BEAT)
                rapid_fill_beats.add(toms[i + 1] // TICKS_PER_BEAT)
                roll_tom_beats.add(toms[i] // TICKS_PER_BEAT)
                roll_tom_beats.add(toms[i + 1] // TICKS_PER_BEAT)

    no_fill_kicks = [
        kt
        for kt in sorted_raw
        if ((kt // 960) not in rapid_fill_halfbars) and ((kt // TICKS_PER_BEAT) not in rapid_fill_beats)
    ]

    if not no_fill_kicks:
        paced: list[int] = []
    elif bpm < kick_16th_collapse_bpm:
        paced = []
        consec_16 = 0
        for idx, kt in enumerate(no_fill_kicks):
            if idx == 0:
                consec_16 = 1
                paced.append(kt)
            else:
                if (kt - no_fill_kicks[idx - 1]) <= GRID_16TH:
                    consec_16 += 1
                else:
                    consec_16 = 1
                if consec_16 == 4:
                    consec_16 = 0
                else:
                    paced.append(kt)
    else:
        after_16th = _collapse_16th_bursts(no_fill_kicks, kick_phase_8th)
        min_chain_len = kick_max_8th_chain + 1
        if bpm < kick_8th_chain_thin_bpm or len(after_16th) < min_chain_len:
            paced = after_16th
        else:
            # Group contiguous 8th-note kick chains (dt <= 240 ticks):
            # - Keep chains up to `kick_max_8th_chain` (`2` at dial=5, `1` at dial<=2, `3` at dial>=8).
            # - Thin longer chains by dropping every `(kick_max_8th_chain + 1)`-th kick.
            chains_8th: list[list[int]] = []
            for kt in after_16th:
                if not chains_8th or (kt - chains_8th[-1][-1]) > GRID_8TH:
                    chains_8th.append([kt])
                else:
                    chains_8th[-1].append(kt)
            paced = []
            for ch_k in chains_8th:
                if len(ch_k) <= kick_max_8th_chain:
                    paced.extend(ch_k)
                else:
                    for idx_c, kt in enumerate(ch_k):
                        if (idx_c % min_chain_len) != kick_max_8th_chain:
                            paced.append(kt)

    # Sanity floor: ensure len(Kick_1X) >= int(floor_ratio * len(non_16th_Kick_2X))
    if len(paced) < min_1x_floor:
        paced_set = set(paced)
        non_roll_pool = [kt for kt in all_non_16th_raw if (kt // TICKS_PER_BEAT) not in roll_tom_beats]
        for pool in (non_roll_pool, all_non_16th_raw):
            for kt in pool:
                if len(paced_set) >= min_1x_floor:
                    break
                if kt in paced_set:
                    continue
                if all(abs(kt - pk) >= min_gap_floor for pk in paced_set):
                    paced_set.add(kt)
            if len(paced_set) >= min_1x_floor:
                break
        paced = sorted(paced_set)

    # When drums_dial <= 4 (e.g. --drums-dial 4 or --auto-dial kick fatigue reduction),
    # cap any 8-bar window to < 3.1 kicks/sec so sustained 1X foot fatigue is eliminated.
    if clamp_instrument_dial(drums_dial) <= 4 and paced:
        bar_t_k = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
        beats_in_bar_k = float(bar_t_k) / float(TICKS_PER_BEAT)
        win_8bar_sec = (8.0 * beats_in_bar_k) * (60.0 / max(bpm, 40.0))
        max_8bar_kicks = max(8, int(3.05 * win_8bar_sec))
        max_bar_idx = (paced[-1] // bar_t_k) + 1
        paced_set_f = set(paced)
        for b_start in range(0, max(1, max_bar_idx), 4):
            t0_w = b_start * bar_t_k
            t1_w = (b_start + 8) * bar_t_k
            win_k = [kt for kt in sorted(paced_set_f) if t0_w <= kt < t1_w]
            if len(win_k) > max_8bar_kicks:
                cands_drop = [kt for kt in win_k if (kt % TICKS_PER_BEAT) != 0] + [
                    kt for kt in win_k if (kt % TICKS_PER_BEAT) == 0 and (kt % (2 * TICKS_PER_BEAT)) != 0
                ]
                for kd in cands_drop:
                    if len(win_k) <= max_8bar_kicks:
                        break
                    if kd in paced_set_f:
                        paced_set_f.remove(kd)
                        win_k.remove(kd)
        paced = sorted(paced_set_f)

    return paced, len(sorted_raw) - len(paced)


def apply_expert_drum_playability_vetoes(
    snare_ticks: list[int],
    hihat_ticks: list[int],
    ride_ticks: list[int],
    crash_ticks: list[int],
    tom_assignments: dict[int, tuple[Pitch, Pitch, str]],
    global_bpm: float = 120.0,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[list[int], list[int], list[int], list[int], dict[int, tuple[Pitch, Pitch, str]], dict[str, int]]:
    """
    Enforce Deterministic STRUM / RBN 2.0 Expert Drum Playability Rules (v5.5):
      1. Crash/Ride Co-Stack Veto: Never stack Blue Ride (`99`) + Green Crash (`100`) on the same tick.
      2. Tom/Cymbal Same-Lane Veto: Ensure no cymbal (`98/99/100`) shares a tick with a Pro Tom on the same lane.
      3. Post-Crash Right-Hand Reset: Suppress non-crash Yellow Hi-Hat (`98`) or Blue Ride (`99`) within
         `<= 120` ticks after a Green Crash (`100`) (or `<= 240` ticks when `global_bpm >= 150.0`).
      4. Snare/Hi-Hat Fast Roll Veto: Reclassify isolated off-beat Hi-Hat (`98`) hits flanked on both sides
         by 16th-note Snare (`97`) hits (`dt <= 120` ticks) into Snare (`97`).
      5. 16-Beat ("Disco") Snare + Hi-Hat Un-Stacking: When Snare (`97`) is immediately preceded or followed
         by an off-beat 16th-note Hi-Hat (`dt == 120` ticks), strip simultaneous Yellow Hi-Hat (`98`) on the Snare tick.
      6. Ride-Context Tom Contrast: In measures locked to Blue Ride (`99`), shift isolated 1- or 2-hit fills
         on Blue Tom 2 (`99+111`) with no Yellow Tom in that beat to Yellow Tom (`98+110`).
      7. Pre-Crash Flam Relief: Within `<= 240` ticks (`1/8` note) before a Crash (`100`), strip secondary
         hand pads from two-hand flams (`97+98`, `97+99`, `97+Tom`) so the right hand can reach the Crash.
      8. Two-Hand Physical Cap: Cap simultaneous hand gems (`97..100`) to at most 2 per tick.
    """
    snare_set = {int(t) for t in snare_ticks}
    hihat_set = {int(t) for t in hihat_ticks}
    ride_set = {int(t) for t in ride_ticks}
    crash_set = {int(t) for t in crash_ticks}
    toms = dict(tom_assignments)
    bpm = float(global_bpm if global_bpm and global_bpm > 0 else 120.0)

    veto_stats = {
        "crash_ride_costack_vetoed": 0,
        "post_crash_reset_dropped": 0,
        "snare_roll_hat_converted": 0,
        "disco_16th_snare_unstacked": 0,
        "ride_tom_contrast_shifted": 0,
        "pre_crash_flam_relieved": 0,
        "three_hand_capped": 0,
        "cym_tom_whip_relieved": 0,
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

    # 2. Snare / Hi-Hat Fast Roll Veto (run prior to post-crash right-hand reset so 16th snare rolls stay intact)
    for ht in sorted(list(hihat_set)):
        if ht % TICKS_PER_BEAT == 0:
            continue
        has_prev_snare = any(0 < (ht - st) <= GRID_16TH for st in snare_set)
        has_next_snare = any(0 < (st - ht) <= GRID_16TH for st in snare_set)
        if has_prev_snare and has_next_snare:
            hihat_set.discard(ht)
            snare_set.add(ht)
            veto_stats["snare_roll_hat_converted"] += 1

    # 3. Post-Crash Right-Hand Reset (<= 240 ticks when global_bpm >= 110.0, <= 120 ticks below 110.0 BPM)
    sorted_crashes = sorted(crash_set)
    post_crash_win = 240 if bpm >= 110.0 else GRID_16TH
    if sorted_crashes:
        for ct in sorted_crashes:
            for ht in list(hihat_set):
                if 0 < (ht - ct) <= post_crash_win:
                    hihat_set.discard(ht)
                    veto_stats["post_crash_reset_dropped"] += 1
            for rt in list(ride_set):
                if 0 < (rt - ct) <= post_crash_win:
                    ride_set.discard(rt)
                    veto_stats["post_crash_reset_dropped"] += 1

    bar_t_v = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))

    # 4. 16-Beat ("Disco") Snare + Hi-Hat Un-Stacking
    hat_cnt_by_bar: dict[int, int] = {}
    hat_off16_by_bar: dict[int, int] = {}
    for ht_c in hihat_set:
        mb_c = ht_c // bar_t_v
        hat_cnt_by_bar[mb_c] = hat_cnt_by_bar.get(mb_c, 0) + 1
        if (ht_c % 240) != 0:
            hat_off16_by_bar[mb_c] = hat_off16_by_bar.get(mb_c, 0) + 1

    for st in sorted(snare_set):
        if st in hihat_set:
            mb_s = st // bar_t_v
            prev_16_hat = ((st - GRID_16TH) in hihat_set) and (((st - GRID_16TH) % 240) != 0)
            next_16_hat = ((st + GRID_16TH) in hihat_set) and (((st + GRID_16TH) % 240) != 0)
            is_disco_bar_s = hat_cnt_by_bar.get(mb_s, 0) >= 10 and hat_off16_by_bar.get(mb_s, 0) >= 4
            if prev_16_hat or next_16_hat or is_disco_bar_s:
                hihat_set.discard(st)
                veto_stats["disco_16th_snare_unstacked"] += 1

    # 5. Ride-Context Tom Contrast: in Blue Ride (99) measures, shift isolated 1- or 2-hit Blue Tom 2 (99+111)
    #    fills (with no Yellow Tom in that beat) to Yellow Tom (98+110)
    if toms and ride_set:
        rides_by_bar: dict[int, int] = {}
        hats_by_bar: dict[int, int] = {}
        for rt in ride_set:
            rides_by_bar[rt // bar_t_v] = rides_by_bar.get(rt // bar_t_v, 0) + 1
        for ht in hihat_set:
            hats_by_bar[ht // bar_t_v] = hats_by_bar.get(ht // bar_t_v, 0) + 1

        toms_by_bar: dict[int, list[int]] = {}
        for tt in sorted(toms.keys()):
            toms_by_bar.setdefault(tt // bar_t_v, []).append(tt)

        for m_idx, bar_toms in toms_by_bar.items():
            is_ride_bar = (rides_by_bar.get(m_idx, 0) >= 1) and (
                rides_by_bar.get(m_idx, 0) > hats_by_bar.get(m_idx, 0)
            )
            if not is_ride_bar:
                continue
            # Group toms in this measure by beat (or contiguous <= 2-hit mini-fill)
            toms_by_beat: dict[int, list[int]] = {}
            for tt in bar_toms:
                toms_by_beat.setdefault(tt // TICKS_PER_BEAT, []).append(tt)
            if len(bar_toms) <= 2:
                has_y_bar = any(toms[tt][2] == "Tom_Y" for tt in bar_toms)
                if not has_y_bar:
                    for tt in bar_toms:
                        if toms[tt][2] == "Tom_B":
                            toms[tt] = (PITCH_TOM_Y_GEM, PITCH_TOM_Y, "Tom_Y")
                            veto_stats["ride_tom_contrast_shifted"] += 1
            else:
                for _b_idx, b_toms in toms_by_beat.items():
                    if len(b_toms) <= 2 and not any(toms[tt][2] == "Tom_Y" for tt in b_toms):
                        # Only shift isolated 1-2 hit beat fills not immediately part of a >=3 multi-tom cascade
                        has_adjacent_y = any(
                            toms[ot][2] == "Tom_Y" and abs(ot - b_toms[0]) <= 240
                            for ot in bar_toms
                            if ot not in b_toms
                        )
                        if not has_adjacent_y:
                            for tt in b_toms:
                                if toms[tt][2] == "Tom_B":
                                    toms[tt] = (PITCH_TOM_Y_GEM, PITCH_TOM_Y, "Tom_Y")
                                    veto_stats["ride_tom_contrast_shifted"] += 1

    # 6. Pre-Crash Flam Relief (<= 240 ticks before a Crash)
    if sorted_crashes:
        all_hand_ticks = sorted(snare_set | hihat_set | ride_set | set(toms.keys()))
        for t in all_hand_ticks:
            if any(0 < (ct - t) <= 240 for ct in sorted_crashes):
                if t in snare_set and (t in hihat_set or t in ride_set or t in toms):
                    hihat_set.discard(t)
                    ride_set.discard(t)
                    toms.pop(t, None)
                    veto_stats["pre_crash_flam_relieved"] += 1

    # 7. Strict Two-Hand Physical Cap (<= 2 hand pads per tick)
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

    # 8. Post-Green-Floor-Tom Fill Crash Anti-Crossover (`forbid_arm_crossovers`):
    #    After a >=2-tom fill ending on Green Floor Tom (`Tom_G`), if the immediately following
    #    measure downbeat (`dt <= 480`) has a Blue cymbal hit (`ride_set`), promote/keep it on
    #    Green Crash (`100`) instead of Blue (`99`) so the right hand never crosses back left.
    if bool(EXPERT_CHARTING_RULES["DRUMS"].get("forbid_arm_crossovers", True)) and toms:
        sorted_tom_t = sorted(toms.keys())
        for idx_tm, tt in enumerate(sorted_tom_t):
            if toms[tt][2] != "Tom_G":
                continue
            has_fill_lead = idx_tm > 0 and (tt - sorted_tom_t[idx_tm - 1]) <= TICKS_PER_BEAT
            next_bar_t = ((tt // bar_t_v) + 1) * bar_t_v
            if has_fill_lead and 0 < (next_bar_t - tt) <= TICKS_PER_BEAT and next_bar_t in ride_set:
                ride_set.discard(next_bar_t)
                crash_set.add(next_bar_t)

    # 9. Same-Lane Rapid Cymbal-to-Tom Vertical Whip Relief (`dt_ms <= 120 ms`)
    max_whip_ticks = int(0.120 * (max(bpm, 40.0) / 60.0) * float(TICKS_PER_BEAT))
    if toms and max_whip_ticks >= GRID_16TH:
        for tt, (_gp, _mp, lbl) in toms.items():
            if lbl == "Tom_Y":
                for ht in list(hihat_set):
                    if 0 < abs(ht - tt) <= max_whip_ticks:
                        hihat_set.discard(ht)
                        veto_stats["cym_tom_whip_relieved"] += 1
            elif lbl == "Tom_B":
                for rt in list(ride_set):
                    if 0 < abs(rt - tt) <= max_whip_ticks:
                        ride_set.discard(rt)
                        veto_stats["cym_tom_whip_relieved"] += 1

    return (
        sorted(snare_set),
        sorted(hihat_set),
        sorted(ride_set),
        sorted(crash_set),
        toms,
        veto_stats,
    )


def resolve_drum_flam_pitches(
    flam_kind: str = "snare",
    variant: int = 0,
) -> tuple[list[int], list[int]]:
    """
    Resolve RBN two-hand flam / double-crash MIDI gem pitches (`97..100`) and Pro Tom markers
    (`110..112`) directly from `EXPERT_CHARTING_RULES["DRUMS"]["flam_mappings"]`:
      - `"snare"` -> `("R", "Y_TOM")` -> `([97, 98], [110])`
      - `"tom"` -> `[("Y_TOM", "B_TOM"), ("B_TOM", "G_TOM")]` -> `([98, 99], [110, 111])` or `([99, 100], [111, 112])`
      - `"double_crash"` -> `[("G_CYM", "Y_CYM"), ("G_CYM", "B_CYM")]` -> `([98, 100], [])` or `([99, 100], [])`
    """
    flam_map = EXPERT_CHARTING_RULES["DRUMS"]["flam_mappings"]
    spec = flam_map.get(str(flam_kind).strip().lower(), ("R", "Y_TOM"))
    if isinstance(spec, list):
        pair = spec[int(variant) % len(spec)]
    else:
        pair = spec

    token_to_midi: dict[str, tuple[int, int | None]] = {
        "R": (97, None),
        "Y_CYM": (98, None),
        "B_CYM": (99, None),
        "G_CYM": (100, None),
        "Y_TOM": (98, 110),
        "B_TOM": (99, 111),
        "G_TOM": (100, 112),
    }
    gems: list[int] = []
    markers: list[int] = []
    for tok in pair:
        g_p, m_p = token_to_midi[str(tok)]
        gems.append(g_p)
        if m_p is not None:
            markers.append(m_p)
    return sorted(set(gems)), sorted(set(markers))


def enforce_drum_roll_lane_subdivision_cap(
    expert_note_events: list[NoteEvent],
    roll_events: list[NoteEvent],
) -> list[NoteEvent]:
    """
    Enforce `EXPERT_CHARTING_RULES["DRUMS"]["roll_lane_max_subdivision_ticks"]` (`60` ticks = 32nd notes):
      Inside any `MIDI 126` or `MIDI 127` roll lane window `[r.t, r.t + r.L]`, thin sub-32nd
      playable hand gems (`dt < 60` ticks) so notes inside roll lanes never exceed 32nd-note density.
    """
    if not expert_note_events or not roll_events:
        return expert_note_events
    min_dt = int(EXPERT_CHARTING_RULES["DRUMS"].get("roll_lane_max_subdivision_ticks", TAP_GATE_TICKS))
    spans = [
        (int(r.t), int(r.t) + int(r.L))
        for r in roll_events
        if isinstance(r, NoteEvent) and int(r.n) in (126, 127)
    ]
    if not spans:
        return expert_note_events

    def _in_roll(t_val: int) -> bool:
        return any(s0 <= t_val <= s1 for s0, s1 in spans)

    hand_ticks = sorted({
        int(ev.t)
        for ev in expert_note_events
        if isinstance(ev, NoteEvent) and 97 <= int(ev.n) <= 100 and _in_roll(int(ev.t))
    })
    drop_ticks: set[int] = set()
    last_kept = -999999
    for t_h in hand_ticks:
        if (t_h - last_kept) < min_dt:
            drop_ticks.add(t_h)
        else:
            last_kept = t_h
    if not drop_ticks:
        return expert_note_events

    return [
        ev
        for ev in expert_note_events
        if not (isinstance(ev, NoteEvent) and int(ev.t) in drop_ticks and int(ev.n) in (97, 98, 99, 100, 110, 111, 112))
    ]


def apply_disco_flip_to_expert_drums(
    expert_note_events: list[NoteEvent],
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    max_tick: int | None = None,
) -> tuple[list[NoteEvent], list[MetaEvent], int]:
    """
    Enforce `EXPERT_CHARTING_RULES["DRUMS"]["disco_flip_16th_hats"]`:
      Detects sustained 2-hand 16th-note Hi-Hat ("Disco Beat") measures (>= 10 Yellow Hi-Hat
      cymbal hits `98` without `110`, >= 4 off-beat 16th Hi-Hats, >= 2 Red Snares `97`, 0 Tom
      fills `110..112`, <= 1 Crash `100`) and wraps contiguous Disco spans in:
        `[mix 3 drums0d]` (start) ... `[mix 3 drums0]` (end)
      while flipping Expert gems inside the span to:
        - Hi-Hat: Red (`97`)
        - Snare: Yellow (`98`) + Yellow Pro Tom marker (`110`, matching gem duration `L`)
      so stock kits play right-handed 16ths on Red without arm crossover and RB3 Pro Drums
      automatically un-flips Red/Yellow back to Yellow Hi-Hat Cymbal + Red Snare Pad.
    """
    if not bool(EXPERT_CHARTING_RULES["DRUMS"].get("disco_flip_16th_hats", True)):
        return list(expert_note_events), [], 0

    note_only = [ev for ev in expert_note_events if isinstance(ev, NoteEvent)]
    if not note_only:
        return list(expert_note_events), [], 0

    eff_bar_ticks = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    min_hat_cym = max(6, int(round(10.0 * float(eff_bar_ticks) / float(TICKS_PER_MEASURE))))
    min_hat_off16 = max(2, int(round(4.0 * float(eff_bar_ticks) / float(TICKS_PER_MEASURE))))

    toms_by_tick: dict[int, set[int]] = {}
    for ev in note_only:
        p = int(ev.n)
        if p in (110, 111, 112):
            toms_by_tick.setdefault(int(ev.t), set()).add(p)

    bars_info: dict[int, dict[str, int]] = {}
    active_bars: set[int] = set()
    for ev in note_only:
        p = int(ev.n)
        t = int(ev.t)
        m = t // eff_bar_ticks
        if 96 <= p <= 100:
            active_bars.add(m)
            info = bars_info.setdefault(
                m,
                {"hat_cym": 0, "hat_off16": 0, "snare": 0, "toms": 0, "crash": 0},
            )
            t_set = toms_by_tick.get(t, set())
            if p == 98 and 110 not in t_set:
                info["hat_cym"] += 1
                if (t % GRID_8TH) != 0:
                    info["hat_off16"] += 1
            elif p == 97:
                info["snare"] += 1
            elif p == 100 and 112 not in t_set:
                info["crash"] += 1
            if (p == 98 and 110 in t_set) or (p == 99 and 111 in t_set) or (p == 100 and 112 in t_set):
                info["toms"] += 1

    qualifying = sorted(
        m
        for m, inf in bars_info.items()
        if inf["hat_cym"] >= min_hat_cym
        and inf["hat_off16"] >= min_hat_off16
        and inf["snare"] >= 2
        and inf["toms"] == 0
        and inf["crash"] <= 1
    )
    if not qualifying:
        return list(expert_note_events), [], 0

    # Group contiguous qualifying measures into spans (require >= 2 bars unless chart has <= 2 active bars total)
    min_run_bars = 1 if len(active_bars) <= 2 else 2
    spans_bars: list[tuple[int, int]] = []
    run_s = qualifying[0]
    run_e = qualifying[0]
    for m in qualifying[1:]:
        if m == run_e + 1:
            run_e = m
        else:
            if (run_e - run_s + 1) >= min_run_bars:
                spans_bars.append((run_s, run_e))
            run_s = run_e = m
    if (run_e - run_s + 1) >= min_run_bars:
        spans_bars.append((run_s, run_e))

    if not spans_bars:
        return list(expert_note_events), [], 0

    raw_disco_spans = [(ms * eff_bar_ticks, (me + 1) * eff_bar_ticks) for ms, me in spans_bars]
    start_evt_str = str(EXPERT_CHARTING_RULES["DRUMS"].get("disco_flip_start_event", "[mix 3 drums0d]"))
    end_evt_str = str(EXPERT_CHARTING_RULES["DRUMS"].get("disco_flip_end_event", "[mix 3 drums0]"))

    disco_spans: list[tuple[int, int]] = []
    disco_meta: list[MetaEvent] = []
    for s0, s1 in raw_disco_spans:
        t_open = max(360, int(s0)) if s0 < 480 else int(s0)
        t_close = min(int(s1), int(max_tick)) if (max_tick is not None and int(max_tick) > 0) else int(s1)
        if t_close <= t_open:
            continue
        disco_spans.append((t_open, t_close))
        disco_meta.append(MetaEvent(t_open, M_TEXT, start_evt_str, tk=tk))
        disco_meta.append(MetaEvent(t_close, M_TEXT, end_evt_str, tk=tk))

    if not disco_spans:
        return list(expert_note_events), [], 0

    def _in_disco(t_val: int) -> bool:
        return any(s0 <= t_val < s1 for s0, s1 in disco_spans)

    flipped_notes: list[NoteEvent] = []
    seen_out: set[tuple[int, int]] = set()

    def _append_note(t_v: int, p_v: int, L_v: int, v_v: int) -> None:
        key = (int(t_v), int(p_v))
        if key not in seen_out:
            seen_out.add(key)
            flipped_notes.append(
                NoteEvent(t=int(t_v), n=Pitch(int(p_v)), L=int(L_v), v=int(v_v), tk=tk, ch=ch)
            )

    for ev in expert_note_events:
        if not isinstance(ev, NoteEvent):
            continue
        t_v = int(ev.t)
        p_v = int(ev.n)
        L_v = int(ev.L)
        v_v = int(ev.v)
        if not _in_disco(t_v):
            _append_note(t_v, p_v, L_v, v_v)
            continue
        t_set = toms_by_tick.get(t_v, set())
        if p_v == 98 and 110 not in t_set:
            # Flip Yellow Hi-Hat -> Red (97)
            _append_note(t_v, 97, L_v, v_v)
        elif p_v == 97:
            # Flip Red Snare -> Yellow (98) + Pro Yellow Tom marker (110)
            _append_note(t_v, 98, L_v, v_v)
            _append_note(t_v, 110, L_v, v_v)
        else:
            _append_note(t_v, p_v, L_v, v_v)

    total_disco_bars = sum((me - ms + 1) for ms, me in spans_bars)
    return flipped_notes, disco_meta, total_disco_bars


def generate_drum_roll_lanes(
    expert_note_events: list[NoteEvent],
    max_tick: int,
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
) -> list[NoteEvent]:
    """
    v5.5 Part 2.5: Single-Pad Roll Lanes Only (RBN / C3 Standard):
      - Detects sustained 16th-note (or faster, `dt <= 120` ticks) single-pad drum rolls of `>= 8` hits.
      - Emits ONLY `MIDI 126` (`PITCH_ROLL_1LANE`, `VEL_ROLL_LANE = 45`) when `len(pads) == 1`,
        ending `15` ticks BEFORE the last hit (`ticks_seq[-1] - 15`) so it never overlaps the final hit.
      - Never stretches `MIDI 127` 2-lane roll markers across multi-pad runs or descending tom fills.
    """
    by_tick: dict[int, list[int]] = {}
    tom_markers_by_tick: dict[int, set[int]] = {}
    for ev in expert_note_events:
        if not isinstance(ev, NoteEvent):
            continue
        p = int(ev.n)
        t_ev = int(ev.t)
        if 97 <= p <= 100:
            by_tick.setdefault(t_ev, []).append(p)
        elif p in (110, 111, 112):
            tom_markers_by_tick.setdefault(t_ev, set()).add(p)

    sorted_ticks = sorted(by_tick.keys())
    if len(sorted_ticks) < 8:
        return []

    roll_events: list[NoteEvent] = []
    run_ticks: list[int] = [sorted_ticks[0]]

    def _pad_key(t_val: int, gem_p: int) -> tuple[int, bool]:
        t_set = tom_markers_by_tick.get(t_val, set())
        is_tom = ((gem_p == 98 and 110 in t_set) or (gem_p == 99 and 111 in t_set) or (gem_p == 100 and 112 in t_set))
        return (gem_p, is_tom)

    def _flush_run(ticks_seq: list[int]):
        if len(ticks_seq) < 8:
            return
        start_t = ticks_seq[0]
        if (ticks_seq[-1] - start_t + GRID_16TH) < 2 * TICKS_PER_BEAT:
            return
        pads = {_pad_key(t, p) for t in ticks_seq for p in by_tick.get(t, [])}
        if len(pads) == 1:
            end_t = min(max_tick, ticks_seq[-1] - 15)
            if end_t - start_t >= 30:
                roll_events.append(
                    NoteEvent(t=start_t, n=PITCH_ROLL_1LANE, L=end_t - start_t, v=VEL_ROLL_LANE, tk=tk, ch=ch)
                )

    for t in sorted_ticks[1:]:
        can_extend = (
            (t - run_ticks[-1]) <= GRID_16TH
            and len(by_tick[t]) == 1
            and len(by_tick[run_ticks[0]]) == 1
            and _pad_key(t, by_tick[t][0]) == _pad_key(run_ticks[0], by_tick[run_ticks[0]][0])
        )
        if can_extend:
            run_ticks.append(t)
        else:
            _flush_run(run_ticks)
            run_ticks = [t]
    _flush_run(run_ticks)
    return roll_events


def _unflip_disco_expert_drums(
    expert_note_events: list[NoteEvent],
    disco_mix_events: list[MetaEvent],
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
) -> list[NoteEvent]:
    """
    Restore pre-Disco-Flip Expert drum pitches (`97` = Snare, `98` = Yellow Hi-Hat) inside
    `[mix 3 drums0d] .. [mix 3 drums0]` spans so micro-stutter smoothing and avatar animation
    generators never mistake flipped 16th Hi-Hats (`97`) for snares or snares (`98+110`) for toms.
    """
    if not disco_mix_events:
        return list(expert_note_events)
    spans: list[tuple[int, int]] = []
    cur_start: int | None = None
    for m_ev in sorted(disco_mix_events, key=lambda e: int(e.t)):
        txt_m = str(getattr(m_ev, "value", "")).strip().lower()
        if "drums0d" in txt_m:
            if cur_start is None:
                cur_start = int(m_ev.t)
        elif "drums0" in txt_m:
            if cur_start is not None:
                spans.append((cur_start, int(m_ev.t)))
                cur_start = None
    if cur_start is not None:
        spans.append((cur_start, 10**9))
    if not spans:
        return list(expert_note_events)

    def _in_disco_span(t_val: int) -> bool:
        return any(s0 <= t_val < s1 for s0, s1 in spans)

    unflipped: list[NoteEvent] = []
    seen_out: set[tuple[int, int]] = set()
    for ev in expert_note_events:
        if not isinstance(ev, NoteEvent):
            continue
        t_v = int(ev.t)
        p_v = int(ev.n)
        L_v = int(ev.L)
        v_v = int(ev.v)
        if not _in_disco_span(t_v):
            key = (t_v, p_v)
            if key not in seen_out:
                seen_out.add(key)
                unflipped.append(NoteEvent(t=t_v, n=Pitch(p_v), L=L_v, v=v_v, tk=tk, ch=ch))
            continue
        if p_v == 110:
            # Strip Disco-Flip synthetic Pro Yellow Tom marker placed on flipped snares
            continue
        if p_v == 97:
            out_p = 98
        elif p_v == 98:
            out_p = 97
        else:
            out_p = p_v
        key = (t_v, out_p)
        if key not in seen_out:
            seen_out.add(key)
            unflipped.append(NoteEvent(t=t_v, n=Pitch(out_p), L=L_v, v=v_v, tk=tk, ch=ch))
    return unflipped


def build_drum_mix_text_events(
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
) -> list[MetaEvent]:
    """
    v5.5 Part 2.6: Write RB3 Drum Mix text events `[mix 0..3 drums0]` over the first four
    16th notes (`0, 120, 240, 360` ticks) of `PART DRUMS` / `PART DRUMS_2X`.
    """
    return [
        MetaEvent(0, M_TEXT, "[mix 0 drums0]", tk=tk),
        MetaEvent(120, M_TEXT, "[mix 1 drums0]", tk=tk),
        MetaEvent(240, M_TEXT, "[mix 2 drums0]", tk=tk),
        MetaEvent(360, M_TEXT, "[mix 3 drums0]", tk=tk),
    ]


def generate_drum_avatar_animations(
    expert_note_events: list[NoteEvent],
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
) -> list[NoteEvent]:
    """
    v5.5 Part 2.6: Derive RB3 Drummer Avatar Animation NoteEvents (`MIDI 24-51`) from Expert gems:
      - `24` Kick RF
      - `26/27` Snare LH/RH (alternating on fast `dt <= 120` snare rolls)
      - `30/31` Hi-Hat LH/RH (alternating on fast `dt <= 120` 16th hi-hats)
      - `36/38` Crash 1 / Crash 2
      - `42` Ride RH
      - `46/47` Tom 1 LH/RH, `48/49` Tom 2 LH/RH, `50/51` Floor Tom LH/RH
    """
    gems_by_tick: dict[int, set[int]] = {}
    toms_by_tick: dict[int, set[int]] = {}
    for ev in expert_note_events:
        if not isinstance(ev, NoteEvent):
            continue
        p = int(ev.n)
        t_ev = int(ev.t)
        if 96 <= p <= 100:
            gems_by_tick.setdefault(t_ev, set()).add(p)
        elif p in (110, 111, 112):
            toms_by_tick.setdefault(t_ev, set()).add(p)

    anim_events: list[NoteEvent] = []
    last_snare_t = -999999
    snare_rh_toggle = False
    last_hat_t = -999999
    hat_lh_toggle = False
    crash_toggle = False
    tom_toggle = {110: False, 111: False, 112: False}

    for t in sorted(gems_by_tick.keys()):
        gset = gems_by_tick[t]
        tset = toms_by_tick.get(t, set())
        emitted_pitches: set[int] = set()

        def _add_anim(p_obj: Pitch):
            pv = int(p_obj)
            if pv not in emitted_pitches:
                emitted_pitches.add(pv)
                anim_events.append(
                    NoteEvent(t=t, n=p_obj, L=TAP_GATE_TICKS, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )

        if 96 in gset:
            _add_anim(PITCH_ANIM_KICK_RF)

        has_other_hand = any(p in gset for p in (98, 99, 100))
        if 97 in gset:
            if (not has_other_hand) and ((t - last_snare_t) <= GRID_16TH):
                snare_rh_toggle = not snare_rh_toggle
                _add_anim(PITCH_ANIM_SNARE_RH if snare_rh_toggle else PITCH_ANIM_SNARE_LH)
            else:
                snare_rh_toggle = False
                _add_anim(PITCH_ANIM_SNARE_LH)
            last_snare_t = t

        if 98 in gset:
            if 110 in tset:
                tom_toggle[110] = not tom_toggle[110]
                _add_anim(PITCH_ANIM_TOM1_RH if tom_toggle[110] else PITCH_ANIM_TOM1_LH)
            else:
                if (97 not in gset) and ((t - last_hat_t) <= GRID_16TH):
                    hat_lh_toggle = not hat_lh_toggle
                    _add_anim(PITCH_ANIM_HIHAT_LH if hat_lh_toggle else PITCH_ANIM_HIHAT_RH)
                else:
                    hat_lh_toggle = False
                    _add_anim(PITCH_ANIM_HIHAT_RH)
                last_hat_t = t

        if 99 in gset:
            if 111 in tset:
                tom_toggle[111] = not tom_toggle[111]
                _add_anim(PITCH_ANIM_TOM2_RH if tom_toggle[111] else PITCH_ANIM_TOM2_LH)
            else:
                _add_anim(PITCH_ANIM_RIDE_RH)

        if 100 in gset:
            if 112 in tset:
                tom_toggle[112] = not tom_toggle[112]
                _add_anim(PITCH_ANIM_FTOM_RH if tom_toggle[112] else PITCH_ANIM_FTOM_LH)
            else:
                crash_toggle = not crash_toggle
                _add_anim(PITCH_ANIM_CRASH2 if crash_toggle else PITCH_ANIM_CRASH1)

    return anim_events


def build_drums_2x_track(
    drums_track: EventList,
    gem_counts: dict,
    tk: int,
    ch: int = DRUMS_CHANNEL,
    always_emit: bool = False,
) -> EventList | None:
    """
    Build `PART DRUMS_2X` (RB3/C3 Double-Bass Drum Track):
      - Restores 100% of detected Expert kicks (`Kick_Ticks_2X`) on `MIDI 96` (and `MIDI 24` Kick RF animation).
      - Keeps Hard (`84-88`), Medium (`72-76`), and Easy (`60-64`) identical (1x pedal per RB3 spec).
      - Preserves `[mix 0..3 drums0]` RB3 mix headers at `0, 120, 240, 360` ticks.
    """
    kicks_1x = set(int(t) for t in gem_counts.get("Kick_Ticks", []))
    kicks_2x = sorted(set(int(t) for t in gem_counts.get("Kick_Ticks_2X", [])))
    if (not always_emit) and (len(kicks_2x) <= len(kicks_1x)) and (set(kicks_2x) == kicks_1x):
        return None

    evs_2x: list = []
    seen_kicks: set[int] = set()
    seen_kick_anims: set[int] = set()
    has_mix_headers = False
    has_avatar_anims = False
    for ev in drums_track:
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            t = int(ev.t)
            if p == int(PITCH_KICK):
                seen_kicks.add(t)
            elif 24 <= p <= 51:
                has_avatar_anims = True
                if p == int(PITCH_ANIM_KICK_RF):
                    seen_kick_anims.add(t)
            evs_2x.append(
                NoteEvent(t=t, n=Pitch(p), L=int(ev.L), v=int(ev.v), tk=tk, ch=ch)
            )
        elif isinstance(ev, MetaEvent) and getattr(ev, "mtype", None) == M_TEXT:
            txt = str(getattr(ev, "value", ""))
            if txt.startswith("[mix "):
                has_mix_headers = True
            evs_2x.append(MetaEvent(int(ev.t), M_TEXT, txt, tk=tk))

    bpm_2x_est = float(gem_counts.get("Global_BPM") or 120.0)
    min_2x_dt = max(
        TAP_GATE_TICKS,
        int(round(0.055 * (max(40.0, min(300.0, bpm_2x_est)) / 60.0) * float(TICKS_PER_BEAT))),
    )
    accepted_kicks = set(seen_kicks)
    for kt in kicks_2x:
        kt_i = int(kt)
        if kt_i not in accepted_kicks:
            if any(abs(kt_i - ex_k) < min_2x_dt for ex_k in accepted_kicks):
                continue
            accepted_kicks.add(kt_i)
            evs_2x.append(
                NoteEvent(t=kt_i, n=PITCH_KICK, L=TAP_GATE_TICKS, v=NOTE_VELOCITY, tk=tk, ch=ch)
            )
            if has_avatar_anims and (kt_i not in seen_kick_anims):
                evs_2x.append(
                    NoteEvent(t=kt_i, n=PITCH_ANIM_KICK_RF, L=TAP_GATE_TICKS, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )

    if not has_mix_headers and any(isinstance(e, NoteEvent) for e in evs_2x):
        evs_2x.extend(build_drum_mix_text_events(tk=tk, ch=ch))

    evs_2x.sort(key=lambda e: (int(e.t), 0 if isinstance(e, MetaEvent) else 1, int(getattr(e, "n", 0))))
    return EventList(evs_2x, duration=int(getattr(drums_track, "duration", 0)))


def _find_drumscript_python() -> str | None:
    """Locate the `DrumScript` Python interpreter (`C:\\Projects\\Drum\\.venv\\Scripts\\python.exe`) if installed."""
    env_py = os.environ.get("DRUMSCRIPT_PYTHON", "").strip()
    candidates = [
        env_py,
        r"C:\Projects\Drum\.venv\Scripts\python.exe",
        r"C:\Projects\Drum\venv\Scripts\python.exe",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def _mirror_drum_midi_to_bridge(
    src_mid: str,
    song_folder: str,
    song_clean: str,
    dst_filename: str = "_drumscript_drums.mid",
) -> None:
    """Mirror cached drum MIDI back to Google Drive `stems_demucs/htdemucs_6s/<song>` when `AUTOCHARTER_SYNC_BRIDGE=1`."""
    if os.environ.get("AUTOCHARTER_SYNC_BRIDGE", "0").strip() != "1":
        return
    if not src_mid or not os.path.isfile(src_mid):
        return
    bridge_root = os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge"
    bridge_stems_root = os.path.join(bridge_root, "stems_demucs", "htdemucs_6s")
    if not os.path.isdir(bridge_stems_root):
        return
    for sub in dict.fromkeys((song_folder, song_clean)):
        if not sub:
            continue
        b_dir = os.path.join(bridge_stems_root, sub)
        if os.path.isdir(b_dir):
            b_dst = os.path.join(b_dir, dst_filename)
            if os.path.abspath(b_dst) != os.path.abspath(src_mid):
                try:
                    if not os.path.isfile(b_dst) or os.path.getsize(b_dst) != os.path.getsize(src_mid):
                        shutil.copy2(src_mid, b_dst)
                except Exception:
                    pass
            break


def _mirror_drumscript_midi_to_bridge(src_mid: str, song_folder: str, song_clean: str) -> None:
    """Mirror `_drumscript_drums.mid` back to Google Drive `stems_demucs/htdemucs_6s/<song>` when `AUTOCHARTER_SYNC_BRIDGE=1`."""
    _mirror_drum_midi_to_bridge(src_mid, song_folder, song_clean, dst_filename="_drumscript_drums.mid")


_ADTOF_IMPORT_LOCK = threading.Lock()


def _import_adtof_pytorch():
    """
    Lazily import `adtof_pytorch` safely even after `librosa.load()`.
    `librosa` registers uninitialized `importlib.util._LazyModule` entries (e.g. `resampy`,
    `samplerate`) in `sys.modules`; during first `import torch`, PyTorch's `torch.library`
    calls `inspect.getmodule()`, probing `__file__` on `sys.modules` and crashing on legacy
    `resampy` (`pkg_resources` removed in `setuptools>=82`). Shelving uninitialized `_LazyModule`
    entries around the first `torch` / `adtof_pytorch` import prevents that crash.
    """
    if "adtof_pytorch" in sys.modules:
        import adtof_pytorch

        return adtof_pytorch

    import importlib.util

    with _ADTOF_IMPORT_LOCK:
        shelved = {}
        if "torch" not in sys.modules:
            for mod_name, mod_obj in list(sys.modules.items()):
                if isinstance(mod_obj, importlib.util._LazyModule):
                    shelved[mod_name] = sys.modules.pop(mod_name)
        try:
            import adtof_pytorch

            return adtof_pytorch
        finally:
            for mod_name, mod_obj in shelved.items():
                sys.modules.setdefault(mod_name, mod_obj)


def _check_adtof_available() -> tuple[bool, str]:
    """Return `(True, weights_path)` when `adtof_pytorch` and bundled weights are importable, else `(False, reason)`."""
    try:
        adtof_pytorch = _import_adtof_pytorch()

        w_p = adtof_pytorch.get_default_weights_path()
        if w_p and os.path.isfile(w_p):
            return True, str(w_p)
        return False, f"weights missing: {w_p}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def load_or_run_adtof_midi(
    drums_wav: str | None = None,
    stem_dir: str | None = None,
    run_if_missing: bool = True,
    bridge_stems_root: str | None = None,
) -> str | None:
    """
    Auto-discover or execute `ADTOF-pytorch` (CPU neural drum transcriber) on `<stem_dir>/drums.wav`,
    caching `<stem_dir>/_adtof_drums.mid`:
      1. Return `<stem_dir>/_adtof_drums.mid` if already cached (`> 64` bytes).
      2. Check Google Drive bridge mirror `<bridge_stems_root>/<song>/_adtof_drums.mid` and cache locally.
      3. Run `adtof_pytorch.transcribe_to_midi(drums_wav, cache_mid, device="cpu")` if available.
    """
    if os.environ.get("AUTOCHARTER_USE_ADTOF", "1").strip().lower() in ("0", "false", "no"):
        return None

    eff_stem_dir = os.path.abspath(stem_dir) if stem_dir else (
        os.path.dirname(os.path.abspath(drums_wav)) if drums_wav else None
    )
    if drums_wav is None and eff_stem_dir:
        cand_dw = os.path.join(eff_stem_dir, "drums.wav")
        if os.path.isfile(cand_dw):
            drums_wav = cand_dw

    if not eff_stem_dir or not os.path.isdir(eff_stem_dir):
        return None

    song_folder = os.path.basename(os.path.normpath(eff_stem_dir))
    song_clean = song_folder[:-6] if song_folder.endswith("_fixed") else song_folder
    cache_mid = os.path.join(eff_stem_dir, "_adtof_drums.mid")

    if os.path.isfile(cache_mid) and os.path.getsize(cache_mid) > 64:
        print(f"  [ADTOF] Using cached '{cache_mid}'", flush=True)
        _mirror_drum_midi_to_bridge(cache_mid, song_folder, song_clean, dst_filename="_adtof_drums.mid")
        return os.path.abspath(cache_mid)

    default_bridge_stems = os.path.join(
        os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge",
        "stems_demucs",
        "htdemucs_6s",
    )
    eff_bridge_root = bridge_stems_root or default_bridge_stems
    if os.path.isdir(eff_bridge_root):
        for sub in dict.fromkeys((song_folder, song_clean)):
            if not sub:
                continue
            ext_p = os.path.join(eff_bridge_root, sub, "_adtof_drums.mid")
            if os.path.isfile(ext_p) and os.path.getsize(ext_p) > 64:
                try:
                    shutil.copy2(ext_p, cache_mid)
                    print(f"  [ADTOF] Using cached '{cache_mid}'", flush=True)
                    return os.path.abspath(cache_mid)
                except Exception:
                    print(f"  [ADTOF] Using cached '{ext_p}'", flush=True)
                    return os.path.abspath(ext_p)

    if not (run_if_missing and drums_wav and os.path.isfile(drums_wav)):
        return None

    adtof_ok, adtof_info = _check_adtof_available()
    if not adtof_ok:
        print(
            f"  [ADTOF] Warning: adtof_pytorch unavailable ({adtof_info}); falling back to DrumScript/DSP.",
            flush=True,
        )
        return None

    tmp_mid = f"{cache_mid}.{os.getpid()}.tmp.mid"
    try:
        adtof_pytorch = _import_adtof_pytorch()
        adtof_device = "cpu"
        try:
            import torch

            req_dev = os.environ.get("AUTOCHARTER_DEVICE", "auto").strip().lower()
            if req_dev not in ("cpu", "0", "false") and torch.cuda.is_available():
                adtof_device = "cuda"
            else:
                torch.set_num_threads(min(4, max(1, (os.cpu_count() or 4) // 2)))
        except Exception:
            adtof_device = "cpu"

        print(
            f"  [ADTOF] Transcribing '{drums_wav}' -> '{cache_mid}' (device={adtof_device})...",
            flush=True,
        )
        try:
            adtof_pytorch.transcribe_to_midi(os.path.abspath(drums_wav), tmp_mid, device=adtof_device)
        except Exception:
            if adtof_device != "cpu":
                adtof_pytorch.transcribe_to_midi(os.path.abspath(drums_wav), tmp_mid, device="cpu")
            else:
                raise
        if os.path.isfile(tmp_mid) and os.path.getsize(tmp_mid) > 64:
            os.replace(tmp_mid, cache_mid)
            _mirror_drum_midi_to_bridge(cache_mid, song_folder, song_clean, dst_filename="_adtof_drums.mid")
            return os.path.abspath(cache_mid)
    except Exception as exc:
        print(
            f"  [ADTOF] Warning: ADTOF transcription failed ({exc}); falling back to DrumScript/DSP.",
            flush=True,
        )
    finally:
        if os.path.isfile(tmp_mid):
            try:
                os.remove(tmp_mid)
            except OSError:
                pass
    return None


def load_or_run_drumscript_midi(
    drums_wav: str | None = None,
    stem_dir: str | None = None,
    explicit_midi_path: str | None = None,
    run_if_missing: bool = True,
    drumscript_outputs_dir: str | None = None,
    bridge_stems_root: str | None = None,
) -> str | None:
    """
    Auto-discover or execute `DrumScript` on `<stem_dir>/drums.wav`, caching `<stem_dir>/_drumscript_drums.mid`
    and mirroring back to `G:\\My Drive\\AutoCharter_Bridge\\stems_demucs\\htdemucs_6s\\<song>` when present:
      1. Check explicit `explicit_midi_path`, `<stem_dir>/_drumscript_drums.mid`, and `<stem_dir>/drums.mid`.
      2. Check external caches (`C:\\Projects\\Drum\\outputs\\<song_slug>_drums.mid` and Google Drive `stems_demucs` mirror);
         if found, copy into `<stem_dir>/_drumscript_drums.mid` and mirror to Google Drive.
      3. If not yet cached and `DrumScript` is available (`AUTOCHARTER_RUN_DRUMSCRIPT != 0`), invoke `DrumScript`
         on `<stem_dir>/drums.wav` (`full_song=False, midi_only=True`) to generate `<stem_dir>/_drumscript_drums.mid`.
    """
    if explicit_midi_path and os.path.isfile(explicit_midi_path) and os.path.getsize(explicit_midi_path) > 64:
        return os.path.abspath(explicit_midi_path)

    eff_stem_dir = os.path.abspath(stem_dir) if stem_dir else (
        os.path.dirname(os.path.abspath(drums_wav)) if drums_wav else None
    )
    if drums_wav is None and eff_stem_dir:
        cand_dw = os.path.join(eff_stem_dir, "drums.wav")
        if os.path.isfile(cand_dw):
            drums_wav = cand_dw

    if not eff_stem_dir or not os.path.isdir(eff_stem_dir):
        return None

    song_folder = os.path.basename(os.path.normpath(eff_stem_dir))
    song_clean = song_folder[:-6] if song_folder.endswith("_fixed") else song_folder
    cache_mid = os.path.join(eff_stem_dir, "_drumscript_drums.mid")

    # 1. Local `<stem_dir>/_drumscript_drums.mid` or `<stem_dir>/drums.mid`
    for local_fn in ("_drumscript_drums.mid", "drums.mid"):
        local_p = os.path.join(eff_stem_dir, local_fn)
        if os.path.isfile(local_p) and os.path.getsize(local_p) > 64:
            _mirror_drumscript_midi_to_bridge(local_p, song_folder, song_clean)
            return os.path.abspath(local_p)

    # 2. External caches: Google Drive `stems_demucs` mirror & `C:\Projects\Drum\outputs\`
    ext_candidates: list[str] = []
    default_bridge_stems = os.path.join(
        os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge",
        "stems_demucs",
        "htdemucs_6s",
    )
    eff_bridge_root = bridge_stems_root or default_bridge_stems
    if os.path.isdir(eff_bridge_root):
        for sub in dict.fromkeys((song_folder, song_clean)):
            if not sub:
                continue
            for m_fn in ("_drumscript_drums.mid", "drums.mid"):
                ext_candidates.append(os.path.join(eff_bridge_root, sub, m_fn))

    eff_drum_outputs = (
        drumscript_outputs_dir
        or os.environ.get("DRUMSCRIPT_OUTPUTS_DIR", "").strip()
        or r"C:\Projects\Drum\outputs"
    )
    if os.path.isdir(eff_drum_outputs):
        slug_clean = re.sub(r"[^a-z0-9]+", "_", song_clean.lower()).strip("_")
        slug_folder = re.sub(r"[^a-z0-9]+", "_", song_folder.lower()).strip("_")
        for sl in dict.fromkeys((slug_clean, slug_folder, song_clean, song_folder)):
            if not sl:
                continue
            ext_candidates.append(os.path.join(eff_drum_outputs, f"{sl}_drums.mid"))
            ext_candidates.append(os.path.join(eff_drum_outputs, f"{sl}_transcription.mid"))
            ext_candidates.append(os.path.join(eff_drum_outputs, f"{sl}.mid"))

    for ext_p in ext_candidates:
        if os.path.isfile(ext_p) and os.path.getsize(ext_p) > 64:
            try:
                if os.path.abspath(ext_p) != os.path.abspath(cache_mid):
                    shutil.copy2(ext_p, cache_mid)
                _mirror_drumscript_midi_to_bridge(cache_mid, song_folder, song_clean)
                print(f"  [DrumScript] Cached external drum MIDI '{ext_p}' -> '{cache_mid}'", flush=True)
                return os.path.abspath(cache_mid)
            except Exception:
                return os.path.abspath(ext_p)

    # 3. Auto-execute `DrumScript` on `<stem_dir>/drums.wav` if not yet cached
    allow_env = os.environ.get("AUTOCHARTER_RUN_DRUMSCRIPT", "1").strip().lower() not in ("0", "false", "no")
    if not (run_if_missing and allow_env and drums_wav and os.path.isfile(drums_wav)):
        return None

    ds_py = _find_drumscript_python()
    ds_repo = r"C:\Projects\Drum"
    if ds_py is None:
        return None

    py_snippet = (
        "import sys, drumscript; "
        "drumscript.transcribe("
        "sys.argv[1], full_song=False, midi_only=True, "
        "output_dir=sys.argv[2], output_filename='_drumscript_drums'"
        ")"
    )
    try:
        print(f"  [DrumScript] Running DrumScript on '{drums_wav}' -> '{cache_mid}'...", flush=True)
        subprocess.run(
            [ds_py, "-c", py_snippet, os.path.abspath(drums_wav), eff_stem_dir],
            cwd=(ds_repo if os.path.isdir(ds_repo) else None),
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if os.path.isfile(cache_mid) and os.path.getsize(cache_mid) > 64:
            _mirror_drumscript_midi_to_bridge(cache_mid, song_folder, song_clean)
            return os.path.abspath(cache_mid)
    except Exception as exc:
        print(f"  [DrumScript] Warning: DrumScript invocation failed ({exc}); falling back to DSP sub-band drums.", flush=True)

    return None


def compute_sliding_window_rms_p95(
    y: np.ndarray,
    sr: int,
    window_sec: float = 5.0,
    hop_sec: float = 0.5,
) -> float:
    """
    Compute the 95th-percentile RMS across sliding `window_sec` windows so episodic
    orchestral marches and soft brush ballads pass discovery without diluting peaks
    into multi-minute silent intros/tacet movements.
    """
    if y is None or y.size == 0:
        return 0.0
    arr = np.asarray(y, dtype=np.float32)
    win = max(256, int(round(float(window_sec) * float(sr))))
    hop = max(64, int(round(float(hop_sec) * float(sr))))
    if arr.size <= win:
        return float(np.sqrt(np.mean(arr ** 2)))
    starts = range(0, arr.size - win + 1, hop)
    sq = arr.astype(np.float64) ** 2
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    win_rms = [float(np.sqrt(max(0.0, (cs[s + win] - cs[s]) / float(win)))) for s in starts]
    if not win_rms:
        return float(np.sqrt(np.mean(arr ** 2)))
    return float(np.percentile(win_rms, 95))


def extract_other_percussive_foldin(
    other_wav: str | None,
    sr: int = SR,
    target_len: int | None = None,
    attenuation_db: float = -5.0,
) -> np.ndarray:
    """
    Extract percussive orchestral transients (sleigh bells, glockenspiel, woodblocks,
    chimes, slapstick) from `other.wav` via HPSS (`margin=3.5`), apply a 40 Hz HPF +
    onset-strength envelope gate (rejecting quiet string bow noise), attenuate by `-5.0 dB`,
    and return a mono float32 buffer aligned to `target_len`.
    """
    if not other_wav or not os.path.isfile(other_wav):
        return np.zeros(max(0, int(target_len or 0)), dtype=np.float32)
    try:
        y_other, _ = librosa.load(other_wav, sr=sr, mono=True)
    except Exception:
        return np.zeros(max(0, int(target_len or 0)), dtype=np.float32)

    if target_len is not None and target_len > 0:
        if len(y_other) < target_len:
            y_other = np.pad(y_other, (0, target_len - len(y_other)), mode="constant")
        elif len(y_other) > target_len:
            y_other = y_other[:target_len]
    if y_other.size < 512 or float(np.max(np.abs(y_other))) < 1e-5:
        return np.zeros_like(y_other, dtype=np.float32)

    _, y_perc = librosa.effects.hpss(y_other.astype(np.float32), margin=3.5)
    y_hp = filter_drum_band(y_perc, sr, "highpass", 40.0).astype(np.float32)

    oenv = librosa.onset.onset_strength(y=y_hp, sr=sr, hop_length=HOP_LENGTH)
    f_rms = librosa.feature.rms(y=y_hp, hop_length=HOP_LENGTH)[0]
    if oenv.size == 0 or float(np.max(oenv)) <= 1e-6:
        return np.zeros_like(y_hp, dtype=np.float32)

    env_thresh = max(float(np.percentile(oenv, 75)), 0.28 * float(np.max(oenv)))
    active_f_rms = f_rms[f_rms > 1e-5]
    rms_p95 = float(np.percentile(active_f_rms, 95)) if active_f_rms.size > 0 else float(np.max(f_rms))
    rms_thresh = max(0.0022, 0.16 * rms_p95)

    n_frames = min(len(oenv), len(f_rms))
    pass_frames = np.where((oenv[:n_frames] >= env_thresh) & (f_rms[:n_frames] >= rms_thresh))[0]
    if pass_frames.size == 0:
        return np.zeros_like(y_hp, dtype=np.float32)

    gate = np.zeros(len(y_hp), dtype=np.float32)
    pre_samp = int(round(0.015 * sr))
    post_samp = int(round(0.145 * sr))
    taper = int(round(0.010 * sr))
    for fr in pass_frames:
        c_samp = int(fr) * HOP_LENGTH
        s0 = max(0, c_samp - pre_samp)
        s1 = min(len(gate), c_samp + post_samp)
        if s1 <= s0:
            continue
        w = np.ones(s1 - s0, dtype=np.float32)
        eff_taper = min(taper, (s1 - s0) // 2)
        if eff_taper > 4:
            w[:eff_taper] = np.linspace(0.0, 1.0, eff_taper, dtype=np.float32)
            w[-eff_taper:] = np.linspace(1.0, 0.0, eff_taper, dtype=np.float32)
        gate[s0:s1] = np.maximum(gate[s0:s1], w)

    gain = float(10.0 ** (float(attenuation_db) / 20.0))
    return (y_hp * gate * gain).astype(np.float32)


def classify_orchestral_hit(
    seg: np.ndarray,
    sr: int,
    state: dict | None = None,
    onset_sec: float = 0.0,
    ioi_sec: float | None = None,
    has_snare_backbeat: bool = False,
) -> dict:
    """
    Pure-DSP spectral + pitch-salience + temporal classifier for `--orchestral-drums` (DED-80 Pro Drums).
    Preserves the strict RB3 Pro Drums contract: MIDI `110/111/112` mark Y/B/G gems as Mesh Toms;
    omitting `110/111/112` renders `98/99/100` as Pro Cymbals.
    Returns dict with keys: pitch, tom_marker, is_cymbal, kind, dropped, midi_f0, rms.
    """
    st = state if state is not None else {}
    arr = np.asarray(seg, dtype=np.float64)
    if arr.size < 32:
        return {"pitch": None, "tom_marker": None, "is_cymbal": False, "kind": "silent", "dropped": True, "midi_f0": None, "rms": 0.0}

    hit_rms = float(np.sqrt(np.mean(arr ** 2)))
    head_n = min(arr.size, max(64, int(round(0.045 * sr))))
    head_rms = float(np.sqrt(np.mean(arr[:head_n] ** 2)))
    tail_s0 = min(arr.size, int(round(0.060 * sr)))
    tail_s1 = min(arr.size, int(round(0.160 * sr)))
    tail_rms = float(np.sqrt(np.mean(arr[tail_s0:tail_s1] ** 2))) if (tail_s1 - tail_s0) >= 32 else 0.0
    tail_to_head_ratio = tail_rms / max(head_rms, 1e-9)

    # Measure attack-to-half-amplitude decay time in 4 ms subframes for sharp whip/slapstick detection
    sf_len = max(32, int(round(0.004 * sr)))
    n_sf = max(1, arr.size // sf_len)
    sf_rms = np.array([float(np.sqrt(np.mean(arr[i * sf_len : (i + 1) * sf_len] ** 2))) for i in range(n_sf)])
    pk_idx = int(np.argmax(sf_rms))
    pk_val = float(sf_rms[pk_idx]) if sf_rms.size else 0.0
    post_sf = sf_rms[pk_idx:]
    above_half = np.where(post_sf >= 0.45 * max(pk_val, 1e-9))[0]
    crest_decay_ms = float((int(above_half[-1]) + 1) * (1000.0 * sf_len / float(sr))) if above_half.size > 0 else 5.0

    # Zero-padded FFT over onset window for fine frequency & flatness estimation
    n_pow2 = 1 << int(np.ceil(np.log2(max(8192, arr.size))))
    win = np.hanning(arr.size)
    spec = np.abs(np.fft.rfft(arr * win, n=n_pow2))
    pwr = spec ** 2
    freqs_hz = np.fft.rfftfreq(n_pow2, d=1.0 / float(sr))

    valid_m = freqs_hz >= 35.0
    total_e = float(np.sum(pwr[valid_m])) + 1e-18

    def _band_stats(f_lo: float, f_hi: float) -> tuple[float, float]:
        mask = (freqs_hz >= f_lo) & (freqs_hz <= f_hi)
        bp = pwr[mask]
        if bp.size == 0:
            return 0.0, 1.0
        e_frac = float(np.sum(bp)) / total_e
        bp_pos = np.maximum(bp, 1e-24)
        geom = float(np.exp(np.mean(np.log(bp_pos))))
        arith = float(np.mean(bp_pos))
        flat = float(np.clip(geom / max(arith, 1e-24), 0.0, 1.0))
        return e_frac, flat

    e_low, flat_low = _band_stats(55.0, 195.0)
    e_sleigh, _ = _band_stats(5500.0, min(16000.0, 0.49 * sr))
    e_bell, flat_bell = _band_stats(1200.0, 4800.0)
    e_bell_hi, _ = _band_stats(2800.0, 4800.0)
    e_wood, flat_wood = _band_stats(800.0, 2800.0)
    e_high, _ = _band_stats(2400.0, min(14000.0, 0.49 * sr))

    centroid_hz = float(np.sum(freqs_hz[valid_m] * pwr[valid_m]) / total_e)

    # 1. Concert Bass Drum vs. Pitched Timpani (55-195 Hz dominant)
    if e_low > 0.52:
        low_mask = (freqs_hz >= 55.0) & (freqs_hz <= 200.0)
        low_bins = np.where(low_mask)[0]
        pitch_conf = 0.0
        midi_f0: float | None = None
        if low_bins.size > 0:
            sub_p = pwr[low_bins]
            rel_pk = int(np.argmax(sub_p))
            pk_bin = int(low_bins[rel_pk])
            f0_hz = float(freqs_hz[pk_bin])
            # Harmonic salience ratio across fundamental + 2nd harmonic within +-12 Hz
            h_mask = (np.abs(freqs_hz - f0_hz) <= 12.0) | (np.abs(freqs_hz - 2.0 * f0_hz) <= 16.0)
            fund_range = (freqs_hz >= 45.0) & (freqs_hz <= 420.0)
            pitch_conf = float(np.sum(pwr[h_mask]) / (np.sum(pwr[fund_range]) + 1e-18))
            midi_f0 = float(librosa.hz_to_midi(max(f0_hz, 30.0)))

        if pitch_conf > 0.65 and flat_low < 0.16 and midi_f0 is not None:
            raw_lane = 99 if midi_f0 > 47.0 else 100
            prev_midi = st.get("prev_timp_midi")
            prev_lane = st.get("prev_timp_lane")
            if prev_midi is not None and prev_lane is not None and raw_lane != prev_lane and abs(midi_f0 - float(prev_midi)) < 3.0:
                chosen_lane = int(prev_lane)
            else:
                chosen_lane = int(raw_lane)
                st["prev_timp_midi"] = float(midi_f0)
                st["prev_timp_lane"] = chosen_lane
            tom_m = 111 if chosen_lane == 99 else 112
            return {
                "pitch": chosen_lane,
                "tom_marker": tom_m,
                "is_cymbal": False,
                "kind": "timpani_tom",
                "dropped": False,
                "midi_f0": midi_f0,
                "rms": hit_rms,
            }
        return {
            "pitch": 96,
            "tom_marker": None,
            "is_cymbal": False,
            "kind": "concert_bass_drum",
            "dropped": False,
            "midi_f0": midi_f0,
            "rms": hit_rms,
        }

    # 2. Sleigh-Bell Rebound Decimation & Blue Ride Relief (> 5.5 kHz dominant, e_low < 0.08)
    if e_sleigh > 0.55 and e_low < 0.08:
        prev_sb_sec = st.get("last_sleigh_sec")
        prev_sb_rms = float(st.get("last_sleigh_rms", 0.0))
        if prev_sb_sec is not None and onset_sec > 0.0:
            eff_ioi = float(onset_sec) - float(prev_sb_sec)
        elif ioi_sec is not None:
            eff_ioi = float(ioi_sec)
        else:
            eff_ioi = 9.9
        if prev_sb_sec is not None and 0.0 < eff_ioi < 0.160 and prev_sb_rms > 1e-7:
            amp_ratio = hit_rms / prev_sb_rms
            if 0.55 <= amp_ratio <= 0.88:
                return {
                    "pitch": None,
                    "tom_marker": None,
                    "is_cymbal": True,
                    "kind": "sleigh_rebound_dropped",
                    "dropped": True,
                    "midi_f0": None,
                    "rms": hit_rms,
                }
        st["last_sleigh_sec"] = float(onset_sec)
        st["last_sleigh_rms"] = float(hit_rms)

        if has_snare_backbeat:
            st["yellow_cymbal_run"] = 0
            return {
                "pitch": 98,
                "tom_marker": None,
                "is_cymbal": True,
                "kind": "sleigh_bell_yellow",
                "dropped": False,
                "midi_f0": None,
                "rms": hit_rms,
            }
        st["yellow_cymbal_run"] = int(st.get("yellow_cymbal_run", 0)) + 1
        use_blue_ride = bool(st["yellow_cymbal_run"] > 8 or st.get("pure_sleigh_ostinato", False))
        return {
            "pitch": 99 if use_blue_ride else 98,
            "tom_marker": None,
            "is_cymbal": True,
            "kind": "sleigh_bell_ride" if use_blue_ride else "sleigh_bell_yellow",
            "dropped": False,
            "midi_f0": None,
            "rms": hit_rms,
        }

    # 3. Woodblock ("Clip-Clop") vs. Slapstick / Whip-Crack (800-2800 Hz dominant, e_wood > 0.45)
    # Yield only to genuinely bright/sustained metallic bells (>= 2500 Hz centroid or resonant > 2.8 kHz overtone sustain)
    is_sustained_metallic_bell = bool(
        e_bell > 0.40
        and flat_bell < 0.12
        and (centroid_hz >= 2500.0 or (tail_to_head_ratio >= 0.42 and (e_bell_hi > 0.12 or arr.size >= int(round(0.22 * sr)))))
    )
    if e_wood > 0.45 and not is_sustained_metallic_bell:
        if flat_wood >= 0.14 and (crest_decay_ms < 40.0 or flat_wood >= 0.22):
            return {
                "pitch": 97,
                "tom_marker": None,
                "is_cymbal": False,
                "kind": "whip_crack_snare",
                "dropped": False,
                "midi_f0": None,
                "rms": hit_rms,
            }
        if flat_wood < 0.14:
            last_wb = st.get("last_woodblock_sec")
            if last_wb is None or (onset_sec - float(last_wb)) > 1.0:
                toggle = 0
            else:
                toggle = int(st.get("woodblock_toggle", 0))
            st["woodblock_toggle"] = toggle ^ 1
            st["last_woodblock_sec"] = float(onset_sec)
            if toggle == 0:
                return {"pitch": 98, "tom_marker": 110, "is_cymbal": False, "kind": "woodblock_tom_y", "dropped": False, "midi_f0": None, "rms": hit_rms}
            return {"pitch": 99, "tom_marker": 111, "is_cymbal": False, "kind": "woodblock_tom_b", "dropped": False, "midi_f0": None, "rms": hit_rms}

    # 4. Tubular Bells / Chimes / Glockenspiel (1.2-4.8 kHz tonal peaks, e_bell > 0.40, flat < 0.12)
    if e_bell > 0.40 and flat_bell < 0.12:
        if centroid_hz >= 2600.0:
            cym_p = 98
        elif centroid_hz >= 1650.0:
            cym_p = 99
        else:
            cym_p = 100
        return {
            "pitch": cym_p,
            "tom_marker": None,
            "is_cymbal": True,
            "kind": "tubular_bell_cymbal",
            "dropped": False,
            "midi_f0": None,
            "rms": hit_rms,
        }

    # 5. Standard Orchestral Kit Fallback (brush snare, ride, crash, hi-hat)
    if e_high >= 0.28 and tail_to_head_ratio >= 0.35:
        return {"pitch": 100, "tom_marker": None, "is_cymbal": True, "kind": "crash_cymbal", "dropped": False, "midi_f0": None, "rms": hit_rms}
    if e_high >= 0.42 and centroid_hz >= 2800.0:
        return {"pitch": 98, "tom_marker": None, "is_cymbal": True, "kind": "hihat_cymbal", "dropped": False, "midi_f0": None, "rms": hit_rms}
    return {"pitch": 97, "tom_marker": None, "is_cymbal": False, "kind": "snare_brush", "dropped": False, "midi_f0": None, "rms": hit_rms}


def enforce_ded80_orchestral_guardrails(
    hits_by_tick: dict[int, list[dict]],
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
) -> dict[int, list[dict]]:
    """
    Apply Donner DED-80 ergonomic & RB3 4-lane collision guardrails to classified orchestral hits:
      1. Resolve same-tick Blue Ride (99 cym) vs Blue Tom Timpani (99+111) collisions in favor of Timpani Tom.
      2. Enforce 2-Hand Tutti Cap (`Kick + max 2 hand gems`): if Crash + Snare + extras collide,
         prioritize `Kick (96) + Red Snare (97) + Green Crash (100)`.
      3. Cross-Kit Travel Veto: veto `Green Tom (100+112) <-> Yellow Cymbal (98)` transitions `< 110 ms`
         by shifting the Yellow Cymbal accent to Blue Cymbal (`99`) or Green Crash (`100`).
    """
    out_by_tick: dict[int, list[dict]] = {}
    for tick in sorted(hits_by_tick.keys()):
        raw_hits = [dict(h) for h in hits_by_tick[tick] if not h.get("dropped", False) and h.get("pitch") is not None]
        if not raw_hits:
            continue

        # Deduplicate same pitch per tick (Toms win over Cymbals if lane collides, e.g. Blue Tom 99+111 vs Blue Ride 99)
        by_pitch: dict[int, dict] = {}
        for h in raw_hits:
            p = int(h["pitch"])
            cur = by_pitch.get(p)
            if cur is None:
                by_pitch[p] = h
            else:
                if (h.get("tom_marker") is not None) and (cur.get("tom_marker") is None):
                    by_pitch[p] = h
                elif (cur.get("tom_marker") is not None) == (h.get("tom_marker") is not None):
                    if float(h.get("rms", 0.0)) > float(cur.get("rms", 0.0)):
                        by_pitch[p] = h

        kicks = [by_pitch[96]] if 96 in by_pitch else []
        hands = [h for p, h in by_pitch.items() if 97 <= p <= 100]

        if len(hands) > 2:
            has_snare = 97 in by_pitch
            has_crash = (100 in by_pitch) and (by_pitch[100].get("tom_marker") is None)
            if has_snare and has_crash:
                hands = [by_pitch[97], by_pitch[100]]
            else:
                def _hand_prio(h: dict) -> tuple[int, float]:
                    p = int(h["pitch"])
                    tm = h.get("tom_marker")
                    k_nm = str(h.get("kind", ""))
                    if p == 100 and tm is None:
                        rank = 6
                    elif p == 97:
                        rank = 5
                    elif "timpani" in k_nm or tm in (111, 112):
                        rank = 4
                    elif "woodblock" in k_nm or tm == 110:
                        rank = 3
                    elif p == 99 and tm is None:
                        rank = 2
                    else:
                        rank = 1
                    return (rank, float(h.get("rms", 0.0)))

                hands = sorted(hands, key=_hand_prio, reverse=True)[:2]

        out_by_tick[tick] = kicks + sorted(hands, key=lambda h: int(h["pitch"]))

    # Cross-Kit Travel Veto (< 110 ms between Green Tom 100+112 and Yellow Cymbal 98)
    sorted_tks = sorted(out_by_tick.keys())
    if len(beat_times) >= 2 and len(beat_ticks) >= 2:
        tick_secs = {tk: float(np.interp(tk, beat_ticks, beat_times)) for tk in sorted_tks}
    else:
        tick_secs = {tk: float(tk) * (60.0 / 120.0 / float(TICKS_PER_BEAT)) for tk in sorted_tks}

    def _has_green_tom(tk_q: int) -> bool:
        return any(int(h["pitch"]) == 100 and h.get("tom_marker") == 112 for h in out_by_tick.get(tk_q, []))

    def _shift_yellow_cym_if_needed(tk_q: int) -> None:
        h_list = out_by_tick.get(tk_q, [])
        occupied = {int(h["pitch"]) for h in h_list}
        for h in h_list:
            if int(h["pitch"]) == 98 and h.get("tom_marker") is None and not h.get("is_swell", False):
                if 99 not in occupied:
                    h["pitch"] = 99
                    h["kind"] = "travel_veto_blue_cym"
                    occupied.add(99)
                elif 100 not in occupied:
                    h["pitch"] = 100
                    h["kind"] = "travel_veto_crash"
                    occupied.add(100)

    for idx_t, tk_cur in enumerate(sorted_tks):
        if not _has_green_tom(tk_cur):
            continue
        t_cur_sec = tick_secs[tk_cur]
        for j in range(idx_t - 1, -1, -1):
            tk_p = sorted_tks[j]
            if (t_cur_sec - tick_secs[tk_p]) * 1000.0 >= 110.0:
                break
            _shift_yellow_cym_if_needed(tk_p)
        for j in range(idx_t + 1, len(sorted_tks)):
            tk_n = sorted_tks[j]
            if (tick_secs[tk_n] - t_cur_sec) * 1000.0 >= 110.0:
                break
            _shift_yellow_cym_if_needed(tk_n)

    return out_by_tick


def _detect_orchestral_drums(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    stem_dir: str | None = None,
    drums_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    ticks_per_measure: int = TICKS_PER_MEASURE,
):
    """
    Opt-in Orchestral & Brass/Percussion Drum Compiler (`--orchestral-drums`):
      - Sliding-window `p95` 5-second RMS gating (handles episodic marches & brush ballads).
      - HPSS (`margin=3.5`) + 40 Hz HPF + onset-gated `-5.0 dB` fold-in of `other.wav` transients.
      - Timpani pitch-salience + 3st hysteresis + swell lanes (MIDI `127`, v=45), sleigh-bell
        rebound decimation + Blue Ride relief, tubular bells, woodblock/whip-crack separation,
        and DED-80 2-hand tutti & `< 110 ms` cross-kit travel guardrails.
    """
    d_dial_clamped = clamp_instrument_dial(drums_dial)
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0

    eff_other_wav = os.path.join(stem_dir, "other.wav") if (stem_dir and os.path.isdir(stem_dir)) else None
    y_other_fold = extract_other_percussive_foldin(eff_other_wav, sr=sr, target_len=len(y), attenuation_db=-5.0)
    y_base = np.asarray(y, dtype=np.float32)
    if y_other_fold.size == y_base.size and y_other_fold.size > 0:
        y_orch = (y_base + y_other_fold).astype(np.float32)
    else:
        y_orch = y_base

    drums_rms = float(np.sqrt(np.mean(y_base ** 2))) if y_base.size > 0 else 0.0
    p95_5s_rms = compute_sliding_window_rms_p95(y_orch, sr=sr, window_sec=5.0, hop_sec=0.5)
    min_p95_gate = 0.0018 if d_dial_clamped >= 6 else 0.0025

    empty_diff = {
        "Hard": {"gems": 0, "onsets": 0, "kicks": 0},
        "Medium": {"gems": 0, "onsets": 0, "kicks": 0},
        "Easy": {"gems": 0, "onsets": 0, "kicks": 0},
    }
    if p95_5s_rms < min_p95_gate or y_orch.size < 512:
        return EventList([], duration=max_tick), {
            "Drum_Engine_Version": DRUM_ENGINE_VERSION,
            "Drum_Dial": d_dial_clamped,
            "Orchestral_Drums": True,
            "Onsets": 0,
            "Drums_RMS": drums_rms,
            "Drums_P95_5s": p95_5s_rms,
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

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)
    global_bpm_est = (
        float(60.0 / max(float(np.median(np.diff(beat_times))), 1e-3))
        if len(beat_times) >= 2
        else 120.0
    )

    y_low = filter_drum_band(y_orch, sr, "bandpass", [38.0, 200.0])
    y_timp_swell = filter_drum_band(y_orch, sr, "bandpass", [65.0, 180.0])
    y_mid = filter_drum_band(y_orch, sr, "bandpass", [190.0, 2800.0])
    y_hi = filter_drum_band(y_orch, sr, "bandpass", [2400.0, min(14000.0, 0.48 * sr)])

    rms_low = librosa.feature.rms(y=y_low, hop_length=HOP_LENGTH)[0]
    rms_swell = librosa.feature.rms(y=y_timp_swell, hop_length=HOP_LENGTH)[0]
    rms_mid = librosa.feature.rms(y=y_mid, hop_length=HOP_LENGTH)[0]
    rms_hi = librosa.feature.rms(y=y_hi, hop_length=HOP_LENGTH)[0]
    rms_full = librosa.feature.rms(y=y_orch, hop_length=HOP_LENGTH)[0]

    def _band_floor(r: np.ndarray, mult: float = 0.25) -> float:
        pos = r[r > 1e-5]
        return float(np.percentile(pos, 15)) * mult if pos.size > 0 else 0.0

    # Sensitivity scale for dial=6+ unlocks quiet orchestral brushes and crescendos cleanly
    sens_scale = 0.78 if d_dial_clamped >= 6 else 1.0
    fl_full = max(_band_floor(rms_full, 0.25), 0.0012 * sens_scale)
    fl_low = max(_band_floor(rms_low, 0.22), 0.0012 * sens_scale)
    fl_mid = max(_band_floor(rms_mid, 0.22), 0.0010 * sens_scale)
    fl_hi = max(_band_floor(rms_hi, 0.22), 0.0008 * sens_scale)

    def _snap_16th(t_sec: float) -> int:
        raw_t = float(np.interp(t_sec, beat_times, beat_ticks))
        return int(round(raw_t / GRID_16TH) * GRID_16TH)

    # Detect multi-band orchestral onset candidates
    low_t = librosa.onset.onset_detect(y=y_low, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.22 * sens_scale, wait=3)
    mid_t = librosa.onset.onset_detect(y=y_mid, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.20 * sens_scale, wait=3)
    hi_t = librosa.onset.onset_detect(y=y_hi, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.18 * sens_scale, wait=3)

    # Identify Timpani Swells/Rolls: continuous 65-180 Hz RMS rise over >= 350 ms with >= 6 NPS low micro-onsets
    frame_sec = HOP_LENGTH / float(sr)
    min_swell_frames = max(6, int(round(0.350 / frame_sec)))
    smooth_w = max(3, int(round(0.080 / frame_sec)))
    swell_env = np.convolve(rms_swell, np.ones(smooth_w, dtype=np.float64) / float(smooth_w), mode="same") if rms_swell.size else rms_swell
    d_swell = np.gradient(swell_env) if swell_env.size > 2 else np.zeros_like(swell_env)
    low_t_list = sorted(float(t) for t in low_t if t >= FIRST_GEM_MIN_SEC)

    swell_ranges_sec: list[tuple[float, float]] = []
    idx_s = 0
    while idx_s < len(d_swell):
        if swell_env[idx_s] >= max(fl_low * 1.4, 0.003) and d_swell[idx_s] > 0.0:
            j_s = idx_s + 1
            while j_s < len(d_swell) and (d_swell[j_s] >= -1e-5 or swell_env[j_s] >= swell_env[j_s - 1] * 0.985):
                j_s += 1
            t0_sw = float(idx_s) * frame_sec
            t1_sw = float(j_s) * frame_sec
            dur_sw = t1_sw - t0_sw
            if dur_sw >= 0.350 and t0_sw >= FIRST_GEM_MIN_SEC:
                n_micro = sum(1 for lt in low_t_list if t0_sw - 0.04 <= lt <= t1_sw + 0.04)
                nps_sw = float(n_micro) / max(dur_sw, 0.1)
                peak_ratio = float(np.max(swell_env[idx_s:j_s])) / max(float(swell_env[idx_s]), 1e-6)
                if nps_sw >= 6.0 and peak_ratio >= 1.35:
                    swell_ranges_sec.append((t0_sw, t1_sw))
            idx_s = j_s + 1
        else:
            idx_s += 1

    def _in_swell(t_sec_q: float) -> bool:
        return any((s0 - 0.03) <= t_sec_q <= (s1 + 0.03) for s0, s1 in swell_ranges_sec)

    bar_t_orch = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    min_first_gem_tick_o = (
        int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
        if len(beat_times) >= 2 and float(beat_times[-1]) > HARD_MIN_FIRST_GEM_SEC
        else 0
    )

    # Pre-scan mid-band candidates for Beat 2 / Beat 4 snare backbeats per measure
    snare_backbeat_bars: set[int] = set()
    for ts in mid_t:
        ts_f = float(ts)
        if not is_onset_audible(ts_f, sr, mix_rms, mix_floor, rms_mid, fl_mid):
            continue
        qt = _snap_16th(ts_f)
        in_bar = qt % bar_t_orch
        if in_bar in (TICKS_PER_BEAT, 3 * TICKS_PER_BEAT):
            s0 = max(0, int(round(ts_f * sr)))
            s1 = min(len(y_orch), s0 + int(round(0.08 * sr)))
            if s1 - s0 >= 32:
                seg_b = y_orch[s0:s1]
                # Count as snare backbeat when 180-2500 Hz mid RMS meaningfully supports a snare/rim/whip
                mid_seg_r = float(np.sqrt(np.mean(y_mid[s0:s1] ** 2)))
                hi_seg_r = float(np.sqrt(np.mean(y_hi[s0:s1] ** 2)))
                if mid_seg_r >= 0.35 * max(hi_seg_r, 1e-6):
                    snare_backbeat_bars.add(qt // bar_t_orch)

    # Collect per-(tick, band_role) onset times to classify independently while avoiding duplicate triggers
    events_to_classify: list[tuple[int, float, str, float]] = []
    seen_band_tick: set[tuple[int, str]] = set()
    for role_nm, cand_arr, band_r, band_fl in (
        ("low", low_t, rms_low, fl_low),
        ("mid", mid_t, rms_mid, fl_mid),
        ("hi", hi_t, rms_hi, fl_hi),
    ):
        for t_raw in cand_arr:
            t_f = float(t_raw)
            if _in_swell(t_f):
                continue
            if not is_onset_audible(t_f, sr, mix_rms, mix_floor, rms_full, fl_full):
                if not is_onset_audible(t_f, sr, mix_rms, mix_floor, band_r, band_fl):
                    continue
            qt = _snap_16th(t_f)
            if qt < min_first_gem_tick_o or qt >= max_tick:
                continue
            key = (qt, role_nm)
            if key not in seen_band_tick:
                seen_band_tick.add(key)
                events_to_classify.append((qt, t_f, role_nm, float(np.max(band_r[max(0, min(len(band_r)-1, int(t_f / frame_sec))):min(len(band_r), int(t_f / frame_sec)+3)]))))

    events_to_classify.sort(key=lambda x: (x[0], 0 if x[2] == "low" else (1 if x[2] == "mid" else 2)))

    cls_state: dict = {
        "pure_sleigh_ostinato": len(snare_backbeat_bars) == 0,
    }
    prev_t_by_role: dict[str, float] = {}
    hits_by_tick: dict[int, list[dict]] = {}
    win_samples = int(round(0.180 * sr))

    for qt, t_f, role_nm, _ in events_to_classify:
        s0 = max(0, int(round(t_f * sr)))
        s1 = min(len(y_orch), s0 + win_samples)
        if (s1 - s0) < 64:
            continue
        # Classify primarily on the isolated stem/foldin window; when low+mid coincide identically cleanly use y_orch
        seg = y_orch[s0:s1]
        if role_nm == "low" and any(r == "hi" and t0 == qt for t0, _, r, _ in events_to_classify):
            seg = y_low[s0:s1]
        elif role_nm == "hi" and any(r == "low" and t0 == qt for t0, _, r, _ in events_to_classify):
            seg = y_hi[s0:s1]
        ioi_s = (t_f - prev_t_by_role[role_nm]) if role_nm in prev_t_by_role else None
        prev_t_by_role[role_nm] = t_f
        bar_idx = qt // bar_t_orch
        res = classify_orchestral_hit(
            seg,
            sr=sr,
            state=cls_state,
            onset_sec=t_f,
            ioi_sec=ioi_s,
            has_snare_backbeat=(bar_idx in snare_backbeat_bars),
        )
        if not res.get("dropped", False) and res.get("pitch") is not None:
            hits_by_tick.setdefault(qt, []).append(res)

    # Inject Timpani Swell/Roll 8th-note alternating Blue/Green Tom hits + Swell Lanes (127)
    swell_lane_events: list[NoteEvent] = []
    for s0_sec, s1_sec in swell_ranges_sec:
        tk0 = max(int(_snap_16th(s0_sec) // GRID_8TH * GRID_8TH), int(round(float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks)))))
        tk1 = min(max_tick, int(round(float(np.interp(s1_sec, beat_times, beat_ticks)) / GRID_8TH) * GRID_8TH))
        if (tk1 - tk0) < GRID_8TH:
            continue
        sw_ticks = list(range(tk0, tk1 + 1, GRID_8TH))
        if len(sw_ticks) < 3:
            continue
        for idx_sw, sw_t in enumerate(sw_ticks[:-1]):
            alt_b = (idx_sw % 2) == 0
            hits_by_tick[sw_t] = [{
                "pitch": 99 if alt_b else 100,
                "tom_marker": 111 if alt_b else 112,
                "is_cymbal": False,
                "is_swell": True,
                "kind": "timpani_swell_tom",
                "dropped": False,
                "rms": 0.1,
            }]
        # Release downbeat at sw_ticks[-1] (or following downbeat within 1 beat): resolve to Kick + Green Crash if hi peak lands
        rel_t = sw_ticks[-1]
        rel_sec = float(np.interp(rel_t, beat_ticks, beat_times))
        rel_f = max(0, min(len(rms_hi) - 1, int(round(rel_sec / frame_sec))))
        rel_hi = float(np.max(rms_hi[max(0, rel_f - 2) : min(len(rms_hi), rel_f + 4)])) if rms_hi.size else 0.0
        if rel_hi >= max(fl_hi * 2.0, 0.006):
            hits_by_tick[rel_t] = [
                {"pitch": 96, "tom_marker": None, "is_cymbal": False, "kind": "timpani_release_kick", "dropped": False, "rms": 0.2},
                {"pitch": 100, "tom_marker": None, "is_cymbal": True, "kind": "timpani_release_crash", "dropped": False, "rms": 0.2},
            ]
        lane_end = min(max_tick, sw_ticks[-2] + 15)
        if lane_end - tk0 >= 60:
            swell_lane_events.append(
                NoteEvent(t=tk0, n=PITCH_ROLL_2LANE, L=lane_end - tk0, v=VEL_ROLL_LANE, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL)
            )

    guarded_by_tick = enforce_ded80_orchestral_guardrails(hits_by_tick, beat_times=beat_times, beat_ticks=beat_ticks)

    raw_kick_ticks = sorted(qt for qt, hs in guarded_by_tick.items() if any(int(h["pitch"]) == 96 for h in hs))
    tom_assignments_raw = {}
    for qt, hs in guarded_by_tick.items():
        for h in hs:
            tm = h.get("tom_marker")
            if tm is not None:
                lbl = "Tom_Y" if tm == 110 else ("Tom_B" if tm == 111 else "Tom_G")
                tom_assignments_raw[qt] = (Pitch(int(h["pitch"])), Pitch(int(tm)), lbl)
    filtered_kick_ticks, fatigue_dropped = pace_single_pedal_kicks(
        raw_kick_ticks,
        tom_tick_set=set(tom_assignments_raw.keys()),
        global_bpm=global_bpm_est,
        drums_dial=d_dial_clamped,
        ticks_per_measure=bar_t_orch,
    )
    kept_kick_set = set(filtered_kick_ticks)

    seen_pairs: set[tuple[int, int]] = set()
    expert_note_events: list[NoteEvent] = []
    tom_counts = {"Tom_Y": 0, "Tom_B": 0, "Tom_G": 0}
    snare_ticks: list[int] = []
    hihat_ticks: list[int] = []
    ride_ticks: list[int] = []
    crash_ticks: list[int] = []

    def _emit_orch(tick_val: int, pitch_v: int, vel: int = NOTE_VELOCITY):
        key = (int(tick_val), int(pitch_v))
        if key not in seen_pairs:
            seen_pairs.add(key)
            expert_note_events.append(
                NoteEvent(
                    t=int(tick_val),
                    n=Pitch(int(pitch_v)),
                    L=TAP_GATE_TICKS,
                    v=int(max(41, min(127, vel))),
                    tk=DRUMS_TRACK,
                    ch=DRUMS_CHANNEL,
                )
            )

    orch_double_crash_ticks: set[int] = set()
    for qt in sorted(guarded_by_tick.keys()):
        hs_q = guarded_by_tick[qt]
        cym_ps = {int(h["pitch"]) for h in hs_q if h.get("tom_marker") is None and int(h["pitch"]) in (98, 99, 100)}
        if 98 in cym_ps and 100 in cym_ps:
            orch_double_crash_ticks.add(int(qt))
        for h in hs_q:
            p = int(h["pitch"])
            tm = h.get("tom_marker")
            if p == 96 or tm is not None:
                continue
            if p == 97:
                snare_ticks.append(qt)
            elif p == 98:
                hihat_ticks.append(qt)
            elif p == 99:
                ride_ticks.append(qt)
            elif p == 100:
                crash_ticks.append(qt)

    (
        snare_ticks,
        hihat_ticks,
        ride_ticks,
        crash_ticks,
        tom_assignments_raw,
        _,
    ) = apply_expert_drum_playability_vetoes(
        snare_ticks=snare_ticks,
        hihat_ticks=hihat_ticks,
        ride_ticks=ride_ticks,
        crash_ticks=crash_ticks,
        tom_assignments=tom_assignments_raw,
        global_bpm=global_bpm_est,
        ticks_per_measure=bar_t_orch,
    )
    # Restore intentional orchestral double-crash Y+G (98+100) hits when no 3rd hand is active
    snare_set_o = set(snare_ticks)
    ride_set_o = set(ride_ticks)
    hihat_set_o = set(hihat_ticks)
    crash_set_o = set(crash_ticks)
    for dc_t in sorted(orch_double_crash_ticks):
        if dc_t in crash_set_o and dc_t not in snare_set_o and dc_t not in ride_set_o and dc_t not in tom_assignments_raw:
            hihat_set_o.add(dc_t)
    hihat_ticks = sorted(hihat_set_o)

    for kt in filtered_kick_ticks:
        _emit_orch(kt, 96, NOTE_VELOCITY)
    for st in snare_ticks:
        _emit_orch(st, 97, NOTE_VELOCITY)
    for ht in hihat_ticks:
        _emit_orch(ht, 98, NOTE_VELOCITY)
    for rt in ride_ticks:
        _emit_orch(rt, 99, NOTE_VELOCITY)
    for ct in crash_ticks:
        _emit_orch(ct, 100, VEL_ACCENT)
    for tt, (gem_p, marker_p, lbl) in sorted(tom_assignments_raw.items()):
        _emit_orch(tt, int(gem_p), NOTE_VELOCITY)
        _emit_orch(tt, int(marker_p), NOTE_VELOCITY)
        tom_counts[lbl] += 1

    roll_126 = generate_drum_roll_lanes(expert_note_events, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL)
    roll_events = roll_126 + swell_lane_events
    expert_note_events = enforce_drum_roll_lane_subdivision_cap(expert_note_events, roll_events)
    drum_polish_log = {
        "instrument": "DRUMS",
        "locked_windows_count": 0,
        "snapped_notes_count": 0,
        "riffs_locked": 0,
        "notes_snapped": 0,
        "smoothed_notes_count": 0,
        "stutters_smoothed": 0,
        "details": [],
    }
    if auto_polish and expert_note_events:
        prot_r = [(int(r.t), int(r.t + r.L)) for r in roll_events]
        expert_note_events, sm_log = smooth_biomechanical_micro_stutters(
            expert_note_events,
            tempo_map_or_bpm=make_track0_tick_to_bpm_fn(beat_times, global_bpm_est),
            instrument="DRUMS",
            protected_ranges=prot_r,
        )
        drum_polish_log["smoothed_notes_count"] = int(sm_log.get("smoothed_notes_count", 0))
        drum_polish_log["stutters_smoothed"] = int(sm_log.get("smoothed_notes_count", 0))
        drum_polish_log["details"] = list(sm_log.get("details", []))

    avatar_anim_events = generate_drum_avatar_animations(expert_note_events, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL)
    expert_note_events, disco_mix_events, _ = apply_disco_flip_to_expert_drums(
        expert_note_events, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL, ticks_per_measure=bar_t_orch, max_tick=max_tick
    )
    if disco_mix_events:
        roll_126 = generate_drum_roll_lanes(expert_note_events, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL)
        roll_events = roll_126 + swell_lane_events
    reduced_drum_events, diff_counts = reduce_drum_difficulties(
        expert_note_events + disco_mix_events,
        tk=DRUMS_TRACK,
        ch=DRUMS_CHANNEL,
        global_bpm=global_bpm_est,
        dial=d_dial_clamped,
        tick_to_bpm_fn=make_track0_tick_to_bpm_fn(beat_times, global_bpm_est),
        ticks_per_measure=bar_t_orch,
    )

    all_playable_ticks = sorted({int(ev.t) for ev in expert_note_events if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100})
    od_events, od_count = generate_overdrive_phrases(
        all_playable_ticks, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL, ticks_per_measure=bar_t_orch
    )
    mix_text_events = build_drum_mix_text_events(tk=DRUMS_TRACK, ch=DRUMS_CHANNEL)
    if any(int(m.t) == 360 for m in disco_mix_events):
        mix_text_events = [m for m in mix_text_events if int(m.t) != 360]
    mix_text_events.extend(disco_mix_events)
    if d_dial_clamped != DEFAULT_INSTRUMENT_DIAL:
        mix_text_events.append(MetaEvent(0, M_TEXT, f"drums_dial={d_dial_clamped}", tk=DRUMS_TRACK))

    all_events = (
        mix_text_events
        + avatar_anim_events
        + expert_note_events
        + reduced_drum_events
        + od_events
        + roll_events
    )
    all_events.sort(
        key=lambda ev: (int(ev.t), 0 if isinstance(ev, MetaEvent) else 1, int(getattr(ev, "n", 0)))
    )
    drums_track = EventList(all_events, duration=max_tick)

    final_exp_gems = [ev for ev in expert_note_events if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100]
    final_exp_onsets = sorted({int(ev.t) for ev in final_exp_gems})
    gem_counts = {
        "Drum_Engine_Version": DRUM_ENGINE_VERSION,
        "Drum_Transcriber": "orchestral_dsp",
        "Drum_Dial": d_dial_clamped,
        "Auto_Polished": bool(auto_polish),
        "Orchestral_Drums": True,
        "Onsets": len(final_exp_onsets),
        "Drums_RMS": drums_rms,
        "Drums_P95_5s": p95_5s_rms,
        "Kick": sum(1 for ev in final_exp_gems if int(ev.n) == 96),
        "Kick_Fatigue_Dropped": fatigue_dropped,
        "Snare": len(snare_ticks),
        "Snare_Ghost_Dropped": 0,
        "Hi-Hat": len(hihat_ticks),
        "HiHat_Y": len(hihat_ticks),
        "Ride": len(ride_ticks),
        "Ride_B": len(ride_ticks),
        "Crash": len(crash_ticks),
        "Crash_G": len(crash_ticks),
        "Snare_Wire_Debleed_Dropped": 0,
        "Toms_Total": sum(tom_counts.values()),
        "Tom_Y": tom_counts["Tom_Y"],
        "Tom_B": tom_counts["Tom_B"],
        "Tom_G": tom_counts["Tom_G"],
        "Overdrive_Phrases": od_count,
        "Roll_Lanes": len(roll_events),
        "Veto_Stats": {},
        "Playable_Gems": len(final_exp_gems),
        "Kick_Ticks": sorted({int(ev.t) for ev in final_exp_gems if int(ev.n) == 96}),
        "Kick_Ticks_2X": [int(t) for t in raw_kick_ticks],
        "Difficulties": diff_counts,
        "Polish_Summary": drum_polish_log,
    }
    return drums_track, gem_counts


def detect_multiband_drums(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    ai_mode: bool = False,
    stem_dir: str | None = None,
    drums_midi: str | None = None,
    auto_run_drumscript: bool = True,
    drums_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    orchestral_drums: bool = False,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    group_play_drums: bool = False,
):
    """
    Stage 2 Drum Compiler (v5.5.5):
      - Automatically discovers or executes `DrumScript` (`<stem_dir>/_drumscript_drums.mid`) when available
        and compiles via `build_hybrid_drums_from_midi` (DrumScript MIDI + DSP Audio Gate + RBN/C3 Rules).
      - When `orchestral_drums=True`, routes via `_detect_orchestral_drums` (DED-80 orchestral engine).
      - When `group_play_drums=True`, applies Group-Play Percussion Assist & Pro-Drums Groove Smoothing
        across drum-silent orchestral/ballad stretches before RBN E/M/H/X reduction.
      - Falls back seamlessly to pure-DSP 5-band sub-band onset detection when `DrumScript` is unavailable
        or `drums_rms < 0.0035`.
    """
    if group_play_drums:
        from ensemble_routing.drum_assist import apply_group_play_drum_assist, classify_drum_activity

        d_cls = classify_drum_activity(y, sr=sr)
        eff_mode = str(d_cls["drum_mode"])
        eff_orch = bool(orchestral_drums or d_cls["use_orchestral_drums"])
        has_explicit_drum_midi = bool(drums_midi and os.path.isfile(str(drums_midi)))
        if eff_mode == "ballad_assist" and not has_explicit_drum_midi:
            base_trk = EventList([], duration=int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0)
            base_counts: dict = {
                "Kick_Fatigue_Dropped": 0,
                "Snare_Ghost_Dropped": 0,
                "Kick_Ticks": [],
                "Kick_Ticks_2X": [],
            }
        else:
            base_trk, base_counts = detect_multiband_drums(
                y=y,
                sr=sr,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                mix_wav=mix_wav,
                ai_mode=ai_mode,
                stem_dir=stem_dir,
                drums_midi=drums_midi,
                auto_run_drumscript=auto_run_drumscript,
                drums_dial=drums_dial,
                auto_polish=auto_polish,
                orchestral_drums=eff_orch,
                ticks_per_measure=ticks_per_measure,
                group_play_drums=False,
            )

        max_tick_gp = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
        global_bpm_gp = (
            float(np.median(60.0 / np.maximum(np.diff(beat_times), 1e-4)))
            if len(beat_times) >= 2
            else 120.0
        )
        tick_to_bpm_gp = make_track0_tick_to_bpm_fn(beat_times, global_bpm_gp)
        # Unflip any existing `[mix 3 drums0d]` disco spans on `base_trk` before Group-Play Assist
        # so Red Snare (97) and Yellow Hi-Hat (98) are never double-flipped!
        base_disco_meta = [
            ev
            for ev in base_trk
            if isinstance(ev, MetaEvent)
            and int(ev.t) >= 360
            and str(getattr(ev, "value", "")).strip() in ("[mix 3 drums0d]", "[mix 3 drums0]")
            and not (int(ev.t) == 360 and str(getattr(ev, "value", "")).strip() == "[mix 3 drums0]")
        ]
        base_core_notes = [
            ev
            for ev in base_trk
            if isinstance(ev, NoteEvent) and (96 <= int(ev.n) <= 100 or int(ev.n) in (110, 111, 112))
        ]
        if base_disco_meta and base_core_notes:
            base_core_notes = _unflip_disco_expert_drums(
                base_core_notes, base_disco_meta, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
            )
        other_special_evs = [
            ev for ev in base_trk if isinstance(ev, NoteEvent) and int(ev.n) in (103, 126, 127)
        ]
        prot_rolls = [
            (int(r.t), int(r.t + r.L)) for r in other_special_evs if int(r.n) in (126, 127)
        ]
        bass_p = os.path.join(stem_dir, "bass.wav") if (stem_dir and os.path.isdir(stem_dir)) else None
        pp_p = None
        if stem_dir and os.path.isdir(stem_dir):
            for pp_cand in ("_pitched_perc.wav", "pitched_perc.wav"):
                cand_full = os.path.join(stem_dir, pp_cand)
                if os.path.isfile(cand_full):
                    pp_p = cand_full
                    break

        expert_core, gp_diag = apply_group_play_drum_assist(
            expert_events=base_core_notes,
            y_drums=y,
            sr_drums=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm_gp,
            tick_to_bpm_fn=tick_to_bpm_gp,
            bar_ticks=int(ticks_per_measure),
            mix_wav=str(mix_wav or ""),
            bass_wav=bass_p,
            pitched_perc_wav=pp_p,
            drum_mode=("full_kit_adtof" if (eff_mode == "ballad_assist" and has_explicit_drum_midi) else eff_mode),
            use_orchestral_drums=eff_orch,
            roll_spans=prot_rolls,
            tk=DRUMS_TRACK,
            ch=DRUMS_CHANNEL,
        )
        expert_core, sm_log = smooth_biomechanical_micro_stutters(
            expert_core,
            tempo_map_or_bpm=tick_to_bpm_gp,
            instrument="DRUMS",
            protected_ranges=prot_rolls,
        )
        eff_dial_gp = clamp_instrument_dial(drums_dial)
        avatar_evs = generate_drum_avatar_animations(expert_core, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL)
        expert_core, disco_mix_gp, _ = apply_disco_flip_to_expert_drums(
            expert_core, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL, ticks_per_measure=int(ticks_per_measure), max_tick=max_tick_gp
        )
        roll_evs = generate_drum_roll_lanes(
            expert_core, max_tick=max_tick_gp, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
        )
        keep_special = [ev for ev in other_special_evs if int(ev.n) in (103, 127)]
        reduced_evs, diff_counts = reduce_drum_difficulties(
            expert_core + disco_mix_gp,
            tk=DRUMS_TRACK,
            ch=DRUMS_CHANNEL,
            global_bpm=global_bpm_gp,
            dial=eff_dial_gp,
            tick_to_bpm_fn=tick_to_bpm_gp,
            ticks_per_measure=int(ticks_per_measure),
        )
        all_playable_ticks_gp = sorted({int(e.t) for e in expert_core if isinstance(e, NoteEvent) and 96 <= int(e.n) <= 100})
        od_evs, od_cnt_gp = generate_overdrive_phrases(
            all_playable_ticks_gp,
            max_tick=max_tick_gp,
            tk=DRUMS_TRACK,
            ch=DRUMS_CHANNEL,
            ticks_per_measure=int(ticks_per_measure),
        )
        header_evs = build_drum_mix_text_events(tk=DRUMS_TRACK, ch=DRUMS_CHANNEL)
        if any(int(m.t) == 360 for m in disco_mix_gp):
            header_evs = [m for m in header_evs if int(m.t) != 360]
        header_evs.extend(disco_mix_gp)
        if eff_dial_gp != DEFAULT_INSTRUMENT_DIAL:
            header_evs.append(MetaEvent(0, M_TEXT, f"drums_dial={eff_dial_gp}", tk=DRUMS_TRACK))
        all_evs_gp = header_evs + keep_special + roll_evs + od_evs + avatar_evs + expert_core + reduced_evs
        all_evs_gp.sort(
            key=lambda ev: (int(ev.t), 0 if isinstance(ev, MetaEvent) else 1, int(getattr(ev, "n", 0)))
        )
        final_trk_gp = EventList(all_evs_gp, duration=max_tick_gp)

        final_toms = {(int(e.t), int(e.n) - 12) for e in expert_core if int(e.n) in (110, 111, 112)}
        kick_ticks_gp = sorted({int(e.t) for e in expert_core if int(e.n) == 96})
        snare_gp = sum(1 for e in expert_core if int(e.n) == 97)
        hh_gp = sum(1 for e in expert_core if int(e.n) == 98 and (int(e.t), 98) not in final_toms)
        ride_gp = sum(1 for e in expert_core if int(e.n) == 99 and (int(e.t), 99) not in final_toms)
        crash_gp = sum(1 for e in expert_core if int(e.n) == 100 and (int(e.t), 100) not in final_toms)
        ty_gp = sum(1 for e in expert_core if int(e.n) == 98 and (int(e.t), 98) in final_toms)
        tb_gp = sum(1 for e in expert_core if int(e.n) == 99 and (int(e.t), 99) in final_toms)
        tg_gp = sum(1 for e in expert_core if int(e.n) == 100 and (int(e.t), 100) in final_toms)
        playable_gp = [e for e in expert_core if 96 <= int(e.n) <= 100]
        print(
            f"  [GroupPlayDrums] mode={gp_diag.get('drum_mode')} | base={gp_diag.get('base_gems')} -> "
            f"final={len(playable_gp)} gems (assist_bars={gp_diag.get('assist_bars')}/{gp_diag.get('total_bars')}, "
            f"jitter_smoothed={gp_diag.get('jitter_bars_smoothed')}, whips_fixed={gp_diag.get('whips_fixed')}, "
            f"exits_fixed={gp_diag.get('fill_exits_fixed')})",
            flush=True,
        )
        return final_trk_gp, {
            "Drum_Engine_Version": DRUM_ENGINE_VERSION,
            "Beat_Grid_Version": BEAT_GRID_VERSION,
            "Drum_Dial": eff_dial_gp,
            "Orchestral_Drums": bool(orchestral_drums),
            "Group_Play_Drums": True,
            "Group_Play_Diag": gp_diag,
            "Auto_Polished": True,
            "Polish_Summary": {
                "instrument": "DRUMS",
                "locked_windows_count": 0,
                "snapped_notes_count": 0,
                "riffs_locked": 0,
                "notes_snapped": 0,
                "smoothed_notes_count": int(sm_log.get("smoothed_notes_count", 0)),
                "stutters_smoothed": int(sm_log.get("smoothed_notes_count", 0)),
                "details": list(sm_log.get("details", [])),
            },
            "Onsets": len({int(e.t) for e in playable_gp}),
            "Playable_Gems": len(playable_gp),
            "Drums_RMS": float(np.sqrt(np.mean(y ** 2))) if y.size > 0 else 0.0,
            "Kick": len(kick_ticks_gp),
            "Kick_Fatigue_Dropped": int(base_counts.get("Kick_Fatigue_Dropped", 0)),
            "Snare": snare_gp,
            "Snare_Ghost_Dropped": int(base_counts.get("Snare_Ghost_Dropped", 0)),
            "Hi-Hat": hh_gp,
            "HiHat_Y": hh_gp,
            "Ride": ride_gp,
            "Ride_B": ride_gp,
            "Crash": crash_gp,
            "Crash_G": crash_gp,
            "Toms_Total": ty_gp + tb_gp + tg_gp,
            "Tom_Y": ty_gp,
            "Tom_B": tb_gp,
            "Tom_G": tg_gp,
            "Overdrive_Phrases": int(od_cnt_gp),
            "Kick_Ticks": kick_ticks_gp,
            "Kick_Ticks_2X": sorted(
                (
                    set(int(k_x) for k_x in (base_counts.get("Kick_Ticks_2X") or []))
                    - set(int(k_1) for k_1 in (base_counts.get("Kick_Ticks") or []))
                )
                | set(kick_ticks_gp)
            ),
            "Difficulties": diff_counts,
        }

    if orchestral_drums:
        return _detect_orchestral_drums(
            y=y,
            sr=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            mix_wav=mix_wav,
            stem_dir=stem_dir,
            drums_dial=drums_dial,
            auto_polish=auto_polish,
            ticks_per_measure=ticks_per_measure,
        )
    d_dial_clamped = clamp_instrument_dial(drums_dial)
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
            "Drum_Dial": d_dial_clamped,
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

    eff_stem_dir = stem_dir
    if (
        eff_stem_dir is None
        and mix_wav
        and os.path.isfile(mix_wav)
        and os.path.abspath(mix_wav) != os.path.abspath(DEFAULT_MIX_WAV)
    ):
        cand_sdir = os.path.dirname(os.path.abspath(mix_wav))
        if os.path.isfile(os.path.join(cand_sdir, "drums.wav")):
            eff_stem_dir = cand_sdir

    if drums_midi and os.path.isfile(drums_midi):
        is_adtof = "_adtof_" in os.path.basename(drums_midi).lower()
        pad_sec_val = None
        if eff_stem_dir:
            pad_p = os.path.join(eff_stem_dir, ".lead_in_pad_sec")
            if os.path.isfile(pad_p):
                try:
                    with open(pad_p, "r", encoding="utf-8") as pf:
                        pad_sec_val = float(pf.read().strip())
                except Exception:
                    pad_sec_val = 0.0
        return build_hybrid_drums_from_midi(
            midi_path=drums_midi,
            y=y,
            sr=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            mix_wav=mix_wav,
            lead_in_pad_sec=pad_sec_val,
            ai_mode=ai_mode,
            drums_dial=d_dial_clamped,
            auto_polish=auto_polish,
            ticks_per_measure=ticks_per_measure,
            is_neural_tom_midi=is_adtof,
        )

    if eff_stem_dir and os.path.isdir(eff_stem_dir):
        ds_dwav = os.path.join(eff_stem_dir, "drums.wav")
        adtof_mid = load_or_run_adtof_midi(
            drums_wav=ds_dwav,
            stem_dir=eff_stem_dir,
            run_if_missing=auto_run_drumscript,
        )
        if adtof_mid and os.path.isfile(adtof_mid):
            adtof_pad_val = None
            pad_p_ad = os.path.join(eff_stem_dir, ".lead_in_pad_sec")
            if os.path.isfile(pad_p_ad):
                try:
                    with open(pad_p_ad, "r", encoding="utf-8") as pf:
                        adtof_pad_val = float(pf.read().strip())
                except Exception:
                    adtof_pad_val = 0.0
            return build_hybrid_drums_from_midi(
                midi_path=adtof_mid,
                y=y,
                sr=sr,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                mix_wav=mix_wav,
                lead_in_pad_sec=adtof_pad_val,
                ai_mode=ai_mode,
                drums_dial=d_dial_clamped,
                auto_polish=auto_polish,
                ticks_per_measure=ticks_per_measure,
                is_neural_tom_midi=True,
            )

        ds_midi_path = load_or_run_drumscript_midi(
            drums_wav=ds_dwav,
            stem_dir=eff_stem_dir,
            explicit_midi_path=None,
            run_if_missing=auto_run_drumscript,
        )
        if ds_midi_path and os.path.isfile(ds_midi_path):
            pad_sec_val = None
            pad_p = os.path.join(eff_stem_dir, ".lead_in_pad_sec")
            if os.path.isfile(pad_p):
                try:
                    with open(pad_p, "r", encoding="utf-8") as pf:
                        pad_sec_val = float(pf.read().strip())
                except Exception:
                    pad_sec_val = 0.0
            return build_hybrid_drums_from_midi(
                midi_path=ds_midi_path,
                y=y,
                sr=sr,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                mix_wav=mix_wav,
                lead_in_pad_sec=pad_sec_val,
                ai_mode=ai_mode,
                drums_dial=d_dial_clamped,
                auto_polish=auto_polish,
                ticks_per_measure=ticks_per_measure,
                is_neural_tom_midi=False,
            )

    global_bpm_est = (
        float(60.0 / max(float(np.median(np.diff(beat_times))), 1e-3))
        if len(beat_times) >= 2
        else 120.0
    )

    y_kick = filter_drum_band(y, sr, "lowpass", 120.0)
    y_snare = filter_drum_band(y, sr, "bandpass", [180.0, 2500.0])
    y_snare_crack = filter_drum_band(y, sr, "bandpass", [600.0, 2500.0])
    y_tom = filter_drum_band(y, sr, "bandpass", [110.0, 600.0])
    y_ride = filter_drum_band(y, sr, "bandpass", [2400.0, 4800.0])
    y_hat = filter_drum_band(y, sr, "bandpass", [5500.0, 12000.0])
    y_cym = (0.45 * y_ride + y_hat).astype(np.float32)

    rms_kick = librosa.feature.rms(y=y_kick, hop_length=HOP_LENGTH)[0]
    rms_snare = librosa.feature.rms(y=y_snare, hop_length=HOP_LENGTH)[0]
    rms_snare_crack = librosa.feature.rms(y=y_snare_crack, hop_length=HOP_LENGTH)[0]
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

    bar_t_dsp = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    min_first_gem_tick = (
        int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
        if len(beat_times) >= 2 and float(beat_times[-1]) > HARD_MIN_FIRST_GEM_SEC
        else 0
    )

    def _valid_q_tick(qt: int) -> bool:
        return qt >= min_first_gem_tick and (max_tick <= 0 or qt < max_tick)

    def snap_to_grid(times: np.ndarray) -> np.ndarray:
        raw_t = np.interp(times, beat_times, beat_ticks)
        return np.round(raw_t / GRID_16TH).astype(np.int64) * GRID_16TH

    # 1. KICK (< 120 Hz) — 100% detected kicks stored in raw_kick_ticks (Kick_Ticks_2X)
    kick_times = librosa.onset.onset_detect(
        y=y_kick, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.28, wait=4
    )
    kick_times = np.array(
        [t for t in kick_times if is_onset_audible(float(t), sr, mix_rms, mix_floor, rms_kick, floor_kick)]
    )
    raw_kick_ticks = (
        sorted(set(int(t) for t in snap_to_grid(kick_times) if _valid_q_tick(int(t))))
        if kick_times.size > 0
        else []
    )
    raw_kick_tick_set = set(raw_kick_ticks)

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
        if not _valid_q_tick(q_tick):
            continue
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
            if not _valid_q_tick(q_tick):
                continue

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

    kick_tick_set = raw_kick_tick_set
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
        e_sn_crack = float(np.max(rms_snare_crack[f0 : min(len(rms_snare_crack), f1)])) if len(rms_snare_crack) > 0 else 0.0
        e_cym = float(np.max(rms_cym[f0:f1])) if len(rms_cym) > 0 else 0.0
        e_hat = float(np.max(rms_hat_short[f0:f1])) if len(rms_hat_short) > 0 else 0.0
        flat_val = float(np.mean(flatness_snare[f0:f1])) if len(flatness_snare) > 0 else 0.0
        c_hz = float(np.mean(centroid_tom[f0:f1]))
        q_tick = int(round(float(np.interp(t_sec, beat_times, beat_ticks)) / GRID_16TH) * GRID_16TH)
        if not _valid_q_tick(q_tick):
            continue

        # Veto simultaneous Kick ONLY on low Floor Tom (< 175 Hz); allow Rack Toms (Yellow/Blue) over Kick!
        if q_tick in kick_tick_set and c_hz < 175.0:
            continue

        # Snare vs. Tom separation using non-overlapping 600-2500 Hz snare-crack band (`e_sn_crack`)
        if q_tick in strong_snare_ticks:
            if not (e_tom >= 1.45 * max(e_sn_crack, 1e-6) and e_hat < 0.38 * e_tom and flat_val < 0.13):
                continue

        norm_tom = e_tom / max(med_tom, 1e-8)
        norm_cym = e_cym / max(med_cym, 1e-8)

        if e_tom >= tom_prominence_thresh and norm_tom > 1.35 * norm_cym:
            tom_hits.append((q_tick, c_hz, e_tom))

    tom_by_tick = {}
    for q_tick, c_hz, e_tom in tom_hits:
        if q_tick not in tom_by_tick or e_tom > tom_by_tick[q_tick][1]:
            tom_by_tick[q_tick] = (c_hz, e_tom)

    tom_assignments = assign_pro_toms_locally(tom_by_tick, kick_tick_set, ticks_per_measure=bar_t_dsp)
    tom_tick_set = set(tom_assignments.keys())

    # 4. Context-Aware Snare Ghost-Note Filter + 3-Way Pro Cymbal Classification
    for tt in tom_tick_set:
        raw_snare_by_tick.pop(tt, None)

    snare_ticks, snare_ghost_dropped = filter_snare_ghost_notes(
        raw_snare_by_tick,
        tom_tick_set,
        ticks_per_measure=bar_t_dsp,
        drums_dial=d_dial_clamped,
    )
    kept_snare_by_tick = {t: raw_snare_by_tick[t] for t in snare_ticks if t in raw_snare_by_tick}

    cym_res = classify_3way_cymbals(
        cym_candidates,
        tom_tick_set=tom_tick_set,
        kick_tick_set=kick_tick_set,
        snare_by_tick=kept_snare_by_tick,
        ticks_per_measure=bar_t_dsp,
        drums_dial=d_dial_clamped,
    )
    hihat_ticks = [ht for ht in cym_res["hihat_ticks"] if ht not in cym_res["crash_ticks"]]
    ride_ticks = [
        rt for rt in cym_res["ride_ticks"] if rt not in cym_res["crash_ticks"] and rt not in set(hihat_ticks)
    ]
    crash_ticks = cym_res["crash_ticks"]
    wire_debleed_dropped = int(cym_res["wire_debleed_dropped"])

    # 4b. Apply Deterministic STRUM / RBN Playability Vetoes (including Post-Crash Reset, 16-Beat Un-Stacking & Ride-Context Tom Contrast)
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
        global_bpm=global_bpm_est,
        ticks_per_measure=bar_t_dsp,
    )
    tom_tick_set = set(tom_assignments.keys())

    # 4c. Tempo-Scaled Single-Pedal (1x) Kick Pacing & Fast Tom-Fill Kick Strip (100% preserved in Kick_Ticks_2X)
    filtered_kick_ticks, fatigue_dropped = pace_single_pedal_kicks(
        raw_kick_ticks,
        tom_tick_set=tom_tick_set,
        global_bpm=global_bpm_est,
        drums_dial=d_dial_clamped,
        ticks_per_measure=bar_t_dsp,
    )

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
        elif ((st % bar_t_dsp) in (TICKS_PER_BEAT, 3 * TICKS_PER_BEAT)) and (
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

    # 6. Roll Lanes (32nd-note subdivision cap), Avatar Animations, Disco Flip ([mix 3 drums0d]), & EMHX Reduction
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    roll_events = generate_drum_roll_lanes(
        expert_note_events, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
    )
    expert_note_events = enforce_drum_roll_lane_subdivision_cap(expert_note_events, roll_events)
    drum_polish_log = {
        "instrument": "DRUMS",
        "locked_windows_count": 0,
        "snapped_notes_count": 0,
        "riffs_locked": 0,
        "notes_snapped": 0,
        "smoothed_notes_count": 0,
        "stutters_smoothed": 0,
        "details": [],
    }
    if auto_polish and expert_note_events:
        prot_r = [(int(r.t), int(r.t + r.L)) for r in roll_events]
        expert_note_events, sm_log = smooth_biomechanical_micro_stutters(
            expert_note_events,
            tempo_map_or_bpm=make_track0_tick_to_bpm_fn(beat_times, global_bpm_est),
            instrument="DRUMS",
            protected_ranges=prot_r,
        )
        drum_polish_log["smoothed_notes_count"] = int(sm_log.get("smoothed_notes_count", 0))
        drum_polish_log["stutters_smoothed"] = int(sm_log.get("smoothed_notes_count", 0))
        drum_polish_log["details"] = list(sm_log.get("details", []))
    avatar_anim_events = generate_drum_avatar_animations(
        expert_note_events, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
    )
    expert_note_events, disco_mix_events, disco_flipped_bars = apply_disco_flip_to_expert_drums(
        expert_note_events, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL, ticks_per_measure=bar_t_dsp, max_tick=max_tick
    )
    if disco_mix_events:
        roll_events = generate_drum_roll_lanes(
            expert_note_events, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL
        )
    reduced_drum_events, diff_counts = reduce_drum_difficulties(
        expert_note_events + disco_mix_events,
        tk=DRUMS_TRACK,
        ch=DRUMS_CHANNEL,
        global_bpm=global_bpm_est,
        dial=d_dial_clamped,
        tick_to_bpm_fn=make_track0_tick_to_bpm_fn(beat_times, global_bpm_est),
        ticks_per_measure=bar_t_dsp,
    )

    # 7. Drum Overdrive Phrases (Pitch 116) & [mix 0..3 drums0] Headers
    all_playable_ticks = sorted(
        set(filtered_kick_ticks)
        | set(snare_ticks)
        | set(hihat_ticks)
        | set(ride_ticks)
        | set(crash_ticks)
        | tom_tick_set
    )
    od_events, od_count = generate_overdrive_phrases(
        all_playable_ticks, max_tick=max_tick, tk=DRUMS_TRACK, ch=DRUMS_CHANNEL, ticks_per_measure=bar_t_dsp
    )
    mix_text_events = build_drum_mix_text_events(tk=DRUMS_TRACK, ch=DRUMS_CHANNEL)
    if any(int(m.t) == 360 for m in disco_mix_events):
        mix_text_events = [m for m in mix_text_events if int(m.t) != 360]
    mix_text_events.extend(disco_mix_events)
    if d_dial_clamped != DEFAULT_INSTRUMENT_DIAL:
        mix_text_events.append(MetaEvent(0, M_TEXT, f"drums_dial={d_dial_clamped}", tk=DRUMS_TRACK))

    all_events = (
        mix_text_events
        + avatar_anim_events
        + expert_note_events
        + reduced_drum_events
        + od_events
        + roll_events
    )
    all_events.sort(
        key=lambda ev: (int(ev.t), 0 if isinstance(ev, MetaEvent) else 1, int(getattr(ev, "n", 0)))
    )
    drums_track = EventList(all_events, duration=max_tick)

    final_exp_gems = [ev for ev in expert_note_events if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100]
    final_exp_onsets = sorted({int(ev.t) for ev in final_exp_gems})
    exp_tom_by_t: dict[int, set[int]] = {}
    for ev in expert_note_events:
        if isinstance(ev, NoteEvent) and int(ev.n) in (110, 111, 112):
            exp_tom_by_t.setdefault(int(ev.t), set()).add(int(ev.n))
    disco_sp_dsp: list[tuple[int, int]] = []
    d_open_dsp: int | None = None
    for m_ev in sorted(disco_mix_events, key=lambda x: int(x.t)):
        m_txt = str(getattr(m_ev, "value", "")).strip().lower()
        if m_txt == "[mix 3 drums0d]":
            d_open_dsp = int(m_ev.t)
        elif m_txt == "[mix 3 drums0]" and d_open_dsp is not None:
            disco_sp_dsp.append((d_open_dsp, int(m_ev.t)))
            d_open_dsp = None
    cnt_sn_f = cnt_hh_f = cnt_rd_f = cnt_cr_f = cnt_ty_f = cnt_tb_f = cnt_tg_f = 0
    for ev in final_exp_gems:
        t_g, p_g = int(ev.t), int(ev.n)
        in_d = any(a <= t_g < b for a, b in disco_sp_dsp)
        tm_s = exp_tom_by_t.get(t_g, set())
        if p_g == 97:
            if in_d:
                cnt_hh_f += 1
            else:
                cnt_sn_f += 1
        elif p_g == 98:
            if in_d:
                cnt_sn_f += 1
            elif 110 in tm_s:
                cnt_ty_f += 1
            else:
                cnt_hh_f += 1
        elif p_g == 99:
            if 111 in tm_s:
                cnt_tb_f += 1
            else:
                cnt_rd_f += 1
        elif p_g == 100:
            if 112 in tm_s:
                cnt_tg_f += 1
            else:
                cnt_cr_f += 1
    gem_counts = {
        "Drum_Engine_Version": DRUM_ENGINE_VERSION,
        "Drum_Transcriber": "dsp",
        "Drum_Dial": d_dial_clamped,
        "Auto_Polished": bool(auto_polish),
        "Onsets": len(final_exp_onsets),
        "Drums_RMS": drums_rms,
        "Kick": sum(1 for ev in final_exp_gems if int(ev.n) == 96),
        "Kick_Fatigue_Dropped": fatigue_dropped,
        "Snare": cnt_sn_f,
        "Snare_Ghost_Dropped": snare_ghost_dropped,
        "Hi-Hat": cnt_hh_f,
        "HiHat_Y": cnt_hh_f,
        "Ride": cnt_rd_f,
        "Ride_B": cnt_rd_f,
        "Crash": cnt_cr_f,
        "Crash_G": cnt_cr_f,
        "Snare_Wire_Debleed_Dropped": wire_debleed_dropped,
        "Toms_Total": cnt_ty_f + cnt_tb_f + cnt_tg_f,
        "Tom_Y": cnt_ty_f,
        "Tom_B": cnt_tb_f,
        "Tom_G": cnt_tg_f,
        "Overdrive_Phrases": od_count,
        "Roll_Lanes": len(roll_events),
        "Veto_Stats": veto_stats,
        "Playable_Gems": len(final_exp_gems),
        "Kick_Ticks": sorted({int(ev.t) for ev in final_exp_gems if int(ev.n) == 96}),
        "Kick_Ticks_2X": [int(t) for t in raw_kick_ticks],
        "Difficulties": diff_counts,
        "Polish_Summary": drum_polish_log,
    }
    return drums_track, gem_counts


GM_HYBRID_DRUM_MAP: dict[int, str] = {
    35: "kick",
    36: "kick",
    37: "snare",
    38: "snare",
    39: "snare",
    40: "snare",
    42: "hat_closed",
    44: "hat_pedal",
    46: "hat_open",
    48: "tom_high",
    50: "tom_high",
    45: "tom_mid",
    47: "tom_mid",
    41: "tom_low",
    43: "tom_low",
    49: "crash",
    52: "crash",
    55: "crash",
    57: "crash",
    51: "ride",
    53: "ride",
    59: "ride",
}


def _align_and_gate_hybrid_midi_hits(
    raw_notes: list[dict],
    sr: int,
    has_dynamic_vel: bool,
    mix_rms: np.ndarray,
    mix_floor: float,
    oenv_kick: np.ndarray,
    oenv_snare: np.ndarray,
    oenv_tom: np.ndarray,
    oenv_cym: np.ndarray,
    rms_kick: np.ndarray,
    rms_snare: np.ndarray,
    rms_tom: np.ndarray,
    rms_cym: np.ndarray,
    floor_kick: float,
    floor_snare: float,
    floor_tom: float,
    floor_cym: float,
    y_kick: np.ndarray,
    y_snare: np.ndarray,
    reanchor_attack_fn,
    snap_sec_fn,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    min_first_gem_tick: int = 0,
    max_tick: int = 0,
) -> dict:
    """Re-anchor, velocity/audibility-gate, coalesce, and rescue hybrid MIDI kick hits."""
    bar_t_al = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    parsed: list[dict] = []
    vel_dropped = 0
    pedal_hat_dropped = 0
    inaudible_dropped = 0
    buzz_coalesced = 0

    for n in raw_notes:
        cat = GM_HYBRID_DRUM_MAP.get(n["pitch"])
        if cat is None:
            continue
        if n["sec"] < FIRST_GEM_MIN_SEC:
            continue
        v = int(n["vel"])
        if v <= 20:
            vel_dropped += 1
            continue
        if cat == "kick":
            env_b, r_b, fl_b = oenv_kick, rms_kick, floor_kick
        elif cat == "snare":
            env_b, r_b, fl_b = oenv_snare, rms_snare, floor_snare
        elif cat in ("tom_high", "tom_mid", "tom_low"):
            env_b, r_b, fl_b = oenv_tom, rms_tom, floor_tom
        else:
            env_b, r_b, fl_b = oenv_cym, rms_cym, floor_cym

        t_anc = reanchor_attack_fn(n["sec"], env_b)
        if t_anc < FIRST_GEM_MIN_SEC:
            continue
        q_tk = snap_sec_fn(t_anc)
        if q_tk < min_first_gem_tick or (max_tick > 0 and q_tk >= max_tick):
            continue

        if has_dynamic_vel:
            is_off16 = (q_tk % 240 != 0)
            min_v = 36
            if cat == "snare":
                min_v = 46 if is_off16 else 32
            elif cat == "hat_closed":
                min_v = 50 if is_off16 else 36
            elif cat in ("tom_high", "tom_mid", "tom_low", "crash"):
                min_v = 44
            if v < min_v:
                vel_dropped += 1
                continue

        if not is_onset_audible(t_anc, sr, mix_rms, mix_floor, r_b, fl_b):
            inaudible_dropped += 1
            continue

        fr = int(librosa.time_to_frames(t_anc, sr=sr, hop_length=HOP_LENGTH))
        f0 = max(0, min(fr, len(r_b) - 1))
        f1 = min(len(r_b), f0 + 4)
        e_val = float(np.max(r_b[f0:f1])) if f1 > f0 else 0.0
        parsed.append(
            {
                "cat": cat,
                "pitch": n["pitch"],
                "vel": v,
                "raw_sec": n["sec"],
                "sec": t_anc,
                "tick": q_tk,
                "rms": e_val,
                "f0": f0,
            }
        )

    # RB3 Pedal Hi-Hat (MIDI 44) Rule: strip foot-chicks unless sole timekeeper in an otherwise empty measure
    non_pedal_bars = {ev["tick"] // bar_t_al for ev in parsed if ev["cat"] != "hat_pedal"}
    pedal_filtered: list[dict] = []
    for ev in parsed:
        if ev["cat"] == "hat_pedal":
            if (ev["tick"] // bar_t_al) in non_pedal_bars:
                pedal_hat_dropped += 1
                continue
            ev = dict(ev)
            ev["cat"] = "hat_closed"
        pedal_filtered.append(ev)
    parsed = pedal_filtered

    # Sub-16th buzz rebound & same-slot duplicate coalescing (keeping highest acoustic_rms * velocity)
    by_cat_tick: dict[tuple[str, int], dict] = {}
    last_kept_sec_by_cat: dict[str, float] = {}
    for ev in sorted(parsed, key=lambda x: (x["sec"], -x["rms"])):
        cat_k = ev["cat"]
        tk_k = ev["tick"]
        key = (cat_k, tk_k)
        score_ev = ev["rms"] * (ev["vel"] / 100.0)
        if key in by_cat_tick:
            buzz_coalesced += 1
            prev_sc = by_cat_tick[key]["rms"] * (by_cat_tick[key]["vel"] / 100.0)
            if score_ev > prev_sc:
                by_cat_tick[key] = ev
                last_kept_sec_by_cat[cat_k] = ev["sec"]
        elif cat_k in last_kept_sec_by_cat and (ev["sec"] - last_kept_sec_by_cat[cat_k]) < 0.045:
            buzz_coalesced += 1
        else:
            by_cat_tick[key] = ev
            last_kept_sec_by_cat[cat_k] = ev["sec"]
    coalesced = list(by_cat_tick.values())

    # 1. KICKS (< 120 Hz): Verified MIDI Kicks + Masked Simultaneous Kick Rescue (2X full vs 1X selective)
    midi_kicks = [ev for ev in coalesced if ev["cat"] == "kick"]
    med_midi_kick = float(np.median([ev["rms"] for ev in midi_kicks])) if midi_kicks else 0.05
    midi_kick_by_tick: dict[int, float] = {}
    for ev in midi_kicks:
        if ev["rms"] >= max(1.35 * floor_kick, 0.28 * med_midi_kick):
            midi_kick_by_tick[ev["tick"]] = ev["rms"]

    midi_hand_ticks = {ev["tick"] for ev in coalesced if ev["cat"] != "kick"}
    dsp_kick_times = librosa.onset.onset_detect(
        onset_envelope=oenv_kick, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.28, wait=4
    )
    dsp_snare_times = librosa.onset.onset_detect(
        onset_envelope=oenv_snare, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.25, wait=4
    )
    ks_probe_ticks = [
        snap_sec_fn(float(ts_p))
        for ts_p in (list(dsp_kick_times) + list(dsp_snare_times))
        if float(ts_p) >= FIRST_GEM_MIN_SEC
    ]
    midi_snare_probe = [ev["tick"] for ev in coalesced if ev["cat"] == "snare"]
    phase_probe_ticks = (list(midi_kick_by_tick.keys()) + midi_snare_probe) or ks_probe_ticks
    n_ks_120 = sum(1 for qt in phase_probe_ticks if (qt % 240) == GRID_16TH)
    n_ks_0 = sum(1 for qt in phase_probe_ticks if (qt % 240) == 0)
    drum_8th_phase = GRID_16TH if (n_ks_120 > int(1.25 * max(n_ks_0, 1))) else 0
    if drum_8th_phase == GRID_16TH:
        n_q120 = sum(1 for qt in phase_probe_ticks if (qt % TICKS_PER_BEAT) == 120)
        n_q360 = sum(1 for qt in phase_probe_ticks if (qt % TICKS_PER_BEAT) == 360)
        drum_4th_phase = 120 if n_q120 >= n_q360 else 360
    else:
        drum_4th_phase = 0

    kick_by_tick = dict(midi_kick_by_tick)
    kick_by_tick_1x = dict(midi_kick_by_tick)
    med_ref_kick = float(np.median(list(midi_kick_by_tick.values()))) if midi_kick_by_tick else med_midi_kick
    rescued_kicks = 0
    rescued_kicks_1x = 0
    for kt_s in dsp_kick_times:
        kt_s = float(kt_s)
        if not is_onset_audible(kt_s, sr, mix_rms, mix_floor, rms_kick, floor_kick):
            continue
        q_tk = snap_sec_fn(kt_s)
        if q_tk < min_first_gem_tick or (max_tick > 0 and q_tk >= max_tick) or q_tk in kick_by_tick:
            continue
        fr = int(librosa.time_to_frames(kt_s, sr=sr, hop_length=HOP_LENGTH))
        f0 = max(0, min(fr, len(rms_kick) - 1))
        ek = float(np.max(rms_kick[f0 : min(len(rms_kick), f0 + 4)]))
        has_near_midi_kick = ((q_tk - GRID_16TH) in kick_by_tick) or ((q_tk + GRID_16TH) in kick_by_tick)
        if has_near_midi_kick and ek < 0.85 * med_ref_kick:
            continue
        is_strong_8th_kick = (((q_tk - drum_8th_phase) % 240 == 0) and (ek >= 0.58 * med_ref_kick))
        if (q_tk in midi_hand_ticks and ek >= 0.55 * med_ref_kick) or is_strong_8th_kick:
            kick_by_tick[q_tk] = ek
            rescued_kicks += 1
            # v5.5.5: Admit rescued simultaneous/8th kicks into 1x whenever kick_rms >= 0.58 * median_kick_rms
            # and separated by >= 240 ticks (any main 8th-note position, resilient to mid-song phase/tempo shifts)
            if (
                ek >= 0.58 * med_ref_kick
                and (((q_tk - drum_8th_phase) % 240 == 0) or (q_tk in midi_hand_ticks))
                and all(abs(q_tk - prev_k1) >= 240 for prev_k1 in kick_by_tick_1x)
            ):
                kick_by_tick_1x[q_tk] = ek
                rescued_kicks_1x += 1

    raw_kick_ticks = sorted(kick_by_tick.keys())
    raw_kick_ticks_1x = sorted(kick_by_tick_1x.keys())
    raw_kick_tick_set = set(raw_kick_ticks)

    return {
        "coalesced": coalesced,
        "midi_kicks": midi_kicks,
        "kick_by_tick": kick_by_tick,
        "raw_kick_ticks": raw_kick_ticks,
        "raw_kick_ticks_1x": raw_kick_ticks_1x,
        "raw_kick_tick_set": raw_kick_tick_set,
        "dsp_snare_times": dsp_snare_times,
        "drum_8th_phase": drum_8th_phase,
        "drum_4th_phase": drum_4th_phase,
        "vel_dropped": vel_dropped,
        "pedal_hat_dropped": pedal_hat_dropped,
        "inaudible_dropped": inaudible_dropped,
        "buzz_coalesced": buzz_coalesced,
        "rescued_kicks": rescued_kicks,
    }


def _reconcile_hybrid_cymbals_and_toms(
    align_state: dict,
    sr: int,
    d_dial_clamped: int,
    off16_cym_ratio: float,
    near_snare_hat_win: int,
    mix_rms: np.ndarray,
    mix_floor: float,
    rms_tom: np.ndarray,
    floor_tom: float,
    centroid_tom: np.ndarray,
    y_tom: np.ndarray,
    rms_snare: np.ndarray,
    floor_snare: float,
    rms_snare_crack: np.ndarray,
    flatness_snare: np.ndarray,
    rms_cym: np.ndarray,
    rms_hat_short: np.ndarray,
    rms_ride_short: np.ndarray,
    snap_sec_fn,
    oenv_tom: np.ndarray | None = None,
    global_bpm_est: float = 120.0,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    oenv_cym: np.ndarray | None = None,
    floor_cym: float = 0.0,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    rms_kick: np.ndarray | None = None,
    floor_kick: float = 0.0,
    is_neural_tom_midi: bool = False,
) -> dict:
    """Reconcile Pro Toms, Snares (with bleed/ghost filters), and Crash/Ride/Hi-Hat cymbals."""
    bar_t_rc = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    max_tick_rc = int(beat_ticks[-1]) if (beat_ticks is not None and len(beat_ticks) > 0) else 0
    min_fg_rc = (
        int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
        if (beat_times is not None and beat_ticks is not None and len(beat_times) >= 2 and float(beat_times[-1]) > HARD_MIN_FIRST_GEM_SEC)
        else 0
    )
    coalesced = align_state["coalesced"]
    midi_kicks = align_state["midi_kicks"]
    kick_by_tick = align_state["kick_by_tick"]
    raw_kick_ticks = align_state["raw_kick_ticks"]
    raw_kick_tick_set = align_state["raw_kick_tick_set"]
    dsp_snare_times = align_state["dsp_snare_times"]
    drum_8th_phase = align_state["drum_8th_phase"]
    drum_4th_phase = align_state["drum_4th_phase"]
    # 2. PRO TOMS (41..50 -> 98+110 / 99+111 / 100+112) + Masked Tonal Tom-Fill Rescue
    med_tom_pos = float(np.median(rms_tom[rms_tom > 1e-5])) if np.any(rms_tom > 1e-5) else 0.01
    med_cym_pos = float(np.median(rms_cym[rms_cym > 1e-5])) if np.any(rms_cym > 1e-5) else 0.01
    tom_prom_thresh = float(np.percentile(rms_tom[rms_tom > 1e-5], 75)) if np.any(rms_tom > 1e-5) else 0.0

    midi_snare_tick_set = {ev["tick"] for ev in coalesced if ev["cat"] == "snare"}
    midi_tom_ranks: dict[int, int] = {}
    tom_by_tick: dict[int, tuple[float, float]] = {}
    cat_to_rank = {"tom_high": 0, "tom_mid": 1, "tom_low": 2}
    for ev in coalesced:
        if ev["cat"] in cat_to_rank:
            tk_t = ev["tick"]
            if is_neural_tom_midi and tk_t in midi_snare_tick_set:
                continue
            f0 = ev["f0"]
            f1 = min(len(rms_tom), f0 + 4)
            e_tom = float(np.max(rms_tom[f0:f1])) if f1 > f0 else 0.0
            e_hat = float(np.max(rms_hat_short[f0 : min(len(rms_hat_short), f1)])) if len(rms_hat_short) > 0 else 0.0
            c_hz = float(np.mean(centroid_tom[f0:f1])) if f1 > f0 else 250.0
            rk = cat_to_rank[ev["cat"]]
            if is_neural_tom_midi and rms_kick is not None and f1 > f0:
                f1_k = min(len(rms_kick), f1)
                e_kick = float(np.max(rms_kick[f0:f1_k])) if f1_k > f0 else 0.0
                med_k = float(np.median(list(kick_by_tick.values()))) if kick_by_tick else 0.05
                stomp_ratio = 0.90 if c_hz < 210.0 else 1.15
                if e_kick >= stomp_ratio * max(e_tom, 1e-6) and e_kick >= max(1.5 * floor_kick, 0.35 * med_k):
                    kick_by_tick[tk_t] = max(kick_by_tick.get(tk_t, 0.0), e_kick)
                    raw_kick_tick_set.add(tk_t)
                    if tk_t not in align_state["raw_kick_ticks"]:
                        align_state["raw_kick_ticks"] = sorted(align_state["raw_kick_ticks"] + [tk_t])
                    if all(abs(tk_t - pk) >= 240 for pk in align_state["raw_kick_ticks_1x"]):
                        align_state["raw_kick_ticks_1x"] = sorted(align_state["raw_kick_ticks_1x"] + [tk_t])
                    continue
            if tk_t in raw_kick_tick_set and rk == 2:
                continue
            if e_tom >= max(1.5 * floor_tom, 0.35 * med_tom_pos) and e_tom >= 0.85 * e_hat:
                if tk_t not in tom_by_tick or e_tom > tom_by_tick[tk_t][1]:
                    tom_by_tick[tk_t] = (c_hz, e_tom)
                    midi_tom_ranks[tk_t] = rk

    raw_kick_ticks = align_state["raw_kick_ticks"]
    midi_kick_only_ticks = {ev["tick"] for ev in midi_kicks}
    midi_cym_tick_set = {
        ev["tick"] for ev in coalesced if ev["cat"] in ("hat_closed", "hat_open", "ride", "crash")
    }
    if not is_neural_tom_midi:
        dsp_tom_times = (
            librosa.onset.onset_detect(
                onset_envelope=oenv_tom, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.25, wait=4
            )
            if oenv_tom is not None
            else librosa.onset.onset_detect(
                y=y_tom, sr=sr, hop_length=HOP_LENGTH, units="time", backtrack=True, delta=0.25, wait=4
            )
        )
        eff_tom_prom = (
            float(np.percentile(rms_tom[rms_tom > 1e-5], 82))
            if (len(tom_by_tick) == 0 and np.any(rms_tom > 1e-5))
            else tom_prom_thresh
        )
        dsp_tom_cands: dict[int, tuple[float, float, float]] = {}
        for tt_s in dsp_tom_times:
            tt_s = float(tt_s)
            if not is_onset_audible(tt_s, sr, mix_rms, mix_floor, rms_tom, floor_tom):
                continue
            q_tk = snap_sec_fn(tt_s)
            if (
                q_tk < min_fg_rc
                or (max_tick_rc > 0 and q_tk >= max_tick_rc)
                or q_tk in tom_by_tick
                or q_tk in midi_snare_tick_set
                or q_tk in midi_cym_tick_set
                or q_tk in raw_kick_tick_set
                or q_tk in midi_kick_only_ticks
            ):
                continue
            fr = int(librosa.time_to_frames(tt_s, sr=sr, hop_length=HOP_LENGTH))
            f0 = max(0, min(fr, len(rms_tom) - 1))
            f1 = min(len(rms_tom), f0 + 4)
            c_hz = float(np.mean(centroid_tom[f0:f1]))
            e_tom = float(np.max(rms_tom[f0:f1]))
            e_cym = float(np.max(rms_cym[f0 : min(len(rms_cym), f1)])) if len(rms_cym) > 0 else 0.0
            e_hat = float(np.max(rms_hat_short[f0 : min(len(rms_hat_short), f1)])) if len(rms_hat_short) > 0 else 0.0
            e_sn_crack = (
                float(np.max(rms_snare_crack[f0 : min(len(rms_snare_crack), f1)]))
                if len(rms_snare_crack) > 0
                else 0.0
            )
            flat_v = float(np.mean(flatness_snare[f0 : min(len(flatness_snare), f1)])) if len(flatness_snare) > 0 else 0.0
            norm_tom = e_tom / max(med_tom_pos, 1e-8)
            norm_cym = e_cym / max(med_cym_pos, 1e-8)
            if (
                e_tom >= eff_tom_prom
                and norm_tom > 1.38 * norm_cym
                and e_tom >= 1.40 * max(e_sn_crack, 1e-6)
                and e_hat < 0.36 * e_tom
                and flat_v < 0.12
            ):
                if q_tk not in dsp_tom_cands or e_tom > dsp_tom_cands[q_tk][1]:
                    dsp_tom_cands[q_tk] = (c_hz, e_tom, flat_v)

        all_tom_cand_ticks = set(tom_by_tick.keys()) | set(dsp_tom_cands.keys())
        for q_tk, (c_hz, e_tom, flat_v) in dsp_tom_cands.items():
            is_fill_cluster = any((ot != q_tk) and abs(ot - q_tk) <= TICKS_PER_BEAT for ot in all_tom_cand_ticks)
            flanked_by_cym = any(0 < (q_tk - ct) <= 240 for ct in midi_cym_tick_set) and any(
                0 < (ct - q_tk) <= 240 for ct in midi_cym_tick_set
            )
            if is_fill_cluster or ((not flanked_by_cym) and e_tom >= 1.20 * eff_tom_prom and flat_v < 0.09):
                if q_tk not in tom_by_tick or e_tom > tom_by_tick[q_tk][1]:
                    tom_by_tick[q_tk] = (c_hz, e_tom)

    tom_assignments = assign_pro_toms_locally(tom_by_tick, raw_kick_tick_set, ticks_per_measure=bar_t_rc)
    rank_to_spec = {
        0: (PITCH_TOM_Y_GEM, PITCH_TOM_Y, "Tom_Y"),
        1: (PITCH_TOM_B_GEM, PITCH_TOM_B, "Tom_B"),
        2: (PITCH_TOM_G_GEM, PITCH_TOM_G, "Tom_G"),
    }
    if len(set(midi_tom_ranks.values())) >= 2:
        for tk_t, rk in midi_tom_ranks.items():
            if tk_t in tom_assignments and not (tk_t in raw_kick_tick_set and rk == 2):
                tom_assignments[tk_t] = rank_to_spec[rk]
    tom_tick_set = set(tom_assignments.keys())

    # 3. SNARE (180-2500 Hz): MIDI Snares + Kick-Bleed Veto + Masked Kick+Snare Rescue + Intro-Safe Ghost Filter
    midi_snares = [ev for ev in coalesced if ev["cat"] == "snare" and ev["tick"] not in tom_tick_set]
    solo_snare_vals = [
        ev["rms"]
        for ev in midi_snares
        if (ev["tick"] not in raw_kick_tick_set) and ((ev["tick"] - drum_8th_phase) % 240 == 0)
    ]
    med_solo_snare = (
        float(np.median(solo_snare_vals))
        if solo_snare_vals
        else (float(np.median([ev["rms"] for ev in midi_snares])) if midi_snares else 0.02)
    )

    raw_snare_by_tick: dict[int, float] = {}
    kick_bleed_snare_dropped = 0
    for ev in midi_snares:
        tk_s = ev["tick"]
        es = ev["rms"]
        if tk_s in raw_kick_tick_set:
            ek = kick_by_tick.get(tk_s, 0.0)
            if es < 0.65 * med_solo_snare and ek > 2.8 * es:
                kick_bleed_snare_dropped += 1
                continue
        raw_snare_by_tick[tk_s] = max(raw_snare_by_tick.get(tk_s, 0.0), es)

    rescued_snares = 0
    for st_s in dsp_snare_times:
        st_s = float(st_s)
        if not is_onset_audible(st_s, sr, mix_rms, mix_floor, rms_snare, floor_snare):
            continue
        q_tk = snap_sec_fn(st_s)
        if q_tk < min_fg_rc or (max_tick_rc > 0 and q_tk >= max_tick_rc) or q_tk in raw_snare_by_tick or q_tk in tom_tick_set:
            continue
        fr = int(librosa.time_to_frames(st_s, sr=sr, hop_length=HOP_LENGTH))
        f0 = max(0, min(fr, len(rms_snare) - 1))
        f1 = min(len(rms_snare), f0 + 4)
        es = float(np.max(rms_snare[f0:f1]))
        ek = float(kick_by_tick.get(q_tk, 0.0))
        # Rescue simultaneous Kick+Snare backbeats masked by single-peak MIDI classifiers while rejecting kick beater click
        if (q_tk in raw_kick_tick_set) and (es >= 0.80 * med_solo_snare) and (es >= 0.165 * max(ek, 1e-6)):
            if ((q_tk - GRID_16TH) in raw_snare_by_tick or (q_tk + GRID_16TH) in raw_snare_by_tick) and (
                es < 1.08 * med_solo_snare
            ):
                continue
            raw_snare_by_tick[q_tk] = es
            rescued_snares += 1

    # Protect solo snare-rudiment intro measures (0 kicks in measure) from global chorus-volume ghost wiping
    bars_with_kicks = {kt // bar_t_rc for kt in raw_kick_ticks}
    snare_for_filter: dict[int, float] = {}
    by_bar_sn: dict[int, list[int]] = {}
    for tk_s in raw_snare_by_tick:
        by_bar_sn.setdefault(tk_s // bar_t_rc, []).append(tk_s)
    for m_idx, bar_tks in by_bar_sn.items():
        if m_idx not in bars_with_kicks:
            b8 = [raw_snare_by_tick[t] for t in bar_tks if t % 240 == 0]
            b_med = float(np.median(b8)) if b8 else float(np.median([raw_snare_by_tick[t] for t in bar_tks]))
            scale = max(1.0, med_solo_snare / max(b_med, 1e-6)) if b_med >= 2.0 * floor_snare else 1.0
            for t in bar_tks:
                snare_for_filter[t] = raw_snare_by_tick[t] * scale
        else:
            for t in bar_tks:
                snare_for_filter[t] = raw_snare_by_tick[t]

    snare_ticks, snare_ghost_dropped = filter_snare_ghost_notes(
        snare_for_filter,
        tom_tick_set,
        ticks_per_measure=bar_t_rc,
        drums_dial=d_dial_clamped,
    )
    kept_snare_by_tick = {t: raw_snare_by_tick[t] for t in snare_ticks if t in raw_snare_by_tick}

    # 4. CYMBALS (42 Closed Hat, 46 Open Hat, 51/53/59 Ride, 49/52/55/57 Crash)
    n_short = len(rms_ride_short)
    f_80_off0 = max(1, int(round(0.065 * sr / HOP_LENGTH)))
    f_80_off1 = max(f_80_off0 + 1, int(round(0.110 * sr / HOP_LENGTH)))
    f_tail_off0 = max(1, int(round(0.050 * sr / HOP_LENGTH)))
    f_tail_off1 = max(f_tail_off0 + 1, int(round(0.180 * sr / HOP_LENGTH)))

    cym_cat_prio = {"crash": 4, "ride": 3, "hat_open": 2, "hat_closed": 1}

    def _measure_cym_record(cat_str: str, vel_val: int, frame_idx: int) -> dict:
        f0 = min(max(0, int(frame_idx)), max(0, n_short - 1))
        f_att = min(n_short, f0 + 4)
        r_ride = float(np.max(rms_ride_short[f0:f_att])) if f_att > f0 else 0.0
        r_hat = float(np.max(rms_hat_short[f0:f_att])) if f_att > f0 else 0.0
        pk_rms = r_ride + r_hat
        t80_0 = min(max(0, n_short - 1), f0 + f_80_off0)
        t80_1 = min(n_short, f0 + f_80_off1)
        post80 = (
            float(np.median(rms_ride_short[t80_0:t80_1] + rms_hat_short[t80_0:t80_1]))
            if t80_1 > t80_0
            else 0.0
        )
        tl_0 = min(max(0, n_short - 1), f0 + f_tail_off0)
        tl_1 = min(n_short, f0 + f_tail_off1)
        tail_rms = (
            float(np.median(rms_ride_short[tl_0:tl_1] + rms_hat_short[tl_0:tl_1]))
            if tl_1 > tl_0
            else 0.0
        )
        return {
            "cat": cat_str,
            "vel": int(vel_val),
            "rms_ride": r_ride,
            "rms_hat": r_hat,
            "peak_rms": pk_rms,
            "post80_rms": post80,
            "post80_ratio": post80 / max(pk_rms, 1e-6),
            "tail_rms": tail_rms,
            "tail_ratio": tail_rms / max(pk_rms, 1e-6),
        }

    cym_by_tick: dict[int, dict] = {}
    for ev in coalesced:
        if ev["cat"] not in cym_cat_prio:
            continue
        tk_c = ev["tick"]
        if tk_c in tom_tick_set:
            continue
        rec = _measure_cym_record(ev["cat"], ev["vel"], ev["f0"])
        if tk_c in cym_by_tick:
            if cym_cat_prio[rec["cat"]] > cym_cat_prio[cym_by_tick[tk_c]["cat"]]:
                cym_by_tick[tk_c] = rec
        else:
            cym_by_tick[tk_c] = rec

    g8_cym_peaks = [r["peak_rms"] for t, r in cym_by_tick.items() if (t - drum_8th_phase) % 240 == 0]
    med_8th_cym = (
        float(np.median(g8_cym_peaks))
        if g8_cym_peaks
        else (float(np.median([r["peak_rms"] for r in cym_by_tick.values()])) if cym_by_tick else 0.01)
    )

    wire_debleed_dropped = 0
    off16_cym_dropped = 0
    filtered_cym: dict[int, dict] = {}
    bar_8th_cym: dict[int, list[float]] = {}
    active_ks_bars = {kt // bar_t_rc for kt in raw_kick_ticks} | {
        st // bar_t_rc for st in kept_snare_by_tick
    }
    for t, r in cym_by_tick.items():
        if (t - drum_8th_phase) % 240 == 0:
            bar_8th_cym.setdefault(t // bar_t_rc, []).append(r["peak_rms"])

    for t in sorted(cym_by_tick.keys()):
        r = cym_by_tick[t]
        m_idx = t // bar_t_rc
        local_8th_vals = bar_8th_cym.get(m_idx, [])
        local_8th_med = float(np.median(local_8th_vals)) if local_8th_vals else med_8th_cym

        if t in kept_snare_by_tick:
            min_wire_ratio = 0.58 if r["cat"] == "hat_closed" else 0.45
            if r["peak_rms"] < min_wire_ratio * max(min(med_8th_cym, local_8th_med), 1e-6):
                wire_debleed_dropped += 1
                continue

        if (t - drum_8th_phase) % 240 != 0:
            # v5.5.5: Off-beat 16th Hi-Hat/Ride threshold scaled by off16_cym_ratio (0.82x at dial=5)
            req_16 = (
                max(off16_cym_ratio * local_8th_med, 0.72 * 0.75 * med_8th_cym)
                if r["cat"] != "crash"
                else (0.72 * local_8th_med)
            )
            if len(local_8th_vals) >= 4 and r["cat"] == "hat_closed":
                hat_dense_ratio = 0.85 if d_dial_clamped == DEFAULT_INSTRUMENT_DIAL else min(0.98, off16_cym_ratio + 0.03)
                req_16 = max(req_16, hat_dense_ratio * local_8th_med)
            if r["peak_rms"] < req_16:
                off16_cym_dropped += 1
                continue
            # v5.5.5: Strip off-beat 16th closed hi-hats within <= 240 ticks of a Snare backbeat (relaxed at dial >= 8)
            if r["cat"] == "hat_closed" and (m_idx in active_ks_bars):
                if any(abs(t - st) <= near_snare_hat_win for st in kept_snare_by_tick):
                    off16_cym_dropped += 1
                    continue
        else:
            if r["peak_rms"] < 0.25 * min(med_8th_cym, local_8th_med):
                off16_cym_dropped += 1
                continue

        filtered_cym[t] = r

    # Steady-Groove 8th-Note Cymbal Gap Rescue: recover masked 8th hats/rides inside established >=5/8 bars
    if (
        oenv_cym is not None
        and beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
        and len(rms_cym) > 0
        and n_short > 0
    ):
        by_bar_8th: dict[int, list[int]] = {}
        for t, r in filtered_cym.items():
            if ((t - drum_8th_phase) % 240 == 0) and (r["cat"] != "crash"):
                by_bar_8th.setdefault(t // ticks_per_measure, []).append(t)
        pos_oc = oenv_cym[oenv_cym > 1e-4]
        med_oenv_cym = float(np.median(pos_oc)) if pos_oc.size > 0 else 0.0
        tom_bars = {tt // ticks_per_measure for tt in tom_tick_set}
        raw_crash_tks = sorted(t for t, r in filtered_cym.items() if r["cat"] == "crash")
        n_steps_bar = max(2, int(round(float(ticks_per_measure) / 240.0)))
        eff_bpm_gap = float(global_bpm_est if global_bpm_est and global_bpm_est > 0 else 120.0)
        post_crash_win = 240 if eff_bpm_gap >= 110.0 else GRID_16TH

        for m_idx, bar_tks in by_bar_8th.items():
            if len(bar_tks) < 5 or (m_idx in tom_bars):
                continue
            loc_med = float(np.median([filtered_cym[tk]["peak_rms"] for tk in bar_tks]))
            n_ride_b = sum(1 for tk in bar_tks if filtered_cym[tk]["cat"] == "ride")
            dom_cat = "ride" if n_ride_b > (len(bar_tks) // 2) else "hat_closed"
            for step in range(n_steps_bar):
                tk = m_idx * bar_t_rc + step * 240 + drum_8th_phase
                if tk < min_fg_rc or (max_tick_rc > 0 and tk >= max_tick_rc) or tk in filtered_cym or tk in tom_tick_set:
                    continue
                if any(0 < (tk - ct) <= post_crash_win for ct in raw_crash_tks):
                    continue
                ts = float(np.interp(tk, beat_ticks, beat_times))
                if ts < FIRST_GEM_MIN_SEC or not is_onset_audible(ts, sr, mix_rms, mix_floor, rms_cym, floor_cym):
                    continue
                fr_c = int(librosa.time_to_frames(ts, sr=sr, hop_length=HOP_LENGTH))
                f0 = max(0, min(fr_c, len(rms_cym) - 1))
                f_att = min(n_short, f0 + 4)
                pk_rms = (
                    (float(np.max(rms_ride_short[f0:f_att])) + float(np.max(rms_hat_short[f0:f_att])))
                    if f_att > f0
                    else 0.0
                )
                oe_val = float(np.max(oenv_cym[max(0, f0 - 1) : min(len(oenv_cym), f0 + 3)]))
                req_ratio = 0.48 if (tk in kept_snare_by_tick) else 0.40
                if pk_rms >= req_ratio * loc_med and oe_val >= 0.42 * med_oenv_cym:
                    filtered_cym[tk] = _measure_cym_record(dom_cat, 92, f0)

    # Crash Verification & Ride-Wash De-Spamming (49/52/55/57)
    crash_ticks: list[int] = []
    demoted_crashes = 0
    last_crash_tick = -999999
    raw_crashes_per_bar: dict[int, int] = {}
    for t, r in filtered_cym.items():
        if r["cat"] == "crash":
            raw_crashes_per_bar[t // bar_t_rc] = raw_crashes_per_bar.get(t // bar_t_rc, 0) + 1

    bpm_eff = float(global_bpm_est if global_bpm_est and global_bpm_est > 0 else 120.0)
    ticks_per_sec = max(1.0, (bpm_eff / 60.0) * float(TICKS_PER_BEAT))
    total_raw_crashes = sum(raw_crashes_per_bar.values())
    song_raw_crash_ratio = float(total_raw_crashes) / float(max(1, len(filtered_cym)))
    is_wash_crash_song = (total_raw_crashes >= 24) and (song_raw_crash_ratio >= 0.30)

    for t in sorted(filtered_cym.keys()):
        r = filtered_cym[t]
        m_idx = t // bar_t_rc
        local_8th_vals = bar_8th_cym.get(m_idx, [])
        local_med = float(np.median(local_8th_vals)) if local_8th_vals else med_8th_cym
        bar_crash_cnt = raw_crashes_per_bar.get(m_idx, 0)

        is_crash_cand = (r["cat"] == "crash")
        is_acoustic_downbeat_crash = (
            ((t - drum_4th_phase) % bar_t_rc == 0)
            and (t in raw_kick_tick_set or t in kept_snare_by_tick)
            and (r["peak_rms"] >= 1.95 * med_8th_cym)
            and (r["post80_ratio"] >= 0.36)
        )

        if is_crash_cand or is_acoustic_downbeat_crash:
            if is_wash_crash_song:
                min_sec = 1.60 if bar_crash_cnt >= 2 else 1.10
            else:
                min_sec = 1.00 if bar_crash_cnt >= 3 else 0.45
            min_crash_spacing = max(
                960 if (bar_crash_cnt >= 3 or is_wash_crash_song) else 480,
                int(round(min_sec * ticks_per_sec)),
            )
            is_accent_pos = (
                ((t - drum_4th_phase) % TICKS_PER_BEAT == 0)
                or (t in raw_kick_tick_set)
                or (t in kept_snare_by_tick)
            )
            req_spike = (1.38 * local_med) if bar_crash_cnt >= 3 else (1.16 * min(med_8th_cym, local_med))
            if is_wash_crash_song:
                is_downbeat = (t - drum_4th_phase) % ticks_per_measure == 0
                broadband_decay_ok = bool(
                    (
                        is_downbeat
                        and (t in raw_kick_tick_set or t in kept_snare_by_tick)
                        and r["peak_rms"] >= 1.15 * local_med
                        and r["post80_ratio"] >= 0.28
                    )
                    or (
                        r["peak_rms"] >= 1.45 * max(local_med, med_8th_cym)
                        and r["post80_ratio"] >= 0.32
                    )
                )
            else:
                broadband_decay_ok = (
                    (r["peak_rms"] >= req_spike and r["post80_ratio"] >= 0.25)
                    or (
                        bar_crash_cnt <= 2
                        and is_crash_cand
                        and r["peak_rms"] >= 1.02 * min(med_8th_cym, local_med)
                        and r["post80_ratio"] >= 0.34
                    )
                    or (
                        bar_crash_cnt <= 2
                        and is_crash_cand
                        and int(r.get("vel", 0)) >= 90
                        and r["tail_ratio"] >= 0.28
                        and r["peak_rms"] >= 0.92 * med_8th_cym
                    )
                )
            if (
                is_accent_pos
                and (t - last_crash_tick) >= min_crash_spacing
                and broadband_decay_ok
            ):
                crash_ticks.append(t)
                last_crash_tick = t
                continue
            elif is_crash_cand:
                demoted_crashes += 1
                if (r["rms_ride"] / max(r["rms_hat"], 1e-6) >= 1.15) or (r["post80_ratio"] >= 0.45):
                    r["cat"] = "ride"
                else:
                    r["cat"] = "hat_open"

    # Global Crash-Rate Guardrail: cap wash songs to structural high-impact crashes
    all_cym_tks = sorted(filtered_cym.keys())
    span_min = (
        max(0.25, float(all_cym_tks[-1] - all_cym_tks[0]) / (ticks_per_sec * 60.0))
        if len(all_cym_tks) >= 2
        else 0.25
    )
    est_hands = max(1, len(kept_snare_by_tick) + len(filtered_cym) + len(tom_tick_set))
    if len(crash_ticks) >= 25 and (
        (float(len(crash_ticks)) / span_min) > 22.0
        or (float(len(crash_ticks)) / float(est_hands)) > 0.13
    ):
        max_crashes = max(16, int(min(22.0 * span_min, 0.125 * float(est_hands))))
        ranked_crashes = sorted(
            crash_ticks,
            key=lambda ct: (
                1 if ((ct - drum_4th_phase) % ticks_per_measure == 0) else 0,
                float(filtered_cym[ct]["peak_rms"]),
            ),
            reverse=True,
        )
        kept_c = set(ranked_crashes[:max_crashes])
        for ct in crash_ticks:
            if ct not in kept_c:
                rec_d = filtered_cym[ct]
                demoted_crashes += 1
                if (rec_d["rms_ride"] / max(rec_d["rms_hat"], 1e-6) >= 1.15) or (
                    rec_d["post80_ratio"] >= 0.45
                ):
                    rec_d["cat"] = "ride"
                else:
                    rec_d["cat"] = "hat_open"
        crash_ticks = sorted(kept_c)

    crash_set = set(crash_ticks)

    # Measure-Level Right-Hand Cohesion + Expressive Open-Hat (MIDI 46 -> Blue 99) Routing
    hihat_ticks: list[int] = []
    ride_ticks: list[int] = []
    open_hat_blue_accents = 0
    open_wash_chorus_blue = 0
    tom_b_bars = {tt // bar_t_rc for tt, (_, _, lbl) in tom_assignments.items() if lbl == "Tom_B"}
    cym_bars: dict[int, list[int]] = {}
    for t in sorted(filtered_cym.keys()):
        if t not in crash_set:
            cym_bars.setdefault(t // bar_t_rc, []).append(t)

    for m_idx in sorted(cym_bars.keys()):
        b_tks = cym_bars[m_idx]
        n_ride = sum(1 for t in b_tks if filtered_cym[t]["cat"] == "ride")
        n_closed = sum(1 for t in b_tks if filtered_cym[t]["cat"] == "hat_closed")
        n_open = sum(1 for t in b_tks if filtered_cym[t]["cat"] == "hat_open")
        med_rh_ratio = float(
            np.median([filtered_cym[t]["rms_ride"] / max(filtered_cym[t]["rms_hat"], 1e-6) for t in b_tks])
        )
        med_p80 = float(np.median([filtered_cym[t]["post80_ratio"] for t in b_tks]))
        med_bar_cym = float(np.median([filtered_cym[t]["peak_rms"] for t in b_tks]))

        is_ride_bar = (n_ride > n_closed and n_ride >= max(1, n_open)) or (
            n_ride >= 2 and med_rh_ratio >= 1.30 and med_p80 >= 0.38
        )
        is_open_wash_chorus_bar = (
            (m_idx not in tom_b_bars)
            and (n_open >= 4)
            and (n_open > 2 * n_closed)
            and (med_bar_cym >= 1.15 * med_8th_cym)
            and (med_p80 >= 0.30)
        )
        if is_ride_bar or is_open_wash_chorus_bar:
            ride_ticks.extend(b_tks)
            if not is_ride_bar:
                open_wash_chorus_blue += len(b_tks)
            continue

        open_tks = [t for t in b_tks if filtered_cym[t]["cat"] == "hat_open"]
        closed_tks = [t for t in b_tks if filtered_cym[t]["cat"] != "hat_open"]
        closed_med = (
            float(np.median([filtered_cym[t]["peak_rms"] for t in closed_tks]))
            if closed_tks
            else med_8th_cym
        )

        can_accent_open_blue = (m_idx not in tom_b_bars) and (1 <= len(open_tks) <= 2)
        for t in b_tks:
            rec = filtered_cym[t]
            if (
                can_accent_open_blue
                and rec["cat"] == "hat_open"
                and rec["peak_rms"] >= 0.95 * closed_med
                and rec["post80_ratio"] >= 0.24
            ):
                ride_ticks.append(t)
                open_hat_blue_accents += 1
            else:
                if (
                    ((t - drum_8th_phase) % 240 != 0)
                    and (m_idx in active_ks_bars)
                    and any(abs(t - st) <= near_snare_hat_win for st in kept_snare_by_tick)
                ):
                    off16_cym_dropped += 1
                else:
                    hihat_ticks.append(t)

    return {
        "tom_assignments": tom_assignments,
        "tom_tick_set": tom_tick_set,
        "snare_ticks": snare_ticks,
        "kept_snare_by_tick": kept_snare_by_tick,
        "med_solo_snare": med_solo_snare,
        "crash_ticks": crash_ticks,
        "ride_ticks": ride_ticks,
        "hihat_ticks": hihat_ticks,
        "open_hat_blue_accents": open_hat_blue_accents,
        "open_wash_chorus_blue": open_wash_chorus_blue,
        "rescued_snares": rescued_snares,
        "kick_bleed_snare_dropped": kick_bleed_snare_dropped,
        "snare_ghost_dropped": snare_ghost_dropped,
        "wire_debleed_dropped": wire_debleed_dropped,
        "off16_cym_dropped": off16_cym_dropped,
        "demoted_crashes": demoted_crashes,
    }


def _finalize_hybrid_drum_track_and_counts(
    align_state: dict,
    reconcile_state: dict,
    beat_times: list[float] | np.ndarray,
    drums_rms: np.ndarray,
    global_bpm_est: float,
    max_tick: int,
    offset_sec: float,
    has_dynamic_vel: bool,
    is_static_prequant: bool,
    total_raw_midi_notes: int,
    d_dial_clamped: int,
    d_params: dict,
    auto_polish: bool,
    tk: int,
    ch: int,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    is_neural_tom_midi: bool = False,
) -> tuple[EventList, dict]:
    """Apply Expert vetoes, dynamic velocities, animations, reductions, Overdrive, and compile counts."""
    raw_kick_ticks = align_state["raw_kick_ticks"]
    raw_kick_ticks_1x = align_state["raw_kick_ticks_1x"]
    drum_8th_phase = align_state["drum_8th_phase"]
    vel_dropped = align_state["vel_dropped"]
    pedal_hat_dropped = align_state["pedal_hat_dropped"]
    inaudible_dropped = align_state["inaudible_dropped"]
    buzz_coalesced = align_state["buzz_coalesced"]
    rescued_kicks = align_state["rescued_kicks"]
    tom_assignments = reconcile_state["tom_assignments"]
    tom_tick_set = reconcile_state["tom_tick_set"]
    snare_ticks = reconcile_state["snare_ticks"]
    kept_snare_by_tick = reconcile_state["kept_snare_by_tick"]
    med_solo_snare = reconcile_state["med_solo_snare"]
    crash_ticks = reconcile_state["crash_ticks"]
    ride_ticks = reconcile_state["ride_ticks"]
    hihat_ticks = reconcile_state["hihat_ticks"]
    open_hat_blue_accents = reconcile_state["open_hat_blue_accents"]
    open_wash_chorus_blue = reconcile_state["open_wash_chorus_blue"]
    rescued_snares = reconcile_state["rescued_snares"]
    kick_bleed_snare_dropped = reconcile_state["kick_bleed_snare_dropped"]
    snare_ghost_dropped = reconcile_state["snare_ghost_dropped"]
    wire_debleed_dropped = reconcile_state["wire_debleed_dropped"]
    off16_cym_dropped = reconcile_state["off16_cym_dropped"]
    demoted_crashes = reconcile_state["demoted_crashes"]
    bar_t_dsp = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    # 5. Deterministic STRUM / RBN Expert Playability Vetoes & Single-Pedal (1x) Kick Pacing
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
        global_bpm=global_bpm_est,
        ticks_per_measure=bar_t_dsp,
    )
    tom_tick_set = set(tom_assignments.keys())

    filtered_kick_ticks, _paced_1x_drop = pace_single_pedal_kicks(
        raw_kick_ticks_1x,
        tom_tick_set=tom_tick_set,
        global_bpm=global_bpm_est,
        drums_dial=d_dial_clamped,
        ticks_per_measure=bar_t_dsp,
    )
    # Cross-check sanity floor against non-16th 2X kicks (`raw_kick_ticks`) as well
    if raw_kick_ticks:
        non_16th_2x, _ = pace_single_pedal_kicks(
            raw_kick_ticks,
            tom_tick_set=None,
            global_bpm=max(105.0, min(129.0, global_bpm_est)),
            drums_dial=DEFAULT_INSTRUMENT_DIAL,
            ticks_per_measure=bar_t_dsp,
        )
        kick_max_8th_chain_h = int(d_params["kick_max_8th_chain"])
        floor_2x_ratio = 0.45 if kick_max_8th_chain_h <= 1 else 0.65
        floor_2x_gap = 480 if kick_max_8th_chain_h <= 1 else 240
        min_2x_floor = int(floor_2x_ratio * len(non_16th_2x))
        if len(filtered_kick_ticks) < min_2x_floor:
            fk_set = set(filtered_kick_ticks)
            for kt in non_16th_2x:
                if len(fk_set) >= min_2x_floor:
                    break
                if kt not in fk_set and all(abs(kt - pk) >= floor_2x_gap for pk in fk_set):
                    fk_set.add(kt)
            filtered_kick_ticks = sorted(fk_set)
        if d_dial_clamped <= 4 and filtered_kick_ticks:
            beats_in_bar_h = float(bar_t_dsp) / float(TICKS_PER_BEAT)
            win_8bar_sec_h = (8.0 * beats_in_bar_h) * (60.0 / max(global_bpm_est, 40.0))
            max_8bar_kicks_h = max(8, int(3.05 * win_8bar_sec_h))
            max_bar_idx_h = (filtered_kick_ticks[-1] // bar_t_dsp) + 1
            fk_set_h = set(filtered_kick_ticks)
            for b_start in range(0, max(1, max_bar_idx_h), 4):
                t0_w = b_start * bar_t_dsp
                t1_w = (b_start + 8) * bar_t_dsp
                win_k = [kt for kt in sorted(fk_set_h) if t0_w <= kt < t1_w]
                if len(win_k) > max_8bar_kicks_h:
                    cands_drop = [kt for kt in win_k if (kt % TICKS_PER_BEAT) != 0] + [
                        kt for kt in win_k if (kt % TICKS_PER_BEAT) == 0 and (kt % (2 * TICKS_PER_BEAT)) != 0
                    ]
                    for kd in cands_drop:
                        if len(win_k) <= max_8bar_kicks_h:
                            break
                        if kd in fk_set_h:
                            fk_set_h.remove(kd)
                            win_k.remove(kd)
            filtered_kick_ticks = sorted(fk_set_h)
    fatigue_dropped = max(0, len(raw_kick_ticks) - len(filtered_kick_ticks))

    # 6. Assemble Expert NoteEvents with Magma-Safe Dynamic Velocities (64 / 100 / 120)
    seen_pairs: set[tuple[int, int]] = set()
    expert_note_events: list[NoteEvent] = []

    def emit(tick_val: int, pitch_obj: Pitch, vel: int = NOTE_VELOCITY) -> None:
        key = (int(tick_val), int(pitch_obj))
        if key not in seen_pairs:
            seen_pairs.add(key)
            expert_note_events.append(
                NoteEvent(
                    t=int(tick_val),
                    n=pitch_obj,
                    L=TAP_GATE_TICKS,
                    v=int(max(41, min(127, vel))),
                    tk=tk,
                    ch=ch,
                )
            )

    med_backbeat_snare = (
        float(np.median(list(kept_snare_by_tick.values()))) if kept_snare_by_tick else med_solo_snare
    )
    for kt in filtered_kick_ticks:
        emit(kt, PITCH_KICK, NOTE_VELOCITY)
    for st in snare_ticks:
        sn_e = float(kept_snare_by_tick.get(st, med_backbeat_snare))
        if (st % 240 != 0) and (sn_e < 0.65 * max(med_backbeat_snare, 1e-6)):
            sn_vel = VEL_GHOST
        elif ((st % bar_t_dsp) in (TICKS_PER_BEAT, 3 * TICKS_PER_BEAT)) and (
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

    # 7. Roll Lanes (32nd-note subdivision cap), Avatar Animations (24-51), Disco Flip, Hard/Medium/Easy Reductions & Overdrive (116)
    roll_events = generate_drum_roll_lanes(
        expert_note_events, max_tick=max_tick, tk=tk, ch=ch
    )
    expert_note_events = enforce_drum_roll_lane_subdivision_cap(expert_note_events, roll_events)
    drum_polish_log = {
        "instrument": "DRUMS",
        "locked_windows_count": 0,
        "snapped_notes_count": 0,
        "riffs_locked": 0,
        "notes_snapped": 0,
        "smoothed_notes_count": 0,
        "stutters_smoothed": 0,
        "details": [],
    }
    if auto_polish and expert_note_events:
        prot_r = [(int(r.t), int(r.t + r.L)) for r in roll_events]
        expert_note_events, sm_log = smooth_biomechanical_micro_stutters(
            expert_note_events,
            tempo_map_or_bpm=make_track0_tick_to_bpm_fn(beat_times, global_bpm_est),
            instrument="DRUMS",
            protected_ranges=prot_r,
        )
        drum_polish_log["smoothed_notes_count"] = int(sm_log.get("smoothed_notes_count", 0))
        drum_polish_log["stutters_smoothed"] = int(sm_log.get("smoothed_notes_count", 0))
        drum_polish_log["details"] = list(sm_log.get("details", []))
    avatar_anim_events = generate_drum_avatar_animations(
        expert_note_events, tk=tk, ch=ch
    )
    expert_note_events, disco_mix_events, disco_flipped_bars = apply_disco_flip_to_expert_drums(
        expert_note_events, tk=tk, ch=ch, ticks_per_measure=bar_t_dsp, max_tick=max_tick
    )
    if disco_mix_events:
        roll_events = generate_drum_roll_lanes(
            expert_note_events, max_tick=max_tick, tk=tk, ch=ch
        )
    reduced_drum_events, diff_counts = reduce_drum_difficulties(
        expert_note_events + disco_mix_events,
        tk=tk,
        ch=ch,
        global_bpm=global_bpm_est,
        dial=d_dial_clamped,
        tick_to_bpm_fn=make_track0_tick_to_bpm_fn(beat_times, global_bpm_est),
        ticks_per_measure=bar_t_dsp,
    )
    all_playable_ticks = sorted(
        set(filtered_kick_ticks)
        | set(snare_ticks)
        | set(hihat_ticks)
        | set(ride_ticks)
        | set(crash_ticks)
        | tom_tick_set
    )
    od_events, od_count = generate_overdrive_phrases(
        all_playable_ticks, max_tick=max_tick, tk=tk, ch=ch, ticks_per_measure=bar_t_dsp
    )
    mix_text_events = build_drum_mix_text_events(tk=tk, ch=ch)
    if any(int(m.t) == 360 for m in disco_mix_events):
        mix_text_events = [m for m in mix_text_events if int(m.t) != 360]
    mix_text_events.extend(disco_mix_events)
    if d_dial_clamped != DEFAULT_INSTRUMENT_DIAL:
        mix_text_events.append(MetaEvent(0, M_TEXT, f"drums_dial={d_dial_clamped}", tk=tk))

    all_events = (
        mix_text_events
        + avatar_anim_events
        + expert_note_events
        + reduced_drum_events
        + od_events
        + roll_events
    )
    all_events.sort(
        key=lambda ev: (int(ev.t), 0 if isinstance(ev, MetaEvent) else 1, int(getattr(ev, "n", 0)))
    )
    drums_track = EventList(all_events, duration=max_tick)

    final_hyb_gems = [ev for ev in expert_note_events if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100]
    final_hyb_onsets = sorted({int(ev.t) for ev in final_hyb_gems})
    hyb_tom_by_t: dict[int, set[int]] = {}
    for ev in expert_note_events:
        if isinstance(ev, NoteEvent) and int(ev.n) in (110, 111, 112):
            hyb_tom_by_t.setdefault(int(ev.t), set()).add(int(ev.n))
    disco_sp_hyb: list[tuple[int, int]] = []
    d_open_hyb: int | None = None
    for m_ev in sorted(disco_mix_events, key=lambda x: int(x.t)):
        m_txt = str(getattr(m_ev, "value", "")).strip().lower()
        if m_txt == "[mix 3 drums0d]":
            d_open_hyb = int(m_ev.t)
        elif m_txt == "[mix 3 drums0]" and d_open_hyb is not None:
            disco_sp_hyb.append((d_open_hyb, int(m_ev.t)))
            d_open_hyb = None
    cnt_sn_h = cnt_hh_h = cnt_rd_h = cnt_cr_h = cnt_ty_h = cnt_tb_h = cnt_tg_h = 0
    for ev in final_hyb_gems:
        t_g, p_g = int(ev.t), int(ev.n)
        in_d = any(a <= t_g < b for a, b in disco_sp_hyb)
        tm_s = hyb_tom_by_t.get(t_g, set())
        if p_g == 97:
            if in_d:
                cnt_hh_h += 1
            else:
                cnt_sn_h += 1
        elif p_g == 98:
            if in_d:
                cnt_sn_h += 1
            elif 110 in tm_s:
                cnt_ty_h += 1
            else:
                cnt_hh_h += 1
        elif p_g == 99:
            if 111 in tm_s:
                cnt_tb_h += 1
            else:
                cnt_rd_h += 1
        elif p_g == 100:
            if 112 in tm_s:
                cnt_tg_h += 1
            else:
                cnt_cr_h += 1
    gem_counts = {
        "Drum_Engine_Version": DRUM_ENGINE_VERSION,
        "Drum_Transcriber": "adtof_pytorch" if is_neural_tom_midi else "drumscript",
        "Drum_Dial": d_dial_clamped,
        "Auto_Polished": bool(auto_polish),
        "Hybrid_Mode": True,
        "MIDI_Raw_Notes": total_raw_midi_notes,
        "Lead_In_Offset_Sec": round(offset_sec, 4),
        "Static_PreQuant_Reanchored": is_static_prequant,
        "Dynamic_Velocity": has_dynamic_vel,
        "Buzz_Coalesced": buzz_coalesced,
        "Pedal_Hat_Dropped": pedal_hat_dropped,
        "Velocity_Dropped": vel_dropped,
        "Inaudible_Dropped": inaudible_dropped,
        "Kick_Bleed_Snare_Dropped": kick_bleed_snare_dropped,
        "Off16_Cym_Dropped": off16_cym_dropped,
        "Demoted_Crashes": demoted_crashes,
        "Masked_Kicks_Rescued": rescued_kicks,
        "Masked_Snares_Rescued": rescued_snares,
        "Open_Hat_Blue_Accents": open_hat_blue_accents,
        "Open_Wash_Chorus_Blue": open_wash_chorus_blue,
        "Drum_8th_Phase": drum_8th_phase,
        "Onsets": len(final_hyb_onsets),
        "Drums_RMS": drums_rms,
        "Kick": sum(1 for ev in final_hyb_gems if int(ev.n) == 96),
        "Kick_Fatigue_Dropped": fatigue_dropped,
        "Snare": cnt_sn_h,
        "Snare_Ghost_Dropped": snare_ghost_dropped,
        "Hi-Hat": cnt_hh_h,
        "HiHat_Y": cnt_hh_h,
        "Ride": cnt_rd_h,
        "Ride_B": cnt_rd_h,
        "Crash": cnt_cr_h,
        "Crash_G": cnt_cr_h,
        "Snare_Wire_Debleed_Dropped": wire_debleed_dropped,
        "Toms_Total": cnt_ty_h + cnt_tb_h + cnt_tg_h,
        "Tom_Y": cnt_ty_h,
        "Tom_B": cnt_tb_h,
        "Tom_G": cnt_tg_h,
        "Overdrive_Phrases": od_count,
        "Roll_Lanes": len(roll_events),
        "Veto_Stats": veto_stats,
        "Playable_Gems": len(final_hyb_gems),
        "Kick_Ticks": sorted({int(ev.t) for ev in final_hyb_gems if int(ev.n) == 96}),
        "Kick_Ticks_2X": [int(t) for t in raw_kick_ticks],
        "Difficulties": diff_counts,
        "Polish_Summary": drum_polish_log,
    }
    return drums_track, gem_counts


def build_hybrid_drums_from_midi(
    midi_path: str,
    y: np.ndarray | str,
    sr: int = SR,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    lead_in_pad_sec: float | None = None,
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
    ai_mode: bool = False,
    drums_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    is_neural_tom_midi: bool = False,
) -> tuple[EventList, dict]:
    """
    Hybrid (`MIDI Framework + DSP Audio Gate + RBN/C3 Rules`) `PART DRUMS` Compiler:
      1. Parses General MIDI drum transcriptions (`35/36` Kick, `37-40` Snare, `42` Closed Hat,
         `44` Pedal Hat, `46` Open Hat, `41-50` High/Mid/Low Toms, `49/52/55/57` Crash, `51/53/59` Ride),
         auto-aligning lead-in pad offset (`+0.0s` for padded stems vs `+.lead_in_pad_sec` for unpadded audio)
         and re-anchoring static-BPM pre-quantized timestamps (e.g. `DrumScript`) to bounded-backtrack
         sub-band transient attacks in `drums.wav`.
      2. Verifies every hit against `drums.wav` sub-band RMS + `mix_padded.wav` audibility and per-piece
         velocity thresholds (stripping faint ghost taps, `MIDI 44` foot-chicks unless sole timekeeper,
         snare-wire bleed, kick-beater snare bleed, and un-audible off-beat 16th chatter), while rescuing
         simultaneous `< 120 Hz` Kicks, `Kick+Snare` backbeats, and tonal `110-600 Hz` Tom fills masked in
         single-peak MIDI transcribers.
      3. Coalesces sub-16th buzz rebounds, snaps to the Stage 2 beat grid (`GRID_16TH = 120`), demotes
         Ride-wash crash spam (`MIDI 49`), routes accented `MIDI 46` Open Hi-Hat barks and `51/53/59` Ride
         with Measure-Level Right-Hand Cohesion, and maps `41..50` to Pro Toms (`98+110`, `99+111`, `100+112`).
      4. Enforces all RBN/C3 Expert Playability Vetoes (`1x` kick pacing vs `2x`, zero kicks in fast tom fills,
         post-crash right-hand reset, pre-crash flam relief, 16-beat snare/hat un-stacking, strict 2-hand cap),
         Overdrive (`116`), Roll Lanes (`126`), `[mix 0..3 drums0]`, `MIDI 24-51` drummer animations, and
         tempo-aware Hard/Medium/Easy difficulty reductions.
    """
    if isinstance(y, str):
        if lead_in_pad_sec is None:
            cand_pad = os.path.join(os.path.dirname(os.path.abspath(y)), ".lead_in_pad_sec")
            if os.path.isfile(cand_pad):
                try:
                    with open(cand_pad, "r", encoding="utf-8") as pf:
                        lead_in_pad_sec = float(pf.read().strip())
                except Exception:
                    lead_in_pad_sec = 0.0
        y_arr, sr = librosa.load(y, sr=sr, mono=True)
    else:
        y_arr = np.asarray(y, dtype=np.float32)

    if lead_in_pad_sec is None and mix_wav and os.path.isfile(mix_wav):
        cand_pad = os.path.join(os.path.dirname(os.path.abspath(mix_wav)), ".lead_in_pad_sec")
        if os.path.isfile(cand_pad):
            try:
                with open(cand_pad, "r", encoding="utf-8") as pf:
                    lead_in_pad_sec = float(pf.read().strip())
            except Exception:
                lead_in_pad_sec = 0.0

    d_dial_clamped = clamp_instrument_dial(drums_dial)
    d_params = resolve_instrument_dial_params("DRUMS", d_dial_clamped)
    off16_cym_ratio = float(d_params["off16_cym_ratio"])
    near_snare_hat_win = 0 if d_dial_clamped >= 8 else 240

    bt_times = np.asarray(beat_times if beat_times is not None else [0.0, 0.5], dtype=np.float64)
    bt_ticks = np.asarray(beat_ticks if beat_ticks is not None else [0, TICKS_PER_BEAT], dtype=np.int64)
    max_tick = int(bt_ticks[-1]) if len(bt_ticks) > 0 else 0
    drums_rms = float(np.sqrt(np.mean(y_arr**2))) if y_arr.size > 0 else 0.0

    empty_diff = {
        "Hard": {"gems": 0, "onsets": 0, "kicks": 0},
        "Medium": {"gems": 0, "onsets": 0, "kicks": 0},
        "Easy": {"gems": 0, "onsets": 0, "kicks": 0},
    }
    if not midi_path or not os.path.isfile(midi_path) or drums_rms < 0.0020:
        return EventList([], duration=max_tick), {
            "Drum_Engine_Version": DRUM_ENGINE_VERSION,
            "Drum_Dial": d_dial_clamped,
            "Hybrid_Mode": True,
            "MIDI_Raw_Notes": 0,
            "Lead_In_Offset_Sec": 0.0,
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
            "Roll_Lanes": 0,
            "Playable_Gems": 0,
            "Kick_Ticks": [],
            "Kick_Ticks_2X": [],
            "Difficulties": empty_diff,
        }

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)
    global_bpm_est = (
        float(60.0 / max(float(np.median(np.diff(bt_times))), 1e-3))
        if len(bt_times) >= 2
        else 120.0
    )

    mf = mido.MidiFile(midi_path)
    tempos: list[tuple[int, float]] = []
    for trk_m in mf.tracks:
        t_acc = 0
        for msg in trk_m:
            t_acc += int(msg.time)
            if msg.type == "set_tempo":
                tempos.append((t_acc, float(mido.tempo2bpm(msg.tempo))))
    midi_bpm = tempos[0][1] if tempos else 120.0

    raw_notes_all_ch: list[dict] = []
    sec_acc = 0.0
    for msg in mf:
        sec_acc += float(msg.time)
        if msg.type == "note_on" and int(msg.velocity) > 0:
            raw_notes_all_ch.append(
                {
                    "sec": float(sec_acc),
                    "pitch": int(msg.note),
                    "vel": int(msg.velocity),
                    "ch": int(getattr(msg, "channel", 0)),
                }
            )
    ch9_notes = [n for n in raw_notes_all_ch if n["ch"] == 9]
    raw_notes: list[dict] = ch9_notes if ch9_notes else raw_notes_all_ch

    total_raw_midi_notes = len(raw_notes)
    if total_raw_midi_notes == 0:
        return EventList([], duration=max_tick), {
            "Drum_Engine_Version": DRUM_ENGINE_VERSION,
            "Drum_Dial": d_dial_clamped,
            "Hybrid_Mode": True,
            "MIDI_Raw_Notes": 0,
            "Lead_In_Offset_Sec": 0.0,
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
            "Roll_Lanes": 0,
            "Playable_Gems": 0,
            "Kick_Ticks": [],
            "Kick_Ticks_2X": [],
            "Difficulties": empty_diff,
        }

    vels_all = [n["vel"] for n in raw_notes]
    has_dynamic_vel = (max(vels_all) - min(vels_all)) >= 8

    # Auto-align lead-in pad offset (+0.0s for padded drums.wav vs +lead_in_pad_sec for unpadded source)
    eff_pad = max(0.0, float(lead_in_pad_sec or 0.0))
    offset_sec = 0.0
    oenv_full = librosa.onset.onset_strength(y=y_arr, sr=sr, hop_length=HOP_LENGTH)
    env_dt = float(HOP_LENGTH) / float(sr)
    if eff_pad > 0.05 and y_arr.size > int(sr * (eff_pad + 1.0)):
        u_starts = np.array(sorted(set(round(n["sec"], 4) for n in raw_notes)), dtype=np.float64)
        first_raw = float(u_starts[0])
        lead_samples = max(1, int(round(0.75 * eff_pad * sr)))
        lead_rms = float(np.sqrt(np.mean(y_arr[:lead_samples] ** 2)))
        if first_raw < 0.75 * eff_pad and lead_rms < 1e-3:
            offset_sec = eff_pad
        else:
            audio_dur_sec = float(y_arr.size) / float(max(1, sr))

            def _align_score(sh: float) -> float:
                if sh > 0.0 and float(u_starts[-1]) + sh > audio_dur_sec + 0.15:
                    return 0.0
                f_idx = np.round((u_starts + sh) / max(env_dt, 1e-6)).astype(np.int64)
                f_idx = f_idx[(f_idx >= 0) & (f_idx < len(oenv_full))]
                if f_idx.size == 0:
                    return 0.0
                total_sc = sum(
                    float(np.max(oenv_full[max(0, int(fi) - 2) : min(len(oenv_full), int(fi) + 3)]))
                    for fi in f_idx
                )
                return float(total_sc) / float(max(1, len(u_starts)))

            sc0 = _align_score(0.0)
            sc_pad = _align_score(eff_pad)
            offset_sec = eff_pad if (sc_pad > 1.15 * max(sc0, 1e-6)) else 0.0

    # Detect un-phased static-BPM pre-quantization (16th, 8th-triplet/24th, or 32nd static grids)
    midi_16th_sec = (60.0 / max(midi_bpm, 1e-3)) / 4.0
    midi_24th_sec = (60.0 / max(midi_bpm, 1e-3)) / 3.0
    midi_32nd_sec = midi_16th_sec * 0.5
    u_raw_secs = np.array(sorted(set(round(n["sec"], 6) for n in raw_notes)), dtype=np.float64)
    res_16 = np.abs(u_raw_secs - np.round(u_raw_secs / max(midi_16th_sec, 1e-4)) * midi_16th_sec)
    res_24 = np.abs(u_raw_secs - np.round(u_raw_secs / max(midi_24th_sec, 1e-4)) * midi_24th_sec)
    res_32 = np.abs(u_raw_secs - np.round(u_raw_secs / max(midi_32nd_sec, 1e-4)) * midi_32nd_sec)
    grid_res = np.minimum(res_16, np.minimum(res_24, res_32))
    is_static_prequant = bool(
        len(tempos) <= 1
        and u_raw_secs.size >= 8
        and float(np.mean(grid_res <= 0.004)) >= 0.85
    )

    for n in raw_notes:
        n["sec"] = float(n["sec"]) + offset_sec

    # Sub-band filtering & acoustic envelopes
    y_kick = filter_drum_band(y_arr, sr, "lowpass", 120.0)
    y_snare = filter_drum_band(y_arr, sr, "bandpass", [180.0, 2500.0])
    y_snare_crack = filter_drum_band(y_arr, sr, "bandpass", [600.0, 2500.0])
    y_tom = filter_drum_band(y_arr, sr, "bandpass", [110.0, 600.0])
    y_ride = filter_drum_band(y_arr, sr, "bandpass", [2400.0, 4800.0])
    y_hat = filter_drum_band(y_arr, sr, "bandpass", [5500.0, 12000.0])
    y_cym = (0.45 * y_ride + y_hat).astype(np.float32)

    rms_kick = librosa.feature.rms(y=y_kick, hop_length=HOP_LENGTH)[0]
    rms_snare = librosa.feature.rms(y=y_snare, hop_length=HOP_LENGTH)[0]
    rms_snare_crack = librosa.feature.rms(y=y_snare_crack, hop_length=HOP_LENGTH)[0]
    rms_tom = librosa.feature.rms(y=y_tom, hop_length=HOP_LENGTH)[0]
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

    oenv_kick = librosa.onset.onset_strength(y=y_kick, sr=sr, hop_length=HOP_LENGTH)
    oenv_snare = librosa.onset.onset_strength(y=y_snare, sr=sr, hop_length=HOP_LENGTH)
    oenv_tom = librosa.onset.onset_strength(y=y_tom, sr=sr, hop_length=HOP_LENGTH)
    oenv_cym = librosa.onset.onset_strength(y=y_cym, sr=sr, hop_length=HOP_LENGTH)

    def _reanchor_attack(t_s: float, env_band: np.ndarray) -> float:
        if not is_static_prequant:
            return t_s
        is_cym_band = env_band is oenv_cym
        rad_sec = min(0.075, 0.55 * midi_16th_sec) if is_cym_band else min(0.105, 0.65 * midi_16th_sec)
        band_w = 0.90 if is_cym_band else 0.70
        fc = int(round(t_s / max(env_dt, 1e-6)))
        w = max(2, int(round(rad_sec / max(env_dt, 1e-6))))
        f0 = max(0, fc - w)
        f1 = min(len(env_band), fc + w + 1)
        if f1 <= f0:
            return t_s
        f1_full = min(len(oenv_full), f1)
        sub_len = min(f1 - f0, f1_full - f0)
        if sub_len <= 0:
            return t_s
        sub_slice = band_w * env_band[f0 : f0 + sub_len] + (1.0 - band_w) * oenv_full[f0 : f0 + sub_len]
        if float(np.max(sub_slice)) <= 1e-4:
            return t_s
        f_pk = f0 + int(np.argmax(sub_slice))
        f_att = f_pk
        for step_b in (1, 2):
            fb = f_pk - step_b
            if fb >= 0 and env_band[fb] < env_band[f_att] and env_band[fb] >= 0.25 * env_band[f_pk]:
                f_att = fb
            elif fb >= 0 and env_band[fb] < 0.25 * env_band[f_pk]:
                f_att = fb
                break
        return float(f_att * env_dt)

    def _snap_sec(t_s: float) -> int:
        raw_t = float(np.interp(t_s, bt_times, bt_ticks))
        return int(round(raw_t / GRID_16TH)) * GRID_16TH


    min_fg_hyb = (
        int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, bt_times, bt_ticks))))
        if len(bt_times) >= 2 and float(bt_times[-1]) > HARD_MIN_FIRST_GEM_SEC
        else 0
    )
    align_state = _align_and_gate_hybrid_midi_hits(
        raw_notes=raw_notes,
        sr=sr,
        has_dynamic_vel=has_dynamic_vel,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
        oenv_kick=oenv_kick,
        oenv_snare=oenv_snare,
        oenv_tom=oenv_tom,
        oenv_cym=oenv_cym,
        rms_kick=rms_kick,
        rms_snare=rms_snare,
        rms_tom=rms_tom,
        rms_cym=rms_cym,
        floor_kick=floor_kick,
        floor_snare=floor_snare,
        floor_tom=floor_tom,
        floor_cym=floor_cym,
        y_kick=y_kick,
        y_snare=y_snare,
        reanchor_attack_fn=_reanchor_attack,
        snap_sec_fn=_snap_sec,
        ticks_per_measure=ticks_per_measure,
        min_first_gem_tick=min_fg_hyb,
        max_tick=max_tick,
    )
    reconcile_state = _reconcile_hybrid_cymbals_and_toms(
        align_state=align_state,
        sr=sr,
        d_dial_clamped=d_dial_clamped,
        off16_cym_ratio=off16_cym_ratio,
        near_snare_hat_win=near_snare_hat_win,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
        rms_tom=rms_tom,
        floor_tom=floor_tom,
        centroid_tom=centroid_tom,
        y_tom=y_tom,
        rms_snare=rms_snare,
        floor_snare=floor_snare,
        rms_snare_crack=rms_snare_crack,
        flatness_snare=flatness_snare,
        rms_cym=rms_cym,
        rms_hat_short=rms_hat_short,
        rms_ride_short=rms_ride_short,
        snap_sec_fn=_snap_sec,
        oenv_tom=oenv_tom,
        global_bpm_est=global_bpm_est,
        ticks_per_measure=ticks_per_measure,
        oenv_cym=oenv_cym,
        floor_cym=floor_cym,
        beat_times=bt_times,
        beat_ticks=bt_ticks,
        rms_kick=rms_kick,
        floor_kick=floor_kick,
        is_neural_tom_midi=is_neural_tom_midi,
    )
    return _finalize_hybrid_drum_track_and_counts(
        align_state=align_state,
        reconcile_state=reconcile_state,
        beat_times=beat_times,
        drums_rms=drums_rms,
        global_bpm_est=global_bpm_est,
        max_tick=max_tick,
        offset_sec=offset_sec,
        has_dynamic_vel=has_dynamic_vel,
        is_static_prequant=is_static_prequant,
        total_raw_midi_notes=total_raw_midi_notes,
        d_dial_clamped=d_dial_clamped,
        d_params=d_params,
        auto_polish=auto_polish,
        tk=tk,
        ch=ch,
        ticks_per_measure=ticks_per_measure,
        is_neural_tom_midi=is_neural_tom_midi,
    )




def _compute_drum_stem_signature(stem_dir: str | None, only_wav: bool = False) -> dict[str, list[int]]:
    """Compute `(size, mtime_ns)` signature for `drums.wav` and optional `_adtof_drums.mid` / `_drumscript_drums.mid`."""
    if not stem_dir or not os.path.isdir(stem_dir):
        return {}
    names = ("drums.wav",) if only_wav else ("drums.wav", "_adtof_drums.mid", "_drumscript_drums.mid", "drums.mid")
    sig: dict[str, list[int]] = {}
    for fn in names:
        fp = os.path.join(stem_dir, fn)
        if os.path.isfile(fp):
            try:
                st = os.stat(fp)
                sig[fn] = [int(st.st_size), int(st.st_mtime_ns)]
            except OSError:
                pass
    return sig


def is_cached_beat_grid_current(
    grid_out: str,
    required_grid_version: str = BEAT_GRID_VERSION,
    expected_duration_sec: float | None = None,
    stem_dir: str | None = None,
    group_play_drums: bool | None = None,
) -> bool:
    """Return True iff `grid_out` exists, its `beat_grid_version` matches `BEAT_GRID_VERSION`, and its span/stem signature matches."""
    import json as _bg_chk_json

    if not grid_out or not os.path.isfile(grid_out):
        return False
    try:
        with np.load(grid_out, allow_pickle=False) as gdata:
            if (
                "beat_times" not in gdata
                or "beat_ticks" not in gdata
                or "global_bpm" not in gdata
                or "beat_grid_version" not in gdata
            ):
                return False
            if str(gdata["beat_grid_version"].item()) != str(required_grid_version):
                return False
            if expected_duration_sec is not None and float(expected_duration_sec) > 0.0:
                bt = gdata["beat_times"]
                if len(bt) < 2:
                    return False
                end_s = float(bt[-1])
                if end_s < float(expected_duration_sec) - 4.0 or end_s > float(expected_duration_sec) + 15.0:
                    return False
            if stem_dir and os.path.isdir(stem_dir) and "drum_wav_sig_json" in gdata:
                cached_wav_sig = _bg_chk_json.loads(str(gdata["drum_wav_sig_json"].item()))
                live_wav_sig = _compute_drum_stem_signature(stem_dir, only_wav=True)
                if cached_wav_sig and live_wav_sig and cached_wav_sig != live_wav_sig:
                    return False
            if group_play_drums is not None and "drum_group_play" in gdata:
                if bool(gdata["drum_group_play"].item()) != bool(group_play_drums):
                    return False
            return True
    except Exception:
        return False


def save_drums_to_grid_npz(
    grid_out: str,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
    drums_track: EventList,
    gem_counts: dict,
    drums_dial: int | None = None,
    orchestral_drums: bool | None = None,
    stem_dir: str | None = None,
    ai_mode: bool | None = None,
    group_play_drums: bool | None = None,
    auto_polish: bool | None = None,
):
    """Save Stage 2 detected drum note events, `beat_grid_version`, `drum_engine_version`, `Drum_Dial`, and summary counts inside `<song>_beat_grid.npz`."""
    import json

    if not grid_out:
        return
    eff_dial = clamp_instrument_dial(
        drums_dial if drums_dial is not None else gem_counts.get("Drum_Dial", DEFAULT_INSTRUMENT_DIAL)
    )
    eff_orch = bool(
        gem_counts.get("Orchestral_Drums", False) if orchestral_drums is None else orchestral_drums
    )
    eff_gp = bool(
        gem_counts.get("Group_Play_Drums", False) if group_play_drums is None else group_play_drums
    )
    rows = []
    disco_mix_rows: list[list[int | str]] = []
    for ev in drums_track:
        if isinstance(ev, NoteEvent):
            rows.append([int(ev.t), int(ev.n), int(ev.L), int(ev.v)])
        elif isinstance(ev, MetaEvent) and int(ev.t) >= 360:
            txt_v = str(getattr(ev, "value", "")).strip()
            if txt_v in ("[mix 3 drums0d]", "[mix 3 drums0]") and not (int(ev.t) == 360 and txt_v == "[mix 3 drums0]"):
                disco_mix_rows.append([int(ev.t), txt_v])
    drum_events_arr = np.array(rows, dtype=np.int64) if rows else np.zeros((0, 4), dtype=np.int64)
    kick_ticks_arr = np.array(gem_counts.get("Kick_Ticks", []), dtype=np.int64)
    counts_copy = dict(gem_counts)
    counts_copy["Drum_Engine_Version"] = DRUM_ENGINE_VERSION
    counts_copy["Beat_Grid_Version"] = BEAT_GRID_VERSION
    counts_copy["Drum_Dial"] = eff_dial
    counts_copy["Orchestral_Drums"] = eff_orch
    counts_copy["Group_Play_Drums"] = eff_gp
    counts_copy["Disco_Mix_Events"] = disco_mix_rows
    if stem_dir and os.path.isdir(stem_dir):
        counts_copy["Stem_Signature"] = _compute_drum_stem_signature(stem_dir, only_wav=False)
    if ai_mode is not None:
        counts_copy["AI_Mode"] = bool(ai_mode)
    if auto_polish is not None:
        counts_copy["Auto_Polished"] = bool(auto_polish)
    counts_json = json.dumps(counts_copy)
    # Preserve existing meter / downbeat / transient-alignment metadata saved by `extract_beat_grid`
    preserved_meter: dict[str, np.ndarray] = {}
    if os.path.isfile(grid_out):
        try:
            with np.load(grid_out, allow_pickle=False) as prev_npz:
                for mk in (
                    "time_sig_num",
                    "time_sig_den",
                    "beats_per_bar",
                    "downbeat_offset",
                    "downbeat_beat_indices",
                    "transient_align_json",
                    "drum_wav_sig_json",
                ):
                    if mk in prev_npz:
                        preserved_meter[mk] = np.array(prev_npz[mk], copy=True)
        except Exception:
            preserved_meter = {}
    os.makedirs(os.path.dirname(os.path.abspath(grid_out)), exist_ok=True)
    np.savez(
        grid_out,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        global_bpm=np.float64(global_bpm),
        beat_grid_version=np.array(BEAT_GRID_VERSION),
        drum_engine_version=np.array(DRUM_ENGINE_VERSION),
        drum_dial=np.int64(eff_dial),
        drum_orchestral=np.bool_(eff_orch),
        drum_group_play=np.bool_(eff_gp),
        drum_events_arr=drum_events_arr,
        drum_counts_json=np.array(counts_json),
        kick_ticks=kick_ticks_arr,
        **preserved_meter,
    )


def load_cached_drums_from_npz(
    grid_out: str,
    tk: int = DRUMS_TRACK,
    ch: int = DRUMS_CHANNEL,
    required_version: str | None = DRUM_ENGINE_VERSION,
    drums_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    orchestral_drums: bool = False,
    stem_dir: str | None = None,
    ai_mode: bool | None = None,
    group_play_drums: bool = False,
) -> tuple[EventList | None, dict | None]:
    """Load cached Stage 2 drum NoteEvents and counts from `<song>_beat_grid.npz` if versions, stem/MIDI signatures, `AI_Mode`, `Auto_Polished`, `Orchestral_Drums`, `Group_Play_Drums`, and `Drum_Dial` match."""
    import json

    if not grid_out or not os.path.exists(grid_out):
        return None, None
    req_dial = clamp_instrument_dial(drums_dial)
    req_orch = bool(orchestral_drums)
    req_gp = bool(group_play_drums)
    try:
        with np.load(grid_out, allow_pickle=False) as data:
            if "drum_events_arr" not in data or "drum_counts_json" not in data:
                return None, None
            if required_version == DRUM_ENGINE_VERSION:
                cached_grid_ver = (
                    str(data["beat_grid_version"].item()) if "beat_grid_version" in data else ""
                )
                if cached_grid_ver != BEAT_GRID_VERSION:
                    return None, None
            counts = json.loads(str(data["drum_counts_json"].item()))
            cached_ver = (
                str(data["drum_engine_version"].item())
                if "drum_engine_version" in data
                else str(counts.get("Drum_Engine_Version", ""))
            )
            cached_dial = (
                clamp_instrument_dial(int(data["drum_dial"].item()))
                if "drum_dial" in data
                else clamp_instrument_dial(counts.get("Drum_Dial", DEFAULT_INSTRUMENT_DIAL))
            )
            cached_orch = (
                bool(data["drum_orchestral"].item())
                if "drum_orchestral" in data
                else bool(counts.get("Orchestral_Drums", False))
            )
            cached_gp = (
                bool(data["drum_group_play"].item())
                if "drum_group_play" in data
                else bool(counts.get("Group_Play_Drums", False))
            )
            if cached_dial != req_dial or cached_orch != req_orch or cached_gp != req_gp:
                return None, None
            if required_version is not None and cached_ver != required_version:
                return None, None
            if ai_mode is not None and counts.get("AI_Mode") is not None and bool(counts.get("AI_Mode")) != bool(ai_mode):
                return None, None
            if stem_dir and os.path.isdir(stem_dir):
                cached_sig = counts.get("Stem_Signature")
                live_sig = _compute_drum_stem_signature(stem_dir, only_wav=False)
                if isinstance(cached_sig, dict):
                    if cached_sig != live_sig:
                        return None, None
                elif any(k in live_sig for k in ("_adtof_drums.mid", "_drumscript_drums.mid", "drums.mid")):
                    return None, None
            cached_auto_polished = counts.get("Auto_Polished")
            if (not auto_polish) and cached_auto_polished is True:
                return None, None
            counts["Drum_Dial"] = cached_dial
            counts["Orchestral_Drums"] = cached_orch
            arr = np.array(data["drum_events_arr"], copy=True)
            beat_ticks = np.array(data["beat_ticks"], copy=True)
            beat_times = np.array(data["beat_times"], copy=True) if "beat_times" in data else None
            global_bpm_val = float(data["global_bpm"].item()) if "global_bpm" in data else 120.0
        max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
        evs: list = [
            NoteEvent(t=int(r[0]), n=Pitch(int(r[1])), L=int(r[2]), v=int(r[3]), tk=tk, ch=ch)
            for r in arr
        ]
        disco_raw = counts.get("Disco_Mix_Events", None)
        disco_meta: list[MetaEvent] = []
        if isinstance(disco_raw, list):
            for item in disco_raw:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    t_m = int(item[0])
                    val_m = str(item[1]).strip()
                    if t_m >= 360 and val_m in ("[mix 3 drums0d]", "[mix 3 drums0]"):
                        disco_meta.append(MetaEvent(t_m, M_TEXT, val_m, tk=tk))
        needs_reprocess = (cached_ver != DRUM_ENGINE_VERSION) or (
            auto_polish and cached_auto_polished is not True
        )
        if needs_reprocess and evs:
            exp_98_ticks = {int(ev.t) for ev in evs if isinstance(ev, NoteEvent) and int(ev.n) == 98}
            exp_99_ticks = {int(ev.t) for ev in evs if isinstance(ev, NoteEvent) and int(ev.n) == 99}
            exp_100_ticks = {int(ev.t) for ev in evs if isinstance(ev, NoteEvent) and int(ev.n) == 100}
            expert_core = [
                ev for ev in evs
                if isinstance(ev, NoteEvent)
                and (
                    96 <= int(ev.n) <= 100
                    or (int(ev.n) == 110 and int(ev.t) in exp_98_ticks)
                    or (int(ev.n) == 111 and int(ev.t) in exp_99_ticks)
                    or (int(ev.n) == 112 and int(ev.t) in exp_100_ticks)
                )
            ]
            other_evs = [
                ev for ev in evs
                if isinstance(ev, NoteEvent)
                and not (24 <= int(ev.n) <= 51 or 60 <= int(ev.n) <= 88 or 96 <= int(ev.n) <= 100 or 110 <= int(ev.n) <= 112)
            ]
            # Un-flip Disco Flip before micro-stutter smoothing & avatar animation generation
            had_disco_meta = bool(disco_meta)
            if had_disco_meta:
                expert_core = _unflip_disco_expert_drums(expert_core, disco_meta, tk=tk, ch=ch)
            drum_polish_log = {
                "instrument": "DRUMS",
                "locked_windows_count": 0,
                "snapped_notes_count": 0,
                "riffs_locked": 0,
                "notes_snapped": 0,
                "smoothed_notes_count": 0,
                "stutters_smoothed": 0,
                "details": [],
            }
            if auto_polish and expert_core:
                prot_r = [(int(r.t), int(r.t + r.L)) for r in other_evs if isinstance(r, NoteEvent) and int(r.n) in (126, 127)]
                expert_core, sm_log = smooth_biomechanical_micro_stutters(
                    expert_core,
                    tempo_map_or_bpm=make_track0_tick_to_bpm_fn(beat_times, global_bpm_val),
                    instrument="DRUMS",
                    protected_ranges=prot_r,
                )
                drum_polish_log["smoothed_notes_count"] = int(sm_log.get("smoothed_notes_count", 0))
                drum_polish_log["stutters_smoothed"] = int(sm_log.get("smoothed_notes_count", 0))
                drum_polish_log["details"] = list(sm_log.get("details", []))
            _ts_n_c, _ts_d_c, _ = load_beat_grid_meter(grid_out)
            _bar_t_c = max(TICKS_PER_BEAT, int(round(int(_ts_n_c) * (4.0 * TICKS_PER_BEAT / float(max(1, int(_ts_d_c)))))))
            avatar_evs = generate_drum_avatar_animations(expert_core, tk=tk, ch=ch)
            if had_disco_meta or (disco_raw is None and cached_ver != DRUM_ENGINE_VERSION):
                expert_core, disco_meta, _ = apply_disco_flip_to_expert_drums(
                    expert_core, tk=tk, ch=ch, ticks_per_measure=_bar_t_c, max_tick=max_tick
                )
                if disco_meta:
                    other_evs = [
                        ev for ev in other_evs
                        if not (isinstance(ev, NoteEvent) and int(ev.n) == int(PITCH_ROLL_1LANE))
                    ] + generate_drum_roll_lanes(expert_core, max_tick=max_tick, tk=tk, ch=ch)
            counts["Polish_Summary"] = drum_polish_log
            counts["Auto_Polished"] = bool(auto_polish)
            final_core_gems = [ev for ev in expert_core if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100]
            counts["Playable_Gems"] = len(final_core_gems)
            counts["Onsets"] = len({int(ev.t) for ev in final_core_gems})
            counts["Kick_Ticks"] = sorted({int(ev.t) for ev in expert_core if isinstance(ev, NoteEvent) and int(ev.n) == 96})
            counts["Kick"] = len(counts["Kick_Ticks"])
            reduced_evs, new_diff_counts = reduce_drum_difficulties(
                expert_core + disco_meta,
                tk=tk,
                ch=ch,
                global_bpm=global_bpm_val,
                dial=cached_dial,
                tick_to_bpm_fn=make_track0_tick_to_bpm_fn(beat_times, global_bpm_val),
                ticks_per_measure=_bar_t_c,
            )
            counts["Difficulties"] = new_diff_counts
            counts["Drum_Engine_Version"] = DRUM_ENGINE_VERSION
            evs = other_evs + avatar_evs + expert_core + reduced_evs
        if evs or disco_meta:
            header_evs = build_drum_mix_text_events(tk=tk, ch=ch)
            if any(int(m.t) == 360 for m in disco_meta):
                header_evs = [h for h in header_evs if int(h.t) != 360]
            if cached_dial != DEFAULT_INSTRUMENT_DIAL:
                header_evs.append(MetaEvent(0, M_TEXT, f"drums_dial={cached_dial}", tk=tk))
            evs = header_evs + disco_meta + evs
            evs.sort(
                key=lambda ev: (int(ev.t), 0 if isinstance(ev, MetaEvent) else 1, int(getattr(ev, "n", 0)))
            )
        out_trk = EventList(evs, duration=max_tick)
        if cached_ver != DRUM_ENGINE_VERSION and beat_times is not None:
            try:
                save_drums_to_grid_npz(
                    grid_out, beat_times, beat_ticks, global_bpm_val, out_trk, counts, drums_dial=cached_dial
                )
            except Exception:
                pass
        return out_trk, counts
    except Exception:
        return None, None


# Backwards-compatible aliases
build_conductor_track = build_dynamic_conductor
detect_and_quantize_drums = detect_multiband_drums


def parse_args(argv: list[str] | None = None):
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
        "--drums-midi",
        default=None,
        help="Optional external GM Drum MIDI transcription path for Hybrid (MIDI + DSP Gate + RBN/C3) compilation",
    )
    parser.add_argument(
        "--dial",
        type=int,
        default=None,
        help="Global default difficulty dial (1..10, default 5)",
    )
    parser.add_argument(
        "--drums-dial",
        type=int,
        default=None,
        help="Drums difficulty dial (1..10, overrides --dial; default 5)",
    )
    parser.add_argument(
        "--orchestral-drums",
        action="store_true",
        help="Opt-in DED-80 orchestral percussion classifier + HPSS other.wav fold-in + sliding-window gate",
    )
    parser.add_argument(
        "--group-play-drums",
        action="store_true",
        help="Opt-in Group-Play Percussion Assist & Pro-Drums Groove Smoother for sparse/orchestral/ballad tracks",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open Pytakt Piano Roll viewer after writing MIDI",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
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
    if args.refresh_drums and args.grid_out and is_cached_beat_grid_current(args.grid_out):
        try:
            with np.load(args.grid_out, allow_pickle=False) as gdata:
                if "beat_times" in gdata and "beat_ticks" in gdata and "global_bpm" in gdata:
                    beat_times = np.array(gdata["beat_times"], copy=True)
                    beat_ticks = np.array(gdata["beat_ticks"], copy=True)
                    global_bpm = float(gdata["global_bpm"])
                    reused_beats = True
                    print(
                        f"Reused cached beat grid from '{args.grid_out}' ({len(beat_times)} beat anchors, Global BPM: {global_bpm:.2f})",
                        flush=True,
                    )
        except Exception:
            reused_beats = False

    if not reused_beats:
        print("Extracting beat grid (start_bpm=148.0, half-time auto-doubling, dynamic meter DSP)...", flush=True)
        beat_times, beat_ticks, global_bpm = extract_beat_grid(
            y, sr, grid_out=args.grid_out, stem_dir=args.stem_dir, mix_wav=args.mix_wav
        )
        print(
            f"Saved beat grid to '{args.grid_out}' ({len(beat_times)} beat anchors, Global BPM: {global_bpm:.2f})",
            flush=True,
        )

    ts_num, ts_den, _bpb = load_beat_grid_meter(args.grid_out)
    print(f"Building Track 0 dynamic conductor score for '{args.title}' ({ts_num}/{ts_den})...", flush=True)
    conductor_track = build_dynamic_conductor(
        beat_times, global_bpm, song_title=args.title, time_sig_num=ts_num, time_sig_den=ts_den
    )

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

    eff_drums_dial = clamp_instrument_dial(
        args.drums_dial if args.drums_dial is not None else args.dial
    )
    use_orch_drums = bool(getattr(args, "orchestral_drums", False))
    use_group_play = bool(getattr(args, "group_play_drums", False))
    bar_ticks_s2 = max(TICKS_PER_BEAT, int(round(int(ts_num) * (4.0 * TICKS_PER_BEAT / float(max(1, int(ts_den)))))))
    drums_track, gem_counts = detect_multiband_drums(
        y,
        sr,
        beat_times,
        beat_ticks,
        mix_wav=args.mix_wav,
        ai_mode=stage2_ai_mode,
        stem_dir=args.stem_dir,
        drums_midi=args.drums_midi,
        drums_dial=eff_drums_dial,
        orchestral_drums=use_orch_drums,
        ticks_per_measure=bar_ticks_s2,
        group_play_drums=use_group_play,
    )
    save_drums_to_grid_npz(
        args.grid_out,
        beat_times,
        beat_ticks,
        global_bpm,
        drums_track,
        gem_counts,
        drums_dial=eff_drums_dial,
        orchestral_drums=use_orch_drums,
        stem_dir=args.stem_dir,
        ai_mode=stage2_ai_mode,
        group_play_drums=use_group_play,
    )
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
