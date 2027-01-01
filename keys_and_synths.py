import importlib.util
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import soundfile as _sf
if not hasattr(_sf, "SoundFileRuntimeError"):
    _sf.SoundFileRuntimeError = getattr(_sf, "LibsndfileError", RuntimeError)
import librosa
import mido
import numpy as np
from pytakt import EventList, M_TEXT, MetaEvent, NoteEvent, Pitch
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

from charting_rules_and_profiles import (
    DEFAULT_INSTRUMENT_DIAL,
    DIFFICULTY_REDUCTION_PROFILES,
    EXPERT_CHARTING_RULES,
    HARD_LANE_VELOCITY,
    PRO_KEYS_VALID_WHITE_KEY_SHIFTS,
    clamp_instrument_dial,
    get_keys_chord_release_gap_ticks,
    resolve_instrument_dial_params,
)
from difficulty_reducer import (
    reduce_5lane_difficulties,
    reduce_keys_difficulties,
    reduce_pro_keys_difficulties,
)
from human_feel_coach import apply_auto_polish_pass, compute_bar_synchronous_chroma

PPQN = 480
TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920
SECTION_WINDOW_TICKS = 4 * TICKS_PER_MEASURE  # 4-bar phrase window for pitch hashing
GRID_12TH = 160
GRID_8TH_TRIPLET = 160
GRID_16TH_TRIPLET = 80
GRID_16TH = 120
GRID_8TH = 240
GRID_4TH = 480
GRID_HALF = 960
TAP_GATE_TICKS = 60
FIRST_GEM_MIN_SEC = 2.60
NOTE_VELOCITY = 96
FREEFORM_LANE_VELOCITY = HARD_LANE_VELOCITY  # 41..50 activates free-form lanes on Expert & Hard
HOP_LENGTH = 512
SR = 22050

EXPERT_PITCHES = [Pitch(96), Pitch(97), Pitch(98), Pitch(99), Pitch(100)]
PITCH_FORCE_HOPO = Pitch(101)
PITCH_SOLO_5LANE = Pitch(103)
PITCH_SOLO_PRO_KEYS = Pitch(115)
PITCH_OVERDRIVE = Pitch(116)
PITCH_GLISSANDO_PRO = Pitch(126)
PITCH_TRILL_LANE = Pitch(127)

WHITE_KEY_PCS = {0, 2, 4, 5, 7, 9, 11}

# RB3 Legal Pro Keys 10-White-Key Viewports: range_note -> (midi_lo, midi_hi, tier_bias)
PRO_KEYS_VIEWPORTS: Dict[int, Tuple[int, int, float]] = {
    0: (48, 64, 0.0),   # C2..E3 (Primary)
    2: (50, 65, 1.2),   # D2..F3 (Tertiary)
    4: (52, 67, 0.6),   # E2..G3 (Secondary)
    5: (53, 69, 0.0),   # F2..A3 (Primary)
    7: (55, 71, 1.2),   # G2..B3 (Tertiary)
    9: (57, 72, 0.0),   # A2..C4 (Primary)
}
PRO_KEYS_VIEWPORT_ORDER = (0, 2, 4, 5, 7, 9)

# Full Canonical RBN 5-Lane Keys States (v5.5.2):
#   - 5 single notes: (0,), (1,), (2,), (3,), (4,)
#   - 10 dyads: 4 close (1-2), 3 standard (1-3), 2 wide/sus (1-4), 1 octave (1-5)
#   - 7 standard/compact 3-note triads (span <= 9 st) + 3 wide 1-5 "big" triads (span >= 10 st / 2-hand)
CANONICAL_5LANE_KEYS_STATES: List[Tuple[int, ...]] = [
    # 5 single notes
    (0,), (1,), (2,), (3,), (4,),
    # 4 close 1-2 dyads (span <= 4 semitones)
    (0, 1), (1, 2), (2, 3), (3, 4),
    # 3 standard 1-3 dyads (span 5..7 semitones)
    (0, 2), (1, 3), (2, 4),
    # 2 wide/sus 1-4 dyads (span 8..10 semitones)
    (0, 3), (1, 4),
    # 1 octave 1-5 dyad (span >= 11 semitones)
    (0, 4),
    # 7 standard/compact 3-note triads (span <= 9 semitones)
    (0, 1, 2), (1, 2, 3), (2, 3, 4), (0, 1, 3), (0, 2, 3), (1, 2, 4), (1, 3, 4),
    # 3 wide 1-5 "big" triads (span >= 10 semitones or two-handed voicings)
    (0, 1, 4), (0, 2, 4), (0, 3, 4),
]


@dataclass
class KeyEvent:
    tick_start: int
    tick_end: int
    pitches: List[int]                                         # Pro Keys MIDI pitches (48..72)
    raw_pitches: List[int] = field(default_factory=list)       # Unfolded active 1-hand pitches (36..79; raw_pitches[-1] == melody_pitch)
    lanes_5: List[int] = field(default_factory=list)           # 5-Lane buttons (0..4)
    lane_ends_5: Dict[int, int] = field(default_factory=dict)  # Per-lane sustain end ticks for broken chords
    attack_rms: float = 0.1
    riff_cluster_id: Optional[int] = None
    riff_slot: Optional[int] = None
    locked_lane: Optional[int] = None
    lh_pitches: List[int] = field(default_factory=list)        # Left-hand pitches folded to 48..64 (for PART KEYS_ANIM_LH)
    rh_anim_pitches: List[int] = field(default_factory=list)   # Right-hand pitches folded to 54..72 (for PART KEYS_ANIM_RH)
    pro_pitch_ends: Dict[int, int] = field(default_factory=dict)
    melody_pitch: Optional[int] = None                         # Unfolded continuous lead melody pitch (MIDI 36..79)
    is_lh_handoff: bool = False
    is_lh_filler: bool = False
    is_grace_note: bool = False
    is_solo: bool = False
    pro_raw_pitches: List[int] = field(default_factory=list)   # Un-truncated 1-octave RH pitches for transcription-accuracy Pro Keys X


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


def detect_synth_lead_mode(
    piano_wav: Optional[str] = None,
    other_wav: Optional[str] = None,
    guitar_wav: Optional[str] = None,
    y_piano: Optional[np.ndarray] = None,
    y_other: Optional[np.ndarray] = None,
    y_guitar: Optional[np.ndarray] = None,
    sr: int = SR,
) -> dict:
    """
    Detect whether `other.wav` carries a primary pitched synth lead / brass /
    sawtooth riff that Demucs excluded from both `piano.wav` and `guitar.wav`.
    """
    def _load_or_use(arr: Optional[np.ndarray], path: Optional[str]) -> np.ndarray:
        if arr is not None and arr.size > 0:
            return np.asarray(arr, dtype=np.float32)
        if path and os.path.isfile(path):
            try:
                y_loaded, _ = librosa.load(path, sr=sr, mono=True)
                return np.asarray(y_loaded, dtype=np.float32)
            except Exception:
                return np.zeros(0, dtype=np.float32)
        return np.zeros(0, dtype=np.float32)

    yp = _load_or_use(y_piano, piano_wav)
    yo = _load_or_use(y_other, other_wav)
    yg = _load_or_use(y_guitar, guitar_wav)

    piano_rms = float(np.sqrt(np.mean(yp ** 2))) if yp.size > 0 else 0.0
    other_rms = float(np.sqrt(np.mean(yo ** 2))) if yo.size > 0 else 0.0
    guitar_rms = float(np.sqrt(np.mean(yg ** 2))) if yg.size > 0 else 0.0
    guitar_silent = guitar_rms < 0.0025

    if yo.size < 2048 or other_rms < 0.0030:
        return {
            "synth_lead": False,
            "piano_rms": piano_rms,
            "other_rms": other_rms,
            "guitar_rms": guitar_rms,
            "harmonic_stack_ratio": 0.0,
            "guitar_silent": guitar_silent,
            "reason": "other_inactive",
        }

    hop_chk = 1024
    yo_bp = _bandpass_keys(yo, sr, 110.0, 4500.0)
    C_o = np.abs(
        librosa.cqt(
            y=yo_bp,
            sr=sr,
            hop_length=hop_chk,
            fmin=float(librosa.note_to_hz("C2")),
            n_bins=60,
            bins_per_octave=12,
        )
    )
    if yg.size >= 2048 and guitar_rms >= 0.0015:
        yg_bp = _bandpass_keys(yg, sr, 110.0, 4500.0)
        C_g = np.abs(
            librosa.cqt(
                y=yg_bp,
                sr=sr,
                hop_length=hop_chk,
                fmin=float(librosa.note_to_hz("C2")),
                n_bins=60,
                bins_per_octave=12,
            )
        )
    else:
        C_g = np.zeros_like(C_o)

    nf = min(C_o.shape[1], C_g.shape[1]) if C_g.size > 0 else C_o.shape[1]
    C_o = C_o[:, :nf]
    C_g = C_g[:, :nf] if C_g.size > 0 else np.zeros_like(C_o)

    col_max = np.max(C_o[10:, :], axis=0) if C_o.shape[0] > 10 else np.max(C_o, axis=0)
    act_floor = max(1e-3, 0.10 * float(np.max(col_max))) if col_max.size > 0 else 1e-3
    act_idxs = np.where(col_max >= act_floor)[0]

    stack_hits = 0
    tonal_hits = 0
    for f_i in act_idxs:
        spec_o = C_o[:, f_i]
        spec_g = C_g[:, f_i]
        med_o = float(np.median(spec_o[10:])) + 1e-6
        f0_bin = 10 + int(np.argmax(spec_o[10:46]))
        f0_val = float(spec_o[f0_bin])
        if f0_val < 2.8 * med_o:
            continue
        if float(spec_g[f0_bin]) >= 0.80 * f0_val:
            continue
        tonal_hits += 1
        h2 = float(spec_o[f0_bin + 12]) if (f0_bin + 12) < C_o.shape[0] else 0.0
        h3 = float(spec_o[f0_bin + 19]) if (f0_bin + 19) < C_o.shape[0] else 0.0
        if h2 >= 0.18 * f0_val or h3 >= 0.14 * f0_val:
            stack_hits += 1

    n_act = max(1, len(act_idxs))
    stack_ratio = float(stack_hits) / float(n_act)
    tonal_ratio = float(tonal_hits) / float(n_act)

    piano_quiet = (piano_rms < 0.0045) or (other_rms >= 2.6 * max(piano_rms, 1e-6))
    other_beats_gtr = other_rms >= 1.5 * max(guitar_rms, 1e-6)

    is_synth_lead = False
    reason = "piano_primary"
    if piano_quiet and other_beats_gtr and (tonal_ratio >= 0.18 or stack_ratio >= 0.10):
        is_synth_lead = True
        reason = "other_dominant_quiet_piano"
    elif (
        piano_rms < 0.012
        and other_rms >= 1.35 * max(piano_rms, 1e-6)
        and stack_ratio >= 0.25
        and other_rms >= 0.90 * max(guitar_rms, 1e-6)
    ):
        is_synth_lead = True
        reason = "other_harmonic_synth_stack"

    return {
        "synth_lead": bool(is_synth_lead),
        "piano_rms": round(piano_rms, 6),
        "other_rms": round(other_rms, 6),
        "guitar_rms": round(guitar_rms, 6),
        "harmonic_stack_ratio": round(stack_ratio, 4),
        "tonal_ratio": round(tonal_ratio, 4),
        "guitar_silent": bool(guitar_silent),
        "reason": reason,
    }


def _pad_to_len(arr: Optional[np.ndarray], target_len: int) -> np.ndarray:
    out = np.zeros(target_len, dtype=np.float32)
    if arr is not None and arr.size > 0:
        n_c = min(target_len, len(arr))
        out[:n_c] = np.asarray(arr[:n_c], dtype=np.float32)
    return out


def reconstruct_keys_waveform_time_domain(
    y_piano: Optional[np.ndarray],
    y_other: Optional[np.ndarray] = None,
    y_guitar: Optional[np.ndarray] = None,
    y_fold_guitar: Optional[np.ndarray] = None,
    sr: int = SR,
    fold_guitar_into_keys: bool = False,
    is_synth_lead: bool = False,
    time_to_tick_fn: Optional[Callable[[float], int]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    v5.5.1 Clean Time-Domain Stem Reconstruction Before CQT:
      - When `fold_guitar_into_keys=True` (e.g. `piano_ballad` on *Homesick (Piano)*), sums
        `y_piano + y_other + y_guitar` directly in the time domain (`65-4200 Hz`) before CQT.
      - When `is_synth_lead=True`, blends `y_piano + other.wav` (`95-4500 Hz`).
      - On full-band tracks (`fold_guitar_into_keys=False`, e.g. *04 - Glory*), ONLY blends
        high-passed `other.wav` (`>= 300 Hz`) in measures where `piano.wav` is already active
        (`piano_bar_rms >= 0.25 * median_active_piano_rms`) and not dominated by guitar pick attacks,
        preventing guitar/synth/cymbal wash in `other.wav` from triggering phantom piano notes during rests.
    Returns `(y_composite, y_piano_clean, y_other_clean)`.
    """
    ref_len = max(
        len(y_piano) if y_piano is not None else 0,
        len(y_other) if y_other is not None else 0,
        len(y_fold_guitar) if y_fold_guitar is not None else 0,
        len(y_guitar) if (fold_guitar_into_keys and y_guitar is not None) else 0,
    )
    if ref_len == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, None

    yp = _pad_to_len(y_piano, ref_len)
    has_p = float(np.sqrt(np.mean(yp ** 2))) >= 1e-4

    use_fold = bool(
        fold_guitar_into_keys
        or (y_fold_guitar is not None and y_fold_guitar.size > 0 and float(np.sqrt(np.mean(y_fold_guitar ** 2))) >= 1e-4)
    )
    if use_fold:
        yo = _pad_to_len(y_other, ref_len)
        yg_src = y_fold_guitar if (y_fold_guitar is not None and y_fold_guitar.size > 0) else y_guitar
        yg = _pad_to_len(yg_src, ref_len)
        y_sum = _bandpass_keys(yp + yo + yg, sr, 65.0, 4200.0)
        yp_bp = _bandpass_keys(yp, sr, 65.0, 4200.0) if has_p else np.zeros(ref_len, dtype=np.float32)
        yo_bp = _bandpass_keys(yo, sr, 65.0, 4200.0) if float(np.sqrt(np.mean(yo ** 2))) >= 1e-4 else None
        return y_sum, yp_bp, yo_bp

    yp_bp = _bandpass_keys(yp, sr, 65.0, 4200.0) if has_p else np.zeros(ref_len, dtype=np.float32)
    if y_other is None or y_other.size == 0 or float(np.sqrt(np.mean(y_other ** 2))) < 1e-4:
        return yp_bp.copy(), yp_bp, None

    yo_raw = _pad_to_len(y_other, ref_len)
    low_cut = 95.0 if is_synth_lead else 300.0
    yo_hp = _bandpass_keys(yo_raw, sr, low_cut, 4200.0 if not is_synth_lead else 4500.0)

    if is_synth_lead:
        return (yp_bp + yo_hp).astype(np.float32), yp_bp, yo_hp

    if not has_p:
        return yp_bp.copy(), yp_bp, None

    hop = HOP_LENGTH
    o_rms = librosa.feature.rms(y=yo_hp, frame_length=1024, hop_length=hop)[0]
    p_rms = librosa.feature.rms(y=yp_bp, frame_length=1024, hop_length=hop)[0]
    n_f = min(len(o_rms), len(p_rms))
    if n_f == 0:
        return yp_bp.copy(), yp_bp, None
    o_rms = o_rms[:n_f]
    p_rms = p_rms[:n_f]

    # Measure-level piano activity gate: `piano_bar_rms >= 0.25 * median_active_piano_rms`
    frame_secs = np.arange(n_f, dtype=np.float64) * float(hop) / float(sr)
    if time_to_tick_fn is not None:
        bar_ids = np.array([int(time_to_tick_fn(float(ts)) // TICKS_PER_MEASURE) for ts in frame_secs], dtype=np.int64)
    else:
        bar_ids = np.floor(frame_secs / 2.0).astype(np.int64)

    unique_bars = np.unique(bar_ids)
    bar_rms_map: Dict[int, float] = {}
    for b_id in unique_bars:
        b_vals = p_rms[bar_ids == b_id]
        bar_rms_map[int(b_id)] = float(np.sqrt(np.mean(b_vals ** 2))) if b_vals.size > 0 else 0.0

    max_bar_rms = max(bar_rms_map.values()) if bar_rms_map else 0.0
    act_bar_vals = [v for v in bar_rms_map.values() if v >= max(2.5e-4, 0.025 * max_bar_rms)]
    if not act_bar_vals:
        return yp_bp.copy(), yp_bp, None

    median_active_piano_rms = float(np.median(act_bar_vals))
    p25_active_piano_rms = float(np.percentile(act_bar_vals, 25))
    # Gate out piano-rest bars (`piano_bar_rms < 0.25 * median_active_piano_rms`), while still
    # preserving genuine quiet (-18 dB) piano verse sections (`0.55 * p25_active_piano_rms`) after a loud intro.
    piano_bar_active_thr = max(3.5e-4, min(0.25 * median_active_piano_rms, 0.55 * p25_active_piano_rms))
    bar_active_mask = np.array([bar_rms_map.get(int(b_id), 0.0) >= piano_bar_active_thr for b_id in bar_ids], dtype=bool)
    if not np.any(bar_active_mask):
        return yp_bp.copy(), yp_bp, None

    if y_guitar is not None and y_guitar.size > 0 and float(np.sqrt(np.mean(y_guitar ** 2))) >= 1e-4:
        yg_pad = _pad_to_len(y_guitar, ref_len)
        yg_hp = _bandpass_keys(yg_pad, sr, 300.0, 4200.0)
        g_rms = librosa.feature.rms(y=yg_hp, frame_length=1024, hop_length=hop)[0][:n_f]
        g_diff = np.zeros(n_f, dtype=np.float32)
        o_diff = np.zeros(n_f, dtype=np.float32)
        if n_f > 1:
            g_diff[1:] = np.maximum(0.0, g_rms[1:] - g_rms[:-1])
            o_diff[1:] = np.maximum(0.0, o_rms[1:] - o_rms[:-1])
        gtr_pick_dom = (g_rms > 1.20 * (o_rms + 1e-6)) & (g_diff > 1.10 * (o_diff + 1e-6))
        frame_weights = np.where(bar_active_mask & (~gtr_pick_dom), 0.70, 0.0).astype(np.float32)
    else:
        frame_weights = np.where(bar_active_mask, 0.70, 0.0).astype(np.float32)

    if n_f >= 3:
        frame_weights = np.convolve(frame_weights, np.array([0.25, 0.50, 0.25], dtype=np.float32), mode="same")
    frame_centers = np.arange(n_f, dtype=np.float64) * float(hop)
    sample_weights = np.interp(np.arange(ref_len, dtype=np.float64), frame_centers, frame_weights).astype(np.float32)

    act_p = p_rms[bar_active_mask & (p_rms > 1e-4)]
    act_o = o_rms[bar_active_mask & (o_rms > 1e-4)]
    if act_p.size > 0 and act_o.size > 0:
        gain_o = float(np.clip(float(np.percentile(act_p, 65)) / max(float(np.percentile(act_o, 75)), 1e-4), 0.55, 1.15))
    else:
        gain_o = 0.85

    y_comp = (yp_bp + (gain_o * sample_weights) * yo_hp).astype(np.float32)
    return y_comp, yp_bp, yo_hp


def compute_per_key_hammer_flux(
    C_keys: np.ndarray,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    v5.5.1 Melody-Focused Per-Key Hammer-Strike Flux (`+d(dB)/dt`):
      - Computes `S_db` and half-wave rectified per-bin log-derivative `dS_pos` across `C2..B7` (`MIDI 36..107`)
        so upper partials (`+12`, `+19`) remain available for Harmonic-Sieve fundamental scoring.
      - Restricts 1D onset flux `onset_env` strictly to the primary piano melody register `C3..G5`
        (`MIDI 48..79`, bins `12..43`, with Right-Hand `MIDI 52..79` weighted `1.25x`), falling back
        to `C2..B2` (`bins 0..11`) ONLY during `>= 1`-measure windows where `MIDI 48..79` is silent,
        and completely excluding upper overtone shimmer (`MIDI 80..107`, bins `44..71`).
    Returns `(onset_env, dS_pos, S_db, active_frame_mask)`.
    """
    n_bins, n_frames = C_keys.shape
    if n_frames == 0 or float(np.max(C_keys)) < 1e-5:
        z1 = np.zeros(n_frames, dtype=np.float64)
        z2 = np.zeros_like(C_keys, dtype=np.float64)
        return z1, z2, z2, np.zeros(n_frames, dtype=bool)

    S_db = librosa.amplitude_to_db(np.maximum(C_keys, 1e-7), ref=np.max, top_db=76.0).astype(np.float64)

    d1 = np.zeros_like(S_db)
    d2 = np.zeros_like(S_db)
    if n_frames > 1:
        d1[:, 1:] = np.maximum(0.0, S_db[:, 1:] - S_db[:, :-1])
    if n_frames > 2:
        d2[:, 2:] = np.maximum(0.0, S_db[:, 2:] - S_db[:, :-2])
    dS_pos = np.maximum(d1, 0.72 * d2)

    # Melodic band C3..G5 (MIDI 48..79 = bins 12..43); upper overtones (bins 44..71) excluded from onset trigger!
    mel_lo = min(12, n_bins)
    rh_lo = min(16, n_bins)
    mel_hi = min(44, n_bins)

    col_peak = np.max(C_keys, axis=0)
    mel_band_peak = np.max(C_keys[mel_lo:mel_hi, :], axis=0) if mel_hi > mel_lo else col_peak
    global_peak = float(np.max(col_peak))
    abs_bin_floor = max(1e-4, 0.0055 * global_peak)
    frame_rel_floor = np.broadcast_to(0.10 * col_peak[np.newaxis, :], C_keys.shape).copy()
    if mel_hi > mel_lo:
        # Anchor melodic bins 12..43 to melodic-register peak so booming C2..B2 LH bass never blinds RH hammer flux
        frame_rel_floor[mel_lo:mel_hi, :] = 0.08 * mel_band_peak[np.newaxis, :]
    bin_audible = (C_keys >= np.maximum(abs_bin_floor, frame_rel_floor)) & (S_db > -56.0)
    dS_pos = np.where(bin_audible, dS_pos, 0.0)
    dS_pos = np.where(dS_pos >= 1.8, dS_pos, 0.0)

    mel_weights = np.zeros((n_bins, 1), dtype=np.float64)
    if mel_hi > mel_lo:
        mel_weights[mel_lo:mel_hi, 0] = 0.85
    if mel_hi > rh_lo:
        mel_weights[rh_lo:mel_hi, 0] = 1.25

    mel_dS = dS_pos * mel_weights
    if mel_hi - mel_lo >= 2:
        mel_slice = mel_dS[mel_lo:mel_hi, :]
        k_top = min(2, mel_slice.shape[0])
        top_mel = np.partition(mel_slice, mel_slice.shape[0] - k_top, axis=0)[mel_slice.shape[0] - k_top :, :]
        raw_flux = np.mean(top_mel, axis=0)
    else:
        raw_flux = np.max(mel_dS, axis=0)

    # Allow C2..B2 (bins 0..11) fallback ONLY in >= 1-measure (~1.6s) windows where C3..G5 is completely silent
    mel_band_peak = np.max(C_keys[mel_lo:mel_hi, :], axis=0) if mel_hi > mel_lo else col_peak
    mel_global_pk = float(np.max(mel_band_peak)) if mel_band_peak.size > 0 else 0.0
    mel_frame_act = mel_band_peak >= max(2.5e-4, 0.020 * max(mel_global_pk, global_peak * 0.5))
    one_bar_frames = max(8, int(round(1.6 * sr / hop_length)))
    mel_recent_act = maximum_filter1d(mel_frame_act.astype(np.int32), size=one_bar_frames, mode="nearest") > 0

    if mel_lo > 0 and np.any(~mel_recent_act):
        low_slice = dS_pos[:mel_lo, :]
        low_flux = 0.85 * np.max(low_slice, axis=0)
        raw_flux = np.where(mel_recent_act, raw_flux, np.maximum(raw_flux, low_flux))

    active_frame_mask = mel_frame_act | ((~mel_recent_act) & (col_peak >= max(3e-4, 0.020 * global_peak)))
    raw_flux = np.where(active_frame_mask, raw_flux, 0.0)

    act_flux_vals = raw_flux[raw_flux > 0.6]
    if act_flux_vals.size == 0:
        return np.zeros(n_frames, dtype=np.float64), dS_pos, S_db, active_frame_mask

    global_p75 = float(np.percentile(act_flux_vals, 75))
    ref_floor = max(2.8, 0.35 * global_p75, float(np.percentile(act_flux_vals, 30)))

    half_win = max(6, int(round(1.75 * sr / hop_length)))
    stride = 8
    ctrl_idxs = np.arange(0, n_frames, stride, dtype=np.int64)
    if ctrl_idxs[-1] != n_frames - 1:
        ctrl_idxs = np.append(ctrl_idxs, n_frames - 1)
    ctrl_refs = np.empty(len(ctrl_idxs), dtype=np.float64)
    for k_i, c_f in enumerate(ctrl_idxs):
        w0 = max(0, int(c_f) - half_win)
        w1 = min(n_frames, int(c_f) + half_win + 1)
        seg = raw_flux[w0:w1]
        seg_act = seg[seg > 0.6]
        if seg_act.size >= 3:
            ctrl_refs[k_i] = max(ref_floor, float(np.percentile(seg_act, 75)))
        else:
            ctrl_refs[k_i] = max(ref_floor, global_p75)

    rolling_p75 = np.interp(np.arange(n_frames, dtype=np.float64), ctrl_idxs.astype(np.float64), ctrl_refs)
    onset_env = raw_flux / np.maximum(rolling_p75, 1e-6)
    onset_env = np.clip(onset_env, 0.0, 2.5)
    return onset_env, dS_pos, S_db, active_frame_mask


def auto_calibrate_keys_onsets(
    onset_env: np.ndarray,
    sr: int,
    hop_length: int,
    active_frame_mask: np.ndarray,
    keys_mode: str = "standard",
    fold_guitar_into_keys: bool = False,
    base_delta: float = 0.145,
    wait: int = 3,
    median_bpm: float = 120.0,
    keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> Tuple[np.ndarray, float, dict]:
    """
    v5.5.1 Breathable Melody-First Piano Density Calibrator:
      - Caps target active onset density at `1.35 - 2.15` onsets/sec (scaled by `nps_scale` when `keys_dial != 5`).
      - Enforces strict `delta` floors (`>= 0.14` in `standard` mode, `>= 0.125` in `two_handed_boost`,
        and NEVER `< 0.12` at baseline `keys_dial == 5`) with `wait >= 3`.
    """
    n_frames = len(onset_env)
    k_dial = clamp_instrument_dial(keys_dial)
    k_params = resolve_instrument_dial_params("KEYS_5LANE", k_dial)
    nps_scale = float(k_params["nps_scale"])
    mode_l = str(keys_mode or "standard").strip().lower()
    is_boosted = bool(fold_guitar_into_keys or mode_l in ("two_handed_boost", "piano_ballad", "synth_lead"))
    lo_d = max(0.12, 0.125 if is_boosted else 0.14)
    if k_dial > DEFAULT_INSTRUMENT_DIAL:
        lo_d = max(0.085, lo_d / max(nps_scale, 1.0))

    if n_frames == 0 or float(np.max(onset_env)) <= 1e-5:
        return np.array([], dtype=np.int64), float(max(base_delta, lo_d)), {"active_nps": 0.0, "target_range": (1.35, 2.15)}

    min_target_nps, max_target_nps = 1.35, 2.15
    if float(base_delta) >= 0.165:
        min_target_nps = max(1.05, min_target_nps * 0.85)
        max_target_nps = max(1.55, max_target_nps * 0.85)
    if k_dial != DEFAULT_INSTRUMENT_DIAL:
        min_target_nps *= nps_scale
        max_target_nps *= nps_scale

    frame_sec = float(hop_length) / float(sr)
    min_start_frame = int(round(FIRST_GEM_MIN_SEC / max(frame_sec, 1e-6)))
    valid_act = active_frame_mask.copy()
    if min_start_frame < len(valid_act):
        valid_act[:min_start_frame] = False
    active_sec = max(float(np.sum(valid_act)) * frame_sec, 1.0)

    eff_wait = max(3, int(wait))
    # Tempo-aware sub-8th-note coalescer (`0.88 * 8th_note_sec`, clamped to `[0.155s, 0.285s]`)
    # so post-8th-grid charted density lands cleanly inside [1.35, 2.15] onsets/sec across both slow (98 BPM) & fast (179 BPM) songs.
    coalesce_sec = float(np.clip(0.88 * (30.0 / float(np.clip(median_bpm, 65.0, 220.0))), 0.155, 0.285))
    coalesce_frames = max(1, int(round(coalesce_sec / max(frame_sec, 1e-6))))

    def _detect_and_count(cand_delta: float) -> Tuple[np.ndarray, float]:
        safe_d = max(lo_d, float(cand_delta))
        det = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=safe_d,
            wait=eff_wait,
            units="frames",
        )
        det = det[det >= min_start_frame]
        if len(det) <= 1:
            return det.astype(np.int64), float(len(det)) / active_sec
        coalesced_cnt = 1
        last_f = int(det[0])
        for f_cur in det[1:]:
            if int(f_cur) - last_f > coalesce_frames:
                coalesced_cnt += 1
                last_f = int(f_cur)
        return det.astype(np.int64), float(coalesced_cnt) / active_sec

    hi_d = 0.850 if k_dial >= DEFAULT_INSTRUMENT_DIAL else 1.250
    cur_d = float(np.clip(max(float(base_delta), lo_d), lo_d, hi_d))
    best_frames, best_nps = _detect_and_count(cur_d)
    best_d = cur_d
    aim_nps = 0.25 * min_target_nps + 0.75 * max_target_nps

    if active_sec >= 3.5:
        if best_nps > max_target_nps:
            # Dense acoustic stem: raise delta strictly enough to bring 8th-grid active NPS down to ~1.95 (inside [1.35, 2.15])
            search_lo, search_hi = cur_d, hi_d
            best_in_band_err = 1e9
            best_out_err = abs(best_nps - max_target_nps)
            for _ in range(11):
                cand_d = max(lo_d, 0.5 * (search_lo + search_hi))
                cand_frames, cand_nps = _detect_and_count(cand_d)
                if min_target_nps <= cand_nps <= max_target_nps:
                    in_err = abs(cand_nps - aim_nps)
                    if in_err < best_in_band_err:
                        best_in_band_err = in_err
                        best_d = cand_d
                        best_frames = cand_frames
                        best_nps = cand_nps
                elif best_in_band_err >= 1e8:
                    out_err = min(abs(cand_nps - min_target_nps), abs(cand_nps - max_target_nps))
                    if out_err < best_out_err:
                        best_out_err = out_err
                        best_d = cand_d
                        best_frames = cand_frames
                        best_nps = cand_nps
                if cand_nps > aim_nps:
                    search_lo = cand_d
                else:
                    search_hi = cand_d
        elif best_nps < min_target_nps and cur_d > lo_d:
            # Sparse stem: gently lower toward lo_d (>= 0.14 standard, >= 0.125 two_handed_boost, NEVER < 0.12)
            cand_frames, cand_nps = _detect_and_count(lo_d)
            if cand_nps <= max_target_nps:
                best_d = lo_d
                best_frames = cand_frames
                best_nps = cand_nps
            else:
                search_lo, search_hi = lo_d, cur_d
                best_in_band_err = 1e9
                for _ in range(9):
                    cand_d = max(lo_d, 0.5 * (search_lo + search_hi))
                    cf, cn = _detect_and_count(cand_d)
                    if min_target_nps <= cn <= max_target_nps:
                        in_err = abs(cn - aim_nps)
                        if in_err < best_in_band_err:
                            best_in_band_err = in_err
                            best_d, best_frames, best_nps = cand_d, cf, cn
                    if cn > aim_nps:
                        search_lo = cand_d
                    else:
                        search_hi = cand_d

    # Guarantee delta floor invariant (>= 0.14 standard, >= 0.125 two_handed_boost, never < 0.12)
    if best_d < lo_d:
        best_d = lo_d
        best_frames, best_nps = _detect_and_count(best_d)

    return best_frames, float(best_d), {
        "active_nps": round(float(best_nps), 3),
        "active_sec": round(float(active_sec), 2),
        "delta": round(float(best_d), 4),
        "delta_floor": round(float(lo_d), 4),
        "target_range": (round(min_target_nps, 2), round(max_target_nps, 2)),
    }


def schedule_pro_keys_viewports_viterbi(
    events: List[KeyEvent],
    trans_cost: float = 40.0,
    rbn_strict: bool = True,
    max_notes_override: Optional[int] = None,
    max_span_override: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """
    Part 1C (v5.5.0): Viterbi 10-White-Key Viewport Lane Shift Scheduler (`MIDI 0, 2, 4, 5, 7, 9`).
      - Solves optimal viewport ranges across 1-beat (`480`-tick) windows over legal shifts:
        `0` (`48..64`), `2` (`50..65`), `4` (`52..67`), `5` (`53..69`), `7` (`55..71`), `9` (`57..72`).
      - Penalizes viewport switches (`trans_cost = 40.0`) so 1-2 outlier notes are fudged by `+/- 12`
        semitones into the active viewport instead of whipsawing the highway.
      - Mutates each `ev.pitches` so 100% of notes lie strictly inside its scheduled viewport (`48..72`
        and `<= 12`-semitone span).
      - Places each Lane Shift marker ~1 bar (`1920` ticks) early during a compatible overlap window,
        and ALWAYS writes an initial range marker at tick `0`.
    Returns sorted list of `(tick, range_midi_note)` pairs.
    """
    if not events:
        return [(0, 5)]

    vp_keys = list(PRO_KEYS_VIEWPORT_ORDER)
    n_vp = len(vp_keys)

    # Group events into 1-beat (480-tick) windows
    beat_buckets: Dict[int, List[int]] = {}
    for idx_e, ev in enumerate(events):
        b_id = int(ev.tick_start // TICKS_PER_BEAT)
        beat_buckets.setdefault(b_id, []).append(idx_e)

    sorted_beats = sorted(beat_buckets.keys())
    n_win = len(sorted_beats)
    dp = np.full((n_win, n_vp), np.inf, dtype=np.float64)
    ptr = np.zeros((n_win, n_vp), dtype=np.int64)

    def _ev_pitch_end_tick(ev_obj: KeyEvent, p_val: int) -> int:
        if ev_obj.pro_pitch_ends and int(p_val) in ev_obj.pro_pitch_ends:
            return max(int(ev_obj.tick_start) + TAP_GATE_TICKS, int(ev_obj.pro_pitch_ends[int(p_val)]))
        return max(int(ev_obj.tick_start) + TAP_GATE_TICKS, int(ev_obj.tick_end))

    def _window_unary_cost(ev_indices: List[int], vp_note: int) -> float:
        lo, hi, tier_bias = PRO_KEYS_VIEWPORTS[vp_note]
        cost = tier_bias
        w_start_t = int(events[ev_indices[0]].tick_start) if ev_indices else 0
        for e_i in ev_indices:
            p_src = events[e_i].pitches
            for p in p_src:
                if lo <= p <= hi:
                    continue
                elif (lo <= p + 12 <= hi) or (lo <= p - 12 <= hi):
                    cost += 6.5
                else:
                    cost += 85.0
        # Penalize viewports that cut off an earlier sustained note still sounding across w_start_t
        if ev_indices:
            first_e_i = ev_indices[0]
            for prev_i in range(first_e_i - 1, -1, -1):
                ev_prv = events[prev_i]
                if max(int(ev_prv.tick_end), max(ev_prv.pro_pitch_ends.values(), default=0)) <= w_start_t:
                    if (w_start_t - int(ev_prv.tick_start)) > 4 * TICKS_PER_MEASURE:
                        break
                    continue
                for p_prv in ev_prv.pitches:
                    if _ev_pitch_end_tick(ev_prv, p_prv) > w_start_t and not (lo <= int(p_prv) <= hi):
                        cost += 28.0
        return cost

    for v_i, vp_n in enumerate(vp_keys):
        dp[0, v_i] = _window_unary_cost(beat_buckets[sorted_beats[0]], vp_n)

    for w_i in range(1, n_win):
        ev_idxs = beat_buckets[sorted_beats[w_i]]
        for v_cur, vp_n in enumerate(vp_keys):
            u_c = _window_unary_cost(ev_idxs, vp_n)
            for v_prv in range(n_vp):
                sw_c = 0.0 if v_cur == v_prv else float(trans_cost)
                cand = dp[w_i - 1, v_prv] + sw_c + u_c
                if cand < dp[w_i, v_cur]:
                    dp[w_i, v_cur] = cand
                    ptr[w_i, v_cur] = v_prv

    best_win_vp = [0] * n_win
    cur_v = int(np.argmin(dp[n_win - 1]))
    for w_i in range(n_win - 1, -1, -1):
        best_win_vp[w_i] = vp_keys[cur_v]
        cur_v = int(ptr[w_i, cur_v])

    ev_viewports = [5] * len(events)
    for w_i, b_id in enumerate(sorted_beats):
        vp_n = best_win_vp[w_i]
        for e_i in beat_buckets[b_id]:
            ev_viewports[e_i] = vp_n

    # Post-filter isolated 1-2 note (< min_notes_to_justify_shift = 3) or < 1-bar (1920t) viewport excursions
    min_shift_notes = int(EXPERT_CHARTING_RULES["PRO_KEYS_25"].get("min_notes_to_justify_shift", 3))
    min_stay_ticks = int(EXPERT_CHARTING_RULES["PRO_KEYS_25"].get("min_shift_stay_ticks", TICKS_PER_MEASURE))
    n_evs_total = len(events)
    if n_evs_total > min_shift_notes:
        changed_runs = True
        while changed_runs:
            changed_runs = False
            runs_vp: List[Tuple[int, int, int]] = []
            r_s = 0
            for idx_r in range(1, n_evs_total + 1):
                if idx_r == n_evs_total or ev_viewports[idx_r] != ev_viewports[r_s]:
                    runs_vp.append((r_s, idx_r, int(ev_viewports[r_s])))
                    r_s = idx_r
            if len(runs_vp) <= 1:
                break
            for r_idx, (s_i, e_i, vp_r) in enumerate(runs_vp):
                cnt_r = e_i - s_i
                span_t = max(0, int(events[e_i - 1].tick_end) - int(events[s_i].tick_start))
                is_short = (cnt_r < min_shift_notes) or (0 < r_idx < len(runs_vp) - 1 and span_t < min_stay_ticks)
                if not is_short:
                    continue
                if r_idx > 0:
                    target_vp = runs_vp[r_idx - 1][2]
                else:
                    target_vp = runs_vp[r_idx + 1][2]
                for k_i in range(s_i, e_i):
                    ev_viewports[k_i] = target_vp
                changed_runs = True
                break

    allow_full_rh = (not rbn_strict) and bool(
        EXPERT_CHARTING_RULES["PRO_KEYS_25"].get("expert_transcription_accuracy_mode", True)
    )
    default_span_x = 16 if allow_full_rh else int(EXPERT_CHARTING_RULES["PRO_KEYS_25"].get("rbn_max_chord_span_semitones", 12))
    default_notes_x = 10 if allow_full_rh else int(EXPERT_CHARTING_RULES["PRO_KEYS_25"].get("rbn_max_chord_notes", 4))
    max_span_x = int(max_span_override) if max_span_override is not None else default_span_x
    max_notes_x = int(max_notes_override) if max_notes_override is not None else default_notes_x

    for e_i in range(n_evs_total):
        vp_n = int(ev_viewports[e_i])
        lo, hi, _ = PRO_KEYS_VIEWPORTS[vp_n]
        src_ps = sorted(set(int(p) for p in events[e_i].pitches)) if events[e_i].pitches else [60]
        # Fit top melody note into [lo, hi] first, then shift lower chord tones by the SAME octave
        # offset so chords NEVER invert or widen beyond their true interval span!
        p_top = src_ps[-1]
        k_oct = 0
        if lo <= p_top <= hi:
            k_oct = 0
        elif lo <= p_top - 12 <= hi:
            k_oct = -1
        elif lo <= p_top + 12 <= hi:
            k_oct = 1
        else:
            while (p_top + k_oct * 12) > hi and (p_top + (k_oct - 1) * 12) >= 48:
                k_oct -= 1
            while (p_top + k_oct * 12) < lo and (p_top + (k_oct + 1) * 12) <= 72:
                k_oct += 1
        top_fit = int(np.clip(p_top + k_oct * 12, lo, hi))
        actual_shift = top_fit - p_top
        fitted = [top_fit]
        for p_lo in src_ps[:-1]:
            cand_lo = int(p_lo + actual_shift)
            if lo <= cand_lo < top_fit and (top_fit - cand_lo) <= max_span_x:
                fitted.append(cand_lo)
        fitted = sorted(set(fitted))
        if len(fitted) > max_notes_x:
            if max_notes_x <= 1:
                fitted = [fitted[-1]]
            elif max_notes_x == 2:
                fitted = [fitted[0], fitted[-1]]
            elif max_notes_x == 3:
                fitted = [fitted[0], fitted[-2], fitted[-1]]
            elif max_notes_x == 4:
                fitted = [fitted[0], fitted[1], fitted[-2], fitted[-1]]
            else:
                fitted = [fitted[0]] + fitted[-(max_notes_x - 1) :]
        events[e_i].pitches = fitted

    # Emit initial range shift at tick 0, then place subsequent shifts ~1 bar (1920t) early
    shifts: List[Tuple[int, int]] = [(0, int(ev_viewports[0]))]
    cur_vp = int(ev_viewports[0])
    last_shift_tick = 0

    for idx_e in range(1, len(events)):
        nxt_vp = int(ev_viewports[idx_e])
        if nxt_vp == cur_vp:
            continue
        t_change = int(events[idx_e].tick_start)
        lo_n, hi_n, _ = PRO_KEYS_VIEWPORTS[nxt_vp]

        # Walk backward across earlier held notes using actual per-pitch sustain release ticks,
        # while keeping >= 1 note anchored in `cur_vp` so two shifts never create a 0-note churn segment.
        first_in_cur_vp_t: int | None = None
        for k_prev in range(idx_e):
            ts_prev = int(events[k_prev].tick_start)
            if ts_prev >= last_shift_tick and ts_prev < t_change:
                first_in_cur_vp_t = ts_prev
                break
        min_after_prev_note = (first_in_cur_vp_t + GRID_16TH) if first_in_cur_vp_t is not None else (last_shift_tick + GRID_8TH)
        earliest_t = max(last_shift_tick + GRID_8TH, min_after_prev_note, t_change - TICKS_PER_MEASURE)
        earliest_t = min(earliest_t, t_change)
        earliest_floor = int((earliest_t // GRID_8TH) * GRID_8TH)
        if first_in_cur_vp_t is not None and earliest_floor <= first_in_cur_vp_t:
            earliest_floor = min(t_change, int(((first_in_cur_vp_t + GRID_16TH + GRID_8TH - 1) // GRID_8TH) * GRID_8TH))
        incompatible_end = earliest_floor
        overlapping_incompatible: List[Tuple[KeyEvent, List[int]]] = []
        for k_back in range(idx_e - 1, -1, -1):
            ev_b = events[k_back]
            ev_b_max_end = max(int(ev_b.tick_end), max(ev_b.pro_pitch_ends.values(), default=0))
            if ev_b_max_end <= earliest_floor and (earliest_floor - int(ev_b.tick_start)) > 4 * TICKS_PER_MEASURE:
                break
            incomp_ps = [int(p) for p in ev_b.pitches if not (lo_n <= int(p) <= hi_n)]
            if not incomp_ps:
                continue
            incomp_rel = max(_ev_pitch_end_tick(ev_b, p_i) for p_i in incomp_ps)
            if incomp_rel <= earliest_floor and (int(ev_b.tick_start) + 30) <= earliest_floor:
                continue
            if incomp_rel <= t_change:
                incompatible_end = max(incompatible_end, incomp_rel)
            else:
                incompatible_end = t_change
                overlapping_incompatible.append((ev_b, incomp_ps))

        raw_shift_t = max(earliest_t, incompatible_end)
        if incompatible_end > earliest_floor:
            snapped_t = int(min(t_change, ((raw_shift_t + GRID_16TH - 1) // GRID_16TH) * GRID_16TH))
            snapped_t = max(snapped_t, min(t_change, incompatible_end))
        else:
            snapped_t = int(earliest_floor)
        # Hard safety check: never allow `snapped_t` to land on or clip within 30t of any earlier incompatible note onset
        for k_back in range(idx_e - 1, -1, -1):
            ev_b = events[k_back]
            incomp_ps = [int(p) for p in ev_b.pitches if not (lo_n <= int(p) <= hi_n)]
            if not incomp_ps:
                continue
            incomp_rel = max(_ev_pitch_end_tick(ev_b, p_i) for p_i in incomp_ps)
            if int(ev_b.tick_start) >= snapped_t or (int(ev_b.tick_start) + 30) > snapped_t:
                snapped_t = max(snapped_t, min(t_change, max(int(ev_b.tick_start) + 60, min(t_change, incomp_rel))))
            if incomp_rel > snapped_t and not any(ev_ov is ev_b for ev_ov, _ in overlapping_incompatible):
                overlapping_incompatible.append((ev_b, incomp_ps))
        if snapped_t <= last_shift_tick:
            snapped_t = min(t_change, last_shift_tick + GRID_16TH)
        if snapped_t > t_change:
            snapped_t = t_change

        # Clamp any incompatible earlier sustain that would cross `snapped_t` outside `[lo_n, hi_n]`
        for ev_ov, incomp_ps in overlapping_incompatible:
            clamp_rel = max(int(ev_ov.tick_start) + 30, int(snapped_t) - 30)
            if (clamp_rel - int(ev_ov.tick_start)) <= 240:
                clamp_rel = max(int(ev_ov.tick_start) + 30, min(clamp_rel, int(ev_ov.tick_start) + TAP_GATE_TICKS))
            for p_ov in incomp_ps:
                prev_end_ov = _ev_pitch_end_tick(ev_ov, p_ov)
                if prev_end_ov > clamp_rel:
                    ev_ov.pro_pitch_ends[int(p_ov)] = int(clamp_rel)
            if all(int(p) in incomp_ps for p in ev_ov.pitches) and int(ev_ov.tick_end) > clamp_rel:
                ev_ov.tick_end = int(clamp_rel)

        if snapped_t == 0:
            shifts[0] = (0, nxt_vp)
        else:
            shifts.append((int(snapped_t), nxt_vp))
            last_shift_tick = int(snapped_t)
        cur_vp = nxt_vp

    return shifts


def apply_pro_keys_broken_chords_and_sustains(
    events: List[KeyEvent],
    tick_to_bpm_fn: Callable[[int], float],
    max_active_notes: int = 4,
    max_active_span: int = 12,
) -> None:
    """
    Part 1C (v5.5.0): Enforce `PART REAL_KEYS_X` broken-chord & sustain release gap rules:
      - Up to `max_active_notes` overlapping broken-chord notes within `max_active_span` semitones.
      - `120`-tick single-note release gap and `240`-tick chord sustain release gap.
      - Never leaves stubby `(120, 240]` non-sustained durations.
    """
    n_ev = len(events)
    if n_ev == 0:
        return

    eff_max_notes = max(1, int(max_active_notes))
    eff_max_span = max(0, int(max_active_span))
    single_gap = GRID_16TH  # 120 ticks
    for i, ev in enumerate(events):
        ev.pro_pitch_ends = {}
        bpm = float(tick_to_bpm_fn(ev.tick_start))
        chord_gap = max(GRID_8TH, 360 if bpm > 145.0 else GRID_8TH)
        min_sustain = 600 if bpm > 160.0 else (360 if bpm > 100.0 else 240)
        next_start = int(events[i + 1].tick_start) if (i + 1) < n_ev else (int(ev.tick_end) + 960)
        is_chord = len(ev.pitches) > 1
        next_is_chord = (len(events[i + 1].pitches) > 1) if (i + 1) < n_ev else False

        for p in ev.pitches:
            can_overlap = (
                (eff_max_notes > 1)
                and (not is_chord)
                and (not ev.is_grace_note)
                and (not next_is_chord)
                and ((i + 1) < n_ev)
                and (p not in events[i + 1].pitches)
                and ((int(ev.tick_end) - next_start) >= GRID_8TH)
            )
            if can_overlap:
                limit_end = int(ev.tick_end)
                active_set = {int(p)}
                look_max = min(n_ev, i + eff_max_notes + 1)
                for j in range(i + 1, look_max):
                    fut = events[j]
                    if len(fut.pitches) > 1:
                        limit_end = min(limit_end, int(fut.tick_start) - chord_gap)
                        break
                    fut_p = int(fut.pitches[0])
                    if fut_p == p:
                        limit_end = min(limit_end, int(fut.tick_start) - single_gap)
                        break
                    cand_set = active_set | {fut_p}
                    if len(cand_set) > eff_max_notes or (max(cand_set) - min(cand_set)) > eff_max_span:
                        limit_end = min(limit_end, int(fut.tick_start) - single_gap)
                        break
                    active_set = cand_set
                    if j == i + eff_max_notes:
                        limit_end = min(limit_end, int(fut.tick_start) - single_gap)
                        break
                max_end = limit_end
            else:
                req_gap = chord_gap if (is_chord or next_is_chord) else single_gap
                max_end = next_start - req_gap

            actual_end = min(int(ev.tick_end), int(max_end))
            dur = actual_end - int(ev.tick_start)
            if ev.is_grace_note or dur <= max(min_sustain, 240) or (is_chord and dur <= GRID_4TH):
                tap_end = min(next_start - 15, int(ev.tick_start) + TAP_GATE_TICKS)
                ev.pro_pitch_ends[int(p)] = max(int(ev.tick_start) + 30, tap_end)
            else:
                ev.pro_pitch_ends[int(p)] = int(actual_end)


def _clamp_pro_keys_sustains_to_shifts(
    events: List[KeyEvent],
    shifts: List[Tuple[int, int]],
) -> None:
    """Clamp any Pro Keys sustain extending past a subsequent incompatible range-shift marker."""
    if not events or not shifts:
        return
    for shift_t, vp in shifts:
        s_t = int(shift_t)
        if s_t <= 0 or vp not in PRO_KEYS_VIEWPORTS:
            continue
        lo_n, hi_n, _ = PRO_KEYS_VIEWPORTS[vp]
        for ev in events:
            t0 = int(ev.tick_start)
            if t0 >= s_t:
                continue
            clamp_rel = max(t0 + 30, s_t - 30)
            if (clamp_rel - t0) <= 240:
                clamp_rel = max(t0 + 30, min(clamp_rel, t0 + TAP_GATE_TICKS))
            for p in ev.pitches:
                if not (lo_n <= int(p) <= hi_n):
                    cur_end = int(ev.pro_pitch_ends.get(int(p), ev.tick_end))
                    if cur_end > clamp_rel:
                        ev.pro_pitch_ends[int(p)] = int(clamp_rel)
            if ev.pitches and all(not (lo_n <= int(p) <= hi_n) for p in ev.pitches) and int(ev.tick_end) > clamp_rel:
                ev.tick_end = int(clamp_rel)


def compute_harmonic_sieve_salience(
    attack_spec: np.ndarray,
    strike_dS: np.ndarray,
    min_bin: int = 12,
    max_bin: int = 43,
    rh_ref: float = 1.0,
    lh_ref: float = 1.0,
) -> np.ndarray:
    """
    v5.5.1 Harmonic-Sieve Fundamental Scoring (`MIDI 48..79`, `C3-G5` = bins `12..43`):
      - Combines fresh hammer attack `strike_dS[b]` and fundamental CQT energy `C[b]`
        plus weighted octave/fifth partials (`+ 0.45 * C[b + 12] + 0.25 * C[b + 19]`).
      - Penalizes any candidate bin `b` that is `+12`, `+19`, or `+24` semitones above
        a stronger simultaneous fundamental.
      - Never selects upper overtones (`MIDI 80..107`, bins `44..71`).
    """
    n_bins = len(attack_spec)
    lo_b = max(0, min(int(min_bin), n_bins - 1))
    hi_b = max(lo_b, min(int(max_bin), min(43, n_bins - 1)))

    sal = np.zeros(n_bins, dtype=np.float64)
    norm_c = np.zeros(n_bins, dtype=np.float64)
    safe_rh = max(float(rh_ref), 1e-5)
    safe_lh = max(float(lh_ref), 1e-5)
    for b in range(0, hi_b + 1):
        norm_c[b] = float(attack_spec[b]) / (safe_rh if b >= 16 else safe_lh)

    band_peak = float(np.max(norm_c[lo_b : hi_b + 1])) if hi_b >= lo_b else 0.0
    if band_peak <= 1e-6:
        return sal

    raw_all = np.zeros(n_bins, dtype=np.float64)
    for b in range(0, hi_b + 1):
        c0 = float(attack_spec[b])
        c12 = float(attack_spec[b + 12]) if (b + 12) < n_bins else 0.0
        c19 = float(attack_spec[b + 19]) if (b + 19) < n_bins else 0.0
        ref_b = safe_rh if b >= 16 else safe_lh
        harm_e = (c0 + 0.45 * c12 + 0.25 * c19) / ref_b
        ds_b = float(strike_dS[b])
        strike_w = (1.15 + 0.22 * min(ds_b, 14.0)) if ds_b >= 2.0 else (0.42 + 0.14 * max(ds_b, 0.0))
        sky_tie = 1.0 + 0.008 * float(max(0, b - lo_b))
        raw_all[b] = harm_e * strike_w * sky_tie

    for b in range(lo_b, hi_b + 1):
        if norm_c[b] < 0.16 * band_peak:
            continue
        # Candidate fundamental must be a genuine spectral peak (never a monotonically decaying CQT filter skirt
        # spilling upward from a louder lower note below `lo_b`)
        amp_b = float(attack_spec[b])
        if b > 0 and amp_b < 0.97 * float(attack_spec[b - 1]):
            continue
        if (b + 1) < n_bins and amp_b < 0.97 * float(attack_spec[b + 1]) and (b == 0 or float(attack_spec[b - 1]) <= amp_b):
            continue
        if b > 0 and lo_b > 0 and (b - lo_b) <= 5:
            below_pk = float(np.max(attack_spec[max(0, lo_b - 6) : lo_b]))
            if below_pk > 1.35 * amp_b and all(float(attack_spec[k]) <= 1.02 * float(attack_spec[k - 1]) for k in range(lo_b, b + 1)):
                continue
        score_b = raw_all[b]
        for iv in (12, 19, 24):
            r = b - iv
            if r < 0:
                continue
            if r >= lo_b:
                has_indep_strike = (
                    float(strike_dS[b]) >= max(3.5, 0.85 * float(strike_dS[r]))
                    and amp_b >= 0.72 * float(attack_spec[r])
                )
                if raw_all[r] > 1.02 * raw_all[b] and not has_indep_strike:
                    score_b *= 0.22
            else:
                # Below playable band (LH bass): low-frequency CQT windows are 2x-4x wider in time,
                # so compare raw CQT amplitude directly (`attack_spec[r] >= 1.65 * attack_spec[b]`).
                if float(attack_spec[r]) >= 1.65 * amp_b:
                    score_b *= 0.04
        sal[b] = score_b

    return sal


def track_piano_melody_viterbi(candidates: List[dict]) -> List[int]:
    """
    v5.5.1 Melodic Continuity Tracker (Viterbi Pitch Tracking Before Lane Mapping):
      - Tracks a continuous monophonic Lead Melody Skyline (`melody_pitch`) across onsets.
      - Applies a proximity bonus to candidate peaks within `<= 7` semitones of the previous
        `melody_pitch` and penalizes erratic `> 12`-semitone leaps by `0.55x` unless the new
        register is `>= 2.0x` stronger than any candidate within `<= 12` semitones of `prev_pitch`.
    """
    n_c = len(candidates)
    if n_c == 0:
        return []

    cand_lists: List[List[Tuple[int, float, float]]] = []
    for rc in candidates:
        sal = rc["sieve_sal"]
        lo_b = int(rc["min_bin"])
        hi_b = int(rc["max_bin"])
        sl = sal[lo_b : hi_b + 1]
        top_v = float(np.max(sl)) if sl.size > 0 else 0.0
        if top_v <= 1e-8:
            fb_p = int(36 + lo_b)
            cand_lists.append([(fb_p, 1.0, 1e-6)])
            continue
        pks, _ = find_peaks(sl, height=top_v * 0.28, distance=1)
        bins_set = {int(lo_b + int(p)) for p in pks}
        bins_set.add(int(lo_b + int(np.argmax(sl))))
        top_bins = sorted(bins_set, key=lambda b: float(sal[b]), reverse=True)[:5]
        cand_lists.append([(36 + b, float(sal[b]) / top_v, float(sal[b])) for b in top_bins])

    dp: List[np.ndarray] = [np.zeros(len(cl), dtype=np.float64) for cl in cand_lists]
    ptr: List[np.ndarray] = [np.zeros(len(cl), dtype=np.int64) for cl in cand_lists]

    for k_i, (_p0, norm0, _raw0) in enumerate(cand_lists[0]):
        dp[0][k_i] = norm0

    for t in range(1, n_c):
        dt_ticks = float(candidates[t]["raw_tick"]) - float(candidates[t - 1]["raw_tick"])
        cur_cands = cand_lists[t]
        prv_cands = cand_lists[t - 1]
        sal_t = candidates[t]["sieve_sal"]
        lo_t = int(candidates[t]["min_bin"])
        hi_t = int(candidates[t]["max_bin"])

        for k_cur, (p_cur, norm_cur, raw_cur) in enumerate(cur_cands):
            best_score = -1e18
            best_prv = 0
            for k_prv, (p_prv, _norm_prv, _raw_prv) in enumerate(prv_cands):
                if dt_ticks > 2.0 * TICKS_PER_MEASURE:
                    mult = 1.0
                else:
                    dp_st = abs(int(p_cur) - int(p_prv))
                    if dp_st <= 7:
                        mult = 1.24 - 0.015 * float(dp_st)
                    elif dp_st <= 12:
                        mult = 0.96
                    else:
                        nb_lo = max(lo_t, (p_prv - 12) - 36)
                        nb_hi = min(hi_t, (p_prv + 12) - 36)
                        near_max = float(np.max(sal_t[nb_lo : nb_hi + 1])) if nb_hi >= nb_lo else 0.0
                        if raw_cur >= 2.0 * max(near_max, 1e-8):
                            mult = 0.95
                        else:
                            mult = 0.55
                cand_val = dp[t - 1][k_prv] + norm_cur * mult
                if cand_val > best_score:
                    best_score = cand_val
                    best_prv = k_prv
            dp[t][k_cur] = best_score
            ptr[t][k_cur] = best_prv

    out_pitches = [60] * n_c
    cur_idx = int(np.argmax(dp[n_c - 1]))
    for t in range(n_c - 1, -1, -1):
        out_pitches[t] = int(cand_lists[t][cur_idx][0])
        cur_idx = int(ptr[t][cur_idx])
    return out_pitches


def extract_playable_keys_cqt(
    y_keys: np.ndarray,
    sr: int,
    time_to_tick_fn: Callable[[float], int],
    tick_to_bpm_fn: Callable[[int], float],
    y_guitar: Optional[np.ndarray] = None,
    y_other: Optional[np.ndarray] = None,
    mix_rms: Optional[np.ndarray] = None,
    mix_floor: float = 0.0,
    delta: float = 0.145,
    wait: int = 3,
    active_bass_pitches_by_bar: Optional[Dict[int, List[int]]] = None,
    keys_mode: str = "auto",
    y_fold_guitar: Optional[np.ndarray] = None,
    y_reclaim_drums: Optional[np.ndarray] = None,
    flatness_relax: float = 0.0,
    keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    pro_keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> List[KeyEvent]:
    """
    v5.5.1 Melody-First Piano & Synth Extractor:
      1. Breathable onset density (`1.35 - 2.15` active onsets/sec, `delta >= 0.14` / `>= 0.125`, `wait >= 3`)
         + 8th-note (`240`-tick) default quantization + Strict 16th/Triplet Gate (`dS_pos > 1.85x` local
         2-measure median AND `pitch_cur != pitch_prev`) + measure-gated `other.wav >= 300 Hz` blending.
      2. Harmonic-Sieve fundamental extraction strictly in `C3-G5` (`MIDI 48..79`, falling back to `C2-B2`
         `MIDI 36..47` ONLY after `>= 1` full measure of `48..79` silence) + Viterbi Melodic Continuity
         Tracker + `>= 1920`-tick RH-silence guard preventing LH (`< MIDI 52`) bass interleaving.
      3. Preserves un-folded `melody_pitch` (`raw_pitches[-1]`) separately from Pro Keys `pitches` (`48..72`).
      4. `>= 85%` single notes, strict `<= 15%` 2-note dyads (`% 480 == 0`, `>= 960`t cooldown, `>= 240`t
         clearance, `3..9` semitones, `dS_pos[p2] >= 0.72 * dS_pos[mel]`, `rms >= 1.15x` median), and
         `<= 5` fortissimo downbeat 3-note triads (`<= 1` per 8 bars, `% 1920 == 0`, `rms >= 1.65x` median).
    """
    del active_bass_pitches_by_bar
    k_dial = clamp_instrument_dial(keys_dial)
    pk_dial = clamp_instrument_dial(pro_keys_dial)
    k_params = resolve_instrument_dial_params("KEYS_5LANE", k_dial)
    nps_scale = float(k_params["nps_scale"])
    allow_5lane_triads = bool(k_params["allow_5lane_triads"])
    cqt_max_chord_ratio = float(k_params["cqt_max_chord_ratio"])
    cqt_max_triads = int(k_params["cqt_max_triads"])

    mode_norm = str(keys_mode or "auto").strip().lower()
    is_synth_lead = mode_norm == "synth_lead"
    eff_flat_relax = max(float(flatness_relax), 0.40 if is_synth_lead else 0.0)

    has_piano_sig = (y_keys is not None) and (y_keys.size > 0) and (float(np.sqrt(np.mean(y_keys ** 2))) >= 1e-4)
    has_other_sig = (y_other is not None) and (y_other.size > 0) and (float(np.sqrt(np.mean(y_other ** 2))) >= 1e-4)
    has_fold_gtr = (
        (y_fold_guitar is not None)
        and (y_fold_guitar.size > 0)
        and (float(np.sqrt(np.mean(y_fold_guitar ** 2))) >= 1e-4)
    )
    if not has_piano_sig and not has_other_sig and not has_fold_gtr:
        return []

    y_composite, y_piano_clean, y_other_clean = reconstruct_keys_waveform_time_domain(
        y_piano=y_keys,
        y_other=y_other,
        y_guitar=y_guitar,
        y_fold_guitar=y_fold_guitar,
        sr=sr,
        fold_guitar_into_keys=has_fold_gtr,
        is_synth_lead=is_synth_lead,
        time_to_tick_fn=time_to_tick_fn,
    )
    if y_composite.size == 0 or float(np.sqrt(np.mean(y_composite ** 2))) < 1e-4:
        return []

    hop_length = HOP_LENGTH
    fmin_c2 = float(librosa.note_to_hz("C2"))
    C_keys = np.abs(
        librosa.cqt(
            y=y_composite,
            sr=sr,
            hop_length=hop_length,
            fmin=fmin_c2,
            n_bins=72,
            bins_per_octave=12,
        )
    ).astype(np.float32)

    if has_piano_sig and y_piano_clean.size > 0:
        C_piano = np.abs(
            librosa.cqt(
                y=y_piano_clean,
                sr=sr,
                hop_length=hop_length,
                fmin=fmin_c2,
                n_bins=72,
                bins_per_octave=12,
            )
        ).astype(np.float32)
    else:
        C_piano = np.zeros_like(C_keys)

    nf_p = min(C_keys.shape[1], C_piano.shape[1])
    if nf_p > 0:
        C_keys[:, :nf_p] = np.maximum(C_keys[:, :nf_p], C_piano[:, :nf_p])

    # Non-destructive Cross-Stem Coincidence Arbiter: only attenuate other.wav-contributed bins
    # when piano.wav is locally silent at that bin AND guitar.wav has a stronger coincident onset.
    # Skip in `synth_lead` mode where `other.wav` IS PART KEYS and piano.wav is intentionally silent.
    if (not has_fold_gtr) and (not is_synth_lead) and y_guitar is not None and y_guitar.size > 0 and y_other_clean is not None:
        yg_pad = _pad_to_len(y_guitar, len(y_composite))
        if float(np.sqrt(np.mean(yg_pad ** 2))) >= 1e-4:
            C_gtr = np.abs(
                librosa.cqt(
                    y=yg_pad,
                    sr=sr,
                    hop_length=hop_length,
                    fmin=fmin_c2,
                    n_bins=72,
                    bins_per_octave=12,
                )
            ).astype(np.float32)
            nf = min(C_keys.shape[1], C_piano.shape[1], C_gtr.shape[1])
            if nf > 2:
                p_peak = float(np.max(C_piano[:, :nf])) if np.max(C_piano[:, :nf]) > 0 else 0.0
                piano_bin_silent = C_piano[:, :nf] < max(1.5e-4, 0.06 * p_peak)

                G_db = librosa.amplitude_to_db(np.maximum(C_gtr[:, :nf], 1e-7), ref=max(float(np.max(C_gtr)), 1e-5))
                K_db = librosa.amplitude_to_db(np.maximum(C_keys[:, :nf], 1e-7), ref=max(float(np.max(C_keys)), 1e-5))
                dG = np.zeros_like(G_db)
                dK = np.zeros_like(K_db)
                dG[:, 1:] = np.maximum(0.0, G_db[:, 1:] - G_db[:, :-1])
                dK[:, 1:] = np.maximum(0.0, K_db[:, 1:] - K_db[:, :-1])
                dG_win = maximum_filter1d(dG, size=3, axis=1, mode="nearest")
                dK_win = maximum_filter1d(dK, size=3, axis=1, mode="nearest")

                gtr_coincident_stronger = (
                    piano_bin_silent
                    & (C_gtr[:, :nf] >= 0.90 * C_keys[:, :nf])
                    & (dG_win > 1.08 * (dK_win + 0.5))
                )
                C_keys[:, :nf] = np.where(
                    gtr_coincident_stronger,
                    np.maximum(C_piano[:, :nf], 0.15 * C_keys[:, :nf]),
                    C_keys[:, :nf],
                )

    if float(np.max(C_keys)) < 1e-5:
        return []

    onset_env, dS_pos, _S_db, active_frame_mask = compute_per_key_hammer_flux(
        C_keys, sr=sr, hop_length=hop_length
    )

    if y_reclaim_drums is not None and y_reclaim_drums.size > 128:
        y_drm_hp = _bandpass_keys(y_reclaim_drums, sr, 800.0, 4800.0)
        drm_oenv = librosa.onset.onset_strength(y=y_drm_hp, sr=sr, hop_length=hop_length)
        nd = min(len(onset_env), len(drm_oenv))
        if nd > 0 and float(np.max(drm_oenv[:nd])) > 1e-5:
            drm_norm = drm_oenv[:nd] / float(np.percentile(drm_oenv[:nd], 98) + 1e-6)
            onset_env[:nd] = onset_env[:nd] + 0.20 * np.clip(drm_norm, 0.0, 1.5) * active_frame_mask[:nd].astype(np.float64)

    est_bpm = float(np.clip(tick_to_bpm_fn(TICKS_PER_MEASURE * 4), 60.0, 240.0))
    onset_frames, _cal_delta, _cal_info = auto_calibrate_keys_onsets(
        onset_env=onset_env,
        sr=sr,
        hop_length=hop_length,
        active_frame_mask=active_frame_mask,
        keys_mode=mode_norm,
        fold_guitar_into_keys=has_fold_gtr,
        base_delta=float(delta),
        wait=max(3, int(wait)),
        median_bpm=est_bpm,
        keys_dial=k_dial,
    )
    if is_synth_lead and y_composite.size >= 512:
        y_synth_band = _bandpass_keys(y_composite, sr, 120.0, 4200.0)
        synth_oenv = librosa.onset.onset_strength(y=y_synth_band, sr=sr, hop_length=hop_length)
        synth_rms = librosa.feature.rms(y=y_synth_band, hop_length=hop_length)[0]
        ns_o = min(len(onset_env), len(synth_oenv), len(synth_rms), len(active_frame_mask))
        if ns_o > 0:
            s_act_mask = active_frame_mask[:ns_o] & (synth_oenv[:ns_o] > 1e-5)
            r_act_mask = active_frame_mask[:ns_o] & (synth_rms[:ns_o] > 1e-4)
            if int(np.sum(s_act_mask)) >= 8 and int(np.sum(r_act_mask)) >= 8:
                s_p90 = float(np.percentile(synth_oenv[:ns_o][s_act_mask], 90))
                r_med = float(np.median(synth_rms[:ns_o][r_act_mask]))
                if s_p90 > 1e-5 and r_med > 1e-5:
                    s_norm = np.clip(synth_oenv[:ns_o] / s_p90, 0.0, 2.5)
                    atk5_rms = maximum_filter1d(synth_rms[:ns_o], size=5, origin=-2, mode="nearest")
                    stab_pks = librosa.onset.onset_detect(
                        onset_envelope=s_norm,
                        sr=sr,
                        hop_length=hop_length,
                        backtrack=False,
                        delta=0.18,
                        wait=5,
                        units="frames",
                    )
                    min_sf = int(round(FIRST_GEM_MIN_SEC * float(sr) / float(hop_length)))
                    merged_of = [int(f) for f in onset_frames]
                    added_stabs = 0
                    for f_s in stab_pks:
                        fi = int(np.clip(f_s, 0, ns_o - 1))
                        if fi < min_sf or not bool(active_frame_mask[fi]):
                            continue
                        r_atk = float(atk5_rms[fi])
                        sn_val = float(s_norm[fi])
                        is_loud_stab = (r_atk >= 0.85 * r_med) and (sn_val >= 1.22)
                        is_dynamic_stab = (r_atk >= 0.40 * r_med) and (sn_val >= 1.42)
                        if not (is_loud_stab or is_dynamic_stab):
                            continue
                        early_idx = next(
                            (
                                idx_e
                                for idx_e, ex_f in enumerate(merged_of)
                                if 0 < (fi - ex_f) <= 3 and float(s_norm[ex_f]) < 0.85
                            ),
                            None,
                        )
                        if (
                            early_idx is not None
                            and sn_val >= 1.50
                            and not any(idx_e != early_idx and abs(fi - ex_f) <= 4 for idx_e, ex_f in enumerate(merged_of))
                        ):
                            merged_of[early_idx] = fi
                            onset_env[fi] = max(float(onset_env[fi]), sn_val)
                            added_stabs += 1
                            continue
                        if any(abs(fi - ex_f) <= 4 for ex_f in merged_of):
                            continue
                        merged_of.append(fi)
                        onset_env[fi] = max(float(onset_env[fi]), sn_val)
                        added_stabs += 1

                    # A. Legato Chroma Chord-Change Rescue (organ finger shifts keeping shared tones ringing)
                    chroma_k = librosa.feature.chroma_cqt(
                        C=C_keys[: min(60, C_keys.shape[0]), :ns_o],
                        sr=sr,
                        hop_length=hop_length,
                    )
                    cdist = np.zeros(ns_o, dtype=np.float64)
                    for fc in range(4, ns_o - 3):
                        c_pre = np.mean(chroma_k[:, fc - 4 : fc], axis=1)
                        c_cur = np.mean(chroma_k[:, fc : fc + 4], axis=1)
                        dn = float(np.linalg.norm(c_pre) * np.linalg.norm(c_cur))
                        if dn > 1e-8:
                            cdist[fc] = max(0.0, 1.0 - float(np.dot(c_pre, c_cur) / dn))

                    chg_pks, _ = find_peaks(
                        cdist,
                        height=0.095,
                        prominence=0.045,
                        distance=max(8, int(round(0.35 * float(sr) / float(hop_length)))),
                    )
                    for fc_p in chg_pks:
                        fi = int(np.clip(fc_p, 0, ns_o - 1))
                        if fi < min_sf or not bool(active_frame_mask[fi]):
                            continue
                        r_atk = float(atk5_rms[fi])
                        cd_val = float(cdist[fi])
                        is_loud_chg = (r_atk >= 0.80 * r_med) and (cd_val >= 0.095)
                        is_dynamic_chg = (r_atk >= 0.45 * r_med) and (cd_val >= 0.16)
                        if not (is_loud_chg or is_dynamic_chg):
                            continue
                        if any(abs(fi - ex_f) <= 6 for ex_f in merged_of):
                            continue
                        merged_of.append(fi)
                        onset_env[fi] = max(float(onset_env[fi]), 1.50)
                        added_stabs += 1

                    # B. Loud & Dynamic Sustained-Organ Drought-Bridge Rescue (multi-second vamps & final swells)
                    sorted_m = sorted(set(merged_of))
                    loud_idx = np.where((np.arange(ns_o) >= min_sf) & (atk5_rms >= 0.75 * r_med))[0]
                    tail_end_f = int(loud_idx[-1]) if loud_idx.size > 0 else -1
                    gap_pairs: List[Tuple[int, int, bool]] = []
                    for g_i in range(len(sorted_m) - 1):
                        gap_pairs.append((sorted_m[g_i], sorted_m[g_i + 1], False))
                    if sorted_m and tail_end_f > sorted_m[-1]:
                        gap_pairs.append((sorted_m[-1], tail_end_f, True))

                    pad_a = max(7, int(round(0.30 * float(sr) / float(hop_length))))
                    pad_b = max(6, int(round(0.25 * float(sr) / float(hop_length))))
                    tail_cap_f = int(round(2.5 * float(sr) / float(hop_length)))
                    for fa, fb, is_tail in gap_pairs:
                        gap_sec = float(fb - fa) * float(hop_length) / float(sr)
                        if gap_sec < 1.30:
                            continue
                        inner_lo = fa + pad_a
                        inner_hi = min(fb, fa + tail_cap_f) if is_tail else (fb - pad_b)
                        if inner_hi <= inner_lo:
                            continue
                        mean_inner_rms = float(np.mean(synth_rms[inner_lo:inner_hi]))
                        scores = s_norm[inner_lo:inner_hi] + 4.0 * cdist[inner_lo:inner_hi]
                        f_best = inner_lo + int(np.argmax(scores))
                        r_best = float(atk5_rms[f_best])
                        is_loud_drought = (
                            mean_inner_rms >= 0.80 * r_med
                            and r_best >= 0.80 * r_med
                            and (float(s_norm[f_best]) >= 0.98 or float(cdist[f_best]) >= 0.065)
                        )
                        is_dynamic_drought = (
                            gap_sec >= 1.75
                            and mean_inner_rms >= 0.45 * r_med
                            and r_best >= 0.45 * r_med
                            and (float(s_norm[f_best]) >= 1.15 or float(cdist[f_best]) >= 0.12)
                        )
                        if (
                            (is_loud_drought or is_dynamic_drought)
                            and bool(active_frame_mask[f_best])
                            and not any(abs(f_best - ex_f) <= 6 for ex_f in merged_of)
                        ):
                            merged_of.append(f_best)
                            onset_env[f_best] = max(float(onset_env[f_best]), 1.45)
                            added_stabs += 1

                    if added_stabs > 0:
                        onset_frames = np.array(sorted(set(merged_of)), dtype=np.int64)
    if len(onset_frames) == 0:
        return []

    # Coalesce rolled chords (<= 35 ms) into a single energy-weighted onset timestamp
    times = librosa.frames_to_time(np.arange(C_keys.shape[1]), sr=sr, hop_length=hop_length)
    coalesced_clusters: List[Tuple[float, int, int]] = []
    c_frames = [int(np.clip(onset_frames[0], 0, C_keys.shape[1] - 1))]
    for f_raw in onset_frames[1:]:
        f_c = int(np.clip(f_raw, 0, C_keys.shape[1] - 1))
        if float(times[f_c] - times[c_frames[0]]) <= 0.035:
            c_frames.append(f_c)
        else:
            ws = np.array([max(float(onset_env[fi]), 1e-4) for fi in c_frames], dtype=np.float64)
            ts_c = np.array([float(times[fi]) for fi in c_frames], dtype=np.float64)
            coalesced_clusters.append((float(np.sum(ts_c * ws) / np.sum(ws)), min(c_frames), max(c_frames)))
            c_frames = [f_c]
    if c_frames:
        ws = np.array([max(float(onset_env[fi]), 1e-4) for fi in c_frames], dtype=np.float64)
        ts_c = np.array([float(times[fi]) for fi in c_frames], dtype=np.float64)
        coalesced_clusters.append((float(np.sum(ts_c * ws) / np.sum(ws)), min(c_frames), max(c_frames)))

    flat_env = librosa.feature.spectral_flatness(y=y_composite, hop_length=hop_length)[0]
    max_allowed_flatness = 0.30 / max(0.25, 1.0 - eff_flat_relax)

    # Independent hand amplitude floors/references over LH (bins 0..15 = 36..51) & RH (bins 16..43 = 52..79)
    win_hand = max(5, int(round(3.0 * sr / hop_length)))
    lh_col = np.max(C_keys[:16, :], axis=0)
    rh_col = np.max(C_keys[16:44, :], axis=0)
    mel_col = np.max(C_keys[12:44, :], axis=0)

    lh_act = lh_col[lh_col > 1e-4]
    rh_act = rh_col[rh_col > 1e-4]
    mel_act = mel_col[mel_col > 1e-4]

    global_cqt_pk = float(np.max(C_keys))
    lh_fl = max(1e-3, 0.20 * float(np.percentile(lh_act, 90)), 0.035 * global_cqt_pk) if lh_act.size > 0 else 1e-3
    rh_fl = max(1e-3, 0.20 * float(np.percentile(rh_act, 92))) if rh_act.size > 0 else 1e-3
    rh_spec_floor = max(2e-4, float(np.percentile(rh_act, 15)) * 0.25, 0.015 * ( float(np.percentile(rh_act, 95)) if rh_act.size > 0 else 0.0 )) if rh_act.size > 0 else 2e-4
    mel_spec_floor = max(2e-4, float(np.percentile(mel_act, 10)) * 0.22) if mel_act.size > 0 else 2e-4
    low_spec_floor = max(2e-4, float(np.percentile(lh_act, 10)) * 0.22) if lh_act.size > 0 else 2e-4

    local_ref_lh = np.maximum(lh_fl, maximum_filter1d(lh_col, size=win_hand, mode="nearest"))
    local_ref_rh = np.maximum(rh_fl, maximum_filter1d(rh_col, size=win_hand, mode="nearest"))

    # Pass 1: Harmonic-Sieve candidate extraction with strict >= 1920-tick RH-silence guard
    raw_candidates: List[dict] = []
    last_rh_active_tick: float = -1e9       # Last tick where RH (>= MIDI 52, bins 16..43) was active
    last_c3_g5_active_tick: float = -1e9    # Last tick where C3..G5 (MIDI 48..79, bins 12..43) was active

    for idx_c, (raw_t_start, f_lo, f_hi) in enumerate(coalesced_clusters):
        if raw_t_start < FIRST_GEM_MIN_SEC:
            continue
        if mix_rms is not None and len(mix_rms) > 0:
            mf0 = max(0, min(f_lo, len(mix_rms) - 1))
            mf1 = min(len(mix_rms), mf0 + 4)
            if float(np.max(mix_rms[mf0:mf1])) < mix_floor * 1.15:
                continue
        if f_lo < len(flat_env):
            loc_flat = float(np.median(flat_env[f_lo : min(len(flat_env), f_hi + 3)]))
            if loc_flat > max_allowed_flatness:
                continue

        f_next = coalesced_clusters[idx_c + 1][1] if (idx_c + 1) < len(coalesced_clusters) else min(C_keys.shape[1], f_lo + 80)
        f_end_search = max(f_hi + 2, min(C_keys.shape[1], f_next))
        if f_end_search <= f_lo:
            continue

        attack_spec = np.percentile(C_keys[:, f_lo : min(f_end_search, f_hi + 5)], 80, axis=1)
        strike_dS = np.max(dS_pos[:, max(0, f_lo - 1) : min(C_keys.shape[1], f_hi + 3)], axis=1)
        raw_tick = float(time_to_tick_fn(raw_t_start))

        rh_ref_here = float(local_ref_rh[f_lo])
        lh_ref_here = float(local_ref_lh[f_lo])

        # Capture Left-Hand (< MIDI 52 = bins 0..15) animation notes folded into 48..64
        lh_anim_folded: List[int] = []
        if float(np.max(attack_spec[:16])) >= low_spec_floor:
            pks_lh, _ = find_peaks(attack_spec[:16], height=float(np.max(attack_spec[:16])) * 0.42, distance=2)
            lh_bins = list(pks_lh) if len(pks_lh) > 0 else [int(np.argmax(attack_spec[:16]))]
            for lb in lh_bins:
                pf = 36 + int(lb)
                while pf < 48:
                    pf += 12
                while pf > 64 and pf - 12 >= 48:
                    pf -= 12
                lh_anim_folded.append(int(np.clip(pf, 48, 64)))
            lh_anim_folded = sorted(set(lh_anim_folded))[:3]

        # Check genuine Right-Hand (>= MIDI 52, bins 16..43) note presence (excluding LH bass harmonics & CQT skirt)
        rh_clean_amp = 0.0
        rh_clean_dS = 0.0
        below_16_pk = float(np.max(attack_spec[10:16])) if len(attack_spec) >= 16 else 0.0
        for b_rh in range(16, min(44, len(attack_spec))):
            amp_b = float(attack_spec[b_rh])
            # Must be a local spectral peak (not a monotonically decaying CQT skirt from < MIDI 52)
            if amp_b < 0.97 * float(attack_spec[b_rh - 1]):
                continue
            if (b_rh + 1) < len(attack_spec) and amp_b < 0.97 * float(attack_spec[b_rh + 1]):
                continue
            if b_rh <= 21 and below_16_pk > 1.35 * amp_b and all(float(attack_spec[k]) <= 1.02 * float(attack_spec[k - 1]) for k in range(16, b_rh + 1)):
                continue
            is_lh_partial = any(
                (b_rh - iv) >= 0
                and (b_rh - iv) < 16
                and float(attack_spec[b_rh - iv]) >= 1.65 * amp_b
                for iv in (12, 19, 24)
            )
            if is_lh_partial:
                continue
            if amp_b > rh_clean_amp:
                rh_clean_amp = amp_b
            if float(strike_dS[b_rh]) > rh_clean_dS and amp_b >= rh_spec_floor:
                rh_clean_dS = float(strike_dS[b_rh])

        rh_has_note = (rh_clean_amp >= max(rh_spec_floor, 0.14 * rh_ref_here)) and (
            rh_clean_dS >= 1.8 or rh_clean_amp >= 0.30 * rh_ref_here
        )

        c3_g5_peak_amp = float(np.max(attack_spec[12:44]))
        c3_g5_has_note = c3_g5_peak_amp >= max(mel_spec_floor, 0.14 * min(rh_ref_here, lh_ref_here))

        is_lh_handoff = False
        if rh_has_note:
            min_bin, max_bin = 16, 43
            sieve_sal = compute_harmonic_sieve_salience(
                attack_spec, strike_dS, min_bin=min_bin, max_bin=max_bin, rh_ref=rh_ref_here, lh_ref=lh_ref_here
            )
            if float(np.max(sieve_sal[min_bin : max_bin + 1])) <= 1e-6:
                continue
            last_rh_active_tick = raw_tick
            last_c3_g5_active_tick = raw_tick
        else:
            # Right Hand (>= MIDI 52) is silent at this onset.
            # Fix 2: Do NOT promote or chart Left-Hand (< MIDI 52) notes unless RH (>= MIDI 52)
            # has been completely silent for >= 1 full measure (1920 ticks)!
            if (raw_tick - last_rh_active_tick) < float(TICKS_PER_MEASURE):
                if raw_candidates and lh_anim_folded:
                    raw_candidates[-1]["lh_anim"] = sorted(set(raw_candidates[-1]["lh_anim"] + lh_anim_folded))[:3]
                continue

            if c3_g5_has_note:
                min_bin, max_bin = 12, 15
                last_c3_g5_active_tick = raw_tick
            elif (raw_tick - last_c3_g5_active_tick) >= float(TICKS_PER_MEASURE) and float(np.max(attack_spec[:12])) >= low_spec_floor:
                # Fallback to C2..B2 (MIDI 36..47 = bins 0..11) ONLY after >= 1 full measure of 48..79 silence
                min_bin, max_bin = 0, 11
            else:
                continue

            sieve_sal = compute_harmonic_sieve_salience(
                attack_spec, strike_dS, min_bin=min_bin, max_bin=max_bin, rh_ref=rh_ref_here, lh_ref=lh_ref_here
            )
            if float(np.max(sieve_sal[min_bin : max_bin + 1])) <= 1e-6:
                continue
            is_lh_handoff = True

        mel_energy = float(np.sqrt(np.sum(attack_spec[min_bin : max_bin + 1] ** 2)))
        raw_candidates.append(
            {
                "raw_tick": raw_tick,
                "f_lo": int(f_lo),
                "f_hi": int(f_hi),
                "min_bin": int(min_bin),
                "max_bin": int(max_bin),
                "attack_spec": attack_spec,
                "strike_dS": strike_dS,
                "sieve_sal": sieve_sal,
                "attack_rms": mel_energy,
                "onset_val": float(onset_env[f_lo]),
                "lh_anim": lh_anim_folded,
                "is_lh_handoff": bool(is_lh_handoff),
            }
        )

    if not raw_candidates:
        return []

    # Pass 2: Viterbi Melodic Continuity Tracker across candidate onsets
    tracked_mel_pitches = track_piano_melody_viterbi(raw_candidates)
    for rc, mp in zip(raw_candidates, tracked_mel_pitches):
        rc["melody_pitch"] = int(mp)
        mb = int(np.clip(int(mp) - 36, 0, C_keys.shape[0] - 1))
        rc["mel_bin"] = mb
        rc["mel_dS"] = float(max(rc["strike_dS"][mb], 0.85 * float(np.max(rc["strike_dS"][rc["min_bin"] : rc["max_bin"] + 1]))))
        rc["mel_sal"] = float(rc["sieve_sal"][mb])

    # Pass 3: 8th-Note Melodic Core (`240` ticks) + Strict 16th-Note (`120`t) / Triplet (`160`t) Gate
    by_beat: Dict[int, List[int]] = {}
    for idx_r, rc in enumerate(raw_candidates):
        b_num = int(round(rc["raw_tick"]) // TICKS_PER_BEAT)
        by_beat.setdefault(b_num, []).append(idx_r)

    for _b_num, r_idxs in by_beat.items():
        err_16 = sum(abs(raw_candidates[i]["raw_tick"] - round(raw_candidates[i]["raw_tick"] / float(GRID_16TH)) * GRID_16TH) for i in r_idxs)
        err_12 = sum(abs(raw_candidates[i]["raw_tick"] - round(raw_candidates[i]["raw_tick"] / float(GRID_12TH)) * GRID_12TH) for i in r_idxs)
        use_12 = (len(r_idxs) >= 2 and (err_12 + 10.0 * len(r_idxs)) < err_16) or (len(r_idxs) == 1 and (err_12 + 16.0) < err_16)
        fine_step = GRID_12TH if use_12 else GRID_16TH
        for i in r_idxs:
            raw_candidates[i]["fine_step"] = fine_step
            raw_candidates[i]["t_fine"] = int(round(raw_candidates[i]["raw_tick"] / float(fine_step)) * fine_step)
            raw_candidates[i]["t_8th"] = int(round(raw_candidates[i]["raw_tick"] / float(GRID_8TH)) * GRID_8TH)

    pos_dS_all = [rc["mel_dS"] for rc in raw_candidates if rc["mel_dS"] > 0.0]
    global_med_dS = float(np.median(pos_dS_all)) if pos_dS_all else 2.5

    kept_candidates: List[dict] = []
    for idx_r, rc in enumerate(raw_candidates):
        t_fine = int(rc["t_fine"])
        t_8th = int(rc["t_8th"])
        raw_tk = float(rc["raw_tick"])

        if t_fine % GRID_8TH == 0:
            t_quant = t_fine
        else:
            # Local 2-measure (`3840`-tick) median onset peak
            win_dS = [
                other["mel_dS"]
                for other in raw_candidates
                if abs(float(other["raw_tick"]) - raw_tk) <= 2.0 * TICKS_PER_MEASURE and other["mel_dS"] > 0.0
            ]
            loc_med_dS = float(np.median(win_dS)) if len(win_dS) >= 3 else global_med_dS
            prev_mel_p = int(kept_candidates[-1]["melody_pitch"]) if kept_candidates else -1

            gate_16_mult = 1.85 if k_dial == DEFAULT_INSTRUMENT_DIAL else (1.85 / max(nps_scale, 0.5))
            passes_16th_gate = (
                float(rc["mel_dS"]) > gate_16_mult * max(loc_med_dS, 1.8)
                and int(rc["melody_pitch"]) != prev_mel_p
            )
            if passes_16th_gate:
                t_quant = t_fine
            else:
                # Default to 8th-note grid (`240` ticks); if an un-gated off-beat hit sits midway between
                # two 8th-note slots that are already/about-to-be occupied by closer on-8th notes, drop it.
                has_closer_next_same_8th = (
                    (idx_r + 1) < len(raw_candidates)
                    and int(raw_candidates[idx_r + 1]["t_8th"]) == t_8th
                    and abs(float(raw_candidates[idx_r + 1]["raw_tick"]) - float(t_8th)) < abs(raw_tk - float(t_8th))
                )
                if (kept_candidates and int(kept_candidates[-1]["t_start"]) == t_8th) or has_closer_next_same_8th:
                    continue
                if abs(raw_tk - float(t_8th)) > 85.0 and kept_candidates and (t_8th - int(kept_candidates[-1]["t_start"])) < GRID_8TH:
                    continue
                t_quant = t_8th

        rc_copy = dict(rc)
        rc_copy["t_start"] = int(t_quant)
        rc_copy["strength"] = float(rc["mel_sal"]) * max(float(rc["onset_val"]), 0.15)

        if kept_candidates and int(kept_candidates[-1]["t_start"]) == int(t_quant):
            # Deduplicate same-tick collision: keep ONLY the single strongest candidate (NEVER union-merge into a chord!)
            if rc_copy["strength"] > kept_candidates[-1]["strength"]:
                rc_copy["lh_anim"] = sorted(set(kept_candidates[-1]["lh_anim"] + rc_copy["lh_anim"]))[:3]
                kept_candidates[-1] = rc_copy
            else:
                kept_candidates[-1]["lh_anim"] = sorted(set(kept_candidates[-1]["lh_anim"] + rc_copy["lh_anim"]))[:3]
        elif kept_candidates and int(t_quant) < int(kept_candidates[-1]["t_start"]):
            continue
        else:
            kept_candidates.append(rc_copy)

    if not kept_candidates:
        return []

    # Re-run Viterbi melody continuity on the clean quantized onsets so dropped off-beats never skew steps
    final_mel_pitches = track_piano_melody_viterbi(kept_candidates)
    for kc, mp in zip(kept_candidates, final_mel_pitches):
        kc["melody_pitch"] = int(mp)
        kc["mel_bin"] = int(np.clip(int(mp) - 36, 0, C_keys.shape[0] - 1))

    # Measure acoustic sustain end tick for each kept melody onset
    for kc in kept_candidates:
        t_s = int(kc["t_start"])
        f_lo = int(kc["f_lo"])
        mb = int(kc["mel_bin"])
        atk_b = float(kc["attack_spec"][mb])
        sus_f = f_lo + 1
        max_sus_sec = 8.0 if is_synth_lead else 4.0
        max_sus_f = min(C_keys.shape[1], f_lo + int(round(max_sus_sec * sr / hop_length)))
        while sus_f < max_sus_f and float(C_keys[mb, sus_f]) > 0.25 * atk_b:
            sus_f += 1
        raw_t_end = float(times[min(C_keys.shape[1] - 1, sus_f)])
        kc["t_end"] = max(t_s + TAP_GATE_TICKS, int(round(float(time_to_tick_fn(raw_t_end)) / 60.0) * 60))

    # Pass 4: Single-Note Default (>= 85% at dial=5), Strict 2-Note Dyad Gate, and Fortissimo Downbeat 3-Note Cap
    n_kept = len(kept_candidates)
    median_active_rms = float(np.median([float(kc["attack_rms"]) for kc in kept_candidates])) if kept_candidates else 1e-4
    max_total_chords = int(np.floor(cqt_max_chord_ratio * float(n_kept)))
    if not allow_5lane_triads or cqt_max_triads <= 0:
        max_total_triads = 0
    elif k_dial == DEFAULT_INSTRUMENT_DIAL:
        max_total_triads = min(5, max(0, int(np.floor(0.025 * float(n_kept)))))
    else:
        triad_share_ratio = 0.025 * (float(cqt_max_triads) / 5.0)
        max_total_triads = min(cqt_max_triads, max(0, int(np.floor(triad_share_ratio * float(n_kept)))))
    dyad_rms_mult = 1.15 if k_dial == DEFAULT_INSTRUMENT_DIAL else (1.15 / max(nps_scale, 0.6))
    dyad_cooldown_ticks = (
        GRID_HALF
        if k_dial == DEFAULT_INSTRUMENT_DIAL
        else (TICKS_PER_BEAT if k_dial >= 8 else (TICKS_PER_MEASURE if k_dial <= 2 else GRID_HALF))
    )
    triad_bar_spacing = (
        8 * TICKS_PER_MEASURE
        if k_dial == DEFAULT_INSTRUMENT_DIAL
        else (max(2, 8 - (k_dial - 5)) * TICKS_PER_MEASURE if k_dial > 5 else (8 + 2 * (5 - k_dial)) * TICKS_PER_MEASURE)
    )
    triad_rms_mult = (
        1.65
        if k_dial == DEFAULT_INSTRUMENT_DIAL
        else (max(1.18, 1.65 - 0.08 * (k_dial - 5)) if k_dial > 5 else (1.65 + 0.10 * (5 - k_dial)))
    )

    def _chord_tone_score(kc_obj: dict, cand_midi: int, mel_midi: int, mel_ds_val: float, mel_amp_val: float) -> float:
        b_c = cand_midi - 36
        if b_c < 0 or b_c >= len(kc_obj["attack_spec"]):
            return -1.0
        ds_c = float(kc_obj["strike_dS"][b_c])
        amp_c = float(kc_obj["attack_spec"][b_c])
        if ds_c < 0.72 * mel_ds_val or amp_c < 0.26 * mel_amp_val:
            return -1.0
        # Reject monotonically decaying CQT skirt from a louder lower bin
        if b_c > 0 and amp_c < 0.88 * float(kc_obj["attack_spec"][b_c - 1]):
            return -1.0
        # Reject passive LH bass harmonic ONLY when b_c lacks an independent fresh hammer strike
        if ds_c < 3.6 and any(
            0 <= (b_c - iv) < 16 and float(kc_obj["attack_spec"][b_c - iv]) >= 2.60 * amp_c
            for iv in (12, 19, 24)
        ):
            return -1.0
        iv_semis = mel_midi - cand_midi
        cons_w = 1.18 if iv_semis in (3, 4, 5, 7, 8, 9) else 0.85
        return float(amp_c * (1.0 + 0.12 * ds_c) * cons_w + 0.35 * max(0.0, float(kc_obj["sieve_sal"][b_c])))

    dyad_eligible: List[Tuple[float, int, int]] = []  # (priority_score, idx_k, p2_midi)
    for idx_k, kc in enumerate(kept_candidates):
        if kc["is_lh_handoff"]:
            continue
        t_s = int(kc["t_start"])
        # Condition 1: Must land on a primary beat (tick_start % 480 == 0, prioritizing % 960 and % 1920)
        if t_s % TICKS_PER_BEAT != 0:
            continue
        # Condition 2b: >= 240 ticks (8th note) clearance before next note (no chords inside fast runs!)
        next_dt = (int(kept_candidates[idx_k + 1]["t_start"]) - t_s) if (idx_k + 1) < n_kept else 960
        prev_dt = (t_s - int(kept_candidates[idx_k - 1]["t_start"])) if idx_k > 0 else 960
        if next_dt < GRID_8TH:
            continue
        if next_dt == GRID_8TH and prev_dt <= GRID_8TH and (t_s % GRID_HALF != 0):
            continue

        # Condition 3: attack_rms >= dyad_rms_mult * median_active_rms + p2 in [mel - 9, mel - 3] with dS_pos[p2] >= 0.72 * dS_pos[mel]
        atk_rms = float(kc["attack_rms"])
        if atk_rms < dyad_rms_mult * max(median_active_rms, 1e-6):
            continue

        mel_p = int(kc["melody_pitch"])
        mel_b = int(kc["mel_bin"])
        mel_ds = max(float(kc["strike_dS"][mel_b]), 1.8)
        mel_amp = max(float(kc["attack_spec"][mel_b]), 1e-6)
        lo_p2 = max(48, mel_p - 9)
        hi_p2 = mel_p - 3
        if hi_p2 < lo_p2:
            continue

        best_p2: Optional[int] = None
        best_p2_sal = -1.0
        for cand_p2 in range(lo_p2, hi_p2 + 1):
            sc2 = _chord_tone_score(kc, cand_p2, mel_p, mel_ds, mel_amp)
            if sc2 > best_p2_sal:
                best_p2_sal = sc2
                best_p2 = int(cand_p2)

        if best_p2 is not None and best_p2_sal > 0.0:
            beat_prio = 1.45 if (t_s % TICKS_PER_MEASURE == 0) else (1.22 if (t_s % GRID_HALF == 0) else 1.0)
            prio = beat_prio * (atk_rms / max(median_active_rms, 1e-6))
            dyad_eligible.append((prio, idx_k, best_p2))

    # Greedily select chords enforcing dyad_cooldown_ticks and max_total_chords cap
    dyad_eligible.sort(key=lambda x: x[0], reverse=True)
    selected_chords: Dict[int, List[int]] = {}
    selected_chord_ticks: List[int] = []
    for _prio, idx_k, p2_midi in dyad_eligible:
        if len(selected_chords) >= max_total_chords:
            break
        t_s = int(kept_candidates[idx_k]["t_start"])
        if any(abs(t_s - ct) < dyad_cooldown_ticks for ct in selected_chord_ticks):
            continue
        mel_p = int(kept_candidates[idx_k]["melody_pitch"])
        selected_chords[idx_k] = sorted([int(p2_midi), mel_p])
        selected_chord_ticks.append(t_s)

    # Fortissimo Downbeat 3-Note Triad Upgrade (dial-scaled spacing, max_total_triads, % 1920 == 0, >= 960t sustain/clearance)
    selected_triad_ticks: List[int] = []
    for _prio, idx_k, p2_midi in dyad_eligible:
        if len(selected_triad_ticks) >= max_total_triads:
            break
        if idx_k not in selected_chords:
            continue
        kc = kept_candidates[idx_k]
        t_s = int(kc["t_start"])
        if t_s % TICKS_PER_MEASURE != 0:
            continue
        if float(kc["attack_rms"]) < triad_rms_mult * max(median_active_rms, 1e-6):
            continue
        next_dt = (int(kept_candidates[idx_k + 1]["t_start"]) - t_s) if (idx_k + 1) < n_kept else 1920
        sus_dur = int(kc["t_end"]) - t_s
        if next_dt < GRID_HALF or sus_dur < GRID_HALF:
            continue
        if any(abs(t_s - tt) < triad_bar_spacing for tt in selected_triad_ticks):
            continue

        mel_p = int(kc["melody_pitch"])
        mel_b = int(kc["mel_bin"])
        mel_ds = max(float(kc["strike_dS"][mel_b]), 1.8)
        mel_amp = max(float(kc["attack_spec"][mel_b]), 1e-6)
        lo_p3 = max(48, mel_p - 9)
        hi_p3 = mel_p - 3

        best_p3: Optional[int] = None
        best_p3_sal = -1.0
        for cand_p3 in range(lo_p3, hi_p3 + 1):
            if abs(cand_p3 - p2_midi) < 2:
                continue
            sc3 = _chord_tone_score(kc, cand_p3, mel_p, mel_ds, mel_amp)
            if sc3 > best_p3_sal:
                best_p3_sal = sc3
                best_p3 = int(cand_p3)

        if best_p3 is not None and best_p3_sal > 0.0:
            triad_ps = sorted({int(best_p3), int(p2_midi), mel_p})
            if len(triad_ps) == 3 and (triad_ps[-1] - triad_ps[0]) <= 9:
                selected_chords[idx_k] = triad_ps
                selected_triad_ticks.append(t_s)

    # Assemble clean KeyEvent stream (un-folded `raw_pitches` & `melody_pitch` decoupled from folded Pro Keys `pitches`)
    events: List[KeyEvent] = []
    for idx_k, kc in enumerate(kept_candidates):
        t_start = int(kc["t_start"])
        t_end = int(kc["t_end"])
        mel_p = int(kc["melody_pitch"])
        unfolded_ps = selected_chords.get(idx_k, [mel_p])

        # Populate full right-hand `pro_raw_pitches` (up to 6 notes within 16st for pro_keys_dial >= 8 accuracy mode;
        # untouched when rbn_strict=True at dial <= 7)
        pro_raw_ps = list(unfolded_ps)
        next_dt_pro = (int(kept_candidates[idx_k + 1]["t_start"]) - t_start) if (idx_k + 1) < n_kept else 960
        if (
            (not kc["is_lh_handoff"])
            and (t_start % TICKS_PER_BEAT == 0)
            and (next_dt_pro >= GRID_8TH)
            and (float(kc["attack_rms"]) >= 1.02 * max(median_active_rms, 1e-6))
        ):
            mel_b_pro = int(kc["mel_bin"])
            mel_ds_pro = max(float(kc["strike_dS"][mel_b_pro]), 1.8)
            mel_amp_pro = max(float(kc["attack_spec"][mel_b_pro]), 1e-6)
            extra_scored: List[Tuple[float, int]] = []
            for cand_pr in range(max(40, mel_p - 16), mel_p - 1):
                b_pr = cand_pr - 36
                if b_pr < 0 or b_pr >= len(kc["attack_spec"]):
                    continue
                amp_pr = float(kc["attack_spec"][b_pr])
                ds_pr = float(kc["strike_dS"][b_pr])
                if amp_pr < 0.20 * mel_amp_pro or ds_pr < 0.55 * mel_ds_pro:
                    continue
                if b_pr > 0 and amp_pr < 0.88 * float(kc["attack_spec"][b_pr - 1]):
                    continue
                extra_scored.append((amp_pr * (1.0 + 0.10 * ds_pr), int(cand_pr)))
            extra_scored.sort(key=lambda x: x[0], reverse=True)
            chosen_pro = set(int(p) for p in unfolded_ps)
            chosen_pro.add(mel_p)
            for _sc_pr, cand_pr in extra_scored:
                if len(chosen_pro) >= 6:
                    break
                if all(abs(cand_pr - ex_p) >= 2 for ex_p in chosen_pro) and (mel_p - cand_pr) <= 16:
                    chosen_pro.add(cand_pr)
            pro_raw_ps = sorted(chosen_pro)

        # Base fold into C2..C4 (48..72) for PART REAL_KEYS_X using a single uniform octave shift per event
        p_top = unfolded_ps[-1]
        if p_top > 72:
            shift = -12 * ((p_top - 72 + 11) // 12)
        elif unfolded_ps[0] < 48:
            shift = 12 * ((48 - unfolded_ps[0] + 11) // 12)
        else:
            shift = 0
        pro_folded = sorted({int(np.clip(p + shift, 48, 72)) for p in unfolded_ps if 48 <= (p + shift) <= 72})
        if not pro_folded:
            pro_folded = [int(np.clip(p_top + shift, 48, 72))]

        rh_anim: List[int] = []
        if not kc["is_lh_handoff"]:
            for p_rh in unfolded_ps:
                pr = int(p_rh)
                while pr > 72:
                    pr -= 12
                while pr < 54 and pr + 12 <= 72:
                    pr += 12
                rh_anim.append(int(np.clip(pr, 48, 72)))
            rh_anim = sorted(set(rh_anim))[:3]

        events.append(
            KeyEvent(
                tick_start=t_start,
                tick_end=t_end,
                pitches=pro_folded,
                raw_pitches=list(unfolded_ps),
                pro_raw_pitches=pro_raw_ps,
                melody_pitch=mel_p,
                attack_rms=float(kc["attack_rms"]),
                lh_pitches=list(kc["lh_anim"]),
                rh_anim_pitches=rh_anim,
                is_lh_handoff=bool(kc["is_lh_handoff"]),
                is_lh_filler=False,
            )
        )

    # Tag ornamental grace notes (short single-note 16th pickup 1-3 semitones into a stronger 8th-grid note)
    for i in range(len(events) - 1):
        cur_e = events[i]
        nxt_e = events[i + 1]
        dt = nxt_e.tick_start - cur_e.tick_start
        cur_mp = int(cur_e.melody_pitch if cur_e.melody_pitch is not None else cur_e.raw_pitches[-1])
        nxt_mp = int(nxt_e.melody_pitch if nxt_e.melody_pitch is not None else nxt_e.raw_pitches[-1])
        if (
            len(cur_e.raw_pitches) == 1
            and dt == GRID_16TH
            and (cur_e.tick_start % GRID_8TH != 0)
            and (nxt_e.tick_start % GRID_8TH == 0)
            and (cur_e.tick_end - cur_e.tick_start) <= GRID_8TH
            and 1 <= abs(nxt_mp - cur_mp) <= 3
            and float(cur_e.attack_rms) <= 0.92 * float(nxt_e.attack_rms)
        ):
            cur_e.is_grace_note = True

    # Finalize Pro Keys `events[i].pitches` in C2..C4 (`raw_pitches` and `melody_pitch` stay 100% untouched!)
    if pk_dial == DEFAULT_INSTRUMENT_DIAL:
        apply_pro_keys_broken_chords_and_sustains(events, tick_to_bpm_fn)
        shifts_cqt = schedule_pro_keys_viewports_viterbi(events, trans_cost=40.0)
        apply_pro_keys_broken_chords_and_sustains(events, tick_to_bpm_fn)
    else:
        pk_p = resolve_instrument_dial_params("PRO_KEYS_25", pk_dial)
        apply_pro_keys_broken_chords_and_sustains(
            events,
            tick_to_bpm_fn,
            max_active_notes=int(pk_p["expert_max_notes"]),
            max_active_span=int(pk_p["expert_max_span_st"]),
        )
        shifts_cqt = schedule_pro_keys_viewports_viterbi(
            events,
            trans_cost=40.0,
            rbn_strict=bool(pk_p["rbn_strict_expert"]),
            max_notes_override=int(pk_p["expert_max_notes"]),
            max_span_override=int(pk_p["expert_max_span_st"]),
        )
        apply_pro_keys_broken_chords_and_sustains(
            events,
            tick_to_bpm_fn,
            max_active_notes=int(pk_p["expert_max_notes"]),
            max_active_span=int(pk_p["expert_max_span_st"]),
        )
    _clamp_pro_keys_sustains_to_shifts(events, shifts_cqt)
    return events


def _candidate_5lane_states_for_event(p_list: List[int]) -> List[Tuple[int, ...]]:
    """
    v5.5.2 Full RBN 5-Lane State Selector:
      - 1 note: `(0,)..(4,)`
      - 2 notes (10 RBN dyads by interval span):
          * `span <= 7` st: `1-2` close `[(0,1),(1,2),(2,3),(3,4)]` + `1-3` standard `[(0,2),(1,3),(2,4)]`
          * `span 8..10` st: `1-4` wide/sus `[(0,3),(1,4)]` + `1-3` `[(0,2),(1,3),(2,4)]`
          * `span >= 11` st: `1-5` octave `[(0,4)]` + `1-4` `[(0,3),(1,4)]`
      - >= 3 notes (7 standard/compact triads + 3 wide `1-5` big triads):
          * `span <= 9` st: `[(0,1,2),(1,2,3),(2,3,4),(0,1,3),(0,2,3),(1,2,4),(1,3,4)]`
          * `span >= 10` st: `[(0,1,4),(0,2,4),(0,3,4),(0,1,3),(0,2,3),(1,2,4),(1,3,4)]`
    """
    n_p = len(p_list)
    if n_p <= 1:
        return [(0,), (1,), (2,), (3,), (4,)]
    span_st = abs(int(p_list[-1]) - int(p_list[0]))
    if n_p == 2:
        if span_st <= 7:
            return [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 3), (2, 4)]
        if span_st <= 10:
            return [(0, 3), (1, 4), (0, 2), (1, 3), (2, 4)]
        return [(0, 4), (0, 3), (1, 4)]
    if span_st <= 9:
        return [(0, 1, 2), (1, 2, 3), (2, 3, 4), (0, 1, 3), (0, 2, 3), (1, 2, 4), (1, 3, 4)]
    return [(0, 1, 4), (0, 2, 4), (0, 3, 4), (0, 1, 3), (0, 2, 3), (1, 2, 4), (1, 3, 4)]


def map_pro_to_5lane_keys(events: List[KeyEvent]) -> None:
    """
    v5.5.2 Full RBN 5-Lane `PART KEYS` Chord & Voice-Leading Viterbi Compiler:
      - Completely decoupled from Pro Keys (`PART REAL_KEYS_X`) octave-fudging (`ev.pitches`).
      - Computes 4-bar `(phrase_min, phrase_max)` bounds across ALL true un-folded pitches so solo
        Left-Hand notes (`E2-B2`) naturally anchor near `Green (0)` / `Red (1)` while Right-Hand
        melody/chords (`E3-E5`) sit on `Yellow (2)` / `Blue (3)` / `Orange (4)`.
      - Enforces RBN Note & Chord Consistency (`trans_cost = 0.0` when `p_cur_tuple == p_prev_tuple`,
        plus 2-pass phrase/riff prototype locking).
      - Enforces RBN Figures 2 & 7 Chord Motion comparing both `skyline_diff` and `mean_diff`
        against each 5-lane state's top lane and mean lane.
    """
    n_events = len(events)
    if n_events == 0:
        return

    def _ev_unfolded_pitches_and_melody(ev: KeyEvent) -> Tuple[List[int], int]:
        if ev.raw_pitches:
            rp = sorted(int(p) for p in ev.raw_pitches)
            mp = int(ev.melody_pitch) if ev.melody_pitch is not None else int(rp[-1])
            return rp, mp
        if ev.melody_pitch is not None:
            mp = int(ev.melody_pitch)
            return [mp], mp
        fb = sorted(int(p) for p in ev.pitches) if ev.pitches else [60]
        return fb, int(fb[-1])

    ev_rp_list: List[List[int]] = []
    ev_tuple_list: List[Tuple[int, ...]] = []
    ev_mel_list: List[int] = []
    ev_mean_list: List[float] = []
    phrase_all_pitches: Dict[int, List[int]] = {}
    for ev in events:
        rp, mp = _ev_unfolded_pitches_and_melody(ev)
        ev_rp_list.append(rp)
        ev_tuple_list.append(tuple(rp))
        ev_mel_list.append(mp)
        ev_mean_list.append(float(np.mean(rp)))
        sec_idx = int(ev.tick_start // SECTION_WINDOW_TICKS)
        phrase_all_pitches.setdefault(sec_idx, []).extend(rp)

    all_flat = [p for rp in ev_rp_list for p in rp]
    global_min = min(all_flat) if all_flat else 60
    global_max = max(all_flat) if all_flat else 72

    phrase_bounds: Dict[int, Tuple[float, float]] = {}
    for sec_idx, plist in phrase_all_pitches.items():
        if len(plist) >= 2:
            p_lo, p_hi = float(min(plist)), float(max(plist))
            if (p_hi - p_lo) < 5.0:
                mid_p = 0.5 * (p_lo + p_hi)
                p_lo, p_hi = mid_p - 2.5, mid_p + 2.5
            phrase_bounds[sec_idx] = (p_lo, p_hi)
        else:
            phrase_bounds[sec_idx] = (float(global_min), float(max(global_max, global_min + 5)))

    def get_phrase_locked_lane(pitch_val: float, tick: int) -> float:
        sec_idx = int(tick // SECTION_WINDOW_TICKS)
        p_min, p_max = phrase_bounds.get(sec_idx, (float(global_min), float(max(global_max, global_min + 5))))
        span = max(p_max - p_min, 5.0)
        norm = float(pitch_val - p_min) / span
        return float(np.clip(norm * 4.0, 0.0, 4.0))

    n_states = len(CANONICAL_5LANE_KEYS_STATES)
    state_to_idx = {st: idx for idx, st in enumerate(CANONICAL_5LANE_KEYS_STATES)}
    state_means = {st: float(np.mean(st)) for st in CANONICAL_5LANE_KEYS_STATES}
    alpha_beat = 0.35
    epsilon = 60.0

    def _voicing_shape_bias(st: Tuple[int, ...], rp: List[int]) -> float:
        k = len(st)
        if k <= 1 or len(rp) < 2:
            return 0.0
        span_st = abs(int(rp[-1]) - int(rp[0]))
        lane_span = int(st[-1] - st[0])
        if k == 2:
            if span_st <= 4:
                return 0.0 if lane_span == 1 else (0.50 if lane_span == 2 else 1.50)
            if span_st <= 7:
                return 0.0 if lane_span == 2 else (0.45 if lane_span == 1 else 1.20)
            if span_st <= 10:
                return 0.0 if lane_span == 3 else (0.55 if lane_span == 2 else 1.20)
            # Reduce excessive (0, 4) wide-stretch bias when compact 1-4 voicings fit ergonomically
            return 0.25 if lane_span == 4 else (0.10 if lane_span == 3 else 1.30)

        # 3-note triad voicing bias
        gap_lo = int(rp[1] - rp[0])
        gap_hi = int(rp[-1] - rp[1])
        st_lo = int(st[1] - st[0])
        st_hi = int(st[2] - st[1])
        asym_bias = 0.0
        if gap_lo > gap_hi + 2 and st_lo < st_hi:
            asym_bias = 0.45
        elif gap_hi > gap_lo + 2 and st_hi < st_lo:
            asym_bias = 0.45
        elif abs(gap_lo - gap_hi) <= 1 and st_lo != st_hi:
            asym_bias = 0.20

        if span_st <= 7:
            span_bias = 0.0 if lane_span == 2 else (0.35 if lane_span == 3 else 1.40)
        elif span_st <= 9:
            span_bias = 0.0 if lane_span == 3 else (0.30 if lane_span == 2 else 1.20)
        elif span_st <= 12:
            span_bias = 0.0 if lane_span == 3 else (0.20 if lane_span == 4 else 0.90)
        else:
            span_bias = 0.20 if lane_span == 4 else (0.10 if lane_span == 3 else 1.20)
        return span_bias + asym_bias

    def _run_viterbi_pass(
        proto_locks: Optional[Dict[Tuple[int, Tuple[int, ...]], Tuple[int, ...]]] = None,
        riff_locks: Optional[Dict[Tuple[int, int], Tuple[int, ...]]] = None,
        global_chord_locks: Optional[Dict[Tuple[int, ...], Tuple[int, ...]]] = None,
    ) -> List[Tuple[int, ...]]:
        dp = np.full((n_events, n_states), np.inf, dtype=np.float64)
        ptr = np.zeros((n_events, n_states), dtype=np.int64)

        def _unary_for(t_i: int, st: Tuple[int, ...]) -> float:
            rp_i = ev_rp_list[t_i]
            tk_i = int(events[t_i].tick_start)
            sec_i = int(tk_i // SECTION_WINDOW_TICKS)
            pr_top = get_phrase_locked_lane(float(ev_mel_list[t_i]), tk_i)
            pr_mean = get_phrase_locked_lane(float(ev_mean_list[t_i]), tk_i)
            if len(st) == 1:
                u_c = 1.15 * abs(float(st[0]) - pr_top)
            else:
                u_c = 0.85 * abs(float(st[-1]) - pr_top) + 0.50 * abs(state_means[st] - pr_mean) + _voicing_shape_bias(st, rp_i)
            if proto_locks is not None:
                lk = proto_locks.get((sec_i, ev_tuple_list[t_i]))
                if lk is not None and st != lk:
                    u_c += 42.0
            if global_chord_locks is not None and len(ev_tuple_list[t_i]) >= 2:
                gk = global_chord_locks.get(ev_tuple_list[t_i])
                if gk is not None and st != gk:
                    u_c += 42.0
            if riff_locks is not None and events[t_i].riff_cluster_id is not None and events[t_i].riff_slot is not None:
                rk = riff_locks.get((int(events[t_i].riff_cluster_id), int(events[t_i].riff_slot)))
                if rk is not None and st != rk:
                    u_c += 48.0
            return u_c

        for st0 in _candidate_5lane_states_for_event(ev_rp_list[0]):
            dp[0, state_to_idx[st0]] = _unary_for(0, st0)

        for t in range(1, n_events):
            dt = max(events[t].tick_start - events[t - 1].tick_start, 1)
            dt_beats = max(float(dt), epsilon) / float(TICKS_PER_BEAT)

            rp_cur = ev_rp_list[t]
            rp_prv = ev_rp_list[t - 1]
            tup_cur = ev_tuple_list[t]
            tup_prv = ev_tuple_list[t - 1]
            mel_cur = ev_mel_list[t]
            mel_prv = ev_mel_list[t - 1]
            d_mel = mel_cur - mel_prv
            abs_d_mel = abs(d_mel)
            mean_diff = ev_mean_list[t] - ev_mean_list[t - 1]
            both_chords = (len(rp_cur) >= 2) and (len(rp_prv) >= 2)
            eff_alpha = (0.35 * alpha_beat) if abs_d_mel >= 7 else alpha_beat

            cands_t = _candidate_5lane_states_for_event(rp_cur)
            min_top_t = min(st[-1] for st in cands_t)
            prev_valid_idxs = np.where(np.isfinite(dp[t - 1]))[0]

            for st in cands_t:
                s_idx = state_to_idx[st]
                st_mel = int(st[-1])
                st_mean = state_means[st]
                unary_cost = _unary_for(t, st)

                for p_idx in prev_valid_idxs:
                    pst = CANONICAL_5LANE_KEYS_STATES[int(p_idx)]
                    pst_mel = int(pst[-1])
                    pst_mean = state_means[pst]
                    d_lane = st_mel - pst_mel
                    d_mean_lane = st_mean - pst_mean

                    if tup_cur == tup_prv:
                        # RBN Note & Chord Consistency: identical pitch tuple MUST stay on exact same 5-lane state!
                        trans_cost = 0.0 if st == pst else 1200.0
                    elif both_chords:
                        # RBN Figures 2 & 7 Chord Motion: compare both skyline_diff and mean_diff
                        trans_cost = eff_alpha * (float(d_lane * d_lane) + 0.5 * float(d_mean_lane * d_mean_lane)) / dt_beats
                        if st == pst:
                            # Different adjacent chords should show distinct chord motion rather than repeating same gem
                            trans_cost += 18.0
                        if d_mel == 0:
                            if d_lane != 0:
                                trans_cost += 22.0 * abs(float(d_lane))
                            if mean_diff > 0.15 and d_mean_lane <= 0.0:
                                trans_cost += 34.0
                            elif mean_diff < -0.15 and d_mean_lane >= 0.0:
                                trans_cost += 34.0
                        elif d_mel > 0:
                            if d_lane > 0 and d_mean_lane >= -0.05:
                                if abs_d_mel <= 2 and d_lane > 1:
                                    trans_cost += 1.8 * float(d_lane - 1)
                            elif d_lane == 0 and d_mean_lane > 0.05:
                                trans_cost += 3.8
                            elif pst_mel == 4 and st_mel in (2, 3) and d_mean_lane < 0.0:
                                trans_cost += 6.5
                            else:
                                trans_cost += 85.0
                        else:  # d_mel < 0
                            if d_lane < 0 and d_mean_lane <= 0.05:
                                if abs_d_mel <= 2 and abs(d_lane) > 1:
                                    trans_cost += 1.8 * float(abs(d_lane) - 1)
                            elif d_lane == 0 and d_mean_lane < -0.05:
                                trans_cost += 3.8
                            elif pst[0] == 0 and st_mel in (3, 4) and d_mean_lane > 0.0:
                                trans_cost += 6.5
                            else:
                                trans_cost += 85.0
                    else:
                        trans_cost = eff_alpha * (float(d_lane * d_lane)) / dt_beats
                        if d_mel == 0:
                            if st_mel == pst_mel:
                                trans_cost = 0.0 if st == pst else 0.35
                            else:
                                trans_cost += 900.0
                        elif d_mel > 0:
                            if d_lane > 0:
                                if abs_d_mel <= 2 and d_lane > 1:
                                    trans_cost += 2.2 * float(d_lane - 1)
                            elif pst_mel == 4 and st_mel in (1, 2):
                                trans_cost = 3.2
                            else:
                                trans_cost += 85.0 if d_lane < 0 else 140.0
                        else:  # d_mel < 0
                            if d_lane < 0:
                                if abs_d_mel <= 2 and abs(d_lane) > 1:
                                    trans_cost += 2.2 * float(abs(d_lane) - 1)
                            elif pst_mel <= min_top_t and st_mel in (2, 3, min_top_t):
                                trans_cost = 3.2 if st_mel in (2, 3) else 4.5
                            else:
                                trans_cost += 85.0 if d_lane > 0 else 140.0

                    cand_cost = dp[t - 1, p_idx] + unary_cost + trans_cost
                    if cand_cost < dp[t, s_idx]:
                        dp[t, s_idx] = cand_cost
                        ptr[t, s_idx] = p_idx

        out_path: List[Tuple[int, ...]] = [(0,)] * n_events
        c_idx = int(np.argmin(dp[n_events - 1]))
        for t_b in range(n_events - 1, -1, -1):
            out_path[t_b] = CANONICAL_5LANE_KEYS_STATES[c_idx]
            c_idx = int(ptr[t_b, c_idx])
        return out_path

    pass1_states = _run_viterbi_pass()

    # Build 4-bar phrase, song-wide multi-note chord & repeating riff prototype locks for RBN Note/Chord Consistency
    phrase_tuple_votes: Dict[Tuple[int, Tuple[int, ...]], Dict[Tuple[int, ...], int]] = {}
    global_chord_votes: Dict[Tuple[int, ...], Dict[Tuple[int, ...], int]] = {}
    riff_slot_votes: Dict[Tuple[int, int], Dict[Tuple[int, ...], int]] = {}
    for idx_e, ev in enumerate(events):
        st_p1 = pass1_states[idx_e]
        sec_i = int(ev.tick_start // SECTION_WINDOW_TICKS)
        tup_e = ev_tuple_list[idx_e]
        pkey = (sec_i, tup_e)
        vmap = phrase_tuple_votes.setdefault(pkey, {})
        vmap[st_p1] = vmap.get(st_p1, 0) + 1
        if len(tup_e) >= 2:
            gmap = global_chord_votes.setdefault(tup_e, {})
            gmap[st_p1] = gmap.get(st_p1, 0) + 1
        if ev.riff_cluster_id is not None and ev.riff_slot is not None:
            rkey = (int(ev.riff_cluster_id), int(ev.riff_slot))
            rmap = riff_slot_votes.setdefault(rkey, {})
            rmap[st_p1] = rmap.get(st_p1, 0) + 1

    proto_locks: Dict[Tuple[int, Tuple[int, ...]], Tuple[int, ...]] = {
        k: max(v.items(), key=lambda kv: kv[1])[0]
        for k, v in phrase_tuple_votes.items()
        if sum(v.values()) >= 2 and len(v) > 1
    }
    global_chord_locks: Dict[Tuple[int, ...], Tuple[int, ...]] = {
        k: max(v.items(), key=lambda kv: (kv[1], kv[0][-1], kv[0]))[0]
        for k, v in global_chord_votes.items()
        if sum(v.values()) >= 2 and len(v) > 1
    }
    riff_locks: Dict[Tuple[int, int], Tuple[int, ...]] = {
        k: max(v.items(), key=lambda kv: kv[1])[0]
        for k, v in riff_slot_votes.items()
        if sum(v.values()) >= 2 and len(v) > 1
    }

    best_states = (
        _run_viterbi_pass(proto_locks=proto_locks, riff_locks=riff_locks, global_chord_locks=global_chord_locks)
        if (proto_locks or riff_locks or global_chord_locks)
        else pass1_states
    )

    cluster_slot_lanes: Dict[Tuple[int, int], int] = {}
    for idx_e, ev in enumerate(events):
        rp = ev_rp_list[idx_e]
        lanes = list(best_states[idx_e])

        if len(rp) == 1:
            s_lane = lanes[0]
            if ev.riff_cluster_id is not None and ev.riff_slot is not None:
                ckey = (int(ev.riff_cluster_id), int(ev.riff_slot))
                if ckey not in cluster_slot_lanes:
                    cluster_slot_lanes[ckey] = int(ev.locked_lane if ev.locked_lane is not None else s_lane)
                s_lane = cluster_slot_lanes[ckey]
            elif ev.locked_lane is not None:
                s_lane = int(ev.locked_lane)
            lanes = [int(np.clip(s_lane, 0, 4))]

        ev.lanes_5 = sorted(set(int(np.clip(l, 0, 4)) for l in lanes))

    # Ornamental grace note rule: 16th note one lane lower than the target gem
    for idx_e in range(n_events - 1):
        if events[idx_e].is_grace_note and events[idx_e + 1].lanes_5:
            target_lo = int(min(events[idx_e + 1].lanes_5))
            grace_lane = (target_lo - 1) if target_lo > 0 else 1
            events[idx_e].lanes_5 = [int(grace_lane)]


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

    for ev in events:
        if not ev.lanes_5:
            map_pro_to_5lane_keys(events)
            break

    single_gap = GRID_16TH  # 120 ticks
    for i, ev in enumerate(events):
        ev.lane_ends_5 = {}
        bpm = float(tick_to_bpm_fn(ev.tick_start))
        next_start = events[i + 1].tick_start if (i + 1) < n_events else (ev.tick_end + 960)
        next_is_chord = (len(events[i + 1].lanes_5) > 1) if (i + 1) < n_events else False
        is_chord = len(ev.lanes_5) > 1

        chord_gap = get_keys_chord_release_gap_ticks(bpm, "EXPERT")
        min_sustain_len = 600 if bpm > 160.0 else (360 if bpm > 100.0 else 240)
        max_broken_overlaps = int(EXPERT_CHARTING_RULES["KEYS_5LANE"].get("max_overlapping_sustains", 3))

        for lane in ev.lanes_5:
            can_overlap_next = (
                allow_broken_chords
                and (not ev.is_grace_note)
                and (not is_chord)
                and (not next_is_chord)
                and ((i + 1) < n_events)
                and (lane not in events[i + 1].lanes_5)
                and ((ev.tick_end - next_start) >= GRID_8TH)
            )
            if can_overlap_next:
                limit_end = ev.tick_end
                for j in range(i + 1, min(n_events, i + max_broken_overlaps + 1)):
                    fut_ev = events[j]
                    if len(fut_ev.lanes_5) > 1:
                        limit_end = min(limit_end, fut_ev.tick_start - chord_gap)
                        break
                    if lane in fut_ev.lanes_5:
                        limit_end = min(limit_end, fut_ev.tick_start - single_gap)
                        break
                    if j == i + max_broken_overlaps:
                        limit_end = min(limit_end, fut_ev.tick_start - single_gap)
                        break
                max_end = limit_end
            else:
                req_gap = chord_gap if (is_chord or next_is_chord) else single_gap
                max_end = next_start - req_gap

            actual_end = min(ev.tick_end, max_end)
            dur = actual_end - ev.tick_start

            if ev.is_grace_note or dur <= max(min_sustain_len, 240) or (is_chord and dur <= GRID_4TH):
                tap_end = min(next_start - 30, ev.tick_start + TAP_GATE_TICKS)
                ev.lane_ends_5[lane] = max(ev.tick_start + 30, tap_end)
            else:
                ev.lane_ends_5[lane] = actual_end


def generate_keys_overdrive_phrases(
    onset_ticks: List[int],
    max_tick: int,
    tk: int,
    ch: int,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> Tuple[List[NoteEvent], int]:
    """
    Place Unison-Safe Overdrive phrases (`MIDI 116`) on `PART KEYS` / `PART REAL_KEYS_X`
    only in measures containing `>= 2` playable keyboard notes.
    """
    bar_t_od = max(TICKS_PER_BEAT, int(ticks_per_measure or TICKS_PER_MEASURE))
    total_measures = max_tick // bar_t_od
    safe_limit_measure = max(0, total_measures - 8)
    if safe_limit_measure <= 0 or len(onset_ticks) < 2:
        return [], 0

    measure_counts: Dict[int, int] = {}
    for t in onset_ticks:
        m = int(t // bar_t_od)
        if m < safe_limit_measure:
            measure_counts[m] = measure_counts.get(m, 0) + 1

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
                    t=best_m * bar_t_od,
                    n=PITCH_OVERDRIVE,
                    L=phrase_bars * bar_t_od,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )
            last_end_measure = best_m + phrase_bars

    return od_events, len(od_events)


def _detect_keys_solo_spans(key_events: List[KeyEvent], max_tick: int) -> List[Tuple[int, int]]:
    """
    Detect synchronized Keys Solo spans (`MIDI 115` on `PART REAL_KEYS_X` and `MIDI 103` on `PART KEYS`),
    strictly ending `>= 2` bars (`3840` ticks) prior to `max_tick` / `[end]`.
    """
    if not key_events:
        return []
    safe_cap = (int(max_tick) - 2 * TICKS_PER_MEASURE) if int(max_tick) > 2 * TICKS_PER_MEASURE else int(max_tick)
    spans: List[Tuple[int, int, bool]] = []

    exp_evs = [ev for ev in key_events if ev.is_solo]
    if exp_evs:
        s0 = int(exp_evs[0].tick_start)
        s1 = int(exp_evs[0].tick_end)
        for ev in exp_evs[1:]:
            if int(ev.tick_start) - s1 <= 2 * TICKS_PER_MEASURE:
                s1 = max(s1, int(ev.tick_end))
            else:
                spans.append((s0, s1, True))
                s0, s1 = int(ev.tick_start), int(ev.tick_end)
        spans.append((s0, s1, True))

    by_bar: Dict[int, List[KeyEvent]] = {}
    for ev in key_events:
        by_bar.setdefault(int(ev.tick_start // TICKS_PER_MEASURE), []).append(ev)

    dense_bars = sorted(
        b for b, evs in by_bar.items()
        if len(evs) >= 10 and (sum(1 for e in evs if len(e.pitches) == 1) / float(len(evs))) >= 0.75
    )
    if dense_bars:
        run = [dense_bars[0]]
        for b in dense_bars[1:]:
            if b <= run[-1] + 1:
                run.append(b)
            else:
                if len(run) >= 4:
                    spans.append((int(by_bar[run[0]][0].tick_start), int(by_bar[run[-1]][-1].tick_end), False))
                run = [b]
        if len(run) >= 4:
            spans.append((int(by_bar[run[0]][0].tick_start), int(by_bar[run[-1]][-1].tick_end), False))

    if not spans:
        return []

    spans.sort(key=lambda x: (x[0], x[1]))
    out: List[Tuple[int, int]] = []
    for s0, s1, is_exp in spans:
        e_clamped = min(int(s1), int(safe_cap)) if int(max_tick) > 0 else int(s1)
        min_l = GRID_4TH if is_exp else TICKS_PER_MEASURE
        if e_clamped - int(s0) >= min_l:
            if out and int(s0) <= out[-1][1] + TICKS_PER_MEASURE:
                out[-1] = (out[-1][0], max(out[-1][1], e_clamped))
            else:
                out.append((int(s0), int(e_clamped)))
    return out


def _detect_5lane_keys_trills(
    key_events: List[KeyEvent],
    max_tick: int,
    tk: int,
    ch: int,
) -> List[NoteEvent]:
    """Emit `MIDI 127` (`v=45`) ONLY on genuine 2-note alternating single-gem trills on `PART KEYS`."""
    trills: List[NoteEvent] = []
    n_ev = len(key_events)
    if n_ev < 7:
        return trills
    i = 0
    while i < n_ev - 1:
        if len(key_events[i].lanes_5) != 1 or len(key_events[i + 1].lanes_5) != 1:
            i += 1
            continue
        la = int(key_events[i].lanes_5[0])
        lb = int(key_events[i + 1].lanes_5[0])
        dt0 = int(key_events[i + 1].tick_start) - int(key_events[i].tick_start)
        if la == lb or dt0 <= 0 or dt0 > GRID_12TH:
            i += 1
            continue
        j = i + 2
        while j < n_ev:
            if len(key_events[j].lanes_5) != 1:
                break
            dt_s = int(key_events[j].tick_start) - int(key_events[j - 1].tick_start)
            exp_l = la if ((j - i) % 2 == 0) else lb
            if dt_s <= 0 or dt_s > GRID_12TH or int(key_events[j].lanes_5[0]) != exp_l:
                break
            j += 1
        if (j - i) >= 7:
            t0 = int(key_events[i].tick_start)
            t1 = int(key_events[j - 1].tick_start) + 15
            if max_tick > 0:
                t1 = min(int(max_tick), t1)
            if t1 - t0 >= GRID_4TH:
                trills.append(NoteEvent(t=t0, n=PITCH_TRILL_LANE, L=int(t1 - t0), v=FREEFORM_LANE_VELOCITY, tk=tk, ch=ch))
            i = j
        else:
            i += 1
    return trills


def build_pro_keys_tracks(
    key_events: List[KeyEvent],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tick_to_bpm_fn: Optional[Callable[[int], float]] = None,
    overdrive_spans: Optional[List[Tuple[int, int]]] = None,
    solo_spans: Optional[List[Tuple[int, int]]] = None,
    ch: int = 3,
    rbn_strict: Optional[bool] = None,
    pro_keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    emit_solo_markers: bool = False,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> Tuple[Dict[str, EventList], dict]:
    """
    Part 1C (v5.5.0): Build RB3 Multi-Difficulty 25-Key Pro Keys & Avatar Animation Tracks:
      - `PART REAL_KEYS_X`: Notes `48..72`, `<= 4`-note chords (`<= 12` st) when `rbn_strict=True`
        (or full right-hand transcription fidelity inside `[48, 72]` when `rbn_strict=False` /
        `pro_keys_dial >= 8` and `expert_transcription_accuracy_mode=True`), overlapping broken-chord
        notes within active span cap, `120`t single / `240`t chord sustain gaps, dynamic white-key Lane
        Shifts (`0, 2, 4, 5, 7, 9`), tick-identical Overdrive (`116`), Solo (`115`), white-key Glissando
        (`126` on `>= 480`t sweeps leaving first note uncovered), 2-note Trill (`127`).
      - `PART REAL_KEYS_H/M/E`: Delegated to `reduce_pro_keys_difficulties` enforcing strict RBN
        `PRO_KEYS_25` reduction rules (`H: <=3/<=11st/<=11st jump/0 markers`, `M: static shift/<=2/<=9st/<=9st jump/0 overlaps`,
        `E: matching static shift/0 chords/<=7st jump/0 overlaps`).
      - `PART KEYS_ANIM_RH` (`54..72` biased) & `PART KEYS_ANIM_LH` (`48..64` biased) in `C2-C4` (`48..72`).
    """
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    if tick_to_bpm_fn is None:
        tick_to_bpm_fn = lambda _t: float(global_bpm)

    pk_dial = clamp_instrument_dial(pro_keys_dial)
    pk_params = resolve_instrument_dial_params("PRO_KEYS_25", pk_dial)
    if rbn_strict is None:
        eff_rbn_strict = bool(pk_params["rbn_strict_expert"])
        max_notes_x = int(pk_params["expert_max_notes"])
        max_span_x = int(pk_params["expert_max_span_st"])
        notes_override: Optional[int] = max_notes_x
        span_override: Optional[int] = max_span_x
    elif not bool(rbn_strict):
        eff_rbn_strict = False
        notes_override = None if pk_dial == DEFAULT_INSTRUMENT_DIAL else int(pk_params["expert_max_notes"])
        span_override = None if pk_dial == DEFAULT_INSTRUMENT_DIAL else int(pk_params["expert_max_span_st"])
        max_notes_x = 10 if notes_override is None else notes_override
        max_span_x = 16 if span_override is None else span_override
    else:
        eff_rbn_strict = True
        max_notes_x = min(4, int(pk_params["expert_max_notes"]))
        max_span_x = min(12, int(pk_params["expert_max_span_st"]))
        notes_override = max_notes_x
        span_override = max_span_x

    track_names = (
        "PART REAL_KEYS_X",
        "PART REAL_KEYS_H",
        "PART REAL_KEYS_M",
        "PART REAL_KEYS_E",
        "PART KEYS_ANIM_RH",
        "PART KEYS_ANIM_LH",
    )
    if not key_events:
        empty_map = {nm: EventList([], duration=max_tick) for nm in track_names}
        return empty_map, {nm: {"onsets": 0, "gems": 0, "chords": 0, "shifts": 0} for nm in track_names}

    # Ensure Expert Pro Keys viewports & broken-chord sustains are resolved
    allow_full_rh_x = (not eff_rbn_strict) and bool(
        EXPERT_CHARTING_RULES["PRO_KEYS_25"].get("expert_transcription_accuracy_mode", True)
    )

    def _seed_pro_pitches(ev: KeyEvent) -> List[int]:
        raw_acc_src = ev.pro_raw_pitches if ev.pro_raw_pitches else ev.raw_pitches
        if allow_full_rh_x and raw_acc_src:
            unfolded = sorted(set(int(p) for p in raw_acc_src))
            p_top = unfolded[-1]
            if p_top > 72:
                sh = -12 * ((p_top - 72 + 11) // 12)
            elif unfolded[0] < 48:
                sh = 12 * ((48 - unfolded[0] + 11) // 12)
            else:
                sh = 0
            folded_set: set[int] = set()
            for p in unfolded:
                ps = int(p + sh)
                while ps > 72:
                    ps -= 12
                while ps < 48:
                    ps += 12
                if 48 <= ps <= 72:
                    folded_set.add(ps)
            folded = sorted(folded_set)
            if folded:
                return folded
        src = ev.pitches if ev.pitches else ev.raw_pitches
        return [int(np.clip(p, 48, 72)) for p in src] or [60]

    work_evs: List[KeyEvent] = [
        KeyEvent(
            tick_start=int(ev.tick_start),
            tick_end=int(ev.tick_end),
            pitches=_seed_pro_pitches(ev),
            raw_pitches=list(ev.raw_pitches if ev.raw_pitches else ev.pitches),
            pro_raw_pitches=list(ev.pro_raw_pitches),
            melody_pitch=ev.melody_pitch,
            attack_rms=float(ev.attack_rms),
            lh_pitches=list(ev.lh_pitches),
            rh_anim_pitches=list(ev.rh_anim_pitches),
            is_lh_handoff=bool(ev.is_lh_handoff),
            is_lh_filler=bool(ev.is_lh_filler),
            is_grace_note=bool(ev.is_grace_note),
            is_solo=bool(ev.is_solo),
        )
        for ev in sorted(key_events, key=lambda e: int(e.tick_start))
    ]
    if pk_dial <= 2 and rbn_strict is None:
        # Low Pro Keys dial (`1..2`): cap Expert chords at <= 2 notes AND space chords >= 2 bars (3840t)
        # apart so dense dyad/triad passages step down cleanly below Dial 5.
        last_pk_chord_t = -999999
        min_pk_chord_gap = 2 * TICKS_PER_MEASURE if pk_dial == 2 else 3 * TICKS_PER_MEASURE
        for ev_w in work_evs:
            if len(ev_w.pitches) > 1:
                if (int(ev_w.tick_start) % GRID_HALF != 0) or ((int(ev_w.tick_start) - last_pk_chord_t) < min_pk_chord_gap):
                    ev_w.pitches = [ev_w.pitches[-1]]
                else:
                    last_pk_chord_t = int(ev_w.tick_start)

    # Pre-pass broken-chord & sustain trimming so Viterbi viewport scheduling observes real hold release ticks
    apply_pro_keys_broken_chords_and_sustains(
        work_evs,
        tick_to_bpm_fn,
        max_active_notes=max_notes_x,
        max_active_span=max_span_x,
    )
    shifts_x = schedule_pro_keys_viewports_viterbi(
        work_evs,
        trans_cost=40.0,
        rbn_strict=eff_rbn_strict,
        max_notes_override=notes_override,
        max_span_override=span_override,
    )
    if eff_rbn_strict:
        # Enforce Expert RBN max jump <= 16 semitones (10th) unless >= 960t (1/2-bar) rest
        for idx_wx in range(1, len(work_evs)):
            ev_cur = work_evs[idx_wx]
            ev_prv = work_evs[idx_wx - 1]
            if (int(ev_cur.tick_start) - int(ev_prv.tick_start)) >= GRID_HALF:
                continue
            cur_ps = sorted(set(ev_cur.pitches))
            prv_ps = sorted(set(ev_prv.pitches))
            if max(abs(cur_ps[-1] - prv_ps[0]), abs(prv_ps[-1] - cur_ps[0])) > 16:
                act_vp = shifts_x[0][1]
                for st_t, st_v in shifts_x:
                    if st_t <= int(ev_cur.tick_start):
                        act_vp = st_v
                lo_x, hi_x, _ = PRO_KEYS_VIEWPORTS[act_vp]
                prv_mid = int(round(0.5 * (prv_ps[0] + prv_ps[-1])))
                clamped_x: List[int] = []
                for px in cur_ps:
                    cands_x = [cx for cx in (px - 12, px, px + 12) if lo_x <= cx <= hi_x]
                    best_cx = min(cands_x, key=lambda c: abs(c - prv_mid)) if cands_x else int(np.clip(px, lo_x, hi_x))
                    if max(abs(best_cx - prv_ps[0]), abs(prv_ps[-1] - best_cx)) > 16:
                        lo_lim_x = max(lo_x, prv_ps[-1] - 16)
                        hi_lim_x = min(hi_x, prv_ps[0] + 16)
                        best_cx = int(np.clip(best_cx, lo_lim_x, hi_lim_x)) if lo_lim_x <= hi_lim_x else int(np.clip(prv_mid, lo_x, hi_x))
                    clamped_x.append(int(best_cx))
                clamped_x = sorted(set(clamped_x))
                while len(clamped_x) > 1 and (clamped_x[-1] - clamped_x[0]) > max_span_x:
                    clamped_x = clamped_x[1:]
                if len(clamped_x) > max_notes_x:
                    clamped_x = [clamped_x[-1]] if max_notes_x <= 1 else [clamped_x[0], *clamped_x[-(max_notes_x - 1):]]
                ev_cur.pitches = clamped_x
    apply_pro_keys_broken_chords_and_sustains(
        work_evs,
        tick_to_bpm_fn,
        max_active_notes=max_notes_x,
        max_active_span=max_span_x,
    )
    _clamp_pro_keys_sustains_to_shifts(work_evs, shifts_x)

    if solo_spans is None:
        solo_spans = _detect_keys_solo_spans(work_evs, max_tick) if emit_solo_markers else []
    if overdrive_spans is None:
        od_tmp, _ = generate_keys_overdrive_phrases(
            [e.tick_start for e in work_evs], max_tick=max_tick, tk=1, ch=ch, ticks_per_measure=ticks_per_measure
        )
        overdrive_spans = [(int(e.t), int(e.t + e.L)) for e in od_tmp]

    # ------------------------------------------------------------------
    # 1. PART REAL_KEYS_X
    # ------------------------------------------------------------------
    evs_x: List[NoteEvent] = []
    for sh_t, sh_vp in shifts_x:
        evs_x.append(NoteEvent(t=int(sh_t), n=Pitch(int(sh_vp)), L=GRID_16TH, v=NOTE_VELOCITY, tk=1, ch=ch))

    x_gems = 0
    x_chords = 0
    for ev in work_evs:
        t0 = int(ev.tick_start)
        if max_tick > 0 and t0 >= max_tick:
            continue
        if len(ev.pitches) > 1:
            x_chords += 1
        for p in ev.pitches:
            p_end = int(ev.pro_pitch_ends.get(int(p), t0 + TAP_GATE_TICKS))
            if max_tick > 0:
                p_end = min(p_end, max_tick - 15)
            # Clamp sustain tail prior to any upcoming range shift whose viewport excludes pitch `p`
            for sh_t, sh_vp in shifts_x:
                if int(sh_t) <= t0:
                    continue
                if int(sh_t) >= p_end:
                    break
                lo_s, hi_s, _ = PRO_KEYS_VIEWPORTS[int(sh_vp)]
                if not (lo_s <= int(p) <= hi_s):
                    p_end = min(p_end, int(sh_t) - 30)
                    break
            max_allowed_dur = max(30, p_end - t0)
            dur = max_allowed_dur
            if 120 < dur <= 240:
                dur = min(TAP_GATE_TICKS, max_allowed_dur)
            # Propagate shift-clamped release tick back onto `work_evs` so H/M/E reducers observe clamped sustains
            ev.pro_pitch_ends[int(p)] = int(t0 + dur)
            evs_x.append(NoteEvent(t=t0, n=Pitch(int(p)), L=int(dur), v=NOTE_VELOCITY, tk=1, ch=ch))
            x_gems += 1

    # Overdrive (MIDI 116, tick-identical to PART KEYS) & Solo (MIDI 115, >= 2 bars before [end])
    for od_s, od_e in overdrive_spans:
        if od_e > od_s:
            evs_x.append(NoteEvent(t=int(od_s), n=PITCH_OVERDRIVE, L=int(od_e - od_s), v=NOTE_VELOCITY, tk=1, ch=ch))
    for sl_s, sl_e in solo_spans:
        if sl_e > sl_s:
            evs_x.append(NoteEvent(t=int(sl_s), n=PITCH_SOLO_PRO_KEYS, L=int(sl_e - sl_s), v=NOTE_VELOCITY, tk=1, ch=ch))

    # White-key Glissando (MIDI 126, >= 480-tick monotonic white-key sweep, leaving first note uncovered!)
    n_w = len(work_evs)
    gliss_ranges: List[Tuple[int, int]] = []
    idx_g = 0
    while idx_g < n_w - 4:
        if len(work_evs[idx_g].pitches) != 1 or (work_evs[idx_g].pitches[0] % 12) not in WHITE_KEY_PCS:
            idx_g += 1
            continue
        j_g = idx_g + 1
        step_dir = 0
        while j_g < n_w:
            if len(work_evs[j_g].pitches) != 1 or (work_evs[j_g].pitches[0] % 12) not in WHITE_KEY_PCS:
                break
            dt_g = work_evs[j_g].tick_start - work_evs[j_g - 1].tick_start
            dp_g = work_evs[j_g].pitches[0] - work_evs[j_g - 1].pitches[0]
            if dt_g <= 0 or dt_g > GRID_16TH or dp_g == 0 or abs(dp_g) > 2:
                break
            cur_dir = 1 if dp_g > 0 else -1
            if step_dir == 0:
                step_dir = cur_dir
            elif cur_dir != step_dir:
                break
            j_g += 1
        total_sweep = work_evs[j_g - 1].tick_start - work_evs[idx_g].tick_start
        if (j_g - idx_g) >= 5 and total_sweep >= GRID_4TH:
            # Leave first note uncovered!
            g_start = int(work_evs[idx_g + 1].tick_start)
            g_end = int(work_evs[j_g - 1].tick_start) + TAP_GATE_TICKS
            if max_tick > 0:
                g_end = min(max_tick - 15, g_end)
            if g_end > g_start:
                evs_x.append(NoteEvent(t=g_start, n=PITCH_GLISSANDO_PRO, L=int(g_end - g_start), v=FREEFORM_LANE_VELOCITY, tk=1, ch=ch))
                gliss_ranges.append((int(work_evs[idx_g].tick_start), g_end))
            idx_g = j_g
        else:
            idx_g += 1

    # 2-note Pro Keys Trill (MIDI 127)
    idx_t = 0
    while idx_t < n_w - 5:
        if len(work_evs[idx_t].pitches) != 1 or len(work_evs[idx_t + 1].pitches) != 1:
            idx_t += 1
            continue
        pa = work_evs[idx_t].pitches[0]
        pb = work_evs[idx_t + 1].pitches[0]
        dt0 = work_evs[idx_t + 1].tick_start - work_evs[idx_t].tick_start
        if pa == pb or abs(pb - pa) > 4 or dt0 <= 0 or dt0 > GRID_12TH:
            idx_t += 1
            continue
        j_t = idx_t + 2
        while j_t < n_w:
            if len(work_evs[j_t].pitches) != 1:
                break
            dts = work_evs[j_t].tick_start - work_evs[j_t - 1].tick_start
            exp_p = pa if ((j_t - idx_t) % 2 == 0) else pb
            if dts <= 0 or dts > GRID_12TH or work_evs[j_t].pitches[0] != exp_p:
                break
            j_t += 1
        if (j_t - idx_t) >= 6:
            t_s = int(work_evs[idx_t].tick_start)
            t_e = int(work_evs[j_t - 1].tick_start) + 15
            if max_tick > 0:
                t_e = min(max_tick, t_e)
            if t_e - t_s >= GRID_4TH and not any(not (t_e <= g0 or t_s >= g1) for g0, g1 in gliss_ranges):
                evs_x.append(NoteEvent(t=t_s, n=PITCH_TRILL_LANE, L=int(t_e - t_s), v=FREEFORM_LANE_VELOCITY, tk=1, ch=ch))
            idx_t = j_t
        else:
            idx_t += 1

    if not eff_rbn_strict:
        evs_x.append(MetaEvent(0, M_TEXT, "pro_keys_accuracy_mode", tk=1))
    evs_x.sort(key=lambda e: (int(e.t), 0 if isinstance(e, MetaEvent) else 1, int(getattr(e, "n", 0))))

    # ------------------------------------------------------------------
    # 2..4. PART REAL_KEYS_H / PART REAL_KEYS_M / PART REAL_KEYS_E
    # ------------------------------------------------------------------
    reduced_pk_evs, reduced_pk_stats = reduce_pro_keys_difficulties(
        work_evs=work_evs,
        shifts_x=shifts_x,
        max_tick=max_tick,
        global_bpm=global_bpm,
        tick_to_bpm_fn=tick_to_bpm_fn,
        ch=ch,
        viewport_table={k: (v[0], v[1]) for k, v in PRO_KEYS_VIEWPORTS.items()},
        dial=pk_dial,
        ticks_per_measure=ticks_per_measure,
    )
    evs_h = reduced_pk_evs["PART REAL_KEYS_H"]
    evs_m = reduced_pk_evs["PART REAL_KEYS_M"]
    evs_e = reduced_pk_evs["PART REAL_KEYS_E"]

    # ------------------------------------------------------------------
    # 5. PART KEYS_ANIM_RH (54..72 biased) & PART KEYS_ANIM_LH (48..64 biased, non-clipping)
    # ------------------------------------------------------------------
    evs_anim_rh: List[NoteEvent] = []
    evs_anim_lh: List[NoteEvent] = []
    for idx_a, ev in enumerate(work_evs):
        t0 = int(ev.tick_start)
        if max_tick > 0 and t0 >= max_tick:
            continue
        nxt_t = int(work_evs[idx_a + 1].tick_start) if (idx_a + 1) < len(work_evs) else (int(ev.tick_end) + 480)
        anim_L = max(30, min(int(ev.tick_end) - t0, max(30, nxt_t - t0 - 15)))
        if max_tick > 0 and t0 + anim_L > max_tick:
            anim_L = max(1, max_tick - t0)

        rh_p_list: List[int] = []
        if ev.rh_anim_pitches:
            rh_p_list = [int(np.clip(p if p >= 54 else (p + 12 if p + 12 <= 72 else p), 54, 72)) for p in ev.rh_anim_pitches]
        elif not ev.is_lh_handoff:
            rh_p_list = [int(np.clip(p if p >= 54 else (p + 12 if p + 12 <= 72 else p), 54, 72)) for p in ev.pitches]
        rh_p_list = sorted(set(rh_p_list))
        for pr in rh_p_list:
            evs_anim_rh.append(NoteEvent(t=t0, n=Pitch(int(pr)), L=int(anim_L), v=96, tk=1, ch=ch))

        lh_cap = min(64, (min(rh_p_list) - 2) if rh_p_list else 64)
        lh_src = ev.lh_pitches if ev.lh_pitches else ([min(ev.pitches)] if ev.is_lh_handoff else [])
        lh_p_list: List[int] = []
        for pl in lh_src:
            pf = int(pl)
            while pf > lh_cap and pf - 12 >= 48:
                pf -= 12
            if 48 <= pf <= max(48, lh_cap):
                lh_p_list.append(pf)
        for pl in sorted(set(lh_p_list)):
            evs_anim_lh.append(NoteEvent(t=t0, n=Pitch(int(pl)), L=int(anim_L), v=96, tk=1, ch=ch))

    pro_tracks = {
        "PART REAL_KEYS_X": EventList(evs_x, duration=max_tick),
        "PART REAL_KEYS_H": EventList(evs_h, duration=max_tick),
        "PART REAL_KEYS_M": EventList(evs_m, duration=max_tick),
        "PART REAL_KEYS_E": EventList(evs_e, duration=max_tick),
        "PART KEYS_ANIM_RH": EventList(evs_anim_rh, duration=max_tick),
        "PART KEYS_ANIM_LH": EventList(evs_anim_lh, duration=max_tick),
    }
    pro_stats = {
        "PART REAL_KEYS_X": {"onsets": len(work_evs), "gems": x_gems, "chords": x_chords, "shifts": len(shifts_x)},
        "PART REAL_KEYS_H": dict(reduced_pk_stats["PART REAL_KEYS_H"]),
        "PART REAL_KEYS_M": dict(reduced_pk_stats["PART REAL_KEYS_M"]),
        "PART REAL_KEYS_E": dict(reduced_pk_stats["PART REAL_KEYS_E"]),
        "PART KEYS_ANIM_RH": {"notes": len(evs_anim_rh)},
        "PART KEYS_ANIM_LH": {"notes": len(evs_anim_lh)},
    }
    return pro_tracks, pro_stats


def compile_key_events_to_5lane_track(
    key_events: List[KeyEvent],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tick_to_bpm_fn: Optional[Callable[[int], float]] = None,
    tk: int = 4,
    ch: int = 3,
    keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    pro_keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    emit_solo_markers: bool = False,
    audio_chroma: Optional[np.ndarray] = None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> Tuple[EventList, int, int, dict]:
    """
    Compile a list of `KeyEvent` objects into a 4-difficulty RB3/YARG `PART KEYS` Pytakt `EventList`
    (plus synchronized `PART REAL_KEYS_X/H/M/E` and `PART KEYS_ANIM_RH/LH` stored in `stats["pro_keys_tracks"]`).
    """
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    k_dial = clamp_instrument_dial(keys_dial)
    pk_dial = clamp_instrument_dial(pro_keys_dial)
    k_params = resolve_instrument_dial_params("KEYS_5LANE", k_dial)
    allow_5l_triads = bool(k_params["allow_5lane_triads"])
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
        empty_pro, empty_pro_st = build_pro_keys_tracks(
            [], beat_ticks, global_bpm, tick_to_bpm_fn, ch=ch, pro_keys_dial=pk_dial
        )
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
            "solo_sections": 0,
            "trill_lanes": 0,
            "difficulties": empty_diff,
            "pro_keys_tracks": empty_pro,
            "pro_keys_stats": empty_pro_st,
        }

    map_pro_to_5lane_keys(key_events)
    if not allow_5l_triads:
        for ev_k in key_events:
            l_cur = sorted(set(ev_k.lanes_5))
            if len(l_cur) >= 3:
                ev_k.lanes_5 = [l_cur[-2], l_cur[-1]]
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

        allow_keys_forced_hopo = bool(EXPERT_CHARTING_RULES["KEYS_5LANE"].get("allow_forced_hopo", False))
        is_hopo = False
        if i > 0 and allow_keys_forced_hopo:
            dt = t_cur - prev_tick
            is_chord = len(lanes) > 1 or len(prev_lanes) > 1
            same_lane = lanes == prev_lanes
            attack_ratio = float(ev.attack_rms) / max(float(prev_attack_rms), 1e-6)

            if is_chord or same_lane or dt > 240:
                is_hopo = False
            elif dt <= 160 and (attack_ratio < 1.35 or ev.is_grace_note):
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

        p_list_ev = ev.raw_pitches if ev.raw_pitches else ev.pitches
        raw_mel_ev = getattr(ev, "melody_pitch", None)
        mel_p_ev = int(raw_mel_ev) if (raw_mel_ev is not None and int(raw_mel_ev) > 0) else (int(max(p_list_ev)) if p_list_ev else 0)
        resolved_events.append(
            {
                "key_event_idx": i,
                "tick": t_cur,
                "lanes": lanes,
                "L": max_L,
                "raw_dur": max(TAP_GATE_TICKS, int(ev.tick_end - t_cur)),
                "attack_rms": float(ev.attack_rms),
                "is_hopo": is_hopo,
                "is_banjo": False,
                "is_hook": False,
                "pitches": list(p_list_ev),
                "melody_pitch": mel_p_ev,
                "riff_cluster_id": ev.riff_cluster_id,
            }
        )
        prev_tick = t_cur
        prev_lanes = lanes
        prev_attack_rms = float(ev.attack_rms)
        prev_was_hopo = is_hopo

    trill_evs = _detect_5lane_keys_trills(key_events, max_tick=max_tick, tk=tk, ch=ch)
    keys_polish_log: dict = {"riffs_locked": 0, "stutters_smoothed": 0}
    if auto_polish and resolved_events:
        prot_r = [(int(ev.t), int(ev.t) + int(ev.L)) for ev in trill_evs if getattr(ev, "n", 0) in (126, 127)]
        resolved_events, keys_polish_log = apply_auto_polish_pass(
            resolved_events,
            tempo_bpm=global_bpm,
            total_ticks=max_tick,
            instrument="KEYS_5LANE",
            audio_chroma=audio_chroma,
            protected_ranges=prot_r,
            ticks_per_measure=ticks_per_measure,
        )
        max_cn_k = int(EXPERT_CHARTING_RULES["KEYS_5LANE"].get("max_chord_notes", 3))
        allow_keys_forced_hopo = bool(EXPERT_CHARTING_RULES["KEYS_5LANE"].get("allow_forced_hopo", False))
        tick_to_ev_map = {int(ke.tick_start): ke for ke in key_events}
        surviving_key_events: List[KeyEvent] = []
        polished_ev_objs: List[Optional[KeyEvent]] = []
        for r_ev in resolved_events:
            lns_k = sorted(set(int(x) for x in r_ev.get("lanes", [0]) if 0 <= int(x) <= 4))[:max_cn_k]
            if not lns_k:
                lns_k = [0]
            r_ev["lanes"] = lns_k
            orig_k_idx = r_ev.get("key_event_idx")
            ev_k_ref = (
                key_events[int(orig_k_idx)]
                if (orig_k_idx is not None and 0 <= int(orig_k_idx) < len(key_events))
                else tick_to_ev_map.get(int(r_ev["tick"]))
            )
            if ev_k_ref is not None:
                if lns_k != ev_k_ref.lanes_5:
                    ev_k_ref.lanes_5 = list(lns_k)
                surviving_key_events.append(ev_k_ref)
            polished_ev_objs.append(ev_k_ref)
        # Re-run broken-chord & sustain release rules over surviving polished events only
        apply_broken_chord_and_sustain_rules(surviving_key_events, tick_to_bpm_fn, allow_broken_chords=True)
        rebuilt_k_notes: List[NoteEvent] = []
        single_note_count = 0
        dyad_count = 0
        triad_count = 0
        sustain_event_count = 0
        sustain_note_count = 0
        hopo_count = 0
        for idx_r, r_ev in enumerate(resolved_events):
            t_r = int(r_ev["tick"])
            L_r = int(r_ev["L"])
            lns_k = r_ev["lanes"]
            if len(lns_k) == 1:
                single_note_count += 1
            elif len(lns_k) == 2:
                dyad_count += 1
            elif len(lns_k) >= 3:
                triad_count += 1
            ev_k_obj = polished_ev_objs[idx_r]
            ev_sustain_gems = 0
            max_dur_ev = TAP_GATE_TICKS
            for ln_k in lns_k:
                l_end = int(ev_k_obj.lane_ends_5.get(ln_k, t_r + L_r)) if ev_k_obj is not None else (t_r + L_r)
                l_dur = max(30, l_end - t_r)
                if 120 < l_dur <= 240:
                    l_dur = TAP_GATE_TICKS
                if l_dur > 240:
                    ev_sustain_gems += 1
                max_dur_ev = max(max_dur_ev, l_dur)
                rebuilt_k_notes.append(
                    NoteEvent(t=t_r, n=EXPERT_PITCHES[int(ln_k)], L=l_dur, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
            prev_lns_k = resolved_events[idx_r - 1]["lanes"] if idx_r > 0 else []
            dt_prev_k = (t_r - int(resolved_events[idx_r - 1]["tick"])) if idx_r > 0 else 999999
            if (
                not allow_keys_forced_hopo
                or idx_r == 0
                or len(lns_k) > 1
                or len(prev_lns_k) > 1
                or lns_k == prev_lns_k
                or dt_prev_k > 240
            ):
                r_ev["is_hopo"] = False
            if r_ev.get("is_hopo"):
                hopo_L = TAP_GATE_TICKS if (120 < max_dur_ev <= 240) else max_dur_ev
                rebuilt_k_notes.append(
                    NoteEvent(t=t_r, n=PITCH_FORCE_HOPO, L=hopo_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                hopo_count += 1
            r_ev["L"] = max_dur_ev
            if ev_sustain_gems > 0:
                sustain_event_count += 1
                sustain_note_count += ev_sustain_gems
        note_events = rebuilt_k_notes

    reduced_events, diff_counts = reduce_keys_difficulties(
        resolved_events,
        global_bpm=global_bpm,
        tk=tk,
        ch=ch,
        dial=k_dial,
        tick_to_bpm_fn=tick_to_bpm_fn,
        ticks_per_measure=ticks_per_measure,
    )
    note_events.extend(reduced_events)

    od_events, od_count = generate_keys_overdrive_phrases(
        [ev["tick"] for ev in resolved_events],
        max_tick=max_tick,
        tk=tk,
        ch=ch,
        ticks_per_measure=ticks_per_measure,
    )
    note_events.extend(od_events)
    od_spans = [(int(e.t), int(e.t + e.L)) for e in od_events]

    solo_spans = _detect_keys_solo_spans(key_events, max_tick=max_tick) if emit_solo_markers else []
    for sl_s, sl_e in solo_spans:
        note_events.append(
            NoteEvent(t=int(sl_s), n=PITCH_SOLO_5LANE, L=int(sl_e - sl_s), v=NOTE_VELOCITY, tk=tk, ch=ch)
        )

    note_events.extend(trill_evs)

    pro_tracks, pro_stats = build_pro_keys_tracks(
        key_events=key_events,
        beat_ticks=beat_ticks,
        global_bpm=global_bpm,
        tick_to_bpm_fn=tick_to_bpm_fn,
        overdrive_spans=od_spans,
        solo_spans=solo_spans,
        ch=ch,
        pro_keys_dial=pk_dial,
        emit_solo_markers=emit_solo_markers,
        ticks_per_measure=ticks_per_measure,
    )

    note_events.sort(key=lambda e: (int(e.t), int(getattr(e, "n", 0))))
    track_score = EventList(note_events, duration=max_tick)

    total_chords = dyad_count + triad_count
    playable_gems = single_note_count + 2 * dyad_count + 3 * triad_count
    n_onsets = len(resolved_events)
    single_note_ratio = round(float(single_note_count) / float(max(n_onsets, 1)), 4)

    # Measure melodic contour correlation between un-folded `melody_pitch` (`raw_pitches[-1]`) and top 5-lane gem
    mel_seq = np.array(
        [
            float(ev.melody_pitch if ev.melody_pitch is not None else (max(ev.raw_pitches) if ev.raw_pitches else max(ev.pitches)))
            for ev in key_events
        ],
        dtype=np.float64,
    )
    lane_seq = np.array([float(max(ev.lanes_5)) if ev.lanes_5 else 0.0 for ev in key_events], dtype=np.float64)
    melodic_contour_corr = 1.0
    melodic_dir_match = 1.0
    if len(mel_seq) >= 3:
        d_mel_arr = np.diff(mel_seq)
        d_lane_arr = np.diff(lane_seq)
        if float(np.std(d_mel_arr)) > 1e-6 and float(np.std(d_lane_arr)) > 1e-6:
            melodic_contour_corr = round(float(np.corrcoef(d_mel_arr, d_lane_arr)[0, 1]), 4)
        nz_m = d_mel_arr != 0.0
        if np.any(nz_m):
            melodic_dir_match = round(float(np.mean(np.sign(d_mel_arr[nz_m]) == np.sign(d_lane_arr[nz_m]))), 4)

    stats = {
        "onset_events": n_onsets,
        "single_notes": single_note_count,
        "single_note_ratio": single_note_ratio,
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
        "solo_sections": len(solo_spans),
        "trill_lanes": len(trill_evs),
        "melodic_contour_corr": melodic_contour_corr,
        "melodic_dir_match": melodic_dir_match,
        "difficulties": diff_counts,
        "pro_keys_tracks": pro_tracks,
        "pro_keys_stats": pro_stats,
        "polish_summary": keys_polish_log,
    }
    return track_score, hopo_count, force_strum_count, stats


def compile_key_events_to_guitar_mirror_track(
    key_events: List[KeyEvent],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tick_to_bpm_fn: Optional[Callable[[int], float]] = None,
    tk: int = 1,
    ch: int = 0,
    medium_mode: str = "strum",
    guitar_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    emit_ld_range_shift: bool = False,
    audio_chroma: Optional[np.ndarray] = None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> Tuple[EventList, int, int, dict]:
    """
    Mirror a `synth_lead` `KeyEvent` list onto `PART GUITAR` (`tk=1, ch=0`)
    when `guitar.wav` is silent or `"synth_to_guitar": true`, enforcing strict RB3 Guitar rules:
      - Zero overlapping broken-chord lanes,
      - Zero forbidden `G+O` 3-note triads (`[0, x, 4]` converted to legal 2-note / adjacent chords),
      - Strict BPM-scaled sustain lengths & sustain gaps, and 4-difficulty Guitar reduction.
    """
    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    g_dial = clamp_instrument_dial(guitar_dial)
    g_params = resolve_instrument_dial_params("GUITAR", g_dial)
    allow_g_triads = bool(g_params["allow_triads"])
    if tick_to_bpm_fn is None:
        def _default_bpm(_t: int) -> float:
            return float(global_bpm)
        tick_to_bpm_fn = _default_bpm

    if not key_events:
        empty_diff = {
            "Hard": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0, "hopos": 0, "force_strums": 0},
            "Medium": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0, "orange_gems": 0},
            "Easy": {"gems": 0, "onsets": 0, "chords": 0, "sustains": 0},
        }
        return EventList([], duration=max_tick), 0, 0, {
            "onset_events": 0,
            "single_notes": 0,
            "chords": 0,
            "collapsed_chords": 0,
            "playable_gems": 0,
            "total_midi_events": 0,
            "sustain_events": 0,
            "sustain_gems": 0,
            "hopo_count": 0,
            "force_strum_count": 0,
            "overdrive_phrases": 0,
            "solo_sections": 0,
            "trill_lanes": 0,
            "tremolo_lanes": 0,
            "mirrored_from_synth_lead": True,
            "difficulties": empty_diff,
        }

    cloned: List[KeyEvent] = [
        KeyEvent(
            tick_start=int(ev.tick_start),
            tick_end=int(ev.tick_end),
            pitches=list(ev.pitches),
            raw_pitches=list(ev.raw_pitches),
            melody_pitch=ev.melody_pitch,
            attack_rms=float(ev.attack_rms),
            riff_cluster_id=ev.riff_cluster_id,
            riff_slot=ev.riff_slot,
            locked_lane=ev.locked_lane,
        )
        for ev in key_events
    ]
    map_pro_to_5lane_keys(cloned)

    note_events: List[NoteEvent] = []
    resolved_events: List[dict] = []
    single_note_count = 0
    chord_count = 0
    sustain_event_count = 0
    sustain_note_count = 0
    hopo_count = 0
    force_strum_count = 0

    prev_tick = 0
    prev_lanes: List[int] = []
    prev_attack_rms = 0.0
    prev_was_hopo = False

    n_ev = len(cloned)
    for i, ev in enumerate(cloned):
        t_cur = int(ev.tick_start)
        lanes = sorted(set(ev.lanes_5))[: (3 if allow_g_triads else 2)]
        if len(lanes) == 3 and 0 in lanes and 4 in lanes:
            mid_l = lanes[1]
            lanes = [0, 2] if mid_l <= 2 else [1, 3]

        bpm = float(tick_to_bpm_fn(t_cur))
        req_gap = 60 if bpm <= 70.0 else (120 if bpm <= 160.0 else 240)
        min_gap_75ms = int(math.ceil(0.075 * bpm * float(TICKS_PER_BEAT) / 60.0))
        req_gap = max(req_gap, min_gap_75ms)
        min_sustain = 240 if bpm <= 70.0 else (360 if bpm <= 160.0 else 600)
        next_t = int(cloned[i + 1].tick_start) if (i + 1) < n_ev else (int(ev.tick_end) + 960)

        max_end = next_t - req_gap
        actual_end = min(int(ev.tick_end), max_end)
        raw_dur = actual_end - t_cur
        if raw_dur > min_sustain:
            gem_L = int(raw_dur)
            is_sustain = True
        else:
            gem_L = max(30, min(TAP_GATE_TICKS, next_t - t_cur - 30))
            is_sustain = False

        if len(lanes) == 1:
            single_note_count += 1
        else:
            chord_count += 1

        if is_sustain:
            sustain_event_count += 1
            sustain_note_count += len(lanes)

        is_hopo = False
        if i > 0:
            dt = t_cur - prev_tick
            is_chord = len(lanes) > 1 or len(prev_lanes) > 1
            same_lane = lanes == prev_lanes
            attack_ratio = float(ev.attack_rms) / max(float(prev_attack_rms), 1e-6)
            if (not is_chord) and (not same_lane) and dt <= 160 and attack_ratio < 1.35:
                is_hopo = True
                note_events.append(
                    NoteEvent(t=t_cur, n=PITCH_FORCE_HOPO, L=gem_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                hopo_count += 1
            elif (
                (not is_chord)
                and (not same_lane)
                and (160 < dt <= 240)
                and (attack_ratio <= 0.78 or (prev_was_hopo and attack_ratio <= 1.10))
            ):
                is_hopo = True
                note_events.append(
                    NoteEvent(t=t_cur, n=PITCH_FORCE_HOPO, L=gem_L, v=NOTE_VELOCITY, tk=tk, ch=ch)
                )
                hopo_count += 1

        for lane in lanes:
            note_events.append(
                NoteEvent(
                    t=t_cur,
                    n=EXPERT_PITCHES[lane],
                    L=gem_L,
                    v=NOTE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )

        p_list_ev = ev.raw_pitches if ev.raw_pitches else ev.pitches
        resolved_events.append(
            {
                "tick": t_cur,
                "lanes": lanes,
                "L": gem_L,
                "raw_dur": max(TAP_GATE_TICKS, int(ev.tick_end - t_cur)),
                "attack_rms": float(ev.attack_rms),
                "is_hopo": is_hopo,
                "is_banjo": False,
                "is_hook": False,
                "pitches": list(p_list_ev),
                "riff_cluster_id": ev.riff_cluster_id,
                "local_bpm": float(bpm),
            }
        )
        prev_tick = t_cur
        prev_lanes = lanes
        prev_attack_rms = float(ev.attack_rms)
        prev_was_hopo = is_hopo

    mirror_polish_log: dict = {"riffs_locked": 0, "stutters_smoothed": 0}
    if auto_polish and resolved_events:
        resolved_events, mirror_polish_log = apply_auto_polish_pass(
            resolved_events,
            tempo_bpm=global_bpm,
            total_ticks=max_tick,
            instrument="GUITAR",
            audio_chroma=audio_chroma,
            protected_ranges=None,
            ticks_per_measure=ticks_per_measure,
        )
        if int(mirror_polish_log.get("riffs_locked", 0)) > 0 or int(mirror_polish_log.get("stutters_smoothed", 0)) > 0:
            rebuilt_m_notes: List[NoteEvent] = []
            hopo_count = 0
            for idx_m, r_ev in enumerate(resolved_events):
                lns_m = sorted(set(max(0, min(4, int(x))) for x in (r_ev.get("lanes") or [0])))[
                    : (3 if allow_g_triads else 2)
                ]
                if len(lns_m) == 3 and 0 in lns_m and 4 in lns_m:
                    mid_l = lns_m[1]
                    lns_m = [0, 2] if mid_l <= 2 else [1, 3]
                r_ev["lanes"] = lns_m
                t_r = int(r_ev["tick"])
                L_r = int(r_ev["L"])
                prev_lns_m = resolved_events[idx_m - 1]["lanes"] if idx_m > 0 else []
                dt_prev_m = (t_r - int(resolved_events[idx_m - 1]["tick"])) if idx_m > 0 else 999999
                if (
                    idx_m == 0
                    or len(lns_m) > 1
                    or len(prev_lns_m) > 1
                    or lns_m == prev_lns_m
                    or dt_prev_m <= 0
                    or dt_prev_m > GRID_8TH
                ):
                    r_ev["is_hopo"] = False
                if r_ev.get("is_hopo"):
                    rebuilt_m_notes.append(
                        NoteEvent(t=t_r, n=PITCH_FORCE_HOPO, L=L_r, v=NOTE_VELOCITY, tk=tk, ch=ch)
                    )
                    hopo_count += 1
                for ln_m in lns_m:
                    rebuilt_m_notes.append(
                        NoteEvent(t=t_r, n=EXPERT_PITCHES[int(ln_m)], L=L_r, v=NOTE_VELOCITY, tk=tk, ch=ch)
                    )
            note_events = rebuilt_m_notes

    min_sustain_global = 240 if global_bpm <= 70.0 else (360 if global_bpm <= 160.0 else 600)
    sustain_gap_global = 60 if global_bpm <= 70.0 else (120 if global_bpm <= 160.0 else 240)
    reduced_events, diff_counts = reduce_5lane_difficulties(
        resolved_events,
        min_sustain_ticks=min_sustain_global,
        sustain_gap_ticks=sustain_gap_global,
        tk=tk,
        ch=ch,
        medium_mode=medium_mode,
        global_bpm=global_bpm,
        is_bass=False,
        dial=g_dial,
        emit_ld_range_shift=emit_ld_range_shift,
        tick_to_bpm_fn=tick_to_bpm_fn,
        ticks_per_measure=ticks_per_measure,
    )
    note_events.extend(reduced_events)

    od_events, od_count = generate_keys_overdrive_phrases(
        [ev["tick"] for ev in resolved_events],
        max_tick=max_tick,
        tk=tk,
        ch=ch,
        ticks_per_measure=ticks_per_measure,
    )
    note_events.extend(od_events)

    note_events.sort(
        key=lambda e: (int(e.t), 0 if isinstance(e, MetaEvent) else 1, int(getattr(e, "n", 0)))
    )
    track_score = EventList(note_events, duration=max_tick)
    playable_gems = sum(len(ev["lanes"]) for ev in resolved_events)
    stats = {
        "onset_events": len(resolved_events),
        "single_notes": single_note_count,
        "chords": chord_count,
        "collapsed_chords": 0,
        "playable_gems": playable_gems,
        "total_midi_events": len(note_events),
        "sustain_events": sustain_event_count,
        "sustain_gems": sustain_note_count,
        "hopo_count": hopo_count,
        "force_strum_count": force_strum_count,
        "overdrive_phrases": od_count,
        "solo_sections": 0,
        "trill_lanes": 0,
        "tremolo_lanes": 0,
        "mirrored_from_synth_lead": True,
        "difficulties": diff_counts,
        "polish_summary": mirror_polish_log,
    }
    return track_score, hopo_count, force_strum_count, stats


def _find_transkun_cli() -> Optional[List[str]]:
    """
    Discover an installed Transkun CLI or Python module entry point.
    Checks PATH (`transkun`), current Python environment (`python -m transkun.transcribe`),
    and known local Conda Piano environment (`C:\\Projects\\Piano\\.conda\\Scripts\\transkun.exe`).
    """
    if os.environ.get("AUTOCHARTER_DISABLE_TRANSKUN", "").strip() in ("1", "true", "yes"):
        return None
    exe_on_path = shutil.which("transkun")
    if exe_on_path:
        return [exe_on_path]
    if importlib.util.find_spec("transkun") is not None:
        return [sys.executable, "-m", "transkun.transcribe"]
    for known_exe in (
        r"C:\Projects\Piano\.conda\Scripts\transkun.exe",
        r"c:\Projects\Piano\.conda\Scripts\transkun.exe",
    ):
        if os.path.isfile(known_exe):
            return [known_exe]
    return None


def is_deformer_synth_dominant(piano_wav: Optional[str]) -> bool:
    """
    Return True when non-Ensemble DeFormer 12-stem `keys_synth.wav` dominates near-silent
    `piano_acoustic.wav` (`ks >= 0.010`, `pa < 0.012`, `ks >= 1.50 * pa`), indicating that
    Transkun acoustic-piano transcription should be bypassed in favor of CQT synth-keys.
    """
    if not piano_wav:
        return False
    stem_dir = os.path.dirname(os.path.abspath(piano_wav))
    mode_p = os.path.join(stem_dir, ".stem_mode")
    if os.path.isfile(mode_p):
        try:
            with open(mode_p, "r", encoding="utf-8") as mf:
                if mf.read().strip().lower().startswith("ensemble_"):
                    return False
        except OSError:
            pass
    pa_path = os.path.join(stem_dir, "piano_acoustic.wav")
    ks_path = os.path.join(stem_dir, "keys_synth.wav")
    if not (os.path.isfile(pa_path) and os.path.isfile(ks_path)):
        return False
    try:
        y_pa_chk, _ = librosa.load(pa_path, sr=11025, mono=True)
        y_ks_chk, _ = librosa.load(ks_path, sr=11025, mono=True)
        pa_rms_chk = float(np.sqrt(np.mean(y_pa_chk ** 2))) if y_pa_chk.size > 0 else 0.0
        ks_rms_chk = float(np.sqrt(np.mean(y_ks_chk ** 2))) if y_ks_chk.size > 0 else 0.0
        if ks_rms_chk >= 0.010 and pa_rms_chk < 0.012 and ks_rms_chk >= 1.50 * max(pa_rms_chk, 1e-6):
            print(
                f"  [DeFormerKeysGuard] Bypassing Transkun piano transcription (keys_synth={ks_rms_chk:.3f} "
                f"dominates piano_acoustic={pa_rms_chk:.3f}) -> using CQT synth-keys transcription",
                flush=True,
            )
            return True
    except Exception:
        pass
    return False


def is_piano_stem_too_quiet_for_transkun(piano_wav: Optional[str]) -> bool:
    """
    Return True when `piano_wav` (or DeFormer `piano_acoustic.wav`) is near-silent bleed
    where Transkun's internal normalization would hallucinate notes from stem residuals:
      - DeFormer `piano_acoustic.wav` RMS < `0.0030` (skipped for `ensemble_*` modes)
      - OR `piano.wav` RMS < `0.0055` while `guitar.wav` RMS >= `0.015` and `piano < 0.20 * guitar`
    """
    if not piano_wav or not os.path.isfile(piano_wav):
        return False
    stem_dir = os.path.dirname(os.path.abspath(piano_wav))
    mode_p = os.path.join(stem_dir, ".stem_mode")
    if os.path.isfile(mode_p):
        try:
            with open(mode_p, "r", encoding="utf-8") as mf:
                if mf.read().strip().lower().startswith("ensemble_"):
                    return False
        except OSError:
            pass

    def _fast_rms(wav_p: str) -> Optional[float]:
        if not os.path.isfile(wav_p):
            return None
        try:
            y_raw, _ = _sf.read(wav_p, dtype="float32")
            if y_raw.size == 0:
                return 0.0
            if y_raw.ndim > 1:
                y_raw = y_raw.mean(axis=1)
            y_ds = y_raw[::4]
            return float(np.sqrt(np.mean(y_ds * y_ds))) if y_ds.size > 0 else 0.0
        except Exception:
            return None

    pa_path = os.path.join(stem_dir, "piano_acoustic.wav")
    if os.path.isfile(pa_path):
        pa_rms = _fast_rms(pa_path)
        if pa_rms is not None and pa_rms < 0.0030:
            print(
                f"  [TranskunGuard] Skipping Transkun (DeFormer piano_acoustic.wav near-silent: rms={pa_rms:.4f})",
                flush=True,
            )
            return True

    p_rms = _fast_rms(piano_wav)
    g_rms = _fast_rms(os.path.join(stem_dir, "guitar.wav"))
    if p_rms is not None and g_rms is not None:
        if p_rms < 0.0055 and g_rms >= 0.015 and p_rms < 0.20 * g_rms:
            print(
                f"  [TranskunGuard] Skipping Transkun (whisper-quiet piano bleed: piano_rms={p_rms:.4f}, guitar_rms={g_rms:.4f})",
                flush=True,
            )
            return True
    return False


def _discover_transkun_midi_path(
    piano_wav: str,
    explicit_midi_path: Optional[str] = None,
    disable_transkun: bool = False,
) -> Optional[str]:
    """
    Locate an existing Transkun piano MIDI file for `piano_wav`:
      1. `explicit_midi_path` if provided
      2. `<stem_dir>/piano.mid` or `<stem_dir>/_transkun_piano.mid` (newer than `piano_wav`)
      3. Google Drive Bridge mirror `G:\\My Drive\\AutoCharter_Bridge\\stems_demucs\\htdemucs_6s\\<song_folder>\\piano.mid`
         (caching a local copy to `<stem_dir>/_transkun_piano.mid` when found).
    """
    if explicit_midi_path and os.path.isfile(explicit_midi_path) and os.path.getsize(explicit_midi_path) > 64:
        return os.path.abspath(explicit_midi_path)

    if disable_transkun or os.environ.get("AUTOCHARTER_DISABLE_TRANSKUN", "").strip().lower() in ("1", "true", "yes"):
        return None

    if not piano_wav:
        return None

    if is_deformer_synth_dominant(piano_wav):
        return None
    if is_piano_stem_too_quiet_for_transkun(piano_wav):
        return None

    stem_dir = os.path.dirname(os.path.abspath(piano_wav))
    song_folder = os.path.basename(stem_dir)
    song_clean = song_folder[:-6] if song_folder.endswith("_fixed") else song_folder
    piano_mtime = os.path.getmtime(piano_wav) if os.path.isfile(piano_wav) else 0.0

    local_cands = [
        (os.path.join(stem_dir, "piano.mid"), False),
        (os.path.join(stem_dir, "_transkun_piano.mid"), True),
    ]
    for lc, check_mtime in local_cands:
        if os.path.isfile(lc) and os.path.getsize(lc) > 64:
            if check_mtime and piano_mtime > 0.0 and os.path.getmtime(lc) + 1.0 < piano_mtime:
                continue
            return lc

    bridge_root = os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge"
    bridge_roots = [
        os.path.join(bridge_root, "stems_demucs", "htdemucs_6s"),
        os.path.join(bridge_root, "Songs to Chart"),
    ]
    for br in bridge_roots:
        if not os.path.isdir(br):
            continue
        for sub in (song_folder, song_clean):
            for fname in ("piano.mid", "_transkun_piano.mid", f"{sub}.mid"):
                cand = os.path.join(br, sub, fname)
                if os.path.isfile(cand) and os.path.getsize(cand) > 64:
                    if fname == "_transkun_piano.mid" and piano_mtime > 0.0 and os.path.getmtime(cand) + 1.0 < piano_mtime:
                        continue
                    cache_dst = os.path.join(stem_dir, "_transkun_piano.mid")
                    if os.path.isdir(stem_dir) and not os.path.isfile(cache_dst):
                        try:
                            shutil.copy2(cand, cache_dst)
                        except Exception:
                            pass
                    return cand
    return None


def load_transkun_midi_events(
    midi_path: str,
    time_to_tick_fn: Callable[[float], int],
    tick_to_bpm_fn: Optional[Callable[[int], float]] = None,
    pad_sec: float = 0.0,
    y_piano: Optional[np.ndarray] = None,
    sr: int = SR,
    min_velocity: int = 22,
    coalesce_sec: float = 0.035,
    keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    pro_keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> Tuple[List[KeyEvent], dict]:
    """
    v5.5.2 Expert-Faithful Transkun Polyphonic Piano MIDI Compiler:
      1. Filters ultra-low-velocity ghost bleed (`velocity < 22`), tracking `CC64` sustain pedal count.
      2. Auto-aligns lead-in pad offset (`+0.0s` if generated from padded `stems_demucs/.../piano.wav`,
         or `+.lead_in_pad_sec` if generated from unpadded source audio).
      3. Preserves ALL real onset clusters (`>= 2.50s`), including all interleaved Left-Hand (`< MIDI 52`)
         strikes while the Right Hand rests or holds an earlier sustain (merging clusters only when they
         quantize to the exact same grid tick).
      4. Two-Handed Pitch-Class Voicing Extraction:
         - Deduplicates pure octave doublings (`p % 12`) ONLY when `len(P) > 3` so defining 3-note triads
           and 2-note octave dyads keep their true note count (`1..3` notes on 5-Lane `PART KEYS`; up to
           `4` notes within 1 octave on `PART REAL_KEYS_X`).
         - Combines simultaneous Left-Hand (`< 52`) + Right-Hand (`>= 52`) strikes into a 2-note dyad
           `[lh_top_folded_below_rh, rh_note]` (when RH plays 1 note) or a 3-note triad (when RH plays
           2 notes and LH plays a distinct root pitch class, or 3 distinct voices span both hands).
      5. RBN/C3 Playability Guards on Expert Chords:
         - 1-note cluster -> Single note (`1` gem).
         - 2-note cluster -> 2-note dyad (`2` gems), unless `dt_to_next < 120` ticks.
         - 3+ note cluster -> 3-note triad (`3` gems) whenever `dt_to_next >= 240` ticks OR the next
           onset repeats the exact same chord (`dt_to_next >= 120` ticks); steps down to top 2-note dyad
           `[support, skyline]` on fast `120 <= dt_to_next < 240`-tick chord/pitch changes.
    """
    mf = mido.MidiFile(midi_path)

    abs_sec = 0.0
    active_notes: Dict[Tuple[int, int], List[Tuple[float, int]]] = {}
    pedal_down: Dict[int, bool] = {}
    pedal_held: Dict[int, List[dict]] = {}
    raw_notes: List[dict] = []
    cc64_count = 0

    for msg in mf:
        abs_sec += float(msg.time)
        if msg.type == "control_change" and getattr(msg, "control", -1) == 64:
            cc64_count += 1
            ch_c = int(getattr(msg, "channel", 0))
            was_down = pedal_down.get(ch_c, False)
            is_down = int(msg.value) >= 64
            pedal_down[ch_c] = is_down
            if was_down and not is_down:
                for p_note in pedal_held.pop(ch_c, []):
                    p_note["pedal_end"] = float(min(p_note["start"] + 4.5, max(p_note["end"], abs_sec)))
        elif msg.type == "note_on" and msg.velocity > 0:
            ch_n = int(msg.channel)
            if ch_n in pedal_held:
                rem_held = []
                for p_note in pedal_held[ch_n]:
                    if int(p_note["pitch"]) == int(msg.note):
                        p_note["pedal_end"] = float(min(p_note["start"] + 4.5, max(p_note["end"], abs_sec)))
                    else:
                        rem_held.append(p_note)
                pedal_held[ch_n] = rem_held
            active_notes.setdefault((ch_n, int(msg.note)), []).append((abs_sec, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            ch_n = int(msg.channel)
            stack = active_notes.get((ch_n, int(msg.note)), [])
            if stack:
                s_t, vel = stack.pop(0)
                f_end = float(max(s_t + 0.04, abs_sec))
                nd = {
                    "start": float(s_t),
                    "end": f_end,
                    "pedal_end": f_end,
                    "pitch": int(msg.note),
                    "vel": int(vel),
                }
                raw_notes.append(nd)
                if pedal_down.get(ch_n, False):
                    pedal_held.setdefault(ch_n, []).append(nd)

    for _ch_p, held_list in pedal_held.items():
        for p_note in held_list:
            p_note["pedal_end"] = float(min(p_note["start"] + 4.5, max(p_note["end"], abs_sec)))

    for (_ch_k, p_k), rem_stack in active_notes.items():
        for s_t, vel in rem_stack:
            f_end = float(max(s_t + 0.25, abs_sec))
            raw_notes.append(
                {
                    "start": float(s_t),
                    "end": f_end,
                    "pedal_end": f_end,
                    "pitch": int(p_k),
                    "vel": int(vel),
                }
            )

    k_dial = clamp_instrument_dial(keys_dial)
    pk_dial = clamp_instrument_dial(pro_keys_dial)
    k_params = resolve_instrument_dial_params("KEYS_5LANE", k_dial)
    pk_params = resolve_instrument_dial_params("PRO_KEYS_25", pk_dial)
    allow_5l_triads = bool(k_params["allow_5lane_triads"])
    tk_min_dyad_ms = float(k_params["tk_min_dyad_ms"])
    tk_min_triad_ms = float(k_params["tk_min_triad_ms"])
    tk_triad_cooldown = int(k_params["tk_triad_cooldown_ticks"])
    tk_triad_beat_mod = int(k_params["tk_triad_beat_mod"])
    if k_dial == DEFAULT_INSTRUMENT_DIAL:
        eff_min_vel = int(min_velocity)
    elif k_dial < DEFAULT_INSTRUMENT_DIAL:
        eff_min_vel = int(min_velocity) + (DEFAULT_INSTRUMENT_DIAL - k_dial) * 6
    else:
        eff_min_vel = max(8, int(round(float(min_velocity) - (k_dial - DEFAULT_INSTRUMENT_DIAL) * 2.5)))

    total_raw_notes = len(raw_notes)
    filtered_notes = [n for n in raw_notes if int(n["vel"]) >= eff_min_vel]
    filtered_notes.sort(key=lambda x: (x["start"], x["pitch"]))

    empty_meta = {
        "midi_path": midi_path,
        "raw_notes": total_raw_notes,
        "kept_notes": len(filtered_notes),
        "cc64_events": cc64_count,
        "offset_sec": 0.0,
        "clusters": 0,
        "events": 0,
        "lh_handoffs": 0,
        "single_notes": 0,
        "dyads": 0,
        "triads": 0,
    }
    if not filtered_notes:
        return [], empty_meta

    # Auto-align lead-in pad offset (+0.0s if generated from padded stem, +pad_sec if from unpadded audio)
    offset_sec = 0.0
    eff_pad = max(0.0, float(pad_sec))
    first_raw_sec = float(filtered_notes[0]["start"])
    if eff_pad > 0.05:
        if y_piano is not None and y_piano.size > int(sr * (eff_pad + 1.0)):
            lead_samples = int(round(0.75 * eff_pad * sr))
            lead_rms = float(np.sqrt(np.mean(y_piano[: max(1, lead_samples)] ** 2)))
            if first_raw_sec < 0.75 * eff_pad and lead_rms < 1e-3:
                offset_sec = eff_pad
            else:
                oenv = librosa.onset.onset_strength(y=y_piano, sr=sr, hop_length=HOP_LENGTH)
                f_dt = float(HOP_LENGTH) / float(sr)
                starts_arr = np.array([n["start"] for n in filtered_notes], dtype=np.float64)

                def _align_score(sh: float) -> float:
                    f_idxs = np.round((starts_arr + sh) / max(f_dt, 1e-6)).astype(np.int64)
                    win = max(3, int(round(0.070 / max(f_dt, 1e-6))))
                    vals = [
                        float(np.max(oenv[max(0, int(fi)) : min(len(oenv), int(fi) + win)]))
                        for fi in f_idxs
                        if 0 <= int(fi) < len(oenv) - 1
                    ]
                    return float(np.mean(vals)) if vals else 0.0

                sc0 = _align_score(0.0)
                sc_pad = _align_score(eff_pad)
                offset_sec = eff_pad if (sc_pad > 1.15 * max(sc0, 1e-6)) else 0.0
        else:
            offset_sec = eff_pad if first_raw_sec < max(0.50, eff_pad - 0.25) else 0.0

    shifted_notes: List[dict] = []
    min_playable_sec = 2.50
    for n in filtered_notes:
        st_s = float(n["start"]) + offset_sec
        en_s = float(n["end"]) + offset_sec
        ped_s = float(n.get("pedal_end", n["end"])) + offset_sec
        if st_s < min_playable_sec:
            continue
        shifted_notes.append(
            {
                "start": st_s,
                "end": max(st_s + 0.04, en_s),
                "pedal_end": max(st_s + 0.04, en_s, ped_s),
                "pitch": int(n["pitch"]),
                "vel": int(n["vel"]),
            }
        )

    empty_meta["offset_sec"] = round(offset_sec, 4)
    if not shifted_notes:
        return [], empty_meta

    # Coalesce simultaneous chord strikes within <= coalesce_sec (35 ms, <= 52 ms max roll span)
    max_roll_span = max(float(coalesce_sec), 0.052)
    raw_clusters: List[List[dict]] = []
    cur_c = [shifted_notes[0]]
    for n in shifted_notes[1:]:
        if (n["start"] - cur_c[-1]["start"]) <= float(coalesce_sec) and (n["start"] - cur_c[0]["start"]) <= max_roll_span:
            cur_c.append(n)
        else:
            raw_clusters.append(cur_c)
            cur_c = [n]
    raw_clusters.append(cur_c)

    # Preserve ALL real onset clusters (both RH and interleaved LH strikes)
    cand_events: List[dict] = []
    for c_notes in raw_clusters:
        weights = np.array(
            [float(item["vel"]) * (1.15 if int(item["pitch"]) >= 52 else 0.95) for item in c_notes],
            dtype=np.float64,
        )
        t_ons = float(np.sum(np.array([item["start"] for item in c_notes]) * weights) / np.sum(weights))
        raw_tick = float(time_to_tick_fn(t_ons))
        cand_events.append(
            {
                "t_ons": t_ons,
                "raw_tick": raw_tick,
                "notes": list(c_notes),
            }
        )

    # Quantize onsets to Stage 2 beat grid (16th = 120 / 12th = 160 triplet via beat-level residual error)
    by_beat: Dict[int, List[int]] = {}
    for idx_e, ce in enumerate(cand_events):
        b_id = int(round(ce["raw_tick"]) // TICKS_PER_BEAT)
        by_beat.setdefault(b_id, []).append(idx_e)

    min_fg_tk = int(np.ceil(float(time_to_tick_fn(min_playable_sec)))) if float(shifted_notes[-1]["start"]) >= min_playable_sec else 0

    for _b_id, idxs in by_beat.items():
        err_16 = sum(abs(cand_events[i]["raw_tick"] - round(cand_events[i]["raw_tick"] / float(GRID_16TH)) * GRID_16TH) for i in idxs)
        err_12 = sum(abs(cand_events[i]["raw_tick"] - round(cand_events[i]["raw_tick"] / float(GRID_12TH)) * GRID_12TH) for i in idxs)
        use_12 = (len(idxs) >= 2 and (err_12 + 10.0 * len(idxs)) < err_16) or (len(idxs) == 1 and (err_12 + 16.0) < err_16)
        step_q = GRID_12TH if use_12 else GRID_16TH
        for i in idxs:
            q_tk_v = int(round(cand_events[i]["raw_tick"] / float(step_q)) * step_q)
            if q_tk_v < min_fg_tk:
                q_tk_v = int(np.ceil(float(min_fg_tk) / float(step_q)) * step_q)
            cand_events[i]["t_start"] = q_tk_v

    # Merge ONLY clusters that quantize to the exact same grid tick
    merged_clusters: List[dict] = []
    for ce in cand_events:
        t_q = int(ce["t_start"])
        if merged_clusters and t_q <= int(merged_clusters[-1]["t_start"]):
            merged_clusters[-1]["notes"].extend(ce["notes"])
        else:
            merged_clusters.append(
                {
                    "t_start": t_q,
                    "t_ons": float(ce["t_ons"]),
                    "notes": list(ce["notes"]),
                }
            )

    def _dedup_octaves_keep_top(p_sorted: List[int]) -> List[int]:
        by_pc: Dict[int, int] = {}
        for p_v in p_sorted:
            by_pc[int(p_v) % 12] = int(p_v)
        return sorted(by_pc.values())

    def _fold_lh_below_rh(lh_p: int, rh_low: int) -> int:
        pf = int(lh_p)
        while pf + 12 < rh_low:
            pf += 12
        while pf >= rh_low and pf - 12 >= 24:
            pf -= 12
        return int(pf)

    # Extract Two-Handed Pitch-Class Voicings per quantized cluster
    quant_events: List[dict] = []
    lh_handoff_count = 0

    for mc in merged_clusters:
        by_pitch: Dict[int, dict] = {}
        for item in mc["notes"]:
            p_i = int(item["pitch"])
            if p_i not in by_pitch or int(item["vel"]) > int(by_pitch[p_i]["vel"]):
                by_pitch[p_i] = dict(item)
            else:
                by_pitch[p_i]["end"] = max(float(by_pitch[p_i]["end"]), float(item["end"]))
                by_pitch[p_i]["pedal_end"] = max(
                    float(by_pitch[p_i].get("pedal_end", by_pitch[p_i]["end"])),
                    float(item.get("pedal_end", item["end"])),
                )

        P = sorted(by_pitch.keys())
        mel_p = int(P[-1])
        max_vel = max(int(by_pitch[p]["vel"]) for p in P)
        lh_ps = [p for p in P if p < 52]
        rh_ps = [p for p in P if p >= 52]
        is_lh_only = len(rh_ps) == 0
        if is_lh_only:
            lh_handoff_count += 1

        # Avatar hand animation pitches
        lh_anim: List[int] = []
        for lp in lh_ps:
            pf = int(lp)
            while pf < 48:
                pf += 12
            while pf > 64 and pf - 12 >= 48:
                pf -= 12
            lh_anim.append(int(np.clip(pf, 48, 64)))
        lh_anim = sorted(set(lh_anim))[:3]

        rh_anim: List[int] = []
        for rp in rh_ps:
            pr = int(rp)
            while pr > 72:
                pr -= 12
            while pr < 54 and pr + 12 <= 72:
                pr += 12
            rh_anim.append(int(np.clip(pr, 48, 72)))
        rh_anim = sorted(set(rh_anim))[:3]

        # 5-Lane un-folded voicing (`1..3` notes; deduplicate `p % 12` ONLY when `len(P) > 3`)
        if len(P) == 1:
            voicing_5l = [P[0]]
        elif lh_ps and rh_ps:
            lh_work = _dedup_octaves_keep_top(lh_ps) if len(P) > 3 else list(lh_ps)
            rh_work = _dedup_octaves_keep_top(rh_ps) if len(P) > 3 else list(rh_ps)
            if len(rh_work) == 1:
                rh_note = int(rh_work[0])
                if len(P) == 3 and len(lh_work) == 2 and len({p % 12 for p in P}) == 3 and (P[-1] - P[0]) <= 16:
                    voicing_5l = list(P)
                else:
                    lh_f = _fold_lh_below_rh(lh_work[-1], rh_note)
                    voicing_5l = sorted({lh_f, rh_note})
            elif len(rh_work) == 2:
                rh_lo, rh_hi = int(rh_work[0]), int(rh_work[1])
                distinct_lh = [p for p in lh_work if (p % 12) not in {rh_lo % 12, rh_hi % 12}]
                if distinct_lh:
                    lh_f = _fold_lh_below_rh(distinct_lh[-1], rh_lo)
                    voicing_5l = sorted({lh_f, rh_lo, rh_hi})
                elif len(P) == 3:
                    lh_f = _fold_lh_below_rh(lh_work[-1], rh_lo)
                    voicing_5l = sorted({lh_f, rh_lo, rh_hi})
                else:
                    voicing_5l = [rh_lo, rh_hi]
            else:
                voicing_5l = [int(rh_work[0]), int(rh_work[-2]), int(rh_work[-1])]
        else:
            work_1h = _dedup_octaves_keep_top(P) if len(P) > 3 else list(P)
            if len(P) >= 3 and len(work_1h) < 3:
                for p_cand in reversed(P):
                    if p_cand not in work_1h:
                        work_1h.append(p_cand)
                    if len(work_1h) >= 3:
                        break
                work_1h = sorted(set(work_1h))
            if len(work_1h) <= 3:
                voicing_5l = list(work_1h)
            else:
                voicing_5l = [int(work_1h[0]), int(work_1h[-2]), int(work_1h[-1])]

        # Pro Keys 1-octave voicing (`1..4` notes within <= 12 semitones below `mel_p`, plus full un-truncated RH set)
        pro_full_span = int(pk_params["expert_max_span_st"]) if not bool(pk_params["rbn_strict_expert"]) else 12
        pro_full_cands = {mel_p}
        for p_lo in P[:-1]:
            pf = int(p_lo)
            while pf < mel_p - pro_full_span:
                pf += 12
            if (mel_p - pro_full_span) <= pf <= mel_p:
                pro_full_cands.add(pf)
        voicing_pro_full = sorted(pro_full_cands)
        if not bool(pk_params["rbn_strict_expert"]) and len(voicing_pro_full) > int(pk_params["expert_max_notes"]):
            max_n_full = int(pk_params["expert_max_notes"])
            voicing_pro_full = [voicing_pro_full[0], *voicing_pro_full[-(max_n_full - 1):]]

        work_pro = _dedup_octaves_keep_top(P) if len(P) > 3 else list(P)
        pro_cands = {mel_p}
        for p_lo in work_pro[:-1]:
            pf = int(p_lo)
            while pf < mel_p - 12:
                pf += 12
            if (mel_p - 12) <= pf <= mel_p:
                pro_cands.add(pf)
        voicing_pro = sorted(pro_cands)
        if len(voicing_pro) > 4:
            voicing_pro = [voicing_pro[0], voicing_pro[1], voicing_pro[-2], voicing_pro[-1]]

        # Sustain end time from the active top/chord voices (plus CC64 pedal hold across open holds >= 720t)
        top_ref_ps = [p for p in P if p >= (P[-2] if len(P) >= 2 else P[0])]
        hold_end_sec = max(float(by_pitch[p]["end"]) for p in top_ref_ps)
        pedal_end_sec = max(float(by_pitch[p].get("pedal_end", by_pitch[p]["end"])) for p in top_ref_ps)
        t_s = int(mc["t_start"])
        raw_end_tk = int(round(float(time_to_tick_fn(hold_end_sec)) / 60.0) * 60)
        ped_end_tk = int(round(float(time_to_tick_fn(pedal_end_sec)) / 60.0) * 60)
        t_end = max(t_s + TAP_GATE_TICKS, raw_end_tk)

        quant_events.append(
            {
                "t_start": t_s,
                "t_end": t_end,
                "t_pedal_end": max(t_end, ped_end_tk),
                "melody_pitch": mel_p,
                "voicing_5l": voicing_5l,
                "voicing_pro": voicing_pro,
                "voicing_pro_full": voicing_pro_full,
                "attack_rms": round(max(0.05, float(max_vel) / 100.0), 4),
                "lh_anim": lh_anim,
                "rh_anim": rh_anim,
                "is_lh_only": is_lh_only,
            }
        )

    # Apply RBN/C3 Playability Guards, v5.5.5 Softer Expert Piano Triad Pacing & Real-Time (ms) Chord Clearance
    n_q = len(quant_events)
    out_events: List[KeyEvent] = []
    single_cnt = 0
    dyad_cnt = 0
    triad_cnt = 0
    last_triad_tick = -999999
    last_chord_tick = -999999

    for idx_q, qe in enumerate(quant_events):
        t_start = int(qe["t_start"])
        t_end = int(qe["t_end"])
        mel_p = int(qe["melody_pitch"])
        v5 = list(qe["voicing_5l"])
        vp = list(qe["voicing_pro"])
        dt_to_next = (int(quant_events[idx_q + 1]["t_start"]) - t_start) if (idx_q + 1) < n_q else 1920
        if dt_to_next >= 720 and int(qe["t_pedal_end"]) > t_end:
            # Open >= 1.5-beat pedaled hold (RB3 has no CC64 pedal; sustain up to next onset minus gap without overlapping)
            t_end = max(t_end, min(int(qe["t_pedal_end"]), t_start + dt_to_next - GRID_16TH))
        same_next_chord = ((idx_q + 1) < n_q) and (quant_events[idx_q + 1]["voicing_5l"] == v5)
        next_diff_tick = t_start + 1920
        for j_nxt in range(idx_q + 1, n_q):
            if quant_events[j_nxt]["voicing_5l"] != v5:
                next_diff_tick = int(quant_events[j_nxt]["t_start"])
                break
        dt_to_next_diff = next_diff_tick - t_start

        bpm_cur = (
            float(np.clip(float(tick_to_bpm_fn(t_start)), 40.0, 300.0))
            if tick_to_bpm_fn is not None
            else 120.0
        )
        ms_per_tick = 60000.0 / (480.0 * bpm_cur)
        dt_to_next_ms = float(dt_to_next) * ms_per_tick
        dt_to_next_diff_ms = float(dt_to_next_diff) * ms_per_tick
        ms_since_last_chord = (
            (float(t_start - last_chord_tick) * ms_per_tick)
            if last_chord_tick > -900000
            else 999999.0
        )
        same_prev_chord = (idx_q > 0) and (quant_events[idx_q - 1]["voicing_5l"] == v5)
        if k_dial == DEFAULT_INSTRUMENT_DIAL:
            can_emit_5l_chord = (
                (dt_to_next_ms >= 220.0) and ((bpm_cur < 150.0) or (ms_since_last_chord >= 320.0))
                if bpm_cur >= 135.0
                else (
                    (dt_to_next >= GRID_8TH or same_next_chord or same_prev_chord)
                    and (ms_since_last_chord >= 220.0 or same_prev_chord)
                )
            )
        elif k_dial < DEFAULT_INSTRUMENT_DIAL:
            req_chord_cd_ms = 240.0 + float(DEFAULT_INSTRUMENT_DIAL - k_dial) * 140.0
            can_emit_5l_chord = (dt_to_next >= GRID_16TH) and (dt_to_next_ms >= tk_min_dyad_ms) and (ms_since_last_chord >= req_chord_cd_ms)
        else:
            can_emit_5l_chord = (dt_to_next >= GRID_16TH) and (
                (dt_to_next_ms >= tk_min_dyad_ms) if bpm_cur >= 135.0 else True
            )

        if k_dial <= 2 and len(v5) == 1 and dt_to_next <= GRID_16TH and (t_start % GRID_8TH != 0):
            continue

        if dt_to_next < GRID_16TH or (len(v5) >= 2 and not can_emit_5l_chord):
            # Sub-16th ornament OR sub-threshold chord wall -> collapse to single skyline melody note
            unfolded_ps = [v5[-1]]
            pro_src = [vp[-1]] if (dt_to_next < GRID_16TH or dt_to_next_ms < 160.0) else vp[-2:]
        elif len(v5) >= 3:
            # v5.5.5 + Dial Scaling: Emit 3-note triad on 5-Lane PART KEYS ONLY on strong beats,
            # with dial-scaled clearance (`tk_min_triad_ms`) and cooldown (`tk_triad_cooldown`).
            req_triad_diff_ticks = TICKS_PER_BEAT if k_dial <= DEFAULT_INSTRUMENT_DIAL else GRID_8TH
            can_emit_5l_triad = (
                allow_5l_triads
                and (t_start % tk_triad_beat_mod == 0)
                and (dt_to_next_diff >= req_triad_diff_ticks)
                and (dt_to_next_diff_ms >= tk_min_triad_ms)
                and ((t_start - last_triad_tick) >= tk_triad_cooldown)
            )
            if can_emit_5l_triad:
                unfolded_ps = v5[-3:]
                last_triad_tick = t_start
            else:
                unfolded_ps = v5[-2:]
            last_chord_tick = t_start
            if (dt_to_next >= GRID_8TH and dt_to_next_ms >= tk_min_dyad_ms) or (dt_to_next >= GRID_16TH and same_next_chord):
                pro_src = vp[-4:]
            else:
                pro_src = vp[-2:]
        else:
            unfolded_ps = v5
            if len(unfolded_ps) >= 2:
                last_chord_tick = t_start
            pro_src = (
                vp[-2:]
                if (len(vp) > 2 and (dt_to_next < GRID_8TH or dt_to_next_ms < tk_min_dyad_ms) and not same_next_chord)
                else vp[-4:]
            )

        if len(unfolded_ps) == 1:
            single_cnt += 1
        elif len(unfolded_ps) == 2:
            dyad_cnt += 1
        else:
            triad_cnt += 1

        p_top = pro_src[-1]
        if p_top > 72:
            shift = -12 * ((p_top - 72 + 11) // 12)
        elif pro_src[0] < 48:
            shift = 12 * ((48 - pro_src[0] + 11) // 12)
        else:
            shift = 0
        pro_folded = sorted({int(np.clip(p + shift, 48, 72)) for p in pro_src if 48 <= (p + shift) <= 72})
        if not pro_folded:
            pro_folded = [int(np.clip(p_top + shift, 48, 72))]
        while len(pro_folded) > 1 and (pro_folded[-1] - pro_folded[0]) > 12:
            pro_folded = pro_folded[1:]

        out_events.append(
            KeyEvent(
                tick_start=t_start,
                tick_end=t_end,
                pitches=pro_folded,
                raw_pitches=list(unfolded_ps),
                pro_raw_pitches=(
                    [int(qe["voicing_pro_full"][-1])]
                    if dt_to_next < GRID_16TH and qe.get("voicing_pro_full")
                    else list(qe.get("voicing_pro_full", vp))
                ),
                melody_pitch=mel_p,
                attack_rms=float(qe["attack_rms"]),
                lh_pitches=list(qe["lh_anim"]),
                rh_anim_pitches=list(qe["rh_anim"]),
                is_lh_handoff=bool(qe["is_lh_only"]),
                is_lh_filler=False,
            )
        )

    meta = {
        "midi_path": midi_path,
        "raw_notes": total_raw_notes,
        "kept_notes": len(filtered_notes),
        "cc64_events": cc64_count,
        "offset_sec": round(offset_sec, 4),
        "clusters": len(raw_clusters),
        "events": len(out_events),
        "lh_handoffs": lh_handoff_count,
        "single_notes": single_cnt,
        "dyads": dyad_cnt,
        "triads": triad_cnt,
    }
    return out_events, meta


def load_or_run_transkun_piano_midi(
    piano_wav: str,
    time_to_tick_fn: Callable[[float], int],
    tick_to_bpm_fn: Callable[[int], float],
    y_piano: Optional[np.ndarray] = None,
    sr: int = SR,
    explicit_midi_path: Optional[str] = None,
    run_if_missing: bool = True,
    min_velocity: int = 22,
    keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    pro_keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    disable_transkun: bool = False,
) -> Tuple[List[KeyEvent], Optional[dict]]:
    """
    Locate `<stem_dir>/piano.mid` or `<stem_dir>/_transkun_piano.mid` (or run `transkun`
    automatically if available when `run_if_missing=True`, caching `_transkun_piano.mid`
    locally and mirroring it to the Google Drive `stems_demucs` folder if present),
    auto-align `.lead_in_pad_sec`, and convert Transkun polyphonic piano notes into `KeyEvent`s.
    """
    has_explicit_mid = bool(
        explicit_midi_path and os.path.isfile(explicit_midi_path) and os.path.getsize(explicit_midi_path) > 64
    )
    if not has_explicit_mid:
        if disable_transkun or os.environ.get("AUTOCHARTER_DISABLE_TRANSKUN", "").strip().lower() in ("1", "true", "yes"):
            return [], None
        if is_deformer_synth_dominant(piano_wav):
            return [], None
        if is_piano_stem_too_quiet_for_transkun(piano_wav):
            return [], None

    midi_path = _discover_transkun_midi_path(
        piano_wav=piano_wav,
        explicit_midi_path=explicit_midi_path,
        disable_transkun=disable_transkun,
    )

    if midi_path is None and run_if_missing and piano_wav and os.path.isfile(piano_wav):
        tk_cmd = _find_transkun_cli()
        if tk_cmd is not None:
            stem_dir = os.path.dirname(os.path.abspath(piano_wav))
            song_folder = os.path.basename(stem_dir)
            song_clean = song_folder[:-6] if song_folder.endswith("_fixed") else song_folder
            cache_mid = os.path.join(stem_dir, "_transkun_piano.mid")
            try:
                print(
                    f"  [TranskunMIDI] Running Transkun on '{piano_wav}' -> '{cache_mid}'...",
                    flush=True,
                )
                subprocess.run(
                    [*tk_cmd, os.path.abspath(piano_wav), cache_mid],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                if os.path.isfile(cache_mid) and os.path.getsize(cache_mid) > 64:
                    midi_path = cache_mid
                    # Mirror `_transkun_piano.mid` to Google Drive `stems_demucs` mirror if present
                    bridge_root = os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge"
                    bridge_stems_root = os.path.join(bridge_root, "stems_demucs", "htdemucs_6s")
                    if os.path.isdir(bridge_stems_root):
                        for sub in dict.fromkeys((song_folder, song_clean)):
                            b_dir = os.path.join(bridge_stems_root, sub)
                            if os.path.isdir(b_dir):
                                b_dst = os.path.join(b_dir, "_transkun_piano.mid")
                                if os.path.abspath(b_dst) != os.path.abspath(cache_mid):
                                    try:
                                        shutil.copy2(cache_mid, b_dst)
                                    except Exception:
                                        pass
                                break
            except Exception as exc:
                print(f"  [TranskunMIDI] Warning: Transkun invocation failed ({exc}); falling back to CQT.", flush=True)
                midi_path = None

    if midi_path is None:
        return [], None

    pad_sec = 0.0
    if piano_wav:
        stem_dir = os.path.dirname(os.path.abspath(piano_wav))
        pad_marker = os.path.join(stem_dir, ".lead_in_pad_sec")
        if os.path.isfile(pad_marker):
            try:
                with open(pad_marker, "r", encoding="utf-8") as pf:
                    pad_sec = float(pf.read().strip())
            except Exception:
                pad_sec = 0.0

    events, meta = load_transkun_midi_events(
        midi_path=midi_path,
        time_to_tick_fn=time_to_tick_fn,
        tick_to_bpm_fn=tick_to_bpm_fn,
        pad_sec=pad_sec,
        y_piano=y_piano,
        sr=sr,
        min_velocity=min_velocity,
        keys_dial=keys_dial,
        pro_keys_dial=pro_keys_dial,
    )
    return events, meta


def _detect_piano_silent_tonal_synth_windows(
    y_piano: np.ndarray,
    y_other: np.ndarray,
    y_guitar: Optional[np.ndarray],
    tk_events: List[KeyEvent],
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    sr: int = SR,
    win_sec: float = 2.0,
) -> Tuple[Optional[np.ndarray], dict]:
    """
    Detect piano-silent 2.0s windows that carry strong tonal synth/organ energy in `other.wav`
    so hybrid acoustic-piano + synth songs keep PART KEYS active before/after the piano solo.
    """
    n = min(len(y_piano), len(y_other))
    ws = max(1024, int(round(float(win_sec) * float(sr))))
    if n < ws * 4:
        return None, {"active": False, "tot_wins": 0, "piano_silent_wins": 0, "synth_fill_wins": 0, "tonal_synth_sec": 0.0}

    has_grid = beat_times is not None and beat_ticks is not None and len(beat_times) >= 2 and len(beat_times) == len(beat_ticks)
    tk_secs: List[Tuple[float, float]] = []
    if has_grid and tk_events:
        bt_f = np.asarray(beat_times, dtype=np.float64)
        bk_f = np.asarray(beat_ticks, dtype=np.float64)
        for ev in tk_events:
            s0 = float(np.interp(float(ev.tick_start), bk_f, bt_f)) - 0.50
            s1 = float(np.interp(float(ev.tick_end), bk_f, bt_f)) + 0.50
            tk_secs.append((s0, s1))

    win_spans: List[Tuple[int, int, float, float]] = []
    p_rms_list: List[float] = []
    o_rms_list: List[float] = []
    g_rms_list: List[float] = []
    for i in range(0, n - ws + 1, ws):
        t0_s = float(i) / float(sr)
        t1_s = float(i + ws) / float(sr)
        pr = float(np.sqrt(np.mean(np.asarray(y_piano[i : i + ws], dtype=np.float64) ** 2)))
        orr = float(np.sqrt(np.mean(np.asarray(y_other[i : i + ws], dtype=np.float64) ** 2)))
        if y_guitar is not None and len(y_guitar) >= (i + ws):
            gr = float(np.sqrt(np.mean(np.asarray(y_guitar[i : i + ws], dtype=np.float64) ** 2)))
        else:
            gr = 0.0
        win_spans.append((i, i + ws, t0_s, t1_s))
        p_rms_list.append(pr)
        o_rms_list.append(orr)
        g_rms_list.append(gr)

    tot_wins = len(win_spans)
    if tot_wins == 0:
        return None, {"active": False, "tot_wins": 0, "piano_silent_wins": 0, "synth_fill_wins": 0, "tonal_synth_sec": 0.0}

    pos_p = [v for v in p_rms_list if v > 1e-4]
    p90 = float(np.percentile(pos_p, 90)) if pos_p else 0.0
    p_sil_thresh = max(0.0035, 0.12 * p90)

    piano_silent_wins = 0
    synth_fill_wins = 0
    fill_flags: List[bool] = []
    for (i0, i1, t0_s, t1_s), pr, orr, gr in zip(win_spans, p_rms_list, o_rms_list, g_rms_list):
        has_tk = any(lo < t1_s and hi > t0_s for lo, hi in tk_secs)
        is_p_silent = (pr < p_sil_thresh) and (not has_tk)
        if is_p_silent:
            piano_silent_wins += 1
        is_tonal_synth = False
        if (
            is_p_silent
            and orr >= 0.015
            and (y_guitar is None or gr <= 1e-4 or orr >= 0.25 * gr)
        ):
            fl = float(np.median(librosa.feature.spectral_flatness(y=y_other[i0:i1], hop_length=HOP_LENGTH)))
            if fl <= 0.06:
                is_tonal_synth = True
                synth_fill_wins += 1
        fill_flags.append(is_tonal_synth)

    piano_silent_ratio = float(piano_silent_wins) / float(tot_wins)
    tonal_synth_ratio = float(synth_fill_wins) / float(tot_wins)
    tonal_synth_sec = float(synth_fill_wins) * float(win_sec)
    is_active = bool(piano_silent_ratio >= 0.35 and tonal_synth_ratio >= 0.18 and tonal_synth_sec >= 16.0)
    stats = {
        "active": is_active,
        "tot_wins": int(tot_wins),
        "piano_silent_wins": int(piano_silent_wins),
        "synth_fill_wins": int(synth_fill_wins),
        "piano_silent_ratio": round(piano_silent_ratio, 3),
        "tonal_synth_ratio": round(tonal_synth_ratio, 3),
        "tonal_synth_sec": round(tonal_synth_sec, 1),
    }
    if not is_active:
        return None, stats

    raw_mask = np.zeros(len(y_other), dtype=np.float32)
    for (i0, i1, _, _), is_on in zip(win_spans, fill_flags):
        if is_on:
            raw_mask[i0:i1] = 1.0
    ramp = max(16, int(round(0.10 * float(sr))))
    kern = np.ones(ramp, dtype=np.float32) / float(ramp)
    smooth_mask = np.clip(np.convolve(raw_mask, kern, mode="same"), 0.0, 1.0).astype(np.float32)
    return smooth_mask, stats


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
    keys_mode: str = "auto",
    fold_guitar_into_keys: bool = False,
    drums_reclaim_wav: Optional[str] = None,
    transkun_midi: Optional[str] = None,
    auto_run_transkun: bool = True,
    keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    pro_keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    disable_transkun: bool = False,
) -> Tuple[EventList, int, int, dict, List[KeyEvent]]:
    """
    End-to-end Stage 3 Harmonix Pro-Keys-First Keyboard & Synth Pipeline (v5.5.0):
      - Reconstructs `y_piano + y_other (+ y_guitar)` directly in the time domain before CQT,
      - Extracts `PART REAL_KEYS_X` (`C2-C4`, `MIDI 48..72`) via Per-Key Hammer-Strike Flux (`+d(dB)/dt`),
        auto-calibrating density, Active Left-Hand Handoff, and Viterbi 10-white-key viewports,
      - Derives `PART REAL_KEYS_H/M/E`, `PART KEYS_ANIM_RH/LH`, and 5-Lane `PART KEYS`.
    """
    del kick_ticks, snare_ticks
    k_dial = clamp_instrument_dial(keys_dial)
    pk_dial = clamp_instrument_dial(pro_keys_dial)
    time_to_tick_fn, tick_to_bpm_fn = make_tempo_interpolators(beat_times, beat_ticks, global_bpm)

    has_piano_file = bool(piano_wav and os.path.exists(piano_wav))
    if not has_piano_file and (not other_wav or not os.path.exists(other_wav)):
        trk, h_cnt, fs_cnt, stats = compile_key_events_to_5lane_track(
            [],
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            tick_to_bpm_fn=tick_to_bpm_fn,
            tk=tk,
            ch=ch,
            keys_dial=k_dial,
            pro_keys_dial=pk_dial,
        )
        return trk, h_cnt, fs_cnt, stats, []

    ref_file = piano_wav if has_piano_file else str(other_wav)
    stem_parent = os.path.dirname(os.path.abspath(ref_file))
    _mode_p_k = os.path.join(stem_parent, ".stem_mode")
    _is_ens_k = False
    if os.path.isfile(_mode_p_k):
        try:
            with open(_mode_p_k, "r", encoding="utf-8") as _mf_k:
                _is_ens_k = _mf_k.read().strip().lower().startswith("ensemble_")
        except OSError:
            _is_ens_k = False
    _has_raw_df_k = (not _is_ens_k) and any(
        os.path.isfile(os.path.join(stem_parent, _fn_k))
        for _fn_k in ("e_guitar.wav", "ac_guitar.wav", "sfx.wav", "keys_synth.wav")
    )
    _df_synth_dom = bool(not transkun_midi and has_piano_file and is_deformer_synth_dominant(piano_wav))
    if _has_raw_df_k:
        # On raw DeFormer 12-stem folders, `other.wav` carries wind+strings+sfx (crowd/brass), never keyboard!
        other_wav = None
    elif not other_wav or not os.path.exists(other_wav):
        cand_other = os.path.join(stem_parent, "other.wav")
        if os.path.isfile(cand_other):
            other_wav = cand_other
    if not guitar_wav or not os.path.exists(guitar_wav):
        cand_guitar = os.path.join(stem_parent, "guitar.wav")
        if os.path.isfile(cand_guitar):
            guitar_wav = cand_guitar

    sr = SR
    if has_piano_file:
        _ks_cand = os.path.join(stem_parent, "keys_synth.wav")
        _eff_piano_src = _ks_cand if (_df_synth_dom and os.path.isfile(_ks_cand)) else piano_wav
        y_piano, sr = librosa.load(_eff_piano_src, sr=SR, mono=True)
    else:
        y_piano = np.zeros(0, dtype=np.float32)

    y_other_raw: Optional[np.ndarray] = None
    if other_wav and os.path.exists(other_wav):
        try:
            y_other_raw, _ = librosa.load(other_wav, sr=sr, mono=True)
        except Exception:
            y_other_raw = None

    y_gtr_raw: Optional[np.ndarray] = None
    if y_guitar_cached is not None and y_guitar_cached.size > 0:
        y_gtr_raw = np.asarray(y_guitar_cached, dtype=np.float32)
    elif guitar_wav and os.path.exists(guitar_wav):
        try:
            y_gtr_raw, _ = librosa.load(guitar_wav, sr=sr, mono=True)
        except Exception:
            y_gtr_raw = None

    req_mode = str(keys_mode or "auto").strip().lower()
    synth_probe = {
        "synth_lead": False,
        "guitar_silent": bool(y_gtr_raw is None or y_gtr_raw.size == 0 or float(np.sqrt(np.mean(y_gtr_raw ** 2))) < 0.0025),
        "reason": req_mode,
    }
    if req_mode == "synth_lead":
        effective_mode = "synth_lead"
        synth_probe["synth_lead"] = True
    elif req_mode in ("two_handed_boost", "piano_ballad"):
        effective_mode = "two_handed_boost"
    elif fold_guitar_into_keys:
        effective_mode = "two_handed_boost"
    else:
        synth_probe = detect_synth_lead_mode(
            y_piano=y_piano,
            y_other=y_other_raw,
            y_guitar=y_gtr_raw,
            sr=sr,
        )
        effective_mode = "synth_lead" if synth_probe["synth_lead"] else "standard"

    y_gtr: Optional[np.ndarray] = None
    y_fold_gtr: Optional[np.ndarray] = None
    if y_gtr_raw is not None and y_gtr_raw.size > 0:
        if fold_guitar_into_keys:
            y_fold_gtr = y_gtr_raw
        else:
            y_gtr = _bandpass_keys(y_gtr_raw, sr, 95.0, 4200.0)

    y_reclaim_drums: Optional[np.ndarray] = None
    if drums_reclaim_wav and os.path.exists(drums_reclaim_wav):
        try:
            y_reclaim_drums, _ = librosa.load(drums_reclaim_wav, sr=sr, mono=True)
        except Exception:
            y_reclaim_drums = None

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
        "chill": 0.175,
        "relaxed": 0.175,
        "standard": 0.145,
        "balanced": 0.145,
        "technical": 0.125,
        "dense": 0.125,
    }
    delta_val = delta_map.get(str(intensity).lower(), 0.145)

    transkun_meta: Optional[dict] = None
    key_events: List[KeyEvent] = []
    hybrid_synth_mask: Optional[np.ndarray] = None
    hybrid_synth_events_added = 0
    if has_piano_file and effective_mode != "synth_lead" and not _df_synth_dom:
        env_tk = os.environ.get("AUTOCHARTER_RUN_TRANSKUN", "").strip()
        should_run_tk = (
            False
            if (env_tk == "0" or disable_transkun)
            else bool(auto_run_transkun or req_mode == "transkun" or env_tk == "1")
        )
        tk_events, tk_meta = load_or_run_transkun_piano_midi(
            piano_wav=piano_wav,
            time_to_tick_fn=time_to_tick_fn,
            tick_to_bpm_fn=tick_to_bpm_fn,
            y_piano=y_piano,
            sr=sr,
            explicit_midi_path=transkun_midi,
            run_if_missing=should_run_tk,
            min_velocity=22,
            keys_dial=k_dial,
            pro_keys_dial=pk_dial,
            disable_transkun=disable_transkun,
        )
        if tk_meta is not None and len(tk_events) > 0:
            key_events = tk_events
            transkun_meta = tk_meta
            print(
                f"  [TranskunMIDI] PART KEYS: loaded {len(tk_events)} events from '{tk_meta['midi_path']}' "
                f"(raw_notes={tk_meta['raw_notes']}, offset={tk_meta['offset_sec']:+.3f}s, "
                f"single={tk_meta.get('single_notes', 0)}, dyads={tk_meta['dyads']}, "
                f"triads={tk_meta.get('triads', 0)}, lh_only={tk_meta['lh_handoffs']})",
                flush=True,
            )

    if (
        transkun_meta is not None
        and len(key_events) > 0
        and effective_mode == "standard"
        and y_other_raw is not None
        and y_other_raw.size >= 4096
    ):
        hybrid_synth_mask, h_stats = _detect_piano_silent_tonal_synth_windows(
            y_piano=y_piano,
            y_other=y_other_raw,
            y_guitar=y_gtr_raw,
            tk_events=key_events,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            sr=sr,
        )
        if hybrid_synth_mask is not None:
            y_other_masked = (y_other_raw[: len(hybrid_synth_mask)] * hybrid_synth_mask).astype(np.float32)
            synth_evs = extract_playable_keys_cqt(
                y_keys=np.zeros_like(y_other_masked),
                sr=sr,
                time_to_tick_fn=time_to_tick_fn,
                tick_to_bpm_fn=tick_to_bpm_fn,
                y_guitar=None,
                y_other=y_other_masked,
                mix_rms=mix_rms,
                mix_floor=mix_floor,
                delta=delta_val,
                wait=3,
                active_bass_pitches_by_bar=active_bass_pitches_by_bar,
                keys_mode="synth_lead",
                flatness_relax=0.40,
                keys_dial=k_dial,
                pro_keys_dial=pk_dial,
            )
            tk_spans = [(int(e.tick_start) - 480, int(e.tick_end) + 480) for e in key_events]
            tk_starts = sorted(int(e.tick_start) for e in key_events)
            kept_synth_evs: List[KeyEvent] = []
            for se in synth_evs:
                ts_s = int(se.tick_start)
                if any(lo <= ts_s <= hi for lo, hi in tk_spans):
                    continue
                nxt_tk = next((t for t in tk_starts if t > ts_s), None)
                if nxt_tk is not None and int(se.tick_end) > nxt_tk - 240:
                    se.tick_end = max(ts_s + TAP_GATE_TICKS, nxt_tk - 240)
                kept_synth_evs.append(se)
            if kept_synth_evs:
                tk_cnt = len(key_events)
                key_events = sorted(list(key_events) + kept_synth_evs, key=lambda e: int(e.tick_start))
                hybrid_synth_events_added = len(kept_synth_evs)
                print(
                    f"  [HybridKeysSynthFill] PART KEYS: filled +{hybrid_synth_events_added} tonal synth events "
                    f"across {h_stats['synth_fill_wins']}/{h_stats['tot_wins']} piano-silent 2.0s windows "
                    f"({int(round(h_stats['tonal_synth_sec']))}s) while preserving {tk_cnt} Transkun piano events",
                    flush=True,
                )

    if transkun_meta is None:
        _cqt_flat_relax = 0.40 if (effective_mode == "synth_lead" or _df_synth_dom) else 0.0
        key_events = extract_playable_keys_cqt(
            y_keys=y_piano,
            sr=sr,
            time_to_tick_fn=time_to_tick_fn,
            tick_to_bpm_fn=tick_to_bpm_fn,
            y_guitar=y_gtr,
            y_other=y_other_raw,
            mix_rms=mix_rms,
            mix_floor=mix_floor,
            delta=delta_val,
            wait=3,
            active_bass_pitches_by_bar=active_bass_pitches_by_bar,
            keys_mode=effective_mode,
            y_fold_guitar=y_fold_gtr,
            y_reclaim_drums=y_reclaim_drums,
            flatness_relax=_cqt_flat_relax,
            keys_dial=k_dial,
            pro_keys_dial=pk_dial,
        )

    keys_bar_chroma: Optional[np.ndarray] = None
    if auto_polish:
        if (
            hybrid_synth_mask is not None
            and hybrid_synth_events_added > 0
            and y_other_raw is not None
            and y_piano is not None
        ):
            n_c = min(len(y_piano), len(y_other_raw), len(hybrid_synth_mask))
            chroma_src = np.where(hybrid_synth_mask[:n_c] >= 0.5, y_other_raw[:n_c], y_piano[:n_c]).astype(np.float32)
        else:
            chroma_src = y_other_raw if (effective_mode == "synth_lead" and y_other_raw is not None and y_other_raw.size >= 4096) else y_piano
        if chroma_src is not None and chroma_src.size >= 4096:
            keys_bar_chroma = compute_bar_synchronous_chroma(
                (chroma_src, sr),
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                total_ticks=int(beat_ticks[-1]) if len(beat_ticks) > 0 else None,
                ticks_per_measure=ticks_per_measure,
            )

    trk, h_cnt, fs_cnt, stats = compile_key_events_to_5lane_track(
        key_events=key_events,
        beat_ticks=beat_ticks,
        global_bpm=global_bpm,
        tick_to_bpm_fn=tick_to_bpm_fn,
        tk=tk,
        ch=ch,
        keys_dial=k_dial,
        pro_keys_dial=pk_dial,
        auto_polish=auto_polish,
        audio_chroma=keys_bar_chroma,
        ticks_per_measure=ticks_per_measure,
    )
    stats["keys_mode"] = effective_mode
    stats["synth_lead"] = bool(effective_mode == "synth_lead")
    stats["hybrid_synth_fill"] = bool(hybrid_synth_events_added > 0)
    stats["hybrid_synth_events"] = int(hybrid_synth_events_added)
    stats["synth_probe"] = synth_probe
    stats["transkun"] = transkun_meta
    return trk, h_cnt, fs_cnt, stats, key_events
