"""
Stage 3a -- Dedicated Pure-DSP Bass Charter (v5.4.3).

100% deterministic DSP (`numpy`, `scipy`, `librosa`, `pytakt`) with zero neural networks
and zero circular dependencies (imports shared primitives from `guitar_charter`,
`tempo_and_drums`, and `difficulty_reducer`; never imports `guitar_and_bass`).

Key v5.4.3 PART BASS Invariants:
  - Authentic sub-180 Hz fundamental gating (`35-180 Hz` RMS >= `0.18 * median_active_sub_rms`),
    eliminating independent `250-1200 Hz` peak-normalization bleed during bass rests.
  - Calibrated pocket density (`1.15..1.65` active NPS, capped `<= 0.85 * guitar_target_nps`).
  - True Bass First + Long-Drought Companion + Velvet Handoff (`integrate_long_drought_bass_companion`):
    * Short 1..5-bar mid-song rests remain 100% silent (`0` companion notes); bassless tracks (`< 20`
      real bass notes) auto-skip cleanly (`0` companion notes).
    * Recovers upper-neck `150-320 Hz` melodic bass from `bass.wav` (`recover_upper_neck_bass_notes`,
      de-bled against `guitar.wav`), then routes monophonic `GRID_8TH`/`GRID_4TH` (`<= 4` notes/bar,
      `0` `<= 120t` pairs, `<= 35%` cap) `80-360 Hz` companion notes (`guitar.wav` + `0.55 * other.wav`)
      ONLY inside `>= 4`-bar Intro droughts or `>= 6`-bar Mid-Song/Outro droughts with a `1,920`-tick
      Entry Breath, `960`-tick Exit Breath, and `Y/B/O -> G/R` Register-Drop Lane Bridge.
  - Zero drum-kick or guitar+drum macro-crescendo synthetic bass pulses; `+/- 35 ms` kick/guitar
    low-end de-bleed; multi-note `<= 120`-tick flurry collapse unless every note has strong
    independently plucked `35-180 Hz` fundamental energy (`>= 0.55 * median_active_sub_rms`).
  - Pocket-locked 4-measure 5-lane bass mapping (identical pitches stay locked to the same lane;
    lanes only change when the fundamental bass pitch changes; 0 chords, 0 open notes, 0 MIDI 102).
"""

import os
import numpy as np
import soundfile as _sf
if not hasattr(_sf, "SoundFileRuntimeError"):
    _sf.SoundFileRuntimeError = getattr(_sf, "LibsndfileError", RuntimeError)
import librosa
from scipy.signal import butter, sosfiltfilt
from pytakt import NoteEvent, MetaEvent, EventList

from charting_rules_and_profiles import (
    DEFAULT_INSTRUMENT_DIAL,
    EXPERT_CHARTING_RULES,
    HARD_LANE_VELOCITY,
    HARD_MIN_FIRST_GEM_SEC,
    clamp_instrument_dial,
    get_guitar_sustain_gap_ticks,
    is_legal_5lane_chord,
    resolve_instrument_dial_params,
)
from human_feel_coach import apply_auto_polish_pass
from tempo_and_drums import (
    DEFAULT_MIX_WAV,
    load_full_mix_audibility_gate,
    is_onset_audible,
    generate_overdrive_phrases,
    make_track0_tick_to_bpm_fn,
)
from difficulty_reducer import (
    reduce_5lane_difficulties,
    compute_cat_sustain_duration,
)
from guitar_charter import (
    CQT_SR,
    HOP_LENGTH,
    BINS_PER_OCTAVE,
    TICKS_PER_BEAT,
    TICKS_PER_MEASURE,
    SECTION_WINDOW_TICKS,
    GRID_16TH,
    GRID_8TH,
    GRID_4TH,
    GRID_HALF,
    TAP_GATE_TICKS,
    FIRST_GEM_MIN_SEC,
    NOTE_VELOCITY,
    FREEFORM_LANE_VELOCITY,
    EXPERT_PITCHES,
    PITCH_FORCE_HOPO,
    bandpass_filter,
    highpass_filter,
    get_tempo_sustain_params,
    sanitize_guitar_chord_lanes,
    enforce_chord_alignment_and_zero_overlaps,
    harmonic_sieve,
    measure_rms_attack_and_release,
    resolve_isolated_16th_pairs,
    apply_magnetic_grid_gravity,
    auto_calibrate_onsets,
    enforce_riff_consistency,
    detect_and_tag_trill_sequences,
    generate_fretboard_anim_and_handmaps,
    generate_5lane_trill_and_tremolo_lanes,
    generate_5lane_solo_markers,
)


def lowpass_sub200_filter(y: np.ndarray, sr: int, cutoff_hz: float = 198.0) -> np.ndarray:
    """Strict 4th-order zero-phase Butterworth sub-200 Hz low-pass filter for bass phase-locking."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.size < 64:
        return arr.copy()
    nyq = 0.5 * float(sr)
    wn = float(np.clip(float(cutoff_hz) / max(nyq, 1.0), 0.005, 0.98))
    sos = butter(4, wn, btype="low", output="sos")
    return sosfiltfilt(sos, arr).astype(np.float32)


def align_bass_onsets_to_sub200_rising_edge(
    y_bass_raw: np.ndarray,
    onset_frames: np.ndarray,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    fine_hop: int = 128,
    cutoff_hz: float = 198.0,
    slope_foot_ratio: float = 0.20,
) -> tuple[np.ndarray, dict]:
    """
    Upgrade 5.3 (v5.4.4): Low-Pass Bass Onset Phase-Lock.
      For warm vintage bass mixes where RMS swells peak late after the finger pluck,
      filters strictly `< 200 Hz` and backtracks each detected onset from the late swell
      peak to the rising-edge foot (`20%` of peak positive attack slope) at `~5.8 ms`
      (`fine_hop=128`) resolution before snapping to the beat grid.
    """
    frames_arr = np.asarray(onset_frames, dtype=np.int64)
    if frames_arr.size == 0:
        return np.array([], dtype=np.float64), {"aligned_count": 0, "mean_backshift_ms": 0.0}

    nom_times = librosa.frames_to_time(frames_arr, sr=sr, hop_length=hop_length).astype(np.float64)
    if y_bass_raw is None or y_bass_raw.size < 512 or float(np.max(np.abs(y_bass_raw))) <= 1e-7:
        return np.maximum(FIRST_GEM_MIN_SEC, nom_times - 0.022), {
            "aligned_count": 0,
            "mean_backshift_ms": 22.0,
        }

    y_lp = lowpass_sub200_filter(y_bass_raw, sr=sr, cutoff_hz=cutoff_hz)
    rms_fine = librosa.feature.rms(y=y_lp, frame_length=512, hop_length=fine_hop)[0]
    if rms_fine.size < 4:
        return np.maximum(FIRST_GEM_MIN_SEC, nom_times - 0.022), {
            "aligned_count": 0,
            "mean_backshift_ms": 22.0,
        }

    # Smooth 3-point envelope and take positive attack derivative d(RMS)/dt
    rms_smooth = np.convolve(rms_fine, np.array([0.25, 0.50, 0.25], dtype=np.float64), mode="same")
    slope = np.zeros_like(rms_smooth, dtype=np.float64)
    slope[1:] = np.maximum(0.0, rms_smooth[1:] - rms_smooth[:-1])

    ratio_h = float(hop_length) / float(max(1, fine_hop))
    max_lookback = max(4, int(round(0.095 * float(sr) / float(fine_hop))))  # up to ~95 ms before swell peak
    max_lookahead = max(2, int(round(0.025 * float(sr) / float(fine_hop))))

    aligned_times = np.zeros(len(frames_arr), dtype=np.float64)
    shifts_ms: list[float] = []
    aligned_cnt = 0

    for idx, (f_on, t_nom) in enumerate(zip(frames_arr, nom_times)):
        k_nom = int(np.clip(round(float(f_on) * ratio_h), 0, len(slope) - 1))
        w0 = max(0, k_nom - max(3, max_lookback // 2))
        w1 = min(len(slope), k_nom + max_lookahead + 1)
        seg_slope = slope[w0:w1]
        if seg_slope.size == 0 or float(np.max(seg_slope)) <= 1e-7:
            t_out = max(FIRST_GEM_MIN_SEC, float(t_nom) - 0.022)
            aligned_times[idx] = t_out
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
        # Bound backshift within [8 ms, 95 ms] ahead of raw CQT frame center
        shift_sec = float(np.clip(float(t_nom) - t_foot, 0.008, 0.095))
        t_out = max(FIRST_GEM_MIN_SEC, float(t_nom) - shift_sec)
        aligned_times[idx] = t_out
        shifts_ms.append(shift_sec * 1000.0)
        aligned_cnt += 1

    mean_shift = float(np.mean(shifts_ms)) if shifts_ms else 22.0
    return aligned_times, {
        "aligned_count": aligned_cnt,
        "mean_backshift_ms": round(mean_shift, 2),
    }


def compute_dual_band_bass_envelopes(
    y_raw: np.ndarray,
    sr: int = CQT_SR,
    stem_floor: float | None = None,
) -> dict:
    """
    Sub-180 Hz Fundamental-Gated Dual-Band Bass Envelope Extractor (v5.4.2):
      - Measures raw un-normalized `35-180 Hz` sub-bass fundamental RMS (`rms_sub_180_raw`)
        and rejects silent/bleed-only bass stems (`p95_sub_180_raw < 0.0020`).
      - Scales `y_sub` (`35-280 Hz`) and `y_pluck` (`250-1200 Hz`) by the shared sub-bass peak
        reference (`max(abs(y_sub_raw))`) rather than independently peak-normalizing `y_pluck`
        to `1.0`, preventing midrange guitar/snare bleed amplification during bass rests.
      - Weights `onset_pluck` strictly as an attack-definition modifier gated by local
        `35-180 Hz` fundamental energy (`rms_sub_180_raw >= 0.18 * median_active_sub_180_raw`).
      - Computes both `pluck_valley_ratio` (`250-1200 Hz` gated transient) and
        `sub_pluck_valley_ratio` (`35-180 Hz` sub-band re-articulation peak over sustain trough).
    """
    if y_raw.size == 0 or float(np.max(np.abs(y_raw))) <= 1e-8:
        empty = np.zeros(1, dtype=np.float64)
        return {
            "y_sub": empty,
            "y_pluck": empty,
            "rms_sub": empty,
            "rms_sub_180_raw": empty,
            "rms_pluck": empty,
            "onset_sub": empty,
            "onset_pluck": empty,
            "onset_blended": empty,
            "pluck_valley_ratio": np.ones(1, dtype=np.float64),
            "sub_pluck_valley_ratio": np.ones(1, dtype=np.float64),
            "stem_floor": 1e-4,
            "median_active_sub_180_raw": 0.0,
            "rest_gate_180_raw": 1e-4,
            "sub_stem_active": False,
            "gate_mask": np.zeros(1, dtype=bool),
        }

    y_sub_180_raw = bandpass_filter(y_raw, sr, 35.0, 180.0) if y_raw.size > 256 else y_raw.copy()
    y_sub_raw = bandpass_filter(y_raw, sr, 35.0, 280.0) if y_raw.size > 256 else y_raw.copy()
    y_pluck_raw = bandpass_filter(y_raw, sr, 250.0, 1200.0) if y_raw.size > 256 else np.zeros_like(y_raw)

    rms_sub_180_raw = librosa.feature.rms(y=y_sub_180_raw, hop_length=HOP_LENGTH)[0]
    rms_sub_180_fast = librosa.feature.rms(y=y_sub_180_raw, frame_length=HOP_LENGTH, hop_length=HOP_LENGTH)[0]
    p95_sub_180_raw = float(np.percentile(rms_sub_180_raw, 95)) if rms_sub_180_raw.size > 0 else 0.0
    sub_stem_active = bool(p95_sub_180_raw >= 0.0020)

    shared_sub_peak = max(float(np.max(np.abs(y_sub_raw))), 1e-6)
    y_sub = y_sub_raw / shared_sub_peak
    # Never independently normalize y_pluck to 1.0 when y_sub is weak; scale relative to y_sub's peak
    y_pluck = y_pluck_raw / shared_sub_peak

    rms_sub = librosa.feature.rms(y=y_sub, hop_length=HOP_LENGTH)[0]
    onset_sub = librosa.onset.onset_strength(y=y_sub, sr=sr, hop_length=HOP_LENGTH)
    rms_pluck = librosa.feature.rms(y=y_pluck, hop_length=HOP_LENGTH)[0]
    onset_pluck = librosa.onset.onset_strength(y=y_pluck, sr=sr, hop_length=HOP_LENGTH)

    n_f = min(
        len(onset_sub),
        len(onset_pluck),
        len(rms_sub),
        len(rms_pluck),
        len(rms_sub_180_raw),
        len(rms_sub_180_fast),
    )
    rms_sub = rms_sub[:n_f]
    rms_sub_180_raw = rms_sub_180_raw[:n_f]
    rms_sub_180_fast = rms_sub_180_fast[:n_f]
    rms_pluck = rms_pluck[:n_f]
    onset_sub = onset_sub[:n_f]
    onset_pluck = onset_pluck[:n_f]

    if not sub_stem_active:
        zeros_f = np.zeros(n_f, dtype=np.float64)
        return {
            "y_sub": y_sub,
            "y_pluck": y_pluck,
            "rms_sub": rms_sub,
            "rms_sub_180_raw": rms_sub_180_raw,
            "rms_pluck": rms_pluck,
            "onset_sub": onset_sub,
            "onset_pluck": onset_pluck,
            "onset_blended": zeros_f,
            "pluck_valley_ratio": np.ones(n_f, dtype=np.float64),
            "sub_pluck_valley_ratio": np.ones(n_f, dtype=np.float64),
            "stem_floor": 1e-3,
            "median_active_sub_180_raw": 0.0,
            "rest_gate_180_raw": 1e-3,
            "sub_stem_active": False,
            "gate_mask": np.zeros(n_f, dtype=bool),
        }

    act_180 = rms_sub_180_raw[rms_sub_180_raw >= 0.20 * p95_sub_180_raw]
    if act_180.size == 0:
        act_180 = rms_sub_180_raw[rms_sub_180_raw > 1e-5]
    median_active_sub_180_raw = float(np.median(act_180)) if act_180.size > 0 else p95_sub_180_raw
    rest_gate_180_raw = 0.18 * median_active_sub_180_raw

    if stem_floor is None:
        act_sub_norm = rms_sub[rms_sub_180_raw >= 0.20 * p95_sub_180_raw]
        if act_sub_norm.size == 0:
            act_sub_norm = rms_sub[rms_sub > 1e-4]
        med_sub_norm = float(np.median(act_sub_norm)) if act_sub_norm.size > 0 else 1e-4
        stem_floor = 0.18 * med_sub_norm

    gate_mask = (rms_sub_180_raw >= rest_gate_180_raw) & (rms_sub >= float(stem_floor))
    sub_weight = np.where(
        gate_mask,
        np.clip(rms_sub_180_raw / max(median_active_sub_180_raw, 1e-6), 0.0, 1.0),
        0.0,
    )

    sub_pos = onset_sub[gate_mask & (onset_sub > 1e-6)]
    sub_scale = float(np.percentile(sub_pos, 95)) if sub_pos.size > 0 else 1.0
    plk_pos = onset_pluck[gate_mask & (onset_pluck > 1e-6)]
    # Floor plk_scale at 0.35 * sub_scale so weak -40 dB midrange bleed is never normalized up to 1.0
    plk_scale = max(
        float(np.percentile(plk_pos, 95)) if plk_pos.size > 0 else sub_scale,
        0.35 * sub_scale,
        1e-8,
    )

    sub_norm = np.where(gate_mask, onset_sub / max(sub_scale, 1e-8), 0.0)
    plk_mod = sub_weight * (onset_pluck / plk_scale)
    # Cap pluck contribution strictly as an attack-definition modifier backed by < 180 Hz energy
    plk_capped = np.minimum(plk_mod, 1.50 * sub_norm + 0.35 * sub_weight)
    onset_blended = np.where(gate_mask, (0.72 * sub_norm + 0.28 * plk_capped) * sub_scale, 0.0)

    pluck_valley_ratio = np.ones(n_f, dtype=np.float64)
    sub_pluck_valley_ratio = np.ones(n_f, dtype=np.float64)
    plk_act_vals = rms_pluck[gate_mask & (rms_pluck > 1e-6)]
    plk_med = float(np.median(plk_act_vals)) if plk_act_vals.size > 0 else 1e-4
    oenv_act_vals = onset_pluck[gate_mask & (onset_pluck > 1e-6)]
    oenv_med = float(np.median(oenv_act_vals)) if oenv_act_vals.size > 0 else 1e-4
    osub_act_vals = onset_sub[gate_mask & (onset_sub > 1e-6)]
    osub_med = float(np.median(osub_act_vals)) if osub_act_vals.size > 0 else 1e-4

    act_180_fast = rms_sub_180_fast[gate_mask & (rms_sub_180_fast > 1e-5)]
    med_180_fast = float(np.median(act_180_fast)) if act_180_fast.size > 0 else median_active_sub_180_raw

    if n_f > 0 and np.any(gate_mask):
        rp64 = np.asarray(rms_pluck, dtype=np.float64)
        op64 = np.asarray(onset_pluck, dtype=np.float64)
        s64 = np.asarray(rms_sub_180_fast, dtype=np.float64)

        rp_pk_pad = np.pad(rp64, (1, 2), mode="edge")
        r_pk_arr = np.maximum(
            np.maximum(rp_pk_pad[0:n_f], rp_pk_pad[1 : n_f + 1]),
            np.maximum(rp_pk_pad[2 : n_f + 2], rp_pk_pad[3 : n_f + 3]),
        )
        rp_pre_pad = np.pad(rp64, (6, 0), mode="edge")
        r_min_arr = np.minimum(
            np.minimum(
                np.minimum(rp_pre_pad[0:n_f], rp_pre_pad[1 : n_f + 1]),
                np.minimum(rp_pre_pad[2 : n_f + 2], rp_pre_pad[3 : n_f + 3]),
            ),
            np.minimum(rp_pre_pad[4 : n_f + 4], rp_pre_pad[5 : n_f + 5]),
        )
        r_val_arr = np.maximum(r_min_arr, max(0.25 * plk_med, 1e-6))

        op_pk_pad = np.pad(op64, (1, 2), mode="edge")
        o_pk_arr = np.maximum(
            np.maximum(op_pk_pad[0:n_f], op_pk_pad[1 : n_f + 1]),
            np.maximum(op_pk_pad[2 : n_f + 2], op_pk_pad[3 : n_f + 3]),
        )
        op_pre_pad = np.pad(op64, (6, 0), mode="edge")
        o_min_arr = np.minimum(
            np.minimum(
                np.minimum(op_pre_pad[0:n_f], op_pre_pad[1 : n_f + 1]),
                np.minimum(op_pre_pad[2 : n_f + 2], op_pre_pad[3 : n_f + 3]),
            ),
            np.minimum(op_pre_pad[4 : n_f + 4], op_pre_pad[5 : n_f + 5]),
        )
        o_val_arr = np.maximum(o_min_arr, max(0.25 * oenv_med, 1e-6))

        s_at_pad = np.pad(s64, (0, 2), mode="edge")
        s_pk_arr = np.maximum(np.maximum(s_at_pad[0:n_f], s_at_pad[1 : n_f + 1]), s_at_pad[2 : n_f + 2])
        s_tr_pad = np.pad(s64, (4, 0), mode="edge")
        s_min_arr = np.minimum(
            np.minimum(s_tr_pad[0:n_f], s_tr_pad[1 : n_f + 1]),
            np.minimum(s_tr_pad[2 : n_f + 2], s_tr_pad[3 : n_f + 3]),
        )
        s_val_arr = np.maximum(s_min_arr, max(0.22 * med_180_fast, 1e-6))

        pluck_valley_ratio = np.where(gate_mask, np.maximum(r_pk_arr / r_val_arr, o_pk_arr / o_val_arr), 1.0)
        sub_pluck_valley_ratio = np.where(gate_mask, s_pk_arr / s_val_arr, 1.0)

    return {
        "y_sub": y_sub,
        "y_pluck": y_pluck,
        "rms_sub": rms_sub,
        "rms_sub_180_raw": rms_sub_180_raw,
        "rms_sub_180_fast": rms_sub_180_fast,
        "rms_pluck": rms_pluck,
        "onset_sub": onset_sub,
        "onset_pluck": onset_pluck,
        "onset_blended": onset_blended,
        "pluck_valley_ratio": pluck_valley_ratio,
        "sub_pluck_valley_ratio": sub_pluck_valley_ratio,
        "stem_floor": float(stem_floor),
        "median_active_sub_180_raw": float(median_active_sub_180_raw),
        "rest_gate_180_raw": float(rest_gate_180_raw),
        "sub_stem_active": True,
        "gate_mask": gate_mask,
    }


def should_merge_bass_same_pitch_sustain(
    prev_ev: dict,
    cur_ev: dict,
    med_sec_per_tick: float = 0.5 / float(TICKS_PER_BEAT),
) -> bool:
    """
    Sub-Beat / Same-Pitch Sustain Merger Rule for PART BASS:
      - Never merge two consecutive same-pitch bass notes (`dt >= 240` ticks) into a single sustain
        if there is a distinct pluck transient (`>= 1.18x` local valley) or if `dt >= 480` ticks
        (quarter-note or wider re-plucks always remain distinct playable notes).
    """
    p_prev_list = prev_ev.get("pitches", [])
    p_cur_list = cur_ev.get("pitches", [])
    if len(p_prev_list) != 1 or len(p_cur_list) != 1:
        return False

    dt = int(cur_ev["tick"]) - int(prev_ev["tick"])
    if dt <= 0 or dt >= GRID_4TH:
        return False

    dt_sec = float(dt) * float(med_sec_per_tick)
    if "sub_pluck_ratio" in cur_ev:
        pluck_ratio = float(cur_ev["sub_pluck_ratio"])
        req_8th_pluck = 1.35
    else:
        pluck_ratio = float(cur_ev.get("pluck_ratio", 1.0))
        req_8th_pluck = 1.18
    if dt >= GRID_8TH and pluck_ratio >= req_8th_pluck:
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


def detect_legato_bass_pitch_shifts(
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
    rms_sub_180_raw: np.ndarray | None = None,
    median_active_sub_180_raw: float = 0.0,
    next_onset_tick: int | None = None,
) -> list[dict]:
    """
    Legato Bass Pitch-Shift Scanner (v5.4.2):
      - Requires a stable sieved CQT fundamental pitch shift of `>= 2` semitones
        (`2 <= abs(cand_bin - active_bin) <= 12`) sustained for `>= 180 ms`
        (`min_hold_frames = ceil(0.180 * sr / HOP_LENGTH)`).
      - Requires strong `35-180 Hz` RMS (`>= 0.35 * median_active_sub_rms` and `>= 0.45 * peak_rms`).
      - Enforces a minimum distance of `>= 240` ticks (`GRID_8TH`) from BOTH `prev_onset_tick`
        and `next_onset_tick` so legato shifts never synthesize `<= 120`-tick rapid pairs.
    """
    min_hold_frames = max(4, int(np.ceil(0.180 * float(sr) / float(HOP_LENGTH))))
    n_frames = int(f_end - f_start)
    if n_frames < (min_hold_frames + 2) or cqt_mag.shape[1] == 0:
        return []

    raw_end_sec = float(librosa.frames_to_time(f_end, sr=sr, hop_length=HOP_LENGTH))
    t_end_sec = max(FIRST_GEM_MIN_SEC, raw_end_sec - 0.022)
    tick_end_raw = float(np.interp(t_end_sec, beat_times, beat_ticks))
    bound_next_tick = float(next_onset_tick) if next_onset_tick is not None else tick_end_raw
    max_span_ticks = max(bound_next_tick - float(q_tick_start), tick_rel_raw - float(q_tick_start))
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
            if v_b > 1e-7 and float(col[b_i]) >= 0.16 * h2_u:
                v_b += 0.72 * h2_u
                if b_i + 19 < len(col):
                    v_b += 0.30 * float(col[b_i + 19])
            sal_mat[b_i, rel_i] = v_b
        dom_b = int(np.argmax(sal_mat[:, rel_i]))
        if dom_b >= 12 and float(col[dom_b - 12]) >= 0.16 * float(col[dom_b]):
            dom_b -= 12
        dom_bins[rel_i] = dom_b

    legato_events: list[dict] = []
    active_bin = int(cur_bin)
    active_start_f = int(f_start)
    prev_q_tick = int(q_tick_start)
    req_local_rms = max(0.45 * float(peak_rms), 0.35 * float(stem_floor / 0.18) if stem_floor > 0 else 0.0)
    req_sub_180_rms = 0.35 * float(median_active_sub_180_raw)

    rel_idx = 2
    while rel_idx <= n_frames - min_hold_frames:
        cand_bin = int(dom_bins[rel_idx])
        bin_step = abs(cand_bin - active_bin)
        if (
            2 <= bin_step <= 12
            and (bin_step % 12) != 0
            and cand_bin <= min(n_f - 1, 32)
            and all(int(dom_bins[rel_idx + k_h]) == cand_bin for k_h in range(1, min_hold_frames))
        ):
            f_abs = f_start + rel_idx
            if len(rms_sub) > 0:
                rms_win = [
                    float(rms_sub[min(f_abs + k, len(rms_sub) - 1)])
                    for k in range(min_hold_frames)
                ]
                loc_min_rms = min(rms_win)
                loc_mean_rms = float(np.mean(rms_win))
            else:
                loc_min_rms = float(peak_rms)
                loc_mean_rms = float(peak_rms)

            sub_180_ok = True
            loc_sub_180_mean = loc_mean_rms
            if rms_sub_180_raw is not None and len(rms_sub_180_raw) > 0:
                s180_win = [
                    float(rms_sub_180_raw[min(f_abs + k, len(rms_sub_180_raw) - 1)])
                    for k in range(min_hold_frames)
                ]
                loc_sub_180_mean = float(np.mean(s180_win))
                if req_sub_180_rms > 0.0 and min(s180_win) < req_sub_180_rms:
                    sub_180_ok = False

            if loc_min_rms >= req_local_rms and sub_180_ok:
                cand_sal = float(np.mean(sal_mat[cand_bin, rel_idx : rel_idx + min_hold_frames]))
                prev_sal = (
                    float(np.mean(sal_mat[active_bin, rel_idx : rel_idx + min_hold_frames]))
                    if 0 <= active_bin < n_f
                    else 0.0
                )
                is_false_octave_ring = False
                if 0 <= active_bin < cqt_mag.shape[0]:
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
                    if cur_fund >= 0.58 * max(init_fund, 1e-7):
                        is_false_octave_ring = True

                if not is_false_octave_ring and cand_sal > 1e-7 and cand_sal >= 1.18 * prev_sal:
                    raw_t_sec = float(librosa.frames_to_time(f_abs, sr=sr, hop_length=HOP_LENGTH))
                    if is_onset_audible(raw_t_sec, sr, mix_rms, mix_floor, rms_sub, stem_floor):
                        t_shift_sec = max(FIRST_GEM_MIN_SEC, raw_t_sec - 0.022)
                        tick_shift_raw = float(np.interp(t_shift_sec, beat_times, beat_ticks))
                        q_shift = int(round(tick_shift_raw / float(GRID_8TH)) * GRID_8TH)

                        if (q_shift - prev_q_tick) >= GRID_8TH and (
                            bound_next_tick - float(q_shift)
                        ) >= float(GRID_8TH):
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
                                    "rel_offset": max(min_hold_frames, int(f_end - f_abs)),
                                    "strength": cand_sal,
                                    "attack_rms": loc_mean_rms,
                                    "sub_rms": loc_mean_rms,
                                    "sub_180_rms": loc_sub_180_mean,
                                    "pluck_ratio": plk_val,
                                    "sub_pluck_ratio": plk_val,
                                    "is_banjo_or_trill": False,
                                    "is_trill": False,
                                    "is_legato_shift": True,
                                    "_sieved_vec": sal_mat[:, rel_idx].copy(),
                                }
                            )
                            active_bin = cand_bin
                            active_start_f = f_abs
                            prev_q_tick = q_shift
                            rel_idx += min_hold_frames
                            continue
        rel_idx += 1

    return legato_events


def suppress_bass_kick_and_guitar_bleed(
    onset_frames: np.ndarray,
    y_bass_raw: np.ndarray,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    y_drums_raw: np.ndarray | None = None,
    y_guitar_raw: np.ndarray | None = None,
    kick_ticks: list[int] | np.ndarray | None = None,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    median_active_sub_180_raw: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """
    Kick-Drum & Guitar Low-End De-Bleed Filter (v5.4.2):
      Suppresses any PART BASS onset candidate coinciding (`+/- 35 ms`) with a `drums.wav`
      kick onset or `guitar.wav` low chord/onset attack (`80-350 Hz`) when `bass.wav` lacks
      sustained `35-180 Hz` tonal energy after `50 ms` (`post_50ms_rms / attack_rms < 0.35`)
      OR `guitar.wav` `80-350 Hz` energy exceeds `1.8x` `bass.wav` `35-180 Hz` energy.
    """
    frames_arr = np.asarray(onset_frames, dtype=np.int64)
    if frames_arr.size == 0 or y_bass_raw.size <= 256:
        return frames_arr, {"kick_bleed_dropped": 0, "guitar_bleed_dropped": 0}

    yb_180 = bandpass_filter(y_bass_raw, sr, 35.0, 180.0)

    kick_times_list: list[np.ndarray] = []
    if (
        kick_ticks is not None
        and len(kick_ticks) > 0
        and beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
        and len(beat_ticks) == len(beat_times)
    ):
        kt_arr = np.asarray(kick_ticks, dtype=np.float64)
        kick_times_list.append(np.interp(kt_arr, beat_ticks, beat_times))

    if y_drums_raw is not None and y_drums_raw.size > 512 and float(np.sqrt(np.mean(y_drums_raw**2))) >= 0.0035:
        yd_low = bandpass_filter(y_drums_raw, sr, 35.0, 120.0)
        kd_env = librosa.onset.onset_strength(y=librosa.util.normalize(yd_low), sr=sr, hop_length=hop_length)
        kd_frames = librosa.onset.onset_detect(
            onset_envelope=kd_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=0.12,
            wait=2,
            units="frames",
        )
        if len(kd_frames) > 0:
            kick_times_list.append(librosa.frames_to_time(kd_frames, sr=sr, hop_length=hop_length))

    kick_sec_arr = np.sort(np.concatenate(kick_times_list)) if kick_times_list else np.array([], dtype=np.float64)

    yg_low: np.ndarray | None = None
    gtr_sec_arr = np.array([], dtype=np.float64)
    if y_guitar_raw is not None and y_guitar_raw.size > 512 and float(np.sqrt(np.mean(y_guitar_raw**2))) >= 0.0020:
        yg_low = bandpass_filter(y_guitar_raw, sr, 80.0, 350.0)
        if float(np.max(np.abs(yg_low))) > 1e-6:
            gl_env = librosa.onset.onset_strength(y=librosa.util.normalize(yg_low), sr=sr, hop_length=hop_length)
            gl_frames = librosa.onset.onset_detect(
                onset_envelope=gl_env,
                sr=sr,
                hop_length=hop_length,
                backtrack=False,
                delta=0.11,
                wait=2,
                units="frames",
            )
            if len(gl_frames) > 0:
                gtr_sec_arr = np.sort(librosa.frames_to_time(gl_frames, sr=sr, hop_length=hop_length))

    def _window_rms(sig: np.ndarray, t0_s: float, t1_s: float) -> float:
        s0 = max(0, min(len(sig) - 1, int(round(t0_s * float(sr)))))
        s1 = max(s0 + 1, min(len(sig), int(round(t1_s * float(sr)))))
        seg = sig[s0:s1]
        return float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0

    kept: list[int] = []
    kick_dropped = 0
    gtr_dropped = 0

    for f_idx in frames_arr:
        f_i = int(f_idx)
        t_sec = float(librosa.frames_to_time(f_i, sr=sr, hop_length=hop_length))
        attack_sub = _window_rms(yb_180, t_sec - 0.010, t_sec + 0.035)
        post_50ms_sub = _window_rms(yb_180, t_sec + 0.050, t_sec + 0.115)
        decay_50ms_ratio = post_50ms_sub / max(attack_sub, 1e-8)
        eff_sub = max(attack_sub, post_50ms_sub)
        is_strong_sustained_bass = bool(
            post_50ms_sub >= 0.55 * max(median_active_sub_180_raw, 0.03)
            and decay_50ms_ratio >= 0.85
        )

        gtr_low_rms = _window_rms(yg_low, t_sec - 0.010, t_sec + 0.045) if yg_low is not None else 0.0

        near_kick = bool(kick_sec_arr.size > 0 and float(np.min(np.abs(kick_sec_arr - t_sec))) <= 0.035)
        near_gtr = bool(gtr_sec_arr.size > 0 and float(np.min(np.abs(gtr_sec_arr - t_sec))) <= 0.035)

        if near_kick and decay_50ms_ratio < 0.35:
            kick_dropped += 1
            continue
        if (not is_strong_sustained_bass) and (near_gtr or near_kick) and gtr_low_rms > 1.8 * max(eff_sub, 1e-8):
            gtr_dropped += 1
            continue
        if (not is_strong_sustained_bass) and near_gtr and decay_50ms_ratio < 0.35:
            gtr_dropped += 1
            continue
        if (
            (not is_strong_sustained_bass)
            and yg_low is not None
            and gtr_low_rms > 1.8 * max(eff_sub, 1e-8)
            and median_active_sub_180_raw > 0.0
            and eff_sub < 0.32 * median_active_sub_180_raw
        ):
            gtr_dropped += 1
            continue

        kept.append(f_i)

    return np.asarray(kept, dtype=np.int64), {
        "kick_bleed_dropped": kick_dropped,
        "guitar_bleed_dropped": gtr_dropped,
    }


def apply_bass_pocket_and_crescendo_subdivision(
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
    rms_sub_180_raw: np.ndarray | None = None,
    sub_pluck_valley_ratio: np.ndarray | None = None,
    median_active_sub_180_raw: float = 0.0,
    repluck_ratio_thresh: float = 1.22,
) -> tuple[list[dict], dict]:
    """
    Authentic Pocket Sustain Re-Plucking Engine (v5.4.2):
      - Removes synthetic guitar+drum macro-crescendo chug generation (`crescendo_pulses = 0`)
        and drum `kick_ticks`-triggered bass splits.
      - Restricts pocket sustain re-plucking strictly to long held bass notes (`>= 960` ticks)
        where `bass.wav` itself shows a distinct re-articulated `35-180 Hz` sub-band pluck peak
        (`>= 1.35x` local sustain trough) with active sub-bass fundamental energy.
      - Enforces a minimum clearance of `>= 240` ticks (`GRID_8TH`) from BOTH the previous
        and next onset so pocket re-plucking never creates `<= 120`-tick rapid flurries.
    """
    if not events:
        return [], {"pocket_replucks": 0, "crescendo_pulses": 0, "overtone_steps": 0}

    _ = (arc_info, kick_ticks, ticks_per_beat)  # Retained in signature for 100% backward compatibility
    working = [
        dict(e, pitches=list(e.get("pitches", [40])))
        for e in sorted(events, key=lambda x: int(x["tick"]))
    ]

    sub_env_ref = rms_sub_180_raw if (rms_sub_180_raw is not None and len(rms_sub_180_raw) > 0) else rms_sub
    if sub_env_ref is not None and len(sub_env_ref) > 0:
        pos_sub = sub_env_ref[sub_env_ref > 1e-4]
        p90_sub = float(np.percentile(pos_sub, 90)) if pos_sub.size > 0 else 1.0
        act_sub = sub_env_ref[sub_env_ref >= 0.20 * p90_sub] if pos_sub.size > 0 else pos_sub
        med_act_sub = (
            float(median_active_sub_180_raw)
            if (rms_sub_180_raw is not None and median_active_sub_180_raw > 0.0)
            else (float(np.median(act_sub)) if act_sub.size > 0 else p90_sub)
        )
    else:
        ev_rms_vals = [float(e.get("sub_180_rms", e.get("sub_rms", e.get("attack_rms", 0.8)))) for e in working]
        p90_sub = max(float(np.percentile(ev_rms_vals, 90)) if ev_rms_vals else 1.0, 1e-4)
        med_act_sub = float(np.median(ev_rms_vals)) if ev_rms_vals else p90_sub

    ratio_ref = (
        sub_pluck_valley_ratio
        if (sub_pluck_valley_ratio is not None and len(sub_pluck_valley_ratio) > 0)
        else pluck_valley_ratio
    )

    def _tick_to_frame(t_tick: int, max_f: int) -> int:
        if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2:
            t_sec = float(np.interp(t_tick, beat_ticks, beat_times))
        else:
            t_sec = (float(t_tick) / float(TICKS_PER_BEAT)) * 0.5
        return int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH), 0, max(0, max_f - 1)))

    def _local_sub_energy_and_reartic(t_tick: int, fallback_ev: dict) -> tuple[float, float]:
        loc_e = float(fallback_ev.get("sub_180_rms", fallback_ev.get("sub_rms", fallback_ev.get("attack_rms", med_act_sub))))
        reartic = float(fallback_ev.get("sub_pluck_ratio", fallback_ev.get("pluck_ratio", 1.0)))

        if sub_env_ref is not None and len(sub_env_ref) > 0:
            f_i = _tick_to_frame(t_tick, len(sub_env_ref))
            w_pk0 = f_i
            w_pk1 = min(len(sub_env_ref), f_i + 3)
            w_tr0 = max(0, f_i - 4)
            w_tr1 = max(w_tr0 + 1, f_i)
            pk_v = float(np.max(sub_env_ref[w_pk0:w_pk1]))
            loc_e = float(np.mean(sub_env_ref[max(0, f_i - 1) : w_pk1]))
            tr_v = max(float(np.min(sub_env_ref[w_tr0:w_tr1])), 0.22 * med_act_sub, 1e-6)
            reartic = pk_v / tr_v

        if rms_sub_180_raw is None and ratio_ref is not None and len(ratio_ref) > 0:
            f_r = _tick_to_frame(t_tick, len(ratio_ref))
            r_val = float(np.max(ratio_ref[max(0, f_r - 1) : min(len(ratio_ref), f_r + 2)]))
            reartic = max(reartic, r_val)
        elif sub_pluck_valley_ratio is not None and len(sub_pluck_valley_ratio) > 0:
            f_r = _tick_to_frame(t_tick, len(sub_pluck_valley_ratio))
            r_val = float(np.max(sub_pluck_valley_ratio[f_r : min(len(sub_pluck_valley_ratio), f_r + 2)]))
            reartic = max(reartic, r_val)

        return loc_e, reartic

    def _bass_pitch_at_tick(t_tick: int, fallback_pitch: int) -> int:
        if cqt_mag is not None and cqt_mag.shape[0] >= 12 and cqt_mag.shape[1] > 0:
            if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2:
                t_sec_p = float(np.interp(t_tick, beat_ticks, beat_times))
            else:
                t_sec_p = (float(t_tick) / float(TICKS_PER_BEAT)) * 0.5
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

    pocket_replucks = 0
    by_tick: dict[int, dict] = {int(e["tick"]): e for e in working}
    sorted_ticks = sorted(by_tick.keys())

    for idx_e, t_start in enumerate(sorted_ticks):
        ev = by_tick[t_start]
        if ev.get("is_guitar_crossover", False):
            continue
        raw_dur = int(ev.get("raw_dur", TAP_GATE_TICKS))
        next_t = sorted_ticks[idx_e + 1] if (idx_e + 1 < len(sorted_ticks)) else (t_start + raw_dur)
        span_end = min(t_start + raw_dur, next_t)
        if rms_sub_180_raw is not None and len(rms_sub_180_raw) > 0 and (span_end - t_start) >= GRID_HALF:
            f_s0 = _tick_to_frame(t_start, len(rms_sub_180_raw))
            f_s1 = _tick_to_frame(span_end, len(rms_sub_180_raw))
            if f_s1 > f_s0 + 5:
                sil_fl = max(0.18 * med_act_sub, 1e-4)
                run_sil = 0
                f_sil_start = None
                for f_chk in range(f_s0 + 2, f_s1 + 1):
                    if float(rms_sub_180_raw[f_chk]) < sil_fl:
                        if run_sil == 0:
                            f_sil_start = f_chk
                        run_sil += 1
                        if run_sil >= 4 and f_sil_start is not None:
                            t_sil_s = float(librosa.frames_to_time(f_sil_start, sr=sr, hop_length=HOP_LENGTH))
                            tk_sil = (
                                int(round(float(np.interp(t_sil_s, beat_times, beat_ticks))))
                                if (beat_times is not None and beat_ticks is not None and len(beat_times) >= 2)
                                else int(round(t_sil_s / 0.5 * TICKS_PER_BEAT))
                            )
                            span_end = min(span_end, max(t_start + TAP_GATE_TICKS, tk_sil))
                            break
                    else:
                        run_sil = 0
                        f_sil_start = None
        if raw_dur < GRID_HALF or (span_end - t_start) < GRID_HALF:
            continue

        last_trig = t_start
        p_root = int(min(ev.get("pitches", [40])))
        cand_t = ((t_start // GRID_8TH) + 1) * GRID_8TH
        added_in_span: list[int] = []

        while cand_t <= span_end - GRID_8TH:
            # Strict >= 240-tick (GRID_8TH) clearance from both previous and next onset
            if (
                (cand_t - last_trig) >= GRID_8TH
                and (next_t - cand_t) >= GRID_8TH
                and all(abs(cand_t - ex_t) >= GRID_8TH for ex_t in by_tick.keys())
            ):
                loc_sub, reartic_ratio = _local_sub_energy_and_reartic(cand_t, ev)
                eff_repluck_thresh = (
                    max(1.35, float(repluck_ratio_thresh))
                    if (rms_sub_180_raw is not None and len(rms_sub_180_raw) > 0)
                    else float(repluck_ratio_thresh)
                )
                valley_dip_ok = True
                if rms_sub_180_raw is not None and len(rms_sub_180_raw) > 0:
                    f_prev = _tick_to_frame(last_trig, len(rms_sub_180_raw))
                    f_cand = _tick_to_frame(cand_t, len(rms_sub_180_raw))
                    if f_cand > f_prev + 1:
                        seg_180 = rms_sub_180_raw[f_prev : min(len(rms_sub_180_raw), f_cand + 1)]
                        min_val_180 = float(np.min(seg_180))
                        med_val_180 = float(np.median(seg_180))
                        prev_pk_180 = float(np.max(rms_sub_180_raw[f_prev : min(len(rms_sub_180_raw), f_prev + 3)]))
                        if min_val_180 >= 0.82 * max(med_val_180, 1e-6) or min_val_180 > 0.78 * max(prev_pk_180, 1e-6):
                            valley_dip_ok = False
                if valley_dip_ok and loc_sub >= max(0.38 * med_act_sub, 0.28 * p90_sub) and reartic_ratio >= eff_repluck_thresh:
                    p_slot = _bass_pitch_at_tick(cand_t, p_root)
                    p_root = p_slot
                    by_tick[cand_t] = {
                        "tick": cand_t,
                        "tick_raw": float(cand_t),
                        "pitches": [p_slot],
                        "raw_dur": max(GRID_8TH, span_end - cand_t),
                        "rel_offset": 4,
                        "strength": float(ev.get("strength", 1.0)),
                        "attack_rms": loc_sub,
                        "sub_rms": loc_sub,
                        "sub_180_rms": loc_sub,
                        "pluck_ratio": reartic_ratio,
                        "sub_pluck_ratio": reartic_ratio,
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

    out_events = [by_tick[t] for t in sorted(by_tick.keys())]
    return out_events, {
        "pocket_replucks": pocket_replucks,
        "crescendo_pulses": 0,
        "overtone_steps": 0,
    }


def collapse_bass_16th_flurries(
    events: list[dict],
    median_active_sub_rms: float = 0.0,
    min_reattack_ratio: float = 1.25,
    sub_rms_ratio: float = 0.55,
) -> list[dict]:
    """
    Multi-Note `<= 120`-Tick Bass Flurry Filter (v5.4.2):
      Collapses BOTH isolated 2-note pairs AND `>= 3`-note `<= 120`-tick rapid bursts on
      `PART BASS` onto the `240`-tick (`GRID_8TH`) pocket unless EVERY note in the burst
      has strong, independently plucked `35-180 Hz` fundamental energy
      (`sub_180_rms >= sub_rms_ratio * median_active_sub_rms` and independent sub-band re-attack).
    """
    if len(events) < 2:
        return list(events)

    sorted_evs = [dict(e, pitches=list(e.get("pitches", [40]))) for e in sorted(events, key=lambda x: int(x["tick"]))]
    if median_active_sub_rms <= 0.0:
        vals = [float(e.get("sub_180_rms", e.get("sub_rms", e.get("attack_rms", 0.0)))) for e in sorted_evs]
        pos_v = [v for v in vals if v > 1e-6]
        median_active_sub_rms = float(np.median(pos_v)) if pos_v else 0.0

    req_sub_e = float(sub_rms_ratio) * float(median_active_sub_rms)

    # Partition into maximal contiguous chains with adjacent spacing <= GRID_16TH (120 ticks)
    clusters: list[list[dict]] = [[sorted_evs[0]]]
    for ev in sorted_evs[1:]:
        if (int(ev["tick"]) - int(clusters[-1][-1]["tick"])) <= GRID_16TH:
            clusters[-1].append(ev)
        else:
            clusters.append([ev])

    out: list[dict] = []
    for c_idx, cluster in enumerate(clusters):
        if len(cluster) == 1:
            out.append(cluster[0])
            continue

        all_strong_and_plucked = True
        for k_i, ev_c in enumerate(cluster):
            e_sub = float(ev_c.get("sub_180_rms", ev_c.get("sub_rms", ev_c.get("attack_rms", 0.0))))
            if req_sub_e > 0.0 and e_sub < req_sub_e:
                all_strong_and_plucked = False
                break
            if k_i > 0:
                re_r = float(ev_c.get("sub_pluck_ratio", ev_c.get("pluck_ratio", 1.0)))
                if (
                    re_r < float(min_reattack_ratio)
                    or bool(ev_c.get("is_pocket_repluck", False))
                    or bool(ev_c.get("is_legato_shift", False))
                ):
                    all_strong_and_plucked = False
                    break

        if all_strong_and_plucked:
            out.extend(cluster)
            continue

        # Collapse burst onto 240-tick (GRID_8TH) spacing while preserving sustain coverage
        prev_bound_tick = int(out[-1]["tick"]) if out else -999999
        next_bound_tick = int(clusters[c_idx + 1][0]["tick"]) if (c_idx + 1 < len(clusters)) else 999999999

        kept_in_cluster: list[dict] = []
        for ev_c in cluster:
            t_c = int(ev_c["tick"])
            end_c = t_c + int(ev_c.get("raw_dur", TAP_GATE_TICKS))
            last_t = int(kept_in_cluster[-1]["tick"]) if kept_in_cluster else prev_bound_tick
            is_on_8th = (t_c % GRID_8TH) == 0

            if not kept_in_cluster:
                if is_on_8th and (t_c - last_t) >= GRID_8TH and (next_bound_tick - t_c) > GRID_16TH:
                    kept_in_cluster.append(dict(ev_c))
                else:
                    snapped_8th = int(round(float(ev_c.get("tick_raw", t_c)) / float(GRID_8TH)) * GRID_8TH)
                    if (snapped_8th - last_t) >= GRID_8TH and (next_bound_tick - snapped_8th) >= GRID_8TH:
                        shifted = dict(ev_c, tick=snapped_8th, tick_raw=float(snapped_8th))
                        kept_in_cluster.append(shifted)
                    elif (t_c - last_t) > GRID_16TH and (next_bound_tick - t_c) > GRID_16TH:
                        kept_in_cluster.append(dict(ev_c))
                    elif out:
                        out[-1]["raw_dur"] = max(int(out[-1]["raw_dur"]), end_c - int(out[-1]["tick"]))
            else:
                if (t_c - int(kept_in_cluster[-1]["tick"])) >= GRID_8TH and (next_bound_tick - t_c) > GRID_16TH:
                    kept_in_cluster.append(dict(ev_c))
                else:
                    prev_k = kept_in_cluster[-1]
                    prev_k["raw_dur"] = max(int(prev_k["raw_dur"]), end_c - int(prev_k["tick"]))

        out.extend(kept_in_cluster)

    return out


def route_bass_secondary_guitar(
    bass_events: list[dict],
    guitar_events: list[dict],
    ticks_per_beat: int = TICKS_PER_BEAT,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    guitar_wav: str | None = None,
    other_wav: str | None = None,
    mix_wav: str | None = None,
    y_guitar_stereo: np.ndarray | None = None,
    y_other: np.ndarray | None = None,
    sr: int = CQT_SR,
    min_empty_measures: int = 2,
    handoff_gap_ticks: int = GRID_4TH,
    max_notes_per_measure: int = 6,
) -> tuple[list[dict], int, int]:
    """
    Optional Secondary Guitar-2 Crossover Utility (Disabled by default in v5.4.2 live charting
    so intentional bass rests stay silent; preserved for explicit opt-in and unit tests).
    """
    if not guitar_events:
        return list(bass_events), 0, 0

    bar_ticks = 4 * int(ticks_per_beat)
    working_bass = [
        dict(e, pitches=list(e.get("pitches", [40])))
        for e in sorted(bass_events, key=lambda x: int(x["tick"]))
    ]
    b_by_bar: dict[int, list[dict]] = {}
    for ev in working_bass:
        b_by_bar.setdefault(int(ev["tick"]) // bar_ticks, []).append(ev)

    g_by_bar: dict[int, list[dict]] = {}
    for ev in guitar_events:
        g_by_bar.setdefault(int(ev["tick"]) // bar_ticks, []).append(ev)

    if not g_by_bar:
        return list(bass_events), 0, 0

    bass_rms_vals = [
        float(e.get("sub_rms", e.get("attack_rms", 0.0)))
        for e in working_bass
        if float(e.get("sub_rms", e.get("attack_rms", 0.0))) > 1e-5
    ]
    median_bass_rms = float(np.median(bass_rms_vals)) if bass_rms_vals else 0.0
    weak_ghost_thresh = 0.32 * median_bass_rms

    def _is_bar_effectively_empty(bar_idx: int) -> bool:
        b_evs = b_by_bar.get(bar_idx, [])
        if not b_evs:
            return True
        if len(b_evs) == 1 and median_bass_rms > 0.0:
            ev0 = b_evs[0]
            ev0_rms = float(ev0.get("sub_rms", ev0.get("attack_rms", 0.0)))
            ev0_dur = int(ev0.get("raw_dur", TAP_GATE_TICKS))
            if ev0_rms < weak_ghost_thresh and ev0_dur <= GRID_16TH:
                return True
        return False

    raw_min_tick = 0.0
    if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2 and len(beat_ticks) == len(beat_times):
        raw_min_tick = float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))
    min_valid_tick = int(np.ceil(raw_min_tick / float(GRID_8TH)) * GRID_8TH)

    max_bar = max(max(g_by_bar.keys()), max(b_by_bar.keys()) if b_by_bar else 0)
    empty_runs: list[list[int]] = []
    cur_run: list[int] = []
    for m in range(0, max_bar + 1):
        if beat_times is not None and (m * 4) < len(beat_times):
            if float(beat_times[min((m + 1) * 4, len(beat_times) - 1)]) <= FIRST_GEM_MIN_SEC:
                if len(cur_run) >= int(min_empty_measures):
                    empty_runs.append(cur_run)
                cur_run = []
                continue
        if _is_bar_effectively_empty(m):
            cur_run.append(m)
        else:
            if len(cur_run) >= int(min_empty_measures):
                empty_runs.append(cur_run)
            cur_run = []
    if len(cur_run) >= int(min_empty_measures):
        empty_runs.append(cur_run)

    if not empty_runs:
        return list(bass_events), 0, 0

    qualifying_runs = [
        run for run in empty_runs if any(len(g_by_bar.get(m, [])) >= 2 for m in run)
    ]
    if not qualifying_runs:
        return list(bass_events), 0, 0

    dropout_bar_set = {m for run in qualifying_runs for m in run}
    working_bass = [
        ev for ev in working_bass if (int(ev["tick"]) // bar_ticks) not in dropout_bar_set
    ]

    rms_rhythm2 = None
    rhythm2_floor = 0.0
    mix_rms, mix_floor = (None, 0.0)
    can_use_audio = (
        beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 5
        and len(beat_ticks) == len(beat_times)
        and (
            y_guitar_stereo is not None
            or (guitar_wav is not None and os.path.exists(guitar_wav))
        )
    )
    if can_use_audio:
        if y_guitar_stereo is not None:
            yg = np.asarray(y_guitar_stereo, dtype=np.float32)
        else:
            yg, _ = librosa.load(guitar_wav, sr=sr, mono=False)

        if yg.ndim == 2 and yg.shape[0] >= 2:
            y_mid = 0.5 * (yg[0] + yg[1])
            y_side = 0.5 * (yg[0] - yg[1])
            y_g_rhythm = bandpass_filter(y_mid, sr, 75.0, 400.0) + 0.85 * bandpass_filter(
                y_side, sr, 75.0, 400.0
            )
        else:
            yg_mono = yg[0] if yg.ndim == 2 else yg
            y_g_rhythm = bandpass_filter(yg_mono, sr, 75.0, 400.0)

        yo_arr = None
        if y_other is not None:
            yo_arr = np.asarray(y_other, dtype=np.float32)
        elif other_wav and os.path.exists(other_wav):
            yo_arr, _ = librosa.load(other_wav, sr=sr, mono=True)
        if yo_arr is not None and len(yo_arr) > 256:
            if yo_arr.ndim == 2:
                yo_arr = 0.5 * (yo_arr[0] + yo_arr[1])
            min_len = min(len(y_g_rhythm), len(yo_arr))
            y_g_rhythm = y_g_rhythm[:min_len] + 0.30 * bandpass_filter(yo_arr[:min_len], sr, 75.0, 400.0)

        if len(y_g_rhythm) > 256 and float(np.max(np.abs(y_g_rhythm))) > 1e-6:
            rms_rhythm2 = librosa.feature.rms(y=y_g_rhythm, hop_length=HOP_LENGTH)[0]
            act_r2 = rms_rhythm2[rms_rhythm2 > 1e-5]
            if act_r2.size > 0:
                rhythm2_floor = float(np.percentile(act_r2, 20)) * 0.16
            mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)

    real_bass_ticks = sorted(int(e["tick"]) for e in working_bass)
    crossover_notes: list[dict] = []
    routed_bars_set: set[int] = set()

    def _fold_to_guitar2_register(pitch_val: int) -> int:
        p = int(pitch_val)
        while p > 67:
            p -= 12
        while p < 38:
            p += 12
        return p

    for run in qualifying_runs:
        run_end_tick = (run[-1] + 1) * bar_ticks
        future_bass = [bt for bt in real_bass_ticks if bt >= run[0] * bar_ticks]
        next_real_bass_tick = future_bass[0] if future_bass else None
        handoff_limit_tick = (
            next_real_bass_tick - int(handoff_gap_ticks)
            if next_real_bass_tick is not None
            else run_end_tick
        )

        for m in run:
            m_start = m * bar_ticks
            m_end = (m + 1) * bar_ticks
            if m_start >= handoff_limit_tick:
                continue

            g_bar = sorted(g_by_bar.get(m, []), key=lambda x: int(x["tick"]))
            if not g_bar:
                continue

            slot_best: dict[int, dict] = {}
            for gev in g_bar:
                if gev.get("is_ai_pocket", False):
                    continue
                t_raw = float(gev.get("tick_raw", gev["tick"]))
                q_t = int(round(t_raw / float(GRID_8TH)) * GRID_8TH)
                if q_t < max(m_start, min_valid_tick) or q_t >= m_end:
                    continue
                if (q_t + TAP_GATE_TICKS) > handoff_limit_tick:
                    continue

                p_list = sorted(int(p) for p in gev.get("pitches", [52]))
                low_p = _fold_to_guitar2_register(p_list[0])
                is_chord_src = len(p_list) >= 2
                is_hook_src = bool(gev.get("is_hook", False))
                base_rms = float(gev.get("attack_rms", 0.5))

                r2_energy = base_rms
                if rms_rhythm2 is not None and beat_times is not None and beat_ticks is not None:
                    t_sec = float(np.interp(q_t, beat_ticks, beat_times))
                    if not is_onset_audible(
                        t_sec, sr, mix_rms, mix_floor, rms_rhythm2, rhythm2_floor
                    ):
                        continue
                    f_idx = int(
                        np.clip(
                            librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH),
                            0,
                            len(rms_rhythm2) - 1,
                        )
                    )
                    r2_energy = float(
                        np.max(rms_rhythm2[max(0, f_idx - 1) : min(len(rms_rhythm2), f_idx + 3)])
                    )

                priority = (
                    r2_energy
                    * (1.30 if is_chord_src else 1.0)
                    * (0.65 if is_hook_src else 1.0)
                    * (1.15 if ((q_t - m_start) % GRID_4TH == 0) else 1.0)
                )
                raw_d = max(TAP_GATE_TICKS, int(gev.get("raw_dur", GRID_8TH)))
                max_avail = handoff_limit_tick - q_t
                if max_avail < TAP_GATE_TICKS:
                    continue
                clamped_d = min(raw_d, GRID_HALF, max_avail)

                cand = {
                    "tick": q_t,
                    "tick_raw": float(q_t),
                    "pitches": [low_p],
                    "raw_dur": clamped_d,
                    "rel_offset": int(gev.get("rel_offset", 3)),
                    "strength": float(gev.get("strength", 1.0)),
                    "attack_rms": r2_energy,
                    "is_banjo_or_trill": False,
                    "is_guitar_crossover": True,
                    "_priority": priority,
                }
                if q_t not in slot_best or cand["_priority"] > slot_best[q_t]["_priority"]:
                    slot_best[q_t] = cand

            if not slot_best:
                continue

            bar_cands = sorted(slot_best.values(), key=lambda e: int(e["tick"]))
            if len(bar_cands) > max_notes_per_measure:
                top_cands = sorted(bar_cands, key=lambda e: e["_priority"], reverse=True)[
                    :max_notes_per_measure
                ]
                bar_cands = sorted(top_cands, key=lambda e: int(e["tick"]))

            for idx_c, ev_c in enumerate(bar_cands):
                ev_c.pop("_priority", None)
                t_c = int(ev_c["tick"])
                if idx_c + 1 < len(bar_cands):
                    next_t_c = int(bar_cands[idx_c + 1]["tick"])
                    ev_c["raw_dur"] = max(
                        TAP_GATE_TICKS,
                        min(int(ev_c["raw_dur"]), (next_t_c - t_c) - GRID_16TH),
                    )
                else:
                    ev_c["raw_dur"] = max(
                        TAP_GATE_TICKS,
                        min(int(ev_c["raw_dur"]), handoff_limit_tick - t_c),
                    )
                crossover_notes.append(ev_c)
                routed_bars_set.add(m)

    if not crossover_notes:
        return list(bass_events), 0, 0

    for x_ev in crossover_notes:
        xt = int(x_ev["tick"])
        for b_ev in working_bass:
            bt = int(b_ev["tick"])
            if bt < xt and (bt + int(b_ev.get("raw_dur", TAP_GATE_TICKS))) > (xt - GRID_16TH):
                b_ev["raw_dur"] = max(TAP_GATE_TICKS, (xt - GRID_16TH) - bt)

    combined = sorted(working_bass + crossover_notes, key=lambda e: int(e["tick"]))
    return combined, len(crossover_notes), len(routed_bars_set)


def recover_low_synth_bass_notes(
    bass_events: list[dict],
    beat_times: np.ndarray | None,
    beat_ticks: np.ndarray | None,
    piano_wav: str | None = None,
    other_wav: str | None = None,
    mix_wav: str | None = None,
    y_piano: np.ndarray | None = None,
    y_other: np.ndarray | None = None,
    sr: int = CQT_SR,
    ticks_per_beat: int = TICKS_PER_BEAT,
    handoff_gap_ticks: int = GRID_4TH,
    max_notes_per_measure: int = 6,
    keys_active: bool = False,
    bass_stem_active: bool | None = None,
) -> tuple[list[dict], int, int]:
    """
    Restricted Sub-150 Hz Synth-Bass Recovery (v5.4.2):
      - NEVER pulls notes from `piano.wav` / `y_piano` when `PART KEYS` is active (`keys_active=True`).
      - NEVER fills intentional mid-song bass rests when `bass.wav` is already active in the song
        (`bass_stem_active=True` or `len(bass_events) > 0`).
      - ONLY recovers true sub-bass (`35-150 Hz`, `MIDI 28..50`) synth bass when `bass.wav` is
        genuinely absent/inactive AND the candidate slot has dominant `< 150 Hz` fundamental
        energy (`sub_150_rms >= 2.0 * upper_mid_rms`).
    """
    if beat_times is None or beat_ticks is None or len(beat_times) < 5 or len(beat_ticks) != len(beat_times):
        return list(bass_events), 0, 0

    is_bass_already_active = (
        bool(bass_stem_active) if bass_stem_active is not None else (len(bass_events) > 0)
    )
    if is_bass_already_active:
        return list(bass_events), 0, 0

    bar_ticks = 4 * int(ticks_per_beat)
    working_bass = [
        dict(e, pitches=list(e.get("pitches", [40])))
        for e in sorted(bass_events, key=lambda x: int(x["tick"]))
    ]
    raw_min_tick = float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))
    min_valid_tick = int(np.ceil(raw_min_tick / float(GRID_8TH)) * GRID_8TH)
    max_song_tick = int(beat_ticks[-1])
    max_bar = max(0, (max_song_tick - 1) // bar_ticks)

    b_by_bar: dict[int, list[dict]] = {}
    for ev in working_bass:
        b_by_bar.setdefault(int(ev["tick"]) // bar_ticks, []).append(ev)

    empty_bars = [
        m
        for m in range(0, max_bar + 1)
        if ((m + 1) * bar_ticks > min_valid_tick) and len(b_by_bar.get(m, [])) == 0
    ]
    if not empty_bars:
        return list(bass_events), 0, 0

    sources: list[tuple[str, np.ndarray]] = []
    if y_other is not None and y_other.size > 512:
        yo_arr = np.asarray(y_other, dtype=np.float32)
        if float(np.sqrt(np.mean(yo_arr**2))) >= 1e-4:
            sources.append(("other", yo_arr))
    elif other_wav and os.path.exists(other_wav):
        try:
            yo_arr, _ = librosa.load(other_wav, sr=sr, mono=True)
            if yo_arr.size > 512 and float(np.sqrt(np.mean(yo_arr**2))) >= 1e-4:
                sources.append(("other", yo_arr))
        except Exception:
            pass

    # Only allow piano source when PART KEYS is NOT active (e.g. synth-bass misrouted to piano.wav with silent keys)
    if not keys_active:
        if y_piano is not None and y_piano.size > 512:
            yp_arr = np.asarray(y_piano, dtype=np.float32)
            if float(np.sqrt(np.mean(yp_arr**2))) >= 1e-4:
                sources.append(("piano", yp_arr))
        elif piano_wav and os.path.exists(piano_wav):
            try:
                yp_arr, _ = librosa.load(piano_wav, sr=sr, mono=True)
                if yp_arr.size > 512 and float(np.sqrt(np.mean(yp_arr**2))) >= 1e-4:
                    sources.append(("piano", yp_arr))
            except Exception:
                pass

    if not sources:
        return list(bass_events), 0, 0

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)
    synth_midi_min = 28  # E1 (~41.2 Hz)
    synth_midi_max = 50  # D3 (~146.8 Hz, strictly < 150 Hz sub-bass fundamental)
    synth_n_bins = synth_midi_max - synth_midi_min + 1
    cqt_total_bins = synth_n_bins + 12

    real_bass_ticks = sorted(int(e["tick"]) for e in working_bass)
    filled_bars: set[int] = set()
    recovered_notes: list[dict] = []

    for _src_name, y_src in sources:
        rem_bars = [m for m in empty_bars if m not in filled_bars]
        if not rem_bars:
            break

        y_sub_150 = bandpass_filter(y_src, sr, 35.0, 150.0)
        rms_sub_150 = librosa.feature.rms(y=y_sub_150, hop_length=HOP_LENGTH)[0]
        if rms_sub_150.size == 0 or float(np.percentile(rms_sub_150, 95)) < 0.0030:
            continue

        y_upper_mid = bandpass_filter(y_src, sr, 200.0, 3200.0)
        rms_upper_mid = librosa.feature.rms(y=y_upper_mid, hop_length=HOP_LENGTH)[0]

        pos_low = rms_sub_150[rms_sub_150 > 1e-4]
        if pos_low.size == 0:
            continue
        p25_low = float(np.percentile(pos_low, 25))
        p90_low = float(np.percentile(pos_low, 90))
        global_low_floor = max(0.0025, 0.25 * p25_low, 0.18 * p90_low)

        try:
            cqt_src = np.abs(
                librosa.cqt(
                    y=y_src,
                    sr=sr,
                    hop_length=HOP_LENGTH,
                    fmin=float(librosa.midi_to_hz(synth_midi_min)),
                    n_bins=cqt_total_bins,
                    bins_per_octave=BINS_PER_OCTAVE,
                )
            )
        except Exception:
            continue
        if cqt_src.shape[1] == 0:
            continue

        oenv_low = librosa.onset.onset_strength(y=y_sub_150, sr=sr, hop_length=HOP_LENGTH)

        for m in rem_bars:
            m_tick0 = m * bar_ticks
            m_tick1 = min(max_song_tick, (m + 1) * bar_ticks)
            if m_tick1 <= m_tick0:
                continue

            t_loc0 = float(np.interp(max(0, (m - 6) * bar_ticks), beat_ticks, beat_times))
            t_loc1 = float(np.interp(min(max_song_tick, (m + 7) * bar_ticks), beat_ticks, beat_times))
            fl0 = int(np.clip(librosa.time_to_frames(t_loc0, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_sub_150) - 1))
            fl1 = max(fl0 + 1, int(np.clip(librosa.time_to_frames(t_loc1, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_sub_150))))
            loc_pos = rms_sub_150[fl0:fl1][rms_sub_150[fl0:fl1] > 1e-4]
            local_stem_floor = (
                max(global_low_floor, 0.25 * float(np.percentile(loc_pos, 25)))
                if loc_pos.size > 0
                else global_low_floor
            )
            req_rms = 1.5 * local_stem_floor

            fut_b = [bt for bt in real_bass_ticks if bt >= m_tick0]
            handoff_limit = (fut_b[0] - int(handoff_gap_ticks)) if fut_b else None

            bar_cands: list[dict] = []
            prev_slot_bin: int | None = None
            for step in range(8):
                q_t = m_tick0 + step * GRID_8TH
                if q_t < min_valid_tick or q_t >= m_tick1:
                    continue
                if handoff_limit is not None and (q_t + TAP_GATE_TICKS) > handoff_limit:
                    continue

                t_sec = float(np.interp(q_t, beat_ticks, beat_times))
                f_on = int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH), 0, cqt_src.shape[1] - 1))
                f_r = min(f_on, len(rms_sub_150) - 1)
                f_r_end = min(len(rms_sub_150), f_r + 4)
                slot_sub_150_rms = float(np.mean(rms_sub_150[f_r:f_r_end]))
                if slot_sub_150_rms < req_rms:
                    prev_slot_bin = None
                    continue

                # Mandatory dominant < 150 Hz sub-bass check: sub_150_rms >= 2.0 * upper_mid_rms
                if len(rms_upper_mid) > f_r:
                    slot_upper_mid_rms = float(np.mean(rms_upper_mid[f_r : min(len(rms_upper_mid), f_r + 4)]))
                    if slot_sub_150_rms < 2.0 * slot_upper_mid_rms:
                        prev_slot_bin = None
                        continue

                if mix_rms is not None and not is_onset_audible(
                    t_sec, sr, mix_rms, mix_floor, rms_sub_150, local_stem_floor * 0.5
                ):
                    continue

                cqt_slice = np.mean(cqt_src[:, f_on : min(cqt_src.shape[1], f_on + 4)], axis=1)
                sieved = harmonic_sieve(cqt_slice)
                low_sieved = sieved[:synth_n_bins]
                if low_sieved.size == 0:
                    continue

                sal = np.zeros(synth_n_bins, dtype=np.float64)
                for b_i in range(synth_n_bins):
                    v_b = float(low_sieved[b_i])
                    if v_b > 1e-7 and b_i + 12 < len(cqt_slice) and float(cqt_slice[b_i]) >= 0.20 * float(cqt_slice[b_i + 12]):
                        v_b += 0.68 * float(cqt_slice[b_i + 12])
                    sal[b_i] = v_b

                dom_bin = int(np.argmax(sal))
                dom_val = float(sal[dom_bin])
                med_val = float(np.median(low_sieved)) + 1e-7
                if dom_val < 1.8 * med_val:
                    continue
                competing = [
                    float(sal[b_j])
                    for b_j in range(synth_n_bins)
                    if abs(b_j - dom_bin) >= 3 and (b_j - dom_bin) not in (12, -12, 19, -19)
                ]
                if competing and max(competing) >= 0.82 * dom_val:
                    continue

                has_attack = False
                if prev_slot_bin is None or dom_bin != prev_slot_bin:
                    has_attack = True
                elif (step % 2 == 0) and f_on < len(oenv_low):
                    w0 = max(0, f_on - 1)
                    w1 = min(len(oenv_low), f_on + 2)
                    pre0 = max(0, f_on - 4)
                    if float(np.max(oenv_low[w0:w1])) >= 1.35 * (float(np.mean(oenv_low[pre0 : max(pre0 + 1, w0)])) + 1e-5):
                        has_attack = True

                if not has_attack:
                    if bar_cands:
                        bar_cands[-1]["raw_dur"] = int(bar_cands[-1]["raw_dur"]) + GRID_8TH
                    continue

                prev_slot_bin = dom_bin
                loc_bpm_syn = float(make_track0_tick_to_bpm_fn(beat_times, 120.0)(q_t))
                bar_cands.append(
                    {
                        "tick": q_t,
                        "tick_raw": float(q_t),
                        "pitches": [int(synth_midi_min + dom_bin)],
                        "raw_dur": GRID_8TH,
                        "rel_offset": 4,
                        "strength": dom_val,
                        "attack_rms": slot_sub_150_rms,
                        "sub_rms": slot_sub_150_rms,
                        "sub_180_rms": slot_sub_150_rms,
                        "is_banjo_or_trill": False,
                        "is_synth_bass_recovery": True,
                        "local_bpm": loc_bpm_syn,
                    }
                )

            if bar_cands:
                if len(bar_cands) > max_notes_per_measure:
                    ranked = sorted(
                        bar_cands,
                        key=lambda e: (
                            1 if ((int(e["tick"]) - m_tick0) % GRID_4TH == 0) else 0,
                            float(e.get("attack_rms", 0.0)),
                        ),
                        reverse=True,
                    )
                    bar_cands = sorted(ranked[:max_notes_per_measure], key=lambda e: int(e["tick"]))

                for idx_c, ev_c in enumerate(bar_cands):
                    t_c = int(ev_c["tick"])
                    if idx_c + 1 < len(bar_cands):
                        lim = int(bar_cands[idx_c + 1]["tick"]) - GRID_16TH
                    else:
                        lim = handoff_limit if handoff_limit is not None else (m_tick1 - GRID_16TH)
                    ev_c["raw_dur"] = max(TAP_GATE_TICKS, min(int(ev_c["raw_dur"]), lim - t_c))

                recovered_notes.extend(bar_cands)
                filled_bars.add(m)

    if not recovered_notes:
        return list(bass_events), 0, 0

    combined = sorted(working_bass + recovered_notes, key=lambda e: int(e["tick"]))
    return combined, len(recovered_notes), len(filled_bars)


def recover_upper_neck_bass_notes(
    bass_events: list[dict],
    beat_times: np.ndarray | None,
    beat_ticks: np.ndarray | None,
    bass_wav: str | None = None,
    guitar_wav: str | None = None,
    mix_wav: str | None = None,
    y_bass: np.ndarray | None = None,
    y_guitar: np.ndarray | None = None,
    sr: int = CQT_SR,
    ticks_per_beat: int = TICKS_PER_BEAT,
    min_empty_measures: int = 2,
    max_notes_per_measure: int = 4,
) -> tuple[list[dict], int, int]:
    """
    Stage 1b -- Upper-Neck Post-Rock Melodic Bass Recovery (`150-320 Hz`, `MIDI 50..64` in `bass.wav`):
      - Only runs when Pass 1 (`35-180 Hz`) already found `>= 20` true bass notes.
      - Scans `>= 2` consecutive empty bass measures in `bass.wav` for clean monophonic upper-neck
        bass notes (`150-320 Hz`, e.g., post-rock melodic bass lines).
      - Requires `bass_150_320_rms >= max(0.0040, 0.30 * p90_upper_bass_rms)` and de-bleeds against
        `guitar.wav` (`bass_150_320_rms >= 0.85 * guitar_150_320_rms`).
      - Quantizes to `GRID_8TH` (`240` ticks) with `>= 240`-tick spacing (`<= 4` notes/bar), marks
        `"is_upper_neck_bass": True` and `"is_true_bass": True`.
    """
    if (
        len(bass_events) < 20
        or beat_times is None
        or beat_ticks is None
        or len(beat_times) < 5
        or len(beat_ticks) != len(beat_times)
    ):
        return list(bass_events), 0, 0

    yb_arr: np.ndarray | None = None
    if y_bass is not None:
        yb_arr = np.asarray(y_bass, dtype=np.float32)
    elif bass_wav and os.path.exists(bass_wav):
        try:
            yb_arr, _ = librosa.load(bass_wav, sr=sr, mono=True)
        except Exception:
            yb_arr = None
    if yb_arr is None or yb_arr.size <= 512:
        return list(bass_events), 0, 0
    if yb_arr.ndim == 2:
        yb_arr = 0.5 * (yb_arr[0] + yb_arr[1]) if yb_arr.shape[0] <= 4 else np.mean(yb_arr, axis=1)

    bar_ticks = 4 * int(ticks_per_beat)
    working_bass = [
        dict(e, pitches=list(e.get("pitches", [40])), is_true_bass=True)
        for e in sorted(bass_events, key=lambda x: int(x["tick"]))
    ]
    raw_min_tick = float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))
    min_valid_tick = int(np.ceil(raw_min_tick / float(GRID_8TH)) * GRID_8TH)
    max_song_tick = int(beat_ticks[-1])
    max_bar = max(0, (max_song_tick - 1) // bar_ticks)

    b_by_bar: dict[int, list[dict]] = {}
    for ev in working_bass:
        b_by_bar.setdefault(int(ev["tick"]) // bar_ticks, []).append(ev)

    runs: list[list[int]] = []
    cur_run: list[int] = []
    for m in range(0, max_bar + 1):
        if (m + 1) * bar_ticks <= min_valid_tick:
            continue
        if len(b_by_bar.get(m, [])) == 0:
            cur_run.append(m)
        else:
            if len(cur_run) >= int(min_empty_measures):
                runs.append(cur_run)
            cur_run = []
    if len(cur_run) >= int(min_empty_measures):
        runs.append(cur_run)

    if not runs:
        return list(bass_events), 0, 0

    y_b_up = bandpass_filter(yb_arr, sr, 150.0, 320.0)
    rms_b_up = librosa.feature.rms(y=y_b_up, hop_length=HOP_LENGTH)[0]
    pos_ub = rms_b_up[rms_b_up > 1e-4]
    if pos_ub.size == 0:
        return list(bass_events), 0, 0

    p90_ub = float(np.percentile(pos_ub, 90))
    req_ub_rms = max(0.0040, 0.30 * p90_ub)
    if float(np.max(rms_b_up)) < req_ub_rms:
        return list(bass_events), 0, 0

    rms_g_up: np.ndarray | None = None
    yg_arr: np.ndarray | None = None
    if y_guitar is not None:
        yg_arr = np.asarray(y_guitar, dtype=np.float32)
    elif guitar_wav and os.path.exists(guitar_wav):
        try:
            yg_arr, _ = librosa.load(guitar_wav, sr=sr, mono=True)
        except Exception:
            yg_arr = None
    if yg_arr is not None and yg_arr.size > 512:
        if yg_arr.ndim == 2:
            yg_arr = 0.5 * (yg_arr[0] + yg_arr[1]) if yg_arr.shape[0] <= 4 else np.mean(yg_arr, axis=1)
        y_g_up = bandpass_filter(yg_arr, sr, 150.0, 320.0)
        rms_g_up = librosa.feature.rms(y=y_g_up, hop_length=HOP_LENGTH)[0]

    up_midi_min = 50  # D3 (~146.8 Hz)
    up_midi_max = 64  # E4 (~329.6 Hz)
    up_n_bins = up_midi_max - up_midi_min + 1
    try:
        cqt_up = np.abs(
            librosa.cqt(
                y=yb_arr,
                sr=sr,
                hop_length=HOP_LENGTH,
                fmin=float(librosa.midi_to_hz(up_midi_min)),
                n_bins=up_n_bins + 12,
                bins_per_octave=BINS_PER_OCTAVE,
            )
        )
    except Exception:
        return list(bass_events), 0, 0
    if cqt_up.shape[1] == 0:
        return list(bass_events), 0, 0

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)
    oenv_up = librosa.onset.onset_strength(y=y_b_up, sr=sr, hop_length=HOP_LENGTH)
    real_spans = [
        (int(e["tick"]), int(e["tick"]) + max(TAP_GATE_TICKS, int(e.get("raw_dur", TAP_GATE_TICKS))))
        for e in working_bass
    ]

    recovered: list[dict] = []
    rec_bars: set[int] = set()
    last_rec_tick = -999999

    for run in runs:
        prev_ends = [b_end for bt, b_end in real_spans if bt < run[0] * bar_ticks]
        min_start_t = max(min_valid_tick, (max(prev_ends) + GRID_8TH) if prev_ends else min_valid_tick)
        next_starts = [bt for bt, _ in real_spans if bt >= (run[-1] + 1) * bar_ticks]
        max_end_t = (min(next_starts) - GRID_8TH) if next_starts else (max_song_tick - GRID_4TH)

        for m in run:
            m_tick0 = m * bar_ticks
            m_tick1 = min(max_song_tick, (m + 1) * bar_ticks)
            if m_tick0 >= max_end_t or m_tick1 <= min_start_t:
                continue

            bar_cands: list[dict] = []
            prev_bin: int | None = None
            for step in range(8):
                q_t = m_tick0 + step * GRID_8TH
                if q_t < max(m_tick0, min_start_t) or q_t >= m_tick1:
                    continue
                if (q_t + GRID_16TH) > max_end_t or (q_t - last_rec_tick) < GRID_8TH:
                    continue

                t_sec = float(np.interp(q_t, beat_ticks, beat_times))
                f_on = int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH), 0, cqt_up.shape[1] - 1))
                f_r = min(f_on, len(rms_b_up) - 1)
                slot_b_rms = float(np.mean(rms_b_up[f_r : min(len(rms_b_up), f_r + 4)]))
                if slot_b_rms < req_ub_rms:
                    prev_bin = None
                    continue

                # Reject short broadband drum/snare bleed (< 45% sustain 40-100ms post-attack)
                f_tail0 = min(len(rms_b_up) - 1, f_r + 2)
                f_tail1 = min(len(rms_b_up), f_r + 6)
                if f_tail1 > f_tail0 and float(np.mean(rms_b_up[f_tail0:f_tail1])) < 0.45 * slot_b_rms:
                    prev_bin = None
                    continue

                if rms_g_up is not None and f_r < len(rms_g_up):
                    slot_g_rms = float(np.mean(rms_g_up[f_r : min(len(rms_g_up), f_r + 4)]))
                    if slot_b_rms < 0.85 * slot_g_rms:
                        prev_bin = None
                        continue

                if mix_rms is not None and not is_onset_audible(
                    t_sec, sr, mix_rms, mix_floor, rms_b_up, req_ub_rms * 0.5
                ):
                    continue

                cqt_slice = np.mean(cqt_up[:, f_on : min(cqt_up.shape[1], f_on + 4)], axis=1)
                sieved = harmonic_sieve(cqt_slice)
                up_sieved = sieved[:up_n_bins]
                if up_sieved.size == 0:
                    continue

                sal = np.zeros(up_n_bins, dtype=np.float64)
                for b_i in range(up_n_bins):
                    v_b = float(up_sieved[b_i])
                    if v_b > 1e-7 and (b_i + 12) < len(cqt_slice):
                        v_b += 0.55 * float(cqt_slice[b_i + 12])
                    sal[b_i] = v_b

                dom_bin = int(np.argmax(sal))
                dom_val = float(sal[dom_bin])
                med_val = float(np.median(up_sieved)) + 1e-7
                if dom_val < 1.9 * med_val:
                    continue

                has_attack = False
                if prev_bin is None or dom_bin != prev_bin:
                    has_attack = True
                elif (step % 2 == 0) and f_on < len(oenv_up):
                    w0 = max(0, f_on - 1)
                    w1 = min(len(oenv_up), f_on + 2)
                    pre0 = max(0, f_on - 4)
                    if float(np.max(oenv_up[w0:w1])) >= 1.35 * (float(np.mean(oenv_up[pre0 : max(pre0 + 1, w0)])) + 1e-5):
                        has_attack = True

                if not has_attack:
                    if bar_cands:
                        bar_cands[-1]["raw_dur"] = min(GRID_HALF, int(bar_cands[-1]["raw_dur"]) + GRID_8TH)
                    continue

                prev_bin = dom_bin
                loc_bpm_up = float(make_track0_tick_to_bpm_fn(beat_times, 120.0)(q_t))
                bar_cands.append(
                    {
                        "tick": q_t,
                        "tick_raw": float(q_t),
                        "pitches": [int(up_midi_min + dom_bin)],
                        "raw_dur": GRID_8TH,
                        "rel_offset": 4,
                        "strength": dom_val,
                        "attack_rms": slot_b_rms,
                        "sub_rms": slot_b_rms,
                        "sub_180_rms": slot_b_rms,
                        "is_banjo_or_trill": False,
                        "is_upper_neck_bass": True,
                        "is_true_bass": True,
                        "local_bpm": loc_bpm_up,
                    }
                )

            if bar_cands:
                if len(bar_cands) > int(max_notes_per_measure):
                    ranked = sorted(
                        bar_cands,
                        key=lambda e: (
                            1 if ((int(e["tick"]) - m_tick0) % GRID_4TH == 0) else 0,
                            float(e.get("attack_rms", 0.0)),
                        ),
                        reverse=True,
                    )
                    bar_cands = sorted(ranked[: int(max_notes_per_measure)], key=lambda e: int(e["tick"]))

                kept_bar: list[dict] = []
                for ev_c in bar_cands:
                    if kept_bar and (int(ev_c["tick"]) - int(kept_bar[-1]["tick"])) < GRID_8TH:
                        continue
                    if (int(ev_c["tick"]) - last_rec_tick) < GRID_8TH:
                        continue
                    kept_bar.append(ev_c)
                    last_rec_tick = int(ev_c["tick"])

                for idx_c, ev_c in enumerate(kept_bar):
                    t_c = int(ev_c["tick"])
                    if idx_c + 1 < len(kept_bar):
                        lim = int(kept_bar[idx_c + 1]["tick"]) - GRID_16TH
                    else:
                        lim = min(max_end_t, m_tick1 - GRID_16TH)
                    ev_c["raw_dur"] = max(TAP_GATE_TICKS, min(int(ev_c["raw_dur"]), lim - t_c))

                if kept_bar:
                    recovered.extend(kept_bar)
                    rec_bars.add(m)

    if not recovered:
        return list(bass_events), 0, 0

    combined = sorted(working_bass + recovered, key=lambda e: int(e["tick"]))
    return combined, len(recovered), len(rec_bars)


def recover_misrouted_bass_from_guitar(
    bass_events: list[dict],
    misrouted_bars: list[int] | set[int],
    beat_times: np.ndarray | None,
    beat_ticks: np.ndarray | None,
    guitar_wav: str | None = None,
    mix_wav: str | None = None,
    y_guitar: np.ndarray | None = None,
    sr: int = CQT_SR,
    ticks_per_beat: int = TICKS_PER_BEAT,
    beats_per_bar: int = 4,
    max_notes_per_measure: int = 4,
) -> tuple[list[dict], dict]:
    """
    Stage 1c -- Pre-Chart Blueprint Sub-180 Hz Bass-in-Guitar Misroute Recovery:
      When `build_acoustic_song_blueprint()` detects contiguous bar spans where a stem separator
      (e.g. BS-Roformer-SW) muted `bass.wav` (`<-60 dBFS`) while routing warm pitched sub-160 Hz
      bass fundamentals into `guitar.wav`, recover those authentic bass notes directly from a
      `45-180 Hz` bandpass of `guitar.wav` (`MIDI 28..55` CQT + octave harmonic sieve).
      Recovered events are marked `is_true_bass=True`, `is_misrouted_bass=True`, and
      `is_guitar_crossover=False` so they are never starved by the 35% companion filler cap.
    """
    empty_stats: dict = {
        "recovered_notes": 0,
        "recovered_bars": 0,
        "recovered_bar_indices": [],
        "recovered_bar_spans": [],
    }
    target_bars = sorted(set(int(m) for m in (misrouted_bars or []) if int(m) >= 0))
    if (
        len(bass_events) < 20
        or not target_bars
        or beat_times is None
        or beat_ticks is None
        or len(beat_times) < 5
        or len(beat_ticks) != len(beat_times)
    ):
        return list(bass_events), empty_stats

    yg_arr: np.ndarray | None = None
    if y_guitar is not None:
        yg_arr = np.asarray(y_guitar, dtype=np.float32)
    elif guitar_wav and os.path.exists(guitar_wav):
        try:
            yg_arr, _ = librosa.load(guitar_wav, sr=sr, mono=True)
        except Exception:
            yg_arr = None
    if yg_arr is None or yg_arr.size <= 512:
        return list(bass_events), empty_stats
    if yg_arr.ndim == 2:
        yg_arr = 0.5 * (yg_arr[0] + yg_arr[1]) if yg_arr.shape[0] <= 4 else np.mean(yg_arr, axis=1)

    b_step = max(2, int(beats_per_bar))
    bar_ticks = b_step * int(ticks_per_beat)
    working_bass = [
        dict(e, pitches=list(e.get("pitches", [40])), is_true_bass=bool(e.get("is_true_bass", True)))
        for e in sorted(bass_events, key=lambda x: int(x["tick"]))
    ]
    raw_min_tick = float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))
    min_valid_tick = int(np.ceil(raw_min_tick / float(GRID_8TH)) * GRID_8TH)
    max_song_tick = int(beat_ticks[-1])
    max_bar = max(0, (max_song_tick - 1) // bar_ticks)

    b_by_bar: dict[int, list[dict]] = {}
    existing_ticks: list[int] = []
    for ev in working_bass:
        tk_ev = int(ev["tick"])
        b_by_bar.setdefault(tk_ev // bar_ticks, []).append(ev)
        existing_ticks.append(tk_ev)

    # Keep only target blueprint bars that currently have zero bass events
    empty_target_bars = [
        m for m in target_bars
        if 0 <= m <= max_bar and (m + 1) * bar_ticks > min_valid_tick and len(b_by_bar.get(m, [])) == 0
    ]
    if not empty_target_bars:
        return working_bass, empty_stats

    runs: list[list[int]] = []
    cur_r: list[int] = [empty_target_bars[0]]
    for m in empty_target_bars[1:]:
        if m <= cur_r[-1] + 2:
            cur_r.append(m)
        else:
            runs.append(cur_r)
            cur_r = [m]
    runs.append(cur_r)

    y_g_sub = bandpass_filter(yg_arr, sr, 45.0, 180.0)
    if float(np.max(np.abs(y_g_sub))) <= 1e-6:
        return working_bass, empty_stats
    rms_sub = librosa.feature.rms(y=y_g_sub, hop_length=HOP_LENGTH)[0]
    oenv_sub = librosa.onset.onset_strength(y=y_g_sub, sr=sr, hop_length=HOP_LENGTH)
    pos_sub = rms_sub[rms_sub > 1e-5]
    if pos_sub.size == 0:
        return working_bass, empty_stats

    sub_midi_min = 28  # E1 (~41.2 Hz)
    sub_midi_max = 55  # G3 (~196.0 Hz)
    sub_n_bins = sub_midi_max - sub_midi_min + 1
    try:
        cqt_sub = np.abs(
            librosa.cqt(
                y=y_g_sub,
                sr=sr,
                hop_length=HOP_LENGTH,
                fmin=float(librosa.midi_to_hz(sub_midi_min)),
                n_bins=sub_n_bins + 12,
                bins_per_octave=BINS_PER_OCTAVE,
            )
        )
    except Exception:
        return working_bass, empty_stats
    if cqt_sub.shape[1] == 0:
        return working_bass, empty_stats

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)
    tick_to_bpm_fn = make_track0_tick_to_bpm_fn(beat_times, 120.0)
    n_cqt_f = int(cqt_sub.shape[1])
    n_rms_f = len(rms_sub)

    def _pick_sub_bass_pitch(f_idx: int) -> tuple[int, float, float]:
        f0_c = int(np.clip(f_idx, 0, n_cqt_f - 1))
        f1_c = min(n_cqt_f, f0_c + 5)
        sl = np.mean(cqt_sub[:, f0_c:f1_c], axis=1)
        sieved = harmonic_sieve(sl)
        low_s = sieved[:sub_n_bins]
        if low_s.size == 0:
            return 40, 0.0, 0.0
        sal = np.zeros(sub_n_bins, dtype=np.float64)
        for bi in range(sub_n_bins):
            vb = float(low_s[bi])
            if vb > 1e-7 and (bi + 12) < len(sl):
                vb += 0.45 * float(sl[bi + 12])
            midi_p = sub_midi_min + bi
            # Gentle preference for core electric-bass fundamental register (A1..D3, MIDI 33..50)
            if 33 <= midi_p <= 50:
                vb *= 1.12
            sal[bi] = vb
        dom_b = int(np.argmax(sal))
        dom_v = float(sal[dom_b])
        med_v = float(np.median(low_s)) + 1e-7
        return int(sub_midi_min + dom_b), dom_v, dom_v / med_v

    recovered: list[dict] = []
    rec_bars_set: set[int] = set()
    last_kept_tick = -999999

    for run in runs:
        run_t0 = run[0] * bar_ticks
        run_t1 = min(max_song_tick, (run[-1] + 1) * bar_ticks)
        s_r0 = float(np.interp(run_t0, beat_ticks, beat_times))
        s_r1 = float(np.interp(run_t1, beat_ticks, beat_times))
        f_r0 = int(np.clip(librosa.time_to_frames(s_r0, sr=sr, hop_length=HOP_LENGTH), 0, max(0, len(oenv_sub) - 1)))
        f_r1 = int(np.clip(librosa.time_to_frames(s_r1, sr=sr, hop_length=HOP_LENGTH), f_r0 + 1, len(oenv_sub)))
        if f_r1 - f_r0 < 6:
            continue

        run_rms = rms_sub[f_r0:min(n_rms_f, f_r1)]
        pos_run_r = run_rms[run_rms > 1e-5]
        if pos_run_r.size == 0:
            continue
        local_sub_floor = max(0.0040, 0.25 * float(np.percentile(pos_run_r, 35)))

        run_o = oenv_sub[f_r0:f_r1].astype(np.float64)
        o_p15, o_med, o_p98 = (float(v) for v in np.percentile(run_o, [15, 50, 98]))
        o_span = max(o_p98 - o_p15, 1e-6)
        o_norm = np.clip((run_o - o_p15) / o_span, 0.0, 1.0)

        run_dur = max(1.0, s_r1 - s_r0)
        est_beats = max(1.0, float((run[-1] - run[0] + 1) * b_step))
        beat_sec_r = float(np.clip(run_dur / est_beats, 0.25, 1.25))
        wait_f = max(6, int(round(0.45 * beat_sec_r * float(sr) / float(HOP_LENGTH))))

        cand_rel_frames = librosa.onset.onset_detect(
            onset_envelope=o_norm,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=0.22,
            wait=wait_f,
            units="frames",
        )
        # Map candidate onset frames to per-bar quantized slots
        bar_cands: dict[int, dict[int, dict]] = {}
        for cf in cand_rel_frames:
            gf = f_r0 + int(cf)
            if gf < 0 or gf >= n_rms_f or gf >= n_cqt_f:
                continue
            t_sec = float(librosa.frames_to_time(gf, sr=sr, hop_length=HOP_LENGTH))
            if t_sec < FIRST_GEM_MIN_SEC:
                continue
            loc_r = float(np.max(rms_sub[max(0, gf - 1) : min(n_rms_f, gf + 4)]))
            if loc_r < local_sub_floor:
                continue
            if mix_rms is not None and not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_sub, local_sub_floor * 0.7):
                continue
            midi_p, dom_v, sal_rat = _pick_sub_bass_pitch(gf)
            if sal_rat < 1.65:
                continue
            tk_raw = float(np.interp(t_sec, beat_times, beat_ticks))
            q_t = int(round(tk_raw / float(GRID_8TH)) * GRID_8TH)
            if q_t < min_valid_tick or q_t >= max_song_tick:
                continue
            m_bar = q_t // bar_ticks
            if m_bar not in run:
                continue
            if any(abs(q_t - ex_t) < GRID_8TH for ex_t in existing_ticks):
                continue
            is_on_beat = ((q_t - m_bar * bar_ticks) % GRID_4TH) == 0
            o_val = float(oenv_sub[gf])
            prio = loc_r * (1.28 if is_on_beat else 1.0) * (1.0 + 0.15 * min(3.0, o_val / max(o_med, 1e-6)))
            ev_cand = {
                "tick": q_t,
                "tick_raw": float(q_t),
                "pitches": [int(midi_p)],
                "raw_dur": GRID_HALF if is_on_beat else GRID_4TH,
                "rel_offset": 3,
                "strength": float(dom_v),
                "attack_rms": float(loc_r),
                "is_banjo_or_trill": False,
                "is_true_bass": True,
                "is_misrouted_bass": True,
                "is_guitar_crossover": False,
                "local_bpm": float(tick_to_bpm_fn(q_t)),
                "_frame": int(gf),
                "_priority": float(prio),
            }
            slot_map = bar_cands.setdefault(m_bar, {})
            if q_t not in slot_map or ev_cand["_priority"] > slot_map[q_t]["_priority"]:
                slot_map[q_t] = ev_cand

        run_kept: list[dict] = []
        for m in run:
            m_start = m * bar_ticks
            m_end = min(max_song_tick, (m + 1) * bar_ticks)
            if m_end <= min_valid_tick:
                continue
            slot_map = bar_cands.get(m, {})
            selected_m: list[dict] = []
            if slot_map:
                cands_m = sorted(slot_map.values(), key=lambda e: int(e["tick"]))
                on_b = sorted(
                    [c for c in cands_m if ((int(c["tick"]) - m_start) % GRID_4TH) == 0],
                    key=lambda e: float(e["_priority"]),
                    reverse=True,
                )
                off_b = sorted(
                    [c for c in cands_m if ((int(c["tick"]) - m_start) % GRID_4TH) != 0],
                    key=lambda e: float(e["_priority"]),
                    reverse=True,
                )
                chosen_m = list(on_b[: int(max_notes_per_measure)])
                rem_slots = int(max_notes_per_measure) - len(chosen_m)
                if rem_slots > 0 and off_b:
                    # Keep subtle pocket feel: prefer quarter-note anchors + at most 1 strong 8th-note bridge
                    if chosen_m:
                        chosen_m.append(off_b[0])
                    else:
                        chosen_m.extend(off_b[: min(2, rem_slots)])
                selected_m = sorted(chosen_m, key=lambda e: int(e["tick"]))
            else:
                # Sustain-pedal fallback: held sub-180 Hz bass notes without sharp plucks
                prev_p_bar: int | None = None
                for step_b in (0, 2):
                    if step_b >= b_step:
                        continue
                    q_t = m_start + step_b * GRID_4TH
                    if q_t < min_valid_tick or q_t >= m_end:
                        continue
                    if any(abs(q_t - ex_t) < GRID_8TH for ex_t in existing_ticks):
                        continue
                    t_sec = float(np.interp(q_t, beat_ticks, beat_times))
                    f_on = int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH), 0, n_rms_f - 1))
                    slot_r = float(np.mean(rms_sub[f_on : min(n_rms_f, f_on + 6)]))
                    if slot_r < 1.35 * local_sub_floor:
                        continue
                    if mix_rms is not None and not is_onset_audible(
                        t_sec, sr, mix_rms, mix_floor, rms_sub, local_sub_floor * 0.7
                    ):
                        continue
                    midi_p, dom_v, sal_rat = _pick_sub_bass_pitch(f_on)
                    if sal_rat < 1.85:
                        continue
                    if prev_p_bar is not None and midi_p == prev_p_bar:
                        if selected_m:
                            selected_m[-1]["raw_dur"] = min(bar_ticks, int(selected_m[-1]["raw_dur"]) + GRID_HALF)
                        continue
                    prev_p_bar = midi_p
                    selected_m.append(
                        {
                            "tick": q_t,
                            "tick_raw": float(q_t),
                            "pitches": [int(midi_p)],
                            "raw_dur": GRID_HALF,
                            "rel_offset": 4,
                            "strength": float(dom_v),
                            "attack_rms": float(slot_r),
                            "is_banjo_or_trill": False,
                            "is_true_bass": True,
                            "is_misrouted_bass": True,
                            "is_guitar_crossover": False,
                            "local_bpm": float(tick_to_bpm_fn(q_t)),
                            "_frame": int(f_on),
                            "_priority": float(slot_r),
                        }
                    )

            for ev_k in selected_m:
                tk_k = int(ev_k["tick"])
                if (tk_k - last_kept_tick) < GRID_8TH:
                    continue
                run_kept.append(ev_k)
                rec_bars_set.add(m)
                last_kept_tick = tk_k

        # Measure realistic sub-180 Hz sustain durations and clamp strictly before next onset
        for idx_k, ev_k in enumerate(run_kept):
            tk_k = int(ev_k["tick"])
            next_cands = [t_ex for t_ex in existing_ticks if t_ex > tk_k]
            if idx_k + 1 < len(run_kept):
                next_cands.append(int(run_kept[idx_k + 1]["tick"]))
            next_tk = min(next_cands) if next_cands else min(max_song_tick, tk_k + bar_ticks)
            max_dur_tk = max(TAP_GATE_TICKS, min(bar_ticks, next_tk - tk_k - GRID_16TH))
            f_start = int(ev_k.get("_frame", 0))
            next_sec = float(np.interp(min(max_song_tick, tk_k + max_dur_tk), beat_ticks, beat_times))
            f_next = int(np.clip(librosa.time_to_frames(next_sec, sr=sr, hop_length=HOP_LENGTH), f_start + 1, n_rms_f))
            try:
                _, rel_f = measure_rms_attack_and_release(rms_sub, f_start, f_next, sustain_floor=local_sub_floor * 0.65)
                t_rel_sec = float(librosa.frames_to_time(rel_f, sr=sr, hop_length=HOP_LENGTH))
                rel_tk = int(round(float(np.interp(t_rel_sec, beat_times, beat_ticks))))
                meas_dur = max(TAP_GATE_TICKS, rel_tk - tk_k)
            except Exception:
                meas_dur = int(ev_k["raw_dur"])
            ev_k["raw_dur"] = int(max(TAP_GATE_TICKS, min(meas_dur, max_dur_tk)))
            ev_k.pop("_frame", None)
            ev_k.pop("_priority", None)

        recovered.extend(run_kept)

    if not recovered:
        return working_bass, empty_stats

    spans_1idx: list[tuple[int, int]] = []
    for b_idx in sorted(rec_bars_set):
        b1 = int(b_idx) + 1
        if spans_1idx and b1 == spans_1idx[-1][1] + 1:
            spans_1idx[-1] = (spans_1idx[-1][0], b1)
        else:
            spans_1idx.append((b1, b1))

    combined = sorted(working_bass + recovered, key=lambda e: int(e["tick"]))
    return combined, {
        "recovered_notes": len(recovered),
        "recovered_bars": len(rec_bars_set),
        "recovered_bar_indices": sorted(int(b) for b in rec_bars_set),
        "recovered_bar_spans": spans_1idx,
    }


def integrate_long_drought_bass_companion(
    bass_events: list[dict],
    guitar_events: list[dict] | None = None,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    bass_wav: str | None = None,
    guitar_wav: str | None = None,
    other_wav: str | None = None,
    mix_wav: str | None = None,
    y_bass: np.ndarray | None = None,
    y_guitar: np.ndarray | None = None,
    y_other: np.ndarray | None = None,
    sr: int = CQT_SR,
    ticks_per_beat: int = TICKS_PER_BEAT,
    min_intro_drought_bars: int = 4,
    min_mid_drought_bars: int = 6,
    entry_breath_ticks: int = 1920,
    handoff_gap_ticks: int = 960,
    max_notes_per_measure: int = 4,
    max_companion_share: float = 0.35,
    guitar_gem_count: int | None = None,
    y_guitar_composite: np.ndarray | None = None,
    exclude_intro_bars: list[int] | set[int] | None = None,
    allow_intro_drought: bool = True,
    allow_companion_fill: bool = True,
) -> tuple[list[dict], dict]:
    """
    v5.4.3 4-Stage "True Bass First + Long-Drought Companion + Velvet Handoff":
      1. Pass 1 True Bass Authority & Upper-Neck Bass (`150-320 Hz`):
         - Bassless guard: if `< 20` real bass notes exist, returns immediately (`0` added notes).
         - Runs `recover_upper_neck_bass_notes` first and treats upper-neck bass as real bass.
      2. Pass 2 Long-Drought Gate:
         - Intro droughts (`run[0] < first_real_bass_bar`): require `>= 4` consecutive empty bars.
         - Mid-Song / Outro droughts (`run[0] > first_real_bass_bar`): require `>= 6` consecutive
           empty bars. Short 1..5-bar rests remain 100% silent (`0` companion notes).
      3. Pass 3 Counter-Voice & Ambient Low-Mid Extraction (`80-360 Hz`):
         - Blends `guitar.wav` (`Mid + 0.85 * Side`, `80-360 Hz`) + `0.55 * other.wav` (`80-360 Hz`).
         - Primary source (`>= 2` non-AI-pocket `guitar_events` in bar): lowest pitch folded into
           `MIDI 38..62`, snapped to `GRID_8TH`/`GRID_4TH`, `<= 4` notes/bar (on-beat `GRID_4TH`
           anchors + at most 1 `GRID_8TH` bridge note, `>= 240`-tick spacing, `0` `<= 120t` pairs).
         - Secondary source (`< 2` `guitar_events` in bar): `80-360 Hz` CQT swells (`MIDI 38..60`,
           `2..4` beat-grid `480`/`960`-tick notes/bar).
         - Caps companion notes to `<= 35%` of total `PART BASS` notes and total `PART BASS` gems
           to `< 0.75 * guitar_gem_count`.
      4. Pass 4 Velvet Handoff:
         - Mid-song Entry Breath: `>= 1,920` ticks (1 full bar) after last real bass note releases.
         - Exit Breath ("Bass Drop" Buffer): `>= 960` ticks (2 beats) before next real bass note enters.
    """
    empty_stats: dict = {
        "upper_neck_notes": 0,
        "upper_neck_bars": 0,
        "companion_notes": 0,
        "companion_bars": 0,
        "companion_bar_spans": [],
        "intro_drought_runs": 0,
        "mid_drought_runs": 0,
    }
    if len(bass_events) < 20:
        return list(bass_events), empty_stats

    working_bass = [
        dict(e, pitches=list(e.get("pitches", [40])), is_true_bass=bool(e.get("is_true_bass", True)))
        for e in sorted(bass_events, key=lambda x: int(x["tick"]))
    ]

    # Stage 1b: Recover clean monophonic 150-320 Hz upper-neck bass from bass.wav before evaluating droughts
    working_bass, upper_cnt, upper_bars = recover_upper_neck_bass_notes(
        bass_events=working_bass,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        bass_wav=bass_wav,
        guitar_wav=guitar_wav,
        mix_wav=mix_wav,
        y_bass=y_bass,
        y_guitar=y_guitar,
        sr=sr,
        ticks_per_beat=ticks_per_beat,
        min_empty_measures=2,
        max_notes_per_measure=max_notes_per_measure,
    )
    empty_stats["upper_neck_notes"] = int(upper_cnt)
    empty_stats["upper_neck_bars"] = int(upper_bars)
    if not bool(allow_companion_fill):
        return working_bass, empty_stats

    bar_ticks = 4 * int(ticks_per_beat)
    has_beat_map = (
        beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
        and len(beat_ticks) == len(beat_times)
    )
    if has_beat_map:
        raw_min_tick = float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))
        min_valid_tick = int(np.ceil(raw_min_tick / float(GRID_8TH)) * GRID_8TH)
        max_song_tick = int(beat_ticks[-1])
    else:
        min_valid_tick = bar_ticks
        all_t = [int(e["tick"]) + bar_ticks for e in working_bass]
        if guitar_events:
            all_t.extend(int(e["tick"]) + bar_ticks for e in guitar_events)
        max_song_tick = max(all_t + [bar_ticks * 8])

    b_by_bar: dict[int, list[dict]] = {}
    for ev in working_bass:
        b_by_bar.setdefault(int(ev["tick"]) // bar_ticks, []).append(ev)

    first_real_bass_bar = min(int(ev["tick"]) // bar_ticks for ev in working_bass)
    max_bar = max(0, (max_song_tick - 1) // bar_ticks)

    # Stage 2: Long-Drought Gate (>= 4 bars in Intro; >= 6 bars in Mid-Song/Outro; 1..5 bar rests -> 0 notes)
    raw_empty_runs: list[list[int]] = []
    cur_run: list[int] = []
    for m in range(0, max_bar + 1):
        if (m + 1) * bar_ticks <= min_valid_tick:
            continue
        if len(b_by_bar.get(m, [])) == 0:
            cur_run.append(m)
        else:
            if cur_run:
                raw_empty_runs.append(cur_run)
                cur_run = []
    if cur_run:
        raw_empty_runs.append(cur_run)

    excl_intro_set = {int(b) for b in (exclude_intro_bars or [])}
    qualifying_runs: list[tuple[bool, list[int]]] = []
    for run in raw_empty_runs:
        if run[0] < first_real_bass_bar:
            if not bool(allow_intro_drought):
                continue
            eff_intro = [m for m in run if m not in excl_intro_set] if excl_intro_set else run
            if len(eff_intro) >= int(min_intro_drought_bars):
                qualifying_runs.append((True, eff_intro))
                empty_stats["intro_drought_runs"] += 1
        elif run[0] > first_real_bass_bar:
            if len(run) >= int(min_mid_drought_bars):
                qualifying_runs.append((False, run))
                empty_stats["mid_drought_runs"] += 1

    if not qualifying_runs:
        return working_bass, empty_stats

    g_by_bar: dict[int, list[dict]] = {}
    for gev in (guitar_events or []):
        if gev.get("is_ai_pocket", False):
            continue
        g_by_bar.setdefault(int(gev["tick"]) // bar_ticks, []).append(gev)

    # Stage 3a: Build 80-360 Hz Low-Mid Companion Audio Envelope (rescued guitar+other composite or guitar.wav + 0.55*other.wav)
    y_comp: np.ndarray | None = None
    rms_comp: np.ndarray | None = None
    comp_floor = 0.0
    mix_rms, mix_floor = (None, 0.0)
    if has_beat_map:
        if y_guitar_composite is not None and np.asarray(y_guitar_composite).size > 512:
            yc_arr = np.asarray(y_guitar_composite, dtype=np.float32)
            if yc_arr.ndim == 2:
                yc_arr = 0.5 * (yc_arr[0] + yc_arr[1]) if yc_arr.shape[0] <= 4 else np.mean(yc_arr, axis=1)
            y_comp = bandpass_filter(yc_arr, sr, 80.0, 360.0)
        else:
            yg_raw: np.ndarray | None = None
            if y_guitar is not None:
                yg_raw = np.asarray(y_guitar, dtype=np.float32)
            elif guitar_wav and os.path.exists(guitar_wav):
                try:
                    yg_raw, _ = librosa.load(guitar_wav, sr=sr, mono=False)
                except Exception:
                    yg_raw = None

            if yg_raw is not None and yg_raw.size > 512:
                if yg_raw.ndim == 2:
                    if yg_raw.shape[0] > 4 and yg_raw.shape[1] <= 4:
                        yg_raw = yg_raw.T
                    if yg_raw.shape[0] >= 2:
                        y_mid = 0.5 * (yg_raw[0] + yg_raw[1])
                        y_side = 0.5 * (yg_raw[0] - yg_raw[1])
                        y_comp = bandpass_filter(y_mid, sr, 80.0, 360.0) + 0.85 * bandpass_filter(
                            y_side, sr, 80.0, 360.0
                        )
                    else:
                        y_comp = bandpass_filter(yg_raw[0], sr, 80.0, 360.0)
                else:
                    y_comp = bandpass_filter(yg_raw, sr, 80.0, 360.0)

            yo_raw: np.ndarray | None = None
            if y_other is not None:
                yo_raw = np.asarray(y_other, dtype=np.float32)
            elif other_wav and os.path.exists(other_wav):
                try:
                    yo_raw, _ = librosa.load(other_wav, sr=sr, mono=True)
                except Exception:
                    yo_raw = None

            if yo_raw is not None and yo_raw.size > 512:
                if yo_raw.ndim == 2:
                    yo_raw = 0.5 * (yo_raw[0] + yo_raw[1]) if yo_raw.shape[0] <= 4 else np.mean(yo_raw, axis=1)
                yo_bp = 0.55 * bandpass_filter(yo_raw, sr, 80.0, 360.0)
                if y_comp is None:
                    y_comp = yo_bp
                else:
                    n_min_c = min(len(y_comp), len(yo_bp))
                    y_comp = y_comp[:n_min_c] + yo_bp[:n_min_c]

        if y_comp is not None and y_comp.size > 512 and float(np.max(np.abs(y_comp))) > 1e-6:
            rms_comp = librosa.feature.rms(y=y_comp, hop_length=HOP_LENGTH)[0]
            act_c = rms_comp[rms_comp > 1e-5]
            if act_c.size > 0:
                comp_floor = max(0.0012, float(np.percentile(act_c, 20)) * 0.16)
            mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)

    need_secondary_cqt = any(
        len(g_by_bar.get(m, [])) < 2 for _, r_bars in qualifying_runs for m in r_bars
    )
    cqt_comp: np.ndarray | None = None
    oenv_comp: np.ndarray | None = None
    comp_midi_min = 38  # D2 (~73.4 Hz)
    comp_midi_max = 60  # C4 (~261.6 Hz)
    comp_n_bins = comp_midi_max - comp_midi_min + 1
    if need_secondary_cqt and y_comp is not None and rms_comp is not None:
        try:
            cqt_comp = np.abs(
                librosa.cqt(
                    y=y_comp,
                    sr=sr,
                    hop_length=HOP_LENGTH,
                    fmin=float(librosa.midi_to_hz(comp_midi_min)),
                    n_bins=comp_n_bins + 12,
                    bins_per_octave=BINS_PER_OCTAVE,
                )
            )
            oenv_comp = librosa.onset.onset_strength(y=y_comp, sr=sr, hop_length=HOP_LENGTH)
        except Exception:
            cqt_comp = None
            oenv_comp = None

    def _fold_to_companion_register(pitch_val: int) -> int:
        p = int(pitch_val)
        while p > 62:
            p -= 12
        while p < 38:
            p += 12
        return p

    real_bass_spans = [
        (
            int(e["tick"]),
            int(e["tick"]) + max(GRID_16TH, int(e.get("raw_dur", TAP_GATE_TICKS))),
        )
        for e in working_bass
    ]

    all_companion_notes: list[dict] = []

    for run_idx, (is_intro_run, run) in enumerate(qualifying_runs):
        run_start_tick = run[0] * bar_ticks
        run_end_tick = min(max_song_tick - GRID_4TH, (run[-1] + 1) * bar_ticks)

        # Stage 4a: Entry Breath (1,920 ticks after previous real bass note releases on mid-song droughts)
        if is_intro_run:
            min_companion_start_tick = min_valid_tick
        else:
            prev_ends = [b_end for bt, b_end in real_bass_spans if bt < run_start_tick]
            prev_real_bass_end_tick = max(prev_ends) if prev_ends else run_start_tick
            min_companion_start_tick = max(min_valid_tick, prev_real_bass_end_tick + int(entry_breath_ticks))

        # Stage 4b: Exit Breath / "Bass Drop" Buffer (960 ticks = 2 beats before next real bass note enters)
        future_starts = [bt for bt, _ in real_bass_spans if bt >= (run[-1] + 1) * bar_ticks]
        next_real_bass_tick = min(future_starts) if future_starts else None
        if next_real_bass_tick is not None:
            handoff_limit_tick = next_real_bass_tick - int(handoff_gap_ticks)
        else:
            handoff_limit_tick = run_end_tick

        if min_companion_start_tick + GRID_16TH > handoff_limit_tick:
            continue

        run_notes: list[dict] = []
        last_comp_tick = -999999

        for m in run:
            m_start = m * bar_ticks
            m_end = min(max_song_tick, (m + 1) * bar_ticks)
            if m_end <= min_companion_start_tick or (m_start + GRID_16TH) > handoff_limit_tick:
                continue

            g_bar = sorted(g_by_bar.get(m, []), key=lambda x: int(x["tick"]))
            selected_bar: list[dict] = []

            # Primary Source: Lower voice of guitar_events (>= 2 non-AI-pocket notes in measure)
            if len(g_bar) >= 2:
                slot_best: dict[int, dict] = {}
                for gev in g_bar:
                    t_raw = float(gev.get("tick_raw", gev["tick"]))
                    q_t = int(round(t_raw / float(GRID_8TH)) * GRID_8TH)
                    if q_t < max(m_start, min_companion_start_tick) or q_t >= m_end:
                        continue
                    if (q_t + GRID_16TH) > handoff_limit_tick:
                        continue

                    p_list = sorted(int(p) for p in gev.get("pitches", [50]))
                    low_p = _fold_to_companion_register(p_list[0])
                    is_chord_src = len(p_list) >= 2
                    is_hook_src = bool(gev.get("is_hook", False))
                    r_energy = float(gev.get("attack_rms", 0.5))

                    if rms_comp is not None and has_beat_map:
                        t_sec = float(np.interp(q_t, beat_ticks, beat_times))
                        if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_comp, comp_floor):
                            continue
                        f_idx = int(
                            np.clip(
                                librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH),
                                0,
                                len(rms_comp) - 1,
                            )
                        )
                        r_energy = float(
                            np.max(rms_comp[max(0, f_idx - 1) : min(len(rms_comp), f_idx + 3)])
                        )

                    is_on_beat = ((q_t - m_start) % GRID_4TH) == 0
                    priority = (
                        r_energy
                        * (1.30 if is_chord_src else 1.0)
                        * (1.25 if is_on_beat else 1.0)
                        * (0.70 if is_hook_src else 1.0)
                    )
                    raw_g_dur = int(gev.get("raw_dur", GRID_4TH))
                    if is_on_beat and raw_g_dur >= GRID_8TH:
                        raw_g_dur = max(raw_g_dur, GRID_HALF)
                    raw_d = max(TAP_GATE_TICKS, min(raw_g_dur, TICKS_PER_MEASURE))
                    loc_bpm_c1 = (
                        float(make_track0_tick_to_bpm_fn(beat_times, 120.0)(q_t))
                        if has_beat_map
                        else float(gev.get("local_bpm", 120.0))
                    )
                    cand = {
                        "tick": q_t,
                        "tick_raw": float(q_t),
                        "pitches": [low_p],
                        "raw_dur": raw_d,
                        "rel_offset": int(gev.get("rel_offset", 3)),
                        "strength": float(gev.get("strength", 1.0)),
                        "attack_rms": r_energy,
                        "is_banjo_or_trill": False,
                        "is_guitar_crossover": True,
                        "is_true_bass": False,
                        "local_bpm": loc_bpm_c1,
                        "_priority": priority,
                        "_is_intro": is_intro_run,
                        "_run_idx": run_idx,
                    }
                    if q_t not in slot_best or cand["_priority"] > slot_best[q_t]["_priority"]:
                        slot_best[q_t] = cand

                if slot_best:
                    cands_all = sorted(slot_best.values(), key=lambda e: int(e["tick"]))
                    on_beats = sorted(
                        [c for c in cands_all if ((int(c["tick"]) - m_start) % GRID_4TH) == 0],
                        key=lambda e: float(e["_priority"]),
                        reverse=True,
                    )
                    off_beats = sorted(
                        [c for c in cands_all if ((int(c["tick"]) - m_start) % GRID_4TH) != 0],
                        key=lambda e: float(e["_priority"]),
                        reverse=True,
                    )
                    chosen = list(on_beats[: int(max_notes_per_measure)])
                    if len(chosen) < int(max_notes_per_measure) and off_beats:
                        if chosen:
                            # Prefer on-beat GRID_4TH anchors + at most 1 GRID_8TH bridge note
                            chosen.append(off_beats[0])
                        else:
                            for ob in off_beats:
                                if all(abs(int(ob["tick"]) - int(ex["tick"])) >= GRID_4TH for ex in chosen):
                                    chosen.append(ob)
                                if len(chosen) >= min(2, int(max_notes_per_measure)):
                                    break
                    selected_bar = sorted(chosen[: int(max_notes_per_measure)], key=lambda e: int(e["tick"]))

            # Secondary Source: 80-360 Hz CQT Swells (other.wav + guitar.wav) when guitar_events < 2 notes/bar
            if (
                not selected_bar
                and cqt_comp is not None
                and rms_comp is not None
                and has_beat_map
                and cqt_comp.shape[1] > 0
            ):
                t_loc0 = float(np.interp(max(0, (m - 6) * bar_ticks), beat_ticks, beat_times))
                t_loc1 = float(np.interp(min(max_song_tick, (m + 7) * bar_ticks), beat_ticks, beat_times))
                fl0 = int(np.clip(librosa.time_to_frames(t_loc0, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_comp) - 1))
                fl1 = max(fl0 + 1, int(np.clip(librosa.time_to_frames(t_loc1, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_comp))))
                loc_pos = rms_comp[fl0:fl1][rms_comp[fl0:fl1] > 1e-5]
                local_floor = (
                    max(comp_floor, 0.25 * float(np.percentile(loc_pos, 25)))
                    if loc_pos.size > 0
                    else max(comp_floor, 0.0015)
                )
                req_swell_rms = 1.6 * local_floor

                swell_cands: list[dict] = []
                prev_swell_bin: int | None = None
                for step_b in range(4):
                    q_t = m_start + step_b * GRID_4TH
                    if q_t < max(m_start, min_companion_start_tick) or q_t >= m_end:
                        continue
                    if (q_t + GRID_16TH) > handoff_limit_tick:
                        continue

                    t_sec = float(np.interp(q_t, beat_ticks, beat_times))
                    f_on = int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH), 0, cqt_comp.shape[1] - 1))
                    f_r = min(f_on, len(rms_comp) - 1)
                    slot_rms = float(np.mean(rms_comp[f_r : min(len(rms_comp), f_r + 6)]))
                    if slot_rms < req_swell_rms:
                        prev_swell_bin = None
                        continue

                    if mix_rms is not None and not is_onset_audible(
                        t_sec, sr, mix_rms, mix_floor, rms_comp, local_floor * 0.5
                    ):
                        continue

                    cqt_slice = np.mean(cqt_comp[:, f_on : min(cqt_comp.shape[1], f_on + 6)], axis=1)
                    sieved = harmonic_sieve(cqt_slice)
                    low_sieved = sieved[:comp_n_bins]
                    if low_sieved.size == 0:
                        continue

                    sal = np.zeros(comp_n_bins, dtype=np.float64)
                    for b_i in range(comp_n_bins):
                        v_b = float(low_sieved[b_i])
                        if v_b > 1e-7 and (b_i + 12) < len(cqt_slice):
                            v_b += 0.55 * float(cqt_slice[b_i + 12])
                        sal[b_i] = v_b

                    dom_bin = int(np.argmax(sal))
                    dom_val = float(sal[dom_bin])
                    med_val = float(np.median(low_sieved)) + 1e-7
                    if dom_val < 1.8 * med_val:
                        continue

                    has_swell_attack = False
                    if prev_swell_bin is None or dom_bin != prev_swell_bin:
                        has_swell_attack = True
                    elif (step_b % 2 == 0) and oenv_comp is not None and f_on < len(oenv_comp):
                        w0 = max(0, f_on - 1)
                        w1 = min(len(oenv_comp), f_on + 3)
                        pre0 = max(0, f_on - 5)
                        if float(np.max(oenv_comp[w0:w1])) >= 1.28 * (
                            float(np.mean(oenv_comp[pre0 : max(pre0 + 1, w0)])) + 1e-5
                        ):
                            has_swell_attack = True

                    if not has_swell_attack:
                        if swell_cands:
                            swell_cands[-1]["raw_dur"] = min(GRID_HALF, int(swell_cands[-1]["raw_dur"]) + GRID_4TH)
                        continue

                    prev_swell_bin = dom_bin
                    loc_bpm_c2 = float(make_track0_tick_to_bpm_fn(beat_times, 120.0)(q_t))
                    swell_cands.append(
                        {
                            "tick": q_t,
                            "tick_raw": float(q_t),
                            "pitches": [int(comp_midi_min + dom_bin)],
                            "raw_dur": GRID_4TH,
                            "rel_offset": 4,
                            "strength": dom_val,
                            "attack_rms": slot_rms,
                            "is_banjo_or_trill": False,
                            "is_guitar_crossover": True,
                            "is_true_bass": False,
                            "local_bpm": loc_bpm_c2,
                            "_priority": slot_rms * (1.20 if (step_b % 2 == 0) else 1.0),
                            "_is_intro": is_intro_run,
                            "_run_idx": run_idx,
                        }
                    )
                selected_bar = swell_cands[: int(max_notes_per_measure)]

            # Enforce >= GRID_8TH (240t) spacing across all companion notes (strictly 0 <= 120t pairs)
            kept_in_bar: list[dict] = []
            for ev_c in selected_bar:
                t_c = int(ev_c["tick"])
                if kept_in_bar and (t_c - int(kept_in_bar[-1]["tick"])) < GRID_8TH:
                    continue
                if (t_c - last_comp_tick) < GRID_8TH:
                    continue
                kept_in_bar.append(ev_c)
                last_comp_tick = t_c

            if kept_in_bar:
                run_notes.extend(kept_in_bar)

        # Clamp durations inside run so every companion sustain tail ends at or before handoff_limit_tick
        for idx_r, ev_r in enumerate(run_notes):
            t_r = int(ev_r["tick"])
            if idx_r + 1 < len(run_notes):
                lim_r = min(handoff_limit_tick, int(run_notes[idx_r + 1]["tick"]) - GRID_16TH)
            else:
                lim_r = handoff_limit_tick
            ev_r["raw_dur"] = max(TAP_GATE_TICKS, min(int(ev_r["raw_dur"]), lim_r - t_r))

        all_companion_notes.extend(run_notes)

    if not all_companion_notes:
        return working_bass, empty_stats

    # Stage 3b: Total Companion Share Cap (<= 35% of PART BASS) & < 0.75 * PART GUITAR Gem Cap
    n_real = len(working_bass)
    max_by_share = int(
        np.floor((float(max_companion_share) / max(1e-6, 1.0 - float(max_companion_share))) * float(n_real))
    )
    cap_comp = max_by_share
    if guitar_gem_count is not None and int(guitar_gem_count) > 0:
        max_total_bass = max(0, int(np.ceil(0.75 * float(guitar_gem_count))) - 1)
        cap_comp = min(cap_comp, max(0, max_total_bass - n_real))

    if cap_comp <= 0:
        return working_bass, empty_stats

    if len(all_companion_notes) > cap_comp:
        # Allocate the companion cap proportionally across all qualifying drought runs so an early
        # intro drought can never starve later mid-song droughts down to zero notes.
        by_run: dict[int, list[dict]] = {}
        for ev_c in all_companion_notes:
            by_run.setdefault(int(ev_c.get("_run_idx", 0)), []).append(ev_c)

        def _comp_rank_key(ev_item: dict) -> tuple[int, float]:
            return (
                1 if (int(ev_item["tick"]) % GRID_4TH == 0) else 0,
                float(ev_item.get("_priority", ev_item.get("attack_rms", 0.0))),
            )

        if len(by_run) <= 1:
            ranked_comp = sorted(all_companion_notes, key=_comp_rank_key, reverse=True)
            all_companion_notes = sorted(ranked_comp[:cap_comp], key=lambda e: int(e["tick"]))
        else:
            run_ids = sorted(by_run.keys())
            weights = {
                rid: float(len(by_run[rid])) * (1.15 if bool(by_run[rid][0].get("_is_intro", False)) else 1.0)
                for rid in run_ids
            }
            tot_w = max(sum(weights.values()), 1e-6)
            min_floor = max(1, min(2, cap_comp // max(1, len(run_ids))))
            alloc: dict[int, int] = {}
            for rid in run_ids:
                raw_q = int(round((weights[rid] / tot_w) * float(cap_comp)))
                alloc[rid] = min(len(by_run[rid]), max(min(len(by_run[rid]), min_floor), raw_q))

            # Reconcile exact budget sum == cap_comp
            while sum(alloc.values()) > cap_comp:
                donor = max(
                    (rid for rid in run_ids if alloc[rid] > min(len(by_run[rid]), min_floor)),
                    key=lambda rid: alloc[rid],
                    default=max(run_ids, key=lambda rid: alloc[rid]),
                )
                alloc[donor] -= 1
            while sum(alloc.values()) < cap_comp:
                avail = [rid for rid in run_ids if alloc[rid] < len(by_run[rid])]
                if not avail:
                    break
                recip = max(avail, key=lambda rid: weights[rid] / max(1.0, float(alloc[rid] + 1)))
                alloc[recip] += 1

            selected_comp: list[dict] = []
            for rid in run_ids:
                ranked_r = sorted(by_run[rid], key=_comp_rank_key, reverse=True)
                selected_comp.extend(ranked_r[: alloc[rid]])
            all_companion_notes = sorted(selected_comp, key=lambda e: int(e["tick"]))

    comp_bars_set: set[int] = set()
    for ev_f in all_companion_notes:
        ev_f.pop("_priority", None)
        ev_f.pop("_is_intro", None)
        ev_f.pop("_run_idx", None)
        comp_bars_set.add(int(ev_f["tick"]) // bar_ticks)

    comp_spans_1idx: list[tuple[int, int]] = []
    for b_idx_c in sorted(comp_bars_set):
        b_1 = int(b_idx_c) + 1
        if comp_spans_1idx and b_1 == comp_spans_1idx[-1][1] + 1:
            comp_spans_1idx[-1] = (comp_spans_1idx[-1][0], b_1)
        else:
            comp_spans_1idx.append((b_1, b_1))

    empty_stats["companion_notes"] = len(all_companion_notes)
    empty_stats["companion_bars"] = len(comp_bars_set)
    empty_stats["companion_bar_spans"] = comp_spans_1idx

    combined = sorted(working_bass + all_companion_notes, key=lambda e: int(e["tick"]))
    return combined, empty_stats


def extract_bass_f0_notes(
    wav_path: str,
    midi_min: int = 28,
    midi_max: int = 62,
    delta: float = 0.14,
    wait: int = 4,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    intensity: str = "standard",
    ai_mode: bool = False,
    macro_arc: dict | None = None,
    kick_ticks: list[int] | np.ndarray | None = None,
    guitar_target_nps: float | None = None,
    out_context: dict | None = None,
    bass_dial: int = DEFAULT_INSTRUMENT_DIAL,
    _pre_dial_cache: dict | None = None,
) -> list[dict]:
    """
    Dedicated Authentic Bass Fundamental (`f0`) Extractor (v5.4.2):
      - `35-180 Hz` un-normalized fundamental activity gate (`>= 0.18 * median_active_sub_rms`)
      - Shared-peak dual-band envelope (`250-1200 Hz` pluck strictly gated by `< 180 Hz` sub-bass)
      - Pocket target density (`1.15..1.65` NPS, capped `<= 0.85 * guitar_target_nps`)
      - `+/- 35 ms` kick-drum & guitar low-end (`80-350 Hz`) de-bleed filter
      - `-22 ms` lag-compensated `E1-D4` sub-harmonic `f0` CQT tracking (`+12`, `+19` weights)
      - Tamed `>= 2`-semitone, `>= 180 ms`, `>= 240`-tick legato pitch-shift tracking
      - Multi-note `<= 120`-tick flurry filter (`collapse_bass_16th_flurries`)
    """
    _ = (delta, macro_arc)  # Preserved in signature for 100% backward compatibility
    midi_min = 28  # E1 (41.2 Hz)
    midi_max = 62  # D4 (293.7 Hz)
    n_fund_bins = midi_max - midi_min + 1
    n_bins = n_fund_bins + 19

    cached_bass_pre = _pre_dial_cache.get("pre_onset") if isinstance(_pre_dial_cache, dict) else None
    if isinstance(cached_bass_pre, dict):
        if cached_bass_pre.get("silent", False):
            return []
        y_raw = cached_bass_pre["y_raw"].copy()
        sr = int(cached_bass_pre["sr"])
        stem_dir_abs = cached_bass_pre["stem_dir_abs"]
        rms = cached_bass_pre["rms"].copy()
        rms_sub_180_raw = cached_bass_pre["rms_sub_180_raw"].copy()
        rms_sub_180_fast = cached_bass_pre["rms_sub_180_fast"].copy()
        onset_env = cached_bass_pre["onset_env"].copy()
        pluck_valley_ratio = cached_bass_pre["pluck_valley_ratio"]
        sub_pluck_valley_ratio = cached_bass_pre["sub_pluck_valley_ratio"]
        median_active_sub_180_raw = float(cached_bass_pre["median_active_sub_180_raw"])
        mix_rms = cached_bass_pre["mix_rms"]
        mix_floor = float(cached_bass_pre["mix_floor"])
        fmin = float(cached_bass_pre["fmin"])
        cqt_mag = cached_bass_pre["cqt_mag"].copy()
        yd_raw = cached_bass_pre["yd_raw"]
        yg_raw = cached_bass_pre["yg_raw"]
    else:
        y_raw, sr = librosa.load(wav_path, sr=CQT_SR, mono=True)
        stem_dir_abs = os.path.dirname(os.path.abspath(wav_path))

        dual_bass = compute_dual_band_bass_envelopes(y_raw, sr=sr)
        if not bool(dual_bass.get("sub_stem_active", False)):
            print(
                "  [AutoProfile] PART BASS: sub-180Hz fundamental silent (< 0.0020 p95 RMS) -> 0 onsets",
                flush=True,
            )
            if isinstance(_pre_dial_cache, dict):
                _pre_dial_cache["pre_onset"] = {"silent": True}
            return []

        rms = dual_bass["rms_sub"].copy()
        rms_sub_180_raw = dual_bass["rms_sub_180_raw"].copy()
        rms_sub_180_fast = dual_bass.get("rms_sub_180_fast", rms_sub_180_raw).copy()
        onset_env = dual_bass["onset_blended"].copy()
        pluck_valley_ratio = dual_bass["pluck_valley_ratio"]
        sub_pluck_valley_ratio = dual_bass["sub_pluck_valley_ratio"]
        median_active_sub_180_raw = float(dual_bass["median_active_sub_180_raw"])

        y_cqt_source = (
            librosa.util.normalize(bandpass_filter(y_raw, sr, 35.0, 420.0))
            if float(np.max(np.abs(y_raw))) > 1e-6
            else y_raw
        )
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

        # CQT sub-bin de-bleed (+/- 1 frame around kick_ticks on bins 0..10 when 2nd harmonic is weak)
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
                max_debleed_bin = min(11, cqt_mag.shape[0])
                for b_sub in range(max_debleed_bin):
                    c_fund = cqt_mag[b_sub, kf_indices]
                    if b_sub + 12 < cqt_mag.shape[0]:
                        c_h2 = cqt_mag[b_sub + 12, kf_indices]
                        att_mask = c_h2 < (0.35 * c_fund)
                    else:
                        att_mask = np.ones_like(c_fund, dtype=bool)
                    if np.any(att_mask):
                        cqt_mag[b_sub, kf_indices[att_mask]] *= 0.65

        drums_path = os.path.join(stem_dir_abs, "drums.wav")
        guitar_path = os.path.join(stem_dir_abs, "guitar.wav")
        yd_raw: np.ndarray | None = None
        yg_raw: np.ndarray | None = None
        if os.path.exists(drums_path):
            try:
                yd_raw, _ = librosa.load(drums_path, sr=sr, mono=True)
            except Exception:
                yd_raw = None
        if os.path.exists(guitar_path):
            try:
                yg_raw, _ = librosa.load(guitar_path, sr=sr, mono=True)
            except Exception:
                yg_raw = None

        if yd_raw is not None and yd_raw.size > 512 and float(np.max(np.abs(yd_raw))) > 1e-5:
            yd_kick = bandpass_filter(yd_raw[: len(y_raw)], sr, 40.0, 110.0)
            if float(np.max(np.abs(yd_kick))) > 1e-6:
                k_env = librosa.onset.onset_strength(
                    y=librosa.util.normalize(yd_kick), sr=sr, hop_length=HOP_LENGTH
                )
                if len(k_env) < len(onset_env):
                    k_env = np.pad(k_env, (0, len(onset_env) - len(k_env)))
                else:
                    k_env = k_env[: len(onset_env)]
                k_max = float(np.max(k_env)) if len(k_env) > 0 else 1.0
                kick_env_norm = k_env / max(k_max, 1e-8)

                if cqt_mag.shape[0] > 14:
                    upper_band = np.mean(cqt_mag[12 : min(35, cqt_mag.shape[0]), :], axis=0)
                    upper_flux = np.zeros_like(upper_band)
                    upper_flux[1:] = np.maximum(0.0, upper_band[1:] - 0.85 * upper_band[:-1])
                    u_p85 = float(np.percentile(upper_flux[upper_flux > 0], 85)) if np.any(upper_flux > 0) else 1.0
                    n_min_f = min(len(onset_env), len(kick_env_norm), len(upper_flux))
                    for f_k in range(n_min_f):
                        if kick_env_norm[f_k] >= 0.30 and upper_flux[f_k] < 0.55 * u_p85:
                            onset_env[f_k] *= max(0.30, 1.0 - 0.65 * float(kick_env_norm[f_k]))

        if isinstance(_pre_dial_cache, dict):
            _pre_dial_cache["pre_onset"] = {
                "silent": False,
                "y_raw": y_raw.copy(),
                "sr": int(sr),
                "stem_dir_abs": stem_dir_abs,
                "rms": rms.copy(),
                "rms_sub_180_raw": rms_sub_180_raw.copy(),
                "rms_sub_180_fast": rms_sub_180_fast.copy(),
                "onset_env": onset_env.copy(),
                "pluck_valley_ratio": pluck_valley_ratio.copy(),
                "sub_pluck_valley_ratio": sub_pluck_valley_ratio.copy(),
                "median_active_sub_180_raw": float(median_active_sub_180_raw),
                "mix_rms": None if mix_rms is None else mix_rms.copy(),
                "mix_floor": float(mix_floor),
                "fmin": float(fmin),
                "cqt_mag": cqt_mag.copy(),
                "yd_raw": None if yd_raw is None else yd_raw.copy(),
                "yg_raw": None if yg_raw is None else yg_raw.copy(),
            }

    b_dial_clamped = clamp_instrument_dial(bass_dial)
    b_dial_params = resolve_instrument_dial_params("BASS", b_dial_clamped)
    onset_frames, _calibrated_delta, profile_info = auto_calibrate_onsets(
        onset_env=onset_env,
        sr=sr,
        hop_length=HOP_LENGTH,
        beat_times=beat_times,
        role="bass",
        intensity=intensity,
        wait=wait,
        rms=rms,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
        sub_rms_180=rms_sub_180_raw,
        guitar_target_nps=guitar_target_nps,
        dial=b_dial_clamped,
    )
    stem_floor = float(profile_info["stem_floor"])
    rest_gate_180 = float(profile_info.get("rest_gate_sub_floor", 0.18 * median_active_sub_180_raw))

    # 8th-Note Bass Groove Pluck Rescue: recover genuine sub-180Hz-backed 8th-note bass plucks
    # that were clipped by auto_calibrate_onsets's 1.65 NPS ceiling, while preserving long power bass sustains
    song_dur_b = float(len(y_raw)) / float(max(1, sr))
    if song_dur_b >= 25.0 and len(onset_env) > 0:
        o_max_b = float(np.max(onset_env))
        o_norm_b = (onset_env / o_max_b) if o_max_b > 0 else onset_env
        groove_cands = librosa.onset.onset_detect(
            onset_envelope=o_norm_b,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=max(0.038, float(_calibrated_delta) * 0.68),
            wait=4,
            units="frames",
        )
        import bisect

        merged_b_frames = sorted(int(f) for f in onset_frames)
        n_env_b = len(onset_env)
        active_sub_frac = (
            float(np.mean(rms_sub_180_raw >= rest_gate_180))
            if (len(rms_sub_180_raw) > 0 and rest_gate_180 > 0.0)
            else 1.0
        )
        sparse_bass_song = active_sub_frac < 0.35
        req_sub_groove = max(
            rest_gate_180,
            (0.32 if sparse_bass_song else 0.50) * median_active_sub_180_raw,
        )
        for fb in groove_cands:
            fb_i = int(np.clip(fb, 0, n_env_b - 1))
            ins_idx = bisect.bisect_left(merged_b_frames, fb_i)
            if (ins_idx > 0 and (fb_i - merged_b_frames[ins_idx - 1]) <= 3) or (
                ins_idx < len(merged_b_frames) and (merged_b_frames[ins_idx] - fb_i) <= 3
            ):
                continue
            t_fb = float(librosa.frames_to_time(fb_i, sr=sr, hop_length=HOP_LENGTH))
            if not is_onset_audible(t_fb, sr, mix_rms, mix_floor, rms, stem_floor * (0.80 if sparse_bass_song else 1.0)):
                continue
            s_w0 = max(0, fb_i - 1)
            s_w1 = min(len(rms_sub_180_raw), fb_i + 3)
            loc_s180 = float(np.max(rms_sub_180_raw[s_w0:s_w1])) if len(rms_sub_180_raw) > 0 else 0.0
            if loc_s180 < req_sub_groove:
                continue
            # Require a genuine rhythmic valley (<= 0.65 * prev_peak_sub_180 on fast sub-180Hz RMS) so continuous power bass sustains are never chopped
            sp_r = (
                float(np.max(sub_pluck_valley_ratio[max(0, fb_i - 1) : min(len(sub_pluck_valley_ratio), fb_i + 2)]))
                if len(sub_pluck_valley_ratio) > 0
                else 1.0
            )
            pl_r = (
                float(np.max(pluck_valley_ratio[max(0, fb_i - 1) : min(len(pluck_valley_ratio), fb_i + 2)]))
                if len(pluck_valley_ratio) > 0
                else 1.0
            )
            dt_prev_f = (fb_i - merged_b_frames[ins_idx - 1]) if ins_idx > 0 else 999
            if ins_idx > 0 and len(rms_sub_180_fast) > 0:
                prev_f = merged_b_frames[ins_idx - 1]
                if dt_prev_f <= 26:
                    prev_pk_s180 = float(
                        np.max(rms_sub_180_fast[max(0, prev_f - 1) : min(len(rms_sub_180_fast), prev_f + 3)])
                    )
                    seg_v180 = rms_sub_180_fast[prev_f : min(len(rms_sub_180_fast), fb_i + 1)]
                    val_s180 = float(np.min(seg_v180)) if seg_v180.size > 0 else 0.0
                    med_s180 = float(np.median(seg_v180)) if seg_v180.size > 0 else 0.0
                    if (
                        val_s180 > 0.76 * max(prev_pk_s180, 1e-6)
                        or val_s180 >= 0.84 * max(med_s180, 1e-6)
                    ) and sp_r < 1.32:
                        continue
            allow_swell_rescue = sparse_bass_song and dt_prev_f >= 13 and sp_r >= 1.08 and pl_r >= 1.20
            if (sp_r >= 1.15 and pl_r >= 1.38) or allow_swell_rescue:
                merged_b_frames.insert(ins_idx, fb_i)
        if len(merged_b_frames) > len(onset_frames):
            print(
                f"  [BassGrooveRescue] PART BASS: rescued +{len(merged_b_frames) - len(onset_frames)} "
                f"sub-180Hz-backed 8th-note bass plucks ({len(onset_frames)} -> {len(merged_b_frames)} onsets)",
                flush=True,
            )
            onset_frames = np.array(sorted(set(merged_b_frames)), dtype=np.int64)

    onset_frames, debleed_stats = suppress_bass_kick_and_guitar_bleed(
        onset_frames=onset_frames,
        y_bass_raw=y_raw,
        sr=sr,
        hop_length=HOP_LENGTH,
        y_drums_raw=yd_raw,
        y_guitar_raw=yg_raw,
        kick_ticks=kick_ticks,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        median_active_sub_180_raw=median_active_sub_180_raw,
    )
    if debleed_stats["kick_bleed_dropped"] > 0 or debleed_stats["guitar_bleed_dropped"] > 0:
        print(
            f"  [BassDeBleed] PART BASS: suppressed {debleed_stats['kick_bleed_dropped']} kick-bleed "
            f"and {debleed_stats['guitar_bleed_dropped']} guitar-low-bleed transients",
            flush=True,
        )

    # Upgrade 5.3 (v5.4.4): Low-Pass (<200 Hz) Rising-Edge Foot (20% peak attack slope) Phase-Lock
    aligned_onset_times, phase_lock_stats = align_bass_onsets_to_sub200_rising_edge(
        y_bass_raw=y_raw,
        onset_frames=onset_frames,
        sr=sr,
        hop_length=HOP_LENGTH,
        fine_hop=128,
        cutoff_hz=198.0,
        slope_foot_ratio=0.20,
    )
    if phase_lock_stats["aligned_count"] > 0:
        print(
            f"  [BassPhaseLock] PART BASS: aligned {phase_lock_stats['aligned_count']} sub-200Hz "
            f"rising-edge onsets (mean backshift={phase_lock_stats['mean_backshift_ms']:.1f} ms)",
            flush=True,
        )
    if out_context is not None:
        out_context["cqt_mag"] = cqt_mag
        out_context["midi_min"] = midi_min
        out_context["sr"] = sr

    raw_events: list[dict] = []
    legato_injected: list[dict] = []
    num_frames = cqt_mag.shape[1]

    for idx, f_on in enumerate(onset_frames):
        f_on_i = int(np.clip(f_on, 0, num_frames - 1))
        raw_t_start_sec = float(librosa.frames_to_time(f_on_i, sr=sr, hop_length=HOP_LENGTH))
        t_start_sec = (
            float(aligned_onset_times[idx])
            if idx < len(aligned_onset_times)
            else max(FIRST_GEM_MIN_SEC, raw_t_start_sec - 0.022)
        )

        if not is_onset_audible(raw_t_start_sec, sr, mix_rms, mix_floor, rms, stem_floor):
            continue

        s180_win_end = min(len(rms_sub_180_raw), f_on_i + 3)
        sub_180_val = (
            float(np.max(rms_sub_180_raw[max(0, f_on_i - 1) : s180_win_end]))
            if len(rms_sub_180_raw) > 0
            else 0.0
        )
        if rest_gate_180 > 0.0 and sub_180_val < rest_gate_180:
            continue

        f_next = int(onset_frames[idx + 1]) if idx + 1 < len(onset_frames) else num_frames
        f_next = max(f_on_i + 1, min(f_next, num_frames))

        f_win_end = min(f_on_i + 4, f_next)
        mag_slice = np.mean(cqt_mag[:, f_on_i:f_win_end], axis=1)
        sieved_slice = harmonic_sieve(mag_slice)

        salience = np.zeros(n_fund_bins, dtype=np.float64)
        for b_idx in range(n_fund_bins):
            val_b = float(sieved_slice[b_idx])
            h2_val = float(mag_slice[b_idx + 12]) if (b_idx + 12 < len(mag_slice)) else 0.0
            if val_b > 1e-7 and float(mag_slice[b_idx]) >= 0.14 * h2_val:
                val_b += 0.75 * h2_val
                if b_idx + 19 < len(mag_slice):
                    val_b += 0.30 * float(mag_slice[b_idx + 19])
            salience[b_idx] = val_b

        primary_bin = int(np.argmax(salience))
        # Sub-octave fundamental lock: fold guitar-register / 2nd-harmonic peaks (E2+, bin >= 12)
        # down to the sub-octave bass string (E1..G2, bin 0..15) when sub-octave energy is active
        if primary_bin >= 12 and float(mag_slice[primary_bin - 12]) >= 0.14 * float(mag_slice[primary_bin]):
            primary_bin -= 12
        elif primary_bin >= 15 and n_fund_bins >= 15:
            best_low_b = int(np.argmax(salience[:15]))
            if float(salience[best_low_b]) >= 0.55 * float(salience[primary_bin]):
                primary_bin = best_low_b
        primary_val = float(salience[primary_bin])
        if primary_val <= 1e-8:
            continue

        primary_midi = midi_min + primary_bin
        peak_rms, f_rel = measure_rms_attack_and_release(rms, f_on_i, f_next)
        # Extend f_rel through full sub-180 Hz power bass sustain tail (ignoring 1-frame string-beating dips)
        if song_dur_b >= 25.0 and len(rms_sub_180_raw) > 0 and f_next > f_on_i + 2:
            s180_seg = rms_sub_180_raw[f_on_i : min(len(rms_sub_180_raw), f_next)]
            if s180_seg.size >= 3:
                s180_hold_floor = max(rest_gate_180 * 0.90, 0.22 * sub_180_val)
                f_rel_180 = f_next
                for k_s in range(2, len(s180_seg) - 1):
                    if float(s180_seg[k_s]) < s180_hold_floor and float(s180_seg[k_s + 1]) < s180_hold_floor:
                        f_rel_180 = f_on_i + k_s
                        break
                f_rel = max(f_rel, min(f_next, f_rel_180))
        rel_offset = int(f_rel - f_on_i)
        t_rel_sec = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))

        tick_on_raw = float(np.interp(t_start_sec, beat_times, beat_ticks))
        tick_rel_raw = float(np.interp(t_rel_sec, beat_times, beat_ticks))
        q_tick_on = int(round(tick_on_raw / float(GRID_16TH)) * GRID_16TH)
        raw_dur = max(TAP_GATE_TICKS, int(round(tick_rel_raw - tick_on_raw)))

        plk_r_val = (
            float(np.max(pluck_valley_ratio[max(0, f_on_i - 1) : min(len(pluck_valley_ratio), f_on_i + 2)]))
            if len(pluck_valley_ratio) > 0
            else 1.0
        )
        sub_plk_val = (
            float(np.max(sub_pluck_valley_ratio[max(0, f_on_i - 1) : min(len(sub_pluck_valley_ratio), f_on_i + 2)]))
            if len(sub_pluck_valley_ratio) > 0
            else plk_r_val
        )
        sub_r_val = float(rms[min(f_on_i, len(rms) - 1)]) if len(rms) > 0 else float(peak_rms)

        loc_bpm_ev = 120.0
        if beat_times is not None and len(beat_times) >= 2:
            b_pos = int(np.clip(np.searchsorted(beat_times, t_start_sec, side="right") - 1, 0, len(beat_times) - 2))
            dt_b = float(beat_times[b_pos + 1] - beat_times[b_pos])
            if dt_b > 1e-4:
                loc_bpm_ev = float(np.clip(60.0 / dt_b, 40.0, 300.0))

        raw_events.append(
            {
                "tick": q_tick_on,
                "tick_raw": tick_on_raw,
                "pitches": [int(primary_midi)],
                "raw_dur": raw_dur,
                "rel_offset": rel_offset,
                "strength": primary_val,
                "attack_rms": float(peak_rms),
                "sub_rms": sub_r_val,
                "sub_180_rms": sub_180_val,
                "pluck_ratio": plk_r_val,
                "sub_pluck_ratio": sub_plk_val,
                "is_banjo_or_trill": False,
                "is_trill": False,
                "hopo_threshold_ticks": 160,
                "local_bpm": loc_bpm_ev,
            }
        )

        # Scan sustained Bass windows for genuine >= 2-semitone, >= 180 ms legato shifts (>= 240t clear)
        min_hold_f = max(4, int(np.ceil(0.180 * float(sr) / float(HOP_LENGTH))))
        if (f_next - f_on_i) >= (min_hold_f + 2):
            next_q_tick: int | None = None
            if idx + 1 < len(onset_frames):
                if (idx + 1) < len(aligned_onset_times):
                    next_t_s = float(aligned_onset_times[idx + 1])
                else:
                    next_raw_s = float(librosa.frames_to_time(int(onset_frames[idx + 1]), sr=sr, hop_length=HOP_LENGTH))
                    next_t_s = max(FIRST_GEM_MIN_SEC, next_raw_s - 0.022)
                next_tk_raw = float(np.interp(next_t_s, beat_times, beat_ticks))
                next_q_tick = int(round(next_tk_raw / float(GRID_16TH)) * GRID_16TH)

            legato_notes = detect_legato_bass_pitch_shifts(
                cqt_mag=cqt_mag,
                rms_sub=rms,
                midi_min=midi_min,
                n_fund_bins=n_fund_bins,
                f_start=f_on_i,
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
                pluck_valley_ratio=sub_pluck_valley_ratio,
                rms_sub_180_raw=rms_sub_180_raw,
                median_active_sub_180_raw=median_active_sub_180_raw,
                next_onset_tick=next_q_tick,
            )
            if legato_notes:
                first_leg_t = int(legato_notes[0]["tick"])
                raw_events[-1]["raw_dur"] = max(
                    TAP_GATE_TICKS,
                    min(int(raw_events[-1]["raw_dur"]), (first_leg_t - q_tick_on) - TAP_GATE_TICKS),
                )
                for l_ev in legato_notes:
                    l_ev.pop("_sieved_vec", None)
                legato_injected.extend(legato_notes)

    raw_events.extend(legato_injected)
    if not raw_events:
        return []

    raw_events.sort(key=lambda e: int(e["tick"]))
    # Octave-flip continuity stabilizer: prevent steady bass root pedals from ping-ponging +12 semitones
    for i_oct in range(len(raw_events)):
        p_cur = int(raw_events[i_oct]["pitches"][0])
        if p_cur >= 40:
            p_prev = int(raw_events[i_oct - 1]["pitches"][0]) if i_oct > 0 else p_cur
            p_next = int(raw_events[i_oct + 1]["pitches"][0]) if (i_oct + 1) < len(raw_events) else p_cur
            if (p_cur - 12) == p_prev or (p_cur - 12) == p_next:
                raw_events[i_oct]["pitches"] = [p_cur - 12]

    # Standard rhythm cleanup with zero `is_legato_shift` exemptions
    raw_events = detect_and_tag_trill_sequences(raw_events)
    raw_events = apply_magnetic_grid_gravity(raw_events, is_bass=True, ai_mode=ai_mode)

    thinned_events: list[dict] = []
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
            dt = int(ev["tick"]) - int(prev_ev["tick"])

            is_flat_power_sustain = False
            if (
                song_dur_b >= 25.0
                and len(rms_sub_180_fast) > 0
                and beat_times is not None
                and beat_ticks is not None
                and len(beat_times) >= 2
                and 0 < dt < GRID_4TH
                and len(prev_ev.get("pitches", [])) == 1
                and len(ev.get("pitches", [])) == 1
                and int(prev_ev["pitches"][0]) == int(ev["pitches"][0])
                and float(ev.get("sub_pluck_ratio", 1.0)) < 1.35
            ):
                t0_p = float(np.interp(int(prev_ev["tick"]), beat_ticks, beat_times))
                t1_c = float(np.interp(int(ev["tick"]), beat_ticks, beat_times))
                fp0 = int(np.clip(librosa.time_to_frames(t0_p, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_sub_180_fast) - 1))
                fc1 = int(np.clip(librosa.time_to_frames(t1_c, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_sub_180_fast) - 1))
                if fc1 > fp0 + 1:
                    seg_ps = rms_sub_180_fast[fp0 : min(len(rms_sub_180_fast), fc1 + 1)]
                    min_ps = float(np.min(seg_ps))
                    med_ps = float(np.median(seg_ps))
                    if med_ps >= rest_gate_180 and (min_ps / max(med_ps, 1e-6)) >= 0.72:
                        is_flat_power_sustain = True

            if is_flat_power_sustain or should_merge_bass_same_pitch_sustain(prev_ev, ev, med_sec_per_tick=med_sec_per_tick):
                merged_end = max(
                    int(prev_ev["tick"]) + int(prev_ev["raw_dur"]),
                    int(ev["tick"]) + int(ev["raw_dur"]),
                )
                prev_ev["raw_dur"] = max(TAP_GATE_TICKS, merged_end - int(prev_ev["tick"]))
                continue

            if ai_mode and (int(ev["tick"]) % GRID_8TH == GRID_16TH):
                if float(ev.get("attack_rms", 1.0)) < 1.25 * float(prev_ev.get("attack_rms", 1.0)):
                    if dt == GRID_16TH:
                        merged_end = max(
                            int(prev_ev["tick"]) + int(prev_ev["raw_dur"]),
                            int(ev["tick"]) + int(ev["raw_dur"]),
                        )
                        prev_ev["raw_dur"] = max(TAP_GATE_TICKS, merged_end - int(prev_ev["tick"]))
                        continue
                    else:
                        ev["tick"] = int(round(float(ev["tick_raw"]) / float(GRID_8TH)) * GRID_8TH)
                        dt = int(ev["tick"]) - int(prev_ev["tick"])

            if dt == GRID_16TH:
                consecutive_16ths += 1
                if consecutive_16ths >= 2 and float(ev.get("attack_rms", 1.0)) < 0.6 * float(prev_ev.get("attack_rms", 1.0)):
                    consecutive_16ths = 0
                    continue
            else:
                consecutive_16ths = 0
            thinned_events.append(ev)
    raw_events = thinned_events

    by_tick: dict[int, dict] = {}
    for ev in raw_events:
        t = int(ev["tick"])
        if t not in by_tick:
            by_tick[t] = ev
        else:
            prev_ev = by_tick[t]
            if float(ev.get("strength", 0.0)) > float(prev_ev.get("strength", 0.0)):
                ev["raw_dur"] = max(int(ev["raw_dur"]), int(prev_ev["raw_dur"]))
                ev["rel_offset"] = max(int(ev.get("rel_offset", 1)), int(prev_ev.get("rel_offset", 1)))
                ev["attack_rms"] = max(float(ev["attack_rms"]), float(prev_ev["attack_rms"]))
                by_tick[t] = ev

    min_fg_b = (
        int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
        if len(beat_times) >= 2 and float(beat_times[-1]) > HARD_MIN_FIRST_GEM_SEC
        else 0
    )
    max_tk_b = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    deduped_events = [
        by_tick[t]
        for t in sorted(by_tick.keys())
        if t >= min_fg_b and (max_tk_b <= 0 or t < max_tk_b)
    ]
    deduped_events = resolve_isolated_16th_pairs(deduped_events, min_first_gem_tick=min_fg_b)

    deduped_events, bass_pulse_stats = apply_bass_pocket_and_crescendo_subdivision(
        deduped_events,
        rms_sub=rms,
        pluck_valley_ratio=pluck_valley_ratio,
        cqt_mag=cqt_mag,
        midi_min=midi_min,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        ticks_per_beat=TICKS_PER_BEAT,
        rms_sub_180_raw=rms_sub_180_fast,
        sub_pluck_valley_ratio=sub_pluck_valley_ratio,
        median_active_sub_180_raw=median_active_sub_180_raw,
        repluck_ratio_thresh=float(b_dial_params["repluck_ratio_thresh"]),
    )
    if any(bass_pulse_stats.values()):
        print(
            f"  [BassPulse] PART BASS: +{bass_pulse_stats['pocket_replucks']} pocket re-plucks, "
            f"+0 plateau/climax pulses, 0 harmonic overtone (+7/+12) steps",
            flush=True,
        )

    # Collapse any remaining 2-note or >=3-note <=120-tick rapid flurries lacking strong <180 Hz re-plucking
    deduped_events = collapse_bass_16th_flurries(
        deduped_events,
        median_active_sub_rms=median_active_sub_180_raw,
        min_reattack_ratio=float(b_dial_params["flurry_reattack_ratio"]),
        sub_rms_ratio=float(b_dial_params["flurry_sub_rms_ratio"]),
    )
    deduped_events = enforce_riff_consistency(
        deduped_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role="bass"
    )
    if (
        song_dur_b >= 25.0
        and len(rms_sub_180_raw) > 0
        and beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
    ):
        for idx_tb, ev_tb in enumerate(deduped_events):
            t_cur_tb = int(ev_tb["tick"])
            dt_nxt_tb = (
                int(deduped_events[idx_tb + 1]["tick"]) - t_cur_tb
                if (idx_tb + 1 < len(deduped_events))
                else max(int(ev_tb.get("raw_dur", GRID_4TH)), GRID_HALF)
            )
            if dt_nxt_tb >= GRID_4TH:
                t0_tb = float(np.interp(t_cur_tb, beat_ticks, beat_times))
                t1_tb = float(np.interp(t_cur_tb + dt_nxt_tb, beat_ticks, beat_times))
                f0_tb = int(np.clip(librosa.time_to_frames(t0_tb, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_sub_180_raw) - 1))
                f1_tb = int(np.clip(librosa.time_to_frames(t1_tb, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_sub_180_raw) - 1))
                if f1_tb > f0_tb + 2:
                    seg_tb = rms_sub_180_raw[f0_tb : min(len(rms_sub_180_raw), f1_tb + 1)]
                    pk_tb = float(np.max(seg_tb[: min(4, len(seg_tb))]))
                    hold_fl = max(rest_gate_180 * 0.85, 0.20 * pk_tb)
                    f_end_tb = f1_tb
                    for k_tb in range(2, len(seg_tb) - 1):
                        if float(seg_tb[k_tb]) < hold_fl and float(seg_tb[k_tb + 1]) < hold_fl:
                            f_end_tb = f0_tb + k_tb
                            break
                    held_frac = float(f_end_tb - f0_tb) / float(max(1, f1_tb - f0_tb))
                    gap_tb = get_guitar_sustain_gap_ticks(float(ev_tb.get("local_bpm", 120.0)), "Expert", "bass")
                    if held_frac >= 0.72 or (f1_tb - f_end_tb) <= 2:
                        ev_tb["raw_dur"] = max(int(ev_tb.get("raw_dur", TAP_GATE_TICKS)), dt_nxt_tb - gap_tb)
                    else:
                        t_end_tb = float(librosa.frames_to_time(f_end_tb, sr=sr, hop_length=HOP_LENGTH))
                        tk_end_tb = int(round(float(np.interp(t_end_tb, beat_times, beat_ticks)) - float(t_cur_tb)))
                        tail_seg = rms_sub_180_raw[f_end_tb:f1_tb]
                        if len(tail_seg) >= 4 and float(np.median(tail_seg)) < rest_gate_180:
                            ev_tb["raw_dur"] = min(
                                int(ev_tb.get("raw_dur", TAP_GATE_TICKS)),
                                max(TAP_GATE_TICKS, min(dt_nxt_tb - gap_tb, tk_end_tb)),
                            )
                        else:
                            ev_tb["raw_dur"] = max(int(ev_tb.get("raw_dur", TAP_GATE_TICKS)), min(dt_nxt_tb - gap_tb, tk_end_tb))
    for ev_tb in deduped_events:
        ev_tb["is_true_bass"] = True
    return deduped_events


def select_bass_2note_chord_shape(root_lane: int, pitches: list[int]) -> list[int]:
    """
    Map a 2-note Expert PART BASS double-stop onto a comfortable 2-note fret shape:
      - Close/4th intervals (`ds <= 5` semitones): `[0,1]`, `[1,2]`, `[2,3]`, `[3,4]`
      - Power-chord 5th / octave (`ds >= 6` semitones): `[0,2]`, `[1,3]`, `[2,4]`
    """
    uniq_p = sorted(set(int(p) for p in pitches))
    s_clamped = int(np.clip(root_lane, 0, 4))
    if len(uniq_p) < 2:
        return [s_clamped]
    ds = int(uniq_p[-1]) - int(uniq_p[0])
    if ds <= 5:
        r = int(np.clip(s_clamped, 0, 3))
        return [r, r + 1]
    r = int(np.clip(s_clamped, 0, 2))
    return [r, r + 2]


def enrich_bass_long_sustain_chords(
    events: list[dict],
    cqt_mag: np.ndarray | None = None,
    midi_min: int = 28,
    sr: int = CQT_SR,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
    rhythm_split: bool = False,
    cooldown_bars: int | None = None,
    max_chord_share: float | None = None,
    bass_dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> tuple[list[dict], dict]:
    """
    Upgrade 3 (v5.4.4): Long-Sustain Double-Stop Enricher for Expert `PART BASS`
    (automatically stripped back to single notes on Hard, Medium, and Easy by `difficulty_reducer.py`).
      - Eligibility Gate:
        * Standard mode: sustain duration `>= 1.5 beats` (`720` ticks) AND clearance to next note
          `>= 0.5 beats` (`240` ticks; never inside 8th/16th runs).
        * `rhythm_split` mode: also permits `>= 1.0 beat` (`480` ticks) chord strums on accented beats.
      - Harmonic / Downbeat Trigger:
        a) CQT spectrum exhibits a secondary harmonic peak at `+7` (5th), `+5` (4th), or `+12` (octave)
           with `>= 35%` of fundamental magnitude, OR
        b) Lands on Beat 1 or Beat 3 (`tick % (2 * ticks_per_beat) == 0`) with
           `local_rms >= 0.65 * median_active_rms`.
      - Cooldown & Cap:
        * Minimum 2-bar (`3840`-tick) cooldown between sustain chords.
        * Capped at `<= 25%` (`max_chord_share`) of eligible long sustains.
    """
    if not events:
        return [], {"eligible_sustains": 0, "upgraded_chords": 0, "max_allowed": 0}

    ordered = [
        dict(ev, pitches=list(ev.get("pitches", [40])))
        for ev in sorted(events, key=lambda e: int(e["tick"]))
    ]
    rms_vals = [
        float(ev.get("attack_rms", ev.get("sub_rms", 0.0)))
        for ev in ordered
        if float(ev.get("attack_rms", ev.get("sub_rms", 0.0))) > 1e-6
    ]
    median_active_rms = float(np.median(rms_vals)) if rms_vals else 0.0

    b_dial_params = resolve_instrument_dial_params("BASS", bass_dial)
    eff_cooldown_bars = int(b_dial_params["chord_cooldown_bars"]) if cooldown_bars is None else int(cooldown_bars)
    eff_max_chord_share = float(b_dial_params["max_chord_share"]) if max_chord_share is None else float(max_chord_share)

    min_std_hold = int(round(1.5 * float(ticks_per_beat)))  # 720 ticks
    min_split_hold = int(round(1.0 * float(ticks_per_beat)))  # 480 ticks
    min_clearance = int(round(0.5 * float(ticks_per_beat)))  # 240 ticks
    bar_ticks = 4 * int(ticks_per_beat)
    cooldown_ticks = max(bar_ticks, int(eff_cooldown_bars) * bar_ticks)

    has_beat_map = (
        cqt_mag is not None
        and cqt_mag.ndim == 2
        and cqt_mag.shape[1] > 0
        and beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
        and len(beat_ticks) == len(beat_times)
    )

    eligible_indices: list[int] = []
    candidate_records: list[tuple[float, int, int, bool]] = []  # (score, idx, sec_pitch, is_split_strum)

    for idx, ev in enumerate(ordered):
        if bool(ev.get("is_guitar_crossover", False)):
            continue
        t_cur = int(ev["tick"])
        raw_dur = int(ev.get("raw_dur", TAP_GATE_TICKS))
        t_prev = int(ordered[idx - 1]["tick"]) if idx > 0 else None
        t_next = int(ordered[idx + 1]["tick"]) if (idx + 1 < len(ordered)) else None

        # Never trigger inside fast 16th-note runs
        if t_prev is not None and (t_cur - t_prev) < GRID_8TH:
            continue

        is_accented_beat = (t_cur % int(ticks_per_beat)) == 0
        req_hold = min_split_hold if (rhythm_split and is_accented_beat) else min_std_hold
        if raw_dur < req_hold:
            continue

        if t_next is not None:
            # Must support >= req_hold sustain PLUS >= 0.5 beat (240t) clearance before next note
            if (t_next - t_cur) < (req_hold + min_clearance):
                continue
            # If raw_dur ended early on its own, verify explicit post-sustain clearance >= 0.5 beats
            if raw_dur < (t_next - t_cur) and ((t_next - (t_cur + raw_dur)) < min_clearance):
                # Still eligible only if clamping raw_dur to (t_next - t_cur - min_clearance) >= req_hold
                if (t_next - t_cur - min_clearance) < req_hold:
                    continue

        eligible_indices.append(idx)

        p_base = sorted(set(int(p) for p in ev.get("pitches", [40])))
        p0 = int(p_base[0])
        loc_rms = float(ev.get("attack_rms", ev.get("sub_rms", 0.0)))

        # Check (a): Secondary CQT harmonic peak at +7, +5, or +12 with >= 35% of fundamental magnitude
        harm_interval = 0
        harm_ratio = float(ev.get("secondary_harmonic_ratio", 0.0))
        if len(p_base) >= 2 and (p_base[1] - p0) >= 3:
            harm_interval = int(p_base[1] - p0)
            harm_ratio = max(harm_ratio, 0.45)
        elif harm_ratio >= 0.35:
            harm_interval = int(ev.get("secondary_harmonic_interval", 7))
        elif has_beat_map:
            t_sec = float(np.interp(t_cur, beat_ticks, beat_times))
            f0 = int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH), 0, cqt_mag.shape[1] - 1))
            f1 = min(cqt_mag.shape[1], f0 + 6)
            col_raw = np.mean(cqt_mag[:, f0:f1], axis=1)
            col = harmonic_sieve(col_raw)
            b0 = int(p0 - int(midi_min))
            if 0 <= b0 < len(col):
                f_mag = float(col[b0])
                if f_mag > 1e-7:
                    best_r = 0.0
                    best_iv = 0
                    # Check genuine double-stop intervals (+7 fifth, +5 fourth, +12 octave) on sieved spectrum
                    # so natural 2nd harmonics (+12) of single bass strings never saturate the double-stop cap.
                    for iv in (7, 5, 12):
                        if (b0 + iv) < len(col):
                            req_iv_r = 0.45 if iv == 12 else 0.35
                            r_iv = float(col[b0 + iv]) / f_mag
                            if r_iv >= req_iv_r and r_iv > best_r:
                                best_r = r_iv
                                best_iv = iv
                    if best_iv > 0:
                        harm_interval = best_iv
                        harm_ratio = best_r

        # Check (b): Primary measure downbeat (Beat 1 or Beat 3) in medium/high-energy section.
        # Restricted strictly to `rhythm_split=True` (dual-guitar acoustic duo mode); standard monophonic
        # bass stems (`rhythm_split=False`) ONLY upgrade to 2-note double-stops when `harm_interval > 0`.
        in_bar_tick = t_cur % bar_ticks
        is_beat_1_or_3 = in_bar_tick in (0, 2 * int(ticks_per_beat))
        energy_ok = (median_active_rms <= 0.0) or (loc_rms >= 0.65 * median_active_rms)
        downbeat_trig = bool(rhythm_split and is_beat_1_or_3 and energy_ok)

        if harm_interval > 0 or downbeat_trig:
            chosen_iv = harm_interval if harm_interval > 0 else 7
            is_beat_1 = (in_bar_tick == 0)
            score = (
                (2.0 if harm_interval > 0 else 1.0)
                * (1.30 if is_beat_1 else 1.05)
                * max(loc_rms, 1e-4)
                * (1.0 + min(1.0, harm_ratio))
            )
            is_split_only = bool(rhythm_split and raw_dur < min_std_hold)
            candidate_records.append((score, idx, p0 + chosen_iv, is_split_only))
        else:
            # Ensure non-triggered events stay single-note
            ev["pitches"] = [p0]

    n_eligible = len(eligible_indices)
    max_chords = int(np.floor(float(eff_max_chord_share) * float(n_eligible)))
    if max_chords <= 0 or not candidate_records:
        for idx_e in eligible_indices:
            ordered[idx_e]["pitches"] = [int(min(ordered[idx_e].get("pitches", [40])))]
        return ordered, {"eligible_sustains": n_eligible, "upgraded_chords": 0, "max_allowed": max_chords}

    # Greedily select highest-scoring musical accents subject to >= 2-bar cooldown and <= 25% cap
    ranked_cands = sorted(candidate_records, key=lambda r: (-r[0], int(ordered[r[1]]["tick"])))
    chosen_indices: dict[int, tuple[int, bool]] = {}
    chosen_ticks: list[int] = []

    for _sc, idx_c, sec_p, is_split_only in ranked_cands:
        if len(chosen_indices) >= max_chords:
            break
        t_c = int(ordered[idx_c]["tick"])
        if any(abs(t_c - prev_ct) < cooldown_ticks for prev_ct in chosen_ticks):
            continue
        chosen_indices[idx_c] = (sec_p, is_split_only)
        chosen_ticks.append(t_c)

    for idx_e in eligible_indices:
        ev_e = ordered[idx_e]
        p0_e = int(min(ev_e.get("pitches", [40])))
        if idx_e in chosen_indices:
            sec_p_e, is_split_only = chosen_indices[idx_e]
            ev_e["pitches"] = sorted({p0_e, int(sec_p_e)})
            ev_e["is_sustain_chord"] = True
            ev_e["is_rhythm_split_chord"] = bool(is_split_only)
            if idx_e + 1 < len(ordered):
                t_nxt = int(ordered[idx_e + 1]["tick"])
                t_c = int(ev_e["tick"])
                ev_e["raw_dur"] = max(
                    min_split_hold if is_split_only else min_std_hold,
                    min(int(ev_e["raw_dur"]), (t_nxt - t_c) - min_clearance),
                )
        else:
            ev_e["pitches"] = [p0_e]

    return ordered, {
        "eligible_sustains": n_eligible,
        "upgraded_chords": len(chosen_indices),
        "max_allowed": max_chords,
    }


def _rescue_rhythm_split_sustain_strums(
    onset_frames: np.ndarray,
    oenv_hi: np.ndarray,
    rms_poly: np.ndarray,
    rms_raw_poly: np.ndarray,
    raw_poly_rest_floor: float,
    sieved_mat: np.ndarray,
    rolling_med_bins: np.ndarray,
    mix_rms: np.ndarray | None = None,
    mix_floor: float = 0.0,
    stem_floor: float = 0.0,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Recover sustain-embedded acoustic strums and upper-voice pitch changes inside >= 320 ms gaps
    during Dual-Guitar Rhythm Split transcription while leaving steady single-pitch holds untouched.
    """
    empty_stats = {"rescued_onsets": 0, "rescued_spans": 0}
    n_cqt = int(sieved_mat.shape[1]) if sieved_mat.ndim >= 2 else 0
    if len(onset_frames) < 2 or len(oenv_hi) < 16 or n_cqt < 16:
        return onset_frames, empty_stats

    oenv_pos = oenv_hi[oenv_hi > 1e-6]
    p95_oenv = float(np.percentile(oenv_pos, 95)) if oenv_pos.size > 0 else 0.0
    oenv_max = float(np.max(oenv_hi))
    if p95_oenv <= 1e-6 or oenv_max <= 1e-6:
        return onset_frames, empty_stats
    oenv_norm = oenv_hi / oenv_max

    min_gap_frames = max(12, int(round(0.32 * float(sr) / float(hop_length))))
    wait_frames = max(3, int(round(0.14 * float(sr) / float(hop_length))))
    sorted_onsets = sorted({int(np.clip(f, 0, n_cqt - 1)) for f in onset_frames})
    act_rms = rms_poly[rms_poly > max(float(stem_floor), 1e-4)] if len(rms_poly) > 0 else np.array([], dtype=np.float64)
    med_act_rms = float(np.median(act_rms)) if act_rms.size > 0 else 0.0
    min_rescue_rms = max(float(stem_floor) * 1.15, 0.32 * med_act_rms)

    def _upper_sv(frame_a: int, frame_b: int, split_bin: int) -> np.ndarray:
        sv = np.mean(sieved_mat[:, frame_a:frame_b], axis=1).copy()
        if split_bin > 0:
            sv[:split_bin] *= 0.12
        return sv

    added_frames: list[int] = []
    rescued_spans = 0
    n_rms = len(rms_poly)

    for idx in range(len(sorted_onsets) - 1):
        f_a = sorted_onsets[idx]
        f_b = sorted_onsets[idx + 1]
        if (f_b - f_a) < min_gap_frames:
            continue

        split_a = int(rolling_med_bins[min(f_a, len(rolling_med_bins) - 1)])
        sv_anchor = _upper_sv(f_a, min(f_b, f_a + 4), split_a)
        b_cur = int(np.argmax(sv_anchor))
        last_f = f_a

        seg_env = oenv_norm[f_a:f_b]
        if len(seg_env) < 10:
            continue
        pks = librosa.onset.onset_detect(
            onset_envelope=seg_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=0.055,
            wait=wait_frames,
            units="frames",
        )
        span_added = 0
        for rel_f in pks:
            f_cand = f_a + int(rel_f)
            if f_cand < (last_f + 5) or f_cand > (f_b - 4):
                continue
            if f_cand < len(rms_raw_poly) and float(rms_raw_poly[f_cand]) < raw_poly_rest_floor:
                continue
            t_cand = float(librosa.frames_to_time(f_cand, sr=sr, hop_length=hop_length))
            if t_cand < FIRST_GEM_MIN_SEC:
                continue
            if not is_onset_audible(t_cand, sr, mix_rms, mix_floor, rms_poly, stem_floor * 0.85):
                continue
            if n_rms > 0 and float(rms_poly[min(f_cand, n_rms - 1)]) < min_rescue_rms:
                continue

            split_c = int(rolling_med_bins[min(f_cand, len(rolling_med_bins) - 1)])
            sv_cur = _upper_sv(f_cand, min(n_cqt, f_cand + 3), split_c)
            sv_pre = _upper_sv(max(0, f_cand - 3), max(1, f_cand), split_c)
            fr = harmonic_sieve(np.maximum(sv_cur - 0.72 * sv_pre, 0.0))
            if len(fr) == 0:
                continue
            b_new = int(np.argmax(fr))
            max_sv_cur = float(np.max(sv_cur))
            pitch_diff = abs(b_new - b_cur)

            has_pitch_shift = (
                pitch_diff >= 2
                and not (pitch_diff == 12 and float(sv_cur[b_new]) < 1.35 * max(float(sv_cur[b_cur]), 1e-8))
                and float(sv_cur[b_new]) >= 1.28 * float(sv_pre[b_new])
                and max_sv_cur > 1e-8
                and float(fr[b_new]) >= 0.38 * max_sv_cur
            )
            has_acoustic_restrum = False
            if n_rms > 0 and float(oenv_hi[min(f_cand, len(oenv_hi) - 1)]) >= 0.38 * p95_oenv:
                pre_lo = float(np.min(rms_poly[max(0, f_cand - 2) : min(n_rms, f_cand + 1)]))
                post_hi = float(np.max(rms_poly[min(f_cand, n_rms - 1) : min(n_rms, f_cand + 3)]))
                if post_hi >= 1.18 * max(pre_lo, 1e-8):
                    has_acoustic_restrum = True

            if not (has_pitch_shift or has_acoustic_restrum):
                continue

            added_frames.append(f_cand)
            if has_pitch_shift:
                b_cur = b_new
            last_f = f_cand
            span_added += 1
        if span_added > 0:
            rescued_spans += 1

    if not added_frames:
        return onset_frames, empty_stats
    merged = np.array(sorted(set(sorted_onsets + added_frames)), dtype=np.int64)
    return merged, {"rescued_onsets": len(added_frames), "rescued_spans": rescued_spans}


def extract_dual_guitar_rhythm_split(
    guitar_wav: str | None = None,
    other_wav: str | None = None,
    drums_wav: str | None = None,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    y_guitar: np.ndarray | None = None,
    y_other: np.ndarray | None = None,
    y_drums: np.ndarray | None = None,
    sr: int = CQT_SR,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    intensity: str = "standard",
    reclaim_drums_transients: bool = True,
    guitar_dial: int = DEFAULT_INSTRUMENT_DIAL,
    bass_dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> tuple[list[dict], list[dict], np.ndarray, dict]:
    """
    Upgrade 2 (v5.4.4): Dual-Guitar Voice Split for Drumless/Bassless Acoustic Duos (`bass_mode == "rhythm_split"`).
      - Constructs a polyphonic guitar CQT (`MIDI 36..88`, `C2..E6`) from `guitar.wav + other.wav`
        plus reclaimed high-frequency pick/body transients from `drums.wav` when `drums == False`.
      - Splits the polyphonic CQT frame-by-frame at the local rolling median pitch (`~2.0s` window):
        * Upper Voice (`PART GUITAR`): tracks upper melody, lead fills, and top chord voicings.
        * Lower Voice (`PART BASS`): tracks lower root notes, alternating thumb bass notes, and
          rhythmic lower-string strums so 2-player Guitar + Bass co-op has two distinct guitar parts.
    """
    midi_min = 36  # C2 (~65.4 Hz)
    midi_max = 88  # E6 (~1318.5 Hz)
    n_bins = midi_max - midi_min + 1

    yg: np.ndarray | None = None
    if y_guitar is not None:
        yg = np.asarray(y_guitar, dtype=np.float32).copy()
    elif guitar_wav and os.path.exists(guitar_wav):
        yg, _ = librosa.load(guitar_wav, sr=sr, mono=True)
    if yg is None or yg.size < 512:
        empty_cqt = np.zeros((n_bins, 1), dtype=np.float32)
        return [], [], empty_cqt, {"upper_events": 0, "lower_events": 0, "median_split_midi": 55.0}
    if yg.ndim == 2:
        yg = 0.5 * (yg[0] + yg[1]) if yg.shape[0] <= 4 else np.mean(yg, axis=1)

    from guitar_charter import has_raw_deformer_granular_stems

    _ref_dir_rs = next(
        (
            os.path.dirname(os.path.abspath(p))
            for p in (other_wav, guitar_wav)
            if p
        ),
        None,
    )
    has_deformer_granular = has_raw_deformer_granular_stems(_ref_dir_rs)
    yo: np.ndarray | None = None
    if not has_deformer_granular:
        if y_other is not None:
            yo = np.asarray(y_other, dtype=np.float32)
        elif other_wav and os.path.exists(other_wav):
            try:
                yo, _ = librosa.load(other_wav, sr=sr, mono=True)
            except Exception:
                yo = None
    yg_raw_rms = float(np.sqrt(np.mean(yg ** 2))) if yg.size > 0 else 0.0
    yo_raw_rms = float(np.sqrt(np.mean(yo ** 2))) if (yo is not None and yo.size > 0) else 0.0
    other_dominates = bool(yg_raw_rms < 0.005 and yo_raw_rms >= 4.0 * max(yg_raw_rms, 1e-6))
    if yo is not None and yo.size >= 512:
        if yo.ndim == 2:
            yo = 0.5 * (yo[0] + yo[1]) if yo.shape[0] <= 4 else np.mean(yo, axis=1)
        min_go = min(len(yg), len(yo))
        yg[:min_go] = yg[:min_go] + 0.70 * highpass_filter(yo[:min_go], sr, 72.0)

    if float(np.max(np.abs(yg))) <= 1e-7:
        empty_cqt = np.zeros((n_bins, 1), dtype=np.float32)
        return [], [], empty_cqt, {"upper_events": 0, "lower_events": 0, "median_split_midi": 55.0}

    y_poly_unnorm = highpass_filter(yg, sr, 68.0)
    rms_raw_poly = librosa.feature.rms(y=y_poly_unnorm, hop_length=HOP_LENGTH)[0]
    nz_raw_poly = rms_raw_poly[rms_raw_poly > 1e-4]
    raw_poly_rest_floor = max(
        0.0025,
        (0.10 * float(np.median(nz_raw_poly))) if nz_raw_poly.size > 0 else 0.0025,
    )

    y_poly = librosa.util.normalize(y_poly_unnorm)
    y_low_band = librosa.util.normalize(bandpass_filter(yg, sr, 68.0, 340.0)) if float(np.max(np.abs(yg))) > 1e-6 else y_poly
    y_hi_band = librosa.util.normalize(highpass_filter(yg, sr, 240.0)) if float(np.max(np.abs(yg))) > 1e-6 else y_poly

    cqt_mag = np.abs(
        librosa.cqt(
            y=y_poly,
            sr=sr,
            hop_length=HOP_LENGTH,
            fmin=float(librosa.midi_to_hz(midi_min)),
            n_bins=n_bins,
            bins_per_octave=BINS_PER_OCTAVE,
        )
    )
    num_frames = cqt_mag.shape[1]
    if num_frames == 0:
        return [], [], cqt_mag, {"upper_events": 0, "lower_events": 0, "median_split_midi": 55.0}

    rms_poly = librosa.feature.rms(y=y_poly, hop_length=HOP_LENGTH)[0]
    rms_low = librosa.feature.rms(y=y_low_band, hop_length=HOP_LENGTH)[0]
    oenv_hi = librosa.onset.onset_strength(y=y_hi_band, sr=sr, hop_length=HOP_LENGTH)
    oenv_lo = librosa.onset.onset_strength(y=y_low_band, sr=sr, hop_length=HOP_LENGTH)

    # Reclaim high-frequency pick/body transients from drums.wav when drums == False
    if reclaim_drums_transients:
        yd: np.ndarray | None = None
        if y_drums is not None:
            yd = np.asarray(y_drums, dtype=np.float32)
        elif drums_wav and os.path.exists(drums_wav):
            try:
                yd, _ = librosa.load(drums_wav, sr=sr, mono=True)
            except Exception:
                yd = None
        if yd is not None and yd.size > 512:
            if yd.ndim == 2:
                yd = 0.5 * (yd[0] + yd[1]) if yd.shape[0] <= 4 else np.mean(yd, axis=1)
            yd_hp = highpass_filter(yd[: len(y_poly)], sr, 800.0)
            if float(np.max(np.abs(yd_hp))) > 1e-5:
                d_oenv = librosa.onset.onset_strength(
                    y=librosa.util.normalize(yd_hp), sr=sr, hop_length=HOP_LENGTH
                )
                nd = min(len(oenv_hi), len(d_oenv))
                hi_p90 = float(np.percentile(oenv_hi[oenv_hi > 0], 90)) if np.any(oenv_hi > 0) else 1.0
                d_p90 = float(np.percentile(d_oenv[d_oenv > 0], 90)) if np.any(d_oenv > 0) else 1.0
                pick_boost = 0.28 * (hi_p90 / max(d_p90, 1e-6)) * d_oenv[:nd]
                oenv_hi[:nd] += pick_boost

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)

    # Compute sieved CQT matrix and frame-by-frame ~2.0s rolling energy-weighted median pitch bin
    sieved_mat = np.zeros_like(cqt_mag, dtype=np.float64)
    inst_med_bin = np.full(num_frames, 19.0, dtype=np.float64)  # default G3 (MIDI 55)
    bin_idx_arr = np.arange(n_bins, dtype=np.float64)
    frame_tot_e = np.zeros(num_frames, dtype=np.float64)

    for f_i in range(num_frames):
        sv = harmonic_sieve(cqt_mag[:, f_i])
        if n_bins > 24:
            sv[24:] = np.where(
                cqt_mag[24:, f_i] <= 0.50 * cqt_mag[:-24, f_i],
                0.0,
                np.maximum(sv[24:] - 0.25 * cqt_mag[:-24, f_i], 0.0),
            )
        sieved_mat[:, f_i] = sv
        tot = float(np.sum(sv))
        frame_tot_e[f_i] = tot
        if tot > 1e-6:
            csum = np.cumsum(sv)
            m_b = int(np.searchsorted(csum, 0.50 * tot))
            inst_med_bin[f_i] = float(np.clip(m_b, 8, 36))

    win_half = max(8, int(round(1.0 * float(sr) / float(HOP_LENGTH))))  # +/- 1.0s = 2.0s rolling window
    rolling_med_bins = np.zeros(num_frames, dtype=np.int32)
    act_e_floor = (
        0.12 * float(np.percentile(frame_tot_e[frame_tot_e > 1e-6], 75))
        if np.any(frame_tot_e > 1e-6)
        else 1e-6
    )
    global_med_bin = (
        float(np.median(inst_med_bin[frame_tot_e >= act_e_floor]))
        if np.any(frame_tot_e >= act_e_floor)
        else 19.0
    )
    for f_i in range(num_frames):
        w0 = max(0, f_i - win_half)
        w1 = min(num_frames, f_i + win_half + 1)
        seg_e = frame_tot_e[w0:w1]
        seg_m = inst_med_bin[w0:w1]
        act = seg_e >= act_e_floor
        if np.any(act):
            med_val = float(np.median(seg_m[act]))
        else:
            med_val = global_med_bin
        rolling_med_bins[f_i] = int(np.clip(round(med_val), 8, 36))

    if beat_times is None or beat_ticks is None or len(beat_times) < 2:
        total_dur_s = float(librosa.frames_to_time(num_frames, sr=sr, hop_length=HOP_LENGTH))
        n_b = max(4, int(np.ceil(total_dur_s / 0.5)) + 2)
        beat_times = np.arange(n_b, dtype=np.float64) * 0.5
        beat_ticks = np.arange(n_b, dtype=np.int64) * TICKS_PER_BEAT

    g_dial_clamped = clamp_instrument_dial(guitar_dial)
    b_dial_clamped = clamp_instrument_dial(bass_dial)
    g_split_params = resolve_instrument_dial_params("GUITAR", g_dial_clamped)
    split_cqt_chord_thresh = float(g_split_params["cqt_chord_thresh"])

    def _local_norm_flux(env: np.ndarray) -> np.ndarray:
        arr_e = np.asarray(env, dtype=np.float64)
        n_e = len(arr_e)
        if n_e < 16:
            return arr_e
        n_r = len(rms_raw_poly)
        if n_r >= n_e:
            act_rms = rms_raw_poly[:n_e] >= raw_poly_rest_floor
        else:
            act_rms = np.ones(n_e, dtype=bool)
        act_vals = arr_e[act_rms]
        if act_vals.size < 8 or float(np.max(act_vals)) <= 1e-7:
            return arr_e
        global_p95 = max(float(np.percentile(act_vals, 95)), 1e-6)
        half_w = max(8, int(round(4.0 * float(sr) / float(HOP_LENGTH))))  # ~8.0s sliding window
        stride = max(1, half_w // 8)
        centers = np.arange(0, n_e, stride, dtype=np.int64)
        if centers[-1] != n_e - 1:
            centers = np.append(centers, n_e - 1)
        p95_vals = np.empty(len(centers), dtype=np.float64)
        for ci, c in enumerate(centers):
            w0 = max(0, int(c) - half_w)
            w1 = min(n_e, int(c) + half_w + 1)
            seg = arr_e[w0:w1]
            seg_act = act_rms[w0:w1]
            if int(np.count_nonzero(seg_act)) >= 12:
                p95_vals[ci] = float(np.percentile(seg[seg_act], 95))
            else:
                p95_vals[ci] = global_p95
        local_p95 = np.maximum(
            np.interp(np.arange(n_e, dtype=np.float64), centers.astype(np.float64), p95_vals),
            max(0.35 * global_p95, 1e-6),
        )
        local_norm = np.where(act_rms, arr_e / local_p95, 0.0)
        global_norm = np.where(act_rms, arr_e / global_p95, 0.0)
        return (0.55 * local_norm + 0.45 * global_norm) * global_p95

    if other_dominates:
        oenv_hi = _local_norm_flux(oenv_hi)
        oenv_lo = _local_norm_flux(oenv_lo)

    upper_frames, _, up_prof = auto_calibrate_onsets(
        onset_env=oenv_hi,
        sr=sr,
        hop_length=HOP_LENGTH,
        beat_times=beat_times,
        role="guitar",
        intensity=intensity,
        wait=2,
        rms=rms_poly,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
        dial=g_dial_clamped,
    )
    up_floor = float(up_prof["stem_floor"])
    upper_frames, split_rescue_stats = _rescue_rhythm_split_sustain_strums(
        onset_frames=upper_frames,
        oenv_hi=oenv_hi,
        rms_poly=rms_poly,
        rms_raw_poly=rms_raw_poly,
        raw_poly_rest_floor=raw_poly_rest_floor,
        sieved_mat=sieved_mat,
        rolling_med_bins=rolling_med_bins,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
        stem_floor=up_floor,
        sr=sr,
        hop_length=HOP_LENGTH,
    )
    if split_rescue_stats["rescued_onsets"] > 0:
        print(
            f"  [RhythmSplitRescue] PART GUITAR: rescued +{split_rescue_stats['rescued_onsets']} "
            f"sustain-embedded strum/pitch onsets across {split_rescue_stats['rescued_spans']} span(s)",
            flush=True,
        )
    gtr_target_nps = float(len(upper_frames)) / max(1.0, float(up_prof.get("active_duration_sec", 30.0)))

    n_lo_env = min(len(oenv_lo), len(oenv_hi))
    blended_lo_oenv = 0.68 * oenv_lo[:n_lo_env] + 0.32 * oenv_hi[:n_lo_env]
    lower_frames, _, lo_prof = auto_calibrate_onsets(
        onset_env=blended_lo_oenv,
        sr=sr,
        hop_length=HOP_LENGTH,
        beat_times=beat_times,
        role="bass",
        intensity=intensity,
        wait=3,
        rms=rms_low,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
        guitar_target_nps=max(2.0, gtr_target_nps),
        dial=b_dial_clamped,
    )
    lo_floor = float(lo_prof["stem_floor"])

    # Lower-Voice Bass-Walk Rescue: catch smooth/unplucked walking bass steps inside >= 0.35s sustain gaps
    if len(lower_frames) >= 2 and sieved_mat.shape[1] >= 16:
        walk_span_edges = sorted({int(np.clip(f, 0, num_frames - 1)) for f in lower_frames} | {num_frames - 1})
        rescued_walks: list[int] = []
        max_walk_add = max(8, int(0.65 * len(lower_frames)))
        for s_w in range(len(walk_span_edges) - 1):
            if len(rescued_walks) >= max_walk_add:
                break
            f_a = walk_span_edges[s_w]
            f_b = walk_span_edges[s_w + 1]
            if (f_b - f_a) < 15:
                continue
            win_rms_lo = rms_low[f_a : min(len(rms_low), f_b)]
            span_rms = float(np.median(win_rms_lo)) if win_rms_lo.size > 0 else 0.0
            req_w_rms = max(lo_floor * 0.65, 0.35 * span_rms)
            # Determine starting dominant lower-voice bin at span start
            sa_hi = min(n_bins, int(rolling_med_bins[min(f_a, len(rolling_med_bins) - 1)]) + 3)
            sv_a = np.mean(sieved_mat[:sa_hi, f_a : min(f_b, f_a + 3)], axis=1)
            mag_a = np.mean(cqt_mag[:, f_a : min(f_b, f_a + 3)], axis=1)
            for b_x in range(sa_hi):
                if b_x + 12 < len(mag_a) and sv_a[b_x] > 1e-7:
                    sv_a[b_x] += 0.45 * float(mag_a[b_x + 12])
            cur_b = int(np.argmax(sv_a)) if sv_a.size > 0 else -1
            if cur_b < 0 or float(sv_a[cur_b]) <= 1e-7:
                continue
            f_scan = f_a + 5
            while f_scan <= f_b - 5:
                if len(rescued_walks) >= max_walk_add:
                    break
                if f_scan < len(rms_raw_poly) and float(rms_raw_poly[f_scan]) < raw_poly_rest_floor:
                    f_scan += 1
                    continue
                if f_scan >= len(rms_low) or float(rms_low[f_scan]) < req_w_rms:
                    f_scan += 1
                    continue
                if any(abs(f_scan - ex) < 5 for ex in walk_span_edges) or any(abs(f_scan - rx) < 5 for rx in rescued_walks):
                    f_scan += 1
                    continue
                sb_hi = min(n_bins, int(rolling_med_bins[min(f_scan, len(rolling_med_bins) - 1)]) + 3)
                cand_hold_bins: list[int] = []
                cand_strong = True
                for kh in range(3):
                    fk = f_scan + kh
                    sv_k = sieved_mat[:sb_hi, fk].copy()
                    mag_k = cqt_mag[:, fk]
                    for b_x in range(sb_hi):
                        if b_x + 12 < len(mag_k) and sv_k[b_x] > 1e-7:
                            sv_k[b_x] += 0.45 * float(mag_k[b_x + 12])
                    bk = int(np.argmax(sv_k)) if sv_k.size > 0 else -1
                    if bk < 0 or float(sv_k[bk]) <= 1e-7:
                        cand_strong = False
                        break
                    if abs(bk - cur_b) < 1 or abs(bk - cur_b) > 5:
                        cand_strong = False
                        break
                    if 0 <= bk < len(sv_k) and 0 <= cur_b < len(sv_k):
                        if float(sv_k[bk]) < 1.25 * max(float(sv_k[cur_b]), 1e-8):
                            cand_strong = False
                            break
                    else:
                        prev_e = float(sieved_mat[cur_b, fk]) if (0 <= cur_b < sieved_mat.shape[0]) else 0.0
                        if float(sv_k[bk]) < 1.25 * max(prev_e, 1e-8):
                            cand_strong = False
                            break
                    cand_hold_bins.append(bk)
                if cand_strong and len(cand_hold_bins) == 3 and len(set(cand_hold_bins)) == 1:
                    t_sc = float(librosa.frames_to_time(f_scan, sr=sr, hop_length=HOP_LENGTH))
                    if is_onset_audible(t_sc, sr, mix_rms, mix_floor, rms_low, lo_floor * 0.70):
                        rescued_walks.append(f_scan)
                        cur_b = cand_hold_bins[0]
                        f_scan += 6
                        continue
                f_scan += 1
        if rescued_walks:
            print(
                f"  [RhythmSplitBassWalkRescue] PART BASS: rescued +{len(rescued_walks)} acoustic bass-walk notes",
                flush=True,
            )
            lower_frames = np.array(sorted({int(f) for f in lower_frames} | set(rescued_walks)), dtype=np.int64)

    spec_cent = librosa.feature.spectral_centroid(y=y_poly, sr=sr, hop_length=HOP_LENGTH)[0]
    med_cent = float(np.median(spec_cent)) if spec_cent.size > 0 else 1600.0

    # 1. Build Upper Voice (PART GUITAR): bins >= rolling_med_bins[f]
    upper_raw: list[dict] = []
    prev_up_slice = np.zeros(n_bins, dtype=np.float64)
    for idx, f_on in enumerate(upper_frames):
        f_i = int(np.clip(f_on, 0, num_frames - 1))
        if f_i < len(rms_raw_poly) and float(rms_raw_poly[f_i]) < raw_poly_rest_floor:
            continue
        t_sec = float(librosa.frames_to_time(f_i, sr=sr, hop_length=HOP_LENGTH))
        if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_poly, up_floor):
            continue
        f_next = int(upper_frames[idx + 1]) if (idx + 1 < len(upper_frames)) else num_frames
        f_next = max(f_i + 1, min(f_next, num_frames))
        f_win = min(f_i + 4, f_next)

        sv_slice = np.mean(sieved_mat[:, f_i:f_win], axis=1)
        split_b = int(rolling_med_bins[f_i])
        up_vec = sv_slice.copy()
        # Attenuate below split_b so Upper Voice tracks upper melody, lead fills, and top chord voicings
        up_vec[:split_b] *= 0.12
        pri_b = int(np.argmax(up_vec))
        pri_v = float(sv_slice[pri_b])
        if pri_v <= 1e-7:
            continue

        pitches_u = [int(midi_min + pri_b)]
        fresh_u = np.maximum(up_vec - 0.55 * prev_up_slice, 0.0)
        cand_mask = (np.arange(n_bins) >= max(0, split_b - 2)) & (np.abs(np.arange(n_bins) - pri_b) >= 3)
        if np.any(cand_mask):
            sec_scores = np.where(cand_mask, fresh_u, -1.0)
            sec_b = int(np.argmax(sec_scores))
            if float(sec_scores[sec_b]) >= split_cqt_chord_thresh * float(max(fresh_u[pri_b], up_vec[pri_b] * 0.70)):
                pitches_u = sorted({int(midi_min + pri_b), int(midi_min + sec_b)})
        prev_up_slice = up_vec

        pk_rms, f_rel = measure_rms_attack_and_release(rms_poly, f_i, f_next)
        t_rel = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))
        tk_on = float(np.interp(t_sec, beat_times, beat_ticks))
        tk_rel = float(np.interp(t_rel, beat_times, beat_ticks))
        q_tk = int(round(tk_on / float(GRID_16TH)) * GRID_16TH)
        raw_d = max(TAP_GATE_TICKS, int(round(tk_rel - tk_on)))

        b_pos = int(np.clip(np.searchsorted(beat_times, t_sec, side="right") - 1, 0, len(beat_times) - 2))
        dt_b = max(1e-4, float(beat_times[b_pos + 1] - beat_times[b_pos]))
        loc_bpm = float(np.clip(60.0 / dt_b, 40.0, 300.0))
        loc_c = float(spec_cent[min(f_i, len(spec_cent) - 1)]) if spec_cent.size > 0 else med_cent

        upper_raw.append(
            {
                "tick": q_tk,
                "tick_raw": tk_on,
                "pitches": pitches_u,
                "raw_dur": raw_d,
                "rel_offset": int(f_rel - f_i),
                "strength": pri_v,
                "attack_rms": float(pk_rms),
                "is_banjo_or_trill": False,
                "is_periodic_strum": False,
                "is_trill": False,
                "hopo_threshold_ticks": 160,
                "local_bpm": loc_bpm,
                "has_sharp_flux": True,
                "env_trough_ratio": 0.25,
                "f0_hz": float(librosa.midi_to_hz(min(pitches_u))),
                "decay_12db_sec": 0.25,
                "sixteenth_dur_sec": 15.0 / max(40.0, loc_bpm),
                "local_centroid_hz": loc_c,
                "is_palm_mute": False,
            }
        )

    if upper_raw:
        upper_raw = detect_and_tag_trill_sequences(upper_raw)
        upper_raw = apply_magnetic_grid_gravity(upper_raw, is_bass=False, ai_mode=False)
        up_by_t: dict[int, dict] = {}
        for ev_u in upper_raw:
            tu = int(ev_u["tick"])
            if tu not in up_by_t or float(ev_u["strength"]) > float(up_by_t[tu]["strength"]):
                up_by_t[tu] = ev_u
        min_fg_rs = (
            int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
            if len(beat_times) >= 2 and float(beat_times[-1]) > HARD_MIN_FIRST_GEM_SEC
            else 0
        )
        max_tk_rs = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
        upper_events = [
            up_by_t[t]
            for t in sorted(up_by_t.keys())
            if t >= min_fg_rs and (max_tk_rs <= 0 or t < max_tk_rs)
        ]
        upper_events = resolve_isolated_16th_pairs(upper_events, min_first_gem_tick=min_fg_rs)
        upper_events = enforce_riff_consistency(
            upper_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role="guitar"
        )
    else:
        upper_events = []

    # 2. Build Lower Voice (PART BASS): bins <= rolling_med_bins[f] (thumb bass roots & lower-string strums)
    lower_raw: list[dict] = []
    for idx, f_on in enumerate(lower_frames):
        f_i = int(np.clip(f_on, 0, num_frames - 1))
        if f_i < len(rms_raw_poly) and float(rms_raw_poly[f_i]) < raw_poly_rest_floor:
            continue
        t_sec = float(librosa.frames_to_time(f_i, sr=sr, hop_length=HOP_LENGTH))
        if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_low, lo_floor * 0.85):
            continue
        f_next = int(lower_frames[idx + 1]) if (idx + 1 < len(lower_frames)) else num_frames
        f_next = max(f_i + 1, min(f_next, num_frames))
        f_win = min(f_i + 4, f_next)

        sv_slice = np.mean(sieved_mat[:, f_i:f_win], axis=1)
        mag_slice = np.mean(cqt_mag[:, f_i:f_win], axis=1)
        split_b = int(rolling_med_bins[f_i])
        prev_lo_midi = int(lower_raw[-1]["pitches"][0]) if lower_raw else None
        near_split_walk = bool(prev_lo_midi is not None and abs((prev_lo_midi - midi_min) - split_b) <= 3)
        hi_bound = min(n_bins, split_b + (3 if near_split_walk else 1))
        lo_sub = sv_slice[:hi_bound]
        if lo_sub.size == 0:
            continue

        # Weight lower fundamental roots with +12 octave support
        lo_sal = np.zeros(hi_bound, dtype=np.float64)
        for b_i in range(hi_bound):
            vb = float(lo_sub[b_i])
            if (b_i + 12) < len(mag_slice) and vb > 1e-7:
                vb += 0.45 * float(mag_slice[b_i + 12])
            lo_sal[b_i] = vb

        pri_lo_b = int(np.argmax(lo_sal))
        pri_lo_v = float(lo_sal[pri_lo_b])
        full_pk = float(np.max(sv_slice)) if sv_slice.size > 0 else 0.0
        if pri_lo_v <= 1e-7 or (full_pk > 0.0 and float(lo_sub[pri_lo_b]) < 0.16 * full_pk):
            continue

        p0_lo = int(midi_min + pri_lo_b)
        sec_ratio = 0.0
        sec_iv = 7
        for iv in (7, 5, 12):
            if (pri_lo_b + iv) < len(sv_slice) and float(sv_slice[pri_lo_b]) > 1e-7:
                r_iv = float(sv_slice[pri_lo_b + iv]) / float(sv_slice[pri_lo_b])
                req_iv_r = 0.45 if iv == 12 else 0.35
                if r_iv >= req_iv_r and r_iv > sec_ratio:
                    sec_ratio = r_iv
                    sec_iv = iv

        pk_rms, f_rel = measure_rms_attack_and_release(rms_low, f_i, f_next)
        t_rel = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))
        tk_on = float(np.interp(t_sec, beat_times, beat_ticks))
        tk_rel = float(np.interp(t_rel, beat_times, beat_ticks))
        # Snap Lower Voice predominantly to GRID_8TH pocket (allowing GRID_16TH only on strong thumb syncopation)
        q_8 = int(round(tk_on / float(GRID_8TH)) * GRID_8TH)
        q_16 = int(round(tk_on / float(GRID_16TH)) * GRID_16TH)
        q_tk = q_16 if (abs(tk_on - q_16) < 28.0 and q_16 != q_8 and pk_rms >= 1.35 * lo_floor) else q_8
        raw_d = max(TAP_GATE_TICKS, int(round(tk_rel - tk_on)))

        b_pos = int(np.clip(np.searchsorted(beat_times, t_sec, side="right") - 1, 0, len(beat_times) - 2))
        dt_b = max(1e-4, float(beat_times[b_pos + 1] - beat_times[b_pos]))
        loc_bpm = float(np.clip(60.0 / dt_b, 40.0, 300.0))

        lower_raw.append(
            {
                "tick": q_tk,
                "tick_raw": tk_on,
                "pitches": [p0_lo],
                "raw_dur": raw_d,
                "rel_offset": int(f_rel - f_i),
                "strength": pri_lo_v,
                "attack_rms": float(pk_rms),
                "sub_rms": float(pk_rms),
                "sub_180_rms": float(pk_rms),
                "pluck_ratio": 1.30,
                "sub_pluck_ratio": 1.30,
                "secondary_harmonic_ratio": sec_ratio,
                "secondary_harmonic_interval": sec_iv,
                "is_banjo_or_trill": False,
                "is_trill": False,
                "is_rhythm_split_lower": True,
                "is_true_bass": True,
                "hopo_threshold_ticks": 160,
                "local_bpm": loc_bpm,
            }
        )

    if lower_raw:
        lower_raw = apply_magnetic_grid_gravity(lower_raw, is_bass=True, ai_mode=False)
        lo_by_t: dict[int, dict] = {}
        for ev_l in lower_raw:
            tl = int(ev_l["tick"])
            if tl not in lo_by_t or float(ev_l["strength"]) > float(lo_by_t[tl]["strength"]):
                lo_by_t[tl] = ev_l
        lower_events = [lo_by_t[t] for t in sorted(lo_by_t.keys())]
        lower_events = collapse_bass_16th_flurries(lower_events, min_reattack_ratio=1.30)
        lower_events = enforce_riff_consistency(
            lower_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role="bass"
        )
    else:
        lower_events = []

    med_split_midi = float(midi_min + float(np.median(rolling_med_bins)))
    return upper_events, lower_events, cqt_mag, {
        "upper_events": len(upper_events),
        "lower_events": len(lower_events),
        "median_split_midi": round(med_split_midi, 2),
        "midi_min": midi_min,
    }


def extract_full_band_low_register_bass(
    guitar_wav: str | None = None,
    bass_wav: str | None = None,
    other_wav: str | None = None,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    y_guitar: np.ndarray | None = None,
    y_bass: np.ndarray | None = None,
    y_other: np.ndarray | None = None,
    sr: int = CQT_SR,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    bass_dial: int = DEFAULT_INSTRUMENT_DIAL,
) -> tuple[list[dict], np.ndarray, dict]:
    """
    Full-Band Low-Register Walking-Bass Fallback (45-240 Hz):
      Recover quarter-note and crisp 8th-note walking-bass runs from `guitar.wav + bass.wav`
      when a full-band (`drums=True`) recording has a near-silent vintage mono bass stem
      so `PART GUITAR` remains untouched while `PART BASS` locks tightly to the walking line.
    """
    midi_min = 28  # E1 (41.2 Hz)
    n_fund_bins = 28  # E1..G3 (MIDI 28..55)
    n_bins = 40  # E1..G4 (MIDI 28..67, includes +12 octave support)

    yg: np.ndarray | None = None
    if y_guitar is not None:
        yg = np.asarray(y_guitar, dtype=np.float32).copy()
    elif guitar_wav and os.path.exists(guitar_wav):
        yg, _ = librosa.load(guitar_wav, sr=sr, mono=True)
    if yg is None or yg.size < 512:
        return [], np.zeros((n_bins, 1), dtype=np.float32), {"lower_events": 0, "midi_min": midi_min}
    if yg.ndim == 2:
        yg = 0.5 * (yg[0] + yg[1]) if yg.shape[0] <= 4 else np.mean(yg, axis=1)

    y_comp = yg.astype(np.float32).copy()
    yb: np.ndarray | None = None
    if y_bass is not None:
        yb = np.asarray(y_bass, dtype=np.float32)
    elif bass_wav and os.path.exists(bass_wav):
        try:
            yb, _ = librosa.load(bass_wav, sr=sr, mono=True)
        except Exception:
            yb = None
    if yb is not None and yb.size >= 512:
        if yb.ndim == 2:
            yb = 0.5 * (yb[0] + yb[1]) if yb.shape[0] <= 4 else np.mean(yb, axis=1)
        nb = min(len(y_comp), len(yb))
        y_comp[:nb] = y_comp[:nb] + 1.0 * yb[:nb]

    from guitar_charter import has_raw_deformer_granular_stems

    _ref_dir_fb = next(
        (
            os.path.dirname(os.path.abspath(p))
            for p in (other_wav, guitar_wav, bass_wav)
            if p
        ),
        None,
    )
    has_deformer_granular = has_raw_deformer_granular_stems(_ref_dir_fb)
    yo: np.ndarray | None = None
    if not has_deformer_granular:
        if y_other is not None:
            yo = np.asarray(y_other, dtype=np.float32)
        elif other_wav and os.path.exists(other_wav):
            try:
                yo, _ = librosa.load(other_wav, sr=sr, mono=True)
            except Exception:
                yo = None
    if yo is not None and yo.size >= 512:
        if yo.ndim == 2:
            yo = 0.5 * (yo[0] + yo[1]) if yo.shape[0] <= 4 else np.mean(yo, axis=1)
        no = min(len(y_comp), len(yo))
        y_comp[:no] = y_comp[:no] + 0.35 * bandpass_filter(yo[:no], sr, 45.0, 220.0)

    if float(np.max(np.abs(y_comp))) <= 1e-7:
        return [], np.zeros((n_bins, 1), dtype=np.float32), {"lower_events": 0, "midi_min": midi_min}

    y_low = bandpass_filter(y_comp, sr, 45.0, 240.0)
    y_att = bandpass_filter(y_comp, sr, 140.0, 420.0)
    y_cqt_raw = bandpass_filter(y_comp, sr, 40.0, 520.0)
    if float(np.max(np.abs(y_cqt_raw))) <= 1e-7 or float(np.max(np.abs(y_low))) <= 1e-7:
        return [], np.zeros((n_bins, 1), dtype=np.float32), {"lower_events": 0, "midi_min": midi_min}

    y_cqt = librosa.util.normalize(y_cqt_raw)
    cqt_low = np.abs(
        librosa.cqt(
            y=y_cqt,
            sr=sr,
            hop_length=HOP_LENGTH,
            fmin=float(librosa.midi_to_hz(midi_min)),
            n_bins=n_bins,
            bins_per_octave=BINS_PER_OCTAVE,
        )
    )
    num_frames = int(cqt_low.shape[1])
    if num_frames <= 2:
        return [], cqt_low, {"lower_events": 0, "midi_min": midi_min}

    rms_low = librosa.feature.rms(y=y_low, hop_length=HOP_LENGTH)[0]
    oenv_low = (
        librosa.onset.onset_strength(y=librosa.util.normalize(y_low), sr=sr, hop_length=HOP_LENGTH)
        if float(np.max(np.abs(y_low))) > 1e-7
        else np.zeros(num_frames, dtype=np.float32)
    )
    oenv_att = (
        librosa.onset.onset_strength(y=librosa.util.normalize(y_att), sr=sr, hop_length=HOP_LENGTH)
        if float(np.max(np.abs(y_att))) > 1e-7
        else np.zeros(num_frames, dtype=np.float32)
    )
    n_oe = min(len(oenv_low), len(oenv_att), num_frames)
    low_p90 = float(np.percentile(oenv_low[oenv_low > 0], 90)) if np.any(oenv_low > 0) else 1.0
    att_p90 = float(np.percentile(oenv_att[oenv_att > 0], 90)) if np.any(oenv_att > 0) else 1.0
    oenv_blend = np.zeros(num_frames, dtype=np.float64)
    if n_oe > 0:
        oenv_blend[:n_oe] = 0.72 * (oenv_low[:n_oe] / max(low_p90, 1e-6)) + 0.28 * (
            oenv_att[:n_oe] / max(att_p90, 1e-6)
        )
    pos_oe = oenv_blend[oenv_blend > 1e-6]
    med_oenv = float(np.median(pos_oe)) if pos_oe.size > 0 else 0.20

    act_rms_vals = rms_low[rms_low > 1e-4]
    if act_rms_vals.size == 0:
        return [], cqt_low, {"lower_events": 0, "midi_min": midi_min}
    med_active_rms = float(np.median(act_rms_vals))
    low_floor = max(0.0020, 0.22 * med_active_rms)
    sub_60_mask = float(np.sqrt(np.mean(bandpass_filter(y_comp, sr, 40.0, 62.0) ** 2)))
    strong_sub_energy = bool(sub_60_mask >= 0.45 * float(np.sqrt(np.mean(y_low ** 2))))

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)

    if beat_times is None or beat_ticks is None or len(beat_times) < 2:
        total_dur_s = float(librosa.frames_to_time(num_frames, sr=sr, hop_length=HOP_LENGTH))
        n_b = max(4, int(np.ceil(total_dur_s / 0.5)) + 2)
        beat_times = np.arange(n_b, dtype=np.float64) * 0.5
        beat_ticks = np.arange(n_b, dtype=np.int64) * TICKS_PER_BEAT

    total_audio_sec = float(len(y_comp)) / float(sr)
    b_dial_clamped = clamp_instrument_dial(bass_dial)
    dens_mult = 1.0 + 0.04 * float(b_dial_clamped - DEFAULT_INSTRUMENT_DIAL)

    slots: list[tuple[float, int, bool, int]] = []
    for bi in range(len(beat_times)):
        t_q = float(beat_times[bi])
        if FIRST_GEM_MIN_SEC <= t_q <= max(FIRST_GEM_MIN_SEC, total_audio_sec - 0.05):
            slots.append((t_q, int(round(float(beat_ticks[bi]))), False, bi))
        if bi + 1 < len(beat_times):
            t_mid = 0.5 * (t_q + float(beat_times[bi + 1]))
            tk_mid = int(round(0.5 * (float(beat_ticks[bi]) + float(beat_ticks[bi + 1]))))
            if FIRST_GEM_MIN_SEC <= t_mid <= max(FIRST_GEM_MIN_SEC, total_audio_sec - 0.05):
                slots.append((t_mid, tk_mid, True, bi))

    lower_raw: list[dict] = []
    prev_bin: int | None = None
    for s_idx, (t_slot, q_tk, is_offbeat, bi) in enumerate(slots):
        f_on = int(np.clip(librosa.time_to_frames(t_slot, sr=sr, hop_length=HOP_LENGTH), 0, num_frames - 1))
        if not is_onset_audible(t_slot, sr, mix_rms, mix_floor, rms_low, low_floor * 0.75):
            continue
        f_r0 = max(0, min(f_on, len(rms_low) - 1))
        f_r1 = min(len(rms_low), f_r0 + 5)
        slot_rms = float(np.mean(rms_low[f_r0:f_r1])) if f_r1 > f_r0 else 0.0
        if slot_rms < low_floor:
            continue

        f_win_end = min(num_frames, f_on + 5)
        cqt_slice = np.mean(cqt_low[:, f_on:f_win_end], axis=1)
        sieved_slice = harmonic_sieve(cqt_slice)
        sal = np.zeros(n_fund_bins, dtype=np.float64)
        for b_i in range(n_fund_bins):
            v_b = float(cqt_slice[b_i])
            if (b_i + 12) < len(cqt_slice):
                v_b += 0.55 * float(cqt_slice[b_i + 12])
            if (midi_min + b_i) < 33 and not strong_sub_energy:
                v_b *= 0.75
            sal[b_i] = 0.70 * v_b + 0.30 * float(sieved_slice[b_i])

        med_sal = float(np.median(sal)) + 1e-7
        raw_dom_bin = int(np.argmax(sal))
        dom_bin = raw_dom_bin
        dom_val = float(sal[dom_bin])
        if prev_bin is not None and abs(dom_bin - prev_bin) > 7:
            lo_w = max(0, prev_bin - 7)
            hi_w = min(n_fund_bins, prev_bin + 8)
            if hi_w > lo_w:
                cand_rel = int(np.argmax(sal[lo_w:hi_w]))
                cand_bin = lo_w + cand_rel
                if float(sal[cand_bin]) >= 0.80 * dom_val:
                    dom_bin = cand_bin
                    dom_val = float(sal[dom_bin])

        oe_w0 = max(0, f_on - 1)
        oe_w1 = min(len(oenv_blend), f_on + 3)
        local_oenv = float(np.max(oenv_blend[oe_w0:oe_w1])) if oe_w1 > oe_w0 else 0.0

        pitch_changed = (prev_bin is None) or (dom_bin != prev_bin)
        if not is_offbeat:
            if dom_val < (1.55 / dens_mult) * med_sal:
                continue
            if not (
                pitch_changed
                or local_oenv >= (0.55 / dens_mult) * med_oenv
                or (bi % 2 == 0 and slot_rms >= 0.75 * med_active_rms)
            ):
                continue
        else:
            if dom_val < (1.75 / dens_mult) * med_sal or local_oenv < (1.30 / dens_mult) * med_oenv:
                continue
            if not (pitch_changed or local_oenv >= 1.65 * med_oenv):
                continue

        f_next_lim = num_frames
        if s_idx + 1 < len(slots):
            f_next_lim = min(
                num_frames,
                max(f_on + 2, int(librosa.time_to_frames(slots[s_idx + 1][0], sr=sr, hop_length=HOP_LENGTH))),
            )
        pk_rms, f_rel = measure_rms_attack_and_release(rms_low, f_on, f_next_lim)
        t_rel = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))
        tk_on = float(np.interp(t_slot, beat_times, beat_ticks))
        tk_rel = float(np.interp(t_rel, beat_times, beat_ticks))
        raw_d = max(TAP_GATE_TICKS, int(round(tk_rel - tk_on)))

        b_pos = int(np.clip(np.searchsorted(beat_times, t_slot, side="right") - 1, 0, len(beat_times) - 2))
        dt_b = max(1e-4, float(beat_times[b_pos + 1] - beat_times[b_pos]))
        loc_bpm = float(np.clip(60.0 / dt_b, 40.0, 300.0))

        sec_ratio = 0.0
        sec_iv = 7
        for iv in (7, 5, 12):
            if (dom_bin + iv) < len(sieved_slice) and float(sieved_slice[dom_bin]) > 1e-7:
                r_iv = float(sieved_slice[dom_bin + iv]) / float(sieved_slice[dom_bin])
                req_iv_r = 0.45 if iv == 12 else 0.35
                if r_iv >= req_iv_r and r_iv > sec_ratio:
                    sec_ratio = r_iv
                    sec_iv = iv

        prev_bin = dom_bin
        lower_raw.append(
            {
                "tick": int(round(q_tk / float(GRID_8TH)) * GRID_8TH),
                "tick_raw": tk_on,
                "pitches": [int(midi_min + dom_bin)],
                "raw_dur": raw_d,
                "rel_offset": int(f_rel - f_on),
                "strength": dom_val,
                "attack_rms": float(max(pk_rms, slot_rms)),
                "sub_rms": float(max(pk_rms, slot_rms)),
                "sub_180_rms": float(max(pk_rms, slot_rms)),
                "pluck_ratio": float(max(1.20, local_oenv / max(med_oenv, 1e-6))),
                "sub_pluck_ratio": float(max(1.20, local_oenv / max(med_oenv, 1e-6))),
                "secondary_harmonic_ratio": sec_ratio,
                "secondary_harmonic_interval": sec_iv,
                "is_banjo_or_trill": False,
                "is_trill": False,
                "is_rhythm_split_lower": True,
                "is_rhythm_split": True,
                "is_true_bass": True,
                "hopo_threshold_ticks": 160,
                "local_bpm": loc_bpm,
            }
        )

    if lower_raw:
        lower_raw = apply_magnetic_grid_gravity(lower_raw, is_bass=True, ai_mode=False)
        lo_by_t: dict[int, dict] = {}
        for ev_l in lower_raw:
            tl = int(ev_l["tick"])
            if tl not in lo_by_t or float(ev_l["strength"]) > float(lo_by_t[tl]["strength"]):
                lo_by_t[tl] = ev_l
        lower_events = [lo_by_t[t] for t in sorted(lo_by_t.keys())]
        lower_events = collapse_bass_16th_flurries(lower_events, min_reattack_ratio=1.30)
        lower_events = enforce_riff_consistency(
            lower_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role="bass"
        )
    else:
        lower_events = []

    return lower_events, cqt_low, {
        "lower_events": len(lower_events),
        "midi_min": midi_min,
        "low_floor": round(low_floor, 5),
    }


def sanitize_bass_open_notes_and_hopos(events: list[dict]) -> list[dict]:
    """
    Enforce `EXPERT_CHARTING_RULES["BASS"]` Open-Note & Monophonic Priority anti-pattern guards:
      - `monophonic_priority`: Strip unverified phantom 2/3-note chords down to `[min(pitches)]`
        unless explicitly flagged as a verified double-stop (`is_double_stop`, `is_sustain_chord`,
        or `is_rhythm_split_chord`); strictly cap `max_chord_notes` at `2`.
      - `forbid_open_note_chords`: Never stack an Open Note (`is_open_note=True` or lane `-1`/`104`)
        with colored frets (`0..4`).
      - `forbid_consecutive_open_hopos`: Consecutive Open Notes without an intervening fretted note
        must ALWAYS be strummed (`forbid_hopo=True`, `is_hopo=False`).
    """
    if not events:
        return []
    bass_rules = EXPERT_CHARTING_RULES["BASS"]
    mono_prio = bool(bass_rules.get("monophonic_priority", True))
    max_cn = int(bass_rules.get("max_chord_notes", 2))
    ban_open_chords = bool(bass_rules.get("forbid_open_note_chords", True))
    ban_consec_open_hopo = bool(bass_rules.get("forbid_consecutive_open_hopos", True))

    sanitized: list[dict] = []
    prev_was_open = False
    for raw_ev in sorted(events, key=lambda x: int(x["tick"])):
        ev = dict(raw_ev)
        raw_p = sorted(set(int(p) for p in ev.get("pitches", [40])))
        if not raw_p:
            raw_p = [40]

        raw_lanes = ev.get("lanes")
        has_open_sentinel = bool(ev.get("is_open_note", False) or ev.get("open_note", False))
        if isinstance(raw_lanes, (list, tuple)):
            if any(int(ln) < 0 or int(ln) >= 5 for ln in raw_lanes):
                has_open_sentinel = True
            colored_lanes = [int(ln) for ln in raw_lanes if 0 <= int(ln) <= 4]
            if ban_open_chords and has_open_sentinel and colored_lanes:
                # Never stack Open Note with colored frets: keep colored root or collapse to monophonic
                has_open_sentinel = False
                ev["is_open_note"] = False
                ev["open_note"] = False
                ev["lanes"] = [colored_lanes[0]]

        if ban_open_chords and has_open_sentinel and len(raw_p) > 1:
            raw_p = [raw_p[0]]
            ev["is_sustain_chord"] = False
            ev["is_rhythm_split_chord"] = False
            ev["is_double_stop"] = False

        is_verified_double_stop = bool(
            ev.get("is_double_stop", False)
            or ev.get("is_sustain_chord", False)
            or ev.get("is_rhythm_split_chord", False)
        )
        if mono_prio and len(raw_p) > 1 and not is_verified_double_stop:
            raw_p = [raw_p[0]]
        elif len(raw_p) > max_cn:
            raw_p = raw_p[:max_cn]
        ev["pitches"] = raw_p

        if ban_consec_open_hopo and has_open_sentinel and prev_was_open:
            ev["forbid_hopo"] = True
            ev["is_hopo"] = False
            ev["force_hopo"] = False
        prev_was_open = has_open_sentinel
        sanitized.append(ev)
    return sanitized


def build_bass_5lane_track(
    events: list[dict],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int = 2,
    ch: int = 2,
    medium_mode: str = "quarter",
    bass_dial: int = DEFAULT_INSTRUMENT_DIAL,
    auto_polish: bool = False,
    emit_ld_range_shift: bool = False,
    emit_solo_markers: bool = False,
    audio_chroma: np.ndarray | None = None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
    tick_to_bpm_fn=None,
):
    """
    Monophonic Pocket-Locked 5-Lane PART BASS Compiler (v5.4.2+):
      - Enforces `EXPERT_CHARTING_RULES["BASS"]`: monophonic priority (`max_chord_notes=2` only
        for verified double-stops), `forbid_open_note_chords`, `forbid_consecutive_open_hopos`,
        and `section_independent_octave_wrapping`.
      - Pocket-Locked Section & 4-Measure Pitch Stability: wraps each song section / octave-shifted
        register independently so octave shifts between verse/chorus/bridge never trap frets at Green (0)
        or Orange (4), while locking identical pitches inside each section to the exact same lane.
    """
    bar_t_b = max(GRID_4TH, int(ticks_per_measure or TICKS_PER_MEASURE))
    b_dial_clamped = clamp_instrument_dial(bass_dial)
    b_dial_params = resolve_instrument_dial_params("BASS", b_dial_clamped)
    bass_max_chord_share = float(b_dial_params["max_chord_share"])
    bass_chord_cooldown_ticks = int(b_dial_params["chord_cooldown_bars"]) * bar_t_b
    bass_repluck_thresh = float(b_dial_params["repluck_ratio_thresh"])
    min_sustain_ticks, sustain_gap_ticks = get_tempo_sustain_params(global_bpm)
    if events:
        events = sanitize_bass_open_notes_and_hopos(events)
        events = detect_and_tag_trill_sequences(events)
    if events and not any("riff_cluster_id" in e for e in events):
        events = enforce_riff_consistency(
            events, beat_times=None, ticks_per_beat=TICKS_PER_BEAT, role="bass"
        )
    if events:
        max_cn = int(EXPERT_CHARTING_RULES["BASS"].get("max_chord_notes", 2))
        dedup_by_tick: dict[int, dict] = {}
        for ev_d in sorted(events, key=lambda x: int(x["tick"])):
            t_d = int(ev_d["tick"])
            p_list_d = sorted(set(int(p) for p in ev_d.get("pitches", [40])))
            p_norm = p_list_d[:max_cn] if p_list_d else [40]
            if t_d not in dedup_by_tick:
                dedup_by_tick[t_d] = dict(ev_d, pitches=p_norm)
            else:
                prev_d = dedup_by_tick[t_d]
                cur_sc = (len(p_norm), float(ev_d.get("attack_rms", 0.0)), int(ev_d.get("raw_dur", 0)))
                prv_sc = (
                    len(prev_d.get("pitches", [40])),
                    float(prev_d.get("attack_rms", 0.0)),
                    int(prev_d.get("raw_dur", 0)),
                )
                if cur_sc > prv_sc:
                    dedup_by_tick[t_d] = dict(ev_d, pitches=p_norm)
        events = sanitize_bass_open_notes_and_hopos(
            [dedup_by_tick[t_k] for t_k in sorted(dedup_by_tick.keys())]
        )

    all_pitches = [int(ev["pitches"][0]) for ev in events if ev.get("pitches")]
    q_probs = [0.18, 0.40, 0.64, 0.85]
    global_median_pitch = float(np.median(all_pitches)) if all_pitches else 45.0

    ignore_gap_flags = [False] * len(events)
    bass_phrase_ids = [0] * len(events)
    bass_event_priors: list[int] = []
    bass_seg_count = 0
    final_two_companion_set: set[int] = set()
    reentry_real_bass_set: set[int] = set()

    if events:
        for idx_h in range(1, len(events)):
            cur_is_comp = bool(events[idx_h].get("is_guitar_crossover", False))
            prv_is_comp = bool(events[idx_h - 1].get("is_guitar_crossover", False))
            if prv_is_comp and not cur_is_comp:
                reentry_real_bass_set.add(idx_h)
                final_two_companion_set.add(idx_h - 1)
                if idx_h - 2 >= 0 and bool(events[idx_h - 2].get("is_guitar_crossover", False)):
                    final_two_companion_set.add(idx_h - 2)

        sec_octave_wrap = bool(EXPERT_CHARTING_RULES["BASS"].get("section_independent_octave_wrapping", True))
        seg_list: list[list[int]] = [[0]]
        cur_pid = 0
        bass_phrase_ids[0] = 0
        for idx_g in range(1, len(events)):
            prev_t = int(events[idx_g - 1]["tick"])
            prev_rel_t = prev_t + max(
                TAP_GATE_TICKS, int(events[idx_g - 1].get("raw_dur", TAP_GATE_TICKS))
            )
            cur_t = int(events[idx_g]["tick"])
            gap_ticks = cur_t - prev_rel_t
            role_switched = bool(events[idx_g].get("is_guitar_crossover", False)) != bool(
                events[idx_g - 1].get("is_guitar_crossover", False)
            )
            explicit_sec_changed = sec_octave_wrap and (
                events[idx_g].get("section_id") != events[idx_g - 1].get("section_id")
                or events[idx_g].get("section") != events[idx_g - 1].get("section")
            )
            bar_octave_shifted = False
            if (
                sec_octave_wrap
                and (cur_t // TICKS_PER_MEASURE) != (prev_t // TICKS_PER_MEASURE)
                and len(seg_list[-1]) >= 2
            ):
                cur_bar_idx = cur_t // TICKS_PER_MEASURE
                upcoming_bar_p = [
                    int(events[k_u]["pitches"][0])
                    for k_u in range(idx_g, min(len(events), idx_g + 8))
                    if (int(events[k_u]["tick"]) // TICKS_PER_MEASURE) == cur_bar_idx
                ]
                prev_seg_p = [int(events[k_p]["pitches"][0]) for k_p in seg_list[-1]]
                if len(upcoming_bar_p) >= 2 and abs(float(np.median(upcoming_bar_p)) - float(np.median(prev_seg_p))) >= 10.0:
                    bar_octave_shifted = True

            if role_switched or gap_ticks >= GRID_4TH or explicit_sec_changed or bar_octave_shifted:
                ignore_gap_flags[idx_g] = True

            # Part 3.2: Compute pitch-to-lane anchors over independent sections & 4-bar (`SECTION_WINDOW_TICKS`) windows
            # without shattering syncopated/half-note grooves on `< 1920`-tick rests (splitting on `role_switched`,
            # explicit section / octave register transitions, `>= 1920`-tick full-bar silence, or 4-bar boundaries).
            if (
                role_switched
                or explicit_sec_changed
                or bar_octave_shifted
                or gap_ticks >= TICKS_PER_MEASURE
                or (cur_t // SECTION_WINDOW_TICKS) != (prev_t // SECTION_WINDOW_TICKS)
            ):
                cur_pid += 1
                seg_list.append([idx_g])
            else:
                seg_list[-1].append(idx_g)
            bass_phrase_ids[idx_g] = cur_pid

        real_bass_pitches = [
            int(ev["pitches"][0])
            for ev in events
            if ev.get("pitches") and not bool(ev.get("is_guitar_crossover", False))
        ]
        real_bass_median_pitch = float(np.median(real_bass_pitches)) if real_bass_pitches else global_median_pitch

        bass_seg_count = len(seg_list)
        bass_event_priors = [2] * len(events)
        for seg_indices in seg_list:
            seg_is_comp = bool(events[seg_indices[0]].get("is_guitar_crossover", False))
            seg_p = [int(events[idx_s]["pitches"][0]) for idx_s in seg_indices]
            uniq_p = sorted(set(seg_p))
            if seg_is_comp:
                # Upper-middle fret box (1..4, centered on Yellow/Blue 2..3; >= 2 on final 2 pre-handoff notes)
                if len(uniq_p) == 1:
                    for idx_s in seg_indices:
                        bass_event_priors[idx_s] = 3 if idx_s in final_two_companion_set else 2
                elif 2 <= len(uniq_p) <= 4:
                    lane_off = 2 if len(uniq_p) <= 2 else 1
                    p_map = {p_val: int(np.clip(lane_off + k_i, 1, 4)) for k_i, p_val in enumerate(uniq_p)}
                    for idx_s in seg_indices:
                        pr = p_map.get(int(events[idx_s]["pitches"][0]), 2)
                        bass_event_priors[idx_s] = max(2, pr) if idx_s in final_two_companion_set else pr
                else:
                    q_comp = np.quantile(seg_p, [0.25, 0.50, 0.75])
                    for idx_s in seg_indices:
                        p0 = int(events[idx_s]["pitches"][0])
                        pr = int(np.clip(1 + int(np.searchsorted(q_comp, p0, side="right")), 1, 4))
                        bass_event_priors[idx_s] = max(2, pr) if idx_s in final_two_companion_set else pr
                continue

            p_min_seg = uniq_p[0]
            p_max_seg = uniq_p[-1]
            span_seg = p_max_seg - p_min_seg
            if len(uniq_p) == 1:
                base_lane = 0 if float(p_min_seg) <= real_bass_median_pitch else 1
                p_map = {p_min_seg: base_lane}
            elif len(uniq_p) == 2:
                pair_lanes = [0, 4] if span_seg >= 10 else ([0, 2] if span_seg >= 5 else [1, 2])
                p_map = {uniq_p[0]: pair_lanes[0], uniq_p[1]: pair_lanes[1]}
            elif len(uniq_p) == 3:
                tri_lanes = [0, 2, 4] if span_seg >= 7 else [1, 2, 3]
                p_map = {uniq_p[k_i]: tri_lanes[k_i] for k_i in range(3)}
            elif len(uniq_p) == 4:
                quad_lanes = [0, 1, 2, 4] if span_seg >= 7 else [0, 1, 2, 3]
                p_map = {uniq_p[k_i]: quad_lanes[k_i] for k_i in range(4)}
            else:
                # >= 5 unique pitches in 4-bar section: anchor across full 0..4 span (`Green`..`Orange`)
                p_map = {}
                denom_r = float(max(len(uniq_p) - 1, 1))
                denom_s = float(max(span_seg, 4))
                for k_i, p_val in enumerate(uniq_p):
                    rank_pos = 4.0 * (float(k_i) / denom_r)
                    pitch_pos = 4.0 * (float(p_val - p_min_seg) / denom_s)
                    p_map[p_val] = int(np.clip(round(0.5 * rank_pos + 0.5 * pitch_pos), 0, 4))

            for idx_s in seg_indices:
                ev_s = events[idx_s]
                if (
                    ev_s.get("locked_lane") is not None
                    and not bool(ev_s.get("is_turnaround_exempt", False))
                    and idx_s not in reentry_real_bass_set
                ):
                    bass_event_priors[idx_s] = int(np.clip(int(ev_s["locked_lane"]), 0, 4))
                else:
                    bass_event_priors[idx_s] = p_map.get(int(ev_s["pitches"][0]), 2)

            # Velvet Handoff Register-Drop Anchor: drop first re-entering real bass note onto Green (0) or Red (1)
            seg_med_p = float(np.median(seg_p)) if len(seg_p) >= 2 else real_bass_median_pitch
            for idx_s in seg_indices:
                if idx_s in reentry_real_bass_set:
                    p0 = int(events[idx_s]["pitches"][0])
                    bass_event_priors[idx_s] = 0 if float(p0) <= seg_med_p else 1

    n_events = len(events)
    if n_events > 0:
        dp = np.full((n_events, 5), np.inf)
        ptr = np.zeros((n_events, 5), dtype=int)
        alpha_beat = 0.40
        wrap_beat = 0.65
        epsilon = 60.0

        def _bass_chord_span(ev_item: dict) -> int:
            ps = sorted(set(int(x) for x in ev_item.get("pitches", [40])))
            if len(ps) >= 2 and int(ev_item.get("raw_dur", 0)) >= min_sustain_ticks:
                return 1 if (ps[-1] - ps[0]) <= 4 else 2
            return 0

        event_chord_spans = [_bass_chord_span(ev_item) for ev_item in events]

        first_is_comp = bool(events[0].get("is_guitar_crossover", False))
        for s in range(5):
            u0 = float(abs(s - bass_event_priors[0]))
            if first_is_comp and s == 0:
                u0 += 1e6
            if (0 in final_two_companion_set) and s < 2:
                u0 += 1e6
            if s + event_chord_spans[0] > 4:
                u0 += 1e6
            dp[0, s] = u0

        for t in range(1, n_events):
            dt = int(events[t]["tick"]) - int(events[t - 1]["tick"])
            dt_beats = max(float(dt), epsilon) / float(TICKS_PER_BEAT)
            is_ignore_gap = ignore_gap_flags[t]
            p_t = int(events[t]["pitches"][0])
            p_prev = int(events[t - 1]["pitches"][0])
            prior_s = bass_event_priors[t]
            dp_pitch = p_t - p_prev
            local_span = abs(dp_pitch)
            t_is_comp = bool(events[t].get("is_guitar_crossover", False))
            t_in_final_two = t in final_two_companion_set
            t_is_reentry = t in reentry_real_bass_set
            span_t = event_chord_spans[t]

            for s in range(5):
                unary_cost = float(abs(s - prior_s))
                if t_is_comp and s == 0:
                    unary_cost += 1e6
                if t_in_final_two and s < 2:
                    unary_cost += 1e6
                if t_is_reentry and s not in (0, 1):
                    unary_cost += 1e6
                if s + span_t > 4:
                    unary_cost += 1e6
                for prev_s in range(5):
                    if dp[t - 1, prev_s] == np.inf:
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
                        if dp_pitch != 0 and s == prev_s:
                            trans_cost += 1e6
                    elif dp_pitch == 0:
                        if s == prev_s:
                            trans_cost = 0.0
                        else:
                            trans_cost += 1e6
                    elif dp_pitch > 0:
                        if s <= prev_s:
                            if prev_s == 4 and s in (1, 2) and local_span <= 5:
                                trans_cost = wrap_beat * float(abs(s - prev_s)) / max(dt_beats, 0.25)
                            else:
                                trans_cost += 50.0
                                if s == prev_s:
                                    trans_cost += 1e6
                    else:
                        if s >= prev_s:
                            if prev_s == 0 and s in (2, 3) and local_span <= 5:
                                trans_cost = wrap_beat * float(abs(s - prev_s)) / max(dt_beats, 0.25)
                            else:
                                trans_cost += 50.0
                                if s == prev_s:
                                    trans_cost += 1e6

                    if not is_ignore_gap and not is_clean_wrap and local_span <= 3 and dp_pitch != 0:
                        if abs(s - prev_s) > 1:
                            trans_cost += 200.0

                    cost = dp[t - 1, prev_s] + unary_cost + trans_cost
                    if cost < dp[t, s]:
                        dp[t, s] = cost
                        ptr[t, s] = prev_s

        curr_s = int(np.argmin(dp[n_events - 1]))
        viterbi_lanes = [0] * n_events
        for t in range(n_events - 1, -1, -1):
            viterbi_lanes[t] = curr_s
            curr_s = int(ptr[t, curr_s])

        # 1. Riff-cluster lane locking across repeating 1-bar/2-bar bass grooves
        cluster_slot_lanes: dict[tuple[int, int], int] = {}
        is_locked_mask = [False] * n_events
        for idx_e, ev in enumerate(events):
            if idx_e in reentry_real_bass_set:
                viterbi_lanes[idx_e] = int(bass_event_priors[idx_e])
                is_locked_mask[idx_e] = True
                continue
            if bool(ev.get("is_guitar_crossover", False)) or ev.get("is_turnaround_exempt", False):
                continue
            c_id = ev.get("riff_cluster_id")
            r_slot = ev.get("riff_slot")
            if c_id is not None and r_slot is not None:
                key = (int(c_id), int(r_slot))
                if key not in cluster_slot_lanes:
                    cluster_slot_lanes[key] = int(ev.get("locked_lane", viterbi_lanes[idx_e]))
                viterbi_lanes[idx_e] = cluster_slot_lanes[key]
                is_locked_mask[idx_e] = True
            elif ev.get("locked_lane") is not None:
                viterbi_lanes[idx_e] = int(ev["locked_lane"])
                is_locked_mask[idx_e] = True

        # 2. Pocket-Locked 4-Measure Pitch Stability:
        #    Keep identical pitches in a 4-measure phrase window locked to the exact same lane,
        #    and ONLY change lanes when the fundamental bass pitch actually changes.
        phrase_pitch_mem: dict[tuple[int, int], int] = {}
        phrase_lane_owner: dict[tuple[int, int], int] = {}
        for idx_e, ev in enumerate(events):
            if is_locked_mask[idx_e]:
                pid = bass_phrase_ids[idx_e]
                pv = int(ev["pitches"][0])
                ln = int(viterbi_lanes[idx_e])
                phrase_pitch_mem.setdefault((pid, pv), ln)
                phrase_lane_owner.setdefault((pid, ln), pv)

        for idx_e, ev in enumerate(events):
            pid = bass_phrase_ids[idx_e]
            pv = int(ev["pitches"][0])
            orig_l = int(viterbi_lanes[idx_e])
            ev_is_comp = bool(ev.get("is_guitar_crossover", False))
            min_allowed_lane = 2 if (idx_e in final_two_companion_set) else (1 if ev_is_comp else 0)
            max_allowed_lane = 1 if (idx_e in reentry_real_bass_set) else max(min_allowed_lane, 4 - event_chord_spans[idx_e])

            if idx_e in reentry_real_bass_set:
                cand_l = int(np.clip(bass_event_priors[idx_e], 0, 1))
                phrase_pitch_mem[(pid, pv)] = cand_l
                phrase_lane_owner.setdefault((pid, cand_l), pv)
                viterbi_lanes[idx_e] = cand_l
                continue

            # Never change lanes when consecutive fundamental bass pitch is unchanged (unless post-gap re-anchor)
            if idx_e > 0 and not ignore_gap_flags[idx_e] and int(events[idx_e - 1]["pitches"][0]) == pv:
                cand_l = int(np.clip(viterbi_lanes[idx_e - 1], min_allowed_lane, max_allowed_lane))
                phrase_pitch_mem[(pid, pv)] = cand_l
                phrase_lane_owner.setdefault((pid, cand_l), pv)
                viterbi_lanes[idx_e] = cand_l
                continue

            key_pp = (pid, pv)
            if key_pp in phrase_pitch_mem:
                cand_l = int(np.clip(phrase_pitch_mem[key_pp], min_allowed_lane, max_allowed_lane))
            else:
                cand_l = int(np.clip(orig_l, min_allowed_lane, max_allowed_lane))
                owner_p = phrase_lane_owner.get((pid, cand_l))
                if owner_p is not None and owner_p != pv:
                    step_dir = 1 if pv > owner_p else -1
                    alt_l = int(np.clip(cand_l + step_dir, min_allowed_lane, max_allowed_lane))
                    if phrase_lane_owner.get((pid, alt_l)) is None:
                        cand_l = alt_l
                phrase_pitch_mem[key_pp] = cand_l
                phrase_lane_owner.setdefault((pid, cand_l), pv)

            # When pitch DOES change, guarantee lane changes
            if idx_e > 0:
                prev_pv = int(events[idx_e - 1]["pitches"][0])
                prev_ln = int(viterbi_lanes[idx_e - 1])
                if prev_pv != pv and cand_l == prev_ln:
                    if orig_l != prev_ln and min_allowed_lane <= orig_l <= max_allowed_lane:
                        cand_l = orig_l
                    elif pv > prev_pv:
                        cand_l = (prev_ln + 1) if prev_ln < max_allowed_lane else min_allowed_lane
                        if cand_l == prev_ln:
                            cand_l = min(max_allowed_lane, prev_ln + 1)
                    else:
                        cand_l = (prev_ln - 1) if prev_ln > min_allowed_lane else max_allowed_lane
                        if cand_l == prev_ln:
                            cand_l = max(min_allowed_lane, prev_ln - 1)
                    phrase_pitch_mem[key_pp] = cand_l

            viterbi_lanes[idx_e] = cand_l
    else:
        viterbi_lanes = []

    note_events: list[NoteEvent] = []
    resolved_events: list[dict] = []
    playable_gem_count = 0
    chord_event_count = 0
    sustain_event_count = 0
    sustain_note_count = 0
    hopo_count = 0
    triplet_160_clamped_count = 0

    prev_tick = 0
    prev_lanes: list[int] = []
    prev_attack_rms = 1.0
    prev_was_hopo = False
    consec_hopos = 0
    MAX_CONSECUTIVE_HOPOS = 3
    last_bass_chord_tick = -999999

    def _eff_bass_bpm(t_q: int, fallback_b: float) -> float:
        if tick_to_bpm_fn is not None:
            try:
                return float(tick_to_bpm_fn(int(t_q)))
            except Exception:
                return float(fallback_b)
        return float(fallback_b)

    def _eff_bass_gap_bpm(t_q: int, dt_nxt: int | None, fallback_b: float) -> float:
        b0 = _eff_bass_bpm(t_q, fallback_b)
        if dt_nxt is not None and tick_to_bpm_fn is not None:
            b1 = _eff_bass_bpm(max(t_q, t_q + int(dt_nxt) - GRID_16TH), fallback_b)
            return max(b0, b1)
        return b0

    for i, note in enumerate(events):
        t_cur = int(note["tick"])
        dur = int(note.get("raw_dur", TAP_GATE_TICKS))
        loc_bpm = _eff_bass_bpm(t_cur, float(note.get("local_bpm", global_bpm)))
        dt_to_next = (int(events[i + 1]["tick"]) - t_cur) if (i + 1 < len(events)) else None
        gap_bpm_b = _eff_bass_gap_bpm(t_cur, dt_to_next, loc_bpm)
        if dt_to_next is not None and (i + 1 < len(events)):
            gap_bpm_b = max(gap_bpm_b, float(events[i + 1].get("local_bpm", loc_bpm)))

        final_L, is_sustain, was_trip160 = compute_cat_sustain_duration(
            raw_dur=dur,
            dt_to_next=dt_to_next,
            local_bpm=gap_bpm_b,
            difficulty="Expert",
        )
        if was_trip160:
            triplet_160_clamped_count += 1

        s_lane = int(viterbi_lanes[i]) if i < len(viterbi_lanes) else 0
        note_pitches = sorted(set(int(p) for p in note.get("pitches", [40])))
        allow_chord_here = (
            bass_max_chord_share > 0.0
            and len(note_pitches) >= 2
            and (
                (is_sustain and bool(note.get("is_sustain_chord", False)))
                or bool(note.get("is_rhythm_split_chord", False))
                or bool(note.get("is_double_stop", False))
            )
            and (
                b_dial_clamped == DEFAULT_INSTRUMENT_DIAL
                or (t_cur - last_bass_chord_tick) >= bass_chord_cooldown_ticks
            )
        )
        if allow_chord_here:
            lanes = sanitize_guitar_chord_lanes(
                select_bass_2note_chord_shape(s_lane, note_pitches),
                is_bass=True,
            )
            chord_event_count += 1
            last_bass_chord_tick = t_cur
        else:
            lanes = [s_lane]
        playable_gem_count += len(lanes)

        if is_sustain:
            sustain_event_count += 1
            sustain_note_count += len(lanes)

        is_hopo = False
        hopo_thresh = int(note.get("hopo_threshold_ticks", 160))
        cur_attack_rms = float(note.get("attack_rms", 1.0))
        is_legato_bass = bool(note.get("is_legato_shift", False))
        forbid_hopo_here = bool(note.get("forbid_hopo", False))

        if len(lanes) > 1 or forbid_hopo_here:
            is_hopo = False
            consec_hopos = 0
        elif i > 0:
            dt = t_cur - prev_tick
            same_lane = lanes == prev_lanes
            attack_ratio = cur_attack_rms / max(prev_attack_rms, 1e-6)
            dp_semitones = int(note["pitches"][0]) - int(events[i - 1]["pitches"][0])
            is_repluck = bool(note.get("is_pocket_repluck", False))

            if same_lane or dt <= 0 or dt > GRID_8TH or len(prev_lanes) > 1:
                is_hopo = False
                consec_hopos = 0
            elif dt <= hopo_thresh:
                if is_repluck or consec_hopos >= MAX_CONSECUTIVE_HOPOS or attack_ratio >= bass_repluck_thresh:
                    is_hopo = False
                    consec_hopos = 0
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
                can_force_8th_hopo = (
                    not is_repluck
                    and consec_hopos < MAX_CONSECUTIVE_HOPOS
                    and (
                        (
                            abs(dp_semitones) <= 4
                            and (
                                attack_ratio <= 0.88
                                or (prev_was_hopo and consec_hopos < 2 and attack_ratio <= 1.05)
                            )
                        )
                        or is_legato_bass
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

        for ln in lanes:
            note_events.append(
                NoteEvent(
                    t=t_cur,
                    n=EXPERT_PITCHES[int(ln)],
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
                "is_force_strum": False,
                "is_force_strum_leadin": False,
                "is_palm_mute": False,
                "has_sharp_flux": False,
                "env_trough_ratio": 0.0,
                "hopo_threshold_ticks": hopo_thresh,
                "local_bpm": loc_bpm,
                "is_legato_shift": is_legato_bass,
                "is_trill": bool(note.get("is_trill", False)),
                "is_banjo": False,
                "is_hook": False,
                "is_solo": bool(note.get("is_solo", False)),
                "pitches": list(note_pitches),
                "riff_cluster_id": note.get("riff_cluster_id"),
            }
        )
        prev_tick = t_cur
        prev_lanes = lanes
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
    bass_polish_log: dict = {"riffs_locked": 0, "stutters_smoothed": 0}
    if auto_polish and resolved_events:
        prot_r = [
            (int(ev.t), int(ev.t) + int(ev.L))
            for ev in freeform_evs
            if getattr(ev, "n", 0) in (126, 127)
        ]
        resolved_events, bass_polish_log = apply_auto_polish_pass(
            resolved_events,
            tempo_bpm=global_bpm,
            total_ticks=max_tick,
            instrument="BASS",
            audio_chroma=audio_chroma,
            protected_ranges=prot_r,
            ticks_per_measure=ticks_per_measure,
        )
        bass_did_edit = (
            int(bass_polish_log.get("locked_windows_count", 0)) > 0
            or int(bass_polish_log.get("smoothed_notes_count", 0)) > 0
            or int(bass_polish_log.get("riffs_locked", 0)) > 0
            or int(bass_polish_log.get("stutters_smoothed", 0)) > 0
        )
        if bass_did_edit:
            max_cn_b = int(EXPERT_CHARTING_RULES["BASS"].get("max_chord_notes", 2))
            prev_lns_b = None
            hopo_count = 0
            playable_gem_count = 0
            chord_event_count = 0
            sustain_count = 0
            rebuilt_note_events: list[NoteEvent] = []
            sustain_event_count = 0
            sustain_note_count = 0
            for idx_rb, r_ev in enumerate(resolved_events):
                lns_b = sorted(set(int(x) for x in r_ev.get("lanes", [0]) if 0 <= int(x) <= 4))[:max_cn_b]
                if not lns_b:
                    lns_b = [0]
                if len(lns_b) > 1 and not is_legal_5lane_chord("PART BASS", "EXPERT", lns_b):
                    lns_b = [lns_b[0]]
                r_ev["lanes"] = lns_b
                if (
                    idx_rb == 0
                    or len(lns_b) > 1
                    or (prev_lns_b is not None and (len(prev_lns_b) > 1 or lns_b == prev_lns_b))
                ):
                    r_ev["is_hopo"] = False
                t_r = int(r_ev["tick"])
                dt_next_rb = (
                    (int(resolved_events[idx_rb + 1]["tick"]) - t_r)
                    if (idx_rb + 1 < len(resolved_events))
                    else None
                )
                raw_dur_rb = max(int(r_ev.get("L", TAP_GATE_TICKS)), int(r_ev.get("raw_dur", TAP_GATE_TICKS)))
                loc_bpm_rb = _eff_bass_bpm(t_r, float(r_ev.get("local_bpm", global_bpm)))
                gap_bpm_rb = _eff_bass_gap_bpm(t_r, dt_next_rb, loc_bpm_rb)
                if dt_next_rb is not None and (idx_rb + 1 < len(resolved_events)):
                    gap_bpm_rb = max(gap_bpm_rb, float(resolved_events[idx_rb + 1].get("local_bpm", loc_bpm_rb)))
                L_r, is_sus_rb, _ = compute_cat_sustain_duration(
                    raw_dur=raw_dur_rb,
                    dt_to_next=dt_next_rb,
                    local_bpm=gap_bpm_rb,
                    difficulty="Expert",
                )
                r_ev["L"] = L_r
                r_ev["local_bpm"] = loc_bpm_rb
                if len(lns_b) > 1:
                    chord_event_count += 1
                if is_sus_rb:
                    sustain_count += 1
                    sustain_event_count += 1
                    sustain_note_count += len(lns_b)
                playable_gem_count += len(lns_b)
                if r_ev.get("is_hopo"):
                    rebuilt_note_events.append(
                        NoteEvent(t=t_r, n=PITCH_FORCE_HOPO, L=L_r, v=NOTE_VELOCITY, tk=tk, ch=ch)
                    )
                    hopo_count += 1
                for ln_b in lns_b:
                    rebuilt_note_events.append(
                        NoteEvent(
                            t=t_r,
                            n=EXPERT_PITCHES[int(ln_b)],
                            L=L_r,
                            v=NOTE_VELOCITY,
                            tk=tk,
                            ch=ch,
                        )
                    )
                prev_lns_b = lns_b
            note_events = rebuilt_note_events

    reduced_events, diff_counts = reduce_5lane_difficulties(
        resolved_events,
        min_sustain_ticks=min_sustain_ticks,
        sustain_gap_ticks=sustain_gap_ticks,
        tk=tk,
        ch=ch,
        medium_mode=medium_mode,
        global_bpm=global_bpm,
        is_bass=True,
        dial=b_dial_clamped,
        emit_ld_range_shift=emit_ld_range_shift,
        tick_to_bpm_fn=tick_to_bpm_fn,
        ticks_per_measure=bar_t_b,
    )
    note_events.extend(reduced_events)
    if not bool(EXPERT_CHARTING_RULES["BASS"].get("allow_overlapping_gems", False)):
        enforce_chord_alignment_and_zero_overlaps(
            note_events, global_bpm=global_bpm, tick_to_bpm_fn=tick_to_bpm_fn
        )

    od_events, od_count = generate_overdrive_phrases(
        [ev["tick"] for ev in resolved_events],
        max_tick=max_tick,
        tk=tk,
        ch=ch,
        ticks_per_measure=bar_t_b,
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
        resolved_events, max_tick=max_tick, tk=tk, ch=ch, is_bass=True
    )
    note_events.extend(anim_evs)

    note_events.sort(
        key=lambda e: (int(e.t), 0 if isinstance(e, MetaEvent) else 1, int(getattr(e, "n", 0)))
    )
    track_score = EventList(note_events, duration=max_tick)

    stats = {
        "onset_events": len(events),
        "single_notes": max(0, len(events) - chord_event_count),
        "chords": chord_event_count,
        "collapsed_chords": 0,
        "palm_mute_collapsed": 0,
        "pickup_collapsed": 0,
        "triplet_160_clamped": triplet_160_clamped_count,
        "playable_gems": playable_gem_count,
        "total_midi_events": len(note_events),
        "sustain_events": sustain_event_count,
        "sustain_gems": sustain_note_count,
        "hopo_count": hopo_count,
        "force_strum_count": 0,
        "overdrive_phrases": od_count,
        "solo_sections": solo_count,
        "trill_lanes": trill_count,
        "strum_lanes": strum_lane_count,
        "min_sustain_ticks": min_sustain_ticks,
        "sustain_gap_ticks": sustain_gap_ticks,
        "section_count": bass_seg_count,
        "difficulties": diff_counts,
        "polish_summary": bass_polish_log,
    }
    return track_score, hopo_count, 0, stats
