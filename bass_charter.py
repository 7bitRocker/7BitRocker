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
import librosa
from pytakt import NoteEvent, EventList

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
from guitar_charter import (
    CQT_SR,
    HOP_LENGTH,
    BINS_PER_OCTAVE,
    TICKS_PER_BEAT,
    SECTION_WINDOW_TICKS,
    GRID_16TH,
    GRID_8TH,
    GRID_4TH,
    GRID_HALF,
    TAP_GATE_TICKS,
    FIRST_GEM_MIN_SEC,
    NOTE_VELOCITY,
    EXPERT_PITCHES,
    PITCH_FORCE_HOPO,
    bandpass_filter,
    get_tempo_sustain_params,
    harmonic_sieve,
    measure_rms_attack_and_release,
    resolve_isolated_16th_pairs,
    apply_magnetic_grid_gravity,
    auto_calibrate_onsets,
    enforce_riff_consistency,
    detect_and_tag_trill_sequences,
)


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
    )
    rms_sub = rms_sub[:n_f]
    rms_sub_180_raw = rms_sub_180_raw[:n_f]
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

        s_tr0 = max(0, f_i - 4)
        s_tr1 = max(s_tr0 + 1, f_i)
        s_at0 = f_i
        s_at1 = min(n_f, f_i + 3)
        s_pk = float(np.max(rms_sub_180_raw[s_at0:s_at1]))
        s_val = max(float(np.min(rms_sub_180_raw[s_tr0:s_tr1])), 0.22 * median_active_sub_180_raw, 1e-6)
        sub_pluck_valley_ratio[f_i] = s_pk / s_val

    return {
        "y_sub": y_sub,
        "y_pluck": y_pluck,
        "rms_sub": rms_sub,
        "rms_sub_180_raw": rms_sub_180_raw,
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
    pluck_ratio = float(cur_ev.get("sub_pluck_ratio", cur_ev.get("pluck_ratio", 1.0)))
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
    req_local_rms = max(0.45 * float(peak_rms), 0.35 * float(stem_floor / 0.18) if stem_floor > 0 else 0.0)
    req_sub_180_rms = 0.35 * float(median_active_sub_180_raw)

    rel_idx = 2
    while rel_idx <= n_frames - min_hold_frames:
        cand_bin = int(dom_bins[rel_idx])
        if 2 <= abs(cand_bin - active_bin) <= 12 and all(
            int(dom_bins[rel_idx + k_h]) == cand_bin for k_h in range(1, min_hold_frames)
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

                if not is_false_octave_ring and cand_sal > 1e-7 and cand_sal >= 1.25 * prev_sal:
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

        gtr_low_rms = _window_rms(yg_low, t_sec - 0.010, t_sec + 0.045) if yg_low is not None else 0.0

        near_kick = bool(kick_sec_arr.size > 0 and float(np.min(np.abs(kick_sec_arr - t_sec))) <= 0.035)
        near_gtr = bool(gtr_sec_arr.size > 0 and float(np.min(np.abs(gtr_sec_arr - t_sec))) <= 0.035)

        if near_kick and decay_50ms_ratio < 0.35:
            kick_dropped += 1
            continue
        if (near_gtr or near_kick) and gtr_low_rms > 1.8 * max(attack_sub, 1e-8):
            gtr_dropped += 1
            continue
        if near_gtr and decay_50ms_ratio < 0.35:
            gtr_dropped += 1
            continue
        if (
            yg_low is not None
            and gtr_low_rms > 1.8 * max(attack_sub, 1e-8)
            and median_active_sub_180_raw > 0.0
            and attack_sub < 0.32 * median_active_sub_180_raw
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
                if loc_sub >= max(0.45 * med_act_sub, 0.35 * p90_sub) and reartic_ratio >= 1.35:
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
) -> list[dict]:
    """
    Multi-Note `<= 120`-Tick Bass Flurry Filter (v5.4.2):
      Collapses BOTH isolated 2-note pairs AND `>= 3`-note `<= 120`-tick rapid bursts on
      `PART BASS` onto the `240`-tick (`GRID_8TH`) pocket unless EVERY note in the burst
      has strong, independently plucked `35-180 Hz` fundamental energy
      (`sub_180_rms >= 0.55 * median_active_sub_rms` and independent sub-band re-attack).
    """
    if len(events) < 2:
        return list(events)

    sorted_evs = [dict(e, pitches=list(e.get("pitches", [40]))) for e in sorted(events, key=lambda x: int(x["tick"]))]
    if median_active_sub_rms <= 0.0:
        vals = [float(e.get("sub_180_rms", e.get("sub_rms", e.get("attack_rms", 0.0)))) for e in sorted_evs]
        pos_v = [v for v in vals if v > 1e-6]
        median_active_sub_rms = float(np.median(pos_v)) if pos_v else 0.0

    req_sub_e = 0.55 * float(median_active_sub_rms)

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
    empty_stats = {
        "upper_neck_notes": 0,
        "upper_neck_bars": 0,
        "companion_notes": 0,
        "companion_bars": 0,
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

    qualifying_runs: list[tuple[bool, list[int]]] = []
    for run in raw_empty_runs:
        if run[0] < first_real_bass_bar:
            if len(run) >= int(min_intro_drought_bars):
                qualifying_runs.append((True, run))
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

    # Stage 3a: Build 80-360 Hz Low-Mid Companion Audio Envelope (guitar.wav Mid+0.85*Side + 0.55*other.wav)
    y_comp: np.ndarray | None = None
    rms_comp: np.ndarray | None = None
    comp_floor = 0.0
    mix_rms, mix_floor = (None, 0.0)
    if has_beat_map:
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

    for is_intro_run, run in qualifying_runs:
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
                    raw_d = max(TAP_GATE_TICKS, min(int(gev.get("raw_dur", GRID_8TH)), GRID_HALF))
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
                        "_priority": priority,
                        "_is_intro": is_intro_run,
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
                            "_priority": slot_rms * (1.20 if (step_b % 2 == 0) else 1.0),
                            "_is_intro": is_intro_run,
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
        ranked_comp = sorted(
            all_companion_notes,
            key=lambda e: (
                1 if bool(e.get("_is_intro", False)) else 0,
                1 if (int(e["tick"]) % GRID_4TH == 0) else 0,
                float(e.get("_priority", e.get("attack_rms", 0.0))),
            ),
            reverse=True,
        )
        all_companion_notes = sorted(ranked_comp[:cap_comp], key=lambda e: int(e["tick"]))

    comp_bars_set: set[int] = set()
    for ev_f in all_companion_notes:
        ev_f.pop("_priority", None)
        ev_f.pop("_is_intro", None)
        comp_bars_set.add(int(ev_f["tick"]) // bar_ticks)

    empty_stats["companion_notes"] = len(all_companion_notes)
    empty_stats["companion_bars"] = len(comp_bars_set)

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

    y_raw, sr = librosa.load(wav_path, sr=CQT_SR, mono=True)
    stem_dir_abs = os.path.dirname(os.path.abspath(wav_path))

    dual_bass = compute_dual_band_bass_envelopes(y_raw, sr=sr)
    if not bool(dual_bass.get("sub_stem_active", False)):
        print(
            "  [AutoProfile] PART BASS: sub-180Hz fundamental silent (< 0.0020 p95 RMS) -> 0 onsets",
            flush=True,
        )
        return []

    rms = dual_bass["rms_sub"].copy()
    rms_sub_180_raw = dual_bass["rms_sub_180_raw"].copy()
    onset_env = dual_bass["onset_blended"].copy()
    pluck_valley_ratio = dual_bass["pluck_valley_ratio"]
    sub_pluck_valley_ratio = dual_bass["sub_pluck_valley_ratio"]
    median_active_sub_180_raw = float(dual_bass["median_active_sub_180_raw"])

    y_cqt_source = (
        librosa.util.normalize(bandpass_filter(y_raw, sr, 35.0, 900.0))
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
    )
    stem_floor = float(profile_info["stem_floor"])
    rest_gate_180 = float(profile_info.get("rest_gate_sub_floor", 0.18 * median_active_sub_180_raw))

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

    raw_events: list[dict] = []
    legato_injected: list[dict] = []
    num_frames = cqt_mag.shape[1]

    for idx, f_on in enumerate(onset_frames):
        f_on_i = int(np.clip(f_on, 0, num_frames - 1))
        raw_t_start_sec = float(librosa.frames_to_time(f_on_i, sr=sr, hop_length=HOP_LENGTH))
        t_start_sec = max(FIRST_GEM_MIN_SEC, raw_t_start_sec - 0.022)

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
        if primary_val <= 1e-8:
            continue

        primary_midi = midi_min + primary_bin
        peak_rms, f_rel = measure_rms_attack_and_release(rms, f_on_i, f_next)
        rel_offset = int(f_rel - f_on_i)
        t_rel_sec = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))

        tick_on_raw = float(np.interp(t_start_sec, beat_times, beat_ticks))
        tick_rel_raw = float(np.interp(t_rel_sec, beat_times, beat_ticks))
        q_tick_on = int(round(tick_on_raw / float(GRID_16TH)) * GRID_16TH)
        raw_dur = max(TAP_GATE_TICKS, int(round(tick_rel_raw - tick_on_raw)))

        plk_r_val = (
            float(pluck_valley_ratio[min(f_on_i, len(pluck_valley_ratio) - 1)])
            if len(pluck_valley_ratio) > 0
            else 1.0
        )
        sub_plk_val = (
            float(sub_pluck_valley_ratio[min(f_on_i, len(sub_pluck_valley_ratio) - 1)])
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

            if should_merge_bass_same_pitch_sustain(prev_ev, ev, med_sec_per_tick=med_sec_per_tick):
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

    deduped_events = [by_tick[t] for t in sorted(by_tick.keys())]
    deduped_events = resolve_isolated_16th_pairs(deduped_events)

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
        rms_sub_180_raw=rms_sub_180_raw,
        sub_pluck_valley_ratio=sub_pluck_valley_ratio,
        median_active_sub_180_raw=median_active_sub_180_raw,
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
        min_reattack_ratio=1.25,
    )
    deduped_events = enforce_riff_consistency(
        deduped_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role="bass"
    )
    for ev_tb in deduped_events:
        ev_tb["is_true_bass"] = True
    return deduped_events


def build_bass_5lane_track(
    events: list[dict],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int = 2,
    ch: int = 2,
    medium_mode: str = "quarter",
):
    """
    Monophonic Pocket-Locked 5-Lane PART BASS Compiler (v5.4.2):
      - Strictly monophonic (`0` chords, `0` open notes, `0` Force Strums `102`/`90`,
        `0` Strum Lanes `126`, `0` `[ld_range_shift]` events).
      - Pocket-Locked 4-Measure Pitch Stability: keeps identical pitches inside a 4-measure
        window (`SECTION_WINDOW_TICKS = 7680` ticks, resetting across `>= 480`-tick `Ignore Gap`
        rests) locked to the exact same lane, and ONLY changes lanes when the fundamental bass
        pitch actually changes (while guaranteeing 0 same-lane repeats when pitch changes).
    """
    min_sustain_ticks, sustain_gap_ticks = get_tempo_sustain_params(global_bpm)
    if events:
        events = detect_and_tag_trill_sequences(events)
    if events and not any("riff_cluster_id" in e for e in events):
        events = enforce_riff_consistency(
            events, beat_times=None, ticks_per_beat=TICKS_PER_BEAT, role="bass"
        )
    if events:
        dedup_by_tick: dict[int, dict] = {}
        for ev_d in sorted(events, key=lambda x: int(x["tick"])):
            t_d = int(ev_d["tick"])
            p_list_d = [int(p) for p in ev_d.get("pitches", [40])]
            p_mono = [min(p_list_d)] if p_list_d else [40]
            if t_d not in dedup_by_tick:
                dedup_by_tick[t_d] = dict(ev_d, pitches=p_mono)
            else:
                prev_d = dedup_by_tick[t_d]
                cur_sc = (float(ev_d.get("attack_rms", 0.0)), int(ev_d.get("raw_dur", 0)))
                prv_sc = (float(prev_d.get("attack_rms", 0.0)), int(prev_d.get("raw_dur", 0)))
                if cur_sc > prv_sc:
                    dedup_by_tick[t_d] = dict(ev_d, pitches=p_mono)
        events = [dedup_by_tick[t_k] for t_k in sorted(dedup_by_tick.keys())]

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

        seg_list: list[list[int]] = [[0]]
        cur_pid = 0
        bass_phrase_ids[0] = 0
        for idx_g in range(1, len(events)):
            prev_t = int(events[idx_g - 1]["tick"])
            prev_rel_t = prev_t + max(
                TAP_GATE_TICKS, int(events[idx_g - 1].get("raw_dur", TAP_GATE_TICKS))
            )
            cur_t = int(events[idx_g]["tick"])
            role_switched = bool(events[idx_g].get("is_guitar_crossover", False)) != bool(
                events[idx_g - 1].get("is_guitar_crossover", False)
            )
            if role_switched or (cur_t - prev_rel_t) >= GRID_4TH:
                ignore_gap_flags[idx_g] = True
                cur_pid += 1
                seg_list.append([idx_g])
            elif (cur_t // SECTION_WINDOW_TICKS) != (prev_t // SECTION_WINDOW_TICKS):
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

            if 2 <= len(uniq_p) <= 5 and (uniq_p[-1] - uniq_p[0]) <= 12:
                lane_off = (5 - len(uniq_p)) // 2
                p_map = {p_val: int(np.clip(lane_off + k_i, 0, 4)) for k_i, p_val in enumerate(uniq_p)}
                for idx_s in seg_indices:
                    bass_event_priors[idx_s] = p_map.get(int(events[idx_s]["pitches"][0]), 2)
            elif len(seg_p) >= 4 and len(uniq_p) > 1:
                q_seg = np.quantile(seg_p, q_probs)
                for idx_s in seg_indices:
                    p0 = int(events[idx_s]["pitches"][0])
                    bass_event_priors[idx_s] = int(np.clip(np.searchsorted(q_seg, p0, side="right"), 0, 4))
            else:
                for idx_s in seg_indices:
                    p0 = int(events[idx_s]["pitches"][0])
                    bass_event_priors[idx_s] = 1 if float(p0) <= global_median_pitch else 2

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
        alpha = 1.5
        wrap_discount = 0.4
        epsilon = 60.0

        first_is_comp = bool(events[0].get("is_guitar_crossover", False))
        for s in range(5):
            u0 = float(abs(s - bass_event_priors[0]))
            if first_is_comp and s == 0:
                u0 += 1e6
            if (0 in final_two_companion_set) and s < 2:
                u0 += 1e6
            dp[0, s] = u0

        for t in range(1, n_events):
            dt = int(events[t]["tick"]) - int(events[t - 1]["tick"])
            dt_pen = max(float(dt), epsilon)
            is_ignore_gap = ignore_gap_flags[t]
            p_t = int(events[t]["pitches"][0])
            p_prev = int(events[t - 1]["pitches"][0])
            prior_s = bass_event_priors[t]
            dp_pitch = p_t - p_prev
            local_span = abs(dp_pitch)
            t_is_comp = bool(events[t].get("is_guitar_crossover", False))
            t_in_final_two = t in final_two_companion_set
            t_is_reentry = t in reentry_real_bass_set

            for s in range(5):
                unary_cost = float(abs(s - prior_s))
                if t_is_comp and s == 0:
                    unary_cost += 1e6
                if t_in_final_two and s < 2:
                    unary_cost += 1e6
                if t_is_reentry and s not in (0, 1):
                    unary_cost += 1e6
                for prev_s in range(5):
                    if dp[t - 1, prev_s] == np.inf:
                        continue
                    dist_scale = 0.25 if is_ignore_gap else 1.0
                    trans_cost = (dist_scale * alpha) * ((s - prev_s) ** 2) / dt_pen
                    is_clean_wrap = (
                        (dp_pitch > 0 and prev_s == 4 and s in (1, 2))
                        or (dp_pitch < 0 and prev_s == 0 and s in (2, 3))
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
                            if prev_s == 4 and s in (1, 2):
                                trans_cost = wrap_discount * ((s - prev_s) ** 2) / dt_pen
                            else:
                                trans_cost += 50.0
                                if s == prev_s:
                                    trans_cost += 1e6
                    else:
                        if s >= prev_s:
                            if prev_s == 0 and s in (2, 3):
                                trans_cost = wrap_discount * ((s - prev_s) ** 2) / dt_pen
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
            max_allowed_lane = 1 if (idx_e in reentry_real_bass_set) else 4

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

    for i, note in enumerate(events):
        t_cur = int(note["tick"])
        dur = int(note.get("raw_dur", TAP_GATE_TICKS))
        loc_bpm = float(note.get("local_bpm", global_bpm))
        dt_to_next = (int(events[i + 1]["tick"]) - t_cur) if (i + 1 < len(events)) else None

        final_L, is_sustain, was_trip160 = compute_cat_sustain_duration(
            raw_dur=dur,
            dt_to_next=dt_to_next,
            local_bpm=loc_bpm,
            difficulty="Expert",
        )
        if was_trip160:
            triplet_160_clamped_count += 1

        s_lane = int(viterbi_lanes[i]) if i < len(viterbi_lanes) else 0
        lanes = [s_lane]
        playable_gem_count += 1

        if is_sustain:
            sustain_event_count += 1
            sustain_note_count += 1

        is_hopo = False
        hopo_thresh = int(note.get("hopo_threshold_ticks", 160))
        cur_attack_rms = float(note.get("attack_rms", 1.0))
        is_legato_bass = bool(note.get("is_legato_shift", False))

        if i > 0:
            dt = t_cur - prev_tick
            same_lane = lanes == prev_lanes
            attack_ratio = cur_attack_rms / max(prev_attack_rms, 1e-6)
            dp_semitones = int(note["pitches"][0]) - int(events[i - 1]["pitches"][0])
            is_repluck = bool(note.get("is_pocket_repluck", False))

            if same_lane or dt <= 0 or dt > GRID_8TH:
                is_hopo = False
                consec_hopos = 0
            elif dt <= hopo_thresh:
                if is_repluck or consec_hopos >= MAX_CONSECUTIVE_HOPOS or attack_ratio >= 1.35:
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

        note_events.append(
            NoteEvent(
                t=t_cur,
                n=EXPERT_PITCHES[s_lane],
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
                "is_trill": False,
                "is_banjo": False,
                "is_hook": False,
                "riff_cluster_id": note.get("riff_cluster_id"),
            }
        )
        prev_tick = t_cur
        prev_lanes = lanes
        prev_attack_rms = cur_attack_rms
        prev_was_hopo = is_hopo

    reduced_events, diff_counts = reduce_5lane_difficulties(
        resolved_events,
        min_sustain_ticks=min_sustain_ticks,
        sustain_gap_ticks=sustain_gap_ticks,
        tk=tk,
        ch=ch,
        medium_mode=medium_mode,
        global_bpm=global_bpm,
    )
    note_events.extend(reduced_events)

    max_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else 0
    od_events, od_count = generate_overdrive_phrases(
        [ev["tick"] for ev in resolved_events], max_tick=max_tick, tk=tk, ch=ch
    )
    note_events.extend(od_events)

    note_events.sort(key=lambda e: (e.t, int(getattr(e, "n", 0))))
    track_score = EventList(note_events, duration=max_tick)

    stats = {
        "onset_events": len(events),
        "single_notes": len(events),
        "chords": 0,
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
        "trill_lanes": 0,
        "strum_lanes": 0,
        "min_sustain_ticks": min_sustain_ticks,
        "sustain_gap_ticks": sustain_gap_ticks,
        "section_count": bass_seg_count,
        "difficulties": diff_counts,
    }
    return track_score, hopo_count, 0, stats
