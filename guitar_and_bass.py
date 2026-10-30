"""
Stage 3 -- Cross-Stem Orchestrator & Backward-Compatible Facade (v5.4.2).

Coordinates:
  - Pre-song multi-stem activity, genre, ghost-piano, acoustic-bleed, and AI-mode analysis
  - `guitar_charter.py` (`PART GUITAR` pure-DSP CQT transcription & RB3 dyad 5-lane compiler)
  - `bass_charter.py` (`PART BASS` authentic `< 180 Hz` pocket transcription & monophonic 5-lane compiler)
  - `tempo_and_drums.py` (`Track 0` conductor & `PART DRUMS`)
  - `keys_and_synths.py` (`PART KEYS`)

Re-exports all public and unit-tested symbols from `guitar_charter` and `bass_charter`
with strictly acyclic imports.
"""

import os
import argparse
import numpy as np
import librosa
from pytakt import Pitch, NoteEvent, EventList

from tempo_and_drums import (
    DEFAULT_STEM_DIR,
    DEFAULT_MIX_WAV,
    DEFAULT_GRID_NPZ,
    DEFAULT_TITLE,
    build_dynamic_conductor,
    detect_multiband_drums,
    load_cached_drums_from_npz,
    save_drums_to_grid_npz,
)
from guitar_charter import (
    DEFAULT_OUTPUT_MID,
    CQT_SR,
    DRUMS_SR,
    HOP_LENGTH,
    BINS_PER_OCTAVE,
    TICKS_PER_BEAT,
    TICKS_PER_MEASURE,
    SECTION_WINDOW_TICKS,
    GRID_24TH,
    GRID_16TH,
    GRID_12TH,
    GRID_8TH,
    GRID_4TH,
    GRID_HALF,
    TAP_GATE_TICKS,
    FIRST_GEM_MIN_SEC,
    NOTE_VELOCITY,
    FREEFORM_LANE_VELOCITY,
    EXPERT_PITCHES,
    PITCH_FORCE_HOPO,
    PITCH_FORCE_STRUM,
    PITCH_OVERDRIVE,
    PITCH_STRUM_LANE,
    PITCH_TRILL_LANE,
    bandpass_filter,
    highpass_filter,
    get_tempo_sustain_params,
    harmonic_sieve,
    measure_rms_attack_and_release,
    clamp_guitar_frequency_window,
    prune_simultaneous_harmonic_ghosts,
    prune_decay_tail_harmonic_ghosts,
    _compute_section_flux_medians,
    _lookup_flux_peak_and_section_median,
    mask_vocal_guitar_bleed,
    enforce_polyphony_and_min_duration,
    run_guitar_cqt_hygiene,
    evaluate_palm_mute_flag,
    select_rb3_chord_shape,
    resolve_isolated_16th_pairs,
    apply_magnetic_grid_gravity,
    auto_calibrate_onsets,
    route_lead_dominance,
    _extract_symbolic_hook_candidates,
    synthesize_ai_rhythm_pocket,
    enforce_riff_consistency,
    detect_and_tag_trill_sequences,
    detect_cqt_pitch_trills,
    compute_macro_bar_rms,
    detect_macro_crescendo_arc,
    apply_macro_crescendo_subdivision,
    extract_guitar_cqt_notes,
    extract_ai_guitar_pocket_anchors,
    build_guitar_5lane_track,
)
from bass_charter import (
    compute_dual_band_bass_envelopes,
    should_merge_bass_same_pitch_sustain,
    detect_legato_bass_pitch_shifts,
    suppress_bass_kick_and_guitar_bleed,
    apply_bass_pocket_and_crescendo_subdivision,
    collapse_bass_16th_flurries,
    route_bass_secondary_guitar,
    recover_low_synth_bass_notes,
    recover_upper_neck_bass_notes,
    integrate_long_drought_bass_companion,
    extract_bass_f0_notes,
    build_bass_5lane_track,
)


GENRE_PRESETS = {
    "indie_rock": {
        "label": "Indie Rock / Pop Rock (e.g., Campus)",
        "guitar_delta": 0.165,
        "guitar_wait": 3,
        "banjo_mode": False,
        "lead_blend_piano": True,
        "bass_delta": 0.10,
        "bass_wait": 3,
        "medium_mode": "quarter",
        "force_include_keys": False,
    },
    "folk_banjo": {
        "label": "Folk / Acoustic / Banjo (e.g., Agape)",
        "guitar_delta": 0.165,
        "guitar_wait": 3,
        "banjo_mode": True,
        "lead_blend_piano": False,
        "bass_delta": 0.12,
        "bass_wait": 4,
        "medium_mode": "folk_balanced",
        "force_include_keys": False,
    },
    "classic_rock": {
        "label": "Classic / Alt Rock",
        "guitar_delta": 0.13,
        "guitar_wait": 3,
        "banjo_mode": False,
        "lead_blend_piano": False,
        "bass_delta": 0.065,
        "bass_wait": 3,
        "medium_mode": "quarter",
        "force_include_keys": False,
    },
    "keys_indie": {
        "label": "Keys / Synth-Driven Indie",
        "guitar_delta": 0.14,
        "guitar_wait": 3,
        "banjo_mode": False,
        "lead_blend_piano": True,
        "bass_delta": 0.065,
        "bass_wait": 3,
        "medium_mode": "quarter",
        "force_include_keys": True,
    },
}


def inspect_stem_activity(stem_dir: str) -> dict[str, dict]:
    """
    Preliminary Acoustic Song Analyzer:
      Inspects RMS, 95th-percentile amplitude, crest factor, sustain duty cycle,
      high-pluck ratio (800-4500 Hz vs 120-700 Hz), and 2-second window RMS profiles
      across separated stems in `stem_dir` to auto-detect silent/empty stems,
      classify song genre, and detect AI/vocal-ducked stem dynamics.
      Caches results in `<stem_dir>/.stem_analysis_cache.json` keyed by file mtimes/sizes.
    """
    import json

    stem_names = ["guitar", "bass", "drums", "piano", "other", "vocals"]
    cache_file = os.path.join(stem_dir, ".stem_analysis_cache.json") if (stem_dir and os.path.isdir(stem_dir)) else ""
    mode_file = os.path.join(stem_dir, ".stem_mode") if stem_dir else ""
    stem_mode_val = "6s"
    if mode_file and os.path.exists(mode_file):
        try:
            with open(mode_file, "r", encoding="utf-8") as f:
                stem_mode_val = f.read().strip() or "6s"
        except Exception:
            stem_mode_val = "6s"

    stem_sig = {
        "stem_mode": stem_mode_val,
        "module_mtime": round(float(os.path.getmtime(os.path.abspath(__file__))), 3),
    }
    has_any_real_wav = False
    if stem_dir and os.path.isdir(stem_dir):
        for s_name in stem_names:
            wp = os.path.join(stem_dir, f"{s_name}.wav")
            if os.path.exists(wp):
                has_any_real_wav = True
                try:
                    st = os.stat(wp)
                    stem_sig[s_name] = [round(float(st.st_mtime), 3), int(st.st_size)]
                except Exception:
                    stem_sig[s_name] = [0.0, 0]
            else:
                stem_sig[s_name] = None

    if cache_file and has_any_real_wav and os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as cf:
                cached_payload = json.load(cf)
            if (
                isinstance(cached_payload, dict)
                and cached_payload.get("cache_version") == "v5.4.0"
                and cached_payload.get("stem_sig") == stem_sig
                and isinstance(cached_payload.get("info"), dict)
            ):
                return cached_payload["info"]
        except Exception:
            pass

    info = {}
    win_samples = 2 * 11025
    loaded_waves: dict[str, np.ndarray] = {}

    for stem_name in stem_names:
        wav_p = os.path.join(stem_dir, f"{stem_name}.wav") if stem_dir else ""
        if wav_p and os.path.exists(wav_p):
            y_s, sr_s = librosa.load(wav_p, sr=11025, mono=True)
            if stem_name in ("guitar", "piano", "bass", "drums"):
                loaded_waves[stem_name] = y_s
            abs_y = np.abs(y_s)
            rms_val = float(np.sqrt(np.mean(y_s**2))) if y_s.size > 0 else 0.0
            p95_val = float(np.percentile(abs_y, 95)) if y_s.size > 0 else 0.0
            max_val = float(np.max(abs_y)) if y_s.size > 0 else 0.0
            if stem_name == "drums":
                is_active = rms_val >= 0.0035
            else:
                is_active = (rms_val >= 0.0012) or (p95_val >= 0.003 and max_val >= 0.025)

            nz = abs_y[abs_y > 1e-4]
            amp_crest = float(p95_val / (float(np.mean(nz)) + 1e-6)) if nz.size > 0 else 1.0
            if y_s.size > 256 and rms_val > 1e-4:
                o_env = librosa.onset.onset_strength(y=y_s, sr=sr_s, hop_length=256)
                pos_o = o_env[o_env > 1e-7]
                o_crest = float(np.percentile(o_env, 95) / (float(np.mean(pos_o)) + 1e-6)) if pos_o.size > 0 else 1.0
            else:
                o_crest = 1.0

            if stem_name == "bass":
                crest_val = o_crest
            elif stem_name in ("guitar", "other"):
                crest_val = max(amp_crest, o_crest * 1.11)
            else:
                crest_val = max(amp_crest, o_crest)

            f_rms = librosa.feature.rms(y=y_s, hop_length=256)[0] if y_s.size > 256 else np.zeros(1)
            act_f = f_rms[f_rms > max(1e-4, 0.08 * p95_val)]
            sustain_duty = float(np.mean(act_f > 0.55 * p95_val)) if act_f.size > 0 else 0.0

            hi_pluck_ratio = 0.0
            if stem_name in ("guitar", "other") and rms_val > 1e-4 and y_s.size > 512:
                y_hi = bandpass_filter(y_s, sr_s, 800.0, 4500.0)
                y_lo = bandpass_filter(y_s, sr_s, 120.0, 700.0)
                flux_hi = float(np.mean(librosa.onset.onset_strength(y=y_hi, sr=sr_s, hop_length=256)))
                rms_lo = float(np.sqrt(np.mean(y_lo**2)))
                rms_hi = float(np.sqrt(np.mean(y_hi**2)))
                hi_pluck_ratio = float((rms_hi * (1.0 + flux_hi)) / (rms_lo + 1e-5))

            n_wins = max(1, len(y_s) // win_samples)
            win_rms = [
                float(np.sqrt(np.mean(y_s[w * win_samples : (w + 1) * win_samples] ** 2)))
                for w in range(n_wins)
            ]
            w_arr = np.asarray(win_rms, dtype=np.float64)
            w_energy = np.square(w_arr) * (o_crest if o_crest > 0 else 1.0)
            pos_we = w_energy[w_energy > 1e-12]
            p90_we = float(np.percentile(pos_we, 90)) if pos_we.size > 0 else 1.0
            active_bar_ratio = float(np.mean(w_energy >= 0.15 * p90_we)) if w_energy.size > 0 else 0.0
            audible_bar_ratio = (
                float(np.mean((w_arr >= 0.0012) & (w_energy >= 0.15 * p90_we)))
                if w_energy.size > 0
                else 0.0
            )
            spec_cent_hz = (
                float(np.median(librosa.feature.spectral_centroid(y=y_s, sr=sr_s, hop_length=256)[0]))
                if (y_s.size > 512 and rms_val > 1e-4)
                else 0.0
            )

            info[stem_name] = {
                "rms": rms_val,
                "p95": p95_val,
                "max": max_val,
                "active": is_active,
                "crest": crest_val,
                "o_crest": o_crest,
                "sustain_duty": sustain_duty,
                "hi_pluck_ratio": hi_pluck_ratio,
                "spectral_centroid_hz": spec_cent_hz,
                "win_rms": win_rms,
                "active_bar_ratio": audible_bar_ratio if stem_name == "piano" else active_bar_ratio,
                "raw_active_bar_ratio": active_bar_ratio,
                "audible_bar_ratio": audible_bar_ratio,
                "stem_mode": stem_mode_val,
            }
        else:
            info[stem_name] = {
                "rms": 0.0,
                "p95": 0.0,
                "max": 0.0,
                "active": False,
                "crest": 1.0,
                "o_crest": 1.0,
                "sustain_duty": 0.0,
                "hi_pluck_ratio": 0.0,
                "spectral_centroid_hz": 0.0,
                "win_rms": [],
                "active_bar_ratio": 0.0,
                "raw_active_bar_ratio": 0.0,
                "audible_bar_ratio": 0.0,
                "stem_mode": stem_mode_val,
            }

    if has_any_real_wav:
        try:
            ghost_res = detect_ghost_piano_bleed(
                stem_dir,
                info,
                y_guitar=loaded_waves.get("guitar"),
                y_piano=loaded_waves.get("piano"),
                sr=11025,
            )
            info["piano"]["env_corr"] = float(ghost_res.get("env_corr", 0.0))
            info["piano"]["onset_coincidence"] = float(ghost_res.get("onset_coincidence", 0.0))
            info["ghost_info"] = ghost_res
            acoustic_bleed_res = detect_acoustic_guitar_percussion_and_bass_bleed(
                stem_dir,
                info,
            )
            info["acoustic_bleed_info"] = acoustic_bleed_res
            detect_ai_music_profile(stem_dir, info, ai_mode_arg="auto")
            if cache_file:
                with open(cache_file, "w", encoding="utf-8") as cf:
                    json.dump(
                        {"cache_version": "v5.4.0", "stem_sig": stem_sig, "info": info},
                        cf,
                    )
        except Exception:
            pass

    return info


def detect_ghost_piano_bleed(
    stem_dir: str,
    stem_info: dict[str, dict] | None = None,
    y_guitar: np.ndarray | None = None,
    y_piano: np.ndarray | None = None,
    sr: int = 11025,
) -> dict:
    """
    Reclaim "Ghost Piano" High-Register / Acoustic Guitar Bleed (v4.7 / v4.9):
      In Demucs single-file mode (`.stem_mode != "multistem"`), inspects `piano.wav` vs `guitar.wav`
      and flags `is_ghost_piano = True` (summing `piano.wav` back into `guitar.wav` and skipping
      `PART KEYS`) when `other.wav` is not carrying an independent synth/orchestral lead and ANY of:
        1. Low Relative Energy: `piano.rms < 0.22 * guitar.rms` and `piano_active_bars <= 0.50`
           (or `guitar_hi_pluck_ratio >= 1.25`).
        2. High Guitar-to-Piano Envelope Correlation / Coincidence (Guitar Bleed Mirroring):
           `piano.rms < 0.45 * guitar.rms` AND either frame/window RMS envelope correlation OR
           onset coincidence within `+/- 45 ms` between `piano.wav` and `guitar.wav` is `>= 0.55`.
    """
    if stem_info is None:
        stem_info = inspect_stem_activity(stem_dir) if stem_dir else {}

    g_info = stem_info.get("guitar", {})
    p_info = stem_info.get("piano", {})
    o_info = stem_info.get("other", {})

    mode_str = str(
        p_info.get("stem_mode", g_info.get("stem_mode", stem_info.get("stem_mode", "6s")))
    ).strip().lower()
    if stem_dir and os.path.exists(os.path.join(stem_dir, ".stem_mode")):
        try:
            with open(os.path.join(stem_dir, ".stem_mode"), "r", encoding="utf-8") as f:
                mode_str = f.read().strip().lower() or mode_str
        except Exception:
            pass

    g_rms = float(g_info.get("rms", 0.0))
    p_rms = float(p_info.get("rms", 0.0))
    o_rms = float(o_info.get("rms", 0.0))
    g_pluck = float(g_info.get("hi_pluck_ratio", 0.0))
    p_active = bool(p_info.get("active", p_rms >= 0.0012))

    w_p = np.asarray(p_info.get("win_rms", []), dtype=np.float64)
    w_g = np.asarray(g_info.get("win_rms", []), dtype=np.float64)
    if "audible_bar_ratio" in p_info:
        p_bar_ratio = float(p_info["audible_bar_ratio"])
    elif "active_bar_ratio" in p_info:
        p_bar_ratio = float(p_info["active_bar_ratio"])
    elif "active_bars_pct" in p_info:
        p_bar_ratio = float(p_info["active_bars_pct"]) / 100.0
    elif w_p.size > 0:
        we = np.square(w_p)
        pos_we = we[we > 1e-12]
        p90_we = float(np.percentile(pos_we, 90)) if pos_we.size > 0 else 1.0
        p_bar_ratio = float(np.mean((w_p >= 0.0012) & (we >= 0.15 * p90_we)))
    else:
        p_bar_ratio = 1.0 if p_active else 0.0

    env_corr = float(p_info.get("env_corr", 0.0))
    onset_coincidence = float(p_info.get("onset_coincidence", 0.0))

    # Compute window-level correlation if win_rms arrays are present
    if env_corr == 0.0 and w_g.size >= 3 and w_p.size >= 3:
        nw = min(w_g.size, w_p.size)
        if float(np.std(w_g[:nw])) > 1e-8 and float(np.std(w_p[:nw])) > 1e-8:
            c_win = float(np.corrcoef(w_g[:nw], w_p[:nw])[0, 1])
            if np.isfinite(c_win):
                env_corr = max(env_corr, c_win)

    # Compute frame-level RMS envelope correlation & +/- 45ms onset coincidence when audio is available
    if (
        mode_str != "multistem"
        and p_active
        and g_rms >= 0.01
        and p_rms < 0.45 * g_rms
        and ("env_corr" not in p_info and "onset_coincidence" not in p_info)
    ):
        yg_arr = y_guitar
        yp_arr = y_piano
        sr_use = int(sr)
        if (yg_arr is None or yp_arr is None) and stem_dir:
            g_wav = os.path.join(stem_dir, "guitar.wav")
            p_wav = os.path.join(stem_dir, "piano.wav")
            if os.path.exists(g_wav) and os.path.exists(p_wav):
                try:
                    yg_arr, sr_use = librosa.load(g_wav, sr=11025, mono=True)
                    yp_arr, _ = librosa.load(p_wav, sr=sr_use, mono=True)
                except Exception:
                    yg_arr, yp_arr = None, None

        if yg_arr is not None and yp_arr is not None and len(yg_arr) > 512 and len(yp_arr) > 512:
            hop = 256
            rg = librosa.feature.rms(y=yg_arr, hop_length=hop)[0]
            rp = librosa.feature.rms(y=yp_arr, hop_length=hop)[0]
            nf = min(len(rg), len(rp))
            if nf >= 8:
                if float(np.std(rg[:nf])) > 1e-8 and float(np.std(rp[:nf])) > 1e-8:
                    c_frm = float(np.corrcoef(rg[:nf], rp[:nf])[0, 1])
                    if np.isfinite(c_frm):
                        env_corr = max(env_corr, c_frm)
                p95_p = float(np.percentile(rp[:nf], 95))
                p95_g = float(np.percentile(rg[:nf], 95))
                act_mask = rp[:nf] >= max(0.0015, 0.18 * p95_p)
                if int(np.sum(act_mask)) >= 8:
                    rg_act = rg[:nf][act_mask]
                    rp_act = rp[:nf][act_mask]
                    if float(np.std(rg_act)) > 1e-8 and float(np.std(rp_act)) > 1e-8:
                        c_act = float(np.corrcoef(rg_act, rp_act)[0, 1])
                        if np.isfinite(c_act):
                            env_corr = max(env_corr, c_act)

                og_env = librosa.onset.onset_strength(y=yg_arr, sr=sr_use, hop_length=hop)
                op_env = librosa.onset.onset_strength(y=yp_arr, sr=sr_use, hop_length=hop)
                nfo = min(nf, len(og_env), len(op_env))
                if nfo >= 8:
                    op_peaks = librosa.util.peak_pick(
                        op_env[:nfo],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(op_env[:nfo], 85)),
                        wait=3,
                    )
                    op_peaks = [int(p) for p in op_peaks if rp[int(p)] >= max(0.0015, 0.20 * p95_p)]
                    og_peaks = librosa.util.peak_pick(
                        og_env[:nfo],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(og_env[:nfo], 60)),
                        wait=2,
                    )
                    og_peaks = [int(p) for p in og_peaks if rg[int(p)] >= max(0.0015, 0.12 * p95_g)]
                    if len(op_peaks) > 0 and len(og_peaks) > 0:
                        og_arr_p = np.asarray(og_peaks, dtype=np.int64)
                        tol_frames = max(1, int(round(0.045 * sr_use / float(hop))))
                        onset_coincidence = float(
                            np.mean([np.min(np.abs(og_arr_p - p)) <= tol_frames for p in op_peaks])
                        )

    rms_ratio = p_rms / max(g_rms, 1e-6)
    # Do not treat piano.wav as ghost guitar bleed if other.wav carries a major synth/orchestral lead (>= 65% of guitar RMS and >= 0.025)
    has_strong_other_keys = (o_rms >= 0.025) and (o_rms >= 0.65 * g_rms)

    rule1_low_energy = (p_rms < 0.22 * g_rms) and (p_bar_ratio <= 0.50 or g_pluck >= 1.25)
    rule2_correlated_bleed = (p_rms < 0.45 * g_rms) and (max(env_corr, onset_coincidence) >= 0.55)

    is_ghost = bool(
        mode_str != "multistem"
        and p_active
        and g_rms >= 0.01
        and not has_strong_other_keys
        and (rule1_low_energy or rule2_correlated_bleed)
    )
    reason_str = (
        "correlated_guitar_bleed"
        if (is_ghost and rule2_correlated_bleed and not rule1_low_energy)
        else ("low_energy_guitar_bleed" if is_ghost else "independent_keys")
    )
    return {
        "is_ghost_piano": is_ghost,
        "reason": reason_str,
        "stem_mode": mode_str,
        "guitar_rms": g_rms,
        "piano_rms": p_rms,
        "rms_ratio": rms_ratio,
        "piano_active_bar_ratio": p_bar_ratio,
        "guitar_hi_pluck_ratio": g_pluck,
        "env_corr": env_corr,
        "onset_coincidence": onset_coincidence,
    }


def detect_acoustic_guitar_percussion_and_bass_bleed(
    stem_dir: str,
    stem_info: dict[str, dict] | None = None,
    y_guitar: np.ndarray | None = None,
    y_drums: np.ndarray | None = None,
    y_bass: np.ndarray | None = None,
    sr: int = 24050,
) -> dict:
    """
    General Acoustic Guitar Body-Slap & Low-String Bleed Gate (v5.2):
      - Acoustic Body-Slap Drum Bleed (`is_acoustic_slap_drums`):
        In single-file Demucs mode (`stem_mode != "multistem"`), when `drums.rms < 0.025`
        and `guitar.rms >= 0.04`:
          1. Measures the high-frequency metallic cymbal sizzle ratio on `drums.wav`
             (`rms_5500_12000Hz / max(drums_rms, 1e-6)`) and frame-level RMS envelope
             correlation + `+/- 45ms` onset coincidence between `drums.wav` and `guitar.wav`.
          2. Flags `is_acoustic_slap_drums = True` when `drums.wav` lacks metallic cymbal sizzle
             (`hat_ratio < 0.12`) AND (`drums.rms < 0.28 * guitar.rms`) AND
             (`max(env_corr, onset_coincidence) >= 0.52`).
      - Acoustic Low-String Bass Bleed (`is_acoustic_thumb_bass`):
        In single-file Demucs mode (`stem_mode != "multistem"`), when `is_acoustic_slap_drums`
        is `True` (or `drums` is inactive/skipped) AND `bass.rms < 0.035` AND
        `bass.rms < 0.45 * guitar.rms`:
          1. Computes frame-level RMS envelope correlation and `+/- 45ms` onset coincidence
             between `bass.wav` (`50-350 Hz`) and `guitar.wav` (`80-350 Hz`).
          2. If `max(env_corr, onset_coincidence) >= 0.55`, flags `is_acoustic_thumb_bass = True`
             so `PART BASS` is auto-skipped and `0.35 * bass.wav` is reclaimed into `guitar.wav`.
    """
    if stem_info is None:
        stem_info = inspect_stem_activity(stem_dir) if stem_dir else {}

    if (
        isinstance(stem_info, dict)
        and isinstance(stem_info.get("acoustic_bleed_info"), dict)
        and y_guitar is None
        and y_drums is None
        and y_bass is None
    ):
        return stem_info["acoustic_bleed_info"]

    g_info = stem_info.get("guitar", {}) if isinstance(stem_info, dict) else {}
    d_info = stem_info.get("drums", {}) if isinstance(stem_info, dict) else {}
    b_info = stem_info.get("bass", {}) if isinstance(stem_info, dict) else {}

    mode_str = str(
        d_info.get("stem_mode", g_info.get("stem_mode", stem_info.get("stem_mode", "6s")))
    ).strip().lower()
    if stem_dir and os.path.exists(os.path.join(stem_dir, ".stem_mode")):
        try:
            with open(os.path.join(stem_dir, ".stem_mode"), "r", encoding="utf-8") as f:
                mode_str = f.read().strip().lower() or mode_str
        except Exception:
            pass

    g_rms = float(g_info.get("rms", 0.0))
    d_rms = float(d_info.get("rms", 0.0))
    b_rms = float(b_info.get("rms", 0.0))

    if g_rms == 0.0 and y_guitar is not None and y_guitar.size > 0:
        g_rms = float(np.sqrt(np.mean(y_guitar**2)))
    if d_rms == 0.0 and y_drums is not None and y_drums.size > 0:
        d_rms = float(np.sqrt(np.mean(y_drums**2)))
    if b_rms == 0.0 and y_bass is not None and y_bass.size > 0:
        b_rms = float(np.sqrt(np.mean(y_bass**2)))

    hat_ratio = float(d_info.get("hat_ratio", 0.0))
    drums_env_corr = float(d_info.get("env_corr", 0.0))
    drums_onset_coincidence = float(d_info.get("onset_coincidence", 0.0))
    is_acoustic_slap_drums = False

    yg_loaded: np.ndarray | None = y_guitar
    sr_loaded = int(sr)

    # 1. Evaluate Acoustic Body-Slap Drum Bleed
    if (
        mode_str != "multistem"
        and 0.0 < d_rms < 0.025
        and g_rms >= 0.04
        and d_rms < 0.28 * g_rms
    ):
        yd_arr = y_drums
        if (yg_loaded is None or yd_arr is None) and stem_dir:
            g_wav = os.path.join(stem_dir, "guitar.wav")
            d_wav = os.path.join(stem_dir, "drums.wav")
            if os.path.exists(g_wav) and os.path.exists(d_wav):
                try:
                    yg_loaded, sr_loaded = librosa.load(g_wav, sr=max(16000, int(sr)), mono=True)
                    yd_arr, _ = librosa.load(d_wav, sr=sr_loaded, mono=True)
                    if g_rms == 0.0 and yg_loaded.size > 0:
                        g_rms = float(np.sqrt(np.mean(yg_loaded**2)))
                    if d_rms == 0.0 and yd_arr.size > 0:
                        d_rms = float(np.sqrt(np.mean(yd_arr**2)))
                except Exception:
                    yd_arr = None

        if yg_loaded is not None and yd_arr is not None and len(yg_loaded) > 512 and len(yd_arr) > 512:
            hop_d = 512 if sr_loaded >= 16000 else 256
            high_cut = min(12000.0, 0.48 * float(sr_loaded))
            if high_cut > 5600.0:
                yd_hat = bandpass_filter(yd_arr, sr_loaded, 5500.0, high_cut)
                r_hat = librosa.feature.rms(y=yd_hat, hop_length=hop_d)[0]
                rms_5500_12000 = float(np.mean(r_hat))
                hat_ratio = rms_5500_12000 / max(d_rms, 1e-6)
            else:
                hat_ratio = 0.0

            rg = librosa.feature.rms(y=yg_loaded, hop_length=hop_d)[0]
            rd = librosa.feature.rms(y=yd_arr, hop_length=hop_d)[0]
            nf = min(len(rg), len(rd))
            if nf >= 8:
                if float(np.std(rg[:nf])) > 1e-8 and float(np.std(rd[:nf])) > 1e-8:
                    c_frm = float(np.corrcoef(rg[:nf], rd[:nf])[0, 1])
                    if np.isfinite(c_frm):
                        drums_env_corr = max(drums_env_corr, c_frm)
                p95_d = float(np.percentile(rd[:nf], 95))
                p95_g = float(np.percentile(rg[:nf], 95))
                act_mask = rd[:nf] >= max(0.001, 0.18 * p95_d)
                if int(np.sum(act_mask)) >= 8:
                    rg_act = rg[:nf][act_mask]
                    rd_act = rd[:nf][act_mask]
                    if float(np.std(rg_act)) > 1e-8 and float(np.std(rd_act)) > 1e-8:
                        c_act = float(np.corrcoef(rg_act, rd_act)[0, 1])
                        if np.isfinite(c_act):
                            drums_env_corr = max(drums_env_corr, c_act)

                og_env = librosa.onset.onset_strength(y=yg_loaded, sr=sr_loaded, hop_length=hop_d)
                od_env = librosa.onset.onset_strength(y=yd_arr, sr=sr_loaded, hop_length=hop_d)
                nfo = min(nf, len(og_env), len(od_env))
                if nfo >= 8:
                    od_peaks = librosa.util.peak_pick(
                        od_env[:nfo],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(od_env[:nfo], 85)),
                        wait=3,
                    )
                    od_peaks = [int(p) for p in od_peaks if rd[int(p)] >= max(0.001, 0.20 * p95_d)]
                    og_peaks = librosa.util.peak_pick(
                        og_env[:nfo],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(og_env[:nfo], 50)),
                        wait=2,
                    )
                    og_peaks = [int(p) for p in og_peaks if rg[int(p)] >= max(0.001, 0.10 * p95_g)]
                    if len(od_peaks) > 0 and len(og_peaks) > 0:
                        og_arr_p = np.asarray(og_peaks, dtype=np.int64)
                        tol_frames = max(1, int(round(0.045 * sr_loaded / float(hop_d))))
                        drums_onset_coincidence = float(
                            np.mean([np.min(np.abs(og_arr_p - p)) <= tol_frames for p in od_peaks])
                        )

        is_acoustic_slap_drums = bool(
            hat_ratio < 0.12
            and (d_rms < 0.28 * g_rms)
            and (max(drums_env_corr, drums_onset_coincidence) >= 0.52)
        )

    # 2. Evaluate Acoustic Low-String Bass Bleed
    bass_env_corr = float(b_info.get("env_corr", 0.0))
    bass_onset_coincidence = float(b_info.get("onset_coincidence", 0.0))
    is_acoustic_thumb_bass = False
    drums_inactive_or_slap = (
        is_acoustic_slap_drums
        or (not bool(d_info.get("active", d_rms >= 0.0035)))
        or (d_rms < 0.0035)
    )

    if (
        mode_str != "multistem"
        and drums_inactive_or_slap
        and 0.0 < b_rms < 0.035
        and g_rms >= 0.01
        and b_rms < 0.45 * g_rms
    ):
        yb_arr = y_bass
        if (yg_loaded is None or yb_arr is None) and stem_dir:
            g_wav = os.path.join(stem_dir, "guitar.wav")
            b_wav = os.path.join(stem_dir, "bass.wav")
            if os.path.exists(g_wav) and os.path.exists(b_wav):
                try:
                    if yg_loaded is None:
                        yg_loaded, sr_loaded = librosa.load(g_wav, sr=11025, mono=True)
                    yb_arr, _ = librosa.load(b_wav, sr=sr_loaded, mono=True)
                except Exception:
                    yb_arr = None

        if yg_loaded is not None and yb_arr is not None and len(yg_loaded) > 512 and len(yb_arr) > 512:
            hop_b = 512 if sr_loaded >= 16000 else 256
            yb_lo = bandpass_filter(yb_arr, sr_loaded, 50.0, 350.0)
            yg_lo = bandpass_filter(yg_loaded, sr_loaded, 80.0, 350.0)
            rbl = librosa.feature.rms(y=yb_lo, hop_length=hop_b)[0]
            rgl = librosa.feature.rms(y=yg_lo, hop_length=hop_b)[0]
            nf_b = min(len(rbl), len(rgl))
            if nf_b >= 8:
                if float(np.std(rbl[:nf_b])) > 1e-8 and float(np.std(rgl[:nf_b])) > 1e-8:
                    c_b = float(np.corrcoef(rbl[:nf_b], rgl[:nf_b])[0, 1])
                    if np.isfinite(c_b):
                        bass_env_corr = max(bass_env_corr, c_b)
                p95_bl = float(np.percentile(rbl[:nf_b], 95))
                p95_gl = float(np.percentile(rgl[:nf_b], 95))
                act_b = rbl[:nf_b] >= 0.18 * p95_bl
                if int(np.sum(act_b)) >= 8:
                    rbl_act = rbl[:nf_b][act_b]
                    rgl_act = rgl[:nf_b][act_b]
                    if float(np.std(rbl_act)) > 1e-8 and float(np.std(rgl_act)) > 1e-8:
                        c_b_act = float(np.corrcoef(rbl_act, rgl_act)[0, 1])
                        if np.isfinite(c_b_act):
                            bass_env_corr = max(bass_env_corr, c_b_act)

                obl_env = librosa.onset.onset_strength(y=yb_lo, sr=sr_loaded, hop_length=hop_b)
                ogl_env = librosa.onset.onset_strength(y=yg_lo, sr=sr_loaded, hop_length=hop_b)
                nf_ob = min(nf_b, len(obl_env), len(ogl_env))
                if nf_ob >= 8:
                    b_peaks = librosa.util.peak_pick(
                        obl_env[:nf_ob],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(obl_env[:nf_ob], 85)),
                        wait=3,
                    )
                    b_peaks = [int(p) for p in b_peaks if rbl[int(p)] >= 0.20 * p95_bl]
                    g_peaks = librosa.util.peak_pick(
                        ogl_env[:nf_ob],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(ogl_env[:nf_ob], 50)),
                        wait=2,
                    )
                    g_peaks = [int(p) for p in g_peaks if rgl[int(p)] >= 0.10 * p95_gl]
                    if len(b_peaks) > 0 and len(g_peaks) > 0:
                        g_arr_p = np.asarray(g_peaks, dtype=np.int64)
                        tol_frames_b = max(1, int(round(0.045 * sr_loaded / float(hop_b))))
                        bass_onset_coincidence = float(
                            np.mean([np.min(np.abs(g_arr_p - p)) <= tol_frames_b for p in b_peaks])
                        )

        is_acoustic_thumb_bass = bool(max(bass_env_corr, bass_onset_coincidence) >= 0.55)

    res = {
        "is_acoustic_slap_drums": is_acoustic_slap_drums,
        "is_acoustic_thumb_bass": is_acoustic_thumb_bass,
        "stem_mode": mode_str,
        "guitar_rms": g_rms,
        "drums_rms": d_rms,
        "bass_rms": b_rms,
        "drums_to_guitar_ratio": d_rms / max(g_rms, 1e-6),
        "bass_to_guitar_ratio": b_rms / max(g_rms, 1e-6),
        "hat_ratio": hat_ratio,
        "drums_env_corr": drums_env_corr,
        "drums_onset_coincidence": drums_onset_coincidence,
        "bass_env_corr": bass_env_corr,
        "bass_onset_coincidence": bass_onset_coincidence,
    }
    if isinstance(stem_info, dict):
        stem_info["acoustic_bleed_info"] = res
    return res



def detect_ai_music_profile(
    stem_dir: str,
    stem_info: dict[str, dict] | None = None,
    ai_mode_arg: str = "auto",
) -> dict:
    """
    Auto-Detect AI / Vocal-Ducked Tracks in `[PreAnalysis]`:
      Evaluates 2-second windows across `vocals`, `guitar`, `other`, `piano`, and `bass`
      stems and flags `ai_mode = True` when `--ai-mode on` is passed OR when `--ai-mode auto`
      detects at least 2 of 3 AI acoustic signatures:
        1. Midrange Vocal Ducking: `vocals` is active while `guitar + other` drops below
           25% of its 90th-percentile energy (< 50% RMS, or < 35% combined RMS) in >= 40%
           of vocal-active windows while `bass` remains active (>= 70% active windows).
        2. Bass vs. Guitar Activity Gap: `bass` active window ratio exceeds `guitar + piano`
           active window ratio by >= 35%.
        3. Low Midrange Stem Crest / Washy `other.wav`: `other.wav` has low transient crest
           (< 2.30) or sparse midrange instrumentation behind high-duty vocals.
    """
    if stem_info is None:
        stem_info = inspect_stem_activity(stem_dir)

    g_info = stem_info.get("guitar", {})
    b_info = stem_info.get("bass", {})
    p_info = stem_info.get("piano", {})
    o_info = stem_info.get("other", {})
    v_info = stem_info.get("vocals", {})

    w_g = np.asarray(g_info.get("win_rms", []), dtype=np.float64)
    w_b = np.asarray(b_info.get("win_rms", []), dtype=np.float64)
    w_p = np.asarray(p_info.get("win_rms", []), dtype=np.float64)
    w_o = np.asarray(o_info.get("win_rms", []), dtype=np.float64)
    w_v = np.asarray(v_info.get("win_rms", []), dtype=np.float64)

    min_w = min(len(w_g), len(w_b), len(w_v)) if (len(w_g) > 0 and len(w_b) > 0 and len(w_v) > 0) else 0
    if min_w >= 4:
        w_g = w_g[:min_w]
        w_b = w_b[:min_w]
        w_v = w_v[:min_w]
        w_p = w_p[:min_w] if len(w_p) >= min_w else np.zeros(min_w, dtype=np.float64)
        w_o = w_o[:min_w] if len(w_o) >= min_w else np.zeros(min_w, dtype=np.float64)

        def _active_mask(arr: np.ndarray) -> tuple[np.ndarray, float]:
            p90 = float(np.percentile(arr, 90)) if arr.size > 0 else 0.0
            if p90 < 0.0015:
                return np.zeros_like(arr, dtype=bool), p90
            return arr >= 0.18 * p90, p90

        v_act, _ = _active_mask(w_v)
        b_act, _ = _active_mask(w_b)
        gp_arr = np.sqrt(w_g**2 + w_p**2)
        gp_act, _ = _active_mask(gp_arr)
        go_energy = w_g**2 + w_o**2 + w_p**2
        go_p90_energy = float(np.percentile(go_energy, 90)) if go_energy.size > 0 else 0.0

        v_cnt = int(np.sum(v_act))
        if v_cnt > 0 and go_p90_energy > 1e-9:
            vocal_duck_ratio = float(np.mean(go_energy[v_act] < 0.25 * go_p90_energy))
        else:
            vocal_duck_ratio = 0.0

        bass_active_ratio = float(np.mean(b_act))
        gp_active_ratio = float(np.mean(gp_act))
        vocal_active_ratio = float(np.mean(v_act))
    else:
        vocal_duck_ratio = float(stem_info.get("vocal_duck_ratio", 0.0))
        bass_active_ratio = float(b_info.get("active_ratio", 0.90 if b_info.get("active", False) else 0.0))
        gp_active_ratio = float(g_info.get("active_ratio", 0.80 if g_info.get("active", False) else 0.0))
        vocal_active_ratio = float(v_info.get("active_ratio", 0.80 if v_info.get("active", False) else 0.0))

    bass_gtr_gap = bass_active_ratio - gp_active_ratio
    other_crest = float(o_info.get("o_crest", o_info.get("crest", 2.50)))
    guitar_rms = float(g_info.get("rms", 0.0))
    bass_rms = float(b_info.get("rms", 0.0))
    piano_rms = float(p_info.get("rms", 0.0))
    other_rms = float(o_info.get("rms", 0.0))
    vocals_rms = float(v_info.get("rms", 0.0))

    sig_ducking = (vocal_duck_ratio >= 0.40) and (bass_active_ratio >= 0.70)
    sig_gap = bass_gtr_gap >= 0.35
    sig_washy_mid = (other_crest < 2.30) or (
        vocal_active_ratio >= 0.75 and gp_active_ratio <= 0.55 and other_rms < 0.55 * max(vocals_rms, 1e-6)
    )

    # Signature 4: Hyper-Compressed AI Bass Dominance + Sparse Auxiliary Stems (or Severe Vocal Ducking >= 50%)
    bass_dominance = bass_rms >= 1.55 * max(guitar_rms, 1e-4)
    low_aux_stems = (piano_rms + other_rms) < 0.30 * max(guitar_rms + bass_rms, 1e-6)
    ultra_sparse_aux = (piano_rms + other_rms) < 0.09 * max(guitar_rms + bass_rms, 1e-6)
    sig_bass_dom_ai = bass_dominance and (
        (low_aux_stems and (vocal_duck_ratio >= 0.34 or ultra_sparse_aux))
        or (vocal_duck_ratio >= 0.50)
    )

    signatures_matched = int(sig_ducking) + int(sig_gap) + int(sig_washy_mid) + int(sig_bass_dom_ai)

    mode_clean = str(ai_mode_arg).strip().lower()
    if mode_clean == "on":
        ai_mode = True
    elif mode_clean == "off":
        ai_mode = False
    else:
        ai_mode = bool(
            (sig_ducking and sig_gap)
            or (sig_ducking and sig_washy_mid)
            or sig_bass_dom_ai
        )

    profile = {
        "ai_mode": bool(ai_mode),
        "signatures_matched": int(signatures_matched),
        "vocal_duck_ratio": float(vocal_duck_ratio),
        "bass_active_ratio": float(bass_active_ratio),
        "gp_active_ratio": float(gp_active_ratio),
        "bass_gtr_gap": float(bass_gtr_gap),
        "other_crest": float(other_crest),
    }
    stem_info["ai_profile"] = profile
    return profile


def auto_detect_genre(
    stem_dir: str,
    stem_info: dict[str, dict] | None = None,
    ai_mode_arg: str = "auto",
    verbose: bool = True,
) -> str:
    """
    Preliminary Acoustic Song Analyzer:
      Classify genre charting preset purely from separated stem physics (`crest`, `sustain_duty`,
      `hi_pluck_ratio`, and relative stem RMS) without any hardcoded song or folder names,
      and evaluate AI / vocal-ducked track signatures.
    """
    if stem_info is None:
        stem_info = inspect_stem_activity(stem_dir)

    ai_prof = detect_ai_music_profile(stem_dir, stem_info, ai_mode_arg=ai_mode_arg)

    g = stem_info.get("guitar", {})
    b = stem_info.get("bass", {})
    p = stem_info.get("piano", {})
    o = stem_info.get("other", {})

    g_rms = float(g.get("rms", 0.0))
    b_rms = float(b.get("rms", 0.0))
    p_rms = float(p.get("rms", 0.0))
    o_rms = float(o.get("rms", 0.0))

    g_crest = float(g.get("crest", 1.0))
    b_crest = float(b.get("crest", 1.0))
    o_crest = float(o.get("crest", 1.0))

    g_duty = float(g.get("sustain_duty", 0.0))
    o_duty = float(o.get("sustain_duty", 0.0))

    g_pluck = float(g.get("hi_pluck_ratio", 0.0))
    o_pluck = float(o.get("hi_pluck_ratio", 0.0))

    has_spiky_pluck = (
        (g_crest >= 3.15 and g_duty < 0.42 and g_pluck >= 1.00)
        or (o_crest >= 3.15 and o_duty < 0.42 and o_pluck >= 1.00)
    )
    warm_bass = (b_crest < 2.65) or (b_rms < 0.045)
    quiet_piano = p_rms < 0.005

    if has_spiky_pluck and warm_bass and quiet_piano:
        chosen = "folk_banjo"
    elif bool(p.get("active", False)) and p_rms >= 0.008 and p_rms >= 0.35 * g_rms:
        chosen = "keys_indie"
    elif g_rms >= 1.65 * max(o_rms, 1e-6) and quiet_piano:
        chosen = "classic_rock"
    else:
        chosen = "indie_rock"

    if verbose:
        print(
            f"  [PreAnalysis] gtr(rms={g_rms:.4f}, crest={g_crest:.2f}, duty={g_duty:.2f}, pluck={g_pluck:.2f}) | "
            f"bass(rms={b_rms:.4f}, crest={b_crest:.2f}) | piano(rms={p_rms:.4f}) | other(rms={o_rms:.4f}) -> "
            f"preset='{chosen}' | ai_mode={ai_prof['ai_mode']} "
            f"(vocal_duck_ratio={ai_prof['vocal_duck_ratio']:.2f}, bass_gtr_gap={ai_prof['bass_gtr_gap']*100.0:.0f}%)",
            flush=True,
        )
    return chosen




def extract_cqt_notes(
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
    guitar_target_nps: float | None = None,
) -> list[dict]:
    """
    Backward-compatible CQT dispatcher:
      - Routes `bass_emphasis=True` directly to `bass_charter.extract_bass_f0_notes`.
      - Routes Guitar / Keys CQT calls to `guitar_charter.extract_guitar_cqt_notes`.
    """
    if bass_emphasis:
        return extract_bass_f0_notes(
            wav_path=wav_path,
            midi_min=midi_min,
            midi_max=midi_max,
            delta=delta,
            wait=wait,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            mix_wav=mix_wav,
            intensity=intensity,
            ai_mode=ai_mode,
            macro_arc=macro_arc,
            kick_ticks=kick_ticks,
            guitar_target_nps=guitar_target_nps,
        )
    return extract_guitar_cqt_notes(
        wav_path=wav_path,
        midi_min=midi_min,
        midi_max=midi_max,
        delta=delta,
        wait=wait,
        polyphonic_chords=polyphonic_chords,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        bass_emphasis=False,
        blend_piano_path=blend_piano_path,
        lead_blend_piano=lead_blend_piano,
        keys_other_blend_path=keys_other_blend_path,
        banjo_other_path=banjo_other_path,
        banjo_mode=banjo_mode,
        fmin_note=fmin_note,
        n_bins=n_bins,
        max_chord_notes=max_chord_notes,
        mix_wav=mix_wav,
        intensity=intensity,
        other_hook_path=other_hook_path,
        ai_mode=ai_mode,
        reclaim_ghost_piano=reclaim_ghost_piano,
        reclaim_thumb_bass=reclaim_thumb_bass,
        macro_arc=macro_arc,
        kick_ticks=kick_ticks,
        ghost_detector_fn=detect_ghost_piano_bleed,
        acoustic_bleed_detector_fn=detect_acoustic_guitar_percussion_and_bass_bleed,
    )


def build_5lane_track(
    events: list[dict],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int,
    ch: int,
    medium_mode: str = "quarter",
    is_bass: bool | None = None,
):
    """
    Backward-compatible 5-lane compiler dispatcher:
      - Routes `PART BASS` (`is_bass=True`, `ch == 2`, or `tk == 2` when `ch != 1`)
        to `bass_charter.build_bass_5lane_track`.
      - Routes `PART GUITAR` to `guitar_charter.build_guitar_5lane_track`.
    """
    use_bass = bool(is_bass) if is_bass is not None else (int(ch) == 2 or (int(tk) == 2 and int(ch) != 1))
    if use_bass:
        return build_bass_5lane_track(
            events=events,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            tk=tk,
            ch=ch,
            medium_mode=medium_mode,
        )
    return build_guitar_5lane_track(
        events=events,
        beat_ticks=beat_ticks,
        global_bpm=global_bpm,
        tk=tk,
        ch=ch,
        medium_mode=medium_mode,
    )


def build_5lane_keys_track(
    events: list[dict],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int = 4,
    ch: int = 3,
):
    """
    Build 5-Lane PART KEYS track (tk=4, ch=3) following Chapter 15 of the RB3 Customs Book.
    Delegates directly to `keys_and_synths`.
    """
    from keys_and_synths import (
        KeyEvent,
        apply_broken_chord_and_sustain_rules,
        compile_key_events_to_5lane_track,
        map_pro_to_5lane_keys,
    )

    key_events = [
        KeyEvent(
            tick_start=int(ev["tick"]),
            tick_end=int(ev["tick"]) + int(ev["raw_dur"]),
            pitches=list(ev["pitches"]),
            raw_pitches=list(ev["pitches"]),
            attack_rms=float(ev.get("attack_rms", 1.0)),
            riff_cluster_id=ev.get("riff_cluster_id"),
            riff_slot=ev.get("riff_slot"),
            locked_lane=ev.get("locked_lane"),
        )
        for ev in events
    ]
    map_pro_to_5lane_keys(key_events)
    apply_broken_chord_and_sustain_rules(key_events, lambda _t: float(global_bpm), allow_broken_chords=True)
    return compile_key_events_to_5lane_track(
        key_events=key_events,
        beat_ticks=beat_ticks,
        global_bpm=global_bpm,
        tick_to_bpm_fn=lambda _t: float(global_bpm),
        tk=tk,
        ch=ch,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 3: Melodic CQT Transcription (Guitar, Bass, Keys) & 4-Difficulty RB3 Chart Compiler"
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
        help="Path to saved beat grid .npz file",
    )
    parser.add_argument(
        "--midi-out",
        default=DEFAULT_OUTPUT_MID,
        help="Output MIDI path for Format-1 SMF",
    )
    parser.add_argument(
        "--title",
        default=DEFAULT_TITLE,
        help="Song title for Track 0 metadata",
    )
    parser.add_argument(
        "--genre",
        default="auto",
        choices=["auto", "indie_rock", "folk_banjo", "classic_rock", "keys_indie"],
        help="Genre charting preset ('auto' detects folk_banjo vs indie_rock from stem profile)",
    )
    parser.add_argument(
        "--instruments",
        default="guitar,bass,drums,keys",
        help="Comma-separated instruments to include (e.g. 'guitar,bass,drums,keys')",
    )
    parser.add_argument(
        "--no-auto-skip-empty",
        action="store_true",
        help="Disable automatic skipping of silent/empty stems (such as empty piano.wav)",
    )
    parser.add_argument(
        "--force-keys",
        action="store_true",
        help="Force inclusion of PART KEYS even if piano.wav is quiet or flagged as ghost piano",
    )
    parser.add_argument(
        "--lead-blend-piano",
        action="store_true",
        help="Force gap-gated blend of piano.wav into PART GUITAR",
    )
    parser.add_argument(
        "--banjo-mode",
        action="store_true",
        help="Force Banjo-Lead Priority Mode on PART GUITAR",
    )
    parser.add_argument(
        "--intensity",
        default="standard",
        choices=["chill", "standard", "technical"],
        help="Auto-calibrating onset density target ('chill'=0.82x, 'standard'=1.0x, 'technical'=1.20x)",
    )
    parser.add_argument(
        "--ai-mode",
        default="auto",
        choices=["auto", "on", "off"],
        help="AI / vocal-ducked track compensation mode ('auto', 'on', 'off')",
    )
    parser.add_argument(
        "--refresh-drums",
        action="store_true",
        help="Force re-running v5.0 detect_multiband_drums while reusing cached beat_times from --grid-out",
    )
    parser.add_argument(
        "--allow-bass-guitar-crossover",
        action="store_true",
        help="Opt-in Guitar-to-Bass rest crossover (disabled by default in v5.4.2 so bass rests stay silent)",
    )
    parser.add_argument(
        "--no-bass-drought-companion",
        action="store_true",
        help="Disable v5.4.3 Long-Drought Bass Companion & Upper-Neck Recovery",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open Pytakt Piano Roll viewer after writing MIDI",
    )
    return parser.parse_args()


def generate_guitar_and_bass_tracks(args) -> EventList:
    """Orchestrate Stage-3 transcription & compilation across Guitar, Bass, Drums, and Keys."""
    guitar_wav = os.path.join(args.stem_dir, "guitar.wav")
    piano_wav = os.path.join(args.stem_dir, "piano.wav")
    other_wav = os.path.join(args.stem_dir, "other.wav")
    bass_wav = os.path.join(args.stem_dir, "bass.wav")
    drums_wav = os.path.join(args.stem_dir, "drums.wav")

    stem_info = inspect_stem_activity(args.stem_dir)
    detected_genre = auto_detect_genre(args.stem_dir, stem_info, ai_mode_arg=args.ai_mode)
    ai_prof = stem_info.get("ai_profile") or detect_ai_music_profile(args.stem_dir, stem_info, ai_mode_arg=args.ai_mode)
    ghost_info = detect_ghost_piano_bleed(args.stem_dir, stem_info)
    is_ghost_piano = bool(ghost_info.get("is_ghost_piano", False)) and not args.force_keys
    acoustic_bleed_info = detect_acoustic_guitar_percussion_and_bass_bleed(args.stem_dir, stem_info)
    is_acoustic_slap_drums = bool(acoustic_bleed_info.get("is_acoustic_slap_drums", False))
    is_acoustic_thumb_bass = bool(acoustic_bleed_info.get("is_acoustic_thumb_bass", False))
    genre_key = detected_genre if args.genre == "auto" else args.genre
    use_ai_mode = bool(ai_prof["ai_mode"])
    preset = GENRE_PRESETS[genre_key]

    use_banjo_mode = bool(args.banjo_mode or preset["banjo_mode"])
    use_piano_blend = bool(args.lead_blend_piano or preset["lead_blend_piano"] or is_ghost_piano)
    medium_mode = preset["medium_mode"]

    print(f"Loading beat grid from '{args.grid_out}'...", flush=True)
    grid_data = np.load(args.grid_out)
    beat_times = grid_data["beat_times"]
    beat_ticks = grid_data["beat_ticks"]
    global_bpm = float(grid_data["global_bpm"])
    kick_ticks_arr = list(grid_data["kick_ticks"]) if "kick_ticks" in grid_data else None

    if args.refresh_drums:
        pre_drums_track, pre_drum_counts = None, None
    else:
        pre_drums_track, pre_drum_counts = load_cached_drums_from_npz(args.grid_out)
    drums_rms_val = float(stem_info.get("drums", {}).get("rms", 0.0))
    if pre_drum_counts is None and drums_rms_val >= 0.0035 and not is_acoustic_slap_drums and os.path.exists(drums_wav):
        print(
            f"Upgrading Stage 2 PART DRUMS cache to v5.0 (reusing cached beat_times from '{args.grid_out}')...",
            flush=True,
        )
        y_dr_pre, sr_dr_pre = librosa.load(drums_wav, sr=DRUMS_SR, mono=True)
        pre_drums_track, pre_drum_counts = detect_multiband_drums(
            y_dr_pre, sr_dr_pre, beat_times, beat_ticks, mix_wav=args.mix_wav, ai_mode=use_ai_mode
        )
        save_drums_to_grid_npz(args.grid_out, beat_times, beat_ticks, global_bpm, pre_drums_track, pre_drum_counts)
        kick_ticks_arr = list(pre_drum_counts.get("Kick_Ticks", []))

    if pre_drum_counts is not None:
        if "Onsets" in pre_drum_counts:
            drum_onset_cnt = int(pre_drum_counts["Onsets"])
        elif pre_drums_track is not None:
            drum_onset_cnt = len({int(ev.t) for ev in pre_drums_track if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100})
        else:
            drum_onset_cnt = int(pre_drum_counts.get("Playable_Gems", 0))
    else:
        drum_onset_cnt = 0

    requested_insts = [
        s.strip().lower() for s in args.instruments.split(",") if s.strip()
    ]
    if args.force_keys and "keys" not in requested_insts:
        requested_insts.append("keys")

    active_insts = []
    skipped_insts = []
    ghost_skipped_msg = ""
    drumless_skipped_msg = ""
    thumb_bass_skipped_msg = ""
    for inst in ["guitar", "bass", "drums", "keys"]:
        if inst not in requested_insts:
            continue
        stem_key = "piano" if inst == "keys" else inst
        is_stem_active = stem_info.get(stem_key, {}).get("active", False)
        if inst == "bass" and is_acoustic_thumb_bass and not args.no_auto_skip_empty:
            thumb_bass_skipped_msg = (
                f"Auto-skipped acoustic thumb-bass bleed (reclaimed 0.35x into PART GUITAR): "
                f"PART BASS (bass_rms={acoustic_bleed_info['bass_rms']:.4f} = "
                f"{acoustic_bleed_info['bass_to_guitar_ratio']*100.0:.1f}% of guitar_rms={acoustic_bleed_info['guitar_rms']:.4f}, "
                f"env_corr={acoustic_bleed_info.get('bass_env_corr', 0.0):.2f}, "
                f"onset_coin={acoustic_bleed_info.get('bass_onset_coincidence', 0.0)*100.0:.0f}%)"
            )
            continue
        if inst == "drums" and not args.no_auto_skip_empty:
            if is_acoustic_slap_drums:
                drumless_skipped_msg = (
                    f"Auto-skipped percussive guitar-slap bleed in drums.wav: "
                    f"PART DRUMS (drums_rms={acoustic_bleed_info['drums_rms']:.4f} = "
                    f"{acoustic_bleed_info['drums_to_guitar_ratio']*100.0:.1f}% of guitar_rms={acoustic_bleed_info['guitar_rms']:.4f}, "
                    f"hat_ratio={acoustic_bleed_info.get('hat_ratio', 0.0):.3f}, "
                    f"env_corr={acoustic_bleed_info.get('drums_env_corr', 0.0):.2f}, "
                    f"onset_coin={acoustic_bleed_info.get('drums_onset_coincidence', 0.0)*100.0:.0f}%)"
                )
                continue
            if drums_rms_val < 0.0035 or drum_onset_cnt < 25:
                drumless_skipped_msg = (
                    f"Auto-skipped silent drum stem (acoustic/drumless track): "
                    f"PART DRUMS (drums_rms={drums_rms_val:.4f}, onsets={drum_onset_cnt})"
                )
                continue
        if inst == "keys" and is_ghost_piano and not args.no_auto_skip_empty and not args.force_keys:
            ghost_skipped_msg = (
                f"Auto-skipped ghost piano stem (reclaimed into PART GUITAR): "
                f"PART KEYS (piano_rms={ghost_info['piano_rms']:.4f} = "
                f"{ghost_info['rms_ratio']*100.0:.1f}% of guitar_rms={ghost_info['guitar_rms']:.4f}, "
                f"active_bars={ghost_info['piano_active_bar_ratio']*100.0:.0f}%, "
                f"env_corr={ghost_info.get('env_corr', 0.0):.2f}, "
                f"onset_coin={ghost_info.get('onset_coincidence', 0.0)*100.0:.0f}%)"
            )
            continue
        if (
            not args.no_auto_skip_empty
            and not is_stem_active
            and not (inst == "keys" and (preset.get("force_include_keys", False) or args.force_keys))
        ):
            skipped_insts.append(
                f"PART {inst.upper()} ({stem_key}.wav silent: RMS={stem_info.get(stem_key, {}).get('rms', 0.0):.5f})"
            )
            continue
        active_insts.append(inst)

    print(
        f"Loaded {len(beat_times)} beat anchors | Global BPM: {global_bpm:.2f} "
        f"| Genre Preset: {genre_key} ({preset['label']}) | AI Mode: {use_ai_mode}",
        flush=True,
    )
    if skipped_insts:
        print(f"Auto-skipped empty stems: {', '.join(skipped_insts)}", flush=True)
    if drumless_skipped_msg:
        print(drumless_skipped_msg, flush=True)
    if thumb_bass_skipped_msg:
        print(thumb_bass_skipped_msg, flush=True)
    if ghost_skipped_msg:
        print(ghost_skipped_msg, flush=True)

    inst_meta_map = {
        "guitar": ("PART GUITAR", 1),
        "bass": ("PART BASS", 2),
        "drums": ("PART DRUMS", 10),
        "keys": ("PART KEYS", 3),
    }

    def _build_headers_and_lookup(inst_list: list[str]):
        headers = []
        lookup = {}
        for idx_tk, inst_k in enumerate(inst_list, start=1):
            t_name, ch_num = inst_meta_map[inst_k]
            headers.append((t_name, idx_tk, ch_num))
            lookup[inst_k] = (idx_tk, ch_num)
        return headers, lookup

    track_headers, tk_lookup = _build_headers_and_lookup(active_insts)

    # Prevent PART GUITAR from double-charting piano.wav when PART KEYS is active
    use_piano_blend = bool(
        args.lead_blend_piano
        or is_ghost_piano
        or (preset["lead_blend_piano"] and "keys" not in tk_lookup)
    )

    print(
        f"Building Track 0 dynamic conductor score for '{args.title}' "
        f"(Tracks: {', '.join(t[0] for t in track_headers)})...",
        flush=True,
    )
    conductor_track = build_dynamic_conductor(
        beat_times, global_bpm, song_title=args.title, track_headers=track_headers
    )
    full_chart = conductor_track

    print(f"\n=== FULL 4-DIFFICULTY RB3 CUSTOMS CHART SUMMARY ({args.title} | {genre_key}) ===", flush=True)

    raw_guitar_events_for_bass = []
    built_guitar_track = None
    guitar_playable_gems: int | None = None
    intensity_scale = {"chill": 0.82, "standard": 1.0, "technical": 1.20}.get(args.intensity, 1.0)
    song_dur_est = float(beat_times[-1] - beat_times[0]) if len(beat_times) >= 2 else 180.0
    g_crest_est = float(stem_info.get("guitar", {}).get("crest", 2.5))
    guitar_ref_target_nps = (
        2.30 * intensity_scale
        if g_crest_est < 3.10
        else ((2.02 if song_dur_est > 180.0 else 2.95) * intensity_scale)
    )

    if "guitar" in tk_lookup:
        g_tk, g_ch = tk_lookup["guitar"]
        mode_desc = (
            "Banjo-Lead Priority Mode"
            if use_banjo_mode
            else (
                "Reclaimed Ghost-Piano + Guitar Stem"
                if is_ghost_piano
                else ("Gap-Gated Piano Hook Blend" if use_piano_blend else "Pure Guitar Stem")
            )
        )
        if is_acoustic_thumb_bass:
            mode_desc += " + Reclaimed Acoustic Thumb-Bass"
        if use_ai_mode:
            mode_desc += " + AI Anti-Ducking & Rhythm Pocket"
        print(f"Transcribing PART GUITAR (tk={g_tk}, ch={g_ch} | {mode_desc}, Medium={medium_mode}, Intensity={args.intensity})...", flush=True)
        guitar_events = extract_cqt_notes(
            wav_path=guitar_wav,
            midi_min=36,
            midi_max=88,
            delta=preset["guitar_delta"],
            wait=preset["guitar_wait"],
            polyphonic_chords=True,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            bass_emphasis=False,
            blend_piano_path=piano_wav if use_piano_blend else None,
            lead_blend_piano=use_piano_blend,
            banjo_other_path=other_wav if use_banjo_mode else None,
            banjo_mode=use_banjo_mode,
            max_chord_notes=2,
            mix_wav=args.mix_wav,
            intensity=args.intensity,
            other_hook_path=other_wav,
            ai_mode=use_ai_mode,
            reclaim_ghost_piano=is_ghost_piano,
            reclaim_thumb_bass=is_acoustic_thumb_bass,
        )
        if use_ai_mode and os.path.exists(bass_wav):
            ai_pocket_anchors = extract_ai_guitar_pocket_anchors(
                bass_wav=bass_wav,
                delta=preset["bass_delta"],
                wait=preset["bass_wait"],
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                mix_wav=args.mix_wav,
                intensity=args.intensity,
                kick_ticks=kick_ticks_arr,
                reclaim_ghost_piano=is_ghost_piano,
            )
            guitar_events, pocket_cnt, pocket_bars = synthesize_ai_rhythm_pocket(
                guitar_events,
                ai_pocket_anchors,
                ticks_per_beat=TICKS_PER_BEAT,
                beat_times=beat_times,
                kick_ticks=kick_ticks_arr,
            )
            if pocket_cnt > 0:
                guitar_events = enforce_riff_consistency(
                    guitar_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role="guitar"
                )
                print(
                    f"  [AIMode] PART GUITAR: synthesized {pocket_cnt} Rhythm Pocket root-chug notes "
                    f"across {pocket_bars} vocal-ducked measures",
                    flush=True,
                )

        raw_guitar_events_for_bass = [
            dict(ev, pitches=list(ev.get("pitches", [60]))) for ev in guitar_events
        ]
        guitar_track, guitar_hopos, guitar_force_strums, guitar_stats = build_guitar_5lane_track(
            guitar_events,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            tk=g_tk,
            ch=g_ch,
            medium_mode=medium_mode,
        )
        built_guitar_track = guitar_track
        guitar_playable_gems = int(guitar_stats["playable_gems"])
        full_chart = full_chart & guitar_track
        g_diff = guitar_stats["difficulties"]
        pm_col = int(guitar_stats.get("palm_mute_collapsed", 0))
        pk_col = int(guitar_stats.get("pickup_collapsed", 0))
        tot_col = int(guitar_stats.get("collapsed_chords", 0))
        trip_cl = int(guitar_stats.get("triplet_160_clamped", 0))
        print(
            f"  [GuitarCollapse] PART GUITAR: palm_mute_collapsed={pm_col}, "
            f"pickup_collapsed={pk_col}, pm_and_pickup_collapsed={pm_col + pk_col}, total_collapsed={tot_col}",
            flush=True,
        )
        print(
            f"  [TripletClamp] PART GUITAR: clamped_160_ticks={trip_cl}",
            flush=True,
        )
        print(
            f"PART GUITAR (tk={g_tk}, ch={g_ch}):\n"
            f"  - Expert (96-100): {guitar_stats['playable_gems']} gems ({guitar_stats['onset_events']} onsets: "
            f"{guitar_stats['single_notes']} single, {guitar_stats['chords']} chords, "
            f"{guitar_stats['collapsed_chords']} collapsed) | Sustains: {guitar_stats['sustain_events']} ({guitar_stats['sustain_gems']} gems) | "
            f"HOPOs (101): {guitar_hopos} | Force Strums (102): {guitar_force_strums}\n"
            f"  - Hard   (84-88) : {g_diff['Hard']['gems']} gems ({g_diff['Hard']['onsets']} onsets, {g_diff['Hard']['chords']} chords, "
            f"{g_diff['Hard']['sustains']} sustains, {g_diff['Hard']['hopos']} HOPOs, {g_diff['Hard'].get('force_strums', 0)} Force Strums)\n"
            f"  - Medium (72-76) : {g_diff['Medium']['gems']} gems ({g_diff['Medium']['onsets']} onsets, {g_diff['Medium']['chords']} chords, "
            f"{g_diff['Medium']['sustains']} sustains, {g_diff['Medium']['orange_gems']} isolated Orange)\n"
            f"  - Easy   (60-62) : {g_diff['Easy']['gems']} gems ({g_diff['Easy']['onsets']} onsets, {g_diff['Easy']['chords']} chords, "
            f"{g_diff['Easy']['sustains']} sustains)\n"
            f"  - Markers        : Overdrive (116): {guitar_stats['overdrive_phrases']}",
            flush=True,
        )

    active_bass_pitches_by_bar: dict[int, list[int]] = {}

    if "bass" in tk_lookup:
        b_tk, b_ch = tk_lookup["bass"]
        print(
            f"Transcribing PART BASS (tk={b_tk}, ch={b_ch} | Sub-Band f0 35-180Hz Gate, -22ms Lag Comp, Intensity={args.intensity})...",
            flush=True,
        )
        bass_events = extract_bass_f0_notes(
            wav_path=bass_wav,
            midi_min=28,
            midi_max=62,
            delta=preset["bass_delta"],
            wait=preset["bass_wait"],
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            mix_wav=args.mix_wav,
            intensity=args.intensity,
            ai_mode=use_ai_mode,
            kick_ticks=kick_ticks_arr,
            guitar_target_nps=guitar_ref_target_nps,
        )
        # v5.4.3: True Bass First + Upper-Neck Recovery + Long-Drought Companion + Velvet Handoff
        if not getattr(args, "no_bass_drought_companion", False) and not getattr(args, "allow_bass_guitar_crossover", False):
            bass_events, drought_stats = integrate_long_drought_bass_companion(
                bass_events=bass_events,
                guitar_events=raw_guitar_events_for_bass,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                bass_wav=bass_wav,
                guitar_wav=guitar_wav,
                other_wav=other_wav,
                mix_wav=args.mix_wav,
                ticks_per_beat=TICKS_PER_BEAT,
                guitar_gem_count=guitar_playable_gems,
            )
            if drought_stats["upper_neck_notes"] > 0 or drought_stats["companion_notes"] > 0:
                print(
                    f"  [BassDroughtCompanion] PART BASS: +{drought_stats['upper_neck_notes']} upper-neck bass notes "
                    f"({drought_stats['upper_neck_bars']} bars) | +{drought_stats['companion_notes']} drought companion notes "
                    f"({drought_stats['companion_bars']} bars, intro_runs={drought_stats['intro_drought_runs']}, "
                    f"mid_runs={drought_stats['mid_drought_runs']})",
                    flush=True,
                )
        # v5.4.2 legacy opt-in Guitar-to-Bass rest crossover
        if getattr(args, "allow_bass_guitar_crossover", False) and raw_guitar_events_for_bass:
            bass_events, xover_cnt, xover_bars = route_bass_secondary_guitar(
                bass_events=bass_events,
                guitar_events=raw_guitar_events_for_bass,
                ticks_per_beat=TICKS_PER_BEAT,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                guitar_wav=guitar_wav,
                other_wav=other_wav,
                mix_wav=args.mix_wav,
                min_empty_measures=2,
            )
            if xover_cnt > 0:
                print(
                    f"  [BassCrossover] PART BASS: routed {xover_cnt} secondary guitar notes "
                    f"across {xover_bars} bass-dropout measures (clean handoff to real bass)",
                    flush=True,
                )

        keys_is_active = "keys" in tk_lookup
        bass_events, synth_rec_cnt, synth_rec_bars = recover_low_synth_bass_notes(
            bass_events=bass_events,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            piano_wav=None if keys_is_active else piano_wav,
            other_wav=other_wav,
            mix_wav=args.mix_wav,
            ticks_per_beat=TICKS_PER_BEAT,
            keys_active=keys_is_active,
            bass_stem_active=(len(bass_events) > 0),
        )
        if synth_rec_cnt > 0:
            print(
                f"  [SynthBassRecovery] PART BASS: recovered {synth_rec_cnt} low synth-bass notes "
                f"(35-150 Hz) across {synth_rec_bars} empty-bass measures",
                flush=True,
            )

        if not bass_events and not args.no_auto_skip_empty:
            print(
                "  Auto-skipped silent sub-180Hz bass stem: PART BASS (0 active sub-bass notes)",
                flush=True,
            )
            active_insts = [inst_k for inst_k in active_insts if inst_k != "bass"]
            track_headers, tk_lookup = _build_headers_and_lookup(active_insts)
            conductor_track = build_dynamic_conductor(
                beat_times, global_bpm, song_title=args.title, track_headers=track_headers
            )
            full_chart = (conductor_track & built_guitar_track) if built_guitar_track is not None else conductor_track
        else:
            bar_ticks_main = 4 * TICKS_PER_BEAT
            for b_ev in bass_events:
                if b_ev.get("is_guitar_crossover", False) or b_ev.get("is_upper_neck_bass", False):
                    continue
                b_bar_idx = int(b_ev["tick"]) // bar_ticks_main
                active_bass_pitches_by_bar.setdefault(b_bar_idx, []).extend(
                    int(p) for p in b_ev.get("pitches", [])
                )
            bass_track, bass_hopos, bass_force_strums, bass_stats = build_bass_5lane_track(
                bass_events,
                beat_ticks=beat_ticks,
                global_bpm=global_bpm,
                tk=b_tk,
                ch=b_ch,
                medium_mode="quarter",
            )
            full_chart = full_chart & bass_track
            b_diff = bass_stats["difficulties"]
            print(
                f"PART BASS (tk={b_tk}, ch={b_ch}):\n"
                f"  - Expert (96-100): {bass_stats['playable_gems']} gems ({bass_stats['onset_events']} onsets: "
                f"{bass_stats['single_notes']} single, {bass_stats['chords']} chords) | "
                f"Sustains: {bass_stats['sustain_events']} ({bass_stats['sustain_gems']} gems) | "
                f"HOPOs (101): {bass_hopos} | Force Strums (102): {bass_force_strums}\n"
                f"  - Hard   (84-88) : {b_diff['Hard']['gems']} gems ({b_diff['Hard']['onsets']} onsets, {b_diff['Hard']['sustains']} sustains, {b_diff['Hard']['hopos']} HOPOs)\n"
                f"  - Medium (72-76) : {b_diff['Medium']['gems']} gems ({b_diff['Medium']['onsets']} onsets, {b_diff['Medium']['sustains']} sustains, {b_diff['Medium']['orange_gems']} isolated Orange)\n"
                f"  - Easy   (60-62) : {b_diff['Easy']['gems']} gems ({b_diff['Easy']['onsets']} onsets, {b_diff['Easy']['sustains']} sustains)\n"
                f"  - Markers        : Overdrive (116): {bass_stats['overdrive_phrases']}",
                flush=True,
            )

    if "drums" in tk_lookup:
        d_tk, d_ch = tk_lookup["drums"]
        if pre_drums_track is not None and pre_drum_counts is not None:
            drums_track, drum_counts = pre_drums_track, pre_drum_counts
            for ev in drums_track:
                ev.tk = d_tk
                if hasattr(ev, "ch"):
                    ev.ch = d_ch
            print(f"Loaded cached Stage 2 PART DRUMS from '{args.grid_out}' (tk={d_tk}, ch={d_ch})...", flush=True)
        else:
            print(f"Detecting multiband PART DRUMS (tk={d_tk}, ch={d_ch} | Pro Toms, Crash, 4 Difficulties)...", flush=True)
            y_drums, sr_drums = librosa.load(drums_wav, sr=DRUMS_SR, mono=True)
            drums_track, drum_counts = detect_multiband_drums(
                y_drums, sr_drums, beat_times, beat_ticks, mix_wav=args.mix_wav, ai_mode=use_ai_mode
            )
            save_drums_to_grid_npz(args.grid_out, beat_times, beat_ticks, global_bpm, drums_track, drum_counts)
            for ev in drums_track:
                ev.tk = d_tk
                if hasattr(ev, "ch"):
                    ev.ch = d_ch
        full_chart = full_chart & drums_track
        d_diff = drum_counts["Difficulties"]
        print(
            f"PART DRUMS (tk={d_tk}, ch={d_ch}):\n"
            f"  - Expert (96-100): {drum_counts['Playable_Gems']} gems "
            f"(Kick(96)={drum_counts['Kick']} [-{drum_counts['Kick_Fatigue_Dropped']} fatigue], "
            f"Snare(97)={drum_counts['Snare']} [-{drum_counts.get('Snare_Ghost_Dropped', 0)} ghost], "
            f"HiHat_Y(98)={drum_counts['Hi-Hat']}, Ride_B(99)={drum_counts.get('Ride', 0)}, Crash_G(100)={drum_counts['Crash']}, "
            f"Pro Toms={drum_counts['Toms_Total']} [Tom_Y(110)={drum_counts['Tom_Y']}, Tom_B(111)={drum_counts['Tom_B']}, Tom_G(112)={drum_counts['Tom_G']}])\n"
            f"  - Hard   (84-88) : {d_diff['Hard']['gems']} gems ({d_diff['Hard']['onsets']} onsets, {d_diff['Hard']['kicks']} kicks)\n"
            f"  - Medium (72-76) : {d_diff['Medium']['gems']} gems ({d_diff['Medium']['onsets']} onsets, {d_diff['Medium']['kicks']} kicks)\n"
            f"  - Easy   (60-62) : {d_diff['Easy']['gems']} gems ({d_diff['Easy']['onsets']} onsets, {d_diff['Easy']['kicks']} kicks, 0 chords)\n"
            f"  - Markers        : Overdrive (116): {drum_counts['Overdrive_Phrases']}",
            flush=True,
        )

    if "keys" in tk_lookup:
        from keys_and_synths import transcribe_and_build_keys_track

        k_tk, k_ch = tk_lookup["keys"]
        print(
            f"Transcribing PART KEYS (tk={k_tk}, ch={k_ch} | Skyline-Shell Polyphonic CQT, Broken Chords, Intensity={args.intensity})...",
            flush=True,
        )
        keys_track, keys_hopos, keys_force_strums, keys_stats, _ = transcribe_and_build_keys_track(
            piano_wav=piano_wav,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            tk=k_tk,
            ch=k_ch,
            other_wav=other_wav,
            guitar_wav=guitar_wav,
            mix_wav=args.mix_wav,
            intensity=args.intensity,
            kick_ticks=kick_ticks_arr,
            active_bass_pitches_by_bar=active_bass_pitches_by_bar or None,
        )
        full_chart = full_chart & keys_track
        k_diff = keys_stats["difficulties"]
        print(
            f"PART KEYS (tk={k_tk}, ch={k_ch}):\n"
            f"  - Expert (96-100): {keys_stats['playable_gems']} gems ({keys_stats['onset_events']} onsets: "
            f"{keys_stats['single_notes']} single, {keys_stats['chords']} chords [{keys_stats['dyads']} dyads, {keys_stats['triads']} triads]) | "
            f"Sustains: {keys_stats['sustain_events']} ({keys_stats['sustain_gems']} gems, {keys_stats.get('broken_chords', 0)} broken) | "
            f"HOPOs (101): {keys_hopos} | Force Strums (102): {keys_force_strums}\n"
            f"  - Hard   (84-88) : {k_diff['Hard']['gems']} gems ({k_diff['Hard']['onsets']} onsets, {k_diff['Hard']['chords']} chords [{k_diff['Hard']['triads']} triads], "
            f"{k_diff['Hard']['sustains']} sustains, {k_diff['Hard']['hopos']} HOPOs)\n"
            f"  - Medium (72-76) : {k_diff['Medium']['gems']} gems ({k_diff['Medium']['onsets']} onsets, {k_diff['Medium']['chords']} chords, "
            f"{k_diff['Medium']['sustains']} sustains)\n"
            f"  - Easy   (60-64) : {k_diff['Easy']['gems']} gems ({k_diff['Easy']['onsets']} onsets, {k_diff['Easy']['chords']} chords, "
            f"{k_diff['Easy']['sustains']} sustains)\n"
            f"  - Markers        : Overdrive (116): {keys_stats['overdrive_phrases']}",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.midi_out)), exist_ok=True)
    full_chart.writesmf(args.midi_out)
    print(
        f"\nWrote {len(track_headers) + 1}-track, 4-difficulty Format-1 SMF to '{args.midi_out}'.",
        flush=True,
    )

    if args.show:
        print("Opening Piano Roll viewer (--show)...", flush=True)
        full_chart.show()

    return full_chart


def main():
    args = parse_args()
    generate_guitar_and_bass_tracks(args)


if __name__ == "__main__":
    main()
