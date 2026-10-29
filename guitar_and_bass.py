import os
import sys
import argparse
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt
import pytakt as pt
from pytakt import Pitch, NoteEvent, EventList

from tempo_and_drums import (
    DEFAULT_STEM_DIR,
    DEFAULT_MIX_WAV,
    DEFAULT_GRID_NPZ,
    DEFAULT_TITLE,
    build_dynamic_conductor,
    detect_multiband_drums,
    load_full_mix_audibility_gate,
    is_onset_audible,
    generate_overdrive_phrases,
    load_cached_drums_from_npz,
    save_drums_to_grid_npz,
)
from difficulty_reducer import (
    reduce_5lane_difficulties,
    reduce_keys_difficulties,
    compute_cat_sustain_duration,
)

# ==========================================
# DEFAULT CONSTANTS & PATHS (RB3 CUSTOMS SPEC)
# ==========================================
DEFAULT_OUTPUT_MID = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes.mid")

CQT_SR = 22050
DRUMS_SR = 44100
HOP_LENGTH = 512
BINS_PER_OCTAVE = 12

TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920           # 4 beats * 480 ticks
SECTION_WINDOW_TICKS = 4 * 1920    # 4-measure phrase window (7680 ticks) so banjo & guitar phrases map across all 5 lanes
GRID_24TH = 80                     # 1/24th-note ternary shuffle subdivision (80 ticks)
GRID_16TH = 120                    # 16th-note binary quantization grid (120 ticks)
GRID_12TH = 160                    # 1/12th-note ternary shuffle triplet grid (160 ticks)
GRID_8TH = 240                     # 8th-note grid (240 ticks)
GRID_4TH = 480                     # Quarter-note grid (480 ticks)
GRID_HALF = 960                    # Half-note grid (960 ticks)
TAP_GATE_TICKS = 60                # 32nd-note tap gem (between 30 and 120 ticks)
FIRST_GEM_MIN_SEC = 2.60           # No playable gems before 2.50s (+0.10s quantization margin)
NOTE_VELOCITY = 100
FREEFORM_LANE_VELOCITY = 50        # v=50 so Trill (127) and Strum (126) apply to Expert & Hard

EXPERT_PITCHES = [Pitch(96), Pitch(97), Pitch(98), Pitch(99), Pitch(100)]
PITCH_FORCE_HOPO = Pitch(101)
PITCH_FORCE_STRUM = Pitch(102)
PITCH_OVERDRIVE = Pitch(116)
PITCH_STRUM_LANE = Pitch(126)
PITCH_TRILL_LANE = Pitch(127)


def bandpass_filter(y: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    """Apply 4th-order zero-phase Butterworth bandpass filter."""
    sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def highpass_filter(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Apply 4th-order zero-phase Butterworth highpass filter."""
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def lowpass_filter(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Apply 4th-order zero-phase Butterworth lowpass filter."""
    sos = butter(4, cutoff_hz, btype="lowpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def get_tempo_sustain_params(global_bpm: float) -> tuple[int, int]:
    """
    Compute tempo-scaled (min_sustain_ticks, sustain_gap_ticks) per RB3 Customs rules:
      - 40–70 BPM:    min_sustain = 240 (1/8 note),  sustain_gap = 60  (1/32 note)
      - 71–99.9 BPM:  min_sustain = 240 (1/8 note),  sustain_gap = 120 (1/16 note)
      - 100–160 BPM:  min_sustain = 360 (3/16 note), sustain_gap = 120 (1/16 note)
      - 161–300 BPM:  min_sustain = 600 (5/16 note), sustain_gap = 240 (1/8 note)
    """
    if global_bpm <= 70.0:
        return 240, 60
    elif global_bpm < 100.0:
        return 240, 120
    elif global_bpm <= 160.0:
        return 360, 120
    else:
        return 600, 240


def harmonic_sieve(mag_slice: np.ndarray) -> np.ndarray:
    """
    Suppress harmonic overtones in a 12-bins-per-octave CQT magnitude vector:
      - Subtract 0.55x fundamental energy at +12 semitones (2nd harmonic / octave)
      - Subtract 0.40x fundamental energy at +19 semitones (3rd harmonic / octave + fifth)
    """
    sieved = mag_slice.copy()
    n_bins = len(sieved)
    if n_bins > 12:
        sieved[12:] -= 0.55 * mag_slice[:-12]
    if n_bins > 19:
        sieved[19:] -= 0.40 * mag_slice[:-19]
    return np.maximum(sieved, 0.0)


def measure_rms_attack_and_release(
    rms: np.ndarray, start_frame: int, limit_frame: int
) -> tuple[float, int]:
    """
    Measure peak attack RMS and note release frame between consecutive onsets
    using the RMS envelope (releasing when energy drops below 30% of peak attack).
    """
    if limit_frame <= start_frame + 1:
        f_idx = min(start_frame, len(rms) - 1)
        return float(rms[f_idx]), min(start_frame + 1, len(rms) - 1)

    seg = rms[start_frame:limit_frame]
    attack_window = min(len(seg), 5)
    peak_rel = int(np.argmax(seg[:attack_window]))
    peak_rms = float(seg[peak_rel])

    if peak_rms <= 1e-8:
        return 0.0, min(start_frame + 1, len(rms) - 1)

    threshold = 0.30 * peak_rms
    post_attack = seg[peak_rel + 1 :]
    below_idx = np.where(post_attack < threshold)[0]

    if below_idx.size > 0:
        release_frame = start_frame + peak_rel + 1 + int(below_idx[0])
    else:
        release_frame = limit_frame

    return peak_rms, release_frame


# ==========================================
# v5.4.1 PURE-DSP CQT HYGIENE & ERGONOMIC 5-FRET RULE ENGINE (ZERO NEURAL NETWORKS)
# ==========================================


def clamp_guitar_frequency_window(
    notes: list[dict],
    midi_min: int = 36,
    midi_max: int = 88,
) -> tuple[list[dict], int]:
    """
    Section 1.1 — Frequency Window Clamping:
      Restrict guitar pitch extraction strictly to MIDI notes 36 (C2 ~ 65.4 Hz) through
      88 (E6 ~ 1318.5 Hz), discarding out-of-bounds overtone or sub-bass artifacts.
    """
    kept: list[dict] = []
    clamped = 0
    for n in notes:
        p = int(n["pitch"])
        if midi_min <= p <= midi_max:
            kept.append(dict(n))
        else:
            clamped += 1
    return kept, clamped


def prune_simultaneous_harmonic_ghosts(
    notes: list[dict],
    window_sec: float = 0.050,
    max_amp_ratio: float = 0.50,
) -> tuple[list[dict], int]:
    """
    Section 1.2 — Simultaneous Harmonic Ghost Pruning:
      If a predicted note starts within +/- 50 ms of a lower note located exactly 12, 19,
      or 24 semitones below it (2nd, 3rd, or 4th harmonic) and has amplitude/confidence
      <= 0.5x the lower fundamental note, delete the upper harmonic ghost.
    """
    if len(notes) < 2:
        return [dict(n) for n in notes], 0

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda d: (int(d["pitch"]), float(d["start_sec"])),
    )
    kept_by_pitch: dict[int, list[dict]] = {}
    kept_all: list[dict] = []
    pruned = 0

    for cand in ordered:
        u_p = int(cand["pitch"])
        u_s = float(cand["start_sec"])
        u_a = float(cand.get("amp", cand.get("confidence", 1.0)))
        is_ghost = False
        for iv in (12, 19, 24):
            low_list = kept_by_pitch.get(u_p - iv)
            if not low_list:
                continue
            for low_n in low_list:
                l_s = float(low_n["start_sec"])
                if abs(u_s - l_s) <= float(window_sec) + 1e-9:
                    l_a = float(low_n.get("amp", low_n.get("confidence", 1.0)))
                    if u_a <= float(max_amp_ratio) * l_a + 1e-9:
                        is_ghost = True
                        break
            if is_ghost:
                break
        if is_ghost:
            pruned += 1
        else:
            kept_by_pitch.setdefault(u_p, []).append(cand)
            kept_all.append(cand)

    kept_all.sort(key=lambda d: (float(d["start_sec"]), int(d["pitch"])))
    return kept_all, pruned


def prune_decay_tail_harmonic_ghosts(
    notes: list[dict],
    min_delay_sec: float = 0.100,
    end_tol_sec: float = 0.030,
    max_amp_ratio: float = 0.70,
) -> tuple[list[dict], int]:
    """
    Section 1.3 — Decay-Tail Harmonic Ghost Pruning:
      If a predicted note at +12, +19, or +24 semitones above an active lower note initiates
      >= 100 ms after the lower note's onset, has amplitude/confidence <= 0.7x the lower note,
      and terminates within +/- 30 ms of the lower note's offset, delete the upper note as a
      string-decay overtone. High octave notes that outlive the lower note are preserved.
    """
    if len(notes) < 2:
        return [dict(n) for n in notes], 0

    ordered = sorted(
        (dict(n) for n in notes),
        key=lambda d: (int(d["pitch"]), float(d["start_sec"])),
    )
    kept_by_pitch: dict[int, list[dict]] = {}
    kept_all: list[dict] = []
    pruned = 0

    for cand in ordered:
        u_p = int(cand["pitch"])
        u_s = float(cand["start_sec"])
        u_e = float(cand["end_sec"])
        u_a = float(cand.get("amp", cand.get("confidence", 1.0)))
        is_decay_ghost = False
        for iv in (12, 19, 24):
            low_list = kept_by_pitch.get(u_p - iv)
            if not low_list:
                continue
            for low_n in low_list:
                l_s = float(low_n["start_sec"])
                l_e = float(low_n["end_sec"])
                l_a = float(low_n.get("amp", low_n.get("confidence", 1.0)))
                # Active lower note, initiates >= 100 ms after l_s, amp <= 0.7x, ends within +/- 30 ms of l_e
                if (
                    (u_s - l_s) >= float(min_delay_sec) - 1e-9
                    and u_s < l_e + float(end_tol_sec)
                    and u_a <= float(max_amp_ratio) * l_a + 1e-9
                    and abs(u_e - l_e) <= float(end_tol_sec) + 1e-9
                ):
                    is_decay_ghost = True
                    break
            if is_decay_ghost:
                break
        if is_decay_ghost:
            pruned += 1
        else:
            kept_by_pitch.setdefault(u_p, []).append(cand)
            kept_all.append(cand)

    kept_all.sort(key=lambda d: (float(d["start_sec"]), int(d["pitch"])))
    return kept_all, pruned


def _compute_section_flux_medians(
    onset_env: np.ndarray | None,
    sr: int,
    hop_length: int,
    section_bounds_sec: list[tuple[float, float]] | None = None,
) -> tuple[list[tuple[float, float, float]], float]:
    """Compute per-section median spectral flux onset strength for pick-attack transient checks."""
    if onset_env is None or len(onset_env) == 0:
        return [], 1.0

    pos_all = onset_env[onset_env > 1e-6]
    global_med = float(np.median(pos_all)) if pos_all.size > 0 else float(np.median(onset_env))
    global_med = max(global_med, 1e-6)

    total_dur = float(librosa.frames_to_time(len(onset_env), sr=sr, hop_length=hop_length))
    bounds = section_bounds_sec
    if not bounds:
        bounds = [(t0, min(total_dur + 1.0, t0 + 8.0)) for t0 in np.arange(0.0, max(total_dur, 0.1), 8.0)]

    sec_medians: list[tuple[float, float, float]] = []
    for s0, s1 in bounds:
        f0 = int(np.clip(librosa.time_to_frames(s0, sr=sr, hop_length=hop_length), 0, len(onset_env) - 1))
        f1 = max(f0 + 1, int(np.clip(librosa.time_to_frames(s1, sr=sr, hop_length=hop_length), 0, len(onset_env))))
        seg = onset_env[f0:f1]
        pos_seg = seg[seg > 1e-6]
        med_v = float(np.median(pos_seg)) if pos_seg.size >= 4 else global_med
        sec_medians.append((float(s0), float(s1), max(med_v, 1e-6)))
    return sec_medians, global_med


def _lookup_flux_peak_and_section_median(
    t_sec: float,
    onset_env: np.ndarray | None,
    sr: int,
    hop_length: int,
    sec_medians: list[tuple[float, float, float]],
    global_med: float,
    note_dict: dict | None = None,
) -> tuple[float, float]:
    """Return `(local_flux_peak, section_median_flux)` around `t_sec`."""
    if note_dict is not None and "onset_flux" in note_dict:
        pk = float(note_dict["onset_flux"])
        med = float(note_dict.get("section_median_flux", global_med))
        return pk, max(med, 1e-6)

    if onset_env is None or len(onset_env) == 0:
        return global_med, global_med

    f_on = int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=hop_length), 0, len(onset_env) - 1))
    w0 = max(0, f_on - 1)
    w1 = min(len(onset_env), f_on + 2)
    pk = float(np.max(onset_env[w0:w1]))

    sec_med = global_med
    for s0, s1, m_val in sec_medians:
        if s0 <= t_sec < s1:
            sec_med = m_val
            break
    return pk, sec_med


def mask_vocal_guitar_bleed(
    notes: list[dict],
    y_vocals: np.ndarray | None = None,
    guitar_onset_env: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    section_bounds_sec: list[tuple[float, float]] | None = None,
    vocal_contour: list[dict] | dict | None = None,
    y_guitar: np.ndarray | None = None,
) -> tuple[list[dict], int]:
    """
    Pure-DSP CQT Hygiene — Vocal-Guitar Bleed Masking:
      In the overlapping 300 Hz to 3000 Hz band (MIDI 60 to 84), cross-check guitar note
      candidates against the isolated vocal stem's active pitch/RMS contour. If a guitar
      candidate coincides with a high-confidence vocal syllable (where vocals dominate the
      300-3000 Hz band) and the guitar stem lacks a distinct pick-attack transient
      (local spectral flux onset peak < section median), suppress the bled note.
    """
    if not notes:
        return [], 0
    if y_vocals is None and vocal_contour is None:
        return [dict(n) for n in notes], 0

    sec_medians, global_med = _compute_section_flux_medians(
        guitar_onset_env, sr=sr, hop_length=hop_length, section_bounds_sec=section_bounds_sec
    )

    voc_rms = None
    gtr_band_rms = None
    voc_high_thresh = 1e9
    voc_cqt = None
    voc_midi_min = 58
    voc_n_bins = 29  # MIDI 58..86 covering 60..84 +/- 2 semitones
    if y_vocals is not None and y_vocals.size > 512 and float(np.max(np.abs(y_vocals))) > 1e-4:
        yv_band = bandpass_filter(y_vocals, sr, 280.0, 3100.0)
        voc_rms = librosa.feature.rms(y=yv_band, hop_length=hop_length)[0]
        if y_guitar is not None and y_guitar.size > 512:
            yg_band = bandpass_filter(y_guitar, sr, 280.0, 3100.0)
            gtr_band_rms = librosa.feature.rms(y=yg_band, hop_length=hop_length)[0]
        pos_v = voc_rms[voc_rms > 1e-4]
        if pos_v.size > 0:
            p90_v = float(np.percentile(pos_v, 90))
            voc_high_thresh = max(0.0045, 0.35 * p90_v)
            if p90_v >= 0.0045:
                try:
                    voc_cqt = np.abs(
                        librosa.cqt(
                            y=librosa.util.normalize(yv_band),
                            sr=sr,
                            hop_length=hop_length,
                            fmin=float(librosa.midi_to_hz(voc_midi_min)),
                            n_bins=voc_n_bins,
                            bins_per_octave=BINS_PER_OCTAVE,
                        )
                    )
                except Exception:
                    voc_cqt = None

    def _coincides_with_high_conf_vocal(t_s: float, t_e: float, pitch_m: int) -> bool:
        if isinstance(vocal_contour, list):
            for seg in vocal_contour:
                vs0 = float(seg.get("start_sec", 0.0))
                vs1 = float(seg.get("end_sec", vs0))
                v_conf = float(seg.get("confidence", seg.get("rms", 1.0)))
                if v_conf < float(seg.get("min_confidence", 0.60)):
                    continue
                if (vs0 - 0.035) <= t_s <= (vs1 + 0.035):
                    vp = seg.get("pitch")
                    if vp is None or abs(int(vp) - pitch_m) <= 2 or abs(abs(int(vp) - pitch_m) - 12) <= 1:
                        return True
            return False

        if isinstance(vocal_contour, dict):
            v_times = np.asarray(vocal_contour.get("times", []), dtype=np.float64)
            v_rms_arr = np.asarray(vocal_contour.get("rms", []), dtype=np.float64)
            v_pitches = vocal_contour.get("pitches")
            v_thr = float(vocal_contour.get("rms_thresh", 0.50))
            if v_times.size > 0 and v_rms_arr.size == v_times.size:
                idx_v = int(np.argmin(np.abs(v_times - t_s)))
                if abs(float(v_times[idx_v]) - t_s) <= 0.06 and float(v_rms_arr[idx_v]) >= v_thr:
                    if v_pitches is None:
                        return True
                    vp_val = float(v_pitches[idx_v])
                    if vp_val > 0 and (abs(vp_val - pitch_m) <= 2.0 or abs(abs(vp_val - pitch_m) - 12.0) <= 1.5):
                        return True
            return False

        if voc_rms is not None and len(voc_rms) > 0:
            f_v = int(np.clip(librosa.time_to_frames(t_s, sr=sr, hop_length=hop_length), 0, len(voc_rms) - 1))
            f_v_end = min(len(voc_rms), max(f_v + 2, int(librosa.time_to_frames(min(t_e, t_s + 0.12), sr=sr, hop_length=hop_length))))
            loc_v_rms = float(np.mean(voc_rms[f_v:f_v_end]))
            if loc_v_rms < voc_high_thresh:
                return False
            if gtr_band_rms is not None and len(gtr_band_rms) > f_v:
                fg1 = min(len(gtr_band_rms), max(f_v + 2, f_v_end))
                loc_g_rms = float(np.mean(gtr_band_rms[f_v:fg1]))
                if loc_v_rms < 1.50 * max(loc_g_rms, 1e-7):
                    return False
            if voc_cqt is not None and voc_cqt.shape[1] > f_v:
                fc1 = min(voc_cqt.shape[1], f_v + 3)
                v_slice = np.mean(voc_cqt[:, f_v:fc1], axis=1)
                v_pk = float(np.max(v_slice))
                if v_pk <= 1e-6:
                    return False
                b_cand = pitch_m - voc_midi_min
                b_lo = max(0, b_cand - 1)
                b_hi = min(voc_n_bins, b_cand + 2)
                if b_lo < b_hi and float(np.max(v_slice[b_lo:b_hi])) >= 0.48 * v_pk:
                    return True
                return False
            return True
        return False

    kept: list[dict] = []
    pruned = 0
    for n in notes:
        p = int(n["pitch"])
        t_s = float(n["start_sec"])
        t_e = float(n["end_sec"])
        if 60 <= p <= 84:
            flux_pk, sec_med = _lookup_flux_peak_and_section_median(
                t_s, guitar_onset_env, sr, hop_length, sec_medians, global_med, note_dict=n
            )
            if flux_pk < sec_med and _coincides_with_high_conf_vocal(t_s, t_e, p):
                pruned += 1
                continue
        kept.append(dict(n))

    return kept, pruned


def enforce_polyphony_and_min_duration(
    notes: list[dict],
    guitar_onset_env: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    section_bounds_sec: list[tuple[float, float]] | None = None,
    min_dur_sec: float = 0.128,
    coalesce_sec: float = 0.030,
    max_polyphony: int = 2,
) -> tuple[list[dict], dict]:
    """
    Pure-DSP CQT Candidate Polyphony Cap & Minimum Note Duration Filter:
      - Filter short non-transient CQT contour noise below `min_dur_sec`.
      - Coalesce simultaneous chord notes within `coalesce_sec` (30 ms).
      - Cap simultaneous note starts to `max_polyphony` (default 2-note dyads on PART GUITAR).
    """
    if not notes:
        return [], {"short_pruned": 0, "coalesced_clusters": 0, "polyphony_capped": 0}

    eff_min_dur = 0.1275 if abs(float(min_dur_sec) - 0.128) <= 5e-4 else float(min_dur_sec)
    sec_medians, global_med = _compute_section_flux_medians(
        guitar_onset_env, sr=sr, hop_length=hop_length, section_bounds_sec=section_bounds_sec
    )

    dur_filtered: list[dict] = []
    short_pruned = 0
    for n in notes:
        t_s = float(n["start_sec"])
        t_e = float(n["end_sec"])
        dur = t_e - t_s
        is_trans = bool(n.get("is_transient", False))
        if not is_trans and guitar_onset_env is not None and dur >= 0.058:
            flux_pk, sec_med = _lookup_flux_peak_and_section_median(
                t_s, guitar_onset_env, sr, hop_length, sec_medians, global_med, note_dict=n
            )
            if flux_pk >= 1.85 * sec_med:
                is_trans = True
        if dur < eff_min_dur and not is_trans:
            short_pruned += 1
            continue
        dur_filtered.append(dict(n))

    if not dur_filtered:
        return [], {"short_pruned": short_pruned, "coalesced_clusters": 0, "polyphony_capped": 0}

    dur_filtered.sort(key=lambda d: (float(d["start_sec"]), int(d["pitch"])))

    clusters: list[list[dict]] = []
    cur_cluster: list[dict] = [dur_filtered[0]]
    cluster_anchor = float(dur_filtered[0]["start_sec"])
    for item in dur_filtered[1:]:
        if float(item["start_sec"]) - cluster_anchor <= float(coalesce_sec) + 1e-9:
            cur_cluster.append(item)
        else:
            clusters.append(cur_cluster)
            cur_cluster = [item]
            cluster_anchor = float(item["start_sec"])
    clusters.append(cur_cluster)

    coalesced_notes: list[dict] = []
    coalesced_cluster_cnt = 0
    polyphony_capped = 0

    for cl in clusters:
        if len(cl) > 1:
            unique_starts = {round(float(x["start_sec"]), 6) for x in cl}
            if len(unique_starts) > 1:
                coalesced_cluster_cnt += 1
        best_anchor_note = max(cl, key=lambda x: float(x.get("amp", x.get("confidence", 1.0))))
        aligned_start = float(best_anchor_note["start_sec"])

        by_pitch: dict[int, dict] = {}
        for x in cl:
            p = int(x["pitch"])
            a = float(x.get("amp", x.get("confidence", 1.0)))
            x_copy = dict(x)
            x_copy["start_sec"] = aligned_start
            x_copy["end_sec"] = max(aligned_start + 0.030, float(x["end_sec"]))
            if p not in by_pitch:
                by_pitch[p] = x_copy
            else:
                prev_x = by_pitch[p]
                prev_x["end_sec"] = max(float(prev_x["end_sec"]), float(x_copy["end_sec"]))
                if a > float(prev_x.get("amp", prev_x.get("confidence", 1.0))):
                    prev_x["amp"] = a

        uniq_list = list(by_pitch.values())
        if len(uniq_list) > int(max_polyphony):
            polyphony_capped += len(uniq_list) - int(max_polyphony)
            uniq_list.sort(
                key=lambda x: float(x.get("amp", x.get("confidence", 1.0))),
                reverse=True,
            )
            uniq_list = uniq_list[: int(max_polyphony)]

        uniq_list.sort(key=lambda x: int(x["pitch"]))
        coalesced_notes.extend(uniq_list)

    coalesced_notes.sort(key=lambda d: (float(d["start_sec"]), int(d["pitch"])))
    return coalesced_notes, {
        "short_pruned": short_pruned,
        "coalesced_clusters": coalesced_cluster_cnt,
        "polyphony_capped": polyphony_capped,
    }


def run_guitar_cqt_hygiene(
    cqt_candidates: list[dict],
    y_vocals: np.ndarray | None = None,
    y_guitar: np.ndarray | None = None,
    guitar_onset_env: np.ndarray | None = None,
    sr: int = CQT_SR,
    hop_length: int = HOP_LENGTH,
    section_bounds_sec: list[tuple[float, float]] | None = None,
    vocal_contour: list[dict] | dict | None = None,
    midi_min: int = 36,
    midi_max: int = 88,
) -> tuple[list[dict], dict]:
    """
    Execute pure-DSP CQT pre-filtering strictly on CQT candidates extracted at calibrated onset frames:
      1. Frequency window clamping (`MIDI 36..88`)
      2. Simultaneous harmonic overtone ghost pruning (`+12`, `+19`, `+24` semitones at `<= 0.50x`)
      3. Decay-tail harmonic overtone ghost pruning (`+12`, `+19`, `+24` semitones at `>= 100 ms`, `<= 0.70x`)
      4. `vocals.wav` RMS/spectral bleed masking (`300-3000 Hz` / `MIDI 60..84` when guitar flux is weak)
    Never injects external onsets or overrides CQT `fresh_attack`.
    """
    n_raw = len(cqt_candidates)
    s1, n_freq = clamp_guitar_frequency_window(cqt_candidates, midi_min=midi_min, midi_max=midi_max)
    s2, n_sim = prune_simultaneous_harmonic_ghosts(s1, window_sec=0.050, max_amp_ratio=0.50)
    s3, n_dec = prune_decay_tail_harmonic_ghosts(
        s2, min_delay_sec=0.100, end_tol_sec=0.030, max_amp_ratio=0.70
    )
    s4, n_voc = mask_vocal_guitar_bleed(
        s3,
        y_vocals=y_vocals,
        guitar_onset_env=guitar_onset_env,
        sr=sr,
        hop_length=hop_length,
        section_bounds_sec=section_bounds_sec,
        vocal_contour=vocal_contour,
        y_guitar=y_guitar,
    )
    stats = {
        "raw_cqt_candidates": n_raw,
        "freq_clamped": n_freq,
        "sim_harmonic_pruned": n_sim,
        "decay_harmonic_pruned": n_dec,
        "harmonic_ghosts_pruned": n_sim + n_dec,
        "vocal_bleed_pruned": n_voc,
        "post_hygiene_candidates": len(s4),
    }
    return s4, stats


def evaluate_palm_mute_flag(
    f0_hz: float,
    decay_12db_sec: float,
    sixteenth_dur_sec: float,
    local_centroid_hz: float,
    mean_unmuted_centroid_hz: float,
) -> bool:
    """
    Palm-Mute Acoustic Detector:
      Flag `is_palm_mute = True` when `f0 < 165.0 Hz`, acoustic envelope `-12 dB` decay time
      `<= min(100 ms, duration of 1/16 note)`, and `local_centroid < 0.75 * mean_unmuted_centroid`.
    """
    if float(f0_hz) >= 165.0 or float(mean_unmuted_centroid_hz) <= 1e-6:
        return False
    max_decay = min(0.100, max(0.015, float(sixteenth_dur_sec)))
    return bool(
        float(decay_12db_sec) <= max_decay + 1e-9
        and float(local_centroid_hz) < 0.75 * float(mean_unmuted_centroid_hz)
    )


def select_rb3_chord_shape(
    pitches: list[int],
    root_prior_lane: int,
    dt_from_prev: int = 9999,
    allow_triads: bool = False,
) -> list[int]:
    """
    RB3-Safe Chord Voicing Matrix (`max_chord_notes=2` standard guitar dyad cap):
      - Close dyads / fast chord runs (3 <= ds <= 5 semitones) -> `1-2` (`GR`, `RY`, `YB`, `BO`)
      - Standard power/barre chords (6 <= ds <= 9 semitones) -> `1-3` (`GY`, `RB`, `YO`)
      - Octaves / sus2 / pedal riffs (ds >= 10 semitones) -> `1-4` (`GB`, `RO`)
      - When `allow_triads=True`, STRICTLY PROHIBITS any 3-note chord containing both Green (0)
        and Orange (4) (`GRO`, `GYO`, `GBO`) and any 4/5-note chords.
    """
    uniq_p = sorted(set(int(p) for p in pitches))
    r_prior = int(np.clip(root_prior_lane, 0, 4))
    if len(uniq_p) <= 1:
        return [r_prior]

    ds = uniq_p[-1] - uniq_p[0]

    if allow_triads and len(uniq_p) >= 3 and dt_from_prev > GRID_16TH:
        iv1 = uniq_p[1] - uniq_p[0]
        iv2 = uniq_p[2] - uniq_p[1]
        is_pure_power_oct = (len(uniq_p) == 3 and iv1 == 7 and iv2 == 5)
        is_rich_triad_or_7th = (not is_pure_power_oct) and (
            len(uniq_p) >= 4
            or ds in (6, 8, 10, 11)
            or (iv1 in (3, 4) and iv2 in (3, 4))
        )
        if is_rich_triad_or_7th:
            if iv1 in (3, 4) and (uniq_p[2] - uniq_p[0]) >= 8 and r_prior == 0:
                return [0, 1, 3]  # GBR
            if r_prior <= 0:
                return [0, 1, 2]  # GRY
            if r_prior == 1:
                return [1, 2, 3]  # RYB
            return [2, 3, 4]      # YBO

    # 2-note interval-proportional dyad voicings
    if ds <= 5 or (dt_from_prev <= GRID_16TH and ds < 10):
        r = int(np.clip(r_prior, 0, 3))
        return [r, r + 1]  # 1-2: GR, RY, YB, BO
    if ds <= 9:
        r = int(np.clip(r_prior, 0, 2))
        return [r, r + 2]  # 1-3: GY, RB, YO
    r = int(np.clip(r_prior, 0, 1))
    return [r, r + 3]      # 1-4: GB, RO


def resolve_isolated_16th_pairs(events: list[dict]) -> list[dict]:
    """
    Eliminate isolated 'two quick + space' 16th-note double-taps (`dt == 120` ticks preceded by
    `>= 240` ticks and followed by `>= 360` ticks of space, NOT part of a >= 3-note 16th run):
      - If shifting the off-beat 16th note (`tick % 240 == 120`) onto the adjacent unoccupied
        8th-note slot (`+120` ticks, turning `0, 120` into `0, 240`) leaves `>= 240` ticks to the
        next note, shift it to that 8th-note slot.
      - Otherwise merge/drop the weaker off-beat 16th note into the on-beat note.
    """
    if len(events) < 2:
        return events

    evs = sorted(events, key=lambda e: int(e["tick"]))
    drop_indices = set()
    n = len(evs)

    i = 1
    while i < n:
        if (i - 1) in drop_indices:
            i += 1
            continue
        t0 = int(evs[i - 1]["tick"])
        t1 = int(evs[i]["tick"])
        dt = t1 - t0
        is_protected_trill = (
            evs[i - 1].get("is_trill", False)
            or evs[i].get("is_trill", False)
            or (evs[i - 1].get("is_banjo_or_trill", False) and evs[i].get("is_banjo_or_trill", False))
        )
        if dt == GRID_16TH and not is_protected_trill:
            prev_gap = (t0 - int(evs[i - 2]["tick"])) if i >= 2 else 999999
            next_gap = (int(evs[i + 1]["tick"]) - t1) if (i + 1) < n else 999999
            if prev_gap >= GRID_8TH and next_gap >= 360:
                if (t1 % GRID_8TH) == GRID_16TH:
                    target_8th = t1 + GRID_16TH
                    gap_after_shift = (int(evs[i + 1]["tick"]) - target_8th) if (i + 1) < n else 999999
                    if gap_after_shift >= GRID_8TH:
                        evs[i]["tick"] = target_8th
                        evs[i]["tick_raw"] = float(target_8th)
                    else:
                        merged_end = max(
                            t0 + int(evs[i - 1].get("raw_dur", TAP_GATE_TICKS)),
                            t1 + int(evs[i].get("raw_dur", TAP_GATE_TICKS)),
                        )
                        evs[i - 1]["raw_dur"] = max(TAP_GATE_TICKS, merged_end - t0)
                        drop_indices.add(i)
                elif (t0 % GRID_8TH) == GRID_16TH:
                    target_prev_8th = t0 - GRID_16TH
                    gap_before_shift = (
                        (target_prev_8th - int(evs[i - 2]["tick"])) if i >= 2 else 999999
                    )
                    if target_prev_8th >= 0 and gap_before_shift >= GRID_8TH:
                        evs[i - 1]["tick"] = target_prev_8th
                        evs[i - 1]["tick_raw"] = float(target_prev_8th)
                    else:
                        merged_end = max(
                            t0 + int(evs[i - 1].get("raw_dur", TAP_GATE_TICKS)),
                            t1 + int(evs[i].get("raw_dur", TAP_GATE_TICKS)),
                        )
                        evs[i]["raw_dur"] = max(TAP_GATE_TICKS, merged_end - t1)
                        drop_indices.add(i - 1)
                i += 2
                continue
        i += 1

    return [e for idx, e in enumerate(evs) if idx not in drop_indices]


def apply_magnetic_grid_gravity(
    raw_events: list[dict], is_bass: bool = False, ai_mode: bool = False
) -> list[dict]:
    """
    Snap isolated off-beat 16th notes (`tick % 240 == 120`) onto the 8th-note grid (`240` ticks)
    when their unquantized tick was within threshold of an 8th-note boundary AND they are not part
    of a consecutive >= 3-note 16th-note run (preserving genuine 16th banjo rolls and trills while
    eliminating off-beat quantization jitter).
    When `ai_mode=True`, also require any off-beat 16th note not in a >= 4-note trill/run to have
    strong transient prominence (`attack_rms >= 1.25 * prev_attack_rms`), otherwise snap it onto
    the nearest 8th-note boundary (`240` ticks).
    """
    if len(raw_events) < 2:
        return raw_events

    raw_Events_sorted = sorted(raw_events, key=lambda e: e["tick_raw"])
    q16_ticks = [int(round(e["tick_raw"] / GRID_16TH) * GRID_16TH) for e in raw_Events_sorted]

    # Identify indices that belong to a genuine >= 3-note (or >= 4-note for AI mode) consecutive 16th-note chain
    in_16th_chain = [False] * len(raw_Events_sorted)
    in_4note_16th_chain = [False] * len(raw_Events_sorted)
    for i in range(len(raw_Events_sorted)):
        prev_is_16th = i > 0 and abs(q16_ticks[i] - q16_ticks[i - 1] - GRID_16TH) <= 10
        next_is_16th = (
            i + 1 < len(raw_Events_sorted)
            and abs(q16_ticks[i + 1] - q16_ticks[i] - GRID_16TH) <= 10
        )
        prev2_is_16th = i > 1 and abs(q16_ticks[i - 1] - q16_ticks[i - 2] - GRID_16TH) <= 10
        next2_is_16th = (
            i + 2 < len(raw_Events_sorted)
            and abs(q16_ticks[i + 2] - q16_ticks[i + 1] - GRID_16TH) <= 10
        )
        prev3_is_16th = i > 2 and abs(q16_ticks[i - 2] - q16_ticks[i - 3] - GRID_16TH) <= 10
        next3_is_16th = (
            i + 3 < len(raw_Events_sorted)
            and abs(q16_ticks[i + 3] - q16_ticks[i + 2] - GRID_16TH) <= 10
        )
        if (prev_is_16th and next_is_16th) or (prev_is_16th and prev2_is_16th) or (next_is_16th and next2_is_16th):
            in_16th_chain[i] = True
        if (
            (prev_is_16th and prev2_is_16th and prev3_is_16th)
            or (prev_is_16th and prev2_is_16th and next_is_16th)
            or (prev_is_16th and next_is_16th and next2_is_16th)
            or (next_is_16th and next2_is_16th and next3_is_16th)
        ):
            in_4note_16th_chain[i] = True

    snap_tol = 46.0 if is_bass else 25.0
    for i, ev in enumerate(raw_Events_sorted):
        q_t = q16_ticks[i]
        if (q_t % GRID_8TH == GRID_16TH) and not (
            ev.get("is_banjo_or_trill", False)
            or ev.get("is_trill", False)
            or ev.get("is_legato_shift", False)
        ):
            nearest_8th = int(round(ev["tick_raw"] / GRID_8TH) * GRID_8TH)
            if ai_mode and not in_4note_16th_chain[i]:
                prev_rms = float(raw_Events_sorted[i - 1].get("attack_rms", 1.0)) if i > 0 else 1.0
                if float(ev.get("attack_rms", 1.0)) < 1.25 * prev_rms:
                    q_t = nearest_8th
            elif is_bass:
                if not in_16th_chain[i] and abs(ev["tick_raw"] - nearest_8th) <= snap_tol:
                    q_t = nearest_8th
            else:
                if abs(ev["tick_raw"] - nearest_8th) <= snap_tol and ev.get("attack_rms", 1.0) < 0.8:
                    q_t = nearest_8th
        ev["tick"] = q_t

    return resolve_isolated_16th_pairs(raw_Events_sorted)


def auto_calibrate_onsets(
    onset_env: np.ndarray,
    sr: int,
    hop_length: int,
    beat_times: np.ndarray | None = None,
    role: str = "guitar",
    intensity: str = "standard",
    wait: int = 3,
    rms: np.ndarray | None = None,
    mix_rms: np.ndarray | None = None,
    mix_floor: float = 0.0,
) -> tuple[np.ndarray, float, dict]:
    """
    100% offline, local CPU Auto-Calibrating Stem Profiler:
      - Computes Active Measure Ratio (measures with mean energy >= 15% of 90th-percentile measure energy)
      - Computes stem Crest Factor (`p95 / mean_positive`)
      - Binary-searches `delta` in `[0.025, 0.35]` (10 steps) to hit role- and intensity-specific
        Active Notes-Per-Second (NPS) targets.
    """
    onset_env = np.asarray(onset_env, dtype=np.float64)
    n_frames = len(onset_env)
    total_dur = max(1.0, float(n_frames * hop_length) / float(sr))

    raw_ref = (
        np.asarray(rms, dtype=np.float64) * onset_env
        if (rms is not None and len(rms) == n_frames)
        else np.square(onset_env)
    )
    energy_ref = raw_ref

    # 1. Compute Active Measure Ratio & active_duration_sec (mean energy >= 15% of 90th-percentile measure energy)
    meas_spans = []
    if beat_times is not None and len(beat_times) >= 5:
        for m_start_idx in range(0, len(beat_times) - 1, 4):
            t0 = float(beat_times[m_start_idx])
            t1 = float(beat_times[min(m_start_idx + 4, len(beat_times) - 1)])
            if total_dur > 10.0 and t1 <= FIRST_GEM_MIN_SEC:
                continue
            if t1 > t0:
                meas_spans.append((t0, t1))
    if not meas_spans:
        win_sec = 2.0
        n_wins = max(1, int(np.ceil(total_dur / win_sec)))
        for w in range(n_wins):
            t0 = w * win_sec
            t1 = min(total_dur, (w + 1) * win_sec)
            if t1 > t0:
                meas_spans.append((t0, t1))

    meas_energies = []
    for t0, t1 in meas_spans:
        f0 = max(0, min(n_frames - 1, int(librosa.time_to_frames(t0, sr=sr, hop_length=hop_length))))
        f1 = max(f0 + 1, min(n_frames, int(librosa.time_to_frames(t1, sr=sr, hop_length=hop_length))))
        meas_energies.append(float(np.mean(energy_ref[f0:f1])))

    pos_m = [e for e in meas_energies if e > 1e-12]
    p90_m = float(np.percentile(pos_m, 90)) if pos_m else 1.0
    active_thresh = 0.15 * p90_m

    active_measures = 0
    active_dur_sum = 0.0
    for (t0, t1), e_val in zip(meas_spans, meas_energies):
        if e_val >= active_thresh:
            active_measures += 1
            active_dur_sum += (t1 - t0)

    active_bars_pct = 100.0 * float(active_measures) / float(max(1, len(meas_spans)))
    active_duration_sec = max(1.0, 0.25 * total_dur, active_dur_sum)

    # 2. Compute Crest Factor
    pos_env = onset_env[onset_env > 1e-7]
    if pos_env.size > 0:
        crest_factor = float(np.percentile(onset_env, 95) / (float(np.mean(pos_env)) + 1e-6))
    else:
        crest_factor = 1.0

    # 3. Adaptive RMS Floor (25th percentile of active energy)
    if rms is not None and np.any(rms > 1e-5):
        act_rms = rms[rms > 1e-5]
        p25_rms = float(np.percentile(act_rms, 25))
        stem_floor = p25_rms * (0.10 if role == "bass" else 0.15)
    else:
        stem_floor = 0.0

    # 4. Target Active NPS window scaled by intensity (v4.5 playability baseline)
    intensity_scale = {"chill": 0.82, "standard": 1.0, "technical": 1.20}.get(intensity, 1.0)
    role_lower = role.lower()
    if role_lower == "bass":
        min_nps = 1.55 * intensity_scale
        max_nps = 2.95 * intensity_scale
        alpha_crest = float(np.clip((crest_factor - 1.75) / (3.25 - 1.75), 0.0, 1.0))
        target_nps = (1.85 + alpha_crest * (2.75 - 1.85)) * intensity_scale
    elif role_lower == "keys":
        min_nps = 1.40 * intensity_scale
        max_nps = 2.80 * intensity_scale
        target_nps = 2.05 * intensity_scale
    else:
        min_nps = 2.20 * intensity_scale
        max_nps = 3.80 * intensity_scale
        if crest_factor < 3.10:
            target_nps = 2.30 * intensity_scale
        elif active_duration_sec > 180.0:
            target_nps = 2.02 * intensity_scale
        else:
            target_nps = 2.95 * intensity_scale

    # 5. 10-step binary search on delta in [0.025, 0.35]
    lo, hi = 0.025, 0.350
    best_delta = 0.5 * (lo + hi)
    best_frames = np.array([], dtype=np.int64)
    best_nps = 0.0
    best_err = float("inf")

    for _ in range(10):
        mid = 0.5 * (lo + hi)
        cand = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
            backtrack=False,
            delta=mid,
            wait=wait,
            units="frames",
        )
        cand = np.asarray(cand, dtype=np.int64)
        if total_dur > 10.0 and cand.size > 0:
            ts = librosa.frames_to_time(cand, sr=sr, hop_length=hop_length)
            if rms is not None:
                valid = [
                    int(f)
                    for f, t_val in zip(cand, ts)
                    if is_onset_audible(float(t_val), sr, mix_rms, mix_floor, rms, stem_floor)
                ]
            else:
                valid = [int(f) for f, t_val in zip(cand, ts) if float(t_val) >= FIRST_GEM_MIN_SEC]
            cand = np.asarray(valid, dtype=np.int64)

        cand_nps = float(len(cand)) / active_duration_sec
        err = abs(cand_nps - target_nps)
        if err < best_err:
            best_err = err
            best_delta = mid
            best_frames = cand
            best_nps = cand_nps

        if cand_nps > target_nps:
            lo = mid
        else:
            hi = mid

    print(
        f"  [AutoProfile] PART {role.upper()}: crest={crest_factor:.2f}, "
        f"active_bars={active_bars_pct:.0f}%, calibrated_delta={best_delta:.3f} -> "
        f"{len(best_frames)} onsets ({best_nps:.2f} active NPS)",
        flush=True,
    )
    profile = {
        "role": role,
        "intensity": intensity,
        "crest_factor": crest_factor,
        "active_bars_pct": active_bars_pct,
        "active_duration_sec": active_duration_sec,
        "calibrated_delta": best_delta,
        "stem_floor": stem_floor,
        "active_nps": best_nps,
        "min_nps": min_nps,
        "max_nps": max_nps,
        "target_nps": target_nps,
        "onset_count": int(len(best_frames)),
    }
    return best_frames, best_delta, profile


def route_lead_dominance(
    guitar_events: list[dict],
    hook_events: list[dict],
    beat_times: np.ndarray | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
    min_gap_sec: float = 0.40,
    salience_ratio: float = 1.35,
) -> list[dict]:
    """
    Symbolic Note-Event Lead Dominance Router:
      - Replaces raw audio waveform addition with symbolic note-event splicing (preventing
        phase comb-filtering and CQT chord blurring).
      - In 4-beat measures or inter-onset gaps (>= 0.40s) where `guitar.wav` drops out or plays
        sparse background chops while `piano.wav` or melodic `other.wav` (150-3200 Hz) has
        prominent hook salience (> 1.35x guitar salience), splices the symbolic hook note events
        cleanly into `PART GUITAR` before running the Viterbi solver.
    """
    if not hook_events:
        return list(guitar_events)
    if not guitar_events:
        return [dict(ev, is_hook=True) for ev in sorted(hook_events, key=lambda e: int(e["tick"]))]

    bar_ticks = 4 * int(ticks_per_beat)
    if beat_times is not None and len(beat_times) >= 2:
        med_beat_sec = float(np.median(np.diff(beat_times)))
        sec_per_tick = max(1e-6, med_beat_sec / float(ticks_per_beat))
    else:
        sec_per_tick = 0.5 / float(ticks_per_beat)  # default 120 BPM
    min_gap_ticks = int(round(min_gap_sec / sec_per_tick))

    def _ev_salience(ev: dict) -> float:
        return float(ev.get("strength", ev.get("salience", ev.get("attack_rms", 1.0))))

    g_sorted = [dict(e) for e in sorted(guitar_events, key=lambda e: int(e["tick"]))]
    h_sorted = [dict(e) for e in sorted(hook_events, key=lambda e: int(e["tick"]))]

    g_saliences = [_ev_salience(e) for e in g_sorted]
    g_p80 = float(np.percentile(g_saliences, 80)) if g_saliences else 1.0

    g_by_bar = {}
    for ev in g_sorted:
        b = int(ev["tick"]) // bar_ticks
        g_by_bar.setdefault(b, []).append(ev)

    h_by_bar = {}
    for ev in h_sorted:
        b = int(ev["tick"]) // bar_ticks
        h_by_bar.setdefault(b, []).append(ev)

    spliced_hooks = []
    spliced_ticks = set()
    routed_bars = set()

    # 1. Measure-level routing: where guitar drops out or plays sparse background chops
    for b, h_list in sorted(h_by_bar.items()):
        g_list = g_by_bar.get(b, [])
        g_bar_sal = float(sum(_ev_salience(e) for e in g_list))
        h_bar_sal = float(sum(_ev_salience(e) for e in h_list))
        sparse_guitar = len(g_list) == 0 or (len(g_list) <= 2 and g_bar_sal < 1.25 * g_p80)
        if sparse_guitar and h_bar_sal > salience_ratio * max(g_bar_sal, 1e-6):
            routed_bars.add(b)
            for hev in h_list:
                ht = int(hev["tick"])
                if not any(abs(ht - int(gev["tick"])) < GRID_16TH and _ev_salience(gev) >= _ev_salience(hev) for gev in g_list):
                    h_copy = dict(hev)
                    h_copy["is_hook"] = True
                    spliced_hooks.append(h_copy)
                    spliced_ticks.add(ht)

    # 2. Sub-measure gap routing (>= 0.40s inter-onset/sustain gap in guitar)
    gap_intervals = []
    first_g_tick = int(g_sorted[0]["tick"])
    if first_g_tick >= min_gap_ticks:
        gap_intervals.append((0, first_g_tick, 0.0))

    for idx in range(len(g_sorted) - 1):
        cur_ev = g_sorted[idx]
        nxt_ev = g_sorted[idx + 1]
        t_cur = int(cur_ev["tick"])
        t_nxt = int(nxt_ev["tick"])
        if (t_nxt - t_cur) >= min_gap_ticks:
            local_g_sal = 0.35 * min(_ev_salience(cur_ev), _ev_salience(nxt_ev))
            gap_intervals.append((t_cur + GRID_16TH, t_nxt - GRID_16TH, local_g_sal))

    last_g = g_sorted[-1]
    last_g_end = int(last_g["tick"]) + int(last_g.get("raw_dur", GRID_16TH))
    max_h_tick = int(h_sorted[-1]["tick"])
    if max_h_tick - last_g_end >= min_gap_ticks:
        gap_intervals.append((last_g_end, max_h_tick + GRID_16TH, 0.0))

    for g_start, g_end, local_g_ref in gap_intervals:
        if g_end < g_start:
            continue
        for hev in h_sorted:
            ht = int(hev["tick"])
            if ht in spliced_ticks:
                continue
            if g_start <= ht <= g_end and _ev_salience(hev) > salience_ratio * local_g_ref:
                h_copy = dict(hev)
                h_copy["is_hook"] = True
                spliced_hooks.append(h_copy)
                spliced_ticks.add(ht)
                routed_bars.add(ht // bar_ticks)

    merged_by_tick = {int(ev["tick"]): ev for ev in g_sorted}
    for hev in spliced_hooks:
        ht = int(hev["tick"])
        if ht not in merged_by_tick or _ev_salience(hev) > _ev_salience(merged_by_tick[ht]):
            merged_by_tick[ht] = hev

    merged = [merged_by_tick[t] for t in sorted(merged_by_tick.keys())]
    return merged


def _extract_symbolic_hook_candidates(
    y_guitar_raw: np.ndarray,
    sr: int,
    beat_times: np.ndarray | None,
    beat_ticks: np.ndarray | None,
    midi_min: int,
    midi_max: int,
    piano_path: str | None,
    other_path: str | None,
    mix_rms: np.ndarray | None,
    mix_floor: float,
    ai_mode: bool = False,
) -> tuple[list[dict], int]:
    """
    Independently extract candidate melodic hook note events (150-3200 Hz) from `piano.wav`
    and `other.wav` for symbolic splicing into `PART GUITAR`.
    When `ai_mode=True`, lowers minimum crest to `1.60` and hook onset `delta` to `0.085`
    to capture soft AI synth/brass/guitar-morph hooks in `other.wav`.
    """
    if beat_times is None or beat_ticks is None or len(beat_times) < 2:
        return [], 0

    yg_mel = bandpass_filter(y_guitar_raw, sr, 150.0, 3200.0)
    rg = librosa.feature.rms(y=yg_mel, hop_length=HOP_LENGTH)[0]
    n_frames = len(rg)
    g_pos = rg[rg > 1e-5]
    g_p85 = float(np.percentile(g_pos, 85)) if g_pos.size > 0 else 1.0

    hook_candidates = []
    active_hook_bars = set()
    n_bins = midi_max - midi_min + 1
    fmin = float(librosa.midi_to_hz(midi_min))

    crest_pairs = (
        [(piano_path, 1.60), (other_path, 1.60)]
        if ai_mode
        else [(piano_path, 2.10), (other_path, 2.35)]
    )
    hook_delta = 0.085 if ai_mode else 0.135
    sal_mult = 0.85 if ai_mode else 1.35
    min_h_rms = 0.0008 if ai_mode else 0.003

    for h_path, min_crest in crest_pairs:
        if not h_path or not os.path.exists(h_path):
            continue
        yh, _ = librosa.load(h_path, sr=sr, mono=True)
        min_l = min(len(y_guitar_raw), len(yh))
        yh_mel = bandpass_filter(yh[:min_l], sr, 150.0, 3200.0)
        if len(yh_mel) < len(y_guitar_raw):
            yh_mel = np.pad(yh_mel, (0, len(y_guitar_raw) - len(yh_mel)))
        rh = librosa.feature.rms(y=yh_mel, hop_length=HOP_LENGTH)[0][:n_frames]
        if float(np.max(rh)) < 0.0004:
            continue

        yh_norm = librosa.util.normalize(yh_mel)
        oenv_h = librosa.onset.onset_strength(y=yh_norm, sr=sr, hop_length=HOP_LENGTH)
        pos_h = oenv_h[oenv_h > 1e-6]
        crest_h = (
            float(np.percentile(oenv_h, 95) / (float(np.mean(pos_h)) + 1e-6))
            if pos_h.size > 0
            else 0.0
        )
        if crest_h < min_crest:
            continue

        # Identify measures and >= 0.40s gaps where hook salience exceeds guitar salience
        hook_frame_mask = np.zeros(n_frames, dtype=bool)
        if len(beat_times) >= 5:
            for m_idx in range(0, len(beat_times) - 1, 4):
                t0 = float(beat_times[m_idx])
                t1 = float(beat_times[min(m_idx + 4, len(beat_times) - 1)])
                f0 = max(0, min(n_frames - 1, int(librosa.time_to_frames(t0, sr=sr, hop_length=HOP_LENGTH))))
                f1 = max(f0 + 1, min(n_frames, int(librosa.time_to_frames(t1, sr=sr, hop_length=HOP_LENGTH))))
                g_bar = float(np.mean(rg[f0:f1]))
                h_bar = float(np.mean(rh[f0:f1]))
                if g_bar < 0.55 * g_p85 and h_bar > sal_mult * g_bar and h_bar > min_h_rms:
                    hook_frame_mask[f0:f1] = True
                    active_hook_bars.add(m_idx // 4)

        raw_gap = (rg < 0.55 * g_p85) & (rh > sal_mult * rg) & (rh > min_h_rms)
        min_gap_frames = max(1, int(round(0.40 * sr / HOP_LENGTH)))
        idx_f = 0
        while idx_f < n_frames:
            if raw_gap[idx_f]:
                j_f = idx_f + 1
                while j_f < n_frames and raw_gap[j_f]:
                    j_f += 1
                if (j_f - idx_f) >= min_gap_frames:
                    hook_frame_mask[idx_f:j_f] = True
                idx_f = j_f
            else:
                idx_f += 1

        if not np.any(hook_frame_mask):
            continue

        cqt_h = np.abs(
            librosa.cqt(
                y=yh_norm,
                sr=sr,
                hop_length=HOP_LENGTH,
                fmin=fmin,
                n_bins=n_bins,
                bins_per_octave=BINS_PER_OCTAVE,
            )
        )
        rms_h_norm = librosa.feature.rms(y=yh_norm, hop_length=HOP_LENGTH)[0]
        act_rh = rms_h_norm[rms_h_norm > 1e-5]
        h_floor = float(np.percentile(act_rh, 25)) * (0.10 if ai_mode else 0.15) if act_rh.size > 0 else 0.0

        h_frames = librosa.onset.onset_detect(
            onset_envelope=oenv_h,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=hook_delta,
            wait=3,
            units="frames",
        )
        num_cqt = cqt_h.shape[1]
        for idx_on, f_on in enumerate(h_frames):
            f_on = int(np.clip(f_on, 0, min(num_cqt - 1, n_frames - 1)))
            if not hook_frame_mask[f_on]:
                continue
            t_sec = float(librosa.frames_to_time(f_on, sr=sr, hop_length=HOP_LENGTH))
            if not is_onset_audible(t_sec, sr, mix_rms, mix_floor, rms_h_norm, h_floor):
                continue

            f_next = int(h_frames[idx_on + 1]) if idx_on + 1 < len(h_frames) else num_cqt
            f_next = max(f_on + 1, min(f_next, num_cqt))
            f_win_end = min(f_on + 4, f_next)
            mag_slice = np.mean(cqt_h[:, f_on:f_win_end], axis=1)
            sieved = harmonic_sieve(mag_slice)
            p_bin = int(np.argmax(sieved))
            p_val = float(sieved[p_bin])
            if p_val <= 1e-8:
                continue

            p_midi = midi_min + p_bin
            peak_rms, f_rel = measure_rms_attack_and_release(rms_h_norm, f_on, f_next)
            t_rel_sec = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))
            tick_on_raw = float(np.interp(t_sec, beat_times, beat_ticks))
            tick_rel_raw = float(np.interp(t_rel_sec, beat_times, beat_ticks))
            q_tick = int(round(tick_on_raw / GRID_16TH) * GRID_16TH)
            raw_dur = max(TAP_GATE_TICKS, int(round(tick_rel_raw - tick_on_raw)))
            local_ratio = float(rh[f_on]) / max(float(rg[f_on]), 1e-6)

            hook_candidates.append(
                {
                    "tick": q_tick,
                    "tick_raw": tick_on_raw,
                    "pitches": [p_midi],
                    "raw_dur": raw_dur,
                    "rel_offset": int(f_rel - f_on),
                    "strength": p_val * min(3.0, max(1.4, local_ratio)),
                    "attack_rms": float(peak_rms),
                    "is_banjo_or_trill": False,
                    "is_hook": True,
                }
            )
            active_hook_bars.add(q_tick // (4 * TICKS_PER_BEAT))

    return hook_candidates, len(active_hook_bars)


def synthesize_ai_rhythm_pocket(
    guitar_events: list[dict],
    bass_events: list[dict],
    ticks_per_beat: int = TICKS_PER_BEAT,
    beat_times: np.ndarray | None = None,
    kick_ticks: list[int] | None = None,
) -> tuple[list[dict], int, int]:
    """
    Strategy 4 -- "Rhythm Pocket" Root-Chug Fallback for AI Midrange Dropouts:
      In AI-generated songs where midrange stems (`guitar.wav` + `other.wav`) duck out in a
      measure (`<= 1` guitar/hook note and `>= 960` ticks of empty space) while `PART BASS`
      keeps driving (`>= 2` active notes), fills at most 2 to 3 empty beat slots in that measure
      aligned to `GRID_HALF` (`960` ticks) or `GRID_4TH` (`480` ticks, staying `>= 480` ticks clear
      of any existing guitar/hook note) with root/fifth chugs (`bass_pitch + 12` plus a root+fifth
      dyad on phrase downbeats) locked to bass and kick timestamps.
    """
    if not bass_events:
        return list(guitar_events), 0, 0

    bar_ticks = 4 * int(ticks_per_beat)
    g_by_bar = {}
    for ev in guitar_events:
        b = int(ev["tick"]) // bar_ticks
        g_by_bar.setdefault(b, []).append(ev)

    b_by_bar = {}
    for ev in bass_events:
        b = int(ev["tick"]) // bar_ticks
        b_by_bar.setdefault(b, []).append(ev)

    if not b_by_bar:
        return list(guitar_events), 0, 0

    max_bar = max(max(b_by_bar.keys()), max(g_by_bar.keys()) if g_by_bar else 0)
    qualifying_bars = []
    for b in range(0, max_bar + 1):
        if beat_times is not None and (b * 4) < len(beat_times):
            if float(beat_times[b * 4]) < FIRST_GEM_MIN_SEC:
                continue
        g_notes = sorted(g_by_bar.get(b, []), key=lambda e: int(e["tick"]))
        b_notes = b_by_bar.get(b, [])
        if len(g_notes) <= 1 and len(b_notes) >= 2:
            pts = [b * bar_ticks] + [int(e["tick"]) for e in g_notes] + [(b + 1) * bar_ticks]
            max_empty_gap = max(pts[i + 1] - pts[i] for i in range(len(pts) - 1))
            if max_empty_gap >= 960:
                qualifying_bars.append(b)

    if not qualifying_bars:
        return list(guitar_events), 0, 0

    existing_ticks = sorted(set(int(ev["tick"]) for ev in guitar_events))
    kick_set = set(int(k) for k in kick_ticks) if kick_ticks else set()
    pocket_notes = []
    pocket_bars = 0

    for b in qualifying_bars:
        b_notes = sorted(b_by_bar.get(b, []), key=lambda e: int(e["tick"]))
        avail_notes = [
            ev
            for ev in b_notes
            if ((int(ev["tick"]) - b * bar_ticks) % GRID_4TH == 0)
            and all(abs(int(ev["tick"]) - gt) >= GRID_4TH for gt in existing_ticks)
        ]
        if not avail_notes:
            continue

        # Prefer half-note anchors (Beats 1 & 3) plus at most 1 kick/quarter-note anchor (2 to 3 notes/bar)
        half_notes = [ev for ev in avail_notes if ((int(ev["tick"]) - b * bar_ticks) % GRID_HALF == 0)]
        other_quarters = [ev for ev in avail_notes if ((int(ev["tick"]) - b * bar_ticks) % GRID_HALF != 0)]
        kick_quarters = [ev for ev in other_quarters if int(ev["tick"]) in kick_set]
        extra_Pool = kick_quarters if kick_quarters else other_quarters
        ordered_candidates = half_notes + extra_Pool
        max_to_add = max(1, 3 - len(g_by_bar.get(b, [])))
        chosen_notes = sorted(ordered_candidates[:max_to_add], key=lambda e: int(e["tick"]))
        if not chosen_notes:
            continue

        bar_added = False
        for n_idx, b_ev in enumerate(chosen_notes):
            t = int(b_ev["tick"])
            if any(abs(t - gt) < GRID_4TH for gt in existing_ticks):
                continue
            b_pitch = int(min(b_ev.get("pitches", [40])))
            g_root = int(np.clip(b_pitch + 12, 40, 76))
            # Place a root+fifth power chord on the downbeat of every 2nd pocket measure
            if (pocket_bars % 2 == 0) and n_idx == 0 and ((t - b * bar_ticks) == 0):
                pitches = [g_root, min(88, g_root + 7)]
            else:
                pitches = [g_root]
            dur = min(int(b_ev.get("raw_dur", GRID_8TH)), GRID_4TH)
            pocket_notes.append(
                {
                    "tick": t,
                    "tick_raw": float(t),
                    "pitches": pitches,
                    "raw_dur": max(TAP_GATE_TICKS, dur),
                    "rel_offset": 2,
                    "strength": float(b_ev.get("strength", 1.0)),
                    "attack_rms": float(b_ev.get("attack_rms", 0.5)),
                    "is_banjo_or_trill": False,
                    "is_ai_pocket": True,
                }
            )
            existing_ticks.append(t)
            bar_added = True
        if bar_added:
            pocket_bars += 1

    if not pocket_notes:
        return list(guitar_events), 0, 0

    merged = sorted(list(guitar_events) + pocket_notes, key=lambda e: int(e["tick"]))
    return merged, len(pocket_notes), pocket_bars


def route_bass_secondary_guitar(
    bass_events: list[dict],
    guitar_events: list[dict],
    ticks_per_beat: int = TICKS_PER_BEAT,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    guitar_wav: str | None = None,
    other_wav: str | None = None,
    mix_wav: str | None = None,
    min_empty_measures: int = 2,
    handoff_gap_ticks: int = GRID_4TH,
    max_notes_per_measure: int = 6,
) -> tuple[list[dict], int, int]:
    """
    Secondary Guitar-to-Bass Crossover Router (v5.4):
      1. Detects Bass dropouts (>= `min_empty_measures` consecutive 4-beat measures after
         FIRST_GEM_MIN_SEC, default 2 measures) where `bass_events` has 0 notes OR at most 1 weak
         ghost note (`attack_rms < 0.32 * median_bass_rms` and `raw_dur <= 120`, stripped when
         routing crossover notes) while `guitar_events` is active (>= 2 notes per measure across
         at least half the span).
      2. Extracts the secondary / lower-register Guitar-2 contour (MIDI 38-67, D2-G4, 73-392 Hz)
         using the lower CQT harmonic peak (plus Left-vs-Right stereo channel differences when
         stereo `guitar.wav` is available) and lower root pitches `min(pitches)` from polyphonic
         dyads/harmonies, emitting strictly single-note events (`0` chords) quantized to the
         8th/quarter rhythm grid (240/480 ticks), cleaned with `resolve_isolated_16th_pairs`,
         and capped at <= 6 notes per measure (~1.5-2.5 active NPS).
      3. Enforces a clean >= 480-tick (1-beat) handoff gap (both onset and sustain tail) before
         the first real `bass.wav` note enters or resumes, then runs `enforce_riff_consistency`.
    """
    if not guitar_events:
        return list(bass_events), 0, 0

    bar_ticks = 4 * int(ticks_per_beat)
    working_bass = [dict(e, pitches=list(e.get("pitches", [40]))) for e in sorted(bass_events, key=lambda x: int(x["tick"]))]
    working_guitar = [dict(e, pitches=list(e.get("pitches", [60]))) for e in sorted(guitar_events, key=lambda x: int(x["tick"]))]

    bass_rms_vals = [float(e.get("attack_rms", 1.0)) for e in working_bass if float(e.get("attack_rms", 1.0)) > 0.0]
    median_bass_rms = float(np.median(bass_rms_vals)) if bass_rms_vals else 1.0

    def _is_weak_ghost_bass(ev: dict) -> bool:
        return (
            float(ev.get("attack_rms", 1.0)) < 0.32 * median_bass_rms
            and int(ev.get("raw_dur", TAP_GATE_TICKS)) <= GRID_16TH
        )

    if beat_times is not None and len(beat_times) >= 2:
        if beat_ticks is not None and len(beat_ticks) == len(beat_times):
            raw_min_tick = float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))
        else:
            med_beat_sec = float(np.median(np.diff(beat_times)))
            raw_min_tick = (FIRST_GEM_MIN_SEC / max(med_beat_sec, 1e-6)) * float(ticks_per_beat)
        min_valid_tick = int(np.ceil(raw_min_tick / float(GRID_8TH)) * GRID_8TH)
    else:
        min_valid_tick = bar_ticks

    b_by_bar: dict[int, list[dict]] = {}
    for ev in working_bass:
        m = int(ev["tick"]) // bar_ticks
        b_by_bar.setdefault(m, []).append(ev)

    g_by_bar: dict[int, list[dict]] = {}
    for ev in working_guitar:
        m = int(ev["tick"]) // bar_ticks
        g_by_bar.setdefault(m, []).append(ev)

    max_bar = max(
        max(b_by_bar.keys(), default=0),
        max(g_by_bar.keys(), default=0),
    )

    # 1. Identify contiguous runs of empty-bass (or single weak-ghost) measures after FIRST_GEM_MIN_SEC
    empty_runs: list[list[int]] = []
    cur_run: list[int] = []
    for m in range(0, max_bar + 1):
        if (m + 1) * bar_ticks <= min_valid_tick:
            continue
        bar_b_evs = b_by_bar.get(m, [])
        is_dropout_bar = (len(bar_b_evs) == 0) or (
            len(bar_b_evs) == 1 and _is_weak_ghost_bass(bar_b_evs[0])
        )
        if is_dropout_bar:
            cur_run.append(m)
        else:
            if len(cur_run) >= min_empty_measures:
                empty_runs.append(cur_run)
            cur_run = []
    if len(cur_run) >= min_empty_measures:
        empty_runs.append(cur_run)

    qualifying_spans: list[list[int]] = []
    for run in empty_runs:
        non_empty_idx = [idx for idx, m in enumerate(run) if len(g_by_bar.get(m, [])) > 0]
        if not non_empty_idx:
            continue
        trimmed = run[non_empty_idx[0] : non_empty_idx[-1] + 1]
        cand_span = trimmed if len(trimmed) >= min_empty_measures else run
        if len(cand_span) < min_empty_measures:
            continue
        active_g_bars = sum(1 for m in cand_span if len(g_by_bar.get(m, [])) >= 2)
        if active_g_bars * 2 >= len(cand_span):
            qualifying_spans.append(cand_span)

    if not qualifying_spans:
        return list(bass_events), 0, 0

    # 2. Optional Lower-Register (MIDI 38-67, D2-G4, 73-392 Hz) + Stereo Guitar-2 CQT analysis
    cqt_low = None
    low_midi_min = 38  # D2 (~73.4 Hz)
    low_midi_max = 67  # G4 (~392.0 Hz)
    low_n_bins = low_midi_max - low_midi_min + 1
    if (
        guitar_wav
        and os.path.exists(guitar_wav)
        and beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
    ):
        try:
            y_g_st, sr_cqt = librosa.load(guitar_wav, sr=CQT_SR, mono=False)
            if y_g_st.ndim == 2 and y_g_st.shape[0] >= 2:
                y_mid = 0.5 * (y_g_st[0] + y_g_st[1])
                y_side = 0.5 * (y_g_st[0] - y_g_st[1])
                y_low_src = bandpass_filter(y_mid, sr_cqt, 75.0, 400.0) + 0.55 * bandpass_filter(
                    y_side, sr_cqt, 75.0, 400.0
                )
            else:
                y_mono = y_g_st[0] if y_g_st.ndim == 2 else y_g_st
                y_low_src = bandpass_filter(y_mono, sr_cqt, 75.0, 400.0)

            if other_wav and os.path.exists(other_wav):
                y_oth, _ = librosa.load(other_wav, sr=CQT_SR, mono=True)
                min_l = min(len(y_low_src), len(y_oth))
                if min_l > 512:
                    y_low_src[:min_l] = y_low_src[:min_l] + 0.30 * bandpass_filter(
                        y_oth[:min_l], sr_cqt, 75.0, 400.0
                    )

            if float(np.max(np.abs(y_low_src))) > 1e-5:
                y_low_norm = librosa.util.normalize(y_low_src)
                cqt_low = np.abs(
                    librosa.cqt(
                        y=y_low_norm,
                        sr=sr_cqt,
                        hop_length=HOP_LENGTH,
                        fmin=float(librosa.midi_to_hz(low_midi_min)),
                        n_bins=low_n_bins,
                        bins_per_octave=BINS_PER_OCTAVE,
                    )
                )
        except Exception:
            cqt_low = None

    def _fold_to_lower_guitar_register(midi_p: int) -> int:
        p = int(midi_p)
        while p > low_midi_max:
            p -= 12
        while p < low_midi_min:
            p += 12
        return int(np.clip(p, low_midi_min, low_midi_max))

    qualifying_bar_set = {m for sp in qualifying_spans for m in sp}
    real_bass_ticks = sorted(
        int(e["tick"])
        for e in working_bass
        if not ((int(e["tick"]) // bar_ticks) in qualifying_bar_set and _is_weak_ghost_bass(e))
    )
    all_routed_notes: list[dict] = []
    routed_measures: set[int] = set()
    routed_span_bars: set[int] = set()

    for span in qualifying_spans:
        m_start, m_end = span[0], span[-1]
        span_start_tick = m_start * bar_ticks
        span_end_tick = (m_end + 1) * bar_ticks

        # Find first real bass note at or after this dropout span for the 1-beat handoff rule
        future_bass_ticks = [bt for bt in real_bass_ticks if bt >= span_start_tick]
        handoff_limit_tick = (
            (future_bass_ticks[0] - int(handoff_gap_ticks)) if future_bass_ticks else None
        )

        span_candidates: list[dict] = []
        for m in span:
            m_tick0 = m * bar_ticks
            m_tick1 = (m + 1) * bar_ticks
            g_list = sorted(g_by_bar.get(m, []), key=lambda x: int(x["tick"]))
            if not g_list:
                continue

            by_slot: dict[int, dict] = {}
            for g_ev in g_list:
                raw_t = float(g_ev.get("tick_raw", g_ev["tick"]))
                # Quantize to 8th-note / quarter-note rhythm grid (240 / 480 ticks)
                q_t = int(round(raw_t / float(GRID_8TH)) * GRID_8TH)
                q_t = max(m_tick0, min(m_tick1 - GRID_8TH, q_t))
                if q_t < min_valid_tick:
                    continue
                if handoff_limit_tick is not None and (q_t + TAP_GATE_TICKS) > handoff_limit_tick:
                    continue

                raw_pitches = g_ev.get("pitches", [60])
                low_root = int(min(raw_pitches)) if raw_pitches else 60
                lower_pitch = _fold_to_lower_guitar_register(low_root)

                if (
                    cqt_low is not None
                    and beat_times is not None
                    and beat_ticks is not None
                    and len(beat_times) >= 2
                ):
                    t_sec = float(np.interp(q_t, beat_ticks, beat_times))
                    f_on = int(
                        np.clip(
                            librosa.time_to_frames(t_sec, sr=CQT_SR, hop_length=HOP_LENGTH),
                            0,
                            cqt_low.shape[1] - 1,
                        )
                    )
                    f_win = min(cqt_low.shape[1], f_on + 4)
                    mag_slice = np.mean(cqt_low[:, f_on:f_win], axis=1)
                    sieved = harmonic_sieve(mag_slice)
                    pk_val = float(np.max(sieved)) if sieved.size > 0 else 0.0
                    if pk_val > 1e-6:
                        prom_bins = np.where(sieved >= 0.62 * pk_val)[0]
                        if prom_bins.size > 0:
                            cqt_p = low_midi_min + int(np.min(prom_bins))
                            if len(raw_pitches) > 1 or abs(cqt_p - lower_pitch) <= 7:
                                lower_pitch = int(np.clip(min(lower_pitch, cqt_p), low_midi_min, low_midi_max))

                cand_ev = {
                    "tick": q_t,
                    "tick_raw": float(q_t),
                    "pitches": [lower_pitch],
                    "raw_dur": max(TAP_GATE_TICKS, int(g_ev.get("raw_dur", GRID_8TH))),
                    "rel_offset": int(g_ev.get("rel_offset", 4)),
                    "strength": float(g_ev.get("strength", 1.0)),
                    "attack_rms": float(g_ev.get("attack_rms", 0.8)),
                    "is_banjo_or_trill": False,
                    "is_guitar_crossover": True,
                }

                if q_t not in by_slot:
                    by_slot[q_t] = cand_ev
                else:
                    prev_c = by_slot[q_t]
                    prev_c["pitches"] = [min(prev_c["pitches"][0], lower_pitch)]
                    prev_c["raw_dur"] = max(prev_c["raw_dur"], cand_ev["raw_dur"])
                    prev_c["strength"] = max(prev_c["strength"], cand_ev["strength"])
                    prev_c["attack_rms"] = max(prev_c["attack_rms"], cand_ev["attack_rms"])

            bar_cands = [by_slot[t] for t in sorted(by_slot.keys())]
            bar_cands = resolve_isolated_16th_pairs(bar_cands)

            # Cap at <= max_notes_per_measure (<= 6 notes/measure, ~1.5-2.5 active NPS)
            if len(bar_cands) > max_notes_per_measure:
                ranked = sorted(
                    bar_cands,
                    key=lambda e: (
                        1 if ((int(e["tick"]) - m_tick0) % GRID_4TH == 0) else 0,
                        float(e.get("attack_rms", 0.8)),
                        float(e.get("strength", 1.0)),
                    ),
                    reverse=True,
                )
                bar_cands = sorted(ranked[:max_notes_per_measure], key=lambda e: int(e["tick"]))

            span_candidates.extend(bar_cands)

        if not span_candidates:
            continue

        span_candidates = resolve_isolated_16th_pairs(span_candidates)

        # 3. Enforce clean >= 480-tick (1-beat) handoff gap & smooth rhythm sustains
        kept_span: list[dict] = []
        for idx_c, ev in enumerate(span_candidates):
            t_cur = int(ev["tick"])
            if handoff_limit_tick is not None and (t_cur + TAP_GATE_TICKS) > handoff_limit_tick:
                continue
            ev["pitches"] = [_fold_to_lower_guitar_register(min(ev["pitches"]))]
            dur = int(ev.get("raw_dur", GRID_8TH))
            if idx_c + 1 < len(span_candidates):
                next_t = int(span_candidates[idx_c + 1]["tick"])
                if handoff_limit_tick is not None and next_t > handoff_limit_tick:
                    max_end = handoff_limit_tick
                else:
                    max_end = next_t - GRID_16TH
            else:
                max_end = handoff_limit_tick if handoff_limit_tick is not None else (span_end_tick - GRID_16TH)

            allowed_dur = max(TAP_GATE_TICKS, max_end - t_cur)
            ev["raw_dur"] = max(TAP_GATE_TICKS, min(dur, allowed_dur))
            kept_span.append(ev)
            routed_measures.add(t_cur // bar_ticks)

        if kept_span:
            routed_span_bars.update(span)
            # Clamp any preceding real bass note sustain before the span starts
            first_routed_t = int(kept_span[0]["tick"])
            for b_ev in working_bass:
                bt = int(b_ev["tick"])
                if bt < first_routed_t and (bt + int(b_ev.get("raw_dur", TAP_GATE_TICKS))) > (first_routed_t - GRID_16TH):
                    b_ev["raw_dur"] = max(TAP_GATE_TICKS, (first_routed_t - GRID_16TH) - bt)
            all_routed_notes.extend(kept_span)

    if not all_routed_notes:
        return list(bass_events), 0, 0

    # Strip weak ghost bass notes from dropout spans where Guitar-2 crossover notes were routed
    working_bass = [
        e
        for e in working_bass
        if not ((int(e["tick"]) // bar_ticks) in routed_span_bars and _is_weak_ghost_bass(e))
    ]

    combined = sorted(working_bass + all_routed_notes, key=lambda e: int(e["tick"]))
    combined = enforce_riff_consistency(
        combined, beat_times=beat_times, ticks_per_beat=ticks_per_beat, role="bass"
    )

    # Re-verify single-note lower-register, 8th-grid alignment, and >= handoff_gap_ticks post-riff-locking
    final_events: list[dict] = []
    final_routed_cnt = 0
    final_routed_bars: set[int] = set()
    for ev in combined:
        if ev.get("is_guitar_crossover"):
            t_q = int(round(int(ev["tick"]) / float(GRID_8TH)) * GRID_8TH)
            fut_b = [bt for bt in real_bass_ticks if bt >= (t_q // bar_ticks) * bar_ticks]
            if fut_b and (fut_b[0] - (t_q + TAP_GATE_TICKS)) < int(handoff_gap_ticks):
                continue
            ev["tick"] = t_q
            ev["tick_raw"] = float(t_q)
            ev["pitches"] = [_fold_to_lower_guitar_register(min(ev.get("pitches", [50])))]
            if fut_b:
                max_d = max(TAP_GATE_TICKS, (fut_b[0] - int(handoff_gap_ticks)) - t_q)
                ev["raw_dur"] = min(int(ev.get("raw_dur", GRID_8TH)), max_d)
            final_routed_cnt += 1
            final_routed_bars.add(t_q // bar_ticks)
        final_events.append(ev)

    final_events.sort(key=lambda e: int(e["tick"]))
    return final_events, final_routed_cnt, len(final_routed_bars)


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
) -> tuple[list[dict], int, int]:
    """
    Low Synth-Bass Recovery (v5.4):
      During measures where `bass.wav` has 0 notes (and Guitar-2 crossover did not fill the measure),
      inspects `piano.wav` and `other.wav` for monophonic low-register synth/bass energy in
      `35-196 Hz` (`MIDI 28..55`, `E1..G3`) above `1.5x` local stem floor and extracts those
      low synth-bass notes into `PART BASS` on the 8th/quarter grid with a clean >= 1-beat handoff.
    """
    if beat_times is None or beat_ticks is None or len(beat_times) < 5 or len(beat_ticks) != len(beat_times):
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
    if y_piano is not None and y_piano.size > 512:
        yp_arr = np.asarray(y_piano, dtype=np.float32)
        if float(np.sqrt(np.mean(yp_arr ** 2))) >= 1e-4:
            sources.append(("piano", yp_arr))
    elif piano_wav and os.path.exists(piano_wav):
        try:
            yp_arr, _ = librosa.load(piano_wav, sr=sr, mono=True)
            if yp_arr.size > 512 and float(np.sqrt(np.mean(yp_arr ** 2))) >= 1e-4:
                sources.append(("piano", yp_arr))
        except Exception:
            pass

    if y_other is not None and y_other.size > 512:
        yo_arr = np.asarray(y_other, dtype=np.float32)
        if float(np.sqrt(np.mean(yo_arr ** 2))) >= 1e-4:
            sources.append(("other", yo_arr))
    elif other_wav and os.path.exists(other_wav):
        try:
            yo_arr, _ = librosa.load(other_wav, sr=sr, mono=True)
            if yo_arr.size > 512 and float(np.sqrt(np.mean(yo_arr ** 2))) >= 1e-4:
                sources.append(("other", yo_arr))
        except Exception:
            pass

    if not sources:
        return list(bass_events), 0, 0

    mix_rms, mix_floor = load_full_mix_audibility_gate(sr=sr, mix_wav=mix_wav)
    synth_midi_min = 28  # E1 (~41.2 Hz, covers 35-196 Hz up to G3 = MIDI 55)
    synth_midi_max = 55  # G3 (~196.0 Hz)
    synth_n_bins = synth_midi_max - synth_midi_min + 1
    cqt_total_bins = synth_n_bins + 12  # Extra octave for 2nd-harmonic sieve confirmation

    real_bass_ticks = sorted(int(e["tick"]) for e in working_bass)
    filled_bars: set[int] = set()
    recovered_notes: list[dict] = []

    for src_name, y_src in sources:
        rem_bars = [m for m in empty_bars if m not in filled_bars]
        if not rem_bars:
            break

        y_low = bandpass_filter(y_src, sr, 35.0, 196.0)
        rms_low = librosa.feature.rms(y=y_low, hop_length=HOP_LENGTH)[0]
        if rms_low.size == 0 or float(np.max(rms_low)) < 1.5e-3:
            continue

        y_hi = bandpass_filter(y_src, sr, 240.0, 3200.0)
        rms_hi = librosa.feature.rms(y=y_hi, hop_length=HOP_LENGTH)[0]

        pos_low = rms_low[rms_low > 1e-4]
        if pos_low.size == 0:
            continue
        p25_low = float(np.percentile(pos_low, 25))
        p90_low = float(np.percentile(pos_low, 90))
        global_low_floor = max(1e-3, 0.25 * p25_low, 0.14 * p90_low)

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

        oenv_low = librosa.onset.onset_strength(y=y_low, sr=sr, hop_length=HOP_LENGTH)

        for m in rem_bars:
            m_tick0 = m * bar_ticks
            m_tick1 = min(max_song_tick, (m + 1) * bar_ticks)
            if m_tick1 <= m_tick0:
                continue

            # Local +/- 6-bar stem floor in 35-196 Hz
            t_loc0 = float(np.interp(max(0, (m - 6) * bar_ticks), beat_ticks, beat_times))
            t_loc1 = float(np.interp(min(max_song_tick, (m + 7) * bar_ticks), beat_ticks, beat_times))
            fl0 = int(np.clip(librosa.time_to_frames(t_loc0, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_low) - 1))
            fl1 = max(fl0 + 1, int(np.clip(librosa.time_to_frames(t_loc1, sr=sr, hop_length=HOP_LENGTH), 0, len(rms_low))))
            loc_pos = rms_low[fl0:fl1][rms_low[fl0:fl1] > 1e-4]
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
                f_r = min(f_on, len(rms_low) - 1)
                f_r_end = min(len(rms_low), f_r + 4)
                slot_low_rms = float(np.mean(rms_low[f_r:f_r_end]))
                if slot_low_rms < req_rms:
                    prev_slot_bin = None
                    continue

                if mix_rms is not None and not is_onset_audible(
                    t_sec, sr, mix_rms, mix_floor, rms_low, local_stem_floor * 0.5
                ):
                    continue

                # Reject upper-register pad wash in other.wav when highs dwarf low bass energy
                if src_name == "other" and len(rms_hi) > f_r:
                    slot_hi_rms = float(np.mean(rms_hi[f_r : min(len(rms_hi), f_r + 4)]))
                    if slot_hi_rms > 3.5 * max(slot_low_rms, 1e-6):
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
                # Monophonic low-register check: sharp single fundamental peak without competing non-harmonic bass dyad
                if dom_val < 1.8 * med_val:
                    continue
                competing = [
                    float(sal[b_j])
                    for b_j in range(synth_n_bins)
                    if abs(b_j - dom_bin) >= 3 and (b_j - dom_bin) not in (12, -12, 19, -19)
                ]
                if competing and max(competing) >= 0.82 * dom_val:
                    continue

                # Trigger on fresh bar/beat attack, pitch change, or distinct low-band onset pulse
                has_attack = False
                if prev_slot_bin is None or dom_bin != prev_slot_bin:
                    has_attack = True
                elif (step % 2 == 0) and f_on < len(oenv_low):
                    w0 = max(0, f_on - 1)
                    w1 = min(len(oenv_low), f_on + 2)
                    pre0 = max(0, f_on - 4)
                    if float(np.max(oenv_low[w0:w1])) >= 1.35 * (float(np.mean(oenv_low[pre0:max(pre0 + 1, w0)])) + 1e-5):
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
                        "attack_rms": slot_low_rms,
                        "sub_rms": slot_low_rms,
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

    for r_ev in recovered_notes:
        rt = int(r_ev["tick"])
        for b_ev in working_bass:
            bt = int(b_ev["tick"])
            if bt < rt and (bt + int(b_ev.get("raw_dur", TAP_GATE_TICKS))) > (rt - GRID_16TH):
                b_ev["raw_dur"] = max(TAP_GATE_TICKS, (rt - GRID_16TH) - bt)

    combined = sorted(working_bass + recovered_notes, key=lambda e: int(e["tick"]))
    return combined, len(recovered_notes), len(filled_bars)


def enforce_riff_consistency(
    notes: list[dict],
    beat_times: np.ndarray | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
    role: str = "bass",
) -> list[dict]:
    """
    Measure-Level Riff Consistency / Self-Similarity Locking:
      - Segments candidate note events into 1-bar and 2-bar phrases.
      - Computes pairwise phrase similarity combining quantized 16th-note onset rhythm
        and relative pitch-interval contour.
      - When repeating phrases form a riff/ostinato cluster (>= 85% similarity across >= 3
        measures or >= 2 repeats of a 2-bar riff), stabilizes isolated ghost/jitter notes
        toward the cluster consensus and locks the 5-fret lane assignments across all repeats
        of that cluster so identical musical phrases always use the exact same fret colors.
    """
    if not notes or len(notes) < 4:
        return list(notes)

    bar_ticks = 4 * int(ticks_per_beat)
    grid_16th = max(1, int(ticks_per_beat) // 4)
    working_notes = [dict(n) for n in sorted(notes, key=lambda e: int(e["tick"]))]

    def _primary_pitch(ev: dict) -> int:
        p = ev.get("pitches", [60])
        return int(min(p)) if isinstance(p, (list, tuple)) and len(p) > 0 else int(ev.get("pitch", 60))

    def _compute_canonical_lanes(slot_pitches: dict[int, int]) -> dict[int, int]:
        if not slot_pitches:
            return {}
        unique_p = sorted(set(slot_pitches.values()))
        if len(unique_p) == 1:
            return {s: 1 for s in slot_pitches}
        if len(unique_p) <= 5:
            p_to_lane = {p: idx for idx, p in enumerate(unique_p)}
            return {s: p_to_lane[p] for s, p in slot_pitches.items()}
        q_edges = np.quantile(unique_p, [0.20, 0.40, 0.60, 0.80])
        return {
            s: int(np.clip(np.searchsorted(q_edges, p, side="right"), 0, 4))
            for s, p in slot_pitches.items()
        }

    def _phrase_similarity(p1: dict[int, int], p2: dict[int, int]) -> float:
        if not p1 or not p2:
            return 0.0
        s1 = sorted(p1.keys())
        s2 = sorted(p2.keys())
        max_len = float(max(len(s1), len(s2)))
        matched_pairs = []
        used_s2 = set()
        for slot1 in s1:
            best_s2 = None
            best_dist = 999
            for slot2 in s2:
                if slot2 in used_s2:
                    continue
                d = abs(slot1 - slot2)
                if d <= 1 and d < best_dist:
                    best_dist = d
                    best_s2 = slot2
            if best_s2 is not None:
                used_s2.add(best_s2)
                matched_pairs.append((slot1, best_s2, 1.0 if best_dist == 0 else 0.85))

        if not matched_pairs:
            return 0.0

        rhythm_sim = sum(w for _, _, w in matched_pairs) / max_len
        base1 = p1[s1[0]]
        base2 = p2[s2[0]]
        contour_matches = 0.0
        for slot1, slot2, _ in matched_pairs:
            iv1 = p1[slot1] - base1
            iv2 = p2[slot2] - base2
            diff_iv = abs(iv1 - iv2)
            if diff_iv == 0 or diff_iv == 12:
                contour_matches += 1.0
            elif diff_iv <= 2:
                contour_matches += 0.80
        contour_sim = contour_matches / float(len(matched_pairs))
        return 0.55 * rhythm_sim + 0.45 * contour_sim

    locked_bars = set()
    cluster_counter = 0

    # Pass 1: 2-bar phrases (phrase_bars=2, min_repeats=2 -> >= 4 measures)
    # Pass 2: 1-bar phrases (phrase_bars=1, min_repeats=3 -> >= 3 measures)
    for phrase_bars, min_repeats in [(2, 2), (1, 3)]:
        phrase_ticks = phrase_bars * bar_ticks
        phrases_by_idx = {}
        for idx_n, ev in enumerate(working_notes):
            b_idx = int(ev["tick"]) // bar_ticks
            if b_idx in locked_bars:
                continue
            p_idx = int(ev["tick"]) // phrase_ticks
            phrases_by_idx.setdefault(p_idx, []).append((idx_n, ev))

        valid_p_indices = [p_idx for p_idx, items in sorted(phrases_by_idx.items()) if len(items) >= 2]
        if len(valid_p_indices) < min_repeats:
            continue

        slot_maps = {}
        for p_idx in valid_p_indices:
            p_start = p_idx * phrase_ticks
            s_map = {}
            for _, ev in phrases_by_idx[p_idx]:
                slot = int(round((int(ev["tick"]) - p_start) / float(grid_16th)))
                s_map[slot] = _primary_pitch(ev)
            slot_maps[p_idx] = s_map

        assigned = set()
        for i, p_anchor in enumerate(valid_p_indices):
            if p_anchor in assigned:
                continue
            cluster = [p_anchor]
            for p_cand in valid_p_indices[i + 1 :]:
                if p_cand in assigned:
                    continue
                if _phrase_similarity(slot_maps[p_anchor], slot_maps[p_cand]) >= 0.85:
                    cluster.append(p_cand)

            if len(cluster) >= min_repeats:
                cluster_counter += 1
                c_id = cluster_counter
                assigned.update(cluster)
                for p_idx in cluster:
                    for b_off in range(phrase_bars):
                        locked_bars.add(p_idx * phrase_bars + b_off)

                # Compute consensus slots and consensus pitches across the cluster
                slot_pitch_lists = {}
                for p_idx in cluster:
                    for slot, pitch_val in slot_maps[p_idx].items():
                        slot_pitch_lists.setdefault(slot, []).append(pitch_val)

                consensus_slots = {}
                anchor_smap = slot_maps.get(cluster[0], {})
                for slot, p_vals in sorted(slot_pitch_lists.items()):
                    freq = float(len(p_vals)) / float(len(cluster))
                    if freq >= 0.60:
                        vals, counts = np.unique(p_vals, return_counts=True)
                        max_c = int(np.max(counts))
                        tied_vals = [int(v) for v, c in zip(vals, counts) if int(c) == max_c]
                        if len(tied_vals) > 1 and slot in anchor_smap and int(anchor_smap[slot]) in tied_vals:
                            consensus_slots[slot] = int(anchor_smap[slot])
                        else:
                            consensus_slots[slot] = int(vals[int(np.argmax(counts))])

                canonical_lanes = _compute_canonical_lanes(consensus_slots)
                is_bass_role = str(role).lower() == "bass"
                slots_per_bar = max(1, bar_ticks // grid_16th)
                cons_base_p = (
                    consensus_slots[min(consensus_slots.keys())] if consensus_slots else 40
                )

                def _is_bass_turnaround_bar(
                    p_idx_cur: int, cluster_pos: int, member_list: list[tuple[int, dict]]
                ) -> set[int]:
                    """Return set of bar indices inside `p_idx_cur` exempted as bass turnaround fills."""
                    if not is_bass_role or not consensus_slots:
                        return set()
                    if phrase_bars == 2:
                        target_b_off = 1
                        cons_sub = {
                            s: p for s, p in consensus_slots.items() if s >= slots_per_bar
                        }
                    elif phrase_bars == 1:
                        is_4th = ((cluster_pos + 1) % 4 == 0) or (
                            (p_idx_cur - cluster[0]) % 4 == 3
                        )
                        if not is_4th:
                            return set()
                        target_b_off = 0
                        cons_sub = dict(consensus_slots)
                    else:
                        return set()

                    target_bar = p_idx_cur * phrase_bars + target_b_off
                    bar_t0 = target_bar * bar_ticks
                    bar_t1 = (target_bar + 1) * bar_ticks
                    p_start_cur = p_idx_cur * phrase_ticks
                    bar_evs = [
                        ev
                        for _, ev in member_list
                        if bar_t0 <= int(ev["tick"]) < bar_t1
                    ]
                    mem_sub = {
                        int(round((int(ev["tick"]) - p_start_cur) / float(grid_16th))): _primary_pitch(ev)
                        for ev in bar_evs
                    }
                    # Criterion 1: note count differs from consensus_slots in this bar by >= 2 notes
                    if max(abs(len(bar_evs) - len(cons_sub)), abs(len(mem_sub) - len(cons_sub))) >= 2:
                        return {target_bar}

                    # Criterion 2: >= 2 pitch-interval deviations >= 2 semitones
                    p_smap = slot_maps.get(p_idx_cur, {})
                    mem_base_p = p_smap[min(p_smap.keys())] if p_smap else cons_base_p
                    dev_cnt = 0
                    matched_cons_slots: set[int] = set()
                    for m_slot, m_pitch in sorted(mem_sub.items()):
                        c_slot = None
                        if m_slot in cons_sub:
                            c_slot = m_slot
                        else:
                            for adj_s in (m_slot - 1, m_slot + 1):
                                if adj_s in cons_sub and adj_s not in matched_cons_slots:
                                    c_slot = adj_s
                                    break
                        if c_slot is not None:
                            matched_cons_slots.add(c_slot)
                            c_pitch = cons_sub[c_slot]
                            iv_diff = abs((m_pitch - mem_base_p) - (c_pitch - cons_base_p))
                            p_diff = abs(m_pitch - c_pitch)
                            if max(iv_diff, p_diff) >= 2:
                                dev_cnt += 1
                        elif cons_sub:
                            nearest_cp = min(cons_sub.values(), key=lambda cp: abs(m_pitch - cp))
                            if abs(m_pitch - nearest_cp) >= 2:
                                dev_cnt += 1
                    if dev_cnt >= 2:
                        return {target_bar}
                    return set()

                # Stabilize member notes toward consensus and lock 5-fret lanes
                first_note_tick = int(working_notes[0]["tick"])
                drop_note_indices = set()
                for cluster_pos, p_idx in enumerate(cluster):
                    p_start = p_idx * phrase_ticks
                    member_items = phrases_by_idx[p_idx]
                    exempt_bars = _is_bass_turnaround_bar(p_idx, cluster_pos, member_items)
                    med_rms = float(np.median([ev.get("attack_rms", 1.0) for _, ev in member_items]))
                    occupied_slots = {
                        int(round((int(ev["tick"]) - p_start) / float(grid_16th)))
                        for _, ev in member_items
                    }
                    for idx_n, ev in member_items:
                        if (int(ev["tick"]) // bar_ticks) in exempt_bars:
                            ev["is_turnaround_exempt"] = True
                            continue
                        slot = int(round((int(ev["tick"]) - p_start) / float(grid_16th)))
                        matched_slot = slot
                        if matched_slot not in consensus_slots:
                            for adj in (slot - 1, slot + 1):
                                if adj in consensus_slots and adj not in occupied_slots:
                                    matched_slot = adj
                                    occupied_slots.discard(slot)
                                    occupied_slots.add(matched_slot)
                                    if len(ev.get("pitches", [60])) == 1:
                                        ev["tick"] = max(first_note_tick, int(p_start + matched_slot * grid_16th))
                                    break
                        if matched_slot in consensus_slots:
                            cons_p = consensus_slots[matched_slot]
                            cur_p = _primary_pitch(ev)
                            should_snap_pitch = (
                                (abs(cur_p - cons_p) == 12)
                                if is_bass_role
                                else (abs(cur_p - cons_p) == 12 or abs(cur_p - cons_p) <= 2)
                            )
                            if (
                                not ev.get("is_overtone_step", False)
                                and len(ev.get("pitches", [cur_p])) == 1
                                and should_snap_pitch
                            ):
                                ev["pitches"] = [cons_p]
                            c_lane = canonical_lanes[matched_slot]
                            # On bass, do NOT force root locked_lane onto preserved 1-2 semitone steps
                            can_lock_lane = (not is_bass_role) or (_primary_pitch(ev) == cons_p)
                            if not ev.get("is_overtone_step", False) and can_lock_lane:
                                ev["riff_cluster_id"] = c_id
                                ev["riff_slot"] = matched_slot
                                ev["locked_lane"] = c_lane
                                if "lane" in ev:
                                    ev["lane"] = c_lane
                                if "lanes" in ev and len(ev["lanes"]) == 1:
                                    ev["lanes"] = [c_lane]
                        elif len(cluster) >= 3 and float(len(slot_pitch_lists.get(slot, []))) / float(len(cluster)) <= 0.25:
                            if float(ev.get("attack_rms", 1.0)) < 0.75 * med_rms and len(member_items) > 2:
                                drop_note_indices.add(idx_n)

                if drop_note_indices:
                    working_notes = [ev for idx_n, ev in enumerate(working_notes) if idx_n not in drop_note_indices]

    working_notes.sort(key=lambda e: int(e["tick"]))
    return working_notes


def detect_and_tag_trill_sequences(
    events: list[dict], max_dt_ticks: int = GRID_8TH
) -> list[dict]:
    """
    Dedicated Trill / Alternating Note Detector (v4.7):
      Scans candidate note events for rapid alternating pitch patterns (`p[i-1] == p[i+1] != p[i]`
      with `1 <= abs(p[i] - p[i-1]) <= 4` semitones across >= 3 notes, `dt <= 240` ticks),
      tags them `"is_trill": True` and `"is_banjo_or_trill": True`, and records `"trill_pair"`
      so they are protected from pitch-shimmer hysteresis and double-tap merging and map to
      alternating adjacent fret lanes (`lane_a <-> lane_b`) with HOPO flags (101).
    """
    if len(events) < 3:
        return list(events)

    evs = [dict(e, pitches=list(e.get("pitches", [60]))) for e in sorted(events, key=lambda x: float(x.get("tick_raw", x["tick"])))]
    n = len(evs)
    q_ticks = [
        int(round(float(e.get("tick_raw", e["tick"])) / float(GRID_16TH)) * GRID_16TH)
        for e in evs
    ]
    top_pitches = [int(max(e.get("pitches", [60]))) for e in evs]

    trill_indices: set[int] = set()
    i = 0
    while i <= n - 3:
        p0, p1 = top_pitches[i], top_pitches[i + 1]
        dt01 = q_ticks[i + 1] - q_ticks[i]
        if 1 <= abs(p1 - p0) <= 4 and 0 < dt01 <= max_dt_ticks:
            run_idx = [i, i + 1]
            j = i + 2
            while j < n:
                dt_step = q_ticks[j] - q_ticks[j - 1]
                expected_p = p0 if (len(run_idx) % 2 == 0) else p1
                if 0 < dt_step <= max_dt_ticks and top_pitches[j] == expected_p:
                    run_idx.append(j)
                    j += 1
                else:
                    break
            if len(run_idx) >= 3:
                pair = (min(p0, p1), max(p0, p1))
                for idx_r in run_idx:
                    trill_indices.add(idx_r)
                    evs[idx_r]["is_trill"] = True
                    evs[idx_r]["is_banjo_or_trill"] = True
                    evs[idx_r]["trill_pair"] = pair
                    evs[idx_r]["pitches"] = [top_pitches[idx_r]]
                    evs[idx_r]["tick"] = q_ticks[idx_r]
                    if int(evs[idx_r].get("raw_dur", GRID_16TH)) > dt01:
                        evs[idx_r]["raw_dur"] = max(TAP_GATE_TICKS, min(GRID_16TH, dt01))
                i = j
                continue
        i += 1

    return evs


def detect_cqt_pitch_trills(
    cqt_mag: np.ndarray,
    midi_min: int,
    f_start: int,
    f_end: int,
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
) -> list[dict]:
    """
    Scan a sustained note segment [f_start, f_end) for legato CQT pitch oscillations
    (guitar hammer-on / pull-off trills between two pitches 1-4 semitones apart) that
    lack sharp amplitude spikes, and synthesize the alternating trill note events.
    """
    n_frames = f_end - f_start
    if n_frames < 6:
        return []

    frame_bins = []
    frame_strengths = []
    for f in range(f_start, f_end):
        sieved = harmonic_sieve(cqt_mag[:, f])
        b = int(np.argmax(sieved))
        frame_bins.append(b)
        frame_strengths.append(float(sieved[b]))

    # Smooth 1-frame glitches and detect pitch transitions of 1 to 4 semitones
    transitions = []
    cur_bin = frame_bins[0]
    for idx in range(1, len(frame_bins)):
        b = frame_bins[idx]
        if 1 <= abs(b - cur_bin) <= 4:
            holds_2frames = (idx + 1 < len(frame_bins) and frame_bins[idx + 1] == b)
            alternates_cleanly = (
                idx + 1 < len(frame_bins)
                and frame_bins[idx + 1] == cur_bin
                and frame_strengths[idx] >= 0.55 * max(frame_strengths[0], 1e-6)
            )
            if holds_2frames or alternates_cleanly:
                transitions.append((f_start + idx, b, frame_strengths[idx]))
                cur_bin = b

    unique_bins = set([frame_bins[0]] + [t[1] for t in transitions])
    if len(transitions) < 2 or len(unique_bins) != 2:
        return []

    pair = (midi_min + min(unique_bins), midi_min + max(unique_bins))
    trill_events = []
    for f_tr, b_tr, strength in transitions:
        t_sec = float(librosa.frames_to_time(f_tr, sr=sr, hop_length=HOP_LENGTH))
        if t_sec < FIRST_GEM_MIN_SEC:
            continue
        tick_raw = float(np.interp(t_sec, beat_times, beat_ticks))
        q_tick = int(round(tick_raw / GRID_16TH) * GRID_16TH)
        trill_events.append(
            {
                "tick": q_tick,
                "tick_raw": tick_raw,
                "pitches": [midi_min + b_tr],
                "raw_dur": GRID_16TH,
                "rel_offset": 3,
                "strength": strength * 1.1,
                "attack_rms": strength * 0.70,  # Legato pull-off/hammer-on transient
                "is_banjo_or_trill": True,
                "is_trill": True,
                "trill_pair": pair,
            }
        )
    return trill_events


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
) -> list[dict]:
    """
    Legato Bass Pitch-Shift Scanner (v5.4):
      When a detected bass note spans >= 8 CQT frames (>= 480 ticks / 1 beat) and the sieved CQT
      dominant fundamental pitch shifts by 1..12 semitones (`1 <= abs(new_bin - cur_bin) <= 12`)
      and holds stable for >= 3 consecutive frames with local `rms_sub >= 0.45 * peak_rms`,
      emits legato bass note transitions quantized to `GRID_8TH` (or `GRID_16TH` if `dt >= 240` ticks).
    """
    n_frames = int(f_end - f_start)
    if n_frames < 8 or cqt_mag.shape[1] == 0:
        return []

    raw_end_sec = float(librosa.frames_to_time(f_end, sr=sr, hop_length=HOP_LENGTH))
    t_end_sec = max(FIRST_GEM_MIN_SEC, raw_end_sec - 0.022)
    tick_end_raw = float(np.interp(t_end_sec, beat_times, beat_ticks))
    max_span_ticks = max(tick_end_raw - float(q_tick_start), tick_rel_raw - float(q_tick_start))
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
    req_local_rms = 0.45 * float(peak_rms)

    rel_idx = 2
    while rel_idx <= n_frames - 3:
        cand_bin = int(dom_bins[rel_idx])
        if (
            1 <= abs(cand_bin - active_bin) <= 12
            and int(dom_bins[rel_idx + 1]) == cand_bin
            and int(dom_bins[rel_idx + 2]) == cand_bin
        ):
            f_abs = f_start + rel_idx
            if len(rms_sub) > 0:
                rms_win = [
                    float(rms_sub[min(f_abs + k, len(rms_sub) - 1)])
                    for k in range(3)
                ]
                loc_min_rms = min(rms_win)
                loc_mean_rms = float(np.mean(rms_win))
            else:
                loc_min_rms = float(peak_rms)
                loc_mean_rms = float(peak_rms)

            if loc_min_rms >= req_local_rms:
                cand_sal = float(np.mean(sal_mat[cand_bin, rel_idx : rel_idx + 3]))
                prev_sal = (
                    float(np.mean(sal_mat[active_bin, rel_idx : rel_idx + 3]))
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

                if not is_false_octave_ring and cand_sal > 1e-7 and cand_sal >= 1.15 * prev_sal:
                    raw_t_sec = float(librosa.frames_to_time(f_abs, sr=sr, hop_length=HOP_LENGTH))
                    if is_onset_audible(raw_t_sec, sr, mix_rms, mix_floor, rms_sub, stem_floor):
                        t_shift_sec = max(FIRST_GEM_MIN_SEC, raw_t_sec - 0.022)
                        tick_shift_raw = float(np.interp(t_shift_sec, beat_times, beat_ticks))
                        q8 = int(round(tick_shift_raw / float(GRID_8TH)) * GRID_8TH)
                        q16 = int(round(tick_shift_raw / float(GRID_16TH)) * GRID_16TH)
                        if (q16 - prev_q_tick) >= GRID_8TH and (
                            abs(tick_shift_raw - q16) + 18.0 < abs(tick_shift_raw - q8)
                        ):
                            q_shift = q16
                        else:
                            q_shift = q8

                        if (q_shift - prev_q_tick) >= GRID_8TH and (
                            tick_end_raw - float(q_shift)
                        ) >= float(GRID_16TH):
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
                                    "rel_offset": max(3, int(f_end - f_abs)),
                                    "strength": cand_sal,
                                    "attack_rms": loc_mean_rms,
                                    "sub_rms": loc_mean_rms,
                                    "pluck_ratio": plk_val,
                                    "is_banjo_or_trill": False,
                                    "is_trill": False,
                                    "is_legato_shift": True,
                                    "_sieved_vec": sal_mat[:, rel_idx].copy(),
                                }
                            )
                            active_bin = cand_bin
                            active_start_f = f_abs
                            prev_q_tick = q_shift
                            rel_idx += 3
                            continue
        rel_idx += 1

    return legato_events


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

    stem_sig = {"stem_mode": stem_mode_val}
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


def compute_macro_bar_rms(
    y_guitar: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    y_drums: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute per-measure RMS combining broadband `guitar.wav` (+ reclaimed `piano.wav`),
    upper-midrange guitar wall-of-sound (`600-4500 Hz`), and `drums.wav`.
    """
    if beat_times is None or len(beat_times) < 5 or y_guitar.size == 0:
        return np.array([], dtype=np.float64)

    n_bars = (len(beat_times) - 1) // 4
    y_hi = bandpass_filter(y_guitar, sr, 600.0, 4500.0) if y_guitar.size > 512 else y_guitar
    bar_vals = []
    for b in range(n_bars):
        t0 = float(beat_times[b * 4])
        t1 = float(beat_times[min((b + 1) * 4, len(beat_times) - 1)])
        s0 = max(0, min(len(y_guitar) - 1, int(round(t0 * sr))))
        s1 = max(s0 + 1, min(len(y_guitar), int(round(t1 * sr))))
        rgp = float(np.sqrt(np.mean(y_guitar[s0:s1] ** 2)))
        rhi = float(np.sqrt(np.mean(y_hi[s0:s1] ** 2)))
        if y_drums is not None and len(y_drums) > s0:
            sd1 = max(s0 + 1, min(len(y_drums), s1))
            rd = float(np.sqrt(np.mean(y_drums[s0:sd1] ** 2)))
        else:
            rd = 0.0
        bar_vals.append(0.15 * rgp + 0.75 * rhi + 0.10 * rd)
    return np.asarray(bar_vals, dtype=np.float64)


def detect_macro_crescendo_arc(
    bar_rms: np.ndarray | list[float],
    beat_times: np.ndarray | None = None,
) -> dict:
    """
    Long-Horizon Macro-Crescendo & 3-Stage Climax Detector (v4.7):
      Smooths per-measure `bar_rms` with a 6-to-8 measure moving window (`smooth_rms`)
      and classifies measures along a long-horizon macro-dynamic crescendo arc:
        - Stage A (`build_bars`, `is_crescendo_build`): Low-valley build starting where
          `smooth_rms < 0.55 * p90_rms` and climbing toward a plateau/climax.
        - Stage B (`plateau_bars`, `is_plateau`): First plateau where
          `0.65 * p90_rms <= bar_rms < 0.82 * p90_rms` (or `0.65 <= smooth_rms < 0.82`)
          between the rising build and the final climax.
        - Stage C (`climax_bars`, `is_climax`): Final climax / apex where
          `bar_rms >= 0.82 * p90_rms` at the peak of the macro-arc.
    """
    arr = np.asarray(bar_rms, dtype=np.float64)
    n_bars = len(arr)
    empty_res = {
        "has_macro_arc": False,
        "p90_rms": 1.0,
        "bar_rms": arr,
        "smooth_rms": arr.copy(),
        "build_bars": [],
        "plateau_bars": [],
        "climax_bars": [],
    }
    if n_bars < 8:
        return empty_res

    pos = arr[arr > 1e-4]
    if pos.size == 0:
        return empty_res

    p90_rms = float(max(np.percentile(pos, 90), 0.92 * np.percentile(pos, 95)))
    win = 6 if n_bars >= 32 else 3
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    smooth_rms = np.convolve(
        np.pad(arr, (pad_l, pad_r), mode="edge"),
        np.ones(win, dtype=np.float64) / float(win),
        mode="valid",
    )[:n_bars]

    # Locate contiguous climax runs where bar_rms >= 0.82 * p90_rms and smooth_rms >= 0.78 * p90_rms
    is_climax_cand = (arr >= 0.82 * p90_rms) & (smooth_rms >= 0.76 * p90_rms)
    climax_runs: list[list[int]] = []
    cur: list[int] = []
    for m in range(n_bars):
        if is_climax_cand[m] or (
            cur
            and m + 1 < n_bars
            and arr[m] >= 0.80 * p90_rms
            and is_climax_cand[m + 1]
        ):
            cur.append(m)
        else:
            if len(cur) >= 2:
                climax_runs.append(cur)
            cur = []
    if len(cur) >= 2:
        climax_runs.append(cur)

    if not climax_runs:
        return empty_res

    # Select the primary late/peak climax run
    best_climax = max(climax_runs, key=lambda r: (len(r), float(np.mean(arr[r])), r[0]))
    climax_start = best_climax[0]
    climax_end = best_climax[-1]
    # Extend climax_end through any immediately adjacent >= 0.82 * p90_rms bars
    while climax_end + 1 < n_bars and arr[climax_end + 1] >= 0.82 * p90_rms:
        climax_end += 1
    climax_bars = list(range(climax_start, climax_end + 1))

    # Scan backward from climax_start - 1 to identify Stage B (First Plateau: 0.65 * p90 <= bar/smooth < 0.82 * p90)
    plateau_start = climax_start
    m_scan = climax_start - 1
    while m_scan >= 0:
        if arr[m_scan] >= 0.65 * p90_rms and smooth_rms[m_scan] >= 0.65 * p90_rms:
            plateau_start = m_scan
            m_scan -= 1
        else:
            break
    plateau_bars = list(range(plateau_start, climax_start))

    # Scan backward from plateau_start - 1 through the rising build and into the dynamic valley (< 0.55 * p90_rms)
    build_end = plateau_start - 1
    if build_end < 0:
        return empty_res

    build_start = build_end
    entered_valley = (smooth_rms[build_end] < 0.55 * p90_rms) or (arr[build_end] < 0.45 * p90_rms)
    m_b = build_end - 1
    while m_b >= 0:
        if not entered_valley:
            if smooth_rms[m_b] <= smooth_rms[m_b + 1] + 0.04 * p90_rms and arr[m_b] < 0.72 * p90_rms:
                build_start = m_b
                if smooth_rms[m_b] < 0.55 * p90_rms or arr[m_b] < 0.40 * p90_rms:
                    entered_valley = True
                m_b -= 1
                continue
            break
        else:
            # Inside the low dynamic valley: continue backward while bar_rms stays in the valley
            # and stop right when the preceding measure was significantly louder (start of the valley drop)
            if arr[m_b] < 0.35 * p90_rms:
                build_start = m_b
                if m_b > 0 and arr[m_b - 1] >= arr[m_b] + 0.08 * p90_rms:
                    break
                m_b -= 1
                continue
            elif smooth_rms[m_b] < 0.55 * p90_rms and smooth_rms[m_b] <= smooth_rms[m_b + 1] + 0.01 * p90_rms:
                build_start = m_b
                m_b -= 1
                continue
            break

    build_bars = list(range(build_start, plateau_start))
    min_build_rms = float(np.min(arr[build_bars])) if build_bars else p90_rms
    min_build_smooth = float(np.min(smooth_rms[build_bars])) if build_bars else p90_rms
    min_total_arc = 16 if n_bars >= 60 else 5
    min_climax_len = 6 if n_bars >= 60 else 2

    has_arc = bool(
        len(build_bars) >= 3
        and len(climax_bars) >= min_climax_len
        and (len(build_bars) + len(plateau_bars) + len(climax_bars)) >= min_total_arc
        and (min_build_smooth < 0.55 * p90_rms or min_build_rms < 0.40 * p90_rms)
        and (min_build_rms < 0.32 * p90_rms if n_bars >= 60 else True)
    )
    if not has_arc:
        return empty_res

    return {
        "has_macro_arc": True,
        "p90_rms": p90_rms,
        "bar_rms": arr,
        "smooth_rms": smooth_rms,
        "build_bars": build_bars,
        "plateau_bars": plateau_bars,
        "climax_bars": climax_bars,
    }


def apply_macro_crescendo_subdivision(
    events: list[dict],
    arc_info: dict,
    cqt_mag: np.ndarray | None = None,
    cqt_ghost_piano: np.ndarray | None = None,
    midi_min: int = 40,
    sr: int = CQT_SR,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    rms_frames: np.ndarray | None = None,
    ticks_per_beat: int = TICKS_PER_BEAT,
) -> tuple[list[dict], dict]:
    """
    3-Stage Macro-Crescendo & Climax Subdivision Engine (v4.7):
      - Stage B (First Plateau, `plateau_bars`):
          * Breaks zombie sustains (`>= 480` ticks) and empty gaps (`>= 480` ticks) while local
            RMS remains `>= 0.55 * p90_rms` into steady quarter-note (`480`) and 8th-note (`240`) strums.
          * Promotes downbeat strums (`tick % 960 == 0`, Beats 1 & 3) into 2-note Power Chords (`[root, root + 7]`).
      - Stage C (Final Climax / Apex, `climax_bars`):
          * Subdivides saturated wall-of-sound sustains/gaps (`>= 480` ticks) into driving 8th-note strums (`240` ticks)
            following the CQT pitch contour (guided by reclaimed upper-register `piano.wav` CQT peaks when active).
          * Promotes strong beat strums (`tick % 480 == 0`) into 2-note Power Chords (`[root, root + 7]`).
    """
    if not arc_info or not arc_info.get("has_macro_arc", False):
        return list(events), {"added_strums": 0, "power_chords": 0}

    bar_ticks = 4 * int(ticks_per_beat)
    p90_rms = float(arc_info.get("p90_rms", 1.0))
    bar_rms = np.asarray(arc_info.get("bar_rms", []), dtype=np.float64)
    plateau_set = set(int(b) for b in arc_info.get("plateau_bars", []))
    climax_set = set(int(b) for b in arc_info.get("climax_bars", []))
    active_stage_bars = sorted(plateau_set | climax_set)
    if not active_stage_bars:
        return list(events), {"added_strums": 0, "power_chords": 0}

    first_stage_tick = min(active_stage_bars) * bar_ticks
    working = [dict(e, pitches=list(e.get("pitches", [60]))) for e in sorted(events, key=lambda x: int(x["tick"]))]

    # 1. Break any zombie sustain that starts in or extends into plateau/climax bars
    for ev in working:
        t0 = int(ev["tick"])
        dur = int(ev.get("raw_dur", TAP_GATE_TICKS))
        b_idx = t0 // bar_ticks
        if b_idx in plateau_set or b_idx in climax_set:
            if dur >= GRID_4TH:
                ev["raw_dur"] = GRID_8TH if (b_idx in plateau_set) else GRID_16TH
        elif t0 < first_stage_tick and (t0 + dur) > first_stage_tick:
            ev["raw_dur"] = max(TAP_GATE_TICKS, (first_stage_tick - GRID_16TH) - t0)

    by_tick: dict[int, dict] = {int(e["tick"]): e for e in working}

    # Precompute frame RMS threshold if rms_frames is provided
    frame_thresh = 0.0
    if rms_frames is not None and len(rms_frames) > 0:
        pos_f = rms_frames[rms_frames > 1e-5]
        if pos_f.size > 0:
            frame_thresh = 0.55 * float(np.percentile(pos_f, 90))

    ghost_p90 = 0.0
    if cqt_ghost_piano is not None and cqt_ghost_piano.size > 0:
        pos_gp = cqt_ghost_piano[cqt_ghost_piano > 1e-6]
        if pos_gp.size > 0:
            ghost_p90 = float(np.percentile(pos_gp, 90))

    def _is_tick_active(t_tick: int, b_idx: int) -> bool:
        if b_idx < len(bar_rms) and float(bar_rms[b_idx]) < 0.55 * p90_rms:
            return False
        if (
            rms_frames is not None
            and beat_times is not None
            and beat_ticks is not None
            and len(beat_times) >= 2
        ):
            t_sec = float(np.interp(t_tick, beat_ticks, beat_times))
            f_idx = int(
                np.clip(
                    librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH),
                    0,
                    len(rms_frames) - 1,
                )
            )
            w0 = max(0, f_idx - 2)
            w1 = min(len(rms_frames), f_idx + 3)
            if float(np.mean(rms_frames[w0:w1])) < 0.75 * frame_thresh:
                return False
        return True

    def _pitch_at_tick(t_tick: int, prev_pitch: int) -> int:
        if (
            cqt_mag is not None
            and beat_times is not None
            and beat_ticks is not None
            and len(beat_times) >= 2
        ):
            t_sec = float(np.interp(t_tick, beat_ticks, beat_times))
            f_idx = int(
                np.clip(
                    librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH),
                    0,
                    cqt_mag.shape[1] - 1,
                )
            )
            f_win = min(cqt_mag.shape[1], f_idx + 4)

            # Check reclaimed high-register ghost piano CQT first during climax/plateau
            chosen_midi = None
            if cqt_ghost_piano is not None and f_idx < cqt_ghost_piano.shape[1]:
                gp_slice = np.mean(cqt_ghost_piano[:, f_idx : min(cqt_ghost_piano.shape[1], f_win)], axis=1)
                gp_sieved = harmonic_sieve(gp_slice)
                if len(gp_sieved) > 15:
                    hi_gp = gp_sieved[15:]  # >= MIDI 55 (G3+)
                    gp_bin_rel = int(np.argmax(hi_gp))
                    if float(hi_gp[gp_bin_rel]) >= max(1e-5, 0.45 * ghost_p90):
                        chosen_midi = midi_min + 15 + gp_bin_rel

            if chosen_midi is None:
                mag_slice = np.mean(cqt_mag[:, f_idx:f_win], axis=1)
                sieved = harmonic_sieve(mag_slice)
                if len(sieved) > 12:
                    # Focus on guitar melodic/chord root register (MIDI 48..76)
                    lo_b = 8
                    hi_b = min(len(sieved), 37)
                    sub_s = sieved[lo_b:hi_b]
                    chosen_midi = midi_min + lo_b + int(np.argmax(sub_s))
                else:
                    chosen_midi = midi_min + int(np.argmax(sieved))

            # Smooth octave jumps relative to prev_pitch so 8th-note strums flow ergonomically
            while chosen_midi - prev_pitch > 7 and chosen_midi - 12 >= 45:
                chosen_midi -= 12
            while prev_pitch - chosen_midi > 7 and chosen_midi + 12 <= 76:
                chosen_midi += 12
            return int(np.clip(chosen_midi, 45, 76))
        return int(np.clip(prev_pitch, 45, 76))

    added_strums = 0
    power_chords = 0
    last_pitch = int(min(working[-1]["pitches"])) if working else 57

    for b_idx in active_stage_bars:
        if b_idx < len(bar_rms) and float(bar_rms[b_idx]) < 0.55 * p90_rms:
            continue
        m_start = b_idx * bar_ticks
        m_end = (b_idx + 1) * bar_ticks

        # Find seed pitch from any existing note in or before this bar
        prior_notes = [by_tick[t] for t in sorted(by_tick.keys()) if t <= m_end]
        if prior_notes:
            last_pitch = int(min(prior_notes[-1].get("pitches", [last_pitch])))

        if b_idx in plateau_set:
            # Stage B (First Plateau): Quarter notes (Beats 1, 2, 3, 4) + 8th pickups on Beats 2.5 & 4.5 (6 strums/bar)
            target_offsets = [0, 480, 720, 960, 1440, 1680]
            for off in target_offsets:
                t_slot = m_start + off
                if not _is_tick_active(t_slot, b_idx):
                    continue
                near_existing = [
                    t for t in by_tick.keys() if abs(t - t_slot) < GRID_8TH
                ]
                if not near_existing:
                    p_root = _pitch_at_tick(t_slot, last_pitch)
                    last_pitch = p_root
                    is_downbeat = (off % 960) == 0
                    pitches = [p_root, min(88, p_root + 7)] if is_downbeat else [p_root]
                    by_tick[t_slot] = {
                        "tick": t_slot,
                        "tick_raw": float(t_slot),
                        "pitches": pitches,
                        "raw_dur": GRID_8TH if (off in (0, 960)) else GRID_16TH,
                        "rel_offset": 10,
                        "strength": 1.2,
                        "attack_rms": 0.95 if is_downbeat else 0.80,
                        "is_banjo_or_trill": False,
                        "is_climax_strum": True,
                        "is_climax_chord": is_downbeat,
                    }
                    added_strums += 1
                    if is_downbeat:
                        power_chords += 1
                else:
                    for t_ex in near_existing:
                        ev_ex = by_tick[t_ex]
                        ev_ex["raw_dur"] = min(int(ev_ex.get("raw_dur", GRID_8TH)), GRID_8TH)
                        ev_ex["is_climax_strum"] = True
                        p_root = int(min(ev_ex.get("pitches", [last_pitch])))
                        last_pitch = p_root
                        if ((t_ex - m_start) % 960) == 0:
                            if len(ev_ex["pitches"]) == 1:
                                ev_ex["pitches"] = [p_root, min(88, p_root + 7)]
                            ev_ex["is_climax_chord"] = True
                            ev_ex["rel_offset"] = max(int(ev_ex.get("rel_offset", 10)), 10)
                            power_chords += 1

        elif b_idx in climax_set:
            # Stage C (Final Climax / Apex): Driving 8th-note strums (240 ticks) + Power Chords on Beats 1, 2, 3, 4 (tick % 480 == 0)
            target_offsets = [step * GRID_8TH for step in range(8)]
            for off in target_offsets:
                t_slot = m_start + off
                if not _is_tick_active(t_slot, b_idx):
                    continue
                near_existing = [
                    t for t in by_tick.keys() if abs(t - t_slot) < GRID_16TH
                ]
                is_strong_beat = (off % GRID_4TH) == 0
                if not near_existing:
                    # Only change pitch on strong beats (every 480 ticks) so 8th strums ride cleanly on the beat chord root
                    if is_strong_beat:
                        p_root = _pitch_at_tick(t_slot, last_pitch)
                        last_pitch = p_root
                    else:
                        p_root = last_pitch
                    pitches = [p_root, min(88, p_root + 7)] if is_strong_beat else [p_root]
                    by_tick[t_slot] = {
                        "tick": t_slot,
                        "tick_raw": float(t_slot),
                        "pitches": pitches,
                        "raw_dur": GRID_16TH,
                        "rel_offset": 10,
                        "strength": 1.35,
                        "attack_rms": 1.05 if is_strong_beat else 0.85,
                        "is_banjo_or_trill": False,
                        "is_climax_strum": True,
                        "is_climax_chord": is_strong_beat,
                    }
                    added_strums += 1
                    if is_strong_beat:
                        power_chords += 1
                else:
                    for t_ex in near_existing:
                        ev_ex = by_tick[t_ex]
                        ev_ex["raw_dur"] = min(int(ev_ex.get("raw_dur", GRID_16TH)), GRID_16TH)
                        ev_ex["is_climax_strum"] = True
                        p_root = int(min(ev_ex.get("pitches", [last_pitch])))
                        last_pitch = p_root
                        if ((t_ex - m_start) % GRID_4TH) == 0:
                            if len(ev_ex["pitches"]) == 1:
                                ev_ex["pitches"] = [p_root, min(88, p_root + 7)]
                            ev_ex["is_climax_chord"] = True
                            ev_ex["rel_offset"] = max(int(ev_ex.get("rel_offset", 10)), 10)
                            power_chords += 1
                        else:
                            ev_ex["pitches"] = [p_root]
                            ev_ex["is_climax_chord"] = False

    out_events = [by_tick[t] for t in sorted(by_tick.keys())]
    return out_events, {"added_strums": added_strums, "power_chords": power_chords}


def compute_dual_band_bass_envelopes(
    y_raw: np.ndarray,
    sr: int = CQT_SR,
    stem_floor: float | None = None,
) -> dict:
    """
    Dual-Band Bass Pluck Detection (v4.8):
      - Keeps fundamental pitch tracking (f0) and audibility gating strictly in the 35-280 Hz
        sub-band (`y_sub`) so `PART BASS` only activates when real low-end bass energy is present.
      - Computes a secondary upper-harmonic pick/finger attack onset envelope (`250-1200 Hz` bandpass
        on `bass.wav`) gated by `rms_sub >= stem_floor * 1.15`, and blends it
        (`0.60 * onset_sub + 0.40 * onset_pluck`) so repeated plucks on a ringing bass string
        aren't masked by sub-bass resonance.
      - Computes per-frame `pluck_valley_ratio` measuring local 250-1200 Hz pluck transient peaks
        relative to their preceding valley.
    """
    if y_raw.size == 0 or float(np.max(np.abs(y_raw))) <= 1e-8:
        empty = np.zeros(1, dtype=np.float64)
        return {
            "y_sub": empty,
            "y_pluck": empty,
            "rms_sub": empty,
            "rms_pluck": empty,
            "onset_sub": empty,
            "onset_pluck": empty,
            "onset_blended": empty,
            "pluck_valley_ratio": np.ones(1, dtype=np.float64),
            "stem_floor": 1e-4,
            "gate_mask": np.zeros(1, dtype=bool),
        }

    y_sub_raw = bandpass_filter(y_raw, sr, 35.0, 280.0) if y_raw.size > 256 else y_raw
    y_sub = (
        librosa.util.normalize(y_sub_raw)
        if float(np.max(np.abs(y_sub_raw))) > 1e-6
        else y_sub_raw
    )
    rms_sub = librosa.feature.rms(y=y_sub, hop_length=HOP_LENGTH)[0]
    onset_sub = librosa.onset.onset_strength(y=y_sub, sr=sr, hop_length=HOP_LENGTH)

    if stem_floor is None:
        active_sub = rms_sub[rms_sub > 1e-4]
        stem_floor = (float(np.percentile(active_sub, 20)) * 0.14) if active_sub.size > 0 else 1e-4

    y_pluck_raw = bandpass_filter(y_raw, sr, 250.0, 1200.0) if y_raw.size > 256 else y_raw
    y_pluck = (
        librosa.util.normalize(y_pluck_raw)
        if float(np.max(np.abs(y_pluck_raw))) > 1e-6
        else y_pluck_raw
    )
    rms_pluck = librosa.feature.rms(y=y_pluck, hop_length=HOP_LENGTH)[0]
    onset_pluck = librosa.onset.onset_strength(y=y_pluck, sr=sr, hop_length=HOP_LENGTH)

    n_f = min(len(onset_sub), len(onset_pluck), len(rms_sub), len(rms_pluck))
    rms_sub = rms_sub[:n_f]
    rms_pluck = rms_pluck[:n_f]
    onset_sub = onset_sub[:n_f]
    onset_pluck = onset_pluck[:n_f]

    gate_mask = rms_sub >= (float(stem_floor) * 1.15)
    sub_pos = onset_sub[onset_sub > 1e-6]
    plk_pos = onset_pluck[onset_pluck > 1e-6]
    sub_scale = float(np.percentile(sub_pos, 95)) if sub_pos.size > 0 else 1.0
    plk_scale = float(np.percentile(plk_pos, 95)) if plk_pos.size > 0 else 1.0

    sub_norm = onset_sub / max(sub_scale, 1e-8)
    plk_norm = np.where(gate_mask, onset_pluck / max(plk_scale, 1e-8), 0.0)
    onset_blended = (0.60 * sub_norm + 0.40 * plk_norm) * sub_scale

    pluck_valley_ratio = np.ones(n_f, dtype=np.float64)
    plk_med = float(np.median(rms_pluck[rms_pluck > 1e-5])) if np.any(rms_pluck > 1e-5) else 1e-4
    oenv_med = float(np.median(onset_pluck[onset_pluck > 1e-5])) if np.any(onset_pluck > 1e-5) else 1e-4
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

    return {
        "y_sub": y_sub,
        "y_pluck": y_pluck,
        "rms_sub": rms_sub,
        "rms_pluck": rms_pluck,
        "onset_sub": onset_sub,
        "onset_pluck": onset_pluck,
        "onset_blended": onset_blended,
        "pluck_valley_ratio": pluck_valley_ratio,
        "stem_floor": float(stem_floor),
        "gate_mask": gate_mask,
    }


def should_merge_bass_same_pitch_sustain(
    prev_ev: dict,
    cur_ev: dict,
    med_sec_per_tick: float = 0.5 / float(TICKS_PER_BEAT),
) -> bool:
    """
    Sub-Beat / Same-Pitch Sustain Merger Rule for PART BASS (v4.8):
      - Never merge two consecutive same-pitch bass notes (`dt >= 240` ticks) into a single sustain
        if there is a distinct `250-1200 Hz` pluck transient (`>= 1.18x` local valley) or if
        `dt >= 480` ticks (quarter-note or wider re-plucks always remain distinct playable notes).
    """
    p_prev_list = prev_ev.get("pitches", [])
    p_cur_list = cur_ev.get("pitches", [])
    if len(p_prev_list) != 1 or len(p_cur_list) != 1:
        return False

    dt = int(cur_ev["tick"]) - int(prev_ev["tick"])
    if dt <= 0 or dt >= GRID_4TH:
        return False

    dt_sec = float(dt) * float(med_sec_per_tick)
    pluck_ratio = float(cur_ev.get("pluck_ratio", 1.0))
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
) -> tuple[list[dict], dict]:
    """
    Acoustic Pocket Re-Plucking, Macro-Crescendo Bass Subdivision & Harmonic Overtone Engine (v4.8):
      1. Pocket Sustain Re-Plucking (Gated by Active Bass Energy):
         Whenever a PART BASS note sustains across >= 960 ticks (2+ beats) while local 35-280 Hz
         bass RMS stays strong (>= 0.50 * p90_sub_rms), checks quarter/8th slots (`tick % 240 == 0`,
         spaced >= 480 ticks in normal bars or >= 240 ticks in loud bars) inside that sustain where
         `bass.wav` shows a 250-1200 Hz pluck attack (>= 1.18x valley) OR a kick-locked sub-bass
         pulse (`kick_ticks` coinciding with active bass attack), splitting the sustain and
         re-triggering a playable bass note.
      2. Macro-Crescendo Plateau & Climax Bass Pulse:
         - In `plateau_bars` (where bass sub-band RMS >= 0.45 * p90_sub_rms): subdivides passive
           bass sustains or active gaps >= 960 ticks into steady quarter-note (480-tick) bass pulses.
         - In `climax_bars` (where bass sub-band RMS >= 0.50 * p90_sub_rms): subdivides passive
           bass sustains or active gaps >= 480 ticks into driving quarter-note (480) and 8th-note (240)
           bass chugs with crisp 60-120 tick releases instead of wall-to-wall sustains.
      3. Harmonic Octave / Fifth Lane Variation on Held Pedals:
         When PART BASS plays >= 4 consecutive notes on the exact same pitch within a measure during
         active/loud sections (`sub_rms >= 0.55 * p90_sub_rms`), inspects `bass.wav`'s CQT energy at
         the Fifth (`f0 + 7`) and Octave (`f0 + 12`) on accented beats (`tick % 960 == 0`), stepping
         up by `+7` or `+12` semitones only when harmonic overtone energy >= 0.40 * fundamental_energy.
    """
    if not events:
        return [], {"pocket_replucks": 0, "crescendo_pulses": 0, "overtone_steps": 0}

    bar_ticks = 4 * int(ticks_per_beat)
    working = [
        dict(e, pitches=list(e.get("pitches", [40])))
        for e in sorted(events, key=lambda x: int(x["tick"]))
    ]

    # Determine p90_sub_rms from rms_sub array or event attack_rms fallback
    if rms_sub is not None and len(rms_sub) > 0:
        pos_sub = rms_sub[rms_sub > 1e-4]
        p90_sub_rms = float(np.percentile(pos_sub, 90)) if pos_sub.size > 0 else 1.0
    else:
        ev_rms_vals = [float(e.get("sub_rms", e.get("attack_rms", 0.8))) for e in working]
        p90_sub_rms = float(np.percentile(ev_rms_vals, 90)) if ev_rms_vals else 1.0
        p90_sub_rms = max(p90_sub_rms, 1e-4)

    kick_set = [int(k) for k in kick_ticks] if kick_ticks is not None else []
    plateau_set = set(int(b) for b in (arc_info or {}).get("plateau_bars", []))
    climax_set = set(int(b) for b in (arc_info or {}).get("climax_bars", []))

    def _tick_to_frame(t_tick: int, max_f: int) -> int:
        if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2:
            t_sec = float(np.interp(t_tick, beat_ticks, beat_times))
        else:
            t_sec = (float(t_tick) / float(ticks_per_beat)) * 0.5
        return int(np.clip(librosa.time_to_frames(t_sec, sr=sr, hop_length=HOP_LENGTH), 0, max(0, max_f - 1)))

    def _local_sub_rms(t_tick: int, fallback_ev: dict | None = None) -> float:
        if rms_sub is not None and len(rms_sub) > 0:
            f_i = _tick_to_frame(t_tick, len(rms_sub))
            w0 = max(0, f_i - 2)
            w1 = min(len(rms_sub), f_i + 3)
            return float(np.mean(rms_sub[w0:w1]))
        if fallback_ev is not None:
            return float(fallback_ev.get("sub_rms", fallback_ev.get("attack_rms", p90_sub_rms * 0.75)))
        return p90_sub_rms * 0.75

    def _bar_sub_rms(b_idx: int, bar_evs: list[dict] | None = None) -> float:
        if rms_sub is not None and len(rms_sub) > 0:
            f0 = _tick_to_frame(b_idx * bar_ticks, len(rms_sub))
            f1 = max(f0 + 1, _tick_to_frame((b_idx + 1) * bar_ticks, len(rms_sub)) + 1)
            return float(np.mean(rms_sub[f0 : min(len(rms_sub), f1)]))
        if bar_evs:
            return float(np.mean([float(e.get("sub_rms", e.get("attack_rms", p90_sub_rms * 0.75))) for e in bar_evs]))
        return p90_sub_rms * 0.75

    def _local_pluck_ratio(t_tick: int, fallback_ev: dict | None = None) -> float:
        if pluck_valley_ratio is not None and len(pluck_valley_ratio) > 0:
            f_i = _tick_to_frame(t_tick, len(pluck_valley_ratio))
            w0 = max(0, f_i - 1)
            w1 = min(len(pluck_valley_ratio), f_i + 2)
            return float(np.max(pluck_valley_ratio[w0:w1]))
        if fallback_ev is not None:
            return float(fallback_ev.get("pluck_ratio", 1.0))
        return 1.0

    def _is_kick_locked(t_tick: int) -> bool:
        return any(abs(t_tick - kt) <= 60 for kt in kick_set)

    pocket_replucks = 0
    crescendo_pulses = 0
    overtone_steps = 0

    def _bass_pitch_at_tick(t_tick: int, fallback_pitch: int) -> int:
        if cqt_mag is not None and cqt_mag.shape[0] >= 12 and cqt_mag.shape[1] > 0:
            if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2:
                t_sec_p = float(np.interp(t_tick, beat_ticks, beat_times))
            else:
                t_sec_p = (float(t_tick) / float(ticks_per_beat)) * 0.5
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

    # --- 1. Pocket Sustain Re-Plucking (Gated by Active Bass Energy >= 0.50 * p90_sub_rms) ---
    by_tick: dict[int, dict] = {int(e["tick"]): e for e in working}
    sorted_ticks = sorted(by_tick.keys())

    for idx_e, t_start in enumerate(sorted_ticks):
        ev = by_tick[t_start]
        if ev.get("is_guitar_crossover", False):
            continue
        raw_dur = int(ev.get("raw_dur", TAP_GATE_TICKS))
        next_t = sorted_ticks[idx_e + 1] if (idx_e + 1 < len(sorted_ticks)) else (t_start + raw_dur)
        span_end = min(t_start + raw_dur, next_t)
        b_cur = t_start // bar_ticks
        if (span_end - t_start) < GRID_HALF and raw_dur < GRID_HALF:
            continue
        # Plateau and Climax bars are handled by Stage 2 below
        if b_cur in plateau_set or b_cur in climax_set:
            continue

        bar_r = _bar_sub_rms(b_cur, [ev])
        min_step = GRID_8TH if (bar_r >= 0.70 * p90_sub_rms) else GRID_4TH
        last_trig = t_start
        p_root = int(min(ev.get("pitches", [40])))

        cand_t = ((t_start // GRID_8TH) + 1) * GRID_8TH
        added_in_span: list[int] = []
        while cand_t <= span_end - GRID_8TH:
            if (cand_t - last_trig) >= min_step and (next_t - cand_t) >= GRID_8TH:
                loc_sub = _local_sub_rms(cand_t, ev)
                if loc_sub >= 0.50 * p90_sub_rms:
                    plk_r = _local_pluck_ratio(cand_t, ev)
                    kick_hit = _is_kick_locked(cand_t) and ((cand_t % GRID_4TH == 0) or plk_r >= 1.08)
                    if plk_r >= 1.18 or kick_hit:
                        if cand_t not in by_tick:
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
                                "pluck_ratio": plk_r,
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

    # --- 2. Macro-Crescendo Plateau & Climax Bass Pulse ---
    active_macro_bars = sorted(plateau_set | climax_set)
    if active_macro_bars:
        first_macro_tick = min(active_macro_bars) * bar_ticks
        # Clamp any pre-plateau sustain extending into the plateau/climax
        for t_k, ev_k in list(by_tick.items()):
            if t_k < first_macro_tick and (t_k + int(ev_k.get("raw_dur", TAP_GATE_TICKS))) > first_macro_tick:
                ev_k["raw_dur"] = max(TAP_GATE_TICKS, (first_macro_tick - GRID_16TH) - t_k)

        last_bass_pitch = 40
        for b_idx in active_macro_bars:
            m_start = b_idx * bar_ticks
            m_end = (b_idx + 1) * bar_ticks
            bar_existing = [by_tick[t] for t in sorted(by_tick.keys()) if m_start <= t < m_end]
            prior_existing = [by_tick[t] for t in sorted(by_tick.keys()) if t < m_end]
            if prior_existing:
                last_bass_pitch = int(min(prior_existing[-1].get("pitches", [last_bass_pitch])))

            bar_r = _bar_sub_rms(b_idx, bar_existing)
            if b_idx in plateau_set:
                if bar_r < 0.45 * p90_sub_rms:
                    continue
                # Stage B (Plateau): Subdivide passive sustains or active gaps >= 960 ticks into steady quarter-note (480-tick) bass pulses
                for off in (0, 480, 960, 1440):
                    t_slot = m_start + off
                    loc_r = _local_sub_rms(t_slot, bar_existing[0] if bar_existing else None)
                    if loc_r < 0.45 * p90_sub_rms:
                        continue
                    near_t = [t for t in by_tick.keys() if abs(t - t_slot) < GRID_8TH]
                    if not near_t:
                        p_cur = _bass_pitch_at_tick(t_slot, last_bass_pitch)
                        last_bass_pitch = p_cur
                        by_tick[t_slot] = {
                            "tick": t_slot,
                            "tick_raw": float(t_slot),
                            "pitches": [p_cur],
                            "raw_dur": GRID_8TH,
                            "rel_offset": 4,
                            "strength": 1.1,
                            "attack_rms": loc_r,
                            "sub_rms": loc_r,
                            "pluck_ratio": _local_pluck_ratio(t_slot),
                            "is_banjo_or_trill": False,
                            "is_bass_crescendo_pulse": True,
                        }
                        crescendo_pulses += 1
                    else:
                        for t_ex in near_t:
                            by_tick[t_ex]["raw_dur"] = min(int(by_tick[t_ex].get("raw_dur", GRID_8TH)), GRID_8TH)
                            last_bass_pitch = int(min(by_tick[t_ex].get("pitches", [last_bass_pitch])))

            elif b_idx in climax_set:
                if bar_r < 0.50 * p90_sub_rms:
                    continue
                # Stage C (Climax): Subdivide passive sustains or active gaps >= 480 ticks into driving quarter-note (480)
                # and 8th-note (240) bass chugs with crisp 60-120 tick releases
                for step in range(8):
                    off = step * GRID_8TH
                    t_slot = m_start + off
                    is_quarter = (off % GRID_4TH) == 0
                    loc_r = _local_sub_rms(t_slot, bar_existing[0] if bar_existing else None)
                    if loc_r < 0.50 * p90_sub_rms:
                        continue
                    if not is_quarter:
                        plk_r = _local_pluck_ratio(t_slot)
                        if not (
                            bar_r >= 0.65 * p90_sub_rms
                            or loc_r >= 0.60 * p90_sub_rms
                            or plk_r >= 1.15
                            or _is_kick_locked(t_slot)
                        ):
                            continue
                    near_t = [t for t in by_tick.keys() if abs(t - t_slot) < GRID_16TH]
                    if not near_t:
                        p_cur = _bass_pitch_at_tick(t_slot, last_bass_pitch)
                        last_bass_pitch = p_cur
                        by_tick[t_slot] = {
                            "tick": t_slot,
                            "tick_raw": float(t_slot),
                            "pitches": [p_cur],
                            "raw_dur": TAP_GATE_TICKS if not is_quarter else GRID_16TH,
                            "rel_offset": 4,
                            "strength": 1.2,
                            "attack_rms": loc_r,
                            "sub_rms": loc_r,
                            "pluck_ratio": _local_pluck_ratio(t_slot),
                            "is_banjo_or_trill": False,
                            "is_bass_crescendo_pulse": True,
                        }
                        crescendo_pulses += 1
                    else:
                        for t_ex in near_t:
                            by_tick[t_ex]["raw_dur"] = min(
                                int(by_tick[t_ex].get("raw_dur", GRID_16TH)),
                                GRID_16TH if is_quarter else TAP_GATE_TICKS,
                            )
                            last_bass_pitch = int(min(by_tick[t_ex].get("pitches", [last_bass_pitch])))

    # --- 3. Harmonic Octave / Fifth Lane Variation on Held Pedals ---
    out_events = [by_tick[t] for t in sorted(by_tick.keys())]
    bars_map: dict[int, list[dict]] = {}
    for ev in out_events:
        if ev.get("is_guitar_crossover", False):
            continue
        bars_map.setdefault(int(ev["tick"]) // bar_ticks, []).append(ev)

    def _overtone_energies(ev: dict, pitch_f0: int) -> tuple[float, float, float]:
        if "f0_energy" in ev or "fifth_energy" in ev or "octave_energy" in ev:
            f0_e = float(ev.get("f0_energy", 1.0))
            fifth_e = float(ev.get("fifth_energy", 0.0))
            oct_e = float(ev.get("octave_energy", 0.0))
            return f0_e, fifth_e, oct_e
        if cqt_mag is not None and cqt_mag.shape[0] > 12 and cqt_mag.shape[1] > 0:
            b0 = int(pitch_f0) - int(midi_min)
            if 0 <= b0 < cqt_mag.shape[0]:
                f_i = _tick_to_frame(int(ev["tick"]), cqt_mag.shape[1])
                f_w = min(cqt_mag.shape[1], f_i + 4)
                ms = cqt_mag[:, f_i:f_w]
                f0_e = float(np.mean(ms[b0]))
                e_p7 = float(np.max(ms[b0 + 7])) if (b0 + 7 < cqt_mag.shape[0]) else 0.0
                e_p19 = float(np.max(ms[b0 + 19])) if (b0 + 19 < cqt_mag.shape[0]) else 0.0
                fifth_e = max(e_p7, 0.85 * e_p19)
                oct_e = float(np.max(ms[b0 + 12])) if (b0 + 12 < cqt_mag.shape[0]) else 0.0
                return f0_e, fifth_e, oct_e
        return 1.0, 0.0, 0.0

    for b_idx, b_evs in sorted(bars_map.items()):
        if len(b_evs) < 4:
            continue
        bar_r = _bar_sub_rms(b_idx, b_evs)
        if bar_r < 0.55 * p90_sub_rms:
            continue

        # Identify runs of >= 4 consecutive notes on the exact same pitch within this measure
        i = 0
        n_b = len(b_evs)
        while i <= n_b - 4:
            p0 = int(min(b_evs[i].get("pitches", [40])))
            j = i + 1
            while j < n_b and int(min(b_evs[j].get("pitches", [40]))) == p0:
                j += 1
            run_len = j - i
            if run_len >= 4:
                for k in range(i, j):
                    ev_k = b_evs[k]
                    t_k = int(ev_k["tick"])
                    if (t_k % 960) == 0:
                        loc_r = _local_sub_rms(t_k, ev_k)
                        if loc_r < 0.55 * p90_sub_rms:
                            continue
                        f0_e, fifth_e, oct_e = _overtone_energies(ev_k, p0)
                        if f0_e > 1e-8 and max(fifth_e, oct_e) >= 0.40 * f0_e:
                            step_semitones = 12 if (oct_e >= fifth_e and oct_e >= 0.40 * f0_e) else 7
                            ev_k["pitches"] = [min(62, p0 + step_semitones)]
                            ev_k["is_overtone_step"] = True
                            ev_k.pop("locked_lane", None)
                            ev_k.pop("riff_cluster_id", None)
                            ev_k.pop("riff_slot", None)
                            overtone_steps += 1
                i = j
            else:
                i += 1

    return out_events, {
        "pocket_replucks": pocket_replucks,
        "crescendo_pulses": crescendo_pulses,
        "overtone_steps": overtone_steps,
    }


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
) -> list[dict]:
    """
    Extract CQT note events with:
      - Offline Auto-Calibrating Onset Profiler (`auto_calibrate_onsets`)
      - Ghost-Piano Lead Guitar Reclamation (`detect_ghost_piano_bleed`)
      - Long-Horizon Macro-Crescendo & 3-Stage Climax Engine (`detect_macro_crescendo_arc`)
      - Dynamic Measure-by-Measure Lead Dominance Router (`guitar.wav` + `piano.wav` + `other.wav` 150-3200 Hz)
      - Dedicated Sub-Band Bass Fundamental (`f0`) Tracker (`35-280 Hz` onset filter, `-22 ms` lag compensation,
        `E1-D4` sub-harmonic summation `salience[b] = cqt[b] + 0.55*cqt[b+12] + 0.30*cqt[b+19]`)
      - Dual-Band Guitar + Banjo/High-Lead extraction (`600-5000 Hz` rolling AGC pluck tracker)
      - Dedicated Trill / Alternating Note Detector (`detect_and_tag_trill_sequences` + `detect_cqt_pitch_trills`)
    """
    if bass_emphasis:
        midi_min = 28  # E1 (41.2 Hz)
        midi_max = 62  # D4 (293.7 Hz)
        n_fund_bins = midi_max - midi_min + 1  # 35 semitone bins in E1-D4
        n_bins = n_fund_bins + 19              # Include +12 and +19 harmonics for sub-harmonic summation
    else:
        if fmin_note is not None:
            midi_min = int(round(librosa.note_to_midi(fmin_note)))
            if n_bins is not None:
                midi_max = midi_min + int(n_bins) - 1
            else:
                n_bins = midi_max - midi_min + 1
        else:
            # Section 1.1: Strictly clamp PART GUITAR frequency window to MIDI 36..88 (C2..E6)
            midi_min = max(36, int(midi_min))
            if n_bins is not None:
                midi_max = min(88, midi_min + int(n_bins) - 1)
            else:
                midi_max = min(88, int(midi_max))
            n_bins = midi_max - midi_min + 1
        n_fund_bins = n_bins

    role_name = "bass" if bass_emphasis else ("keys" if fmin_note is not None else "guitar")

    y_raw, sr = librosa.load(wav_path, sr=CQT_SR, mono=True)
    stem_dir_abs = os.path.dirname(os.path.abspath(wav_path))
    yv_hygiene = None
    if role_name == "guitar":
        vocals_path_g = os.path.join(stem_dir_abs, "vocals.wav")
        if os.path.exists(vocals_path_g):
            try:
                yv_hygiene, _ = librosa.load(vocals_path_g, sr=sr, mono=True)
            except Exception:
                yv_hygiene = None

    # 0. Reclaim "Ghost Piano" High-Register Lead Guitar Bleed (v4.7) & Acoustic Thumb-Bass Bleed (v5.2)
    y_ghost_piano_raw = None
    if role_name == "guitar":
        cand_piano_file = blend_piano_path or os.path.join(stem_dir_abs, "piano.wav")
        if not reclaim_ghost_piano and cand_piano_file and os.path.exists(cand_piano_file):
            gp_check = detect_ghost_piano_bleed(stem_dir_abs)
            reclaim_ghost_piano = bool(gp_check.get("is_ghost_piano", False))
        if reclaim_ghost_piano and cand_piano_file and os.path.exists(cand_piano_file):
            y_ghost_piano_raw, _ = librosa.load(cand_piano_file, sr=CQT_SR, mono=True)
            min_gp = min(len(y_raw), len(y_ghost_piano_raw))
            if min_gp > 0:
                y_raw[:min_gp] = y_raw[:min_gp] + y_ghost_piano_raw[:min_gp]

        cand_bass_file = os.path.join(stem_dir_abs, "bass.wav")
        if not reclaim_thumb_bass and cand_bass_file and os.path.exists(cand_bass_file):
            ab_check = detect_acoustic_guitar_percussion_and_bass_bleed(stem_dir_abs)
            reclaim_thumb_bass = bool(ab_check.get("is_acoustic_thumb_bass", False))
        if reclaim_thumb_bass and cand_bass_file and os.path.exists(cand_bass_file):
            y_thumb_bass_raw, _ = librosa.load(cand_bass_file, sr=CQT_SR, mono=True)
            min_tb = min(len(y_raw), len(y_thumb_bass_raw))
            if min_tb > 0:
                y_raw[:min_tb] = y_raw[:min_tb] + 0.35 * y_thumb_bass_raw[:min_tb]

    raw_rms_med = float(np.median(np.abs(y_raw)))
    y = librosa.util.normalize(y_raw)

    # 1. PART KEYS: Blend 0.5 * other.wav (high-passed > 300 Hz) when piano.wav RMS is low
    if keys_other_blend_path and os.path.exists(keys_other_blend_path):
        y_other, _ = librosa.load(keys_other_blend_path, sr=CQT_SR, mono=True)
        y_other_hp = highpass_filter(y_other, sr, 300.0)
        min_len = min(len(y), len(y_other_hp))
        y = y[:min_len]
        y_other_hp = librosa.util.normalize(y_other_hp[:min_len])

        if raw_rms_med < 0.025:
            y = librosa.util.normalize(y + 0.50 * y_other_hp)
        else:
            rms_p = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
            rms_o = librosa.feature.rms(y=y_other_hp, hop_length=HOP_LENGTH)[0]
            p_med = float(np.median(rms_p[rms_p > 1e-5])) if np.any(rms_p > 1e-5) else 1.0
            o_high = float(np.percentile(rms_o[rms_o > 1e-5], 65)) if np.any(rms_o > 1e-5) else 1.0
            active_other = (rms_o >= o_high) & (rms_p < 0.75 * p_med)
            if np.any(active_other):
                frame_weights = np.where(active_other, 0.50, 0.0)
                sample_weights = np.repeat(frame_weights, HOP_LENGTH)[: len(y)]
                if len(sample_weights) < len(y):
                    sample_weights = np.pad(sample_weights, (0, len(y) - len(sample_weights)))
                y = librosa.util.normalize(y + sample_weights * y_other_hp)

    # 2. PART BASS vs PART GUITAR Sub-Band Filtering
    y_cqt_source = y
    pluck_valley_ratio = None
    if bass_emphasis:
        # v4.8 Dual-Band Bass Pluck Detection: 35-280 Hz fundamental + 250-1200 Hz pick/finger transients
        dual_bass = compute_dual_band_bass_envelopes(y_raw, sr=sr)
        y_bass_low = dual_bass["y_sub"]
        # Keep 35 Hz - 900 Hz for CQT so 2nd (+12) and 3rd (+19) harmonics feed sub-harmonic f0 summation
        y_cqt_source = librosa.util.normalize(bandpass_filter(y_raw, sr, 35.0, 900.0))
        y = y_bass_low
        pluck_valley_ratio = dual_bass["pluck_valley_ratio"]
    elif polyphonic_chords and fmin_note is None:
        # Attenuate sub-110 Hz thumb-bass bleed on PART GUITAR when PART BASS is active;
        # preserve down to 72 Hz (low E2=82.4 Hz) when solo acoustic thumb-bass is reclaimed
        hp_cutoff = 72.0 if reclaim_thumb_bass else 105.0
        y = librosa.util.normalize(highpass_filter(y, sr, hp_cutoff))
        y_cqt_source = y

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
    if bass_emphasis:
        rms = dual_bass["rms_sub"].copy()
        onset_env = dual_bass["onset_blended"].copy()
    else:
        rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)

    # 3. Bass Kick-Bleed Suppression (40 - 110 Hz kick envelope from drums.wav + +/-1 frame sub-bass CQT de-bleed)
    kick_env_norm = None
    if bass_emphasis:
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
                max_debleed_bin = min(11, cqt_mag.shape[0])  # Fundamental bins 0..10 (E1..D2, 41-73 Hz)
                for b_sub in range(max_debleed_bin):
                    c_fund = cqt_mag[b_sub, kf_indices]
                    if b_sub + 12 < cqt_mag.shape[0]:
                        c_h2 = cqt_mag[b_sub + 12, kf_indices]
                        att_mask = c_h2 < (0.35 * c_fund)
                    else:
                        att_mask = np.ones_like(c_fund, dtype=bool)
                    if np.any(att_mask):
                        cqt_mag[b_sub, kf_indices[att_mask]] *= 0.65

        drums_path = os.path.join(os.path.dirname(os.path.abspath(wav_path)), "drums.wav")
        if os.path.exists(drums_path):
            yd_raw, _ = librosa.load(drums_path, sr=sr, mono=True)
            yd_kick = bandpass_filter(yd_raw[: len(y_raw)], sr, 40.0, 110.0)
            k_env = librosa.onset.onset_strength(
                y=librosa.util.normalize(yd_kick), sr=sr, hop_length=HOP_LENGTH
            )
            if len(k_env) < len(onset_env):
                k_env = np.pad(k_env, (0, len(onset_env) - len(k_env)))
            else:
                k_env = k_env[: len(onset_env)]
            k_max = float(np.max(k_env)) if len(k_env) > 0 else 1.0
            kick_env_norm = k_env / max(k_max, 1e-8)

            # Upper bass harmonic flux (80-280 Hz, bins 12..34): genuine plucked bass notes have upper harmonics,
            # whereas pure kick drum thumps only have sub-100 Hz energy
            if cqt_mag.shape[0] > 14:
                upper_band = np.mean(cqt_mag[12 : min(35, cqt_mag.shape[0]), :], axis=0)
                upper_flux = np.zeros_like(upper_band)
                upper_flux[1:] = np.maximum(0.0, upper_band[1:] - 0.85 * upper_band[:-1])
                u_p85 = float(np.percentile(upper_flux[upper_flux > 0], 85)) if np.any(upper_flux > 0) else 1.0
                n_min_f = min(len(onset_env), len(kick_env_norm), len(upper_flux))
                for f_k in range(n_min_f):
                    if kick_env_norm[f_k] >= 0.30 and upper_flux[f_k] < 0.55 * u_p85:
                        onset_env[f_k] *= max(0.30, 1.0 - 0.65 * float(kick_env_norm[f_k]))

    # 3a. v4.7 Ghost Piano CQT & Long-Horizon Macro-Crescendo Analysis for PART GUITAR
    cqt_ghost_piano = None
    ghost_p90 = 0.0
    if role_name == "guitar" and y_ghost_piano_raw is not None and y_ghost_piano_raw.size > 512:
        y_gp_hp = librosa.util.normalize(highpass_filter(y_ghost_piano_raw, sr, 180.0))
        cqt_ghost_piano = np.abs(
            librosa.cqt(
                y=y_gp_hp,
                sr=sr,
                hop_length=HOP_LENGTH,
                fmin=fmin,
                n_bins=n_bins,
                bins_per_octave=BINS_PER_OCTAVE,
            )
        )
        pos_gp = cqt_ghost_piano[cqt_ghost_piano > 1e-6]
        if pos_gp.size > 0:
            ghost_p90 = float(np.percentile(pos_gp, 90))

    arc_info = {
        "has_macro_arc": False,
        "build_bars": [],
        "plateau_bars": [],
        "climax_bars": [],
    }
    crescendo_plateau_climax_mask = np.zeros(cqt_mag.shape[1], dtype=bool)
    if role_name == "guitar" and beat_times is not None and len(beat_times) >= 33:
        drums_path_arc = os.path.join(stem_dir_abs, "drums.wav")
        yd_arc = None
        if os.path.exists(drums_path_arc):
            yd_arc, _ = librosa.load(drums_path_arc, sr=sr, mono=True)
        macro_bar_rms = compute_macro_bar_rms(y_raw, sr, beat_times, yd_arc)
        arc_info = detect_macro_crescendo_arc(macro_bar_rms, beat_times)
        if arc_info.get("has_macro_arc", False):
            n_cqt_f = cqt_mag.shape[1]
            for b_pc in list(arc_info.get("plateau_bars", [])) + list(arc_info.get("climax_bars", [])):
                if b_pc * 4 < len(beat_times):
                    t0_pc = float(beat_times[b_pc * 4])
                    t1_pc = float(beat_times[min((b_pc + 1) * 4, len(beat_times) - 1)])
                    f0_pc = max(0, min(n_cqt_f - 1, int(librosa.time_to_frames(t0_pc, sr=sr, hop_length=HOP_LENGTH))))
                    f1_pc = max(f0_pc + 1, min(n_cqt_f, int(librosa.time_to_frames(t1_pc, sr=sr, hop_length=HOP_LENGTH))))
                    crescendo_plateau_climax_mask[f0_pc:f1_pc] = True

    # 3b. AI-Mode Strategy 1 & 2: Anti-Ducking Verse Envelope Compensation + Vocal-Bleed Cross-Gate
    onset_env_raw = onset_env.copy()
    rms_g_raw = librosa.feature.rms(
        y=bandpass_filter(y_raw, sr, 200.0, 3200.0), hop_length=HOP_LENGTH
    )[0] if (ai_mode and role_name == "guitar") else rms
    rms_v_mid = None
    ai_boosted_mask = np.zeros(len(onset_env), dtype=bool)
    if ai_mode and role_name == "guitar":
        if yv_hygiene is not None and yv_hygiene.size > 0:
            yv_raw = yv_hygiene
            yv_mid = bandpass_filter(yv_raw[: len(y_raw)], sr, 200.0, 3200.0)
            rms_v_mid = librosa.feature.rms(y=yv_mid, hop_length=HOP_LENGTH)[0]
            if len(rms_v_mid) < len(onset_env):
                rms_v_mid = np.pad(rms_v_mid, (0, len(onset_env) - len(rms_v_mid)))
            else:
                rms_v_mid = rms_v_mid[: len(onset_env)]

            g_energy = np.square(rms)
            v_energy = np.square(rms_v_mid)
            n_f = len(onset_env)
            meas_ranges = []
            if beat_times is not None and len(beat_times) >= 5:
                for m_idx in range(0, len(beat_times) - 1, 4):
                    t0 = float(beat_times[m_idx])
                    t1 = float(beat_times[min(m_idx + 4, len(beat_times) - 1)])
                    f0 = max(0, min(n_f - 1, int(librosa.time_to_frames(t0, sr=sr, hop_length=HOP_LENGTH))))
                    f1 = max(f0 + 1, min(n_f, int(librosa.time_to_frames(t1, sr=sr, hop_length=HOP_LENGTH))))
                    meas_ranges.append((f0, f1))
            else:
                step_f = max(1, int(2.0 * sr / HOP_LENGTH))
                for f0 in range(0, n_f, step_f):
                    meas_ranges.append((f0, min(n_f, f0 + step_f)))

            g_meas_e = [float(np.mean(g_energy[f0:f1])) for f0, f1 in meas_ranges]
            v_meas_e = [float(np.mean(v_energy[f0:f1])) for f0, f1 in meas_ranges]
            g_pos_e = [e for e in g_meas_e if e > 1e-10]
            v_pos_e = [e for e in v_meas_e if e > 1e-10]
            g_p90_e = float(np.percentile(g_pos_e, 90)) if g_pos_e else 1.0
            v_p90_e = float(np.percentile(v_pos_e, 90)) if v_pos_e else 1.0

            for (f0, f1), ge, ve in zip(meas_ranges, g_meas_e, v_meas_e):
                if ve >= 0.12 * v_p90_e and (0.02 * g_p90_e <= ge <= 0.42 * g_p90_e):
                    boost = min(1.65, max(1.25, float(np.sqrt((0.42 * g_p90_e) / max(ge, 1e-10)))))
                    onset_env[f0:f1] *= boost
                    rms[f0:f1] *= boost
                    ai_boosted_mask[f0:f1] = True

    onset_frames, calibrated_delta, profile_info = auto_calibrate_onsets(
        onset_env=onset_env,
        sr=sr,
        hop_length=HOP_LENGTH,
        beat_times=beat_times,
        role=role_name,
        intensity=intensity,
        wait=wait,
        rms=rms,
        mix_rms=mix_rms,
        mix_floor=mix_floor,
    )
    stem_floor = profile_info["stem_floor"]

    # Stage A (Low-Valley Build, `build_bars`): apply local 1.35x onset/RMS sensitivity lift so quiet building guitar notes aren't dropped
    if role_name == "guitar" and arc_info.get("has_macro_arc", False) and arc_info.get("build_bars"):
        n_env_f = len(onset_env)
        build_mask = np.zeros(n_env_f, dtype=bool)
        for b_idx in arc_info["build_bars"]:
            if b_idx * 4 < len(beat_times):
                t0_b = float(beat_times[b_idx * 4])
                t1_b = float(beat_times[min((b_idx + 1) * 4, len(beat_times) - 1)])
                f0_b = max(0, min(n_env_f - 1, int(librosa.time_to_frames(t0_b, sr=sr, hop_length=HOP_LENGTH))))
                f1_b = max(f0_b + 1, min(n_env_f, int(librosa.time_to_frames(t1_b, sr=sr, hop_length=HOP_LENGTH))))
                build_mask[f0_b:f1_b] = True
                rms[f0_b:f1_b] *= 1.35
        if np.any(build_mask):
            oenv_build = onset_env.copy()
            oenv_build[build_mask] *= 1.35
            oenv_max = float(np.max(oenv_build))
            if oenv_max > 0:
                oenv_build_norm = oenv_build / oenv_max
            else:
                oenv_build_norm = oenv_build
            cand_build_frames = librosa.onset.onset_detect(
                onset_envelope=oenv_build_norm,
                sr=sr,
                hop_length=HOP_LENGTH,
                backtrack=False,
                delta=max(0.025, float(calibrated_delta) / 1.35),
                wait=wait,
                units="frames",
            )
            merged_onsets = list(int(f) for f in onset_frames)
            for fb in cand_build_frames:
                fb_i = int(np.clip(fb, 0, n_env_f - 1))
                if build_mask[fb_i] and not any(abs(fb_i - ex_f) <= 2 for ex_f in merged_onsets):
                    t_fb = float(librosa.frames_to_time(fb_i, sr=sr, hop_length=HOP_LENGTH))
                    if is_onset_audible(t_fb, sr, mix_rms, mix_floor, rms, stem_floor):
                        merged_onsets.append(fb_i)
            onset_frames = np.array(sorted(set(merged_onsets)), dtype=np.int64)

    # Strategy 2: Vocal-Bleed Cross-Gate during boosted vocal-heavy measures
    if ai_mode and role_name == "guitar" and rms_v_mid is not None and len(onset_frames) > 0:
        kept_frames = []
        n_raw = len(onset_env_raw)
        for f_cand in onset_frames:
            fc = int(np.clip(f_cand, 0, n_raw - 1))
            if ai_boosted_mask[fc]:
                v_e = float(rms_v_mid[min(fc, len(rms_v_mid) - 1)]) ** 2
                g_e = float(rms_g_raw[min(fc, len(rms_g_raw) - 1)]) ** 2
                w0 = max(0, fc - 8)
                w1 = min(n_raw, fc + 9)
                loc_med = float(np.median(onset_env_raw[w0:w1])) + 1e-6
                has_gtr_spike = float(onset_env_raw[fc]) >= 1.55 * loc_med
                if v_e > 3.5 * max(g_e, 1e-12) and not has_gtr_spike:
                    continue
            kept_frames.append(fc)
        onset_frames = np.array(kept_frames, dtype=np.int64)

    # 4. Banjo-Lead Priority Mode (550 - 5000 Hz with Local AGC) for PART GUITAR:
    #    ONLY enabled when `banjo_mode=True` (e.g. `folk_banjo` genre preset for Agape), so
    #    Indie Rock / Pop Rock tracks (like Campus) are never polluted by `other.wav` or Banjo AGC.
    banjo_onset_set = set()
    banjo_active_mask = np.zeros(cqt_mag.shape[1], dtype=bool)
    cqt_banjo_mag = None
    if banjo_mode and polyphonic_chords and fmin_note is None:
        y_banjo = bandpass_filter(y, sr, 600.0, 5000.0)
        if banjo_other_path and os.path.exists(banjo_other_path):
            yo_b, _ = librosa.load(banjo_other_path, sr=CQT_SR, mono=True)
            min_b = min(len(y_banjo), len(yo_b))
            y_banjo = y_banjo[:min_b] + 0.40 * bandpass_filter(yo_b[:min_b], sr, 600.0, 4800.0)
        y_banjo = librosa.util.normalize(y_banjo)

        # Apply local 2-second rolling AGC to y_banjo so quiet fingerpicked banjo rolls (15s-90s in Agape)
        # aren't squashed by loud late-song strums
        rms_b_raw = librosa.feature.rms(y=y_banjo, hop_length=HOP_LENGTH)[0]
        smooth_win = 86  # ~2.0 seconds at hop=512, sr=22050
        kernel = np.ones(smooth_win, dtype=np.float64) / smooth_win
        local_env = np.convolve(rms_b_raw, kernel, mode="same")
        env_floor = float(np.percentile(rms_b_raw[rms_b_raw > 1e-5], 20)) if np.any(rms_b_raw > 1e-5) else 0.01
        frame_gain = 1.0 / np.maximum(local_env, env_floor)
        sample_gain = np.repeat(frame_gain, HOP_LENGTH)[: len(y_banjo)]
        if len(sample_gain) < len(y_banjo):
            sample_gain = np.pad(sample_gain, (0, len(y_banjo) - len(sample_gain)), mode="edge")
        y_banjo_agc = librosa.util.normalize(y_banjo * sample_gain)

        oenv_banjo = librosa.onset.onset_strength(y=y_banjo_agc, sr=sr, hop_length=HOP_LENGTH)
        banjo_frames = librosa.onset.onset_detect(
            onset_envelope=oenv_banjo,
            sr=sr,
            hop_length=HOP_LENGTH,
            backtrack=False,
            delta=0.085,
            wait=2,
            units="frames",
        )

        # High-passed CQT (>= 210 Hz / G#3+) including other.wav high harmonics so low guitar chords cannot mask banjo
        y_banjo_lead = librosa.util.normalize(highpass_filter(y, sr, 210.0) + 0.40 * y_banjo)
        cqt_banjo_mag = np.abs(
            librosa.cqt(
                y=y_banjo_lead,
                sr=sr,
                hop_length=HOP_LENGTH,
                fmin=fmin,
                n_bins=n_bins,
                bins_per_octave=BINS_PER_OCTAVE,
            )
        )

        rms_low_body = librosa.feature.rms(
            y=bandpass_filter(y, sr, 95.0, 360.0), hop_length=HOP_LENGTH
        )[0]
        rms_hi_banjo = rms_b_raw
        med_low = float(np.median(rms_low_body[rms_low_body > 1e-5])) if np.any(rms_low_body > 1e-5) else 1.0
        med_hi = float(np.median(rms_hi_banjo[rms_hi_banjo > 1e-5])) if np.any(rms_hi_banjo > 1e-5) else 1.0

        # Build rolling Banjo-Active phrase mask (+/- 22 frames = +/- 0.51s around high-band plucks)
        n_cqt_frames = cqt_mag.shape[1]
        banjo_density = np.zeros(n_cqt_frames, dtype=np.int32)
        qualified_banjo_frames = []
        for bf in banjo_frames:
            bf_int = int(np.clip(bf, 0, n_cqt_frames - 1))
            f_clamped = min(bf_int, len(rms_low_body) - 1)
            norm_hi = float(rms_hi_banjo[f_clamped]) / max(med_hi, 1e-8)
            norm_lo = float(rms_low_body[f_clamped]) / max(med_low, 1e-8)
            # Accept pluck if high-band transient is prominent
            if norm_hi >= 0.48 and norm_hi >= 0.65 * norm_lo:
                qualified_banjo_frames.append(bf_int)
                banjo_density[max(0, bf_int - 22) : min(n_cqt_frames, bf_int + 23)] += 1

        banjo_active_mask = banjo_density >= 3

        # During Banjo-Active phrases, prioritize banjo plucks and drop low-only accompanying guitar strums
        existing_list = [int(f) for f in onset_frames]
        filtered_broadband = []
        for ef in existing_list:
            ef_c = int(np.clip(ef, 0, n_cqt_frames - 1))
            if banjo_active_mask[ef_c]:
                has_banjo_match = any(abs(ef_c - bf_int) <= 1 for bf_int in qualified_banjo_frames)
                f_cl = min(ef_c, len(rms_low_body) - 1)
                norm_hi = float(rms_hi_banjo[f_cl]) / max(med_hi, 1e-8)
                norm_lo = float(rms_low_body[f_cl]) / max(med_low, 1e-8)
                if has_banjo_match or norm_hi >= 0.85 * norm_lo:
                    filtered_broadband.append(ef_c)
                    banjo_onset_set.add(ef_c)
            else:
                filtered_broadband.append(ef_c)

        merged_frames = list(filtered_broadband)
        for bf_int in qualified_banjo_frames:
            if not any(abs(bf_int - ef) <= 1 for ef in merged_frames):
                merged_frames.append(bf_int)
                banjo_onset_set.add(bf_int)
            else:
                for ef in merged_frames:
                    if abs(bf_int - ef) <= 1:
                        banjo_onset_set.add(ef)

        onset_frames = np.array(sorted(set(merged_frames)), dtype=np.int64)

    # 5. v5.4.1 Pure-DSP CQT Hygiene Setup (Zero Neural Networks, 100% Authoritative Calibrated Onsets)
    sec_flux_medians: list[tuple[float, float, float]] = []
    global_flux_med = 1.0
    spec_centroid_frames = np.zeros(max(1, cqt_mag.shape[1]), dtype=np.float64)
    sec_bounds_sec: list[tuple[float, float]] = []
    freq_clamped_bins = 0

    if (
        role_name == "guitar"
        and beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
    ):
        max_b_tk = int(beat_ticks[-1])
        for t0_tk in range(0, max_b_tk + 1, SECTION_WINDOW_TICKS):
            t1_tk = min(max_b_tk, t0_tk + SECTION_WINDOW_TICKS)
            s0_sec = float(np.interp(t0_tk, beat_ticks, beat_times))
            s1_sec = float(np.interp(t1_tk, beat_ticks, beat_times))
            if s1_sec > s0_sec:
                sec_bounds_sec.append((s0_sec, s1_sec))
        sec_flux_medians, global_flux_med = _compute_section_flux_medians(
            onset_env_raw, sr=sr, hop_length=HOP_LENGTH, section_bounds_sec=sec_bounds_sec
        )
        if y_raw.size > 512:
            spec_centroid_frames = librosa.feature.spectral_centroid(
                y=y_raw, sr=sr, hop_length=HOP_LENGTH
            )[0]

    raw_events = []
    trill_injected_events = []
    num_frames = cqt_mag.shape[1]
    prev_sieved_slice = np.zeros(n_bins, dtype=np.float64)
    prev_banjo_sieved = np.zeros(n_bins, dtype=np.float64)
    prev_banjo_bin = -1
    prev_banjo_frame = -999
    prev_valid_f_on = -1
    prev_valid_peak_rms = 0.0

    for idx, f_on in enumerate(onset_frames):
        f_on = int(np.clip(f_on, 0, num_frames - 1))
        raw_t_start_sec = float(librosa.frames_to_time(f_on, sr=sr, hop_length=HOP_LENGTH))
        # Apply -22 ms acoustic group-delay compensation on PART BASS
        t_start_sec = max(FIRST_GEM_MIN_SEC, raw_t_start_sec - 0.022) if bass_emphasis else raw_t_start_sec

        if not is_onset_audible(raw_t_start_sec, sr, mix_rms, mix_floor, rms, stem_floor):
            continue

        f_next = int(onset_frames[idx + 1]) if idx + 1 < len(onset_frames) else num_frames
        f_next = max(f_on + 1, min(f_next, num_frames))

        f_win_end = min(f_on + 4, f_next)
        mag_slice = np.mean(cqt_mag[:, f_on:f_win_end], axis=1).copy()
        if role_name == "guitar":
            lo_clip = max(0, 36 - int(midi_min))
            hi_clip = min(n_bins, (88 - int(midi_min)) + 1)
            if lo_clip > 0:
                freq_clamped_bins += int(np.sum(mag_slice[:lo_clip] > 1e-8))
                mag_slice[:lo_clip] = 0.0
            if hi_clip < n_bins:
                freq_clamped_bins += int(np.sum(mag_slice[hi_clip:] > 1e-8))
                mag_slice[hi_clip:] = 0.0

        sieved = harmonic_sieve(mag_slice)
        if role_name == "guitar" and n_bins > 24:
            # Suppress 4th-harmonic (+24 semitone) double-octave ghosts before peak picking
            sieved[24:] = np.where(
                mag_slice[24:] <= 0.50 * mag_slice[:-24],
                0.0,
                np.maximum(sieved[24:] - 0.25 * mag_slice[:-24], 0.0),
            )

        is_banjo_active = bool(banjo_active_mask[f_on]) or (f_on in banjo_onset_set)
        if bass_emphasis:
            # Harmonic Summation Fundamental (f0) Pitch Tracking restricted strictly to E1-D4 (0..n_fund_bins-1)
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
            bin_vec_for_hyst = salience
        elif is_banjo_active and cqt_banjo_mag is not None and n_bins > 20:
            # Whenever the banjo is playing, extract pitch from the high-passed banjo CQT (ignoring low guitar accompaniment)
            b_slice = np.mean(cqt_banjo_mag[:, f_on:f_win_end], axis=1)
            b_sieved = harmonic_sieve(b_slice)
            b_sieved[:14] *= 0.08  # Suppress accompanying guitar roots below F#3 (MIDI 54)
            b_sieved[15:] *= 1.35  # Emphasize banjo string register (G3 - E6)
            fresh_b = np.maximum(b_sieved - 0.65 * prev_banjo_sieved, 0.0)
            banjo_score = 0.35 * b_sieved + 0.65 * fresh_b
            primary_bin = int(np.argmax(banjo_score))

            # 3-Finger Banjo Roll String Alternation: if consecutive fast banjo plucks (<= 6 frames)
            # land on the same ringing string bin, switch to the strongest secondary freshly-plucked banjo string
            if (f_on - prev_banjo_frame) <= 6 and primary_bin == prev_banjo_bin:
                alt_mask = (np.arange(n_bins) >= 15) & (np.abs(np.arange(n_bins) - primary_bin) >= 2)
                if np.any(alt_mask):
                    alt_scores = np.where(alt_mask, banjo_score, -1.0)
                    alt_bin = int(np.argmax(alt_scores))
                    if alt_scores[alt_bin] >= 0.42 * banjo_score[primary_bin]:
                        primary_bin = alt_bin

            prev_banjo_sieved = b_sieved
            prev_banjo_bin = primary_bin
            prev_banjo_frame = f_on
            primary_val = float(max(b_sieved[primary_bin], sieved[primary_bin]))
            bin_vec_for_hyst = b_sieved
        else:
            primary_bin = int(np.argmax(sieved))
            primary_val = float(sieved[primary_bin])
            # Guide lead contour during plateau/climax with upper-register ghost piano CQT peaks when active
            if (
                cqt_ghost_piano is not None
                and crescendo_plateau_climax_mask[f_on]
                and f_on < cqt_ghost_piano.shape[1]
                and n_bins > 15
            ):
                gp_slice = np.mean(cqt_ghost_piano[:, f_on : min(cqt_ghost_piano.shape[1], f_win_end)], axis=1)
                gp_sieved = harmonic_sieve(gp_slice)
                hi_gp = gp_sieved[15:]
                gp_rel = int(np.argmax(hi_gp))
                if float(hi_gp[gp_rel]) >= max(1e-5, 0.45 * ghost_p90):
                    primary_bin = 15 + gp_rel
                    primary_val = float(max(primary_val, hi_gp[gp_rel]))
            bin_vec_for_hyst = sieved

        if primary_val <= 1e-8:
            continue

        primary_midi = midi_min + primary_bin
        pitches = [primary_midi]

        # Only allow chords when NOT in an active monophonic banjo picking phrase
        if polyphonic_chords and not is_banjo_active:
            # Subtract decaying sustain from previous frame so ringing strings don't trigger false chord walls
            fresh_attack = np.maximum(sieved - 0.55 * prev_sieved_slice, 0.0)
            bin_indices = np.arange(n_bins)
            valid_mask = np.abs(bin_indices - primary_bin) >= 3
            if np.any(valid_mask):
                masked_vals = np.where(valid_mask, fresh_attack, -1.0)
                sec_bin = int(np.argmax(masked_vals))
                sec_val = float(masked_vals[sec_bin])
                # Stricter 0.74 chord threshold on Guitar (0.68 on Keys) to eliminate false chord walls
                chord_thresh = 0.68 if max_chord_notes >= 3 else 0.74
                if sec_val >= chord_thresh * float(max(fresh_attack[primary_bin], primary_val * 0.70)):
                    sec_midi = midi_min + sec_bin
                    pitches = sorted([primary_midi, sec_midi])

                    if max_chord_notes >= 3:
                        triad_mask = (
                            (np.abs(bin_indices - primary_bin) >= 3)
                            & (np.abs(bin_indices - sec_bin) >= 3)
                        )
                        if np.any(triad_mask):
                            triad_vals = np.where(triad_mask, fresh_attack, -1.0)
                            third_bin = int(np.argmax(triad_vals))
                            third_val = float(triad_vals[third_bin])
                            if third_val >= 0.62 * primary_val:
                                third_midi = midi_min + third_bin
                                pitches = sorted([primary_midi, sec_midi, third_midi])

        prev_sieved_slice = sieved
        peak_rms, f_rel = measure_rms_attack_and_release(rms, f_on, f_next)
        rel_offset = int(f_rel - f_on)
        t_rel_sec = float(librosa.frames_to_time(f_rel, sr=sr, hop_length=HOP_LENGTH))

        if role_name == "guitar":
            pitches = sorted(set(int(np.clip(int(p), 36, 88)) for p in pitches))[: int(max_chord_notes)]
            if not pitches:
                pitches = [int(np.clip(primary_midi, 36, 88))]

        tick_on_raw = float(np.interp(t_start_sec, beat_times, beat_ticks))
        tick_rel_raw = float(np.interp(t_rel_sec, beat_times, beat_ticks))

        q_tick_on = int(round(tick_on_raw / float(GRID_16TH)) * GRID_16TH)
        hopo_thresh_ev = 160
        raw_dur = max(TAP_GATE_TICKS, int(round(tick_rel_raw - tick_on_raw)))
        # During active banjo picking rolls, prevent background rhythm guitar chords from inflating sustain tails
        if is_banjo_active and (f_next - f_on) <= 10:
            raw_dur = TAP_GATE_TICKS

        plk_r_val = (
            float(pluck_valley_ratio[min(f_on, len(pluck_valley_ratio) - 1)])
            if (pluck_valley_ratio is not None and len(pluck_valley_ratio) > 0)
            else 1.0
        )
        sub_r_val = float(rms[min(f_on, len(rms) - 1)]) if len(rms) > 0 else float(peak_rms)

        # Measure per-event guitar articulation & palm-mute acoustic features
        loc_bpm_ev = 120.0
        if beat_times is not None and len(beat_times) >= 2:
            b_pos = int(np.clip(np.searchsorted(beat_times, t_start_sec, side="right") - 1, 0, len(beat_times) - 2))
            dt_b = float(beat_times[b_pos + 1] - beat_times[b_pos])
            if dt_b > 1e-4:
                loc_bpm_ev = float(np.clip(60.0 / dt_b, 40.0, 300.0))

        has_sharp_flux_ev = False
        fl_pk_ev = global_flux_med
        fl_med_ev = global_flux_med
        loc_cent_hz = 1500.0
        decay_12db_s = 0.250
        env_trough_r = 0.0
        f0_hz_ev = float(librosa.midi_to_hz(int(min(pitches))))
        sixteenth_s_ev = 15.0 / max(40.0, loc_bpm_ev)
        if role_name == "guitar":
            fl_pk_ev, fl_med_ev = _lookup_flux_peak_and_section_median(
                raw_t_start_sec, onset_env_raw, sr, HOP_LENGTH, sec_flux_medians, global_flux_med
            )
            has_sharp_flux_ev = bool(fl_pk_ev >= 1.35 * fl_med_ev)
            if len(spec_centroid_frames) > 0:
                c0 = min(f_on, len(spec_centroid_frames) - 1)
                c1 = min(len(spec_centroid_frames), c0 + 3)
                loc_cent_hz = float(np.mean(spec_centroid_frames[c0:c1]))
            s_on_samp = int(f_on * HOP_LENGTH)
            s_lim_samp = min(len(y_raw), int(f_next * HOP_LENGTH), s_on_samp + int(0.25 * sr))
            if s_lim_samp - s_on_samp >= 256:
                y_sub_seg = y_raw[s_on_samp:s_lim_samp]
                step_h = 128
                n_st = max(1, (len(y_sub_seg) - 256) // step_h + 1)
                st_rms = np.array(
                    [
                        float(np.sqrt(np.mean(y_sub_seg[k_s * step_h : k_s * step_h + 256] ** 2)))
                        for k_s in range(n_st)
                    ],
                    dtype=np.float64,
                )
                pk_k = int(np.argmax(st_rms[: min(len(st_rms), 7)]))
                pk_v = float(st_rms[pk_k])
                if pk_v > 1e-7:
                    below_12db = np.where(st_rms[pk_k + 1 :] <= 0.25118864 * pk_v)[0]
                    if below_12db.size > 0:
                        decay_12db_s = float((int(below_12db[0]) + 1) * step_h) / float(sr)
                    else:
                        decay_12db_s = float(s_lim_samp - s_on_samp) / float(sr)
            if prev_valid_f_on >= 0 and f_on > prev_valid_f_on and prev_valid_peak_rms > 1e-7:
                trough_rms = float(np.min(rms[prev_valid_f_on : min(len(rms), f_on + 1)]))
                env_trough_r = float(trough_rms / max(prev_valid_peak_rms, 1e-7))

        prev_valid_f_on = f_on
        prev_valid_peak_rms = float(peak_rms)

        pitch_amp_map = {
            int(p_m): float(mag_slice[int(np.clip(int(p_m) - midi_min, 0, n_bins - 1))])
            for p_m in pitches
        }

        raw_events.append(
            {
                "tick": q_tick_on,
                "tick_raw": tick_on_raw,
                "pitches": pitches,
                "raw_dur": raw_dur,
                "rel_offset": rel_offset,
                "strength": primary_val,
                "attack_rms": float(peak_rms),
                "sub_rms": sub_r_val,
                "pluck_ratio": plk_r_val,
                "is_banjo_or_trill": is_banjo_active,
                "is_trill": False,
                "hopo_threshold_ticks": hopo_thresh_ev,
                "local_bpm": loc_bpm_ev,
                "has_sharp_flux": has_sharp_flux_ev,
                "env_trough_ratio": env_trough_r,
                "f0_hz": f0_hz_ev,
                "decay_12db_sec": decay_12db_s,
                "sixteenth_dur_sec": sixteenth_s_ev,
                "local_centroid_hz": loc_cent_hz,
                "is_palm_mute": False,
                "_cqt_start_sec": raw_t_start_sec,
                "_cqt_end_sec": max(raw_t_start_sec + 0.030, t_rel_sec),
                "_cqt_pitch_amps": pitch_amp_map,
                "_cqt_flux_pk": fl_pk_ev,
                "_cqt_sec_med_flux": fl_med_ev,
                "_sieved_vec": bin_vec_for_hyst.copy(),
            }
        )

        # Scan longer sustained Guitar windows for legato CQT hammer-on/pull-off trills
        if polyphonic_chords and max_chord_notes == 2 and (f_next - f_on) >= 8:
            trill_notes = detect_cqt_pitch_trills(
                cqt_mag, midi_min, f_on, f_next, sr, beat_times, beat_ticks
            )
            if trill_notes:
                raw_events[-1]["pitches"] = [raw_events[-1]["pitches"][-1]]
                raw_events[-1]["raw_dur"] = GRID_16TH
                raw_events[-1]["is_banjo_or_trill"] = True
                raw_events[-1]["is_trill"] = True
                trill_injected_events.extend(trill_notes)

        # Scan sustained Bass windows (>= 8 CQT frames & >= 480 ticks) for legato fingerstyle slides & walking shifts
        if bass_emphasis and (f_next - f_on) >= 8:
            legato_notes = detect_legato_bass_pitch_shifts(
                cqt_mag=cqt_mag,
                rms_sub=rms,
                midi_min=midi_min,
                n_fund_bins=n_fund_bins,
                f_start=f_on,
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
                pluck_valley_ratio=pluck_valley_ratio,
            )
            if legato_notes:
                first_leg_t = int(legato_notes[0]["tick"])
                raw_events[-1]["raw_dur"] = max(
                    TAP_GATE_TICKS,
                    min(int(raw_events[-1]["raw_dur"]), (first_leg_t - q_tick_on) - TAP_GATE_TICKS),
                )
                trill_injected_events.extend(legato_notes)

    raw_events.extend(trill_injected_events)

    # Pure-DSP CQT Hygiene Pre-Filter & Palm-Mute Acoustic Evaluation on PART GUITAR (Zero Added Onsets)
    if role_name == "guitar" and raw_events:
        before_hygiene_onsets = len(raw_events)
        cqt_cands: list[dict] = []
        for idx_ev, ev in enumerate(raw_events):
            if ev.get("is_trill", False) or ev.get("is_banjo_or_trill", False) or "_cqt_start_sec" not in ev:
                continue
            p_amps = ev.get("_cqt_pitch_amps", {})
            for p_m in ev["pitches"]:
                cqt_cands.append(
                    {
                        "ev_idx": idx_ev,
                        "start_sec": float(ev["_cqt_start_sec"]),
                        "end_sec": float(ev["_cqt_end_sec"]),
                        "pitch": int(p_m),
                        "amp": float(p_amps.get(int(p_m), ev.get("strength", 1.0))),
                        "onset_flux": float(ev.get("_cqt_flux_pk", global_flux_med)),
                        "section_median_flux": float(ev.get("_cqt_sec_med_flux", global_flux_med)),
                    }
                )
        if cqt_cands:
            kept_cands, cqt_h_stats = run_guitar_cqt_hygiene(
                cqt_cands,
                y_vocals=yv_hygiene,
                y_guitar=y_raw,
                guitar_onset_env=onset_env_raw,
                sr=sr,
                hop_length=HOP_LENGTH,
                section_bounds_sec=sec_bounds_sec,
                midi_min=36,
                midi_max=88,
            )
            surviving_by_ev: dict[int, list[int]] = {}
            for kc in kept_cands:
                surviving_by_ev.setdefault(int(kc["ev_idx"]), []).append(int(kc["pitch"]))
            hygiene_events: list[dict] = []
            for idx_ev, ev in enumerate(raw_events):
                if ev.get("is_trill", False) or ev.get("is_banjo_or_trill", False) or "_cqt_start_sec" not in ev:
                    hygiene_events.append(ev)
                    continue
                kept_p = sorted(set(surviving_by_ev.get(idx_ev, [])))[: int(max_chord_notes)]
                if kept_p:
                    ev["pitches"] = kept_p
                    ev["f0_hz"] = float(librosa.midi_to_hz(int(min(kept_p))))
                    hygiene_events.append(ev)
            raw_events = hygiene_events
            print(
                f"  [GuitarHygiene] PART GUITAR (Pure CQT): calibrated_onsets={before_hygiene_onsets}, "
                f"post_hygiene_onsets={len(raw_events)}, "
                f"freq_clamped={freq_clamped_bins + cqt_h_stats['freq_clamped']}, "
                f"harmonic_ghosts_pruned={cqt_h_stats['harmonic_ghosts_pruned']} "
                f"(sim={cqt_h_stats['sim_harmonic_pruned']}, decay={cqt_h_stats['decay_harmonic_pruned']}), "
                f"vocal_bleed_pruned={cqt_h_stats['vocal_bleed_pruned']}",
                flush=True,
            )

        unmuted_c = [
            float(ev.get("local_centroid_hz", 1500.0))
            for ev in raw_events
            if float(ev.get("decay_12db_sec", 0.25)) > 0.100
        ]
        if unmuted_c:
            mean_unmuted_cent = float(np.mean(unmuted_c))
        else:
            all_c = [float(ev.get("local_centroid_hz", 1500.0)) for ev in raw_events]
            mean_unmuted_cent = float(np.percentile(all_c, 65)) if all_c else 1500.0
        for ev in raw_events:
            ev["is_palm_mute"] = evaluate_palm_mute_flag(
                f0_hz=float(ev.get("f0_hz", 220.0)),
                decay_12db_sec=float(ev.get("decay_12db_sec", 0.25)),
                sixteenth_dur_sec=float(ev.get("sixteenth_dur_sec", 0.125)),
                local_centroid_hz=float(ev.get("local_centroid_hz", mean_unmuted_cent)),
                mean_unmuted_centroid_hz=mean_unmuted_cent,
            )

    for ev in raw_events:
        for tmp_k in ("_cqt_start_sec", "_cqt_end_sec", "_cqt_pitch_amps", "_cqt_flux_pk", "_cqt_sec_med_flux"):
            ev.pop(tmp_k, None)

    # Dedicated Trill / Alternating Note Detector (v4.7): tag rapid alternating pitch patterns BEFORE
    # 1-semitone pitch-shimmer hysteresis or sub-beat sustain merging can flatten them!
    raw_events = detect_and_tag_trill_sequences(raw_events)

    # AI Codec Pitch-Shimmer Hysteresis (Guitar/Keys only; disabled on Bass so 1-semitone bass steps stay distinct):
    if ai_mode and not bass_emphasis:
        prev_single_bin = -1
        prev_single_tick = -999999
        for ev in raw_events:
            s_vec = ev.pop("_sieved_vec", None)
            if ev.get("is_trill", False) or ev.get("is_banjo_or_trill", False):
                prev_single_bin = -1
                continue
            if len(ev["pitches"]) == 1 and s_vec is not None:
                cur_bin = int(ev["pitches"][0]) - midi_min
                q_t = int(ev["tick"])
                if (
                    prev_single_bin >= 0
                    and 0 < (q_t - prev_single_tick) <= GRID_8TH
                    and abs(cur_bin - prev_single_bin) == 1
                ):
                    prev_e = float(s_vec[prev_single_bin]) if 0 <= prev_single_bin < len(s_vec) else 0.0
                    cur_e = float(s_vec[cur_bin]) if 0 <= cur_bin < len(s_vec) else 0.0
                    if prev_e >= 0.82 * max(cur_e, 1e-12):
                        cur_bin = prev_single_bin
                        ev["pitches"] = [midi_min + cur_bin]
                prev_single_bin = cur_bin
                prev_single_tick = q_t
            else:
                prev_single_bin = -1
    else:
        for ev in raw_events:
            ev.pop("_sieved_vec", None)

    raw_events = apply_magnetic_grid_gravity(raw_events, is_bass=bass_emphasis, ai_mode=ai_mode)

    # Symbolic Lead Dominance Routing for PART GUITAR: splice melodic hook notes from piano.wav / other.wav
    if polyphonic_chords and fmin_note is None and not bass_emphasis:
        cand_other = other_hook_path or banjo_other_path
        if cand_other is None:
            cand_other = os.path.join(os.path.dirname(os.path.abspath(wav_path)), "other.wav")
        cand_piano = blend_piano_path
        if cand_piano is None:
            cand_piano = os.path.join(os.path.dirname(os.path.abspath(wav_path)), "piano.wav")
        hook_candidates, hook_bars = _extract_symbolic_hook_candidates(
            y_raw,
            sr,
            beat_times,
            beat_ticks,
            midi_min,
            midi_max,
            cand_piano,
            cand_other,
            mix_rms,
            mix_floor,
            ai_mode=ai_mode,
        )
        if hook_candidates:
            before_cnt = len(raw_events)
            raw_events = route_lead_dominance(
                raw_events,
                hook_candidates,
                beat_times=beat_times,
                ticks_per_beat=TICKS_PER_BEAT,
                salience_ratio=(1.10 if ai_mode else 1.35),
            )
            spliced_cnt = max(0, len(raw_events) - before_cnt)
            print(
                f"  [LeadRouter] PART GUITAR: symbolically spliced {spliced_cnt} melodic hook notes "
                f"(150-3200 Hz) across {hook_bars} measures",
                flush=True,
            )

    thinned_events = []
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
            dt = ev["tick"] - prev_ev["tick"]
            dt_sec = float(dt) * med_sec_per_tick
            is_protected_trill = bool(
                ev.get("is_trill", False)
                or ev.get("is_banjo_or_trill", False)
                or ev.get("is_legato_shift", False)
            )

            # Sub-Beat Sustain Protection & Kick-Bleed Merger on PART BASS (v4.8):
            # Never merge two consecutive same-pitch bass notes (dt >= 240 ticks) into a single sustain
            # if there is a distinct 250-1200 Hz pluck transient (>= 1.18x local valley) or if dt >= 480 ticks.
            if (
                bass_emphasis
                and not is_protected_trill
                and should_merge_bass_same_pitch_sustain(prev_ev, ev, med_sec_per_tick=med_sec_per_tick)
            ):
                merged_end = max(
                    int(prev_ev["tick"]) + int(prev_ev["raw_dur"]),
                    int(ev["tick"]) + int(ev["raw_dur"]),
                )
                prev_ev["raw_dur"] = max(TAP_GATE_TICKS, merged_end - int(prev_ev["tick"]))
                continue

            if (
                ai_mode
                and (ev["tick"] % GRID_8TH == GRID_16TH)
                and not is_protected_trill
            ):
                if float(ev.get("attack_rms", 1.0)) < 1.25 * float(prev_ev.get("attack_rms", 1.0)):
                    if dt == GRID_16TH:
                        merged_end = max(
                            int(prev_ev["tick"]) + int(prev_ev["raw_dur"]),
                            int(ev["tick"]) + int(ev["raw_dur"]),
                        )
                        prev_ev["raw_dur"] = max(TAP_GATE_TICKS, merged_end - int(prev_ev["tick"]))
                        continue
                    else:
                        ev["tick"] = int(round(ev["tick_raw"] / GRID_8TH) * GRID_8TH)
                        dt = ev["tick"] - prev_ev["tick"]

            if dt == GRID_16TH and not is_protected_trill:
                consecutive_16ths += 1
                if consecutive_16ths >= 2 and ev.get("attack_rms", 1.0) < 0.6 * prev_ev.get("attack_rms", 1.0):
                    consecutive_16ths = 0
                    continue
            else:
                consecutive_16ths = 0
            thinned_events.append(ev)
    raw_events = thinned_events

    by_tick = {}
    for ev in raw_events:
        t = ev["tick"]
        if t not in by_tick:
            by_tick[t] = ev
        else:
            prev_ev = by_tick[t]
            ev_is_lead = (
                ev.get("is_trill", False)
                or ev.get("is_banjo_or_trill", False)
                or ev.get("is_hook", False)
            )
            prev_is_lead = (
                prev_ev.get("is_trill", False)
                or prev_ev.get("is_banjo_or_trill", False)
                or prev_ev.get("is_hook", False)
            )
            if (ev_is_lead and not prev_is_lead) or (
                ev_is_lead == prev_is_lead and ev["strength"] > prev_ev["strength"]
            ):
                if not ev_is_lead:
                    ev["raw_dur"] = max(ev["raw_dur"], prev_ev["raw_dur"])
                ev["rel_offset"] = max(ev["rel_offset"], prev_ev["rel_offset"])
                ev["attack_rms"] = max(ev["attack_rms"], prev_ev["attack_rms"])
                ev["is_banjo_or_trill"] = ev.get("is_banjo_or_trill", False) or prev_ev.get("is_banjo_or_trill", False)
                ev["is_trill"] = ev.get("is_trill", False) or prev_ev.get("is_trill", False)
                by_tick[t] = ev

    deduped_events = [by_tick[t] for t in sorted(by_tick.keys())]
    deduped_events = detect_and_tag_trill_sequences(deduped_events)
    deduped_events = resolve_isolated_16th_pairs(deduped_events)
    deduped_events = enforce_riff_consistency(
        deduped_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role=role_name
    )

    if role_name == "guitar" and arc_info.get("has_macro_arc", False):
        deduped_events, arc_stats = apply_macro_crescendo_subdivision(
            deduped_events,
            arc_info=arc_info,
            cqt_mag=cqt_mag,
            cqt_ghost_piano=cqt_ghost_piano,
            midi_min=midi_min,
            sr=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            rms_frames=rms,
            ticks_per_beat=TICKS_PER_BEAT,
        )
        def _fmt_bar_span(b_list: list[int]) -> str:
            if not b_list:
                return "None"
            b0, b1 = b_list[0], b_list[-1]
            if beat_times is not None and len(beat_times) > b0 * 4:
                t0_s = float(beat_times[b0 * 4])
                t1_s = float(beat_times[min((b1 + 1) * 4, len(beat_times) - 1)])
                m0, s0 = int(t0_s // 60), t0_s % 60.0
                m1, s1 = int(t1_s // 60), t1_s % 60.0
                return f"Bars {b0}-{b1} ({m0}:{s0:04.1f}-{m1}:{s1:04.1f})"
            return f"Bars {b0}-{b1}"

        print(
            f"  [MacroCrescendo] PART GUITAR: Build={_fmt_bar_span(arc_info['build_bars'])} | "
            f"Plateau={_fmt_bar_span(arc_info['plateau_bars'])} | "
            f"Climax={_fmt_bar_span(arc_info['climax_bars'])} -> "
            f"+{arc_stats['added_strums']} subdivided strums, {arc_stats['power_chords']} power chords",
            flush=True,
        )
    elif role_name == "bass":
        bass_arc = macro_arc
        if bass_arc is None and beat_times is not None and len(beat_times) >= 33:
            gtr_path_arc = os.path.join(stem_dir_abs, "guitar.wav")
            drums_path_arc = os.path.join(stem_dir_abs, "drums.wav")
            if os.path.exists(gtr_path_arc):
                yg_arc, _ = librosa.load(gtr_path_arc, sr=sr, mono=True)
                gp_arc_check = detect_ghost_piano_bleed(stem_dir_abs)
                pno_path_arc = os.path.join(stem_dir_abs, "piano.wav")
                if gp_arc_check.get("is_ghost_piano", False) and os.path.exists(pno_path_arc):
                    yp_arc, _ = librosa.load(pno_path_arc, sr=sr, mono=True)
                    min_gp_a = min(len(yg_arc), len(yp_arc))
                    yg_arc[:min_gp_a] = yg_arc[:min_gp_a] + yp_arc[:min_gp_a]
                yd_arc = None
                if os.path.exists(drums_path_arc):
                    yd_arc, _ = librosa.load(drums_path_arc, sr=sr, mono=True)
                bass_arc = detect_macro_crescendo_arc(
                    compute_macro_bar_rms(yg_arc, sr, beat_times, yd_arc), beat_times
                )
        deduped_events, bass_v48_stats = apply_bass_pocket_and_crescendo_subdivision(
            deduped_events,
            arc_info=bass_arc,
            kick_ticks=kick_ticks,
            rms_sub=rms,
            pluck_valley_ratio=pluck_valley_ratio,
            cqt_mag=cqt_mag,
            midi_min=midi_min,
            sr=sr,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            ticks_per_beat=TICKS_PER_BEAT,
        )
        if any(bass_v48_stats.values()):
            print(
                f"  [BassPulse] PART BASS: +{bass_v48_stats['pocket_replucks']} pocket re-plucks, "
                f"+{bass_v48_stats['crescendo_pulses']} plateau/climax pulses, "
                f"{bass_v48_stats['overtone_steps']} harmonic overtone (+7/+12) steps",
                flush=True,
            )

    return deduped_events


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
) -> list[dict]:
    """
    Dedicated Dual-Band Bass Fundamental (f0) + Pluck Attack & Macro-Crescendo Extractor (v4.8):
      - 35-280 Hz sub-band fundamental pitch tracking & audibility gating
      - 250-1200 Hz pick/finger attack transient blend (0.60 * onset_sub + 0.40 * onset_pluck)
      - Pocket sustain re-plucking, macro-crescendo plateau/climax pulse subdivision,
        and harmonic fifth/octave (+7/+12) overtone lane variation.
    """
    return extract_cqt_notes(
        wav_path=wav_path,
        midi_min=midi_min,
        midi_max=midi_max,
        delta=delta,
        wait=wait,
        polyphonic_chords=False,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        bass_emphasis=True,
        mix_wav=mix_wav,
        intensity=intensity,
        ai_mode=ai_mode,
        macro_arc=macro_arc,
        kick_ticks=kick_ticks,
    )


def detect_freeform_lanes(
    resolved_events: list[dict],
    global_bpm: float,
    tk: int,
    ch: int,
    allow_strum_lane: bool = True,
) -> tuple[list[NoteEvent], int, int]:
    """
    Detect rapid Trill (Pitch 127, v=50) and Strum (Pitch 126, v=50) runs:
      - Trill marker (127): >= 4 alternating 2-lane single notes spaced at 120 or 240 ticks (at >= 125 BPM)
      - Strum marker (126): >= 6 rapid same-lane/chord notes spaced at 120 ticks (when allow_strum_lane=True)
    """
    if global_bpm < 93.0 or len(resolved_events) < 4:
        return [], 0, 0

    marker_events = []
    trill_count = 0
    strum_lane_count = 0

    max_trill_dt = GRID_8TH if global_bpm >= 125.0 else GRID_16TH

    # 1. Detect alternating 2-note single-lane Trills (>= 4 notes)
    i = 0
    n = len(resolved_events)
    while i < n:
        if len(resolved_events[i]["lanes"]) != 1:
            i += 1
            continue
        run = [resolved_events[i]]
        j = i + 1
        while j < n and len(resolved_events[j]["lanes"]) == 1:
            dt = resolved_events[j]["tick"] - run[-1]["tick"]
            if 0 < dt <= max_trill_dt and resolved_events[j]["lanes"] != run[-1]["lanes"]:
                candidate_lanes = set(tuple(e["lanes"]) for e in run) | {
                    tuple(resolved_events[j]["lanes"])
                }
                if len(candidate_lanes) <= 2:
                    run.append(resolved_events[j])
                    j += 1
                    continue
            break

        if len(run) >= 4 and len(set(tuple(e["lanes"]) for e in run)) == 2:
            t_start = run[0]["tick"]
            dur = (run[-1]["tick"] - t_start) + TAP_GATE_TICKS
            marker_events.append(
                NoteEvent(
                    t=t_start,
                    n=PITCH_TRILL_LANE,
                    L=dur,
                    v=FREEFORM_LANE_VELOCITY,
                    tk=tk,
                    ch=ch,
                )
            )
            trill_count += 1
            i = j
        else:
            i += 1

    # 2. Detect rapid same-lane / same-chord Strum Lanes (>= 6 consecutive 16th notes)
    if allow_strum_lane:
        k = 0
        while k < n:
            s_run = [resolved_events[k]]
            m = k + 1
            while m < n:
                dt = resolved_events[m]["tick"] - s_run[-1]["tick"]
                if dt == GRID_16TH and resolved_events[m]["lanes"] == s_run[0]["lanes"]:
                    s_run.append(resolved_events[m])
                    m += 1
                else:
                    break
            if len(s_run) >= 6:
                t_start = s_run[0]["tick"]
                t_end = s_run[-1]["tick"] - TAP_GATE_TICKS
                dur = max(TAP_GATE_TICKS, t_end - t_start)
                marker_events.append(
                    NoteEvent(
                        t=t_start,
                        n=PITCH_STRUM_LANE,
                        L=dur,
                        v=FREEFORM_LANE_VELOCITY,
                        tk=tk,
                        ch=ch,
                    )
                )
                strum_lane_count += 1
                k = m
            else:
                k += 1

    return marker_events, trill_count, strum_lane_count


def build_5lane_track(
    events: list[dict],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int,
    ch: int,
    medium_mode: str = "quarter",
):
    """
    Build 5-lane PART GUITAR / PART BASS track with upgraded playability:
      - Fast-Chord Cooldown (eliminates back-to-back 16th-note "chord walls" & collapses banjo/trill runs to single notes)
      - Smooth Fret Jump Clamping & 1-semitone hysteresis deadband
      - Old-School Capped HOPO Trips (max 3 consecutive HOPOs before a fresh strum)
    """
    min_sustain_ticks, sustain_gap_ticks = get_tempo_sustain_params(global_bpm)
    is_bass_track = int(tk) == 2
    if events:
        events = detect_and_tag_trill_sequences(events)
    if events and not any("riff_cluster_id" in e for e in events):
        events = enforce_riff_consistency(
            events, beat_times=None, ticks_per_beat=TICKS_PER_BEAT, role="bass" if is_bass_track else "guitar"
        )
    if events:
        dedup_by_tick: dict[int, dict] = {}
        for ev_d in sorted(events, key=lambda x: int(x["tick"])):
            t_d = int(ev_d["tick"])
            p_list_d = [int(p) for p in ev_d.get("pitches", [40 if is_bass_track else 60])]
            if is_bass_track and len(p_list_d) > 1:
                p_list_d = [min(p_list_d)]
            if t_d not in dedup_by_tick:
                dedup_by_tick[t_d] = dict(ev_d, pitches=p_list_d)
            else:
                prev_d = dedup_by_tick[t_d]
                cur_sc = (
                    len(p_list_d),
                    float(ev_d.get("attack_rms", 0.0)),
                    int(ev_d.get("raw_dur", 0)),
                )
                prv_sc = (
                    len(prev_d.get("pitches", [])),
                    float(prev_d.get("attack_rms", 0.0)),
                    int(prev_d.get("raw_dur", 0)),
                )
                if cur_sc > prv_sc:
                    dedup_by_tick[t_d] = dict(ev_d, pitches=p_list_d)
        events = [dedup_by_tick[t_k] for t_k in sorted(dedup_by_tick.keys())]

    # 1. Collapse unconditional 120-tick neighbor chords (v5.3.2), palm-muted chords, 8th pickup strums, and banjo/trills
    collapsed_chord_count = 0
    palm_mute_collapsed_count = 0
    pickup_collapsed_count = 0
    last_kept_chord_tick = -999999
    last_kept_chord_pitches = None
    last_kept_chord_idx: int | None = None

    # Allow callers/tests to pass raw acoustic fields without pre-computed `is_palm_mute`
    unmuted_c_track = [
        float(e["local_centroid_hz"])
        for e in events
        if "local_centroid_hz" in e and float(e.get("decay_12db_sec", 0.25)) > 0.100
    ]
    mean_unmuted_c_track = (
        float(np.mean(unmuted_c_track))
        if unmuted_c_track
        else float(
            np.mean([float(e["mean_unmuted_centroid_hz"]) for e in events if "mean_unmuted_centroid_hz" in e] or [0.0])
        )
    )

    orig_is_chord = [len(e["pitches"]) > 1 for e in events]
    orig_pitches = [list(e["pitches"]) for e in events]

    for i, ev in enumerate(events):
        if not ev.get("is_palm_mute", False) and "local_centroid_hz" in ev and "decay_12db_sec" in ev:
            ref_c = float(ev.get("mean_unmuted_centroid_hz", mean_unmuted_c_track))
            f0_cand = float(ev.get("f0_hz", librosa.midi_to_hz(int(min(ev["pitches"])))))
            loc_b = float(ev.get("local_bpm", global_bpm))
            s16_cand = float(ev.get("sixteenth_dur_sec", 15.0 / max(40.0, loc_b)))
            ev["is_palm_mute"] = evaluate_palm_mute_flag(
                f0_hz=f0_cand,
                decay_12db_sec=float(ev["decay_12db_sec"]),
                sixteenth_dur_sec=s16_cand,
                local_centroid_hz=float(ev["local_centroid_hz"]),
                mean_unmuted_centroid_hz=ref_c,
            )

        if orig_is_chord[i]:
            t_cur = int(ev["tick"])
            dt_prev_chord = t_cur - last_kept_chord_tick
            dt_prev = (t_cur - int(events[i - 1]["tick"])) if i > 0 else 999999
            dt_next = (int(events[i + 1]["tick"]) - t_cur) if (i + 1 < len(events)) else 999999

            is_climax_chord = bool(ev.get("is_climax_chord", False))
            is_banjo_or_trill = bool(ev.get("is_banjo_or_trill", False) or ev.get("is_trill", False))
            is_explicit_pm = bool(ev.get("is_palm_mute", False))

            # Unconditional v5.3.2 120-tick neighbor chord collapse using pre-mutation chord state
            is_fast_16th_transition = (dt_next <= GRID_16TH) or (dt_prev <= GRID_16TH)

            next_is_chord = (i + 1 < len(events)) and orig_is_chord[i + 1]
            next_chord_changes = next_is_chord and (
                sorted(set(orig_pitches[i + 1])) != sorted(set(orig_pitches[i]))
                or int(events[i + 1].get("raw_dur", TAP_GATE_TICKS)) >= min_sustain_ticks
            )
            is_pickup_strum = (
                int(ev.get("raw_dur", TAP_GATE_TICKS)) < min_sustain_ticks
                and next_is_chord
                and next_chord_changes
                and GRID_16TH < dt_next <= GRID_8TH
            )
            is_changing_fast_chord = (
                dt_prev_chord <= GRID_8TH and orig_pitches[i] != last_kept_chord_pitches
            )
            is_rapidly_damped = (
                int(ev.get("raw_dur", TAP_GATE_TICKS)) < min_sustain_ticks
                and int(ev.get("rel_offset", 99)) <= 5
            )

            if not is_climax_chord and is_banjo_or_trill:
                ev["pitches"] = [max(orig_pitches[i])]
                collapsed_chord_count += 1
            elif not is_climax_chord and is_explicit_pm:
                ev["pitches"] = [min(orig_pitches[i])]
                ev["_collapse_mode"] = "palm_mute"
                ev["_active_chord_idx"] = last_kept_chord_idx
                collapsed_chord_count += 1
                palm_mute_collapsed_count += 1
            elif not is_climax_chord and is_fast_16th_transition:
                ev["pitches"] = [min(orig_pitches[i])]
                collapsed_chord_count += 1
            elif not is_climax_chord and is_pickup_strum:
                ev["pitches"] = [min(orig_pitches[i])]
                ev["_collapse_mode"] = "pickup"
                ev["_pickup_target_idx"] = i + 1
                collapsed_chord_count += 1
                pickup_collapsed_count += 1
            elif not is_climax_chord and (is_changing_fast_chord or is_rapidly_damped):
                ev["pitches"] = [min(orig_pitches[i])]
                collapsed_chord_count += 1
                if is_rapidly_damped:
                    ev["_collapse_mode"] = "palm_mute"
                    ev["_active_chord_idx"] = last_kept_chord_idx
                    palm_mute_collapsed_count += 1
            else:
                last_kept_chord_tick = t_cur
                last_kept_chord_pitches = list(orig_pitches[i])
                last_kept_chord_idx = i

    # 2. Compute ergonomic hand-position quantiles ([0.18, 0.40, 0.64, 0.85] centers melody on Red/Yellow/Blue)
    all_pitches = [p for ev in events for p in ev["pitches"]]
    q_probs = [0.18, 0.40, 0.64, 0.85]
    global_quantiles = (
        np.quantile(all_pitches, q_probs)
        if all_pitches
        else np.array([45.0, 52.0, 59.0, 66.0])
    )
    global_median_pitch = float(np.median(all_pitches)) if all_pitches else 45.0

    section_pitches = {}
    for ev in events:
        sec_idx = ev["tick"] // SECTION_WINDOW_TICKS
        section_pitches.setdefault(sec_idx, []).extend(ev["pitches"])

    section_quantiles = {}
    for sec_idx, p_list in section_pitches.items():
        if len(p_list) >= 4:
            section_quantiles[sec_idx] = np.quantile(p_list, q_probs)
        else:
            section_quantiles[sec_idx] = global_quantiles

    # Bass `Ignore Gap` (>= 480-tick rest) & Guitar 4-Measure (`SECTION_WINDOW_TICKS`) / `> 1.0 s` Bounded Phrase Memory
    ignore_gap_flags = [False] * len(events)
    bass_event_priors: list[int] = []
    bass_seg_count = 0
    guitar_phrase_ids = [0] * len(events)

    if not is_bass_track and events:
        gtr_ignore_gap_ticks = max(
            GRID_4TH,
            int(round(1.0 * (max(40.0, float(global_bpm)) / 60.0) * float(TICKS_PER_BEAT))),
        )
        cur_g_pid = 0
        guitar_phrase_ids[0] = 0
        for idx_g in range(1, len(events)):
            prev_t = int(events[idx_g - 1]["tick"])
            prev_rel_t = prev_t + max(
                TAP_GATE_TICKS, int(events[idx_g - 1].get("raw_dur", TAP_GATE_TICKS))
            )
            cur_t = int(events[idx_g]["tick"])
            has_1s_rest_gap = (cur_t - prev_rel_t) > gtr_ignore_gap_ticks
            crossed_4bar_window = (cur_t // SECTION_WINDOW_TICKS) != (prev_t // SECTION_WINDOW_TICKS)
            if has_1s_rest_gap or crossed_4bar_window:
                cur_g_pid += 1
                if has_1s_rest_gap:
                    ignore_gap_flags[idx_g] = True
            guitar_phrase_ids[idx_g] = cur_g_pid
    if is_bass_track and events:
        seg_list: list[list[int]] = [[0]]
        seg_start_t = int(events[0]["tick"])
        for idx_g in range(1, len(events)):
            prev_rel_t = int(events[idx_g - 1]["tick"]) + max(
                TAP_GATE_TICKS, int(events[idx_g - 1].get("raw_dur", TAP_GATE_TICKS))
            )
            cur_t = int(events[idx_g]["tick"])
            if (cur_t - prev_rel_t) >= GRID_4TH:
                ignore_gap_flags[idx_g] = True
                seg_list.append([idx_g])
                seg_start_t = cur_t
            elif (cur_t - seg_start_t) >= SECTION_WINDOW_TICKS:
                seg_list.append([idx_g])
                seg_start_t = cur_t
            else:
                seg_list[-1].append(idx_g)

        bass_seg_count = len(seg_list)
        bass_event_priors = [2] * len(events)
        for seg_indices in seg_list:
            seg_p = [int(p) for idx_s in seg_indices for p in events[idx_s]["pitches"]]
            uniq_p = sorted(set(seg_p))
            if 2 <= len(uniq_p) <= 5 and (uniq_p[-1] - uniq_p[0]) <= 12:
                lane_off = (5 - len(uniq_p)) // 2
                p_map = {p_val: int(np.clip(lane_off + k_i, 0, 4)) for k_i, p_val in enumerate(uniq_p)}
                for idx_s in seg_indices:
                    p0 = int(min(events[idx_s]["pitches"]))
                    bass_event_priors[idx_s] = p_map.get(p0, 2)
            elif len(seg_p) >= 4 and len(uniq_p) > 1:
                q_seg = np.quantile(seg_p, q_probs)
                for idx_s in seg_indices:
                    p0 = int(min(events[idx_s]["pitches"]))
                    bass_event_priors[idx_s] = int(np.clip(np.searchsorted(q_seg, p0, side="right"), 0, 4))
            else:
                # Single-pitch post-gap phrase: re-center cleanly onto Red/Yellow (1 or 2)
                for idx_s in seg_indices:
                    p0 = int(min(events[idx_s]["pitches"]))
                    bass_event_priors[idx_s] = 1 if float(p0) <= global_median_pitch else 2

    def pitch_to_section_lane(midi_p: int, sec_idx: int) -> int:
        q_edges = section_quantiles.get(sec_idx, global_quantiles)
        return int(np.clip(np.searchsorted(q_edges, midi_p, side="right"), 0, 4))

    def get_lane_prior_fn(midi_p, tick, ev_idx: int | None = None):
        if is_bass_track and ev_idx is not None and 0 <= ev_idx < len(bass_event_priors):
            return bass_event_priors[ev_idx]
        return pitch_to_section_lane(midi_p, tick // SECTION_WINDOW_TICKS)

    # Apply Viterbi
    n_events = len(events)
    if n_events > 0:
        dp = np.full((n_events, 5), np.inf)
        ptr = np.zeros((n_events, 5), dtype=int)
        alpha = 1.5
        wrap_discount = 0.4
        epsilon = 60.0

        for s in range(5):
            pitches = events[0]["pitches"]
            if len(pitches) == 1:
                dp[0, s] = abs(s - get_lane_prior_fn(pitches[0], events[0]["tick"], 0))
            else:
                p_low = min(pitches)
                p_high = max(pitches)
                span = 1 if (p_high - p_low) <= 4 else (2 if (p_high - p_low) <= 7 else 3)
                if s + span <= 4:
                    dp[0, s] = abs(s - get_lane_prior_fn(p_low, events[0]["tick"], 0))

        for t in range(1, n_events):
            dt = events[t]["tick"] - events[t-1]["tick"]
            dt_pen = max(dt, epsilon)
            is_ignore_gap = ignore_gap_flags[t]
            
            pitches = events[t]["pitches"]
            prev_pitches = events[t-1]["pitches"]
            
            is_single = len(pitches) == 1
            prev_is_single = len(prev_pitches) == 1
            
            if is_single:
                p_t = pitches[0]
                span_t = 0
                prior_s = get_lane_prior_fn(p_t, events[t]["tick"], t)
            else:
                p_low = min(pitches)
                p_high = max(pitches)
                p_t = p_low
                span_t = 1 if (p_high - p_low) <= 4 else (2 if (p_high - p_low) <= 7 else 3)
                prior_s = get_lane_prior_fn(p_low, events[t]["tick"], t)
                
            if prev_is_single:
                p_prev = prev_pitches[0]
            else:
                p_prev = min(prev_pitches)
                
            dp_pitch = p_t - p_prev
            local_span = abs(p_t - p_prev)
            is_trill_step = (
                bool(events[t].get("is_trill", False))
                and bool(events[t - 1].get("is_trill", False))
                and is_single
                and prev_is_single
                and dt <= GRID_8TH
                and 1 <= local_span <= 4
            )
            
            for s in range(5):
                if s + span_t > 4:
                    continue
                    
                unary_cost = 0.25 * abs(s - prior_s) if is_trill_step else abs(s - prior_s)
                
                for prev_s in range(5):
                    if dp[t-1, prev_s] == np.inf:
                        continue
                        
                    dist_scale = 0.25 if is_ignore_gap else 1.0
                    trans_cost = (dist_scale * alpha) * ((s - prev_s)**2) / dt_pen
                    is_clean_wrap = (
                        (dp_pitch > 0 and prev_s == 4 and s in (1, 2))
                        or (dp_pitch < 0 and prev_s == 0 and s in (2, 3))
                    )
                    
                    if is_ignore_gap:
                        # Across a >= 480-tick rest gap on PART BASS, pitch memory resets to the new
                        # local window while still stepping off prev_s whenever pitch changed.
                        if dp_pitch != 0 and is_single and prev_is_single and s == prev_s:
                            trans_cost += 1e6
                    elif is_trill_step:
                        target_step = 1 if dp_pitch > 0 else -1
                        if (s - prev_s) == target_step:
                            trans_cost = 0.0
                        else:
                            trans_cost += 800.0
                    elif dp_pitch == 0:
                        if s == prev_s:
                            trans_cost = 0.0
                        else:
                            trans_cost += 1000.0
                    elif dp_pitch > 0:
                        if s <= prev_s:
                            if prev_s == 4 and s in [1, 2]:
                                trans_cost = wrap_discount * ((s - prev_s)**2) / dt_pen
                            else:
                                trans_cost += 50.0 
                                if s == prev_s:
                                    trans_cost += 1e6 if is_bass_track else 500.0
                    elif dp_pitch < 0:
                        if s >= prev_s:
                            if prev_s == 0 and s in [2, 3]:
                                trans_cost = wrap_discount * ((s - prev_s)**2) / dt_pen
                            else:
                                trans_cost += 50.0
                                if s == prev_s:
                                    trans_cost += 1e6 if is_bass_track else 500.0

                    if not is_ignore_gap and not is_trill_step and not is_clean_wrap and local_span <= 3 and dp_pitch != 0:
                        if abs(s - prev_s) > 1:
                            trans_cost += 200.0

                    cost = dp[t-1, prev_s] + unary_cost + trans_cost
                    if cost < dp[t, s]:
                        dp[t, s] = cost
                        ptr[t, s] = prev_s

        best_last_s = int(np.argmin(dp[n_events-1]))
        path = []
        curr_s = best_last_s
        for t in range(n_events-1, -1, -1):
            path.append(curr_s)
            curr_s = ptr[t, curr_s]
        path.reverse()
        viterbi_lanes = path

        # Lock Viterbi 5-fret lanes across repeating 1-bar/2-bar riff clusters from enforce_riff_consistency
        cluster_slot_lanes = {}
        is_locked_mask = [False] * len(events)
        for idx_e, ev in enumerate(events):
            if (
                ev.get("is_trill", False)
                or ev.get("is_overtone_step", False)
                or ev.get("is_turnaround_exempt", False)
            ):
                continue
            c_id = ev.get("riff_cluster_id")
            r_slot = ev.get("riff_slot")
            if c_id is not None and r_slot is not None and len(ev["pitches"]) == 1:
                key = (int(c_id), int(r_slot))
                if key not in cluster_slot_lanes:
                    cluster_slot_lanes[key] = int(ev.get("locked_lane", viterbi_lanes[idx_e]))
                viterbi_lanes[idx_e] = cluster_slot_lanes[key]
                is_locked_mask[idx_e] = True
            elif ev.get("locked_lane") is not None and len(ev["pitches"]) == 1:
                viterbi_lanes[idx_e] = int(ev["locked_lane"])
                is_locked_mask[idx_e] = True

        # On PART GUITAR, enforce 4-measure (`SECTION_WINDOW_TICKS`) / `> 1.0 s` bounded phrase pitch memory
        # while never pinning two consecutive different single-note pitches onto the same fret lane.
        if not is_bass_track and events:
            phrase_pitch_mem: dict[tuple[int, int], int] = {}
            phrase_lane_owner: dict[tuple[int, int], int] = {}
            for idx_e, ev in enumerate(events):
                if is_locked_mask[idx_e] and len(ev["pitches"]) == 1:
                    pid = guitar_phrase_ids[idx_e]
                    pv = int(ev["pitches"][0])
                    ln = int(viterbi_lanes[idx_e])
                    phrase_pitch_mem.setdefault((pid, pv), ln)
                    phrase_lane_owner.setdefault((pid, ln), pv)

            for idx_e, ev in enumerate(events):
                if ev.get("is_trill", False) or len(ev["pitches"]) != 1:
                    continue
                pid = guitar_phrase_ids[idx_e]
                pv = int(ev["pitches"][0])
                key_pp = (pid, pv)
                orig_vit_l = int(viterbi_lanes[idx_e])
                if key_pp in phrase_pitch_mem:
                    cand_l = phrase_pitch_mem[key_pp]
                else:
                    cand_l = orig_vit_l
                    owner_p = phrase_lane_owner.get((pid, cand_l))
                    if owner_p is not None and owner_p != pv and abs(pv - owner_p) <= 4:
                        step_dir = 1 if pv > owner_p else -1
                        alt_l = int(np.clip(cand_l + step_dir, 0, 4))
                        if phrase_lane_owner.get((pid, alt_l)) is None:
                            cand_l = alt_l
                    phrase_pitch_mem[key_pp] = cand_l
                    phrase_lane_owner.setdefault((pid, cand_l), pv)

                if idx_e > 0 and len(events[idx_e - 1]["pitches"]) == 1:
                    prev_pv = int(events[idx_e - 1]["pitches"][0])
                    prev_ln = int(viterbi_lanes[idx_e - 1])
                    if prev_pv != pv and cand_l == prev_ln:
                        if orig_vit_l != prev_ln:
                            cand_l = orig_vit_l
                        elif pv > prev_pv:
                            cand_l = (prev_ln + 1) if prev_ln < 4 else 1
                        else:
                            cand_l = (prev_ln - 1) if prev_ln > 0 else 3
                viterbi_lanes[idx_e] = cand_l

        # Guarantee zero same-lane repeats on >= 1-semitone pitch changes on PART BASS
        if is_bass_track and len(viterbi_lanes) > 1:
            for idx_b in range(1, len(events)):
                if len(events[idx_b]["pitches"]) == 1 and len(events[idx_b - 1]["pitches"]) == 1:
                    p_cur_b = int(events[idx_b]["pitches"][0])
                    p_prv_b = int(events[idx_b - 1]["pitches"][0])
                    if p_cur_b != p_prv_b and viterbi_lanes[idx_b] == viterbi_lanes[idx_b - 1]:
                        # Prefer shifting an unlocked boundary note first if the neighbor is riff-locked
                        if not is_locked_mask[idx_b - 1] and is_locked_mask[idx_b]:
                            target_l = viterbi_lanes[idx_b]
                            cand_prev = (target_l - 1 if target_l > 0 else 2) if p_cur_b > p_prv_b else (target_l + 1 if target_l < 4 else 2)
                            if idx_b >= 2 and len(events[idx_b - 2]["pitches"]) == 1 and int(events[idx_b - 2]["pitches"][0]) != p_prv_b and cand_prev == viterbi_lanes[idx_b - 2]:
                                cand_prev = next(
                                    (ln for ln in range(5) if ln != target_l and ln != viterbi_lanes[idx_b - 2]),
                                    cand_prev,
                                )
                            viterbi_lanes[idx_b - 1] = cand_prev
                        else:
                            prev_l = viterbi_lanes[idx_b - 1]
                            if p_cur_b > p_prv_b:
                                cand_cur = (prev_l + 1) if prev_l < 4 else 1
                            else:
                                cand_cur = (prev_l - 1) if prev_l > 0 else 3
                            viterbi_lanes[idx_b] = cand_cur
    else:
        viterbi_lanes = []

    # Pre-resolve 5-fret lanes for all events (RB3-Safe Chord Voicing Matrix + Palm-Mute/Pickup target-chord root alignment)
    pre_resolved_lanes: list[list[int]] = []
    phrase_chord_mem: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for i, note in enumerate(events):
        t_cur = int(note["tick"])
        dt_prev_ev = (t_cur - int(events[i - 1]["tick"])) if i > 0 else 999999
        pitches = note["pitches"]
        s_lane = int(viterbi_lanes[i]) if i < len(viterbi_lanes) else 0
        if len(pitches) == 1:
            pre_resolved_lanes.append([s_lane])
        else:
            p_sig = tuple(sorted(set(int(p) for p in pitches)))
            pid = guitar_phrase_ids[i] if not is_bass_track else -1
            if not is_bass_track and (pid, p_sig) in phrase_chord_mem and dt_prev_ev > GRID_16TH:
                c_lanes = list(phrase_chord_mem[(pid, p_sig)])
            else:
                c_lanes = select_rb3_chord_shape(
                    pitches,
                    root_prior_lane=s_lane,
                    dt_from_prev=dt_prev_ev,
                    allow_triads=False,
                )
                if not is_bass_track and dt_prev_ev > GRID_16TH:
                    phrase_chord_mem[(pid, p_sig)] = list(c_lanes)
            pre_resolved_lanes.append(c_lanes)

    # Snap collapsed palm-mute and pick-up single notes onto the lowest fret of their active or upcoming target chord
    for i, note in enumerate(events):
        c_mode = note.pop("_collapse_mode", None)
        act_idx = note.pop("_active_chord_idx", None)
        pck_idx = note.pop("_pickup_target_idx", None)
        if c_mode is None or len(pre_resolved_lanes[i]) != 1:
            continue
        target_chord_lanes: list[int] | None = None
        if c_mode == "pickup":
            for k_c in range(pck_idx if pck_idx is not None else (i + 1), min(len(events), i + 4)):
                if len(pre_resolved_lanes[k_c]) > 1 and (int(events[k_c]["tick"]) - int(note["tick"])) <= GRID_4TH:
                    target_chord_lanes = pre_resolved_lanes[k_c]
                    break
        elif c_mode == "palm_mute":
            if (
                act_idx is not None
                and 0 <= act_idx < len(pre_resolved_lanes)
                and len(pre_resolved_lanes[act_idx]) > 1
                and (int(note["tick"]) - int(events[act_idx]["tick"])) <= TICKS_PER_MEASURE
            ):
                target_chord_lanes = pre_resolved_lanes[act_idx]
            else:
                for k_c in range(i + 1, min(len(events), i + 5)):
                    if len(pre_resolved_lanes[k_c]) > 1 and (int(events[k_c]["tick"]) - int(note["tick"])) <= GRID_4TH:
                        target_chord_lanes = pre_resolved_lanes[k_c]
                        break
        if target_chord_lanes:
            pre_resolved_lanes[i] = [int(min(target_chord_lanes))]

    note_events = []
    resolved_events = []
    single_note_count = 0
    chord_count = 0
    playable_gem_count = 0
    sustain_event_count = 0
    sustain_note_count = 0
    hopo_count = 0
    force_strum_count = 0
    triplet_160_clamped_count = 0

    prev_tick = 0
    prev_lanes = []
    prev_sharp_flux = False
    prev_palm_mute = False
    prev_attack_rms = 1.0
    prev_was_hopo = False
    consec_hopos = 0
    MAX_CONSECUTIVE_HOPOS = 3

    for i, note in enumerate(events):
        t_cur = int(note["tick"])
        dur = int(note.get("raw_dur", TAP_GATE_TICKS))
        loc_bpm = float(note.get("local_bpm", global_bpm))
        dt_to_next = (int(events[i + 1]["tick"]) - t_cur) if (i + 1 < len(events)) else None

        # Restored v5.3.2 sustain eligibility + 75ms-floored CAT sustain gaps + <= 120-tick unsustained clamp
        final_L, is_sustain, was_trip160 = compute_cat_sustain_duration(
            raw_dur=dur,
            dt_to_next=dt_to_next,
            local_bpm=loc_bpm,
            difficulty="Expert",
        )
        if was_trip160:
            triplet_160_clamped_count += 1

        lanes = list(pre_resolved_lanes[i])
        if len(lanes) == 1:
            single_note_count += 1
        else:
            chord_count += 1
        playable_gem_count += len(lanes)

        if is_sustain:
            sustain_event_count += 1
            sustain_note_count += len(lanes)

        # Restored v5.3.2 explicit HOPO (MIDI 101) emission + surgical Guitar-only Force Strum (MIDI 102)
        is_hopo = False
        is_force_strum = False
        hopo_thresh = int(note.get("hopo_threshold_ticks", 160))
        cur_sharp_flux = bool(note.get("has_sharp_flux", False))
        cur_palm_mute = bool(note.get("is_palm_mute", False))
        cur_env_trough = float(note.get("env_trough_ratio", 0.0))
        cur_attack_rms = float(note.get("attack_rms", 1.0))
        is_legato_bass = bool(is_bass_track and note.get("is_legato_shift", False))

        if i > 0:
            dt = t_cur - prev_tick
            is_chord = len(lanes) > 1 or len(prev_lanes) > 1
            same_lane = lanes == prev_lanes
            attack_ratio = cur_attack_rms / max(prev_attack_rms, 1e-6)
            dp_semitones = int(min(note["pitches"])) - int(min(events[i - 1]["pitches"]))
            is_trill_note = bool(note.get("is_trill", False) and events[i - 1].get("is_trill", False))
            is_trill_or_banjo = bool(note.get("is_banjo_or_trill", False) or is_trill_note)
            is_climax_strum = bool(
                note.get("is_climax_strum", False)
                or note.get("is_bass_crescendo_pulse", False)
                or note.get("is_pocket_repluck", False)
            )

            if is_chord or same_lane or dt <= 0 or dt > GRID_8TH:
                is_hopo = False
                consec_hopos = 0
            elif dt <= hopo_thresh:
                is_repick_gallop = (
                    (not is_bass_track)
                    and cur_palm_mute
                    and prev_palm_mute
                    and cur_sharp_flux
                    and prev_sharp_flux
                )
                is_offbeat_pickup_to_downbeat = (
                    (not is_bass_track)
                    and (not is_trill_note)
                    and ((prev_tick % TICKS_PER_BEAT) != 0)
                    and ((t_cur % TICKS_PER_MEASURE) == 0)
                    and (cur_sharp_flux or attack_ratio >= 1.20)
                )
                if is_repick_gallop or is_offbeat_pickup_to_downbeat:
                    is_force_strum = True
                    consec_hopos = 0
                    note_events.append(
                        NoteEvent(
                            t=t_cur,
                            n=PITCH_FORCE_STRUM,
                            L=final_L,
                            v=NOTE_VELOCITY,
                            tk=tk,
                            ch=ch,
                        )
                    )
                    force_strum_count += 1
                    if resolved_events:
                        resolved_events[-1]["is_force_strum_leadin"] = True
                elif (
                    is_climax_strum
                    or consec_hopos >= MAX_CONSECUTIVE_HOPOS
                    or (not is_trill_or_banjo and attack_ratio >= 1.35)
                ):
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
                # hopo_thresh < dt <= 240 ticks (1/8 note): legato 8th HOPO (101)
                can_force_8th_hopo = (
                    not is_climax_strum
                    and consec_hopos < MAX_CONSECUTIVE_HOPOS
                    and (
                        (
                            abs(dp_semitones) <= 4
                            and (
                                attack_ratio <= 0.88
                                or (is_trill_or_banjo and attack_ratio <= 1.12)
                                or (prev_was_hopo and consec_hopos < 2 and attack_ratio <= 1.05)
                            )
                        )
                        or (loc_bpm < 115.0 and cur_env_trough >= 0.45 and not cur_sharp_flux)
                        or is_trill_note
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

        for lane in lanes:
            note_events.append(
                NoteEvent(
                    t=t_cur,
                    n=EXPERT_PITCHES[lane],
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
                "is_force_strum": is_force_strum,
                "is_force_strum_leadin": False,
                "is_palm_mute": cur_palm_mute,
                "has_sharp_flux": cur_sharp_flux,
                "env_trough_ratio": cur_env_trough,
                "hopo_threshold_ticks": hopo_thresh,
                "local_bpm": loc_bpm,
                "is_legato_shift": is_legato_bass,
                "is_trill": bool(note.get("is_trill", False)),
                "is_banjo": note.get("is_banjo_or_trill", False),
                "is_hook": note.get("is_hook", False),
                "riff_cluster_id": note.get("riff_cluster_id"),
            }
        )
        prev_tick = t_cur
        prev_lanes = lanes
        prev_sharp_flux = cur_sharp_flux
        prev_palm_mute = cur_palm_mute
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

    # Old-school mode: trills and fast picking are played as charted HOPO trips without RB3 free-form roll boxes (126/127)
    trill_count = 0
    strum_lane_count = 0

    note_events.sort(key=lambda e: (e.t, int(getattr(e, 'n', 0))))
    track_score = EventList(note_events, duration=max_tick)

    stats = {
        "onset_events": len(events),
        "single_notes": single_note_count,
        "chords": chord_count,
        "collapsed_chords": collapsed_chord_count,
        "palm_mute_collapsed": palm_mute_collapsed_count,
        "pickup_collapsed": pickup_collapsed_count,
        "triplet_160_clamped": triplet_160_clamped_count,
        "playable_gems": playable_gem_count,
        "total_midi_events": len(note_events),
        "sustain_events": sustain_event_count,
        "sustain_gems": sustain_note_count,
        "hopo_count": hopo_count,
        "force_strum_count": force_strum_count,
        "overdrive_phrases": od_count,
        "trill_lanes": trill_count,
        "strum_lanes": strum_lane_count,
        "min_sustain_ticks": min_sustain_ticks,
        "sustain_gap_ticks": sustain_gap_ticks,
        "section_count": bass_seg_count if is_bass_track else len(section_quantiles),
        "difficulties": diff_counts,
    }
    return track_score, hopo_count, force_strum_count, stats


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
        "--show",
        action="store_true",
        help="Open Pytakt Piano Roll viewer after writing MIDI",
    )
    return parser.parse_args()


def main():
    args = parse_args()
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
    min_sus, sus_gap = get_tempo_sustain_params(global_bpm)

    # Pre-check cached or live Stage 2 PART DRUMS onset count for drumless/unplugged safeguard & v5.0 cache upgrade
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
    track_headers = []
    tk_lookup = {}
    for idx_tk, inst in enumerate(active_insts, start=1):
        t_name, ch_num = inst_meta_map[inst]
        track_headers.append((t_name, idx_tk, ch_num))
        tk_lookup[inst] = (idx_tk, ch_num)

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

    precomputed_bass_events = None
    precomputed_bass_log = ""
    raw_guitar_events_for_bass = []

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
            import io
            import contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                precomputed_bass_events = extract_bass_f0_notes(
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
                )
            precomputed_bass_log = buf.getvalue()
            guitar_events, pocket_cnt, pocket_bars = synthesize_ai_rhythm_pocket(
                guitar_events,
                precomputed_bass_events,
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
        guitar_track, guitar_hopos, guitar_force_strums, guitar_stats = build_5lane_track(
            guitar_events,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            tk=g_tk,
            ch=g_ch,
            medium_mode=medium_mode,
        )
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
            f"Transcribing PART BASS (tk={b_tk}, ch={b_ch} | Sub-Band f0 35-280Hz, -22ms Lag Comp, Intensity={args.intensity})...",
            flush=True,
        )
        if precomputed_bass_events is not None:
            if precomputed_bass_log:
                print(precomputed_bass_log, end="", flush=True)
            bass_events = precomputed_bass_events
        else:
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
            )
        if raw_guitar_events_for_bass:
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
        bass_events, synth_rec_cnt, synth_rec_bars = recover_low_synth_bass_notes(
            bass_events=bass_events,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            piano_wav=piano_wav,
            other_wav=other_wav,
            mix_wav=args.mix_wav,
            ticks_per_beat=TICKS_PER_BEAT,
        )
        if synth_rec_cnt > 0:
            print(
                f"  [SynthBassRecovery] PART BASS: recovered {synth_rec_cnt} low synth-bass notes "
                f"(35-196 Hz) across {synth_rec_bars} empty-bass measures",
                flush=True,
            )
        bar_ticks_main = 4 * TICKS_PER_BEAT
        for b_ev in bass_events:
            b_bar_idx = int(b_ev["tick"]) // bar_ticks_main
            active_bass_pitches_by_bar.setdefault(b_bar_idx, []).extend(
                int(p) for p in b_ev.get("pitches", [])
            )
        bass_track, bass_hopos, bass_force_strums, bass_stats = build_5lane_track(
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


if __name__ == "__main__":
    main()
