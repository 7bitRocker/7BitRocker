"""
Groove Coherence & Audio-Backed Sub-Band Fidelity Auditor (`drum_qa.audio_fidelity`).

Provides:
  1. `audit_drum_groove_coherence(parsed_midi)` — pure-MIDI groove quality metrics
     (cymbal jitter, crash spam/clusters, 4/4 backbeat stability, repeating-groove consistency).
  2. `audit_drum_audio_fidelity(parsed_midi, out_dir, audio_path)` — sub-band acoustic
     verification against `drums.ogg` / `drums.wav` (Kick/Snare F1, Crash shimmer precision,
     and 4-bar Drum Phantom Grind / Missing Groove detection).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import soundfile as _sf
from scipy.signal import butter, sosfiltfilt

from charting_rules_and_profiles import TICKS_16TH, TICKS_BAR_4_4, TICKS_QUARTER, TPQN
from drum_qa.midi_utils import (
    ZONE_CRASH_G,
    ZONE_HAT_Y,
    ZONE_RIDE_B,
    ZONE_SNARE,
    ZONE_TOM_B,
    ZONE_TOM_G,
    ZONE_TOM_Y,
)

TOM_ZONES = {ZONE_TOM_Y, ZONE_TOM_B, ZONE_TOM_G}


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(float(sec))))
    return f"{s // 60:02d}:{s % 60:02d}"


def _bandpass_or_lowpass_rms_env(
    y: np.ndarray,
    sr: int,
    btype: str,
    cutoff: float | list[float],
    hop_samples: int,
) -> np.ndarray:
    """Apply zero-phase Butterworth filter and downsample to `hop_samples` RMS envelope."""
    nyq = 0.5 * float(sr)
    if btype == "lowpass":
        wn = float(np.clip(float(cutoff) / nyq, 1e-4, 0.96))
    else:
        lo, hi = float(cutoff[0]), float(cutoff[1])
        lo = max(20.0, lo)
        hi = min(0.45 * float(sr), hi)
        if hi <= lo + 20.0:
            hi = min(0.48 * float(sr), lo + 50.0)
        wn = [float(np.clip(lo / nyq, 1e-4, 0.94)), float(np.clip(hi / nyq, 2e-4, 0.96))]
    sos = butter(4, wn, btype=btype, output="sos")
    # Pad short buffers cleanly so sosfiltfilt never fails
    if y.size < 32:
        return np.zeros(1, dtype=np.float64)
    yf = sosfiltfilt(sos, y).astype(np.float64)
    n_fr = len(yf) // hop_samples
    if n_fr <= 0:
        return np.array([float(np.sqrt(np.mean(yf * yf)))], dtype=np.float64)
    blk = yf[: n_fr * hop_samples].reshape(n_fr, hop_samples)
    return np.sqrt(np.mean(blk * blk, axis=1))


def audit_drum_groove_coherence(parsed_midi: dict[str, Any]) -> dict[str, Any]:
    """
    Evaluate pure-MIDI Expert drum groove coherence:
      - Cymbal jitter (intra-bar Yellow Hi-Hat <-> Blue Ride switching)
      - Crash spam & rapid crash clusters (< 1 beat apart)
      - 4/4 backbeat stability (isolated Beat 2/4 snare dropouts)
      - Repeating groove section consistency across matching Kick+Snare skeletons
    """
    pro_onsets: list[dict[str, Any]] = parsed_midi.get("pro_onsets_expert", [])
    track_name = str(parsed_midi.get("track_name", "PART DRUMS"))
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi.get("ticks_per_measure", TICKS_BAR_4_4)))
    tpqn = max(1, int(parsed_midi.get("tpqn", TPQN)))
    ts_num = int(parsed_midi.get("time_sig_num", 4))
    ts_den = int(parsed_midi.get("time_sig_den", 4))

    if not pro_onsets:
        return {
            "status": "no_drums",
            "groove_coherence_score": 100.0,
            "groove_consistency_score": None,
            "cymbal_jitter_bars": [],
            "cymbal_jitter_rate": 0.0,
            "crash_count": 0,
            "crashes_per_min": 0.0,
            "crash_share_of_hands": 0.0,
            "rapid_crash_clusters": 0,
            "crash_spam_flagged": False,
            "backbeat_drop_bars": [],
            "friction_candidates": [],
            "hotspot_bars": [],
        }

    # Group onsets by 1-based bar
    by_bar: dict[int, list[dict[str, Any]]] = {}
    crash_hits: list[dict[str, Any]] = []
    total_hand_hits = 0
    for o in pro_onsets:
        by_bar.setdefault(int(o["bar"]), []).append(o)
        total_hand_hits += len(o["hand_zones"])
        if ZONE_CRASH_G in o["hand_zones"]:
            crash_hits.append(o)

    # 1. Cymbal jitter (Hat_Y <-> Ride_B switching within a non-fill groove bar)
    cymbal_active_bars = 0
    cymbal_jitter_bars: list[int] = []
    bar_jitter_switches: dict[int, int] = {}

    for b_num, b_ons in sorted(by_bar.items()):
        tom_cnt = sum(1 for o in b_ons for z in o["hand_zones"] if z in TOM_ZONES)
        seq_hr: list[int] = []
        for o in b_ons:
            for z in o["hand_zones"]:
                if z in (ZONE_HAT_Y, ZONE_RIDE_B):
                    seq_hr.append(z)
        if seq_hr:
            cymbal_active_bars += 1
        if tom_cnt >= 3 or len(seq_hr) < 4:
            continue
        switches = sum(1 for i in range(1, len(seq_hr)) if seq_hr[i] != seq_hr[i - 1])
        hat_cnt = seq_hr.count(ZONE_HAT_Y)
        ride_cnt = seq_hr.count(ZONE_RIDE_B)
        has_consec_ride = any(
            seq_hr[i] == ZONE_RIDE_B and seq_hr[i - 1] == ZONE_RIDE_B
            for i in range(1, len(seq_hr))
        )
        # Canonical RB3 Open Hi-Hat accents use isolated single-hit Blue (Br) barks inside a Hi-Hat groove
        if hat_cnt >= 3 * max(1, ride_cnt) and ride_cnt > 0 and not has_consec_ride:
            switches = 0
        bar_jitter_switches[b_num] = switches
        if switches >= 3:
            cymbal_jitter_bars.append(b_num)

    cymbal_jitter_rate = (
        float(len(cymbal_jitter_bars)) / float(max(1, cymbal_active_bars))
        if cymbal_active_bars > 0
        else 0.0
    )

    # 2. Crash spam & rapid crash clusters (< 1 beat apart outside roll lanes)
    active_span_min = max(0.25, (float(pro_onsets[-1]["sec"]) - float(pro_onsets[0]["sec"])) / 60.0)
    crash_count = len(crash_hits)
    crashes_per_min = float(crash_count) / active_span_min
    crash_share_of_hands = float(crash_count) / float(max(1, total_hand_hits))

    rapid_crash_clusters = 0
    rapid_crash_bars: dict[int, int] = {}
    for i in range(1, len(crash_hits)):
        c_prev = crash_hits[i - 1]
        c_cur = crash_hits[i]
        if c_prev["in_roll"] or c_cur["in_roll"]:
            continue
        if (float(c_cur["sec"]) - float(c_prev["sec"])) * 1000.0 < 250.0:
            rapid_crash_clusters += 1
            b_c = int(c_cur["bar"])
            rapid_crash_bars[b_c] = rapid_crash_bars.get(b_c, 0) + 1

    crash_spam_flagged = bool(
        (crash_count >= 25 and crashes_per_min > 32.0)
        or (crash_count >= 25 and crashes_per_min > 18.0 and crash_share_of_hands > 0.14)
        or (rapid_crash_clusters >= 6 and crash_share_of_hands > 0.12)
        or rapid_crash_clusters >= 16
    )

    # 3. 4/4 Backbeat stability (isolated single-bar Beat 2 & 4 snare dropouts, with half-time Beat 3 awareness)
    backbeat_drop_bars: list[int] = []
    if ts_num == 4 and ts_den == 4 and len(by_bar) >= 6:
        tol_beat = 30.0 / float(tpqn)
        raw_b24: dict[int, bool] = {}
        bar_has_b3: dict[int, bool] = {}
        bar_is_groove: dict[int, bool] = {}
        for b_num, b_ons in by_bar.items():
            tom_cnt = sum(1 for o in b_ons for z in o["hand_zones"] if z in TOM_ZONES)
            has_b2 = any(
                ZONE_SNARE in o["hand_zones"] and abs(float(o["beat_in_bar"]) - 1.0) <= tol_beat
                for o in b_ons
            )
            has_b3 = any(
                ZONE_SNARE in o["hand_zones"] and abs(float(o["beat_in_bar"]) - 2.0) <= tol_beat
                for o in b_ons
            )
            has_b4 = any(
                ZONE_SNARE in o["hand_zones"] and abs(float(o["beat_in_bar"]) - 3.0) <= tol_beat
                for o in b_ons
            )
            raw_b24[b_num] = has_b2 or has_b4
            bar_has_b3[b_num] = has_b3
            bar_is_groove[b_num] = (tom_cnt < 2) and (len(b_ons) >= 4)

        b3_ratio = float(sum(1 for v in bar_has_b3.values() if v)) / float(max(1, len(bar_has_b3)))
        use_halftime_b3 = b3_ratio >= 0.15
        bar_has_bb = {
            b_num: bool(raw_b24[b_num] or (use_halftime_b3 and bar_has_b3[b_num]))
            for b_num in raw_b24
        }

        bb_ratio = float(sum(1 for v in bar_has_bb.values() if v)) / float(max(1, len(bar_has_bb)))
        if bb_ratio >= 0.35:
            sorted_bars = sorted(by_bar.keys())
            for b_num in sorted_bars:
                if (
                    bar_is_groove.get(b_num, False)
                    and not bar_has_bb.get(b_num, False)
                    and bar_has_bb.get(b_num - 1, False)
                    and bar_has_bb.get(b_num + 1, False)
                ):
                    backbeat_drop_bars.append(b_num)

    # 4. Repeating Groove Consistency (4-bar primary, 2-bar fallback)
    groove_consistency_score: float | None = None
    max_bar = max(by_bar.keys())
    pair_sims: list[float] = []
    for win_bars in (4, 2):
        if win_bars == 2 and pair_sims:
            break
        n_bins = win_bars * 16
        wins_data: list[tuple[int, np.ndarray, np.ndarray]] = []
        for b0 in range(1, max(2, max_bar - win_bars + 2)):
            w_ons: list[dict[str, Any]] = []
            for mb in range(b0, b0 + win_bars):
                w_ons.extend(by_bar.get(mb, []))
            if len(w_ons) < (12 if win_bars == 4 else 6):
                continue
            skel = np.zeros((2, n_bins), dtype=np.float64)  # Kick, Snare
            kit = np.zeros((7, n_bins), dtype=np.float64)   # Kick, Snare, Yh, Br, Gc, Toms, AnyCym
            base_tick = (b0 - 1) * bar_ticks
            for o in w_ons:
                rel_t = int(o["tick"]) - base_tick
                bin_i = int(np.clip(round(float(rel_t) / float(TICKS_16TH)), 0, n_bins - 1))
                if o["has_kick"]:
                    skel[0, bin_i] = 1.0
                    kit[0, bin_i] = 1.0
                for z in o["hand_zones"]:
                    if z == ZONE_SNARE:
                        skel[1, bin_i] = 1.0
                        kit[1, bin_i] = 1.0
                    elif z == ZONE_HAT_Y:
                        kit[2, bin_i] = 1.0
                        kit[6, bin_i] = 1.0
                    elif z == ZONE_RIDE_B:
                        kit[3, bin_i] = 1.0
                        kit[6, bin_i] = 1.0
                    elif z == ZONE_CRASH_G:
                        kit[4, bin_i] = 1.0
                    elif z in TOM_ZONES:
                        kit[5, bin_i] = 1.0
            wins_data.append((b0, skel.ravel(), kit.ravel()))

        used_pairs: list[tuple[int, int]] = []
        for ia in range(len(wins_data)):
            ba, ska, kta = wins_data[ia]
            na_sk = float(np.sum(ska))
            if na_sk < 4.0:
                continue
            for ib in range(ia + 1, len(wins_data)):
                bb, skb, ktb = wins_data[ib]
                if bb < ba + win_bars:
                    continue
                if any(abs(ba - pa) < win_bars and abs(bb - pb) < win_bars for pa, pb in used_pairs):
                    continue
                inter_sk = float(np.sum(np.minimum(ska, skb)))
                union_sk = float(np.sum(np.maximum(ska, skb)))
                jacc_sk = inter_sk / max(1.0, union_sk)
                if jacc_sk >= 0.80:
                    inter_kit = float(np.sum(np.minimum(kta, ktb)))
                    union_kit = float(np.sum(np.maximum(kta, ktb)))
                    jacc_kit = inter_kit / max(1.0, union_kit)
                    used_pairs.append((ba, bb))
                    pair_sims.append(jacc_kit * 100.0)

    if pair_sims:
        groove_consistency_score = round(float(np.clip(np.mean(pair_sims), 0.0, 100.0)), 2)

    # Composite Groove Coherence Score
    pen_jitter = min(28.0, cymbal_jitter_rate * 85.0)
    pen_crash = 0.0
    if crash_spam_flagged:
        pen_crash += min(25.0, max(0.0, (crashes_per_min - 14.0) * 0.7) + max(0.0, (crash_share_of_hands - 0.10) * 110.0) + rapid_crash_clusters * 0.4)
    elif rapid_crash_clusters >= 3:
        pen_crash += min(10.0, float(rapid_crash_clusters) * 1.2)
    pen_bb = min(14.0, float(len(backbeat_drop_bars)) * 2.5)
    pen_cons = (
        max(0.0, (92.0 - groove_consistency_score) * 0.35)
        if groove_consistency_score is not None
        else 0.0
    )
    groove_coherence_score = float(np.clip(100.0 - pen_jitter - pen_crash - pen_bb - pen_cons, 35.0, 100.0))

    friction_candidates: list[tuple[float, str]] = []
    hotspot_bars: list[tuple[float, int, int]] = []

    if crash_spam_flagged:
        # Locate worst 4-bar crash window
        crash_by_win: dict[int, int] = {}
        for c_o in crash_hits:
            w_i = (int(c_o["bar"]) - 1) // 4
            crash_by_win[w_i] = crash_by_win.get(w_i, 0) + 1
        top_w = max(crash_by_win.items(), key=lambda x: x[1])[0] if crash_by_win else 0
        b0 = top_w * 4 + 1
        b1 = b0 + 3
        s0 = float(parsed_midi["tick_to_sec"]((b0 - 1) * bar_ticks))
        sev_c = 8.5 + min(6.0, max(0.0, crashes_per_min - 18.0) * 0.3)
        friction_candidates.append(
            (
                sev_c,
                f"[Bar {b0}–{b1} | {_fmt_mmss(s0)} | {track_name}] Crash spam ({crash_count} crashes, {crashes_per_min:.1f}/min, {crash_share_of_hands*100.0:.1f}% of hands, {rapid_crash_clusters} rapid clusters)",
            )
        )
        hotspot_bars.append((sev_c, b0, b1))

    if cymbal_jitter_bars:
        # Group into worst 4-bar window
        jit_by_win: dict[int, int] = {}
        for jb in cymbal_jitter_bars:
            w_i = (jb - 1) // 4
            jit_by_win[w_i] = jit_by_win.get(w_i, 0) + bar_jitter_switches.get(jb, 3)
        top_jw = max(jit_by_win.items(), key=lambda x: x[1])[0]
        b0 = top_jw * 4 + 1
        b1 = b0 + 3
        s0 = float(parsed_midi["tick_to_sec"]((b0 - 1) * bar_ticks))
        sev_j = 5.5 + min(5.0, float(len(cymbal_jitter_bars)) * 0.4)
        friction_candidates.append(
            (
                sev_j,
                f"[Bar {b0}–{b1} | {_fmt_mmss(s0)} | {track_name}] Cymbal jitter (Hat/Ride flipping across {len(cymbal_jitter_bars)} bar(s))",
            )
        )
        hotspot_bars.append((sev_j, b0, b1))

    if len(backbeat_drop_bars) >= 2:
        b_bb = backbeat_drop_bars[0]
        s_bb = float(parsed_midi["tick_to_sec"]((b_bb - 1) * bar_ticks))
        sev_b = 4.5 + min(4.0, float(len(backbeat_drop_bars)) * 0.5)
        friction_candidates.append(
            (
                sev_b,
                f"[Bar {b_bb}–{b_bb + 3} | {_fmt_mmss(s_bb)} | {track_name}] 4/4 backbeat snare dropout ({len(backbeat_drop_bars)} isolated bar(s))",
            )
        )
        hotspot_bars.append((sev_b, b_bb, b_bb + 3))

    return {
        "status": "ok",
        "groove_coherence_score": round(groove_coherence_score, 2),
        "groove_consistency_score": groove_consistency_score,
        "cymbal_jitter_bars": cymbal_jitter_bars,
        "cymbal_jitter_rate": round(cymbal_jitter_rate, 4),
        "crash_count": crash_count,
        "crashes_per_min": round(crashes_per_min, 2),
        "crash_share_of_hands": round(crash_share_of_hands, 4),
        "rapid_crash_clusters": rapid_crash_clusters,
        "crash_spam_flagged": crash_spam_flagged,
        "backbeat_drop_bars": backbeat_drop_bars,
        "friction_candidates": friction_candidates,
        "hotspot_bars": hotspot_bars,
    }


def _resolve_drum_audio_path(parsed_midi: dict[str, Any], out_dir: str | None, audio_path: str | None) -> str | None:
    if audio_path and os.path.isfile(audio_path) and os.path.getsize(audio_path) > 4096:
        return audio_path
    cand_dir = out_dir or os.path.dirname(os.path.abspath(parsed_midi.get("midi_path", "") or "."))
    if cand_dir and os.path.isdir(cand_dir):
        for fn in ("drums.ogg", "drums.wav"):
            p = os.path.join(cand_dir, fn)
            if os.path.isfile(p) and os.path.getsize(p) > 4096:
                return p
    return None


def _pick_flux_peaks_sec(env: np.ndarray, hop_sec: float, t_min: float, t_max: float, min_dist_sec: float, pct: float = 88.0) -> np.ndarray:
    """Pick salient rising-edge flux peaks inside `[t_min, t_max]`."""
    if env.size < 16:
        return np.zeros(0, dtype=np.float64)
    flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
    nz = flux[flux > 1e-6]
    if nz.size < 10:
        return np.zeros(0, dtype=np.float64)
    thr = float(np.percentile(nz, pct))
    min_dist = max(1, int(round(min_dist_sec / hop_sec)))
    peaks: list[float] = []
    last_i = -min_dist
    for i in range(1, len(flux) - 1):
        if flux[i] >= thr and flux[i] >= flux[i - 1] and flux[i] > flux[i + 1]:
            if i - last_i >= min_dist:
                t_s = float(i) * hop_sec
                if t_min <= t_s <= t_max:
                    peaks.append(t_s)
                    last_i = i
    return np.asarray(peaks, dtype=np.float64)


def _match_rate_tol(query_secs: np.ndarray, ref_secs: np.ndarray, tol_sec: float = 0.045) -> float:
    """Return fraction of `query_secs` that have at least one `ref_secs` within `+-tol_sec`."""
    if query_secs.size == 0 or ref_secs.size == 0:
        return 0.0 if query_secs.size > 0 else 1.0
    q = np.sort(query_secs)
    r = np.sort(ref_secs)
    idx = np.searchsorted(r, q)
    hits = 0
    for k, i_r in enumerate(idx):
        ok = False
        if i_r < len(r) and abs(r[i_r] - q[k]) <= tol_sec:
            ok = True
        elif i_r > 0 and abs(r[i_r - 1] - q[k]) <= tol_sec:
            ok = True
        if ok:
            hits += 1
    return float(hits) / float(len(q))


def audit_drum_audio_fidelity(
    parsed_midi: dict[str, Any],
    out_dir: str | None = None,
    audio_path: str | None = None,
) -> dict[str, Any]:
    """
    Verify charted `PART DRUMS` against `drums.ogg` / `drums.wav` sub-band envelopes:
      - Kick (`35-125 Hz`), Snare (`180-2500 Hz`), Crash (`5000-10500 Hz` shimmer)
      - 4-bar Drum Phantom Grind & Missing Groove detection aligned to Track-0 MIDI bars.
    """
    pro_onsets: list[dict[str, Any]] = parsed_midi.get("pro_onsets_expert", [])
    track_name = str(parsed_midi.get("track_name", "PART DRUMS"))
    bar_ticks = max(TICKS_QUARTER, int(parsed_midi.get("ticks_per_measure", TICKS_BAR_4_4)))
    resolved_audio = _resolve_drum_audio_path(parsed_midi, out_dir, audio_path)

    if not pro_onsets or not resolved_audio:
        return {
            "status": "unavailable",
            "audio_path": resolved_audio,
            "audio_fidelity_score": None,
            "kick_precision": None,
            "kick_recall": None,
            "snare_precision": None,
            "snare_recall": None,
            "crash_acoustic_precision": None,
            "drum_phantom_grind_bars": [],
            "drum_missing_groove_bars": [],
            "friction_candidates": [],
            "hotspot_bars": [],
        }

    try:
        info = _sf.info(resolved_audio)
        sr_orig = int(info.samplerate)
        if sr_orig < 8000 or int(info.frames) < sr_orig * 2:
            return {"status": "unavailable", "audio_path": resolved_audio, "audio_fidelity_score": None, "friction_candidates": [], "hotspot_bars": []}

        step = 2 if sr_orig >= 40000 else 1
        sr_eff = sr_orig // step
        chunks: list[np.ndarray] = []
        for blk in _sf.blocks(resolved_audio, blocksize=max(8192, sr_orig * 6), dtype="float32", always_2d=True):
            if blk.size == 0:
                continue
            mono = np.mean(blk, axis=1)
            chunks.append(mono[::step] if step > 1 else mono)
        if not chunks:
            return {"status": "unavailable", "audio_path": resolved_audio, "audio_fidelity_score": None, "friction_candidates": [], "hotspot_bars": []}
        y = np.concatenate(chunks).astype(np.float64)
    except Exception:
        return {"status": "unavailable", "audio_path": resolved_audio, "audio_fidelity_score": None, "friction_candidates": [], "hotspot_bars": []}

    hop_sec = 0.005  # 5 ms frames (200 Hz)
    hop_samples = max(16, int(round(sr_eff * hop_sec)))
    eff_hop_sec = float(hop_samples) / float(sr_eff)

    n_fr = len(y) // hop_samples
    if n_fr < 40:
        return {"status": "unavailable", "audio_path": resolved_audio, "audio_fidelity_score": None, "friction_candidates": [], "hotspot_bars": []}
    env_full = np.sqrt(np.mean((y[: n_fr * hop_samples].reshape(n_fr, hop_samples)) ** 2, axis=1))
    if float(np.sqrt(np.mean(env_full ** 2))) < 0.0015:
        return {"status": "unavailable", "audio_path": resolved_audio, "audio_fidelity_score": None, "friction_candidates": [], "hotspot_bars": []}

    env_low = _bandpass_or_lowpass_rms_env(y, sr_eff, "lowpass", 125.0, hop_samples)
    env_mid = _bandpass_or_lowpass_rms_env(y, sr_eff, "bandpass", [180.0, 2500.0], hop_samples)
    env_hi = _bandpass_or_lowpass_rms_env(y, sr_eff, "bandpass", [5000.0, 10500.0], hop_samples)

    t_first = float(pro_onsets[0]["sec"])
    t_last = float(pro_onsets[-1]["sec"])
    win_half = max(1, int(round(0.045 / eff_hop_sec)))

    def _active_pct(env: np.ndarray, p: float) -> float:
        nz = env[env > 1e-5]
        return float(np.percentile(nz, p)) if nz.size > 0 else 0.0

    low_p85 = _active_pct(env_low, 85.0)
    mid_p85 = _active_pct(env_mid, 85.0)
    hi_p85 = _active_pct(env_hi, 85.0)

    def _band_hit_verified(t_sec: float, env: np.ndarray, band_p85: float, ratio: float = 0.18) -> bool:
        c = int(round(t_sec / eff_hop_sec))
        if c < 0 or c >= len(env):
            return False
        i0 = max(0, c - win_half)
        i1 = min(len(env), c + win_half + 1)
        pk = float(np.max(env[i0:i1]))
        b0 = max(0, c - int(round(0.40 / eff_hop_sec)))
        b1 = min(len(env), c + int(round(0.40 / eff_hop_sec)))
        loc_floor = float(np.percentile(env[b0:b1], 25)) if b1 > b0 else 0.0
        return pk >= max(ratio * band_p85, 1.8 * loc_floor, 0.0012)

    kick_secs = np.array([float(o["sec"]) for o in pro_onsets if o["has_kick"]], dtype=np.float64)
    snare_secs = np.array([float(o["sec"]) for o in pro_onsets if ZONE_SNARE in o["hand_zones"]], dtype=np.float64)
    crash_secs = np.array([float(o["sec"]) for o in pro_onsets if ZONE_CRASH_G in o["hand_zones"]], dtype=np.float64)

    # Kick precision & recall (enforce absolute floor even if low_p85 <= 1e-4 so silent bands score 0.0, not 1.0)
    if kick_secs.size > 0:
        k_ok = sum(
            1
            for ts in kick_secs
            if _band_hit_verified(float(ts), env_low, max(low_p85, 1e-4), ratio=0.18)
        )
        kick_prec = float(k_ok) / float(kick_secs.size)
    else:
        kick_prec = 1.0
    low_pks = _pick_flux_peaks_sec(env_low, eff_hop_sec, t_first, t_last, min_dist_sec=0.14, pct=88.0)
    kick_rec = _match_rate_tol(low_pks, kick_secs, tol_sec=0.050) if low_pks.size >= 4 else 1.0

    # Snare precision & recall
    if snare_secs.size > 0:
        s_ok = sum(
            1
            for ts in snare_secs
            if _band_hit_verified(float(ts), env_mid, max(mid_p85, 1e-4), ratio=0.18)
        )
        snare_prec = float(s_ok) / float(snare_secs.size)
    else:
        snare_prec = 1.0
    mid_pks = _pick_flux_peaks_sec(env_mid, eff_hop_sec, t_first, t_last, min_dist_sec=0.16, pct=89.0)
    # Exclude pure kick thuds where low energy dominates mid energy
    if mid_pks.size > 0:
        filt_mid: list[float] = []
        for ts in mid_pks:
            c = int(np.clip(round(float(ts) / eff_hop_sec), 0, len(env_mid) - 1))
            i0, i1 = max(0, c - 3), min(len(env_mid), c + 4)
            m_val = float(np.max(env_mid[i0:i1]))
            l_val = float(np.max(env_low[i0:i1]))
            if m_val >= 0.45 * l_val:
                filt_mid.append(float(ts))
        mid_pks = np.asarray(filt_mid, dtype=np.float64)
    snare_rec = _match_rate_tol(mid_pks, snare_secs, tol_sec=0.050) if mid_pks.size >= 4 else 1.0

    # Crash acoustic validation (high-band attack + 60..280 ms shimmer tail)
    if crash_secs.size > 0:
        eff_hi_p85 = max(hi_p85, 1e-4)
        c_ok = 0
        for ts in crash_secs:
            c = int(round(float(ts) / eff_hop_sec))
            if c < 0 or c >= len(env_hi):
                continue
            a0 = max(0, c - win_half)
            a1 = min(len(env_hi), c + win_half + 1)
            atk_hi = float(np.max(env_hi[a0:a1]))
            t0_sh = min(len(env_hi), c + int(round(0.060 / eff_hop_sec)))
            t1_sh = min(len(env_hi), c + int(round(0.280 / eff_hop_sec)))
            tail_hi = float(np.mean(env_hi[t0_sh:t1_sh])) if t1_sh > t0_sh else atk_hi * 0.5
            if atk_hi >= max(0.28 * eff_hi_p85, 0.0012) and tail_hi >= 0.25 * atk_hi:
                c_ok += 1
        crash_prec = float(c_ok) / float(crash_secs.size)
    else:
        crash_prec = 1.0

    # 4-bar Drum Phantom Grind & Missing Groove (aligned to Track-0 bars)
    tick_to_sec = parsed_midi["tick_to_sec"]
    max_bar = max(int(o["bar"]) for o in pro_onsets)
    n_wins = max(1, (max_bar + 3) // 4)
    win_rms_vals = np.zeros(n_wins, dtype=np.float64)
    win_onsets_cnt = np.zeros(n_wins, dtype=np.int32)
    win_nps_vals = np.zeros(n_wins, dtype=np.float64)

    for w_i in range(n_wins):
        t0_tk = w_i * 4 * bar_ticks
        t1_tk = (w_i + 1) * 4 * bar_ticks
        s0 = float(tick_to_sec(t0_tk))
        s1 = float(tick_to_sec(t1_tk))
        f0 = int(np.clip(round(s0 / eff_hop_sec), 0, max(0, len(env_full) - 1)))
        f1 = int(np.clip(round(s1 / eff_hop_sec), f0 + 1, len(env_full)))
        seg = env_full[f0:f1]
        win_rms_vals[w_i] = float(np.sqrt(np.mean(seg ** 2))) if seg.size > 0 else 0.0
        cnt_w = sum(1 for o in pro_onsets if (w_i * 4 + 1) <= int(o["bar"]) <= (w_i * 4 + 4))
        win_onsets_cnt[w_i] = cnt_w
        win_nps_vals[w_i] = float(cnt_w) / max(1.0, s1 - s0)

    p95_w = float(np.percentile(win_rms_vals, 95)) if win_rms_vals.size > 0 else 0.0
    thr_w = max(0.006, 0.15 * p95_w)
    act_w = win_rms_vals[win_rms_vals >= thr_w]
    med_rms = float(np.median(act_w)) if act_w.size > 0 else float(np.median(win_rms_vals))

    phantom_grind_bars: list[tuple[int, int]] = []
    missing_groove_bars: list[tuple[int, int]] = []
    friction_candidates: list[tuple[float, str]] = []
    hotspot_bars: list[tuple[float, int, int]] = []

    if med_rms > 1e-4 and n_wins >= 3:
        for w_i in range(n_wins):
            b0 = w_i * 4 + 1
            b1 = b0 + 3
            s0 = float(tick_to_sec(w_i * 4 * bar_ticks))
            if win_nps_vals[w_i] > 3.0 and (win_rms_vals[w_i] < 0.25 * med_rms or win_rms_vals[w_i] < 0.002):
                # Ignore final fade-out bar window
                if w_i < n_wins - 1:
                    phantom_grind_bars.append((b0, b1))
                    friction_candidates.append(
                        (
                            7.5,
                            f"[Bar {b0}–{b1} | {_fmt_mmss(s0)} | {track_name}] Drum Phantom Grind ({win_nps_vals[w_i]:.1f} NPS while drums.ogg RMS < 0.25x median)",
                        )
                    )
                    hotspot_bars.append((7.5, b0, b1))
            elif 1 <= w_i < n_wins - 1 and win_onsets_cnt[w_i] == 0:
                if win_rms_vals[w_i] >= 0.010 and win_rms_vals[w_i] >= 0.85 * med_rms:
                    missing_groove_bars.append((b0, b1))
                    friction_candidates.append(
                        (
                            6.5,
                            f"[Bar {b0}–{b1} | {_fmt_mmss(s0)} | {track_name}] Missing Drum Groove (drums.ogg RMS {win_rms_vals[w_i] / max(med_rms, 1e-6):.2f}x median while drums rest)",
                        )
                    )
                    hotspot_bars.append((6.5, b0, b1))

    def _f1(p: float, r: float) -> float:
        return (2.0 * p * r / (p + r)) if (p + r) > 1e-6 else 0.0

    kick_f1 = _f1(kick_prec, kick_rec)
    snare_f1 = _f1(snare_prec, snare_rec)
    pm_score = max(0.0, 1.0 - 0.15 * float(len(phantom_grind_bars) + len(missing_groove_bars)))
    audio_fidelity_score = float(
        np.clip(
            100.0 * (0.35 * kick_f1 + 0.35 * snare_f1 + 0.15 * crash_prec + 0.15 * pm_score),
            0.0,
            100.0,
        )
    )

    if crash_secs.size >= 15 and crash_prec < 0.55:
        friction_candidates.append(
            (
                7.0,
                f"[Full Song | 00:00 | {track_name}] Low Crash acoustic verification ({crash_prec*100.0:.0f}% verified across {crash_secs.size} crashes)",
            )
        )

    return {
        "status": "ok",
        "audio_path": resolved_audio,
        "audio_fidelity_score": round(audio_fidelity_score, 2),
        "kick_precision": round(kick_prec, 4),
        "kick_recall": round(kick_rec, 4),
        "kick_f1": round(kick_f1, 4),
        "snare_precision": round(snare_prec, 4),
        "snare_recall": round(snare_rec, 4),
        "snare_f1": round(snare_f1, 4),
        "crash_acoustic_precision": round(crash_prec, 4),
        "drum_phantom_grind_bars": phantom_grind_bars,
        "drum_missing_groove_bars": missing_groove_bars,
        "friction_candidates": friction_candidates,
        "hotspot_bars": hotspot_bars,
    }
