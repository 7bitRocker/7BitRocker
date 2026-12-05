"""
Golden-Chart Reference Comparator & Multi-Song Drum Playability Benchmark (`drum_qa.reference_bench`).
"""

from __future__ import annotations

import datetime
import math
import os
import re
from typing import Any

import numpy as np

from charting_rules_and_profiles import (
    PIPELINE_VERSION,
    TICKS_BAR_4_4,
    has_benchmark_prefix,
    iter_packaged_song_dirs,
)
from drum_qa.audio_fidelity import audit_drum_audio_fidelity, audit_drum_groove_coherence
from drum_qa.highway_strip import render_drum_highway_strip
from drum_qa.midi_utils import (
    ZONE_CRASH_G,
    ZONE_HAT_Y,
    ZONE_RIDE_B,
    ZONE_SNARE,
    ZONE_TOM_B,
    ZONE_TOM_G,
    ZONE_TOM_Y,
    is_stfs_con_file,
    parse_drum_midi,
)
from drum_qa.sticking_sim import simulate_drum_sticking

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GOLD_STANDARDS_DIR = os.path.join(ROOT_DIR, "reference", "drum_gold_standards")
DEFAULT_BRIDGE_GOLD_DIR = r"G:\My Drive\AutoCharter_Bridge\MVSEP_test\Drum Gold Standards"
CYMBAL_ZONES = {ZONE_HAT_Y, ZONE_RIDE_B, ZONE_CRASH_G}
TOM_ZONES = {ZONE_TOM_Y, ZONE_TOM_B, ZONE_TOM_G}


def evaluate_drum_playability_core(
    midi_path: str,
    out_dir: str | None = None,
    track_name: str = "PART DRUMS",
) -> dict[str, Any]:
    """Run MIDI parsing, Virtual Drummer sticking, groove coherence, and optional audio fidelity."""
    if not midi_path or not os.path.isfile(midi_path):
        return {
            "status": "unavailable",
            "drum_flow_score": None,
            "drum_flow_cell": "unavailable",
            "friction_candidates": [],
            "friction_points": [],
            "recommendations": [],
            "highway_strips": [],
        }

    parsed = parse_drum_midi(midi_path, track_name=track_name)
    if not parsed.get("has_drums"):
        return {
            "status": "no_drums",
            "drum_flow_score": None,
            "drum_flow_cell": "N/A (no drums)",
            "friction_candidates": [],
            "friction_points": [],
            "recommendations": [],
            "highway_strips": [],
        }

    stick = simulate_drum_sticking(parsed)
    groove = audit_drum_groove_coherence(parsed)
    eff_dir = out_dir or os.path.dirname(os.path.abspath(midi_path))
    audio = audit_drum_audio_fidelity(parsed, out_dir=eff_dir)

    s_score = float(stick["sticking_flow_score"])
    f_score = float(stick["foot_fatigue_score"])
    g_score = float(groove["groove_coherence_score"])
    a_score = audio.get("audio_fidelity_score")

    if a_score is not None:
        comp = 0.40 * s_score + 0.15 * f_score + 0.25 * g_score + 0.20 * float(a_score)
        cell = f"{comp:.1f}% (Stick: {s_score:.0f}% | Groove: {g_score:.0f}% | Audio: {float(a_score):.0f}%)"
    else:
        comp = 0.50 * s_score + 0.20 * f_score + 0.30 * g_score
        cell = f"{comp:.1f}% (Stick: {s_score:.0f}% | Groove: {g_score:.0f}%)"
    comp = round(float(np.clip(comp, 0.0, 100.0)), 2)

    all_cands = list(stick.get("friction_candidates", [])) + list(groove.get("friction_candidates", [])) + list(audio.get("friction_candidates", []))
    all_cands.sort(key=lambda x: (-float(x[0]), str(x[1])))

    # Deduplicate overlapping descriptions while preserving top severity order
    seen_desc: set[str] = set()
    dedup_cands: list[tuple[float, str]] = []
    for sev, desc in all_cands:
        key = desc.split("]", 1)[0] + "|" + desc.split(")", 1)[0][-18:]
        if key not in seen_desc:
            seen_desc.add(key)
            dedup_cands.append((sev, desc))

    recs: list[str] = []
    if stick.get("kick_burst_count", 0) >= 2 or stick.get("fatigue_hot_bars"):
        recs.append("--drums-dial 4 (ease sustained 1X kick bursts / foot fatigue)")
    if groove.get("crash_spam_flagged"):
        recs.append("--drums-dial 4 (raise cymbal/crash threshold to curb false Green Crash triggers)")
    if stick.get("unflipped_disco_bars"):
        recs.append("Enable Disco Flip ([mix 3 drums0d]) on 16th-note Hi-Hat sections")
    if stick.get("cym_tom_whip_count", 0) >= 3 or stick.get("crossover_count", 0) >= 3:
        recs.append("Review flagged drum sticking hotspots (arm crossovers / cymbal-tom whips)")

    # Build up to 2 compact ASCII highway strips around top flagged hotspots
    bar_ticks = max(480, int(parsed.get("ticks_per_measure", TICKS_BAR_4_4)))
    hotspot_windows: list[tuple[float, int, int]] = []
    for hs in stick.get("bar_hotspots", []):
        if hs["severity"] >= 4.0:
            hotspot_windows.append((float(hs["severity"]), int(hs["bar_start"]), int(hs["bar_end"])))
    hotspot_windows.extend(groove.get("hotspot_bars", []))
    hotspot_windows.extend(audio.get("hotspot_bars", []))
    hotspot_windows.sort(key=lambda x: (-x[0], x[1]))

    strips: list[dict[str, Any]] = []
    covered_ranges: list[tuple[int, int]] = []
    for sev, b0, b1 in hotspot_windows:
        if len(strips) >= 2:
            break
        # Pick the 2-bar sub-slice inside [b0..b1] that contains the most flagged onsets
        if b1 - b0 >= 2:
            c_first = sum(len(o.get("flags", [])) for o in stick["per_onset_sticking"] if b0 <= int(o["bar"]) <= b0 + 1)
            c_second = sum(len(o.get("flags", [])) for o in stick["per_onset_sticking"] if b0 + 2 <= int(o["bar"]) <= b1)
            if c_second > c_first:
                b0 = b0 + 2
        b_end_tight = min(b1, b0 + 1)
        if any(not (b_end_tight < c0 or b0 > c1) for c0, c1 in covered_ranges):
            continue
        strip_txt = render_drum_highway_strip(
            stick["per_onset_sticking"],
            ticks_per_measure=bar_ticks,
            bar_start=b0,
            bar_end=b_end_tight,
        )
        strips.append({"bar_start": b0, "bar_end": b_end_tight, "severity": round(sev, 2), "strip": strip_txt})
        covered_ranges.append((b0, b_end_tight))

    return {
        "status": "ok",
        "track_name": parsed["track_name"],
        "midi_path": midi_path,
        "ticks_per_measure": bar_ticks,
        "time_signature": f"{parsed['time_sig_num']}/{parsed['time_sig_den']}",
        "drum_flow_score": comp,
        "drum_flow_cell": cell,
        "sticking": {k: v for k, v in stick.items() if k != "per_onset_sticking"},
        "per_onset_sticking": stick["per_onset_sticking"],
        "groove": groove,
        "audio_fidelity": audio,
        "unbalanced_mix_errors": parsed.get("unbalanced_mix_errors", []),
        "friction_candidates": dedup_cands[:6],
        "friction_points": [d for _, d in dedup_cands[:5]],
        "recommendations": recs,
        "highway_strips": strips,
    }


def _build_structural_impulse_train(
    onsets: list[dict[str, Any]],
    n_bins: int,
    dt: float,
    use_structural: bool = True,
) -> np.ndarray:
    """Build weighted Kick (+2), Snare (+3), Crash (+4) impulse train for alias-free alignment."""
    hist = np.zeros(n_bins, dtype=np.float64)
    for o in onsets:
        bi = int(np.clip(round(float(o["sec"]) / dt), 0, n_bins - 1))
        if not use_structural:
            hist[bi] += 1.0
            continue
        w = 0.0
        if o.get("has_kick"):
            w += 2.0
        hz = o.get("hand_zones", ())
        if ZONE_SNARE in hz:
            w += 3.0
        if ZONE_CRASH_G in hz:
            w += 4.0
        hist[bi] += w
    return hist


def _estimate_time_offset_sec(
    ons_g: list[dict[str, Any]] | np.ndarray,
    ons_r: list[dict[str, Any]] | np.ndarray,
    max_shift_sec: float = 12.0,
) -> float:
    """
    Estimate `offset_sec` such that `gen_secs - offset_sec ~= ref_secs` via 10 ms weighted
    structural impulse cross-correlation (Kick/Snare/Crash weighted to avoid 16th-hat aliasing).
    """
    if len(ons_g) < 4 or len(ons_r) < 4:
        return 0.0
    dt = 0.010  # 10 ms bins
    if isinstance(ons_g, np.ndarray):
        g_secs = ons_g
        r_secs = np.asarray(ons_r, dtype=np.float64)
        t_max = max(float(np.max(g_secs)), float(np.max(r_secs))) + 1.0
        n_bins = max(100, int(math.ceil(t_max / dt)) + 2)
        g_hist = np.zeros(n_bins, dtype=np.float64)
        r_hist = np.zeros(n_bins, dtype=np.float64)
        for t in g_secs:
            g_hist[int(np.clip(round(float(t) / dt), 0, n_bins - 1))] += 1.0
        for t in r_secs:
            r_hist[int(np.clip(round(float(t) / dt), 0, n_bins - 1))] += 1.0
    else:
        t_max = max(max(float(o["sec"]) for o in ons_g), max(float(o["sec"]) for o in ons_r)) + 1.0
        n_bins = max(100, int(math.ceil(t_max / dt)) + 2)
        g_hist = _build_structural_impulse_train(ons_g, n_bins, dt, use_structural=True)
        r_hist = _build_structural_impulse_train(ons_r, n_bins, dt, use_structural=True)
        if np.count_nonzero(g_hist) < 4 or np.count_nonzero(r_hist) < 4:
            g_hist = _build_structural_impulse_train(ons_g, n_bins, dt, use_structural=False)
            r_hist = _build_structural_impulse_train(ons_r, n_bins, dt, use_structural=False)

    # +-20 ms triangular smoothing for robust peak alignment
    kern = np.array([0.25, 0.6, 1.0, 0.6, 0.25], dtype=np.float64)
    g_s = np.convolve(g_hist, kern, mode="same")
    r_s = np.convolve(r_hist, kern, mode="same")

    max_lag = min(n_bins - 1, int(round(max_shift_sec / dt)))
    best_lag = 0
    best_score = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            sc = float(np.dot(g_s[lag:], r_s[: n_bins - lag]))
        else:
            k = -lag
            sc = float(np.dot(g_s[: n_bins - k], r_s[k:]))
        if sc > best_score:
            best_score = sc
            best_lag = lag
    return float(best_lag) * dt


def _estimate_affine_time_alignment(
    ons_g: list[dict[str, Any]],
    ons_r: list[dict[str, Any]],
    max_shift_sec: float = 12.0,
) -> tuple[float, float]:
    """
    Estimate affine `(time_scale, offset_sec)` such that
    `time_scale * gen_sec - offset_sec ~= ref_sec`.

    Handles both constant count-in offsets (`time_scale = 1.0`) and subtle
    mastering/tape-speed drift (~0.1%-1.0%) across full songs via windowed
    structural cross-correlation and Kick/Snare greedy F1 refinement.
    """
    if len(ons_g) < 4 or len(ons_r) < 4:
        return 1.0, 0.0

    rigid_off = _estimate_time_offset_sec(ons_g, ons_r, max_shift_sec=max_shift_sec)

    g_all = np.sort(np.array([float(o["sec"]) for o in ons_g], dtype=np.float64))
    r_all = np.sort(np.array([float(o["sec"]) for o in ons_r], dtype=np.float64))
    g_k = np.sort(np.array([float(o["sec"]) for o in ons_g if o.get("has_kick")], dtype=np.float64))
    r_k = np.sort(np.array([float(o["sec"]) for o in ons_r if o.get("has_kick")], dtype=np.float64))
    g_s = np.sort(
        np.array([float(o["sec"]) for o in ons_g if ZONE_SNARE in o.get("hand_zones", ())], dtype=np.float64)
    )
    r_s = np.sort(
        np.array([float(o["sec"]) for o in ons_r if ZONE_SNARE in o.get("hand_zones", ())], dtype=np.float64)
    )

    def _ks_f1(sc: float, off: float) -> float:
        parts: list[float] = []
        if g_k.size >= 4 and r_k.size >= 4:
            parts.append(float(_greedy_f1_metrics(g_k * sc - off, r_k, tol_sec=0.055)["f1"]))
        if g_s.size >= 4 and r_s.size >= 4:
            parts.append(float(_greedy_f1_metrics(g_s * sc - off, r_s, tol_sec=0.055)["f1"]))
        if not parts:
            parts.append(float(_greedy_f1_metrics(g_all * sc - off, r_all, tol_sec=0.055)["f1"]))
        return float(sum(parts) / len(parts))

    candidates: list[tuple[float, float]] = [(1.0, rigid_off)]

    t_start = float(r_all[0])
    t_end = float(r_all[-1])
    if (t_end - t_start) >= 40.0:
        w_half = 12.5
        centers = np.linspace(t_start + w_half, t_end - w_half, 5)
        local_obs: list[tuple[float, float]] = []
        for wc_f in centers:
            wc = float(wc_f)
            r_sub = [o for o in ons_r if abs(float(o["sec"]) - wc) <= w_half]
            g_sub = [o for o in ons_g if abs(float(o["sec"]) - wc) <= (w_half + max_shift_sec)]
            if len(r_sub) < 6 or len(g_sub) < 6:
                continue
            t_base = min(float(r_sub[0]["sec"]), float(g_sub[0]["sec"]))
            r_loc = [
                {"sec": float(o["sec"]) - t_base, "has_kick": o.get("has_kick"), "hand_zones": o.get("hand_zones", ())}
                for o in r_sub
            ]
            g_loc = [
                {"sec": float(o["sec"]) - t_base, "has_kick": o.get("has_kick"), "hand_zones": o.get("hand_zones", ())}
                for o in g_sub
            ]
            lag_w = _estimate_time_offset_sec(g_loc, r_loc, max_shift_sec=max_shift_sec)
            # Local lag at generated center time wc + lag_w (where gen - lag_w ~= ref = wc)
            local_obs.append((wc + lag_w, lag_w))

        for i in range(len(local_obs)):
            ti, li = local_obs[i]
            for j in range(i + 1, len(local_obs)):
                tj, lj = local_obs[j]
                if abs(tj - ti) < 30.0:
                    continue
                slope = (lj - li) / (tj - ti)
                if -0.015 <= slope <= 0.015:
                    sc = 1.0 - slope
                    off0 = li - slope * ti
                    candidates.append((sc, off0))

    rigid_f1 = _ks_f1(1.0, rigid_off)
    best_scale, best_off = 1.0, rigid_off
    best_f1 = rigid_f1
    for sc, off in candidates[1:]:
        f1_val = _ks_f1(sc, off)
        if f1_val > best_f1:
            best_f1 = f1_val
            best_scale, best_off = sc, off

    if best_f1 <= rigid_f1 + 0.01:
        best_scale, best_off = 1.0, rigid_off

    # Fine grid refinement on (scale, offset) maximizing Kick + Snare + Overall matched hits
    best_hits = -1
    refined_scale, refined_off = best_scale, best_off
    for sc_v in best_scale + np.arange(-0.0008, 0.0009, 0.0002):
        sc = float(sc_v)
        for off_v in best_off + np.arange(-0.030, 0.035, 0.005):
            off = float(off_v)
            hits = (
                int(_greedy_f1_metrics(g_k * sc - off, r_k, tol_sec=0.045)["matched"])
                + int(_greedy_f1_metrics(g_s * sc - off, r_s, tol_sec=0.045)["matched"])
                + int(_greedy_f1_metrics(g_all * sc - off, r_all, tol_sec=0.045)["matched"])
            )
            if hits > best_hits:
                best_hits = hits
                refined_scale, refined_off = sc, off

    if abs(refined_scale - 1.0) < 0.0004:
        refined_scale = 1.0
        best_rigid_hits = -1
        for off_v in refined_off + np.arange(-0.040, 0.045, 0.005):
            off = float(off_v)
            hits = (
                int(_greedy_f1_metrics(g_k - off, r_k, tol_sec=0.045)["matched"])
                + int(_greedy_f1_metrics(g_s - off, r_s, tol_sec=0.045)["matched"])
                + int(_greedy_f1_metrics(g_all - off, r_all, tol_sec=0.045)["matched"])
            )
            if hits > best_rigid_hits:
                best_rigid_hits = hits
                refined_off = off

    return float(refined_scale), float(refined_off)


def _greedy_f1_metrics(gen_t: np.ndarray, ref_t: np.ndarray, tol_sec: float) -> dict[str, Any]:
    """1-to-1 greedy bipartite onset matching within `+-tol_sec`."""
    n_g = int(gen_t.size)
    n_r = int(ref_t.size)
    if n_g == 0 and n_r == 0:
        return {"gen": 0, "ref": 0, "matched": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    if n_g == 0 or n_r == 0:
        return {"gen": n_g, "ref": n_r, "matched": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    g = np.sort(gen_t)
    r = np.sort(ref_t)
    i = 0
    j = 0
    matched = 0
    while i < n_g and j < n_r:
        diff = float(g[i] - r[j])
        if abs(diff) <= tol_sec:
            matched += 1
            i += 1
            j += 1
        elif diff < 0.0:
            i += 1
        else:
            j += 1
    prec = float(matched) / float(n_g)
    rec = float(matched) / float(n_r)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-9 else 0.0
    return {
        "gen": n_g,
        "ref": n_r,
        "matched": matched,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def compare_drums_to_reference(
    gen_midi_path: str,
    ref_midi_path: str,
    tol_ms: float = 45.0,
) -> dict[str, Any]:
    """Compare generated `PART DRUMS` against a human-authored reference MIDI."""
    p_gen = parse_drum_midi(gen_midi_path)
    p_ref = parse_drum_midi(ref_midi_path)
    ons_g = p_gen.get("pro_onsets_expert", [])
    ons_r = p_ref.get("pro_onsets_expert", [])
    if not ons_g or not ons_r:
        return {"status": "missing_drums", "gen_midi": gen_midi_path, "ref_midi": ref_midi_path}

    time_scale, offset_sec = _estimate_affine_time_alignment(ons_g, ons_r)
    tol_sec = float(tol_ms) / 1000.0

    def _voice_arr(onsets: list[dict[str, Any]], pred, scale: float = 1.0, shift: float = 0.0) -> np.ndarray:
        return np.array([float(o["sec"]) * scale - shift for o in onsets if pred(o)], dtype=np.float64)

    voices = {
        "overall": lambda _o: True,
        "kick": lambda o: bool(o["has_kick"]),
        "snare": lambda o: ZONE_SNARE in o["hand_zones"],
        "cymbals": lambda o: any(z in CYMBAL_ZONES for z in o["hand_zones"]),
        "toms": lambda o: any(z in TOM_ZONES for z in o["hand_zones"]),
    }
    metrics = {
        v_name: _greedy_f1_metrics(
            _voice_arr(ons_g, fn, scale=time_scale, shift=offset_sec),
            _voice_arr(ons_r, fn, scale=1.0, shift=0.0),
            tol_sec=tol_sec,
        )
        for v_name, fn in voices.items()
    }

    gen_flow = evaluate_drum_playability_core(gen_midi_path)
    ref_flow = evaluate_drum_playability_core(ref_midi_path)

    return {
        "status": "ok",
        "gen_midi": gen_midi_path,
        "ref_midi": ref_midi_path,
        "estimated_offset_sec": round(offset_sec, 3),
        "estimated_time_scale": round(time_scale, 5),
        "tol_ms": float(tol_ms),
        "metrics": metrics,
        "gen_drum_flow_score": gen_flow.get("drum_flow_score"),
        "ref_drum_flow_score": ref_flow.get("drum_flow_score"),
        "gen_crashes": gen_flow.get("groove", {}).get("crash_count", 0),
        "ref_crashes": ref_flow.get("groove", {}).get("crash_count", 0),
    }


def _normalize_gold_tokens(name: str) -> list[str]:
    """Extract normalized alphanumeric title tokens ignoring benchmark prefixes and parenthetical tags."""
    s = re.sub(r"^B\d+(?:\.\d+)?\s+\d+\s*-\s*", "", str(name or "").strip())
    s = re.sub(r"\s*\([^\)]*\)\s*", " ", s)
    s = re.sub(r"\s*\[[^\]]*\]\s*", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return [tok for tok in s.split() if tok]


def discover_drum_gold_standards(extra_dirs: list[str] | None = None) -> list[tuple[str, str]]:
    """
    Discover trusted drum gold-standard charts (`.mid`, folders with `notes.mid`, or Xbox 360
    STFS `CON`/`LIVE`/`PIRS` packages) across:
      1. `reference/drum_gold_standards/` (local cached `.mid`s)
      2. `AUTOCHARTER_DRUM_GOLD_DIR` env var
      3. `G:\\My Drive\\AutoCharter_Bridge\\MVSEP_test\\Drum Gold Standards` (if mounted)
      4. `extra_dirs`
    Deduplicates by normalized title stem, preferring local `.mid` caches over remote CONs.
    """
    cand_dirs: list[str] = [DEFAULT_GOLD_STANDARDS_DIR]
    env_dir = str(os.environ.get("AUTOCHARTER_DRUM_GOLD_DIR", "") or "").strip()
    if env_dir:
        cand_dirs.append(env_dir)
    if os.path.isdir(DEFAULT_BRIDGE_GOLD_DIR):
        cand_dirs.append(DEFAULT_BRIDGE_GOLD_DIR)
    for ed in (extra_dirs or []):
        if ed:
            cand_dirs.append(str(ed))

    seen_keys: set[str] = set()
    found: list[tuple[str, str]] = []
    for d in cand_dirs:
        if not d or not os.path.isdir(d):
            continue
        entries = sorted(os.listdir(d))
        # Prefer .mid files before CON files or subdirectories inside the same folder
        entries.sort(key=lambda fn: (0 if fn.lower().endswith(".mid") else 1, fn.lower()))
        for fn in entries:
            fp = os.path.join(d, fn)
            if os.path.isdir(fp):
                mid_sub = os.path.join(fp, "notes.mid")
                if not os.path.isfile(mid_sub):
                    continue
                target_p = mid_sub
                label = fn
            elif os.path.isfile(fp):
                if fn.lower().endswith(".mid"):
                    target_p = fp
                    label = os.path.splitext(fn)[0]
                elif is_stfs_con_file(fp):
                    target_p = fp
                    label = fn
                else:
                    continue
            else:
                continue
            key = " ".join(_normalize_gold_tokens(label))
            if key and key not in seen_keys:
                seen_keys.add(key)
                found.append((label, target_p))
    return found


def _match_gold_standard_for_song(
    song_clean: str,
    gold_standards: list[tuple[str, str]],
) -> str | None:
    """Return matching gold-standard path when all song title tokens appear in a reference entry."""
    song_toks = _normalize_gold_tokens(song_clean)
    if not song_toks:
        return None
    song_set = set(song_toks)
    for label, ref_path in gold_standards:
        ref_toks = set(_normalize_gold_tokens(label))
        if song_set <= ref_toks:
            return ref_path
        # Also handle 'Artist - Song Title' where song_toks is a strict contiguous/subset match >= 2 tokens
        if len(song_toks) == 1 and song_toks[0] in ref_toks and len(song_toks[0]) >= 5:
            return ref_path
    return None


def _display_ref_path(ref_path: str) -> str:
    try:
        rel = os.path.relpath(ref_path, ROOT_DIR)
        return rel if not rel.startswith("..") else ref_path
    except ValueError:
        return ref_path


def run_drum_benchmark_suite(
    output_root: str | None = None,
    version_tag: str = PIPELINE_VERSION,
    benchmark_only: bool = True,
    out_md_path: str | None = None,
    reference_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Scan packaged song folders in `output_root`, run `evaluate_drum_playability_core()` across
    all drum-active songs, run golden-chart reference comparisons, and write
    `benchmarks/DRUM_PLAYABILITY_REPORT.md`.
    """
    eff_root = output_root or os.path.join(ROOT_DIR, "Output")
    eff_md = out_md_path or os.path.join(ROOT_DIR, "benchmarks", "DRUM_PLAYABILITY_REPORT.md")
    os.makedirs(os.path.dirname(os.path.abspath(eff_md)), exist_ok=True)

    refs = dict(reference_map or {})
    gold_standards = discover_drum_gold_standards()

    cand_dirs: list[str] = []
    seen_entries: set[str] = set()
    if os.path.isdir(eff_root):
        for entry, full_d in iter_packaged_song_dirs(eff_root):
            mid_p = os.path.join(full_d, "notes.mid")
            if not os.path.isfile(mid_p):
                continue
            if benchmark_only and not has_benchmark_prefix(entry):
                continue
            if version_tag and f"({version_tag})" not in entry:
                continue
            if entry not in seen_entries:
                seen_entries.add(entry)
                cand_dirs.append(full_d)

    rows: list[dict[str, Any]] = []
    ref_comparisons: list[dict[str, Any]] = []

    for pkg_d in cand_dirs:
        mid_p = os.path.join(pkg_d, "notes.mid")
        rep = evaluate_drum_playability_core(mid_p, out_dir=pkg_d)
        if rep.get("status") != "ok":
            continue
        folder_name = os.path.basename(pkg_d)
        song_clean = re.sub(r"\s*\(v\d+\.\d+\.\d+[^\)]*\)\s*$", "", folder_name).strip()
        stk = rep["sticking"]
        grv = rep["groove"]
        aud = rep["audio_fidelity"]
        onsets_ex = rep["per_onset_sticking"]
        bpm_med = float(np.median([float(o["bpm"]) for o in onsets_ex])) if onsets_ex else 120.0
        gems_cnt = sum((1 if o["has_kick"] else 0) + len(o["hand_zones"]) for o in onsets_ex)
        rows.append(
            {
                "song": song_clean,
                "folder": folder_name,
                "bpm": round(bpm_med, 1),
                "gems": gems_cnt,
                "drum_flow_score": float(rep["drum_flow_score"]),
                "stick_score": float(stk["sticking_flow_score"]),
                "foot_score": float(stk["foot_fatigue_score"]),
                "groove_score": float(grv["groove_coherence_score"]),
                "audio_score": aud.get("audio_fidelity_score"),
                "crashes": int(grv["crash_count"]),
                "crashes_per_min": float(grv["crashes_per_min"]),
                "crash_spam": bool(grv["crash_spam_flagged"]),
                "jitter_bars": len(grv["cymbal_jitter_bars"]),
                "crossovers": int(stk["crossover_count"]),
                "whips": int(stk["cym_tom_whip_count"]),
                "teleports": int(stk["teleport_count"]),
                "kick_bursts": int(stk["kick_burst_count"]),
                "top_friction": rep["friction_points"][0] if rep["friction_points"] else "None (Clean)",
                "highway_strips": rep.get("highway_strips", []),
            }
        )
        low_song = song_clean.lower()
        matched_ref: str | None = None
        for ref_key, ref_mid in refs.items():
            if ref_key.lower() in low_song and os.path.exists(ref_mid):
                matched_ref = ref_mid
                break
        if matched_ref is None:
            matched_ref = _match_gold_standard_for_song(song_clean, gold_standards)
        if matched_ref is not None:
            cmp_res = compare_drums_to_reference(mid_p, matched_ref)
            cmp_res["song"] = song_clean
            ref_comparisons.append(cmp_res)

    rows.sort(key=lambda r: (r["drum_flow_score"], r["song"]))

    n_songs = len(rows)
    mean_flow = float(np.mean([r["drum_flow_score"] for r in rows])) if rows else 0.0
    mean_stick = float(np.mean([r["stick_score"] for r in rows])) if rows else 0.0
    mean_groove = float(np.mean([r["groove_score"] for r in rows])) if rows else 0.0
    aud_vals = [float(r["audio_score"]) for r in rows if r["audio_score"] is not None]
    mean_audio = float(np.mean(aud_vals)) if aud_vals else None
    tot_xovr = sum(r["crossovers"] for r in rows)
    tot_whips = sum(r["whips"] for r in rows)
    tot_tele = sum(r["teleports"] for r in rows)
    crash_spam_songs = sum(1 for r in rows if r["crash_spam"])

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    aud_banner = f"{mean_audio:.1f}%" if mean_audio is not None else "N/A"
    lines = [
        f"# 7-Bit Rocker (`{version_tag}`) — Automated Drum Playability & Audio-Fidelity Report",
        "",
        f"Generated on `{now_str}` across `{n_songs}` drum-active song(s) in `{eff_root}`.",
        "",
        f"> **Drum Library Health Banner:** **Songs Audited:** `{n_songs}` | **Mean Drum Flow %:** `{mean_flow:.1f}%` | **Mean Sticking:** `{mean_stick:.1f}%` | **Mean Groove:** `{mean_groove:.1f}%` | **Mean Audio Fidelity:** `{aud_banner}` | **Crossovers / Whips / Teleports:** `{tot_xovr} / {tot_whips} / {tot_tele}` | **Crash-Spam Flagged:** `{crash_spam_songs}`",
        "",
        "## 1. Songs Ranked by Drum Playability Priority (Lowest `Drum Flow %` First)",
        "",
        "| Rank | Song | BPM | Exp Gems | Drum Flow % | Stick / Foot / Groove / Audio | Crashes (/min) | Jitter Bars | Xovr/Whip/Tele | Top Drum Friction |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for idx, r in enumerate(rows, start=1):
        aud_s = f"{r['audio_score']:.0f}%" if r["audio_score"] is not None else "N/A"
        bd = f"{r['stick_score']:.0f}% / {r['foot_score']:.0f}% / {r['groove_score']:.0f}% / {aud_s}"
        cr_s = f"{r['crashes']} ({r['crashes_per_min']:.1f}/m)" + (" !" if r["crash_spam"] else "")
        xwt = f"{r['crossovers']} / {r['whips']} / {r['teleports']}"
        lines.append(
            f"| {idx} | **{r['song']}** | `{r['bpm']}` | `{r['gems']}` | **`{r['drum_flow_score']:.1f}%`** | `{bd}` | `{cr_s}` | `{r['jitter_bars']}` | `{xwt}` | {r['top_friction']} |"
        )

    if ref_comparisons:
        lines.extend(["", "## 2. Golden-Chart Reference Comparison", ""])
        for rc in ref_comparisons:
            if rc.get("status") != "ok":
                continue
            m = rc["metrics"]
            lines.append(
                f"### `{rc['song']}` vs `{_display_ref_path(rc['ref_midi'])}`"
            )
            scale_v = float(rc.get("estimated_time_scale", 1.0) or 1.0)
            scale_tag = f", speed `{scale_v:.4f}x`" if abs(scale_v - 1.0) >= 0.0005 else ""
            lines.append(
                f"- **Auto-Aligned Offset:** `{rc['estimated_offset_sec']:+.3f}s`{scale_tag} (tolerance `+-{rc['tol_ms']:.0f} ms`) | **Drum Flow %:** Gen `{rc['gen_drum_flow_score']}%` vs Ref `{rc['ref_drum_flow_score']}%` | **Crashes:** Gen `{rc['gen_crashes']}` vs Ref `{rc['ref_crashes']}`"
            )
            lines.append("")
            lines.append("| Voice | Gen Hits | Ref Hits | Matched | Precision | Recall | F1 |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for vn in ("overall", "kick", "snare", "cymbals", "toms"):
                vm = m[vn]
                lines.append(
                    f"| **{vn.capitalize()}** | `{vm['gen']}` | `{vm['ref']}` | `{vm['matched']}` | `{vm['precision']*100:.1f}%` | `{vm['recall']*100:.1f}%` | `{vm['f1']*100:.1f}%` |"
                )

    # Embed Top 3 Worst Hotspot ASCII Drum Highway Strips
    strip_blocks: list[tuple[float, str, dict[str, Any]]] = []
    for r in rows:
        for hs in r.get("highway_strips", []):
            strip_blocks.append((float(hs["severity"]), r["song"], hs))
    strip_blocks.sort(key=lambda x: (-x[0], x[1]))

    if strip_blocks:
        lines.extend(["", "## 3. Top Flagged Drum Highway & Sticking Strips", ""])
        for sev, s_name, hs in strip_blocks[:3]:
            lines.append(f"### `{s_name}` — Bars {hs['bar_start']}–{hs['bar_end']} (severity `{sev:.1f}`)")
            lines.append("```text")
            lines.append(hs["strip"])
            lines.append("```")
            lines.append("")

    content = "\n".join(lines).rstrip() + "\n"
    with open(eff_md, "w", encoding="utf-8", newline="\n") as f_out:
        f_out.write(content)

    return {
        "report_path": eff_md,
        "songs_audited": n_songs,
        "mean_drum_flow_pct": round(mean_flow, 2),
        "mean_sticking_pct": round(mean_stick, 2),
        "mean_groove_pct": round(mean_groove, 2),
        "mean_audio_pct": round(mean_audio, 2) if mean_audio is not None else None,
        "crash_spam_songs": crash_spam_songs,
        "rows": rows,
        "reference_comparisons": ref_comparisons,
    }
