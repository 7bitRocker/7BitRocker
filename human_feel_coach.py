"""
Stage 3.5 / 4.5 -- Human-Feel Coach & Closed-Loop Auto-Polish (`v5.6.3`).

Provides:
  1. `lock_repeating_riffs`: Pre-reducer 4-bar phrase Riff-Locking that snaps drifted
     lane assignments on repeating musical sections to the lowest-strain canonical template
     while strictly enforcing `EXPERT_CHARTING_RULES` and `is_legal_5lane_chord()`.
  2. `smooth_biomechanical_micro_stutters`: Pre-reducer biomechanical smoothing that removes
     isolated single-pad drum micro-stutters (`65..110 ms` double strikes on Snare 97 /
     Pro Toms 110-112), resolves `< 115 ms` single-hand Floor-Tom <-> Hi-Hat crossovers,
     re-anchors `< 135 ms` `[0] <-> [4]` guitar/bass anchor whiplash, and folds isolated
     `>= 140 BPM` 5-lane keys Orange pinky twitches while protecting `MIDI 120-124`, `126`, `127`.
  3. `calibrate_instrument_dial_closed_loop`: Closed-loop `--auto-dial` calibration (`4..7`)
     detecting Phantom Grind, Missing Hooks, and Expert Bass Blandness against stem RMS envelopes.
  4. `evaluate_human_feel_and_triage`: Audited MIDI + stem perceptual evaluator producing
     `human_flow_score`, `riff_consistency_score`, `human_flow_cell`, `riff_lock_cell`,
     top bar-range `friction_points`, and concrete `--<inst>-dial` recommendations.
  5. `write_charter_notes_md`: Persists `.polish_summary.json` and writes per-song
     `CHARTER_NOTES.md` inside `Output/<song> (v5.6.0)/`.

Strictly acyclic leaf/utility module: imports ONLY from `charting_rules_and_profiles` plus
Python stdlib, `numpy`, `scipy`, `librosa`, `soundfile`, and `mido`.
"""

from __future__ import annotations

import argparse
import bisect
import copy
import datetime
import json
import os
import re
import threading
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable

import mido
import numpy as np
import soundfile as _sf

if not hasattr(_sf, "SoundFileRuntimeError"):
    _sf.SoundFileRuntimeError = getattr(_sf, "LibsndfileError", RuntimeError)  # type: ignore[attr-defined]
import librosa

from charting_rules_and_profiles import (
    DEFAULT_INSTRUMENT_DIAL,
    DEFAULT_VELOCITY,
    EXPERT_CHARTING_RULES,
    PIPELINE_VERSION,
    PRO_KEYS_VALID_WHITE_KEY_SHIFTS,
    TICKS_16TH,
    TICKS_32ND,
    TICKS_64TH,
    TICKS_8TH,
    TICKS_BAR_4_4,
    TICKS_HALF,
    TICKS_QUARTER,
    TPQN,
    clamp_instrument_dial,
    is_legal_5lane_chord,
    iter_packaged_song_dirs,
)
from drum_qa import evaluate_drum_playability
from fret_keys_qa import evaluate_fret_and_keys_playability, evaluate_triad_candidate

WINDOW_4BAR_TICKS: int = 4 * TICKS_BAR_4_4  # 7680 ticks at 480 TPQN
MIN_RIFF_ONSETS: int = 8
MIN_2BAR_RIFF_ONSETS: int = max(4, MIN_RIFF_ONSETS - 2)
RHYTHM_JACCARD_MIN: float = 0.88
PITCH_COSINE_MIN: float = 0.92
LANE_SIM_DRIFT_MIN: float = 0.60
LANE_SIM_DRIFT_MAX: float = 0.90
CHROMA_SIM_4BAR_MIN: float = 0.82
CHROMA_SIM_2BAR_MIN: float = 0.85
CHROMA_DRIFT_LSIM_MIN: float = 0.35
PITCH_DRIFT_LSIM_MIN: float = 0.45
RIFF_LOCK_EXACT_MAX: float = 0.95


def _normalize_instrument_key(instrument: str) -> tuple[str, str]:
    """Return `(rule_key, track_name)` for `instrument`."""
    raw = str(instrument or "GUITAR").strip().upper()
    if "BASS" in raw:
        return "BASS", "PART BASS"
    if "DRUM" in raw:
        return "DRUMS", ("PART DRUMS_2X" if "2X" in raw else "PART DRUMS")
    if "REAL_KEYS" in raw or "PRO_KEYS" in raw:
        return "PRO_KEYS_25", "PART REAL_KEYS_X"
    if "KEY" in raw:
        return "KEYS_5LANE", "PART KEYS"
    return "GUITAR", "PART GUITAR"


def _make_tick_to_bpm_callable(tempo_map_or_bpm: Any, default_bpm: float = 120.0) -> Callable[[int], float]:
    """Normalize a float BPM, callable `tick_to_bpm(tick)`, or `(tick, bpm)` list into a callable."""
    if callable(tempo_map_or_bpm):
        def _wrapped(t: int) -> float:
            try:
                val = float(tempo_map_or_bpm(int(t)))
                return float(np.clip(val, 40.0, 300.0))
            except Exception:
                return float(default_bpm)
        return _wrapped

    if isinstance(tempo_map_or_bpm, (int, float, np.floating, np.integer)):
        fixed = float(np.clip(float(tempo_map_or_bpm), 40.0, 300.0))
        return lambda _t: fixed

    if isinstance(tempo_map_or_bpm, (list, tuple)) and len(tempo_map_or_bpm) > 0:
        first_el = tempo_map_or_bpm[0]
        if isinstance(first_el, (list, tuple)) and len(first_el) >= 2:
            pts = sorted((int(x[0]), float(np.clip(float(x[1]), 40.0, 300.0))) for x in tempo_map_or_bpm)

            def _from_pts(t: int) -> float:
                cur_b = pts[0][1]
                for tk_p, bpm_p in pts:
                    if tk_p <= int(t):
                        cur_b = bpm_p
                    else:
                        break
                return cur_b

            return _from_pts

    return lambda _t: float(default_bpm)


def _ticks_to_ms(t1: int, t2: int, bpm_fn: Callable[[int], float], ev_bpm: float | None = None) -> float:
    """Convert tick delta `abs(t2 - t1)` into milliseconds using local BPM."""
    dt_ticks = abs(int(t2) - int(t1))
    bpm = float(ev_bpm) if (ev_bpm is not None and float(ev_bpm) > 0) else float(bpm_fn(int(min(t1, t2))))
    bpm = float(np.clip(bpm, 40.0, 300.0))
    return (float(dt_ticks) / float(TPQN)) * (60000.0 / bpm)


_AUDIO_CACHE_LOCK = threading.RLock()
_AUDIO_CACHE_TLS = threading.local()
_AUDIO_CACHE_ACTIVE_THREADS = 0
_AUDIO_CACHE_MAX_BYTES = 1024 * 1024 * 1024
_SHARED_NATIVE_MAX_BYTES = 768 * 1024 * 1024
_SHARED_NATIVE_STORE: OrderedDict[tuple, tuple[np.ndarray, int]] = OrderedDict()
_SHARED_NATIVE_BYTES = 0
_AUDIO_CACHE_PREV_LOAD: Callable[..., Any] | None = None


def _get_tls_audio_cache() -> dict[str, Any]:
    state = getattr(_AUDIO_CACHE_TLS, "state", None)
    if state is None:
        state = {
            "depth": 0,
            "store": OrderedDict(),
            "aux": OrderedDict(),
            "bytes": 0,
            "stats": {"hits": 0, "misses": 0, "aux_hits": 0, "aux_misses": 0},
        }
        _AUDIO_CACHE_TLS.state = state
    return state


def _copy_aux_value(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.copy()
    if isinstance(val, tuple):
        return tuple(_copy_aux_value(x) for x in val)
    if isinstance(val, list):
        return [_copy_aux_value(x) for x in val]
    if isinstance(val, dict):
        return {k: _copy_aux_value(v) for k, v in val.items()}
    return copy.deepcopy(val)


def _store_shared_native_waveform(native_key: tuple, y_nat: np.ndarray, sr_nat: int) -> None:
    global _SHARED_NATIVE_BYTES
    if not isinstance(y_nat, np.ndarray):
        return
    nbytes = int(y_nat.nbytes)
    if nbytes > (_SHARED_NATIVE_MAX_BYTES // 2):
        return
    with _AUDIO_CACHE_LOCK:
        if _AUDIO_CACHE_ACTIVE_THREADS <= 0:
            return
        if native_key in _SHARED_NATIVE_STORE:
            old_arr, _ = _SHARED_NATIVE_STORE.pop(native_key)
            _SHARED_NATIVE_BYTES -= int(old_arr.nbytes)
        _SHARED_NATIVE_STORE[native_key] = (y_nat.copy(), int(sr_nat))
        _SHARED_NATIVE_BYTES += nbytes
        while _SHARED_NATIVE_BYTES > _SHARED_NATIVE_MAX_BYTES and _SHARED_NATIVE_STORE:
            _, (ev_arr, _) = _SHARED_NATIVE_STORE.popitem(last=False)
            _SHARED_NATIVE_BYTES -= int(ev_arr.nbytes)


def _get_shared_native_waveform(native_key: tuple) -> tuple[np.ndarray, int] | None:
    with _AUDIO_CACHE_LOCK:
        if _AUDIO_CACHE_ACTIVE_THREADS <= 0:
            return None
        hit = _SHARED_NATIVE_STORE.get(native_key)
        if hit is None:
            return None
        _SHARED_NATIVE_STORE.move_to_end(native_key)
        return hit[0], int(hit[1])


def _cached_librosa_load(
    path,
    *,
    sr=22050,
    mono=True,
    offset=0.0,
    duration=None,
    dtype=np.float32,
    res_type="soxr_hq",
):
    """Stat-validated, thread-local, mutation-safe per-song cache wrapper around `librosa.load`."""
    orig_load = _AUDIO_CACHE_PREV_LOAD
    if orig_load is None:
        return librosa.load(
            path, sr=sr, mono=mono, offset=offset, duration=duration, dtype=dtype, res_type=res_type
        )
    tls = _get_tls_audio_cache()
    if tls["depth"] <= 0:
        return orig_load(
            path, sr=sr, mono=mono, offset=offset, duration=duration, dtype=dtype, res_type=res_type
        )
    if not isinstance(path, (str, os.PathLike)):
        return orig_load(
            path, sr=sr, mono=mono, offset=offset, duration=duration, dtype=dtype, res_type=res_type
        )
    fspath = os.fspath(path)
    try:
        st = os.stat(fspath)
        if not os.path.isfile(fspath):
            return orig_load(
                path, sr=sr, mono=mono, offset=offset, duration=duration, dtype=dtype, res_type=res_type
            )
    except OSError:
        return orig_load(
            path, sr=sr, mono=mono, offset=offset, duration=duration, dtype=dtype, res_type=res_type
        )

    norm_abs = os.path.normcase(os.path.abspath(fspath))
    dtype_str = np.dtype(dtype).str
    cache_key = (
        norm_abs,
        int(st.st_mtime_ns),
        int(st.st_size),
        sr,
        bool(mono),
        float(offset),
        None if duration is None else float(duration),
        dtype_str,
        str(res_type),
    )
    store: OrderedDict[tuple, tuple[np.ndarray, int]] = tls["store"]
    hit = store.get(cache_key)
    if hit is not None:
        store.move_to_end(cache_key)
        tls["stats"]["hits"] += 1
        return hit[0].copy(), int(hit[1])

    y_out: np.ndarray | None = None
    sr_out: int | float = 0
    if float(offset) == 0.0 and duration is None:
        native_key = (norm_abs, int(st.st_mtime_ns), int(st.st_size), dtype_str)
        nat_hit = _get_shared_native_waveform(native_key)
        if nat_hit is not None:
            tls["stats"]["hits"] += 1
            y_nat_ref, sr_nat = nat_hit
        else:
            tls["stats"]["misses"] += 1
            try:
                y_loaded_nat, sr_loaded_nat = orig_load(
                    path,
                    sr=None,
                    mono=False,
                    offset=0.0,
                    duration=None,
                    dtype=dtype,
                    res_type=res_type,
                )
                if isinstance(y_loaded_nat, np.ndarray) and sr_loaded_nat:
                    _store_shared_native_waveform(native_key, y_loaded_nat, int(sr_loaded_nat))
                    y_nat_ref, sr_nat = y_loaded_nat, int(sr_loaded_nat)
                else:
                    y_nat_ref, sr_nat = None, 0
            except TypeError:
                y_nat_ref, sr_nat = None, 0

        if y_nat_ref is not None and sr_nat > 0:
            y_work = librosa.to_mono(y_nat_ref) if mono else y_nat_ref
            if sr is not None:
                y_res = librosa.resample(y_work, orig_sr=sr_nat, target_sr=sr, res_type=res_type)
                sr_out = sr
            else:
                y_res = y_work
                sr_out = sr_nat
            y_out = y_res.copy() if (y_res is y_nat_ref or y_res is y_work) else y_res
        else:
            y_out, sr_out = orig_load(
                path, sr=sr, mono=mono, offset=offset, duration=duration, dtype=dtype, res_type=res_type
            )
    else:
        tls["stats"]["misses"] += 1
        y_out, sr_out = orig_load(
            path, sr=sr, mono=mono, offset=offset, duration=duration, dtype=dtype, res_type=res_type
        )

    if isinstance(y_out, np.ndarray):
        nbytes = int(y_out.nbytes)
        if nbytes <= (_AUDIO_CACHE_MAX_BYTES // 2) and tls["depth"] > 0:
            if cache_key in store:
                old_arr, _ = store.pop(cache_key)
                tls["bytes"] -= int(old_arr.nbytes)
            store[cache_key] = (y_out.copy(), int(sr_out))
            tls["bytes"] += nbytes
            while tls["bytes"] > _AUDIO_CACHE_MAX_BYTES and store:
                _, (ev_arr, _) = store.popitem(last=False)
                tls["bytes"] -= int(ev_arr.nbytes)
    return y_out, sr_out


def load_cached_audio_2d(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    """
    Return `(y_2d, sr)` matching `soundfile.read(path, dtype='float32', always_2d=True)` bit-for-bit,
    reusing the active `song_audio_cache_scope()` native waveform store to avoid duplicate disk reads.
    """
    import soundfile as sf

    tls = _get_tls_audio_cache()
    if tls["depth"] > 0 and isinstance(path, (str, os.PathLike)):
        fspath = os.fspath(path)
        try:
            st = os.stat(fspath)
            if os.path.isfile(fspath):
                norm_abs = os.path.normcase(os.path.abspath(fspath))
                dtype_str = np.dtype(np.float32).str
                native_key = (norm_abs, int(st.st_mtime_ns), int(st.st_size), dtype_str)
                nat_hit = _get_shared_native_waveform(native_key)
                if nat_hit is not None:
                    tls["stats"]["hits"] += 1
                    y_nat, sr_nat = nat_hit
                    y_2d = (y_nat.T if y_nat.ndim == 2 else y_nat[:, None]).copy()
                    return y_2d, int(sr_nat)
                y_nat_new, sr_nat_new = librosa.load(fspath, sr=None, mono=False, dtype=np.float32)
                y_2d_new = (y_nat_new.T if y_nat_new.ndim == 2 else y_nat_new[:, None]).copy()
                return y_2d_new, int(sr_nat_new)
        except Exception:
            pass
    y_sf, sr_sf = sf.read(os.fspath(path), dtype="float32", always_2d=True)
    return y_sf, int(sr_sf)


def get_audio_cache_aux(key: tuple) -> tuple[bool, Any]:
    """Fetch a defensive copy of a per-song cached derived envelope/feature when inside `song_audio_cache_scope()`."""
    tls = _get_tls_audio_cache()
    if tls["depth"] <= 0:
        return False, None
    aux: OrderedDict[tuple, Any] = tls["aux"]
    if key in aux:
        aux.move_to_end(key)
        tls["stats"]["aux_hits"] += 1
        return True, _copy_aux_value(aux[key])
    tls["stats"]["aux_misses"] += 1
    return False, None


def set_audio_cache_aux(key: tuple, value: Any) -> None:
    """Store a per-song derived envelope/feature while `song_audio_cache_scope()` is active."""
    tls = _get_tls_audio_cache()
    if tls["depth"] <= 0:
        return
    aux: OrderedDict[tuple, Any] = tls["aux"]
    aux[key] = _copy_aux_value(value)
    aux.move_to_end(key)
    while len(aux) > 64:
        aux.popitem(last=False)


def get_audio_cache_stats() -> dict[str, int | bool]:
    """Return current thread's per-song audio cache hit/miss counters and memory footprint."""
    tls = _get_tls_audio_cache()
    return {
        "active": tls["depth"] > 0,
        "depth": tls["depth"],
        "entries": len(tls["store"]),
        "aux_entries": len(tls["aux"]),
        "bytes": tls["bytes"],
        "hits": tls["stats"]["hits"],
        "misses": tls["stats"]["misses"],
        "aux_hits": tls["stats"]["aux_hits"],
        "aux_misses": tls["stats"]["aux_misses"],
    }


@contextmanager
def song_audio_cache_scope():
    """
    Re-entrant, thread-isolated per-song cache scope for `librosa.load()` and derived audio
    envelopes. Guarantees bounded memory and automatic cleanup when the outermost song finishes.
    """
    global _AUDIO_CACHE_ACTIVE_THREADS, _AUDIO_CACHE_PREV_LOAD, _SHARED_NATIVE_BYTES
    tls = _get_tls_audio_cache()
    entering_outermost = tls["depth"] == 0
    if entering_outermost:
        tls["store"].clear()
        tls["aux"].clear()
        tls["bytes"] = 0
        tls["stats"] = {"hits": 0, "misses": 0, "aux_hits": 0, "aux_misses": 0}
        with _AUDIO_CACHE_LOCK:
            if _AUDIO_CACHE_ACTIVE_THREADS == 0:
                _SHARED_NATIVE_STORE.clear()
                _SHARED_NATIVE_BYTES = 0
                _AUDIO_CACHE_PREV_LOAD = librosa.load
                librosa.load = _cached_librosa_load
            _AUDIO_CACHE_ACTIVE_THREADS += 1
    tls["depth"] += 1
    try:
        yield
    finally:
        tls["depth"] = max(0, tls["depth"] - 1)
        if tls["depth"] == 0:
            tls["store"].clear()
            tls["aux"].clear()
            tls["bytes"] = 0
            with _AUDIO_CACHE_LOCK:
                _AUDIO_CACHE_ACTIVE_THREADS = max(0, _AUDIO_CACHE_ACTIVE_THREADS - 1)
                if _AUDIO_CACHE_ACTIVE_THREADS == 0:
                    _SHARED_NATIVE_STORE.clear()
                    _SHARED_NATIVE_BYTES = 0
                    if _AUDIO_CACHE_PREV_LOAD is not None:
                        librosa.load = _AUDIO_CACHE_PREV_LOAD
                        _AUDIO_CACHE_PREV_LOAD = None


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity in `[0.0, 1.0]` between two 1D vectors."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0 if np.allclose(a, b) else 0.0
    sim = float(np.dot(a, b) / (na * nb))
    return float(np.clip(sim, -1.0, 1.0))


def _extract_5lane_onset_slices(events: list[Any]) -> tuple[str, list[dict[str, Any]]]:
    """
    Normalize `events` into onset slices `[{'tick': int, 'lanes': list[int], 'pitches': list[int], 'refs': list}]`.
    Supports:
      - `'dict_lanes'`: `list[dict]` where each dict has `'tick'` and `'lanes'`
      - `'key_event'`: `list[KeyEvent]` with `.tick_start` and `.lanes_5`
      - `'note_event'`: `list[NoteEvent]` (or dicts with `'pitch'` / `.n` in `96..100`)
    """
    if not events:
        return "dict_lanes", []

    first = events[0]
    if isinstance(first, dict) and "lanes" in first:
        slices: list[dict[str, Any]] = []
        for idx, ev in enumerate(events):
            t_val = int(ev.get("tick", ev.get("t", 0)))
            lanes = sorted({int(l) for l in ev.get("lanes", []) if 0 <= int(l) <= 4})
            if not lanes:
                continue
            raw_p = ev.get("_orig_pitches") or ev.get("pitches")
            if isinstance(raw_p, (list, tuple)) and len(raw_p) > 0:
                pitches = [int(p) for p in raw_p]
            elif "melody_pitch" in ev and ev["melody_pitch"] is not None:
                pitches = [int(ev["melody_pitch"])]
            elif "pitch" in ev and ev["pitch"] is not None:
                pitches = [int(ev["pitch"])]
            else:
                pitches = []
            dur_l = int(ev.get("L", ev.get("duration", ev.get("dur", 0))) or 0)
            slices.append(
                {
                    "tick": t_val,
                    "lanes": lanes,
                    "pitches": pitches,
                    "L": max(0, dur_l),
                    "refs": [idx],
                }
            )
        slices.sort(key=lambda x: x["tick"])
        return "dict_lanes", slices

    if hasattr(first, "tick_start") and hasattr(first, "lanes_5"):
        slices = []
        for idx, ev in enumerate(events):
            t_val = int(getattr(ev, "tick_start", 0))
            lanes = sorted({int(l) for l in getattr(ev, "lanes_5", []) if 0 <= int(l) <= 4})
            if not lanes:
                continue
            raw_p = getattr(ev, "raw_pitches", None) or getattr(ev, "pitches", None) or []
            pitches = [int(p) for p in raw_p] if raw_p else []
            t_end_val = int(getattr(ev, "tick_end", t_val))
            slices.append(
                {
                    "tick": t_val,
                    "lanes": lanes,
                    "pitches": pitches,
                    "L": max(0, t_end_val - t_val),
                    "refs": [idx],
                }
            )
        slices.sort(key=lambda x: x["tick"])
        return "key_event", slices

    # Group individual MIDI note events (NoteEvent or {'tick', 'pitch'}) by tick
    by_tick: dict[int, dict[str, Any]] = {}
    for idx, ev in enumerate(events):
        if isinstance(ev, dict):
            t_val = int(ev.get("tick", ev.get("t", 0)))
            n_val = int(ev.get("pitch", ev.get("n", -1)))
            l_val = int(ev.get("L", ev.get("duration", ev.get("dur", 0))) or 0)
            orig_p = ev.get("midi_pitch", ev.get("orig_pitch"))
        else:
            t_val = int(getattr(ev, "t", getattr(ev, "tick", 0)))
            n_val = int(getattr(ev, "n", getattr(ev, "pitch", -1)))
            l_val = int(getattr(ev, "L", getattr(ev, "duration", 0)) or 0)
            orig_p = getattr(ev, "orig_pitch", None)
        if 96 <= n_val <= 100:
            lane = n_val - 96
        elif 0 <= n_val <= 4:
            lane = n_val
        else:
            continue
        bucket = by_tick.setdefault(t_val, {"tick": t_val, "lanes": [], "pitches": [], "L": 0, "refs": []})
        if lane not in bucket["lanes"]:
            bucket["lanes"].append(lane)
            bucket["lanes"].sort()
        if l_val > bucket["L"]:
            bucket["L"] = int(l_val)
        if orig_p is not None:
            bucket["pitches"].append(int(orig_p))
        bucket["refs"].append(idx)

    slices = [by_tick[tk] for tk in sorted(by_tick.keys())]
    return "note_event", slices


def _window_biomechanical_strain(win_slices: list[dict[str, Any]]) -> float:
    """Compute ergonomic strain score for a 4-bar window (lower is smoother/more canonical)."""
    if not win_slices:
        return 0.0
    shifts = 0.0
    jump_sq = 0.0
    whiplash_pen = 0.0
    lanes_seq = [s["lanes"] for s in win_slices]
    for i in range(1, len(lanes_seq)):
        l_prev = lanes_seq[i - 1]
        l_cur = lanes_seq[i]
        if l_cur != l_prev:
            shifts += 1.0
        diff = float(np.mean(l_cur)) - float(np.mean(l_prev))
        jump_sq += 0.35 * (diff * diff)
        if i + 1 < len(lanes_seq):
            l_next = lanes_seq[i + 1]
            if (
                len(l_prev) == 1
                and len(l_cur) == 1
                and len(l_next) == 1
                and l_prev == l_next
                and abs(l_cur[0] - l_prev[0]) >= 4
            ):
                whiplash_pen += 5.0
    mean_lane = float(np.mean([np.mean(l) for l in lanes_seq]))
    return shifts + jump_sq + whiplash_pen + 0.05 * mean_lane


def _match_window_onsets(
    win_a: list[dict[str, Any]],
    start_a: int,
    win_b: list[dict[str, Any]],
    start_b: int,
    tol_ticks: int = 15,
) -> tuple[float, list[tuple[int, int]]]:
    """
    Greedily match relative onset ticks within `+/- tol_ticks` and return
    `(jaccard_similarity, matched_index_pairs)`.
    """
    n_a = len(win_a)
    n_b = len(win_b)
    if n_a == 0 or n_b == 0:
        return 0.0, []
    rel_a = [int(s["tick"]) - int(start_a) for s in win_a]
    rel_b = [int(s["tick"]) - int(start_b) for s in win_b]

    i = 0
    j = 0
    pairs: list[tuple[int, int]] = []
    while i < n_a and j < n_b:
        da = rel_a[i]
        db = rel_b[j]
        if abs(da - db) <= tol_ticks:
            pairs.append((i, j))
            i += 1
            j += 1
        elif da < db:
            i += 1
        else:
            j += 1

    m = len(pairs)
    union = n_a + n_b - m
    jaccard = float(m) / float(max(1, union))
    return jaccard, pairs


def compute_bar_synchronous_chroma(
    audio_or_path: str | tuple[np.ndarray, int] | np.ndarray | None,
    beat_times: np.ndarray | list[float] | None = None,
    beat_ticks: np.ndarray | list[int] | None = None,
    total_ticks: int | None = None,
    sr: int = 11025,
    tick_to_sec_fn: Callable[[int], float] | None = None,
    ticks_per_measure: int = TICKS_BAR_4_4,
) -> np.ndarray | None:
    """
    Compute L2-normalized 12-bin bar-synchronous chroma `(12, total_bars)` aligned to the
    song's beat grid so repeating-riff locking and evaluation share identical harmonic fingerprints.
    """
    if audio_or_path is None:
        return None
    try:
        if isinstance(audio_or_path, str):
            if not os.path.isfile(audio_or_path) or os.path.getsize(audio_or_path) <= 4096:
                return None
            eff_sr = 11025
            y_arr, eff_sr = librosa.load(audio_or_path, sr=eff_sr, mono=True)
        elif isinstance(audio_or_path, tuple) and len(audio_or_path) == 2:
            raw_y, raw_sr = audio_or_path
            if raw_y is None:
                return None
            y_np = np.asarray(raw_y, dtype=np.float32)
            if y_np.ndim == 2:
                y_np = np.mean(y_np, axis=0 if y_np.shape[0] <= 4 else 1)
            else:
                y_np = y_np.ravel()
            y_arr = y_np
            eff_sr = max(4000, int(raw_sr or sr or 11025))
        else:
            y_np = np.asarray(audio_or_path, dtype=np.float32)
            if y_np.ndim == 2:
                y_np = np.mean(y_np, axis=0 if y_np.shape[0] <= 4 else 1)
            else:
                y_np = y_np.ravel()
            y_arr = y_np
            eff_sr = max(4000, int(sr or 11025))
    except Exception:
        return None

    if y_arr.size < 4096 or float(np.sqrt(np.mean(y_arr ** 2))) <= 1e-4:
        return None

    hop_c = max(512, int(round(512.0 * float(eff_sr) / 11025.0)))
    n_fft_c = max(2048, int(round(2048.0 * float(eff_sr) / 11025.0)))
    try:
        raw_ch = librosa.feature.chroma_stft(y=y_arr, sr=eff_sr, n_fft=n_fft_c, hop_length=hop_c)
    except Exception:
        return None
    nf = int(raw_ch.shape[1]) if raw_ch.ndim == 2 else 0
    if nf < 4:
        return None

    dur_sec = float(y_arr.size) / float(eff_sr)
    bt_tk_arr: np.ndarray | None = None
    bt_tm_arr: np.ndarray | None = None
    if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2 and len(beat_times) == len(beat_ticks):
        bt_tk_arr = np.asarray(beat_ticks, dtype=np.float64)
        bt_tm_arr = np.asarray(beat_times, dtype=np.float64)
        order = np.argsort(bt_tk_arr)
        bt_tk_arr = bt_tk_arr[order]
        bt_tm_arr = bt_tm_arr[order]
        d_tk = np.diff(bt_tk_arr)
        d_tm = np.diff(bt_tm_arr)
        valid_sl = (d_tk > 0) & (d_tm > 0)
        tail_spt = float(np.median(d_tm[valid_sl] / d_tk[valid_sl])) if np.any(valid_sl) else (0.5 / float(TPQN))

        def _grid_t2s(tk_q: int) -> float:
            tq = float(tk_q)
            if tq <= bt_tk_arr[0]:
                return max(0.0, float(bt_tm_arr[0]) + (tq - float(bt_tk_arr[0])) * tail_spt)
            if tq >= bt_tk_arr[-1]:
                return float(bt_tm_arr[-1]) + (tq - float(bt_tk_arr[-1])) * tail_spt
            return float(np.interp(tq, bt_tk_arr, bt_tm_arr))
    else:
        _grid_t2s = None

    bar_t = max(TPQN, int(ticks_per_measure or TICKS_BAR_4_4))
    eff_tick_to_sec = tick_to_sec_fn if tick_to_sec_fn is not None else _grid_t2s
    if total_ticks is not None and int(total_ticks) > 0:
        max_tick_val = int(total_ticks)
    elif bt_tk_arr is not None and bt_tk_arr.size > 0:
        max_tick_val = int(bt_tk_arr[-1])
    else:
        max_tick_val = max(bar_t, int(round((dur_sec / 0.5) * float(TPQN))))

    if eff_tick_to_sec is None:
        def _lin_t2s(tk_q: int) -> float:
            return (float(tk_q) / float(max(1, max_tick_val))) * dur_sec
        eff_tick_to_sec = _lin_t2s

    total_bars = max(1, (max_tick_val // bar_t) + 1)
    bch = np.zeros((12, total_bars), dtype=np.float64)
    scale_fr = float(eff_sr) / float(hop_c)
    for bi in range(total_bars):
        f0 = int(round(float(eff_tick_to_sec(bi * bar_t)) * scale_fr))
        f1 = int(round(float(eff_tick_to_sec((bi + 1) * bar_t)) * scale_fr))
        if f0 >= nf:
            continue
        c0 = max(0, min(nf - 1, f0))
        c1 = max(c0 + 1, min(nf, f1))
        vec = np.mean(raw_ch[:, c0:c1], axis=1)
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-8:
            bch[:, bi] = vec / nrm
    return bch


def _normalize_chroma_matrix(audio_chroma: np.ndarray | None) -> np.ndarray | None:
    """Normalize a 2D chroma matrix to shape `(12, N)` or return `None`."""
    if audio_chroma is None:
        return None
    arr = np.asarray(audio_chroma, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        return None
    if arr.shape[0] == 12:
        return arr
    if arr.shape[1] == 12:
        return arr.T
    return arr


def _compute_pitch_or_chroma_similarity(
    win_a: list[dict[str, Any]],
    start_a: int,
    win_b: list[dict[str, Any]],
    start_b: int,
    pairs: list[tuple[int, int]],
    audio_chroma: np.ndarray | None,
    total_ticks: int,
    win_ticks: int = WINDOW_4BAR_TICKS,
    ticks_per_measure: int = TICKS_BAR_4_4,
) -> float:
    """Compute pitch contour / audio chroma cosine similarity across matched window pairs."""
    if not pairs:
        return 0.0

    bar_t = max(TPQN, int(ticks_per_measure or TICKS_BAR_4_4))
    chroma_sim: float | None = None
    ch_time = _normalize_chroma_matrix(audio_chroma)
    if ch_time is not None:
        n_frames = ch_time.shape[1]
        win_bars = max(1, int(round(float(win_ticks) / float(bar_t))))
        max_bar_est = max(1, (max(int(total_ticks), start_b + win_ticks) // bar_t) + 1)
        # Bar-synchronous chroma matrices have <= ~2,500 columns (even on 70-min stitched albums),
        # whereas frame-synchronous CQT chroma at ~43-86 fps exceeds max_bar_est by 10x+.
        is_bar_chroma = (n_frames <= max_bar_est + 64) or (n_frames < max(256, max_bar_est * 4))
        if is_bar_chroma:
            ba = int(start_a) // bar_t
            bb = int(start_b) // bar_t
            if ba >= 0 and bb >= 0 and (ba + win_bars) <= n_frames and (bb + win_bars) <= n_frames:
                va = ch_time[:, ba : ba + win_bars].ravel()
                vb = ch_time[:, bb : bb + win_bars].ravel()
                if np.linalg.norm(va) > 1e-8 and np.linalg.norm(vb) > 1e-8:
                    chroma_sim = _cosine_similarity(va, vb)
        else:
            max_t = max(int(total_ticks), start_a + win_ticks, start_b + win_ticks, 1)
            fa0 = int(np.clip(round((start_a / float(max_t)) * n_frames), 0, max(0, n_frames - 1)))
            fa1 = int(np.clip(round(((start_a + win_ticks) / float(max_t)) * n_frames), fa0 + 1, n_frames))
            fb0 = int(np.clip(round((start_b / float(max_t)) * n_frames), 0, max(0, n_frames - 1)))
            fb1 = int(np.clip(round(((start_b + win_ticks) / float(max_t)) * n_frames), fb0 + 1, n_frames))
            len_f = min(fa1 - fa0, fb1 - fb0)
            if len_f >= 2:
                va = ch_time[:, fa0 : fa0 + len_f].ravel()
                vb = ch_time[:, fb0 : fb0 + len_f].ravel()
                chroma_sim = _cosine_similarity(va, vb)

    has_pitches_a = all(len(win_a[ia]["pitches"]) > 0 for ia, _ in pairs)
    has_pitches_b = all(len(win_b[ib]["pitches"]) > 0 for _, ib in pairs)
    if has_pitches_a and has_pitches_b:
        pa = np.array([float(np.mean(win_a[ia]["pitches"])) for ia, _ in pairs], dtype=np.float64)
        pb = np.array([float(np.mean(win_b[ib]["pitches"])) for _, ib in pairs], dtype=np.float64)
        raw_cos = _cosine_similarity(pa, pb)
        # Also verify pitch-interval / centered contour consistency when melody moves
        if float(np.std(pa)) > 0.25 or float(np.std(pb)) > 0.25:
            da = np.diff(pa)
            db = np.diff(pb)
            diff_cos = _cosine_similarity(da, db)
            # Map diff_cos from [-1, 1] into a soft contour check so discordant melodies are rejected
            if diff_cos < 0.70:
                pitch_sim = 0.5 * raw_cos + 0.5 * max(0.0, diff_cos)
            else:
                pitch_sim = max(raw_cos, 0.5 * raw_cos + 0.5 * diff_cos)
        else:
            pitch_sim = raw_cos if abs(float(np.mean(pa)) - float(np.mean(pb))) <= 12.0 else 0.0
        if chroma_sim is not None:
            return 0.5 * pitch_sim + 0.5 * chroma_sim
        return float(pitch_sim)

    if chroma_sim is not None:
        return float(chroma_sim)

    # Fallback when events have only lanes without explicit MIDI pitches: compare lane step contour
    la = np.array([float(np.mean(win_a[ia]["lanes"])) + 60.0 for ia, _ in pairs], dtype=np.float64)
    lb = np.array([float(np.mean(win_b[ib]["lanes"])) + 60.0 for _, ib in pairs], dtype=np.float64)
    return _cosine_similarity(la, lb)


def _compute_lane_similarity(
    win_a: list[dict[str, Any]],
    win_b: list[dict[str, Any]],
    pairs: list[tuple[int, int]],
) -> tuple[float, float]:
    """
    Return `(effective_lane_sim, exact_match_ratio)` across matched onset pairs.
    Detects Riff Drift when `0.60 <= effective_lane_sim <= 0.90` and `exact_match_ratio < 1.0`.
    """
    if not pairs:
        return 0.0, 0.0
    m = len(pairs)
    exact_matches = sum(1 for ia, ib in pairs if win_a[ia]["lanes"] == win_b[ib]["lanes"])
    exact_ratio = float(exact_matches) / float(m)
    if exact_ratio >= 0.999:
        return 1.0, 1.0

    prox_vals = [
        1.0 - (abs(float(np.mean(win_a[ia]["lanes"])) - float(np.mean(win_b[ib]["lanes"]))) / 4.0)
        for ia, ib in pairs
    ]
    prox_sim = float(np.mean(prox_vals)) if prox_vals else 0.0

    if LANE_SIM_DRIFT_MIN <= exact_ratio <= LANE_SIM_DRIFT_MAX:
        return exact_ratio, exact_ratio
    if LANE_SIM_DRIFT_MIN <= prox_sim <= LANE_SIM_DRIFT_MAX:
        return prox_sim, exact_ratio
    blended = 0.5 * exact_ratio + 0.5 * prox_sim
    return blended, exact_ratio


def _sanitize_snapped_lanes_for_instrument(
    cand_lanes: list[int],
    rule_key: str,
    track_name: str,
) -> list[int] | None:
    """Validate and sanitize `cand_lanes` against `EXPERT_CHARTING_RULES` and `is_legal_5lane_chord()`."""
    lanes = sorted({int(l) for l in cand_lanes if 0 <= int(l) <= 4})
    if not lanes:
        return None
    rules = EXPERT_CHARTING_RULES.get(rule_key, {})
    max_chd = int(rules.get("max_chord_notes", 3))
    if len(lanes) > max_chd:
        lanes = lanes[:max_chd]
    if rule_key in ("GUITAR", "BASS") and len(lanes) == 3 and 0 in lanes and 4 in lanes:
        lanes = [lanes[0], lanes[1]]
    if not is_legal_5lane_chord(track_name, "EXPERT", lanes):
        return None
    return lanes


def lock_repeating_riffs(
    events: list[Any],
    tempo_bpm: float | Callable[[int], float] = 120.0,
    total_ticks: int | None = None,
    instrument: str = "GUITAR",
    audio_chroma: np.ndarray | None = None,
    protected_ranges: list[tuple[int, int]] | None = None,
    ticks_per_measure: int = TICKS_BAR_4_4,
) -> tuple[list[Any], dict[str, Any]]:
    """
    Identify repeating 4-bar (`7680`t) and 2-bar (`3840`t) phrases using 1-bar-strided
    multi-scale search verified by bar-synchronous audio chroma (or strict pitch contour),
    and snap drifted single notes, dyads, and legal triads in repeating passages to the
    lowest-strain canonical template while respecting `protected_ranges`, chord cardinality,
    and genuine harmonic transpositions.
    """
    bpm_fn = _make_tick_to_bpm_callable(tempo_bpm)
    prot_spans = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in (protected_ranges or [])]

    def _is_protected_tick(tick_val: int) -> bool:
        tv = int(tick_val)
        return any(pa <= tv <= pb for pa, pb in prot_spans)

    rule_key, track_name = _normalize_instrument_key(instrument)

    def _chord_cardinality_compatible(
        wa: list[dict[str, Any]],
        wb: list[dict[str, Any]],
        prs: list[tuple[int, int]],
        require_pitch_intervals: bool = True,
    ) -> bool:
        if not prs:
            return False
        same_card = 0
        for ia, ib in prs:
            la = wa[ia]["lanes"]
            lb = wb[ib]["lanes"]
            pa = wa[ia]["pitches"]
            pb = wb[ib]["pitches"]
            is_gtr_tri_pair = (
                rule_key == "GUITAR"
                and len(la) >= 2
                and len(lb) >= 2
                and {len(la), len(lb)} == {2, 3}
            )
            if len(la) != len(lb) and not is_gtr_tri_pair:
                continue
            if require_pitch_intervals and pa and pb:
                if is_gtr_tri_pair:
                    if abs(int(min(pa)) - int(min(pb))) <= 2:
                        same_card += 1
                elif len(pa) == len(pb):
                    iv_a = [int(p) - int(min(pa)) for p in sorted(set(int(x) for x in pa))]
                    iv_b = [int(p) - int(min(pb)) for p in sorted(set(int(x) for x in pb))]
                    if iv_a == iv_b:
                        same_card += 1
            else:
                same_card += 1
        return (float(same_card) / float(len(prs))) >= 0.85
    empty_log: dict[str, Any] = {
        "instrument": rule_key,
        "locked_windows_count": 0,
        "snapped_notes_count": 0,
        "riffs_locked": 0,
        "notes_snapped": 0,
        "total_repeating_riffs": 0,
        "matched_repeating_riffs": 0,
        "locked_pairs": [],
        "details": [],
    }
    if not events or rule_key == "DRUMS":
        return list(events), empty_log

    fmt, slices = _extract_5lane_onset_slices(events)
    if len(slices) < MIN_2BAR_RIFF_ONSETS * 2:
        return list(events), empty_log

    bar_t = max(TPQN, int(ticks_per_measure or TICKS_BAR_4_4))
    win_4bar_t = 4 * bar_t
    max_ev_tick = max(int(s["tick"]) for s in slices)
    eff_total_ticks = max(
        int(total_ticks or 0),
        ((max_ev_tick // win_4bar_t) + 1) * win_4bar_t,
    )
    max_bar_all = max(1, (max(max_ev_tick, eff_total_ticks) // bar_t) + 1)

    ch_time = _normalize_chroma_matrix(audio_chroma)
    is_bar_chroma = bool(
        ch_time is not None and ch_time.shape[1] >= 2 and ch_time.shape[1] <= (max_bar_all + 32)
    )

    def _window_chroma_sim(bar_a: int, bar_b: int, win_bars: int) -> float | None:
        if ch_time is None:
            return None
        n_cols = ch_time.shape[1]
        if is_bar_chroma:
            if bar_a >= 0 and bar_b >= 0 and (bar_a + win_bars) <= n_cols and (bar_b + win_bars) <= n_cols:
                va = ch_time[:, bar_a : bar_a + win_bars].ravel()
                vb = ch_time[:, bar_b : bar_b + win_bars].ravel()
                return _cosine_similarity(va, vb)
            return None
        win_ticks = win_bars * bar_t
        sa = bar_a * bar_t
        sb = bar_b * bar_t
        max_t = max(int(eff_total_ticks), sb + win_ticks, 1)
        fa0 = int(np.clip(round((sa / float(max_t)) * n_cols), 0, max(0, n_cols - 1)))
        fa1 = int(np.clip(round(((sa + win_ticks) / float(max_t)) * n_cols), fa0 + 1, n_cols))
        fb0 = int(np.clip(round((sb / float(max_t)) * n_cols), 0, max(0, n_cols - 1)))
        fb1 = int(np.clip(round(((sb + win_ticks) / float(max_t)) * n_cols), fb0 + 1, n_cols))
        len_f = min(fa1 - fa0, fb1 - fb0)
        if len_f < 2:
            return None
        return _cosine_similarity(ch_time[:, fa0 : fa0 + len_f].ravel(), ch_time[:, fb0 : fb0 + len_f].ravel())

    working_slices: list[dict[str, Any]] = [
        {**s, "lanes": list(s["lanes"]), "slice_idx": idx} for idx, s in enumerate(slices)
    ]

    max_snappable_card = int(EXPERT_CHARTING_RULES.get(rule_key, {}).get("max_chord_notes", 2))
    locked_windows_count = 0
    snapped_notes_count = 0
    total_repeating_riffs = 0
    matched_repeating_riffs = 0
    locked_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    details: list[str] = []

    locked_bars: set[int] = set()
    new_lanes_by_slice: dict[int, list[int]] = {}

    def _evaluate_pair(
        wa: list[dict[str, Any]],
        ba: int,
        wb: list[dict[str, Any]],
        bb: int,
        win_bars: int,
        pre_c_sim: float | None = None,
    ) -> dict[str, Any] | None:
        win_ticks = win_bars * bar_t
        sa = ba * bar_t
        sb = bb * bar_t
        c_sim = pre_c_sim if pre_c_sim is not None else _window_chroma_sim(ba, bb, win_bars)
        min_c = CHROMA_SIM_4BAR_MIN if win_bars >= 4 else CHROMA_SIM_2BAR_MIN
        if c_sim is not None and c_sim < min_c:
            return None

        jac, prs = _match_window_onsets(wa, sa, wb, sb)
        if jac < RHYTHM_JACCARD_MIN or not prs:
            return None

        req_iv = (c_sim is None) or (c_sim < 0.84)
        if not _chord_cardinality_compatible(wa, wb, prs, require_pitch_intervals=req_iv):
            return None

        pitch_root_diffs = [
            int(min(wb[ib]["pitches"])) - int(min(wa[ia]["pitches"]))
            for ia, ib in prs
            if wa[ia]["pitches"] and wb[ib]["pitches"]
        ]
        phrase_transpose: int | None = (
            int(round(float(np.median(pitch_root_diffs)))) if pitch_root_diffs else None
        )

        if c_sim is not None:
            if (
                c_sim < 0.88
                and phrase_transpose is not None
                and not (abs(phrase_transpose) <= 2 or abs(abs(phrase_transpose) - 12) <= 2)
            ):
                return None
            min_lsim = CHROMA_DRIFT_LSIM_MIN
        else:
            p_sim = _compute_pitch_or_chroma_similarity(
                wa, sa, wb, sb, prs, None, eff_total_ticks, win_ticks=win_ticks
            )
            min_p = PITCH_COSINE_MIN if win_bars >= 4 else 0.94
            if p_sim < min_p:
                return None
            if phrase_transpose is not None and not (
                abs(phrase_transpose) <= 2 or abs(abs(phrase_transpose) - 12) <= 2
            ):
                return None
            if pitch_root_diffs and phrase_transpose is not None:
                resid_list = [
                    min(
                        abs(d - phrase_transpose),
                        abs(d - phrase_transpose - 12),
                        abs(d - phrase_transpose + 12),
                    )
                    for d in pitch_root_diffs
                ]
                if float(np.median(resid_list)) > 2.0:
                    return None
            min_lsim = PITCH_DRIFT_LSIM_MIN

        lsim, ex_r = _compute_lane_similarity(wa, wb, prs)
        if lsim < min_lsim:
            return None
        return {
            "prs": prs,
            "jac": jac,
            "lsim": lsim,
            "ex_r": ex_r,
            "c_sim": c_sim,
            "phrase_transpose": phrase_transpose,
        }

    # Multi-scale 1-bar-strided locking: Pass 1 (4-bar phrases) -> Pass 2 (2-bar hooks on unlocked bars)
    for win_bars, min_on_w in ((4, MIN_RIFF_ONSETS), (2, MIN_2BAR_RIFF_ONSETS)):
        by_bar: dict[int, list[dict[str, Any]]] = {}
        for ws in working_slices:
            by_bar.setdefault(int(ws["tick"]) // bar_t, []).append(ws)
        if not by_bar:
            break
        min_bar_trk = min(by_bar.keys())
        max_bar_trk = max(by_bar.keys())

        w_bars: list[int] = []
        w_slices_list: list[list[dict[str, Any]]] = []
        for b_start in range(min_bar_trk, max(min_bar_trk, max_bar_trk - win_bars + 2)):
            if any(b in locked_bars for b in range(b_start, b_start + win_bars)):
                continue
            w_evs: list[dict[str, Any]] = []
            for mb in range(b_start, b_start + win_bars):
                w_evs.extend(by_bar.get(mb, []))
            if len(w_evs) >= min_on_w:
                w_bars.append(b_start)
                w_slices_list.append(w_evs)

        n_wins = len(w_bars)
        if n_wins < 2:
            continue

        chroma_cos_mat: np.ndarray | None = None
        if is_bar_chroma and ch_time is not None:
            n_cols = ch_time.shape[1]
            v_mat = np.zeros((12 * win_bars, n_wins), dtype=np.float64)
            valid_cols = np.zeros(n_wins, dtype=bool)
            for wi, b0 in enumerate(w_bars):
                if b0 >= 0 and (b0 + win_bars) <= n_cols:
                    vec = ch_time[:, b0 : b0 + win_bars].ravel()
                    nrm = float(np.linalg.norm(vec))
                    if nrm > 1e-8:
                        v_mat[:, wi] = vec / nrm
                        valid_cols[wi] = True
            if np.any(valid_cols):
                chroma_cos_mat = v_mat.T @ v_mat
            else:
                valid_cols = None
        else:
            valid_cols = None

        min_c_pass = CHROMA_SIM_4BAR_MIN if win_bars >= 4 else CHROMA_SIM_2BAR_MIN
        adj: dict[int, list[int]] = {i: [] for i in range(n_wins)}
        pair_cache: dict[tuple[int, int], dict[str, Any]] = {}

        for ia in range(n_wins):
            ba = w_bars[ia]
            wa = w_slices_list[ia]
            for ib in range(ia + 1, n_wins):
                bb = w_bars[ib]
                if bb < ba + win_bars:
                    continue
                pre_c = None
                if chroma_cos_mat is not None and valid_cols is not None and valid_cols[ia] and valid_cols[ib]:
                    pre_c = float(chroma_cos_mat[ia, ib])
                    if pre_c < min_c_pass:
                        continue
                ev_res = _evaluate_pair(wa, ba, w_slices_list[ib], bb, win_bars, pre_c_sim=pre_c)
                if ev_res is not None:
                    adj[ia].append(ib)
                    adj[ib].append(ia)
                    pair_cache[(ia, ib)] = ev_res
                    pair_cache[(ib, ia)] = {
                        "prs": [(it, ic) for ic, it in ev_res["prs"]],
                        "jac": ev_res["jac"],
                        "lsim": ev_res["lsim"],
                        "ex_r": ev_res["ex_r"],
                        "c_sim": ev_res["c_sim"],
                        "phrase_transpose": (
                            -ev_res["phrase_transpose"] if ev_res["phrase_transpose"] is not None else None
                        ),
                    }

        seed_order = sorted(
            [i for i in range(n_wins) if adj[i]],
            key=lambda i: (
                -int(bool(by_bar.get(w_bars[i]))),
                -len(adj[i]),
                -len(w_slices_list[i]),
                _window_biomechanical_strain(w_slices_list[i]),
                -(1 if (w_bars[i] % 4 == 0) else 0),
                w_bars[i],
            ),
        )

        for seed_i in seed_order:
            b_seed = w_bars[seed_i]
            if any(b in locked_bars for b in range(b_seed, b_seed + win_bars)):
                continue

            cluster: list[int] = [seed_i]
            cand_neighbors = sorted(
                adj[seed_i],
                key=lambda j: (
                    -int(bool(by_bar.get(w_bars[j]))),
                    -len(w_slices_list[j]),
                    -(1 if ((w_bars[j] - b_seed) % win_bars == 0) else 0),
                    _window_biomechanical_strain(w_slices_list[j]),
                    w_bars[j],
                ),
            )
            for j in cand_neighbors:
                bj = w_bars[j]
                if any(b in locked_bars for b in range(bj, bj + win_bars)):
                    continue
                if all(abs(bj - w_bars[k]) >= win_bars for k in cluster):
                    cluster.append(j)

            if len(cluster) < 2:
                continue

            canon_i = min(
                cluster,
                key=lambda idx: (_window_biomechanical_strain(w_slices_list[idx]), w_bars[idx]),
            )
            canon_bar0 = w_bars[canon_i]
            win_canon = w_slices_list[canon_i]
            canon_bar_start = canon_bar0 + 1
            canon_bar_end = canon_bar_start + win_bars - 1

            cluster_locked_any = False
            for target_i in cluster:
                if target_i == canon_i:
                    continue
                dst_bar0 = w_bars[target_i]
                win_target = w_slices_list[target_i]
                cached_info = pair_cache.get((canon_i, target_i))
                if cached_info is None:
                    pre_c_t = None
                    if (
                        chroma_cos_mat is not None
                        and valid_cols is not None
                        and valid_cols[canon_i]
                        and valid_cols[target_i]
                    ):
                        pre_c_t = float(chroma_cos_mat[canon_i, target_i])
                    cached_info = _evaluate_pair(
                        win_canon, canon_bar0, win_target, dst_bar0, win_bars, pre_c_sim=pre_c_t
                    )
                if cached_info is None:
                    continue

                prs = cached_info["prs"]
                c_sim_pair = cached_info["c_sim"]
                exact_rat = float(cached_info["ex_r"])
                phrase_transpose = cached_info["phrase_transpose"]

                total_repeating_riffs += 1
                if exact_rat >= RIFF_LOCK_EXACT_MAX:
                    matched_repeating_riffs += 1
                    locked_bars.update(range(dst_bar0, dst_bar0 + win_bars))
                    cluster_locked_any = True
                    continue

                trust_chroma_note_pitch = (c_sim_pair is not None) and (c_sim_pair >= 0.84)
                win_snapped = 0
                for idx_c, idx_t in prs:
                    if _is_protected_tick(int(win_target[idx_t]["tick"])):
                        continue
                    src_lanes = win_canon[idx_c]["lanes"]
                    dst_lanes = win_target[idx_t]["lanes"]
                    if src_lanes == dst_lanes:
                        continue
                    is_triad_prop = (
                        rule_key == "GUITAR"
                        and max_snappable_card >= 3
                        and len(src_lanes) == 3
                        and len(dst_lanes) == 2
                    )
                    if (len(src_lanes) != len(dst_lanes) and not is_triad_prop) or len(src_lanes) > max_snappable_card:
                        continue

                    if not trust_chroma_note_pitch:
                        src_p = sorted(set(int(p) for p in win_canon[idx_c]["pitches"]))
                        dst_p = sorted(set(int(p) for p in win_target[idx_t]["pitches"]))
                        if src_p and dst_p:
                            if is_triad_prop:
                                d_root_tri = dst_p[0] - src_p[0]
                                if phrase_transpose is not None:
                                    eff_res_tri = min(
                                        abs(d_root_tri - phrase_transpose),
                                        abs(d_root_tri - phrase_transpose - 12),
                                        abs(d_root_tri - phrase_transpose + 12),
                                    )
                                    if eff_res_tri > 2:
                                        continue
                                elif abs(d_root_tri) > 2:
                                    continue
                            else:
                                if len(src_p) != len(dst_p):
                                    continue
                                src_ivs = [p - src_p[0] for p in src_p]
                                dst_ivs = [p - dst_p[0] for p in dst_p]
                                if any(abs(a - b) > 2 for a, b in zip(src_ivs, dst_ivs)):
                                    continue
                                if phrase_transpose is not None:
                                    d_root = dst_p[0] - src_p[0]
                                    eff_res = min(
                                        abs(d_root - phrase_transpose),
                                        abs(d_root - phrase_transpose - 12),
                                        abs(d_root - phrase_transpose + 12),
                                    )
                                    if eff_res > 2:
                                        continue

                    valid_lanes = _sanitize_snapped_lanes_for_instrument(src_lanes, rule_key, track_name)
                    if valid_lanes is None:
                        continue
                    s_idx_target = int(win_target[idx_t]["slice_idx"])
                    if is_triad_prop:
                        t_dst = int(working_slices[s_idx_target]["tick"])
                        prev_sl = working_slices[s_idx_target - 1] if s_idx_target > 0 else None
                        next_sl = working_slices[s_idx_target + 1] if (s_idx_target + 1) < len(working_slices) else None
                        dt_p_t = (t_dst - int(prev_sl["tick"])) if prev_sl is not None else 999999
                        dt_n_t = (int(next_sl["tick"]) - t_dst) if next_sl is not None else 999999
                        if dt_p_t < TICKS_8TH or dt_n_t < TICKS_8TH:
                            continue
                        dt_p_ms = _ticks_to_ms(int(prev_sl["tick"]), t_dst, bpm_fn) if prev_sl is not None else 500.0
                        dt_n_ms = _ticks_to_ms(t_dst, int(next_sl["tick"]), bpm_fn) if next_sl is not None else 500.0
                        prev_l_tri = prev_sl["lanes"] if prev_sl is not None else None
                        next_l_tri = next_sl["lanes"] if next_sl is not None else None
                        prev_dur_tri = int(prev_sl.get("L", 0)) if prev_sl is not None else 0
                        prev_sust_tri = prev_dur_tri > TICKS_8TH
                        prev_rel_gap_ms = (
                            _ticks_to_ms(int(prev_sl["tick"]) + prev_dur_tri, t_dst, bpm_fn)
                            if (prev_sl is not None and (int(prev_sl["tick"]) + prev_dur_tri) <= t_dst)
                            else 0.0
                        )
                        tri_eval = evaluate_triad_candidate(
                            prev_lanes=prev_l_tri,
                            next_lanes=next_l_tri,
                            dt_prev_ms=dt_p_ms,
                            dt_next_ms=dt_n_ms,
                            candidate_triad=valid_lanes,
                            prev_is_sustain=prev_sust_tri,
                            prev_release_gap_ms=prev_rel_gap_ms,
                        )
                        if (not tri_eval.get("ergonomic")) or float(tri_eval.get("cost", 999.0)) > 3.5:
                            continue
                    new_lanes_by_slice[s_idx_target] = valid_lanes
                    working_slices[s_idx_target]["lanes"] = list(valid_lanes)
                    win_snapped += 1

                if win_snapped > 0:
                    locked_windows_count += 1
                    snapped_notes_count += win_snapped
                    matched_repeating_riffs += 1
                    dst_bar_start = dst_bar0 + 1
                    dst_bar_end = dst_bar_start + win_bars - 1
                    locked_pairs.append(((canon_bar_start, canon_bar_end), (dst_bar_start, dst_bar_end)))
                    details.append(
                        f"Bars {dst_bar_start}-{dst_bar_end} locked to canonical Bars {canon_bar_start}-{canon_bar_end} ({win_snapped} notes snapped)"
                    )
                    locked_bars.update(range(dst_bar0, dst_bar0 + win_bars))
                    cluster_locked_any = True

            if cluster_locked_any:
                locked_bars.update(range(canon_bar0, canon_bar0 + win_bars))

    if not new_lanes_by_slice:
        empty_log["total_repeating_riffs"] = total_repeating_riffs
        empty_log["matched_repeating_riffs"] = matched_repeating_riffs
        return list(events), empty_log

    # Apply snapped lanes back onto a cloned copy of `events`
    if fmt == "dict_lanes":
        out_events = [copy.deepcopy(ev) for ev in events]
        for s_idx, snapped_lanes in new_lanes_by_slice.items():
            ref_idx = slices[s_idx]["refs"][0]
            out_events[ref_idx]["lanes"] = list(snapped_lanes)
    elif fmt == "key_event":
        out_events = [copy.copy(ev) for ev in events]
        for s_idx, snapped_lanes in new_lanes_by_slice.items():
            ref_idx = slices[s_idx]["refs"][0]
            out_events[ref_idx].lanes_5 = list(snapped_lanes)
    else:
        # Rebuild NoteEvents / pitch-based dicts for modified slices
        modified_refs: dict[int, list[int]] = {}
        for s_idx, snapped_lanes in new_lanes_by_slice.items():
            for r_i in slices[s_idx]["refs"]:
                modified_refs[r_i] = snapped_lanes

        out_events = []
        emitted_slices: set[int] = set()
        ref_to_slice = {r_i: s_idx for s_idx, s in enumerate(slices) for r_i in s["refs"]}
        for idx, ev in enumerate(events):
            if idx not in modified_refs:
                out_events.append(copy.copy(ev))
                continue
            s_idx = ref_to_slice[idx]
            if s_idx in emitted_slices:
                continue
            emitted_slices.add(s_idx)
            snapped_lanes = new_lanes_by_slice[s_idx]
            for ln in snapped_lanes:
                cloned = copy.copy(ev)
                if isinstance(cloned, dict):
                    if "pitch" in cloned and int(cloned["pitch"]) >= 96:
                        cloned["pitch"] = 96 + int(ln)
                    elif "n" in cloned and int(cloned["n"]) >= 96:
                        cloned["n"] = 96 + int(ln)
                    else:
                        cloned["pitch"] = int(ln)
                else:
                    if hasattr(cloned, "n"):
                        orig_n = int(getattr(cloned, "n", 96))
                        new_n = (96 + int(ln)) if orig_n >= 96 else int(ln)
                        try:
                            cloned.n = type(cloned.n)(new_n)
                        except Exception:
                            cloned.n = new_n
                out_events.append(cloned)

    riff_lock_log = {
        "instrument": rule_key,
        "locked_windows_count": locked_windows_count,
        "snapped_notes_count": snapped_notes_count,
        "riffs_locked": locked_windows_count,
        "notes_snapped": snapped_notes_count,
        "total_repeating_riffs": total_repeating_riffs,
        "matched_repeating_riffs": matched_repeating_riffs,
        "locked_pairs": locked_pairs,
        "details": details,
    }
    return out_events, riff_lock_log


def _collect_protected_ranges(
    events: list[Any],
    explicit_ranges: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Collect protected tick intervals (`MIDI 120-124`, `126`, `127`, trill/roll flags, plus explicit ranges)."""
    ranges: list[tuple[int, int]] = []
    if explicit_ranges:
        for r_s, r_e in explicit_ranges:
            ranges.append((int(r_s), int(r_e)))
    for ev in events:
        if isinstance(ev, dict):
            t0 = int(ev.get("tick", ev.get("t", 0)))
            dur = int(ev.get("L", ev.get("raw_dur", TICKS_16TH)))
            p = int(ev.get("pitch", ev.get("n", -1)))
            if p in (120, 121, 122, 123, 124, 126, 127) or ev.get("is_trill", False) or ev.get("is_roll", False):
                ranges.append((t0, t0 + max(1, dur)))
        else:
            t0 = int(getattr(ev, "t", getattr(ev, "tick", 0)))
            dur = int(getattr(ev, "L", TICKS_16TH))
            p = int(getattr(ev, "n", getattr(ev, "pitch", -1)))
            if p in (120, 121, 122, 123, 124, 126, 127):
                ranges.append((t0, t0 + max(1, dur)))
    return ranges


def _tick_in_ranges(tick: int, ranges: list[tuple[int, int]]) -> bool:
    t = int(tick)
    return any(r_s <= t <= r_e for r_s, r_e in ranges)


def smooth_biomechanical_micro_stutters(
    events: list[Any],
    tempo_map_or_bpm: Any = 120.0,
    instrument: str = "GUITAR",
    protected_ranges: list[tuple[int, int]] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """
    Smooth biomechanical micro-stutters and isolated anchor whiplash on Expert events
    prior to `difficulty_reducer.py` while strictly avoiding any tick in `protected_ranges`
    (`MIDI 126` roll/tremolo lanes, `MIDI 127` trill lanes, and `MIDI 120-124` drum fills).
    """
    rule_key, track_name = _normalize_instrument_key(instrument)
    bpm_fn = _make_tick_to_bpm_callable(tempo_map_or_bpm)
    prot_ranges = _collect_protected_ranges(events, protected_ranges)

    smoothing_log: dict[str, Any] = {
        "instrument": rule_key,
        "smoothed_notes_count": 0,
        "stutters_removed": 0,
        "stutters_smoothed": 0,
        "whiplashes_smoothed": 0,
        "whiplash_smoothed": 0,
        "pinky_smoothed": 0,
        "crossovers_smoothed": 0,
        "bars": [],
        "details": [],
    }
    if not events:
        return [], smoothing_log

    # ------------------------------------------------------------------
    # 1. DRUMS: Isolated Single-Pad Micro-Stutters (65..110 ms) & <115 ms Crossovers
    # ------------------------------------------------------------------
    if rule_key == "DRUMS":
        cloned_evs = [copy.deepcopy(ev) if isinstance(ev, dict) else copy.copy(ev) for ev in events]

        def _ev_tick(e: Any) -> int:
            return int(e.get("tick", e.get("t", 0))) if isinstance(e, dict) else int(getattr(e, "t", getattr(e, "tick", 0)))

        def _ev_pitch(e: Any) -> int:
            if isinstance(e, dict):
                if "pitch" in e:
                    return int(e["pitch"])
                if "n" in e:
                    return int(e["n"])
                if "lanes" in e and e["lanes"]:
                    return 96 + int(e["lanes"][0])
                return -1
            return int(getattr(e, "n", getattr(e, "pitch", -1)))

        def _ev_vel(e: Any) -> int:
            return int(e.get("v", e.get("vel", DEFAULT_VELOCITY))) if isinstance(e, dict) else int(getattr(e, "v", DEFAULT_VELOCITY))

        # Index events by tick and identify tom markers (110, 111, 112)
        tom_markers_by_tick: dict[int, set[int]] = {}
        playable_by_tick: dict[int, list[int]] = {}
        for idx, ev in enumerate(cloned_evs):
            t_ev = _ev_tick(ev)
            p_ev = _ev_pitch(ev)
            if p_ev in (110, 111, 112):
                tom_markers_by_tick.setdefault(t_ev, set()).add(p_ev)
            elif 96 <= p_ev <= 100:
                playable_by_tick.setdefault(t_ev, []).append(idx)

        # Build pad hit lists for Snare (97) and Pro Toms (98+110, 99+111, 100+112)
        pad_ticks: dict[str, list[int]] = {"Snare": [], "Tom_Y": [], "Tom_B": [], "Tom_G": []}
        for t_ev in sorted(playable_by_tick.keys()):
            pitches_at_t = {_ev_pitch(cloned_evs[i]) for i in playable_by_tick[t_ev]}
            toms_at_t = tom_markers_by_tick.get(t_ev, set())
            if 97 in pitches_at_t:
                pad_ticks["Snare"].append(t_ev)
            if (98 in pitches_at_t and 110 in toms_at_t) or (110 in toms_at_t and not pitches_at_t):
                pad_ticks["Tom_Y"].append(t_ev)
            if (99 in pitches_at_t and 111 in toms_at_t) or (111 in toms_at_t and not pitches_at_t):
                pad_ticks["Tom_B"].append(t_ev)
            if (100 in pitches_at_t and 112 in toms_at_t) or (112 in toms_at_t and not pitches_at_t):
                pad_ticks["Tom_G"].append(t_ev)

        all_hand_ticks = sorted(
            {
                t_ev
                for t_ev, idxs in playable_by_tick.items()
                if any(97 <= _ev_pitch(cloned_evs[i]) <= 100 for i in idxs)
            }
        )

        drop_pad_at_tick: set[tuple[int, str]] = set()
        affected_bars: set[int] = set()

        for pad_name, t_list in pad_ticks.items():
            if len(t_list) < 2:
                continue
            i = 0
            while i < len(t_list) - 1:
                t1 = t_list[i]
                t2 = t_list[i + 1]
                if _tick_in_ranges(t1, prot_ranges) or _tick_in_ranges(t2, prot_ranges):
                    i += 1
                    continue
                dt_ms = _ticks_to_ms(t1, t2, bpm_fn)
                if 65.0 <= dt_ms <= 110.0:
                    dt_prev_ms = _ticks_to_ms(t_list[i - 1], t1, bpm_fn) if i > 0 else 9999.0
                    dt_next_ms = _ticks_to_ms(t2, t_list[i + 2], bpm_fn) if (i + 2) < len(t_list) else 9999.0
                    # Check if surrounded by a legitimate 16th-note fill (4+ consecutive 16th hand hits)
                    dt_ticks = max(1, t2 - t1)
                    nearby_16ths = [
                        th for th in all_hand_ticks if (t1 - 2 * dt_ticks) <= th <= (t2 + 2 * dt_ticks)
                    ]
                    is_multi_pad_fill = False
                    if len(nearby_16ths) >= 4:
                        gaps = [nearby_16ths[k + 1] - nearby_16ths[k] for k in range(len(nearby_16ths) - 1)]
                        if sum(1 for g in gaps if g <= TICKS_16TH) >= 3:
                            is_multi_pad_fill = True

                    if (not is_multi_pad_fill) and dt_prev_ms >= 2.5 * dt_ms and dt_next_ms >= 2.5 * dt_ms:
                        # Drop the weaker or second micro-stutter hit
                        target_p = {"Snare": 97, "Tom_Y": 98, "Tom_B": 99, "Tom_G": 100}[pad_name]
                        v1 = max(
                            (_ev_vel(cloned_evs[idx_e]) for idx_e in playable_by_tick.get(t1, []) if _ev_pitch(cloned_evs[idx_e]) == target_p),
                            default=DEFAULT_VELOCITY,
                        )
                        v2 = max(
                            (_ev_vel(cloned_evs[idx_e]) for idx_e in playable_by_tick.get(t2, []) if _ev_pitch(cloned_evs[idx_e]) == target_p),
                            default=DEFAULT_VELOCITY,
                        )
                        drop_t = t1 if (v1 < v2 and (t2 % TICKS_QUARTER == 0) and (t1 % TICKS_QUARTER != 0)) else t2
                        drop_pad_at_tick.add((drop_t, pad_name))
                        bar_num = (drop_t // TICKS_BAR_4_4) + 1
                        affected_bars.add(bar_num)
                        smoothing_log["stutters_removed"] += 1
                        smoothing_log["stutters_smoothed"] += 1
                        smoothing_log["smoothed_notes_count"] += 1
                        smoothing_log["details"].append(
                            f"Bar {bar_num}: removed isolated {dt_ms:.0f}ms {pad_name} micro-stutter at tick {drop_t}"
                        )
                        i += 2
                        continue
                i += 1

        # Filter out dropped micro-stutter events
        if drop_pad_at_tick:
            filtered_evs = []
            for ev in cloned_evs:
                t_ev = _ev_tick(ev)
                p_ev = _ev_pitch(ev)
                if (t_ev, "Snare") in drop_pad_at_tick and p_ev == 97:
                    continue
                if (t_ev, "Tom_Y") in drop_pad_at_tick and p_ev in (98, 110):
                    continue
                if (t_ev, "Tom_B") in drop_pad_at_tick and p_ev in (99, 111):
                    continue
                if (t_ev, "Tom_G") in drop_pad_at_tick and p_ev in (100, 112):
                    continue
                filtered_evs.append(ev)
            cloned_evs = filtered_evs

        # Check impossible high-velocity single-hand crossovers (< 115 ms between Floor Tom 112 and Hi-Hat 98 with Snare 97 occupied)
        by_t_evs: dict[int, list[Any]] = {}
        for ev in cloned_evs:
            by_t_evs.setdefault(_ev_tick(ev), []).append(ev)
        sorted_t = sorted(by_t_evs.keys())
        for idx_t in range(len(sorted_t) - 1):
            ta = sorted_t[idx_t]
            tb = sorted_t[idx_t + 1]
            if _tick_in_ranges(ta, prot_ranges) or _tick_in_ranges(tb, prot_ranges):
                continue
            dt_ms = _ticks_to_ms(ta, tb, bpm_fn)
            if dt_ms >= 115.0:
                continue
            pa = {_ev_pitch(e) for e in by_t_evs[ta]}
            pb = {_ev_pitch(e) for e in by_t_evs[tb]}
            has_ft_a = 100 in pa and 112 in pa
            has_ft_b = 100 in pb and 112 in pb
            has_hh_a = 98 in pa and 110 not in pa
            has_hh_b = 98 in pb and 110 not in pb
            snare_occupied = (97 in pa) or (97 in pb)
            if snare_occupied and ((has_ft_a and has_hh_b) or (has_hh_a and has_ft_b)):
                ft_tick = ta if has_ft_a else tb
                ft_existing_pitches = {_ev_pitch(e) for e in by_t_evs[ft_tick]}
                # Never overwrite or collide with an existing Yellow gem (98) or Yellow Pro Tom marker (110) at ft_tick
                if 98 in ft_existing_pitches or 110 in ft_existing_pitches:
                    continue
                for ev in by_t_evs[ft_tick]:
                    p_cur = _ev_pitch(ev)
                    if p_cur == 100:
                        if isinstance(ev, dict):
                            if "pitch" in ev:
                                ev["pitch"] = 98
                            elif "n" in ev:
                                ev["n"] = 98
                        else:
                            try:
                                ev.n = type(ev.n)(98)
                            except Exception:
                                ev.n = 98
                    elif p_cur == 112:
                        if isinstance(ev, dict):
                            if "pitch" in ev:
                                ev["pitch"] = 110
                            elif "n" in ev:
                                ev["n"] = 110
                        else:
                            try:
                                ev.n = type(ev.n)(110)
                            except Exception:
                                ev.n = 110
                bar_num = (ft_tick // TICKS_BAR_4_4) + 1
                affected_bars.add(bar_num)
                smoothing_log["crossovers_smoothed"] += 1
                smoothing_log["stutters_smoothed"] += 1
                smoothing_log["smoothed_notes_count"] += 1
                smoothing_log["details"].append(
                    f"Bar {bar_num}: wrapped <115ms Floor-Tom/Hi-Hat crossover at tick {ft_tick} to Yellow Tom"
                )

        smoothing_log["bars"] = sorted(affected_bars)
        return cloned_evs, smoothing_log

    # ------------------------------------------------------------------
    # 2. GUITAR, BASS, KEYS_5LANE: Anchor Whiplash & Pinky Twitch Smoothing
    # ------------------------------------------------------------------
    fmt, slices = _extract_5lane_onset_slices(events)
    if len(slices) < 3:
        return list(events), smoothing_log

    affected_bars_5l: set[int] = set()
    updated_slice_lanes: dict[int, list[int]] = {}

    for i in range(1, len(slices) - 1):
        s_prev = slices[i - 1]
        s_cur = slices[i]
        s_next = slices[i + 1]
        t_prev = int(s_prev["tick"])
        t_cur = int(s_cur["tick"])
        t_next = int(s_next["tick"])

        if _tick_in_ranges(t_cur, prot_ranges):
            continue
        if len(s_prev["lanes"]) != 1 or len(s_cur["lanes"]) != 1 or len(s_next["lanes"]) != 1:
            continue

        l_prev = s_prev["lanes"][0]
        l_cur = s_cur["lanes"][0]
        l_next = s_next["lanes"][0]

        ev_local_bpm = None
        if fmt == "dict_lanes":
            ref_ev = events[s_cur["refs"][0]]
            if isinstance(ref_ev, dict) and "local_bpm" in ref_ev:
                ev_local_bpm = float(ref_ev["local_bpm"])

        dt_in_ms = _ticks_to_ms(t_prev, t_cur, bpm_fn, ev_bpm=ev_local_bpm)
        dt_out_ms = _ticks_to_ms(t_cur, t_next, bpm_fn, ev_bpm=ev_local_bpm)

        if rule_key in ("GUITAR", "BASS"):
            dt_in_ticks = t_cur - t_prev
            dt_out_ticks = t_next - t_cur
            # Only preserve A -> B -> A when dt >= 240 ticks AND 1 <= abs(pitch_B - pitch_A) <= 2 semitones
            is_genuine_melodic_step = False
            if s_cur["pitches"] and s_prev["pitches"] and dt_in_ticks >= 240 and dt_out_ticks >= 240:
                dp_ab = abs(float(np.mean(s_cur["pitches"])) - float(np.mean(s_prev["pitches"])))
                if 1.0 <= dp_ab <= 2.0:
                    is_genuine_melodic_step = True

            # Isolated 1-note anchor whiplash: [0] -> [4] -> [0] or [4] -> [0] -> [4] with dt < 135 ms both ways
            if (
                not is_genuine_melodic_step
                and l_prev == l_next
                and abs(l_cur - l_prev) >= 4
                and dt_in_ms < 135.0
                and dt_out_ms < 135.0
            ):
                new_lane = 3 if l_cur == 4 else 1
                if s_cur["pitches"] and s_prev["pitches"]:
                    dp = abs(float(np.mean(s_cur["pitches"])) - float(np.mean(s_prev["pitches"])))
                    if dp <= 2.0:
                        new_lane = 1 if l_cur == 4 else 3
                s_cur["lanes"] = [new_lane]
                updated_slice_lanes[i] = [new_lane]
                bar_num = (t_cur // TICKS_BAR_4_4) + 1
                affected_bars_5l.add(bar_num)
                smoothing_log["whiplashes_smoothed"] += 1
                smoothing_log["whiplash_smoothed"] += 1
                smoothing_log["stutters_smoothed"] += 1
                smoothing_log["smoothed_notes_count"] += 1
                smoothing_log["details"].append(
                    f"Bar {bar_num}: smoothed [{l_prev}]->[{l_cur}]->[{l_next}] ({dt_in_ms:.0f}ms/{dt_out_ms:.0f}ms) whiplash to [{new_lane}] at tick {t_cur}"
                )
        elif rule_key == "KEYS_5LANE":
            loc_bpm = float(ev_local_bpm) if ev_local_bpm is not None else float(bpm_fn(t_cur))
            if (
                loc_bpm >= 140.0
                and l_cur == 4
                and l_prev in (0, 1, 2)
                and l_next in (0, 1, 2)
                and (t_cur - t_prev) <= 160
                and (t_next - t_cur) <= 160
            ):
                s_cur["lanes"] = [3]
                updated_slice_lanes[i] = [3]
                bar_num = (t_cur // TICKS_BAR_4_4) + 1
                affected_bars_5l.add(bar_num)
                smoothing_log["whiplashes_smoothed"] += 1
                smoothing_log["whiplash_smoothed"] += 1
                smoothing_log["pinky_smoothed"] += 1
                smoothing_log["stutters_smoothed"] += 1
                smoothing_log["smoothed_notes_count"] += 1
                smoothing_log["details"].append(
                    f"Bar {bar_num}: folded isolated >=140 BPM Orange pinky twitch to Blue [3] at tick {t_cur}"
                )

    smoothing_log["bars"] = sorted(affected_bars_5l)
    if not updated_slice_lanes:
        return list(events), smoothing_log

    if fmt == "dict_lanes":
        out_events = [copy.deepcopy(ev) for ev in events]
        for s_idx, new_l in updated_slice_lanes.items():
            ref_idx = slices[s_idx]["refs"][0]
            out_events[ref_idx]["lanes"] = list(new_l)
        return out_events, smoothing_log

    if fmt == "key_event":
        out_events = [copy.copy(ev) for ev in events]
        for s_idx, new_l in updated_slice_lanes.items():
            ref_idx = slices[s_idx]["refs"][0]
            out_events[ref_idx].lanes_5 = list(new_l)
        return out_events, smoothing_log

    out_events = [copy.copy(ev) for ev in events]
    for s_idx, new_l in updated_slice_lanes.items():
        ref_idx = slices[s_idx]["refs"][0]
        ev_c = out_events[ref_idx]
        ln = int(new_l[0])
        if isinstance(ev_c, dict):
            if "pitch" in ev_c and int(ev_c["pitch"]) >= 96:
                ev_c["pitch"] = 96 + ln
            elif "n" in ev_c and int(ev_c["n"]) >= 96:
                ev_c["n"] = 96 + ln
            else:
                ev_c["pitch"] = ln
        else:
            orig_n = int(getattr(ev_c, "n", 96))
            new_n = (96 + ln) if orig_n >= 96 else ln
            try:
                ev_c.n = type(ev_c.n)(new_n)
            except Exception:
                ev_c.n = new_n
    return out_events, smoothing_log


def apply_auto_polish_pass(
    events: list[Any],
    tempo_bpm: float | Callable[[int], float] = 120.0,
    total_ticks: int | None = None,
    instrument: str = "GUITAR",
    audio_chroma: np.ndarray | None = None,
    protected_ranges: list[tuple[int, int]] | None = None,
    ticks_per_measure: int = TICKS_BAR_4_4,
) -> tuple[list[Any], dict[str, Any]]:
    """
    Execute pre-reducer Closed-Loop Auto-Polish (`lock_repeating_riffs` +
    `smooth_biomechanical_micro_stutters`) and return `(polished_events, summary_dict)`.
    """
    locked_evs, lock_log = lock_repeating_riffs(
        events=events,
        tempo_bpm=tempo_bpm,
        total_ticks=total_ticks,
        instrument=instrument,
        audio_chroma=audio_chroma,
        protected_ranges=protected_ranges,
        ticks_per_measure=ticks_per_measure,
    )
    smoothed_evs, smooth_log = smooth_biomechanical_micro_stutters(
        events=locked_evs,
        tempo_map_or_bpm=tempo_bpm,
        instrument=instrument,
        protected_ranges=protected_ranges,
    )
    combined = {
        "instrument": lock_log["instrument"],
        "locked_windows_count": int(lock_log["locked_windows_count"]),
        "snapped_notes_count": int(lock_log["snapped_notes_count"]),
        "riffs_locked": int(lock_log["locked_windows_count"]),
        "notes_snapped": int(lock_log["snapped_notes_count"]),
        "total_repeating_riffs": int(lock_log.get("total_repeating_riffs", 0)),
        "matched_repeating_riffs": int(lock_log.get("matched_repeating_riffs", 0)),
        "smoothed_notes_count": int(smooth_log["smoothed_notes_count"]),
        "stutters_removed": int(smooth_log["stutters_removed"]),
        "stutters_smoothed": int(smooth_log["smoothed_notes_count"]),
        "whiplashes_smoothed": int(smooth_log["whiplashes_smoothed"]),
        "whiplash_smoothed": int(smooth_log.get("whiplash_smoothed", smooth_log["whiplashes_smoothed"])),
        "pinky_smoothed": int(smooth_log.get("pinky_smoothed", 0)),
        "crossovers_smoothed": int(smooth_log.get("crossovers_smoothed", 0)),
        "locked_pairs": list(lock_log["locked_pairs"]),
        "smoothed_bars": list(smooth_log["bars"]),
        "details": list(lock_log["details"]) + list(smooth_log["details"]),
    }
    return smoothed_evs, combined


class _DialCalibrationResult(int):
    """Int subclass that also supports tuple unpacking `(new_dial, reason)` for callers expecting a reason string."""

    reason: str

    def __new__(cls, val: int, reason: str = "Balanced") -> "_DialCalibrationResult":
        obj = super().__new__(cls, int(val))
        obj.reason = str(reason)
        return obj

    def __iter__(self):
        yield int(self)
        yield self.reason


def _compute_active_stem_median(arr: np.ndarray) -> tuple[float, float]:
    """Return `(active_stem_median_rms, active_window_ratio)` across windows with `rms >= max(0.008, 0.15 * p95_rms)`."""
    if arr.size == 0:
        return 0.0, 0.0
    p95 = float(np.percentile(arr, 95))
    thr = max(0.008, 0.15 * p95)
    act_mask = arr >= thr
    act_ratio = float(np.sum(act_mask)) / float(max(1, arr.size))
    act_vals = arr[act_mask]
    if act_vals.size > 0:
        return float(np.median(act_vals)), act_ratio
    fallback = arr[arr > 1e-4]
    return (float(np.median(fallback)) if fallback.size > 0 else 0.0), act_ratio


def _load_transkun_note_onset_secs(midi_or_dir: str | None) -> list[float] | None:
    """
    Locate `_transkun_piano.mid` or `piano.mid` from `midi_or_dir` (file path, `stem_dir`, or `Output/<song>` dir)
    and return sorted `note_on` timestamps in seconds, or `None` if no Transkun MIDI exists.
    """
    if not midi_or_dir:
        return None
    cand_paths: list[str] = []
    if os.path.isfile(midi_or_dir) and midi_or_dir.lower().endswith(".mid"):
        cand_paths.append(midi_or_dir)
    elif os.path.isdir(midi_or_dir):
        cand_paths.append(os.path.join(midi_or_dir, "_transkun_piano.mid"))
        cand_paths.append(os.path.join(midi_or_dir, "piano.mid"))
        base = os.path.basename(os.path.abspath(midi_or_dir))
        clean = re.sub(r"^B\d{2}-\s*", "", base)
        clean = re.sub(r"\s*[\(\[]v\d+\.\d+\.\d+[^\)\]]*[\)\]]\s*$", "", clean).strip()
        repo_root = os.path.dirname(os.path.abspath(__file__))
        for stem_sub in (clean, base):
            if stem_sub:
                s_dir = os.path.join(repo_root, "stems_demucs", "htdemucs_6s", stem_sub)
                cand_paths.append(os.path.join(s_dir, "_transkun_piano.mid"))
                cand_paths.append(os.path.join(s_dir, "piano.mid"))

    chosen_mid = next((p for p in cand_paths if p and os.path.isfile(p)), None)
    if not chosen_mid:
        return None
    try:
        mf = mido.MidiFile(chosen_mid)
        tpqn = max(1, int(mf.ticks_per_beat))
        cur_tempo = 500000
        cur_sec = 0.0
        onset_secs: list[float] = []
        for msg in mido.merge_tracks(mf.tracks):
            dt = int(getattr(msg, "time", 0))
            if dt > 0:
                cur_sec += mido.tick2second(dt, tpqn, cur_tempo)
            if msg.type == "set_tempo":
                cur_tempo = int(msg.tempo)
            elif msg.type == "note_on" and int(msg.velocity) > 0:
                onset_secs.append(float(cur_sec))
        onset_secs.sort()
        return onset_secs
    except Exception:
        return None


def _build_conductor_tick_to_sec_fn(
    tempo_map_or_bpm: float | Callable[[int], float] | list[tuple[int, float]] | None = None,
    beat_times: np.ndarray | list[float] | None = None,
    beat_ticks: np.ndarray | list[int] | None = None,
    compiled_events: list[Any] | None = None,
    tpqn: int = TPQN,
    max_horizon_ticks: int = 400_000,
) -> Callable[[int], float]:
    """
    Build a deterministic Track-0 `CONDUCTOR` `tick -> seconds` converter without normalizing by
    final charted note ticks. Supports `(beat_times, beat_ticks)`, piecewise `[(tick, bpm), ...]`,
    embedded `TempoEvent` / `set_tempo` markers, callable `tick -> bpm`, or constant BPM.
    """
    tpqn_f = float(max(1, int(tpqn)))
    if beat_times is not None and beat_ticks is not None:
        bt_s = np.asarray(beat_times, dtype=np.float64).ravel()
        bt_k = np.asarray(beat_ticks, dtype=np.float64).ravel()
        if bt_s.size >= 2 and bt_s.size == bt_k.size:
            tail_dt = max(1e-6, float(bt_s[-1] - bt_s[-2]))
            tail_dk = max(1.0, float(bt_k[-1] - bt_k[-2]))
            tail_slope = tail_dt / tail_dk

            def _interp_bt(tick_val: int) -> float:
                tf = float(max(0, int(tick_val)))
                if tf <= float(bt_k[-1]):
                    return float(np.interp(tf, bt_k, bt_s))
                return float(bt_s[-1]) + (tf - float(bt_k[-1])) * tail_slope

            return _interp_bt

    seg_pairs: list[tuple[int, float]] = []
    if isinstance(tempo_map_or_bpm, (list, tuple)) and tempo_map_or_bpm:
        for item in tempo_map_or_bpm:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                seg_pairs.append((max(0, int(item[0])), float(np.clip(float(item[1]), 40.0, 300.0))))
    elif tempo_map_or_bpm is None and compiled_events:
        for ev in compiled_events:
            if isinstance(ev, dict):
                if "tempo_bpm" in ev or "bpm" in ev:
                    t_ev = max(0, int(ev.get("tick", ev.get("t", 0))))
                    b_ev = float(ev.get("tempo_bpm", ev.get("bpm", 120.0)))
                    seg_pairs.append((t_ev, float(np.clip(b_ev, 40.0, 300.0))))
            elif hasattr(ev, "value") and getattr(ev, "__class__", type(ev)).__name__ == "TempoEvent":
                t_ev = max(0, int(getattr(ev, "t", 0)))
                seg_pairs.append((t_ev, float(np.clip(float(getattr(ev, "value", 120.0)), 40.0, 300.0))))
            elif getattr(ev, "type", None) == "set_tempo" and hasattr(ev, "tempo"):
                t_ev = max(0, int(getattr(ev, "tick", getattr(ev, "time", 0))))
                us = max(1, int(getattr(ev, "tempo", 500000)))
                seg_pairs.append((t_ev, float(np.clip(60_000_000.0 / float(us), 40.0, 300.0))))
    elif callable(tempo_map_or_bpm):
        step_tk = max(1, int(tpqn))
        horizon = max(step_tk * 8, int(max_horizon_ticks))
        for tk_c in range(0, horizon + step_tk, step_tk):
            seg_pairs.append((tk_c, float(np.clip(float(tempo_map_or_bpm(tk_c)), 40.0, 300.0))))

    if seg_pairs:
        seg_pairs.sort(key=lambda x: x[0])
        if seg_pairs[0][0] > 0:
            seg_pairs.insert(0, (0, seg_pairs[0][1]))
        seg_ticks: list[int] = []
        seg_secs: list[float] = []
        seg_bpms: list[float] = []
        cur_t = 0
        cur_s = 0.0
        cur_b = seg_pairs[0][1]
        for t_ev, b_ev in seg_pairs:
            if t_ev > cur_t:
                cur_s += ((float(t_ev - cur_t) / tpqn_f) * (60.0 / cur_b))
                cur_t = t_ev
            cur_b = b_ev
            seg_ticks.append(cur_t)
            seg_secs.append(cur_s)
            seg_bpms.append(cur_b)

        def _piecewise_sec(tick_val: int) -> float:
            tv = max(0, int(tick_val))
            idx = max(0, bisect.bisect_right(seg_ticks, tv) - 1)
            return seg_secs[idx] + ((float(tv - seg_ticks[idx]) / tpqn_f) * (60.0 / seg_bpms[idx]))

        return _piecewise_sec

    const_bpm = float(np.clip(float(tempo_map_or_bpm if isinstance(tempo_map_or_bpm, (int, float)) else 120.0), 40.0, 300.0))
    sec_per_tick = 60.0 / (const_bpm * tpqn_f)
    return lambda tick_val: float(max(0, int(tick_val))) * sec_per_tick


def calibrate_instrument_dial_closed_loop(
    stem_rms_env: np.ndarray | list[float] | None,
    other_rms_env: np.ndarray | list[float] | None,
    compiled_events: list[Any],
    current_dial: int = DEFAULT_INSTRUMENT_DIAL,
    instrument: str = "GUITAR",
    duration_sec: float = 180.0,
    keys_mode: str = "",
    raw_midi_path: str | None = None,
    tempo_map_or_bpm: float | Callable[[int], float] | list[tuple[int, float]] | None = None,
    beat_times: np.ndarray | list[float] | None = None,
    beat_ticks: np.ndarray | list[int] | None = None,
    ticks_per_measure: int = TICKS_BAR_4_4,
) -> _DialCalibrationResult:
    """
    Closed-loop `--auto-dial` perceptual calibrator (`4..7`):
      - Converts note ticks to seconds via the Track 0 conductor (`beat_times`/`beat_ticks` or
        `tempo_map_or_bpm`) rather than normalizing by the final charted note, comparing note
        density and whole-song `stem_rms_env` / `other_rms_env` inside identical `[start_sec, end_sec]` windows.
      - Steps down (`5 -> 4`) if genuine Phantom Grind (`>= 2` windows with `> 3.5` NPS
        while stem RMS `< 0.30x` active median) or un-smoothed Anchor Whiplash (`>= 3` anchor
        whiplashes in a 4-bar window) is detected (or sustained 1X kick fatigue `>= 3.2 kicks/sec` on `DRUMS`).
      - Steps up (`5 -> 6` or `7`) if Missing Hooks (`stem/other RMS >= 1.8x` active median while
        chart rests) or Expert Bass Blandness (`< 15%` lane variety over 8+ active bars) is detected.
    """
    cur_d = clamp_instrument_dial(current_dial)
    rule_key, _ = _normalize_instrument_key(instrument)
    eff_dur = max(10.0, float(duration_sec))
    _, slices = _extract_5lane_onset_slices(compiled_events)
    overall_nps = float(len(slices)) / eff_dur

    max_slice_tick = max((int(s["tick"]) + max(0, int(s.get("L", 0))) for s in slices), default=WINDOW_4BAR_TICKS)
    tick_to_sec = _build_conductor_tick_to_sec_fn(
        tempo_map_or_bpm=tempo_map_or_bpm,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        compiled_events=compiled_events,
        tpqn=TPQN,
        max_horizon_ticks=max(max_slice_tick + WINDOW_4BAR_TICKS, int(eff_dur * 5.0 * TPQN)),
    )

    stem_arr = np.asarray(stem_rms_env if stem_rms_env is not None else [], dtype=np.float64).ravel()
    other_arr = np.asarray(other_rms_env if other_rms_env is not None else [], dtype=np.float64).ravel()
    med_stem, stem_active_ratio = _compute_active_stem_median(stem_arr)
    med_other, _ = _compute_active_stem_median(other_arr)

    bar_t = max(TPQN, int(ticks_per_measure or TICKS_BAR_4_4))
    # Check PART DRUMS sustained 1X kick fatigue (>= 3.20 kicks/sec and >= 60 kicks over an 8-bar window)
    if rule_key == "DRUMS":
        if slices:
            total_bars_d = max(8, (max_slice_tick // bar_t) + 1)
            kicks_by_bar_d: dict[int, int] = {}
            for s in slices:
                if 0 in s["lanes"]:
                    b_i = int(s["tick"]) // bar_t
                    kicks_by_bar_d[b_i] = kicks_by_bar_d.get(b_i, 0) + 1
            max_k_nps = 0.0
            max_k_sum = 0
            for b_start in range(0, max(1, total_bars_d - 7), 4):
                k_sum = sum(kicks_by_bar_d.get(b_start + off, 0) for off in range(8))
                t0_d = b_start * bar_t
                t1_d = (b_start + 8) * bar_t
                win_8bar_sec_d = max(1.0, tick_to_sec(t1_d) - tick_to_sec(t0_d))
                k_nps = float(k_sum) / win_8bar_sec_d
                if k_sum >= 60 and k_nps > max_k_nps:
                    max_k_nps = k_nps
                    max_k_sum = k_sum
            if max_k_sum >= 60 and max_k_nps >= 3.20:
                target_d = max(4, cur_d - 1) if cur_d == DEFAULT_INSTRUMENT_DIAL else max(1, cur_d - 1)
                return _DialCalibrationResult(
                    target_d, f"Sustained 1X Kick Fatigue ({max_k_nps:.2f} kicks/sec >= 3.2)"
                )
        return _DialCalibrationResult(cur_d, "Balanced")

    n_windows = max(4, int(round(eff_dur / 8.0)))
    eff_n_wins = min(n_windows, int(stem_arr.size)) if stem_arr.size >= 4 else n_windows
    win_dur_sec = eff_dur / float(eff_n_wins)
    win_bounds_sec: list[tuple[float, float]] = [
        (float(w_i) * win_dur_sec, float(w_i + 1) * win_dur_sec) for w_i in range(eff_n_wins)
    ]

    win_onsets = np.zeros(eff_n_wins, dtype=np.float64)
    win_active = np.zeros(eff_n_wins, dtype=np.float64)
    for s in slices:
        t_on_s = tick_to_sec(int(s["tick"]))
        t_end_s = tick_to_sec(int(s["tick"]) + max(0, int(s.get("L", 0))))
        if 0.0 <= t_on_s <= eff_dur:
            w_on = min(eff_n_wins - 1, max(0, int(t_on_s / win_dur_sec)))
            win_onsets[w_on] += 1.0
            win_active[w_on] += 1.0
        if t_end_s > t_on_s + 1e-4:
            w_lo = max(0, int(max(0.0, t_on_s) / win_dur_sec))
            w_hi = min(eff_n_wins - 1, int(min(eff_dur - 1e-6, t_end_s) / win_dur_sec))
            for w_sus in range(w_lo, w_hi + 1):
                ws0, ws1 = win_bounds_sec[w_sus]
                if min(t_end_s, ws1) > max(t_on_s, ws0):
                    win_active[w_sus] = max(win_active[w_sus], 1.0)
    win_nps = win_onsets / win_dur_sec

    transkun_secs = (
        _load_transkun_note_onset_secs(raw_midi_path)
        if (rule_key == "KEYS_5LANE" and str(keys_mode).strip().lower() != "synth_lead")
        else None
    )
    allow_keys_missing_hook = (rule_key != "KEYS_5LANE") or (stem_active_ratio >= 0.15)

    def _window_has_raw_keys_notes(w_idx: int) -> bool:
        if rule_key != "KEYS_5LANE" or str(keys_mode).strip().lower() == "synth_lead":
            return True
        if transkun_secs is None:
            return True
        s0, s1 = win_bounds_sec[w_idx]
        return any(s0 <= ts < s1 for ts in transkun_secs)

    def _mean_env_in_windows(env_arr: np.ndarray) -> np.ndarray:
        if env_arr.size < eff_n_wins:
            return np.zeros(eff_n_wins, dtype=np.float64)
        out_w = np.zeros(eff_n_wins, dtype=np.float64)
        n_env = float(env_arr.size)
        for w_idx, (ws0, ws1) in enumerate(win_bounds_sec):
            i0 = int(np.clip(np.floor((ws0 / eff_dur) * n_env), 0, env_arr.size - 1))
            i1 = int(np.clip(np.ceil((ws1 / eff_dur) * n_env), i0 + 1, env_arr.size))
            out_w[w_idx] = float(np.mean(env_arr[i0:i1]))
        return out_w

    phantom_grind_wins = 0
    missing_hook_wins = 0
    if stem_arr.size >= 4 and med_stem > 1e-4:
        win_stem = _mean_env_in_windows(stem_arr)
        win_other = _mean_env_in_windows(other_arr)
        # Exclude the final fade-out window when checking per-window Phantom Grind on an otherwise active stem
        grind_end_w = (eff_n_wins - 1) if (med_stem >= 0.008 and eff_n_wins > 4) else eff_n_wins
        for w_i in range(grind_end_w):
            if win_nps[w_i] > 3.5 and (win_stem[w_i] < 0.30 * med_stem or win_stem[w_i] < 0.002):
                phantom_grind_wins += 1
        if allow_keys_missing_hook:
            for w_i in range(1, eff_n_wins - 1):
                if win_active[w_i] == 0 and _window_has_raw_keys_notes(w_i):
                    if (win_stem[w_i] >= 0.008 and win_stem[w_i] >= 1.8 * med_stem) or (
                        rule_key in ("GUITAR", "KEYS_5LANE")
                        and med_other > 1e-4
                        and win_other[w_i] >= 0.008
                        and win_other[w_i] >= 1.8 * med_other
                        and win_stem[w_i] < 0.35 * med_stem
                    ):
                        missing_hook_wins += 1

    # Also detect global Phantom Grind (near-silent stem with dense >3.5 NPS chart) only when stem envelope is present
    if stem_arr.size >= 4 and med_stem < 0.002 and overall_nps > 3.5:
        phantom_grind_wins = max(phantom_grind_wins, 2)

    # Count un-smoothed Anchor Whiplash (`[0] <-> [4]` single-note back-and-forth within < 135 ms) per 4-bar window
    max_whiplash_4bar = 0
    if slices:
        wins_4b: dict[int, list[dict[str, Any]]] = {}
        for s in slices:
            wins_4b.setdefault(int(s["tick"]) // WINDOW_4BAR_TICKS, []).append(s)
        for w_evs in wins_4b.values():
            whip_w = 0
            for k in range(1, len(w_evs) - 1):
                lp = w_evs[k - 1]["lanes"]
                lc = w_evs[k]["lanes"]
                ln = w_evs[k + 1]["lanes"]
                if len(lp) == 1 and len(lc) == 1 and len(ln) == 1 and lp == ln and abs(lc[0] - lp[0]) >= 4:
                    dt_in_ms = (tick_to_sec(int(w_evs[k]["tick"])) - tick_to_sec(int(w_evs[k - 1]["tick"]))) * 1000.0
                    dt_out_ms = (tick_to_sec(int(w_evs[k + 1]["tick"])) - tick_to_sec(int(w_evs[k]["tick"]))) * 1000.0
                    if dt_in_ms < 135.0 and dt_out_ms < 135.0:
                        whip_w += 1
            if whip_w > max_whiplash_4bar:
                max_whiplash_4bar = whip_w

    # Only step down (`5 -> 4`) on genuine Phantom Grind (`>= 2` windows) OR un-smoothed Anchor Whiplash (`>= 3` in a 4-bar window)
    if phantom_grind_wins >= 2 or max_whiplash_4bar >= 3:
        target_d = max(4, cur_d - 1) if cur_d == DEFAULT_INSTRUMENT_DIAL else max(1, cur_d - 1)
        reason_str = (
            f"Phantom Grind ({phantom_grind_wins} windows, {overall_nps:.2f} NPS)"
            if phantom_grind_wins >= 2
            else f"Anchor Whiplash ({max_whiplash_4bar} whiplashes in 4-bar window)"
        )
        return _DialCalibrationResult(target_d, reason_str)

    # Check Expert Bass Blandness (< 15% lane variety over 8+ active bars)
    if rule_key == "BASS" and len(slices) >= 16:
        active_bars = {int(s["tick"]) // bar_t for s in slices}
        if len(active_bars) >= 8:
            lane_counts: dict[int, int] = {}
            for s in slices:
                l0 = int(s["lanes"][0])
                lane_counts[l0] = lane_counts.get(l0, 0) + 1
            top_lane_share = float(max(lane_counts.values())) / float(len(slices))
            variety = 1.0 - top_lane_share
            if variety < 0.15:
                return _DialCalibrationResult(
                    max(cur_d, min(7, cur_d + 1)),
                    f"Expert Bass Blandness ({variety * 100.0:.1f}% lane variety over {len(active_bars)} bars)",
                )

    # Also detect global Missing Hooks when other.wav is strong while Guitar/Keys is sparse (< 0.85 NPS)
    if (
        rule_key in ("GUITAR", "KEYS_5LANE")
        and allow_keys_missing_hook
        and med_other >= 0.020
        and med_other >= 2.0 * max(med_stem, 1e-4)
        and overall_nps < 0.85
        and (rule_key != "KEYS_5LANE" or transkun_secs is None or len(transkun_secs) > len(slices) + 8)
    ):
        missing_hook_wins = max(missing_hook_wins, 2)

    if missing_hook_wins >= 4:
        return _DialCalibrationResult(max(cur_d, min(7, cur_d + 2)), f"Missing Hooks ({missing_hook_wins} un-charted high-energy windows)")
    if missing_hook_wins >= 1:
        return _DialCalibrationResult(max(cur_d, min(7, cur_d + 1)), f"Missing Hooks ({missing_hook_wins} un-charted high-energy windows)")

    return _DialCalibrationResult(cur_d, "Balanced")


def _fast_stem_window_rms(
    audio_path: str,
    n_windows: int,
    window_bounds_sec: list[tuple[float, float]] | None = None,
) -> np.ndarray | None:
    """Compute `n_windows` coarse RMS values from an `.ogg` or `.wav` file, optionally aligned to exact `(t0, t1)` MIDI window bounds."""
    if not audio_path or not os.path.isfile(audio_path) or n_windows <= 0:
        return None
    try:
        info = _sf.info(audio_path)
        total_frames = int(info.frames)
        sr = max(1, int(info.samplerate))
        if total_frames <= 0:
            return None
        if window_bounds_sec:
            # Read once with 8x decimation over chunks and slice exact sample windows so silent fade-out tails
            # never desynchronize late-song MIDI windows from `.ogg` audio energy.
            chunk_f = max(4096, sr * 4)
            sub_chunks: list[np.ndarray] = []
            for blk in _sf.blocks(audio_path, blocksize=chunk_f, overlap=0, dtype="float32", always_2d=True):
                if blk.size == 0:
                    continue
                mono = np.mean(blk, axis=1)
                sub_chunks.append(mono[::8])
            if not sub_chunks:
                return None
            sub_all = np.concatenate(sub_chunks)
            sub_sr = float(sr) / 8.0
            n_sub = int(sub_all.size)
            out_vals: list[float] = []
            for s0, s1 in window_bounds_sec:
                i0 = int(np.clip(round(max(0.0, float(s0)) * sub_sr), 0, max(0, n_sub - 1)))
                i1 = int(np.clip(round(max(float(s0) + 0.05, float(s1)) * sub_sr), i0 + 1, n_sub))
                seg = sub_all[i0:i1]
                out_vals.append(float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0)
            return np.asarray(out_vals, dtype=np.float64)

        step = max(1, total_frames // n_windows)
        rms_vals: list[float] = []
        for blk in _sf.blocks(audio_path, blocksize=step, overlap=0, dtype="float32", always_2d=True):
            if blk.size == 0:
                continue
            mono = np.mean(blk, axis=1)
            # Subsample by 8x for speed (~5 ms per stem)
            sub = mono[::8]
            rms_vals.append(float(np.sqrt(np.mean(sub * sub))))
            if len(rms_vals) >= n_windows:
                break
        if not rms_vals:
            return None
        arr = np.asarray(rms_vals, dtype=np.float64)
        if arr.size < n_windows:
            arr = np.pad(arr, (0, n_windows - arr.size), mode="edge")
        return arr[:n_windows]
    except Exception:
        return None


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(float(sec))))
    return f"{s // 60:02d}:{s % 60:02d}"


def evaluate_human_feel_and_triage(
    midi_path: str,
    out_dir: str | None = None,
    polish_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate `notes.mid` (and optional `.ogg` stems + `.polish_summary.json` in `out_dir`)
    and return:
      - `human_flow_score` (`0.0..100.0%`)
      - `riff_consistency_score` (`0.0..100.0%`)
      - `human_flow_cell` (`"94.6% (Riff: 96.8%)"`)
      - `riff_lock_cell` (`"4 locked / 2 smoothed"` or `"0 locked / 0 smoothed (Clean)"`)
      - `friction_points` (top 3-5 bar ranges `[Bar X-Y | MM:SS | Track] ...`)
      - `recommended_adjustments` (concrete `--<inst>-dial` or `chart_hints.json` guidance)
    """
    resolved_dir = out_dir or (os.path.dirname(os.path.abspath(midi_path)) if midi_path else "")
    if polish_metadata is None and resolved_dir:
        pol_json = os.path.join(resolved_dir, ".polish_summary.json")
        if os.path.isfile(pol_json):
            try:
                with open(pol_json, "r", encoding="utf-8") as pf:
                    polish_metadata = json.load(pf)
            except Exception:
                polish_metadata = None

    if not midi_path or not os.path.isfile(midi_path):
        return {
            "status": "unavailable",
            "riff_consistency_status": "unavailable",
            "human_flow_score": None,
            "strain_score": None,
            "riff_consistency_score": None,
            "analyzed_notes": 0,
            "musical_coverage": 0.0,
            "human_flow_cell": "unavailable",
            "riff_lock_cell": "unavailable",
            "friction_points": [],
            "recommended_adjustments": [],
            "total_repeating_riffs": 0,
            "matched_repeating_riffs": 0,
            "polish_summary": polish_metadata or {},
        }

    try:
        mf = mido.MidiFile(midi_path)
    except Exception as exc:
        return {
            "status": "evaluation_failed",
            "error": str(exc),
            "riff_consistency_status": "evaluation_failed",
            "human_flow_score": None,
            "strain_score": None,
            "riff_consistency_score": None,
            "analyzed_notes": 0,
            "musical_coverage": 0.0,
            "human_flow_cell": "evaluation_failed",
            "riff_lock_cell": "evaluation_failed",
            "friction_points": [],
            "recommended_adjustments": [],
            "total_repeating_riffs": 0,
            "matched_repeating_riffs": 0,
            "polish_summary": polish_metadata or {},
        }

    tpqn = max(1, int(mf.ticks_per_beat))

    # 1. Build Track 0 tempo & meter map (tick -> sec, tick -> bpm, dynamic ticks_per_measure)
    tempo_changes: list[tuple[int, int]] = [(0, 500000)]
    bar_t_eval = max(tpqn, int(round(4.0 * tpqn)))
    found_ts_eval = False
    if mf.tracks:
        abs_t = 0
        for msg in mf.tracks[0]:
            abs_t += int(msg.time)
            if msg.type == "set_tempo":
                tempo_changes.append((abs_t, int(msg.tempo)))
            elif msg.type == "time_signature" and not found_ts_eval:
                ts_num_e = max(1, int(getattr(msg, "numerator", 4)))
                ts_den_e = max(1, int(getattr(msg, "denominator", 4)))
                bar_t_eval = max(tpqn, int(round(ts_num_e * (4.0 * tpqn / float(ts_den_e)))))
                found_ts_eval = True
    win_4bar_eval = 4 * bar_t_eval
    tempo_changes.sort(key=lambda x: x[0])

    seg_ticks: list[int] = []
    seg_secs: list[float] = []
    seg_bpms: list[float] = []
    cur_t = 0
    cur_s = 0.0
    cur_us = 500000
    for t_ev, us_ev in tempo_changes:
        if t_ev > cur_t:
            cur_s += ((t_ev - cur_t) / float(tpqn)) * (cur_us / 1_000_000.0)
            cur_t = t_ev
        cur_us = max(1, us_ev)
        seg_ticks.append(cur_t)
        seg_secs.append(cur_s)
        seg_bpms.append(float(np.clip(60_000_000.0 / float(cur_us), 40.0, 300.0)))

    def _tick_to_sec(tick: int) -> float:
        tv = int(tick)
        idx = max(0, bisect.bisect_right(seg_ticks, tv) - 1)
        t0 = seg_ticks[idx]
        s0 = seg_secs[idx]
        bpm0 = seg_bpms[idx]
        return s0 + ((tv - t0) / float(tpqn)) * (60.0 / bpm0)

    def _tick_to_bpm(tick: int) -> float:
        idx = max(0, bisect.bisect_right(seg_ticks, int(tick)) - 1)
        return seg_bpms[idx]

    # 2. Extract Expert note events per track
    tracks_onsets: dict[str, dict[int, list[int]]] = {}
    drum_toms: dict[int, set[int]] = {}
    drum_toms_2x: dict[int, set[int]] = {}
    pro_keys_shifts: list[tuple[int, int]] = []
    vocal_onset_ticks: list[int] = []
    active_bars_set: set[int] = set()
    max_song_tick = 0

    for trk in mf.tracks:
        trk_name = ""
        abs_t = 0
        for msg in trk:
            abs_t += int(msg.time)
            if msg.type == "track_name":
                trk_name = str(msg.name).strip()
                break
        if not trk_name:
            continue
        abs_t = 0
        for msg in trk:
            abs_t += int(msg.time)
            if abs_t > max_song_tick:
                max_song_tick = abs_t
            if msg.type == "note_on" and int(msg.velocity) > 0:
                p = int(msg.note)
                if trk_name in ("PART GUITAR", "PART BASS", "PART KEYS", "PART DRUMS", "PART DRUMS_2X"):
                    if 96 <= p <= 100:
                        tracks_onsets.setdefault(trk_name, {}).setdefault(abs_t, []).append(p - 96)
                        active_bars_set.add(abs_t // bar_t_eval)
                    elif trk_name == "PART DRUMS" and 110 <= p <= 112:
                        drum_toms.setdefault(abs_t, set()).add(p)
                    elif trk_name == "PART DRUMS_2X" and 110 <= p <= 112:
                        drum_toms_2x.setdefault(abs_t, set()).add(p)
                elif trk_name == "PART REAL_KEYS_X":
                    if 48 <= p <= 72:
                        tracks_onsets.setdefault(trk_name, {}).setdefault(abs_t, []).append(p)
                        active_bars_set.add(abs_t // bar_t_eval)
                    elif p in PRO_KEYS_VALID_WHITE_KEY_SHIFTS or p in (0, 2, 4, 5, 7, 9):
                        pro_keys_shifts.append((abs_t, p))
                elif trk_name in ("PART VOCALS", "HARM1", "HARM2"):
                    if 36 <= p <= 84 or p in (96, 97):
                        vocal_onset_ticks.append(abs_t)
                        active_bars_set.add(abs_t // bar_t_eval)

    if "PART DRUMS" not in tracks_onsets and "PART DRUMS_2X" in tracks_onsets:
        tracks_onsets["PART DRUMS"] = tracks_onsets.pop("PART DRUMS_2X")
        drum_toms = drum_toms_2x
    else:
        tracks_onsets.pop("PART DRUMS_2X", None)

    analyzed_notes = (
        sum(len(v) for k, v in tracks_onsets.items() if k in ("PART GUITAR", "PART BASS", "PART KEYS", "PART DRUMS"))
        + len(tracks_onsets.get("PART REAL_KEYS_X", {}))
        + len(set(vocal_onset_ticks))
    )
    if analyzed_notes == 0:
        return {
            "status": "insufficient_data",
            "riff_consistency_status": "insufficient_data",
            "human_flow_score": None,
            "strain_score": None,
            "riff_consistency_score": None,
            "analyzed_notes": 0,
            "musical_coverage": 0.0,
            "human_flow_cell": "insufficient_data",
            "riff_lock_cell": "insufficient_data",
            "friction_points": [],
            "recommended_adjustments": [],
            "total_repeating_riffs": 0,
            "matched_repeating_riffs": 0,
            "polish_summary": polish_metadata or {},
        }

    duration_sec = max(10.0, _tick_to_sec(max_song_tick))
    total_bars = max(1, (max_song_tick // bar_t_eval) + 1)
    musical_coverage = round(min(1.0, float(len(active_bars_set)) / float(max(1, total_bars))), 4)

    # 3. Riff Consistency & Biomechanical Smoothness evaluation
    riff_scores: list[float] = []
    total_riffs_found = 0
    matched_riffs_found = 0
    whiplash_total = 0
    total_5lane_onsets = 0
    friction_candidates: list[tuple[float, str]] = []
    recommendations: list[str] = []

    # Optional fast bar-synchronous stem chroma cache for pitch-verified strided riff evaluation
    stem_bar_chroma_cache: dict[str, np.ndarray | None] = {}
    _ogg_chroma_by_path: dict[str, np.ndarray | None] = {}
    if resolved_dir and os.path.isdir(resolved_dir) and total_bars >= 4:
        _trk_to_ogg = {
            "PART GUITAR": ("guitar.ogg", "song.ogg"),
            "PART BASS": ("bass.ogg", "guitar.ogg", "song.ogg"),
            "PART KEYS": ("keys.ogg", "song.ogg"),
        }
        for _tn, _oggs in _trk_to_ogg.items():
            if not tracks_onsets.get(_tn):
                continue
            for _ofn in _oggs:
                _op = os.path.join(resolved_dir, _ofn)
                if os.path.isfile(_op) and os.path.getsize(_op) > 8192:
                    _norm_op = os.path.normcase(os.path.abspath(_op))
                    if _norm_op not in _ogg_chroma_by_path:
                        _ogg_chroma_by_path[_norm_op] = compute_bar_synchronous_chroma(
                            _op,
                            total_ticks=max_song_tick,
                            tick_to_sec_fn=_tick_to_sec,
                            ticks_per_measure=bar_t_eval,
                        )
                    _bch = _ogg_chroma_by_path[_norm_op]
                    if _bch is not None:
                        stem_bar_chroma_cache[_tn] = _bch
                        break

    for trk_name in ("PART GUITAR", "PART BASS", "PART KEYS"):
        onsets_map = tracks_onsets.get(trk_name, {})
        if not onsets_map:
            continue
        s_ticks = sorted(onsets_map.keys())
        total_5lane_onsets += len(s_ticks)
        slice_dicts = [{"tick": t, "lanes": sorted(set(onsets_map[t])), "pitches": []} for t in s_ticks]
        trk_bar_chroma = stem_bar_chroma_cache.get(trk_name)

        # 1-bar-strided 4-bar (with 2-bar fallback) bar-chroma-verified repeating riff evaluation
        by_bar_sd: dict[int, list[dict[str, Any]]] = {}
        for sd in slice_dicts:
            by_bar_sd.setdefault(int(sd["tick"]) // bar_t_eval, []).append(sd)
        max_bar_trk = max(by_bar_sd.keys()) if by_bar_sd else 0

        trk_riffs_found = 0
        for win_bars, min_on_w in ((4, MIN_RIFF_ONSETS), (2, max(4, MIN_RIFF_ONSETS - 2))):
            if win_bars == 2 and trk_riffs_found > 0:
                break
            strided_wins: list[tuple[int, list[dict[str, Any]]]] = []
            for b_start in range(0, max(0, max_bar_trk - win_bars + 2)):
                w_evs_s: list[dict[str, Any]] = []
                for mb in range(b_start, b_start + win_bars):
                    w_evs_s.extend(by_bar_sd.get(mb, []))
                if len(w_evs_s) >= min_on_w:
                    strided_wins.append((b_start, w_evs_s))

            chroma_sim_mat: np.ndarray | None = None
            chroma_valid_norm: np.ndarray | None = None
            n_sw = len(strided_wins)
            if trk_bar_chroma is not None and n_sw >= 2:
                c_cols = int(trk_bar_chroma.shape[1])
                c_dim = int(trk_bar_chroma.shape[0]) * int(win_bars)
                unit_vecs = np.zeros((n_sw, c_dim), dtype=np.float64)
                chroma_valid_norm = np.zeros(n_sw, dtype=bool)
                for wi_idx, (bw_s, _) in enumerate(strided_wins):
                    if bw_s + win_bars <= c_cols:
                        vw = np.asarray(trk_bar_chroma[:, bw_s : bw_s + win_bars], dtype=np.float64).ravel()
                        nw = float(np.linalg.norm(vw))
                        if nw >= 1e-9:
                            unit_vecs[wi_idx] = vw / nw
                            chroma_valid_norm[wi_idx] = True
                if np.any(chroma_valid_norm):
                    chroma_sim_mat = unit_vecs @ unit_vecs.T

            used_pair_bars: set[tuple[int, int]] = set()
            for ia in range(n_sw):
                ba, wa = strided_wins[ia]
                sa = ba * bar_t_eval
                for ib in range(ia + 1, n_sw):
                    bb, wb = strided_wins[ib]
                    if bb < ba + win_bars:
                        continue
                    # Fast O(1) chroma prefilter (conservative 0.799999 margin; exact check runs below)
                    if (
                        chroma_sim_mat is not None
                        and chroma_valid_norm is not None
                        and chroma_valid_norm[ia]
                        and chroma_valid_norm[ib]
                        and float(chroma_sim_mat[ia, ib]) < 0.799999
                    ):
                        continue
                    # Avoid double-counting shifted copies of the exact same aligned riff pair
                    if any(abs(ba - pa) < win_bars and abs(bb - pb) < win_bars for pa, pb in used_pair_bars):
                        continue
                    sb = bb * bar_t_eval
                    jac, prs = _match_window_onsets(wa, sa, wb, sb)
                    if jac < RHYTHM_JACCARD_MIN or not prs:
                        continue
                    card_match = sum(
                        1 for ic, it in prs if (len(wa[ic]["lanes"]) > 1) == (len(wb[it]["lanes"]) > 1)
                    )
                    if float(card_match) / float(len(prs)) < 0.80:
                        continue
                    lsim, ex_r = _compute_lane_similarity(wa, wb, prs)
                    if trk_bar_chroma is not None and (bb + win_bars) <= trk_bar_chroma.shape[1]:
                        va_c = trk_bar_chroma[:, ba : ba + win_bars].ravel()
                        vb_c = trk_bar_chroma[:, bb : bb + win_bars].ravel()
                        c_sim = _cosine_similarity(va_c, vb_c)
                        if c_sim < 0.80:
                            continue
                        is_genuine_riff = (lsim >= 0.35)
                    else:
                        is_genuine_riff = (lsim >= 0.60)
                    if is_genuine_riff:
                        used_pair_bars.add((ba, bb))
                        trk_riffs_found += 1
                        total_riffs_found += 1
                        if ex_r >= 0.85 or lsim >= 0.85:
                            matched_riffs_found += 1
                        riff_scores.append(max(lsim, ex_r) * 100.0)

        wins: dict[int, list[dict[str, Any]]] = {}
        for sd in slice_dicts:
            wins.setdefault(int(sd["tick"]) // win_4bar_eval, []).append(sd)

        # Measure true 4-bar 4-fret hand-box shift density (`GRYB` <-> `RYBO` or `>= 3`-lane leaps) & anchor whiplash
        # Skip 4-fret guitar neck box-shift penalties on 5-lane PART KEYS (5 stationary fingers on G-R-Y-B-O).
        if trk_name == "PART KEYS":
            continue
        for w_id, w_evs in wins.items():
            if len(w_evs) < 6:
                continue
            shifts_w = 0
            whip_w = 0
            first_l = w_evs[0]["lanes"]
            hand_anchor = 1 if (max(first_l) >= 4 and min(first_l) >= 1) else 0
            for k in range(1, len(w_evs)):
                lp = w_evs[k - 1]["lanes"]
                lc = w_evs[k]["lanes"]
                new_anchor = hand_anchor
                if max(lc) > hand_anchor + 3:
                    new_anchor = max(lc) - 3
                if min(lc) < new_anchor:
                    new_anchor = min(lc)
                box_shifted = new_anchor != hand_anchor
                hand_anchor = new_anchor
                root_leap = abs(int(min(lc)) - int(min(lp)))
                if box_shifted or root_leap >= 3:
                    shifts_w += 1
                if k + 1 < len(w_evs):
                    ln = w_evs[k + 1]["lanes"]
                    if len(lp) == 1 and len(lc) == 1 and len(ln) == 1 and lp == ln and abs(lc[0] - lp[0]) >= 4:
                        dt_in = _ticks_to_ms(w_evs[k - 1]["tick"], w_evs[k]["tick"], _tick_to_bpm)
                        dt_out = _ticks_to_ms(w_evs[k]["tick"], w_evs[k + 1]["tick"], _tick_to_bpm)
                        if dt_in < 135.0 and dt_out < 135.0:
                            whip_w += 1
                            whiplash_total += 1
            if whip_w > 0 or shifts_w >= 14:
                b0 = w_id * 4 + 1
                b1 = b0 + 3
                sec0 = _tick_to_sec(w_id * win_4bar_eval)
                sev = float(whip_w * 4.0 + shifts_w * 0.5)
                friction_candidates.append(
                    (
                        sev,
                        f"[Bar {b0}–{b1} | {_fmt_mmss(sec0)} | {trk_name}] High hand-shift density ({shifts_w} wide jumps, {whip_w} anchor whiplash)",
                    )
                )

    # Check PART BASS Expert Bass Blandness (< 15% lane variety over 8+ active bars)
    bass_onsets = tracks_onsets.get("PART BASS", {})
    if len(bass_onsets) >= 24:
        b_ticks = sorted(bass_onsets.keys())
        b_bars = sorted({t // bar_t_eval for t in b_ticks})
        if len(b_bars) >= 8:
            l_counts: dict[int, int] = {}
            for t in b_ticks:
                l0 = int(min(bass_onsets[t]))
                l_counts[l0] = l_counts.get(l0, 0) + 1
            top_share = float(max(l_counts.values())) / float(len(b_ticks))
            if (1.0 - top_share) < 0.15:
                b0 = b_bars[0] + 1
                b1 = min(b_bars[-1] + 1, b0 + 7)
                sec0 = _tick_to_sec((b0 - 1) * bar_t_eval)
                friction_candidates.append(
                    (
                        6.5,
                        f"[Bar {b0}–{b1} | {_fmt_mmss(sec0)} | PART BASS] Expert Bass Blandness ({(1.0 - top_share) * 100.0:.1f}% lane variety < 15%)",
                    )
                )
                recommendations.append("--bass-dial 6 (increase Expert bass lane variety and harmonic movement)")

    # Check PART DRUMS sustained kick fatigue (>= 3.2 kicks/sec over 8 bars) & micro-stutters
    drum_onsets = tracks_onsets.get("PART DRUMS", {})
    drum_stutters = 0
    if drum_onsets:
        d_ticks = sorted(drum_onsets.keys())
        snare_t = [t for t in d_ticks if 1 in drum_onsets[t]]
        for i_s in range(1, len(snare_t) - 1):
            dt_ms = _ticks_to_ms(snare_t[i_s - 1], snare_t[i_s], _tick_to_bpm)
            if 65.0 <= dt_ms <= 110.0:
                prev_ms = _ticks_to_ms(snare_t[i_s - 2], snare_t[i_s - 1], _tick_to_bpm) if i_s >= 2 else 9999.0
                next_ms = _ticks_to_ms(snare_t[i_s], snare_t[i_s + 1], _tick_to_bpm)
                if prev_ms >= 2.5 * dt_ms and next_ms >= 2.5 * dt_ms:
                    drum_stutters += 1

        kicks_by_bar: dict[int, int] = {}
        for t in d_ticks:
            if 0 in drum_onsets[t]:
                b_i = t // bar_t_eval
                kicks_by_bar[b_i] = kicks_by_bar.get(b_i, 0) + 1
        for b_start in range(0, max(1, total_bars - 7), 4):
            k_sum = sum(kicks_by_bar.get(b_start + off, 0) for off in range(8))
            t0 = b_start * bar_t_eval
            t1 = (b_start + 8) * bar_t_eval
            win_sec = max(1.0, _tick_to_sec(t1) - _tick_to_sec(t0))
            k_nps = float(k_sum) / win_sec
            if k_sum >= 60 and k_nps >= 3.22:
                friction_candidates.append(
                    (
                        float(k_nps * 2.5),
                        f"[Bar {b_start + 1}–{b_start + 8} | {_fmt_mmss(_tick_to_sec(t0))} | PART DRUMS] Sustained kick fatigue ({k_nps:.2f} kicks/sec >= 3.2)",
                    )
                )
                if not any("--drums-dial" in r for r in recommendations):
                    recommendations.append("--drums-dial 4 (reduce sustained 1X kick density)")

    drum_playability_rep: dict[str, Any] = {
        "status": "no_drums" if not drum_onsets else "unavailable",
        "drum_flow_score": None,
        "drum_flow_cell": "N/A (no drums)" if not drum_onsets else "unavailable",
        "friction_points": [],
        "recommendations": [],
        "highway_strips": [],
    }
    if drum_onsets:
        try:
            drum_playability_rep = evaluate_drum_playability(midi_path, out_dir=resolved_dir)
            has_existing_kfat = any("Sustained kick fatigue" in desc for _, desc in friction_candidates)
            for sev_d, desc_d in drum_playability_rep.get("friction_candidates", [])[:3]:
                if has_existing_kfat and "KFAT=" in desc_d and "XOVR=" not in desc_d and "WHIP=" not in desc_d and "TELE=" not in desc_d:
                    continue
                friction_candidates.append((float(sev_d), str(desc_d)))
            for rec_d in drum_playability_rep.get("recommendations", []):
                if rec_d.startswith("--drums-dial") and any(r.startswith("--drums-dial") for r in recommendations):
                    continue
                if rec_d not in recommendations:
                    recommendations.append(rec_d)
        except Exception as exc_dp:
            drum_playability_rep = {
                **drum_playability_rep,
                "status": "evaluation_failed",
                "drum_flow_cell": "evaluation_failed",
                "error": str(exc_dp),
            }

    # Check PART REAL_KEYS_X tight range shifts (< 250 ms)
    if len(pro_keys_shifts) >= 2:
        pro_keys_shifts.sort(key=lambda x: x[0])
        for i_sh in range(1, len(pro_keys_shifts)):
            t_prev, p_prev = pro_keys_shifts[i_sh - 1]
            t_cur, p_cur = pro_keys_shifts[i_sh]
            if p_cur == p_prev:
                continue
            dt_ms = _ticks_to_ms(t_prev, t_cur, _tick_to_bpm)
            if dt_ms < 250.0:
                b_num = (t_cur // bar_t_eval) + 1
                friction_candidates.append(
                    (
                        8.0,
                        f"[Bar {b_num}–{b_num + 1} | {_fmt_mmss(_tick_to_sec(t_cur))} | PART REAL_KEYS_X] Tight Pro Keys range shift ({dt_ms:.0f} ms < 250 ms)",
                    )
                )

    has_fk_tracks = any(k in tracks_onsets for k in ("PART GUITAR", "PART BASS", "PART KEYS")) or bool(pro_keys_shifts)
    fret_keys_rep: dict[str, Any] = {
        "status": "no_tracks" if not has_fk_tracks else "unavailable",
        "guitar_flow_score": None,
        "bass_flow_score": None,
        "keys_5lane_flow_score": None,
        "pro_keys_flow_score": None,
        "flow_cells": {},
        "friction_points": [],
        "recommendations": [],
        "highway_strips": [],
    }
    if has_fk_tracks:
        try:
            fret_keys_rep = evaluate_fret_and_keys_playability(midi_path)
            existing_shift_trks = {
                trk_nm
                for trk_nm in ("PART GUITAR", "PART BASS", "PART KEYS", "PART REAL_KEYS_X")
                if any(
                    trk_nm in desc
                    and ("High hand-shift density" in desc or "Tight Pro Keys range shift" in desc)
                    for _, desc in friction_candidates
                )
            }
            fk_added = 0
            for sev_fk, desc_fk in fret_keys_rep.get("friction_candidates", []):
                if float(sev_fk) < 6.0 or fk_added >= 2:
                    continue
                if any(t_nm in desc_fk for t_nm in existing_shift_trks) and ("TSHF=" in desc_fk or "TELE=" in desc_fk or "WHIP=" in desc_fk):
                    continue
                friction_candidates.append((float(sev_fk), str(desc_fk)))
                fk_added += 1
            for rec_fk in fret_keys_rep.get("recommendations", []):
                if rec_fk not in recommendations:
                    recommendations.append(rec_fk)
        except Exception as exc_fk:
            fret_keys_rep = {
                **fret_keys_rep,
                "status": "evaluation_failed",
                "error": str(exc_fk),
            }

    # 4. Optional Stem RMS inspection for Missing Hooks & Phantom Grind (aligned to exact Track-0 MIDI window seconds)
    if resolved_dir and os.path.isdir(resolved_dir):
        n_wins = max(4, total_bars // 4)
        win_bounds_sec = [
            (_tick_to_sec(w_i * win_4bar_eval), _tick_to_sec((w_i + 1) * win_4bar_eval))
            for w_i in range(n_wins)
        ]
        other_ogg_cand = os.path.join(resolved_dir, "other.ogg")
        if not os.path.isfile(other_ogg_cand):
            other_ogg_cand = os.path.join(resolved_dir, "song.ogg")
        other_rms = _fast_stem_window_rms(other_ogg_cand, n_wins, window_bounds_sec=win_bounds_sec)
        med_o, _ = _compute_active_stem_median(other_rms) if other_rms is not None else (0.0, 0.0)
        transkun_secs_triage = _load_transkun_note_onset_secs(resolved_dir)
        # Detect rhythm_split bass mode and Pre-Chart Blueprint bass-in-guitar / companion spans so
        # PART BASS is not falsely flagged for Phantom Grind when bass.ogg was muted by the stemmer
        bass_is_rhythm_split = False
        bass_exempt_spans: list[tuple[int, int]] = []
        for meta_fn in ("_resolved_chart_hints.json", ".polish_summary.json"):
            meta_p = os.path.join(resolved_dir, meta_fn)
            if os.path.isfile(meta_p):
                try:
                    with open(meta_p, "r", encoding="utf-8") as mf_h:
                        md_obj = json.load(mf_h)
                    if str(md_obj.get("bass_mode", md_obj.get("bass", ""))).strip().lower() == "rhythm_split":
                        bass_is_rhythm_split = True
                    for sp in md_obj.get("companion_bass_bar_spans") or []:
                        if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                            bass_exempt_spans.append((int(sp[0]), int(sp[1])))
                    abp = md_obj.get("acoustic_blueprint") or {}
                    if isinstance(abp, dict):
                        for sp in abp.get("bass_in_guitar_spans") or []:
                            if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                                bass_exempt_spans.append((int(sp[0]), int(sp[1])))
                except Exception:
                    pass
        if isinstance(polish_metadata, dict):
            if str(polish_metadata.get("bass_mode", "")).strip().lower() == "rhythm_split":
                bass_is_rhythm_split = True
            for sp in polish_metadata.get("companion_bass_bar_spans") or []:
                if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                    bass_exempt_spans.append((int(sp[0]), int(sp[1])))
            abp_m = polish_metadata.get("acoustic_blueprint") or {}
            if isinstance(abp_m, dict):
                for sp in abp_m.get("bass_in_guitar_spans") or []:
                    if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                        bass_exempt_spans.append((int(sp[0]), int(sp[1])))

        stem_map = {
            "PART GUITAR": ("guitar.ogg", "--guitar-dial"),
            "PART BASS": ("guitar.ogg" if bass_is_rhythm_split else "bass.ogg", "--bass-dial"),
            "PART KEYS": ("keys.ogg", "--keys-dial"),
        }
        for trk_name, (ogg_fn, dial_flag) in stem_map.items():
            onsets_map = tracks_onsets.get(trk_name, {})
            if not onsets_map:
                continue
            stem_rms = _fast_stem_window_rms(
                os.path.join(resolved_dir, ogg_fn), n_wins, window_bounds_sec=win_bounds_sec
            )
            if stem_rms is None:
                continue
            med_s, act_ratio_s = _compute_active_stem_median(stem_rms)
            if med_s <= 1e-4:
                continue
            allow_missing_hook = (trk_name != "PART KEYS") or (act_ratio_s >= 0.15)
            for w_i in range(n_wins):
                w_t0 = w_i * win_4bar_eval
                w_t1 = (w_i + 1) * win_4bar_eval
                s_w0, s_w1 = win_bounds_sec[w_i]
                win_sec = max(1.0, s_w1 - s_w0)
                n_in_win = sum(1 for t in onsets_map if w_t0 <= t < w_t1)
                nps_w = float(n_in_win) / win_sec
                b0 = w_i * 4 + 1
                b1 = b0 + 3
                eff_s_rms = float(stem_rms[w_i])
                if trk_name in ("PART GUITAR", "PART KEYS") and other_rms is not None and w_i < len(other_rms):
                    # Account for legitimate quiet-stem riff rescue from other.wav / piano-folded song.ogg
                    if med_o > 1e-4 and float(other_rms[w_i]) >= 0.85 * med_o:
                        eff_s_rms = max(eff_s_rms, 0.55 * float(other_rms[w_i]))
                if nps_w > 3.5 and eff_s_rms < 0.30 * med_s:
                    if trk_name == "PART BASS" and any(b0 <= sp1 and b1 >= sp0 for sp0, sp1 in bass_exempt_spans):
                        continue
                    friction_candidates.append(
                        (
                            7.0,
                            f"[Bar {b0}–{b1} | {_fmt_mmss(_tick_to_sec(w_t0))} | {trk_name}] Phantom Grind ({nps_w:.1f} NPS while stem RMS < 0.30x median)",
                        )
                    )
                    rec_str = f"{dial_flag} 4 (raise onset threshold to suppress quiet-stem grind)"
                    if rec_str not in recommendations:
                        recommendations.append(rec_str)
                elif allow_missing_hook and n_in_win == 0 and w_i >= 1 and w_i < n_wins - 1:
                    if trk_name == "PART KEYS" and transkun_secs_triage is not None:
                        s_w0 = _tick_to_sec(w_t0)
                        s_w1 = _tick_to_sec(w_t1)
                        if not any(s_w0 <= ts < s_w1 for ts in transkun_secs_triage):
                            continue
                    if stem_rms[w_i] >= 0.008 and stem_rms[w_i] >= 1.8 * med_s:
                        friction_candidates.append(
                            (
                                6.0,
                                f"[Bar {b0}–{b1} | {_fmt_mmss(_tick_to_sec(w_t0))} | {trk_name}] Missing Hook (stem RMS {stem_rms[w_i] / max(med_s, 1e-6):.2f}x median while chart rests)",
                            )
                        )
                        rec_str = f"{dial_flag} 6 (recover high-energy hook notes)"
                        if rec_str not in recommendations:
                            recommendations.append(rec_str)
                    elif trk_name == "PART GUITAR" and other_rms is not None:
                        if med_o > 1e-4 and other_rms[w_i] >= 0.008 and other_rms[w_i] >= 1.8 * med_o and stem_rms[w_i] < 0.35 * med_s:
                            friction_candidates.append(
                                (
                                    5.5,
                                    f"[Bar {b0}–{b1} | {_fmt_mmss(_tick_to_sec(w_t0))} | {trk_name}] Missing Hook (other.ogg RMS {other_rms[w_i] / med_o:.2f}x median while guitar rests)",
                                )
                            )

    friction_candidates.sort(key=lambda x: (-x[0], x[1]))
    top_friction = [desc for _, desc in friction_candidates[:5]]
    if not recommendations:
        recommendations.append("No dial changes needed (all tracks balanced at current dials).")

    whiplash_denom = max(1, total_5lane_onsets + len(drum_onsets))
    whiplash_rate = float(whiplash_total + drum_stutters) / float(whiplash_denom)
    ergo_score = float(np.clip(100.0 - (whiplash_rate * 450.0) - (len(top_friction) * 1.15), 65.0, 100.0))
    strain_score = round(ergo_score, 2)

    if riff_scores:
        riff_consistency_val = float(np.clip(np.mean(riff_scores), 0.0, 100.0))
        riff_consistency_score: float | None = round(riff_consistency_val, 2)
        riff_consistency_status = "ok"
        human_flow_val = float(np.clip(0.60 * ergo_score + 0.40 * riff_consistency_val, 0.0, 100.0))
        human_flow_score: float | None = round(human_flow_val, 2)
        human_flow_cell = f"{human_flow_score:.1f}% (Riff: {riff_consistency_score:.1f}%)"
    else:
        riff_consistency_score = None
        riff_consistency_status = "insufficient_data"
        human_flow_score = None
        human_flow_cell = f"Ergo: {strain_score:.1f}% (Riff: insufficient_data)"

    if isinstance(polish_metadata, dict) and any(
        k in polish_metadata
        for k in (
            "locked_windows_count",
            "smoothed_notes_count",
            "total_riffs_locked",
            "total_stutters_smoothed",
            "riffs_locked",
            "stutters_smoothed",
        )
    ):
        l_cnt = int(
            polish_metadata.get(
                "locked_windows_count",
                polish_metadata.get("total_riffs_locked", polish_metadata.get("riffs_locked", 0)),
            )
        )
        s_cnt = int(
            polish_metadata.get(
                "smoothed_notes_count",
                polish_metadata.get("total_stutters_smoothed", polish_metadata.get("stutters_smoothed", 0)),
            )
        )
        if l_cnt == 0 and s_cnt == 0:
            riff_lock_cell = "0 locked / 0 smoothed (Clean)"
        else:
            riff_lock_cell = f"{l_cnt} locked / {s_cnt} smoothed"
    else:
        if total_riffs_found > 0:
            riff_lock_cell = f"{matched_riffs_found}/{total_riffs_found} riffs"
        else:
            riff_lock_cell = "insufficient_data"

    return {
        "status": "ok",
        "riff_consistency_status": riff_consistency_status,
        "human_flow_score": human_flow_score,
        "strain_score": strain_score,
        "riff_consistency_score": riff_consistency_score,
        "analyzed_notes": analyzed_notes,
        "musical_coverage": musical_coverage,
        "human_flow_cell": human_flow_cell,
        "riff_lock_cell": riff_lock_cell,
        "drum_flow_score": drum_playability_rep.get("drum_flow_score"),
        "drum_flow_cell": str(drum_playability_rep.get("drum_flow_cell", "unavailable")),
        "drum_playability": drum_playability_rep,
        "guitar_flow_score": fret_keys_rep.get("guitar_flow_score"),
        "bass_flow_score": fret_keys_rep.get("bass_flow_score"),
        "keys_5lane_flow_score": fret_keys_rep.get("keys_5lane_flow_score"),
        "pro_keys_flow_score": fret_keys_rep.get("pro_keys_flow_score"),
        "fret_keys_flow_cells": fret_keys_rep.get("flow_cells", {}),
        "fret_keys_playability": fret_keys_rep,
        "friction_points": top_friction,
        "recommended_adjustments": recommendations,
        "total_repeating_riffs": total_riffs_found,
        "matched_repeating_riffs": matched_riffs_found,
        "polish_summary": polish_metadata or {},
    }


def write_charter_notes_md(
    out_dir: str,
    song_title: str,
    polish_summary: dict[str, Any] | None,
    feel_report: dict[str, Any] | None,
    song_ini_tiers: dict[str, int] | None = None,
) -> str:
    """
    Persist `.polish_summary.json` and write `CHARTER_NOTES.md` inside `out_dir`.
    Returns the path to `CHARTER_NOTES.md`.
    """
    os.makedirs(out_dir, exist_ok=True)
    pol = dict(polish_summary or {})
    locked_n = int(
        pol.get("locked_windows_count")
        or pol.get("total_riffs_locked")
        or pol.get("riffs_locked")
        or 0
    )
    snapped_n = int(
        pol.get("snapped_notes_count")
        or pol.get("total_notes_snapped")
        or pol.get("notes_snapped")
        or 0
    )
    smoothed_n = int(
        pol.get("smoothed_notes_count")
        or pol.get("total_stutters_smoothed")
        or pol.get("stutters_smoothed")
        or 0
    )
    pol.setdefault("locked_windows_count", locked_n)
    pol.setdefault("snapped_notes_count", snapped_n)
    pol.setdefault("smoothed_notes_count", smoothed_n)

    pol_path = os.path.join(out_dir, ".polish_summary.json")
    try:
        with open(pol_path, "w", encoding="utf-8") as pf:
            json.dump(pol, pf, indent=2)
    except Exception:
        pass

    if feel_report is None:
        midi_cand = os.path.join(out_dir, "notes.mid")
        feel_report = evaluate_human_feel_and_triage(midi_cand, out_dir=out_dir, polish_metadata=pol)

    tiers = song_ini_tiers or {}
    tiers_str = (
        ", ".join(f"`{k}={v}`" for k, v in tiers.items())
        if tiers
        else "`diff_band=2`"
    )

    details_list: list[str] = list(pol.get("details", []))
    per_inst = pol.get("per_instrument", {})
    if isinstance(per_inst, dict) and not details_list:
        for inst_k, inst_d in per_inst.items():
            if isinstance(inst_d, dict):
                for d_line in inst_d.get("details", []):
                    details_list.append(f"**{inst_k.upper()}**: {d_line}")

    auto_dial_adj = pol.get("auto_dial_adjustments", {})
    comp_bass_spans = pol.get("companion_bass_bar_spans") or []
    acoustic_bp_md = pol.get("acoustic_blueprint") or {}
    rhy_det_md = pol.get("rhythm_guitar_detection") or {}

    hf_score = feel_report.get("human_flow_score")
    strain_sc = feel_report.get("strain_score")
    rc_score = feel_report.get("riff_consistency_score")
    hf_str = (
        f"{float(hf_score):.1f}%"
        if isinstance(hf_score, (int, float))
        else str(feel_report.get("riff_consistency_status") or feel_report.get("status") or "insufficient_data")
    )
    strain_str = f"{float(strain_sc):.1f}%" if isinstance(strain_sc, (int, float)) else str(feel_report.get("status", "unavailable"))
    rc_str = (
        f"{float(rc_score):.1f}%"
        if isinstance(rc_score, (int, float))
        else str(feel_report.get("riff_consistency_status") or feel_report.get("status") or "insufficient_data")
    )
    analyzed_n = int(feel_report.get("analyzed_notes", 0))
    cov_pct = float(feel_report.get("musical_coverage", 0.0)) * 100.0
    rep_motifs = int(feel_report.get("total_repeating_riffs", 0))

    lines = [
        f"# Charter Notes & Human-Feel Report — {song_title}",
        "",
        "## 1. Human-Feel & Complexity Summary",
        f"- **Evaluation Status:** `{feel_report.get('status', 'ok')}` (`{analyzed_n}` analyzed onsets, `{cov_pct:.1f}%` bar coverage, `{rep_motifs}` repeated motif pairs)",
        f"- **Human Flow %:** `{hf_str}` (Biomechanical Strain Score: `{strain_str}`)",
        f"- **Riff Consistency:** `{rc_str}`",
        f"- **Scoreboard Summary (Human Flow % | Riff Lock):** `{feel_report.get('human_flow_cell', 'unavailable')}` | `{feel_report.get('riff_lock_cell', 'unavailable')}`",
        f"- **Computed `song.ini` Tiers (`0..6`):** {tiers_str}",
    ]
    if comp_bass_spans:
        spans_fmt = ", ".join(
            f"Bar {int(b0)}" if int(b0) == int(b1) else f"Bars {int(b0)}–{int(b1)}"
            for b0, b1 in comp_bass_spans
        )
        lines.append(f"- **Companion Bass Handoff Bars:** `{spans_fmt}`")
    if isinstance(rhy_det_md, dict) and rhy_det_md.get("requested"):
        rhy_status = "Emitted `PART RHYTHM`" if rhy_det_md.get("emitted") else "Auto-skipped `PART RHYTHM`"
        rhy_src = str(rhy_det_md.get("source") or "none")
        rhy_reason = str(rhy_det_md.get("reason") or "").strip()
        rhy_detail = f" (`{rhy_src}` — {rhy_reason})" if rhy_reason else f" (`{rhy_src}`)"
        lines.append(f"- **Lead / Rhythm Guitar Detection:** {rhy_status}{rhy_detail}")
    if isinstance(acoustic_bp_md, dict) and acoustic_bp_md.get("active_rules"):
        def _fmt_bp_spans(sp_list: list) -> str:
            return ", ".join(
                f"Bar {int(s[0])}" if int(s[0]) == int(s[1]) else f"Bars {int(s[0])}–{int(s[1])}"
                for s in sp_list
                if isinstance(s, (list, tuple)) and len(s) >= 2
            )

        bp_rules_str = ", ".join(str(r) for r in acoustic_bp_md.get("active_rules", []))
        lines.append(
            f"- **Pre-Chart Acoustic Blueprint:** `{acoustic_bp_md.get('song_archetype', 'standard_band')}` "
            f"(Active rules: `{bp_rules_str}`)"
        )
        bg_sp_md = acoustic_bp_md.get("bass_in_guitar_spans") or []
        if bg_sp_md:
            lines.append(
                f"  - **Bass-in-Guitar Sub-180 Hz Recovery:** `{int(acoustic_bp_md.get('bass_in_guitar_bar_count', 0))}` bars (`{_fmt_bp_spans(bg_sp_md)}`)"
            )
        cw_sp_md = acoustic_bp_md.get("compressed_wall_spans") or []
        if cw_sp_md:
            lines.append(
                f"  - **Compressed Loud-Wall Guitar:** `{int(acoustic_bp_md.get('compressed_wall_bar_count', 0))}` bars (`{_fmt_bp_spans(cw_sp_md)}`)"
            )
        qv_sp_md = acoustic_bp_md.get("quiet_valley_spans") or []
        if qv_sp_md:
            lines.append(
                f"  - **Quiet Dynamic Valleys:** `{int(acoustic_bp_md.get('quiet_valley_bar_count', 0))}` bars (`{_fmt_bp_spans(qv_sp_md)}`)"
            )
    lines.extend(
        [
            "",
            "## 2. Closed-Loop Auto-Polish Actions Applied",
            f"- **Repeating 4-Bar Riffs Locked:** `{locked_n}` window(s) (`{snapped_n}` note/chord lane assignments snapped)",
            f"- **Biomechanical Micro-Stutters / Whiplashes Smoothed:** `{smoothed_n}` note(s)",
        ]
    )
    if auto_dial_adj:
        lines.append(f"- **Closed-Loop `--auto-dial` Adjustments:** `{auto_dial_adj}`")
    if details_list:
        lines.append("")
        lines.append("### Detailed Polish Log")
        for item in details_list[:15]:
            lines.append(f"- {item}")
    else:
        lines.append("- No Riff-Lock or Micro-Stutter changes required (source transcription already clean).")

    lines.extend(
        [
            "",
            "## 3. Moonscraper / YARG Review Checkpoints",
        ]
    )
    f_pts = list(feel_report.get("friction_points") or [])
    if f_pts:
        for fp in f_pts[:3]:
            lines.append(f"- {fp}")
    else:
        lines.append("- No high-friction checkpoints detected — ready for play.")

    lines.extend(
        [
            "",
            "## 4. Recommended Dial / Hint Adjustments",
        ]
    )
    recs = list(feel_report.get("recommended_adjustments") or [])
    if recs:
        for rc in recs:
            lines.append(f"- `{rc}`")
    else:
        lines.append("- `No dial changes needed (all tracks balanced at current dials).`")

    drum_rep = feel_report.get("drum_playability") if isinstance(feel_report, dict) else None
    if isinstance(drum_rep, dict) and drum_rep.get("status") == "ok":
        stk = drum_rep.get("sticking", {})
        grv = drum_rep.get("groove", {})
        aud = drum_rep.get("audio_fidelity", {})
        lines.extend(
            [
                "",
                "## 5. Virtual Drummer Playability Audit & Flagged Highway Strips",
                f"- **Drum Flow %:** `{drum_rep.get('drum_flow_cell', 'unavailable')}`",
                (
                    f"- **Sticking & Foot Physics:** `Sticking={stk.get('sticking_flow_score', 100.0):.1f}%` | "
                    f"`Foot={stk.get('foot_fatigue_score', 100.0):.1f}%` | "
                    f"`Crossovers={stk.get('crossover_count', 0)}`, `Whips={stk.get('cym_tom_whip_count', 0)}`, "
                    f"`Teleports={stk.get('teleport_count', 0)}`, `Stutters={stk.get('micro_stutter_count', 0)}`, "
                    f"`KickBursts={stk.get('kick_burst_count', 0)}`"
                ),
                (
                    f"- **Groove Coherence:** `Groove={grv.get('groove_coherence_score', 100.0):.1f}%` | "
                    f"`Crashes={grv.get('crash_count', 0)} ({grv.get('crashes_per_min', 0.0):.1f}/min)` | "
                    f"`JitterBars={len(grv.get('cymbal_jitter_bars', []))}` | "
                    f"`BackbeatDrops={len(grv.get('backbeat_drop_bars', []))}`"
                ),
            ]
        )
        if aud.get("status") == "ok":
            lines.append(
                f"- **Audio Fidelity (`{os.path.basename(str(aud.get('audio_path') or 'drums.ogg'))}`):** "
                f"`Audio={aud.get('audio_fidelity_score', 0.0):.1f}%` | "
                f"`Kick P/R={aud.get('kick_precision', 0.0)*100:.0f}%/{aud.get('kick_recall', 0.0)*100:.0f}%` | "
                f"`Snare P/R={aud.get('snare_precision', 0.0)*100:.0f}%/{aud.get('snare_recall', 0.0)*100:.0f}%` | "
                f"`Crash Prec={aud.get('crash_acoustic_precision', 0.0)*100:.0f}%`"
            )
        for dfp in drum_rep.get("friction_points", [])[:3]:
            lines.append(f"- **Drum Checkpoint:** {dfp}")
        for hs in drum_rep.get("highway_strips", [])[:2]:
            lines.extend(
                [
                    "",
                    f"### Flagged Drum Highway — Bars {hs['bar_start']}–{hs['bar_end']}",
                    "```text",
                    hs["strip"],
                    "```",
                ]
            )

    fk_rep = feel_report.get("fret_keys_playability") if isinstance(feel_report, dict) else None
    if isinstance(fk_rep, dict) and fk_rep.get("status") == "ok":
        fk_cells = fk_rep.get("flow_cells", {})
        g_rep = fk_rep.get("guitar") or {}
        b_rep = fk_rep.get("bass") or {}
        k5_rep = fk_rep.get("keys_5lane") or {}
        pk_rep = fk_rep.get("pro_keys") or {}
        fk_lines: list[str] = []
        if g_rep.get("status") == "ok":
            fk_lines.append(
                f"- **PART GUITAR Flow %:** `{fk_cells.get('guitar', 'unavailable')}` | "
                f"`Triads={g_rep.get('triad_count', 0)}`, `IllC={g_rep.get('illegal_chord_count', 0)}`, "
                f"`Tele={g_rep.get('teleport_count', 0)}`, `Whip={g_rep.get('whiplash_count', 0)}`, "
                f"`Regrip={g_rep.get('regrip_count', 0)}`, `StrumFatigueBars={len(g_rep.get('strum_fatigue_bars', []))}`"
            )
        if b_rep.get("status") == "ok":
            fk_lines.append(
                f"- **PART BASS Flow %:** `{fk_cells.get('bass', 'unavailable')}` | "
                f"`IllC={b_rep.get('illegal_chord_count', 0)}`, `Tele={b_rep.get('teleport_count', 0)}`, "
                f"`StrumFatigueBars={len(b_rep.get('strum_fatigue_bars', []))}`"
            )
        if k5_rep.get("status") == "ok":
            fk_lines.append(
                f"- **PART KEYS (5-Lane) Flow %:** `{fk_cells.get('keys_5lane', 'unavailable')}` | "
                f"`RPTrill={k5_rep.get('ring_pinky_trill_count', 0)}`, "
                f"`PinkyJack={k5_rep.get('pinky_jackhammer_count', 0)}`, "
                f"`ChordWalls={k5_rep.get('chord_wall_count', 0)}`, `IllC={k5_rep.get('illegal_chord_count', 0)}`"
            )
        if pk_rep.get("status") == "ok":
            fk_lines.append(
                f"- **PART REAL_KEYS_X Flow %:** `{fk_cells.get('pro_keys', 'unavailable')}` | "
                f"`Imps={pk_rep.get('impossible_chord_count', 0)}`, `Leaps={pk_rep.get('leap_count', 0)}`, "
                f"`OOVP={pk_rep.get('out_of_viewport_count', 0)}`, `SVPB={pk_rep.get('sustain_vp_cross_count', 0)}`"
            )
        if fk_lines:
            lines.extend(["", "## 6. Virtual Guitarist & Keyboardist Playability Audit & Flagged Highway Strips"])
            lines.extend(fk_lines)
            for fkp in fk_rep.get("friction_points", [])[:3]:
                lines.append(f"- **Fret/Keys Checkpoint:** {fkp}")
            for hs in fk_rep.get("highway_strips", [])[:2]:
                lines.extend(
                    [
                        "",
                        f"### Flagged {hs.get('track_name', 'Fret/Keys')} Highway — Bars {hs['bar_start']}–{hs['bar_end']}",
                        "```text",
                        hs["strip"],
                        "```",
                    ]
                )

    lines.extend([
        "",
        "---",
        '*Generated with **7-Bit Rocker** (<https://7bitrocker.com>). If you share or publish this chart, please keep `generator` / `generator_url` intact in `song.ini` (or credit "Charted with 7-Bit Rocker") and leave `charter = 7-Bit Rocker` on unedited auto-charts.*',
    ])
    lines.append("")
    md_path = os.path.join(out_dir, "CHARTER_NOTES.md")
    with open(md_path, "w", encoding="utf-8") as mf_out:
        mf_out.write("\n".join(lines))
    return md_path


def _triage_worker(folder_path: str) -> dict[str, Any]:
    """Worker for `python human_feel_coach.py --all` batch triage across `Output/` folders."""
    midi_p = os.path.join(folder_path, "notes.mid")
    folder_name = os.path.basename(folder_path)
    song_title = re.sub(r"\s*\(v\d+\.\d+\.\d+\).*$", "", folder_name).strip()
    feel = evaluate_human_feel_and_triage(midi_p, out_dir=folder_path)
    pol_p = os.path.join(folder_path, ".polish_summary.json")
    pol_meta = feel.get("polish_summary") or {}
    if not os.path.isfile(pol_p):
        write_charter_notes_md(
            out_dir=folder_path,
            song_title=song_title,
            polish_summary=pol_meta,
            feel_report=feel,
            song_ini_tiers=None,
        )
    elif not os.path.isfile(os.path.join(folder_path, "CHARTER_NOTES.md")):
        write_charter_notes_md(
            out_dir=folder_path,
            song_title=song_title,
            polish_summary=pol_meta,
            feel_report=feel,
            song_ini_tiers=None,
        )
    return {
        "folder": folder_name,
        "song_title": song_title,
        "out_dir": folder_path,
        "status": str(feel.get("status", "ok")),
        "human_flow_score": feel.get("human_flow_score"),
        "strain_score": feel.get("strain_score"),
        "riff_consistency_score": feel.get("riff_consistency_score"),
        "human_flow_cell": str(feel["human_flow_cell"]),
        "riff_lock_cell": str(feel["riff_lock_cell"]),
        "friction_points": list(feel.get("friction_points", [])),
        "recommended_adjustments": list(feel.get("recommended_adjustments", [])),
    }


def compute_triage_sort_key(r: dict[str, Any]) -> tuple[int, float, int, str]:
    """Canonical review-priority sort key shared by `write_playtest_triage_md` and `7br.py triage`."""
    st = str(r.get("status", "ok")).strip().lower()
    n_fp = len(r.get("friction_points") or [])
    hf = r.get("human_flow_score")
    strain = r.get("strain_score")
    if isinstance(hf, (int, float)):
        eff_score = float(hf)
        tier = 0 if n_fp > 0 else 1
    elif isinstance(strain, (int, float)):
        eff_score = float(strain)
        tier = 0 if n_fp > 0 else 1
    else:
        eff_score = 101.0
        tier = 2 if st != "ok" else 1
    return (tier, eff_score, -n_fp, str(r.get("song_title", "")))


def write_playtest_triage_md(results: list[dict[str, Any]], out_md_path: str) -> str:
    """Write `benchmarks/PLAYTEST_TRIAGE.md` ranked by friction priority (real friction & lowest score first)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_md_path)), exist_ok=True)
    ranked = sorted(results, key=compute_triage_sort_key)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# 7-Bit Rocker (`{PIPELINE_VERSION}`) — Human-Feel Playtest Triage & Friction Ranking",
        "",
        f"Generated on `{now_str}` across `{len(ranked)}` packaged song folder(s).",
        "",
        "## 1. Songs Ranked by Review Priority (Lowest Human Flow % / Highest Friction First)",
        "",
        "| Rank | Song | Human Flow % | Riff Lock | Top Friction Checkpoint | Recommended Adjustment |",
        "| :---: | :--- | :---: | :---: | :--- | :--- |",
    ]
    for idx, r in enumerate(ranked, start=1):
        top_fp = r["friction_points"][0] if r.get("friction_points") else "None (Clean)"
        top_rec = r["recommended_adjustments"][0] if r.get("recommended_adjustments") else "Balanced"
        lines.append(
            f"| {idx} | **{r['song_title']}** | `{r['human_flow_cell']}` | `{r['riff_lock_cell']}` | {top_fp} | `{top_rec}` |"
        )
    lines.append("")
    with open(out_md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return out_md_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"7-Bit Rocker Human-Feel Coach & Batch Triage Generator ({PIPELINE_VERSION})"
    )
    parser.add_argument("--all", action="store_true", help="Scan all packaged folders in Output/")
    parser.add_argument("--song", default="", help="Substring filter for song folder name")
    parser.add_argument("--tag", default=PIPELINE_VERSION, help=f"Version tag filter (default: {PIPELINE_VERSION})")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.abspath(__file__))
    out_root = os.path.join(root_dir, "Output")
    if not os.path.isdir(out_root):
        print(f"No Output directory found at '{out_root}'.")
        return

    cand_dirs: list[str] = []
    seen_dirs: set[str] = set()
    for d, full_d in iter_packaged_song_dirs(out_root):
        if not os.path.isfile(os.path.join(full_d, "notes.mid")):
            continue
        if args.tag and f"({args.tag})" not in d:
            continue
        if args.song and args.song.lower() not in d.lower():
            continue
        if d not in seen_dirs:
            seen_dirs.add(d)
            cand_dirs.append(full_d)

    if not cand_dirs:
        print(f"No matching packaged folders found in '{out_root}' for tag='{args.tag}'.")
        return

    n_w = max(1, min(int(args.workers or 1), len(cand_dirs)))
    if n_w > 1 and len(cand_dirs) > 1:
        with ProcessPoolExecutor(max_workers=n_w) as pool:
            results = list(pool.map(_triage_worker, cand_dirs))
    else:
        results = [_triage_worker(d) for d in cand_dirs]

    triage_md = os.path.join(root_dir, "benchmarks", "PLAYTEST_TRIAGE.md")
    write_playtest_triage_md(results, triage_md)
    print(f"Wrote Human-Feel Triage report ({len(results)} songs) -> '{triage_md}'")


if __name__ == "__main__":
    main()
