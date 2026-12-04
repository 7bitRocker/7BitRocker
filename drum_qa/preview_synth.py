"""
Headphones Drum-Preview Offline Synthesizer (`drum_qa.preview_synth`).

Renders `PART DRUMS` / `PART DRUMS_2X` into punchy procedural dry kit samples so
a charter can audition any chart on headphones without setting up an e-kit:
  - `replace`: non-drum song stems mixed with synthesized chart drums
  - `ab`: original `drums.ogg` panned Left vs synthesized chart drums panned Right
  - `solo`: synthesized chart drums alone (plus optional beat metronome click)
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

import numpy as np
import soundfile as _sf
from scipy.signal import butter, resample_poly, sosfilt

from charting_rules_and_profiles import TICKS_BAR_4_4, TICKS_QUARTER
from drum_qa.midi_utils import (
    ZONE_CRASH_G,
    ZONE_HAT_Y,
    ZONE_RIDE_B,
    ZONE_SNARE,
    ZONE_TOM_B,
    ZONE_TOM_G,
    ZONE_TOM_Y,
    decode_difficulty_pro_onsets,
    parse_drum_midi,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PREVIEWS_DIR = os.path.join(ROOT_DIR, "benchmarks", "drum_previews")


def _bp_noise(rng: np.random.Generator, n: int, sr: int, lo: float, hi: float, btype: str = "bandpass") -> np.ndarray:
    raw = rng.standard_normal(n).astype(np.float64)
    nyq = 0.5 * float(sr)
    if btype == "highpass":
        sos = butter(4, float(np.clip(lo / nyq, 1e-4, 0.96)), btype="highpass", output="sos")
    else:
        wn = [float(np.clip(lo / nyq, 1e-4, 0.94)), float(np.clip(hi / nyq, 2e-4, 0.96))]
        sos = butter(4, wn, btype="bandpass", output="sos")
    return sosfilt(sos, raw)


def build_dry_drum_kit(sr: int = 44100) -> dict[str, np.ndarray]:
    """Build deterministic procedural dry drum kit samples at `sr` Hz."""
    rng = np.random.default_rng(42)

    def _t(sec: float) -> np.ndarray:
        return np.arange(max(16, int(round(sec * sr))), dtype=np.float64) / float(sr)

    # 1. Kick: pitch-swept sine 135 -> 46 Hz + crisp 2.5 kHz beater click
    tk = _t(0.20)
    f_k = 46.0 + 89.0 * np.exp(-tk / 0.030)
    phase_k = 2.0 * np.pi * np.cumsum(f_k) / float(sr)
    kick = 0.88 * np.sin(phase_k) * np.exp(-tk / 0.068)
    kick += 0.25 * np.sin(2.0 * np.pi * 2500.0 * tk) * np.exp(-tk / 0.004)
    kick *= np.minimum(1.0, tk / 0.0015)

    # 2. Snare: 195 Hz shell body + crisp bandpass wire snap (1.2-7.5 kHz)
    ts = _t(0.18)
    f_s = 195.0 + 45.0 * np.exp(-ts / 0.015)
    body_s = 0.45 * np.sin(2.0 * np.pi * np.cumsum(f_s) / float(sr)) * np.exp(-ts / 0.042)
    wires_s = 0.70 * _bp_noise(rng, len(ts), sr, 1200.0, 7500.0) * np.exp(-ts / 0.055)
    snare = (body_s + wires_s) * np.minimum(1.0, ts / 0.001)

    # 3. Closed Hi-Hat: tight high-passed metallic sizzle
    th = _t(0.075)
    hat = 0.55 * _bp_noise(rng, len(th), sr, 6500.0, 14500.0) * np.exp(-th / 0.018)
    hat += 0.15 * np.sin(2.0 * np.pi * 8400.0 * th) * np.exp(-th / 0.012)
    hat *= np.minimum(1.0, th / 0.0008)

    # 4. Ride Cymbal: glassy bell/bow partials + shimmer
    tr = _t(0.32)
    ride_tones = (
        0.24 * np.sin(2.0 * np.pi * 2750.0 * tr)
        + 0.20 * np.sin(2.0 * np.pi * 4180.0 * tr)
        + 0.14 * np.sin(2.0 * np.pi * 6340.0 * tr)
    ) * np.exp(-tr / 0.095)
    ride_wash = 0.35 * _bp_noise(rng, len(tr), sr, 4200.0, 12500.0) * np.exp(-tr / 0.11)
    ride = (ride_tones + ride_wash) * np.minimum(1.0, tr / 0.001)

    # 5. Crash Cymbal: wide broadband burst + 680 ms decay
    tc = _t(0.75)
    crash = 0.72 * _bp_noise(rng, len(tc), sr, 2000.0, 15000.0) * np.exp(-tc / 0.23)
    crash += 0.18 * (np.sin(2.0 * np.pi * 3120.0 * tc) + np.sin(2.0 * np.pi * 4890.0 * tc)) * np.exp(-tc / 0.14)
    crash *= np.minimum(1.0, tc / 0.002)

    # 6. Toms (Y, B, G): clear descending pitch ladder
    def _tom(f_hi: float, f_lo: float, dur: float, tau: float) -> np.ndarray:
        tt = _t(dur)
        ft = f_lo + (f_hi - f_lo) * np.exp(-tt / 0.040)
        ph = 2.0 * np.pi * np.cumsum(ft) / float(sr)
        atk = 0.18 * _bp_noise(rng, len(tt), sr, 800.0, 3500.0) * np.exp(-tt / 0.006)
        sig = (0.78 * np.sin(ph) * np.exp(-tt / tau) + atk) * np.minimum(1.0, tt / 0.0015)
        return sig

    tom_y = _tom(195.0, 135.0, 0.24, 0.075)
    tom_b = _tom(145.0, 98.0, 0.28, 0.090)
    tom_g = _tom(105.0, 66.0, 0.34, 0.115)

    # 7. Optional metronome clicks
    tcl = _t(0.025)
    click_hi = 0.45 * np.sin(2.0 * np.pi * 1200.0 * tcl) * np.exp(-tcl / 0.007)
    click_lo = 0.32 * np.sin(2.0 * np.pi * 800.0 * tcl) * np.exp(-tcl / 0.007)

    def _norm(arr: np.ndarray, target_pk: float = 0.85) -> np.ndarray:
        pk = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
        return (arr * (target_pk / max(pk, 1e-6))).astype(np.float32)

    return {
        "kick": _norm(kick, 0.90),
        "snare": _norm(snare, 0.85),
        "hat": _norm(hat, 0.62),
        "ride": _norm(ride, 0.66),
        "crash": _norm(crash, 0.80),
        "tom_y": _norm(tom_y, 0.80),
        "tom_b": _norm(tom_b, 0.82),
        "tom_g": _norm(tom_g, 0.84),
        "click_hi": _norm(click_hi, 0.50),
        "click_lo": _norm(click_lo, 0.40),
    }


def _pan_gains(pan: float) -> tuple[float, float]:
    """Equal-power pan law in `[-1.0 .. +1.0]`."""
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (math.pi / 4.0)
    return float(math.cos(angle)), float(math.sin(angle))


def _load_stereo_audio_at_sr(path: str, target_sr: int) -> np.ndarray | None:
    """Read an audio file into `(N, 2)` float32 at `target_sr`."""
    if not path or not os.path.isfile(path) or os.path.getsize(path) <= 4096:
        return None
    try:
        y, src_sr = _sf.read(path, dtype="float32", always_2d=True)
        if y.size == 0:
            return None
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        elif y.shape[1] > 2:
            y = y[:, :2]
        src_sr_i = int(src_sr)
        if src_sr_i != int(target_sr):
            g = math.gcd(int(target_sr), src_sr_i)
            up = int(target_sr) // g
            down = src_sr_i // g
            y = resample_poly(y, up, down, axis=0).astype(np.float32)
        return y
    except Exception:
        return None


def _slugify(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "drum_preview")).strip("_")
    return clean[:64] or "drum_preview"


def synthesize_drum_preview(
    midi_or_dir: str,
    out_wav: str | None = None,
    mode: str = "replace",
    difficulty: str = "expert",
    track_name: str = "PART DRUMS",
    bars: tuple[int, int] | None = None,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    add_click: bool = False,
    sr: int = 44100,
) -> dict[str, Any]:
    """
    Synthesize an offline headphones drum playtest WAV (`replace`, `ab`, or `solo` mode).
    Default output directory is `benchmarks/drum_previews/` (never inside `Output/<song>/`).
    """
    eff_mode = str(mode or "replace").strip().lower()
    if eff_mode not in ("replace", "ab", "solo"):
        raise ValueError(f"Unsupported preview mode {mode!r}; expected 'replace', 'ab', or 'solo'.")

    if os.path.isdir(midi_or_dir):
        pkg_dir = os.path.abspath(midi_or_dir)
        midi_path = os.path.join(pkg_dir, "notes.mid")
    else:
        midi_path = os.path.abspath(midi_or_dir)
        pkg_dir = os.path.dirname(midi_path)

    if not os.path.isfile(midi_path):
        raise FileNotFoundError(f"MIDI file not found: {midi_path}")

    parsed = parse_drum_midi(midi_path, track_name=track_name)
    diff_key = str(difficulty or "expert").strip().capitalize()
    onsets = decode_difficulty_pro_onsets(parsed, difficulty=diff_key)
    if not onsets:
        raise ValueError(f"No {diff_key} drum onsets found in {midi_path} ({parsed.get('track_name')}).")

    bar_ticks = max(TICKS_QUARTER, int(parsed.get("ticks_per_measure", TICKS_BAR_4_4)))
    tick_to_sec = parsed["tick_to_sec"]
    song_end_sec = max(float(onsets[-1]["sec"]) + 1.5, float(tick_to_sec(parsed.get("end_tick") or onsets[-1]["tick"])) + 0.5)

    # Resolve time slice [slice_start_sec, slice_end_sec]
    if bars is not None:
        b_a = max(1, int(bars[0]))
        b_b = max(b_a, int(bars[1]))
        t0_s = max(0.0, float(tick_to_sec((b_a - 1) * bar_ticks)) - 0.5)
        t1_s = max(t0_s + 2.0, float(tick_to_sec(b_b * bar_ticks)) + 1.0)
    elif start_sec is not None or duration_sec is not None:
        t0_s = max(0.0, float(start_sec or 0.0))
        t1_s = min(song_end_sec, t0_s + float(duration_sec or 30.0))
    else:
        t0_s = 0.0
        t1_s = song_end_sec

    slice_dur = max(1.0, t1_s - t0_s)
    n_samples = max(sr, int(math.ceil(slice_dur * float(sr))))

    kit = build_dry_drum_kit(sr=sr)
    synth_buf = np.zeros((n_samples, 2), dtype=np.float32)

    pan_map = {
        "kick": 0.0,
        "snare": 0.0,
        "hat": -0.25,
        "tom_y": -0.20,
        "tom_b": 0.10,
        "tom_g": 0.35,
        "ride": 0.30,
        "crash": 0.40,
    }
    zone_to_sample = {
        ZONE_SNARE: "snare",
        ZONE_HAT_Y: "hat",
        ZONE_RIDE_B: "ride",
        ZONE_CRASH_G: "crash",
        ZONE_TOM_Y: "tom_y",
        ZONE_TOM_B: "tom_b",
        ZONE_TOM_G: "tom_g",
    }

    hits_rendered = 0
    for o in onsets:
        ts = float(o["sec"])
        if ts < t0_s - 0.05 or ts >= t1_s:
            continue
        idx0 = max(0, int(round((ts - t0_s) * float(sr))))
        if idx0 >= n_samples:
            continue
        vel_gain = float(np.clip(float(o.get("vel", 100)) / 100.0, 0.45, 1.25))

        def _mix_voice(v_key: str, gain_mult: float = 1.0) -> None:
            smp = kit[v_key]
            end_i = min(n_samples, idx0 + len(smp))
            ln = end_i - idx0
            if ln <= 0:
                return
            gl, gr = _pan_gains(pan_map.get(v_key, 0.0))
            g = vel_gain * gain_mult
            synth_buf[idx0:end_i, 0] += smp[:ln] * (g * gl)
            synth_buf[idx0:end_i, 1] += smp[:ln] * (g * gr)

        if o["has_kick"]:
            _mix_voice("kick", 1.0)
            hits_rendered += 1
        for z in o["hand_zones"]:
            sk = zone_to_sample.get(z)
            if sk:
                _mix_voice(sk, 0.92)
                hits_rendered += 1

    # Optional metronome click track on Track-0 quarter beats
    if add_click:
        max_tk = int(parsed.get("max_tick", 0) or onsets[-1]["tick"])
        for bt_tk in range(0, max_tk + 1, TICKS_QUARTER):
            bs = float(tick_to_sec(bt_tk))
            if bs < t0_s or bs >= t1_s:
                continue
            idx_c = int(round((bs - t0_s) * float(sr)))
            is_down = (bt_tk % bar_ticks) == 0
            ck = kit["click_hi"] if is_down else kit["click_lo"]
            end_c = min(n_samples, idx_c + len(ck))
            if end_c > idx_c:
                synth_buf[idx_c:end_c, 0] += ck[: end_c - idx_c] * 0.55
                synth_buf[idx_c:end_c, 1] += ck[: end_c - idx_c] * 0.55

    # Mix with stems according to mode
    def _slice_stem(st_arr: np.ndarray) -> np.ndarray:
        i0 = max(0, int(round(t0_s * float(sr))))
        i1 = i0 + n_samples
        out = np.zeros((n_samples, 2), dtype=np.float32)
        if i0 < len(st_arr):
            avail = min(n_samples, len(st_arr) - i0)
            out[:avail] = st_arr[i0 : i0 + avail]
        return out

    final_buf: np.ndarray
    stems_used: list[str] = []
    if eff_mode == "replace":
        backing = np.zeros((n_samples, 2), dtype=np.float32)
        drums_ogg_p = os.path.join(pkg_dir, "drums.ogg")
        has_drums_ogg = os.path.isfile(drums_ogg_p) and os.path.getsize(drums_ogg_p) > 4096
        if has_drums_ogg:
            cand_stems = ("song.ogg", "guitar.ogg", "bass.ogg", "keys.ogg", "vocals.ogg")
        else:
            cand_stems = (
                "guitar.ogg",
                "bass.ogg",
                "keys.ogg",
                "vocals.ogg",
                "guitar.wav",
                "bass.wav",
                "keys.wav",
                "piano.wav",
                "other.wav",
                "vocals.wav",
            )
        for fn in cand_stems:
            if fn.endswith(".wav") and fn.replace(".wav", ".ogg") in stems_used:
                continue
            if fn == "piano.wav" and ("keys.ogg" in stems_used or "keys.wav" in stems_used):
                continue
            p_st = os.path.join(pkg_dir, fn)
            st_arr = _load_stereo_audio_at_sr(p_st, sr)
            if st_arr is not None:
                backing += _slice_stem(st_arr)
                stems_used.append(fn)
        if not stems_used and not has_drums_ogg:
            p_song = os.path.join(pkg_dir, "song.ogg")
            st_song = _load_stereo_audio_at_sr(p_song, sr)
            if st_song is not None:
                backing += _slice_stem(st_song)
                stems_used.append("song.ogg")
        final_buf = (0.78 * backing) + (0.95 * synth_buf)
    elif eff_mode == "ab":
        drums_path = None
        for dfn in ("drums.ogg", "drums.wav"):
            cand_d = os.path.join(pkg_dir, dfn)
            if os.path.isfile(cand_d) and os.path.getsize(cand_d) > 4096:
                drums_path = cand_d
                break
        if drums_path is None:
            raise FileNotFoundError(f"Mode 'ab' requires drums.ogg or drums.wav in {pkg_dir}")
        st_drums = _load_stereo_audio_at_sr(drums_path, sr)
        if st_drums is None:
            raise RuntimeError(f"Failed to read {drums_path}")
        stems_used.append(os.path.basename(drums_path))
        orig_mono = np.mean(_slice_stem(st_drums), axis=1)
        synth_mono = np.mean(synth_buf, axis=1)
        # Match RMS loudness so L (Original) vs R (Synthesized Chart) compares cleanly
        rms_o = float(np.sqrt(np.mean(orig_mono * orig_mono)))
        rms_s = float(np.sqrt(np.mean(synth_mono * synth_mono)))
        if rms_o > 1e-4 and rms_s > 1e-4:
            synth_mono = synth_mono * (rms_o / rms_s)
        final_buf = np.stack([orig_mono, synth_mono], axis=1).astype(np.float32)
    else:
        final_buf = synth_buf

    # Soft-limit via tanh to -1.0 dBFS (0.891)
    pk = float(np.max(np.abs(final_buf))) if final_buf.size > 0 else 0.0
    if pk > 0.89:
        norm_in = final_buf / max(pk, 1e-6)
        final_buf = (0.891 * np.tanh(1.6 * norm_in) / math.tanh(1.6)).astype(np.float32)

    peak_out = float(np.max(np.abs(final_buf))) if final_buf.size > 0 else 0.0
    peak_dbfs = 20.0 * math.log10(max(peak_out, 1e-6))

    if not out_wav:
        os.makedirs(DEFAULT_PREVIEWS_DIR, exist_ok=True)
        song_slug = _slugify(os.path.basename(pkg_dir) if os.path.isdir(midi_or_dir) else os.path.splitext(os.path.basename(midi_path))[0])
        bar_tag = f"_bars{bars[0]}-{bars[1]}" if bars is not None else ""
        diff_tag = f"_{diff_key.lower()}" if diff_key != "Expert" else ""
        out_wav = os.path.join(DEFAULT_PREVIEWS_DIR, f"{song_slug}_{eff_mode}{diff_tag}{bar_tag}.wav")
    else:
        out_wav = os.path.abspath(out_wav)
        os.makedirs(os.path.dirname(out_wav), exist_ok=True)

    _sf.write(out_wav, final_buf, sr, subtype="PCM_16")
    return {
        "out_wav": out_wav,
        "mode": eff_mode,
        "difficulty": diff_key,
        "track_name": parsed.get("track_name", track_name),
        "duration_sec": round(float(n_samples) / float(sr), 2),
        "hits_rendered": hits_rendered,
        "stems_used": stems_used,
        "peak_dbfs": round(peak_dbfs, 2),
    }
