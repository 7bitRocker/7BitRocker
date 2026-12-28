"""
Intelligent 12-Stem (DeFormer) & 6-Stem Orchestral / Non-Traditional Ensemble Stem Router.

Routes non-traditional instruments (brass, woodwinds, orchestral strings, harp, chimes,
glockenspiel, acoustic piano left-hand) into playable Guitar, Bass, and Keys analysis stems
while preserving clean canonical audio stems for Stage 4 `.ogg` playback (zero double-audio
phasing or stem-bleed multiplication).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from typing import Any
from urllib.parse import urlparse

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SR = 44100
ENSEMBLE_ROUTER_VERSION = "v1.1"
DEFORMER_GRANULAR_STEMS: tuple[str, ...] = (
    "e_guitar",
    "ac_guitar",
    "piano_acoustic",
    "keys_synth",
    "wind",
    "strings",
    "pitched_perc",
    "sitar",
    "sfx",
)


def resolve_remote_endpoint_for_model(endpoint_url: str, model_key: str) -> str:
    """
    Route `.modal.run` stem endpoints symmetrically between the 6-stem L4 worker and H100 DeFormer:
      - `deformer_*`: `...--7br-stem-separate...` -> `...--7br-deformer-separate...`
      - `bs_roformer_sw` / `htdemucs_6s`: `...--7br-deformer-separate...` -> `...--7br-stem-separate...`
      - Non-Modal / LAN URLs (e.g. `http://192.168.1.50:8765/separate`) are returned unchanged.
    """
    clean_url = str(endpoint_url or "").strip()
    if not clean_url:
        return clean_url
    has_scheme = "://" in clean_url
    probe_url = clean_url if has_scheme else f"https://{clean_url}"
    parsed = urlparse(probe_url)
    host_low = (parsed.hostname or parsed.netloc or "").lower()
    if not host_low.endswith(".modal.run"):
        return clean_url
    m_low = str(model_key or "").strip().lower()
    is_df = m_low.startswith("deformer_")
    new_netloc = parsed.netloc
    if is_df and "7br-stem-separate" in new_netloc.lower():
        new_netloc = re.sub(r"7br-stem-separate", "7br-deformer-separate", new_netloc, flags=re.IGNORECASE)
    elif (not is_df) and m_low and "7br-deformer-separate" in new_netloc.lower():
        new_netloc = re.sub(r"7br-deformer-separate", "7br-stem-separate", new_netloc, flags=re.IGNORECASE)
    return parsed._replace(netloc=new_netloc).geturl()


def has_deformer_granular_stems(stem_dir: str) -> bool:
    """Return True if `stem_dir` contains DeFormer 12-stem granular orchestral WAVs."""
    if not stem_dir or not os.path.isdir(stem_dir):
        return False
    return any(
        os.path.isfile(os.path.join(stem_dir, f"{role}.wav"))
        for role in ("wind", "strings", "pitched_perc", "sitar", "e_guitar", "ac_guitar")
    )


def is_vowel_heavy_lrc(lrc_path: str | None) -> bool:
    """
    Detect choral / orchestral `.lrc` files where >= 30% of timestamped lyric lines consist
    purely of sustained vowels (`Ooh`, `Ahh`, `La`, `Hmm`), which can otherwise cause
    phonetic CTC forced-alignment desync guards to discard accurate human-synced timestamps.
    """
    if not lrc_path or not os.path.isfile(lrc_path):
        return False
    try:
        txt = open(lrc_path, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        return False
    lines: list[str] = []
    for ln in txt.splitlines():
        m = re.match(r"^\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$", ln.strip())
        if m and m.group(3).strip():
            lines.append(m.group(3).strip())
    if not lines:
        return False
    vowel_re = re.compile(
        r"(?:ooh+|ahh+|oh+|ah+|la+|mm+|hmm+|ba+|da+|doo+)"
        r"(?:\s+(?:ooh+|ahh+|oh+|ah+|la+|mm+|hmm+|ba+|da+|doo+))*"
    )
    vowel_cnt = sum(1 for w in lines if vowel_re.fullmatch(w.lower().strip(".,!?;:\"'")))
    return (float(vowel_cnt) / float(len(lines))) >= 0.30


def _smooth_boxcar_mask(mask: np.ndarray, win_samples: int) -> np.ndarray:
    arr = np.asarray(mask, dtype=np.float32)
    w = max(1, int(win_samples))
    if w <= 1 or arr.size <= 2:
        return arr
    for _ in range(2):
        pad_l = w // 2
        pad_r = w - 1 - pad_l
        padded = np.pad(arr, (pad_l, pad_r), mode="edge")
        csum = np.concatenate(([0.0], np.cumsum(padded, dtype=np.float64)))
        arr = ((csum[w:] - csum[:-w]) / float(w)).astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def _filter_stereo(
    arr: np.ndarray, btype: str, cutoff: float | list[float], sr: int = SR, order: int = 4
) -> np.ndarray:
    if arr.size < 64:
        return arr.astype(np.float32, copy=True)
    sos = butter(order, cutoff, btype=btype, fs=sr, output="sos")
    out = np.empty_like(arr, dtype=np.float32)
    for ch in range(arr.shape[1]):
        out[:, ch] = sosfiltfilt(sos, arr[:, ch]).astype(np.float32)
    return out


def _read_stereo_44k(path: str, target_frames: int | None = None) -> np.ndarray:
    if not path or not os.path.isfile(path):
        if target_frames and target_frames > 0:
            return np.zeros((target_frames, 2), dtype=np.float32)
        return np.zeros((0, 2), dtype=np.float32)
    data, sr_in = sf.read(path, dtype="float32", always_2d=True)
    if int(sr_in) != SR:
        chs = [
            librosa.resample(data[:, c], orig_sr=int(sr_in), target_sr=SR)
            for c in range(data.shape[1])
        ]
        n_m = min(len(c) for c in chs)
        data = np.column_stack([c[:n_m] for c in chs]).astype(np.float32)
    if data.shape[1] == 1:
        data = np.column_stack([data[:, 0], data[:, 0]])
    elif data.shape[1] > 2:
        data = data[:, :2]
    if target_frames is not None and target_frames > 0:
        if data.shape[0] < target_frames:
            pad = np.zeros((target_frames - data.shape[0], 2), dtype=np.float32)
            data = np.vstack([data, pad])
        elif data.shape[0] > target_frames:
            data = data[:target_frames]
    return data.astype(np.float32, copy=False)


def _safe_peak(arr: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    pk = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if pk > ceiling:
        return (arr * (ceiling / pk)).astype(np.float32)
    return arr.astype(np.float32)


def _win_rms_mono(arr: np.ndarray, win_samples: int) -> np.ndarray:
    n_w = arr.shape[0] // win_samples
    if n_w <= 0:
        return np.zeros(0, dtype=np.float32)
    trimmed = arr[: n_w * win_samples]
    if trimmed.ndim == 2 and trimmed.shape[1] >= 2:
        # Phase-safe energy RMS across stereo channels (never cancels opposite-polarity widening)
        pwr = 0.5 * (trimmed[:, 0] ** 2 + trimmed[:, 1] ** 2)
        return np.sqrt(np.mean(pwr.reshape((n_w, win_samples)), axis=1)).astype(np.float32)
    mono = np.mean(trimmed, axis=1) if trimmed.ndim == 2 else trimmed
    return np.sqrt(np.mean(mono.reshape((n_w, win_samples)) ** 2, axis=1)).astype(np.float32)


def _bridge_short_gaps(flags: np.ndarray, max_gap_wins: int = 2) -> np.ndarray:
    out = np.asarray(flags, dtype=bool).copy()
    n = len(out)
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap_wins:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _drop_tiny_blips(flags: np.ndarray, min_run_wins: int = 2) -> np.ndarray:
    out = np.asarray(flags, dtype=bool).copy()
    n = len(out)
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_run_wins:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def _flags_to_smooth_mask(
    flags: np.ndarray, n_frames: int, win_samples: int, xfade_ms: float = 160.0
) -> np.ndarray:
    n_w = len(flags)
    mask = np.zeros(n_frames, dtype=np.float32)
    if n_w == 0:
        return mask
    mask[: n_w * win_samples] = np.repeat(flags.astype(np.float32), win_samples)
    if flags[-1] and n_frames > n_w * win_samples:
        mask[n_w * win_samples :] = 1.0
    xf_samp = max(16, int(round((xfade_ms / 1000.0) * SR)))
    return _smooth_boxcar_mask(mask, xf_samp)


def _source_stem_fingerprint(src_stem_dir: str) -> dict[str, Any]:
    fp: dict[str, Any] = {"version": ENSEMBLE_ROUTER_VERSION, "files": {}}
    check_names = [
        "drums.wav",
        "bass.wav",
        "guitar.wav",
        "piano.wav",
        "vocals.wav",
        "other.wav",
        "vocals_lead.wav",
        "vocals_backing.wav",
        "e_guitar.wav",
        "ac_guitar.wav",
        "piano_acoustic.wav",
        "keys_synth.wav",
        "wind.wav",
        "strings.wav",
        "pitched_perc.wav",
        "sitar.wav",
        "sfx.wav",
        "mix_padded.wav",
        ".lead_in_pad_sec",
    ]
    if os.path.isdir(src_stem_dir):
        for fn_extra in sorted(os.listdir(src_stem_dir)):
            if fn_extra.lower().endswith((".lrc", ".txt")) and fn_extra not in check_names:
                check_names.append(fn_extra)
    for fn in check_names:
        p = os.path.join(src_stem_dir, fn)
        if os.path.isfile(p):
            st = os.stat(p)
            fp["files"][fn] = [int(st.st_size), int(st.st_mtime_ns)]
    return fp


def prepare_ensemble_analysis_stems(
    canonical_stem_dir: str,
    analysis_dir: str | None = None,
    *,
    force_rebuild: bool = False,
) -> tuple[str, dict[str, Any]]:
    """
    Build isolated orchestral / non-traditional analysis stems inside `analysis_dir`
    (defaulting to `<canonical_stem_dir>/_ensemble_analysis`) without mutating the clean
    canonical playback WAVs in `canonical_stem_dir`.

    Supports BOTH:
      - **DeFormer 12-stem folders** (`e_guitar`, `ac_guitar`, `piano_acoustic`, `keys_synth`,
        `wind`, `strings`, `pitched_perc`): separates brass/wind leads onto Guitar, strings &
        piano onto Keys, cello/tuba/piano-LH onto Bass, and saves `_pitched_perc.wav` for
        Group-Play Percussion Assist chime accents.
      - **Standard 6-stem folders** (`BS-Roformer-SW` / `HTDemucs 6s`): gracefully fills
        Guitar rests from `other.wav >= 220 Hz`, Keys rests from `other.wav`, and Bass rests
        from low-passed `other.wav (< 200 Hz)` + `piano.wav (< 180 Hz)`.

    Returns `(analysis_dir, routing_meta_dict)`.
    """
    from ensemble_routing.drum_assist import classify_drum_activity

    src_dir = os.path.abspath(canonical_stem_dir)
    out_dir = os.path.abspath(analysis_dir or os.path.join(src_dir, "_ensemble_analysis"))
    try:
        common_p = os.path.commonpath([src_dir, out_dir])
    except ValueError:
        common_p = ""
    if os.path.normcase(out_dir) == os.path.normcase(src_dir) or os.path.normcase(common_p) == os.path.normcase(out_dir):
        raise ValueError(
            f"Unsafe ensemble analysis_dir '{out_dir}': must not equal or contain canonical stem dir '{src_dir}'."
        )
    meta_path = os.path.join(out_dir, "_ensemble_meta.json")
    cur_fp = _source_stem_fingerprint(src_dir)

    if (
        not force_rebuild
        and os.path.isfile(meta_path)
        and os.path.isfile(os.path.join(out_dir, "guitar.wav"))
        and os.path.isfile(os.path.join(out_dir, "drums.wav"))
    ):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                prev_meta = json.load(mf)
            if isinstance(prev_meta, dict) and prev_meta.get("source_fingerprint") == cur_fp:
                return out_dir, prev_meta
        except Exception:
            pass

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    cand_ref_paths = [
        os.path.join(src_dir, fn)
        for fn in ("mix_padded.wav", "drums.wav", "other.wav", "guitar.wav", "piano.wav", "vocals.wav", "bass.wav")
        if os.path.isfile(os.path.join(src_dir, fn))
    ]
    if not cand_ref_paths:
        raise FileNotFoundError(f"No canonical stem WAVs found in '{src_dir}'.")

    n_frames = 0
    for cp in cand_ref_paths:
        try:
            inf = sf.info(cp)
            est_44k = int(round(float(inf.frames) * (float(SR) / float(max(1, inf.samplerate)))))
            n_frames = max(n_frames, est_44k)
        except Exception:
            arr_chk = _read_stereo_44k(cp)
            n_frames = max(n_frames, int(arr_chk.shape[0]))
    if n_frames == 0:
        raise ValueError(f"Reference stems in '{src_dir}' have 0 audio frames.")

    is_deformer = has_deformer_granular_stems(src_dir)
    win_samp = max(1024, int(round(0.5 * SR)))

    drums_arr = _read_stereo_44k(os.path.join(src_dir, "drums.wav"), n_frames)
    bass_arr = _read_stereo_44k(os.path.join(src_dir, "bass.wav"), n_frames)
    vocals_arr = _read_stereo_44k(os.path.join(src_dir, "vocals.wav"), n_frames)
    other_raw = _read_stereo_44k(os.path.join(src_dir, "other.wav"), n_frames)

    drum_cls = classify_drum_activity(drums_arr, sr=SR)
    drum_mode = drum_cls["drum_mode"]
    use_orch_drums = bool(drum_cls["use_orchestral_drums"])
    drums_dial_eff = int(drum_cls["recommended_dial"])

    routing_stats: dict[str, Any] = {
        "router_version": ENSEMBLE_ROUTER_VERSION,
        "source_mode": "deformer_12stem" if is_deformer else "canonical_6stem",
        "drum_mode": drum_mode,
        "use_orchestral_drums": use_orch_drums,
        "drums_dial_eff": drums_dial_eff,
        "drums_act_pct": drum_cls["drums_act_pct"],
        "drums_rms": drum_cls["drums_rms"],
    }

    if is_deformer:
        e_gtr = _read_stereo_44k(os.path.join(src_dir, "e_guitar.wav"), n_frames)
        ac_gtr = _read_stereo_44k(os.path.join(src_dir, "ac_guitar.wav"), n_frames)
        gtr_raw = e_gtr + ac_gtr
        if float(np.max(np.abs(gtr_raw))) < 1e-6:
            gtr_raw = _read_stereo_44k(os.path.join(src_dir, "guitar.wav"), n_frames)

        pa_arr = _read_stereo_44k(os.path.join(src_dir, "piano_acoustic.wav"), n_frames)
        ks_arr = _read_stereo_44k(os.path.join(src_dir, "keys_synth.wav"), n_frames)
        kb_core = pa_arr + ks_arr
        if float(np.max(np.abs(kb_core))) < 1e-6:
            kb_core = _read_stereo_44k(os.path.join(src_dir, "piano.wav"), n_frames)
            pa_arr = kb_core

        wind_arr = _read_stereo_44k(os.path.join(src_dir, "wind.wav"), n_frames)
        str_arr = _read_stereo_44k(os.path.join(src_dir, "strings.wav"), n_frames)
        pp_arr = _read_stereo_44k(os.path.join(src_dir, "pitched_perc.wav"), n_frames)
        sitar_arr = _read_stereo_44k(os.path.join(src_dir, "sitar.wav"), n_frames)
        plucked_pp_arr = pp_arr + sitar_arr

        str_hi = _filter_stereo(str_arr, "highpass", 220.0, SR)
        str_mid = _filter_stereo(str_arr, "bandpass", [130.0, 3600.0], SR)
        wind_mid = _filter_stereo(wind_arr, "bandpass", [150.0, 3600.0], SR)
        str_lo = _filter_stereo(str_arr, "lowpass", 220.0, SR)
        wind_lo = _filter_stereo(wind_arr, "lowpass", 190.0, SR)
        piano_lo = _filter_stereo(kb_core, "lowpass", 190.0, SR)

        r_gtr = _win_rms_mono(gtr_raw, win_samp)
        r_wind = _win_rms_mono(wind_arr, win_samp)
        r_str_hi = _win_rms_mono(str_hi, win_samp)
        r_str_mid = _win_rms_mono(str_mid, win_samp)
        r_pp = _win_rms_mono(plucked_pp_arr, win_samp)
        r_pa = _win_rms_mono(pa_arr, win_samp)
        r_ks = _win_rms_mono(ks_arr, win_samp)
        r_kb_all = _win_rms_mono(kb_core + 0.85 * plucked_pp_arr, win_samp)
        r_bass = _win_rms_mono(bass_arr, win_samp)
        r_str_lo = _win_rms_mono(str_lo, win_samp)
        r_wind_lo = _win_rms_mono(wind_lo, win_samp)
        r_piano_lo = _win_rms_mono(piano_lo, win_samp)

        # 1. PART GUITAR: guitar -> wind -> high strings (in guitar+wind rests) -> pitched_perc/sitar
        g_need_wind = _drop_tiny_blips(_bridge_short_gaps((r_gtr < 0.012) & (r_wind >= 0.0075), 2), 2)
        g_need_str = _drop_tiny_blips(
            _bridge_short_gaps((r_gtr < 0.010) & (~g_need_wind) & (r_wind < 0.012) & (r_str_hi >= 0.0075), 2),
            2,
        )
        g_need_pp = _drop_tiny_blips(
            _bridge_short_gaps((r_gtr < 0.008) & (~g_need_wind) & (~g_need_str) & (r_pp >= 0.0075), 1),
            2,
        )
        m_gw = _flags_to_smooth_mask(g_need_wind, n_frames, win_samp, 150.0)[:, None]
        m_gs = _flags_to_smooth_mask(g_need_str, n_frames, win_samp, 180.0)[:, None]
        m_gp = _flags_to_smooth_mask(g_need_pp, n_frames, win_samp, 120.0)[:, None]
        out_guitar = gtr_raw + 0.95 * m_gw * wind_arr + 0.90 * m_gs * str_hi + 0.85 * m_gp * plucked_pp_arr

        # 2. PART KEYS + Pro Keys: real piano kept pure for Transkun when >=15% active (and not synth-dominated);
        #    else strings->wind rest fill over kb_plus_bells for CQT transcription.
        pa_act_pct = float(100.0 * np.mean(r_pa >= 0.008)) if r_pa.size else 0.0
        ks_act_pct = float(100.0 * np.mean(r_ks >= 0.010)) if r_ks.size else 0.0
        has_real_pa_file = os.path.isfile(os.path.join(src_dir, "piano_acoustic.wav"))
        use_transkun = bool(has_real_pa_file and pa_act_pct >= 15.0 and not (pa_act_pct < 25.0 and ks_act_pct >= 2.0 * pa_act_pct))
        kb_plus_bells = kb_core + 0.85 * plucked_pp_arr
        k_need_str_pct = 0.0
        k_need_wind_pct = 0.0
        if use_transkun:
            out_piano = pa_arr.copy()
        else:
            k_need_str = _drop_tiny_blips(_bridge_short_gaps((r_kb_all < 0.009) & (r_str_mid >= 0.0075), 2), 2)
            k_need_wind = _drop_tiny_blips(
                _bridge_short_gaps((r_kb_all < 0.009) & (~k_need_str) & (r_str_mid < 0.010) & (r_wind >= 0.0075), 2),
                2,
            )
            m_ks = _flags_to_smooth_mask(k_need_str, n_frames, win_samp, 180.0)[:, None]
            m_kw = _flags_to_smooth_mask(k_need_wind, n_frames, win_samp, 150.0)[:, None]
            out_piano = kb_plus_bells + 0.90 * m_ks * str_mid + 0.80 * m_kw * wind_mid
            k_need_str_pct = float(100.0 * np.mean(k_need_str)) if k_need_str.size else 0.0
            k_need_wind_pct = float(100.0 * np.mean(k_need_wind)) if k_need_wind.size else 0.0

        # 3. PART BASS: bass -> cello/low-strings + tuba/low-wind -> piano LH
        b_need_orch = _drop_tiny_blips(
            _bridge_short_gaps((r_bass < 0.007) & ((r_str_lo >= 0.0045) | (r_wind_lo >= 0.0045)), 2),
            2,
        )
        b_need_plh = _drop_tiny_blips(
            _bridge_short_gaps((r_bass < 0.007) & (~b_need_orch) & (r_piano_lo >= 0.0050), 2),
            2,
        )
        m_bo = _flags_to_smooth_mask(b_need_orch, n_frames, win_samp, 160.0)[:, None]
        m_bp = _flags_to_smooth_mask(b_need_plh, n_frames, win_samp, 160.0)[:, None]
        out_bass = bass_arr + m_bo * (1.35 * str_lo + 1.25 * wind_lo) + m_bp * (1.20 * piano_lo)

        # 4. PART DRUMS: add subtle percussive HPSS from pitched_perc on orchestral_perc tracks
        out_drums = drums_arr.copy()
        if use_orch_drums and float(np.sqrt(np.mean(pp_arr ** 2))) >= 0.0020:
            pp_mono = np.mean(pp_arr, axis=1)
            pp_perc = librosa.effects.percussive(pp_mono, margin=3.0).astype(np.float32)
            n_pp = min(n_frames, len(pp_perc))
            out_drums[:n_pp, 0] += 0.30 * pp_perc[:n_pp]
            out_drums[:n_pp, 1] += 0.30 * pp_perc[:n_pp]

        # 5. analysis_dir/other.wav: keep silent of wind/strings/sfx in analysis_dir so routed stems
        #    are never double-counted or folded into orchestral crash spam (canonical playback other.wav is untouched).
        out_other = np.zeros_like(other_raw)

        sf.write(os.path.join(out_dir, "_pitched_perc.wav"), _safe_peak(pp_arr), SR, subtype="PCM_16")

        routing_stats.update(
            {
                "use_transkun": use_transkun,
                "piano_acoustic_act_pct": round(pa_act_pct, 1),
                "guitar_wind_fill_pct": round(float(100.0 * np.mean(g_need_wind)), 1) if g_need_wind.size else 0.0,
                "guitar_str_fill_pct": round(float(100.0 * np.mean(g_need_str)), 1) if g_need_str.size else 0.0,
                "guitar_pp_fill_pct": round(float(100.0 * np.mean(g_need_pp)), 1) if g_need_pp.size else 0.0,
                "keys_str_fill_pct": round(k_need_str_pct, 1),
                "keys_wind_fill_pct": round(k_need_wind_pct, 1),
                "bass_orch_fill_pct": round(float(100.0 * np.mean(b_need_orch)), 1) if b_need_orch.size else 0.0,
                "bass_plh_fill_pct": round(float(100.0 * np.mean(b_need_plh)), 1) if b_need_plh.size else 0.0,
            }
        )
    else:
        # Graceful 6-stem offline fallback (BS-Roformer-SW / HTDemucs 6s)
        gtr_raw = _read_stereo_44k(os.path.join(src_dir, "guitar.wav"), n_frames)
        piano_raw = _read_stereo_44k(os.path.join(src_dir, "piano.wav"), n_frames)

        other_hi = _filter_stereo(other_raw, "highpass", 220.0, SR)
        other_mid = _filter_stereo(other_raw, "bandpass", [140.0, 3600.0], SR)
        other_lo = _filter_stereo(other_raw, "lowpass", 210.0, SR)
        piano_lo = _filter_stereo(piano_raw, "lowpass", 190.0, SR)

        r_gtr = _win_rms_mono(gtr_raw, win_samp)
        r_piano = _win_rms_mono(piano_raw, win_samp)
        r_bass = _win_rms_mono(bass_arr, win_samp)
        r_oth_hi = _win_rms_mono(other_hi, win_samp)
        r_oth_mid = _win_rms_mono(other_mid, win_samp)
        r_oth_lo = _win_rms_mono(other_lo, win_samp)
        r_piano_lo = _win_rms_mono(piano_lo, win_samp)

        g_need_oth = _drop_tiny_blips(_bridge_short_gaps((r_gtr < 0.011) & (r_oth_hi >= 0.0075), 2), 2)
        m_go = _flags_to_smooth_mask(g_need_oth, n_frames, win_samp, 160.0)[:, None]
        out_guitar = gtr_raw + 0.90 * m_go * other_hi

        pa_act_pct = float(100.0 * np.mean(r_piano >= 0.008)) if r_piano.size else 0.0
        use_transkun = bool(pa_act_pct >= 15.0)
        k_need_oth_pct = 0.0
        if use_transkun:
            out_piano = piano_raw
        else:
            k_need_oth = _drop_tiny_blips(_bridge_short_gaps((r_piano < 0.009) & (r_oth_mid >= 0.0075), 2), 2)
            m_ko = _flags_to_smooth_mask(k_need_oth, n_frames, win_samp, 180.0)[:, None]
            out_piano = piano_raw + 0.85 * m_ko * other_mid
            k_need_oth_pct = float(100.0 * np.mean(k_need_oth)) if k_need_oth.size else 0.0

        b_need_oth = _drop_tiny_blips(_bridge_short_gaps((r_bass < 0.007) & (r_oth_lo >= 0.0045), 2), 2)
        b_need_plh = _drop_tiny_blips(
            _bridge_short_gaps((r_bass < 0.007) & (~b_need_oth) & (r_piano_lo >= 0.0050), 2), 2
        )
        m_bo = _flags_to_smooth_mask(b_need_oth, n_frames, win_samp, 160.0)[:, None]
        m_bp = _flags_to_smooth_mask(b_need_plh, n_frames, win_samp, 160.0)[:, None]
        out_bass = bass_arr + 1.30 * m_bo * other_lo + 1.20 * m_bp * piano_lo

        out_drums = drums_arr.copy()
        out_other = np.zeros_like(other_raw) if (use_orch_drums and not use_transkun) else other_raw.copy()

        routing_stats.update(
            {
                "use_transkun": use_transkun,
                "piano_acoustic_act_pct": round(pa_act_pct, 1),
                "guitar_other_fill_pct": round(float(100.0 * np.mean(g_need_oth)), 1) if g_need_oth.size else 0.0,
                "keys_other_fill_pct": round(k_need_oth_pct, 1),
                "bass_orch_fill_pct": round(float(100.0 * np.mean(b_need_oth)), 1) if b_need_oth.size else 0.0,
                "bass_plh_fill_pct": round(float(100.0 * np.mean(b_need_plh)), 1) if b_need_plh.size else 0.0,
            }
        )

    # Smart choral vocal protection when dry lead splits are attenuated vs full choral vocals.wav
    lead_src = os.path.join(src_dir, "vocals_lead.wav")
    back_src = os.path.join(src_dir, "vocals_backing.wav")
    lead_vocal_source = "vocals"
    if os.path.isfile(lead_src):
        y_lead = _read_stereo_44k(lead_src, n_frames)
        full_rms = float(np.sqrt(np.mean(vocals_arr ** 2))) if vocals_arr.size else 0.0
        lead_rms = float(np.sqrt(np.mean(y_lead ** 2))) if y_lead.size else 0.0
        if lead_rms >= 0.72 * max(full_rms, 1e-6):
            sf.write(os.path.join(out_dir, "vocals_lead.wav"), _safe_peak(y_lead), SR, subtype="FLOAT")
            lead_vocal_source = "vocals_lead"
        else:
            sf.write(os.path.join(out_dir, "vocals_lead.wav"), _safe_peak(vocals_arr), SR, subtype="FLOAT")
            lead_vocal_source = "full_choral_vocals"
    if os.path.isfile(back_src):
        y_back = _read_stereo_44k(back_src, n_frames)
        sf.write(os.path.join(out_dir, "vocals_backing.wav"), _safe_peak(y_back), SR, subtype="FLOAT")

    sf.write(os.path.join(out_dir, "drums.wav"), _safe_peak(out_drums), SR, subtype="PCM_16")
    sf.write(os.path.join(out_dir, "bass.wav"), _safe_peak(out_bass), SR, subtype="PCM_16")
    sf.write(os.path.join(out_dir, "guitar.wav"), _safe_peak(out_guitar), SR, subtype="PCM_16")
    sf.write(os.path.join(out_dir, "piano.wav"), _safe_peak(out_piano), SR, subtype="PCM_16")
    sf.write(os.path.join(out_dir, "other.wav"), _safe_peak(out_other), SR, subtype="PCM_16")
    sf.write(os.path.join(out_dir, "vocals.wav"), _safe_peak(vocals_arr), SR, subtype="FLOAT")

    # Carry over lead-in pad marker, mix_padded.wav, and sidecar lyric files so timestamps stay sample-locked
    for sidecar in (".lead_in_pad_sec", "mix_padded.wav"):
        sp = os.path.join(src_dir, sidecar)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(out_dir, sidecar))
    detected_lrc_path = ""
    for fn in sorted(os.listdir(src_dir)):
        if fn.lower().endswith((".lrc", ".txt")):
            sp = os.path.join(src_dir, fn)
            if os.path.isfile(sp):
                dp = os.path.join(out_dir, fn)
                shutil.copy2(sp, dp)
                if fn.lower().endswith(".lrc") and not detected_lrc_path:
                    detected_lrc_path = dp

    with open(os.path.join(out_dir, ".stem_mode"), "w", encoding="utf-8") as smf:
        smf.write(f"ensemble_{routing_stats['source_mode']}")

    routing_stats["lead_vocal_source"] = lead_vocal_source
    routing_stats["trust_lrc"] = bool(is_vowel_heavy_lrc(detected_lrc_path))
    routing_stats["source_fingerprint"] = cur_fp

    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(routing_stats, mf, indent=2)

    return out_dir, routing_stats
