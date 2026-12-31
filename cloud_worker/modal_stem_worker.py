# SPDX-License-Identifier: MIT
"""
7-Bit Rocker (v8.0.0) — Bring-Your-Own Cloud / LAN GPU 6-Stem & 12-Stem Worker
==============================================================================

Standalone external HTTP worker (MIT-licensed; see `cloud_worker/LICENSE`).
Communicates with the GNU AGPLv3 7-Bit Rocker desktop app / CLI strictly
out-of-process over HTTP using standard audio files (`.zip` / `.wav` / `.flac`).

Deploy this worker on your OWN personal Modal account (uses Modal's renewing
$30/month free Starter GPU credits; scales to $0 when idle) OR run it on your
own home gaming PC over LAN (`python modal_stem_worker.py --serve-local`).

IMPORTANT LICENSING & PRIVACY BOUNDARIES:
  1. Unbundled Weights: This script contains ZERO bundled neural weights. When
     deployed by an individual user to their own Modal workspace, upstream
     separation checkpoints (`BS-Roformer-SW.ckpt` or `htdemucs_6s.yaml`) are
     downloaded directly by that user's container into their own private
     `modal.Volume` (`7br-stem-models`).
  2. Personal / Non-Commercial Upstream Checkpoints: Optional Meta FAIR DeFormer
     12-stem weights (`deformer_m.pt`, `deformer_paper_adv.pt`, `deformer_s.pt`)
     are licensed under CC-BY-NC 4.0 and gated on Hugging Face: accept Meta's
     access form at https://huggingface.co/facebook/DeFormer and provide your
     personal Read Token via `HF_TOKEN` (or `SEVENBR_MODAL_HF_SECRET` on Modal).
     Community checkpoints such as `BS-Roformer-SW.ckpt` are likewise intended
     for personal, non-commercial hobbyist use under upstream terms.
  3. Mandatory Authentication: Modal deployments enforce `requires_proxy_auth=True`
     (`Modal-Key` + `Modal-Secret` headers), and `--serve-local` enforces a
     mandatory `Authorization: Bearer <token>` secret so your endpoint is NEVER
     open to the public internet.
  4. Ephemeral Audio Only: Uploaded songs and separated stems exist strictly in
     ephemeral `/tmp` storage during the request and are deleted in `finally:`
     before returning. Only model weights are cached on the persistent Volume.

Quick Modal Deploy (3 commands):
  1. Set a $30 monthly spend cap in Modal -> Settings -> Billing so you are never billed overage.
  2. Create a Proxy Auth Token in Modal -> Settings -> Proxy Auth Tokens (`wk-...` and `ws-...`).
  3. Run:
       pip install modal
       modal setup
       modal deploy cloud_worker/modal_stem_worker.py
  4. Paste the printed HTTPS endpoint URL and `wk-...:ws-...` token into
     7-Bit Rocker -> 4. SETTINGS -> Cloud / Remote GPU Stemmer.
"""

from __future__ import annotations

import hmac
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any

try:
    from fastapi import Request
except ImportError:
    Request = Any  # type: ignore[misc,assignment]

PROTOCOL_VERSION = "7br-stem-v1"
DEFORMER_MODELS = {
    "deformer_m": (
        "deformer_m.pt",
        "https://huggingface.co/facebook/DeFormer/resolve/main/deformer_m.pt",
    ),
    "deformer_paper_adv": (
        "deformer_paper_adv.pt",
        "https://huggingface.co/facebook/DeFormer/resolve/main/deformer_paper_adv.pt",
    ),
    "deformer_s": (
        "deformer_s.pt",
        "https://huggingface.co/facebook/DeFormer/resolve/main/deformer_s.pt",
    ),
}
ALLOWED_MODELS = {
    "bs_roformer_sw": "BS-Roformer-SW.ckpt",
    "htdemucs_6s": "htdemucs_6s.yaml",
    **{k: v[0] for k, v in DEFORMER_MODELS.items()},
}
STEM_TAG_MAP = {
    "_(vocals)_": "vocals",
    "_(drums)_": "drums",
    "_(bass)_": "bass",
    "_(guitar)_": "guitar",
    "_(piano)_": "piano",
    "_(other)_": "other",
}
MAX_UPLOAD_BYTES = 160 * 1024 * 1024  # 160 MB safety cap


def _parse_bool_flag(raw_val: Any, default: bool = False) -> bool:
    if raw_val is None:
        return bool(default)
    s = str(raw_val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _read_mono_1s_rms(wav_path: str | None) -> tuple[Any, int]:
    """Compute fast 1-second mono RMS envelope for dropout detection (pure NumPy + soundfile)."""
    import numpy as np
    import soundfile as sf

    if not wav_path or not os.path.isfile(wav_path):
        return np.zeros(0, dtype=np.float32), 44100
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1)
    n_secs = len(mono) // int(sr)
    if n_secs <= 0:
        return np.zeros(0, dtype=np.float32), int(sr)
    blocks = mono[: n_secs * int(sr)].reshape((n_secs, int(sr)))
    return np.sqrt(np.mean(blocks ** 2, axis=1)).astype(np.float32), int(sr)


def _detect_bsr_bass_dropout_needing_demucs(raw_stems: dict[str, str]) -> dict[str, Any]:
    """
    Detect when `BS-Roformer-SW` left a long silent `bass.wav` dropout (`>= 12s` contiguous or
    `>= 15%` & `>= 15s` of active band time) while guitar/drums are active on a band track.
    Returns `{"needs_rescue": bool, ...}`. Fast (< 0.1s) and skips short/bassless acoustic tracks.
    """
    import numpy as np

    res = {
        "needs_rescue": False,
        "max_contig_silent_sec": 0,
        "silent_active_sec": 0,
        "silent_active_ratio": 0.0,
    }
    b_rms, _ = _read_mono_1s_rms(raw_stems.get("bass"))
    g_rms, _ = _read_mono_1s_rms(raw_stems.get("guitar"))
    d_rms, _ = _read_mono_1s_rms(raw_stems.get("drums"))
    n_sec = min(len(b_rms), len(g_rms))
    if n_sec < 20:
        return res
    b_rms = b_rms[:n_sec]
    g_rms = g_rms[:n_sec]
    if len(d_rms) >= n_sec:
        d_rms = d_rms[:n_sec]
    else:
        d_rms = np.pad(d_rms, (0, n_sec - len(d_rms)))

    bass_active_secs = int(np.sum(b_rms >= 0.010))
    drums_active_secs = int(np.sum(d_rms >= 0.020))
    if bass_active_secs < 10 and drums_active_secs < 15:
        # Solo acoustic guitar / solo piano track with no rhythm section -> skip Demucs pass
        return res

    band_active = (g_rms >= 0.025) | (d_rms >= 0.025)
    n_band_active = int(np.sum(band_active))
    if n_band_active < 15:
        return res

    silent_active = band_active & (b_rms < 0.0025)
    n_sil = int(np.sum(silent_active))
    sil_ratio = float(n_sil) / float(max(1, n_band_active))

    max_contig = 0
    cur_c = 0
    for is_s in silent_active:
        if bool(is_s):
            cur_c += 1
            if cur_c > max_contig:
                max_contig = cur_c
        else:
            cur_c = 0

    needs = bool(max_contig >= 12 or (sil_ratio >= 0.15 and n_sil >= 15))
    res.update(
        {
            "needs_rescue": needs,
            "max_contig_silent_sec": int(max_contig),
            "silent_active_sec": int(n_sil),
            "silent_active_ratio": round(sil_ratio, 3),
        }
    )
    return res


def _smooth_boxcar_mask(mask: Any, win_samples: int) -> Any:
    """Two-pass O(N) moving average producing a smooth raised-triangle crossfade (zero scipy deps)."""
    import numpy as np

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


def _max_lag_abs_corr(a: Any, b: Any, max_lag: int = 88) -> float:
    """
    Compute max |Pearson correlation| between two mono waveforms across `[-max_lag, +max_lag]`
    samples (default +/- 2 ms at 44.1 kHz). Distinguishes identical physical sources leaked into
    different stems (e.g. floor-tom/kick bleed: ~0.80-0.99) from phase-independent instruments
    playing on the same beat (real bass + kick: ~0.00-0.08).
    """
    import numpy as np

    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    n = min(len(x), len(y))
    if n < 64:
        return 0.0
    x = x[:n] - float(np.mean(x[:n]))
    y = y[:n] - float(np.mean(y[:n]))
    nx = float(np.sqrt(np.dot(x, x)))
    ny = float(np.sqrt(np.dot(y, y)))
    if nx < 1e-8 or ny < 1e-8:
        return 0.0
    best = abs(float(np.dot(x, y)) / (nx * ny))
    # Coarse-to-fine lag check (+/- 2 ms) to guard against sub-ms STFT group delay between models
    step = max(1, int(max_lag) // 16)
    best_lag = 0
    for lag in range(-int(max_lag), int(max_lag) + 1, step):
        if lag == 0:
            continue
        if lag > 0:
            c = abs(float(np.dot(x[lag:], y[:-lag])) / (nx * ny))
        else:
            k = -lag
            c = abs(float(np.dot(x[:-k], y[k:])) / (nx * ny))
        if c > best:
            best = c
            best_lag = lag
    if step > 1 and best > 0.15:
        for lag in range(max(-int(max_lag), best_lag - step), min(int(max_lag), best_lag + step) + 1):
            if lag == 0 or lag == best_lag:
                continue
            if lag > 0:
                c = abs(float(np.dot(x[lag:], y[:-lag])) / (nx * ny))
            else:
                k = -lag
                c = abs(float(np.dot(x[:-k], y[k:])) / (nx * ny))
            if c > best:
                best = c
    return float(best)


def _splice_demucs_bass_into_silent_gaps(
    bsr_bass_path: str,
    dem_bass_path: str,
    out_bass_path: str,
    bsr_drums_path: str | None = None,
    bsr_silent_thr: float = 0.0025,
    dem_active_thr: float = 0.018,
    min_run_sec: float = 3.0,
    crossfade_ms: float = 150.0,
    max_drum_wav_corr: float = 0.30,
) -> float:
    """
    Splice `htdemucs_6s` `bass.wav` STRICTLY into contiguous `>= 3.0s` gaps where `BS-Roformer-SW`
    `bass.wav` is silent (`< 0.0025` RMS) while `htdemucs_6s` captures strong real bass (`>= 0.018` RMS),
    AND sample-level waveform correlation against `BS-Roformer-SW` `drums.wav` is low (`< 0.30`,
    vetoing resonant floor-tom / kick-drum bleed that Demucs leaked into `bass.wav`).
    Uses a smooth 150 ms crossfade. Returns total spliced seconds (0.0 if nothing qualified).
    """
    import numpy as np
    import soundfile as sf

    bsr_data, sr = sf.read(bsr_bass_path, dtype="float32", always_2d=True)
    dem_data, sr_d = sf.read(dem_bass_path, dtype="float32", always_2d=True)
    if int(sr_d) != int(sr):
        return 0.0
    n = min(bsr_data.shape[0], dem_data.shape[0])
    if n < int(sr):
        return 0.0

    drm_mono: Any = None
    if bsr_drums_path and os.path.isfile(bsr_drums_path):
        try:
            drm_data, sr_dr = sf.read(bsr_drums_path, dtype="float32", always_2d=True)
            if int(sr_dr) == int(sr) and drm_data.shape[0] >= n:
                drm_mono = np.mean(drm_data[:n], axis=1)
        except Exception:
            drm_mono = None

    bsr_use = bsr_data[:n]
    dem_use = dem_data[:n]
    if dem_use.shape[1] == 1 and bsr_use.shape[1] == 2:
        dem_use = np.column_stack([dem_use[:, 0], dem_use[:, 0]])
    elif bsr_use.shape[1] == 1 and dem_use.shape[1] == 2:
        bsr_use = np.column_stack([bsr_use[:, 0], bsr_use[:, 0]])
    elif dem_use.shape[1] != bsr_use.shape[1]:
        c_min = min(bsr_use.shape[1], dem_use.shape[1])
        bsr_use = bsr_use[:, :c_min]
        dem_use = dem_use[:, :c_min]

    win_sec = 0.5
    win = max(1, int(round(win_sec * sr)))
    n_wins = n // win
    if n_wins < 2:
        return 0.0

    b_mono_2d = np.mean(bsr_use[: n_wins * win], axis=1).reshape((n_wins, win))
    d_mono_2d = np.mean(dem_use[: n_wins * win], axis=1).reshape((n_wins, win))
    b_w_rms = np.sqrt(np.mean(b_mono_2d ** 2, axis=1))
    d_w_rms = np.sqrt(np.mean(d_mono_2d ** 2, axis=1))

    cand = (b_w_rms < float(bsr_silent_thr)) & (d_w_rms >= float(dem_active_thr))
    drum_bleed_win = np.zeros(n_wins, dtype=bool)
    if drm_mono is not None and np.any(cand):
        drm_2d = drm_mono[: n_wins * win].reshape((n_wins, win))
        max_lag = max(1, int(round(0.002 * sr)))
        for idx_w in range(n_wins):
            if not cand[idx_w]:
                continue
            wc = _max_lag_abs_corr(d_mono_2d[idx_w], drm_2d[idx_w], max_lag=max_lag)
            if wc >= float(max_drum_wav_corr):
                cand[idx_w] = False
                drum_bleed_win[idx_w] = True

    # Bridge single 0.5s dips (e.g. a rest between bass phrases) inside a verified real-bass passage
    for idx_w in range(1, n_wins - 1):
        if (
            (not cand[idx_w])
            and (not drum_bleed_win[idx_w])
            and cand[idx_w - 1]
            and cand[idx_w + 1]
            and b_w_rms[idx_w] < float(bsr_silent_thr)
        ):
            cand[idx_w] = True

    min_wins = max(1, int(round(float(min_run_sec) / win_sec)))
    kept = np.zeros(n_wins, dtype=bool)
    cur_start: int | None = None
    for idx_w in range(n_wins):
        if cand[idx_w]:
            if cur_start is None:
                cur_start = idx_w
        else:
            if cur_start is not None:
                if (idx_w - cur_start) >= min_wins:
                    kept[cur_start:idx_w] = True
                cur_start = None
    if cur_start is not None and (n_wins - cur_start) >= min_wins:
        kept[cur_start:n_wins] = True

    spliced_sec = float(np.sum(kept) * win_sec)
    if spliced_sec < float(min_run_sec):
        return 0.0

    mask_samp = np.zeros(n, dtype=np.float32)
    mask_samp[: n_wins * win] = np.repeat(kept.astype(np.float32), win)
    if kept[-1] and n > n_wins * win:
        mask_samp[n_wins * win :] = 1.0

    xfade_samples = max(1, int(round((float(crossfade_ms) / 1000.0) * sr)))
    smooth_mask = _smooth_boxcar_mask(mask_samp, xfade_samples)
    out_arr = (1.0 - smooth_mask[:, None]) * bsr_use + smooth_mask[:, None] * dem_use
    if bsr_data.shape[0] > n:
        tail = bsr_data[n:, : out_arr.shape[1]]
        out_arr = np.vstack([out_arr, tail])
    sf.write(out_bass_path, out_arr, sr, format="WAV", subtype="FLOAT")
    return spliced_sec


def _ensure_deformer_weights(model_key: str, model_cache_dir: str) -> str:
    """Ensure unbundled Meta DeFormer CC-BY-NC 4.0 weights exist in `model_cache_dir`.

    `facebook/DeFormer` is gated on Hugging Face: users must accept Meta's CC-BY-NC 4.0
    access form at https://huggingface.co/facebook/DeFormer and supply their personal
    Read Token via the `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) environment variable.
    """
    ckpt_name, ckpt_url = DEFORMER_MODELS[model_key]
    os.makedirs(model_cache_dir, exist_ok=True)
    ckpt_path = os.path.join(model_cache_dir, ckpt_name)
    if not os.path.isfile(ckpt_path) or os.path.getsize(ckpt_path) < 50_000_000:
        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or ""
        ).strip()
        headers = {"User-Agent": "7-Bit-Rocker-Worker/1.0"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        req = urllib.request.Request(ckpt_url, headers=headers)
        tmp_fd, tmp_c = tempfile.mkstemp(prefix=f".{ckpt_name}.", suffix=".tmp", dir=model_cache_dir)
        os.close(tmp_fd)
        try:
            try:
                with urllib.request.urlopen(req, timeout=600) as resp, open(tmp_c, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise RuntimeError(
                        f"Access denied (HTTP {exc.code}) downloading gated Meta DeFormer weights "
                        f"'{ckpt_name}'. Accept Meta's CC-BY-NC 4.0 access form at "
                        "https://huggingface.co/facebook/DeFormer and set your personal Hugging Face "
                        "Read Token in the HF_TOKEN environment variable (or SEVENBR_MODAL_HF_SECRET on Modal)."
                    ) from exc
                raise
            if os.path.getsize(tmp_c) < 50_000_000:
                raise RuntimeError(
                    f"Downloaded checkpoint '{ckpt_name}' is incomplete ({os.path.getsize(tmp_c)} bytes)."
                )
            os.replace(tmp_c, ckpt_path)
        finally:
            if os.path.exists(tmp_c):
                try:
                    os.remove(tmp_c)
                except OSError:
                    pass
    return ckpt_path


def _separate_deformer_12stems(
    audio_wav_path: str,
    out_dir: str,
    model_key: str,
    model_cache_dir: str,
    is_cuda: bool,
) -> dict[str, str]:
    """
    Separate `audio_wav_path` into 12 native instrument stems via Meta's DeFormer
    (`deformer_m`, `deformer_paper_adv`, or `deformer_s`) and write BOTH:
      - The 6 canonical AutoCharter stems (`drums`, `bass`, `vocals`, `guitar=e_guitar+ac_guitar`,
        `piano=piano+keys`, `other=wind+strings+pitched_perc+sitar+sfx`), AND
      - The 9 raw granular DeFormer stems (`e_guitar`, `ac_guitar`, `piano_acoustic`, `keys_synth`,
        `wind`, `strings`, `pitched_perc`, `sitar`, `sfx`) for direct inspection & Stage 3 routing.
    """
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from deformer import Separator as DeFormerSeparator
    from deformer import load_model as load_deformer_model
    from deformer import read_audio as read_deformer_audio
    from deformer.model.blocks import PerSlotReadout

    class _SlotChunkedDeFormer(torch.nn.Module):
        """
        Mathematically identical low-VRAM inference wrapper around `DeFormer`:
        upstream `DeFormer.forward()` folds all K=12 independent stem slots onto the batch axis
        simultaneously through the high-resolution `JointFusionLayer` decoder (~23+ GB VRAM, OOM
        on 24 GB L4 / 16 GB T4). Decoding 1 slot at a time cuts peak decoder VRAM ~12x (~3.5 GB)
        with identical outputs because stem streams never interact downstream of `DeMixBottleneck`.
        """

        def __init__(self, inner: torch.nn.Module):
            super().__init__()
            self.inner = inner
            self.cfg = inner.cfg

        def forward(self, mix: torch.Tensor) -> torch.Tensor:
            B, _, L = mix.shape
            pad = self.inner.cfg.stft_padding()
            spec = self.inner._stft(F.pad(mix, (0, pad)))
            with self.inner._body_autocast(spec):
                latent, levels = self.inner._encode(spec)
                slots = self.inner.bottleneck(latent)  # [B, K, Fr, T, C]
                del latent
                slots_b = slots.permute(0, 1, 4, 2, 3)  # [B, K, C, Fr, T]
                del slots
                rev_levels = list(reversed(levels))
                stems_spec_list = []
                for k in range(self.inner.n_slots):
                    xk = slots_b[:, k]  # [B, C, Fr, T]
                    for fusion, upsample, (skip, sizes, sizes_in) in zip(
                        self.inner.fusions, self.inner.upsamplers, rev_levels
                    ):
                        xk = fusion(xk, skip)
                        if isinstance(upsample, PerSlotReadout):
                            xk = upsample.slots[k](xk, sizes, sizes_in)
                        else:
                            xk = upsample(xk, sizes, sizes_in)
                    stems_spec_list.append(xk)
                stems_spec = torch.stack(stems_spec_list, dim=1).flatten(0, 1)
            return self.inner._istft(stems_spec, B)[..., :L]

    ckpt_path = _ensure_deformer_weights(model_key, model_cache_dir)
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if is_cuda else "cpu"

    total_vram_gb = 0.0
    if is_cuda:
        try:
            total_vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
        except Exception:
            total_vram_gb = 0.0

    model = load_deformer_model(ckpt_path, device=device)
    # On >= 40 GB GPUs (H100/A100/L40S), run native batched decoder at full Tensor Core throughput;
    # on <= 24 GB GPUs (L4/T4), decode 1 slot at a time to stay within VRAM limits.
    if is_cuda and total_vram_gb >= 36.0:
        infer_model: torch.nn.Module = model
        eff_batch_size = 2 if total_vram_gb >= 70.0 else 1
    else:
        infer_model = _SlotChunkedDeFormer(model).eval()
        eff_batch_size = 1

    sep = DeFormerSeparator(infer_model, overlap=0.5, batch_size=eff_batch_size)
    wav, sr = read_deformer_audio(audio_wav_path)
    stems = sep.separate(wav, sr)
    del sep, infer_model, model
    if is_cuda:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def _to_np(t: Any) -> Any:
        return t.detach().float().cpu().numpy().T  # [N, C]

    arrs = {name: _to_np(tensor) for name, tensor in stems.items()}
    ref_shape = next(iter(arrs.values())).shape
    zeros = np.zeros(ref_shape, dtype=np.float32)

    def _get(k: str) -> Any:
        return arrs.get(k, zeros)

    export_map: dict[str, Any] = {
        # 6 canonical AutoCharter stems (drop-in pipeline compatible)
        "drums": _get("drums"),
        "bass": _get("bass"),
        "vocals": _get("vocals"),
        "guitar": _get("e_guitar") + _get("ac_guitar"),
        "piano": _get("piano") + _get("keys"),
        "other": (
            _get("wind")
            + _get("strings")
            + _get("pitched_perc")
            + _get("sitar")
            + _get("sfx")
        ),
        # 9 raw granular DeFormer stems
        "e_guitar": _get("e_guitar"),
        "ac_guitar": _get("ac_guitar"),
        "piano_acoustic": _get("piano"),
        "keys_synth": _get("keys"),
        "wind": _get("wind"),
        "strings": _get("strings"),
        "pitched_perc": _get("pitched_perc"),
        "sitar": _get("sitar"),
        "sfx": _get("sfx"),
    }

    def _safe_peak_export(arr: Any, ceiling: float = 0.98) -> Any:
        pk = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if pk > ceiling:
            return (arr * (ceiling / pk)).astype(np.float32)
        return arr.astype(np.float32)

    out_paths: dict[str, str] = {}
    for role, data in export_map.items():
        p = os.path.join(out_dir, f"{role}.wav")
        sf.write(p, _safe_peak_export(data, ceiling=0.98), int(sr), format="WAV", subtype="FLOAT")
        out_paths[role] = p
    return out_paths


def _normalize_input_to_pcm16_wav(src_path: str, dst_wav_path: str) -> str:
    """
    Decode compressed uploads (MP3, M4A, OGG, FLAC, etc.) to canonical 44.1 kHz PCM_16 stereo WAV.
    Prevents `audio-separator` + `use_soundfile=True` from copying an incompatible input subtype
    (such as MP3 `MPEG_LAYER_III`) into WAV stem exports.
    """
    import soundfile as sf

    if os.path.splitext(src_path)[1].lower() == ".wav":
        try:
            info = sf.info(src_path)
            if (
                info.format == "WAV"
                and info.subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT")
                and int(info.samplerate) == 44100
                and int(info.channels) == 2
            ):
                return src_path
        except Exception:
            pass

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-v",
                "error",
                "-i",
                src_path,
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                dst_wav_path,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return dst_wav_path

    data, sr = sf.read(src_path, dtype="float32", always_2d=True)
    sf.write(dst_wav_path, data, sr, format="WAV", subtype="PCM_16")
    return dst_wav_path


def separate_audio_bytes_to_stem_zip(
    audio_bytes: bytes,
    filename: str = "track.mp3",
    model_key: str = "bs_roformer_sw",
    stem_format: str = "flac",
    model_cache_dir: str = "/models",
    hybrid_bass_rescue: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """
    Separate `audio_bytes` into canonical stems inside an ephemeral temp directory
    and return `(zip_bytes, manifest_dict)`. Temporary audio is wiped unconditionally.

    Optional Stage 1b enhancement (on the same GPU container):
      - `hybrid_bass_rescue=True` (default for `bs_roformer_sw`): when BS-Roformer-SW leaves
        long silent bass dropouts (`>= 12s` contiguous or `>= 15%` active song time), runs
        `htdemucs_6s` and splices real Demucs bass strictly into BS-Roformer-SW's silent gaps.
    """
    if not audio_bytes:
        raise ValueError("Empty audio payload received.")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Audio payload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB safety limit.")

    import soundfile as sf
    import torch

    eff_key = model_key.strip().lower() if model_key else "bs_roformer_sw"
    if eff_key not in ALLOWED_MODELS:
        eff_key = "bs_roformer_sw"
    model_filename = ALLOWED_MODELS[eff_key]
    use_flac = str(stem_format or "flac").strip().lower() != "wav"
    ext_out = "flac" if use_flac else "wav"

    os.makedirs(model_cache_dir, exist_ok=True)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="7br_ephemeral_") as work_dir:
        in_dir = os.path.join(work_dir, "in")
        raw_out = os.path.join(work_dir, "out")
        pack_dir = os.path.join(work_dir, "pack")
        for d in (in_dir, raw_out, pack_dir):
            os.makedirs(d, exist_ok=True)

        safe_ext = os.path.splitext(os.path.basename(filename or "track.mp3"))[1].lower()
        if safe_ext not in (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"):
            safe_ext = ".mp3"
        src_path = os.path.join(in_dir, f"input{safe_ext}")
        with open(src_path, "wb") as fh:
            fh.write(audio_bytes)
        sep_input_path = _normalize_input_to_pcm16_wav(
            src_path, os.path.join(in_dir, "input_pcm16.wav")
        )

        # audio-separator + use_soundfile=True fails with "Invalid combination of format, subtype and endian"
        # when writing FLAC directly; emit WAV first and transcode to PCM_16 FLAC below.
        is_cuda = torch.cuda.is_available()
        raw_stems: dict[str, str] = {}
        hybrid_bass_rescue_used = False
        hybrid_bass_rescue_seconds = 0.0

        if eff_key in DEFORMER_MODELS:
            raw_stems = _separate_deformer_12stems(
                sep_input_path, raw_out, eff_key, model_cache_dir, is_cuda
            )
        else:
            from audio_separator.separator import Separator

            sep = Separator(
                model_file_dir=model_cache_dir,
                output_dir=raw_out,
                output_format="WAV",
                use_soundfile=True,
                use_autocast=is_cuda,
                mdxc_params={
                    "segment_size": 256,
                    "override_model_segment_size": False,
                    "batch_size": 8 if is_cuda else 1,
                    "overlap": 2,
                },
            )
            sep.load_model(model_filename=model_filename)
            out_files = sep.separate(sep_input_path)
            del sep
            if is_cuda:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            for out_p in out_files:
                abs_p = out_p if os.path.isabs(out_p) else os.path.join(raw_out, os.path.basename(out_p))
                bn_low = os.path.basename(abs_p).lower()
                canon_role = next((role for tag, role in STEM_TAG_MAP.items() if tag in bn_low), None)
                if canon_role and os.path.isfile(abs_p):
                    raw_stems[canon_role] = abs_p

            if len(raw_stems) < 4:
                raise RuntimeError(f"Stem separator produced only {len(raw_stems)} stems ({sorted(raw_stems)}).")

            # Conditional Stage 1b: Hybrid Demucs Bass Stem Rescue when BS-Roformer-SW drops bass to silence
            if (
                eff_key == "bs_roformer_sw"
                and bool(hybrid_bass_rescue)
                and "bass" in raw_stems
                and "guitar" in raw_stems
            ):
                gap_info = _detect_bsr_bass_dropout_needing_demucs(raw_stems)
                if gap_info.get("needs_rescue", False):
                    dem_out = os.path.join(work_dir, "demucs_bass_rescue")
                    os.makedirs(dem_out, exist_ok=True)
                    try:
                        sep_dem = Separator(
                            model_file_dir=model_cache_dir,
                            output_dir=dem_out,
                            output_format="WAV",
                            use_soundfile=True,
                            use_autocast=is_cuda,
                        )
                        sep_dem.load_model(model_filename=ALLOWED_MODELS["htdemucs_6s"])
                        dem_files = sep_dem.separate(sep_input_path)
                        del sep_dem
                        if is_cuda:
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                        dem_bass_p = next(
                            (
                                (p if os.path.isabs(p) else os.path.join(dem_out, os.path.basename(p)))
                                for p in dem_files
                                if "_(bass)_" in os.path.basename(p).lower()
                            ),
                            None,
                        )
                        if dem_bass_p and os.path.isfile(dem_bass_p):
                            rescued_bass_p = os.path.join(work_dir, "bass_hybrid_rescued.wav")
                            spliced_sec = _splice_demucs_bass_into_silent_gaps(
                                raw_stems["bass"],
                                dem_bass_p,
                                rescued_bass_p,
                                bsr_drums_path=raw_stems.get("drums"),
                            )
                            if spliced_sec >= 3.0 and os.path.isfile(rescued_bass_p):
                                raw_stems["bass"] = rescued_bass_p
                                hybrid_bass_rescue_used = True
                                hybrid_bass_rescue_seconds = round(float(spliced_sec), 1)
                    except Exception as exc_dem:
                        print(f"[7BR Worker] Hybrid Demucs bass rescue skipped ({exc_dem})", flush=True)

        saved_stems: list[str] = []
        for canon_role, abs_p in sorted(raw_stems.items()):
            if not os.path.isfile(abs_p):
                continue
            dst_name = f"{canon_role}.{ext_out}"
            dst_path = os.path.join(pack_dir, dst_name)
            actual_ext = os.path.splitext(abs_p)[1].lower().lstrip(".")
            if use_flac and actual_ext != "flac":
                data, sr = sf.read(abs_p, dtype="float32", always_2d=True)
                sf.write(dst_path, data, sr, format="FLAC", subtype="PCM_16")
                try:
                    os.remove(abs_p)
                except Exception:
                    pass
            else:
                shutil.move(abs_p, dst_path)
            saved_stems.append(dst_name)

        device_label = (
            f"CUDA ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available()
            else "CPU"
        )
        elapsed = round(time.perf_counter() - t0, 2)
        manifest = {
            "protocol": PROTOCOL_VERSION,
            "model": model_filename,
            "format": ext_out,
            "device": device_label,
            "elapsed_seconds": elapsed,
            "hybrid_bass_rescue_used": hybrid_bass_rescue_used,
            "hybrid_bass_rescue_seconds": hybrid_bass_rescue_seconds,
            "stems": sorted(saved_stems),
        }
        with open(os.path.join(pack_dir, "7br_stem_pack.json"), "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

        zip_buf = io.BytesIO()
        comp = zipfile.ZIP_STORED if use_flac else zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(zip_buf, "w", compression=comp) as zf:
            for fn in sorted(os.listdir(pack_dir)):
                zf.write(os.path.join(pack_dir, fn), arcname=fn)

        return zip_buf.getvalue(), manifest


# =====================================================================
# MODAL SERVERLESS GPU DEPLOYMENT (`modal deploy modal_stem_worker.py`)
# =====================================================================
try:
    import modal

    app = modal.App("7-bit-rocker-gpu-stemmer")
    model_volume = modal.Volume.from_name("7br-stem-models", create_if_missing=True)

    stemmer_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg", "libsndfile1", "git")
        .pip_install(
            "fastapi[standard]>=0.115.0",
            "python-multipart>=0.0.9",
            "soundfile>=0.12.1",
            "audio-separator[gpu]>=0.47.0",
            "torchaudio>=2.6",
            "deformer @ git+https://github.com/facebookresearch/DeFormer.git",
        )
    )

    _modal_hf_secret_name = os.environ.get("SEVENBR_MODAL_HF_SECRET", "").strip()
    _modal_hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip()
    if _modal_hf_secret_name:
        _deformer_secrets = [modal.Secret.from_name(_modal_hf_secret_name)]
    elif _modal_hf_token:
        _deformer_secrets = [modal.Secret.from_dict({"HF_TOKEN": _modal_hf_token})]
    else:
        _deformer_secrets = []

    @app.cls(
        image=stemmer_image,
        gpu="L4",
        timeout=900,
        scaledown_window=30,
        volumes={"/models": model_volume},
        secrets=_deformer_secrets,
    )
    class SevenBitRockerStemmer:
        @modal.fastapi_endpoint(method="GET", label="7br-stem-health", requires_proxy_auth=True)
        def health(self) -> dict[str, Any]:
            import torch

            dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            return {
                "ok": True,
                "protocol": PROTOCOL_VERSION,
                "service": "7-Bit Rocker BYO Modal GPU Stemmer",
                "device": dev,
                "models": list(ALLOWED_MODELS.keys()),
                "features": ["hybrid_bass_rescue", "deformer_12stem"],
            }

        @modal.fastapi_endpoint(method="POST", label="7br-stem-separate", requires_proxy_auth=True)
        async def separate(self, request: Request) -> Any:
            from fastapi import HTTPException
            from fastapi.responses import Response

            form = await request.form(max_part_size=MAX_UPLOAD_BYTES)
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Missing 'file' multipart audio upload.")

            raw_bytes = await upload.read()
            filename = str(getattr(upload, "filename", None) or "track.mp3")
            model_key = str(form.get("model") or "bs_roformer_sw")
            stem_format = str(form.get("stem_format") or "flac")
            hybrid_bass_rescue = _parse_bool_flag(form.get("hybrid_bass_rescue"), default=True)

            try:
                from starlette.concurrency import run_in_threadpool

                had_models_before = set(os.listdir("/models")) if os.path.isdir("/models") else set()
                zip_bytes, manifest = await run_in_threadpool(
                    separate_audio_bytes_to_stem_zip,
                    audio_bytes=raw_bytes,
                    filename=filename,
                    model_key=model_key,
                    stem_format=stem_format,
                    model_cache_dir="/models",
                    hybrid_bass_rescue=hybrid_bass_rescue,
                )
                had_models_after = set(os.listdir("/models")) if os.path.isdir("/models") else set()
                if had_models_after != had_models_before:
                    model_volume.commit()
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Separation failed: {exc}") from exc

            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={
                    "X-7BR-Protocol": PROTOCOL_VERSION,
                    "X-7BR-Device": str(manifest.get("device", "")),
                    "X-7BR-Elapsed": str(manifest.get("elapsed_seconds", "")),
                    "X-7BR-Hybrid-Bass-Sec": str(manifest.get("hybrid_bass_rescue_seconds", 0.0)),
                },
            )

    @app.cls(
        image=stemmer_image,
        gpu="H100",
        timeout=900,
        scaledown_window=30,
        volumes={"/models": model_volume},
        secrets=_deformer_secrets,
    )
    class DeFormerH100Stemmer:
        """Dedicated H100 endpoint for 12-stem Meta DeFormer (`deformer_m` / `deformer_paper_adv`)."""

        @modal.fastapi_endpoint(method="GET", label="7br-deformer-health", requires_proxy_auth=True)
        def health(self) -> dict[str, Any]:
            import torch

            dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            return {
                "ok": True,
                "protocol": PROTOCOL_VERSION,
                "service": "7-Bit Rocker BYO Modal H100 DeFormer 12-Stem Worker",
                "device": dev,
                "models": list(DEFORMER_MODELS.keys()),
                "features": ["deformer_12stem"],
            }

        @modal.fastapi_endpoint(method="POST", label="7br-deformer-separate", requires_proxy_auth=True)
        async def separate(self, request: Request) -> Any:
            from fastapi import HTTPException
            from fastapi.responses import Response

            form = await request.form(max_part_size=MAX_UPLOAD_BYTES)
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Missing 'file' multipart audio upload.")

            raw_bytes = await upload.read()
            filename = str(getattr(upload, "filename", None) or "track.mp3")
            req_model_key = str(form.get("model") or "deformer_m").strip().lower()
            if req_model_key and req_model_key not in DEFORMER_MODELS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Model '{req_model_key}' is handled by the 6-stem '7br-stem-separate' endpoint, not '7br-deformer-separate'.",
                )
            model_key = req_model_key or "deformer_m"
            stem_format = str(form.get("stem_format") or "flac")

            try:
                from starlette.concurrency import run_in_threadpool

                had_models_before = set(os.listdir("/models")) if os.path.isdir("/models") else set()
                zip_bytes, manifest = await run_in_threadpool(
                    separate_audio_bytes_to_stem_zip,
                    audio_bytes=raw_bytes,
                    filename=filename,
                    model_key=model_key,
                    stem_format=stem_format,
                    model_cache_dir="/models",
                    hybrid_bass_rescue=False,
                )
                had_models_after = set(os.listdir("/models")) if os.path.isdir("/models") else set()
                if had_models_after != had_models_before:
                    model_volume.commit()
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Separation failed: {exc}") from exc

            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={
                    "X-7BR-Protocol": PROTOCOL_VERSION,
                    "X-7BR-Device": str(manifest.get("device", "")),
                    "X-7BR-Elapsed": str(manifest.get("elapsed_seconds", "")),
                    "X-7BR-Hybrid-Bass-Sec": "0.0",
                },
            )

except ImportError:
    modal = None  # Allows running `--serve-local` on a home gaming PC without `modal` installed


# =====================================================================
# OPTIONAL SELF-HOSTED LAN GAMING PC SERVER (`--serve-local`)
# =====================================================================
def build_local_fastapi_app(expected_bearer_token: str, model_cache_dir: str):
    """Build an authenticated local/LAN FastAPI server speaking the exact same 7BR stem protocol."""
    from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
    from fastapi.responses import Response

    if not expected_bearer_token or len(expected_bearer_token.strip()) < 8:
        raise ValueError("Refusing to start without a bearer token of at least 8 characters (--token).")

    clean_expected = expected_bearer_token.strip()
    local_app = FastAPI(title="7-Bit Rocker Self-Hosted GPU Stemmer", docs_url=None, redoc_url=None)

    def _verify_auth(authorization: str | None) -> None:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Missing Authorization: Bearer <token> header.")
        provided = authorization[7:].strip()
        if not hmac.compare_digest(provided.encode("utf-8"), clean_expected.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Invalid bearer token.")

    @local_app.get("/health")
    def health_endpoint(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        _verify_auth(authorization)
        import torch

        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        return {
            "ok": True,
            "protocol": PROTOCOL_VERSION,
            "service": "7-Bit Rocker Self-Hosted GPU Stemmer",
            "device": dev,
            "models": list(ALLOWED_MODELS.keys()),
            "features": ["hybrid_bass_rescue", "deformer_12stem"],
        }

    @local_app.post("/separate")
    async def separate_endpoint(
        file: UploadFile = File(...),
        model: str = Form(default="bs_roformer_sw"),
        stem_format: str = Form(default="flac"),
        hybrid_bass_rescue: str = Form(default="1"),
        authorization: str | None = Header(default=None),
    ) -> Response:
        _verify_auth(authorization)
        from starlette.concurrency import run_in_threadpool

        chunks: list[bytes] = []
        total_read = 0
        while True:
            blk = await file.read(1048576)
            if not blk:
                break
            total_read += len(blk)
            if total_read > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Audio payload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB safety limit.",
                )
            chunks.append(blk)
        raw_bytes = b"".join(chunks)
        try:
            zip_bytes, manifest = await run_in_threadpool(
                separate_audio_bytes_to_stem_zip,
                audio_bytes=raw_bytes,
                filename=file.filename or "track.mp3",
                model_key=model,
                stem_format=stem_format,
                model_cache_dir=model_cache_dir,
                hybrid_bass_rescue=_parse_bool_flag(hybrid_bass_rescue, default=True),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Separation failed: {exc}") from exc

        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "X-7BR-Protocol": PROTOCOL_VERSION,
                "X-7BR-Device": str(manifest.get("device", "")),
                "X-7BR-Elapsed": str(manifest.get("elapsed_seconds", "")),
                "X-7BR-Hybrid-Bass-Sec": str(manifest.get("hybrid_bass_rescue_seconds", 0.0)),
            },
        )

    return local_app


def _cli_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="7-Bit Rocker BYO GPU Stem Worker (Modal or Local LAN)")
    parser.add_argument("--serve-local", action="store_true", help="Run as a local/LAN FastAPI server on this PC")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for --serve-local (use 0.0.0.0 for LAN)")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8765")),
        help="Bind port for --serve-local (default: $PORT or 8765)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("SEVENBR_WORKER_TOKEN", ""),
        help="Mandatory Bearer secret token (>= 8 chars) or set SEVENBR_WORKER_TOKEN",
    )
    parser.add_argument(
        "--model-dir",
        default=os.path.join(os.path.expanduser("~"), ".cache", "7br_stem_models"),
        help="Directory to cache downloaded separation checkpoints",
    )
    args = parser.parse_args()
    if not args.serve_local:
        parser.print_help()
        print("\nTo deploy on Modal Cloud GPU, run:  modal deploy cloud_worker/modal_stem_worker.py")
        return

    import uvicorn

    fastapi_app = build_local_fastapi_app(args.token, args.model_dir)
    print(f"[7BR GPU Worker] Listening on http://{args.host}:{args.port}/separate (Bearer auth active)")
    uvicorn.run(fastapi_app, host=args.host, port=args.port)


if __name__ == "__main__":
    _cli_main()
