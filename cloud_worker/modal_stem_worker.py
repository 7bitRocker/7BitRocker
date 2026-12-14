"""
7-Bit Rocker (v7.0.0) — Bring-Your-Own Cloud / LAN GPU 6-Stem Worker
====================================================================

Deploy this worker on your OWN personal Modal account (uses Modal's renewing
$30/month free Starter GPU credits; scales to $0 when idle) OR run it on your
own home gaming PC over LAN (`python modal_stem_worker.py --serve-local`).

IMPORTANT LICENSING & PRIVACY BOUNDARIES:
  1. Unbundled Weights: This script contains ZERO bundled neural weights. When
     deployed by an individual user to their own Modal workspace, upstream
     separation checkpoints (`BS-Roformer-SW.ckpt` or `htdemucs_6s.yaml`) are
     downloaded directly by that user's container into their own private
     `modal.Volume` (`7br-stem-models`).
  2. Personal / Non-Commercial Default Checkpoints: Community checkpoints such
     as `BS-Roformer-SW.ckpt` have unverified/non-commercial weight provenance
     and are intended strictly for personal, non-commercial hobbyist charting.
     Commercial Edition licensees must configure commercially cleared models.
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
     7-Bit Rocker -> 3. SETTINGS -> Cloud / Remote GPU Stemmer.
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
import zipfile
from typing import Any

try:
    from fastapi import Request
except ImportError:
    Request = Any  # type: ignore[misc,assignment]

PROTOCOL_VERSION = "7br-stem-v1"
ALLOWED_MODELS = {
    "bs_roformer_sw": "BS-Roformer-SW.ckpt",
    "htdemucs_6s": "htdemucs_6s.yaml",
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
            if info.format == "WAV" and info.subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT"):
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
) -> tuple[bytes, dict[str, Any]]:
    """
    Separate `audio_bytes` into 6 canonical stems inside an ephemeral temp directory
    and return `(zip_bytes, manifest_dict)`. Temporary audio is wiped unconditionally.
    """
    if not audio_bytes:
        raise ValueError("Empty audio payload received.")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Audio payload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB safety limit.")

    import soundfile as sf
    import torch
    from audio_separator.separator import Separator

    eff_key = model_key.strip().lower() if model_key else "bs_roformer_sw"
    model_filename = ALLOWED_MODELS.get(eff_key, ALLOWED_MODELS["bs_roformer_sw"])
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

        saved_stems: list[str] = []
        for out_p in out_files:
            abs_p = out_p if os.path.isabs(out_p) else os.path.join(raw_out, os.path.basename(out_p))
            bn_low = os.path.basename(abs_p).lower()
            canon_role = next((role for tag, role in STEM_TAG_MAP.items() if tag in bn_low), None)
            if canon_role and os.path.isfile(abs_p):
                dst_name = f"{canon_role}.{ext_out}"
                dst_path = os.path.join(pack_dir, dst_name)
                actual_ext = os.path.splitext(abs_p)[1].lower().lstrip(".")
                if use_flac and actual_ext != "flac":
                    data, sr = sf.read(abs_p, dtype="float32", always_2d=True)
                    sf.write(dst_path, data, sr, format="FLAC", subtype="PCM_16")
                    os.remove(abs_p)
                else:
                    shutil.move(abs_p, dst_path)
                saved_stems.append(dst_name)

        if len(saved_stems) < 4:
            raise RuntimeError(f"Stem separator produced only {len(saved_stems)} stems ({saved_stems}).")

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
        .apt_install("ffmpeg", "libsndfile1")
        .pip_install(
            "fastapi[standard]>=0.115.0",
            "python-multipart>=0.0.9",
            "soundfile>=0.12.1",
            "audio-separator[gpu]>=0.47.0",
        )
    )

    @app.cls(
        image=stemmer_image,
        gpu="L4",
        timeout=600,
        scaledown_window=30,
        volumes={"/models": model_volume},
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

            try:
                zip_bytes, manifest = separate_audio_bytes_to_stem_zip(
                    audio_bytes=raw_bytes,
                    filename=filename,
                    model_key=model_key,
                    stem_format=stem_format,
                    model_cache_dir="/models",
                )
                # Persist newly downloaded model checkpoint (never user audio!)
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
            "service": "7-Bit Rocker Self-Hosted LAN GPU Stemmer",
            "device": dev,
            "models": list(ALLOWED_MODELS.keys()),
        }

    @local_app.post("/separate")
    async def separate_endpoint(
        file: UploadFile = File(...),
        model: str = Form(default="bs_roformer_sw"),
        stem_format: str = Form(default="flac"),
        authorization: str | None = Header(default=None),
    ) -> Response:
        _verify_auth(authorization)
        raw_bytes = await file.read()
        try:
            zip_bytes, manifest = separate_audio_bytes_to_stem_zip(
                audio_bytes=raw_bytes,
                filename=file.filename or "track.mp3",
                model_key=model,
                stem_format=stem_format,
                model_cache_dir=model_cache_dir,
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
            },
        )

    return local_app


def _cli_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="7-Bit Rocker BYO GPU Stem Worker (Modal or Local LAN)")
    parser.add_argument("--serve-local", action="store_true", help="Run as a local/LAN FastAPI server on this PC")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for --serve-local (use 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for --serve-local (default: 8765)")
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
