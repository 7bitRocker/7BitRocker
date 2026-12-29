"""Opt-in BYO Remote / Cloud GPU stem-separation client and safe Stem-Pack (.zip) extractor."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from ..runtime.paths import SUPPORTED_AUDIO_EXTENSIONS, autocharter_repo_root
from .interface import CancelCheck, ChartCancelledError

COLAB_STEMMER_GITHUB_URL = (
    "https://colab.research.google.com/github/7bitRocker/7BitRocker/"
    "blob/main/cloud_worker/7Bit_Rocker_Colab_GPU_Stemmer.ipynb"
)
REMOTE_STEM_MODELS: tuple[tuple[str, str], ...] = (
    ("bs_roformer_sw", "[Tier 2 · Studio 6-Stem] BS-Roformer-SW (~20–35s Modal L4 / ~30–60s Colab T4)"),
    ("deformer_m", "[Tier 3 · Flagship 12-Stem] Meta DeFormer (~1.5–3 min Modal H100 / ~3–5 min Colab A100)"),
    ("htdemucs_6s", "[Tier 1 · Fast 6-Stem] HTDemucs 6-Stem (~15–25s GPU)"),
)
VALID_REMOTE_STEM_MODEL_KEYS: frozenset[str] = frozenset(k for k, _ in REMOTE_STEM_MODELS) | {
    "deformer_paper_adv",
    "deformer_s",
}


def resolve_remote_endpoint_for_model(endpoint_url: str, model_key: str) -> str:
    """
    Route `.modal.run` endpoints symmetrically between the 6-stem L4 worker and H100 DeFormer worker:
      - `deformer_*`: `...7br-stem-separate...modal.run` -> `...7br-deformer-separate...modal.run`
      - `bs_roformer_sw` / `htdemucs_6s`: `...7br-deformer-separate...modal.run` -> `...7br-stem-separate...modal.run`
    LAN `/separate` URLs are returned unchanged.
    """
    clean_url = (endpoint_url or "").strip()
    if not clean_url:
        return clean_url
    probe_url = clean_url if "://" in clean_url else f"https://{clean_url}"
    parsed = urlparse(probe_url)
    host_low = (parsed.hostname or parsed.netloc or "").lower()
    if not host_low.endswith(".modal.run"):
        return clean_url
    m_low = str(model_key or "").strip().lower()
    is_df = m_low.startswith("deformer_")
    rebuilt = parsed.netloc
    if is_df and "7br-stem-separate" in rebuilt.lower():
        rebuilt = re.sub(r"7br-stem-separate", "7br-deformer-separate", rebuilt, flags=re.IGNORECASE)
    elif (not is_df) and m_low and "7br-deformer-separate" in rebuilt.lower():
        rebuilt = re.sub(r"7br-deformer-separate", "7br-stem-separate", rebuilt, flags=re.IGNORECASE)
    return parsed._replace(netloc=rebuilt).geturl()


def local_colab_notebook_path() -> Path:
    """Return path to the bundled local Colab GPU Stemmer notebook if present."""
    return autocharter_repo_root() / "cloud_worker" / "7Bit_Rocker_Colab_GPU_Stemmer.ipynb"


def local_cloud_setup_guide_path() -> Path:
    """Return path to the local Modal / Colab GPU setup guide (`cloud_worker/README.md`)."""
    return autocharter_repo_root() / "cloud_worker" / "README.md"


def validate_remote_endpoint_url(raw_url: str) -> str:
    """Validate and normalize an HTTP(S) remote stemmer endpoint URL."""
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("Remote GPU endpoint URL is empty.")
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ValueError(
            "Invalid endpoint URL. Expected an https:// (Modal) or http:// (home LAN) URL."
        )
    return url


def build_remote_stem_auth_headers(auth_token: str) -> dict[str, str]:
    """
    Build authentication headers from `auth_token`:
      - Modal Proxy Auth format `wk-...:ws-...` or `wk-....ws-...` -> `Modal-Key` + `Modal-Secret` headers.
      - Generic token `<secret>` -> `Authorization: Bearer <secret>` header.
    """
    tok = (auth_token or "").strip()
    if not tok:
        return {}
    if tok.lower().startswith("bearer "):
        tok = tok[7:].strip()
    for sep in (":", "."):
        if sep in tok:
            left, right = tok.split(sep, 1)
            left_s, right_s = left.strip(), right.strip()
            if left_s.startswith("wk-") and right_s.startswith("ws-"):
                return {
                    "Modal-Key": left_s,
                    "Modal-Secret": right_s,
                }
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def derive_health_url(separate_url: str) -> str:
    """Derive the companion `/health` or `-health.modal.run` probe URL from a `/separate` URL."""
    clean = validate_remote_endpoint_url(separate_url)
    parsed = urlparse(clean)
    host_low = parsed.netloc.lower()
    if host_low.endswith(".modal.run") and "-separate." in host_low:
        rebuilt_host = re.sub(
            r"-separate(?=(?:\.[a-z0-9-]+)*\.modal\.run$)",
            "-health",
            parsed.netloc,
            flags=re.IGNORECASE,
        )
        return parsed._replace(netloc=rebuilt_host, path=parsed.path or "/").geturl()
    if parsed.path.rstrip("/").endswith("/separate"):
        new_path = parsed.path.rstrip("/")[: -len("/separate")] + "/health"
        return parsed._replace(path=new_path).geturl()
    base_path = parsed.path.rstrip("/")
    return parsed._replace(path=f"{base_path}/health").geturl()


def probe_remote_stem_endpoint(
    endpoint_url: str,
    auth_token: str,
    timeout: float = 35.0,
    model_key: str = "",
) -> dict[str, Any]:
    """Probe the remote GPU stemmer's health endpoint and return status details."""
    import requests

    eff_ep = resolve_remote_endpoint_for_model(validate_remote_endpoint_url(endpoint_url), model_key) if model_key else validate_remote_endpoint_url(endpoint_url)
    health_url = derive_health_url(eff_ep)
    headers = build_remote_stem_auth_headers(auth_token)
    resp = requests.get(health_url, headers=headers, timeout=timeout)
    if resp.status_code in (401, 403):
        raise RuntimeError(
            f"Authentication rejected (HTTP {resp.status_code}). Check your Modal Proxy Token (wk-...:ws-...) or Bearer token."
        )
    resp.raise_for_status()
    payload = resp.json() if resp.content else {}
    if not isinstance(payload, dict):
        payload = {}
    return {
        "ok": bool(payload.get("ok", True)),
        "device": str(payload.get("device") or "Remote GPU"),
        "service": str(payload.get("service") or "Remote Stem Worker"),
        "protocol": str(payload.get("protocol") or ""),
        "health_url": health_url,
    }


def extract_stem_pack_zip_safely(
    zip_source: Path | bytes,
    dest_dir: Path,
) -> list[Path]:
    """
    Safely unpack a 7-Bit Rocker Stem Pack `.zip` (from Colab or Remote GPU) into `dest_dir`,
    preventing path traversal (`..`), ignoring `__MACOSX`, and flattening single-subfolder zips.
    Returns sorted list of extracted audio stem files.
    """
    import io

    tmp_dir = dest_dir.parent / f".{dest_dir.name}.tmp_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    resolved_tmp = tmp_dir.resolve()

    allowed_exts = set(SUPPORTED_AUDIO_EXTENSIONS) | {".json", ".lrc", ".txt", ".mid"}
    zf_ctx = (
        zipfile.ZipFile(io.BytesIO(zip_source), "r")
        if isinstance(zip_source, (bytes, bytearray))
        else zipfile.ZipFile(zip_source, "r")
    )
    extracted_audio: list[Path] = []
    try:
        with zf_ctx as zf:
            infos = [zi for zi in zf.infolist() if not zi.is_dir()]
            for zi in infos:
                norm_parts = [
                    pt
                    for pt in zi.filename.replace("\\", "/").split("/")
                    if pt and pt not in (".", "..")
                ]
                if not norm_parts or norm_parts[0].startswith("__MACOSX"):
                    continue
                leaf_name = norm_parts[-1]
                if leaf_name.startswith("."):
                    continue
                ext_low = Path(leaf_name).suffix.lower()
                if ext_low not in allowed_exts:
                    continue
                out_file = (resolved_tmp / leaf_name).resolve()
                if out_file.parent != resolved_tmp:
                    raise ValueError(f"Unsafe archive entry rejected: {zi.filename}")
                with zf.open(zi, "r") as src_f, open(out_file, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                if ext_low in SUPPORTED_AUDIO_EXTENSIONS:
                    extracted_audio.append(out_file)

        if not extracted_audio:
            raise ValueError("ZIP archive does not contain any supported audio stem files.")

        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        tmp_dir.rename(dest_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return sorted(
        p for p in dest_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )


def _file_sha256_short(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(131072)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


class _MultipartAudioUpload:
    """Streaming RFC 7578 multipart/form-data body that avoids huge single-buffer TLS writes."""

    def __init__(self, file_path: Path, fields: dict[str, str], field_name: str = "file") -> None:
        self.file_path = Path(file_path)
        self.boundary = f"----7BRBoundary{uuid.uuid4().hex}"
        safe_name = re.sub(r'[\\"\r\n]+', "_", self.file_path.name) or "track.mp3"

        pre_parts: list[bytes] = []
        for k, v in fields.items():
            safe_k = re.sub(r'[\\"\r\n]+', "_", str(k))
            pre_parts.append(
                f'--{self.boundary}\r\nContent-Disposition: form-data; name="{safe_k}"\r\n\r\n{v}\r\n'.encode(
                    "utf-8"
                )
            )
        safe_field = re.sub(r'[\\"\r\n]+', "_", str(field_name)) or "file"
        pre_parts.append(
            (
                f'--{self.boundary}\r\nContent-Disposition: form-data; name="{safe_field}"; '
                f'filename="{safe_name}"\r\nContent-Type: application/octet-stream\r\n\r\n'
            ).encode("utf-8")
        )
        self._preamble = b"".join(pre_parts)
        self._epilogue = f"\r\n--{self.boundary}--\r\n".encode("utf-8")
        self._file_size = int(self.file_path.stat().st_size)
        self._fh = open(self.file_path, "rb")
        self._pre_pos = 0
        self._epi_pos = 0

    @property
    def content_type(self) -> str:
        return f"multipart/form-data; boundary={self.boundary}"

    def __len__(self) -> int:
        return len(self._preamble) + self._file_size + len(self._epilogue)

    def reset(self) -> None:
        self._pre_pos = 0
        self._epi_pos = 0
        self._fh.seek(0)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks = []
            if self._pre_pos < len(self._preamble):
                chunks.append(self._preamble[self._pre_pos :])
                self._pre_pos = len(self._preamble)
            chunks.append(self._fh.read())
            if self._epi_pos < len(self._epilogue):
                chunks.append(self._epilogue[self._epi_pos :])
                self._epi_pos = len(self._epilogue)
            return b"".join(chunks)

        if size == 0:
            return b""

        remaining = int(size)
        out = bytearray()

        if self._pre_pos < len(self._preamble) and remaining > 0:
            take = min(remaining, len(self._preamble) - self._pre_pos)
            out.extend(self._preamble[self._pre_pos : self._pre_pos + take])
            self._pre_pos += take
            remaining -= take

        if self._pre_pos >= len(self._preamble) and remaining > 0:
            file_chunk = self._fh.read(remaining)
            if file_chunk:
                out.extend(file_chunk)
                remaining -= len(file_chunk)

        if remaining > 0 and self._epi_pos < len(self._epilogue):
            take = min(remaining, len(self._epilogue) - self._epi_pos)
            out.extend(self._epilogue[self._epi_pos : self._epi_pos + take])
            self._epi_pos += take

        return bytes(out)

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self) -> _MultipartAudioUpload:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _prewarm_modal_endpoint_if_applicable(
    clean_url: str,
    headers: dict[str, str],
    is_cancelled: CancelCheck | None = None,
) -> None:
    """Wake cold `.modal.run` containers on `-health` before streaming a multi-MB audio upload."""
    import requests

    if not urlparse(clean_url).netloc.lower().endswith(".modal.run"):
        return
    if is_cancelled is not None and is_cancelled():
        raise ChartCancelledError("Charting cancelled by user.")
    health_url = derive_health_url(clean_url)
    if health_url == clean_url:
        return
    try:
        resp = requests.get(health_url, headers=headers, timeout=(15.0, 90.0))
    except Exception:
        return
    if getattr(resp, "status_code", 200) in (401, 403):
        raise RuntimeError(
            f"Remote GPU endpoint rejected authentication (HTTP {resp.status_code}). "
            "Verify your Modal Proxy Token (wk-...:ws-...) or Bearer token in Settings."
        )


def _same_origin(url_a: str, url_b: str) -> bool:
    """Return True strictly when two URLs share scheme, lowercase host, and effective port."""
    pa = urlparse(url_a)
    pb = urlparse(url_b)
    sa, sb = (pa.scheme or "").lower(), (pb.scheme or "").lower()
    ha, hb = (pa.hostname or "").lower(), (pb.hostname or "").lower()
    port_a = pa.port or (443 if sa == "https" else (80 if sa == "http" else None))
    port_b = pb.port or (443 if sb == "https" else (80 if sb == "http" else None))
    return bool(sa and ha and sa == sb and ha == hb and port_a == port_b)


def _sleep_cancelable(seconds: float, is_cancelled: CancelCheck | None = None) -> None:
    waited = 0.0
    total = max(0.0, float(seconds))
    while waited < total:
        if is_cancelled is not None and is_cancelled():
            raise ChartCancelledError("Charting cancelled by user.")
        step = min(0.25, total - waited)
        time.sleep(step)
        waited += step


def _resolve_async_stem_job(
    initial_resp: Any,
    base_endpoint_url: str,
    auth_headers: dict[str, str],
    timeout_seconds: float,
    poll_interval_seconds: float = 2.0,
    is_cancelled: CancelCheck | None = None,
) -> tuple[bytes, dict[str, str]]:
    """
    Poll an optional HTTP `202 Accepted` async separation job until it returns a `.zip` archive
    (either directly on a `200` poll response or via a JSON `completed` payload's `download_url`).
    Auth headers are sent ONLY to same-origin URLs so tokens never leak to presigned S3/R2/GCS URLs.
    """
    import requests

    try:
        init_payload = initial_resp.json()
    except Exception as exc:
        raise RuntimeError(f"Remote GPU endpoint returned HTTP 202 with invalid JSON: {exc}") from exc
    if not isinstance(init_payload, dict):
        raise RuntimeError("Remote GPU endpoint returned HTTP 202 with non-object JSON payload.")

    raw_status_url = (
        init_payload.get("status_url")
        or init_payload.get("poll_url")
        or init_payload.get("url")
        or ""
    )
    if not raw_status_url:
        raise RuntimeError(
            "Remote GPU endpoint returned HTTP 202 without a 'status_url' (or 'poll_url') field."
        )
    status_url = validate_remote_endpoint_url(urljoin(base_endpoint_url, str(raw_status_url)))
    deadline = time.monotonic() + max(5.0, float(timeout_seconds))
    default_wait = max(0.0, float(poll_interval_seconds))
    raw_retry = init_payload.get("retry_after")
    if isinstance(raw_retry, (int, float)) and raw_retry > 0:
        next_wait = min(10.0, max(0.05 if poll_interval_seconds < 0.5 else 0.5, float(raw_retry)))
    else:
        next_wait = default_wait

    while True:
        if is_cancelled is not None and is_cancelled():
            raise ChartCancelledError("Charting cancelled by user.")
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Remote GPU async job timed out after {int(timeout_seconds)}s ({status_url})."
            )
        _sleep_cancelable(next_wait, is_cancelled=is_cancelled)

        poll_headers = auth_headers if _same_origin(base_endpoint_url, status_url) else {}
        poll_resp = requests.get(status_url, headers=poll_headers, timeout=(30.0, 90.0))
        if poll_resp.status_code in (401, 403):
            raise RuntimeError(
                f"Remote GPU job status rejected authentication (HTTP {poll_resp.status_code})."
            )
        if poll_resp.status_code >= 400:
            detail = poll_resp.text[:240].strip() if poll_resp.text else f"HTTP {poll_resp.status_code}"
            raise RuntimeError(f"Remote GPU job status error ({poll_resp.status_code}): {detail}")

        ctype = str(poll_resp.headers.get("Content-Type") or "").lower()
        body_bytes = poll_resp.content or b""
        if "application/zip" in ctype or body_bytes[:4] == b"PK\x03\x04":
            return body_bytes, dict(poll_resp.headers)

        try:
            payload = poll_resp.json()
        except Exception:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}

        state = str(payload.get("status") or "").strip().lower()
        if state in ("completed", "succeeded", "done", "ready"):
            raw_dl_url = payload.get("download_url") or payload.get("result_url") or ""
            if not raw_dl_url:
                raise RuntimeError(
                    "Remote GPU async job completed without a 'download_url' (or 'result_url')."
                )
            dl_url = validate_remote_endpoint_url(urljoin(status_url, str(raw_dl_url)))
            dl_headers = auth_headers if _same_origin(base_endpoint_url, dl_url) else {}
            dl_resp = requests.get(dl_url, headers=dl_headers, timeout=(30.0, 300.0))
            if dl_resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Remote GPU result download rejected authentication (HTTP {dl_resp.status_code})."
                )
            if dl_resp.status_code >= 400:
                detail = dl_resp.text[:240].strip() if dl_resp.text else f"HTTP {dl_resp.status_code}"
                raise RuntimeError(f"Remote GPU result download error ({dl_resp.status_code}): {detail}")
            merged_headers = dict(dl_resp.headers)
            if not merged_headers.get("X-7BR-Device") and payload.get("device"):
                merged_headers["X-7BR-Device"] = str(payload["device"])
            if not merged_headers.get("X-7BR-Elapsed") and payload.get("elapsed_seconds") is not None:
                merged_headers["X-7BR-Elapsed"] = str(payload["elapsed_seconds"])
            return dl_resp.content, merged_headers

        if state in ("failed", "error", "cancelled"):
            err_msg = str(payload.get("error") or payload.get("detail") or f"Job {state}")
            raise RuntimeError(f"Remote GPU async job failed: {err_msg}")

        raw_retry = payload.get("retry_after")
        if isinstance(raw_retry, (int, float)) and raw_retry > 0:
            next_wait = min(10.0, max(0.05 if poll_interval_seconds < 0.5 else 0.5, float(raw_retry)))
        else:
            next_wait = default_wait


def fetch_remote_stems_for_audio(
    audio_path: Path,
    dest_dir: Path,
    endpoint_url: str,
    auth_token: str = "",
    model_key: str = "bs_roformer_sw",
    timeout_seconds: float = 840.0,
    hybrid_bass_rescue: bool = True,
    is_cancelled: CancelCheck | None = None,
    poll_interval_seconds: float = 2.0,
) -> dict[str, Any]:
    """
    Upload `audio_path` to the user's authenticated remote GPU stem endpoint (Modal, RunPod,
    Vast.ai, Docker, or LAN), supporting both synchronous `200 application/zip` responses and
    optional `202 Accepted` async job polling. Caches lossless FLAC/WAV stems inside `dest_dir`.
    """
    import requests

    if is_cancelled is not None and is_cancelled():
        raise ChartCancelledError("Charting cancelled by user.")

    eff_model = model_key if model_key in VALID_REMOTE_STEM_MODEL_KEYS else "bs_roformer_sw"
    clean_url = validate_remote_endpoint_url(
        resolve_remote_endpoint_for_model(validate_remote_endpoint_url(endpoint_url), eff_model)
    )
    resolved_audio = audio_path.resolve()
    if not resolved_audio.is_file():
        raise FileNotFoundError(f"Input audio file not found: {resolved_audio}")
    src_stat = resolved_audio.stat()
    base_fp = {
        "source_name": resolved_audio.name,
        "source_size": int(src_stat.st_size),
        "source_sha256": _file_sha256_short(resolved_audio),
        "model": eff_model,
        "hybrid_bass_rescue": bool(hybrid_bass_rescue) if eff_model == "bs_roformer_sw" else False,
    }
    expected_fp = dict(base_fp)
    min_expected_stems = 10 if eff_model.startswith("deformer_") else 4
    manifest_file = dest_dir / ".remote_stem_cache.json"
    if dest_dir.is_dir() and manifest_file.is_file():
        try:
            cached_meta = json.loads(manifest_file.read_text(encoding="utf-8"))
            cached_audio = [
                p for p in dest_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
            ]
            cached_fp = cached_meta.get("fingerprint") if isinstance(cached_meta, dict) else None
            base_matches = isinstance(cached_fp, dict) and all(
                cached_fp.get(k) == v for k, v in base_fp.items()
            )
            if base_matches and len(cached_audio) >= min_expected_stems:
                return {
                    "cached": True,
                    "stem_dir": dest_dir,
                    "stems": [p.name for p in sorted(cached_audio)],
                    "device": str(cached_meta.get("device") or "Cached Cloud GPU"),
                    "elapsed_seconds": 0.0,
                }
        except Exception:
            pass

    headers = build_remote_stem_auth_headers(auth_token)
    _prewarm_modal_endpoint_if_applicable(clean_url, headers, is_cancelled=is_cancelled)

    retry_delays = (2.0, 4.0)
    max_attempts = 1 + len(retry_delays)
    resp = None
    form_fields = {
        "model": eff_model,
        "stem_format": "flac",
        "hybrid_bass_rescue": "1" if hybrid_bass_rescue else "0",
    }
    with _MultipartAudioUpload(resolved_audio, form_fields) as upload_body:
        post_headers = {
            **headers,
            "Content-Type": upload_body.content_type,
            "Content-Length": str(len(upload_body)),
        }
        for attempt in range(max_attempts):
            if is_cancelled is not None and is_cancelled():
                raise ChartCancelledError("Charting cancelled by user.")
            upload_body.reset()
            try:
                resp = requests.post(
                    clean_url,
                    headers=post_headers,
                    data=upload_body,
                    timeout=(120.0, float(timeout_seconds)),
                )
            except (
                requests.exceptions.SSLError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ):
                if attempt + 1 >= max_attempts:
                    raise
                delay = retry_delays[attempt]
                waited = 0.0
                while waited < delay:
                    if is_cancelled is not None and is_cancelled():
                        raise ChartCancelledError("Charting cancelled by user.")
                    step = min(0.25, delay - waited)
                    time.sleep(step)
                    waited += step
                continue

            if resp.status_code in (502, 503, 504) and attempt + 1 < max_attempts:
                delay = retry_delays[attempt]
                waited = 0.0
                while waited < delay:
                    if is_cancelled is not None and is_cancelled():
                        raise ChartCancelledError("Charting cancelled by user.")
                    step = min(0.25, delay - waited)
                    time.sleep(step)
                    waited += step
                continue
            break

    assert resp is not None

    if is_cancelled is not None and is_cancelled():
        raise ChartCancelledError("Charting cancelled by user.")

    if resp.status_code in (401, 403):
        raise RuntimeError(
            f"Remote GPU endpoint rejected authentication (HTTP {resp.status_code}). "
            "Verify your Modal Proxy Token (wk-...:ws-...) or Bearer token in Settings."
        )
    if resp.status_code >= 400:
        detail = resp.text[:240].strip() if resp.text else f"HTTP {resp.status_code}"
        raise RuntimeError(f"Remote GPU stem endpoint error ({resp.status_code}): {detail}")

    if resp.status_code == 202:
        zip_payload, resp_headers = _resolve_async_stem_job(
            initial_resp=resp,
            base_endpoint_url=clean_url,
            auth_headers=headers,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            is_cancelled=is_cancelled,
        )
    else:
        zip_payload = resp.content
        resp_headers = dict(resp.headers)

    audio_stems = extract_stem_pack_zip_safely(zip_payload, dest_dir)
    if len(audio_stems) < 4:
        raise RuntimeError(
            f"Remote GPU endpoint returned only {len(audio_stems)} stem(s); expected 6 separated stems."
        )

    device_hdr = str(resp_headers.get("X-7BR-Device") or "Remote GPU")
    try:
        elapsed_hdr = float(resp_headers.get("X-7BR-Elapsed") or 0.0)
    except ValueError:
        elapsed_hdr = 0.0

    cache_record = {
        "fingerprint": expected_fp,
        "device": device_hdr,
        "elapsed_seconds": elapsed_hdr,
        "stems": [p.name for p in audio_stems],
    }
    manifest_file.write_text(json.dumps(cache_record, indent=2), encoding="utf-8")
    return {
        "cached": False,
        "stem_dir": dest_dir,
        "stems": [p.name for p in audio_stems],
        "device": device_hdr,
        "elapsed_seconds": elapsed_hdr,
    }
