"""FFmpeg / FFprobe wrapper for rhythm game audio stem muxing, demuxing, and mixing."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..models import StemSpec
from ...runtime.paths import project_root


class AudioError(Exception):
    pass


def _find_bundled_or_path(tool_name: str) -> str | None:
    exe_name = f"{tool_name}.exe" if sys.platform == "win32" else tool_name
    bundled = project_root() / "bin" / exe_name
    if bundled.is_file():
        return str(bundled)
    return shutil.which(tool_name)


def find_ffmpeg() -> str | None:
    return _find_bundled_or_path("ffmpeg")


def find_ffprobe() -> str | None:
    return _find_bundled_or_path("ffprobe")


def _require_ffmpeg() -> str:
    exe = find_ffmpeg()
    if not exe:
        raise AudioError("ffmpeg was not found on PATH")
    return exe


def _require_ffprobe() -> str:
    exe = find_ffprobe()
    if not exe:
        raise AudioError("ffprobe was not found on PATH")
    return exe


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(cmd, **kwargs)  # type: ignore[arg-type]
    if proc.returncode != 0:
        raise AudioError(f"Command failed ({proc.returncode}): {' '.join(cmd[:6])}\n{proc.stderr[-800:]}")
    return proc


def probe_audio(path: Path) -> tuple[int, int]:
    """Return (duration_ms, channels) for an audio file."""
    ffprobe = _require_ffprobe()
    proc = _run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ]
    )
    info = json.loads(proc.stdout or "{}")
    channels = 2
    duration_s = 0.0
    for st in info.get("streams", []):
        if st.get("codec_type") == "audio":
            channels = int(st.get("channels") or 2)
            if st.get("duration"):
                duration_s = max(duration_s, float(st["duration"]))
            break
    fmt_dur = info.get("format", {}).get("duration")
    if fmt_dur:
        duration_s = max(duration_s, float(fmt_dur))
    return int(round(duration_s * 1000.0)), channels


def probe_ogg_bytes(ogg_bytes: bytes) -> tuple[int, int]:
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tf:
        tf.write(ogg_bytes)
        tmp = Path(tf.name)
    try:
        return probe_audio(tmp)
    finally:
        tmp.unlink(missing_ok=True)


def _db_to_amp(db: float) -> float:
    return math.pow(10.0, db / 20.0)


def mux_stems_to_multichannel_ogg(
    stems: list[StemSpec],
    quality: int = 5,
) -> tuple[bytes, list[tuple[str, list[int]]], list[float], list[float], list[int], int]:
    """Mux CH/YARG audio stems into one 44.1 kHz multi-channel Ogg Vorbis stream.

    Returns (ogg_bytes, tracks_mapping, pans, vols, cores, duration_ms).
    """
    ffmpeg = _require_ffmpeg()
    valid_stems = [s for s in stems if s.file_path and s.file_path.exists()]
    if not valid_stems:
        raise AudioError("No audio files found to encode")

    # Probe each stem to know exact channel count & max duration
    probed: list[tuple[StemSpec, int, int]] = []
    max_dur_ms = 0
    for st in valid_stems:
        dur_ms, ch = probe_audio(st.file_path)  # type: ignore[arg-type]
        ch = 1 if ch <= 1 else 2
        probed.append((st, ch, dur_ms))
        max_dur_ms = max(max_dur_ms, dur_ms)

    # Order stems in RB3 canonical order: drum, bass, guitar, vocals, keys, backing/song, crowd
    order = {"drum": 0, "bass": 1, "guitar": 2, "vocals": 3, "keys": 4, "backing": 5, "song": 6, "crowd": 7}
    probed.sort(key=lambda item: order.get(item[0].role, 99))

    tracks_mapping: list[tuple[str, list[int]]] = []
    pans: list[float] = []
    vols: list[float] = []
    cores: list[int] = []
    cur_ch = 0

    for st, ch, _ in probed:
        chs = list(range(cur_ch, cur_ch + ch))
        cur_ch += ch
        role = st.role if st.role in ("drum", "bass", "guitar", "vocals", "keys", "crowd") else "backing"
        # backing/song channels are NOT listed in RB3 (tracks ...) unless only backing exists?
        # Wait: in RB3 songs.dta, 'backing' is all remaining channels NOT assigned in (tracks ...),
        # UNLESS there are no instrument stems, in which case (tracks ()) or backing channels are omitted from (tracks)
        # while still counted in pans/vols/cores and tracks_count!
        # Wait: to keep (tracks) clean and universally valid in RB3, only instrument roles go in (tracks),
        # while backing & crowd go in pans/vols/cores (and crowd_channels if crowd).
        if role in ("drum", "bass", "guitar", "vocals", "keys"):
            # Merge if duplicate role
            existing = next((t for t in tracks_mapping if t[0] == role), None)
            if existing:
                existing[1].extend(chs)
            else:
                tracks_mapping.append((role, chs))

        if ch == 1:
            pans.append(0.0)
            vols.append(0.0)
            cores.append(-1)
        else:
            pans.extend([-1.0, 1.0])
            vols.extend([0.0, 0.0])
            cores.extend([1, 1] if role == "guitar" else [-1, -1])

    total_ch = len(pans)

    with tempfile.TemporaryDirectory() as td:
        out_ogg = Path(td) / "merged.ogg"
        cmd = [ffmpeg, "-y", "-v", "error"]
        filter_parts: list[str] = []
        stream_labels: list[str] = []

        max_dur_s = max(0.1, max_dur_ms / 1000.0)
        for idx, (st, ch, _) in enumerate(probed):
            cmd.extend(["-i", str(st.file_path)])
            layout = "mono" if ch == 1 else "stereo"
            lbl = f"[a{idx}]"
            if len(probed) > 1:
                filter_parts.append(
                    f"[{idx}:a]aresample=44100,aformat=channel_layouts={layout},apad,atrim=0:{max_dur_s:.6f}{lbl}"
                )
            else:
                filter_parts.append(f"[{idx}:a]aresample=44100,aformat=channel_layouts={layout}{lbl}")
            stream_labels.append(lbl)

        if len(probed) == 1:
            # Single stereo or mono stem
            filter_parts[0] = f"[0:a]aresample=44100[outa]"
            filter_complex = filter_parts[0]
        else:
            inputs_str = "".join(stream_labels)
            merge_filter = f"{inputs_str}amerge=inputs={len(probed)}[outa]"
            filter_complex = ";".join(filter_parts + [merge_filter])

        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[outa]",
                "-c:a",
                "libvorbis",
                "-q:a",
                str(quality),
                str(out_ogg),
            ]
        )
        _run(cmd)
        ogg_bytes = out_ogg.read_bytes()

    return ogg_bytes, tracks_mapping, pans, vols, cores, max_dur_ms


def _build_pan_expr(
    channels: list[int],
    pans: list[float],
    vols: list[float],
) -> tuple[str, str]:
    """Build left/right FFmpeg pan expressions honoring RB3 pans (-1..1) and vols (dB)."""
    left_terms: list[str] = []
    right_terms: list[str] = []
    for ch in channels:
        pan = pans[ch] if ch < len(pans) else 0.0
        vol_db = vols[ch] if ch < len(vols) else 0.0
        amp = _db_to_amp(vol_db)
        # Constant-power / linear pan clamped 0..1
        l_gain = amp * max(0.0, min(1.0, (1.0 - pan) * 0.5 if len(channels) == 1 else (1.0 if pan <= 0 else 1.0 - pan)))
        r_gain = amp * max(0.0, min(1.0, (1.0 + pan) * 0.5 if len(channels) == 1 else (1.0 if pan >= 0 else 1.0 + pan)))
        if len(channels) == 1 and pan == 0.0:
            l_gain = amp * 0.7071
            r_gain = amp * 0.7071
        if l_gain > 0.0001:
            left_terms.append(f"{l_gain:.5f}*c{ch}")
        if r_gain > 0.0001:
            right_terms.append(f"{r_gain:.5f}*c{ch}")
    l_expr = "+".join(left_terms) if left_terms else "0*c0"
    r_expr = "+".join(right_terms) if right_terms else "0*c0"
    return l_expr, r_expr


def export_mogg_ogg_to_ch_audio(
    ogg_bytes: bytes,
    output_dir: Path,
    tracks_map: dict[str, list[int]],
    pans: list[float],
    vols: list[float],
    mode: str = "stems",
    quality: int = 5,
) -> list[Path]:
    """Export an extracted MOGG Ogg Vorbis stream into CH stem files or a single stereo song.ogg."""
    ffmpeg = _require_ffmpeg()
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    with tempfile.TemporaryDirectory() as td:
        src_ogg = Path(td) / "source.ogg"
        src_ogg.write_bytes(ogg_bytes)
        _, total_ch = probe_audio(src_ogg)
        if total_ch <= 0:
            total_ch = max(1, len(pans))

        if mode == "mixed" or not tracks_map:
            all_chs = list(range(total_ch))
            l_expr, r_expr = _build_pan_expr(all_chs, pans, vols)
            out_file = output_dir / "song.ogg"
            _run(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(src_ogg),
                    "-filter_complex",
                    f"[0:a]pan=stereo|c0={l_expr}|c1={r_expr}[out]",
                    "-map",
                    "[out]",
                    "-c:a",
                    "libvorbis",
                    "-q:a",
                    str(quality),
                    str(out_file),
                ]
            )
            return [out_file]

        # Separated stems mode
        role_to_filename = {
            "drum": "drums.ogg",
            "bass": "bass.ogg",
            "guitar": "guitar.ogg",
            "vocals": "vocals.ogg",
            "keys": "keys.ogg",
        }
        assigned: set[int] = set()
        filter_chains: list[str] = []
        outputs: list[tuple[str, Path]] = []

        idx = 0
        for role, chs in tracks_map.items():
            valid_chs = [c for c in chs if 0 <= c < total_ch]
            if not valid_chs:
                continue
            assigned.update(valid_chs)
            fname = role_to_filename.get(role, f"{role}.ogg")
            l_expr, r_expr = _build_pan_expr(valid_chs, pans, vols)
            lbl = f"s{idx}"
            idx += 1
            filter_chains.append(f"[0:a]pan=stereo|c0={l_expr}|c1={r_expr}[{lbl}]")
            outputs.append((lbl, output_dir / fname))

        # Remaining channels -> song.ogg (backing)
        backing_chs = [c for c in range(total_ch) if c not in assigned]
        if backing_chs:
            l_expr, r_expr = _build_pan_expr(backing_chs, pans, vols)
            lbl = f"s{idx}"
            filter_chains.append(f"[0:a]pan=stereo|c0={l_expr}|c1={r_expr}[{lbl}]")
            outputs.append((lbl, output_dir / "song.ogg"))

        if not outputs:
            return export_mogg_ogg_to_ch_audio(
                ogg_bytes, output_dir, {}, pans, vols, mode="mixed", quality=quality
            )

        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(src_ogg), "-filter_complex", ";".join(filter_chains)]
        for lbl, out_path in outputs:
            cmd.extend(["-map", f"[{lbl}]", "-c:a", "libvorbis", "-q:a", str(quality), str(out_path)])
            created.append(out_path)
        _run(cmd)
        return created
