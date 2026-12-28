"""
Full Album Stitcher for 7-Bit Rocker (`v6.0.0`) -- `stitch_album.py` / `7br.py stitch-album`.

Merges a chronologically ordered sequence of compiled, CARV-audited song packages
(`notes.mid` + `.ogg` stems + cover art) into a single playable, sample-locked
Format-1 Standard MIDI File (`480` TPQN) and multi-track `.ogg` package with zero
cumulative audio/MIDI drift and full RB3/CARV compliance.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any

import librosa
import numpy as np
import pytakt as pt
import soundfile as sf
from pytakt import EventList, M_LYRIC, M_TEXT, M_TIMESIG, M_TRACKNAME, MetaEvent, NoteEvent, Pitch

from auditor import audit_chart
from charting_rules_and_profiles import (
    DEFAULT_OUTPUT_TARGET,
    DEFAULT_VELOCITY,
    DIFFICULTY_REDUCTION_PROFILES,
    MAX_BPM,
    MIN_BPM,
    PIPELINE_VERSION,
    PRO_KEYS_VALID_WHITE_KEY_SHIFTS,
    TICKS_8TH,
    TICKS_16TH,
    TICKS_32ND,
    TICKS_64TH,
    TICKS_BAR_4_4,
    TICKS_QUARTER,
    TPQN,
    VALID_OUTPUT_TARGETS,
    hidden_subprocess_kwargs,
    iter_packaged_song_dirs,
    normalize_output_target,
    resolve_current_output_dir,
)
from package_song import (
    find_ffmpeg_executable,
    format_versioned_name,
    stamp_score_provenance,
    write_song_ini,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_ROOT = os.path.join(ROOT_DIR, "Output")
ALBUM_SR = 44100
STEM_NAMES: tuple[str, ...] = ("song", "guitar", "rhythm", "bass", "drums", "keys", "vocals")

CANONICAL_TRACK_ORDER: tuple[tuple[str, int], ...] = (
    ("PART GUITAR", 1),
    ("PART RHYTHM", 4),
    ("PART BASS", 2),
    ("PART DRUMS", 10),
    ("PART DRUMS_2X", 10),
    ("PART KEYS", 3),
    ("PART REAL_KEYS_X", 3),
    ("PART REAL_KEYS_H", 3),
    ("PART REAL_KEYS_M", 3),
    ("PART REAL_KEYS_E", 3),
    ("PART KEYS_ANIM_RH", 3),
    ("PART KEYS_ANIM_LH", 3),
    ("PART VOCALS", 4),
    ("HARM1", 5),
    ("HARM2", 6),
    ("HARM3", 7),
    ("EVENTS", 1),
    ("BEAT", 1),
)


def _sanitize_prc_slug(raw_name: str, index_fallback: int = 1) -> str:
    """Convert a song folder / title into a clean RB3 `[prc_<slug>]` Practice Mode identifier."""
    slug = re.sub(r"\s*\(v\d+\.\d+\.\d+\)\s*$", "", str(raw_name or "").strip(), flags=re.IGNORECASE)
    slug = re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")
    if not slug:
        slug = f"track_{index_fallback:02d}"
    if len(slug) > 48:
        slug = slug[:48].rstrip("_")
    return f"[prc_{slug}]"


def _extract_leading_track_num(name: str) -> tuple[int, str]:
    m = re.match(r"^\s*(\d+)(?:[\s._-]+(.*))?$", str(name or ""))
    if m:
        return int(m.group(1)), str(name).lower()
    return 9999, str(name).lower()


def discover_album_packages(
    album_dir: str = "",
    output_root: str = DEFAULT_OUTPUT_ROOT,
    packages: list[str] | None = None,
) -> list[str]:
    """
    Resolve ordered compiled song package folders (`notes.mid` + `song.ogg`):
      - If `packages` is supplied explicitly, validates and returns them in order.
      - Else scans `album_dir` for audio tracks (or `_Stems` folders) in track order and selects
        the newest matching `(v...)` build inside `output_root` for each track.
    """
    if packages:
        out = [os.path.abspath(p) for p in packages]
        for p in out:
            if not os.path.isfile(os.path.join(p, "notes.mid")):
                raise FileNotFoundError(f"Package missing notes.mid: '{p}'")
        return out

    if not album_dir or not os.path.isdir(album_dir):
        raise FileNotFoundError(f"Album source directory not found: '{album_dir}'")
    if not os.path.isdir(output_root):
        raise FileNotFoundError(f"Output root directory not found: '{output_root}'")

    song_ids: list[str] = []
    seen_ids: set[str] = set()
    for fn in sorted(os.listdir(album_dir), key=_extract_leading_track_num):
        fp = os.path.join(album_dir, fn)
        if fn.startswith("_") or fn.startswith("."):
            continue
        if os.path.isfile(fp) and fn.lower().endswith((".wav", ".flac", ".mp3", ".ogg")) and not fn.lower().endswith("_fixed.wav"):
            sid = os.path.splitext(fn)[0]
            if sid not in seen_ids:
                seen_ids.add(sid)
                song_ids.append(sid)

    if not song_ids:
        raise FileNotFoundError(f"No audio tracks found in '{album_dir}'")

    ver_suffix = f"({PIPELINE_VERSION})"
    out_entries = iter_packaged_song_dirs(output_root)
    resolved_dirs: list[str] = []
    for sid in song_ids:
        cands: list[tuple[float, str]] = []
        exact_ver = f"{sid} {ver_suffix}"
        for ent, ent_full in out_entries:
            if not os.path.isfile(os.path.join(ent_full, "notes.mid")):
                continue
            if not os.path.isfile(os.path.join(ent_full, "song.ogg")):
                continue
            if ent == exact_ver or ent == sid or ent.startswith(f"{sid} (v") or ent.startswith(f"{sid} ["):
                cands.append((os.path.getmtime(os.path.join(ent_full, "notes.mid")), ent_full))
        if not cands:
            raise FileNotFoundError(f"Compiled package not found in '{output_root}' for track '{sid}'")
        cands.sort(key=lambda x: (1 if os.path.basename(x[1]) == exact_ver else 0, x[0]))
        resolved_dirs.append(cands[-1][1])

    return resolved_dirs


def _detect_package_lead_in_trim_sec(
    pkg_dir: str,
    target_sr: int = ALBUM_SR,
    stems_root: str = "",
) -> float:
    """
    Detect artificial AutoCharter lead-in silence at the start of a compiled song package
    so non-first tracks in a stitched album play continuously without dead-air pauses.
    Returns `0.0` for silent/synthetic streams (e.g., anullsrc) or unreadable files.
    """
    if not pkg_dir or not os.path.isdir(pkg_dir):
        return 0.0
    song_id = re.sub(r"\s*\(v[^)]*\)\s*$", "", os.path.basename(os.path.abspath(pkg_dir))).strip()
    actual_lead_silence_sec = float("inf")
    found_any_audible = False

    for st in STEM_NAMES:
        op = os.path.join(pkg_dir, f"{st}.ogg")
        if not os.path.isfile(op):
            continue
        try:
            with sf.SoundFile(op) as f:
                sr_f = max(int(f.samplerate), 1)
                n_read = min(len(f), int(round(6.0 * sr_f)))
                if n_read <= 0:
                    continue
                data = f.read(n_read, dtype="float32", always_2d=True)
                if len(data) <= 0:
                    continue
                mono = np.max(np.abs(data), axis=1)
                nz = np.where(mono > 1e-3)[0]
                if len(nz) > 0:
                    found_any_audible = True
                    lead_s = float(nz[0]) / float(sr_f)
                    if lead_s < actual_lead_silence_sec:
                        actual_lead_silence_sec = lead_s
        except Exception:
            continue

    if not found_any_audible:
        return 0.0

    eff_stems_root = stems_root or os.path.join(ROOT_DIR, "stems_demucs", "htdemucs_6s")
    pad_candidates = [
        os.path.join(pkg_dir, ".lead_in_pad_sec"),
        os.path.join(eff_stems_root, song_id, ".lead_in_pad_sec") if song_id else "",
    ]
    pad_sec: float | None = None
    for pc in pad_candidates:
        if pc and os.path.isfile(pc):
            try:
                with open(pc, "r", encoding="utf-8") as pf:
                    val = float(pf.read().strip())
                if val > 0.05:
                    pad_sec = val
                    break
            except Exception:
                continue

    if pad_sec is not None and actual_lead_silence_sec >= 0.50 * pad_sec:
        if actual_lead_silence_sec < pad_sec:
            return float(min(pad_sec, actual_lead_silence_sec + 0.05))
        return float(pad_sec)

    if actual_lead_silence_sec > 0.25:
        return float(max(0.0, actual_lead_silence_sec - 0.02))
    return 0.0


def _decode_ogg_segment(ogg_path: str, target_frames: int, target_sr: int = ALBUM_SR) -> np.ndarray:
    """Decode an `.ogg` stem into `(target_frames, 2)` float32 stereo PCM padded/trimmed cleanly."""
    data, sr_in = sf.read(ogg_path, dtype="float32", always_2d=True)
    if int(sr_in) != int(target_sr) and len(data) > 0:
        ch_list = [
            librosa.resample(data[:, c], orig_sr=int(sr_in), target_sr=int(target_sr))
            for c in range(min(2, data.shape[1]))
        ]
        data = np.stack(ch_list, axis=1).astype(np.float32)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if len(data) < target_frames:
        data = np.pad(data, ((0, target_frames - len(data)), (0, 0)), mode="constant")
    elif len(data) > target_frames:
        data = data[:target_frames]
    return data.astype(np.float32, copy=False)


def _decode_ogg_segment_trimmed(
    ogg_path: str,
    target_frames: int,
    skip_frames: int = 0,
    target_sr: int = ALBUM_SR,
) -> np.ndarray:
    """Decode an `.ogg` stem skipping `skip_frames` leading frames into `(target_frames, 2)` float32 PCM."""
    data, sr_in = sf.read(ogg_path, dtype="float32", always_2d=True)
    if int(sr_in) != int(target_sr) and len(data) > 0:
        ch_list = [
            librosa.resample(data[:, c], orig_sr=int(sr_in), target_sr=int(target_sr))
            for c in range(min(2, data.shape[1]))
        ]
        data = np.stack(ch_list, axis=1).astype(np.float32)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    start_idx = max(0, int(skip_frames))
    if start_idx > 0:
        data = data[start_idx:]
    if len(data) < target_frames:
        data = np.pad(data, ((0, target_frames - len(data)), (0, 0)), mode="constant")
    elif len(data) > target_frames:
        data = data[:target_frames]
    return data.astype(np.float32, copy=False)


def stitch_audio_stems(
    package_dirs: list[str],
    out_dir: str,
    target_sr: int = ALBUM_SR,
    reuse_audio: bool = False,
    trim_lead_in: bool = True,
) -> dict[str, Any]:
    """
    Sample-accurately concatenate compiled `.ogg` stems across `package_dirs`, trimming artificial
    lead-in padding on tracks `>= 1` when `trim_lead_in=True` for continuous album playback, and
    inserting sample-exact zero-filled silence where an optional stem is omitted on an individual song.
    Streams PCM directly to parallel `ffmpeg` pipes to eliminate multi-GB temp WAV writes.
    """
    os.makedirs(out_dir, exist_ok=True)
    active_stems: list[str] = ["song"]
    for st in STEM_NAMES[1:]:
        if any(os.path.isfile(os.path.join(p, f"{st}.ogg")) for p in package_dirs):
            active_stems.append(st)

    track_frames: list[int] = []
    trim_frames: list[int] = []
    t_start_sec: list[float] = []
    cum_frames = 0
    for idx_p, pkg in enumerate(package_dirs):
        max_f = 0
        for st in STEM_NAMES:
            op = os.path.join(pkg, f"{st}.ogg")
            if os.path.isfile(op):
                inf = sf.info(op)
                f_est = int(round(float(inf.frames) * float(target_sr) / max(int(inf.samplerate), 1)))
                if f_est > max_f:
                    max_f = f_est
        if max_f <= 0:
            raise RuntimeError(f"No readable .ogg audio found in package '{pkg}'")
        if idx_p == 0 or not trim_lead_in:
            trim_f = 0
        else:
            t_trim = _detect_package_lead_in_trim_sec(pkg, target_sr=target_sr)
            trim_f = min(int(round(t_trim * float(target_sr))), max(0, max_f - target_sr))
            trim_f = max(0, trim_f)
        eff_f = max_f - trim_f
        t_start_sec.append(float(cum_frames) / float(target_sr))
        trim_frames.append(trim_f)
        track_frames.append(eff_f)
        cum_frames += eff_f

    trim_sec = [float(f) / float(target_sr) for f in trim_frames]
    expected_total_sec = float(cum_frames) / float(target_sr)
    if reuse_audio:
        all_cached_ok = True
        for st in active_stems:
            cand_ogg = os.path.join(out_dir, f"{st}.ogg")
            if not os.path.isfile(cand_ogg):
                all_cached_ok = False
                break
            try:
                dur_existing = float(sf.info(cand_ogg).duration)
            except Exception:
                all_cached_ok = False
                break
            if abs(dur_existing - expected_total_sec) > 0.25:
                all_cached_ok = False
                break
        if all_cached_ok:
            print(
                f"  Reusing {len(active_stems)} existing stitched .ogg stem(s) ({expected_total_sec/60.0:.2f} min).",
                flush=True,
            )
            return {
                "active_stems": active_stems,
                "track_frames": track_frames,
                "trim_sec": trim_sec,
                "t_start_sec": t_start_sec,
                "track_durations_sec": [float(f) / float(target_sr) for f in track_frames],
                "total_frames": cum_frames,
                "total_sec": expected_total_sec,
                "song_length_ms": int(round(expected_total_sec * 1000.0)),
            }

    ffmpeg_exe = find_ffmpeg_executable()
    tmp_dir = tempfile.mkdtemp(prefix=f"stitch_audio_{os.getpid()}_", dir=out_dir)
    silence_chunk = np.zeros((min(target_sr * 10, max(track_frames)), 2), dtype=np.float32)
    silence_bytes_full = silence_chunk.astype("<f4", copy=False).tobytes()

    def _encode_stitched_stem(st: str) -> None:
        out_ogg = os.path.join(out_dir, f"{st}.ogg")
        tmp_ogg = os.path.join(tmp_dir, f"{st}.ogg")
        if ffmpeg_exe:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(target_sr),
                "-ac",
                "2",
                "-i",
                "pipe:0",
                "-c:a",
                "libvorbis",
                "-q:a",
                "6",
                tmp_ogg,
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    **hidden_subprocess_kwargs(),
                )
            except TypeError:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            assert proc.stdin is not None
            stderr_chunks: list[bytes] = []

            def _drain_stderr() -> None:
                if proc.stderr is not None:
                    try:
                        stderr_chunks.append(proc.stderr.read())
                    except Exception:
                        pass

            stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
            stderr_thread.start()
            try:
                for idx_p, pkg in enumerate(package_dirs):
                    req_f = int(track_frames[idx_p])
                    skip_f = int(trim_frames[idx_p])
                    src_ogg = os.path.join(pkg, f"{st}.ogg")
                    if os.path.isfile(src_ogg):
                        if skip_f == 0:
                            pcm = _decode_ogg_segment(src_ogg, req_f, target_sr=target_sr)
                        else:
                            pcm = _decode_ogg_segment_trimmed(
                                src_ogg, req_f, skip_frames=skip_f, target_sr=target_sr
                            )
                        proc.stdin.write(np.ascontiguousarray(pcm, dtype="<f4").tobytes())
                    else:
                        rem = req_f
                        chunk_f = len(silence_chunk)
                        while rem > 0:
                            blk = min(rem, chunk_f)
                            if blk == chunk_f:
                                proc.stdin.write(silence_bytes_full)
                            else:
                                proc.stdin.write(silence_bytes_full[: blk * 8])
                            rem -= blk
                proc.stdin.close()
            except Exception:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                proc.kill()
                proc.wait()
                stderr_thread.join(timeout=2.0)
                raise
            rc = proc.wait()
            stderr_thread.join(timeout=5.0)
            stderr_bytes = b"".join(stderr_chunks)
            if rc != 0:
                err_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed stitching '{st}.ogg' (rc={rc}): {err_txt}")
            os.replace(tmp_ogg, out_ogg)
        else:
            with sf.SoundFile(
                tmp_ogg, mode="w", samplerate=target_sr, channels=2, format="OGG", subtype="VORBIS"
            ) as wf_ogg:
                for idx_p, pkg in enumerate(package_dirs):
                    req_f = int(track_frames[idx_p])
                    skip_f = int(trim_frames[idx_p])
                    src_ogg = os.path.join(pkg, f"{st}.ogg")
                    if os.path.isfile(src_ogg):
                        if skip_f == 0:
                            pcm = _decode_ogg_segment(src_ogg, req_f, target_sr=target_sr)
                        else:
                            pcm = _decode_ogg_segment_trimmed(
                                src_ogg, req_f, skip_frames=skip_f, target_sr=target_sr
                            )
                        wf_ogg.write(pcm)
                    else:
                        rem = req_f
                        while rem > 0:
                            blk = min(rem, len(silence_chunk))
                            wf_ogg.write(silence_chunk[:blk])
                            rem -= blk
            os.replace(tmp_ogg, out_ogg)

    try:
        max_workers = max(1, min(len(active_stems), max(1, (os.cpu_count() or 2) // 2), 4))
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                list(pool.map(_encode_stitched_stem, active_stems))
        else:
            for st in active_stems:
                _encode_stitched_stem(st)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "active_stems": active_stems,
        "track_frames": track_frames,
        "trim_sec": trim_sec,
        "t_start_sec": t_start_sec,
        "track_durations_sec": [float(f) / float(target_sr) for f in track_frames],
        "total_frames": cum_frames,
        "total_sec": float(cum_frames) / float(target_sr),
        "song_length_ms": int(round(float(cum_frames) * 1000.0 / float(target_sr))),
    }


def _parse_timesig_event(ev) -> tuple[int, int] | None:
    if callable(getattr(ev, "numerator", None)) and callable(getattr(ev, "denominator", None)):
        return int(ev.numerator()), int(ev.denominator())
    val = getattr(ev, "value", None)
    if isinstance(val, (bytes, bytearray)) and len(val) >= 2:
        return int(val[0]), 1 << int(val[1])
    if isinstance(val, (tuple, list)) and len(val) >= 2:
        n_v = int(val[0])
        d_raw = int(val[1])
        d_v = (1 << d_raw) if (0 <= d_raw <= 5 and len(val) >= 4) else (d_raw if d_raw in (2, 4, 8, 16) else (1 << max(0, min(5, d_raw))))
        return n_v, d_v
    return None


def _make_timesig_meta(tick: int, num: int, den: int) -> list:
    el = pt.timesig(max(2, int(num)), int(den) if int(den) in (2, 4, 8, 16) else 4)
    out = []
    for ev in el.stream():
        if getattr(ev, "mtype", None) == M_TIMESIG:
            ev_c = ev.copy()
            ev_c.t = int(tick)
            ev_c.tk = 0
            ev_c.dt = 0
            out.append(ev_c)
    return out


def _make_tempo_meta(tick: int, bpm_val: float) -> list:
    clamped = float(np.clip(float(bpm_val), MIN_BPM, MAX_BPM))
    el = pt.tempo(clamped)
    out = []
    for ev in el.stream():
        if getattr(ev, "mtype", None) == pt.M_TEMPO:
            ev_c = ev.copy()
            ev_c.t = int(tick)
            ev_c.tk = 0
            ev_c.dt = 0
            out.append(ev_c)
    return out


def _integrate_tempo_segments(
    tempo_list: list[tuple[int, float]],
    target_tick: int,
) -> float:
    """Compute exact SMF integer-microsecond integrated seconds from local tick 0 to `target_tick`."""
    t_list = sorted(tempo_list, key=lambda x: x[0]) if tempo_list else [(0, 120.0)]
    cur_t = 0
    cur_us = int(round(6e7 / float(np.clip(t_list[0][1], MIN_BPM, MAX_BPM))))
    sec = 0.0
    for ev_t, ev_bpm in t_list:
        if ev_t >= target_tick:
            break
        if ev_t > cur_t:
            dt_beats = float(ev_t - cur_t) / float(TPQN)
            sec += dt_beats * (float(cur_us) / 1e6)
            cur_t = ev_t
        cur_us = int(round(6e7 / float(np.clip(ev_bpm, MIN_BPM, MAX_BPM))))
    if target_tick > cur_t:
        dt_beats = float(target_tick - cur_t) / float(TPQN)
        sec += dt_beats * (float(cur_us) / 1e6)
    return sec


def _select_shared_me_viewport_shift(med_evs: list, easy_evs: list) -> int:
    """Pick one single white-key shift in `{0, 5, 9}` shared identically by Medium and Easy Pro Keys."""
    all_notes = [
        int(ev.n)
        for ev in list(med_evs) + list(easy_evs)
        if isinstance(ev, NoteEvent) and 48 <= int(ev.n) <= 72
    ]
    if not all_notes:
        return 5
    best_shift = 5
    best_cnt = -1
    for cand_s in (5, 0, 9):
        lo_c, hi_c = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[cand_s]
        cnt = sum(1 for p in all_notes if lo_c <= p <= hi_c)
        if cnt > best_cnt:
            best_cnt = cnt
            best_shift = cand_s
    return best_shift


def _smooth_pro_keys_hard_seams(events: list, tk_num: int) -> list:
    """
    Preserve in-song Pro Keys Hard melodies while folding cross-song/rest phrases (`>= 960` ticks)
    by octaves (`±12`) or boundary adjustment + updated white-key range shifts so cross-seam jumps
    never exceed Hard's 11-semitone cap.
    """
    notes = [ev for ev in events if isinstance(ev, NoteEvent) and 48 <= int(ev.n) <= 72]
    if not notes:
        return list(events)
    other_evs = [
        ev for ev in events
        if not (isinstance(ev, NoteEvent) and (48 <= int(ev.n) <= 72 or int(ev.n) in PRO_KEYS_VALID_WHITE_KEY_SHIFTS))
    ]
    existing_shifts = sorted(
        [(int(ev.t), int(ev.n)) for ev in events if isinstance(ev, NoteEvent) and int(ev.n) in PRO_KEYS_VALID_WHITE_KEY_SHIFTS],
        key=lambda x: x[0],
    )

    by_tick: dict[int, list[tuple[int, int]]] = {}
    for ev in notes:
        by_tick.setdefault(int(ev.t), []).append((int(ev.n), max(TICKS_64TH, int(ev.L))))
    s_ticks = sorted(by_tick.keys())

    # Split into continuous phrase islands separated by >= TICKS_HALF (960 ticks)
    phrases: list[list[int]] = [[s_ticks[0]]]
    for t_c in s_ticks[1:]:
        if (t_c - phrases[-1][-1]) >= 960:
            phrases.append([t_c])
        else:
            phrases[-1].append(t_c)

    def _active_shift_at(t_q: int) -> int:
        cur_s = existing_shifts[0][1] if existing_shifts else 5
        for st_t, st_s in existing_shifts:
            if st_t <= t_q:
                cur_s = st_s
            else:
                break
        return cur_s

    out_notes: dict[int, list[tuple[int, int]]] = {}
    shift_markers: list[tuple[int, int]] = []

    prev_p: list[int] | None = None
    last_emitted_shift: int | None = None
    for idx_ph, ph_ticks in enumerate(phrases):
        ph_first_t = ph_ticks[0]
        ph_orig_ps = [p for t_q in ph_ticks for p, _ in by_tick[t_q]]
        orig_shift = _active_shift_at(ph_first_t)

        # If first phrase or already within 11st, preserve original notes & shifts
        chosen_delta = 0
        if prev_p is not None:
            first_ps = sorted({p for p, _ in by_tick[ph_first_t]})
            cur_jump = max(abs(c - p) for c in first_ps for p in prev_p)
            if cur_jump > 11:
                best_d = 0
                best_j = cur_jump
                for d_oct in (-12, 12, 0):
                    shifted_all = [p + d_oct for p in ph_orig_ps]
                    if all(48 <= p <= 72 for p in shifted_all):
                        s_first = [p + d_oct for p in first_ps]
                        j_val = max(abs(c - p) for c in s_first for p in prev_p)
                        if j_val <= 11 and (best_j > 11 or abs(d_oct) < abs(best_d)):
                            best_d = d_oct
                            best_j = j_val
                chosen_delta = best_d

        # Apply whole-phrase octave delta if needed, else fold isolated boundary onset if jump still > 11
        ph_mapped: dict[int, list[tuple[int, int]]] = {}
        for t_q in ph_ticks:
            ph_mapped[t_q] = [(int(np.clip(p + chosen_delta, 48, 72)), dur) for p, dur in by_tick[t_q]]

        boundary_modified = False
        if prev_p is not None:
            first_mapped = sorted({p for p, _ in ph_mapped[ph_first_t]})
            if max(abs(c - p) for c in first_mapped for p in prev_p) > 11:
                boundary_modified = True
                # Whole-phrase Viterbi octave-folding so smoothing the cross-phrase seam never creates an internal >11st jump
                cand_voicings_per_step: list[list[list[int]]] = []
                orig_durs_per_step: list[dict[int, int]] = []
                for t_q in ph_ticks:
                    step_pairs = ph_mapped[t_q]
                    base_ps = sorted({p for p, _ in step_pairs})
                    dur_map = {}
                    for p_o, d_o in step_pairs:
                        dur_map[p_o] = max(int(d_o), dur_map.get(p_o, 0))
                    orig_durs_per_step.append(dur_map)
                    step_cands: list[list[int]] = []
                    for d_oct in (-24, -12, 0, 12, 24):
                        raw_sh = [p + d_oct for p in base_ps]
                        # Only accept octave shifts that preserve pitch classes (no boundary clipping distortion)
                        if all(48 <= pr <= 72 for pr in raw_sh):
                            shifted = sorted(set(raw_sh))
                            if (shifted[-1] - shifted[0]) <= 11 and shifted not in step_cands:
                                step_cands.append(shifted)
                    # Add per-pitch octave-folded candidate around prev_p (or previous step) so chords like [60, 72] fold cleanly to [48]
                    if t_q == ph_first_t:
                        lo_b = max(48, max(pp - 11 for pp in prev_p))
                        hi_b = min(72, min(pp + 11 for pp in prev_p))
                        if lo_b <= hi_b:
                            oct_folded_0: list[int] = []
                            for p in base_ps:
                                pf = int(p)
                                while pf > hi_b and (pf - 12) >= 48:
                                    pf -= 12
                                while pf < lo_b and (pf + 12) <= 72:
                                    pf += 12
                                oct_folded_0.append(int(np.clip(pf, lo_b, hi_b)))
                            folded_u = sorted(set(oct_folded_0))
                            if (folded_u[-1] - folded_u[0]) <= 11 and folded_u not in step_cands:
                                step_cands.append(folded_u)
                    if not step_cands:
                        step_cands.append([int(np.clip(base_ps[0], 48, 72))])
                    cand_voicings_per_step.append(step_cands)

                base_pcs_per_step = [{p % 12 for p in sorted({pr for pr, _ in ph_mapped[t_q]})} for t_q in ph_ticks]
                n_steps_v = len(ph_ticks)
                dp_costs: list[list[float]] = []
                dp_back: list[list[int]] = []
                for s_i in range(n_steps_v):
                    cands_i = cand_voicings_per_step[s_i]
                    base_i = sorted({p for p, _ in ph_mapped[ph_ticks[s_i]]})
                    orig_pcs = base_pcs_per_step[s_i]
                    costs_i: list[float] = []
                    back_i: list[int] = []
                    for c_idx, c_v in enumerate(cands_i):
                        pc_mismatch = sum(1 for c in c_v if (c % 12) not in orig_pcs)
                        u_cost = float(abs(np.mean(c_v) - np.mean(base_i))) * 0.25 + float(pc_mismatch) * 25.0
                        if s_i == 0:
                            j0 = max(abs(c - pp) for c in c_v for pp in prev_p)
                            t_cost = 0.0 if j0 <= 11 else (1000.0 + float(j0 - 11) * 50.0)
                            costs_i.append(u_cost + t_cost)
                            back_i.append(-1)
                        else:
                            best_prev_c = 1e18
                            best_prev_k = 0
                            for p_idx, p_v in enumerate(cand_voicings_per_step[s_i - 1]):
                                js = max(abs(c - pp) for c in c_v for pp in p_v)
                                pen = 0.0 if js <= 11 else (1000.0 + float(js - 11) * 50.0)
                                tot_c = dp_costs[s_i - 1][p_idx] + u_cost + pen + 0.05 * float(js)
                                if tot_c < best_prev_c:
                                    best_prev_c = tot_c
                                    best_prev_k = p_idx
                            costs_i.append(best_prev_c)
                            back_i.append(best_prev_k)
                    dp_costs.append(costs_i)
                    dp_back.append(back_i)

                cur_k = int(np.argmin(dp_costs[-1]))
                chosen_seq: list[list[int]] = [[]] * n_steps_v
                for s_i in range(n_steps_v - 1, -1, -1):
                    chosen_seq[s_i] = cand_voicings_per_step[s_i][cur_k]
                    cur_k = dp_back[s_i][cur_k]
                for s_i, t_q in enumerate(ph_ticks):
                    max_d_step = max(orig_durs_per_step[s_i].values()) if orig_durs_per_step[s_i] else 60
                    ph_mapped[t_q] = [(int(p_c), int(max_d_step)) for p_c in chosen_seq[s_i]]

        phrase_modified = (chosen_delta != 0) or boundary_modified
        if not phrase_modified:
            marker_t = 0 if idx_ph == 0 else ph_first_t
            if idx_ph == 0 or last_emitted_shift != orig_shift:
                shift_markers.append((marker_t, orig_shift))
                last_emitted_shift = orig_shift
            ph_last_t = ph_ticks[-1]
            for sh_t, sh_s in existing_shifts:
                if ph_first_t < sh_t <= ph_last_t and sh_s != last_emitted_shift:
                    shift_markers.append((sh_t, sh_s))
                    last_emitted_shift = sh_s
            for t_q in ph_ticks:
                out_notes[t_q] = ph_mapped[t_q]
        else:
            for i_tk, t_q in enumerate(ph_ticks):
                cur_ps = [p for p, _ in ph_mapped[t_q]]
                need_new = (idx_ph == 0 and i_tk == 0) or (last_emitted_shift is None)
                if not need_new and last_emitted_shift is not None:
                    lo_a, hi_a = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[last_emitted_shift]
                    if not all(lo_a <= p <= hi_a for p in cur_ps):
                        need_new = True
                if need_new:
                    best_s = orig_shift
                    best_rank = (-1, -1, -1)
                    for cand_s in (0, 2, 4, 5, 7, 9):
                        lo_c, hi_c = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[cand_s]
                        covers_cur = 1 if all(lo_c <= p <= hi_c for p in cur_ps) else 0
                        fwd = 0
                        for t_nxt in ph_ticks[i_tk:]:
                            if all(lo_c <= pn <= hi_c for pn, _ in ph_mapped[t_nxt]):
                                fwd += 1
                            else:
                                break
                        rank = (covers_cur, fwd, 1 if cand_s == orig_shift else 0)
                        if rank > best_rank:
                            best_rank = rank
                            best_s = cand_s
                    lo_b, hi_b = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[best_s]
                    # Trim any still-ringing prior note whose pitch falls outside new shift viewport
                    for t_prev in list(out_notes.keys()):
                        if t_prev >= t_q:
                            continue
                        trimmed_list: list[tuple[int, int]] = []
                        for p_pr, d_pr in out_notes[t_prev]:
                            if t_prev + d_pr > t_q and not (lo_b <= p_pr <= hi_b):
                                nd_pr = t_q - t_prev
                                if nd_pr >= TICKS_64TH:
                                    trimmed_list.append((p_pr, nd_pr))
                            else:
                                trimmed_list.append((p_pr, d_pr))
                        out_notes[t_prev] = trimmed_list
                    emit_t = 0 if (idx_ph == 0 and i_tk == 0) else t_q
                    if last_emitted_shift != best_s or emit_t == 0:
                        shift_markers.append((emit_t, best_s))
                        last_emitted_shift = best_s
                out_notes[t_q] = ph_mapped[t_q]

        prev_p = sorted({p for p, _ in ph_mapped[ph_ticks[-1]]})

    shift_markers.sort(key=lambda x: x[0])
    # Final safety guard ensuring no sustained note crosses any range shift outside that shift's viewport
    for idx_s in range(len(shift_markers) - 1):
        sh_t, sh_s = shift_markers[idx_s + 1]
        lo_n, hi_n = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[sh_s]
        for t_prev in list(out_notes.keys()):
            if t_prev >= sh_t:
                continue
            fixed_prev: list[tuple[int, int]] = []
            for p_pr, d_pr in out_notes[t_prev]:
                if t_prev + d_pr > sh_t and not (lo_n <= p_pr <= hi_n):
                    nd_pr = sh_t - t_prev
                    if nd_pr >= TICKS_64TH:
                        fixed_prev.append((p_pr, nd_pr))
                else:
                    fixed_prev.append((p_pr, d_pr))
            out_notes[t_prev] = fixed_prev

    out_evs = list(other_evs)
    for t_s, p_s in shift_markers:
        out_evs.append(NoteEvent(t=t_s, n=Pitch(p_s), L=120, v=96, tk=tk_num, ch=3))
    for t_q in sorted(out_notes.keys()):
        for p_v, dur_v in out_notes[t_q]:
            out_evs.append(NoteEvent(t=t_q, n=Pitch(p_v), L=dur_v, v=96, tk=tk_num, ch=3))
    return out_evs


def _repair_stitched_pro_keys_medium_easy(
    events: list,
    trk_name: str,
    tk_num: int,
    fixed_shift: int = 5,
) -> list:
    """
    Enforce RB3 Magma/CARV single fixed white-key viewport shift in `{0, 5, 9}` at tick 0
    on `PART REAL_KEYS_M` and `PART REAL_KEYS_E`, running octave-folding Viterbi continuity
    so both viewport containment and melodic jump caps (`<= 9st` M / `<= 7st` E) pass across songs.
    """
    best_shift = fixed_shift if fixed_shift in (0, 5, 9) else 5
    other_non_shift = [
        ev for ev in events
        if not (isinstance(ev, NoteEvent) and (48 <= int(ev.n) <= 72 or int(ev.n) in PRO_KEYS_VALID_WHITE_KEY_SHIFTS))
    ]
    note_evs = [
        ev for ev in events
        if isinstance(ev, NoteEvent) and 48 <= int(ev.n) <= 72
    ]
    if not note_evs:
        return other_non_shift

    vp_lo, vp_hi = PRO_KEYS_VALID_WHITE_KEY_SHIFTS[best_shift]
    is_easy = trk_name == "PART REAL_KEYS_E"
    max_simul = 1 if is_easy else 2
    max_span = 0 if is_easy else 9
    max_jump = 7 if is_easy else 9

    raw_by_tick: dict[int, list[tuple[int, int]]] = {}
    for ev in note_evs:
        raw_by_tick.setdefault(int(ev.t), []).append((int(ev.n), max(TICKS_64TH, int(ev.L))))

    sorted_tks = sorted(raw_by_tick.keys())

    def _octave_cands(p_raw: int) -> list[int]:
        cs = sorted({p_raw + 12 * k for k in (-2, -1, 0, 1, 2) if vp_lo <= (p_raw + 12 * k) <= vp_hi})
        if cs:
            return cs
        return [int(np.clip(p_raw, vp_lo, vp_hi))]

    # Build valid octave-folded candidate states [(notes_durs_tuple, penalty)] per tick
    tick_cands: list[list[tuple[tuple[tuple[int, int], ...], float]]] = []
    vp_mid = 0.5 * (vp_lo + vp_hi)
    for t_v in sorted_tks:
        items = sorted(raw_by_tick[t_v], key=lambda x: x[0])
        if len(items) == 1 or max_simul == 1:
            p0, d0 = items[-1]
            c_list = [(((pc, d0),), (0.0 if pc == p0 else 2.0) + 0.02 * abs(pc - vp_mid)) for pc in _octave_cands(p0)]
        else:
            p0, d0 = items[0]
            p1, d1 = items[-1]
            c0_all = _octave_cands(p0)
            c1_all = _octave_cands(p1)
            pairs_seen: set[tuple[int, int]] = set()
            c_list = []
            for a in c0_all:
                for b in c1_all:
                    lo_p, hi_p = (a, b) if a <= b else (b, a)
                    if hi_p - lo_p <= max_span:
                        key_p = (lo_p, hi_p)
                        if key_p not in pairs_seen:
                            pairs_seen.add(key_p)
                            if lo_p == hi_p:
                                st_tup = ((lo_p, max(d0, d1)),)
                            else:
                                st_tup = ((lo_p, d0), (hi_p, d1))
                            pen = (0.0 if (a == p0 and b == p1) else 2.0) + 0.02 * abs(0.5 * (lo_p + hi_p) - vp_mid)
                            c_list.append((st_tup, pen))
            if not c_list:
                for pc in _octave_cands(p1):
                    c_list.append((((pc, d1),), 5.0 + 0.02 * abs(pc - vp_mid)))
        tick_cands.append(c_list)

    # Viterbi smoothing across ticks to obey jump <= max_jump inside [vp_lo, vp_hi]
    n_t = len(sorted_tks)
    dp_costs: list[list[float]] = [[c[1] for c in tick_cands[0]]]
    dp_prev: list[list[int]] = [[-1] * len(tick_cands[0])]
    for i_t in range(1, n_t):
        prv_cands = tick_cands[i_t - 1]
        cur_cands = tick_cands[i_t]
        cur_costs: list[float] = []
        cur_back: list[int] = []
        prv_dp = dp_costs[i_t - 1]
        for st_cur, u_pen in cur_cands:
            c_lo, c_hi = st_cur[0][0], st_cur[-1][0]
            best_c = float("inf")
            best_j = 0
            for j_p, (st_prv, _) in enumerate(prv_cands):
                p_lo, p_hi = st_prv[0][0], st_prv[-1][0]
                jmp = max(abs(c_hi - p_lo), abs(p_hi - c_lo))
                trans = float(jmp * jmp) * 0.1 + (50000.0 + float(jmp) * 500.0 if jmp > max_jump else 0.0)
                tot = prv_dp[j_p] + trans + u_pen
                if tot < best_c:
                    best_c = tot
                    best_j = j_p
            cur_costs.append(best_c)
            cur_back.append(best_j)
        dp_costs.append(cur_costs)
        dp_prev.append(cur_back)

    idx_sel = [0] * n_t
    idx_sel[-1] = int(np.argmin(dp_costs[-1]))
    for i_t in range(n_t - 2, -1, -1):
        idx_sel[i_t] = dp_prev[i_t + 1][idx_sel[i_t + 1]]

    chosen_by_tick: list[list[tuple[int, int]]] = [list(tick_cands[i_t][idx_sel[i_t]][0]) for i_t in range(n_t)]

    # Hard clamp guarantee if any wide chord across a boundary still exceeds max_jump
    for i_t in range(1, n_t):
        p_lo, p_hi = chosen_by_tick[i_t - 1][0][0], chosen_by_tick[i_t - 1][-1][0]
        c_items = chosen_by_tick[i_t]
        c_lo, c_hi = c_items[0][0], c_items[-1][0]
        if max(abs(c_hi - p_lo), abs(p_hi - c_lo)) > max_jump:
            lo_b = max(vp_lo, p_hi - max_jump)
            hi_b = min(vp_hi, p_lo + max_jump)
            if lo_b <= hi_b:
                chosen_by_tick[i_t] = [(int(np.clip(c_items[-1][0], lo_b, hi_b)), c_items[-1][1])]

    clean_by_tick: dict[int, list[tuple[int, int]]] = {}
    for idx_t, t_v in enumerate(sorted_tks):
        items = sorted(chosen_by_tick[idx_t], key=lambda x: x[0])
        if is_easy and idx_t + 1 < len(sorted_tks):
            t_nxt = sorted_tks[idx_t + 1]
            clipped: list[tuple[int, int]] = []
            for p_v, d_v in items:
                max_d = t_nxt - t_v
                if max_d < TICKS_64TH:
                    continue
                clipped.append((p_v, min(d_v, max_d)))
            items = clipped
        if items:
            clean_by_tick[t_v] = items

    # Enforce strict Medium non-overlap (`PRO_KEYS_25["MEDIUM"]["max_overlapping_sustains"] == 0`)
    if not is_easy:
        sorted_med_ticks = sorted(clean_by_tick.keys())
        final_triplets: list[tuple[int, int, int]] = []
        for idx_t, t_v in enumerate(sorted_med_ticks):
            t_nxt = sorted_med_ticks[idx_t + 1] if (idx_t + 1 < len(sorted_med_ticks)) else None
            for p_v, d_v in clean_by_tick[t_v]:
                eff_d = int(d_v)
                if t_nxt is not None and (t_v + eff_d) > t_nxt:
                    avail = t_nxt - t_v
                    eff_d = max(TICKS_64TH, avail - 15) if avail >= (TICKS_64TH + 15) else avail
                    if 120 < eff_d <= 240:
                        eff_d = min(60, eff_d)
                if eff_d >= TICKS_64TH:
                    final_triplets.append((t_v, p_v, eff_d))
    else:
        final_triplets = [
            (t_v, p_v, d_v)
            for t_v in sorted(clean_by_tick.keys())
            for p_v, d_v in clean_by_tick[t_v]
            if d_v >= TICKS_64TH
        ]

    out_evs: list = [
        MetaEvent(0, M_TRACKNAME, trk_name, tk=tk_num, dt=0),
        NoteEvent(t=0, n=Pitch(best_shift), L=120, v=96, tk=tk_num, ch=3),
    ] + [
        ev for ev in other_non_shift
        if getattr(ev, "mtype", None) != M_TRACKNAME
    ]
    for t_v, p_v, d_v in sorted(final_triplets, key=lambda x: (x[0], x[1])):
        out_evs.append(NoteEvent(t=t_v, n=Pitch(p_v), L=d_v, v=96, tk=tk_num, ch=3))
    return out_evs


def _repair_stitched_5lane_active_windows(
    events: list,
    trk_name: str,
    tk_num: int,
    ch_num: int,
) -> list:
    """
    Fold isolated out-of-window Medium/Easy RBN consistency anchor notes when multi-song stitching
    raises album-wide `color_totals[lane] > 2`, keeping every phrase strictly inside its active fret cap.
    """
    kept_events = list(events)
    for diff_key, base_p in (("MEDIUM", 72), ("EASY", 60)):
        prof = DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"][diff_key]
        rest_split = int(prof["min_rest_before_window_shift_ticks"])
        max_span = int(prof["active_fret_count"]) - 1

        by_t: dict[int, list[tuple[int, int, int]]] = {}
        remainder: list = []
        for ev in kept_events:
            if isinstance(ev, NoteEvent) and base_p <= int(ev.n) <= base_p + 4:
                by_t.setdefault(int(ev.t), []).append((int(ev.n) - base_p, int(ev.L), max(41, int(getattr(ev, "v", DEFAULT_VELOCITY)))))
            else:
                remainder.append(ev)

        s_ticks = sorted(by_t.keys())
        if len(s_ticks) < 6:
            continue

        color_totals: dict[int, int] = {}
        for t_c in s_ticks:
            for ln, _, _ in by_t[t_c]:
                color_totals[ln] = color_totals.get(ln, 0) + 1

        phrases: list[list[int]] = []
        for t_c in s_ticks:
            if not phrases or (t_c - phrases[-1][-1]) >= rest_split:
                phrases.append([t_c])
            else:
                phrases[-1].append(t_c)

        for p_ticks in phrases:
            if len(p_ticks) < 4:
                continue
            p_lanes = sorted({ln for pt_i in p_ticks for ln, _, _ in by_t[pt_i]})
            if len(p_lanes) < 2 or (p_lanes[-1] - p_lanes[0]) <= max_span:
                continue

            best_w = 0
            best_in = -1
            for cand_w in range(0, 5 - max_span):
                in_cnt = sum(
                    1
                    for pt_i in p_ticks
                    for ln, _, _ in by_t[pt_i]
                    if cand_w <= ln <= cand_w + max_span
                )
                if in_cnt > best_in:
                    best_in = in_cnt
                    best_w = cand_w
            w_hi = best_w + max_span

            for pt_i in p_ticks:
                cur_items = by_t[pt_i]
                changed = False
                mapped: dict[int, tuple[int, int]] = {}
                for ln, dur_i, vel_i in cur_items:
                    new_ln = ln
                    if ln < best_w and color_totals.get(ln, 0) > 1:
                        new_ln = best_w
                    elif ln > w_hi and color_totals.get(ln, 0) > 1:
                        new_ln = w_hi
                    if new_ln != ln:
                        changed = True
                        color_totals[ln] = max(0, color_totals.get(ln, 0) - 1)
                        color_totals[new_ln] = color_totals.get(new_ln, 0) + 1
                    if new_ln not in mapped or dur_i > mapped[new_ln][0]:
                        mapped[new_ln] = (dur_i, vel_i)
                if changed:
                    uniq_durs = {d for d, _ in mapped.values()}
                    if len(mapped) > 1 and len(uniq_durs) > 1:
                        eq_dur = max(30, min(uniq_durs))
                        by_t[pt_i] = [(ln_k, eq_dur, v_k) for ln_k, (_, v_k) in sorted(mapped.items())]
                    else:
                        by_t[pt_i] = [(ln_k, d_k, v_k) for ln_k, (d_k, v_k) in sorted(mapped.items())]

        rebuilt = list(remainder)
        for t_c in s_ticks:
            seen_ln: set[int] = set()
            for ln, dur_i, vel_i in by_t[t_c]:
                if ln not in seen_ln:
                    seen_ln.add(ln)
                    rebuilt.append(NoteEvent(t=t_c, n=Pitch(base_p + ln), L=dur_i, v=vel_i, tk=tk_num, ch=ch_num))
        kept_events = rebuilt

    return kept_events


def stitch_midi_tracks(
    package_dirs: list[str],
    t_start_sec: list[float],
    track_durations_sec: list[float],
    album_title: str = "Christmas Portrait (Full Album)",
    out_target: str = DEFAULT_OUTPUT_TARGET,
    trim_sec: list[float] | None = None,
) -> tuple[EventList, dict[str, Any]]:
    """
    Merge compiled Format-1 SMFs from `package_dirs` onto one sample-locked `480` TPQN
    timeline aligned to `t_start_sec` with look-ahead continuous seam tempo/meter bridging,
    pickup-bar count-in absorption, `<= 25 ms` seam sustain clamping, Practice Mode song
    markers `[prc_*]`, and single terminal `[end]`.
    """
    n_tracks = len(package_dirs)
    assert n_tracks == len(t_start_sec) == len(track_durations_sec) and n_tracks >= 1
    trim_sec_list = [float(x) for x in trim_sec] if trim_sec is not None else [0.0] * n_tracks
    if len(trim_sec_list) != n_tracks:
        trim_sec_list = (trim_sec_list + [0.0] * n_tracks)[:n_tracks]

    # Load all source MIDIs and extract metadata
    scores: list[EventList] = []
    trk_names_union: set[str] = set()
    song_slugs: list[str] = []
    max_drums_dial = 5

    for idx, pkg in enumerate(package_dirs):
        sc = pt.readsmf(os.path.join(pkg, "notes.mid"))
        scores.append(sc)
        song_slugs.append(_sanitize_prc_slug(os.path.basename(pkg), index_fallback=idx + 1))
        for ev in sc.stream():
            if getattr(ev, "mtype", None) == M_TRACKNAME:
                t_nm = str(getattr(ev, "value", "")).strip()
                if t_nm:
                    trk_names_union.add(t_nm)
            elif getattr(ev, "mtype", None) == M_TEXT:
                txt = str(getattr(ev, "value", "")).strip()
                m_dd = re.match(r"^drums_dial=(\d+)$", txt)
                if m_dd:
                    max_drums_dial = max(max_drums_dial, int(m_dd.group(1)))

    active_ordered_tracks = [
        (nm, ch) for (nm, ch) in CANONICAL_TRACK_ORDER
        if (nm in trk_names_union or nm in ("EVENTS", "BEAT"))
        and not (nm == "PART RHYTHM" and out_target == "rb3")
    ]
    tk_by_name = {nm: idx + 1 for idx, (nm, _) in enumerate(active_ordered_tracks)}
    ch_by_name = {nm: ch for (nm, ch) in active_ordered_tracks}

    track0_events: list = list(pt.title(album_title).stream())[:1]

    per_track_events: dict[str, list] = {nm: [MetaEvent(0, M_TRACKNAME, nm, tk=tk_by_name[nm], dt=0)] for nm, _ in active_ordered_tracks}
    if "PART DRUMS" in per_track_events:
        per_track_events["PART DRUMS"].extend([
            MetaEvent(0, M_TEXT, "[mix 0 drums0]", tk=tk_by_name["PART DRUMS"]),
            MetaEvent(120, M_TEXT, "[mix 1 drums0]", tk=tk_by_name["PART DRUMS"]),
            MetaEvent(240, M_TEXT, "[mix 2 drums0]", tk=tk_by_name["PART DRUMS"]),
            MetaEvent(360, M_TEXT, "[mix 3 drums0]", tk=tk_by_name["PART DRUMS"]),
        ])
        if max_drums_dial != 5:
            per_track_events["PART DRUMS"].append(
                MetaEvent(0, M_TEXT, f"drums_dial={max_drums_dial}", tk=tk_by_name["PART DRUMS"])
            )
    if "PART DRUMS_2X" in per_track_events:
        per_track_events["PART DRUMS_2X"].extend([
            MetaEvent(0, M_TEXT, "[mix 0 drums0]", tk=tk_by_name["PART DRUMS_2X"]),
            MetaEvent(120, M_TEXT, "[mix 1 drums0]", tk=tk_by_name["PART DRUMS_2X"]),
            MetaEvent(240, M_TEXT, "[mix 2 drums0]", tk=tk_by_name["PART DRUMS_2X"]),
            MetaEvent(360, M_TEXT, "[mix 3 drums0]", tk=tk_by_name["PART DRUMS_2X"]),
        ])

    # Pre-pass across all packages so each seam knows the next track's exact trimmed entry time
    pkg_metas: list[dict[str, Any]] = []
    for idx_pkg, sc in enumerate(scores):
        src_tk_map: dict[int, str] = {}
        tempos_i: list[tuple[int, float]] = []
        timesigs_i: list[tuple[int, int, int]] = []
        raw_end_i = 0
        raw_music_start_i = 0
        raw_music_end_i = 0
        max_content_i = 0
        max_onset_i = 0
        min_content_i: int | None = None
        min_anchor_t: int | None = None

        for ev in sc.stream():
            if getattr(ev, "mtype", None) == M_TRACKNAME:
                src_tk_map[int(getattr(ev, "tk", 0))] = str(getattr(ev, "value", "")).strip()

        for ev in sc.stream():
            tk_i = int(getattr(ev, "tk", 0))
            t_ev = int(getattr(ev, "t", 0))
            t_nm = src_tk_map.get(tk_i, "")
            if t_nm == "PART RHYTHM" and out_target == "rb3":
                continue
            if getattr(ev, "mtype", None) == pt.M_TEMPO:
                tempos_i.append((t_ev, float(ev.value)))
            elif getattr(ev, "mtype", None) == M_TIMESIG:
                parsed_ts = _parse_timesig_event(ev)
                if parsed_ts is not None:
                    timesigs_i.append((t_ev, parsed_ts[0], parsed_ts[1]))
            elif t_nm == "EVENTS" and getattr(ev, "mtype", None) == M_TEXT:
                txt = str(getattr(ev, "value", "")).strip()
                if txt == "[end]":
                    raw_end_i = max(raw_end_i, t_ev)
                elif txt == "[music_start]":
                    raw_music_start_i = t_ev
                elif txt == "[music_end]":
                    raw_music_end_i = max(raw_music_end_i, t_ev)
            elif isinstance(ev, NoteEvent) and t_nm not in ("EVENTS", "BEAT", "PART KEYS_ANIM_RH", "PART KEYS_ANIM_LH"):
                p = int(ev.n)
                end_ev = t_ev + int(ev.L)
                is_content = (
                    (t_nm in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART DRUMS_2X", "PART KEYS") and (60 <= p <= 100 or 120 <= p <= 127))
                    or (t_nm.startswith("PART REAL_KEYS") and 48 <= p <= 72)
                    or (t_nm in ("PART VOCALS", "HARM1", "HARM2", "HARM3") and (36 <= p <= 84 or p in (105, 116)))
                )
                if is_content:
                    max_content_i = max(max_content_i, end_ev)
                    is_playable_onset = (
                        (t_nm in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART DRUMS_2X", "PART KEYS") and (60 <= p <= 100 or 120 <= p <= 127))
                        or (t_nm.startswith("PART REAL_KEYS") and 48 <= p <= 72)
                        or (t_nm in ("PART VOCALS", "HARM1", "HARM2", "HARM3") and 36 <= p <= 83)
                    )
                    if is_playable_onset:
                        max_onset_i = max(max_onset_i, t_ev)
                    if (
                        (t_nm in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART DRUMS_2X", "PART KEYS") and 60 <= p <= 100)
                        or (t_nm.startswith("PART REAL_KEYS") and 48 <= p <= 72)
                        or (t_nm in ("PART VOCALS", "HARM1", "HARM2", "HARM3") and 36 <= p <= 83)
                    ):
                        min_content_i = t_ev if min_content_i is None else min(min_content_i, t_ev)
                if t_ev > 0 and (
                    is_content
                    or (t_nm in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART DRUMS_2X", "PART KEYS") and p in (103, 115, 116))
                    or (t_nm.startswith("PART REAL_KEYS") and p in (115, 116))
                ):
                    min_anchor_t = t_ev if min_anchor_t is None else min(min_anchor_t, t_ev)

        tempos_i.sort(key=lambda x: x[0])
        if not tempos_i:
            tempos_i = [(0, 120.0)]
        timesigs_i.sort(key=lambda x: x[0])
        if not timesigs_i:
            timesigs_i = [(0, 4, 4)]

        # Count-In Absorption + beat-aligned pickup bar when ci_bar falls inside trimmed silence
        first_ts_num, first_ts_den = timesigs_i[0][1], timesigs_i[0][2]
        first_bar_ticks = max(2 * TPQN, int(round(first_ts_num * (4.0 * TPQN / float(first_ts_den)))))
        pickup_beats = 0
        pickup_end_local = 0
        if idx_pkg == 0:
            ci_end_i = 0
        else:
            anchor_cand = min_anchor_t if min_anchor_t is not None else (min_content_i or 0)
            ci_limit = anchor_cand
            for ts_t, _, _ in timesigs_i:
                if ts_t > 0:
                    ci_limit = min(ci_limit, ts_t)
            ci_bar = max(0, (int(ci_limit) // first_bar_ticks) * first_bar_ticks)
            ci_end_i = ci_bar
            trim_i = float(trim_sec_list[idx_pkg])
            sec_ci_bar = _integrate_tempo_segments(tempos_i, ci_bar)
            if (
                trim_i > 0.05
                and sec_ci_bar < (trim_i - 0.05)
                and first_ts_den == 4
                and first_ts_num >= 3
            ):
                best_k = 0
                best_k_le = 0
                for k_sh in range(1, first_ts_num - 1):
                    cand_t = ci_bar + k_sh * TPQN
                    if cand_t > ci_limit:
                        break
                    if _integrate_tempo_segments(tempos_i, cand_t) <= trim_i + 0.05:
                        best_k_le = k_sh
                if best_k_le > 0:
                    best_k = best_k_le
                else:
                    best_dist = abs(sec_ci_bar - trim_i)
                    for k_sh in range(1, first_ts_num - 1):
                        cand_t = ci_bar + k_sh * TPQN
                        if cand_t > ci_limit:
                            break
                        d_k = abs(_integrate_tempo_segments(tempos_i, cand_t) - trim_i)
                        if d_k < best_dist:
                            best_dist = d_k
                            best_k = k_sh
                if best_k > 0:
                    ci_end_i = ci_bar + best_k * TPQN
                    pickup_beats = first_ts_num - best_k
                    pickup_end_local = ci_bar + first_bar_ticks

        ci_dur_i = _integrate_tempo_segments(tempos_i, ci_end_i) if ci_end_i > 0 else 0.0
        target_music_sec_i = float(t_start_sec[idx_pkg]) + (ci_dur_i - float(trim_sec_list[idx_pkg]))
        pkg_metas.append({
            "src_tk_map": src_tk_map,
            "tempos_i": tempos_i,
            "timesigs_i": timesigs_i,
            "raw_end_i": raw_end_i,
            "raw_music_start_i": raw_music_start_i,
            "raw_music_end_i": raw_music_end_i,
            "max_content_i": max_content_i,
            "max_onset_i": max_onset_i,
            "min_content_i": min_content_i,
            "first_ts_num": first_ts_num,
            "first_ts_den": first_ts_den,
            "first_bar_ticks": first_bar_ticks,
            "ci_end_i": ci_end_i,
            "ci_dur_i": ci_dur_i,
            "pickup_beats": pickup_beats,
            "pickup_end_local": pickup_end_local,
            "target_music_sec_i": target_music_sec_i,
        })

    beat_tuples: list[tuple[int, int, int]] = []  # (global_tick, pitch 12/13, vel)
    events_texts_global: list[tuple[int, str]] = []
    music_start_tick_global: int | None = None
    last_playable_global_end = 0
    seam_info: list[dict[str, Any]] = []

    cur_base_tick = 0
    cur_actual_sec = 0.0
    album_end_tick = 0

    for idx_pkg, sc in enumerate(scores):
        pm = pkg_metas[idx_pkg]
        src_tk_map = pm["src_tk_map"]
        tempos_i = pm["tempos_i"]
        timesigs_i = pm["timesigs_i"]
        raw_end_i = pm["raw_end_i"]
        raw_music_start_i = pm["raw_music_start_i"]
        max_content_i = pm["max_content_i"]
        max_onset_i = pm["max_onset_i"]
        min_content_i = pm["min_content_i"]
        first_ts_num = pm["first_ts_num"]
        first_ts_den = pm["first_ts_den"]
        ci_end_i = pm["ci_end_i"]
        ci_dur_i = pm["ci_dur_i"]
        pickup_beats = pm["pickup_beats"]
        pickup_end_local = pm["pickup_end_local"]
        target_music_sec_i = pm["target_music_sec_i"]

        base_tk = cur_base_tick
        if idx_pkg == 0:
            music_base_tk = base_tk
            song_start_actual_sec = cur_actual_sec
        else:
            rem_ci_sec = target_music_sec_i - cur_actual_sec
            if abs(rem_ci_sec) <= 0.020 or rem_ci_sec < 0.405:
                music_base_tk = base_tk
                song_start_actual_sec = cur_actual_sec
            else:
                if rem_ci_sec < 0.80:
                    all_bars = [(2, 4)]
                elif rem_ci_sec < 1.25:
                    all_bars = [(3, 4)]
                else:
                    n4 = max(1, int(round((rem_ci_sec * 2.0) / 4.0)))
                    while n4 > 1 and ((4 * n4 * 60.0 / rem_ci_sec) > 220.0):
                        n4 -= 1
                    while ((4 * n4 * 60.0 / rem_ci_sec) < 60.0) and n4 < 64:
                        n4 += 1
                    all_bars = [(4, 4)] * n4

                br_beats = sum(num for num, _ in all_bars)
                rem_ci_eff = max(rem_ci_sec, float(br_beats) * 60.0 / 298.0)
                step_us = int(np.clip(round(rem_ci_eff * 1e6 / float(br_beats)), int(round(6e7 / MAX_BPM)), int(round(6e7 / MIN_BPM))))
                actual_br_bpm = 6e7 / float(step_us)

                track0_events.extend(_make_tempo_meta(base_tk, actual_br_bpm))
                bt_cursor = base_tk
                prev_ts: tuple[int, int] | None = None
                for b_num, b_den in all_bars:
                    if prev_ts != (b_num, b_den):
                        track0_events.extend(_make_timesig_meta(bt_cursor, b_num, b_den))
                        prev_ts = (b_num, b_den)
                    for b_i in range(b_num):
                        beat_tuples.append((bt_cursor + b_i * TPQN, 12 if b_i == 0 else 13, 96))
                    bt_cursor += b_num * TPQN

                cur_actual_sec += float(br_beats * step_us) / 1e6
                music_base_tk = base_tk + br_beats * TPQN
                song_start_actual_sec = cur_actual_sec

        # Determine trailing measure barline length for song i
        last_ts_num, last_ts_den = timesigs_i[-1][1], timesigs_i[-1][2]
        last_bar_ticks = max(2 * TPQN, int(round(last_ts_num * (4.0 * TPQN / float(last_ts_den)))))
        min_bar_after_ci = max(ci_end_i + last_bar_ticks, pickup_end_local)
        if raw_end_i <= 0:
            raw_end_i = ((max(max_content_i, TPQN) // last_bar_ticks) + 1) * last_bar_ticks

        last_ts_start = timesigs_i[-1][0]
        bars_after_ts = max(1, int(np.ceil(max(0, (max_content_i + 80) - last_ts_start) / float(last_bar_ticks))))
        min_content_bar = max(min_bar_after_ci, last_ts_start + bars_after_ts * last_bar_ticks)
        if raw_end_i < min_content_bar:
            raw_end_i = min_content_bar

        candidate_cuts = list(range(min_content_bar, raw_end_i + 1, last_bar_ticks))
        if not candidate_cuts:
            candidate_cuts = [min_content_bar]

        is_last_song = (idx_pkg == n_tracks - 1)
        target_next_sec = (
            pkg_metas[idx_pkg + 1]["target_music_sec_i"]
            if not is_last_song
            else (float(t_start_sec[idx_pkg]) + float(track_durations_sec[idx_pkg]))
        )

        # Build baseline Track 0 time signatures & tempos for song i
        if pickup_beats > 0:
            timesigs_active: list[tuple[int, int, int]] = [(ci_end_i, pickup_beats, first_ts_den)]
            has_ts_at_pickup_end = any(ts[0] == pickup_end_local for ts in timesigs_i)
            if not has_ts_at_pickup_end:
                timesigs_active.append((pickup_end_local, first_ts_num, first_ts_den))
        else:
            ts_at_ci = max((ts for ts in timesigs_i if ts[0] <= ci_end_i), default=timesigs_i[0])
            timesigs_active = [(ci_end_i, ts_at_ci[1], ts_at_ci[2])]
        for ts_t, ts_n, ts_d in timesigs_i:
            if ts_t > ci_end_i:
                timesigs_active.append((ts_t, ts_n, ts_d))

        bpm_at_ci = max((tp for tp in tempos_i if tp[0] <= ci_end_i), default=tempos_i[0])[1]
        tempos_active: list[tuple[int, float]] = [(ci_end_i, bpm_at_ci)]
        for tp_t, tp_b in tempos_i:
            if tp_t > ci_end_i:
                tempos_active.append((tp_t, tp_b))

        def _sec_at_local_t(tk: int, t_list: list[tuple[int, float]] | None = None) -> float:
            tl = tempos_active if t_list is None else t_list
            return song_start_actual_sec + (
                _integrate_tempo_segments(tl, tk)
                - (_integrate_tempo_segments(tl, ci_end_i) if ci_end_i > 0 else 0.0)
            )

        def _apply_exact_end_tempo(t_anchor_start: int, t_seam_end: int) -> bool:
            prefix = [(t, b) for (t, b) in tempos_active if t < t_anchor_start]
            if not prefix:
                prefix = [(ci_end_i, bpm_at_ci)]
            sec_anchor = _sec_at_local_t(t_anchor_start, prefix)
            rem_span_sec = target_next_sec - sec_anchor
            span_q = float(t_seam_end - t_anchor_start) / float(TPQN)
            if span_q <= 0.0 or rem_span_sec <= 0.0:
                return False
            bpm_req = 60.0 * span_q / rem_span_sec
            if MIN_BPM <= bpm_req <= MAX_BPM:
                tempos_active[:] = prefix + [(t_anchor_start, bpm_req)]
                return True
            return False

        def _fit_tail_tempo(earliest_anchor: int, t_seam_end: int) -> None:
            step_q = TPQN
            t_anc = t_seam_end - step_q
            while t_anc >= earliest_anchor:
                if _apply_exact_end_tempo(t_anc, t_seam_end):
                    return
                t_anc -= step_q
            # Fallback clamped tempo on earliest_anchor
            prefix = [(t, b) for (t, b) in tempos_active if t < earliest_anchor]
            if not prefix:
                prefix = [(ci_end_i, bpm_at_ci)]
            sec_anchor = _sec_at_local_t(earliest_anchor, prefix)
            rem_span_sec = max(0.05, target_next_sec - sec_anchor)
            span_q = max(0.25, float(t_seam_end - earliest_anchor) / float(TPQN))
            bpm_clamped = float(np.clip(60.0 * span_q / rem_span_sec, MIN_BPM, MAX_BPM))
            tempos_active[:] = prefix + [(earliest_anchor, bpm_clamped)]

        mod_beat_span: tuple[int, int, int, int] | None = None
        seam_local: int | None = None

        if not is_last_song:
            # Case 1: Ample headroom (>= 0.90s) after max_content_i
            for cand_c in reversed(candidate_cuts):
                if _sec_at_local_t(cand_c) <= target_next_sec - 0.90:
                    seam_local = cand_c
                    break

            # Case 2: Fadeout sustain rings to end, headroom >= 0.42s after max_onset_i
            if seam_local is None:
                min_onset_bar_idx = max(0, int(np.ceil((max(min_bar_after_ci, max_onset_i + 80) - last_ts_start) / float(last_bar_ticks))))
                onset_bar_start = max(min_bar_after_ci, last_ts_start + min_onset_bar_idx * last_bar_ticks)
                onset_cuts = list(range(onset_bar_start, raw_end_i + 1, last_bar_ticks))
                for cand_c in reversed(onset_cuts):
                    if _sec_at_local_t(cand_c) <= target_next_sec - 0.42:
                        seam_local = cand_c
                        break

            # Case 3: Tight gapless seam within 0.42s of target_next_sec
            if seam_local is None:
                all_bars_up = list(range(min_bar_after_ci, raw_end_i + last_bar_ticks + 1, last_bar_ticks))
                bar_before = None
                for cand_c in reversed(all_bars_up):
                    if cand_c >= min_bar_after_ci and _sec_at_local_t(cand_c) <= target_next_sec - 0.01:
                        bar_before = cand_c
                        break

                if bar_before is None:
                    seam_local = candidate_cuts[0]
                    for cand_c in reversed(candidate_cuts):
                        if _sec_at_local_t(cand_c) <= target_next_sec:
                            seam_local = cand_c
                            break
                else:
                    rem_s = target_next_sec - _sec_at_local_t(bar_before)
                    earliest_safe = max(ci_end_i, pickup_end_local)
                    if max_onset_i <= bar_before - 80:
                        # Subcase 3a: No note onsets near/after bar_before
                        if rem_s >= 0.42:
                            seam_local = bar_before
                        elif 0.205 <= rem_s < 0.42 and last_ts_den == 4 and (bar_before - last_bar_ticks) >= earliest_safe:
                            bar_mod_start = bar_before - last_bar_ticks
                            seam_local = bar_before + TPQN
                            mod_num = last_ts_num + 1
                            timesigs_active = [ts for ts in timesigs_active if ts[0] < bar_mod_start]
                            timesigs_active.append((bar_mod_start, mod_num, 4))
                            mod_beat_span = (bar_mod_start, seam_local, mod_num, 4)
                            _fit_tail_tempo(bar_mod_start, seam_local)
                        else:
                            seam_local = bar_before
                            _fit_tail_tempo(max(earliest_safe, bar_before - last_bar_ticks), seam_local)
                    else:
                        # Subcase 3b: Playable onset occurs near or after bar_before
                        k_max = int(rem_s * 295.0 / 60.0)
                        min_k_needed = max(2, int(np.ceil(max(0, (max_onset_i + 80) - bar_before) / float(TPQN))))
                        tail_bpm_guess = float(np.clip(tempos_active[-1][1], MIN_BPM, MAX_BPM))
                        if last_ts_den == 4 and k_max >= min_k_needed:
                            k_pref = int(round(rem_s * tail_bpm_guess / 60.0))
                            k_use = max(min_k_needed, min(k_max, max(k_pref, min_k_needed), max(last_ts_num, min_k_needed)))
                            seam_local = bar_before + k_use * TPQN
                            timesigs_active = [ts for ts in timesigs_active if ts[0] < bar_before]
                            timesigs_active.append((bar_before, k_use, 4))
                            mod_beat_span = (bar_before, seam_local, k_use, 4)
                            _fit_tail_tempo(bar_before, seam_local)
                        elif (
                            rem_s >= 0.205
                            and last_ts_den == 4
                            and (bar_before - last_bar_ticks) >= earliest_safe
                            and max_onset_i <= (bar_before + TPQN - 80)
                        ):
                            bar_mod_start = bar_before - last_bar_ticks
                            seam_local = bar_before + TPQN
                            mod_num = last_ts_num + 1
                            timesigs_active = [ts for ts in timesigs_active if ts[0] < bar_mod_start]
                            timesigs_active.append((bar_mod_start, mod_num, 4))
                            mod_beat_span = (bar_mod_start, seam_local, mod_num, 4)
                            _fit_tail_tempo(bar_mod_start, seam_local)
                        elif last_ts_den == 4 and (bar_before - last_bar_ticks) >= earliest_safe:
                            bar_mod_start = bar_before - last_bar_ticks
                            extra_beats = max(0, int(np.ceil(max(0, (max_onset_i + 80) - bar_before) / float(TPQN))))
                            seam_local = bar_before + extra_beats * TPQN
                            mod_num = last_ts_num + extra_beats
                            if extra_beats > 0:
                                timesigs_active = [ts for ts in timesigs_active if ts[0] < bar_mod_start]
                                timesigs_active.append((bar_mod_start, mod_num, 4))
                                mod_beat_span = (bar_mod_start, seam_local, mod_num, 4)
                            _fit_tail_tempo(bar_mod_start, seam_local)
                        else:
                            seam_local = max(min_bar_after_ci, ((max(max_onset_i + 80, bar_before) - last_ts_start + last_bar_ticks - 1) // last_bar_ticks) * last_bar_ticks + last_ts_start)
                            _fit_tail_tempo(max(earliest_safe, seam_local - last_bar_ticks), seam_local)
        else:
            seam_local = candidate_cuts[-1]

        assert seam_local is not None

        # Trim timesigs_active & tempos_active strictly to [ci_end_i, seam_local)
        timesigs_active = [ts for ts in timesigs_active if ci_end_i <= ts[0] < seam_local]
        tempos_active = [tp for tp in tempos_active if ci_end_i <= tp[0] < seam_local]

        # Compress silent post-note bar tail slightly if last bar overshoots song.ogg and leaves < 0.9s bridge room
        if not is_last_song and mod_beat_span is None:
            sec_at_seam_pre = _sec_at_local_t(seam_local)
            if sec_at_seam_pre > target_next_sec + 0.35 and (seam_local - (max_content_i + 60)) >= 240:
                silent_start = max_content_i + 60
                if silent_start > ci_end_i:
                    tempos_active = [(t, b) for (t, b) in tempos_active if t < silent_start]
                    tempos_active.append((silent_start, 240.0))

        for ts_t, ts_n, ts_d in timesigs_active:
            track0_events.extend(_make_timesig_meta(music_base_tk + (ts_t - ci_end_i), ts_n, ts_d))
        for tp_t, tp_b in tempos_active:
            track0_events.extend(_make_tempo_meta(music_base_tk + (tp_t - ci_end_i), tp_b))

        # Clamp all track notes/phrases strictly >= 25 ms before seam_local (for intermediate seams)
        tail_bpm = float(np.clip(tempos_active[-1][1], MIN_BPM, MAX_BPM))
        margin_25ms_ticks = max(30, int(np.ceil(0.025 * (tail_bpm / 60.0) * float(TPQN))))
        local_limit = seam_local if is_last_song else max(ci_end_i, seam_local - margin_25ms_ticks)

        src_track_names = set(src_tk_map.values())
        mirror_vox_to_harm1 = (
            ("HARM1" in per_track_events)
            and ("PART VOCALS" in src_track_names)
            and ("HARM1" not in src_track_names)
        )
        song_beat_ticks: list[int] = []
        disco_open: dict[str, bool] = {"PART DRUMS": False, "PART DRUMS_2X": False}
        pk_pre_ci_shift: dict[str, int] = {}
        pk_has_shift_at_ci: set[str] = set()
        song_track_events: dict[str, list] = {nm: [] for nm in per_track_events if nm not in ("EVENTS", "BEAT")}

        if pickup_beats > 0:
            for b_i in range(pickup_beats):
                bt_loc = ci_end_i + b_i * TPQN
                if bt_loc <= seam_local - TPQN:
                    beat_tuples.append((music_base_tk + (bt_loc - ci_end_i), 12 if b_i == 0 else 13, DEFAULT_VELOCITY))
                    song_beat_ticks.append(bt_loc)

        # Copy all instrument/vocal/BEAT events with offset music_base_tk + (t_ev - ci_end_i)
        for ev in sc.stream():
            tk_i = int(getattr(ev, "tk", 0))
            t_nm = src_tk_map.get(tk_i, "")
            if not t_nm or t_nm not in per_track_events:
                continue
            if getattr(ev, "mtype", None) in (M_TRACKNAME, pt.M_EOT):
                continue
            t_ev = int(getattr(ev, "t", 0))
            out_tk = tk_by_name[t_nm]
            out_ch = ch_by_name[t_nm]

            if t_ev < ci_end_i:
                if (
                    t_nm.startswith("PART REAL_KEYS")
                    and isinstance(ev, NoteEvent)
                    and int(ev.n) in PRO_KEYS_VALID_WHITE_KEY_SHIFTS
                ):
                    pk_pre_ci_shift[t_nm] = int(ev.n)
                continue

            shifted_t = music_base_tk + (t_ev - ci_end_i)

            if t_nm == "BEAT":
                if pickup_beats > 0 and t_ev < pickup_end_local:
                    continue
                if mod_beat_span is not None and t_ev >= mod_beat_span[0]:
                    continue
                if isinstance(ev, NoteEvent) and t_ev <= (seam_local - TPQN):
                    beat_tuples.append((shifted_t, int(ev.n), max(96, int(getattr(ev, "v", DEFAULT_VELOCITY)))))
                    song_beat_ticks.append(t_ev)
                continue

            if t_nm == "EVENTS":
                if getattr(ev, "mtype", None) == M_TEXT:
                    txt = str(getattr(ev, "value", "")).strip()
                    if not txt or txt in ("[end]", "[music_start]", "[music_end]") or txt.startswith("[prc_"):
                        continue
                    if txt in ("[phrase_start]", "[phrase_end]") or txt.startswith("[lyric "):
                        if normalize_output_target(out_target) != "clonehero":
                            continue
                    safe_te = music_base_tk + min(t_ev - ci_end_i, max(0, (seam_local - ci_end_i) - TPQN))
                    events_texts_global.append((safe_te, txt))
                continue

            if t_nm in ("PART DRUMS", "PART DRUMS_2X") and getattr(ev, "mtype", None) == M_TEXT:
                txt = str(getattr(ev, "value", "")).strip()
                if txt in ("[mix 0 drums0]", "[mix 1 drums0]", "[mix 2 drums0]") or txt.startswith("drums_dial="):
                    continue
                if txt == "[mix 3 drums0]" and t_ev == 360:
                    continue
                if t_ev < local_limit:
                    if txt == "[mix 3 drums0d]":
                        disco_open[t_nm] = True
                    elif txt == "[mix 3 drums0]":
                        disco_open[t_nm] = False

            if isinstance(ev, NoteEvent):
                if t_ev >= local_limit:
                    continue
                p = int(ev.n)
                dur = int(ev.L)
                vel = max(41, int(getattr(ev, "v", DEFAULT_VELOCITY)))
                if t_ev == ci_end_i and t_nm.startswith("PART REAL_KEYS") and p in PRO_KEYS_VALID_WHITE_KEY_SHIFTS:
                    pk_has_shift_at_ci.add(t_nm)
                if t_ev + dur > local_limit:
                    dur = local_limit - t_ev
                    if t_nm in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART KEYS") and (60 <= p <= 102):
                        if dur < 30:
                            continue
                        if 120 < dur <= 240:
                            dur = 60
                    elif t_nm in ("PART DRUMS", "PART DRUMS_2X") and 60 <= p <= 112:
                        if dur < 30:
                            continue
                    elif t_nm in ("PART VOCALS", "HARM1", "HARM2", "HARM3") and 36 <= p <= 83:
                        if dur < 15:
                            continue
                    elif t_nm.startswith("PART REAL_KEYS") and 48 <= p <= 72:
                        if dur < 30:
                            continue
                    elif dur < 15:
                        continue
                song_track_events[t_nm].append(
                    NoteEvent(t=shifted_t, n=Pitch(p), L=dur, v=vel, tk=out_tk, ch=out_ch)
                )
                if mirror_vox_to_harm1 and t_nm == "PART VOCALS":
                    song_track_events["HARM1"].append(
                        NoteEvent(
                            t=shifted_t,
                            n=Pitch(p),
                            L=dur,
                            v=vel,
                            tk=tk_by_name["HARM1"],
                            ch=ch_by_name["HARM1"],
                        )
                    )
            elif getattr(ev, "mtype", None) == M_LYRIC:
                if t_ev < local_limit:
                    lyr_val = getattr(ev, "value", "")
                    song_track_events[t_nm].append(
                        MetaEvent(shifted_t, M_LYRIC, lyr_val, tk=out_tk)
                    )
                    if mirror_vox_to_harm1 and t_nm == "PART VOCALS":
                        song_track_events["HARM1"].append(
                            MetaEvent(shifted_t, M_LYRIC, lyr_val, tk=tk_by_name["HARM1"])
                        )
            elif getattr(ev, "mtype", None) == M_TEXT:
                if t_ev < local_limit:
                    txt_val = str(getattr(ev, "value", ""))
                    song_track_events[t_nm].append(
                        MetaEvent(shifted_t, M_TEXT, txt_val, tk=out_tk)
                    )
                    if mirror_vox_to_harm1 and t_nm == "PART VOCALS":
                        song_track_events["HARM1"].append(
                            MetaEvent(shifted_t, M_TEXT, txt_val, tk=tk_by_name["HARM1"])
                        )

        # Tight-seam vocal phrase, lyric, OD, and MIDI-0 range-shift hygiene for this song
        v_notes_by_trk: dict[str, list] = {
            vt: [e_v for e_v in song_track_events.get(vt, []) if isinstance(e_v, NoteEvent) and 36 <= int(e_v.n) <= 83]
            for vt in ("PART VOCALS", "HARM1", "HARM2", "HARM3")
        }
        for v_nm_chk in ("PART VOCALS", "HARM1", "HARM2", "HARM3"):
            if v_nm_chk not in song_track_events or not song_track_events[v_nm_chk]:
                continue
            v_evs = song_track_events[v_nm_chk]
            v_notes = v_notes_by_trk[v_nm_chk]
            if v_nm_chk == "HARM1":
                ens_notes = v_notes_by_trk["HARM1"] + v_notes_by_trk["HARM2"] + v_notes_by_trk["HARM3"]
            elif v_nm_chk == "HARM2":
                ens_notes = v_notes_by_trk["HARM2"] + v_notes_by_trk["HARM3"]
            else:
                ens_notes = v_notes
            kept_phrases = [
                e_v
                for e_v in v_evs
                if isinstance(e_v, NoteEvent)
                and int(e_v.n) == 105
                and int(e_v.L) >= 480
                and any(int(e_v.t) <= int(nv.t) < int(e_v.t) + int(e_v.L) for nv in ens_notes)
            ]
            ph_spans = [(int(p_ev.t), int(p_ev.t) + int(p_ev.L)) for p_ev in kept_phrases]
            ph_exact = {(int(p_ev.t), int(p_ev.L)) for p_ev in kept_phrases}
            kept_notes = [
                nv for nv in v_notes if any(ps <= int(nv.t) < pe for ps, pe in ph_spans)
            ]
            valid_v_ticks = {int(nv.t) for nv in kept_notes}

            cleaned_v: list = []
            for e_v in v_evs:
                if isinstance(e_v, NoteEvent):
                    pn = int(e_v.n)
                    if 36 <= pn <= 83:
                        if any(ps <= int(e_v.t) < pe for ps, pe in ph_spans):
                            cleaned_v.append(e_v)
                    elif pn == 105:
                        if (int(e_v.t), int(e_v.L)) in ph_exact:
                            cleaned_v.append(e_v)
                    elif pn == 116:
                        if (int(e_v.t), int(e_v.L)) in ph_exact:
                            cleaned_v.append(e_v)
                    elif pn == 0:
                        rs0 = int(e_v.t)
                        rs1 = rs0 + int(e_v.L)
                        for ps, pe in ph_spans:
                            if ps < rs1 and rs0 < pe:
                                if rs0 < ps:
                                    rs1 = min(rs1, ps)
                                else:
                                    rs1 = rs0
                                    break
                        if rs1 - rs0 >= 15:
                            cleaned_v.append(
                                NoteEvent(
                                    t=rs0,
                                    n=Pitch(0),
                                    L=rs1 - rs0,
                                    v=max(41, int(getattr(e_v, "v", DEFAULT_VELOCITY))),
                                    tk=e_v.tk,
                                    ch=e_v.ch,
                                )
                            )
                    else:
                        cleaned_v.append(e_v)
                elif getattr(e_v, "mtype", None) == M_LYRIC:
                    if int(e_v.t) in valid_v_ticks:
                        cleaned_v.append(e_v)
                else:
                    cleaned_v.append(e_v)
            song_track_events[v_nm_chk] = cleaned_v

        # Enforce cross-track Harmony phrase coverage (HARM2 within HARM1; HARM3 within HARM1 & HARM2)
        def _enforce_harmony_cov(child_trk: str, parent_trks: tuple[str, ...]) -> None:
            if child_trk not in song_track_events or not song_track_events[child_trk]:
                return
            parent_phrase_lists = [
                [(int(p_ev.t), int(p_ev.t) + int(p_ev.L)) for p_ev in song_track_events.get(pt_k, []) if isinstance(p_ev, NoteEvent) and int(p_ev.n) == 105]
                for pt_k in parent_trks
                if song_track_events.get(pt_k)
            ]
            if not parent_phrase_lists:
                return
            c_evs = song_track_events[child_trk]
            kept_c_notes = [
                e_v
                for e_v in c_evs
                if isinstance(e_v, NoteEvent)
                and 36 <= int(e_v.n) <= 83
                and all(
                    any(ps <= int(e_v.t) and (int(e_v.t) + int(e_v.L)) <= pe for ps, pe in p_list)
                    for p_list in parent_phrase_lists
                )
            ]
            valid_c_ticks = {int(nv.t) for nv in kept_c_notes}
            kept_c_phrases = {
                (int(e_v.t), int(e_v.L))
                for e_v in c_evs
                if isinstance(e_v, NoteEvent)
                and int(e_v.n) == 105
                and any(int(e_v.t) <= int(nv.t) < int(e_v.t) + int(e_v.L) for nv in kept_c_notes)
            }
            out_c: list = []
            for e_v in c_evs:
                if isinstance(e_v, NoteEvent):
                    pn = int(e_v.n)
                    if 36 <= pn <= 83:
                        if all(
                            any(ps <= int(e_v.t) and (int(e_v.t) + int(e_v.L)) <= pe for ps, pe in p_list)
                            for p_list in parent_phrase_lists
                        ):
                            out_c.append(e_v)
                    elif pn == 105:
                        if (int(e_v.t), int(e_v.L)) in kept_c_phrases:
                            out_c.append(e_v)
                    else:
                        out_c.append(e_v)
                elif getattr(e_v, "mtype", None) == M_LYRIC:
                    if int(e_v.t) in valid_c_ticks:
                        out_c.append(e_v)
                else:
                    out_c.append(e_v)
            song_track_events[child_trk] = out_c

        _enforce_harmony_cov("HARM2", ("HARM1",))
        _enforce_harmony_cov("HARM3", ("HARM1", "HARM2"))

        for nm_s, evs_s in song_track_events.items():
            for e_s in evs_s:
                if isinstance(e_s, NoteEvent):
                    ps = int(e_s.n)
                    if (
                        (nm_s in ("PART GUITAR", "PART RHYTHM", "PART BASS", "PART DRUMS", "PART DRUMS_2X", "PART KEYS") and 60 <= ps <= 100)
                        or (nm_s.startswith("PART REAL_KEYS") and 48 <= ps <= 72)
                        or (nm_s in ("PART VOCALS", "HARM1", "HARM2", "HARM3") and 36 <= ps <= 83)
                    ):
                        last_playable_global_end = max(last_playable_global_end, int(e_s.t) + int(e_s.L))
            per_track_events[nm_s].extend(evs_s)

        # Carry over any active Pro Keys range shift from count-in onto music_base_tk
        for pk_nm, sh_v in pk_pre_ci_shift.items():
            if pk_nm not in pk_has_shift_at_ci and pk_nm in per_track_events:
                per_track_events[pk_nm].append(
                    NoteEvent(t=music_base_tk, n=Pitch(sh_v), L=120, v=96, tk=tk_by_name[pk_nm], ch=ch_by_name[pk_nm])
                )

        # Fill any trailing BEAT gap before seam_local (or mod_beat_span start) and emit modified measure beats
        beat_fill_end = mod_beat_span[0] if mod_beat_span is not None else seam_local
        if beat_fill_end >= ci_end_i + TPQN:
            last_bt = max(song_beat_ticks) if song_beat_ticks else (ci_end_i - TPQN)
            ts_last = max((ts for ts in timesigs_active if ts[0] <= max(ci_end_i, last_bt)), default=timesigs_active[0])
            if ts_last[2] == 8 and (ts_last[1] % 3) == 0:
                step_bt = (3 * TPQN) // 2
            elif ts_last[2] == 8:
                step_bt = TPQN // 2
            else:
                step_bt = TPQN
            for bt_fill in range(last_bt + step_bt, beat_fill_end - step_bt + 1, step_bt):
                ts_start, ts_num_f, ts_den_f = max(
                    (ts for ts in timesigs_active if ts[0] <= bt_fill),
                    default=timesigs_active[0],
                )
                bar_len_f = max(2 * TPQN, int(round(ts_num_f * (4.0 * TPQN / float(ts_den_f)))))
                bp_f = 12 if ((bt_fill - ts_start) % bar_len_f == 0) else 13
                beat_tuples.append((music_base_tk + (bt_fill - ci_end_i), bp_f, DEFAULT_VELOCITY))

        if mod_beat_span is not None:
            m_start, m_end, m_num, m_den = mod_beat_span
            if m_den == 8 and (m_num % 3) == 0:
                m_step = (3 * TPQN) // 2
            elif m_den == 8:
                m_step = TPQN // 2
            else:
                m_step = TPQN
            for b_off in range(0, m_end - m_start - m_step + 1, m_step):
                bt_loc = m_start + b_off
                beat_tuples.append((music_base_tk + (bt_loc - ci_end_i), 12 if b_off == 0 else 13, DEFAULT_VELOCITY))

        # Close any open disco-flip state before entering the next song
        for d_nm, is_open in disco_open.items():
            if is_open and d_nm in per_track_events:
                per_track_events[d_nm].append(
                    MetaEvent(music_base_tk + (local_limit - ci_end_i), M_TEXT, "[mix 3 drums0]", tk=tk_by_name[d_nm])
                )

        # Practice Mode section marker for this song
        if idx_pkg == 0:
            ms_local = raw_music_start_i if raw_music_start_i > 0 else (min_content_i or 0)
            ms_local = min(ms_local, min_content_i if min_content_i is not None else ms_local)
            music_start_tick_global = base_tk + ms_local
            prc_tick = music_start_tick_global
        else:
            prc_tick = base_tk
        events_texts_global.append((prc_tick, song_slugs[idx_pkg]))

        seg_elapsed_sec = _sec_at_local_t(seam_local) - song_start_actual_sec
        cur_actual_sec = song_start_actual_sec + seg_elapsed_sec
        cur_base_tick = music_base_tk + (seam_local - ci_end_i)

        if is_last_song:
            album_end_tick = cur_base_tick
            if album_end_tick < last_playable_global_end + TPQN:
                prev_end_tk = album_end_tick
                album_end_tick += last_bar_ticks
                if last_ts_den == 8 and (last_ts_num % 3) == 0:
                    last_step_bt = (3 * TPQN) // 2
                elif last_ts_den == 8:
                    last_step_bt = TPQN // 2
                else:
                    last_step_bt = TPQN
                for b_t in range(prev_end_tk, album_end_tick - last_step_bt + 1, last_step_bt):
                    beat_tuples.append((b_t, 12 if ((b_t - prev_end_tk) % last_bar_ticks == 0) else 13, 96))

        seam_info.append({
            "song": os.path.basename(package_dirs[idx_pkg]),
            "base_tick": music_base_tk,
            "target_sec": float(target_music_sec_i),
            "actual_sec": float(song_start_actual_sec),
            "next_actual_sec": float(cur_actual_sec),
            "drift_ms": (float(song_start_actual_sec) - float(target_music_sec_i)) * 1000.0,
        })

    # Recompute exact actual_sec per song cleanly from Track 0 events
    track0_events.sort(key=lambda e: (int(e.t), 0 if getattr(e, "mtype", None) == M_TRACKNAME else 1))

    # Enforce initial tick-0 range shift on PART REAL_KEYS_X / PART REAL_KEYS_H if keys enter after Track 0
    for pk_dyn_name in ("PART REAL_KEYS_X", "PART REAL_KEYS_H"):
        if pk_dyn_name in per_track_events:
            pk_evs = per_track_events[pk_dyn_name]
            pk_shifts = sorted(
                [(int(e.t), int(e.n)) for e in pk_evs if isinstance(e, NoteEvent) and int(e.n) in PRO_KEYS_VALID_WHITE_KEY_SHIFTS],
                key=lambda x: x[0],
            )
            if pk_shifts and pk_shifts[0][0] > 0:
                pk_evs.append(
                    NoteEvent(t=0, n=Pitch(pk_shifts[0][1]), L=120, v=96, tk=tk_by_name[pk_dyn_name], ch=ch_by_name[pk_dyn_name])
                )

    # Filter PART REAL_KEYS_X solo markers (115) ending within 2 bars (3840 ticks) of final [end]
    if "PART REAL_KEYS_X" in per_track_events:
        per_track_events["PART REAL_KEYS_X"] = [
            ev for ev in per_track_events["PART REAL_KEYS_X"]
            if not (isinstance(ev, NoteEvent) and int(ev.n) == 115 and (int(ev.t) + int(ev.L)) > (album_end_tick - 3840))
        ]

    # Repair Medium/Easy high-BPM (>= 170 BPM) seam-bar kick cap on PART DRUMS & PART DRUMS_2X
    # (gapless bridge bars can briefly step tempo >= 170 BPM; RBN Medium/Easy enforces <= 1 kick/bar there).
    if "PART DRUMS" in per_track_events or "PART DRUMS_2X" in per_track_events:
        _ts_marks_d = sorted(
            [
                (int(ev.t), p_ts[0], p_ts[1])
                for ev in track0_events
                if getattr(ev, "mtype", None) == M_TIMESIG
                for p_ts in [_parse_timesig_event(ev)]
                if p_ts is not None
            ],
            key=lambda x: x[0],
        )
        if not _ts_marks_d or _ts_marks_d[0][0] > 0:
            _ts_marks_d.insert(0, (0, 4, 4))
        _tmp_marks_d = sorted(
            [(int(ev.t), float(ev.value)) for ev in track0_events if getattr(ev, "mtype", None) == pt.M_TEMPO],
            key=lambda x: x[0],
        )
        if not _tmp_marks_d:
            _tmp_marks_d = [(0, 120.0)]

        # Build measure spans (b_start, b_end) matching auditor.py bar stepping
        _bar_spans_d: list[tuple[int, int]] = []
        _cur_b = 0
        _ts_i = 0
        while _cur_b < album_end_tick:
            while (_ts_i + 1) < len(_ts_marks_d) and _ts_marks_d[_ts_i + 1][0] <= _cur_b:
                _ts_i += 1
            _b_len = max(2 * TPQN, int(round(_ts_marks_d[_ts_i][1] * (4.0 * TPQN / float(max(1, _ts_marks_d[_ts_i][2]))))))
            _nxt_b = _cur_b + _b_len
            if (_ts_i + 1) < len(_ts_marks_d) and _cur_b < _ts_marks_d[_ts_i + 1][0] < _nxt_b:
                _nxt_b = _ts_marks_d[_ts_i + 1][0]
            _bar_spans_d.append((_cur_b, _nxt_b))
            _cur_b = _nxt_b

        _hi_bpm_bars: list[tuple[int, int]] = []
        for _b0, _b1 in _bar_spans_d:
            # Active tempo at bar start + any tempo inside [_b0, _b1)
            _active_bpm = _tmp_marks_d[0][1]
            _max_b_bpm = 0.0
            for _tt, _tv in _tmp_marks_d:
                if _tt <= _b0:
                    _active_bpm = _tv
                elif _tt < _b1:
                    if _tv > _max_b_bpm:
                        _max_b_bpm = _tv
                else:
                    break
            if max(_active_bpm, _max_b_bpm) >= 170.0:
                _hi_bpm_bars.append((_b0, _b1))

        if _hi_bpm_bars:
            for _d_trk_nm in ("PART DRUMS", "PART DRUMS_2X"):
                if _d_trk_nm not in per_track_events:
                    continue
                _d_evs = per_track_events[_d_trk_nm]
                _drop_ids: set[int] = set()
                for _k_pitch in (72, 60):  # Medium Kick (72), Easy Kick (60)
                    _k_list = sorted(
                        [(int(ev.t), idx) for idx, ev in enumerate(_d_evs) if isinstance(ev, NoteEvent) and int(ev.n) == _k_pitch],
                        key=lambda x: x[0],
                    )
                    if not _k_list:
                        continue
                    for _b0, _b1 in _hi_bpm_bars:
                        _in_bar = [idx for kt, idx in _k_list if _b0 <= kt < _b1]
                        if len(_in_bar) > 1:
                            for _extra_idx in _in_bar[1:]:
                                _drop_ids.add(_extra_idx)
                if _drop_ids:
                    per_track_events[_d_trk_nm] = [ev for idx, ev in enumerate(_d_evs) if idx not in _drop_ids]

    # Repair Medium/Easy active fret windows on PART GUITAR, PART RHYTHM & PART BASS when multi-song stitching raises color_totals
    for gb_rep_name in ("PART GUITAR", "PART RHYTHM", "PART BASS"):
        if gb_rep_name in per_track_events:
            per_track_events[gb_rep_name] = _repair_stitched_5lane_active_windows(
                per_track_events[gb_rep_name],
                gb_rep_name,
                tk_by_name[gb_rep_name],
                ch_by_name[gb_rep_name],
            )

    # Smooth PART REAL_KEYS_H cross-song / cross-rest phrase octave shifts (<= 11st cap)
    if "PART REAL_KEYS_H" in per_track_events:
        per_track_events["PART REAL_KEYS_H"] = _smooth_pro_keys_hard_seams(
            per_track_events["PART REAL_KEYS_H"], tk_by_name["PART REAL_KEYS_H"]
        )

    # Enforce PART REAL_KEYS_M and PART REAL_KEYS_E single shared album-wide fixed shift at tick 0
    shared_me_shift = _select_shared_me_viewport_shift(
        per_track_events.get("PART REAL_KEYS_M", []),
        per_track_events.get("PART REAL_KEYS_E", []),
    )
    for pk_fixed_name in ("PART REAL_KEYS_M", "PART REAL_KEYS_E"):
        if pk_fixed_name in per_track_events:
            per_track_events[pk_fixed_name] = _repair_stitched_pro_keys_medium_easy(
                per_track_events[pk_fixed_name],
                pk_fixed_name,
                tk_by_name[pk_fixed_name],
                fixed_shift=shared_me_shift,
            )

    # Ensure PART REAL_KEYS_X Overdrive (116) matches PART KEYS Overdrive (116) identically
    if "PART KEYS" in per_track_events and "PART REAL_KEYS_X" in per_track_events:
        k5_od = {
            (int(ev.t), int(ev.L))
            for ev in per_track_events["PART KEYS"]
            if isinstance(ev, NoteEvent) and int(ev.n) == 116
        }
        rx_od = {
            (int(ev.t), int(ev.L))
            for ev in per_track_events["PART REAL_KEYS_X"]
            if isinstance(ev, NoteEvent) and int(ev.n) == 116
        }
        common_od = k5_od & rx_od if (k5_od != rx_od and len(k5_od & rx_od) > 0) else k5_od
        per_track_events["PART KEYS"] = [
            ev for ev in per_track_events["PART KEYS"]
            if not (isinstance(ev, NoteEvent) and int(ev.n) == 116)
        ] + [
            NoteEvent(t=t_o, n=Pitch(116), L=l_o, v=DEFAULT_VELOCITY, tk=tk_by_name["PART KEYS"], ch=ch_by_name["PART KEYS"])
            for t_o, l_o in sorted(common_od)
        ]
        per_track_events["PART REAL_KEYS_X"] = [
            ev for ev in per_track_events["PART REAL_KEYS_X"]
            if not (isinstance(ev, NoteEvent) and int(ev.n) == 116)
        ] + [
            NoteEvent(t=t_o, n=Pitch(116), L=l_o, v=DEFAULT_VELOCITY, tk=tk_by_name["PART REAL_KEYS_X"], ch=ch_by_name["PART REAL_KEYS_X"])
            for t_o, l_o in sorted(common_od)
        ]

    # Ensure Endgame Overdrive cutoff (final 8/12 bars of album) across instrument & vocal tracks
    aud_bar_ticks = max(2 * TPQN, int(round(timesigs_i[0][1] * (4.0 * TPQN / float(timesigs_i[0][2]))))) if scores else TICKS_BAR_4_4
    init_bar_len = TICKS_BAR_4_4
    for ev in track0_events:
        if getattr(ev, "mtype", None) == M_TIMESIG and int(ev.t) == 0:
            p_ts = _parse_timesig_event(ev)
            if p_ts is not None:
                init_bar_len = max(2 * TPQN, int(round(p_ts[0] * (4.0 * TPQN / float(p_ts[1])))))
                break
    endgame_solo_cut = album_end_tick - 12 * init_bar_len
    for trk_nm, trk_evs in per_track_events.items():
        if trk_nm not in ("EVENTS", "BEAT"):
            per_track_events[trk_nm] = [
                ev for ev in trk_evs
                if not (isinstance(ev, NoteEvent) and int(ev.n) == 116 and int(ev.t) >= endgame_solo_cut)
            ]

    # Verify Vocal OD (116) >= 0.60s rest gap across song seams and keep PART VOCALS & HARM1 OD identical
    if "PART VOCALS" in per_track_events:
        pv_evs = per_track_events["PART VOCALS"]
        pv_phrases = sorted([(int(e.t), int(e.t) + int(e.L)) for e in pv_evs if isinstance(e, NoteEvent) and int(e.n) == 105])
        h1_phrases = sorted(
            [(int(e.t), int(e.t) + int(e.L)) for e in per_track_events.get("HARM1", []) if isinstance(e, NoteEvent) and int(e.n) == 105]
        )
        # Drop any OD 116 not leaving >= 0.62s before next phrase on either PART VOCALS or HARM1
        t0_tempos = sorted(
            [(int(e.t), float(e.value)) for e in track0_events if getattr(e, "mtype", None) == pt.M_TEMPO],
            key=lambda x: x[0],
        )

        def _g_tick_sec(tq: int) -> float:
            return _integrate_tempo_segments(t0_tempos, tq)

        bad_od_starts: set[int] = set()
        for plist in (pv_phrases, h1_phrases):
            for idx_ph in range(len(plist) - 1):
                if _g_tick_sec(plist[idx_ph + 1][0]) - _g_tick_sec(plist[idx_ph][1]) < 0.62:
                    bad_od_starts.add(plist[idx_ph][0])

        for v_nm in ("PART VOCALS", "HARM1"):
            if v_nm in per_track_events:
                per_track_events[v_nm] = [
                    ev for ev in per_track_events[v_nm]
                    if not (isinstance(ev, NoteEvent) and int(ev.n) == 116 and int(ev.t) in bad_od_starts)
                ]
        if "PART VOCALS" in per_track_events and "HARM1" in per_track_events:
            pv_phrase_spans = {(int(e.t), int(e.L)) for e in per_track_events["PART VOCALS"] if isinstance(e, NoteEvent) and int(e.n) == 105}
            h1_phrase_spans = {(int(e.t), int(e.L)) for e in per_track_events["HARM1"] if isinstance(e, NoteEvent) and int(e.n) == 105}
            pv_od_spans = {
                (int(e.t), int(e.L))
                for e in per_track_events["PART VOCALS"]
                if isinstance(e, NoteEvent) and int(e.n) == 116
            }
            h1_od_spans = {
                (int(e.t), int(e.L))
                for e in per_track_events["HARM1"]
                if isinstance(e, NoteEvent) and int(e.n) == 116
            }
            common_vox_od = sorted(
                sp for sp in (pv_od_spans & h1_od_spans)
                if sp in pv_phrase_spans and sp in h1_phrase_spans and sp[0] not in bad_od_starts
            )
            per_track_events["PART VOCALS"] = [
                ev for ev in per_track_events["PART VOCALS"]
                if not (isinstance(ev, NoteEvent) and int(ev.n) == 116)
            ] + [
                NoteEvent(t=t_o, n=Pitch(116), L=l_o, v=100, tk=tk_by_name["PART VOCALS"], ch=ch_by_name["PART VOCALS"])
                for t_o, l_o in common_vox_od
            ]
            per_track_events["HARM1"] = [
                ev for ev in per_track_events["HARM1"]
                if not (isinstance(ev, NoteEvent) and int(ev.n) == 116)
            ] + [
                NoteEvent(t=t_o, n=Pitch(116), L=l_o, v=100, tk=tk_by_name["HARM1"], ch=ch_by_name["HARM1"])
                for t_o, l_o in common_vox_od
            ]

    # Populate unified BEAT track (enforcing >= 1 upbeat per downbeat measure and <= album_end_tick - 480)
    beat_tk = tk_by_name["BEAT"]
    beat_ch = ch_by_name["BEAT"]
    max_beat_limit = album_end_tick - TPQN
    clean_beats = sorted({(int(bt), int(bp), int(bv)) for (bt, bp, bv) in beat_tuples if int(bt) <= max_beat_limit}, key=lambda x: (x[0], x[1]))
    # Guard trailing lone downbeat 12
    while clean_beats and clean_beats[-1][1] == 12:
        clean_beats.pop()
    for bt, bp, bv in clean_beats:
        per_track_events["BEAT"].append(NoteEvent(t=bt, n=Pitch(bp), L=60, v=max(41, bv), tk=beat_tk, ch=beat_ch))

    # Populate unified EVENTS track: single [music_start], 20 song [prc_*], [music_end], single final [end]
    ev_tk = tk_by_name["EVENTS"]
    ms_tick = music_start_tick_global if music_start_tick_global is not None else 0
    me_tick = min(album_end_tick - 60, max(ms_tick + 120, last_playable_global_end + 120))
    events_texts_global.append((ms_tick, "[music_start]"))
    events_texts_global.append((max(ms_tick + 60, me_tick - 120), "[crowd_noclap]"))
    events_texts_global.append((me_tick, "[music_end]"))
    events_texts_global.append((album_end_tick, "[end]"))
    events_texts_global.sort(key=lambda x: (int(x[0]), x[1]))
    seen_ev_txt: set[tuple[int, str]] = set()
    for t_txt, s_txt in events_texts_global:
        if t_txt > album_end_tick:
            continue
        k_txt = (int(t_txt), str(s_txt))
        if k_txt not in seen_ev_txt:
            seen_ev_txt.add(k_txt)
            per_track_events["EVENTS"].append(MetaEvent(int(t_txt), M_TEXT, str(s_txt), tk=ev_tk))

    # Finalize Track 0 + all non-empty tracks
    all_final_events = list(track0_events)
    final_active_tracks: set[str] = set()
    for nm, _ in active_ordered_tracks:
        evs_n = per_track_events[nm]
        if nm in ("EVENTS", "BEAT") or any(isinstance(e, NoteEvent) for e in evs_n):
            if nm not in ("EVENTS", "BEAT"):
                final_active_tracks.add(nm)
            evs_n.sort(key=lambda e: (int(e.t), 0 if getattr(e, "mtype", None) == M_TRACKNAME else (1 if isinstance(e, MetaEvent) else 2), int(getattr(e, "n", 0))))
            all_final_events.extend(evs_n)

    final_score = EventList(all_final_events, duration=album_end_tick)
    return final_score, {
        "album_end_tick": album_end_tick,
        "total_midi_sec": cur_actual_sec,
        "song_sections": len(song_slugs),
        "active_tracks": final_active_tracks,
        "seams": seam_info,
    }


def stitch_album(
    package_dirs: list[str],
    out_dir: str,
    name: str = "Christmas Portrait (Full Album)",
    artist: str = "Carpenters",
    album: str = "Christmas Portrait",
    genre: str = "Holiday / Orchestral Pop",
    year: str = "1978",
    target: str = DEFAULT_OUTPUT_TARGET,
    run_audit: bool = True,
    reuse_audio: bool = False,
    trim_lead_in: bool = True,
) -> tuple[str, bool]:
    """
    End-to-end stitcher: merges compiled audio `.ogg` stems and `notes.mid`, writes `song.ini`
    and `album.png`, and validates the stitched 69-minute album with CARV `auditor.py`.
    Returns `(out_dir, audit_passed)`.
    """
    out_target = normalize_output_target(target)
    abs_out_dir = os.path.abspath(out_dir)
    for raw_in_pkg in package_dirs:
        abs_in_pkg = os.path.abspath(raw_in_pkg)
        if os.path.normcase(abs_out_dir) == os.path.normcase(abs_in_pkg):
            raise ValueError(
                f"Stitch output directory '{out_dir}' matches input song package '{raw_in_pkg}'. "
                "Choose a distinct output folder so source packages are never overwritten."
            )
    os.makedirs(out_dir, exist_ok=True)
    print(f"=== 7-Bit Rocker Album Stitcher ({PIPELINE_VERSION}) ===", flush=True)
    print(
        f"Stitching {len(package_dirs)} compiled package(s) -> '{out_dir}' "
        f"(target={out_target}, continuous_gapless={bool(trim_lead_in)})...",
        flush=True,
    )

    audio_meta = stitch_audio_stems(
        package_dirs,
        out_dir=out_dir,
        target_sr=ALBUM_SR,
        reuse_audio=bool(reuse_audio),
        trim_lead_in=bool(trim_lead_in),
    )
    print(
        f"  Audio Stems Stitched: {audio_meta['total_sec']/60.0:.2f} min ({audio_meta['song_length_ms']} ms) | "
        f"Active stems: {', '.join(audio_meta['active_stems'])}",
        flush=True,
    )

    final_score, midi_meta = stitch_midi_tracks(
        package_dirs=package_dirs,
        t_start_sec=audio_meta["t_start_sec"],
        track_durations_sec=audio_meta["track_durations_sec"],
        album_title=name,
        out_target=out_target,
        trim_sec=audio_meta.get("trim_sec"),
    )
    final_score, album_prov_id = stamp_score_provenance(
        final_score, version_label=PIPELINE_VERSION, target=out_target
    )
    out_mid = os.path.join(out_dir, "notes.mid")
    final_score.writesmf(out_mid)

    max_drift_ms = max((abs(float(s["drift_ms"])) for s in midi_meta["seams"]), default=0.0)
    print(
        f"  MIDI Stitched: {midi_meta['album_end_tick']} ticks ({midi_meta['total_midi_sec']/60.0:.2f} min) | "
        f"{midi_meta['song_sections']} [prc_*] song markers | max seam drift={max_drift_ms:.2f} ms",
        flush=True,
    )

    # Copy album cover art from first package (fallback to folder.jpg / cover.jpg)
    art_dst = os.path.join(out_dir, "album.png")
    for pkg in package_dirs:
        cand_art = os.path.join(pkg, "album.png")
        if os.path.isfile(cand_art):
            if os.path.normcase(os.path.abspath(cand_art)) != os.path.normcase(os.path.abspath(art_dst)):
                shutil.copy2(cand_art, art_dst)
            break

    # Compute first track's BPM for song.ini metadata
    init_bpm = 120.0
    for ev in final_score.stream():
        if getattr(ev, "mtype", None) == pt.M_TEMPO:
            init_bpm = float(ev.value)
            break

    write_song_ini(
        out_dir=out_dir,
        song_length_ms=audio_meta["song_length_ms"],
        name=name,
        artist=artist,
        album=album,
        genre=genre,
        year=year,
        active_tracks=midi_meta["active_tracks"],
        bpm=init_bpm,
        chart_score=final_score,
        provenance_id=album_prov_id,
    )
    # Write unversioned display name `name = Christmas Portrait (Full Album)` in stitched song.ini cleanly
    ini_p = os.path.join(out_dir, "song.ini")
    if os.path.isfile(ini_p):
        with open(ini_p, "r", encoding="utf-8") as rf:
            ini_txt = rf.read()
        clean_album_name = re.sub(r"[\r\n]+", " ", str(name)).strip()
        ini_txt = re.sub(
            r"^name\s*=.*$",
            lambda _m: f"name = {clean_album_name}",
            ini_txt,
            count=1,
            flags=re.MULTILINE,
        )
        with open(ini_p, "w", encoding="utf-8", newline="\n") as wf:
            wf.write(ini_txt)

    if run_audit:
        passed = bool(audit_chart(out_mid, target=out_target))
        return out_dir, passed
    return out_dir, True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"7-Bit Rocker ({PIPELINE_VERSION}) -- Full Album Audio + MIDI Stitcher"
    )
    parser.add_argument(
        "--album-dir",
        default="",
        help="Source album folder used to determine chronological track order in Output/",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory containing compiled song folders (default: Output/)",
    )
    parser.add_argument(
        "--packages",
        nargs="+",
        default=None,
        help="Explicit ordered list of compiled song folders to stitch",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="Destination folder for stitched album package",
    )
    parser.add_argument("--name", default="Christmas Portrait (Full Album)", help="song.ini song title")
    parser.add_argument("--artist", default="Carpenters", help="song.ini artist")
    parser.add_argument("--album", default="Christmas Portrait", help="song.ini album")
    parser.add_argument("--genre", default="Holiday / Orchestral Pop", help="song.ini genre")
    parser.add_argument("--year", default="1978", help="song.ini year")
    parser.add_argument(
        "--target",
        default=DEFAULT_OUTPUT_TARGET,
        choices=list(VALID_OUTPUT_TARGETS),
        help="CARV audit target ecosystem ('rb3' default, 'yarg', 'clonehero')",
    )
    parser.add_argument("--no-audit", action="store_true", help="Skip CARV auditor check after stitching")
    parser.add_argument(
        "--reuse-audio",
        action="store_true",
        help="Reuse matching-duration stitched .ogg stems in out_dir without re-encoding",
    )
    parser.add_argument(
        "--no-trim-lead-in",
        action="store_true",
        help="Keep each track's full lead-in padding instead of trimming inter-track pauses",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pkgs = discover_album_packages(
        album_dir=args.album_dir,
        output_root=args.output_root,
        packages=args.packages,
    )
    out_dir = args.out_dir
    if not out_dir:
        folder_base = format_versioned_name(f"{args.artist} - {args.name}", PIPELINE_VERSION)
        out_dir = resolve_current_output_dir(args.output_root, folder_base)
    _, ok = stitch_album(
        package_dirs=pkgs,
        out_dir=out_dir,
        name=args.name,
        artist=args.artist,
        album=args.album,
        genre=args.genre,
        year=args.year,
        target=args.target,
        run_audit=not bool(args.no_audit),
        reuse_audio=bool(getattr(args, "reuse_audio", False)),
        trim_lead_in=not bool(getattr(args, "no_trim_lead_in", False)),
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
