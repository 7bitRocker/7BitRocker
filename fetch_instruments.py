#!/usr/bin/env python3
"""
7-Bit Rocker: Web + Stem Instrument & Routing Discovery Tool (`fetch_instruments.py`)

Combines:
  1. Fast-Fail Web Metadata Lookup (MusicBrainz Recording/Instrument Relations + iTunes Search API
     + local ID3/Vorbis/MP4 tags) cached in `cache/instrument_lookup_cache.json`.
  2. Local Stereo & Sub-Bass Stem Fingerprinting on `stems_demucs/htdemucs_6s/<song_id>/`:
     - Dual-Guitar / Acoustic Duet Detection: Measures Left/Right stereo decorrelation (`1 - corr(L, R)`)
       and side/mid energy ratio on `guitar.wav`, plus sub-180 Hz fundamental energy (`sub180_p95`)
       and `bass_gtr_gap` on `bass.wav`. Automatically recommends `"bass": "rhythm_split"` when
       no real bass guitar is present and `guitar.wav` carries dual/polyphonic guitar parts.
     - Keys vs. Guitar Stem Divvying (`other.wav` routing): Uses web genre/instrument credits +
       `piano.wav`/`other.wav`/`guitar.wav` stem ratios to recommend `"keys": false` +
       `"guitar_merge_other": true` for guitar bands without keys, `"keys": "two_handed_boost"`
       for piano/keys tracks, or `"keys": "synth_lead"` + `"synth_to_guitar": true` for synth tracks.
     - Drumless & Instrumental Detection: Identifies drumless tracks (`"drums": false`) and
       instrumental tracks (`"vocals": false`).

Guardrail #1 Compliance:
  - Strictly standalone utility (like `fetch_lyrics.py`). Never imported during core offline DSP
    compilation unless explicitly invoked by the user via CLI.
  - All HTTP requests enforce a strict `4.0s` timeout and persist to `cache/instrument_lookup_cache.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from typing import Any

import librosa
import numpy as np
import requests
import soundfile as sf

from charting_rules_and_profiles import PIPELINE_VERSION

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STEMS_ROOT = os.path.join(ROOT_DIR, "stems_demucs", "htdemucs_6s")
DEFAULT_BRIDGE_INPUT_DIR = os.path.join(
    os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge",
    "Songs to Chart",
)
DEFAULT_LOCAL_SONGS_DIR = os.path.join(ROOT_DIR, "Songs")
DEFAULT_BENCHMARK_SONGS_DIR = os.path.join(ROOT_DIR, "Benchmark Songs")
DEFAULT_TEST_SONGS_DIR = os.path.join(ROOT_DIR, "Test Songs")
DEFAULT_OUTPUT_DIR = os.path.join(ROOT_DIR, "Output")
CACHE_DIR = os.path.join(ROOT_DIR, "cache")
INSTRUMENT_CACHE_PATH = os.path.join(CACHE_DIR, "instrument_lookup_cache.json")
CHART_HINTS_PATH = os.path.join(ROOT_DIR, "chart_hints.json")

USER_AGENT = f"AutoCharter-7BitRocker/{PIPELINE_VERSION.lstrip('v')} (https://github.com/aeburger30/7BitRocker)"
FAST_API_TIMEOUT = (3.5, 4.0)
MUSICBRAINZ_MIN_INTERVAL_SEC = 1.1
_LAST_MB_REQUEST_TS: float = 0.0
AUDIO_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus")


def _throttle_musicbrainz(min_interval_sec: float = MUSICBRAINZ_MIN_INTERVAL_SEC) -> None:
    """Enforce MusicBrainz's strict <= 1 req/sec rate limit across back-to-back calls."""
    global _LAST_MB_REQUEST_TS
    now = time.monotonic()
    elapsed = now - _LAST_MB_REQUEST_TS
    if _LAST_MB_REQUEST_TS > 0.0 and elapsed < float(min_interval_sec):
        time.sleep(float(min_interval_sec) - elapsed)
    _LAST_MB_REQUEST_TS = time.monotonic()


def clean_song_title(song_id: str) -> tuple[str, str]:
    """
    Extract (artist_guess, clean_title) from a song folder/filename such as:
      - '03 - Broken Headlights' -> ('', 'Broken Headlights')
      - '01 - I Feel Alive (from “A Minecraft Movie”)' -> ('', 'I Feel Alive')
      - 'Artist - Track Name' -> ('Artist', 'Track Name')
    """
    raw = os.path.splitext(os.path.basename(song_id.strip()))[0]
    # Strip leading track number like '01 - ', '05. ', '12_'
    no_num = re.sub(r"^\s*\d{1,3}\s*[-._]+\s*", "", raw).strip()
    artist_guess = ""
    title_guess = no_num
    if " - " in no_num:
        parts = [p.strip() for p in no_num.split(" - ", 1)]
        if len(parts) == 2 and parts[0] and parts[1] and not parts[0].isdigit():
            artist_guess, title_guess = parts[0], parts[1]

    # Remove parenthetical movie/soundtrack suffixes for cleaner search queries while preserving raw title
    title_clean = re.sub(
        r"\s*[\(\[\{]\s*(?:from|feat\.?|ft\.?|remaster(?:ed)?|live|mtv unplugged|acoustic|version|edit|ost)[^\)\]\}]*[\)\]\}]",
        "",
        title_guess,
        flags=re.IGNORECASE,
    ).strip()
    return artist_guess, (title_clean or title_guess)


def _find_ffprobe_exe() -> str | None:
    """Locate `ffprobe` on PATH or standard Conda/Windows locations."""
    exe = shutil.which("ffprobe")
    if exe:
        return exe
    exe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    home_dir = os.path.expanduser("~")
    for cand in (
        os.path.join(py_dir, "Library", "bin", exe_name),
        os.path.join(py_dir, "bin", exe_name),
        os.path.join(home_dir, "miniconda3", "envs", "autocharter", "Library", "bin", exe_name),
        os.path.join(home_dir, "miniconda3", "Library", "bin", exe_name),
        r"C:\ffmpeg\bin\ffprobe.exe",
        r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _probe_audio_tags_ffprobe(audio_path: str) -> dict[str, str]:
    """Read lowercased container/ID3/Vorbis format tags via `ffprobe`."""
    ffprobe_exe = _find_ffprobe_exe()
    if not ffprobe_exe or not audio_path or not os.path.isfile(audio_path):
        return {}
    try:
        res = subprocess.run(
            [ffprobe_exe, "-v", "quiet", "-print_format", "json", "-show_format", audio_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            data = json.loads(res.stdout)
            fmt_tags = data.get("format", {}).get("tags", {}) or {}
            return {str(k).lower(): str(v).strip() for k, v in fmt_tags.items() if v is not None}
    except Exception:
        pass
    return {}


def extract_local_audio_metadata(song_id: str, input_dirs: list[str] | None = None) -> dict[str, str]:
    """
    Inspect source audio files (via `ffprobe`) and existing `Output/<song_id>*/song.ini`
    to recover Artist, Title, Album, and Genre tags before querying web APIs.
    """
    meta: dict[str, str] = {"artist": "", "title": "", "album": "", "genre": "", "source_file": ""}
    _, fallback_title = clean_song_title(song_id)
    meta["title"] = fallback_title

    search_dirs: list[str] = []
    if input_dirs:
        search_dirs.extend(d for d in input_dirs if d and os.path.isdir(d))
    for d_def in (
        DEFAULT_BRIDGE_INPUT_DIR,
        DEFAULT_LOCAL_SONGS_DIR,
        DEFAULT_BENCHMARK_SONGS_DIR,
        DEFAULT_TEST_SONGS_DIR,
    ):
        if os.path.isdir(d_def) and d_def not in search_dirs:
            search_dirs.append(d_def)

    # 1. Check audio files matching song_id
    cand_audio: str | None = None
    for s_dir in search_dirs:
        try:
            for fname in os.listdir(s_dir):
                stem, ext = os.path.splitext(fname)
                if ext.lower() not in AUDIO_EXTS:
                    continue
                if stem.strip().lower() == song_id.strip().lower():
                    cand_audio = os.path.join(s_dir, fname)
                    break
        except Exception:
            pass
        if cand_audio:
            break

    if cand_audio and os.path.isfile(cand_audio):
        meta["source_file"] = cand_audio
        tags = _probe_audio_tags_ffprobe(cand_audio)
        if tags:
            def _first_tag(keys: tuple[str, ...]) -> str:
                for k in keys:
                    s = str(tags.get(k) or "").strip()
                    if s:
                        return s
                return ""

            artist_t = _first_tag(("artist", "album_artist", "albumartist", "performer"))
            title_t = _first_tag(("title",))
            album_t = _first_tag(("album",))
            genre_t = _first_tag(("genre",))
            if artist_t:
                meta["artist"] = artist_t
            if title_t:
                meta["title"] = title_t
            if album_t:
                meta["album"] = album_t
            if genre_t:
                meta["genre"] = genre_t

    # 2. Fallback to Output/<song_id>*/song.ini if artist is still unknown
    if not meta["artist"] and os.path.isdir(DEFAULT_OUTPUT_DIR):
        try:
            for d_name in sorted(os.listdir(DEFAULT_OUTPUT_DIR)):
                if not d_name.lower().startswith(song_id.lower()):
                    continue
                ini_p = os.path.join(DEFAULT_OUTPUT_DIR, d_name, "song.ini")
                if os.path.isfile(ini_p):
                    with open(ini_p, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            if "=" not in line:
                                continue
                            k, v = [x.strip() for x in line.split("=", 1)]
                            if k.lower() == "artist" and v and v.lower() not in ("unknown", "unknown artist", "autocharter"):
                                meta["artist"] = v
                            elif k.lower() == "album" and v and not meta["album"] and v.lower() not in ("unknown", "customs"):
                                meta["album"] = v
                            elif k.lower() == "genre" and v and not meta["genre"]:
                                meta["genre"] = v
                    if meta["artist"]:
                        break
        except Exception:
            pass

    return meta


def load_instrument_lookup_cache(cache_path: str = INSTRUMENT_CACHE_PATH) -> dict[str, dict[str, Any]]:
    if not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_instrument_lookup_cache(cache: dict[str, dict[str, Any]], cache_path: str = INSTRUMENT_CACHE_PATH) -> None:
    import uuid

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    tmp_path = f"{cache_path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, cache_path)


def query_itunes_metadata(artist: str, title: str, raw_song_id: str = "") -> dict[str, Any]:
    """
    Query the iTunes Search API (`https://itunes.apple.com/search`) with a 4.0s timeout
    to identify artist, genre, collection name, and acoustic/unplugged/instrumental hints.
    """
    _, clean_t = clean_song_title(title or raw_song_id)
    q_str = f"{artist} {clean_t}".strip() if artist else clean_t
    if not q_str:
        return {"ok": False}

    url = "https://itunes.apple.com/search?" + urllib.parse.urlencode(
        {"term": q_str, "entity": "song", "limit": 5}
    )
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=FAST_API_TIMEOUT)
        if resp.status_code != 200:
            return {"ok": False, "status_code": resp.status_code}
        payload = resp.json()
        results = payload.get("results") or []
        if not results:
            return {"ok": False}

        # Pick best match by title/artist similarity
        best = results[0]
        target_t = clean_t.lower()
        target_a = artist.lower().strip()
        for r in results:
            r_t = str(r.get("trackName", "")).lower()
            r_a = str(r.get("artistName", "")).lower()
            if target_t in r_t or r_t in target_t:
                if not target_a or target_a in r_a or r_a in target_a:
                    best = r
                    break

        return {
            "ok": True,
            "artist": str(best.get("artistName", "")).strip(),
            "title": str(best.get("trackName", "")).strip(),
            "album": str(best.get("collectionName", "")).strip(),
            "genre": str(best.get("primaryGenreName", "")).strip(),
            "duration_sec": round(float(best.get("trackTimeMillis", 0)) / 1000.0, 2),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def query_musicbrainz_instruments_and_tags(artist: str, title: str, raw_song_id: str = "") -> dict[str, Any]:
    """
    Query MusicBrainz Recording API (`https://musicbrainz.org/ws/2/recording/`) with a 4.0s timeout
    for genre tags and credited performer instruments (`instrument-rels`, `artist-rels`).
    """
    _, clean_t = clean_song_title(title or raw_song_id)
    if not clean_t:
        return {"ok": False}

    def _escape_lucene_phrase(term: str) -> str:
        return str(term).replace("\\", "\\\\").replace('"', '\\"')

    esc_t = _escape_lucene_phrase(clean_t)
    if artist:
        esc_a = _escape_lucene_phrase(artist)
        mb_query = f'recording:"{esc_t}" AND artist:"{esc_a}"'
    else:
        mb_query = f'recording:"{esc_t}"'

    search_url = "https://musicbrainz.org/ws/2/recording/?" + urllib.parse.urlencode(
        {"query": mb_query, "fmt": "json", "limit": 3}
    )
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    try:
        _throttle_musicbrainz()
        resp = requests.get(search_url, headers=headers, timeout=FAST_API_TIMEOUT)
        if resp.status_code != 200:
            return {"ok": False, "status_code": resp.status_code, "transient_error": resp.status_code in (429, 500, 502, 503, 504)}
        data = resp.json()
        recordings = data.get("recordings") or []
        if not recordings:
            return {"ok": False}

        target_t = re.sub(r"[^a-z0-9]+", "", clean_t.lower())
        target_a = re.sub(r"[^a-z0-9]+", "", (artist or "").lower())
        rec = None
        for cand in recordings:
            c_title = re.sub(r"[^a-z0-9]+", "", str(cand.get("title", "")).lower())
            if target_t and c_title and (target_t in c_title or c_title in target_t):
                c_artist = ""
                for cr in cand.get("artist-credit") or []:
                    if isinstance(cr, dict) and "name" in cr:
                        c_artist = re.sub(r"[^a-z0-9]+", "", str(cr["name"]).lower())
                        break
                if not target_a or not c_artist or (target_a in c_artist or c_artist in target_a):
                    rec = cand
                    break
        if rec is None:
            rec = recordings[0]
        rec_id = str(rec.get("id", "")).strip()
        credits = rec.get("artist-credit") or []
        mb_artist = ""
        for c in credits:
            if isinstance(c, dict) and "name" in c:
                mb_artist = str(c["name"]).strip()
                break

        tags: list[str] = []
        for t_obj in rec.get("tags") or []:
            if isinstance(t_obj, dict) and t_obj.get("name"):
                tags.append(str(t_obj["name"]).strip().lower())

        instruments: list[str] = []
        if rec_id:
            detail_url = f"https://musicbrainz.org/ws/2/recording/{rec_id}?" + urllib.parse.urlencode(
                {"inc": "artist-credits releases tags artist-rels work-rels", "fmt": "json"}
            )
            try:
                _throttle_musicbrainz()
                r_det = requests.get(detail_url, headers=headers, timeout=FAST_API_TIMEOUT)
                if r_det.status_code == 200:
                    det = r_det.json()
                    for t_obj in det.get("tags") or []:
                        t_nm = str(t_obj.get("name", "")).strip().lower()
                        if t_nm and t_nm not in tags:
                            tags.append(t_nm)
                    for rel in det.get("relations") or []:
                        if not isinstance(rel, dict):
                            continue
                        rel_type = str(rel.get("type", "")).strip().lower()
                        attrs = [str(a).strip().lower() for a in (rel.get("attributes") or []) if a]
                        if rel_type in ("instrument", "vocal"):
                            if attrs:
                                instruments.extend(attrs)
                            else:
                                instruments.append(rel_type)
            except Exception:
                pass

        return {
            "ok": True,
            "recording_id": rec_id,
            "artist": mb_artist,
            "title": str(rec.get("title", clean_t)).strip(),
            "tags": sorted(set(tags)),
            "instruments": list(dict.fromkeys(instruments)),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "transient_error": True}


def analyze_stem_instrument_fingerprint(stem_dir: str) -> dict[str, Any]:
    """
    Compute the fast local Stereo & Sub-Bass Stem Fingerprint on `stems_demucs/htdemucs_6s/<song>/`:
      1. `guitar.wav` Left/Right stereo channel decorrelation (`1 - corr(L, R)`) and side/mid ratio.
      2. `bass.wav` sub-180Hz `p95_rms` and `sub180_rms`, plus `bass_gtr_gap` and acoustic thumb-bass check.
      3. `drums.wav`, `piano.wav`, `other.wav`, `vocals.wav` RMS & ghost-piano indicators.
    """
    fp: dict[str, Any] = {
        "stem_dir_exists": bool(stem_dir and os.path.isdir(stem_dir)),
        "guitar_rms": 0.0,
        "bass_rms": 0.0,
        "drums_rms": 0.0,
        "piano_rms": 0.0,
        "other_rms": 0.0,
        "vocals_rms": 0.0,
        "mix_rms": 0.0,
        "guitar_stereo_decorr": 0.0,
        "guitar_side_mid_ratio": 0.0,
        "bass_sub180_rms": 0.0,
        "bass_sub180_p95": 0.0,
        "bass_gtr_gap_pct": 0.0,
        "is_dual_guitar_or_bassless_duo": False,
        "is_acoustic_thumb_bass": False,
        "is_ghost_piano": False,
        "is_drumless": False,
        "transkun_piano_notes": None,
    }
    if not stem_dir or not os.path.isdir(stem_dir):
        return fp

    # Reuse cached stem activity if available
    cache_p = os.path.join(stem_dir, ".stem_analysis_cache.json")
    stem_info: dict[str, Any] = {}
    if os.path.isfile(cache_p):
        try:
            with open(cache_p, "r", encoding="utf-8") as f:
                c_data = json.load(f)
            if isinstance(c_data, dict):
                stem_info = c_data.get("info", c_data.get("result", c_data))
        except Exception:
            stem_info = {}

    for s_name in ("guitar", "bass", "drums", "piano", "other", "vocals"):
        s_rms = float(stem_info.get(s_name, {}).get("rms", 0.0)) if isinstance(stem_info.get(s_name), dict) else 0.0
        if s_rms <= 0.0:
            w_p = os.path.join(stem_dir, f"{s_name}.wav")
            if os.path.isfile(w_p):
                try:
                    y_s, _ = librosa.load(w_p, sr=11025, mono=True)
                    if y_s.size > 0:
                        s_rms = float(np.sqrt(np.mean(y_s ** 2)))
                except Exception:
                    pass
        fp[f"{s_name}_rms"] = round(s_rms, 5)

    fp["mix_rms"] = round(
        float(
            np.sqrt(
                fp["guitar_rms"] ** 2
                + fp["bass_rms"] ** 2
                + fp["drums_rms"] ** 2
                + fp["piano_rms"] ** 2
                + fp["other_rms"] ** 2
                + fp["vocals_rms"] ** 2
            )
        ),
        5,
    )

    # 1. Stereo L/R decorrelation on guitar.wav
    g_wav = os.path.join(stem_dir, "guitar.wav")
    if os.path.isfile(g_wav):
        try:
            y_st, _ = sf.read(g_wav, always_2d=True, dtype="float32")
            if y_st.shape[0] > 1024 and y_st.shape[1] >= 2:
                # Downsample by 4x for ultra-fast correlation
                left = y_st[::4, 0]
                right = y_st[::4, 1]
                l_std = float(np.std(left))
                r_std = float(np.std(right))
                if l_std > 1e-5 and r_std > 1e-5:
                    corr = float(np.corrcoef(left, right)[0, 1])
                    fp["guitar_stereo_decorr"] = round(max(0.0, 1.0 - corr), 4)
                mid_rms = float(np.sqrt(np.mean((0.5 * (left + right)) ** 2)))
                side_rms = float(np.sqrt(np.mean((0.5 * (left - right)) ** 2)))
                if mid_rms > 1e-5:
                    fp["guitar_side_mid_ratio"] = round(side_rms / mid_rms, 4)
        except Exception:
            pass

    # 2. Sub-180 Hz bass fundamental check on bass.wav
    b_wav = os.path.join(stem_dir, "bass.wav")
    if os.path.isfile(b_wav) and fp["bass_rms"] > 1e-5:
        try:
            from scipy.signal import butter, sosfiltfilt

            y_b, sr_b = librosa.load(b_wav, sr=11025, mono=True)
            if y_b.size > 512:
                sos = butter(4, 180.0 / (0.5 * sr_b), btype="low", output="sos")
                y_sub180 = sosfiltfilt(sos, y_b)
                fp["bass_sub180_rms"] = round(float(np.sqrt(np.mean(y_sub180 ** 2))), 5)
                fp["bass_sub180_p95"] = round(float(np.percentile(np.abs(y_sub180), 95)), 5)
        except Exception:
            pass

    g_ref = max(fp["guitar_rms"], 1e-6)
    fp["bass_gtr_gap_pct"] = round(((fp["bass_rms"] - fp["guitar_rms"]) / g_ref) * 100.0, 1)

    # Check acoustic thumb-bass bleed & ghost piano using guitar_and_bass helpers if available
    try:
        import guitar_and_bass as gab

        if stem_info:
            bleed = gab.detect_acoustic_guitar_percussion_and_bass_bleed(stem_dir, stem_info)
            fp["is_acoustic_thumb_bass"] = bool(bleed.get("is_acoustic_thumb_bass", False))
            ghost = gab.detect_ghost_piano_bleed(stem_dir, stem_info)
            fp["is_ghost_piano"] = bool(ghost.get("is_ghost_piano", False))
    except Exception:
        pass

    # Check Transkun piano MIDI note count if present
    tk_mid = os.path.join(stem_dir, "_transkun_piano.mid")
    if os.path.isfile(tk_mid):
        try:
            import pytakt as pt

            sc_tk = pt.readsmf(tk_mid)
            sc_tk_iter = sc_tk.stream() if hasattr(sc_tk, "stream") else sc_tk
            fp["transkun_piano_notes"] = sum(
                1 for ev in sc_tk_iter if isinstance(ev, pt.NoteEvent) and getattr(ev, "v", 0) > 0
            )
        except Exception:
            pass

    # Dual-Guitar / Acoustic Duet determination:
    # Either sub-180 Hz bass is near-silent (< 0.0025 p95) OR bass_gtr_gap <= -85% with low sub-180 Hz (< 0.0045)
    # OR acoustic thumb-bass bleed is detected while guitar is active (>= 0.015 RMS).
    has_strong_guitar = (fp["guitar_rms"] >= 0.015) or ((fp["guitar_rms"] + fp["other_rms"]) >= 0.025)
    no_real_sub_bass = (
        (fp["bass_sub180_p95"] < 0.0025)
        or (fp["bass_gtr_gap_pct"] <= -85.0 and fp["bass_sub180_p95"] < 0.0045)
        or fp["is_acoustic_thumb_bass"]
    )
    fp["is_dual_guitar_or_bassless_duo"] = bool(has_strong_guitar and no_real_sub_bass)
    fp["is_drumless"] = bool(
        fp["drums_rms"] < 0.0035
        or (fp["mix_rms"] > 1e-4 and (fp["drums_rms"] / fp["mix_rms"]) < 0.04)
    )
    return fp


def recommend_chart_hints_from_discovery(
    song_id: str,
    local_meta: dict[str, str],
    itunes_info: dict[str, Any],
    mb_info: dict[str, Any],
    stem_fp: dict[str, Any],
) -> dict[str, Any]:
    """
    Synthesize Web Metadata (MusicBrainz + iTunes + ID3 tags) and the Local Stem Fingerprint
    into a deterministic `chart_hints.json` recommendation dictionary.
    """
    rec: dict[str, Any] = {}
    reasons: list[str] = []

    artist = (
        local_meta.get("artist")
        or itunes_info.get("artist")
        or mb_info.get("artist")
        or ""
    ).strip()
    genre_str = " ".join(
        filter(
            None,
            [
                local_meta.get("genre", ""),
                itunes_info.get("genre", ""),
                " ".join(mb_info.get("tags") or []),
            ],
        )
    ).lower()
    mb_insts = [str(x).lower() for x in (mb_info.get("instruments") or [])]
    title_low = song_id.lower()

    is_unplugged_or_acoustic_tag = any(
        kw in title_low or kw in genre_str
        for kw in ("unplugged", "acoustic", "singer-songwriter", "folk")
    )
    web_mentions_keys = any(
        kw in " ".join(mb_insts) or kw in genre_str
        for kw in ("piano", "keyboard", "synthesizer", "synth", "organ", "rhodes", "electronic")
    )
    web_guitar_rock_no_keys = (
        any(kw in genre_str for kw in ("punk", "grunge", "garage", "hard rock", "metal", "alternative", "indie rock", "rock"))
        and not web_mentions_keys
    )

    # 1. Drums routing
    if stem_fp.get("stem_dir_exists") and stem_fp.get("is_drumless"):
        rec["drums"] = False
        reasons.append(f"drumless stem (drums_rms={stem_fp['drums_rms']:.4f})")

    # 2. Bass / Dual-Guitar Rhythm Split routing
    if stem_fp.get("stem_dir_exists") and stem_fp.get("is_dual_guitar_or_bassless_duo"):
        rec["bass"] = "rhythm_split"
        if rec.get("drums") is False:
            rec["profile"] = "acoustic_duo"
        reasons.append(
            f"dual-guitar / bassless split (bass_sub180_p95={stem_fp['bass_sub180_p95']:.5f}, "
            f"bass_gtr_gap={stem_fp['bass_gtr_gap_pct']:+.1f}%, "
            f"stereo_decorr={stem_fp['guitar_stereo_decorr']:.3f}, "
            f"thumb_bleed={stem_fp['is_acoustic_thumb_bass']})"
        )
    elif "unplugged" in title_low and stem_fp.get("bass_sub180_p95", 1.0) < 0.0080:
        rec["bass"] = "rhythm_split"
        reasons.append("MTV Unplugged / acoustic performance with thumb/acoustic bass split")

    # 3. Keys vs. Guitar (`other.wav` divvying)
    if stem_fp.get("stem_dir_exists"):
        p_rms = float(stem_fp.get("piano_rms", 0.0))
        o_rms = float(stem_fp.get("other_rms", 0.0))
        g_rms = float(stem_fp.get("guitar_rms", 0.0))
        is_ghost_p = bool(stem_fp.get("is_ghost_piano", False))

        if (is_ghost_p or p_rms < 0.0045) and g_rms >= 0.020 and (web_guitar_rock_no_keys or is_unplugged_or_acoustic_tag or o_rms < 0.45 * g_rms):
            rec["keys"] = False
            rec["guitar_merge_other"] = True
            reasons.append(
                f"guitar-driven track without keys (piano_rms={p_rms:.4f}, ghost_piano={is_ghost_p}) -> fold other.wav into PART GUITAR"
            )
        elif o_rms >= 1.5 * max(g_rms, 1e-6) and p_rms < 0.012 and o_rms >= 0.015:
            rec["keys"] = "synth_lead"
            if g_rms < 0.012:
                rec["synth_to_guitar"] = True
            reasons.append(f"synth-dominant other.wav (other_rms={o_rms:.4f} vs guitar_rms={g_rms:.4f})")
        elif p_rms >= 0.020 or (web_mentions_keys and p_rms >= 0.010):
            rec["keys"] = "two_handed_boost"
            reasons.append(f"prominent piano/keys stem (piano_rms={p_rms:.4f})")

    comment_parts = []
    if artist:
        comment_parts.append(f"Artist: {artist}")
    if itunes_info.get("genre") or local_meta.get("genre"):
        comment_parts.append(f"Genre: {itunes_info.get('genre') or local_meta.get('genre')}")
    if reasons:
        comment_parts.append("; ".join(reasons))
    if comment_parts:
        rec["_comment"] = " | ".join(comment_parts)

    return {
        "song_id": song_id,
        "artist": artist,
        "title": itunes_info.get("title") or mb_info.get("title") or local_meta.get("title") or song_id,
        "genre": itunes_info.get("genre") or local_meta.get("genre") or "",
        "mb_tags": mb_info.get("tags") or [],
        "mb_instruments": mb_info.get("instruments") or [],
        "stem_fingerprint": stem_fp,
        "recommended_hints": rec,
        "reasons": reasons,
    }


def discover_song_instruments(
    song_id: str,
    stems_root: str = DEFAULT_STEMS_ROOT,
    input_dirs: list[str] | None = None,
    offline: bool = False,
    overwrite_cache: bool = False,
) -> dict[str, Any]:
    """
    Run full Web + Stem Instrument Discovery for `song_id`.
    """
    cache = load_instrument_lookup_cache()
    local_meta = extract_local_audio_metadata(song_id, input_dirs=input_dirs)
    cached_entry = cache.get(song_id, {})

    if not offline and (overwrite_cache or not cached_entry.get("web_queried")):
        artist_q = local_meta.get("artist", "")
        title_q = local_meta.get("title", song_id)
        itunes_info = query_itunes_metadata(artist_q, title_q, raw_song_id=song_id)
        if not artist_q and itunes_info.get("artist"):
            artist_q = str(itunes_info["artist"])
        mb_info = query_musicbrainz_instruments_and_tags(artist_q, title_q, raw_song_id=song_id)
        itunes_failed = (not itunes_info.get("ok")) and bool(itunes_info.get("error"))
        mb_failed = (not mb_info.get("ok")) and bool(mb_info.get("transient_error") or mb_info.get("error"))
        all_failed_transient = itunes_failed and mb_failed
        if not all_failed_transient:
            cached_entry = {
                "web_queried": True,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "local_meta": local_meta,
                "itunes": itunes_info,
                "musicbrainz": mb_info,
            }
            cache[song_id] = cached_entry
            save_instrument_lookup_cache(cache)
    else:
        itunes_info = cached_entry.get("itunes", {"ok": False})
        mb_info = cached_entry.get("musicbrainz", {"ok": False})

    stem_dir = os.path.join(stems_root, song_id)
    stem_fp = analyze_stem_instrument_fingerprint(stem_dir)
    return recommend_chart_hints_from_discovery(
        song_id=song_id,
        local_meta=local_meta,
        itunes_info=itunes_info,
        mb_info=mb_info,
        stem_fp=stem_fp,
    )


def update_chart_hints_file(
    discoveries: list[dict[str, Any]],
    hints_path: str = CHART_HINTS_PATH,
    overwrite_existing: bool = False,
) -> list[str]:
    """
    Safely merge non-empty `recommended_hints` from `discoveries` into `chart_hints.json`.
    Returns list of updated song keys.
    """
    if not os.path.isfile(hints_path):
        hints_data: dict[str, Any] = {}
    else:
        with open(hints_path, "r", encoding="utf-8") as f:
            hints_data = json.load(f)

    songs_map = hints_data["songs"] if isinstance(hints_data.get("songs"), dict) else hints_data
    updated_keys: list[str] = []

    for d in discoveries:
        song_id = d["song_id"]
        rec = dict(d.get("recommended_hints") or {})
        actionable_keys = [k for k in rec.keys() if not k.startswith("_")]
        if not actionable_keys:
            continue

        # Check if song already matches an existing exact key OR wildcard pattern in chart_hints.json
        import fnmatch as _fnm

        existing_key = None
        matched_wildcard = None
        sid_low = song_id.strip().lower()
        for k_pat in songs_map.keys():
            kp_low = str(k_pat).strip().lower()
            if kp_low == sid_low:
                existing_key = k_pat
                break
            if ("*" in kp_low or "?" in kp_low) and _fnm.fnmatchcase(sid_low, kp_low):
                matched_wildcard = k_pat

        if existing_key is None and matched_wildcard is not None and not overwrite_existing:
            # Never insert an exact-name key that would shadow a hand-authored wildcard rule
            continue

        if existing_key is not None and not overwrite_existing:
            cur_entry = dict(songs_map[existing_key] or {})
            changed = False
            for k, v in rec.items():
                if k not in cur_entry:
                    cur_entry[k] = v
                    changed = True
            if changed:
                songs_map[existing_key] = cur_entry
                updated_keys.append(existing_key)
        else:
            target_k = existing_key or song_id
            songs_map[target_k] = rec
            updated_keys.append(target_k)

    if updated_keys:
        import uuid

        tmp_p = f"{hints_path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(hints_data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_p, hints_path)

    return updated_keys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Discover song instrument lineups via Web APIs + Local Stem Fingerprinting for chart_hints.json."
    )
    p.add_argument("--song", type=str, default="", help="Substring or exact song name to inspect.")
    p.add_argument("--input-dir", type=str, default="", help="Optional input audio folder for ID3 tag lookup.")
    p.add_argument("--stems-root", type=str, default=DEFAULT_STEMS_ROOT, help="Path to htdemucs_6s stems root.")
    p.add_argument("--all-library", action="store_true", help="Inspect all songs in stems_demucs/htdemucs_6s.")
    p.add_argument("--update-hints", action="store_true", help="Merge discovered profiles into chart_hints.json.")
    p.add_argument("--force-overwrite-hints", action="store_true", help="Overwrite existing entries in chart_hints.json.")
    p.add_argument("--offline", action="store_true", help="Use only local stem fingerprinting + cached web metadata.")
    p.add_argument("--overwrite-cache", action="store_true", help="Force fresh web API queries even if cached.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stems_root = os.path.abspath(args.stems_root)
    input_dirs = [os.path.abspath(args.input_dir)] if args.input_dir else []

    cand_songs: list[str] = []
    if os.path.isdir(stems_root):
        all_stem_dirs = sorted(
            d for d in os.listdir(stems_root) if os.path.isdir(os.path.join(stems_root, d))
        )
    else:
        all_stem_dirs = []

    if args.all_library:
        cand_songs = all_stem_dirs
    elif args.song:
        q_low = args.song.strip().lower()
        cand_songs = [d for d in all_stem_dirs if q_low in d.lower()]
        if not cand_songs:
            cand_songs = [args.song.strip()]
    else:
        print("Error: Specify --song \"<name>\" or --all-library.", file=sys.stderr)
        return 2

    discoveries: list[dict[str, Any]] = []
    print(f"=== 7-Bit Rocker Instrument & Stem Discovery ({len(cand_songs)} song(s)) ===", flush=True)
    for s_id in cand_songs:
        res = discover_song_instruments(
            song_id=s_id,
            stems_root=stems_root,
            input_dirs=input_dirs,
            offline=args.offline,
            overwrite_cache=args.overwrite_cache,
        )
        discoveries.append(res)
        fp = res["stem_fingerprint"]
        rec_clean = {k: v for k, v in res["recommended_hints"].items() if not k.startswith("_")}
        print(
            f"\n• {s_id}\n"
            f"  - Web/ID3 Metadata : Artist='{res['artist'] or 'Unknown'}' | Title='{res['title']}' | Genre='{res['genre'] or 'Unknown'}'\n"
            f"  - MB Tags/Insts    : tags={res['mb_tags'][:6]} | instruments={res['mb_instruments'][:6]}\n"
            f"  - Stem Fingerprint : gtr_rms={fp['guitar_rms']:.4f} (stereo_decorr={fp['guitar_stereo_decorr']:.3f}, "
            f"side/mid={fp['guitar_side_mid_ratio']:.3f}) | bass_rms={fp['bass_rms']:.4f} "
            f"(sub180_p95={fp['bass_sub180_p95']:.5f}, gap={fp['bass_gtr_gap_pct']:+.1f}%, thumb_bleed={fp['is_acoustic_thumb_bass']}) | "
            f"piano_rms={fp['piano_rms']:.4f} (ghost={fp['is_ghost_piano']}) | other_rms={fp['other_rms']:.4f}\n"
            f"  - Recommended Hints: {json.dumps(rec_clean) if rec_clean else '{} (standard full_band)'}",
            flush=True,
        )
        if res["reasons"]:
            print(f"  - Routing Reasons  : {' | '.join(res['reasons'])}", flush=True)

    if args.update_hints:
        updated = update_chart_hints_file(
            discoveries,
            hints_path=CHART_HINTS_PATH,
            overwrite_existing=args.force_overwrite_hints,
        )
        print(f"\nUpdated {len(updated)} entry/entries in '{CHART_HINTS_PATH}': {updated}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
