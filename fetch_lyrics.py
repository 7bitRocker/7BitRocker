"""
LRCLIB Synced (.lrc) & Plain (.txt) Lyric Fetcher for AutoCharter Stage 5
-------------------------------------------------------------------------
Queries https://lrclib.net/api/search for synced LRC timestamps (Tier 1) or
plain lyrics (Tier 2) and saves sidecar lyric files alongside the song audio
in `Test Songs/` and inside `stems_demucs/htdemucs_6s/<song_id>/`.
"""

import os
import re
import json
import math
import argparse
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional, Dict, Any, List

from charting_rules_and_profiles import PIPELINE_VERSION
from package_song import extract_audio_metadata
from vocals_and_harmonies import discover_lyrics_file_or_tags

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_SONGS_DIR = os.path.join(ROOT_DIR, "Test Songs")
BENCHMARK_SONGS_DIR = os.path.join(ROOT_DIR, "Benchmark Songs")

LRCLIB_GET_URL = "https://lrclib.net/api/get"
LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
USER_AGENT = f"AutoCharter-7BitRocker/{PIPELINE_VERSION.lstrip('v')} (https://github.com/aeburger30/7BitRocker)"

INSTRUMENTAL_BENCHMARK_SKIP = {
    "05 - fresh snow",
    "fresh snow",
    "01 - great fairy fountain",
    "great fairy fountain",
    "korokrocklegendofzelda",
    "urbosasfury",
    "goron strength",
}


def _strip_parenthetical_suffixes(title: str) -> str:
    """Strip '(Single Edit)', '(Single Version)', '(From ...)', '[Cover]', etc. for fallback LRCLIB queries."""
    if not title:
        return ""
    cleaned = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", "", title).strip()
    # Strip leading track numbers ('01 - ', '05. ', '2) ', or zero-padded '02 ') without mangling titles like '21 Guns' or '3 AM'
    cleaned = re.sub(r"^(?:\d{1,3}\s*[-._)]+\s*|0\d\s+)", "", cleaned).strip()
    return cleaned or title.strip()


def _tokens_match(query_str: str, candidate_str: str) -> bool:
    """Verify normalized substring containment or >= 50% alphanumeric token overlap."""
    q_clean = _strip_parenthetical_suffixes(query_str or "").lower().strip()
    c_clean = _strip_parenthetical_suffixes(candidate_str or "").lower().strip()
    if not q_clean or not c_clean:
        return False
    if q_clean in c_clean or c_clean in q_clean:
        return True
    q_tokens = set(re.findall(r"[a-z0-9]+", q_clean))
    c_tokens = set(re.findall(r"[a-z0-9]+", c_clean))
    if not q_tokens or not c_tokens:
        return False
    req_overlap = max(1, int(math.ceil(0.5 * len(q_tokens))))
    return len(q_tokens & c_tokens) >= req_overlap


BRIDGE_STEMS_ROOT = os.path.join(
    os.environ.get("AUTOCHARTER_BRIDGE_ROOT", "").strip() or r"G:\My Drive\AutoCharter_Bridge",
    "stems_demucs",
    "htdemucs_6s",
)


def _is_gateway_outage_error(exc: BaseException) -> bool:
    """Return True when LRCLIB returns HTTP 502/503/504 or times out so callers fast-fail immediately."""
    if isinstance(exc, urllib.error.HTTPError) and int(getattr(exc, "code", 0)) in (502, 503, 504):
        return True
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), TimeoutError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("http error 502", "http error 503", "http error 504", "timed out"))


def _http_get_json(url: str, retries: int = 1, timeout: float = 4.0) -> Any:
    """Perform GET request with fast fail on HTTP 502/503/504 or 4.0s timeout (`max_retries = 1`)."""
    max_attempts = max(1, int(retries))
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            if _is_gateway_outage_error(exc) or (attempt + 1 >= max_attempts):
                raise exc
            time.sleep(0.5)
    return None


def query_lrclib(
    artist: str,
    track: str,
    album: str = "",
    duration_sec: Optional[float] = None,
    status_out: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Query LRCLIB `/api/get` and `/api/search` (with parenthetical-stripped fallback) and fast-fail on HTTP 502/503/504."""
    track_variants = [track.strip()]
    stripped_track = _strip_parenthetical_suffixes(track)
    if stripped_track and stripped_track.lower() != track.strip().lower():
        track_variants.append(stripped_track)

    artist_low = (artist or "").strip().lower()
    require_artist = bool(artist_low and artist_low != "unknown artist")
    had_network_error = False
    had_search_response = False

    def _is_non_404_error(exc: BaseException) -> bool:
        if isinstance(exc, urllib.error.HTTPError) and int(getattr(exc, "code", 0)) == 404:
            return False
        return True

    # 1. Try exact /api/get first across track variants (validated by _tokens_match)
    for t_var in track_variants:
        get_params = {"artist_name": artist, "track_name": t_var}
        if album and album.lower() != "unknown album":
            get_params["album_name"] = album
        try:
            exact = _http_get_json(f"{LRCLIB_GET_URL}?{urllib.parse.urlencode(get_params)}", retries=1, timeout=4.0)
            if isinstance(exact, dict) and (exact.get("syncedLyrics") or exact.get("plainLyrics")):
                ex_track = str(exact.get("trackName") or exact.get("name") or "").strip()
                ex_artist = str(exact.get("artistName") or "").strip()
                if ex_track and not _tokens_match(track, ex_track):
                    continue
                if require_artist and ex_artist and not _tokens_match(artist, ex_artist):
                    continue
                if status_out is not None:
                    status_out["network_error"] = False
                return exact
        except Exception as exc:
            if _is_non_404_error(exc):
                had_network_error = True
            if _is_gateway_outage_error(exc):
                print(f"  [LRCLIB] Fast-fail gateway outage ({exc}) for '{artist} - {t_var}'.", flush=True)
                if status_out is not None:
                    status_out["network_error"] = True
                return None

    # 2. Try /api/search across track variants
    data = None
    for t_var in track_variants:
        params = {"artist_name": artist, "track_name": t_var}
        url = f"{LRCLIB_SEARCH_URL}?{urllib.parse.urlencode(params)}"
        try:
            res = _http_get_json(url, retries=1, timeout=4.0)
            if isinstance(res, list):
                had_search_response = True
            if isinstance(res, list) and res:
                data = res
                break
        except Exception as exc:
            if _is_non_404_error(exc):
                had_network_error = True
            print(f"  [LRCLIB] Search request failed for '{artist} - {t_var}': {exc}", flush=True)
            if _is_gateway_outage_error(exc):
                if status_out is not None:
                    status_out["network_error"] = True
                return None

        q_str = f"{artist} {t_var}".strip() if artist and artist.lower() != "unknown artist" else t_var
        q_url = f"{LRCLIB_SEARCH_URL}?{urllib.parse.urlencode({'q': q_str})}"
        try:
            res = _http_get_json(q_url, retries=1, timeout=4.0)
            if isinstance(res, list):
                had_search_response = True
            if isinstance(res, list) and res:
                data = res
                break
        except Exception as exc:
            if _is_non_404_error(exc):
                had_network_error = True
            if _is_gateway_outage_error(exc):
                print(f"  [LRCLIB] Fast-fail gateway outage ({exc}) for '{q_str}'.", flush=True)
                if status_out is not None:
                    status_out["network_error"] = True
                return None

    if (not isinstance(data, list) or not data) and stripped_track:
        q_url = f"{LRCLIB_SEARCH_URL}?{urllib.parse.urlencode({'q': stripped_track})}"
        try:
            data = _http_get_json(q_url, retries=1, timeout=4.0)
            if isinstance(data, list):
                had_search_response = True
        except Exception as exc:
            if _is_non_404_error(exc):
                had_network_error = True
            if status_out is not None:
                status_out["network_error"] = bool(had_network_error and not had_search_response)
            return None

    if not isinstance(data, list) or not data:
        if status_out is not None:
            status_out["network_error"] = bool(had_network_error and not had_search_response)
        return None
    if status_out is not None:
        status_out["network_error"] = False

    album_low = (album or "").strip().lower()
    synced_cands: List[tuple[tuple[int, float, int], Dict[str, Any]]] = []
    plain_cands: List[tuple[tuple[int, float, int], Dict[str, Any]]] = []

    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        item_track = str(item.get("trackName") or "").strip()
        item_album = str(item.get("albumName") or "").strip().lower()
        item_artist = str(item.get("artistName") or "").strip()
        if not _tokens_match(track, item_track):
            continue
        if require_artist and not _tokens_match(artist, item_artist):
            continue
        has_synced = bool((item.get("syncedLyrics") or "").strip())
        has_plain = bool((item.get("plainLyrics") or "").strip())
        if not (has_synced or has_plain):
            continue

        album_penalty = 0 if (album_low and album_low in item_album) else 1
        dur_penalty = 9999.0
        if duration_sec is not None and duration_sec > 0.0:
            raw_d = item.get("duration")
            try:
                if raw_d is not None and float(raw_d) > 0.0:
                    dur_penalty = abs(float(duration_sec) - float(raw_d))
            except (TypeError, ValueError):
                dur_penalty = 9999.0
        else:
            dur_penalty = 0.0

        # Prioritize closest duration match when known (<= 3s beats > 3s), then album match, then exact duration diff
        dur_bucket = 0 if dur_penalty <= 3.0 else 1
        rank_key = (dur_bucket, float(album_penalty) * 2.0 + dur_penalty, idx)
        if has_synced:
            synced_cands.append((rank_key, item))
        elif has_plain:
            plain_cands.append((rank_key, item))

    if synced_cands:
        synced_cands.sort(key=lambda pair: pair[0])
        return synced_cands[0][1]
    if plain_cands:
        plain_cands.sort(key=lambda pair: pair[0])
        return plain_cands[0][1]
    return None


ARRANGEMENT_MODIFIERS = ("piano", "unplugged", "acoustic", "live", "demo", "remastered")
STRICT_VERSION_MODIFIERS = ("piano", "unplugged", "acoustic", "live")


def get_unpadded_track_duration_sec(song_entry: dict) -> Optional[float]:
    """Measure the unpadded source track duration in seconds for LRCLIB version-guard validation."""
    audio_path = song_entry.get("audio_path")
    if audio_path and os.path.isfile(audio_path):
        try:
            import soundfile as sf

            info = sf.info(audio_path)
            if info.duration and float(info.duration) > 1.0:
                return float(info.duration)
        except Exception:
            pass
        try:
            import shutil
            import subprocess
            import sys

            ffprobe_exe = shutil.which("ffprobe")
            if not ffprobe_exe:
                py_dir = os.path.dirname(os.path.abspath(sys.executable))
                home_dir = os.path.expanduser("~")
                exe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
                for cand in (
                    os.path.join(py_dir, "Library", "bin", exe_name),
                    os.path.join(py_dir, "bin", exe_name),
                    os.path.join(home_dir, "miniconda3", "envs", "autocharter", "Library", "bin", exe_name),
                    os.path.join(home_dir, "miniconda3", "Library", "bin", exe_name),
                    r"C:\ffmpeg\bin\ffprobe.exe",
                    r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
                ):
                    if os.path.isfile(cand):
                        ffprobe_exe = cand
                        break
            if ffprobe_exe:
                res = subprocess.run(
                    [ffprobe_exe, "-v", "quiet", "-print_format", "json", "-show_format", audio_path],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                if res.returncode == 0 and res.stdout:
                    dur_val = json.loads(res.stdout).get("format", {}).get("duration")
                    if dur_val is not None and float(dur_val) > 1.0:
                        return float(dur_val)
        except Exception:
            pass

    stem_dir = song_entry.get("stem_dir") or ""
    if stem_dir and os.path.isdir(stem_dir):
        pad_sec = 0.0
        pad_p = os.path.join(stem_dir, ".lead_in_pad_sec")
        if os.path.isfile(pad_p):
            try:
                with open(pad_p, "r", encoding="utf-8") as pf:
                    pad_sec = max(0.0, float(pf.read().strip()))
            except Exception:
                pad_sec = 0.0
        for cand_wav in ("vocals.wav", "drums.wav", "mix_padded.wav"):
            wp = os.path.join(stem_dir, cand_wav)
            if os.path.isfile(wp):
                try:
                    import soundfile as sf

                    dur = float(sf.info(wp).duration) - pad_sec
                    if dur > 1.0:
                        return dur
                except Exception:
                    continue
    return None


def strip_lrc_timestamps_to_text(synced_lrc: str) -> str:
    """Strip `[mm:ss.xx]` timestamps and LRC metadata tags from `syncedLyrics`, returning clean Tier-2 plain text."""
    meta_re = re.compile(r"^\[(ar|ti|al|au|by|offset|length|re|ve|id|tool)\s*:[^\]]*\]$", re.I)
    ts_re = re.compile(r"\[\d+:\d+(?:\.\d+)?\]")
    angle_ts_re = re.compile(r"<\d+:\d+(?:\.\d+)?>")

    out_lines: List[str] = []
    for raw_ln in (synced_lrc or "").splitlines():
        s = raw_ln.strip()
        if not s or meta_re.match(s):
            continue
        cleaned = angle_ts_re.sub("", ts_re.sub("", s)).strip()
        if cleaned:
            out_lines.append(cleaned)
    return "\n".join(out_lines)


def evaluate_lrclib_version_sync_guard(
    song_id: str,
    track_name: str,
    unpadded_duration_sec: Optional[float],
    record: Dict[str, Any],
) -> tuple[bool, str]:
    """
    Upgrade 6.1 -- Duration & Version-Modifier Guard:
      Compare unpadded track duration against LRCLIB's `duration` field and check arrangement
      modifiers (`piano`, `unplugged`, `acoustic`, `live`, `demo`, `remastered`).
      Downgrade `.lrc` -> `.txt` when:
        - `abs(duration_diff) > 3.0s`, OR
        - song title/ID has a version modifier (`piano`, `unplugged`, `acoustic`, `live`)
          absent from LRCLIB's `trackName` AND `abs(duration_diff) > 1.5s`.
    """
    if unpadded_duration_sec is None or not record:
        return False, ""
    raw_lrc_dur = record.get("duration")
    if raw_lrc_dur is None:
        return False, ""
    try:
        lrc_dur = float(raw_lrc_dur)
    except (TypeError, ValueError):
        return False, ""
    if lrc_dur <= 0.0:
        return False, ""

    dur_diff = abs(float(unpadded_duration_sec) - lrc_dur)
    local_label = f"{song_id} {track_name}".lower()
    lrc_track_low = str(record.get("trackName") or record.get("name") or "").lower()
    present_mods = [m for m in ARRANGEMENT_MODIFIERS if re.search(rf"\b{re.escape(m)}\b", local_label)]
    missing_strict = [
        m
        for m in STRICT_VERSION_MODIFIERS
        if re.search(rf"\b{re.escape(m)}\b", local_label)
        and not re.search(rf"\b{re.escape(m)}\b", lrc_track_low)
    ]

    if dur_diff > 3.0:
        mod_note = f", modifiers={present_mods}" if present_mods else ""
        return (
            True,
            f"duration diff {dur_diff:.2f}s > 3.0s (track={unpadded_duration_sec:.1f}s vs LRCLIB={lrc_dur:.1f}s{mod_note})",
        )
    if missing_strict and dur_diff > 1.5:
        return (
            True,
            f"version modifier {missing_strict} absent from LRCLIB track '{record.get('trackName', '')}' "
            f"with duration diff {dur_diff:.2f}s > 1.5s",
        )
    return False, ""


def fetch_and_save_for_song(
    song_entry: dict,
    overwrite: bool = False,
    known_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fetch lyrics from LRCLIB for `song_entry` and write `.lrc` (or `.txt`) sidecars."""
    song_id = song_entry["id"]
    stem_dir = song_entry["stem_dir"]
    audio_path = song_entry.get("audio_path")
    id_low = song_id.lower().strip()
    stripped_id_low = _strip_parenthetical_suffixes(song_id).lower().strip()
    no_parens_low = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", "", id_low).strip()

    if (
        id_low in INSTRUMENTAL_BENCHMARK_SKIP
        or stripped_id_low in INSTRUMENTAL_BENCHMARK_SKIP
        or no_parens_low in INSTRUMENTAL_BENCHMARK_SKIP
    ):
        print(f"Skipping '{song_id}' (Instrumental benchmark track; existing sidecars untouched).", flush=True)
        return {
            "song_id": song_id,
            "found": False,
            "tier": "Instrumental (No Sidecar / 4-Stage Gate)",
            "paths": [],
        }

    if not overwrite:
        eff_album_dir = (
            song_entry.get("album_dir")
            or song_entry.get("raw_stems_dir")
            or (os.path.dirname(os.path.abspath(audio_path)) if audio_path else None)
        )
        bridge_stem_dir = os.path.join(BRIDGE_STEMS_ROOT, song_id)
        for cand_stem_dir in dict.fromkeys((stem_dir, bridge_stem_dir)):
            if not cand_stem_dir:
                continue
            existing_p, existing_tier = discover_lyrics_file_or_tags(
                stem_dir=cand_stem_dir,
                song_title=song_id,
                song_id=song_id,
                audio_path=audio_path,
                album_dir=eff_album_dir,
            )
            if existing_p and os.path.isfile(existing_p):
                print(
                    f"Found cached lyrics sidecar for '{song_id}': {existing_tier} ({existing_p})",
                    flush=True,
                )
                return {
                    "song_id": song_id,
                    "found": True,
                    "tier": existing_tier,
                    "paths": [existing_p],
                }

    extracted = extract_audio_metadata(
        audio_path=audio_path,
        fallback_id=song_id,
        artist_hint=song_entry.get("artist_hint", ""),
        album_hint=song_entry.get("album_hint", ""),
    )
    known = dict(known_metadata or song_entry.get("known_metadata") or {})

    track_name = known.get("name") or extracted.get("name") or song_id
    artist_name = known.get("artist") or extracted.get("artist") or ""
    album_name = known.get("album") or extracted.get("album") or ""

    unpadded_dur = get_unpadded_track_duration_sec(song_entry)
    print(f"Querying LRCLIB for '{artist_name}' - '{track_name}' (song_id='{song_id}')...", flush=True)
    q_status: Dict[str, Any] = {}
    record = query_lrclib(
        artist=artist_name,
        track=track_name,
        album=album_name,
        duration_sec=unpadded_dur,
        status_out=q_status,
    )
    if not record:
        print(f"  -> No LRCLIB match found for '{song_id}' (will use Tier 4 Acoustic Vowel Fallback).", flush=True)
        return {
            "song_id": song_id,
            "found": False,
            "tier": "Tier 4 (Acoustic Fallback)",
            "paths": [],
            "network_error": bool(q_status.get("network_error", False)),
        }

    synced = (record.get("syncedLyrics") or "").strip()
    plain = (record.get("plainLyrics") or "").strip()
    is_inst = bool(record.get("instrumental", False))

    downgrade_lrc, guard_reason = evaluate_lrclib_version_sync_guard(
        song_id=song_id,
        track_name=str(track_name),
        unpadded_duration_sec=unpadded_dur,
        record=record,
    )

    if synced and downgrade_lrc:
        stripped_txt = strip_lrc_timestamps_to_text(synced) or plain
        if stripped_txt:
            print(
                f"  -> [LyricVersionGuard] Stripping .lrc timestamps -> Tier 2 (.txt) for '{song_id}': {guard_reason}",
                flush=True,
            )
            ext = ".txt"
            content = stripped_txt + "\n"
            tier_str = "Tier 2 (.txt)"
        else:
            ext = ".lrc"
            content = synced + "\n"
            tier_str = "Tier 1 (.lrc)"
    elif synced:
        ext = ".lrc"
        content = synced + "\n"
        tier_str = "Tier 1 (.lrc)"
    elif plain:
        ext = ".txt"
        content = plain + "\n"
        tier_str = "Tier 2 (.txt)"
    elif is_inst:
        ext = ".txt"
        content = "[Instrumental]\n"
        tier_str = "Instrumental (.txt)"
    else:
        print(f"  -> LRCLIB record had no lyrics for '{song_id}'.", flush=True)
        return {"song_id": song_id, "found": False, "tier": "None", "paths": []}

    saved_paths = []
    # 1. Save in Test Songs (next to audio_path or in TEST_SONGS_DIR)
    target_audio_dir = os.path.dirname(os.path.abspath(audio_path)) if audio_path else TEST_SONGS_DIR
    if os.path.isdir(target_audio_dir):
        cand_names = [f"{song_id}{ext}"]
        if audio_path:
            audio_stem = os.path.splitext(os.path.basename(audio_path))[0]
            if f"{audio_stem}{ext}" not in cand_names:
                cand_names.insert(0, f"{audio_stem}{ext}")
        for cname in cand_names:
            p_test = os.path.join(target_audio_dir, cname)
            if overwrite or not os.path.exists(p_test):
                with open(p_test, "w", encoding="utf-8") as f:
                    f.write(content)
                saved_paths.append(p_test)
                if overwrite and ext == ".txt":
                    stale_lrc = os.path.splitext(p_test)[0] + ".lrc"
                    if os.path.isfile(stale_lrc):
                        try:
                            os.remove(stale_lrc)
                        except OSError:
                            pass

    # 2. Save in stems_demucs/htdemucs_6s/<song_id>/
    if stem_dir:
        os.makedirs(stem_dir, exist_ok=True)
        for base_name in (f"{song_id}{ext}", f"lyrics{ext}"):
            p_stem = os.path.join(stem_dir, base_name)
            if overwrite or not os.path.exists(p_stem):
                with open(p_stem, "w", encoding="utf-8") as f:
                    f.write(content)
                saved_paths.append(p_stem)
                if overwrite and ext == ".txt":
                    stale_lrc = os.path.splitext(p_stem)[0] + ".lrc"
                    if os.path.isfile(stale_lrc):
                        try:
                            os.remove(stale_lrc)
                        except OSError:
                            pass

    line_count = len([ln for ln in content.splitlines() if ln.strip()])
    print(
        f"  -> Saved {tier_str} ({line_count} lines) to: {', '.join(saved_paths)}",
        flush=True,
    )
    return {
        "song_id": song_id,
        "found": True,
        "tier": tier_str,
        "lines": line_count,
        "paths": saved_paths,
    }


def main():
    parser = argparse.ArgumentParser(description="Fetch synced .lrc or plain .txt lyrics from LRCLIB")
    parser.add_argument(
        "--song",
        default="",
        help="Semicolon-separated song query (default: '01 - Agape;06 - Campus' unless --benchmark is set)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Scan songs in 'C:\\AutoCharter\\Benchmark Songs' and save .lrc/.txt sidecars",
    )
    parser.add_argument(
        "--input-dir",
        default="",
        help="Custom input directory to discover target songs (always filter with --song)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .lrc/.txt sidecar files if already present",
    )
    args = parser.parse_args()
    from package_song import KNOWN_METADATA, discover_songs, match_songs_query

    if args.benchmark:
        songs = discover_songs(test_songs_dir=BENCHMARK_SONGS_DIR, only_in_test_dir=True)
        matched = match_songs_query(songs, args.song) if args.song else songs
    elif args.input_dir.strip():
        if not args.song.strip():
            raise ValueError("Refusing to scan --input-dir without an explicit --song filter.")
        songs = discover_songs(test_songs_dir=args.input_dir.strip(), only_in_test_dir=True)
        matched = match_songs_query(songs, args.song)
    else:
        songs = discover_songs()
        query_use = args.song or "01 - Agape;06 - Campus"
        matched = match_songs_query(songs, query_use)

    if not matched:
        raise ValueError(f"No songs matched '{args.song}'.")

    results = []
    for s in matched:
        res = fetch_and_save_for_song(
            s,
            overwrite=args.overwrite,
            known_metadata=KNOWN_METADATA.get(s["id"], {}),
        )
        results.append(res)

    print("\n=== LYRIC SIDECAR SUMMARY ===", flush=True)
    for r in results:
        print(f"  - {r['song_id']:<68} : {r['tier']}", flush=True)


if __name__ == "__main__":
    main()
