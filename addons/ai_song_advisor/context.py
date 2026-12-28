"""Gather local audio/stem context and fast-fail web reference summaries for a song."""
from __future__ import annotations

import os
import re
import urllib.parse
from typing import Any

import requests

FAST_HTTP_TIMEOUT = (3.5, 4.0)
HTTP_USER_AGENT = "AutoCharter-AISongAdvisor/0.1.0 (https://github.com/7bitRocker/7BitRocker)"


def query_wikipedia_song_summary(
    artist: str,
    title: str,
    *,
    raw_song_id: str = "",
) -> dict[str, Any]:
    """
    Perform a fast-fail Wikipedia OpenSearch + REST summary lookup for instrumentation
    and recording context. Returns `{"ok": False}` cleanly on timeout or miss.
    """
    import fetch_instruments as fi

    _, clean_t = fi.clean_song_title(title or raw_song_id)
    query_terms = " ".join(x for x in (clean_t, artist.strip(), "song") if x).strip()
    if not clean_t:
        return {"ok": False}

    try:
        search_resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "opensearch",
                "search": query_terms,
                "limit": 3,
                "namespace": 0,
                "format": "json",
            },
            headers={"User-Agent": HTTP_USER_AGENT},
            timeout=FAST_HTTP_TIMEOUT,
        )
        if search_resp.status_code != 200:
            return {"ok": False, "status_code": search_resp.status_code}
        data = search_resp.json()
        titles = data[1] if isinstance(data, list) and len(data) >= 2 and isinstance(data[1], list) else []
        urls = data[3] if isinstance(data, list) and len(data) >= 4 and isinstance(data[3], list) else []
        if not titles:
            return {"ok": False}

        chosen_title = str(titles[0])
        chosen_url = str(urls[0]) if urls else ""
        t_low = clean_t.lower()
        for idx, cand in enumerate(titles):
            if t_low in str(cand).lower():
                chosen_title = str(cand)
                chosen_url = str(urls[idx]) if idx < len(urls) else chosen_url
                break

        slug = urllib.parse.quote(chosen_title.replace(" ", "_"), safe="")
        sum_resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            headers={"User-Agent": HTTP_USER_AGENT},
            timeout=FAST_HTTP_TIMEOUT,
        )
        if sum_resp.status_code != 200:
            return {"ok": False, "status_code": sum_resp.status_code, "page_title": chosen_title, "url": chosen_url, "extract": ""}
        s_json = sum_resp.json()
        extract = str(s_json.get("extract") or "").strip()
        extract = re.sub(r"\s+", " ", extract)[:900]
        return {
            "ok": True,
            "page_title": str(s_json.get("title") or chosen_title),
            "description": str(s_json.get("description") or "").strip(),
            "url": chosen_url,
            "extract": extract,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def gather_song_context(
    song_id: str,
    *,
    stem_dir: str = "",
    input_dirs: list[str] | None = None,
    album_dir: str = "",
    offline: bool = False,
    extra_meta: dict[str, Any] | None = None,
    _precomputed_stem_fp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Collect local ID3/album metadata, separated Demucs stem fingerprints, and optional
    web references (iTunes, MusicBrainz, Wikipedia) into one normalized context object.
    """
    import fetch_instruments as fi
    import package_song as ps

    search_dirs: list[str] = []
    for d in list(input_dirs or []) + ([album_dir] if album_dir else []):
        if d and os.path.isdir(d) and d not in search_dirs:
            search_dirs.append(d)

    local_meta = fi.extract_local_audio_metadata(song_id, input_dirs=search_dirs or None)
    album_meta = ps.load_album_metadata(search_dirs, song_id) if search_dirs else {}
    known = {**album_meta, **dict(extra_meta or {})}

    artist_guess, clean_title = fi.clean_song_title(song_id)
    artist = str(known.get("artist") or local_meta.get("artist") or artist_guess or "").strip()
    title = str(known.get("name") or known.get("title") or local_meta.get("title") or clean_title or song_id).strip()
    album = str(known.get("album") or local_meta.get("album") or "").strip()
    year = str(known.get("year") or "").strip()
    genre = str(known.get("genre_ini") or known.get("genre") or local_meta.get("genre") or "").strip()

    cache = fi.load_instrument_lookup_cache()
    cached_web = cache.get(song_id, {}) if isinstance(cache, dict) else {}

    if not offline:
        itunes_info = fi.query_itunes_metadata(artist, title, raw_song_id=song_id)
        if not artist and itunes_info.get("artist"):
            artist = str(itunes_info["artist"]).strip()
        mb_info = fi.query_musicbrainz_instruments_and_tags(artist, title, raw_song_id=song_id)
        wiki_info = query_wikipedia_song_summary(artist, title, raw_song_id=song_id)
    else:
        itunes_info = dict(cached_web.get("itunes") or {"ok": False})
        mb_info = dict(cached_web.get("musicbrainz") or {"ok": False})
        wiki_info = {"ok": False}

    if not artist:
        artist = str(itunes_info.get("artist") or mb_info.get("artist") or "").strip()
    if not album and itunes_info.get("album"):
        album = str(itunes_info.get("album") or "").strip()
    if not year and itunes_info.get("release_date"):
        m_y = re.search(r"(\d{4})", str(itunes_info["release_date"]))
        if m_y:
            year = m_y.group(1)
    if not genre:
        genre = str(itunes_info.get("genre") or "").strip()

    eff_stem_dir = stem_dir
    if not eff_stem_dir:
        cand_stem = os.path.join(fi.DEFAULT_STEMS_ROOT, song_id)
        if os.path.isdir(cand_stem):
            eff_stem_dir = cand_stem

    if _precomputed_stem_fp is not None:
        stem_fp = dict(_precomputed_stem_fp)
    else:
        stem_fp = fi.analyze_stem_instrument_fingerprint(eff_stem_dir) if eff_stem_dir else {"stem_dir_exists": False}

    return {
        "song_id": song_id,
        "artist": artist,
        "title": title,
        "album": album,
        "year": year,
        "genre": genre,
        "stem_dir": eff_stem_dir,
        "local_meta": local_meta,
        "album_meta": album_meta,
        "itunes": itunes_info,
        "musicbrainz": mb_info,
        "wikipedia": wiki_info,
        "stem_fingerprint": stem_fp,
    }
