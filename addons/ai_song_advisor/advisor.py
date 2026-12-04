"""Orchestrator, disk cache, safe hint/metadata writers, and SongChartJob integration."""
from __future__ import annotations

import copy
import datetime
import json
import os
import uuid
from typing import Any

from .backends import run_backend
from .context import gather_song_context
from .schema import AI_SOURCE_TAG, DEFAULT_MIN_CONFIDENCE, sanitize_and_veto_advice

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_ADVICE_CACHE_PATH = os.path.join(ROOT_DIR, "cache", "ai_song_advisor_cache.json")

_DIAL_JOB_MAP: dict[str, str] = {
    "guitar_dial": "GUITAR",
    "bass_dial": "BASS",
    "drums_dial": "DRUMS",
    "keys_dial": "KEYS_5LANE",
    "pro_keys_dial": "PRO_KEYS_25",
}


def _atomic_write_json(path: str, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + `os.replace`."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, path)


def load_advice_cache(cache_path: str = DEFAULT_ADVICE_CACHE_PATH) -> dict[str, dict[str, Any]]:
    """Load cached AI advice entries from disk cleanly."""
    if not cache_path or not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_advice_cache(cache: dict[str, dict[str, Any]], cache_path: str = DEFAULT_ADVICE_CACHE_PATH) -> None:
    """Persist AI advice cache dictionary atomically."""
    _atomic_write_json(cache_path, cache)


def _stem_fingerprint_signature(stem_fp: dict[str, Any]) -> str:
    if not stem_fp or not stem_fp.get("stem_dir_exists"):
        return "nostems"
    vals = [
        f"{float(stem_fp.get(k, 0.0)):.4f}"
        for k in ("guitar_rms", "bass_rms", "drums_rms", "piano_rms", "other_rms", "vocals_rms")
    ]
    return "|".join(vals)


def _album_meta_signature(album_dir: str, input_dirs: list[str] | None = None) -> str:
    cand_dirs: list[str] = []
    if album_dir:
        cand_dirs.append(album_dir)
    if input_dirs:
        cand_dirs.extend(str(d) for d in input_dirs if d)
    for d in cand_dirs:
        mp = os.path.join(d, "album_metadata.json")
        if os.path.isfile(mp):
            try:
                st = os.stat(mp)
                return f"ameta:{int(st.st_mtime_ns)}:{int(st.st_size)}"
            except OSError:
                pass
    return ""


def _make_cache_key(
    song_id: str,
    backend: str,
    model: str,
    offline: bool,
    stem_fp: dict[str, Any],
    thinking_level: str = "",
    album_meta_sig: str = "",
) -> str:
    parts = [
        song_id.strip().lower(),
        (backend or "auto").strip().lower(),
        (model or "").strip().lower(),
        "offline" if offline else "online",
        _stem_fingerprint_signature(stem_fp),
    ]
    clean_think = str(thinking_level or "").strip().lower()
    if clean_think:
        parts.append(f"think={clean_think}")
    if album_meta_sig:
        parts.append(album_meta_sig)
    return "::".join(parts)


def has_manual_chart_hint(
    song_id: str,
    *,
    title: str = "",
    artist: str = "",
    root_dir: str = ROOT_DIR,
    input_dir: str = "",
    is_benchmark: bool = False,
) -> tuple[bool, list[str]]:
    """
    Check root and optional per-album `chart_hints.json` for non-AI manual rules
    matching `(song_id, title, artist)`. Never treats `ai_song_advisor` entries as manual.
    """
    import guitar_and_bass as gb

    candidates = [c for c in (song_id, title, artist) if c and str(c).strip()]
    if not candidates:
        return False, []

    hint_paths: list[str] = []
    for base_d in (root_dir, input_dir):
        if not base_d:
            continue
        hp = os.path.join(base_d, "chart_hints.json")
        if os.path.isfile(hp):
            norm_hp = os.path.normcase(os.path.abspath(hp))
            if norm_hp not in {os.path.normcase(os.path.abspath(x)) for x in hint_paths}:
                hint_paths.append(hp)

    manual_patterns: list[str] = []
    for hp in hint_paths:
        try:
            with open(hp, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        songs_map = raw.get("songs") if isinstance(raw.get("songs"), dict) else raw
        if not isinstance(songs_map, dict):
            continue
        for pat, cfg in songs_map.items():
            pat_s = str(pat)
            if pat_s.startswith("_") or pat_s.lower() in ("presets", "songs", "defaults") or not isinstance(cfg, dict):
                continue
            if cfg.get("_source") == AI_SOURCE_TAG:
                continue
            if is_benchmark and bool(cfg.get("benchmark_exempt", False)):
                continue
            if any(gb._pattern_matches_candidate(pat, c) for c in candidates):
                manual_patterns.append(str(pat))

    return bool(manual_patterns), manual_patterns


_ORIG_GATHER_SONG_CONTEXT = gather_song_context


def advise_song(
    song_id: str,
    *,
    stem_dir: str = "",
    input_dirs: list[str] | None = None,
    album_dir: str = "",
    backend: str = "auto",
    model: str = "",
    thinking_level: str = "",
    offline: bool = False,
    refresh: bool = False,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    extra_meta: dict[str, Any] | None = None,
    cache_path: str = DEFAULT_ADVICE_CACHE_PATH,
) -> dict[str, Any]:
    """
    Gather song context + separated stem fingerprint, query the selected AI/heuristic backend
    (using disk cache unless `refresh=True`), enforce schema bounds and audio veto rails,
    and return a structured recommendation dictionary.
    """
    cache = load_advice_cache(cache_path)
    song_ctx: dict[str, Any] | None = None
    local_stem_fp: dict[str, Any] | None = None
    cached: Any = None

    # Cache-first fast path: fingerprint local stems and check disk cache BEFORE firing web HTTP requests
    if not refresh and gather_song_context is _ORIG_GATHER_SONG_CONTEXT:
        import fetch_instruments as fi

        eff_stem_dir = stem_dir
        if not eff_stem_dir:
            cand_stem = os.path.join(fi.DEFAULT_STEMS_ROOT, song_id)
            if os.path.isdir(cand_stem):
                eff_stem_dir = cand_stem
        local_stem_fp = (
            fi.analyze_stem_instrument_fingerprint(eff_stem_dir)
            if eff_stem_dir
            else {"stem_dir_exists": False}
        )
        ameta_sig = _album_meta_signature(album_dir, input_dirs)
        fast_key = _make_cache_key(
            song_id, backend, model, offline, local_stem_fp, thinking_level=thinking_level, album_meta_sig=ameta_sig
        )
        cand_cached = cache.get(fast_key)
        if isinstance(cand_cached, dict) and cand_cached.get("backend") and "raw_response" in cand_cached:
            cached = cand_cached
            stem_fp = local_stem_fp
            cache_key = fast_key

    if cached is None:
        ameta_sig = _album_meta_signature(album_dir, input_dirs)
        gather_kwargs: dict[str, Any] = {
            "song_id": song_id,
            "stem_dir": stem_dir,
            "input_dirs": input_dirs,
            "album_dir": album_dir,
            "offline": offline,
            "extra_meta": extra_meta,
        }
        if local_stem_fp is not None and gather_song_context is _ORIG_GATHER_SONG_CONTEXT:
            gather_kwargs["_precomputed_stem_fp"] = local_stem_fp
        song_ctx = gather_song_context(**gather_kwargs)
        stem_fp = dict(song_ctx.get("stem_fingerprint") or {})
        cache_key = _make_cache_key(
            song_id, backend, model, offline, stem_fp, thinking_level=thinking_level, album_meta_sig=ameta_sig
        )
        cached = None if refresh else cache.get(cache_key)

    is_transient_fallback = False
    if isinstance(cached, dict) and cached.get("backend") and "raw_response" in cached:
        used_backend = str(cached["backend"])
        raw_resp = dict(cached["raw_response"])
        from_cache = True
    else:
        assert song_ctx is not None
        used_backend, raw_resp = run_backend(
            song_ctx,
            backend=backend,
            model=model,
            thinking_level=thinking_level,
            offline=offline,
        )
        is_transient_fallback = bool(raw_resp.get("_transient_fallback"))
        from_cache = False
        if not is_transient_fallback:
            cache[cache_key] = {
                "song_id": song_id,
                "backend": used_backend,
                "model": str(raw_resp.get("_resolved_model") or model or ""),
                "routing_reasons": list(raw_resp.get("_routing_reasons") or []),
                "context_sources": {
                    "album_metadata": bool(song_ctx.get("album_meta")),
                    "itunes": bool((song_ctx.get("itunes") or {}).get("ok")),
                    "musicbrainz": bool((song_ctx.get("musicbrainz") or {}).get("ok")),
                    "wikipedia": bool((song_ctx.get("wikipedia") or {}).get("ok")),
                    "stems": bool(stem_fp.get("stem_dir_exists")),
                },
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "raw_response": raw_resp,
            }
            save_advice_cache(cache, cache_path)

    result = sanitize_and_veto_advice(raw_resp, stem_fp=stem_fp, min_confidence=min_confidence)
    result["song_id"] = song_id
    result["backend"] = used_backend
    result["model"] = str(raw_resp.get("_resolved_model") or (cached.get("model") if isinstance(cached, dict) else "") or model or "")
    result["routing_reasons"] = list(
        raw_resp.get("_routing_reasons")
        or (cached.get("routing_reasons") if isinstance(cached, dict) else None)
        or []
    )
    result["cached"] = from_cache
    if is_transient_fallback:
        result["transient_fallback"] = True
    result["stem_fingerprint"] = stem_fp
    if song_ctx is not None:
        result["context_sources"] = {
            "album_metadata": bool(song_ctx.get("album_meta")),
            "itunes": bool((song_ctx.get("itunes") or {}).get("ok")),
            "musicbrainz": bool((song_ctx.get("musicbrainz") or {}).get("ok")),
            "wikipedia": bool((song_ctx.get("wikipedia") or {}).get("ok")),
            "stems": bool(stem_fp.get("stem_dir_exists")),
        }
    else:
        cached_srcs = cached.get("context_sources") if isinstance(cached, dict) else None
        result["context_sources"] = (
            dict(cached_srcs)
            if isinstance(cached_srcs, dict)
            else {
                "album_metadata": False,
                "itunes": False,
                "musicbrainz": False,
                "wikipedia": False,
                "stems": bool(stem_fp.get("stem_dir_exists")),
            }
        )
    return result


def _load_or_init_json(path: str, default_payload: dict[str, Any]) -> dict[str, Any]:
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            raise ValueError(f"Refusing to overwrite malformed JSON file '{path}': {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Refusing to overwrite JSON file '{path}' with non-object root ({type(data).__name__}).")
        return data
    return dict(default_payload)


def _find_case_insensitive_key(mapping: dict[str, Any], target_key: str) -> str | None:
    t_low = str(target_key or "").strip().lower()
    for k in mapping.keys():
        if str(k).strip().lower() == t_low:
            return str(k)
    return None


def apply_advice_to_album_files(
    advice_list: list[dict[str, Any]],
    target_dir: str,
    *,
    overwrite_ai: bool = False,
    write_metadata: bool = True,
    write_hints: bool = True,
) -> dict[str, Any]:
    """
    Merge AI-generated hints and metadata into `<target_dir>/chart_hints.json` and
    `<target_dir>/album_metadata.json`, tagging entries with `"_source": "ai_song_advisor"`.
    Manual entries (without that `_source` tag) are NEVER overwritten.
    """
    summary = {
        "hints_written": [],
        "metadata_written": [],
        "skipped_manual_hints": [],
        "skipped_manual_metadata": [],
        "skipped_existing_ai": [],
    }
    if not target_dir:
        return summary
    os.makedirs(target_dir, exist_ok=True)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    hints_path = os.path.join(target_dir, "chart_hints.json")
    meta_path = os.path.join(target_dir, "album_metadata.json")

    if write_hints:
        import guitar_and_bass as gb

        from charting_rules_and_profiles import PIPELINE_VERSION as _PV

        hints_doc = _load_or_init_json(
            hints_path, {"_version": _PV, "presets": {}, "songs": {}}
        )
        songs_hints = hints_doc.get("songs") if isinstance(hints_doc.get("songs"), dict) else hints_doc
        hints_changed = False
        for adv in advice_list:
            song_id = str(adv.get("song_id") or "").strip()
            ch = dict(adv.get("chart_hints") or {})
            if not song_id or not ch:
                continue
            existing_k = _find_case_insensitive_key(songs_hints, song_id)
            if existing_k is not None:
                ex_val = songs_hints[existing_k]
                if not (isinstance(ex_val, dict) and ex_val.get("_source") == AI_SOURCE_TAG):
                    summary["skipped_manual_hints"].append(song_id)
                    continue
                if not overwrite_ai:
                    summary["skipped_existing_ai"].append(song_id)
                    continue
            else:
                # Also respect manual wildcard/substring patterns in the target file
                cands = [c for c in (song_id, str((adv.get("metadata") or {}).get("title") or "")) if c]
                covered_by_manual = any(
                    not str(pat).startswith("_")
                    and isinstance(cfg, dict)
                    and cfg.get("_source") != AI_SOURCE_TAG
                    and any(gb._pattern_matches_candidate(pat, c) for c in cands)
                    for pat, cfg in songs_hints.items()
                )
                if covered_by_manual:
                    summary["skipped_manual_hints"].append(song_id)
                    continue
            write_k = existing_k or song_id
            songs_hints[write_k] = {
                **ch,
                "_source": AI_SOURCE_TAG,
                "_backend": str(adv.get("backend") or ""),
                "_confidence": float(adv.get("confidence", 0.0)),
                "_rationale": str(adv.get("rationale") or ""),
                "_updated_at": now_str,
            }
            summary["hints_written"].append(write_k)
            hints_changed = True
        if hints_changed:
            _atomic_write_json(hints_path, hints_doc)

    if write_metadata:
        meta_doc = _load_or_init_json(meta_path, {"songs": {}})
        songs_meta = meta_doc.get("songs") if isinstance(meta_doc.get("songs"), dict) else meta_doc
        meta_changed = False
        for adv in advice_list:
            song_id = str(adv.get("song_id") or "").strip()
            raw_meta = dict(adv.get("metadata") or {})
            if not song_id or not raw_meta:
                continue
            existing_k = _find_case_insensitive_key(songs_meta, song_id)
            if existing_k is not None:
                ex_val = songs_meta[existing_k]
                if not (isinstance(ex_val, dict) and ex_val.get("_source") == AI_SOURCE_TAG):
                    summary["skipped_manual_metadata"].append(song_id)
                    continue
                if not overwrite_ai:
                    continue
            write_k = existing_k or song_id
            mapped_meta: dict[str, Any] = {}
            if raw_meta.get("artist"):
                mapped_meta["artist"] = raw_meta["artist"]
            if raw_meta.get("title"):
                mapped_meta["name"] = raw_meta["title"]
            if raw_meta.get("album"):
                mapped_meta["album"] = raw_meta["album"]
            if raw_meta.get("year"):
                mapped_meta["year"] = raw_meta["year"]
            if raw_meta.get("genre_ini"):
                mapped_meta["genre_ini"] = raw_meta["genre_ini"]
            if not mapped_meta:
                continue
            mapped_meta["_source"] = AI_SOURCE_TAG
            mapped_meta["_updated_at"] = now_str
            songs_meta[write_k] = mapped_meta
            summary["metadata_written"].append(write_k)
            meta_changed = True
        if meta_changed:
            _atomic_write_json(meta_path, meta_doc)

    return summary


def clear_ai_entries(
    target_dir: str,
    *,
    clear_metadata: bool = True,
    clear_hints: bool = True,
) -> dict[str, int]:
    """Remove only `_source == 'ai_song_advisor'` entries from `target_dir`, keeping manual data intact."""
    removed = {"hints_removed": 0, "metadata_removed": 0}
    if not target_dir or not os.path.isdir(target_dir):
        return removed

    targets: list[tuple[bool, str, str]] = [
        (clear_hints, os.path.join(target_dir, "chart_hints.json"), "hints_removed"),
        (clear_metadata, os.path.join(target_dir, "album_metadata.json"), "metadata_removed"),
    ]
    for enabled, path, count_key in targets:
        if not enabled or not os.path.isfile(path):
            continue
        doc = _load_or_init_json(path, {})
        songs_map = doc.get("songs") if isinstance(doc.get("songs"), dict) else doc
        if not isinstance(songs_map, dict):
            continue
        to_del = [
            k
            for k, v in songs_map.items()
            if not str(k).startswith("_") and isinstance(v, dict) and v.get("_source") == AI_SOURCE_TAG
        ]
        if to_del:
            for k in to_del:
                songs_map.pop(k, None)
            _atomic_write_json(path, doc)
            removed[count_key] = len(to_del)

    return removed


def apply_advice_to_job(
    job: Any,
    advice: dict[str, Any],
    *,
    explicit_cli_flags: set[str] | None = None,
    has_manual_hint: bool = False,
    allow_ai_dials: bool = False,
) -> tuple[Any, list[str]]:
    """
    Return a copy of `SongChartJob` updated with non-conflicting `chart_hints` from `advice`.
    Never overrides explicit CLI flags or existing manual `chart_hints.json` rules, and keeps
    closed-loop AutoDial active unless `allow_ai_dials=True`.
    """
    job_copy = copy.deepcopy(job)
    applied: list[str] = []
    if has_manual_hint:
        return job_copy, applied

    flags = {str(x).strip().lower() for x in (explicit_cli_flags or set())}
    ch = dict(advice.get("chart_hints") or {})
    if not ch:
        return job_copy, applied

    # Expand named `preset` into underlying routing fields (explicit keys in `ch` win over preset defaults)
    _PRESET_EXPANSIONS: dict[str, dict[str, Any]] = {
        "guitar_band_instrumental": {
            "profile": "guitar_band_no_keys",
            "keys": False,
            "vocals": False,
            "guitar_merge_other": True,
        },
        "piano_instrumental": {
            "keys": "two_handed_boost",
            "vocals": False,
        },
        "folk_piano_guitar_merge": {
            "keys": "two_handed_boost",
            "guitar_merge_other": True,
        },
        "piano_ballad_two_handed": {
            "profile": "two_handed_keys",
            "keys": "two_handed_boost",
        },
        "acoustic_duo_merge": {
            "profile": "acoustic_duo",
            "drums": False,
            "guitar_merge_other": True,
        },
    }
    preset_nm = str(ch.get("preset") or "").strip().lower()
    if preset_nm in _PRESET_EXPANSIONS:
        ch = {**_PRESET_EXPANSIONS[preset_nm], **ch}

    if ch.get("profile") and "profile" not in flags and str(job_copy.profile or "auto").lower() in ("", "auto"):
        job_copy.profile = str(ch["profile"])
        applied.append(f"profile={job_copy.profile}")

    if ch.get("genre") and "genre" not in flags and str(getattr(job_copy, "genre", "auto") or "auto").lower() in ("", "auto"):
        job_copy.genre = str(ch["genre"])
        applied.append(f"genre={job_copy.genre}")

    if ch.get("guitar_voice") and "guitar_voice" not in flags and str(getattr(job_copy, "guitar_voice", "auto") or "auto").lower() in ("", "auto"):
        job_copy.guitar_voice = str(ch["guitar_voice"])
        applied.append(f"guitar_voice={job_copy.guitar_voice}")

    if "drums" in ch and "drums" not in flags and "parts" not in flags and job_copy.drums == "auto":
        job_copy.drums = ch["drums"]
        applied.append(f"drums={job_copy.drums}")

    if "guitar" in ch and "guitar" not in flags and "parts" not in flags and ch["guitar"] is False:
        job_copy.guitar = False
        applied.append("guitar=False")

    if "bass" in ch and "bass" not in flags and "parts" not in flags and job_copy.bass == "auto":
        job_copy.bass = ch["bass"]
        applied.append(f"bass={job_copy.bass}")

    if (
        "keys" in ch
        and "keys" not in flags
        and "no_keys" not in flags
        and "force_keys" not in flags
        and "parts" not in flags
        and job_copy.keys == "auto"
    ):
        job_copy.keys = "disabled" if ch["keys"] is False else ch["keys"]
        applied.append(f"keys={job_copy.keys}")

    if (
        "vocals" in ch
        and "vocals" not in flags
        and "instrumental" not in flags
        and "parts" not in flags
        and job_copy.vocals == "auto"
    ):
        job_copy.vocals = bool(ch["vocals"])
        applied.append(f"vocals={job_copy.vocals}")

    for b_attr in ("guitar_merge_other", "synth_to_guitar", "orchestral_drums", "choral_harmonies"):
        if ch.get(b_attr) is True and b_attr not in flags and not getattr(job_copy, b_attr, False):
            setattr(job_copy, b_attr, True)
            applied.append(f"{b_attr}=True")

    if allow_ai_dials:
        exp_dials = dict(getattr(job_copy, "explicit_dials", {}) or {})
        for h_key, job_key in _DIAL_JOB_MAP.items():
            if ch.get(h_key) is None:
                continue
            if h_key in flags or "dial" in flags or job_key in exp_dials:
                continue
            d_val = int(ch[h_key])
            job_copy.dials[job_key] = d_val
            exp_dials[job_key] = d_val
            applied.append(f"{h_key}={d_val}")
        job_copy.explicit_dials = exp_dials

    return job_copy, applied


def format_advice_card(advice: dict[str, Any]) -> str:
    """Render a compact, readable console card summarizing an `advise_song` result."""
    meta = dict(advice.get("metadata") or {})
    hints = dict(advice.get("chart_hints") or {})
    fp = dict(advice.get("stem_fingerprint") or {})
    artist = meta.get("artist") or "Unknown Artist"
    title = meta.get("title") or advice.get("song_id") or ""
    extra_meta = " | ".join(x for x in (meta.get("album"), meta.get("year"), meta.get("genre_ini")) if x)
    cache_tag = "cached" if advice.get("cached") else "fresh"
    model_name = str(advice.get("model") or "").strip()
    backend_label = f"{advice.get('backend')}/{model_name}" if model_name else str(advice.get("backend"))
    routing_reasons = [
        str(x).strip()
        for x in (advice.get("routing_reasons") or [])
        if str(x).strip() and not str(x).strip().startswith("explicit model=")
    ]

    lines = [
        f"• {advice.get('song_id')}  [{backend_label}, {cache_tag}, conf={advice.get('confidence', 0.0):.2f}]",
        f"  Metadata : {artist} — {title}" + (f" ({extra_meta})" if extra_meta else ""),
    ]
    if routing_reasons:
        lines.append(f"  Router   : {'; '.join(routing_reasons)}")
    if fp.get("stem_dir_exists"):
        lines.append(
            f"  Stems    : gtr={fp.get('guitar_rms', 0.0):.4f}, bass={fp.get('bass_rms', 0.0):.4f} "
            f"(sub180={fp.get('bass_sub180_p95', 0.0):.5f}), drums={fp.get('drums_rms', 0.0):.4f}, "
            f"piano={fp.get('piano_rms', 0.0):.4f}, other={fp.get('other_rms', 0.0):.4f}, voc={fp.get('vocals_rms', 0.0):.4f}"
        )
    lines.append(f"  Hints    : {json.dumps(hints) if hints else '{} (standard defaults)'}")
    if advice.get("rationale"):
        lines.append(f"  Reason   : {advice['rationale']}")
    if advice.get("vetoes"):
        lines.append(f"  Vetoes   : {'; '.join(advice['vetoes'])}")
    return "\n".join(lines)
