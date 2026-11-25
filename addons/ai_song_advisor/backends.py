"""Pluggable LLM (Gemini, OpenAI, Ollama) and zero-key heuristic backends for AI Song Advisor."""
from __future__ import annotations

import json
import os
import re
from typing import Any

import requests

from .schema import ADVICE_JSON_SCHEMA

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "llama3.2"

SYSTEM_PROMPT = (
    "You are an expert rhythm-game charter and music archivist advising AutoCharter (7-Bit Rocker, RB3/YARG MIDI). "
    "Given verified song metadata, web liner/reference context, and measured Demucs 6-stem acoustic fingerprints, "
    "recommend conservative, high-precision routing hints (`chart_hints.json` fields) and clean metadata. "
    "RULES:\n"
    "1. Audio stem evidence ALWAYS outranks prior beliefs about a studio lineup.\n"
    "2. Never set `bass='rhythm_split'` if `drums_rms >= 0.015` (full-band tracks with upright/thin mono bass still keep drums).\n"
    "3. Never set `vocals=false` if `vocals_rms >= 0.025`, and never set `drums=false` if `drums_rms >= 0.015`.\n"
    "4. Only adjust dials (`guitar_dial`, `bass_dial`, `drums_dial`, `keys_dial`, `pro_keys_dial`) away from 5 within [4, 7] "
    "when there is a concrete reason (e.g., dial 6 for masked guitar solo or dense piano lead; leave default 5 as null).\n"
    "5. Omit uncertain hint keys as null rather than guessing, and report honest `confidence` in [0.0, 1.0].\n"
    "Return strictly valid JSON matching the schema."
)


def build_advisor_prompt(song_context: dict[str, Any]) -> str:
    """Serialize compact song identity, web references, and measured stem metrics into a prompt."""
    fp = dict(song_context.get("stem_fingerprint") or {})
    wiki = dict(song_context.get("wikipedia") or {})
    mb = dict(song_context.get("musicbrainz") or {})
    itunes = dict(song_context.get("itunes") or {})

    compact = {
        "song_id": song_context.get("song_id", ""),
        "known_metadata": {
            "artist": song_context.get("artist", ""),
            "title": song_context.get("title", ""),
            "album": song_context.get("album", ""),
            "year": song_context.get("year", ""),
            "genre": song_context.get("genre", ""),
        },
        "musicbrainz": {
            "artist": mb.get("artist", ""),
            "tags": (mb.get("tags") or [])[:10],
            "instruments": (mb.get("instruments") or [])[:12],
        },
        "itunes": {
            "artist": itunes.get("artist", ""),
            "title": itunes.get("title", ""),
            "album": itunes.get("album", ""),
            "genre": itunes.get("genre", ""),
        },
        "wikipedia": {
            "page_title": wiki.get("page_title", ""),
            "description": wiki.get("description", ""),
            "extract": wiki.get("extract", ""),
        },
        "stem_fingerprint": {
            k: fp.get(k)
            for k in (
                "stem_dir_exists",
                "guitar_rms",
                "bass_rms",
                "bass_sub180_p95",
                "drums_rms",
                "piano_rms",
                "other_rms",
                "vocals_rms",
                "mix_rms",
                "guitar_stereo_decorr",
                "bass_gtr_gap_pct",
                "is_acoustic_thumb_bass",
                "is_ghost_piano",
                "is_drumless",
                "is_dual_guitar_or_bassless_duo",
                "transkun_piano_notes",
            )
            if k in fp
        },
    }
    return (
        "Analyze this song for AutoCharter RB3/YARG pre-flight charting hints and metadata verification:\n"
        + json.dumps(compact, indent=2, ensure_ascii=False)
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model text, stripping optional Markdown fences."""
    txt = str(raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m:
        parsed = json.loads(m.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model response did not contain a valid JSON object.")


def _extract_interactions_rest_text(payload: dict[str, Any]) -> str:
    """Extract trailing text from a Gemini Interactions API REST JSON payload."""
    if isinstance(payload.get("output_text"), str) and payload["output_text"].strip():
        return payload["output_text"]
    for seq_key in ("steps", "outputs"):
        seq = payload.get(seq_key)
        if not isinstance(seq, list):
            continue
        texts: list[str] = []
        for item in reversed(seq):
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "").lower()
            if item_type and item_type != "model_output":
                continue
            content = item.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("text"):
                        texts.append(str(part["text"]))
            elif isinstance(item.get("text"), str):
                texts.append(str(item["text"]))
            if texts:
                return "\n".join(texts)
    raise ValueError("Gemini Interactions REST response contained no model output text.")


def _call_gemini(
    song_context: dict[str, Any],
    *,
    model: str = "",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """
    Call Gemini API using the current Interactions API (`gemini-4-hydrogen` default)
    with Google Search grounding and strict JSON schema output.
    Prefers `google-genai` SDK >= 3.x and falls back to the REST endpoint cleanly.
    """
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")

    eff_model = (model or os.environ.get("GEMINI_ADVISOR_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    prompt = build_advisor_prompt(song_context)
    req_format = {
        "type": "text",
        "mime_type": "application/json",
        "schema": ADVICE_JSON_SCHEMA,
    }
    tools = [{"type": "google_search"}]

    try:
        from google import genai  # type: ignore
    except ImportError:
        genai = None

    if genai is not None:
        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model=eff_model,
            system_instruction=SYSTEM_PROMPT,
            input=prompt,
            tools=tools,
            response_format=req_format,
            store=False,
        )
        return _extract_json_object(interaction.output_text or "")

    resp = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Api-Revision": "2026-05-20",
        },
        json={
            "model": eff_model,
            "system_instruction": SYSTEM_PROMPT,
            "input": prompt,
            "tools": tools,
            "response_format": req_format,
            "store": False,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    raw_txt = _extract_interactions_rest_text(resp.json())
    return _extract_json_object(raw_txt)


def _call_openai(
    song_context: dict[str, Any],
    *,
    model: str = "",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Call OpenAI Chat Completions (or compatible `OPENAI_BASE_URL`) with JSON object output."""
    api_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    base_url = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    eff_model = (model or os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip()
    prompt = build_advisor_prompt(song_context)

    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": eff_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    content = str(payload["choices"][0]["message"]["content"])
    return _extract_json_object(content)


def _ollama_host() -> str:
    return (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")


def _probe_ollama(host: str | None = None, timeout: float = 1.5) -> bool:
    """Return True if a local/configured Ollama daemon responds quickly."""
    try:
        resp = requests.get(f"{(host or _ollama_host()).rstrip('/')}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _call_ollama(
    song_context: dict[str, Any],
    *,
    model: str = "",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Call local Ollama `/api/chat` with `format='json'`."""
    host = _ollama_host()
    eff_model = (model or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
    prompt = build_advisor_prompt(song_context)
    resp = requests.post(
        f"{host}/api/chat",
        json={
            "model": eff_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    content = str((payload.get("message") or {}).get("content") or payload.get("response") or "")
    return _extract_json_object(content)


def _call_heuristic(song_context: dict[str, Any]) -> dict[str, Any]:
    """
    Zero-API-key deterministic advisor combining MusicBrainz, iTunes, Wikipedia text cues,
    and Demucs stem fingerprints using full-band safety rules.
    """
    import fetch_instruments as fi

    song_id = str(song_context.get("song_id") or "")
    fp = dict(song_context.get("stem_fingerprint") or {})
    mb = dict(song_context.get("musicbrainz") or {})
    itunes = dict(song_context.get("itunes") or {})
    wiki = dict(song_context.get("wikipedia") or {})

    disc = fi.recommend_chart_hints_from_discovery(
        song_id=song_id,
        local_meta=dict(song_context.get("local_meta") or {}),
        itunes_info=itunes,
        mb_info=mb,
        stem_fp=fp,
    )
    hints = {k: v for k, v in (disc.get("recommended_hints") or {}).items() if not str(k).startswith("_")}
    notes: list[str] = list(disc.get("reasons") or [])

    text_blob = " ".join(
        filter(
            None,
            [
                song_id,
                str(song_context.get("genre") or ""),
                str(itunes.get("genre") or ""),
                " ".join(str(x) for x in (mb.get("tags") or [])),
                " ".join(str(x) for x in (mb.get("instruments") or [])),
                str(wiki.get("description") or ""),
                str(wiki.get("extract") or ""),
            ],
        )
    ).lower()

    has_stems = bool(fp.get("stem_dir_exists"))
    d_rms = float(fp.get("drums_rms", 0.0))
    v_rms = float(fp.get("vocals_rms", 0.0))
    g_rms = float(fp.get("guitar_rms", 0.0))
    p_rms = float(fp.get("piano_rms", 0.0))
    o_rms = float(fp.get("other_rms", 0.0))
    b_sub = float(fp.get("bass_sub180_p95", 0.0))
    is_drumless = bool(fp.get("is_drumless", False))

    # Full-band safeguard: never suggest acoustic rhythm_split when real drums are present.
    if hints.get("bass") == "rhythm_split" and has_stems and not is_drumless and d_rms >= 0.015:
        hints.pop("bass", None)
        if hints.get("profile") == "acoustic_duo":
            hints.pop("profile", None)
        notes.append(f"kept full-band guitar/bass separation (active drums_rms={d_rms:.4f})")

    is_orchestral = any(
        kw in text_blob
        for kw in ("symphony", "orchestral", "orchestra", "philharmonic", "choir", "choral", "timpani")
    )
    if is_orchestral and (not has_stems or (p_rms + o_rms) >= 0.015):
        hints["orchestral_drums"] = True
        hints["choral_harmonies"] = True
        notes.append("orchestral/choral credits or text cues detected")

    if "banjo" in text_blob and (not has_stems or g_rms >= 0.015):
        hints["profile"] = "folk_banjo"
        notes.append("banjo cue detected in metadata/references")

    is_inst_cue = any(kw in text_blob for kw in ("instrumental", "overture"))
    if has_stems and v_rms < 0.0020:
        hints["vocals"] = False
        notes.append(f"near-silent vocal stem (vocals_rms={v_rms:.4f})")
    elif is_inst_cue and (not has_stems or v_rms < 0.015):
        hints["vocals"] = False
        notes.append("instrumental cue confirmed by quiet vocals")

    # Vintage mono rock 'n' roll (weak sub-bass + hot guitar solo + full drums) benefits from gentle lead emphasis
    year_str = str(song_context.get("year") or "")
    is_vintage_rock = bool(
        year_str.isdigit()
        and int(year_str) <= 1972
        and any(kw in text_blob for kw in ("rock and roll", "rock 'n' roll", "motown", "guitar solo", "chuck berry"))
    )
    if has_stems and not is_drumless and d_rms >= 0.015 and g_rms >= 0.030 and b_sub < 0.003:
        hints.setdefault("profile", "full_band")
        if is_vintage_rock:
            hints["guitar_dial"] = 6
            notes.append("vintage mono full-band recording: preserved full-band profile and nudged guitar_dial=6")
        else:
            notes.append("full-band recording with thin sub-bass: preserved full-band profile")

    confidence = 0.78 if (has_stems and (song_context.get("artist") or wiki.get("ok") or mb.get("ok"))) else (
        0.68 if has_stems else 0.55
    )

    rationale = "; ".join(notes[:4]) if notes else "Standard full-band stem fingerprint; no special overrides needed."
    return {
        "metadata": {
            "artist": str(song_context.get("artist") or ""),
            "title": str(song_context.get("title") or song_id),
            "album": str(song_context.get("album") or ""),
            "year": year_str,
            "genre_ini": str(song_context.get("genre") or ""),
        },
        "hints": hints,
        "confidence": confidence,
        "rationale": rationale,
        "arrangement_notes": notes,
    }


def run_backend(
    song_context: dict[str, Any],
    *,
    backend: str = "auto",
    model: str = "",
    offline: bool = False,
) -> tuple[str, dict[str, Any]]:
    """
    Dispatch advice generation to Gemini, OpenAI, Ollama, or heuristic fallback.
    Returns `(resolved_backend_name, raw_advice_dict)`.
    """
    req_backend = str(backend or "auto").strip().lower()
    if req_backend == "heuristic":
        return "heuristic", _call_heuristic(song_context)

    if req_backend == "gemini":
        return "gemini", _call_gemini(song_context, model=model)
    if req_backend == "openai":
        return "openai", _call_openai(song_context, model=model)
    if req_backend == "ollama":
        return "ollama", _call_ollama(song_context, model=model)

    if req_backend != "auto":
        raise ValueError(f"Unknown AI advisor backend: '{req_backend}'")

    # Auto mode: cascade through configured/reachable providers -> heuristic fallback
    candidates: list[tuple[str, Any]] = []
    if not offline:
        if (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip():
            candidates.append(("gemini", lambda: _call_gemini(song_context, model=model)))
        if (os.environ.get("OPENAI_API_KEY") or "").strip():
            candidates.append(("openai", lambda: _call_openai(song_context, model=model)))
    if _probe_ollama():
        candidates.append(("ollama", lambda: _call_ollama(song_context, model=model)))

    fallback_notes: list[str] = []
    for cand_name, cand_fn in candidates:
        try:
            return cand_name, cand_fn()
        except Exception as exc:
            fallback_notes.append(f"{cand_name} fallback: {exc}")

    res = _call_heuristic(song_context)
    if fallback_notes:
        res.setdefault("arrangement_notes", []).extend(fallback_notes)
    return "heuristic", res
