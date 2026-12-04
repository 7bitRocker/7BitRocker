"""Pluggable LLM (Gemini, OpenAI, Ollama) and zero-key heuristic backends for AI Song Advisor."""
from __future__ import annotations

import json
import os
import re
from typing import Any

import requests

from .schema import ADVICE_JSON_SCHEMA, sanitize_and_veto_advice

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
NEON_GEMINI_MODEL = "gemini-4-neon"
AUTO_ESCALATE_CONFIDENCE = 0.78
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "llama3.2"
VALID_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
DEFAULT_DOTENV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    ".env",
)


_DOTENV_CACHE: dict[tuple[str, int, int], dict[str, str]] = {}


def _load_dotenv_map(dotenv_path: str | None = None) -> dict[str, str]:
    """Parse key=value pairs from `.env` without mutating `os.environ` (stat-cached)."""
    path = dotenv_path or DEFAULT_DOTENV_PATH
    if not path or not os.path.isfile(path):
        return {}
    cache_key: tuple[str, int, int] | None = None
    try:
        st = os.stat(path)
        cache_key = (os.path.normcase(os.path.abspath(path)), int(st.st_mtime_ns), int(st.st_size))
        cached = _DOTENV_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)
    except OSError:
        cache_key = None
    out: dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                if not key:
                    continue
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                    val = val[1:-1]
                elif " #" in val:
                    val = val.split(" #", 1)[0].strip()
                out[key] = val
    except Exception:
        return {}
    if cache_key is not None:
        if len(_DOTENV_CACHE) > 64:
            _DOTENV_CACHE.clear()
        _DOTENV_CACHE[cache_key] = dict(out)
    return out


def _get_config_value(key: str, dotenv_path: str | None = None) -> str:
    """Resolve config key from `os.environ` first, then gitignored `.env`."""
    env_val = (os.environ.get(key) or "").strip()
    if env_val:
        return env_val
    return (_load_dotenv_map(dotenv_path).get(key) or "").strip()

SYSTEM_PROMPT = (
    "You are an expert rhythm-game charter and music archivist advising AutoCharter (7-Bit Rocker, RB3/YARG MIDI). "
    "Given verified song metadata, web liner/reference context, and measured Demucs 6-stem acoustic fingerprints, "
    "recommend conservative, high-precision routing hints (`chart_hints.json` fields) and clean metadata. "
    "RULES:\n"
    "1. Audio stem evidence ALWAYS outranks prior beliefs about a studio lineup.\n"
    "2. Keep `profile` strictly for structural routing (`full_band`, `guitar_band_no_keys`, `acoustic_duo`, "
    "`piano_ballad`, `two_handed_keys`, `synth_heavy`), and put musical style in `genre` "
    "(`indie_rock`, `folk_banjo`, `classic_rock`, `keys_indie`). Use `guitar_voice` (`auto`, `lead_priority`, "
    "`rhythm_pocket`, `left`, `right`) to spotlight vintage mono/surf/twin-guitar leads (`lead_priority`), "
    "Motown/soul/funk/ska/reggae Beat 2 & 4 pocket chops (`rhythm_pocket`), or panned lead sides (`left`/`right`).\n"
    "3. Never set `bass='rhythm_split'` if `drums_rms >= 0.015` (full-band tracks with upright/thin mono bass still keep drums).\n"
    "4. Never set `bass='standard'` on thin mono bass stems (`bass_rms < 0.010` or `bass_sub180_p95 < 0.006`) so AutoCharter's full-band bass fallback remains enabled.\n"
    "5. Never set `vocals=false` if `vocals_rms >= 0.025`, and never set `drums=false` if `drums_rms >= 0.015`. "
    "Setting `keys=false` is safe for sparse auxiliary cameo piano (`transkun_piano_notes < 75` or `< 18%` active bars); "
    "for sparse cameo piano (e.g., vintage rock-n-roll with brief piano fills), ALWAYS use `profile='full_band'` "
    "with `keys=false` rather than `profile='guitar_band_no_keys'`, reserving `guitar_band_no_keys` strictly for "
    "recordings with zero keyboards/horns/strings so piano/other stays isolated in `song.ogg` without folding into `PART GUITAR`.\n"
    "6. Leave all difficulty dials (`guitar_dial`, `bass_dial`, `drums_dial`, `keys_dial`, `pro_keys_dial`) as null "
    "so AutoCharter's closed-loop AutoDial manages perceptual density cleanly.\n"
    "7. Omit uncertain hint keys as null rather than guessing, and report honest `confidence` in [0.0, 1.0].\n"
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


def _extract_year_int(raw_year: Any) -> int | None:
    """Parse a 4-digit release year when present."""
    m = re.search(r"(19\d{2}|20\d{2})", str(raw_year or ""))
    return int(m.group(1)) if m else None


def select_gemini_model_for_song(
    song_context: dict[str, Any],
    requested_model: str = "",
    requested_thinking: str = "",
) -> tuple[str, str, list[str]]:
    """
    Choose between `gemini-4-hydrogen` (fast/low-cost default) and `gemini-4-neon`
    (deep reasoning for complex mixes) when `model='auto'`, or honor explicit overrides.
    """
    raw_m = (requested_model or _get_config_value("GEMINI_ADVISOR_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    raw_t = (requested_thinking or _get_config_value("GEMINI_THINKING_LEVEL") or "").strip().lower()
    explicit_t = raw_t if raw_t in VALID_THINKING_LEVELS else ""

    if raw_m.lower() != "auto":
        return raw_m, explicit_t, [f"explicit model={raw_m}"]

    fp = dict(song_context.get("stem_fingerprint") or {})
    has_stems = bool(fp.get("stem_dir_exists"))
    is_drumless = bool(fp.get("is_drumless", False))
    is_dual_duo = bool(fp.get("is_dual_guitar_or_bassless_duo", False))
    is_acoustic_thumb_bass = bool(fp.get("is_acoustic_thumb_bass", False))
    is_ghost_piano = bool(fp.get("is_ghost_piano", False))

    d_rms = float(fp.get("drums_rms", 0.0))
    g_rms = float(fp.get("guitar_rms", 0.0))
    b_rms = float(fp.get("bass_rms", 0.0))
    b_sub = float(fp.get("bass_sub180_p95", 0.0))
    p_rms = float(fp.get("piano_rms", 0.0))
    o_rms = float(fp.get("other_rms", 0.0))
    g_decorr = float(fp.get("guitar_stereo_decorr", 0.0))
    g_side_mid = float(fp.get("guitar_side_mid_ratio", 0.0))

    itunes = dict(song_context.get("itunes") or {})
    mb = dict(song_context.get("musicbrainz") or {})
    wiki = dict(song_context.get("wikipedia") or {})
    artist = str(song_context.get("artist") or "").strip()
    year_int = _extract_year_int(song_context.get("year"))
    text_blob = " ".join(
        filter(
            None,
            [
                str(song_context.get("song_id") or ""),
                str(song_context.get("title") or ""),
                str(song_context.get("genre") or ""),
                str(itunes.get("genre") or ""),
                " ".join(str(x) for x in (mb.get("tags") or [])),
                str(wiki.get("description") or ""),
                str(wiki.get("extract") or ""),
            ],
        )
    ).lower()

    reasons: list[str] = []
    if (
        has_stems
        and not is_drumless
        and d_rms >= 0.015
        and g_rms >= 0.025
        and (b_rms < 0.010 or b_sub < 0.006 or (year_int is not None and year_int <= 1972))
    ):
        reasons.append("vintage/thin-bass full-band mix")

    if has_stems and (
        is_dual_duo
        or is_acoustic_thumb_bass
        or (g_rms >= 0.035 and 0.15 <= g_decorr <= 0.45 and g_side_mid >= 0.35)
    ):
        reasons.append("dual-guitar/asymmetric stereo mix")

    has_cues = any(
        kw in text_blob
        for kw in ("medley", "overture", "orchestra", "symphony", "unplugged", "live", "instrumental")
    )
    if (
        has_stems
        and (
            (not is_ghost_piano and 0.008 <= p_rms <= 0.025 and g_rms >= 0.020)
            or (o_rms >= 0.025 and o_rms >= 0.9 * max(g_rms, 1e-6))
        )
    ) or has_cues:
        reasons.append("borderline keys/arrangement complexity")

    if (not artist) or (not itunes.get("ok") and not mb.get("ok") and not wiki.get("ok")):
        reasons.append("sparse reference metadata")

    if reasons:
        return NEON_GEMINI_MODEL, (explicit_t or "medium"), reasons
    return DEFAULT_GEMINI_MODEL, (explicit_t or "low"), ["clean modern full-band mix -> fast hydrogen"]


def _call_gemini_single(
    song_context: dict[str, Any],
    *,
    api_key: str,
    model: str,
    thinking_level: str = "",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Execute a single Gemini Interactions API query with Search grounding and free-tier fallback."""
    eff_model = model.strip() or DEFAULT_GEMINI_MODEL
    eff_thinking = thinking_level.strip().lower()
    gen_cfg = {"thinking_level": eff_thinking} if eff_thinking in VALID_THINKING_LEVELS else None
    prompt = build_advisor_prompt(song_context)
    req_format = {
        "type": "text",
        "mime_type": "application/json",
        "schema": ADVICE_JSON_SCHEMA,
    }

    try:
        from google import genai  # type: ignore
    except ImportError:
        genai = None

    def _invoke(use_search: bool) -> dict[str, Any]:
        if genai is not None:
            client = genai.Client(api_key=api_key)
            sdk_kwargs: dict[str, Any] = {
                "model": eff_model,
                "system_instruction": SYSTEM_PROMPT,
                "input": prompt,
                "response_format": req_format,
                "store": False,
            }
            if use_search:
                sdk_kwargs["tools"] = [{"type": "google_search"}]
            if gen_cfg:
                sdk_kwargs["generation_config"] = gen_cfg
            interaction = client.interactions.create(**sdk_kwargs)
            return _extract_json_object(interaction.output_text or "")

        body: dict[str, Any] = {
            "model": eff_model,
            "system_instruction": SYSTEM_PROMPT,
            "input": prompt,
            "response_format": req_format,
            "store": False,
        }
        if use_search:
            body["tools"] = [{"type": "google_search"}]
        if gen_cfg:
            body["generation_config"] = gen_cfg
        resp = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
                "Api-Revision": "2026-05-20",
            },
            json=body,
            timeout=timeout,
        )
        resp.raise_for_status()
        raw_txt = _extract_interactions_rest_text(resp.json())
        return _extract_json_object(raw_txt)

    try:
        return _invoke(use_search=True)
    except Exception:
        out = _invoke(use_search=False)
        notes = list(out.get("arrangement_notes") or []) if isinstance(out.get("arrangement_notes"), list) else []
        notes.append("gemini ran without google_search grounding (free-tier fallback)")
        out["arrangement_notes"] = notes
        return out


def _call_gemini(
    song_context: dict[str, Any],
    *,
    model: str = "",
    thinking_level: str = "",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """
    Call Gemini API via Interactions API (`gemini-4-hydrogen` default, `gemini-4-neon`,
    or `auto` smart Hydrogen <-> Neon router with confidence/veto escalation).
    """
    api_key = (_get_config_value("GEMINI_API_KEY") or _get_config_value("GOOGLE_API_KEY")).strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")

    raw_req = (model or _get_config_value("GEMINI_ADVISOR_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    is_auto = raw_req.lower() == "auto"
    chosen_model, chosen_thinking, reasons = select_gemini_model_for_song(
        song_context,
        requested_model=model,
        requested_thinking=thinking_level,
    )

    if not is_auto:
        out = _call_gemini_single(
            song_context,
            api_key=api_key,
            model=chosen_model,
            thinking_level=chosen_thinking,
            timeout=timeout,
        )
        out["_resolved_model"] = chosen_model
        out["_routing_reasons"] = reasons
        return out

    if chosen_model == NEON_GEMINI_MODEL:
        try:
            out = _call_gemini_single(
                song_context,
                api_key=api_key,
                model=NEON_GEMINI_MODEL,
                thinking_level=chosen_thinking,
                timeout=timeout,
            )
            out["_resolved_model"] = NEON_GEMINI_MODEL
            out["_routing_reasons"] = reasons
            return out
        except Exception:
            fallback_t = thinking_level if thinking_level in VALID_THINKING_LEVELS else "medium"
            out = _call_gemini_single(
                song_context,
                api_key=api_key,
                model=DEFAULT_GEMINI_MODEL,
                thinking_level=fallback_t,
                timeout=timeout,
            )
            notes = list(out.get("arrangement_notes") or []) if isinstance(out.get("arrangement_notes"), list) else []
            notes.append("neon unavailable on API tier; fell back to gemini-4-hydrogen")
            out["arrangement_notes"] = notes
            out["_resolved_model"] = DEFAULT_GEMINI_MODEL
            out["_routing_reasons"] = reasons + ["fallback->hydrogen"]
            return out

    out = _call_gemini_single(
        song_context,
        api_key=api_key,
        model=DEFAULT_GEMINI_MODEL,
        thinking_level=chosen_thinking,
        timeout=timeout,
    )
    sanitized = sanitize_and_veto_advice(out, stem_fp=song_context.get("stem_fingerprint"))
    if sanitized["confidence"] < AUTO_ESCALATE_CONFIDENCE or sanitized["vetoes"]:
        esc_t = thinking_level if thinking_level in VALID_THINKING_LEVELS else "medium"
        try:
            neon_out = _call_gemini_single(
                song_context,
                api_key=api_key,
                model=NEON_GEMINI_MODEL,
                thinking_level=esc_t,
                timeout=timeout,
            )
            notes = (
                list(neon_out.get("arrangement_notes") or [])
                if isinstance(neon_out.get("arrangement_notes"), list)
                else []
            )
            notes.append("auto-escalated gemini-4-hydrogen -> gemini-4-neon (low confidence or stem veto)")
            neon_out["arrangement_notes"] = notes
            neon_out["_resolved_model"] = NEON_GEMINI_MODEL
            neon_out["_routing_reasons"] = reasons + ["escalated->neon"]
            return neon_out
        except Exception:
            notes = list(out.get("arrangement_notes") or []) if isinstance(out.get("arrangement_notes"), list) else []
            notes.append("auto-escalation to gemini-4-neon unavailable; kept gemini-4-hydrogen")
            out["arrangement_notes"] = notes

    out["_resolved_model"] = DEFAULT_GEMINI_MODEL
    out["_routing_reasons"] = reasons
    return out


def _call_openai(
    song_context: dict[str, Any],
    *,
    model: str = "",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Call OpenAI Chat Completions (or compatible `OPENAI_BASE_URL`) with JSON object output."""
    api_key = _get_config_value("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    base_url = (_get_config_value("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    eff_model = (model or _get_config_value("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip()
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
    return (_get_config_value("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")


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
    eff_model = (model or _get_config_value("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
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
        hints["genre"] = "folk_banjo"
        notes.append("banjo cue detected in metadata/references")

    is_inst_cue = any(kw in text_blob for kw in ("instrumental", "overture"))
    if has_stems and v_rms < 0.0020:
        hints["vocals"] = False
        notes.append(f"near-silent vocal stem (vocals_rms={v_rms:.4f})")
    elif is_inst_cue and (not has_stems or v_rms < 0.015):
        hints["vocals"] = False
        notes.append("instrumental cue confirmed by quiet vocals")

    # Vintage mono/stereo rock 'n' roll & surf vs. Motown/funk pocket comping:
    # steer orthogonal `genre` + `guitar_voice` without bumping `guitar_dial` (which disables AutoDial).
    year_str = str(song_context.get("year") or "")
    is_pocket_comp_style = any(
        kw in text_blob
        for kw in ("motown", "smokey robinson", "funk", "soul", "ska", "reggae", "r&b")
    )
    is_vintage_rock = bool(
        year_str.isdigit()
        and int(year_str) <= 1972
        and (
            is_pocket_comp_style
            or any(
                kw in text_blob
                for kw in (
                    "rock and roll",
                    "rock 'n' roll",
                    "rock & roll",
                    "surf rock",
                    "rockabilly",
                    "guitar solo",
                    "chuck berry",
                    "ventures",
                )
            )
        )
    )
    is_electric_guitar_instrumental = bool(
        has_stems
        and not is_drumless
        and v_rms < 0.0020
        and d_rms >= 0.015
        and g_rms >= 0.045
        and p_rms < 0.006
    )
    if is_electric_guitar_instrumental:
        hints["vocals"] = False
        hints.setdefault("profile", "full_band")
        hints.setdefault("genre", "classic_rock")
        hints.setdefault("guitar_voice", "lead_priority")
        notes.append("instrumental electric-guitar spotlight: kept full_band profile, classic_rock genre, guitar_voice=lead_priority")
    elif is_pocket_comp_style and has_stems and not is_drumless and d_rms >= 0.015 and g_rms >= 0.012:
        hints.setdefault("profile", "full_band")
        hints.setdefault("guitar_voice", "rhythm_pocket")
        notes.append("pocket-comping mix (Motown/soul/funk/ska): set guitar_voice=rhythm_pocket")
    elif has_stems and not is_drumless and d_rms >= 0.015 and g_rms >= 0.030 and b_sub < 0.006:
        hints.setdefault("profile", "full_band")
        if is_vintage_rock:
            hints.setdefault("genre", "classic_rock")
            hints.setdefault("guitar_voice", "lead_priority")
            notes.append("vintage full-band recording: set classic_rock genre and guitar_voice=lead_priority")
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
    thinking_level: str = "",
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
        return "gemini", _call_gemini(song_context, model=model, thinking_level=thinking_level)
    if req_backend == "openai":
        return "openai", _call_openai(song_context, model=model)
    if req_backend == "ollama":
        return "ollama", _call_ollama(song_context, model=model)

    if req_backend != "auto":
        raise ValueError(f"Unknown AI advisor backend: '{req_backend}'")

    # Auto mode: cascade through configured/reachable providers -> heuristic fallback
    candidates: list[tuple[str, Any]] = []
    if not offline:
        if _get_config_value("GEMINI_API_KEY") or _get_config_value("GOOGLE_API_KEY"):
            candidates.append(("gemini", lambda: _call_gemini(song_context, model=model, thinking_level=thinking_level)))
        if _get_config_value("OPENAI_API_KEY"):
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
        res["_transient_fallback"] = True
    return "heuristic", res
