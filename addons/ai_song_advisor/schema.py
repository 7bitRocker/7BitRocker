"""Schema definition, sanitization, dial bounds, and audio-evidence veto rails for AI Song Advisor."""
from __future__ import annotations

from typing import Any

ADDON_VERSION = "0.1.0"
AI_SOURCE_TAG = "ai_song_advisor"
DEFAULT_MIN_CONFIDENCE = 0.60
AI_DIAL_MIN = 4
AI_DIAL_MAX = 7

VALID_PROFILES: frozenset[str] = frozenset(
    {
        "auto",
        "full_band",
        "guitar_band_no_keys",
        "acoustic_duo",
        "piano_ballad",
        "two_handed_keys",
        "synth_heavy",
    }
)
VALID_GENRES: frozenset[str] = frozenset(
    {
        "auto",
        "indie_rock",
        "folk_banjo",
        "classic_rock",
        "keys_indie",
    }
)
VALID_GUITAR_VOICES: frozenset[str] = frozenset(
    {
        "auto",
        "lead_priority",
        "rhythm_pocket",
        "left",
        "right",
    }
)
VALID_PRESETS: frozenset[str] = frozenset(
    {
        "guitar_band_instrumental",
        "piano_instrumental",
        "folk_piano_guitar_merge",
        "piano_ballad_two_handed",
        "acoustic_duo_merge",
    }
)
VALID_BASS_MODES: tuple[Any, ...] = ("auto", "standard", "rhythm_split", False)
VALID_KEYS_MODES: tuple[Any, ...] = ("auto", "standard", "two_handed_boost", "synth_lead", False)
VALID_DIAL_KEYS: tuple[str, ...] = (
    "guitar_dial",
    "bass_dial",
    "drums_dial",
    "keys_dial",
    "pro_keys_dial",
)
VALID_METADATA_KEYS: tuple[str, ...] = ("artist", "title", "album", "year", "genre_ini")

ADVICE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "metadata": {
            "type": "object",
            "properties": {
                "artist": {"type": "string"},
                "title": {"type": "string"},
                "album": {"type": "string"},
                "year": {"type": "string"},
                "genre_ini": {"type": "string"},
            },
            "required": ["artist", "title", "album", "year", "genre_ini"],
        },
        "hints": {
            "type": "object",
            "properties": {
                "profile": {"type": "string"},
                "genre": {"type": ["string", "null"]},
                "guitar_voice": {"type": ["string", "null"]},
                "preset": {"type": ["string", "null"]},
                "drums": {"type": ["boolean", "string", "null"]},
                "guitar": {"type": ["boolean", "null"]},
                "bass": {"type": ["boolean", "string", "null"]},
                "keys": {"type": ["boolean", "string", "null"]},
                "vocals": {"type": ["boolean", "string", "null"]},
                "guitar_merge_other": {"type": ["boolean", "null"]},
                "synth_to_guitar": {"type": ["boolean", "null"]},
                "orchestral_drums": {"type": ["boolean", "null"]},
                "choral_harmonies": {"type": ["boolean", "null"]},
                "guitar_dial": {"type": ["integer", "null"]},
                "bass_dial": {"type": ["integer", "null"]},
                "drums_dial": {"type": ["integer", "null"]},
                "keys_dial": {"type": ["integer", "null"]},
                "pro_keys_dial": {"type": ["integer", "null"]},
            },
        },
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
        "arrangement_notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["metadata", "hints", "confidence", "rationale", "arrangement_notes"],
}


def _coerce_optional_bool(val: Any) -> bool | None:
    """Convert loose JSON values into `bool` or `None` when unambiguous."""
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0", "disabled"):
            return False
    return None


def _coerce_mode_value(val: Any, valid_modes: tuple[Any, ...]) -> Any:
    """Normalize boolean/string instrument mode values against `valid_modes`."""
    if val is None:
        return None
    if isinstance(val, bool):
        if val is False and False in valid_modes:
            return False
        if val is True:
            return "standard"
        return None
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("false", "disabled", "off", "no") and False in valid_modes:
            return False
        if s in ("true", "standard", "on"):
            return "standard"
        if s in valid_modes:
            return s
    return None


def _sanitize_metadata(raw_meta: Any) -> dict[str, str]:
    """Extract clean non-empty metadata strings within allowed keys."""
    if not isinstance(raw_meta, dict):
        return {}
    out: dict[str, str] = {}
    for key in VALID_METADATA_KEYS:
        val = raw_meta.get(key)
        if val is None:
            continue
        s = str(val).strip()
        if s and s.lower() not in ("unknown", "unknown artist", "n/a", "null"):
            if key == "year":
                digits = "".join(ch for ch in s if ch.isdigit())
                if len(digits) >= 4:
                    out[key] = digits[:4]
            else:
                out[key] = s
    return out


def _sanitize_raw_hints(raw_hints: Any) -> dict[str, Any]:
    """Validate allowed hint keys, normalize modes, and clamp dials into `[4, 7]`."""
    if not isinstance(raw_hints, dict):
        return {}
    clean: dict[str, Any] = {}

    prof = raw_hints.get("profile")
    if isinstance(prof, str):
        p_norm = prof.strip().lower()
        if p_norm in VALID_PROFILES:
            if p_norm != "auto":
                clean["profile"] = p_norm
        elif p_norm in VALID_GENRES and p_norm != "auto":
            clean["genre"] = p_norm

    genre_val = raw_hints.get("genre")
    if isinstance(genre_val, str) and genre_val.strip().lower() in VALID_GENRES:
        g_norm = genre_val.strip().lower()
        if g_norm != "auto":
            clean["genre"] = g_norm

    gv_val = raw_hints.get("guitar_voice")
    if isinstance(gv_val, str) and gv_val.strip().lower() in VALID_GUITAR_VOICES:
        gv_norm = gv_val.strip().lower()
        if gv_norm != "auto":
            clean["guitar_voice"] = gv_norm

    preset = raw_hints.get("preset")
    if isinstance(preset, str) and preset.strip().lower() in VALID_PRESETS:
        clean["preset"] = preset.strip().lower()

    drums_val = _coerce_optional_bool(raw_hints.get("drums"))
    if drums_val is not None:
        clean["drums"] = drums_val

    guitar_val = _coerce_optional_bool(raw_hints.get("guitar"))
    if guitar_val is not None:
        clean["guitar"] = guitar_val

    bass_val = _coerce_mode_value(raw_hints.get("bass"), VALID_BASS_MODES)
    if bass_val is not None and bass_val != "auto":
        clean["bass"] = bass_val

    keys_val = _coerce_mode_value(raw_hints.get("keys"), VALID_KEYS_MODES)
    if keys_val is not None and keys_val != "auto":
        clean["keys"] = keys_val

    vocals_val = _coerce_optional_bool(raw_hints.get("vocals"))
    if vocals_val is not None:
        clean["vocals"] = vocals_val

    for b_key in ("guitar_merge_other", "synth_to_guitar", "orchestral_drums", "choral_harmonies"):
        b_val = _coerce_optional_bool(raw_hints.get(b_key))
        if b_val is True:
            clean[b_key] = True

    for d_key in VALID_DIAL_KEYS:
        d_raw = raw_hints.get(d_key)
        if d_raw is None or isinstance(d_raw, bool):
            continue
        try:
            d_int = int(round(float(d_raw)))
        except (TypeError, ValueError):
            continue
        d_clamped = max(AI_DIAL_MIN, min(AI_DIAL_MAX, d_int))
        if d_clamped != 5:
            clean[d_key] = d_clamped

    return clean


def sanitize_and_veto_advice(
    raw_advice: dict[str, Any],
    stem_fp: dict[str, Any] | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict[str, Any]:
    """
    Validate LLM or heuristic output against AutoCharter's hint schema and enforce
    audio-evidence veto rails when separated Demucs stem fingerprints are available.
    """
    payload = dict(raw_advice or {})
    metadata = _sanitize_metadata(payload.get("metadata"))
    sanitized_hints = _sanitize_raw_hints(payload.get("hints"))
    vetoes: list[str] = []

    try:
        conf_val = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf_val = 0.0
    confidence = max(0.0, min(1.0, round(conf_val, 3)))

    rationale = str(payload.get("rationale") or "").strip()
    notes_raw = payload.get("arrangement_notes")
    arrangement_notes = (
        [str(x).strip() for x in notes_raw if str(x).strip()]
        if isinstance(notes_raw, list)
        else []
    )

    chart_hints = dict(sanitized_hints)
    fp = dict(stem_fp or {})
    if fp.get("stem_dir_exists"):
        v_rms = float(fp.get("vocals_rms", 0.0))
        d_rms = float(fp.get("drums_rms", 0.0))
        g_rms = float(fp.get("guitar_rms", 0.0))
        p_rms = float(fp.get("piano_rms", 0.0))
        o_rms = float(fp.get("other_rms", 0.0))
        b_rms = float(fp.get("bass_rms", 0.0))
        b_sub = float(fp.get("bass_sub180_p95", 0.0))
        is_drumless = bool(fp.get("is_drumless", False))
        is_ghost_piano = bool(fp.get("is_ghost_piano", False))
        tk_notes = fp.get("transkun_piano_notes")
        p_act_ratio = fp.get("piano_active_bar_ratio")
        # Require positive `tk_notes` (< 75) so missing/unrun Transkun (None, or legacy 0 placeholder on active piano)
        # never falsely disables the piano audio veto rail.
        is_sparse_cameo_piano = bool(
            (tk_notes is not None and 0 < int(tk_notes) < 75)
            or (p_act_ratio is not None and float(p_act_ratio) < 0.18)
        )

        # Resolve implied preset/profile effects so vetoes cannot be bypassed by preset/profile aliases alone
        preset_implied_vocals_false = chart_hints.get("preset") in ("guitar_band_instrumental", "piano_instrumental")
        preset_implied_drums_false = (
            chart_hints.get("preset") == "acoustic_duo_merge"
            or chart_hints.get("profile") in ("acoustic_duo", "piano_ballad")
        )
        preset_implied_keys_boost = (
            chart_hints.get("preset") in ("piano_instrumental", "folk_piano_guitar_merge", "piano_ballad_two_handed")
            or chart_hints.get("profile") in ("piano_ballad", "two_handed_keys")
        )
        preset_implied_keys_false = (
            chart_hints.get("preset") == "guitar_band_instrumental"
            or chart_hints.get("profile") == "guitar_band_no_keys"
        )
        preset_implied_guitar_false = chart_hints.get("profile") == "piano_ballad"

        if (chart_hints.get("vocals") is False or preset_implied_vocals_false) and v_rms >= 0.025:
            chart_hints.pop("vocals", None)
            if preset_implied_vocals_false:
                chart_hints.pop("preset", None)
            vetoes.append(f"vetoed vocals=False (active vocals_rms={v_rms:.4f} >= 0.025)")
        elif chart_hints.get("vocals") is True and v_rms < 0.0020:
            chart_hints.pop("vocals", None)
            vetoes.append(f"vetoed vocals=True (silent vocals_rms={v_rms:.4f} < 0.002)")

        if (chart_hints.get("drums") is False or preset_implied_drums_false) and d_rms >= 0.015 and not is_drumless:
            chart_hints.pop("drums", None)
            if chart_hints.get("preset") == "acoustic_duo_merge":
                chart_hints.pop("preset", None)
            if chart_hints.get("profile") in ("acoustic_duo", "piano_ballad"):
                chart_hints.pop("profile", None)
            vetoes.append(f"vetoed drums=False (active drums_rms={d_rms:.4f} >= 0.015)")

        if chart_hints.get("bass") == "rhythm_split":
            if (not is_drumless and d_rms >= 0.015) or b_sub >= 0.0080:
                chart_hints.pop("bass", None)
                if chart_hints.get("profile") == "acoustic_duo":
                    chart_hints.pop("profile", None)
                if chart_hints.get("preset") == "acoustic_duo_merge":
                    chart_hints.pop("preset", None)
                vetoes.append(
                    f"vetoed bass='rhythm_split' (drums_rms={d_rms:.4f}, bass_sub180_p95={b_sub:.5f})"
                )
        elif chart_hints.get("bass") == "standard" and (b_rms < 0.010 or b_sub < 0.006):
            chart_hints.pop("bass", None)
            vetoes.append(
                f"cleared bass='standard' on thin bass stem (bass_rms={b_rms:.4f}, bass_sub180_p95={b_sub:.5f}) "
                "to preserve full-band bass fallback"
            )

        if (chart_hints.get("keys") == "two_handed_boost" or preset_implied_keys_boost) and p_rms < 0.0035 and o_rms < 0.008:
            chart_hints.pop("keys", None)
            if chart_hints.get("preset") in ("piano_instrumental", "folk_piano_guitar_merge", "piano_ballad_two_handed"):
                chart_hints.pop("preset", None)
            if chart_hints.get("profile") in ("piano_ballad", "two_handed_keys"):
                chart_hints.pop("profile", None)
            vetoes.append(f"vetoed keys='two_handed_boost' (quiet piano_rms={p_rms:.4f}, other_rms={o_rms:.4f})")

        if (chart_hints.get("keys") is False or preset_implied_keys_false) and p_rms >= 0.022 and not is_ghost_piano and not is_sparse_cameo_piano:
            chart_hints.pop("keys", None)
            if chart_hints.get("preset") == "guitar_band_instrumental":
                chart_hints.pop("preset", None)
            if chart_hints.get("profile") == "guitar_band_no_keys":
                chart_hints.pop("profile", None)
            vetoes.append(f"vetoed keys=False (strong piano_rms={p_rms:.4f} >= 0.022)")

        if (
            (chart_hints.get("profile") == "guitar_band_no_keys" or chart_hints.get("preset") == "guitar_band_instrumental")
            and ((p_rms >= 0.006 and not is_ghost_piano) or o_rms >= 0.012)
        ):
            if chart_hints.get("preset") == "guitar_band_instrumental":
                chart_hints.pop("preset", None)
            chart_hints["profile"] = "full_band"
            chart_hints.pop("guitar_merge_other", None)
            if chart_hints.get("keys") is None and is_sparse_cameo_piano:
                chart_hints["keys"] = False
            vetoes.append(
                f"downgraded profile='guitar_band_no_keys' -> 'full_band' "
                f"(active other_rms={o_rms:.4f}, piano_rms={p_rms:.4f}; keys=False preserved without folding into guitar)"
            )

        if (
            (chart_hints.get("guitar_merge_other") is True or chart_hints.get("preset") == "folk_piano_guitar_merge")
            and chart_hints.get("profile") not in ("guitar_band_no_keys", "acoustic_duo")
            and (o_rms >= 0.012 or (p_rms >= 0.006 and not is_ghost_piano))
        ):
            chart_hints.pop("guitar_merge_other", None)
            if chart_hints.get("preset") == "folk_piano_guitar_merge":
                chart_hints.pop("preset", None)
            vetoes.append(
                f"vetoed guitar_merge_other=True (active non-guitar stem other_rms={o_rms:.4f}, piano_rms={p_rms:.4f})"
            )

        if (chart_hints.get("guitar") is False or preset_implied_guitar_false) and g_rms >= 0.020:
            chart_hints.pop("guitar", None)
            if chart_hints.get("profile") == "piano_ballad":
                chart_hints.pop("profile", None)
            vetoes.append(f"vetoed guitar=False (active guitar_rms={g_rms:.4f} >= 0.020)")

    if confidence < float(min_confidence) and chart_hints:
        chart_hints = {}
        vetoes.append(f"cleared chart_hints (confidence={confidence:.2f} < min_confidence={float(min_confidence):.2f})")

    return {
        "addon_version": ADDON_VERSION,
        "source": AI_SOURCE_TAG,
        "metadata": metadata,
        "chart_hints": chart_hints,
        "raw_hints": sanitized_hints,
        "confidence": confidence,
        "rationale": rationale,
        "arrangement_notes": arrangement_notes,
        "vetoes": vetoes,
    }
