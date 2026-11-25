"""Optional, removable AI Song Advisor add-on for 7-Bit Rocker / AutoCharter."""
from __future__ import annotations

from .advisor import (
    DEFAULT_ADVICE_CACHE_PATH,
    advise_song,
    apply_advice_to_album_files,
    apply_advice_to_job,
    clear_ai_entries,
    format_advice_card,
    has_manual_chart_hint,
)
from .backends import run_backend
from .context import gather_song_context, query_wikipedia_song_summary
from .schema import (
    ADDON_VERSION,
    AI_DIAL_MAX,
    AI_DIAL_MIN,
    AI_SOURCE_TAG,
    DEFAULT_MIN_CONFIDENCE,
    sanitize_and_veto_advice,
)

__all__ = [
    "ADDON_VERSION",
    "AI_DIAL_MAX",
    "AI_DIAL_MIN",
    "AI_SOURCE_TAG",
    "DEFAULT_ADVICE_CACHE_PATH",
    "DEFAULT_MIN_CONFIDENCE",
    "advise_song",
    "apply_advice_to_album_files",
    "apply_advice_to_job",
    "clear_ai_entries",
    "format_advice_card",
    "gather_song_context",
    "has_manual_chart_hint",
    "query_wikipedia_song_summary",
    "run_backend",
    "sanitize_and_veto_advice",
]
