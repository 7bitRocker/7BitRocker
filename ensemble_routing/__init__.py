"""
7-Bit Rocker Orchestral / Non-Traditional Ensemble Routing & Group-Play Percussion Assist.

Strictly leaf-pure package (imports only Python stdlib, scientific/audio libs, `pytakt`,
and `charting_rules_and_profiles`) so the 17-module AutoCharter root DAG remains 100% acyclic.
"""

from __future__ import annotations

from ensemble_routing.drum_assist import (
    apply_group_play_drum_assist,
    classify_drum_activity,
    smooth_cymbal_jitter_and_sticking_edges,
)
from ensemble_routing.stem_router import (
    DEFORMER_GRANULAR_STEMS,
    ENSEMBLE_ROUTER_VERSION,
    has_deformer_granular_stems,
    is_vowel_heavy_lrc,
    prepare_ensemble_analysis_stems,
    resolve_remote_endpoint_for_model,
)

__all__ = [
    "DEFORMER_GRANULAR_STEMS",
    "ENSEMBLE_ROUTER_VERSION",
    "apply_group_play_drum_assist",
    "classify_drum_activity",
    "has_deformer_granular_stems",
    "is_vowel_heavy_lrc",
    "prepare_ensemble_analysis_stems",
    "resolve_remote_endpoint_for_model",
    "smooth_cymbal_jitter_and_sticking_edges",
]
