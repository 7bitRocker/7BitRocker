"""
Automated Drum Playability QA, Virtual Drummer Simulator, Audio-Fidelity Auditor,
Golden-Chart Comparator & Headphones Drum-Preview Synthesizer (`drum_qa`).

Strict leaf package: imports only Python stdlib, third-party scientific/MIDI libs,
and `charting_rules_and_profiles` so the 17-module root DAG stays 100% acyclic.
"""

from __future__ import annotations

from drum_qa.audio_fidelity import (
    audit_drum_audio_fidelity,
    audit_drum_groove_coherence,
)
from drum_qa.highway_strip import render_drum_highway_strip
from drum_qa.midi_utils import (
    ALL_HAND_ZONES,
    ZONE_COLOR_LANE,
    ZONE_COORDS,
    ZONE_CRASH_G,
    ZONE_HAT_Y,
    ZONE_IS_CYMBAL,
    ZONE_LABELS,
    ZONE_RIDE_B,
    ZONE_SNARE,
    ZONE_TOM_B,
    ZONE_TOM_G,
    ZONE_TOM_Y,
    decode_difficulty_pro_onsets,
    extract_midi_from_stfs_con,
    is_stfs_con_file,
    parse_drum_midi,
)
from drum_qa.preview_synth import build_dry_drum_kit, synthesize_drum_preview
from drum_qa.reference_bench import (
    compare_drums_to_reference,
    discover_drum_gold_standards,
    evaluate_drum_playability_core as evaluate_drum_playability,
    run_drum_benchmark_suite,
)
from drum_qa.sticking_sim import simulate_drum_sticking

__all__ = [
    "ALL_HAND_ZONES",
    "ZONE_COLOR_LANE",
    "ZONE_COORDS",
    "ZONE_CRASH_G",
    "ZONE_HAT_Y",
    "ZONE_IS_CYMBAL",
    "ZONE_LABELS",
    "ZONE_RIDE_B",
    "ZONE_SNARE",
    "ZONE_TOM_B",
    "ZONE_TOM_G",
    "ZONE_TOM_Y",
    "audit_drum_audio_fidelity",
    "audit_drum_groove_coherence",
    "build_dry_drum_kit",
    "compare_drums_to_reference",
    "decode_difficulty_pro_onsets",
    "discover_drum_gold_standards",
    "evaluate_drum_playability",
    "extract_midi_from_stfs_con",
    "is_stfs_con_file",
    "parse_drum_midi",
    "render_drum_highway_strip",
    "run_drum_benchmark_suite",
    "simulate_drum_sticking",
    "synthesize_drum_preview",
]
