"""
Standalone Automated Guitar, Bass, 5-Lane Keys & 25-Key Pro Keys Playability QA (`fret_keys_qa`).

Strict leaf package: imports only Python stdlib, `mido`, `numpy`, and `charting_rules_and_profiles`
so the 17-module root DAG remains 100% acyclic.
"""

from __future__ import annotations

from fret_keys_qa.evaluator import (
    evaluate_5lane_keys_playability,
    evaluate_bass_playability,
    evaluate_fret_and_keys_playability,
    evaluate_guitar_playability,
    evaluate_pro_keys_playability,
    run_fret_keys_benchmark_suite,
)
from fret_keys_qa.guitar_sim import (
    evaluate_triad_candidate,
    simulate_guitar_playability,
)
from fret_keys_qa.highway_strip import (
    render_5lane_highway_strip,
    render_pro_keys_strip,
)
from fret_keys_qa.keys_5lane_sim import simulate_5lane_keys_playability
from fret_keys_qa.midi_utils import (
    DIFF_PITCH_BASES,
    ILLEGAL_BLACK_KEY_SHIFTS,
    LANE_NAMES,
    PRO_KEYS_TRACK_BY_DIFF,
    build_tempo_and_meter,
    decode_5lane_onsets,
    fmt_mmss,
    midi_note_name,
    parse_5lane_midi,
    parse_pro_keys_midi,
)
from fret_keys_qa.pro_keys_sim import (
    RH_SPAN_WU,
    is_black_key,
    key_x_wu,
    simulate_pro_keys_playability,
)

__all__ = [
    "DIFF_PITCH_BASES",
    "ILLEGAL_BLACK_KEY_SHIFTS",
    "LANE_NAMES",
    "PRO_KEYS_TRACK_BY_DIFF",
    "RH_SPAN_WU",
    "build_tempo_and_meter",
    "decode_5lane_onsets",
    "evaluate_5lane_keys_playability",
    "evaluate_bass_playability",
    "evaluate_fret_and_keys_playability",
    "evaluate_guitar_playability",
    "evaluate_pro_keys_playability",
    "evaluate_triad_candidate",
    "fmt_mmss",
    "is_black_key",
    "key_x_wu",
    "midi_note_name",
    "parse_5lane_midi",
    "parse_pro_keys_midi",
    "render_5lane_highway_strip",
    "render_pro_keys_strip",
    "run_fret_keys_benchmark_suite",
    "simulate_5lane_keys_playability",
    "simulate_guitar_playability",
    "simulate_pro_keys_playability",
]
