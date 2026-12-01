"""
CLI entrypoint for `python -m fret_keys_qa <notes.mid_or_dir>`.
"""

from __future__ import annotations

import argparse
import os
import sys

from fret_keys_qa.evaluator import evaluate_fret_and_keys_playability


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Virtual Guitarist & Keyboardist Playability QA (7-Bit Rocker)",
    )
    parser.add_argument("target", help="Path to notes.mid or song directory containing notes.mid")
    parser.add_argument(
        "--difficulty",
        default="Expert",
        choices=("Expert", "Hard", "Medium", "Easy"),
        help="Difficulty to audit (default: Expert)",
    )
    parser.add_argument(
        "--emhx",
        action="store_true",
        help="Also summarize Hard/Medium/Easy reduction playability",
    )
    parser.add_argument(
        "--two-hand-pro-keys",
        action="store_true",
        help="Allow 2-hand splits on 25-Key Pro Keys",
    )
    parser.add_argument(
        "--strips",
        action="store_true",
        help="Print compact ASCII highway & fingering strips for flagged hotspot bars",
    )
    ns = parser.parse_args(argv)

    midi_path = ns.target
    if os.path.isdir(midi_path):
        midi_path = os.path.join(midi_path, "notes.mid")
    if not os.path.isfile(midi_path):
        print(f"ERROR: MIDI file not found: {midi_path}", file=sys.stderr)
        return 1

    rep = evaluate_fret_and_keys_playability(
        midi_path,
        difficulty=ns.difficulty,
        include_emhx=ns.emhx,
        two_hand_pro_keys=ns.two_hand_pro_keys,
    )
    if rep.get("status") != "ok":
        print(f"ERROR: Evaluation status={rep.get('status')}", file=sys.stderr)
        return 1

    print(f"=== Fret & Keys Biomechanical QA ({ns.difficulty}) : {midi_path} ===")
    cells = rep["flow_cells"]
    print(f"  PART GUITAR      : {cells['guitar']}")
    print(f"  PART BASS        : {cells['bass']}")
    print(f"  PART KEYS (5L)   : {cells['keys_5lane']}")
    print(f"  PART REAL_KEYS   : {cells['pro_keys']}")

    if rep["friction_points"]:
        print("\nTop Friction Checkpoints:")
        for fp in rep["friction_points"]:
            print(f"  - {fp}")
    else:
        print("\nTop Friction Checkpoints: None (Clean)")

    if rep["recommendations"]:
        print("\nRecommendations:")
        for rc in rep["recommendations"]:
            print(f"  - {rc}")

    if ns.strips and rep["highway_strips"]:
        print("\nFlagged ASCII Highway Strips:")
        for st in rep["highway_strips"]:
            print()
            print(st["strip"])

    return 0


if __name__ == "__main__":
    sys.exit(main())
