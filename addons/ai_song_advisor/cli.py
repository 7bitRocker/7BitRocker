"""CLI entry point for AI Song Advisor (`7br.py advise` and `python -m addons.ai_song_advisor`)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from .advisor import (
    DEFAULT_ADVICE_CACHE_PATH,
    advise_song,
    apply_advice_to_album_files,
    clear_ai_entries,
    format_advice_card,
    has_manual_chart_hint,
)
from .schema import DEFAULT_MIN_CONFIDENCE


def build_parser() -> argparse.ArgumentParser:
    """Create the standalone `ai_song_advisor` CLI argument parser."""
    p = argparse.ArgumentParser(
        prog="ai_song_advisor",
        description="Optional AI + stem-grounded pre-flight Song Advisor for AutoCharter.",
    )
    p.add_argument("song", nargs="?", default="", help="Song ID or substring query")
    p.add_argument("--input-dir", default="", help="Album/song input directory (for batch advice or applying files)")
    p.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "gemini", "openai", "ollama", "heuristic"],
        help="AI backend (`auto` tries gemini -> openai -> ollama -> zero-key heuristic)",
    )
    p.add_argument("--model", default="", help="Optional model override for the selected backend")
    p.add_argument("--offline", action="store_true", help="Skip cloud/web queries and use local stems + caches/Ollama")
    p.add_argument("--refresh", action="store_true", help="Bypass advice disk cache")
    p.add_argument(
        "--min-confidence",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help=f"Minimum confidence required to emit chart hints (default={DEFAULT_MIN_CONFIDENCE:.2f})",
    )
    p.add_argument("--apply", action="store_true", help="Write tagged AI entries into chart_hints.json & album_metadata.json")
    p.add_argument("--overwrite-ai", action="store_true", help="Overwrite existing AI-tagged entries when using --apply")
    p.add_argument("--clear-ai", action="store_true", help="Remove only AI-tagged entries from target directory and exit")
    p.add_argument("--json", dest="as_json", action="store_true", help="Emit full machine-readable JSON output")
    return p


def _discover_targets(song_query: str, input_dir: str) -> list[dict[str, Any]]:
    import autocharter as ac
    import fetch_instruments as fi

    eff_input = os.path.abspath(input_dir) if input_dir else ""
    if eff_input and os.path.isdir(eff_input):
        songs = ac.discover_songs(test_songs_dir=eff_input, only_in_test_dir=True, benchmark_mode=False)
        if song_query.strip():
            matched = ac.match_songs_query(songs, song_query.strip(), album_mode=False)
            if matched:
                return matched
        elif songs:
            return songs

    if song_query.strip():
        q = song_query.strip()
        for d in (ac.BENCHMARK_SONGS_DIR, ac.DEFAULT_CHART_QUEUE_DIR, ac.TEST_SONGS_DIR):
            if os.path.isdir(d):
                found = ac.discover_songs(test_songs_dir=d, only_in_test_dir=True, benchmark_mode=(d == ac.BENCHMARK_SONGS_DIR))
                matched = ac.match_songs_query(found, q, album_mode=False)
                if matched:
                    return matched
        if os.path.isdir(fi.DEFAULT_STEMS_ROOT):
            q_low = q.lower()
            stem_hits = [
                {"id": d, "stem_dir": os.path.join(fi.DEFAULT_STEMS_ROOT, d)}
                for d in sorted(os.listdir(fi.DEFAULT_STEMS_ROOT))
                if os.path.isdir(os.path.join(fi.DEFAULT_STEMS_ROOT, d)) and q_low in d.lower()
            ]
            if stem_hits:
                return stem_hits
        return [{"id": q, "stem_dir": os.path.join(fi.DEFAULT_STEMS_ROOT, q)}]

    return []


def run_cli(args: argparse.Namespace) -> int:
    """Execute `advise` CLI action using a pre-parsed `argparse.Namespace`."""
    input_dir = str(getattr(args, "input_dir", "") or "").strip()
    clear_dir = os.path.abspath(input_dir) if input_dir else os.path.dirname(os.path.dirname(DEFAULT_ADVICE_CACHE_PATH))

    if bool(getattr(args, "clear_ai", False)):
        removed = clear_ai_entries(clear_dir)
        if getattr(args, "as_json", False):
            print(json.dumps({"cleared_dir": clear_dir, **removed}, indent=2))
        else:
            print(f"[AI Song Advisor] Cleared AI entries in '{clear_dir}': {removed}")
        return 0

    song_query = str(getattr(args, "song", "") or "").strip()
    targets = _discover_targets(song_query, input_dir)
    if not targets:
        print("Error: Specify a song query or `--input-dir <folder>`.", file=sys.stderr)
        return 2

    results: list[dict[str, Any]] = []
    for entry in targets:
        sid = str(entry.get("id") or "")
        sdir = str(entry.get("raw_stems_dir") or entry.get("stem_dir") or "")
        if sdir and not os.path.isdir(sdir):
            sdir = ""
        alb_dir = str(entry.get("album_dir") or input_dir or "")
        in_dirs = [d for d in (input_dir, alb_dir) if d and os.path.isdir(d)]
        adv = advise_song(
            sid,
            stem_dir=sdir,
            input_dirs=in_dirs or None,
            album_dir=alb_dir,
            backend=str(getattr(args, "backend", "auto") or "auto"),
            model=str(getattr(args, "model", "") or ""),
            offline=bool(getattr(args, "offline", False)),
            refresh=bool(getattr(args, "refresh", False)),
            min_confidence=float(getattr(args, "min_confidence", DEFAULT_MIN_CONFIDENCE)),
        )
        has_man, man_pats = has_manual_chart_hint(
            sid,
            title=str((adv.get("metadata") or {}).get("title") or ""),
            artist=str((adv.get("metadata") or {}).get("artist") or ""),
            input_dir=alb_dir or input_dir,
        )
        adv["has_manual_hint"] = has_man
        adv["manual_patterns"] = man_pats
        results.append(adv)

    apply_summary: dict[str, Any] | None = None
    if bool(getattr(args, "apply", False)):
        apply_dir = os.path.abspath(input_dir) if input_dir else clear_dir
        apply_summary = apply_advice_to_album_files(
            results,
            apply_dir,
            overwrite_ai=bool(getattr(args, "overwrite_ai", False)),
        )

    if getattr(args, "as_json", False):
        print(json.dumps({"results": results, "apply_summary": apply_summary}, indent=2, ensure_ascii=False))
        return 0

    print(f"=== AI Song Advisor ({len(results)} song(s)) ===", flush=True)
    for adv in results:
        print(format_advice_card(adv))
        if adv.get("has_manual_hint"):
            print(f"  Manual   : protected by existing chart_hints.json ({adv['manual_patterns']})")
    if apply_summary is not None:
        print(f"\nApplied to '{os.path.abspath(input_dir) if input_dir else clear_dir}': {json.dumps(apply_summary)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())
