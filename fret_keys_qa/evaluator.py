"""
Unified Evaluator & Hotspot Strip Aggregator (`fret_keys_qa.evaluator`).

Runs the Virtual Guitarist/Bassist, Virtual 5-Lane Keyboardist, and Virtual 25-Key
Pro Keyboardist simulators over a `notes.mid` file or in-memory `mido.MidiFile`.
"""

from __future__ import annotations

import datetime
import os
import re
from typing import Any

import mido
import numpy as np

from charting_rules_and_profiles import PIPELINE_VERSION, TICKS_BAR_4_4, iter_packaged_song_dirs
from fret_keys_qa.guitar_sim import simulate_guitar_playability
from fret_keys_qa.highway_strip import render_5lane_highway_strip, render_pro_keys_strip
from fret_keys_qa.keys_5lane_sim import simulate_5lane_keys_playability
from fret_keys_qa.midi_utils import parse_5lane_midi, parse_pro_keys_midi
from fret_keys_qa.pro_keys_sim import simulate_pro_keys_playability

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _build_hotspot_strips(
    sim_res: dict[str, Any],
    *,
    ticks_per_measure: int,
    is_pro_keys: bool = False,
    max_strips: int = 2,
) -> list[dict[str, Any]]:
    onsets = sim_res.get("per_onset_fingering", [])
    hotspots = sim_res.get("bar_hotspots", [])
    track_name = str(sim_res.get("track_name", ""))
    strips: list[dict[str, Any]] = []
    covered: list[tuple[int, int]] = []

    for hs in hotspots:
        if len(strips) >= max_strips:
            break
        sev = float(hs["severity"])
        if sev < 3.0:
            continue
        b0 = int(hs["bar_start"])
        b1 = int(hs["bar_end"])
        if b1 - b0 >= 2:
            c1 = sum(len(o.get("flags", [])) for o in onsets if b0 <= int(o["bar"]) <= b0 + 1)
            c2 = sum(len(o.get("flags", [])) for o in onsets if b0 + 2 <= int(o["bar"]) <= b1)
            if c2 > c1:
                b0 = b0 + 2
        b_tight = min(b1, b0 + 1)
        if any(not (b_tight < c0 or b0 > c1) for c0, c1 in covered):
            continue
        if is_pro_keys:
            txt = render_pro_keys_strip(
                onsets,
                ticks_per_measure=ticks_per_measure,
                bar_start=b0,
                bar_end=b_tight,
                title=f"{track_name} Bars {b0}-{b_tight}",
            )
        else:
            txt = render_5lane_highway_strip(
                onsets,
                track_name=track_name,
                ticks_per_measure=ticks_per_measure,
                bar_start=b0,
                bar_end=b_tight,
                title=f"{track_name} Bars {b0}-{b_tight}",
            )
        strips.append(
            {
                "track_name": track_name,
                "bar_start": b0,
                "bar_end": b_tight,
                "severity": round(sev, 2),
                "strip": txt,
            }
        )
        covered.append((b0, b_tight))

    return strips


def _strip_per_onset(rep: dict[str, Any], keep_per_onset: bool) -> dict[str, Any]:
    if keep_per_onset:
        return rep
    return {k: v for k, v in rep.items() if k != "per_onset_fingering"}


def evaluate_guitar_playability(
    midi_or_path: str | os.PathLike[str] | mido.MidiFile,
    track_name: str = "PART GUITAR",
    difficulty: str = "Expert",
    keep_per_onset: bool = True,
) -> dict[str, Any]:
    """Evaluate `PART GUITAR` (or `PART BASS`) playability for `difficulty`."""
    if isinstance(midi_or_path, (str, os.PathLike)) and not os.path.isfile(os.fspath(midi_or_path)):
        return {"status": "unavailable", "track_name": track_name, "flow_score": None, "flow_cell": "unavailable"}
    parsed = parse_5lane_midi(midi_or_path, track_name=track_name)
    sim = simulate_guitar_playability(parsed, difficulty=difficulty)
    if sim.get("status") != "ok":
        return sim
    bar_t = int(parsed.get("ticks_per_measure", TICKS_BAR_4_4))
    strips = _build_hotspot_strips(sim, ticks_per_measure=bar_t, is_pro_keys=False)
    out = _strip_per_onset(sim, keep_per_onset)
    out["ticks_per_measure"] = bar_t
    out["highway_strips"] = strips
    return out


def evaluate_bass_playability(
    midi_or_path: str | os.PathLike[str] | mido.MidiFile,
    difficulty: str = "Expert",
    keep_per_onset: bool = True,
) -> dict[str, Any]:
    """Evaluate `PART BASS` playability for `difficulty`."""
    return evaluate_guitar_playability(
        midi_or_path,
        track_name="PART BASS",
        difficulty=difficulty,
        keep_per_onset=keep_per_onset,
    )


def evaluate_5lane_keys_playability(
    midi_or_path: str | os.PathLike[str] | mido.MidiFile,
    difficulty: str = "Expert",
    keep_per_onset: bool = True,
) -> dict[str, Any]:
    """Evaluate 5-Lane `PART KEYS` playability for `difficulty`."""
    if isinstance(midi_or_path, (str, os.PathLike)) and not os.path.isfile(os.fspath(midi_or_path)):
        return {"status": "unavailable", "track_name": "PART KEYS", "flow_score": None, "flow_cell": "unavailable"}
    parsed = parse_5lane_midi(midi_or_path, track_name="PART KEYS")
    sim = simulate_5lane_keys_playability(parsed, difficulty=difficulty)
    if sim.get("status") != "ok":
        return sim
    bar_t = int(parsed.get("ticks_per_measure", TICKS_BAR_4_4))
    strips = _build_hotspot_strips(sim, ticks_per_measure=bar_t, is_pro_keys=False)
    out = _strip_per_onset(sim, keep_per_onset)
    out["ticks_per_measure"] = bar_t
    out["highway_strips"] = strips
    return out


def evaluate_pro_keys_playability(
    midi_or_path: str | os.PathLike[str] | mido.MidiFile,
    difficulty: str = "Expert",
    two_hand_mode: bool = False,
    keep_per_onset: bool = True,
) -> dict[str, Any]:
    """Evaluate 25-Key `PART REAL_KEYS_*` playability for `difficulty`."""
    if isinstance(midi_or_path, (str, os.PathLike)) and not os.path.isfile(os.fspath(midi_or_path)):
        return {"status": "unavailable", "track_name": "PART REAL_KEYS_X", "flow_score": None, "flow_cell": "unavailable"}
    parsed = parse_pro_keys_midi(midi_or_path, difficulty=difficulty)
    sim = simulate_pro_keys_playability(parsed, difficulty=difficulty, two_hand_mode=two_hand_mode)
    if sim.get("status") != "ok":
        return sim
    bar_t = int(parsed.get("ticks_per_measure", TICKS_BAR_4_4))
    strips = _build_hotspot_strips(sim, ticks_per_measure=bar_t, is_pro_keys=True)
    out = _strip_per_onset(sim, keep_per_onset)
    out["ticks_per_measure"] = bar_t
    out["highway_strips"] = strips
    return out


def evaluate_fret_and_keys_playability(
    midi_or_path: str | os.PathLike[str] | mido.MidiFile,
    difficulty: str = "Expert",
    include_emhx: bool = False,
    two_hand_pro_keys: bool = False,
    keep_per_onset: bool = False,
) -> dict[str, Any]:
    """
    Evaluate Guitar, Bass, 5-Lane Keys, and 25-Key Pro Keys together, returning separate
    per-instrument Flow % scores, combined top friction points, recommendations, and ASCII strips.
    """
    if isinstance(midi_or_path, (str, os.PathLike)) and not os.path.isfile(os.fspath(midi_or_path)):
        return {
            "status": "unavailable",
            "difficulty": difficulty,
            "guitar_flow_score": None,
            "bass_flow_score": None,
            "keys_5lane_flow_score": None,
            "pro_keys_flow_score": None,
            "flow_cells": {},
            "friction_points": [],
            "recommendations": [],
            "highway_strips": [],
        }

    # Parse MIDI once when given a path so we don't re-read from disk 4 times
    mf = midi_or_path if isinstance(midi_or_path, mido.MidiFile) else mido.MidiFile(os.fspath(midi_or_path))
    diff_key = str(difficulty or "Expert").strip().capitalize()

    gtr_rep = evaluate_guitar_playability(mf, track_name="PART GUITAR", difficulty=diff_key, keep_per_onset=keep_per_onset)
    bas_rep = evaluate_bass_playability(mf, difficulty=diff_key, keep_per_onset=keep_per_onset)
    k5_rep = evaluate_5lane_keys_playability(mf, difficulty=diff_key, keep_per_onset=keep_per_onset)
    pk_rep = evaluate_pro_keys_playability(mf, difficulty=diff_key, two_hand_mode=two_hand_pro_keys, keep_per_onset=keep_per_onset)

    emhx_reports: dict[str, dict[str, Any]] = {}
    if include_emhx:
        for d_sub in ("Hard", "Medium", "Easy"):
            emhx_reports[d_sub] = {
                "guitar": evaluate_guitar_playability(mf, track_name="PART GUITAR", difficulty=d_sub, keep_per_onset=False),
                "bass": evaluate_bass_playability(mf, difficulty=d_sub, keep_per_onset=False),
                "keys_5lane": evaluate_5lane_keys_playability(mf, difficulty=d_sub, keep_per_onset=False),
                "pro_keys": evaluate_pro_keys_playability(mf, difficulty=d_sub, two_hand_mode=two_hand_pro_keys, keep_per_onset=False),
            }

    all_cands: list[tuple[float, str]] = []
    recs: list[str] = []
    strips: list[dict[str, Any]] = []
    for rep in (gtr_rep, bas_rep, k5_rep, pk_rep):
        if rep.get("status") == "ok":
            all_cands.extend(rep.get("friction_candidates", []))
            for rc in rep.get("recommendations", []):
                if rc not in recs:
                    recs.append(rc)
            strips.extend(rep.get("highway_strips", []))

    all_cands.sort(key=lambda x: (-float(x[0]), str(x[1])))
    friction_points = [desc for _, desc in all_cands[:8]]

    return {
        "status": "ok",
        "midi_path": os.fspath(midi_or_path) if isinstance(midi_or_path, (str, os.PathLike)) else "",
        "difficulty": diff_key,
        "guitar_flow_score": gtr_rep.get("flow_score"),
        "bass_flow_score": bas_rep.get("flow_score"),
        "keys_5lane_flow_score": k5_rep.get("flow_score"),
        "pro_keys_flow_score": pk_rep.get("flow_score"),
        "flow_cells": {
            "guitar": gtr_rep.get("flow_cell", "unavailable"),
            "bass": bas_rep.get("flow_cell", "unavailable"),
            "keys_5lane": k5_rep.get("flow_cell", "unavailable"),
            "pro_keys": pk_rep.get("flow_cell", "unavailable"),
        },
        "guitar": gtr_rep,
        "bass": bas_rep,
        "keys_5lane": k5_rep,
        "pro_keys": pk_rep,
        "emhx": emhx_reports,
        "friction_candidates": all_cands[:8],
        "friction_points": friction_points,
        "recommendations": recs,
        "highway_strips": strips,
    }


def run_fret_keys_benchmark_suite(
    output_root: str | None = None,
    version_tag: str | None = PIPELINE_VERSION,
    benchmark_only: bool = True,
    out_md_path: str | None = None,
    difficulty: str = "Expert",
    two_hand_pro_keys: bool = False,
) -> dict[str, Any]:
    """
    Scan packaged song folders in `output_root`, run `evaluate_fret_and_keys_playability()`
    across matching songs, and write `benchmarks/FRET_KEYS_PLAYABILITY_REPORT.md`.
    """
    eff_root = output_root or os.path.join(ROOT_DIR, "Output")
    eff_md = out_md_path or os.path.join(ROOT_DIR, "benchmarks", "FRET_KEYS_PLAYABILITY_REPORT.md")
    os.makedirs(os.path.dirname(os.path.abspath(eff_md)), exist_ok=True)

    cand_dirs: list[str] = []
    seen_entries: set[str] = set()
    if os.path.isdir(eff_root):
        for entry, full_d in iter_packaged_song_dirs(eff_root):
            mid_p = os.path.join(full_d, "notes.mid")
            if not os.path.isfile(mid_p):
                continue
            if benchmark_only and not entry.startswith("B2.0 "):
                continue
            if version_tag and f"({version_tag})" not in entry:
                continue
            if entry not in seen_entries:
                seen_entries.add(entry)
                cand_dirs.append(full_d)

    rows: list[dict[str, Any]] = []
    for pkg_d in cand_dirs:
        mid_p = os.path.join(pkg_d, "notes.mid")
        rep = evaluate_fret_and_keys_playability(
            mid_p,
            difficulty=difficulty,
            two_hand_pro_keys=two_hand_pro_keys,
        )
        if rep.get("status") != "ok":
            continue
        scores_present = [
            float(rep[k])
            for k in ("guitar_flow_score", "bass_flow_score", "keys_5lane_flow_score", "pro_keys_flow_score")
            if rep.get(k) is not None
        ]
        if not scores_present:
            continue

        folder_name = os.path.basename(pkg_d)
        song_clean = re.sub(r"\s*\(v\d+\.\d+\.\d+[^\)]*\)\s*$", "", folder_name).strip()
        g_rep = rep.get("guitar") or {}
        b_rep = rep.get("bass") or {}
        k5_rep = rep.get("keys_5lane") or {}
        pk_rep = rep.get("pro_keys") or {}

        ill_c = (
            int(g_rep.get("illegal_chord_count", 0))
            + int(b_rep.get("illegal_chord_count", 0))
            + int(k5_rep.get("illegal_chord_count", 0))
        )
        ovlp = (
            int(g_rep.get("overlap_count", 0))
            + int(b_rep.get("overlap_count", 0))
            + int(k5_rep.get("overlap_count", 0))
            + int(pk_rep.get("overlap_count", 0))
        )
        tele_leaps = (
            int(g_rep.get("teleport_count", 0))
            + int(g_rep.get("whiplash_count", 0))
            + int(b_rep.get("teleport_count", 0))
            + int(b_rep.get("whiplash_count", 0))
            + int(pk_rep.get("leap_count", 0))
        )
        imps_pk = int(pk_rep.get("impossible_chord_count", 0))

        rows.append(
            {
                "song": song_clean,
                "folder": folder_name,
                "guitar_flow_score": rep.get("guitar_flow_score"),
                "bass_flow_score": rep.get("bass_flow_score"),
                "keys_5lane_flow_score": rep.get("keys_5lane_flow_score"),
                "pro_keys_flow_score": rep.get("pro_keys_flow_score"),
                "min_flow_score": round(min(scores_present), 2),
                "guitar_triads": int(g_rep.get("triad_count", 0)),
                "illegal_chords": ill_c,
                "overlaps": ovlp,
                "teleports_leaps": tele_leaps,
                "impossible_pk": imps_pk,
                "top_friction": rep["friction_points"][0] if rep.get("friction_points") else "None (Clean)",
                "highway_strips": rep.get("highway_strips", []),
            }
        )

    rows.sort(key=lambda r: (r["min_flow_score"], r["song"]))

    def _mean_col(key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 2) if vals else None

    mean_gtr = _mean_col("guitar_flow_score")
    mean_bas = _mean_col("bass_flow_score")
    mean_k5 = _mean_col("keys_5lane_flow_score")
    mean_pk = _mean_col("pro_keys_flow_score")
    tot_triads = sum(r["guitar_triads"] for r in rows)
    tot_illc = sum(r["illegal_chords"] for r in rows)
    tot_ovlp = sum(r["overlaps"] for r in rows)
    tot_imps = sum(r["impossible_pk"] for r in rows)

    def _fmt_pct(v: float | None) -> str:
        return f"{v:.1f}%" if v is not None else "N/A"

    ts_now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# 7-Bit Rocker ({version_tag or PIPELINE_VERSION}) - Fret & Keys Playability Audit Report",
        f"_Generated: {ts_now} | Difficulty: `{difficulty}` | Scope: `{'Benchmarks' if benchmark_only else 'Full Library'}`_",
        "",
        (
            f"> **Fret & Keys Library Health Banner:** **Songs Audited:** `{len(rows)}` | "
            f"**Mean Guitar Flow %:** `{_fmt_pct(mean_gtr)}` | **Mean Bass Flow %:** `{_fmt_pct(mean_bas)}` | "
            f"**Mean 5L Keys %:** `{_fmt_pct(mean_k5)}` | **Mean Pro Keys %:** `{_fmt_pct(mean_pk)}` | "
            f"**Expert Guitar Triads:** `{tot_triads}` | **IllC / Ovlp / ImpsPK:** `{tot_illc} / {tot_ovlp} / {tot_imps}`"
        ),
        "",
        "## 1. Songs Ranked by Lowest Instrument Flow %",
        "",
        "| Rank | Song | Guitar Flow % | Bass Flow % | 5L Keys % | Pro Keys % | Exp Triads | IllC/Ovlp/Imps | Top Friction |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for idx, r in enumerate(rows, start=1):
        ioi = f"{r['illegal_chords']}/{r['overlaps']}/{r['impossible_pk']}"
        lines.append(
            f"| {idx} | **{r['song']}** | `{_fmt_pct(r['guitar_flow_score'])}` | "
            f"`{_fmt_pct(r['bass_flow_score'])}` | `{_fmt_pct(r['keys_5lane_flow_score'])}` | "
            f"`{_fmt_pct(r['pro_keys_flow_score'])}` | `{r['guitar_triads']}` | `{ioi}` | {r['top_friction']} |"
        )

    flagged_strips: list[tuple[str, dict[str, Any]]] = []
    for r in rows:
        for hs in r.get("highway_strips", []):
            flagged_strips.append((r["song"], hs))
            if len(flagged_strips) >= 6:
                break
        if len(flagged_strips) >= 6:
            break

    if flagged_strips:
        lines.extend(["", "## 2. Top Flagged Guitar & Keys ASCII Highway Strips", ""])
        for song_s, hs in flagged_strips:
            lines.extend(
                [
                    f"### {song_s} - {hs.get('track_name', '')} Bars {hs['bar_start']}-{hs['bar_end']} (Severity {hs['severity']:.1f})",
                    "```text",
                    hs["strip"],
                    "```",
                    "",
                ]
            )

    with open(eff_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines).rstrip() + "\n")

    return {
        "report_path": eff_md,
        "songs_audited": len(rows),
        "difficulty": difficulty,
        "mean_guitar_flow_pct": mean_gtr,
        "mean_bass_flow_pct": mean_bas,
        "mean_keys_5lane_flow_pct": mean_k5,
        "mean_pro_keys_flow_pct": mean_pk,
        "total_guitar_triads": tot_triads,
        "total_illegal_chords": tot_illc,
        "total_overlaps": tot_ovlp,
        "total_impossible_pk": tot_imps,
        "rows": rows,
    }


__all__ = [
    "evaluate_5lane_keys_playability",
    "evaluate_bass_playability",
    "evaluate_fret_and_keys_playability",
    "evaluate_guitar_playability",
    "evaluate_pro_keys_playability",
    "run_fret_keys_benchmark_suite",
]
