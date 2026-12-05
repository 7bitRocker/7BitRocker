"""
7-Bit Rocker -- Acyclic Scoreboard Reporter, History Archiver & Charter's Dashboard Formatter.

Extracted from `autocharter.py` to keep scoreboard parsing, Markdown table generation,
`PLAYTEST_SONGS.md` / `SCOREBOARD.md` de-bloating, and `SCOREBOARD_HISTORY.md` archiving modular
and strictly acyclic (`0` import cycles).
"""

from __future__ import annotations

import ast
import csv
import datetime
import io
import json
import os
import re
import shutil
import sys
import urllib.parse
from typing import Any

from charting_rules_and_profiles import (
    OUTPUT_CURRENT_SUBDIR,
    iter_packaged_song_dirs,
    strip_benchmark_prefix,
)
from package_song import (
    KNOWN_METADATA,
    PIPELINE_VERSION,
    strip_version_and_build_tags,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_ROOT = os.path.join(ROOT_DIR, "Output")
DEFAULT_BENCHMARKS_DIR = os.path.join(ROOT_DIR, "benchmarks")
DEFAULT_SCORECARDS_DIR = os.path.join(DEFAULT_BENCHMARKS_DIR, "scorecards")
DEFAULT_PLAYTEST_SCORECARDS_DIR = os.path.join(DEFAULT_BENCHMARKS_DIR, "playtest_scorecards")
DEFAULT_PLAYTEST_SONGS_MD = os.path.join(DEFAULT_BENCHMARKS_DIR, "PLAYTEST_SONGS.md")
DEFAULT_HISTORY_DIR = os.path.join(DEFAULT_BENCHMARKS_DIR, "history")
DEFAULT_SCOREBOARD_HISTORY_MD = os.path.join(DEFAULT_BENCHMARKS_DIR, "SCOREBOARD_HISTORY.md")


def _resolve_runtime_paths(
    benchmarks_dir: str | None = None,
    scorecards_dir: str | None = None,
    playtest_scorecards_dir: str | None = None,
    playtest_songs_md: str | None = None,
    history_dir: str | None = None,
    scoreboard_history_md: str | None = None,
    output_root: str | None = None,
) -> dict[str, str]:
    """
    Resolve scoreboard paths while respecting any runtime `monkeypatch.setattr(autocharter, ...)`
    overrides set by unit tests without creating a circular import on `autocharter`.
    """
    ac_mod = sys.modules.get("autocharter")
    b_dir = benchmarks_dir or getattr(ac_mod, "BENCHMARKS_DIR", DEFAULT_BENCHMARKS_DIR)
    sc_dir = scorecards_dir or getattr(ac_mod, "SCORECARDS_DIR", os.path.join(b_dir, "scorecards"))
    pt_sc_dir = playtest_scorecards_dir or getattr(
        ac_mod, "PLAYTEST_SCORECARDS_DIR", os.path.join(b_dir, "playtest_scorecards")
    )
    pt_md = playtest_songs_md or getattr(ac_mod, "PLAYTEST_SONGS_MD", os.path.join(b_dir, "PLAYTEST_SONGS.md"))
    h_dir = history_dir or getattr(ac_mod, "HISTORY_DIR", os.path.join(b_dir, "history"))
    sh_md = scoreboard_history_md or getattr(
        ac_mod, "SCOREBOARD_HISTORY_MD", os.path.join(b_dir, "SCOREBOARD_HISTORY.md")
    )
    out_r = output_root or getattr(ac_mod, "OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT)
    return {
        "BENCHMARKS_DIR": b_dir,
        "SCORECARDS_DIR": sc_dir,
        "PLAYTEST_SCORECARDS_DIR": pt_sc_dir,
        "PLAYTEST_SONGS_MD": pt_md,
        "HISTORY_DIR": h_dir,
        "SCOREBOARD_HISTORY_MD": sh_md,
        "OUTPUT_ROOT": out_r,
    }


def _atomic_write_text(path: str, content: str) -> None:
    """Atomically write UTF-8 text via a PID-tagged temp file + `os.replace` (Windows multiprocessing safe)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_p = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp_p, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        os.replace(tmp_p, path)
    except Exception:
        if os.path.exists(tmp_p):
            try:
                os.remove(tmp_p)
            except Exception:
                pass
        raise


def _find_latest_packaged_output_for_song(
    song_id: str,
    base_out_folder: str,
    output_root: str | None = None,
) -> str | None:
    """Find the most recently modified `Output/<song>` folder containing `notes.mid`."""
    paths = _resolve_runtime_paths(output_root=output_root)
    out_root = paths["OUTPUT_ROOT"]
    if not os.path.isdir(out_root):
        return None
    candidates = []
    stripped_base = strip_version_and_build_tags(base_out_folder).lower()
    clean_base = strip_benchmark_prefix(stripped_base)
    stripped_id = strip_version_and_build_tags(song_id).lower()
    prefixes = {p for p in (stripped_id, stripped_base, clean_base) if p}
    for km_id, km_info in KNOWN_METADATA.items():
        km_low = strip_version_and_build_tags(km_id).lower()
        km_clean = strip_benchmark_prefix(km_low)
        km_out = strip_version_and_build_tags(km_info.get("out_folder", "")).lower()
        km_out_clean = strip_benchmark_prefix(km_out)
        alias_set = {a for a in (km_low, km_clean, km_out, km_out_clean) if a}
        if prefixes & alias_set:
            prefixes |= alias_set
    for entry, full_d in iter_packaged_song_dirs(out_root):
        notes_p = os.path.join(full_d, "notes.mid")
        if not os.path.isfile(notes_p):
            continue
        low_e = strip_version_and_build_tags(entry).lower()
        clean_e = strip_benchmark_prefix(low_e)
        if any(
            low_e == p
            or low_e.startswith(f"{p} [")
            or clean_e == p
            or clean_e.startswith(f"{p} [")
            for p in prefixes
        ):
            is_cur = 1 if os.path.basename(os.path.dirname(full_d)).lower() == OUTPUT_CURRENT_SUBDIR.lower() else 0
            candidates.append((os.path.getmtime(notes_p), is_cur, full_d))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def _parse_scorecard_text(text: str, fallback_song_id: str = "") -> dict[str, Any]:
    """Parse key metrics from a combined Stage 3 + Stage 4 + Stage 5 scorecard text file."""
    info: dict[str, Any] = {
        "song": fallback_song_id,
        "genre": "unknown",
        "ai_mode": "False",
        "bpm": 120.0,
        "gtr_exp": 0,
        "gtr_hard": 0,
        "gtr_med": 0,
        "gtr_easy": 0,
        "bass_exp": 0,
        "drums_exp": 0,
        "keys_exp": 0,
        "vox_notes": 0,
        "vox_phrases": 0,
        "vox_od": 0,
        "vox_melismas": 0,
        "vox_talkies": 0,
        "harm1_notes": 0,
        "harm2_notes": 0,
        "lyric_tier": "Instrumental (Gated)",
        "transition_familiarity": 1.0,
        "density_spike_ratio": 1.0,
        "human_flow_cell": "",
        "riff_lock_cell": "",
        "status": "PASS" if "Audit passed." in text else "FAIL",
    }

    m_bpm = re.search(r"Global BPM:\s*([0-9.]+)", text)
    if m_bpm:
        info["bpm"] = float(m_bpm.group(1))

    m_genre = re.search(r"Genre Preset:\s*([a-zA-Z0-9_]+)", text)
    if m_genre:
        info["genre"] = m_genre.group(1)
    else:
        m_pre = re.search(r"preset='([a-zA-Z0-9_]+)'", text)
        if m_pre:
            info["genre"] = m_pre.group(1)

    m_ai = re.search(r"AI Mode:\s*(True|False)", text)
    if m_ai:
        info["ai_mode"] = m_ai.group(1)
    else:
        m_ai2 = re.search(r"ai_mode=(True|False)", text)
        if m_ai2:
            info["ai_mode"] = m_ai2.group(1)

    m_src = re.search(r"Source=(.+)\)\s*$", text, flags=re.MULTILINE)
    if m_src:
        raw_src = m_src.group(1).strip()
        info["lyric_tier"] = raw_src
    elif "skipped (" in text.lower() and "stage 5 vocals/harmonies" in text.lower():
        info["lyric_tier"] = "Instrumental (Gated)"

    for line in text.splitlines():
        s = line.strip()
        m_row = re.match(
            r"^(PART (?:GUITAR|BASS|DRUMS|KEYS))\s*\|\s*(Expert|Hard|Medium|Easy)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
            s,
        )
        if m_row:
            inst_name, diff_name, _onsets, gems_str = m_row.groups()
            gems_val = int(gems_str)
            if inst_name == "PART GUITAR":
                if diff_name == "Expert":
                    info["gtr_exp"] = gems_val
                elif diff_name == "Hard":
                    info["gtr_hard"] = gems_val
                elif diff_name == "Medium":
                    info["gtr_med"] = gems_val
                elif diff_name == "Easy":
                    info["gtr_easy"] = gems_val
            elif inst_name == "PART BASS" and diff_name == "Expert":
                info["bass_exp"] = gems_val
            elif inst_name == "PART DRUMS" and diff_name == "Expert":
                info["drums_exp"] = gems_val
            elif inst_name == "PART KEYS" and diff_name == "Expert":
                info["keys_exp"] = gems_val

        m_vox = re.match(
            r"^(PART VOCALS|HARM1|HARM2)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
            s,
        )
        if m_vox:
            v_trk, n_str, p_str, od_str, mel_str, tlk_str = m_vox.groups()
            if v_trk == "PART VOCALS":
                info["vox_notes"] = int(n_str)
                info["vox_phrases"] = int(p_str)
                info["vox_od"] = int(od_str)
                info["vox_melismas"] = int(mel_str)
                info["vox_talkies"] = int(tlk_str)
                if info["lyric_tier"] == "Instrumental (Gated)":
                    info["lyric_tier"] = "Active"
            elif v_trk == "HARM1":
                info["harm1_notes"] = int(n_str)
            elif v_trk == "HARM2":
                info["harm2_notes"] = int(n_str)

        if s.startswith("AGGREGATE"):
            m_sp = re.search(r"\|\s*([0-9.]+)x\s*\(", s)
            if m_sp:
                info["density_spike_ratio"] = float(m_sp.group(1))

    m_fam = re.search(r"transition_familiarity:\s*([0-9.]+)", text)
    if m_fam:
        info["transition_familiarity"] = float(m_fam.group(1))

    m_hf = re.search(r"human_flow_cell:\s*(.+)", text)
    if m_hf:
        info["human_flow_cell"] = m_hf.group(1).strip()
    else:
        m_hf_alt = re.search(r"-\s*Human Flow %\s*:\s*(.+)", text)
        if m_hf_alt:
            info["human_flow_cell"] = m_hf_alt.group(1).strip()

    m_rl = re.search(r"riff_lock_cell:\s*(.+)", text)
    if m_rl:
        info["riff_lock_cell"] = m_rl.group(1).strip()
    else:
        m_rl_alt = re.search(r"-\s*Riff Lock\s*:\s*(.+)", text)
        if m_rl_alt:
            info["riff_lock_cell"] = m_rl_alt.group(1).strip()

    if not info["human_flow_cell"] or not info["riff_lock_cell"]:
        cand_pkg = _find_latest_packaged_output_for_song(fallback_song_id, fallback_song_id)
        if cand_pkg:
            cn_p = os.path.join(cand_pkg, "CHARTER_NOTES.md")
            if os.path.isfile(cn_p):
                try:
                    with open(cn_p, "r", encoding="utf-8", errors="replace") as f_cn:
                        cn_txt = f_cn.read()
                    m_cn = re.search(r"Scoreboard Summary.*?`([^`]+)`\s*\|\s*`([^`]+)`", cn_txt)
                    if m_cn:
                        if not info["human_flow_cell"]:
                            info["human_flow_cell"] = m_cn.group(1).strip()
                        if not info["riff_lock_cell"]:
                            info["riff_lock_cell"] = m_cn.group(2).strip()
                except Exception:
                    pass
    if not info["human_flow_cell"]:
        info["human_flow_cell"] = "unavailable"
    if not info["riff_lock_cell"]:
        info["riff_lock_cell"] = "unavailable"

    return info


def _compute_library_health_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Aggregate Library Health Banner metrics from parsed scorecard rows."""
    n_total = len(rows)
    if n_total == 0:
        return {
            "total_songs": 0,
            "pass_count": 0,
            "pass_rate_pct": 100.0,
            "mean_familiarity_pct": 100.0,
            "mean_human_flow_pct": 100.0,
            "mean_riff_consistency_pct": 100.0,
            "total_riffs_locked": 0,
            "total_stutters_smoothed": 0,
        }

    pass_count = sum(1 for r in rows if str(r.get("status", "PASS")).upper() == "PASS")
    fam_vals = [float(r.get("transition_familiarity", 1.0)) * 100.0 for r in rows]
    flow_vals: list[float] = []
    riff_vals: list[float] = []
    total_locked = 0
    total_smoothed = 0

    for r in rows:
        hf_cell = str(r.get("human_flow_cell", ""))
        hf_low = hf_cell.lower()
        # Exclude `Riff: insufficient_data` / Ergo-only cells from composite Mean Human Flow %
        if "insufficient_data" not in hf_low and not hf_low.startswith("ergo:"):
            m_flow = re.search(r"([0-9.]+)%", hf_cell)
            if m_flow:
                flow_vals.append(float(m_flow.group(1)))
        m_riff = re.search(r"Riff:\s*([0-9.]+)%", hf_cell, flags=re.IGNORECASE)
        if m_riff:
            riff_vals.append(float(m_riff.group(1)))

        rl_cell = str(r.get("riff_lock_cell", ""))
        m_rl = re.search(r"(\d+)\s+locked\s*/\s*(\d+)\s+smoothed", rl_cell, flags=re.IGNORECASE)
        if m_rl:
            total_locked += int(m_rl.group(1))
            total_smoothed += int(m_rl.group(2))

    return {
        "total_songs": n_total,
        "pass_count": pass_count,
        "pass_rate_pct": (100.0 * pass_count / n_total),
        "mean_familiarity_pct": sum(fam_vals) / n_total,
        "mean_human_flow_pct": (sum(flow_vals) / len(flow_vals)) if flow_vals else 0.0,
        "mean_riff_consistency_pct": (sum(riff_vals) / len(riff_vals)) if riff_vals else 0.0,
        "total_riffs_locked": total_locked,
        "total_stutters_smoothed": total_smoothed,
    }


def _migrate_inline_archive_to_history_md(out_md_path: str, prior_archive_lines: list[str]) -> None:
    """
    Move any legacy inline `## 3. Historical Scoreboard Archive` table from `SCOREBOARD.md`
    or `PLAYTEST_SONGS.md` into `SCOREBOARD_HISTORY.md` in the same directory so the active
    scoreboards stay fast, compact, and readable.
    """
    if not prior_archive_lines:
        return
    bench_dir = os.path.dirname(os.path.abspath(out_md_path))
    hist_md_path = os.path.join(bench_dir, "SCOREBOARD_HISTORY.md")
    archive_body = "\n".join(prior_archive_lines).strip()
    if not archive_body:
        return

    existing = ""
    if os.path.isfile(hist_md_path):
        try:
            with open(hist_md_path, "r", encoding="utf-8", errors="replace") as f_hist:
                existing = f_hist.read()
        except Exception:
            existing = ""

    # Avoid duplicating if already migrated
    tbl_sample = [ln.strip() for ln in prior_archive_lines if ln.strip().startswith("|") and "---" not in ln]
    if tbl_sample and tbl_sample[0] in existing:
        return

    if not existing:
        existing = (
            "# AutoCharter -- Chronological Benchmark Scoreboard History\n\n"
            "This file preserves every historical benchmark scoreboard table recovered from Git history "
            "plus every subsequent `--benchmark --audit` run. Full per-song Stage 3/4/5 CARV scorecards "
            "for each run are archived under [`benchmarks/history/`](history/).\n"
        )

    src_name = os.path.basename(out_md_path)
    migrated_block = (
        f"\n\n## Migrated Historical Archive from `{src_name}`\n\n"
        f"{archive_body}\n\n---\n"
    )
    _atomic_write_text(hist_md_path, existing.rstrip() + migrated_block)


def _build_scoreboard_markdown_from_dir(
    scorecards_dir: str,
    title_line: str,
    intro_line: str,
    out_md_path: str,
) -> None:
    """
    Build a slim, de-bloated summary + linked scorecard index Markdown document from all `.txt`
    scorecards in `scorecards_dir`, migrating any legacy inline archive tables to `SCOREBOARD_HISTORY.md`.
    """
    os.makedirs(scorecards_dir, exist_ok=True)
    scorecard_files = sorted(f for f in os.listdir(scorecards_dir) if f.lower().endswith(".txt"))
    if not scorecard_files:
        return

    prior_archive_lines: list[str] = []
    if os.path.isfile(out_md_path):
        try:
            with open(out_md_path, "r", encoding="utf-8", errors="replace") as f_old:
                old_md = f_old.read()
            if "## 3. Historical Scoreboard Archive" in old_md:
                arch_tail = old_md.split("## 3. Historical Scoreboard Archive", 1)[1].strip()
                if arch_tail:
                    prior_archive_lines = [arch_tail]
            elif "| Familiarity | Density Spike | CARV Status |" in old_md:
                old_tbl = [
                    ln
                    for ln in old_md.split("## 2.", 1)[0].splitlines()
                    if ln.strip().startswith("|")
                ]
                if old_tbl:
                    prior_archive_lines = [
                        "### Prior Pre-Coach Summary Table (Archived Intact)",
                        "",
                        *old_tbl,
                    ]
        except Exception:
            prior_archive_lines = []

    if prior_archive_lines:
        _migrate_inline_archive_to_history_md(out_md_path, prior_archive_lines)

    rows: list[dict[str, Any]] = []
    for fname in scorecard_files:
        song_id = os.path.splitext(fname)[0]
        full_p = os.path.join(scorecards_dir, fname)
        with open(full_p, "r", encoding="utf-8", errors="replace") as f:
            content = f.read().strip()
        parsed = _parse_scorecard_text(content, fallback_song_id=song_id)
        parsed["_scorecard_fname"] = fname
        rows.append(parsed)

    stats = _compute_library_health_stats(rows)
    banner_line = (
        f"> **Aggregate Library Health Banner:** "
        f"**Total Songs:** `{stats['total_songs']}` | "
        f"**CARV Pass Rate:** `{stats['pass_count']}/{stats['total_songs']} ({stats['pass_rate_pct']:.1f}%)` | "
        f"**Mean Familiarity:** `{stats['mean_familiarity_pct']:.2f}%` | "
        f"**Mean Human Flow %:** `{stats['mean_human_flow_pct']:.1f}%` | "
        f"**Mean Riff Consistency %:** `{stats['mean_riff_consistency_pct']:.1f}%` | "
        f"**Auto-Polish Totals:** `{stats['total_riffs_locked']} riffs locked / {stats['total_stutters_smoothed']} micro-stutters smoothed`"
    )

    md_lines = [
        title_line,
        "",
        intro_line,
        "",
        banner_line,
        "",
        "## 1. Latest Audited Song Summary",
        "",
        "| Song | Genre Preset | AI Mode | BPM | Guitar Gems (E / H / M / B) | Bass (Exp) | Drums (Exp) | Keys (Exp) | PART VOCALS (Notes / Phr / OD / + / #) | HARM1 / HARM2 | Lyric Tier | Familiarity | Density Spike | Human Flow % | Riff Lock | CARV Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in rows:
        gtr_str = f"`{r['gtr_exp']} / {r['gtr_hard']} / {r['gtr_med']} / {r['gtr_easy']}`"
        bass_str = f"`{r['bass_exp']}`" if r["bass_exp"] > 0 else "*(skipped)*"
        drums_str = f"`{r['drums_exp']}`" if r["drums_exp"] > 0 else "*(skipped)*"
        keys_str = f"`{r['keys_exp']}`" if r["keys_exp"] > 0 else "*(skipped)*"
        if r["vox_notes"] > 0:
            vox_str = (
                f"`{r['vox_notes']}` (`{r['vox_phrases']}p` / `{r['vox_od']}od` / "
                f"`{r['vox_melismas']}+` / `{r['vox_talkies']}#`)"
            )
        else:
            vox_str = "*(skipped)*"
        if r["harm1_notes"] > 0 or r["harm2_notes"] > 0:
            harm_str = f"`{r['harm1_notes']} / {r['harm2_notes']}`"
        else:
            harm_str = "`0 / 0`"
        tier_str = f"`{r['lyric_tier']}`"
        fam_pct = f"`{r['transition_familiarity'] * 100.0:.2f}%`"
        spike_str = f"`{r['density_spike_ratio']:.2f}x`"
        hf_str = f"`{r['human_flow_cell']}`"
        rl_str = f"`{r['riff_lock_cell']}`"
        md_lines.append(
            f"| **{r['song']}** | `{r['genre']}` | `{r['ai_mode']}` | `{r['bpm']:.1f}` | {gtr_str} | "
            f"{bass_str} | {drums_str} | {keys_str} | {vox_str} | {harm_str} | {tier_str} | "
            f"{fam_pct} | {spike_str} | {hf_str} | {rl_str} | **{r['status']}** |"
        )

    rel_sc_dir = os.path.basename(os.path.normpath(scorecards_dir))
    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Per-Song Detailed Scorecards",
            "",
            f"Full Stage 3 + Stage 4 + Stage 5 CARV & ChartGenEval scorecards are stored in [`benchmarks/{rel_sc_dir}/`]({rel_sc_dir}/) (historical benchmark tables archived in [`benchmarks/SCOREBOARD_HISTORY.md`](SCOREBOARD_HISTORY.md)):",
            "",
        ]
    )

    if len(rows) > 20:
        for idx_chunk in range(0, len(rows), 3):
            chunk = rows[idx_chunk : idx_chunk + 3]
            links = [
                f"**[{r['song']}]({rel_sc_dir}/{urllib.parse.quote(r['_scorecard_fname'])})** (`{r['status']}` · `{r['human_flow_cell']}`)"
                for r in chunk
            ]
            md_lines.append("- " + " &nbsp;|&nbsp; ".join(links))
    else:
        for r in rows:
            fname = r["_scorecard_fname"]
            encoded_fn = urllib.parse.quote(fname)
            md_lines.append(
                f"- **[{r['song']}]({rel_sc_dir}/{encoded_fn})** — `{r['status']}` | `{r['bpm']:.1f} BPM` | Flow: `{r['human_flow_cell']}` | Polish: `{r['riff_lock_cell']}`"
            )

    md_lines.append("")
    _atomic_write_text(out_md_path, "\n".join(md_lines))


def regenerate_scoreboard_md(
    benchmarks_dir: str | None = None,
    scorecards_dir: str | None = None,
) -> None:
    """Regenerate `benchmarks/SCOREBOARD.md` from all per-song scorecards in `benchmarks/scorecards/`."""
    paths = _resolve_runtime_paths(benchmarks_dir=benchmarks_dir, scorecards_dir=scorecards_dir)
    _build_scoreboard_markdown_from_dir(
        scorecards_dir=paths["SCORECARDS_DIR"],
        title_line=f"# 7-Bit Rocker (`{PIPELINE_VERSION}`) -- Official Playability, Vocals & CARV Benchmark Scoreboard",
        intro_line="This file is automatically generated by `autocharter.py --benchmark --audit` from the per-song scorecards in [`benchmarks/scorecards/`](scorecards/) and [`benchmarks/benchmark_history.csv`](benchmark_history.csv).",
        out_md_path=os.path.join(paths["BENCHMARKS_DIR"], "SCOREBOARD.md"),
    )


def regenerate_playtest_md(
    playtest_scorecards_dir: str | None = None,
    playtest_songs_md: str | None = None,
) -> None:
    """Regenerate `benchmarks/PLAYTEST_SONGS.md` from all non-benchmark playtest scorecards in `benchmarks/playtest_scorecards/`."""
    paths = _resolve_runtime_paths(
        playtest_scorecards_dir=playtest_scorecards_dir,
        playtest_songs_md=playtest_songs_md,
    )
    _build_scoreboard_markdown_from_dir(
        scorecards_dir=paths["PLAYTEST_SCORECARDS_DIR"],
        title_line="# AutoCharter -- Playtest Queue Scoreboard (`PLAYTEST_SONGS.md`)",
        intro_line="This file is automatically generated by `autocharter.py --input-dir / --chart-queue --audit` from [`benchmarks/playtest_scorecards/`](playtest_scorecards/), leaving the official [`SCOREBOARD.md`](SCOREBOARD.md) untouched.",
        out_md_path=paths["PLAYTEST_SONGS_MD"],
    )


def archive_benchmark_snapshot(
    tag: str = "",
    append_to_history_md: bool = True,
    milestone_note: str = "",
    benchmarks_dir: str | None = None,
    scorecards_dir: str | None = None,
    history_dir: str | None = None,
    scoreboard_history_md: str | None = None,
) -> str | None:
    """
    Archive a copy of `benchmarks/SCOREBOARD.md` and `benchmarks/scorecards/*.txt` into
    `benchmarks/history/<YYYYMMDD_HHMMSS>_<tag>/`, and optionally append the summary table
    to `benchmarks/SCOREBOARD_HISTORY.md`.
    """
    paths = _resolve_runtime_paths(
        benchmarks_dir=benchmarks_dir,
        scorecards_dir=scorecards_dir,
        history_dir=history_dir,
        scoreboard_history_md=scoreboard_history_md,
    )
    b_dir = paths["BENCHMARKS_DIR"]
    sc_dir = paths["SCORECARDS_DIR"]
    h_dir = paths["HISTORY_DIR"]
    sh_md = paths["SCOREBOARD_HISTORY_MD"]

    scoreboard_path = os.path.join(b_dir, "SCOREBOARD.md")
    sc_files = (
        sorted(f for f in os.listdir(sc_dir) if f.lower().endswith(".txt"))
        if os.path.isdir(sc_dir)
        else []
    )
    if not os.path.isfile(scoreboard_path) and not sc_files:
        return None

    now = datetime.datetime.now()
    ts_slug = now.strftime("%Y%m%d_%H%M%S")
    ts_disp = now.strftime("%Y-%m-%d %H:%M:%S")
    clean_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", (tag or "benchmark").strip()).strip("_") or "benchmark"
    folder_name = f"{ts_slug}_{clean_tag}"
    dest_dir = os.path.join(h_dir, folder_name)
    sc_dest = os.path.join(dest_dir, "scorecards")
    os.makedirs(sc_dest, exist_ok=True)

    sb_text = ""
    if os.path.isfile(scoreboard_path):
        with open(scoreboard_path, "r", encoding="utf-8") as f_sb:
            sb_text = f_sb.read()
        with open(os.path.join(dest_dir, "SCOREBOARD.md"), "w", encoding="utf-8") as f:
            f.write(sb_text)

    for fn in sc_files:
        shutil.copy2(os.path.join(sc_dir, fn), os.path.join(sc_dest, fn))

    if append_to_history_md and sb_text:
        tbl_lines = [ln for ln in sb_text.splitlines() if ln.strip().startswith("|")]
        tbl_md = "\n".join(tbl_lines) if tbl_lines else "*(No summary table)*"
        if os.path.isfile(sh_md):
            with open(sh_md, "r", encoding="utf-8") as f_sh:
                existing_hist = f_sh.read()
            next_num = sum(1 for ln in existing_hist.splitlines() if ln.startswith("## ")) + 1
        else:
            existing_hist = (
                "# AutoCharter -- Chronological Benchmark Scoreboard History\n\n"
                "This file preserves every historical benchmark scoreboard table recovered from Git history "
                "plus every subsequent `--benchmark --audit` run. Full per-song Stage 3/4/5 CARV scorecards "
                "for each run are archived under [`benchmarks/history/`](history/).\n\n"
            )
            next_num = 1

        note_str = milestone_note or f"Automated `--benchmark --audit` run (`--tag {clean_tag}`)"
        entry_lines = [
            f"## {next_num}. `{ts_disp}` -- `{clean_tag}`",
            "",
            f"- **Milestone:** {note_str}",
            f"- **Archived Snapshot:** [`benchmarks/history/{folder_name}/SCOREBOARD.md`](history/{folder_name}/SCOREBOARD.md) (`{len(sc_files)}` scorecards)",
            "",
            tbl_md,
            "",
            "---",
            "",
        ]
        with open(sh_md, "w", encoding="utf-8") as f:
            f.write(existing_hist.rstrip() + "\n\n" + "\n".join(entry_lines))

    return dest_dir


def prune_stale_benchmark_scorecards(
    active_songs: list[dict],
    pre_tag: str = "pre_run_backup",
    scorecards_dir: str | None = None,
) -> None:
    """
    Before a full `--benchmark` run, archive any existing `SCOREBOARD.md` + `scorecards/*.txt`
    into `benchmarks/history/` before removing scorecards that do not match the current `B01-..B10-` lineup.
    """
    paths = _resolve_runtime_paths(scorecards_dir=scorecards_dir)
    sc_dir = paths["SCORECARDS_DIR"]
    if not os.path.isdir(sc_dir):
        return
    expected = set()
    for s in active_songs:
        bp = s.get("bench_prefix", "")
        expected.add(f"{bp}{s['id']}.txt")
    existing = [f for f in os.listdir(sc_dir) if f.lower().endswith(".txt")]
    stale = [f for f in existing if f not in expected]
    if stale:
        archive_benchmark_snapshot(tag=pre_tag, append_to_history_md=False)
        for sf_name in stale:
            try:
                os.remove(os.path.join(sc_dir, sf_name))
            except Exception:
                pass


def _csv_line(fields: list[Any]) -> str:
    """Serialize one RFC-4180 CSV record terminated with a single newline."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(fields)
    return buf.getvalue()


def _flush_audit_benchmark_rows(rows: list[dict]) -> None:
    """
    Sequentially flush one or more audit benchmark CSV row payloads in the main parent
    process and regenerate `PLAYTEST_SONGS.md` / `SCOREBOARD.md` safely on Windows.
    """
    if not rows:
        return

    paths = _resolve_runtime_paths()
    b_dir = paths["BENCHMARKS_DIR"]
    out_root = paths["OUTPUT_ROOT"]

    os.makedirs(b_dir, exist_ok=True)
    csv_header = (
        "timestamp,tag,song,genre,ai_mode,bpm,gtr_exp,gtr_hard,gtr_med,gtr_easy,"
        "bass_exp,drums_exp,keys_exp,vox_notes,harm1_notes,harm2_notes,lyric_tier,"
        "transition_familiarity,density_spike_ratio,status\n"
    )

    pt_rows = [r for r in rows if r.get("playtest_mode")]
    bench_rows = [r for r in rows if not r.get("playtest_mode")]

    if pt_rows:
        pt_csv_path = os.path.join(b_dir, "playtest_history.csv")
        if not os.path.exists(pt_csv_path):
            _atomic_write_text(pt_csv_path, csv_header)
        with open(pt_csv_path, "a", encoding="utf-8", newline="") as bf:
            for r in pt_rows:
                bf.write(r["full_csv_row"])
        regenerate_playtest_md()

    if bench_rows:
        os.makedirs(out_root, exist_ok=True)
        legacy_hist_path = os.path.join(out_root, "benchmark_history.csv")
        if not os.path.exists(legacy_hist_path):
            _atomic_write_text(
                legacy_hist_path,
                "timestamp,song,genre,bpm,gtr_exp,gtr_hard,gtr_med,gtr_easy,transition_familiarity\n",
            )
        with open(legacy_hist_path, "a", encoding="utf-8", newline="") as lf:
            for r in bench_rows:
                lf.write(r["legacy_csv_row"])

        bench_csv_path = os.path.join(b_dir, "benchmark_history.csv")
        if not os.path.exists(bench_csv_path):
            migrated_lines = [csv_header]
            new_pairs = {(r["timestamp_str"], r["song_id"]) for r in bench_rows}
            if os.path.exists(legacy_hist_path):
                with open(legacy_hist_path, "r", encoding="utf-8", newline="") as lf:
                    for idx, parts in enumerate(csv.reader(lf)):
                        if idx == 0 or not any(p.strip() for p in parts):
                            continue
                        parts = [p.strip() for p in parts]
                        if len(parts) == 9:
                            ts, s_name, g_name, bpm_s, ge, gh, gm, gb, tf = parts
                            if (ts, s_name) in new_pairs:
                                continue
                            migrated_lines.append(
                                _csv_line([ts, "legacy", s_name, g_name, "False", bpm_s, ge, gh, gm, gb, 0, 0, 0, 0, 0, 0, "Unknown", tf, "0.00", "PASS"])
                            )
            _atomic_write_text(bench_csv_path, "".join(migrated_lines))
        else:
            try:
                with open(bench_csv_path, "r", encoding="utf-8") as bf:
                    existing_lines = bf.readlines()
                if existing_lines and "vox_notes" not in existing_lines[0]:
                    upgraded = [csv_header]
                    for raw_l in existing_lines[1:]:
                        if not raw_l.strip():
                            continue
                        cols = [c.strip() for c in next(csv.reader([raw_l]))]
                        if len(cols) == 16:
                            upgraded.append(
                                _csv_line(cols[:13] + ["0", "0", "0", "Unknown"] + cols[13:])
                            )
                        else:
                            upgraded.append(raw_l)
                    _atomic_write_text(bench_csv_path, "".join(upgraded))
            except Exception:
                pass

        with open(bench_csv_path, "a", encoding="utf-8", newline="") as bf:
            for r in bench_rows:
                bf.write(r["full_csv_row"])

        regenerate_scoreboard_md()


def record_audit_benchmark(
    song_id: str,
    genre_key: str,
    global_bpm: float,
    timestamp_str: str,
    final_tag: str,
    out_dir: str,
    stage3_stdout: str,
    audit_stdout: str,
    gem_counts: dict,
    stage4_stdout: str = "",
    bench_prefix: str = "",
    playtest_mode: bool = False,
    defer_shared_writes: bool = False,
) -> dict:
    """Save combined Stage 3 + Stage 4 scorecard, update CSV history, and regenerate `SCOREBOARD.md` (or `PLAYTEST_SONGS.md` in playtest mode)."""
    paths = _resolve_runtime_paths()
    target_sc_dir = paths["PLAYTEST_SCORECARDS_DIR"] if playtest_mode else paths["SCORECARDS_DIR"]
    os.makedirs(target_sc_dir, exist_ok=True)
    parts = [stage3_stdout.strip()]
    if stage4_stdout and stage4_stdout.strip():
        parts.append(stage4_stdout.strip())
    parts.append(audit_stdout.strip())
    combined_report = "\n\n".join(parts) + "\n"

    display_song_id = (
        f"{bench_prefix}{song_id}"
        if (bench_prefix and not playtest_mode and not str(song_id).startswith(bench_prefix))
        else song_id
    )

    _atomic_write_text(os.path.join(out_dir, "audit_report.txt"), combined_report)
    scorecard_path = os.path.join(target_sc_dir, f"{display_song_id}.txt")
    _atomic_write_text(scorecard_path, combined_report)

    parsed = _parse_scorecard_text(combined_report, fallback_song_id=display_song_id)
    gtr_e = gem_counts.get("Expert", parsed["gtr_exp"])
    gtr_h = gem_counts.get("Hard", parsed["gtr_hard"])
    gtr_m = gem_counts.get("Medium", parsed["gtr_med"])
    gtr_b = gem_counts.get("Easy", parsed["gtr_easy"])

    safe_tier = str(parsed.get("lyric_tier", "Instrumental (Gated)")).replace(",", ";")
    full_csv_row = _csv_line(
        [
            timestamp_str,
            final_tag,
            song_id,
            genre_key,
            parsed["ai_mode"],
            f"{global_bpm:.1f}",
            gtr_e,
            gtr_h,
            gtr_m,
            gtr_b,
            parsed["bass_exp"],
            parsed["drums_exp"],
            parsed["keys_exp"],
            parsed["vox_notes"],
            parsed["harm1_notes"],
            parsed["harm2_notes"],
            safe_tier,
            f"{parsed['transition_familiarity']:.4f}",
            f"{parsed['density_spike_ratio']:.2f}",
            parsed["status"],
        ]
    )
    legacy_csv_row = _csv_line(
        [
            timestamp_str,
            song_id,
            genre_key,
            f"{global_bpm:.1f}",
            gtr_e,
            gtr_h,
            gtr_m,
            gtr_b,
            f"{parsed['transition_familiarity']:.2f}",
        ]
    )
    row_payload = {
        "playtest_mode": bool(playtest_mode),
        "timestamp_str": timestamp_str,
        "song_id": song_id,
        "full_csv_row": full_csv_row,
        "legacy_csv_row": legacy_csv_row,
    }
    if not defer_shared_writes:
        _flush_audit_benchmark_rows([row_payload])
    return row_payload


def format_charter_dashboard_card(out_dir: str, song_id: str = "") -> str:
    """
    Build a clean 10-line Charter's Dashboard Summary Card from a compiled `Output/<song>` package:
      - BPM, Genre/Routing Profile
      - Per-Instrument Gem Counts + `0..6` Tiers + Active Dials
      - Auto-Polish Riffs Locked/Smoothed
      - CARV Status & `Human Flow %`
      - Output path & `CHARTER_NOTES.md` checkpoints
    """
    audit_path = os.path.join(out_dir, "audit_report.txt")
    ini_path = os.path.join(out_dir, "song.ini")
    manifest_path = os.path.join(out_dir, ".build_manifest.json")
    notes_md_path = os.path.join(out_dir, "CHARTER_NOTES.md")

    audit_txt = ""
    if os.path.isfile(audit_path):
        with open(audit_path, "r", encoding="utf-8", errors="replace") as af:
            audit_txt = af.read()
    ini_txt = ""
    if os.path.isfile(ini_path):
        with open(ini_path, "r", encoding="utf-8", errors="replace") as inf:
            ini_txt = inf.read()
    manifest: dict[str, Any] = {}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                manifest = json.load(mf)
        except Exception:
            manifest = {}

    parsed = _parse_scorecard_text(audit_txt, fallback_song_id=song_id or os.path.basename(out_dir))
    tiers: dict[str, str] = {}
    for k_ini in ("diff_guitar", "diff_bass", "diff_drums", "diff_keys", "diff_keys_real", "diff_vocals"):
        m_t = re.search(rf"^{k_ini}\s*=\s*(-?\d+)", ini_txt, flags=re.MULTILINE)
        tiers[k_ini] = m_t.group(1) if m_t else "-"

    hints = manifest.get("chart_hints", {}) if isinstance(manifest.get("chart_hints"), dict) else {}
    resolved_hints_p = os.path.join(out_dir, "_resolved_chart_hints.json")
    resolved_hints: dict[str, Any] = {}
    if os.path.isfile(resolved_hints_p):
        try:
            with open(resolved_hints_p, "r", encoding="utf-8") as rhf:
                loaded_rh = json.load(rhf)
                if isinstance(loaded_rh, dict):
                    resolved_hints = loaded_rh
        except Exception:
            resolved_hints = {}
    profile_str = str(resolved_hints.get("profile") or hints.get("profile") or manifest.get("profile") or "full_band")
    g_dial = resolved_hints.get("guitar_dial", manifest.get("guitar_dial", hints.get("guitar_dial", 5)))
    b_dial = resolved_hints.get("bass_dial", manifest.get("bass_dial", hints.get("bass_dial", 5)))
    d_dial = resolved_hints.get("drums_dial", manifest.get("drums_dial", hints.get("drums_dial", 5)))
    k_dial = resolved_hints.get("keys_dial", manifest.get("keys_dial", hints.get("keys_dial", 5)))
    pk_dial = resolved_hints.get("pro_keys_dial", manifest.get("pro_keys_dial", hints.get("pro_keys_dial", 5)))

    checkpoints_summary = "None (100% clean)"
    if os.path.isfile(notes_md_path):
        try:
            with open(notes_md_path, "r", encoding="utf-8", errors="replace") as cnf:
                cn_raw_lines = cnf.read().splitlines()
            cn_lines = [
                ln.strip()
                for ln in cn_raw_lines
                if ln.strip().startswith(("- [Bar ", "- **`"))
            ]
            if cn_lines:
                checkpoints_summary = f"{len(cn_lines)} checkpoint(s) -> CHARTER_NOTES.md"
        except Exception:
            pass

    lines = [
        f"================================================================================",
        f"  7-BIT ROCKER ({PIPELINE_VERSION}) -- CHARTER'S DASHBOARD SUMMARY CARD",
        f"================================================================================",
        f"  Song & Tempo    : {parsed['song']} | {parsed['bpm']:.1f} BPM | Genre: {parsed['genre']} | Profile: {profile_str} (AI={parsed['ai_mode']})",
        f"  Guitar & Bass   : GUITAR={parsed['gtr_exp']}/{parsed['gtr_hard']}/{parsed['gtr_med']}/{parsed['gtr_easy']} (Tier {tiers['diff_guitar']}, Dial {g_dial}) | BASS={parsed['bass_exp']} Exp (Tier {tiers['diff_bass']}, Dial {b_dial})",
        f"  Drums & Keys    : DRUMS={parsed['drums_exp']} Exp (Tier {tiers['diff_drums']}, Dial {d_dial}) | KEYS={parsed['keys_exp']} Exp (Tier {tiers['diff_keys']}, Dial {k_dial}, ProDial {pk_dial})",
        f"  Vocals & Harms  : VOCALS={parsed['vox_notes']} ({parsed['vox_phrases']}p/{parsed['vox_od']}od) | HARM1/2={parsed['harm1_notes']}/{parsed['harm2_notes']} | Source: {parsed['lyric_tier']}",
        f"  Coach & Polish  : Human Flow: {parsed['human_flow_cell']} | Auto-Polish: {parsed['riff_lock_cell']}",
        f"  CARV & Audit    : Status={parsed['status']} | Familiarity={parsed['transition_familiarity']*100.0:.2f}% | Max Spike={parsed['density_spike_ratio']:.2f}x | Checkpoints: {checkpoints_summary}",
        f"  Packaged Output : {out_dir}",
    ]
    return "\n".join(lines)


ORDERED_17_MODULES: tuple[str, ...] = (
    "charting_rules_and_profiles.py",
    "human_feel_coach.py",
    "difficulty_reducer.py",
    "tempo_and_drums.py",
    "guitar_charter.py",
    "bass_charter.py",
    "keys_and_synths.py",
    "guitar_and_bass.py",
    "fetch_lyrics.py",
    "fetch_instruments.py",
    "vocals_and_harmonies.py",
    "package_song.py",
    "scoreboard_reporter.py",
    "auditor.py",
    "autocharter.py",
    "stitch_album.py",
    "7br.py",
)
ORDERED_16_MODULES: tuple[str, ...] = ORDERED_17_MODULES


def _format_ast_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Format a compact 1-line signature `func_name(arg1, arg2, ...)` from an AST FunctionDef."""
    arg_names = [a.arg for a in node.args.posonlyargs + node.args.args]
    if node.args.vararg:
        arg_names.append(f"*{node.args.vararg.arg}")
    arg_names.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        arg_names.append(f"**{node.args.kwarg.arg}")
    if len(arg_names) > 6:
        sig_args = ", ".join(arg_names[:6]) + ", ..."
    else:
        sig_args = ", ".join(arg_names)
    return f"{node.name}({sig_args})"


def _first_doc_line(node: ast.AST, fallback: str = "") -> str:
    """Extract the first non-empty sentence/line of an AST node's docstring with balanced backticks."""
    doc = ast.get_docstring(node) or ""
    for ln in doc.splitlines():
        s = ln.strip()
        if s:
            if len(s) > 130:
                clipped = s[:130].rstrip()
                if clipped.count("`") % 2 == 1:
                    clipped += "`"
                return clipped + "..."
            return s
    return fallback


def generate_architecture_map_md(
    root_dir: str = ROOT_DIR,
    out_path: str | None = None,
    max_items_per_module: int = 11,
) -> str:
    """
    Scan all 17 root `.py` modules via Python's `ast` module, verify `0` import cycles,
    and write `C:\\AutoCharter\\ARCHITECTURE_MAP.md` (`~200-280` lines) with module line counts,
    internal imports, and key classes + top-level functions with exact `L<start>-L<end>` ranges.
    """
    if out_path is None:
        out_path = os.path.join(root_dir, "ARCHITECTURE_MAP.md")

    known_mod_stems = {os.path.splitext(fn)[0] for fn in ORDERED_17_MODULES}
    import_graph: dict[str, list[str]] = {}
    module_records: list[dict[str, Any]] = []
    total_lines_all = 0

    for fn in ORDERED_17_MODULES:
        fpath = os.path.join(root_dir, fn)
        mod_stem = os.path.splitext(fn)[0]
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8", errors="replace") as f_mod:
            src = f_mod.read()
        line_count = len(src.splitlines())
        total_lines_all += line_count
        tree = ast.parse(src, filename=fn)
        mod_doc = _first_doc_line(tree, fallback=f"{fn} pipeline module.")

        internal_imports: set[str] = set()
        for subnode in ast.walk(tree):
            if isinstance(subnode, ast.Import):
                for alias in subnode.names:
                    top_name = alias.name.split(".")[0]
                    if top_name in known_mod_stems and top_name != mod_stem:
                        internal_imports.add(top_name)
            elif isinstance(subnode, ast.ImportFrom) and subnode.module:
                top_name = subnode.module.split(".")[0]
                if top_name in known_mod_stems and top_name != mod_stem:
                    internal_imports.add(top_name)

        sorted_imports = sorted(internal_imports)
        import_graph[mod_stem] = sorted_imports

        classes: list[dict[str, Any]] = []
        pub_funcs: list[dict[str, Any]] = []
        priv_funcs: list[dict[str, Any]] = []

        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                end_ln = getattr(stmt, "end_lineno", stmt.lineno)
                methods = [
                    b.name
                    for b in stmt.body
                    if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and not b.name.startswith("__")
                ]
                m_str = f" (methods: `{', '.join(methods[:5])}`)" if methods else ""
                desc = _first_doc_line(stmt, fallback="Class definition.") + m_str
                classes.append(
                    {
                        "kind": "class",
                        "sig": f"class {stmt.name}",
                        "start": stmt.lineno,
                        "end": end_ln,
                        "span": max(1, end_ln - stmt.lineno + 1),
                        "desc": desc,
                    }
                )
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_ln = getattr(stmt, "end_lineno", stmt.lineno)
                sig = _format_ast_signature(stmt)
                desc = _first_doc_line(stmt, fallback=f"Top-level function `{stmt.name}`.")
                entry = {
                    "kind": "def",
                    "sig": sig,
                    "start": stmt.lineno,
                    "end": end_ln,
                    "span": max(1, end_ln - stmt.lineno + 1),
                    "desc": desc,
                }
                if stmt.name.startswith("_"):
                    priv_funcs.append(entry)
                else:
                    pub_funcs.append(entry)

        total_defs = len(classes) + len(pub_funcs) + len(priv_funcs)
        selected: list[dict[str, Any]] = list(classes)
        rem_slots = max(1, max_items_per_module - len(selected))
        if len(pub_funcs) <= rem_slots:
            selected.extend(pub_funcs)
            rem_priv = rem_slots - len(pub_funcs)
            if rem_priv > 0 and priv_funcs:
                top_priv = sorted(priv_funcs, key=lambda x: (-x["span"], x["start"]))[: min(2, rem_priv)]
                selected.extend(top_priv)
        else:
            # Keep the most substantial public entry points sorted in file order
            top_pub = sorted(pub_funcs, key=lambda x: (-x["span"], x["start"]))[:rem_slots]
            selected.extend(top_pub)

        selected.sort(key=lambda x: x["start"])
        module_records.append(
            {
                "filename": fn,
                "stem": mod_stem,
                "lines": line_count,
                "doc": mod_doc,
                "imports": sorted_imports,
                "items": selected,
                "total_defs": total_defs,
            }
        )

    # Verify 0 cycles in import_graph via DFS
    visiting: set[str] = set()
    visited: set[str] = set()
    cycles_found = 0

    def _dfs(node: str) -> None:
        nonlocal cycles_found
        visiting.add(node)
        for nbr in import_graph.get(node, []):
            if nbr in visiting:
                cycles_found += 1
            elif nbr not in visited:
                _dfs(nbr)
        visiting.remove(node)
        visited.add(node)

    for m_name in import_graph:
        if m_name not in visited:
            _dfs(m_name)

    dag_status = (
        "`100%` Strictly Acyclic DAG" if cycles_found == 0 else "CYCLES DETECTED -- REFACTOR REQUIRED"
    )
    out_lines: list[str] = [
        f"# 7-Bit Rocker (`{PIPELINE_VERSION}`) — {len(module_records)}-Module AST Architecture Map (`ARCHITECTURE_MAP.md`)",
        "",
        "Auto-generated via Python `ast` inspection (`scoreboard_reporter.generate_architecture_map_md()` / `python 7br.py map`).",
        f"- **Active Root Modules:** `{len(module_records)}` (Topological Leaf -> Orchestrator -> CLI Order)",
        f"- **Total Pipeline Source Lines:** `{total_lines_all:,}` lines",
        f"- **Internal Import Graph Verification:** **`{cycles_found}` import cycles ({dag_status})**",
        "",
        "---",
        "",
    ]

    for idx, rec in enumerate(module_records, start=1):
        imp_str = ", ".join(f"`{m}`" for m in rec["imports"]) if rec["imports"] else "*(None — Pure Leaf)*"
        omitted = max(0, rec["total_defs"] - len(rec["items"]))
        omit_note = f" *(showing `{len(rec['items'])}/{rec['total_defs']}` top-level defs)*" if omitted > 0 else ""
        out_lines.append(
            f"## {idx}. [`{rec['filename']}`]({rec['filename']}) (`{rec['lines']:,}` lines) — Internal Imports: {imp_str}{omit_note}"
        )
        for item in rec["items"]:
            out_lines.append(
                f"- **`L{item['start']}-L{item['end']}`** `{item['sig']}` — {item['desc']}"
            )
        out_lines.append("")

    content = "\n".join(out_lines).rstrip() + "\n"
    _atomic_write_text(out_path, content)
    return out_path

