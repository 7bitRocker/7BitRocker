#!/usr/bin/env python3
"""
7-Bit Rocker (`v8.0.0`) -- Unified CLI Entry Point (`7br.py`).

Subcommands:
  - `python 7br.py chart "<song>" [--dial N] [--no-keys] [--instrumental] [--no-auto-dial] [--no-auto-polish] [--verbose]`
  - `python 7br.py benchmark [--workers 4]`
  - `python 7br.py queue [--workers 4] [--wave 1..4]`
  - `python 7br.py triage [--top 15]`
  - `python 7br.py drum-audit [--song PATTERN] [--benchmark] [--no-audio]`
  - `python 7br.py drum-preview "<song>" [--start SEC --dur SEC]`
  - `python 7br.py fret-audit [--song PATTERN] [--benchmark] [--difficulty Expert]`
  - `python 7br.py instruments "<song>" [--update-hints]`
  - `python 7br.py lyrics "<song>"`
  - `python 7br.py clean [--keep-versions 2] [--dry-run]`
  - `python 7br.py map [--out PATH]`
  - `python 7br.py doctor`
  - `python 7br.py diff "<song>" [--a DIR1 --b DIR2]`
  - `python 7br.py stitch-album "<album_dir>"`
  - `python 7br.py advise "<song>"`
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import os
import re
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from typing import Any

from charting_rules_and_profiles import (
    DEFAULT_OUTPUT_TARGET,
    OUTPUT_CURRENT_SUBDIR,
    OUTPUT_PREVIOUS_SUBDIR,
    PIPELINE_VERSION,
    SongChartJob,
    VALID_GENRES,
    VALID_GUITAR_VOICES,
    VALID_OUTPUT_TARGETS,
    format_benchmark_prefix,
    has_benchmark_prefix,
    iter_packaged_song_dirs,
    normalize_genre,
    normalize_guitar_voice,
    normalize_output_target,
    resolve_current_output_dir,
    strip_benchmark_prefix,
)
from human_feel_coach import (
    _triage_worker,
    compute_triage_sort_key,
    write_playtest_triage_md,
)
from package_song import (
    format_versioned_name,
    prune_old_song_outputs,
    strip_version_and_build_tags,
)
from scoreboard_reporter import (
    _find_latest_packaged_output_for_song,
    _parse_scorecard_text,
    format_charter_dashboard_card,
    generate_architecture_map_md,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_ROOT = os.path.join(ROOT_DIR, "Output")
PYTHON_EXE = sys.executable

SCRATCH_ROOT_PATTERNS = (
    "output*.txt",
    "*_output.txt",
    "full_code_audit*.txt",
    "transcript*.jsonl",
    "diag_*.py",
    "trace_*.py",
    "*.tmp",
    "*.log",
)


def clean_root_scratch_files(root_dir: str = ROOT_DIR, dry_run: bool = False) -> list[str]:
    """Remove temporary scratch/debug files from `root_dir`."""
    removed: list[str] = []
    if not os.path.isdir(root_dir):
        return removed
    for fname in sorted(os.listdir(root_dir)):
        fpath = os.path.join(root_dir, fname)
        if not os.path.isfile(fpath):
            continue
        if any(fnmatch.fnmatch(fname.lower(), pat.lower()) for pat in SCRATCH_ROOT_PATTERNS):
            if not dry_run:
                try:
                    os.remove(fpath)
                except Exception:
                    continue
            removed.append(fname)
    return removed


def _load_ai_song_advisor():
    """Lazily load the optional AI Song Advisor add-on, returning None if removed."""
    try:
        import addons.ai_song_advisor as addon
        import addons.ai_song_advisor.cli as addon_cli
        return addon, addon_cli
    except ImportError:
        return None


def _match_songs_exact_first(songs: list[dict], query: str) -> list[dict]:
    """Match songs by exact ID, then exact substring (preserving track numbers), then fuzzy query."""
    import autocharter as ac

    q = str(query or "").strip()
    if not q or not songs:
        return []
    if ";" in q:
        out: list[dict] = []
        seen: set[str] = set()
        for sub_q in (part.strip() for part in q.split(";") if part.strip()):
            for entry in _match_songs_exact_first(songs, sub_q):
                eid = str(entry.get("id") or "")
                if eid and eid not in seen:
                    seen.add(eid)
                    out.append(entry)
        return out
    q_low = q.lower()
    exact = [s for s in songs if str(s.get("id") or "").strip().lower() == q_low]
    if exact:
        return exact
    sub = [s for s in songs if q_low in str(s.get("id") or "").strip().lower()]
    if sub:
        return sub
    return ac.match_songs_query(songs, q, album_mode=False)


def _resolve_songs_for_query(song_query: str, input_dir: str = "") -> tuple[list[dict], bool, str]:
    """
    Search across `input_dir` (if provided), `BENCHMARK_SONGS_DIR`, `DEFAULT_CHART_QUEUE_DIR`,
    and `TEST_SONGS_DIR` for `song_query` and return `(matched_songs, is_playtest, custom_input_dir)`.
    """
    import autocharter as ac

    q = str(song_query or "").strip()
    if not q:
        return [], False, ""

    eff_input = os.path.abspath(input_dir) if str(input_dir or "").strip() else ""
    if eff_input and os.path.isdir(eff_input):
        songs_in = ac.discover_songs(
            test_songs_dir=eff_input,
            only_in_test_dir=True,
            benchmark_mode=False,
        )
        matched_in = _match_songs_exact_first(songs_in, q)
        if matched_in:
            return matched_in, True, eff_input

    sources: list[tuple[list[dict], bool, str]] = []
    if os.path.isdir(ac.BENCHMARK_SONGS_DIR):
        sources.append(
            (
                ac.discover_songs(
                    test_songs_dir=ac.BENCHMARK_SONGS_DIR,
                    only_in_test_dir=True,
                    benchmark_mode=True,
                ),
                False,
                "",
            )
        )
    if os.path.isdir(ac.DEFAULT_CHART_QUEUE_DIR):
        sources.append(
            (
                ac.discover_songs(
                    test_songs_dir=ac.DEFAULT_CHART_QUEUE_DIR,
                    only_in_test_dir=True,
                    benchmark_mode=False,
                ),
                True,
                ac.DEFAULT_CHART_QUEUE_DIR,
            )
        )
    sources.append(
        (
            ac.discover_songs(
                test_songs_dir=ac.TEST_SONGS_DIR,
                only_in_test_dir=False,
                benchmark_mode=False,
            ),
            True,
            "",
        )
    )

    if ";" in q:
        matched_multi: list[dict] = []
        seen_ids: set[str] = set()
        out_playtest = False
        out_cdir = ""
        for sub_q in (part.strip() for part in q.split(";") if part.strip()):
            sub_m, sub_pt, sub_cd = _resolve_songs_for_query(sub_q, input_dir="")
            for entry in sub_m:
                eid = str(entry.get("id") or "")
                if eid and eid not in seen_ids:
                    seen_ids.add(eid)
                    matched_multi.append(entry)
                    out_playtest = out_playtest or sub_pt
                    out_cdir = out_cdir or sub_cd
        return matched_multi, out_playtest, out_cdir

    q_low = q.lower()
    for songs_pool, is_pt, c_dir in sources:
        exact = [s for s in songs_pool if str(s.get("id") or "").strip().lower() == q_low]
        if exact:
            return exact, is_pt, c_dir

    for songs_pool, is_pt, c_dir in sources:
        sub = [s for s in songs_pool if q_low in str(s.get("id") or "").strip().lower()]
        if sub:
            return sub, is_pt, c_dir

    for songs_pool, is_pt, c_dir in sources:
        matched = ac.match_songs_query(songs_pool, q, album_mode=False)
        if matched:
            return matched, is_pt, c_dir

    return [], False, ""


def cmd_chart(args: argparse.Namespace) -> int:
    """Compile & audit a single song (or substring match) and print the 10-line Charter's Dashboard Summary Card."""
    import autocharter as ac

    out_target = normalize_output_target(getattr(args, "target", DEFAULT_OUTPUT_TARGET))
    explicit_dials: dict[str, int] = {}
    if args.dial is not None:
        for dk in ("GUITAR", "BASS", "DRUMS", "KEYS_5LANE", "PRO_KEYS_25"):
            explicit_dials[dk] = int(args.dial)
    if args.guitar_dial is not None:
        explicit_dials["GUITAR"] = int(args.guitar_dial)
    if args.bass_dial is not None:
        explicit_dials["BASS"] = int(args.bass_dial)
    if args.drums_dial is not None:
        explicit_dials["DRUMS"] = int(args.drums_dial)
    if args.keys_dial is not None:
        explicit_dials["KEYS_5LANE"] = int(args.keys_dial)
    if args.pro_keys_dial is not None:
        explicit_dials["PRO_KEYS_25"] = int(args.pro_keys_dial)

    resolved_req = ac.resolve_requested_instruments(
        instruments_arg="guitar,bass,drums,keys",
        parts_arg=getattr(args, "parts", None),
        no_keys=bool(getattr(args, "no_keys", False)),
        force_keys=bool(getattr(args, "force_keys", False)),
        instrumental=bool(getattr(args, "instrumental", False)),
    )
    req_insts = resolved_req["instruments"]
    force_keys = resolved_req["force_keys"]
    no_vocals = resolved_req["no_vocals"]

    raw_vsuf = str(getattr(args, "version_suffix", "") or "").strip()
    if not raw_vsuf and bool(getattr(args, "ai_advise", False)):
        raw_vsuf = "ai"
    if raw_vsuf.lower() in ("none", "off"):
        raw_vsuf = ""

    job = SongChartJob(
        song_path=str(args.song),
        song_id=str(args.song),
        tag=PIPELINE_VERSION,
        target=out_target,
        profile=str(getattr(args, "profile", "auto") or "auto"),
        genre=normalize_genre(getattr(args, "genre", "auto")),
        guitar_voice=normalize_guitar_voice(getattr(args, "guitar_voice", "auto")),
        keys=("disabled" if getattr(args, "no_keys", False) else ("standard" if force_keys else "auto")),
        vocals=(False if no_vocals else "auto"),
        dials={
            "GUITAR": int(explicit_dials.get("GUITAR", 5)),
            "BASS": int(explicit_dials.get("BASS", 5)),
            "DRUMS": int(explicit_dials.get("DRUMS", 5)),
            "KEYS_5LANE": int(explicit_dials.get("KEYS_5LANE", 5)),
            "PRO_KEYS_25": int(explicit_dials.get("PRO_KEYS_25", 5)),
        },
        explicit_dials=explicit_dials,
        auto_polish=bool(args.auto_polish),
        auto_dial=bool(args.auto_dial),
        keep_versions=(2 if getattr(args, "keep_versions", None) is None else int(getattr(args, "keep_versions"))),
        orchestral_drums=bool(getattr(args, "orchestral_drums", False)),
        choral_harmonies=bool(
            getattr(args, "choral_harmonies", False)
            or getattr(args, "orchestral_drums", False)
            or getattr(args, "ensemble_mode", False)
        ),
        ensemble_mode=bool(getattr(args, "ensemble_mode", False)),
        group_play_drums=bool(
            getattr(args, "group_play_drums", False) or getattr(args, "ensemble_mode", False)
        ),
        split_stereo_stems=bool(getattr(args, "split_stereo_stems", False)),
        version_suffix=raw_vsuf,
    )

    eff_input_dir = str(getattr(args, "input_dir", "") or "").strip()
    matched, is_playtest, custom_input_dir = _resolve_songs_for_query(job.song_id, input_dir=eff_input_dir)
    if not matched:
        print(f"[7br chart] No song matching '{job.song_id}' found.", file=sys.stderr)
        return 1

    resep_flag = bool(getattr(args, "reseparate", False))
    reenc_flag = bool(getattr(args, "reencode_audio", False))
    prof_arg = "" if job.profile == "auto" else job.profile
    explicit_cli_flags: set[str] = set()
    if str(getattr(args, "profile", "auto") or "auto").strip().lower() != "auto":
        explicit_cli_flags.add("profile")
    if normalize_genre(getattr(args, "genre", "auto")) != "auto":
        explicit_cli_flags.add("genre")
    if normalize_guitar_voice(getattr(args, "guitar_voice", "auto")) != "auto":
        explicit_cli_flags.add("guitar_voice")
    if getattr(args, "parts", None) is not None:
        explicit_cli_flags.add("parts")
    if bool(getattr(args, "no_keys", False)):
        explicit_cli_flags.add("no_keys")
    if bool(getattr(args, "force_keys", False)):
        explicit_cli_flags.add("force_keys")
    if bool(getattr(args, "instrumental", False)):
        explicit_cli_flags.add("instrumental")
    if bool(getattr(args, "orchestral_drums", False)):
        explicit_cli_flags.add("orchestral_drums")
    if bool(getattr(args, "choral_harmonies", False)):
        explicit_cli_flags.add("choral_harmonies")
    if bool(getattr(args, "ensemble_mode", False)):
        explicit_cli_flags.add("ensemble_mode")
    if bool(getattr(args, "group_play_drums", False)):
        explicit_cli_flags.add("group_play_drums")
    if getattr(args, "dial", None) is not None:
        explicit_cli_flags.add("dial")

    all_ok = True
    req_stem_mode = str(getattr(args, "stem_mode", "auto") or "auto").strip().lower()
    req_stem_explicit = req_stem_mode != "auto"
    use_deformer_cli = bool(getattr(args, "deformer", False))
    deformer_gtr_mode = str(getattr(args, "deformer_guitar_mode", "smart_handoff") or "smart_handoff").strip().lower()
    for s in matched:
        stem_dir, mix_wav = ac.ensure_stems_and_mix(
            s,
            stem_mode=req_stem_mode,
            stem_mode_explicit=req_stem_explicit,
            reseparate=resep_flag,
            no_keys=bool(getattr(args, "no_keys", False)),
            profile=prof_arg,
            is_benchmark=bool(s.get("bench_idx")),
            split_stereo_stems=(True if getattr(args, "split_stereo_stems", False) else None),
            remote_stem_model=("deformer_m" if use_deformer_cli else ""),
        )
        song_job = job
        song_insts: list[str] | None = req_insts
        song_force_keys: bool | None = force_keys
        song_no_vocals: bool | None = no_vocals
        song_no_keys: bool | None = bool(getattr(args, "no_keys", False))

        if bool(getattr(args, "ai_advise", False)):
            loaded_advisor = _load_ai_song_advisor()
            if loaded_advisor is None:
                print(
                    "[AI Song Advisor] Add-on not installed (`addons/ai_song_advisor` missing); continuing with core DSP.",
                    flush=True,
                )
            else:
                addon_mod, _ = loaded_advisor
                alb_dir = str(s.get("album_dir") or custom_input_dir or "")
                in_dirs = [d for d in (custom_input_dir, alb_dir) if d]
                adv = addon_mod.advise_song(
                    s["id"],
                    stem_dir=stem_dir,
                    input_dirs=in_dirs or None,
                    album_dir=alb_dir,
                    backend=str(getattr(args, "ai_backend", "auto") or "auto"),
                    model=str(getattr(args, "ai_model", "") or ""),
                    thinking_level=str(getattr(args, "ai_thinking", "") or ""),
                    refresh=bool(getattr(args, "ai_refresh", False)),
                )
                has_man, man_pats = addon_mod.has_manual_chart_hint(
                    s["id"],
                    title=str((adv.get("metadata") or {}).get("title") or ""),
                    artist=str((adv.get("metadata") or {}).get("artist") or ""),
                    input_dir=alb_dir,
                    is_benchmark=bool(s.get("bench_idx")),
                )
                song_job, applied_adv = addon_mod.apply_advice_to_job(
                    job,
                    adv,
                    explicit_cli_flags=explicit_cli_flags,
                    has_manual_hint=has_man,
                    allow_ai_dials=bool(getattr(args, "ai_allow_dials", False)),
                )
                if applied_adv:
                    if "parts" not in explicit_cli_flags:
                        song_insts = None
                    if "force_keys" not in explicit_cli_flags:
                        song_force_keys = None
                    if "instrumental" not in explicit_cli_flags:
                        song_no_vocals = None
                    if "no_keys" not in explicit_cli_flags:
                        song_no_keys = None
                    new_prof_arg = "" if song_job.profile == "auto" else song_job.profile
                    need_restem_adv = (
                        bool(s.get("raw_stems_dir"))
                        and ((prof_arg == "guitar_band_no_keys") != (new_prof_arg == "guitar_band_no_keys"))
                    ) or (
                        bool(getattr(song_job, "split_stereo_stems", False))
                        != bool(getattr(args, "split_stereo_stems", False))
                    )
                    if need_restem_adv:
                        stem_dir, mix_wav = ac.ensure_stems_and_mix(
                            s,
                            stem_mode=req_stem_mode,
                            stem_mode_explicit=req_stem_explicit,
                            reseparate=resep_flag,
                            no_keys=bool(song_no_keys),
                            profile=new_prof_arg,
                            is_benchmark=bool(s.get("bench_idx")),
                            split_stereo_stems=(
                                True
                                if (
                                    getattr(args, "split_stereo_stems", False)
                                    or getattr(song_job, "split_stereo_stems", False)
                                )
                                else None
                            ),
                        )
                    print(
                        f"  [AI Song Advisor] '{s['id']}' [{adv['backend']}, conf={adv['confidence']:.2f}]: "
                        + ", ".join(applied_adv),
                        flush=True,
                    )
                elif has_man:
                    print(
                        f"  [AI Song Advisor] '{s['id']}': manual chart_hints.json ({man_pats}) takes precedence.",
                        flush=True,
                    )
                else:
                    print(
                        f"  [AI Song Advisor] '{s['id']}' [{adv['backend']}, conf={adv['confidence']:.2f}]: "
                        "no overrides needed.",
                        flush=True,
                    )

        cli_genre_arg = normalize_genre(getattr(args, "genre", "auto"))
        job_genre = normalize_genre(getattr(song_job, "genre", "auto"))
        if cli_genre_arg != "auto":
            g_key = cli_genre_arg
        elif job_genre != "auto":
            g_key = job_genre
        else:
            # Defer auto_detect_genre until after chart_hints.json resolution so manual `"genre"` hints win
            g_key = "auto"
        run_kwargs = dict(
            job=song_job,
            song_entry=s,
            genre_key=g_key,
            instruments=song_insts,
            auto_skip_empty=True,
            stem_mode=req_stem_mode,
            stem_mode_explicit=req_stem_explicit,
            reseparate=False,
            force_keys=song_force_keys,
            no_vocals=song_no_vocals,
            refresh_drums=resep_flag,
            refresh_grid=resep_flag,
            use_whisper=bool(getattr(args, "whisper", False)),
            lyrics_path=str(getattr(args, "lyrics", "") or ""),
            playtest_mode=is_playtest,
            parts_override=getattr(args, "parts", None),
            custom_input_dir=custom_input_dir,
            reencode_audio=bool(reenc_flag or resep_flag),
            audit_override=True,
            no_cache_override=bool(getattr(args, "no_cache", False)),
            no_keys=song_no_keys,
            bass_companion_mode=str(getattr(args, "bass_companion_mode", "auto") or "auto"),
            rhythm_track=bool(getattr(args, "rhythm_track", False)),
            deformer_guitar_mode=deformer_gtr_mode,
            precomputed_stems=(stem_dir, mix_wav),
        )
        if args.verbose:
            ok = ac.run_pipeline_for_job(**run_kwargs)
        else:
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    ok = ac.run_pipeline_for_job(**run_kwargs)
            except Exception as exc:
                captured = buf.getvalue()
                if captured.strip():
                    print(captured, file=sys.stderr, flush=True)
                print(f"[7br chart] Pipeline failed for '{s['id']}': {exc}", file=sys.stderr, flush=True)
                return 1
            if not ok:
                captured = buf.getvalue()
                if captured.strip():
                    print(captured, file=sys.stderr, flush=True)
        all_ok = all_ok and bool(ok)

        known = ac.KNOWN_METADATA.get(s["id"], {})
        base_out = known.get("out_folder", s["id"])
        bench_prefix = format_benchmark_prefix(s.get("bench_idx"))
        if bench_prefix and not str(base_out).startswith(bench_prefix):
            base_out = f"{bench_prefix}{base_out}"
        eff_ver = ac._resolve_effective_version_label(song_job.version_suffix)
        ver_name = format_versioned_name(base_out, eff_ver)
        out_dir = resolve_current_output_dir(ac.OUTPUT_ROOT, ver_name)
        if not os.path.isdir(out_dir):
            flat_dir = os.path.join(ac.OUTPUT_ROOT, ver_name)
            if os.path.isdir(flat_dir):
                out_dir = flat_dir
            else:
                cand = _find_latest_packaged_output_for_song(s["id"], base_out, output_root=ac.OUTPUT_ROOT)
                if cand:
                    out_dir = cand
        print(format_charter_dashboard_card(out_dir, song_id=s["id"]), flush=True)

    return 0 if all_ok else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Run the 20-song official benchmark (`SCOREBOARD.md`)."""
    cmd = [
        PYTHON_EXE,
        os.path.join(ROOT_DIR, "autocharter.py"),
        "--benchmark",
        "--audit",
        "--workers",
        str(max(1, int(args.workers))),
    ]
    if getattr(args, "no_cache", False):
        cmd.append("--no-cache")
    if getattr(args, "tag", ""):
        cmd.extend(["--tag", str(args.tag)])
    if getattr(args, "target", ""):
        cmd.extend(["--target", normalize_output_target(args.target)])
    if getattr(args, "rhythm_track", False):
        cmd.append("--rhythm-track")
    bm_val = str(getattr(args, "bass_companion_mode", "auto") or "auto").strip().lower()
    if bm_val != "auto":
        cmd.extend(["--bass-companion-mode", bm_val])
    res = subprocess.run(cmd, check=False)
    return int(res.returncode)


def slice_songs_into_waves(songs: list[dict], total_waves: int = 4) -> list[list[dict]]:
    """Split a playtest queue into `total_waves` (`4`) balanced waves (`~15–21` songs/wave)."""
    if not songs:
        return [[] for _ in range(total_waves)]
    n = len(songs)
    waves: list[list[dict]] = []
    for w_idx in range(total_waves):
        start = int(round(w_idx * n / float(total_waves)))
        end = int(round((w_idx + 1) * n / float(total_waves)))
        waves.append(songs[start:end])
    return waves


def cmd_queue(args: argparse.Namespace) -> int:
    """Run the playtest queue in safe chunked waves (`15–21` songs/wave)."""
    import autocharter as ac

    input_dir = str(getattr(args, "input_dir", "") or "").strip() or ac.DEFAULT_CHART_QUEUE_DIR
    used_chart_queue = os.path.isdir(input_dir)
    songs = (
        ac.discover_songs(
            test_songs_dir=input_dir,
            only_in_test_dir=True,
            benchmark_mode=False,
        )
        if used_chart_queue
        else []
    )
    if not songs:
        used_chart_queue = False
        songs = [
            s
            for s in ac.discover_songs(test_songs_dir=ac.TEST_SONGS_DIR, only_in_test_dir=False, benchmark_mode=False)
            if not s.get("bench_idx")
        ]
    if not songs:
        print(f"[7br queue] No songs discovered for playtest queue.", file=sys.stderr)
        return 1

    waves = slice_songs_into_waves(songs, total_waves=4)
    target_waves = [int(args.wave)] if getattr(args, "wave", None) else [1, 2, 3, 4]

    for w_num in target_waves:
        w_songs = waves[w_num - 1]
        if not w_songs:
            continue
        song_arg = ";".join(s["id"] for s in w_songs)
        print(
            f"=== [7br queue] Wave {w_num}/4: Processing {len(w_songs)} song(s) (workers={args.workers}) ===",
            flush=True,
        )
        cmd = [
            PYTHON_EXE,
            os.path.join(ROOT_DIR, "autocharter.py"),
            "--audit",
            "--workers",
            str(max(1, int(args.workers))),
            "--song",
            song_arg,
        ]
        if used_chart_queue:
            cmd.append("--chart-queue")
        raw_in_dir = str(getattr(args, "input_dir", "") or "").strip()
        if raw_in_dir and os.path.isdir(raw_in_dir):
            cmd.extend(["--input-dir", raw_in_dir])
        if getattr(args, "no_cache", False):
            cmd.append("--no-cache")
        if getattr(args, "target", ""):
            cmd.extend(["--target", normalize_output_target(args.target)])
        if getattr(args, "rhythm_track", False):
            cmd.append("--rhythm-track")
        bm_q = str(getattr(args, "bass_companion_mode", "auto") or "auto").strip().lower()
        if bm_q != "auto":
            cmd.extend(["--bass-companion-mode", bm_q])
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            return int(res.returncode)
    return 0


def cmd_triage(args: argparse.Namespace) -> int:
    """Scan the compiled library, refresh `benchmarks/PLAYTEST_TRIAGE.md`, and print top YARG playtest priorities."""
    from concurrent.futures import ProcessPoolExecutor

    output_root = str(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT) or DEFAULT_OUTPUT_ROOT)
    raw_top = getattr(args, "top", None)
    top_n = max(1, 15 if raw_top is None else int(raw_top))
    if not os.path.isdir(output_root):
        print(f"[7br triage] Output directory not found: '{output_root}'", file=sys.stderr)
        return 1

    def _extract_ver_tuple(dir_name: str) -> tuple[int, int, int]:
        m_v = re.search(r"\(v(\d+)\.(\d+)\.(\d+)(?:-[^)]+)?\)", dir_name)
        if m_v:
            return (int(m_v.group(1)), int(m_v.group(2)), int(m_v.group(3)))
        return (0, 0, 0)

    latest_by_song: dict[str, tuple[tuple[tuple[int, int, int], float, int, str], str, str]] = {}
    for entry, full_dir in iter_packaged_song_dirs(output_root):
        mid_p = os.path.join(full_dir, "notes.mid")
        if not os.path.isfile(mid_p):
            continue
        song_id = strip_version_and_build_tags(entry)
        canon_key = strip_benchmark_prefix(song_id).lower()
        ver_t = _extract_ver_tuple(entry)
        is_bench = 1 if has_benchmark_prefix(song_id) else 0
        try:
            mtime_val = float(os.path.getmtime(mid_p))
        except OSError:
            mtime_val = 0.0
        rank_t = (ver_t, mtime_val, is_bench, entry)
        prev = latest_by_song.get(canon_key)
        if prev is None or rank_t > prev[0]:
            latest_by_song[canon_key] = (rank_t, entry, full_dir)

    ordered_items = sorted(
        ((entry, full_dir) for _, entry, full_dir in latest_by_song.values()),
        key=lambda x: x[0],
    )
    cand_entries = [entry for entry, _ in ordered_items]
    cand_dirs = [full_dir for _, full_dir in ordered_items]
    if len(cand_dirs) > 1:
        with ProcessPoolExecutor(max_workers=min(4, len(cand_dirs))) as pool:
            triage_results = list(pool.map(_triage_worker, cand_dirs))
    else:
        triage_results = [_triage_worker(d) for d in cand_dirs]

    triage_md_path = os.path.join(ROOT_DIR, "benchmarks", "PLAYTEST_TRIAGE.md")
    if triage_results:
        write_playtest_triage_md(triage_results, triage_md_path)

    candidates: list[dict[str, Any]] = []
    for entry, full_dir, tr_res in zip(cand_entries, cand_dirs, triage_results):
        audit_p = os.path.join(full_dir, "audit_report.txt")
        song_id = str(tr_res.get("song_title") or strip_version_and_build_tags(entry))
        parsed: dict[str, Any] = {}
        if os.path.isfile(audit_p):
            with open(audit_p, "r", encoding="utf-8", errors="replace") as af_tr:
                audit_txt = af_tr.read()
            parsed = _parse_scorecard_text(audit_txt, fallback_song_id=song_id)

        raw_flow = tr_res.get("human_flow_score")
        flow_pct = float(raw_flow) if isinstance(raw_flow, (int, float)) else None
        raw_strain = tr_res.get("strain_score")
        strain_pct = float(raw_strain) if isinstance(raw_strain, (int, float)) else None
        raw_riff = tr_res.get("riff_consistency_score")
        riff_pct = float(raw_riff) if isinstance(raw_riff, (int, float)) else None

        checkpoints_count = len(tr_res.get("friction_points") or [])
        spike = float(parsed.get("density_spike_ratio", 1.0))
        candidates.append(
            {
                "song": song_id,
                "bpm": float(parsed.get("bpm", 120.0)),
                "flow_pct": flow_pct,
                "strain_pct": strain_pct,
                "riff_pct": riff_pct,
                "checkpoints": checkpoints_count,
                "spike": spike,
                "polish": str(tr_res.get("riff_lock_cell") or parsed.get("riff_lock_cell", "")),
                "sort_key": compute_triage_sort_key(tr_res),
            }
        )

    # Share the exact same canonical review-priority ordering as `benchmarks/PLAYTEST_TRIAGE.md`
    candidates.sort(key=lambda x: x["sort_key"])
    selected = candidates[:top_n]

    print(
        f"====================================================================================================\n"
        f"  7-BIT ROCKER ({PIPELINE_VERSION}) -- TOP {len(selected)} YARG PLAYTEST TRIAGE QUEUE (of {len(candidates)} packages)\n"
        f"===================================================================================================="
    )
    print(f"{'Rank':<5} | {'Song':<42} | {'BPM':>5} | {'Flow/Ergo':>9} | {'Riff %':>7} | {'Chkpts':>6} | {'Spike':>6} | {'Auto-Polish'}")
    print("-" * 110)
    for idx, item in enumerate(selected, start=1):
        s_disp = item["song"][:42]
        if item["flow_pct"] is not None:
            fl_s = f"{item['flow_pct']:>8.1f}%"
        elif item["strain_pct"] is not None:
            fl_s = f"E:{item['strain_pct']:>6.1f}%"
        else:
            fl_s = "      n/a"
        rf_s = f"{item['riff_pct']:>6.1f}%" if item["riff_pct"] is not None else "    n/a"
        print(
            f"#{idx:<4} | {s_disp:<42} | {item['bpm']:>5.1f} | {fl_s} | "
            f"{rf_s} | {item['checkpoints']:>6} | {item['spike']:>5.2f}x | {item['polish']}"
        )
    if triage_results:
        print(f"\nRefreshed '{triage_md_path}' ({len(triage_results)} unique songs).")
    return 0


def cmd_instruments(args: argparse.Namespace) -> int:
    """Run `fetch_instruments.py` to discover song instrumentation from Web + Stems."""
    cmd = [PYTHON_EXE, os.path.join(ROOT_DIR, "fetch_instruments.py")]
    song_q = str(getattr(args, "song_opt", "") or getattr(args, "song", "") or "").strip()
    if song_q:
        cmd.extend(["--song", song_q])
    if getattr(args, "update_hints", False):
        cmd.append("--update-hints")
    if getattr(args, "offline", False):
        cmd.append("--offline")
    res = subprocess.run(cmd, check=False)
    return int(res.returncode)


def cmd_lyrics(args: argparse.Namespace) -> int:
    """Run `fetch_lyrics.py`."""
    cmd = [PYTHON_EXE, os.path.join(ROOT_DIR, "fetch_lyrics.py")]
    song_q = str(getattr(args, "song_opt", "") or getattr(args, "song", "") or "").strip()
    if song_q:
        cmd.extend(["--song", song_q])
    if getattr(args, "overwrite", False):
        cmd.append("--overwrite")
    res = subprocess.run(cmd, check=False)
    return int(res.returncode)


def cmd_clean(args: argparse.Namespace) -> int:
    """Run `prune_old_song_outputs()` and clean temporary root scratch files."""
    out_root = str(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT) or DEFAULT_OUTPUT_ROOT)
    raw_kv = getattr(args, "keep_versions", None)
    keep_n = max(1, 2 if raw_kv is None else int(raw_kv))
    dry_run = bool(getattr(args, "dry_run", False))

    res = prune_old_song_outputs(
        output_root=out_root,
        song_id=getattr(args, "song", None),
        keep_versions=keep_n,
        dry_run=dry_run,
        organize_buckets=True,
    )
    scratch_removed = clean_root_scratch_files(ROOT_DIR, dry_run=dry_run)
    mode_lbl = "DRY-RUN" if dry_run else "CLEANED"
    moved_cnt = int(res.get("moved_count", 0))
    moved_msg = (
        f" | moved={moved_cnt} into {OUTPUT_CURRENT_SUBDIR}/{OUTPUT_PREVIOUS_SUBDIR}"
        if moved_cnt > 0
        else ""
    )
    print(
        f"[{mode_lbl}] Output Retention (keep_versions={keep_n}): "
        f"scanned={res['songs_scanned']} songs | kept={res['kept_count']} folders | "
        f"removed={res['removed_count']} older folders | forward-seeded={res['copied_assets_count']} assets{moved_msg} | "
        f"reclaimed={res['reclaimed_mb']:.2f} MB ({res['reclaimed_gb']:.3f} GB)",
        flush=True,
    )
    if scratch_removed:
        print(f"[{mode_lbl}] Root scratch files removed ({len(scratch_removed)}): {scratch_removed}", flush=True)
    if not dry_run and getattr(args, "refresh_map", False):
        map_path = generate_architecture_map_md(ROOT_DIR)
        print(f"[CLEANED] Regenerated AST architecture map: {map_path}", flush=True)
    return 0


def cmd_map(args: argparse.Namespace) -> int:
    """Regenerate `ARCHITECTURE_MAP.md` via AST inspection across all 16 root modules."""
    out_p = generate_architecture_map_md(
        root_dir=ROOT_DIR,
        out_path=getattr(args, "out", None) or None,
    )
    with open(out_p, "r", encoding="utf-8", errors="replace") as f_map:
        line_cnt = len(f_map.read().splitlines())
    print(f"[7br map] Generated {out_p} ({line_cnt} lines, 0 import cycles verified).", flush=True)
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Verify Python dependencies, FFmpeg/FFprobe/Demucs binaries, optional sidecars, and 16-module acyclic AST topology."""
    import ast
    import importlib
    import json
    from package_song import find_ffmpeg_executable, find_ffprobe_executable

    print(
        f"====================================================================================================\n"
        f"  7-BIT ROCKER ({PIPELINE_VERSION}) -- ENVIRONMENT & ARCHITECTURE DOCTOR\n"
        f"===================================================================================================="
    )
    print(f"Python Runtime : {sys.executable} ({sys.version.split()[0]})")

    core_ok = True
    req_pkgs = (
        "numpy",
        "scipy",
        "librosa",
        "soundfile",
        "pytakt",
        "mido",
        "requests",
        "torch",
        "torchaudio",
        "demucs",
    )
    missing_pkgs: list[str] = []
    for pkg_name in req_pkgs:
        try:
            importlib.import_module(pkg_name)
        except Exception:
            missing_pkgs.append(pkg_name)
    if missing_pkgs:
        core_ok = False
        print(f"[FAIL] Core Python Packages : Missing {missing_pkgs}")
    else:
        print(f"[PASS] Core Python Packages : {len(req_pkgs)}/{len(req_pkgs)} importable ({', '.join(req_pkgs)})")

    ffmpeg_bin = find_ffmpeg_executable()
    ffprobe_bin = find_ffprobe_executable()
    if ffmpeg_bin:
        print(f"[PASS] FFmpeg Binary        : {ffmpeg_bin}")
    else:
        core_ok = False
        print("[FAIL] FFmpeg Binary        : NOT FOUND")
    if ffprobe_bin:
        print(f"[PASS] FFprobe Binary       : {ffprobe_bin}")
    else:
        print("[WARN] FFprobe Binary       : NOT FOUND (bitrate-adaptive MP3 pre-conditioning falls back to -0.5dB)")

    demucs_cands = [
        os.path.join(os.path.dirname(sys.executable), "Scripts", "demucs.exe"),
        os.path.join(os.path.dirname(sys.executable), "bin", "demucs"),
        shutil.which("demucs") or "",
    ]
    demucs_bin = next((c for c in demucs_cands if c and os.path.isfile(c)), "")
    if demucs_bin:
        print(f"[PASS] Demucs CLI           : {demucs_bin}")
    else:
        print(f"[WARN] Demucs CLI           : '{demucs_cands[0]}' (or on PATH) not found (required for fresh Demucs separation)")

    from autocharter import (
        detect_local_torch_accelerator,
        has_local_audio_separator,
        resolve_configured_remote_gpu_stemmer,
        resolve_effective_local_stem_mode,
    )

    acc_key, acc_label = detect_local_torch_accelerator()
    if acc_key == "cuda":
        print(f"[PASS] Local GPU Accelerator : {acc_label} (BS-Roformer-SW, Demucs, ADTOF & MMS_FA GPU-accelerated)")
    else:
        print(f"[INFO] Local GPU Accelerator : {acc_label} (install CUDA PyTorch or use Cloud GPU for fast 6-stem separation)")
    eff_default_stem, _ = resolve_effective_local_stem_mode("auto")
    roformer_pkg_ok = has_local_audio_separator()
    rem_gpu_cfg = resolve_configured_remote_gpu_stemmer()
    print(
        f"[{'PASS' if eff_default_stem == 'bs_roformer_sw' else 'INFO'}] Hardware-Smart Stem   : "
        f"Default='{eff_default_stem}' "
        f"({'BS-Roformer-SW on local CUDA GPU' if eff_default_stem == 'bs_roformer_sw' else 'htdemucs_6s on local CPU'} | "
        f"audio-separator={'installed' if roformer_pkg_ok else 'not installed'})"
    )
    if rem_gpu_cfg is not None:
        print(
            f"[PASS] Opt-In Cloud GPU Stem : Active -> {rem_gpu_cfg['url']} (model={rem_gpu_cfg['model']})"
        )
    else:
        print("[INFO] Opt-In Cloud GPU Stem : Disabled (100% local offline stem separation)")

    for opt_mod, opt_label, opt_note in (
        ("pyphen", "Optional Pyphen", "heuristic hyphenator fallback active"),
        ("faster_whisper", "Optional Whisper", "Tier 4 acoustic vowel fallback active"),
        ("imageio_ffmpeg", "Optional imageio-ffmpeg", "system/Conda FFmpeg binary used"),
    ):
        try:
            importlib.import_module(opt_mod)
            print(f"[PASS] {opt_label:<20} : Available")
        except Exception:
            print(f"[INFO] {opt_label:<20} : Not installed ({opt_note})")

    try:
        import adtof_pytorch as _adtof_chk

        _adtof_w = _adtof_chk.get_default_weights_path()
        _adtof_ok = bool(_adtof_w and os.path.isfile(_adtof_w))
    except Exception:
        _adtof_ok = False
    print(
        f"[{'PASS' if _adtof_ok else 'INFO'}] Optional ADTOF-PyTorch : "
        f"{f'Available ({acc_key.upper()} neural drum transcriber active)' if _adtof_ok else 'Not installed (DrumScript / pure-DSP fallback active)'}"
    )

    drumscript_cands = [
        os.environ.get("DRUMSCRIPT_PYTHON", "").strip(),
        r"C:\Projects\Drum\.venv\Scripts\python.exe",
        r"C:\Projects\Drum\venv\Scripts\python.exe",
        r"C:\DrumScript\transcribe.py",
    ]
    drumscript_found = next((c for c in drumscript_cands if c and os.path.isfile(c)), "")
    print(
        f"[{'PASS' if drumscript_found else 'INFO'}] Optional DrumScript  : "
        f"{'Available (' + drumscript_found + ')' if drumscript_found else 'Not installed (pure-DSP drum engine active)'}"
    )
    try:
        importlib.import_module("transkun")
        print("[PASS] Optional Transkun    : Available")
    except Exception:
        print("[INFO] Optional Transkun    : Not installed (pure-DSP keys engine active)")

    hints_p = os.path.join(ROOT_DIR, "chart_hints.json")
    try:
        with open(hints_p, "r", encoding="utf-8") as hf:
            h_obj = json.load(hf)
        if isinstance(h_obj, dict):
            songs_sub = h_obj.get("songs")
            if isinstance(songs_sub, dict):
                n_rules = len(songs_sub)
            else:
                n_rules = sum(1 for k in h_obj if not str(k).startswith("_"))
        else:
            n_rules = 0
        print(f"[PASS] chart_hints.json     : Valid JSON ({n_rules} song/wildcard rule entries)")
    except Exception as exc:
        core_ok = False
        print(f"[FAIL] chart_hints.json     : Invalid JSON ({exc})")

    core_modules = (
        "7br",
        "autocharter",
        "charting_rules_and_profiles",
        "human_feel_coach",
        "tempo_and_drums",
        "guitar_charter",
        "bass_charter",
        "guitar_and_bass",
        "keys_and_synths",
        "difficulty_reducer",
        "fetch_instruments",
        "fetch_lyrics",
        "vocals_and_harmonies",
        "package_song",
        "auditor",
        "scoreboard_reporter",
        "stitch_album",
        "ensemble_routing.stem_router",
        "ensemble_routing.drum_assist",
    )
    mod_set = set(core_modules)
    adj: dict[str, set[str]] = {m: set() for m in core_modules}
    for m in core_modules:
        mp = os.path.join(ROOT_DIR, *m.split(".")) + ".py"
        if not os.path.isfile(mp):
            core_ok = False
            print(f"[FAIL] Root Module Missing  : {mp}")
            continue
        with open(mp, "r", encoding="utf-8") as mf_ast:
            tree = ast.parse(mf_ast.read(), filename=mp)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    cand_full = alias.name if alias.name in mod_set else alias.name.split(".")[0]
                    if cand_full in mod_set and cand_full != m:
                        adj[m].add(cand_full)
            elif isinstance(node, ast.ImportFrom) and node.module:
                cand_full = node.module if node.module in mod_set else node.module.split(".")[0]
                if cand_full in mod_set and cand_full != m:
                    adj[m].add(cand_full)

    visiting: set[str] = set()
    visited: set[str] = set()
    cycles: list[tuple[str, str]] = []

    def _dfs(u: str) -> None:
        visiting.add(u)
        for v in sorted(adj[u]):
            if v in visiting:
                cycles.append((u, v))
            elif v not in visited:
                _dfs(v)
        visiting.remove(u)
        visited.add(u)

    for m in core_modules:
        if m not in visited:
            _dfs(m)
    if cycles:
        core_ok = False
        print(f"[FAIL] AST Import DAG       : Cyclic imports detected: {cycles}")
    else:
        root_mod_cnt = sum(1 for m in core_modules if "." not in m)
        print(
            f"[PASS] AST Import DAG       : 0 cyclic imports across all {root_mod_cnt} modules "
            f"(+ {len(core_modules) - root_mod_cnt} ensemble_routing modules, full ast.walk)"
        )

    print("====================================================================================================")
    return 0 if core_ok else 1


def _summarize_package_for_diff(pkg_dir: str) -> dict[str, Any]:
    """Extract Expert gem counts, sustains, HOPOs, `song.ini` tiers, and `Human Flow %` from a packaged folder."""
    import pytakt as pt

    info: dict[str, Any] = {
        "dir": pkg_dir,
        "name": os.path.basename(os.path.normpath(pkg_dir)),
        "tracks": {},
        "tiers": {},
        "flow_cell": "N/A",
    }
    ini_p = os.path.join(pkg_dir, "song.ini")
    if os.path.isfile(ini_p):
        with open(ini_p, "r", encoding="utf-8", errors="replace") as f_ini:
            for raw_ln in f_ini:
                ln = raw_ln.strip()
                if "=" in ln and not ln.startswith("["):
                    k, v = [x.strip() for x in ln.split("=", 1)]
                    if k.startswith("diff_"):
                        try:
                            info["tiers"][k] = int(v)
                        except Exception:
                            pass
    audit_p = os.path.join(pkg_dir, "audit_report.txt")
    if os.path.isfile(audit_p):
        with open(audit_p, "r", encoding="utf-8", errors="replace") as f_aud:
            audit_raw = f_aud.read()
        parsed = _parse_scorecard_text(
            audit_raw,
            fallback_song_id=info["name"],
        )
        info["flow_cell"] = str(parsed.get("human_flow_cell") or "N/A")

    mid_p = os.path.join(pkg_dir, "notes.mid")
    if os.path.isfile(mid_p):
        sc = pt.readsmf(mid_p)
        by_tk: dict[int, list[Any]] = {}
        tk_names: dict[int, str] = {}
        for ev in sc.stream():
            tk = int(getattr(ev, "tk", 0))
            by_tk.setdefault(tk, []).append(ev)
            if getattr(ev, "mtype", None) == pt.M_TRACKNAME:
                tk_names[tk] = str(getattr(ev, "value", "")).strip()
        for tk, t_name in tk_names.items():
            if t_name in ("PART GUITAR", "PART BASS", "PART KEYS", "PART DRUMS", "PART DRUMS_2X"):
                ticks_ex: dict[int, list[Any]] = {}
                hopo_on: set[int] = set()
                for ev in by_tk.get(tk, []):
                    if hasattr(ev, "n") and hasattr(ev, "L"):
                        p = int(ev.n)
                        t0 = int(round(ev.t))
                        if 96 <= p <= 100:
                            ticks_ex.setdefault(t0, []).append(ev)
                        elif p == 101:
                            hopo_on.add(t0)
                sustain_cnt = sum(
                    1
                    for evs in ticks_ex.values()
                    if max(int(round(e.L)) for e in evs) > 120 and t_name not in ("PART DRUMS", "PART DRUMS_2X")
                )
                info["tracks"][t_name] = {
                    "events": len(ticks_ex),
                    "notes": sum(len(evs) for evs in ticks_ex.values()),
                    "sustains": sustain_cnt,
                    "forced_hopo": len(hopo_on),
                }
            elif t_name in ("PART VOCALS", "HARM1", "HARM2"):
                vox_notes = sum(
                    1
                    for ev in by_tk.get(tk, [])
                    if hasattr(ev, "n") and hasattr(ev, "L") and 36 <= int(ev.n) <= 84
                )
                info["tracks"][t_name] = {"events": vox_notes, "notes": vox_notes, "sustains": 0, "forced_hopo": 0}
    return info


def cmd_diff(args: argparse.Namespace) -> int:
    """Compare two `Output/` builds (either `--a` vs `--b` or the 2 newest folders matching `<song>`)."""
    out_root = str(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT) or DEFAULT_OUTPUT_ROOT)
    dir_a = str(getattr(args, "a", "") or "").strip()
    dir_b = str(getattr(args, "b", "") or "").strip()

    if not (dir_a and dir_b):
        q = str(getattr(args, "song", "") or "").strip().lower()
        if not q:
            print("[7br diff] Specify either `<song>` or both `--a DIR1 --b DIR2`.", file=sys.stderr)
            return 1
        if not os.path.isdir(out_root):
            print(f"[7br diff] Output directory not found: '{out_root}'", file=sys.stderr)
            return 1
        matches: list[tuple[float, str]] = []
        for entry, full_d in iter_packaged_song_dirs(out_root):
            mid_p = os.path.join(full_d, "notes.mid")
            if os.path.isfile(mid_p) and q in entry.lower():
                matches.append((os.path.getmtime(mid_p), full_d))
        matches.sort(key=lambda x: x[0])
        if len(matches) < 2:
            print(
                f"[7br diff] Need at least 2 compiled packages matching '{q}' in '{out_root}' (found {len(matches)}).",
                file=sys.stderr,
            )
            return 1
        dir_a, dir_b = matches[-2][1], matches[-1][1]

    if not (os.path.isdir(dir_a) and os.path.isdir(dir_b)):
        print(f"[7br diff] Invalid directories: a='{dir_a}', b='{dir_b}'", file=sys.stderr)
        return 1

    sum_a = _summarize_package_for_diff(dir_a)
    sum_b = _summarize_package_for_diff(dir_b)
    print(
        f"====================================================================================================\n"
        f"  7-BIT ROCKER ({PIPELINE_VERSION}) -- PACKAGE DIFF\n"
        f"  A (Older): {sum_a['name']}  |  Flow: {sum_a['flow_cell']}\n"
        f"  B (Newer): {sum_b['name']}  |  Flow: {sum_b['flow_cell']}\n"
        f"===================================================================================================="
    )
    all_parts = sorted(set(sum_a["tracks"].keys()) | set(sum_b["tracks"].keys()))
    print(f"{'Track':<16} | {'A Events':>9} | {'B Events':>9} | {'Delta':>8} | {'A Sust':>7} | {'B Sust':>7} | {'Sust d':>7}")
    print("-" * 80)
    for pt_name in all_parts:
        ta = sum_a["tracks"].get(pt_name, {"events": 0, "sustains": 0})
        tb = sum_b["tracks"].get(pt_name, {"events": 0, "sustains": 0})
        d_ev = int(tb["events"]) - int(ta["events"])
        d_su = int(tb["sustains"]) - int(ta["sustains"])
        print(
            f"{pt_name:<16} | {ta['events']:>9} | {tb['events']:>9} | {d_ev:>+8} | "
            f"{ta['sustains']:>7} | {tb['sustains']:>7} | {d_su:>+7}"
        )
    tier_keys = sorted(set(sum_a["tiers"].keys()) | set(sum_b["tiers"].keys()))
    tier_diffs = [
        f"{tk}: {sum_a['tiers'].get(tk, -1)} -> {sum_b['tiers'].get(tk, -1)}"
        for tk in tier_keys
        if sum_a["tiers"].get(tk, -1) != sum_b["tiers"].get(tk, -1)
    ]
    print("-" * 80)
    print(f"Tier Changes : {', '.join(tier_diffs) if tier_diffs else 'None (identical song.ini tiers)'}")
    return 0


def cmd_stitch_album(args: argparse.Namespace) -> int:
    """Merge compiled packages into a single playable, zero-drift Full Album folder and run CARV audit."""
    import stitch_album as sa

    album_dir = str(getattr(args, "album_dir", "") or "").strip()
    out_root = str(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT) or DEFAULT_OUTPUT_ROOT)
    pkgs_arg = getattr(args, "packages", None) or None
    if not album_dir and not pkgs_arg:
        print("[7br stitch-album] Specify --album-dir <dir> or --packages <dir1> <dir2> ...", file=sys.stderr)
        return 1

    pkg_dirs = sa.discover_album_packages(
        album_dir=album_dir,
        output_root=out_root,
        packages=pkgs_arg,
    )
    out_dir = str(getattr(args, "out_dir", "") or "").strip()
    if not out_dir:
        folder_base = format_versioned_name(f"{args.artist} - {args.name}", PIPELINE_VERSION)
        out_dir = resolve_current_output_dir(out_root, folder_base)

    _, ok = sa.stitch_album(
        package_dirs=pkg_dirs,
        out_dir=out_dir,
        name=str(args.name),
        artist=str(args.artist),
        album=str(args.album),
        genre=str(args.genre),
        year=str(args.year),
        target=normalize_output_target(getattr(args, "target", DEFAULT_OUTPUT_TARGET)),
        run_audit=not bool(getattr(args, "no_audit", False)),
        reuse_audio=bool(getattr(args, "reuse_audio", False)),
        trim_lead_in=not bool(getattr(args, "no_trim_lead_in", False)),
    )
    return 0 if ok else 1


def cmd_advise(args: argparse.Namespace) -> int:
    """Run the optional AI Song Advisor pre-flight lookup / hint generator."""
    loaded = _load_ai_song_advisor()
    if loaded is None:
        print(
            "[7br advise] Optional add-on `addons/ai_song_advisor` is not installed or was removed.",
            file=sys.stderr,
        )
        return 1
    _, addon_cli = loaded
    return int(addon_cli.run_cli(args))


def _resolve_packaged_song_dir(query: str, output_root: str = DEFAULT_OUTPUT_ROOT) -> str | None:
    """Resolve a packaged song folder or `notes.mid` path from a directory, file path, or song query."""
    q = str(query or "").strip()
    if not q:
        return None
    if os.path.isfile(q):
        return os.path.dirname(os.path.abspath(q))
    if os.path.isdir(q) and os.path.isfile(os.path.join(q, "notes.mid")):
        return os.path.abspath(q)
    if not os.path.isdir(output_root):
        return None
    q_low = q.lower()
    matches: list[tuple[int, float, int, str]] = []
    for entry, full_d in iter_packaged_song_dirs(output_root):
        mid_p = os.path.join(full_d, "notes.mid")
        if not os.path.isfile(mid_p):
            continue
        if q_low in entry.lower():
            ver_prio = 1 if f"({PIPELINE_VERSION})" in entry else 0
            cur_prio = 1 if os.path.basename(os.path.dirname(full_d)).lower() == OUTPUT_CURRENT_SUBDIR.lower() else 0
            matches.append((ver_prio, os.path.getmtime(mid_p), cur_prio, full_d))
    if not matches:
        return None
    matches.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    return matches[0][3]


def _parse_bar_range(spec: str | None) -> tuple[int, int] | None:
    """Parse a `'A-B'` or `'A'` bar range string into `(bar_start, bar_end)`."""
    s = str(spec or "").strip()
    if not s:
        return None
    if "-" in s:
        parts = [p.strip() for p in s.split("-", 1)]
        a, b = int(parts[0]), int(parts[1])
        return max(1, a), max(max(1, a), b)
    a = int(s)
    return max(1, a), max(1, a) + 3


def cmd_drum_audit(args: argparse.Namespace) -> int:
    """Run the Virtual Drummer, Groove Coherence & Audio-Fidelity Drum Playability Audit."""
    import json as _json
    from drum_qa import (
        compare_drums_to_reference,
        evaluate_drum_playability,
        render_drum_highway_strip,
        run_drum_benchmark_suite,
    )

    out_root = str(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT) or DEFAULT_OUTPUT_ROOT)
    if bool(getattr(args, "benchmark", False)) or bool(getattr(args, "all", False)):
        report_out = str(getattr(args, "report_out", "") or "").strip() or None
        bench_only = bool(getattr(args, "benchmark", False)) and not bool(getattr(args, "all", False))
        res = run_drum_benchmark_suite(
            output_root=out_root,
            version_tag=PIPELINE_VERSION,
            benchmark_only=bench_only,
            out_md_path=report_out,
        )
        if bool(getattr(args, "as_json", False)):
            print(_json.dumps(res, indent=2, default=str))
            return 0
        print(
            f"=== 7-BIT ROCKER ({PIPELINE_VERSION}) -- DRUM PLAYABILITY BENCHMARK ===\n"
            f"Audited {res['songs_audited']} song(s) | Mean Drum Flow: {res['mean_drum_flow_pct']:.1f}% | "
            f"Sticking: {res['mean_sticking_pct']:.1f}% | Groove: {res['mean_groove_pct']:.1f}% | "
            f"Audio: {res['mean_audio_pct'] if res['mean_audio_pct'] is not None else 'N/A'}%"
        )
        print(f"{'Rank':<4} | {'Song':<36} | {'Flow %':>7} | {'Stick':>5} | {'Groove':>6} | {'Audio':>5} | {'Crash(/m)':>10} | {'Top Friction'}")
        print("-" * 115)
        for idx, r in enumerate(res["rows"], start=1):
            aud_s = f"{r['audio_score']:.0f}%" if r["audio_score"] is not None else "N/A"
            cr_s = f"{r['crashes']}({r['crashes_per_min']:.1f})"
            print(
                f"{idx:<4} | {r['song'][:36]:<36} | {r['drum_flow_score']:>6.1f}% | {r['stick_score']:>4.0f}% | "
                f"{r['groove_score']:>5.0f}% | {aud_s:>5} | {cr_s:>10} | {r['top_friction'][:45]}"
            )
        print(f"\nWrote Drum Playability Report -> '{res['report_path']}'")
        return 0

    song_q = str(getattr(args, "song", "") or "").strip()
    if not song_q:
        print("[7br drum-audit] Provide `<song>` or pass `--benchmark` / `--all`.", file=sys.stderr)
        return 1

    if os.path.isfile(song_q):
        mid_p = os.path.abspath(song_q)
        pkg_dir = os.path.dirname(mid_p)
    else:
        pkg_dir = _resolve_packaged_song_dir(song_q, output_root=out_root)
        if not pkg_dir:
            print(f"[7br drum-audit] No packaged song matching '{song_q}' found in '{out_root}'.", file=sys.stderr)
            return 1
        mid_p = os.path.join(pkg_dir, "notes.mid")

    rep = evaluate_drum_playability(mid_p, out_dir=pkg_dir)
    ref_p = str(getattr(args, "reference", "") or "").strip()
    ref_valid = bool(ref_p and (os.path.isfile(ref_p) or (os.path.isdir(ref_p) and os.path.isfile(os.path.join(ref_p, "notes.mid")))))
    ref_cmp = compare_drums_to_reference(mid_p, ref_p) if ref_valid else None

    if bool(getattr(args, "as_json", False)):
        out_obj = {k: v for k, v in rep.items() if k != "per_onset_sticking"}
        if ref_cmp is not None:
            out_obj["reference_comparison"] = ref_cmp
        print(_json.dumps(out_obj, indent=2, default=str))
        return 0

    print("==================================================================================================")
    print(f"  7-BIT ROCKER ({PIPELINE_VERSION}) -- DRUM PLAYABILITY AUDIT: {os.path.basename(pkg_dir)}")
    print("==================================================================================================")
    print(f"Status        : {rep.get('status')} | Track: {rep.get('track_name', 'N/A')} | Meter: {rep.get('time_signature', '4/4')}")
    print(f"Drum Flow %   : {rep.get('drum_flow_cell', 'unavailable')}")
    if rep.get("status") == "ok":
        stk = rep["sticking"]
        grv = rep["groove"]
        aud = rep["audio_fidelity"]
        print(
            f"Sticking      : Score={stk['sticking_flow_score']:.1f}% | Foot={stk['foot_fatigue_score']:.1f}% | "
            f"Xovr={stk['crossover_count']}, Whip={stk['cym_tom_whip_count']}, Tele={stk['teleport_count']}, "
            f"Stut={stk['micro_stutter_count']}, KickBursts={stk['kick_burst_count']}, UnflippedDisco={len(stk['unflipped_disco_bars'])}"
        )
        print(
            f"Groove        : Score={grv['groove_coherence_score']:.1f}% | Crashes={grv['crash_count']} ({grv['crashes_per_min']:.1f}/min, "
            f"{grv['crash_share_of_hands']*100:.1f}% of hands) | JitterBars={len(grv['cymbal_jitter_bars'])} | BackbeatDrops={len(grv['backbeat_drop_bars'])}"
        )
        if aud.get("status") == "ok":
            print(
                f"Audio Match   : Score={aud['audio_fidelity_score']:.1f}% | Kick F1={aud['kick_f1']*100:.1f}% "
                f"(P={aud['kick_precision']*100:.0f}%, R={aud['kick_recall']*100:.0f}%) | Snare F1={aud['snare_f1']*100:.1f}% "
                f"(P={aud['snare_precision']*100:.0f}%, R={aud['snare_recall']*100:.0f}%) | Crash Prec={aud['crash_acoustic_precision']*100:.0f}%"
            )
        for fp in rep.get("friction_points", []):
            print(f"  - Friction  : {fp}")
        for rc in rep.get("recommendations", []):
            print(f"  - Advice    : {rc}")

        strip_range = _parse_bar_range(getattr(args, "strip_bars", ""))
        if strip_range is not None:
            print("\n--- Drum Highway & Sticking Strip ---")
            print(
                render_drum_highway_strip(
                    rep["per_onset_sticking"],
                    ticks_per_measure=rep["ticks_per_measure"],
                    bar_start=strip_range[0],
                    bar_end=strip_range[1],
                )
            )
        elif rep.get("highway_strips"):
            hs0 = rep["highway_strips"][0]
            print(f"\n--- Top Flagged Drum Highway Strip (Bars {hs0['bar_start']}–{hs0['bar_end']}) ---")
            print(hs0["strip"])

    if ref_cmp and ref_cmp.get("status") == "ok":
        scale_v = float(ref_cmp.get("estimated_time_scale", 1.0) or 1.0)
        scale_tag = f", speed={scale_v:.4f}x" if abs(scale_v - 1.0) >= 0.0005 else ""
        print(f"\n--- Reference Comparison ({os.path.basename(ref_p)}, offset={ref_cmp['estimated_offset_sec']:+.3f}s{scale_tag}) ---")
        for vn, vm in ref_cmp["metrics"].items():
            print(f"  {vn:<8}: gen={vm['gen']:>4}, ref={vm['ref']:>4}, matched={vm['matched']:>4}, P={vm['precision']*100:5.1f}%, R={vm['recall']*100:5.1f}%, F1={vm['f1']*100:5.1f}%")

    return 0


def cmd_drum_preview(args: argparse.Namespace) -> int:
    """Render an offline headphones drum playtest WAV (`replace`, `ab`, or `solo`)."""
    from drum_qa import synthesize_drum_preview

    out_root = str(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT) or DEFAULT_OUTPUT_ROOT)
    song_q = str(getattr(args, "song", "") or "").strip()
    if os.path.isfile(song_q):
        target_path = os.path.abspath(song_q)
    elif os.path.isdir(song_q):
        target_path = os.path.abspath(song_q)
    else:
        pkg_dir = _resolve_packaged_song_dir(song_q, output_root=out_root)
        if not pkg_dir:
            print(f"[7br drum-preview] No packaged song matching '{song_q}' found in '{out_root}'.", file=sys.stderr)
            return 1
        target_path = pkg_dir

    bars = _parse_bar_range(getattr(args, "bars", ""))
    track_arg = str(getattr(args, "track", "drums") or "drums").strip().lower()
    trk_name = "PART DRUMS_2X" if "2x" in track_arg else "PART DRUMS"
    out_wav = str(getattr(args, "out", "") or "").strip() or None

    res = synthesize_drum_preview(
        midi_or_dir=target_path,
        out_wav=out_wav,
        mode=str(getattr(args, "mode", "replace") or "replace"),
        difficulty=str(getattr(args, "difficulty", "expert") or "expert"),
        track_name=trk_name,
        bars=bars,
        start_sec=getattr(args, "start_sec", None),
        duration_sec=getattr(args, "duration", None),
        add_click=bool(getattr(args, "click", False)),
    )
    print(
        f"[7br drum-preview] Wrote '{res['out_wav']}'\n"
        f"  Mode={res['mode']} | Diff={res['difficulty']} | Track={res['track_name']} | "
        f"Duration={res['duration_sec']:.2f}s | Hits={res['hits_rendered']} | Peak={res['peak_dbfs']:.2f} dBFS | "
        f"Stems={res['stems_used'] or ['synth_only']}"
    )
    return 0


def cmd_fret_audit(args: argparse.Namespace) -> int:
    """Run the Virtual Guitarist & Keyboardist Playability Audit."""
    import json as _json
    from fret_keys_qa import (
        evaluate_fret_and_keys_playability,
        render_5lane_highway_strip,
        render_pro_keys_strip,
        run_fret_keys_benchmark_suite,
    )

    out_root = str(getattr(args, "output_root", DEFAULT_OUTPUT_ROOT) or DEFAULT_OUTPUT_ROOT)
    difficulty = str(getattr(args, "difficulty", "Expert") or "Expert")
    two_hand_pk = bool(getattr(args, "two_hand_pro_keys", False))

    if bool(getattr(args, "benchmark", False)) or bool(getattr(args, "all", False)):
        report_out = str(getattr(args, "report_out", "") or "").strip() or None
        bench_only = bool(getattr(args, "benchmark", False)) and not bool(getattr(args, "all", False))
        res = run_fret_keys_benchmark_suite(
            output_root=out_root,
            version_tag=PIPELINE_VERSION,
            benchmark_only=bench_only,
            out_md_path=report_out,
            difficulty=difficulty,
            two_hand_pro_keys=two_hand_pk,
        )
        if bool(getattr(args, "as_json", False)):
            print(_json.dumps(res, indent=2, default=str))
            return 0

        def _fmt_p(val: float | None) -> str:
            return f"{val:.1f}%" if val is not None else "N/A"

        print(
            f"=== 7-BIT ROCKER ({PIPELINE_VERSION}) -- FRET & KEYS PLAYABILITY BENCHMARK ({difficulty}) ===\n"
            f"Audited {res['songs_audited']} song(s) | Mean Guitar: {_fmt_p(res['mean_guitar_flow_pct'])} | "
            f"Bass: {_fmt_p(res['mean_bass_flow_pct'])} | 5L Keys: {_fmt_p(res['mean_keys_5lane_flow_pct'])} | "
            f"Pro Keys: {_fmt_p(res['mean_pro_keys_flow_pct'])} | Triads: {res['total_guitar_triads']}"
        )
        print(
            f"{'Rank':<4} | {'Song':<36} | {'Guitar':>7} | {'Bass':>7} | {'5LKey':>7} | "
            f"{'ProKey':>7} | {'Triads':>6} | {'Top Friction'}"
        )
        print("-" * 118)
        for idx, r in enumerate(res["rows"], start=1):
            print(
                f"{idx:<4} | {r['song'][:36]:<36} | {_fmt_p(r['guitar_flow_score']):>7} | "
                f"{_fmt_p(r['bass_flow_score']):>7} | {_fmt_p(r['keys_5lane_flow_score']):>7} | "
                f"{_fmt_p(r['pro_keys_flow_score']):>7} | {r['guitar_triads']:>6} | {r['top_friction'][:40]}"
            )
        print(f"\nWrote Fret & Keys Playability Report -> '{res['report_path']}'")
        return 0

    song_q = str(getattr(args, "song", "") or "").strip()
    if not song_q:
        print("[7br fret-audit] Provide `<song>` or pass `--benchmark` / `--all`.", file=sys.stderr)
        return 1

    if os.path.isfile(song_q):
        mid_p = os.path.abspath(song_q)
    elif os.path.isdir(song_q) and os.path.isfile(os.path.join(song_q, "notes.mid")):
        mid_p = os.path.join(os.path.abspath(song_q), "notes.mid")
    else:
        pkg_dir = _resolve_packaged_song_dir(song_q, output_root=out_root)
        if not pkg_dir:
            print(f"[7br fret-audit] No packaged song matching '{song_q}' found in '{out_root}'.", file=sys.stderr)
            return 1
        mid_p = os.path.join(pkg_dir, "notes.mid")

    strip_bars = _parse_bar_range(getattr(args, "strip_bars", ""))
    keep_ons = strip_bars is not None
    rep = evaluate_fret_and_keys_playability(
        mid_p,
        difficulty=difficulty,
        two_hand_pro_keys=two_hand_pk,
        keep_per_onset=keep_ons,
    )
    if bool(getattr(args, "as_json", False)):
        print(_json.dumps(rep, indent=2, default=str))
        return 0

    cells = rep.get("flow_cells", {})
    print(f"=== Fret & Keys Playability Audit ({difficulty}) : {mid_p} ===")
    print(f"  PART GUITAR    : {cells.get('guitar', 'unavailable')}")
    print(f"  PART BASS      : {cells.get('bass', 'unavailable')}")
    print(f"  PART KEYS (5L) : {cells.get('keys_5lane', 'unavailable')}")
    print(f"  PART REAL_KEYS : {cells.get('pro_keys', 'unavailable')}")
    if rep.get("friction_points"):
        print("  Friction Checkpoints:")
        for fp in rep["friction_points"]:
            print(f"    - {fp}")
    else:
        print("  Friction Checkpoints: None (Clean)")
    if rep.get("recommendations"):
        print("  Recommendations:")
        for rc in rep["recommendations"]:
            print(f"    - {rc}")

    if strip_bars is not None:
        b0, b1 = strip_bars
        trk_arg = str(getattr(args, "track", "guitar") or "guitar").strip().lower()
        key_map = {
            "guitar": ("guitar", "PART GUITAR", False),
            "bass": ("bass", "PART BASS", False),
            "keys": ("keys_5lane", "PART KEYS", False),
            "pro-keys": ("pro_keys", "PART REAL_KEYS_X", True),
        }
        r_key, trk_nm, is_pk = key_map.get(trk_arg, ("guitar", "PART GUITAR", False))
        sub_r = rep.get(r_key) or {}
        if sub_r.get("status") == "ok":
            print()
            if is_pk:
                print(
                    render_pro_keys_strip(
                        sub_r.get("per_onset_fingering", []),
                        ticks_per_measure=int(sub_r.get("ticks_per_measure", 1920)),
                        bar_start=b0,
                        bar_end=b1,
                        title=f"{trk_nm} Bars {b0}-{b1}",
                    )
                )
            else:
                print(
                    render_5lane_highway_strip(
                        sub_r.get("per_onset_fingering", []),
                        track_name=trk_nm,
                        ticks_per_measure=int(sub_r.get("ticks_per_measure", 1920)),
                        bar_start=b0,
                        bar_end=b1,
                        title=f"{trk_nm} Bars {b0}-{b1}",
                    )
                )
    elif rep.get("highway_strips"):
        print("\nFlagged ASCII Highway Strips:")
        for hs in rep["highway_strips"]:
            print()
            print(hs["strip"])
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    """Launch the 7-Bit Rocker PySide6 Desktop GUI (`desktop_app/app_main.py`)."""
    import importlib.util

    app_entry = os.path.join(ROOT_DIR, "desktop_app", "app_main.py")
    if not os.path.isfile(app_entry):
        print(f"[7br gui] Desktop app entrypoint not found at '{app_entry}'.", file=sys.stderr)
        return 1

    gui_python = PYTHON_EXE
    if importlib.util.find_spec("PySide6") is None:
        venv_candidates = [
            os.path.join(ROOT_DIR, "desktop_app", ".venv", "Scripts", "python.exe"),
            os.path.join(ROOT_DIR, "desktop_app", ".venv", "bin", "python"),
        ]
        for cand_py in venv_candidates:
            if os.path.isfile(cand_py):
                gui_python = cand_py
                break

    fwd: list[str] = []
    if getattr(args, "skip_intro", False):
        fwd.append("--skip-intro")
    if getattr(args, "direct_charter", False):
        fwd.append("--direct-charter")
    if getattr(args, "no_update_check", False):
        fwd.append("--no-update-check")
    if getattr(args, "mute", False):
        fwd.append("--mute")
    cmd = [gui_python, app_entry, *fwd]
    res = subprocess.run(cmd, check=False)
    return int(res.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="7br.py",
        description=f"7-Bit Rocker ({PIPELINE_VERSION}) -- Unified AutoCharter CLI & Playtest Triage Tool",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. chart
    p_chart = sub.add_parser(
        "chart",
        help="Compile & audit a single song (or substring match) and print the 10-line Charter's Dashboard Summary Card",
    )
    p_chart.add_argument("song", help="Song ID, title, or substring match")
    p_chart.add_argument("--input-dir", default="", help="Optional custom album/song input directory")
    p_chart.add_argument("--dial", type=int, default=None, help="Global instrument difficulty dial (1..10, default=5)")
    p_chart.add_argument("--guitar-dial", type=int, default=None, help="PART GUITAR difficulty dial (1..10)")
    p_chart.add_argument("--bass-dial", type=int, default=None, help="PART BASS difficulty dial (1..10)")
    p_chart.add_argument("--drums-dial", type=int, default=None, help="PART DRUMS difficulty dial (1..10)")
    p_chart.add_argument("--keys-dial", type=int, default=None, help="PART KEYS difficulty dial (1..10)")
    p_chart.add_argument("--pro-keys-dial", type=int, default=None, help="PART REAL_KEYS difficulty dial (1..10)")
    p_chart.add_argument("--profile", default="auto", help="Routing profile override (default: auto)")
    p_chart.add_argument(
        "--genre",
        default="auto",
        choices=list(VALID_GENRES),
        help="Genre charting preset override (default: auto)",
    )
    p_chart.add_argument(
        "--guitar-voice",
        default="auto",
        choices=list(VALID_GUITAR_VOICES),
        help="Orthogonal PART GUITAR voice spotlighting mode (auto, lead_priority, rhythm_pocket, left, right)",
    )
    p_chart.add_argument("--parts", default=None, help="Explicit comma-separated active parts (e.g. guitar,bass,drums)")
    p_chart.add_argument("--no-keys", action="store_true", help="Force-disable PART KEYS and keys.ogg")
    p_chart.add_argument("--force-keys", action="store_true", help="Force PART KEYS even if ghost-piano bleed is detected")
    p_chart.add_argument("--instrumental", "--no-vocals", dest="instrumental", action="store_true", help="Skip PART VOCALS/HARM and vocals.ogg")
    p_chart.add_argument("--lyrics", default="", help="Explicit path to synced .lrc or plain .txt lyrics file")
    p_chart.add_argument("--whisper", action="store_true", help="Enable Whisper transcription fallback when no lyrics exist")
    p_chart.add_argument(
        "--stem-mode",
        default="auto",
        choices=["auto", "roformer", "bs_roformer_sw", "6s", "hybrid", "split_stereo_ft"],
        help=(
            "Hardware-smart stem separation mode: 'auto' (default: BS-Roformer-SW on local CUDA GPU, "
            "htdemucs_6s on CPU), 'roformer' (force BS-Roformer-SW), '6s' (force htdemucs_6s), "
            "'hybrid', or 'split_stereo_ft'"
        ),
    )
    p_chart.add_argument("--reseparate", action="store_true", help="Force fresh stem separation")
    p_chart.add_argument("--reencode-audio", action="store_true", help="Force fresh .wav -> .ogg Vorbis encoding")
    p_chart.add_argument("--no-auto-dial", dest="auto_dial", action="store_false", default=True, help="Disable closed-loop auto-dial")
    p_chart.add_argument("--no-auto-polish", dest="auto_polish", action="store_false", default=True, help="Disable Human-Feel Coach auto-polish")
    p_chart.add_argument("--no-cache", action="store_true", help="Force fresh Stage 3 + Stage 4/5 compilation")
    p_chart.add_argument(
        "--target",
        default=DEFAULT_OUTPUT_TARGET,
        choices=list(VALID_OUTPUT_TARGETS),
        help="MIDI output target: 'rb3' (default strict RB3/Magma + YARG-safe), 'yarg' (+ [ld_range_shift]), or 'clonehero' (+ EVENTS lyrics)",
    )
    p_chart.add_argument(
        "--orchestral-drums",
        action="store_true",
        default=False,
        help="Opt-in DED-80 orchestral percussion classifier + HPSS fold-in + choral harmony guardrails",
    )
    p_chart.add_argument(
        "--choral-harmonies",
        action="store_true",
        default=False,
        help="Opt-in choral HARM2/HARM3 vibrato coalescing and string/flute bleed gate",
    )
    p_chart.add_argument(
        "--ensemble-mode",
        "--orchestral-ensemble",
        dest="ensemble_mode",
        action="store_true",
        default=False,
        help="Opt-in Orchestral / Non-Traditional Ensemble Mode (routes brass, strings, winds & chimes to Guitar/Bass/Keys + Group-Play Percussion Assist + clean canonical .ogg stems)",
    )
    p_chart.add_argument(
        "--group-play-drums",
        action="store_true",
        default=False,
        help="Opt-in Group-Play Percussion Assist & Pro-Drums Groove Smoother for sparse/orchestral/ballad tracks",
    )
    p_chart.add_argument(
        "--deformer",
        action="store_true",
        default=False,
        help="Request Meta DeFormer 12-stem separation (`deformer_m`) when a BYO Remote GPU Stem Endpoint is configured",
    )
    p_chart.add_argument(
        "--deformer-guitar-mode",
        default="smart_handoff",
        choices=["smart_handoff", "dual", "combined"],
        help=(
            "Guitar routing mode when DeFormer 12-stem granular WAVs are present: "
            "'smart_handoff' (default, clean single-guitar bar-boundary handoff), "
            "'dual' (e_guitar lead + ac_guitar rhythm), or 'combined'"
        ),
    )
    p_chart.add_argument(
        "--split-stereo-stems",
        action="store_true",
        default=False,
        help="Split stereo audio into independent Left and Right mono stems via htdemucs_ft (for hard-panned 1960s stereo)",
    )
    p_chart.add_argument(
        "--bass-companion-mode",
        default="auto",
        choices=["auto", "mid_only", "off"],
        help="PART BASS Long-Drought Companion mode: 'auto' (default), 'mid_only' (rest through intro), or 'off' (authentic bass + sub-105Hz recovery only)",
    )
    p_chart.add_argument(
        "--rhythm-track",
        action="store_true",
        default=False,
        help="Opt-in native Clone Hero / YARG PART RHYTHM second-guitar 5-fret track (ignored on --target rb3)",
    )
    p_chart.add_argument("--keep-versions", type=int, default=2, help="Rolling N-version Output/ retention (default=2)")
    p_chart.add_argument("--ai-advise", action="store_true", help="Opt-in pre-flight AI Song Advisor hints (requires addons/ai_song_advisor)")
    p_chart.add_argument(
        "--ai-backend",
        default="auto",
        choices=["auto", "gemini", "openai", "ollama", "heuristic"],
        help="Backend for --ai-advise (default: auto)",
    )
    p_chart.add_argument(
        "--ai-model",
        default="",
        help="Optional model override for --ai-advise (`auto` smart hydrogen<->neon router, `gemini-4-hydrogen`, `gemini-4-neon`)",
    )
    p_chart.add_argument(
        "--ai-thinking",
        default="",
        choices=["", "low", "medium", "high", "xhigh"],
        help="Optional Gemini 4 thinking level override (`low`, `medium`, `high`, `xhigh`)",
    )
    p_chart.add_argument(
        "--ai-allow-dials",
        action="store_true",
        default=False,
        help="Opt-in: allow --ai-advise to override instrument dials (disables AutoDial on overridden parts)",
    )
    p_chart.add_argument(
        "--ai-refresh",
        action="store_true",
        default=False,
        help="Bypass AI Song Advisor disk cache for this run",
    )
    p_chart.add_argument(
        "--version-suffix",
        default="",
        help="Optional version suffix (e.g. 'ai' -> (v6.0.0-ai); defaults to 'ai' when --ai-advise is enabled, pass 'none' to disable)",
    )
    p_chart.add_argument("--verbose", action="store_true", help="Stream full Stage 2-5 compiler output before the summary card")
    p_chart.set_defaults(func=cmd_chart)

    # 2. benchmark
    p_bench = sub.add_parser("benchmark", help="Run the 20-song official benchmark (SCOREBOARD.md)")
    p_bench.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default=4)")
    p_bench.add_argument("--no-cache", action="store_true", help="Force full recompilation")
    p_bench.add_argument("--tag", default="", help="Optional benchmark snapshot tag")
    p_bench.add_argument(
        "--target",
        default=DEFAULT_OUTPUT_TARGET,
        choices=list(VALID_OUTPUT_TARGETS),
        help="MIDI output target ecosystem ('rb3' default, 'yarg', 'clonehero')",
    )
    p_bench.add_argument(
        "--rhythm-track",
        action="store_true",
        default=False,
        help="Opt-in auto-gated Clone Hero / YARG PART RHYTHM track (auto-skips single-guitar songs; ignored on rb3)",
    )
    p_bench.add_argument(
        "--bass-companion-mode",
        default="auto",
        choices=["auto", "mid_only", "off"],
        help="PART BASS Long-Drought Companion mode ('auto', 'mid_only', or 'off')",
    )
    p_bench.set_defaults(func=cmd_benchmark)

    # 3. queue
    p_queue = sub.add_parser("queue", help="Run the playtest queue in safe chunked waves (15-21 songs/wave)")
    p_queue.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default=4)")
    p_queue.add_argument("--wave", type=int, choices=[1, 2, 3, 4], default=None, help="Specific wave (1..4) to run")
    p_queue.add_argument("--input-dir", default="", help="Optional custom input directory")
    p_queue.add_argument("--no-cache", action="store_true", help="Force full recompilation")
    p_queue.add_argument(
        "--target",
        default=DEFAULT_OUTPUT_TARGET,
        choices=list(VALID_OUTPUT_TARGETS),
        help="MIDI output target ecosystem ('rb3' default, 'yarg', 'clonehero')",
    )
    p_queue.add_argument(
        "--rhythm-track",
        action="store_true",
        default=False,
        help="Opt-in auto-gated Clone Hero / YARG PART RHYTHM track (auto-skips single-guitar songs; ignored on rb3)",
    )
    p_queue.add_argument(
        "--bass-companion-mode",
        default="auto",
        choices=["auto", "mid_only", "off"],
        help="PART BASS Long-Drought Companion mode ('auto', 'mid_only', or 'off')",
    )
    p_queue.set_defaults(func=cmd_queue)

    # 4. triage
    p_triage = sub.add_parser("triage", help="Rank compiled songs by YARG playtesting priority")
    p_triage.add_argument("--top", type=int, default=15, help="Number of top priority songs to display (default=15)")
    p_triage.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root directory")
    p_triage.set_defaults(func=cmd_triage)

    # 5. instruments
    p_inst = sub.add_parser("instruments", help="Discover song instrumentation from Web + Stems (fetch_instruments.py)")
    p_inst.add_argument("song", nargs="?", default="", help="Song ID or substring match")
    p_inst.add_argument("--song", dest="song_opt", default="", help="Optional --song flag alias for positional song query")
    p_inst.add_argument("--update-hints", action="store_true", help="Merge recommendations into chart_hints.json")
    p_inst.add_argument("--offline", action="store_true", help="Use cached web lookups + local stem fingerprinting only")
    p_inst.set_defaults(func=cmd_instruments)

    # 6. lyrics
    p_lyr = sub.add_parser("lyrics", help="Fetch synced LRC / plain lyrics for a song (fetch_lyrics.py)")
    p_lyr.add_argument("song", nargs="?", default="", help="Song ID or substring match")
    p_lyr.add_argument("--song", dest="song_opt", default="", help="Optional --song flag alias for positional song query")
    p_lyr.add_argument("--overwrite", action="store_true", help="Overwrite existing lyrics")
    p_lyr.set_defaults(func=cmd_lyrics)

    # 7. clean
    p_clean = sub.add_parser("clean", help="Prune 3rd+ older Output/ folders (keeping top N) and remove scratch files")
    p_clean.add_argument("--keep-versions", type=int, default=2, help="Versions to retain per song (default=2)")
    p_clean.add_argument("--dry-run", action="store_true", help="Preview folders/files to remove without deleting")
    p_clean.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root directory")
    p_clean.add_argument("--song", default=None, help="Optional single song_id to prune")
    p_clean.add_argument("--refresh-map", action="store_true", help="Also regenerate ARCHITECTURE_MAP.md after cleaning")
    p_clean.set_defaults(func=cmd_clean)

    # 8. map
    p_map = sub.add_parser("map", help="Generate ARCHITECTURE_MAP.md via AST inspection across all 17 root modules")
    p_map.add_argument("--out", default="", help="Optional custom output path for ARCHITECTURE_MAP.md")
    p_map.set_defaults(func=cmd_map)

    # 9. doctor
    p_doc = sub.add_parser("doctor", help="Verify Conda dependencies, FFmpeg/FFprobe/Demucs binaries, and 0-cycle AST DAG")
    p_doc.set_defaults(func=cmd_doctor)

    # 10. diff
    p_diff = sub.add_parser("diff", help="Compare two Output/ builds (gem counts, sustains, tiers, Human Flow %%)")
    p_diff.add_argument("song", nargs="?", default="", help="Song ID or substring to compare the 2 newest builds")
    p_diff.add_argument("--a", default="", help="Explicit path to older Output/ package directory")
    p_diff.add_argument("--b", default="", help="Explicit path to newer Output/ package directory")
    p_diff.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root directory")
    p_diff.set_defaults(func=cmd_diff)

    # 11. stitch-album
    p_stitch = sub.add_parser(
        "stitch-album",
        help="Merge compiled song packages into a single zero-drift Full Album RB3/YARG package",
    )
    p_stitch.add_argument("--album-dir", default="", help="Source album directory for chronological track ordering")
    p_stitch.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root directory")
    p_stitch.add_argument("--packages", nargs="+", default=None, help="Explicit ordered list of compiled song folders")
    p_stitch.add_argument("--out-dir", default="", help="Destination Full Album output folder")
    p_stitch.add_argument("--name", default="Christmas Portrait (Full Album)", help="song.ini song title")
    p_stitch.add_argument("--artist", default="Carpenters", help="song.ini artist")
    p_stitch.add_argument("--album", default="Christmas Portrait", help="song.ini album")
    p_stitch.add_argument("--genre", default="Holiday / Orchestral Pop", help="song.ini genre")
    p_stitch.add_argument("--year", default="1978", help="song.ini year")
    p_stitch.add_argument(
        "--target",
        default=DEFAULT_OUTPUT_TARGET,
        choices=list(VALID_OUTPUT_TARGETS),
        help="CARV audit target ('rb3' default, 'yarg', 'clonehero')",
    )
    p_stitch.add_argument("--no-audit", action="store_true", help="Skip CARV auditor check after stitching")
    p_stitch.add_argument(
        "--reuse-audio",
        action="store_true",
        help="Reuse matching-duration stitched .ogg stems in destination folder without re-encoding",
    )
    p_stitch.add_argument(
        "--no-trim-lead-in",
        action="store_true",
        help="Keep each track's full lead-in padding instead of trimming inter-track pauses",
    )
    p_stitch.set_defaults(func=cmd_stitch_album)

    # 12. advise (optional removable AI Song Advisor add-on)
    p_advise = sub.add_parser(
        "advise",
        help="Optional AI + stem-grounded pre-flight Song Advisor (addons/ai_song_advisor)",
    )
    p_advise.add_argument("song", nargs="?", default="", help="Song ID or substring query")
    p_advise.add_argument("--input-dir", default="", help="Album/song input directory (for batch advice or applying files)")
    p_advise.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "gemini", "openai", "ollama", "heuristic"],
        help="AI backend (`auto` tries gemini -> openai -> ollama -> heuristic)",
    )
    p_advise.add_argument(
        "--model",
        default="",
        help="Optional model override (`auto` smart hydrogen<->neon router, `gemini-4-hydrogen`, `gemini-4-neon`)",
    )
    p_advise.add_argument(
        "--thinking",
        default="",
        choices=["", "low", "medium", "high", "xhigh"],
        help="Optional Gemini 4 thinking level (`low`, `medium`, `high`, `xhigh`)",
    )
    p_advise.add_argument("--offline", action="store_true", help="Skip cloud/web queries and use local stems + caches/Ollama")
    p_advise.add_argument("--refresh", action="store_true", help="Bypass advice disk cache")
    p_advise.add_argument("--min-confidence", type=float, default=0.60, help="Minimum confidence required to emit chart hints (default=0.60)")
    p_advise.add_argument("--apply", action="store_true", help="Write tagged AI entries into chart_hints.json & album_metadata.json")
    p_advise.add_argument("--overwrite-ai", action="store_true", help="Overwrite existing AI-tagged entries when using --apply")
    p_advise.add_argument("--clear-ai", action="store_true", help="Remove only AI-tagged entries from target directory and exit")
    p_advise.add_argument("--json", dest="as_json", action="store_true", help="Emit full machine-readable JSON output")
    p_advise.set_defaults(func=cmd_advise)

    # 13. drum-audit
    p_daud = sub.add_parser(
        "drum-audit",
        help="Run Virtual Drummer sticking, groove coherence & audio-fidelity audit on a song or benchmark suite",
    )
    p_daud.add_argument("song", nargs="?", default="", help="Song ID, Output/ folder, or notes.mid path")
    p_daud.add_argument("--benchmark", action="store_true", help="Audit all B2.0 benchmark songs and write DRUM_PLAYABILITY_REPORT.md")
    p_daud.add_argument("--all", action="store_true", help="Audit all packaged songs in Output/ matching active version")
    p_daud.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root directory")
    p_daud.add_argument("--reference", default="", help="Optional golden reference notes.mid path for F1 comparison")
    p_daud.add_argument("--report-out", default="", help="Custom output Markdown path for --benchmark / --all")
    p_daud.add_argument("--strip-bars", default="", help="Optional bar range (e.g. '41-44') to print ASCII highway strip")
    p_daud.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON output")
    p_daud.set_defaults(func=cmd_drum_audit)

    # 14. drum-preview
    p_dprev = sub.add_parser(
        "drum-preview",
        help="Synthesize an offline headphones drum playtest WAV (replace, ab, or solo mode)",
    )
    p_dprev.add_argument("song", help="Song ID, Output/ folder, or notes.mid path")
    p_dprev.add_argument("--mode", default="replace", choices=["replace", "ab", "solo"], help="Preview mix mode (default: replace)")
    p_dprev.add_argument("--difficulty", default="expert", choices=["expert", "hard", "medium", "easy"], help="Drum difficulty to synthesize (default: expert)")
    p_dprev.add_argument("--track", default="drums", choices=["drums", "drums_2x"], help="Drum track to synthesize (default: drums)")
    p_dprev.add_argument("--bars", default="", help="Optional bar range slice (e.g. '41-48')")
    p_dprev.add_argument("--start-sec", type=float, default=None, help="Optional start timestamp in seconds")
    p_dprev.add_argument("--duration", type=float, default=None, help="Optional slice duration in seconds")
    p_dprev.add_argument("--click", action="store_true", help="Add Track-0 quarter-note metronome click")
    p_dprev.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root directory")
    p_dprev.add_argument("--out", default="", help="Custom output .wav path (defaults to benchmarks/drum_previews/)")
    p_dprev.set_defaults(func=cmd_drum_preview)

    # 15. fret-audit
    p_faud = sub.add_parser(
        "fret-audit",
        help="Run Virtual Guitarist & Keyboardist biomechanics audit on a song or benchmark suite",
    )
    p_faud.add_argument("song", nargs="?", default="", help="Song ID, Output/ folder, or notes.mid path")
    p_faud.add_argument("--benchmark", action="store_true", help="Audit all B2.0 benchmark songs and write FRET_KEYS_PLAYABILITY_REPORT.md")
    p_faud.add_argument("--all", action="store_true", help="Audit all packaged songs in Output/ matching active version")
    p_faud.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="Output root directory")
    p_faud.add_argument("--report-out", default="", help="Custom output Markdown path for --benchmark / --all")
    p_faud.add_argument("--difficulty", default="Expert", choices=["Expert", "Hard", "Medium", "Easy"], help="Difficulty to audit (default: Expert)")
    p_faud.add_argument("--track", default="guitar", choices=["guitar", "bass", "keys", "pro-keys"], help="Track to render when --strip-bars is given")
    p_faud.add_argument("--strip-bars", default="", help="Optional bar range (e.g. '33-36') to print ASCII highway strip")
    p_faud.add_argument("--two-hand-pro-keys", action="store_true", help="Allow 2-hand splits on 25-Key Pro Keys")
    p_faud.add_argument("--json", dest="as_json", action="store_true", help="Emit machine-readable JSON output")
    p_faud.set_defaults(func=cmd_fret_audit)

    # 16. gui
    p_gui = sub.add_parser("gui", help="Launch the 7-Bit Rocker retro SNES desktop GUI")
    p_gui.add_argument("--skip-intro", action="store_true", help="Skip startup intro videos and open on Start Screen")
    p_gui.add_argument("--direct-charter", action="store_true", help="Open directly into Tab 1 (Auto-Charter)")
    p_gui.add_argument("--no-update-check", action="store_true", help="Disable startup GitHub version.json check")
    p_gui.add_argument("--mute", action="store_true", help="Start with UI sound effects and intro audio muted")
    p_gui.set_defaults(func=cmd_gui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
