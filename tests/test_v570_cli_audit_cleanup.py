"""
v5.7.0 Track B Cleanup Regression Tests — `7br.py` CLI, Single-Parse `auditor.py`,
16th-Grid Audio Sync, Pro Keys Shift Sustain Clamp Preservation, Bass Harmonic Sieve,
Portable Binary/Path Resolution, Donor `song.ini`, and Scoreboard Hygiene.
"""

from __future__ import annotations

import csv
import importlib.util
import inspect
import os
import subprocess
from types import SimpleNamespace

import numpy as np
import pytakt as pt
import soundfile as sf
from pytakt import EventList, M_TEXT, M_TRACKNAME, MetaEvent, NoteEvent, Pitch

import auditor
import autocharter as ac
import bass_charter as bc
import charting_rules_and_profiles as crp
import guitar_charter as gc
import keys_and_synths as ks
import package_song as pkg
import scoreboard_reporter as sr_rep
import vocals_and_harmonies as vh


def _load_7br_module():
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path_7br = os.path.join(root_dir, "7br.py")
    spec = importlib.util.spec_from_file_location("seven_bit_rocker_cli", path_7br)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_7br_triage_dedup_clean_doctor_diff_and_queue_fallback(monkeypatch, tmp_path, capsys):
    """Verify 7br parser aliases, triage deduplication, clean --refresh-map, queue fallback, diff, and doctor."""
    cli = _load_7br_module()
    parser = cli.build_parser()

    # 1. Both positional <song> and --song flag work for `instruments` and `lyrics`
    for sub in ("instruments", "lyrics"):
        ns_pos = parser.parse_args([sub, "01 - Agape"])
        assert ns_pos.song == "01 - Agape" and ns_pos.song_opt == ""
        ns_flag = parser.parse_args([sub, "--song", "01 - Agape"])
        assert ns_flag.song_opt == "01 - Agape"

    # 2. cmd_triage deduplicates benchmark (`B04- ...`) + playtest (`...`) + older `(v5.6.3)` builds
    out_r = tmp_path / "Output"
    d_bench = out_r / "B04- 05 - Fresh Snow (v5.7.0)"
    d_play_new = out_r / "05 - Fresh Snow (v5.7.0)"
    d_play_old = out_r / "05 - Fresh Snow (v5.6.3)"
    d_other = out_r / "01 - Agape (v5.7.0)"
    for idx_d, d in enumerate((d_play_old, d_play_new, d_bench, d_other), start=1):
        d.mkdir(parents=True)
        mf = d / "notes.mid"
        mf.write_bytes(b"MThd")
        t_stamp = 1_700_000_000 + idx_d * 100
        os.utime(mf, (t_stamp, t_stamp))

    triage_worker_inputs: list[str] = []

    def _fake_triage_worker(pkg_dir: str) -> dict:
        triage_worker_inputs.append(os.path.basename(pkg_dir))
        return {
            "song_title": os.path.basename(pkg_dir),
            "status": "ok",
            "human_flow_score": 88.0,
            "strain_score": 91.0,
            "riff_consistency_score": 76.0,
            "friction_points": [],
            "riff_lock_cell": "0 locked / 0 smoothed (Clean)",
        }

    written_md: list[tuple[list[dict], str]] = []
    monkeypatch.setattr(cli, "_triage_worker", _fake_triage_worker)
    monkeypatch.setattr(
        cli,
        "write_playtest_triage_md",
        lambda rows, out_p: written_md.append((rows, out_p)) or out_p,
    )
    import concurrent.futures

    class _SyncPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, fn, iterable):
            return [fn(item) for item in iterable]

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _SyncPool)

    rc_triage = cli.cmd_triage(parser.parse_args(["triage", "--top", "10", "--output-root", str(out_r)]))
    assert rc_triage == 0
    assert len(triage_worker_inputs) == 2
    assert "B04- 05 - Fresh Snow (v5.7.0)" in triage_worker_inputs
    assert "01 - Agape (v5.7.0)" in triage_worker_inputs
    assert "05 - Fresh Snow (v5.7.0)" not in triage_worker_inputs
    assert len(written_md) == 1 and len(written_md[0][0]) == 2

    # 3. cmd_clean does NOT rewrite ARCHITECTURE_MAP.md unless --refresh-map is passed
    map_calls: list[str] = []
    monkeypatch.setattr(
        cli,
        "prune_old_song_outputs",
        lambda **_kw: {
            "songs_scanned": 2,
            "kept_count": 2,
            "removed_count": 0,
            "copied_assets_count": 0,
            "reclaimed_mb": 0.0,
            "reclaimed_gb": 0.0,
        },
    )
    monkeypatch.setattr(cli, "clean_root_scratch_files", lambda _root, dry_run=False: [])
    monkeypatch.setattr(cli, "generate_architecture_map_md", lambda root_dir: map_calls.append(root_dir) or "ARCHITECTURE_MAP.md")

    assert cli.cmd_clean(parser.parse_args(["clean", "--output-root", str(out_r)])) == 0
    assert map_calls == []
    assert cli.cmd_clean(parser.parse_args(["clean", "--output-root", str(out_r), "--refresh-map"])) == 0
    assert len(map_calls) == 1

    # 4. cmd_queue fallback when DEFAULT_CHART_QUEUE_DIR is missing must NOT emit --chart-queue
    captured_cmds: list[list[str]] = []
    monkeypatch.setattr(ac, "DEFAULT_CHART_QUEUE_DIR", str(tmp_path / "nonexistent_queue"))
    monkeypatch.setattr(
        ac,
        "discover_songs",
        lambda test_songs_dir="", only_in_test_dir=False, benchmark_mode=False: (
            []
            if only_in_test_dir
            else [{"id": f"FallbackSong{idx_s}", "bench_idx": None} for idx_s in range(1, 5)]
        ),
    )
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda cmd, check=False: captured_cmds.append(list(cmd)) or subprocess.CompletedProcess(cmd, 0),
    )
    assert cli.cmd_queue(parser.parse_args(["queue", "--wave", "1", "--workers", "2"])) == 0
    assert len(captured_cmds) == 1
    assert "--chart-queue" not in captured_cmds[0]

    # 5. cmd_diff compares two synthetic builds cleanly
    pkg_a = tmp_path / "BuildA"
    pkg_b = tmp_path / "BuildB"
    for p_dir, tier_g, n_notes in ((pkg_a, 2, 2), (pkg_b, 4, 4)):
        p_dir.mkdir(parents=True)
        (p_dir / "song.ini").write_text(f"[song]\ndiff_guitar = {tier_g}\n", encoding="utf-8")
        (p_dir / "audit_report.txt").write_text("human_flow_cell: 90.0% (Riff: 85.0%)\n", encoding="utf-8")
        evs = [
            MetaEvent(0, M_TRACKNAME, "CONDUCTOR", tk=0),
            pt.TempoEvent(0, 120.0, tk=0),
            MetaEvent(0, M_TRACKNAME, "PART GUITAR", tk=1),
        ]
        for idx_n in range(n_notes):
            dur_n = 480 if (n_notes == 4 and idx_n == 3) else 60
            evs.append(NoteEvent(3840 + idx_n * 960, Pitch(96 + (idx_n % 3)), dur_n, 96, tk=1, ch=1))
        EventList(evs, duration=9600).writesmf(str(p_dir / "notes.mid"))

    capsys.readouterr()
    assert cli.cmd_diff(parser.parse_args(["diff", "--a", str(pkg_a), "--b", str(pkg_b)])) == 0
    diff_out = capsys.readouterr().out
    assert "PART GUITAR" in diff_out
    assert "+2" in diff_out
    assert "diff_guitar: 2 -> 4" in diff_out

    # 6. cmd_doctor verifies environment and 0 import cycles across all 17 modules
    rc_doc = cli.cmd_doctor(parser.parse_args(["doctor"]))
    doc_out = capsys.readouterr().out
    assert rc_doc == 0
    assert "0 cyclic imports across all 17 modules" in doc_out


def test_auditor_fast_tpqn_single_parse_and_16th_grid_audio_sync(monkeypatch, tmp_path):
    """Verify fast 14-byte MThd TPQN reader, single readsmf/scorecard execution in audit_chart, and 16th-grid sync."""
    pkg_dir = tmp_path / "SyncTest"
    pkg_dir.mkdir()
    mid_path = str(pkg_dir / "notes.mid")

    # Build minimal RB3-compliant Format-1 SMF at 120 BPM (10 bars = 19,200 ticks = 20.0s)
    evs: list = [
        MetaEvent(0, M_TRACKNAME, "CONDUCTOR", tk=0),
        pt.TempoEvent(0, 120.0, tk=0),
        MetaEvent(0, pt.M_TIMESIG, (4, 2, 24, 8), tk=0),
        MetaEvent(0, M_TRACKNAME, "PART DRUMS", tk=1),
        MetaEvent(0, M_TRACKNAME, "EVENTS", tk=2),
        MetaEvent(0, M_TRACKNAME, "BEAT", tk=3),
        MetaEvent(3840, M_TEXT, "[music_start]", tk=2),
    ]
    for bar in range(2, 9):
        b0 = bar * 1920
        for beat in range(4):
            t_b = b0 + beat * 480
            evs.append(NoteEvent(t_b, Pitch(96 if beat % 2 == 0 else 97), 60, 96, tk=1, ch=10))
            evs.append(NoteEvent(t_b, Pitch(84 if beat % 2 == 0 else 85), 60, 96, tk=1, ch=10))
            evs.append(NoteEvent(t_b, Pitch(72 if beat % 2 == 0 else 73), 60, 96, tk=1, ch=10))
            evs.append(NoteEvent(t_b, Pitch(60 if beat % 2 == 0 else 61), 60, 96, tk=1, ch=10))
            evs.append(NoteEvent(t_b, Pitch(12 if beat == 0 else 13), 60, 96, tk=3, ch=1))
    for bar in (0, 1, 9):
        b0 = bar * 1920
        for beat in range(4):
            evs.append(NoteEvent(b0 + beat * 480, Pitch(12 if beat == 0 else 13), 60, 96, tk=3, ch=1))
    evs.extend(
        [
            MetaEvent(17280, M_TEXT, "[music_end]", tk=2),
            MetaEvent(19200, M_TEXT, "[end]", tk=2),
        ]
    )
    EventList(evs, duration=19200).writesmf(mid_path)

    # Synthesize 120 BPM drums.ogg with sharp clicks landing on alternating 8th & 16th-note subdivisions (every 0.375s)
    sr = 22050
    dur_sec = 20.0
    n_samples = int(sr * dur_sec)
    y = np.zeros(n_samples, dtype=np.float32)
    burst_len = int(0.030 * sr)
    t_burst = np.arange(burst_len, dtype=np.float32) / float(sr)
    click = (0.90 * np.exp(-t_burst / 0.005) * np.sin(2.0 * np.pi * 240.0 * t_burst)).astype(np.float32)
    t_imp = 4.0
    while t_imp <= 16.0:
        idx0 = int(round(t_imp * sr))
        if idx0 + burst_len <= n_samples:
            y[idx0 : idx0 + burst_len] += click
        t_imp += 0.375  # dotted-8th stride hits downbeat (0.000), +16th (0.375), +8th (0.750), +16th (0.125)
    sf.write(str(pkg_dir / "drums.ogg"), np.column_stack([y, y]), sr, format="OGG", subtype="VORBIS")

    assert auditor._read_midi_tpqn_fast(mid_path) == crp.TPQN

    loaded_score = pt.readsmf(mid_path)
    sync = auditor._measure_audio_transient_sync(mid_path, loaded_score)
    assert sync is not None
    assert sync["grid_subdiv"] == "16th"
    assert sync["median_ms"] < 12.0
    assert abs(sync["bias_ms"]) < 10.0

    # Spy on pt.readsmf and auditor.compute_carv_scorecard inside audit_chart
    readsmf_calls = 0
    carv_calls = 0
    orig_readsmf = auditor.pt.readsmf
    orig_compute_carv = auditor.compute_carv_scorecard

    def _spy_readsmf(*args, **kwargs):
        nonlocal readsmf_calls
        readsmf_calls += 1
        return orig_readsmf(*args, **kwargs)

    def _spy_compute_carv(*args, **kwargs):
        nonlocal carv_calls
        carv_calls += 1
        return orig_compute_carv(*args, **kwargs)

    monkeypatch.setattr(auditor.pt, "readsmf", _spy_readsmf)
    monkeypatch.setattr(auditor, "compute_carv_scorecard", _spy_compute_carv)

    assert auditor.audit_chart(mid_path, target="rb3") is True
    assert readsmf_calls == 1, f"Expected single pt.readsmf call in audit_chart, got {readsmf_calls}"
    assert carv_calls == 1, f"Expected single compute_carv_scorecard call in audit_chart, got {carv_calls}"


def test_pro_keys_viewport_shift_sustain_clamps_preserved():
    """Verify Pro Keys range-shift sustain clamps survive post-Viterbi sustain trimming and pass audit cleanly."""
    # 5 low C2..E2 events requiring vp=0 (48..64) followed by 14 high A3..C4 notes (>= 2 bars) requiring vp=9 (57..72)
    evs = [
        ks.KeyEvent(tick_start=3840, tick_end=4260, pitches=[48], raw_pitches=[48], attack_rms=0.4),
        ks.KeyEvent(tick_start=4320, tick_end=4740, pitches=[50], raw_pitches=[50], attack_rms=0.4),
        ks.KeyEvent(tick_start=4800, tick_end=9600, pitches=[48], raw_pitches=[48], attack_rms=0.4),
        ks.KeyEvent(tick_start=5280, tick_end=5700, pitches=[57], raw_pitches=[57], attack_rms=0.4),
        ks.KeyEvent(tick_start=5760, tick_end=6180, pitches=[60], raw_pitches=[60], attack_rms=0.4),
    ]
    high_pitches = [69, 71, 72, 67, 69, 72, 71, 69, 72, 67, 69, 71, 72, 69]
    for idx_h, p_h in enumerate(high_pitches):
        t_h = 6720 + idx_h * 480
        evs.append(
            ks.KeyEvent(tick_start=t_h, tick_end=t_h + 420, pitches=[p_h], raw_pitches=[p_h], attack_rms=0.5)
        )
    # Direct unit test of _clamp_pro_keys_sustains_to_shifts helper
    test_ev = ks.KeyEvent(tick_start=3840, tick_end=9600, pitches=[48], raw_pitches=[48], pro_pitch_ends={48: 9600})
    ks._clamp_pro_keys_sustains_to_shifts([test_ev], [(0, 0), (5760, 9)])
    assert test_ev.pro_pitch_ends[48] <= 5760
    assert test_ev.tick_end <= 5760

    # End-to-end build_pro_keys_tracks + audit_pro_keys_tracks
    beat_ticks = np.arange(0, 41, dtype=np.int64) * 480
    pro_tracks, _ = ks.build_pro_keys_tracks(
        evs,
        beat_ticks=beat_ticks,
        global_bpm=120.0,
        overdrive_spans=[],
        solo_spans=[],
        rbn_strict=True,
    )
    score_evs: list = [
        MetaEvent(0, M_TRACKNAME, "CONDUCTOR", tk=0),
        pt.TempoEvent(0, 120.0, tk=0),
        MetaEvent(0, pt.M_TIMESIG, (4, 2, 24, 8), tk=0),
    ]
    pk_order = ("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E")
    for tk_i, pk_name in enumerate(pk_order, start=1):
        score_evs.append(MetaEvent(0, M_TRACKNAME, pk_name, tk=tk_i))
        for ev in pro_tracks[pk_name]:
            if hasattr(ev, "n") and hasattr(ev, "L"):
                score_evs.append(NoteEvent(int(ev.t), ev.n, int(ev.L), int(getattr(ev, "v", 96)), tk=tk_i, ch=3))
    score_evs.append(MetaEvent(0, M_TRACKNAME, "EVENTS", tk=5))
    score_evs.append(MetaEvent(19200, M_TEXT, "[end]", tk=5))
    score = EventList(score_evs, duration=19200)

    shifts_x = sorted(
        (int(ev.t), int(ev.n))
        for ev in pro_tracks["PART REAL_KEYS_X"]
        if isinstance(ev, NoteEvent) and int(ev.n) in ks.PRO_KEYS_VIEWPORTS
    )
    assert any(t_s > 0 for t_s, _ in shifts_x), f"Expected dynamic shift marker in PART REAL_KEYS_X, got {shifts_x}"
    first_shift_t, first_shift_vp = next((t_s, vp) for t_s, vp in shifts_x if t_s > 0)
    lo_n, hi_n = ks.PRO_KEYS_VIEWPORTS[first_shift_vp][:2]
    for ev in pro_tracks["PART REAL_KEYS_X"]:
        if isinstance(ev, NoteEvent) and 48 <= int(ev.n) <= 72 and int(ev.t) < first_shift_t:
            if not (lo_n <= int(ev.n) <= hi_n):
                assert int(ev.t) + int(ev.L) <= first_shift_t
    _, pk_errs = auditor.audit_pro_keys_tracks(score, rbn_strict_expert=True)
    assert pk_errs == [], f"Unexpected Pro Keys audit errors: {pk_errs}"


def test_bass_harmonic_sieve_rejects_natural_second_harmonic_double_stop():
    """Verify enrich_bass_long_sustain_chords rejects natural +12 octave harmonics while accepting real +7 fifths."""
    # 8 eligible long-sustain bass events spaced 2 bars apart (`E1 = 28`)
    events = [
        {
            "tick": 3840 + i * 3840,
            "pitches": [28],
            "raw_dur": 960,
            "attack_rms": 0.40,
            "sub_rms": 0.35,
        }
        for i in range(8)
    ]
    beat_ticks = np.arange(0, 80, dtype=np.int64) * 480
    beat_times = beat_ticks.astype(np.float64) * (0.5 / 480.0)
    n_frames = 4000
    cqt_nat = np.zeros((48, n_frames), dtype=np.float32)
    cqt_nat[0, :] = 10.0  # E1 fundamental (bin 0 when midi_min=28)
    cqt_nat[12, :] = 4.2  # Realistic natural 2nd harmonic (+12 = 42% of f0)

    _, stats_nat = bc.enrich_bass_long_sustain_chords(
        events,
        cqt_mag=cqt_nat,
        midi_min=28,
        sr=bc.CQT_SR,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        rhythm_split=False,
    )
    assert stats_nat["upgraded_chords"] == 0, f"Natural +12 harmonic must be sieved out, got {stats_nat}"

    # Add genuine +7 fifth double-stop (`50%` of fundamental) -> accepted up to the 25% cap
    cqt_fifth = cqt_nat.copy()
    cqt_fifth[7, :] = 5.0
    out_fifth, stats_fifth = bc.enrich_bass_long_sustain_chords(
        events,
        cqt_mag=cqt_fifth,
        midi_min=28,
        sr=bc.CQT_SR,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        rhythm_split=False,
    )
    assert 1 <= stats_fifth["upgraded_chords"] <= stats_fifth["max_allowed"]
    assert any(sorted(ev["pitches"]) == [28, 35] for ev in out_fifth)


def test_portable_paths_ogg_lock_guard_donor_ini_and_scoreboard_hygiene(monkeypatch, tmp_path):
    """Verify portable binary lookups, .ogg_manifest lock guard, versioned donor ini, CSV commas, and KNOWN_METADATA resolution."""
    # 1. Zero hardcoded user-home paths in binary finders
    for fn in (pkg.find_ffmpeg_executable, pkg.find_ffprobe_executable, vh._extract_embedded_lyrics_text):
        src_low = inspect.getsource(fn).lower()
        for bad_prefix in ("c:\\users\\", "/users/", "/home/"):
            assert bad_prefix not in src_low

    # 2. convert_stems_to_ogg skips .ogg_manifest.json when PermissionError leaves existing song.ogg intact
    stem_dir = tmp_path / "stems"
    out_dir = tmp_path / "pkg_out"
    stem_dir.mkdir()
    out_dir.mkdir()
    sr = 22050
    t_arr = np.arange(sr, dtype=np.float32) / float(sr)
    tone = (0.20 * np.sin(2.0 * np.pi * 220.0 * t_arr)).astype(np.float32)
    for stem_fn in ("drums.wav", "guitar.wav", "bass.wav", "other.wav", "vocals.wav"):
        sf.write(str(stem_dir / stem_fn), np.column_stack([tone, tone]), sr, subtype="PCM_16")
    locked_song_ogg = out_dir / "song.ogg"
    locked_song_ogg.write_bytes(b"OggS" + b"\x00" * 12000)

    real_replace = pkg.os.replace

    def _guarded_replace(src, dst):
        if os.path.abspath(dst) == os.path.abspath(str(locked_song_ogg)):
            raise PermissionError("Simulated player file lock on song.ogg")
        return real_replace(src, dst)

    monkeypatch.setattr(pkg.os, "replace", _guarded_replace)
    pkg.convert_stems_to_ogg(
        str(stem_dir),
        str(out_dir),
        include_keys=False,
        include_vocals=True,
        include_guitar=True,
        include_bass=True,
        include_drums=True,
        reencode_audio=True,
        ogg_threads=1,
    )
    assert locked_song_ogg.exists() and locked_song_ogg.stat().st_size > 10240
    assert not (out_dir / ".ogg_manifest.json").exists(), "Manifest must NOT be written after PermissionError skip"

    # 3. _read_donor_song_ini_metadata resolves versioned `(v5.7.0)` folder
    donor_out_root = tmp_path / "DonorOut"
    donor_dir = donor_out_root / "My Song (v5.7.0)"
    donor_dir.mkdir(parents=True)
    (donor_dir / "notes.mid").write_bytes(b"MThd")
    (donor_dir / "song.ini").write_text(
        "[song]\nname = My Song (v5.7.0)\nartist = The Testers\nalbum = Unit EP\ngenre = Indie Rock\nyear = 2021\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ac, "OUTPUT_ROOT", str(donor_out_root))
    donor_meta = ac._read_donor_song_ini_metadata("My Song", "My Song")
    assert donor_meta.get("artist") == "The Testers"
    assert donor_meta.get("year") == "2021"

    # 4. CSV comma escaping roundtrip in record_audit_benchmark & KNOWN_METADATA lookup in scoreboard_reporter
    b_dir = tmp_path / "benchmarks"
    sc_dir = b_dir / "scorecards"
    pt_dir = b_dir / "playtest_scorecards"
    h_dir = b_dir / "history"
    b_dir.mkdir()
    monkeypatch.setattr(
        sr_rep,
        "_resolve_runtime_paths",
        lambda **kw: {
            "BENCHMARKS_DIR": str(b_dir),
            "SCORECARDS_DIR": str(sc_dir),
            "PLAYTEST_SCORECARDS_DIR": str(pt_dir),
            "PLAYTEST_SONGS_MD": str(b_dir / "PLAYTEST_SONGS.md"),
            "HISTORY_DIR": str(h_dir),
            "SCOREBOARD_HISTORY_MD": str(b_dir / "SCOREBOARD_HISTORY.md"),
            "OUTPUT_ROOT": kw.get("output_root") or str(donor_out_root),
        },
    )
    song_out = donor_out_root / "Hello, World (v5.7.0)"
    song_out.mkdir(parents=True)
    sr_rep.record_audit_benchmark(
        song_id="Hello, World",
        genre_key="indie_rock",
        global_bpm=120.0,
        timestamp_str="2026-11-21 10:00",
        final_tag="v570_test",
        out_dir=str(song_out),
        stage3_stdout="PART GUITAR\nExpert: 100 gems\n",
        audit_stdout="Audit passed.\ntransition_familiarity: 0.9800\nhuman_flow_cell: 90.0% (Riff: 85.0%)\nriff_lock_cell: 0 locked / 0 smoothed (Clean)\n",
        gem_counts={"Expert": 100, "Hard": 80, "Medium": 60, "Easy": 40},
        playtest_mode=False,
        defer_shared_writes=False,
    )
    with open(b_dir / "benchmark_history.csv", "r", encoding="utf-8", newline="") as cf:
        csv_rows = list(csv.reader(cf))
    assert len(csv_rows) == 2
    assert len(csv_rows[1]) == 20
    assert csv_rows[1][2] == "Hello, World"

    b01_pkg = donor_out_root / "B01- Bear's Den - Agape (v5.7.0)"
    b01_pkg.mkdir(parents=True)
    (b01_pkg / "notes.mid").write_bytes(b"MThd")
    resolved_b01 = sr_rep._find_latest_packaged_output_for_song(
        "B01- 01 - Agape",
        "B01- 01 - Agape",
        output_root=str(donor_out_root),
    )
    assert resolved_b01 is not None
    assert os.path.abspath(resolved_b01) == os.path.abspath(str(b01_pkg))


def test_no_auto_solo_markers_and_neutral_prc_sections_by_default(tmp_path):
    """Verify Guitar/Bass/Keys emit 0 automatic MIDI 103/115 solo markers and EVENTS uses neutral [prc_*] labels."""
    n_bars = 16
    bt_k = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480
    bt_t = bt_k.astype(np.float64) * (0.5 / 480.0)

    # Dense 6-bar single-note run (bars 2..7, 12+ onsets/bar -> previously auto-triggered solo markers)
    raw_gb: list[dict] = []
    raw_k: list[ks.KeyEvent] = []
    for bar in range(2, 8):
        b0 = bar * 1920
        for step in range(12):
            t_ev = b0 + step * 160
            p_g = 60 + (step % 5)
            raw_gb.append({"tick": t_ev, "tick_raw": float(t_ev), "pitches": [p_g], "raw_dur": 60, "attack_rms": 0.9})
            raw_k.append(ks.KeyEvent(tick_start=t_ev, tick_end=t_ev + 60, pitches=[p_g], raw_pitches=[p_g], attack_rms=0.9))

    gtr_trk, _, _, gtr_stats = gc.build_guitar_5lane_track(list(raw_gb), bt_k, global_bpm=120.0, tk=1, ch=1)
    assert gtr_stats["solo_sections"] == 0
    assert not any(isinstance(ev, NoteEvent) and int(ev.n) == 103 for ev in gtr_trk)

    gtr_opt_in, _, _, gtr_opt_stats = gc.build_guitar_5lane_track(
        list(raw_gb), bt_k, global_bpm=120.0, tk=1, ch=1, emit_solo_markers=True
    )
    assert gtr_opt_stats["solo_sections"] >= 1
    assert any(isinstance(ev, NoteEvent) and int(ev.n) == 103 for ev in gtr_opt_in)

    raw_bass = [dict(ev, pitches=[ev["pitches"][0] - 24]) for ev in raw_gb]
    bass_trk, _, _, bass_stats = bc.build_bass_5lane_track(raw_bass, bt_k, global_bpm=120.0, tk=2, ch=2)
    assert bass_stats["solo_sections"] == 0
    assert not any(isinstance(ev, NoteEvent) and int(ev.n) == 103 for ev in bass_trk)

    keys_5l_trk, _, _, keys_stats = ks.compile_key_events_to_5lane_track(raw_k, bt_k, global_bpm=120.0, tk=4, ch=3)
    assert keys_stats["solo_sections"] == 0
    assert not any(isinstance(ev, NoteEvent) and int(ev.n) == 103 for ev in keys_5l_trk)
    pk_x_trk = keys_stats["pro_keys_tracks"]["PART REAL_KEYS_X"]
    assert not any(isinstance(ev, NoteEvent) and int(ev.n) == 115 for ev in pk_x_trk)

    # Neutral EVENTS section labels (0 *_solo] markers on instrumental peaks & vocal-break sections)
    sr = 22050
    dur_s = float(bt_t[-1]) + 0.5
    t_arr = np.arange(int(round(dur_s * sr)), dtype=np.float32) / float(sr)
    y_mix = np.zeros_like(t_arr)
    y_gtr = np.zeros_like(t_arr)
    y_piano = np.zeros_like(t_arr)
    for m in range(2, n_bars - 1):
        s0 = int(round(m * 2.0 * sr))
        s1 = min(len(t_arr), int(round((m + 1) * 2.0 * sr)))
        amp = 0.65 if 8 <= m < 12 else 0.15
        y_mix[s0:s1] = (amp * np.sin(2.0 * np.pi * 220.0 * t_arr[s0:s1])).astype(np.float32)
        y_gtr[s0:s1] = (amp * 0.9 * np.sin(2.0 * np.pi * 330.0 * t_arr[s0:s1])).astype(np.float32)
        y_piano[s0:s1] = (amp * 0.8 * np.sin(2.0 * np.pi * 440.0 * t_arr[s0:s1])).astype(np.float32)
    s_dir = tmp_path / "neutral_prc_stems"
    s_dir.mkdir()
    sf.write(str(s_dir / "mix_padded.wav"), np.column_stack([y_mix, y_mix]), sr, subtype="PCM_16")
    sf.write(str(s_dir / "guitar.wav"), np.column_stack([y_gtr, y_gtr]), sr, subtype="PCM_16")
    sf.write(str(s_dir / "piano.wav"), np.column_stack([y_piano, y_piano]), sr, subtype="PCM_16")

    play_notes = [NoteEvent(t=m * 1920, n=Pitch(96), L=60, v=96, tk=1, ch=1) for m in range(2, n_bars - 1)]
    for vox_summary in (
        {"active": False, "phrase_spans": [], "section_markers": []},
        {
            "active": True,
            "phrase_spans": [
                SimpleNamespace(start_tick=3840, end_tick=13440),
                SimpleNamespace(start_tick=23040, end_tick=26880),
            ],
            "section_markers": [],
        },
    ):
        _, sec_evs = pkg.build_musical_crowd_and_sections(
            beat_times=bt_t,
            beat_ticks=bt_k,
            total_measures=n_bars,
            first_measure_idx=2,
            last_active_measure_idx=n_bars - 2,
            ticks_per_measure=1920,
            beats_per_bar=4,
            time_sig_num=4,
            time_sig_den=4,
            playable_notes=play_notes,
            drums_tk=None,
            active_tracks={"PART GUITAR", "PART KEYS"},
            vocal_summary=vox_summary,
            stem_dir=str(s_dir),
        )
        assert sec_evs
        assert not any("solo]" in tx.lower() for _, tx in sec_evs), f"Unexpected solo section tag: {sec_evs}"
