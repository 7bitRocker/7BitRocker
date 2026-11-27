"""Milestone 4 (v6.1.1) regression tests: dynamic non-4/4 meter, odd-meter BEAT, DSP/stitcher/lyrics/advisor hygiene & AST map."""
from __future__ import annotations

import os
import json
import numpy as np
import pytakt as pt
from pytakt.event import MetaEvent, NoteEvent, TempoEvent, TimeSignatureEvent
from pytakt.score import EventList
from pytakt.constants import M_TRACKNAME

import auditor
import difficulty_reducer as dr
import fetch_lyrics as fl
import guitar_and_bass as gab
import guitar_charter as gc
import human_feel_coach as hfc
import package_song as ps
import scoreboard_reporter as sr_rep
import stitch_album as sa
import tempo_and_drums as td
from addons.ai_song_advisor import advisor as ai_adv
from addons.ai_song_advisor import backends as ai_back
from addons.ai_song_advisor import context as ai_ctx


def test_dynamic_non_4_4_meter_coach_reducer_and_auditor(tmp_path):
    """Dynamic 3/4 (1440 ticks/bar) propagates cleanly through Coach chroma/riff-lock, Drum Reducer, and Auditor."""
    sr = 22050
    bar_t = 1440  # 3/4 meter
    bpm = 180.0
    sec_per_beat = 60.0 / bpm
    total_beats = 48  # 16 bars of 3/4
    beat_ticks = np.arange(total_beats + 1, dtype=np.float64) * 480.0
    beat_times = np.arange(total_beats + 1, dtype=np.float64) * sec_per_beat
    total_ticks = int(beat_ticks[-1])

    # 1. Bar-synchronous chroma respects ticks_per_measure=1440
    t_arr = np.linspace(0.0, float(beat_times[-1]), int(sr * float(beat_times[-1])), endpoint=False)
    y_tone = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_arr)).astype(np.float32)
    chroma = hfc.compute_bar_synchronous_chroma(
        (y_tone, sr), beat_times=beat_times, beat_ticks=beat_ticks, total_ticks=total_ticks, ticks_per_measure=bar_t
    )
    assert chroma is not None and chroma.shape == (12, (total_ticks // bar_t) + 1)

    # 2. lock_repeating_riffs locks a 4-bar 3/4 (5760-tick) repeating riff with a 1-note lane discrepancy
    riff_evs = []
    # Phrase A: bars 2..5 (start tick = 2*1440 = 2880); Phrase B: bars 6..9 (start tick = 6*1440 = 8640)
    pattern = [(0, 60, [0]), (480, 62, [1]), (960, 64, [2]), (1440, 65, [3]), (1920, 64, [2]), (2400, 62, [1]),
               (2880, 60, [0]), (3360, 62, [1]), (3840, 64, [2]), (4320, 65, [3]), (4800, 64, [2]), (5280, 60, [0])]
    for base_t, jitter in ((2880, False), (8640, True)):
        for off, pitch, lanes in pattern:
            ln = [4] if (jitter and off == 1440) else list(lanes)
            riff_evs.append({
                "tick": base_t + off,
                "dur": 120,
                "lanes": ln,
                "pitches": [pitch],
                "is_hopo": False,
                "is_force_strum": False,
            })
    locked_evs, lock_log = hfc.lock_repeating_riffs(
        riff_evs, tempo_bpm=bpm, total_ticks=total_ticks, instrument="GUITAR", ticks_per_measure=bar_t
    )
    assert lock_log["riffs_locked"] >= 1
    fixed_ev = [e for e in locked_evs if int(e["tick"]) == 8640 + 1440][0]
    assert fixed_ev["lanes"] == [3]

    # 3. reduce_drum_difficulties + auditor enforce <= 1 kick per 1440-tick 3/4 bar at 180 BPM
    exp_drum_evs: list[NoteEvent] = []
    # Start at bar 6 (tick 8640 = 6.0s at 180 BPM -> safely past 2.50s first-gem rule)
    for bar_idx in range(6, 14):
        b0 = bar_idx * bar_t
        # 2 kicks per 3/4 bar (beat 1 & beat 3), snare on beat 2, hi-hat on all 3 beats
        exp_drum_evs.append(NoteEvent(t=b0, n=96, L=60, v=96, tk=3, ch=10))
        exp_drum_evs.append(NoteEvent(t=b0, n=98, L=60, v=96, tk=3, ch=10))
        exp_drum_evs.append(NoteEvent(t=b0 + 480, n=97, L=60, v=96, tk=3, ch=10))
        exp_drum_evs.append(NoteEvent(t=b0 + 480, n=98, L=60, v=96, tk=3, ch=10))
        exp_drum_evs.append(NoteEvent(t=b0 + 960, n=96, L=60, v=96, tk=3, ch=10))
        exp_drum_evs.append(NoteEvent(t=b0 + 960, n=98, L=60, v=96, tk=3, ch=10))

    reduced_evs, _ = dr.reduce_drum_difficulties(
        exp_drum_evs, tk=3, ch=10, global_bpm=bpm, dial=5, ticks_per_measure=bar_t
    )
    med_kicks_by_bar: dict[int, int] = {}
    easy_kicks_by_bar: dict[int, int] = {}
    for ev in reduced_evs:
        if int(ev.n) == 72:
            m = int(ev.t) // bar_t
            med_kicks_by_bar[m] = med_kicks_by_bar.get(m, 0) + 1
        elif int(ev.n) == 60:
            m = int(ev.t) // bar_t
            easy_kicks_by_bar[m] = easy_kicks_by_bar.get(m, 0) + 1
    assert med_kicks_by_bar and all(c <= 1 for c in med_kicks_by_bar.values())
    assert all(c <= 1 for c in easy_kicks_by_bar.values())

    # Wrap into a full 3/4 score and audit with auditor.audit_instrument_chart_and_difficulties
    cond = [
        MetaEvent(0, M_TRACKNAME, "CONDUCTOR", tk=0),
        TimeSignatureEvent(0, 3, 4, tk=0),
        TempoEvent(0, bpm, tk=0),
    ]
    d_hdr = [MetaEvent(0, M_TRACKNAME, "PART DRUMS", tk=3)]
    score = EventList(cond + d_hdr + exp_drum_evs + reduced_evs, duration=total_ticks)
    inst_rep = auditor.audit_instrument_chart_and_difficulties(
        score, beat_times=beat_times, beat_ticks=beat_ticks
    )
    drum_errs = [e for e in inst_rep.get("errors", []) if "PART DRUMS" in str(e)]
    assert drum_errs == [], f"Unexpected 3/4 drum audit errors: {drum_errs}"


def test_odd_meter_beat_track_in_packager_and_stitcher():
    """5/8 (1200t) and 7/8 (1680t) BEAT tracks emit downbeat 12 on EVERY barline, including odd bar indices."""
    for ts_num, ts_den, bar_ticks in ((5, 8, 1200), (7, 8, 1680)):
        bpm = 120.0
        total_ticks = bar_ticks * 12
        beat_ticks = np.arange(0, total_ticks + 480, 480, dtype=np.float64)
        beat_times = (beat_ticks / 480.0) * (60.0 / bpm)

        evs = [
            MetaEvent(0, M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, ts_num, ts_den, tk=0),
            TempoEvent(0, bpm, tk=0),
            MetaEvent(0, M_TRACKNAME, "PART GUITAR", tk=1),
            NoteEvent(t=bar_ticks * 4, n=96, L=120, v=96, tk=1, ch=1),
            NoteEvent(t=bar_ticks * 6, n=97, L=120, v=96, tk=1, ch=1),
        ]
        base_score = EventList(evs, duration=total_ticks)
        final_score, _ = ps.build_drum_fills_events_and_beat(
            base_score,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            global_bpm=bpm,
            song_title=f"OddMeter_{ts_num}_8",
            force_instrumental=True,
        )
        beat_tk = None
        for ev in final_score.stream():
            if getattr(ev, "mtype", None) == M_TRACKNAME and str(getattr(ev, "value", "")).strip() == "BEAT":
                beat_tk = int(getattr(ev, "tk", -1))
                break
        assert beat_tk is not None
        downbeats = sorted(
            int(ev.t)
            for ev in final_score.stream()
            if isinstance(ev, NoteEvent) and int(getattr(ev, "tk", -1)) == beat_tk and int(ev.n) == 12
        )
        # Must hit bar 0, bar 1 (odd multiple!), bar 2, bar 3 (odd multiple!)...
        assert 0 in downbeats
        assert bar_ticks in downbeats, f"{ts_num}/8 missed downbeat at odd bar 1 (tick {bar_ticks})"
        assert (2 * bar_ticks) in downbeats
        assert (3 * bar_ticks) in downbeats, f"{ts_num}/8 missed downbeat at odd bar 3 (tick {3 * bar_ticks})"


def test_fetch_lyrics_title_preservation_and_stale_lrc_cleanup(tmp_path, monkeypatch):
    """Numeric song titles ('21 Guns', '3 AM') are preserved while track numbers strip cleanly, and overwrite removes stale .lrc."""
    assert fl._strip_parenthetical_suffixes("21 Guns") == "21 Guns"
    assert fl._strip_parenthetical_suffixes("3 AM (Acoustic)") == "3 AM"
    assert fl._strip_parenthetical_suffixes("01 - Agape") == "Agape"
    assert fl._strip_parenthetical_suffixes("05. Fresh Snow") == "Fresh Snow"
    assert fl._strip_parenthetical_suffixes("02 Track Name") == "Track Name"

    audio_dir = tmp_path / "audio"
    stem_dir = tmp_path / "stems"
    audio_dir.mkdir()
    stem_dir.mkdir()
    audio_path = audio_dir / "21 Guns.mp3"
    audio_path.write_bytes(b"FAKE")

    # Pre-seed stale .lrc files in both audio_dir and stem_dir
    stale_audio_lrc = audio_dir / "21 Guns.lrc"
    stale_stem_lrc = stem_dir / "21 Guns.lrc"
    stale_lyrics_lrc = stem_dir / "lyrics.lrc"
    for p in (stale_audio_lrc, stale_stem_lrc, stale_lyrics_lrc):
        p.write_text("[00:01.00] Old stale synced line\n", encoding="utf-8")

    monkeypatch.setattr(
        fl,
        "query_lrclib",
        lambda *a, **kw: {"plainLyrics": "Do you know what's worth fighting for\n", "syncedLyrics": "", "instrumental": False},
    )
    res = fl.fetch_and_save_for_song(
        {"id": "21 Guns", "audio_path": str(audio_path), "stem_dir": str(stem_dir), "artist_hint": "Green Day"},
        overwrite=True,
        known_metadata={"artist": "Green Day", "name": "21 Guns"},
    )
    assert res["found"] is True
    assert res["tier"] == "Tier 2 (.txt)"
    assert (audio_dir / "21 Guns.txt").is_file()
    assert (stem_dir / "21 Guns.txt").is_file()
    assert (stem_dir / "lyrics.txt").is_file()
    assert not stale_audio_lrc.exists()
    assert not stale_stem_lrc.exists()
    assert not stale_lyrics_lrc.exists()


def test_extract_audio_metadata_excludes_benchmark_and_repo_dirs(tmp_path):
    """Untagged files in Benchmark Songs / Test Songs / AutoCharter never fabricate folder names as Artist/Album."""
    bench_file = tmp_path / "AutoCharter" / "Benchmark Songs" / "Track.wav"
    bench_file.parent.mkdir(parents=True)
    meta = ps.extract_audio_metadata(str(bench_file), fallback_id="Track")
    assert meta["artist"] == "Unknown Artist"
    assert meta["album"] == "Unknown Album"

    real_file = tmp_path / "The Beatles" / "Abbey Road" / "01 - Come Together.wav"
    real_file.parent.mkdir(parents=True)
    meta_real = ps.extract_audio_metadata(str(real_file), fallback_id="01 - Come Together")
    assert meta_real["artist"] == "The Beatles"
    assert meta_real["album"] == "Abbey Road"
    assert meta_real["name"] == "Come Together"
    assert meta_real["album_track"] == 1


def test_dsp_filters_short_buffer_and_nyquist_safety():
    """Short buffers (<= 27 samples) and above-Nyquist cutoffs never raise scipy ValueError."""
    short_y = np.linspace(-0.2, 0.2, 16, dtype=np.float32)
    med_y = np.linspace(-0.2, 0.2, 200, dtype=np.float32)

    out_bp_short = gc.bandpass_filter(short_y, sr=22050, low_hz=80.0, high_hz=15000.0)
    out_bp_nyq = gc.bandpass_filter(med_y, sr=22050, low_hz=80.0, high_hz=15000.0)
    out_hp_short = gc.highpass_filter(short_y, sr=22050, cutoff_hz=15000.0)
    out_hp_nyq = gc.highpass_filter(med_y, sr=22050, cutoff_hz=15000.0)
    out_drum_short = td.filter_drum_band(short_y, sr=22050, btype="bandpass", cutoff=[200.0, 2500.0])

    assert out_bp_short.shape == short_y.shape
    assert out_bp_nyq.shape == med_y.shape
    assert out_hp_short.shape == short_y.shape
    assert out_hp_nyq.shape == med_y.shape
    assert out_drum_short.shape == short_y.shape


def test_stitcher_pro_keys_hard_seam_dedup_and_hopo_clamp():
    """Pro Keys Hard seam folding deduplicates clamped pitches onto a single pitch/max-duration per tick."""
    events = [
        MetaEvent(0, M_TRACKNAME, "PART REAL_KEYS_H", tk=6),
        NoteEvent(t=0, n=0, L=120, v=96, tk=6, ch=0),       # range shift C3..E4 (48..64)
        NoteEvent(t=0, n=48, L=120, v=96, tk=6, ch=0),      # Phrase 1 anchor C3 (48)
        NoteEvent(t=1920, n=60, L=120, v=96, tk=6, ch=0),   # Phrase 2: C4 (60) -> folds to 48
        NoteEvent(t=1920, n=72, L=240, v=96, tk=6, ch=0),   # Phrase 2: C5 (72) -> also folds to 48!
    ]
    smoothed = sa._smooth_pro_keys_hard_seams(events, tk_num=6)
    at_1920 = [ev for ev in smoothed if isinstance(ev, NoteEvent) and int(ev.t) == 1920 and 48 <= int(ev.n) <= 72]
    pitches_1920 = [int(ev.n) for ev in at_1920]
    assert len(pitches_1920) == len(set(pitches_1920)), f"Duplicate folded pitches at tick 1920: {pitches_1920}"
    assert pitches_1920 == [48]
    assert int(at_1920[0].L) == 240


def test_ai_advisor_benchmark_exempt_dotenv_comments_and_wiki_non200(tmp_path, monkeypatch):
    """AI advisor honors benchmark_exempt in has_manual_chart_hint, strips inline .env comments, and flags Wiki HTTP 404."""
    # 1. benchmark_exempt in chart_hints.json
    hints_path = tmp_path / "chart_hints.json"
    hints_path.write_text(
        json.dumps({"songs": {"campus": {"genre": "indie_rock", "benchmark_exempt": True}}}),
        encoding="utf-8",
    )
    has_non_bench, pats_non = ai_adv.has_manual_chart_hint(
        "06 - Campus", root_dir=str(tmp_path), is_benchmark=False
    )
    has_bench, pats_bench = ai_adv.has_manual_chart_hint(
        "B07- 06 - Campus", title="06 - Campus", root_dir=str(tmp_path), is_benchmark=True
    )
    assert has_non_bench is True and pats_non == ["campus"]
    assert has_bench is False and pats_bench == []

    # 2. Inline # comments stripped in unquoted .env values, preserved inside quotes
    env_file = tmp_path / ".env"
    env_file.write_text(
        'GEMINI_API_KEY=secret_tok # trailing note\nQUOTED="keep # hash"\nSINGLE=\'also # keep\'\n',
        encoding="utf-8",
    )
    parsed_env = ai_back._load_dotenv_map(str(env_file))
    assert parsed_env["GEMINI_API_KEY"] == "secret_tok"
    assert parsed_env["QUOTED"] == "keep # hash"
    assert parsed_env["SINGLE"] == "also # keep"

    # 3. Wikipedia non-200 summary returns ok=False
    class _Resp:
        def __init__(self, code, payload):
            self.status_code = code
            self._payload = payload

        def json(self):
            return self._payload

    calls = {"n": 0}

    def _fake_get(url, **kwargs):
        calls["n"] += 1
        if "opensearch" in str(kwargs.get("params", {})):
            return _Resp(200, ["q", ["Campus (song)"], [""], ["https://en.wikipedia.org/wiki/Campus_(song)"]])
        return _Resp(404, {"title": "Not found"})

    monkeypatch.setattr(ai_ctx.requests, "get", _fake_get)
    w_res = ai_ctx.query_wikipedia_song_summary("Vampire Weekend", "Campus")
    assert w_res["ok"] is False
    assert w_res["status_code"] == 404


def test_architecture_map_17_modules_balanced_backticks_and_dead_cleanup(tmp_path):
    """AST map reports 17-Module / 0 cycles with balanced backticks, and dead helpers/re-exports stay purged."""
    out_md = tmp_path / "ARCH_MAP_TEST.md"
    sr_rep.generate_architecture_map_md(out_path=str(out_md))
    text = out_md.read_text(encoding="utf-8")
    assert "17-Module" in text
    assert "`0` import cycles" in text
    for lineno, line in enumerate(text.splitlines(), start=1):
        assert (line.count("`") % 2) == 0, f"Unbalanced backticks on ARCHITECTURE_MAP line {lineno}: {line!r}"

    # Dead code / zero-reference re-export cleanup verification
    assert not hasattr(auditor, "print_audit_metrics")
    for dead_reexport in (
        "PITCH_FORCE_STRUM",
        "PITCH_STRUM_LANE",
        "map_pitch_to_fretboard_anim",
        "_compute_section_flux_medians",
        "_lookup_flux_peak_and_section_median",
        "_extract_symbolic_hook_candidates",
        "compute_macro_bar_rms",
        "recover_upper_neck_bass_notes",
    ):
        assert not hasattr(gab, dead_reexport), f"Dead re-export {dead_reexport} should stay purged from guitar_and_bass"


def test_untagged_song_auto_genre_does_not_raise_keyerror(tmp_path, monkeypatch):
    """Untagged songs with genre_key='auto' resolve song_genre from auto-detected eff_genre_key without KeyError."""
    import autocharter as ac

    stem_dir = tmp_path / "stems" / "Untagged Test"
    stem_dir.mkdir(parents=True)
    mix_wav = tmp_path / "Untagged Test_fixed.wav"
    mix_wav.write_bytes(b"RIFF")
    grid_dir = tmp_path / "cache" / "beat_grids"
    grid_dir.mkdir(parents=True)
    grid_npz = grid_dir / "Untagged Test_beat_grid.npz"
    np.savez(
        str(grid_npz),
        beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
        bpm=np.array([120.0, 120.0, 120.0], dtype=np.float64),
        global_bpm=np.array(120.0),
    )

    monkeypatch.setattr(ac, "OUTPUT_ROOT", str(tmp_path / "Output"))
    monkeypatch.setattr(ac, "GRID_CACHE_DIR", str(grid_dir))
    monkeypatch.setattr(ac, "ensure_stems_and_mix", lambda *a, **kw: (str(stem_dir), str(mix_wav)))
    monkeypatch.setattr(
        ac,
        "extract_audio_metadata",
        lambda *a, **kw: {"name": "Untagged Test", "artist": "Test Artist", "album": "Test Album", "genre": "", "year": "2026"},
    )
    monkeypatch.setattr(ac, "load_album_metadata", lambda *a, **kw: {})
    monkeypatch.setattr(ac, "inspect_stem_activity", lambda *a, **kw: {})
    monkeypatch.setattr(ac, "auto_detect_genre", lambda *a, **kw: "classic_rock")

    import tempo_and_drums as td_mod
    monkeypatch.setattr(td_mod, "is_cached_beat_grid_current", lambda *a, **kw: True)

    captured_stage4: list[list[str]] = []

    def _fake_exec_stage(*, stage_label, stage_args, **kw):
        if stage_label == "Stage 4 Package Song":
            captured_stage4.append(list(stage_args))
        return 0, "", ""

    monkeypatch.setattr(ac, "_exec_stage", _fake_exec_stage)

    ok = ac.run_pipeline_for_song(
        song_entry={"id": "Untagged Test", "stem_dir": str(stem_dir), "audio_path": str(mix_wav)},
        genre_key="auto",
        instruments=["guitar", "bass"],
        no_vocals=True,
        audit_override=False,
        keep_versions=False,
    )
    assert ok is True
    assert len(captured_stage4) == 1
    s4_args = captured_stage4[0]
    g_val = s4_args[s4_args.index("--genre") + 1]
    assert g_val == "Classic / Alt Rock"
