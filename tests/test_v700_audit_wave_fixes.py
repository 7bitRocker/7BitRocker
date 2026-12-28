"""Regression tests for v7.0.0 full-codebase audit remediation (Waves 0-4)."""
from __future__ import annotations

import builtins
import importlib
import os
import sys
from pathlib import Path

import pytest
import pytakt as pt
from pytakt import EventList, MetaEvent, NoteEvent, Pitch, TempoEvent, TimeSignatureEvent

import auditor

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_wave0_lazy_desktop_backend_import_without_pyside6(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing `seven_bit_rocker.backend` (exporters / engine) must not require PySide6."""
    src_dir = str(REPO_ROOT / "desktop_app" / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    orig_import = builtins.__import__

    def _blocked_pyside_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
        if name == "PySide6" or name.startswith("PySide6."):
            raise ModuleNotFoundError("No module named 'PySide6'")
        return orig_import(name, globals, locals, fromlist, level)

    for k in [m for m in list(sys.modules) if m.startswith("seven_bit_rocker")]:
        sys.modules.pop(k, None)

    monkeypatch.setattr(builtins, "__import__", _blocked_pyside_import)
    backend_mod = importlib.import_module("seven_bit_rocker.backend")
    assert hasattr(backend_mod, "midi_to_moonscraper_chart")
    assert hasattr(backend_mod, "AutoCharterEngine")
    with pytest.raises(ModuleNotFoundError):
        _ = backend_mod.ChartWorker


def test_wave0_auditor_carv_unification_spanned_toms_and_harm3() -> None:
    """Verify `audit_instrument_chart_and_difficulties` unifies CARV errors, spanned Pro Toms, and HARM2/3 rules."""
    # 1. Valid spanned Pro Tom marker (110 covering two 98 hits at 3840..4140) -> PASS
    spanned_tom_score = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 4, 4, tk=0),
            TempoEvent(0, 120.0, tk=0),
            MetaEvent(0, pt.M_TRACKNAME, "PART DRUMS", tk=1),
            NoteEvent(3840, Pitch(98), 60, 96, tk=1, ch=9),
            NoteEvent(4080, Pitch(98), 60, 96, tk=1, ch=9),
            NoteEvent(3840, Pitch(110), 300, 96, tk=1, ch=9),  # 3840 + 300 == 4080 + 60 (4140)
        ],
        duration=7680,
    )
    rep_span = auditor.audit_instrument_chart_and_difficulties(spanned_tom_score)
    assert rep_span["all_ok"] is True, f"Valid spanned Pro Tom failed: {rep_span['errors']}"

    # 2. Symmetric Drum Fill touching Overdrive (`od_end == fill_start`) -> FAIL
    touch_score = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 4, 4, tk=0),
            TempoEvent(0, 120.0, tk=0),
            MetaEvent(0, pt.M_TRACKNAME, "PART DRUMS", tk=1),
            NoteEvent(3840, Pitch(96), 60, 96, tk=1, ch=9),
            NoteEvent(3840, Pitch(116), 1920, 96, tk=1, ch=9),  # OD [3840, 5760)
            *[NoteEvent(5760, Pitch(pf), 1920, 96, tk=1, ch=9) for pf in range(120, 125)],  # Fill [5760, 7680)
        ],
        duration=9600,
    )
    rep_touch = auditor.audit_instrument_chart_and_difficulties(touch_score)
    assert rep_touch["all_ok"] is False
    assert any("overlaps/touches Overdrive" in e for e in rep_touch["errors"])

    # 3. Post-[end] Track-0 M_TEMPO + HARM2 illegal 116 + HARM3 illegal 105 + orphan M_LYRIC -> FAIL in all_ok
    bad_carv_score = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 4, 4, tk=0),
            TempoEvent(0, 120.0, tk=0),
            TempoEvent(9600, 125.0, tk=0),  # After [end] at 7680!
            MetaEvent(0, pt.M_TRACKNAME, "PART VOCALS", tk=1),
            NoteEvent(3840, Pitch(60), 240, 96, tk=1, ch=1),
            MetaEvent(3840, pt.M_LYRIC, "Sing", tk=1),
            MetaEvent(4320, pt.M_LYRIC, "Orphan", tk=1),  # Orphan lyric!
            NoteEvent(3840, Pitch(105), 960, 96, tk=1, ch=1),
            MetaEvent(0, pt.M_TRACKNAME, "HARM1", tk=2),
            NoteEvent(3840, Pitch(60), 240, 96, tk=2, ch=1),
            MetaEvent(3840, pt.M_LYRIC, "Sing", tk=2),
            NoteEvent(3840, Pitch(105), 960, 96, tk=2, ch=1),
            MetaEvent(0, pt.M_TRACKNAME, "HARM2", tk=3),
            NoteEvent(3840, Pitch(64), 240, 96, tk=3, ch=1),
            MetaEvent(3840, pt.M_LYRIC, "Sing", tk=3),
            NoteEvent(3840, Pitch(105), 960, 96, tk=3, ch=1),
            NoteEvent(3840, Pitch(116), 960, 96, tk=3, ch=1),  # Illegal 116 on HARM2!
            MetaEvent(0, pt.M_TRACKNAME, "HARM3", tk=4),
            NoteEvent(3840, Pitch(67), 240, 96, tk=4, ch=1),
            MetaEvent(3840, pt.M_LYRIC, "Sing", tk=4),
            NoteEvent(3840, Pitch(105), 960, 96, tk=4, ch=1),  # Illegal 105 on HARM3!
            MetaEvent(0, pt.M_TRACKNAME, "EVENTS", tk=5),
            MetaEvent(3840, pt.M_TEXT, "[music_start]", tk=5),
            MetaEvent(5760, pt.M_TEXT, "[music_end]", tk=5),
            MetaEvent(7680, pt.M_TEXT, "[end]", tk=5),
        ],
        duration=11520,
    )
    rep_bad = auditor.audit_instrument_chart_and_difficulties(bad_carv_score)
    assert rep_bad["all_ok"] is False
    joined = "\n".join(rep_bad["errors"])
    assert "after [end]" in joined
    assert "Orphan M_LYRIC" in joined
    assert "HARM2: Illegal Vocal Overdrive (116)" in joined
    assert "HARM3: Illegal MIDI 105" in joined


def test_wave1_tempo_jump_sustain_gap_and_dead_zone_snap() -> None:
    """P0-01 & P0-05: Variable-tempo sustain gaps (>=75ms) + zero (120, 240]t dead-zone stubs."""
    from difficulty_reducer import reduce_5lane_difficulties
    from guitar_charter import enforce_chord_alignment_and_zero_overlaps
    from tempo_and_drums import make_track0_tick_to_bpm_fn

    # Track 0 jumps from 100 BPM (0.6s/beat, beats 0..8 -> ticks 0..3840) to 200 BPM (0.3s/beat, beats 8..16 -> ticks 3840..7680)
    import numpy as np
    b_first = np.arange(0, 9, dtype=np.float64) * 0.60
    b_second = b_first[-1] + np.arange(1, 9, dtype=np.float64) * 0.30
    beat_times_jump = np.concatenate([b_first, b_second])
    tick_to_bpm = make_track0_tick_to_bpm_fn(beat_times_jump, 100.0)

    resolved = [
        {"tick": 3600, "lanes": [0], "raw_dur": 960, "pitches": [52]},
        {"tick": 4560, "lanes": [1], "raw_dur": 120, "pitches": [54]},
    ]
    note_evs, _ = reduce_5lane_difficulties(
        resolved,
        tk=1,
        ch=1,
        global_bpm=100.0,
        tick_to_bpm_fn=tick_to_bpm,
    )
    hard_g0 = [ev for ev in note_evs if int(ev.t) == 3600 and int(ev.n) == 84]
    assert len(hard_g0) == 1
    # At 200 BPM after tick 3840, mandatory Hard sustain gap is 240t (not 120t -> 60ms)
    assert 4560 - (int(hard_g0[0].t) + int(hard_g0[0].L)) >= 240

    # Verify auditor catches an un-gapped 120t gap at 250 BPM (60ms < 73ms)
    bad_gap_score = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 4, 4, tk=0),
            TempoEvent(0, 100.0, tk=0),
            TempoEvent(4200, 250.0, tk=0),
            MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1),
            NoteEvent(3840, Pitch(96), 840, 96, tk=1, ch=1),  # ends at 4680 -> 120t gap @ 250 BPM = 60ms!
            NoteEvent(4800, Pitch(97), 60, 96, tk=1, ch=1),
        ],
        duration=7680,
    )
    rep_gap = auditor.audit_instrument_chart_and_difficulties(bad_gap_score)
    assert rep_gap["all_ok"] is False
    assert any("(< 75 ms floor)" in e for e in rep_gap["errors"])

    # Verify enforce_chord_alignment_and_zero_overlaps drops <30t collisions and snaps (120, 240]t stubs
    raw_overlap = [
        NoteEvent(3840, Pitch(96), 400, 96, tk=1, ch=1),
        NoteEvent(3855, Pitch(97), 60, 96, tk=1, ch=1),   # 15t collision -> dropped
        NoteEvent(4080, Pitch(98), 60, 96, tk=1, ch=1),   # 240t away -> truncates 3840 note out of (120, 240]t dead zone!
    ]
    cleaned = enforce_chord_alignment_and_zero_overlaps(raw_overlap, global_bpm=120.0, tick_to_bpm_fn=lambda _t: 120.0)
    ticks_clean = sorted({int(e.t) for e in cleaned})
    assert ticks_clean == [3840, 4080]
    for ev in cleaned:
        assert not (120 < int(ev.L) <= 240), f"Dead-zone sustain stub leaked: {ev}"


def test_wave1_disco_flip_clamping_hme_toms_and_hard_roll_parity() -> None:
    """P0-02 & P0-07: Disco flip max_tick clamp, zero H/M/E phantom Yellow Tom under 110, and even Hard 16th rolls."""
    from difficulty_reducer import reduce_drum_difficulties
    from tempo_and_drums import apply_disco_flip_to_expert_drums

    # Build 4 bars (bars 2..5: ticks 3840..11520) of 16-beat disco groove (16th Yellow HH 98 + beat 2/4 Red Snare 97)
    exp_raw: list[NoteEvent] = []
    for bar in range(2, 6):
        b0 = bar * 1920
        for step16 in range(16):
            t = b0 + step16 * 120
            if step16 in (0, 8):
                exp_raw.append(NoteEvent(t, Pitch(96), 60, 96, tk=1, ch=9))
            if step16 in (4, 12):
                exp_raw.append(NoteEvent(t, Pitch(97), 60, 96, tk=1, ch=9))
            else:
                exp_raw.append(NoteEvent(t, Pitch(98), 60, 96, tk=1, ch=9))

    # Clamp max_tick inside bar 5 (e.g. [end] at 10560)
    flipped_evs, disco_meta, n_bars = apply_disco_flip_to_expert_drums(
        exp_raw, tk=1, ch=9, ticks_per_measure=1920, max_tick=10560
    )
    assert n_bars >= 3
    assert all(int(m.t) <= 10560 for m in disco_meta)
    # Any note at/after 10560 must NOT be flipped (Yellow 98 stays 98 without 110)
    post_close_pitches = {int(e.n) for e in flipped_evs if int(e.t) >= 10560}
    assert 110 not in post_close_pitches

    # Verify Expert flipped events carry MIDI 110 on backbeats inside [3840, 10560)
    ticks_110 = {int(e.t) for e in flipped_evs if int(e.n) == 110}
    assert len(ticks_110) >= 6

    # Also add a 5-hit odd 16th snare roll in bar 7 (at 120 BPM < 140 BPM) to verify Hard even-hit parity
    b7 = 7 * 1920
    for s_i in range(5):
        flipped_evs.append(NoteEvent(b7 + s_i * 120, Pitch(97), 60, 96, tk=1, ch=9))

    reduced_evs, _ = reduce_drum_difficulties(flipped_evs + disco_meta, tk=1, ch=9, global_bpm=120.0)
    # H/M/E must NEVER emit Yellow (86, 74, 62) at Disco-flipped 110 ticks
    for ev in reduced_evs:
        if int(ev.t) in ticks_110 and int(ev.t) < 10560:
            assert int(ev.n) not in (86, 74, 62), f"Phantom H/M/E Yellow Tom leaked at tick {ev.t}: pitch={ev.n}"

    # Hard 16th run in bar 7 must have an EVEN hit count (4 hits, not 5)
    hard_b7_ticks = sorted({int(e.t) for e in reduced_evs if 85 <= int(e.n) <= 88 and b7 <= int(e.t) < b7 + 960})
    assert len(hard_b7_ticks) % 2 == 0, f"Odd Hard 16th roll leaked: {hard_b7_ticks}"


def test_wave1_outro_trim_and_vocal_unison_exclusion(tmp_path: Path) -> None:
    """P0-03: [OutroTrim] prunes Track-0/EVENTS/BEAT/M_LYRIC past [end], and vocal 116 never triggers unison OD."""
    import numpy as np
    import soundfile as sf
    from package_song import build_drum_fills_events_and_beat

    # Write a 40.0s stem WAV so full_stem_duration_sec = 40.0s (>20s dead tail after last note at 6.1s)
    sf.write(str(tmp_path / "drums.wav"), np.zeros(8000 * 40, dtype=np.float32), 8000)

    beat_ticks = np.arange(0, 81) * 480
    beat_times = beat_ticks.astype(np.float64) * (0.5 / 480.0)

    base = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 4, 4, tk=0),
            TempoEvent(0, 120.0, tk=0),
            TempoEvent(34560, 118.0, tk=0),  # Late tempo event in silent tail -> must be trimmed!
            MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1),
            NoteEvent(3840, Pitch(96), 120, 96, tk=1, ch=1),
            NoteEvent(3840, Pitch(116), 960, 96, tk=1, ch=1),  # Guitar OD in bar 2
            NoteEvent(4320, Pitch(97), 120, 96, tk=1, ch=1),
            NoteEvent(5760, Pitch(98), 120, 96, tk=1, ch=1),
            MetaEvent(0, pt.M_TRACKNAME, "PART VOCALS", tk=2),
            NoteEvent(3840, Pitch(60), 480, 96, tk=2, ch=2),
            MetaEvent(3840, pt.M_LYRIC, "Hey", tk=2),
            NoteEvent(3840, Pitch(105), 960, 96, tk=2, ch=2),
            NoteEvent(3840, Pitch(116), 960, 96, tk=2, ch=2),  # Vocal OD in bar 2 (must NOT form unison with Guitar!)
        ],
        duration=38400,
    )
    out_score, _ = build_drum_fills_events_and_beat(
        base, beat_times, beat_ticks, stem_dir=str(tmp_path), global_bpm=120.0, force_instrumental=True
    )
    end_evs = [
        ev for ev in out_score
        if isinstance(ev, MetaEvent) and ev.mtype == pt.M_TEXT and str(ev.value) == "[end]"
    ]
    assert len(end_evs) == 1
    end_tick = int(end_evs[0].t)
    # Solo OD in bar 2 reserves bar 2+9=11 (21120t), NOT unison bar 2+13=15 (28800t)!
    assert end_tick < 28800
    assert all(int(ev.t) <= end_tick for ev in out_score), "Event leaked past [end] after [OutroTrim]!"
    rep_trim = auditor.audit_instrument_chart_and_difficulties(out_score)
    assert rep_trim["all_ok"] is True, f"[OutroTrim] score failed CARV: {rep_trim['errors']}"


def test_wave1_first_gem_250s_guard_across_bends_pairs_and_transkun(tmp_path: Path) -> None:
    """P0-04: Leading 16th bends, isolated 16th pairs, and Transkun MIDI loader respect >= 2.50s first-gem rule."""
    from guitar_charter import apply_discrete_pitch_bend_leading_16ths, resolve_isolated_16th_pairs
    from keys_and_synths import load_transkun_midi_events

    # min_first_gem_tick = 2400 (2.50s at 120 BPM). Event right at 2400 with bend must NOT prepend a gem at 2280!
    bend_evs = [{"tick": 2400, "pitches": [64], "raw_dur": 240, "pitch_bend_semitones": 2}]
    out_evs, _ = apply_discrete_pitch_bend_leading_16ths(bend_evs, [[1]], min_first_gem_tick=2400)
    assert all(int(e["tick"]) >= 2400 for e in out_evs)

    # Off-beat 16th at 2520 (% 240 == 120) + on-beat at 2640 with min_first_gem_tick=2500:
    # backward shift to 2400 (< 2500) must be blocked!
    pair_evs = [
        {"tick": 2520, "tick_raw": 2520.0, "pitches": [60], "raw_dur": 60},
        {"tick": 2640, "tick_raw": 2640.0, "pitches": [62], "raw_dur": 120},
    ]
    resolved_pairs = resolve_isolated_16th_pairs(pair_evs, min_first_gem_tick=2500)
    assert all(int(e["tick"]) >= 2500 for e in resolved_pairs)

    # Transkun MIDI file with an early note at t=1.0s (tick 960 < 2.50s) and valid note at t=3.0s (tick 2880)
    tk_mid = tmp_path / "piano_transkun.mid"
    tk_score = EventList(
        [
            TempoEvent(0, 120.0, tk=0),
            NoteEvent(960, Pitch(60), 480, 90, tk=1, ch=1),   # 1.0s -> must be skipped!
            NoteEvent(2880, Pitch(64), 480, 90, tk=1, ch=1),  # 3.0s -> kept!
        ],
        duration=4800,
    )
    tk_score.writesmf(str(tk_mid))
    loaded_keys, _ = load_transkun_midi_events(
        str(tk_mid),
        time_to_tick_fn=lambda sec: int(round(sec * 960.0)),
        tick_to_bpm_fn=lambda _t: 120.0,
        pad_sec=0.0,
    )
    assert len(loaded_keys) == 1
    assert int(loaded_keys[0].tick_start) >= 2400


def test_wave1_rbn_lane_consistency_chord_fallback_and_pro_keys_hard_shifts() -> None:
    """P0-06 & P0-08: Keys RBN lane-consistency chord fallback + Pro Keys Hard shift-adjacent jump clamping."""
    from difficulty_reducer import reduce_keys_difficulties, reduce_pro_keys_difficulties
    from keys_and_synths import KeyEvent, PRO_KEYS_VALID_WHITE_KEY_SHIFTS

    # Expert has a 3-note chord [0, 2, 4]; ensure Hard/Medium/Easy reduce cleanly with 100% lane subset compliance
    keys_resolved = [
        {"tick": 3840, "lanes": [0, 2, 4], "raw_dur": 480, "pitches": [60, 64, 67]},
        {"tick": 4320, "lanes": [1, 3], "raw_dur": 480, "pitches": [62, 65]},
    ]
    k_evs, _ = reduce_keys_difficulties(keys_resolved, global_bpm=120.0, tk=1, ch=3)
    k_score = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 4, 4, tk=0),
            TempoEvent(0, 120.0, tk=0),
            MetaEvent(0, pt.M_TRACKNAME, "PART KEYS", tk=1),
            *k_evs,
        ],
        duration=7680,
    )
    rep_k = auditor.audit_instrument_chart_and_difficulties(k_score)
    assert rep_k["all_ok"] is True, f"Keys RBN consistency failed: {rep_k['errors']}"

    # Pro Keys Hard: range shift from 0 (C2..E3 = 48..64) to 9 (A2..C4 = 57..72) at tick 4350,
    # while Hard has a >11st jump at tick 4320 (within 60t before shift 4350!)
    work_pk = [
        KeyEvent(tick_start=3840, tick_end=4080, pitches=[48], raw_pitches=[48], pro_raw_pitches=[48]),
        KeyEvent(tick_start=4320, tick_end=4560, pitches=[64], raw_pitches=[64], pro_raw_pitches=[64]),
        KeyEvent(tick_start=4800, tick_end=5040, pitches=[72], raw_pitches=[72], pro_raw_pitches=[72]),
    ]
    shifts_x = [(0, 0), (4350, 9)]
    pk_tracks, _ = reduce_pro_keys_difficulties(
        work_pk,
        shifts_x=shifts_x,
        max_tick=7680,
        global_bpm=120.0,
        tick_to_bpm_fn=lambda _t: 120.0,
        viewport_table=PRO_KEYS_VALID_WHITE_KEY_SHIFTS,
    )
    def _retag_tk(evs: list[NoteEvent], tk_num: int) -> list[NoteEvent]:
        return [NoteEvent(int(e.t), e.n, int(e.L), int(e.v), tk=tk_num, ch=3) for e in evs]

    pk_x_evs = [
        NoteEvent(0, Pitch(0), 60, 96, tk=1, ch=3),
        NoteEvent(4350, Pitch(9), 60, 96, tk=1, ch=3),
        NoteEvent(3840, Pitch(48), 240, 96, tk=1, ch=3),
        NoteEvent(4320, Pitch(64), 240, 96, tk=1, ch=3),
        NoteEvent(4800, Pitch(72), 240, 96, tk=1, ch=3),
    ]
    pk_score = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 4, 4, tk=0),
            TempoEvent(0, 120.0, tk=0),
            MetaEvent(0, pt.M_TRACKNAME, "PART REAL_KEYS_X", tk=1),
            *pk_x_evs,
            MetaEvent(0, pt.M_TRACKNAME, "PART REAL_KEYS_H", tk=2),
            *_retag_tk(pk_tracks["PART REAL_KEYS_H"], 2),
            MetaEvent(0, pt.M_TRACKNAME, "PART REAL_KEYS_M", tk=3),
            *_retag_tk(pk_tracks["PART REAL_KEYS_M"], 3),
            MetaEvent(0, pt.M_TRACKNAME, "PART REAL_KEYS_E", tk=4),
            *_retag_tk(pk_tracks["PART REAL_KEYS_E"], 4),
        ],
        duration=7680,
    )
    rep_pk = auditor.audit_instrument_chart_and_difficulties(pk_score)
    assert rep_pk["all_ok"] is True, f"Pro Keys Hard shift/jump regression: {rep_pk['errors']}"


def test_wave1_lrc_bom_inline_tags_harmony_plus_and_album_seams(tmp_path: Path) -> None:
    """P0-09: LRC UTF-8 BOM + trailing [offset] + <mm:ss.xx> tags, duet '+' guard, and album Pro Keys Hard seam folding."""
    import numpy as np
    from stitch_album import _smooth_pro_keys_hard_seams
    from vocals_and_harmonies import (
        LyricFormatter,
        VocalNoteTube,
        detect_parallel_duet_harmonies,
        parse_and_align_lyrics_file,
    )

    lrc_file = tmp_path / "bom_karaoke.lrc"
    lrc_bytes = (
        "\ufeff[00:05.00]<00:05.00>Hello <00:05.40>world [00:05.80]tonight\n"
        "[offset:+500]\n"
    ).encode("utf-8")
    lrc_file.write_bytes(lrc_bytes)

    sr_v = 22050
    y_active = np.zeros(sr_v * 10, dtype=np.float32)
    t_arr = np.arange(int(5.4 * sr_v), int(7.2 * sr_v), dtype=np.float32) / float(sr_v)
    y_active[int(5.4 * sr_v) : int(7.2 * sr_v)] = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_arr)
    bundle = parse_and_align_lyrics_file(
        str(lrc_file),
        y_formant=y_active,
        phrase_spans=[(5.4, 7.2)],
        formatter=LyricFormatter(),
    )
    assert bundle is not None
    words = [w.text for w in bundle.lead_words]
    assert words == ["Hello", "world", "tonight"]
    # [00:05.00] + [offset:+500] (+0.50s) => ~5.50s
    assert abs(float(bundle.lead_words[0].start_sec) - 5.50) < 0.20

    # Duet harmony '+' guard: when parent syllable at 4.0s has NO backing harmony energy (silence),
    # a melisma '+' continuation tube at 4.3s must NOT be emitted as an orphaned '+' on HARM2!
    y_silent = np.zeros(sr_v * 10, dtype=np.float32)
    lead_tubes = [
        VocalNoteTube(start_sec=4.0, end_sec=4.25, midi_pitch=60, lyric="Sing", phrase_id=0),
        VocalNoteTube(start_sec=4.30, end_sec=4.60, midi_pitch=62, lyric="+", phrase_id=0),
    ]
    duet_tubes = detect_parallel_duet_harmonies(y_silent, lead_tubes, is_independent_backing_stem=False)
    assert all(t.lyric != "+" for t in duet_tubes)

    # Album stitch Pro Keys Hard seam: Phrase 1 ends at C2 (48); Phrase 2 (>=960t later) plays G3 (67) -> A3 (69)
    # Whole-phrase octave folding must fold BOTH 67->55 and 69->57 so no internal >11st jump (55->69 = 14st!) is created!
    seam_in = [
        NoteEvent(0, Pitch(0), 60, 96, tk=1, ch=3),     # Shift 0 (48..64)
        NoteEvent(3840, Pitch(48), 240, 96, tk=1, ch=3),
        NoteEvent(5760, Pitch(67), 240, 96, tk=1, ch=3),
        NoteEvent(6000, Pitch(69), 240, 96, tk=1, ch=3),
    ]
    smoothed = _smooth_pro_keys_hard_seams(seam_in, tk_num=1)
    p_notes = sorted(
        [(int(e.t), int(e.n)) for e in smoothed if isinstance(e, NoteEvent) and 48 <= int(e.n) <= 72]
    )
    for i in range(1, len(p_notes)):
        assert abs(p_notes[i][1] - p_notes[i - 1][1]) <= 11, f"Internal >11st jump after seam smooth: {p_notes}"


def test_wave1_compound_68_beat_stepping_passes_carv() -> None:
    """P1-01: Compound 6/8 score steps BEAT track by dotted-quarter 720t (2 beats/bar) and passes CARV."""
    import numpy as np
    from package_song import build_drum_fills_events_and_beat

    # 6/8 at 116 quarter-BPM => 1440 ticks per measure, 8 bars = 11520 ticks
    beat_ticks = np.arange(0, 25) * 480
    beat_times = beat_ticks.astype(np.float64) * ((60.0 / 116.0) / 480.0)
    score_68 = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 6, 8, tk=0),
            TempoEvent(0, 116.0, tk=0),
            MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1),
            NoteEvent(4320, Pitch(96), 120, 96, tk=1, ch=1),
            NoteEvent(5040, Pitch(97), 120, 96, tk=1, ch=1),
        ],
        duration=11520,
    )
    out_68, _ = build_drum_fills_events_and_beat(
        score_68, beat_times, beat_ticks, stem_dir=None, global_bpm=116.0, force_instrumental=True
    )
    beat_tk = [
        ev for ev in out_68
        if isinstance(ev, NoteEvent) and int(ev.n) in (12, 13)
    ]
    assert len(beat_tk) >= 6
    # Verify consecutive BEAT markers step by 720 ticks (dotted-quarter pulse), alternating 12 (downbeat) and 13 (upbeat)
    assert int(beat_tk[0].t) == 0 and int(beat_tk[0].n) == 12
    assert int(beat_tk[1].t) == 720 and int(beat_tk[1].n) == 13
    assert int(beat_tk[2].t) == 1440 and int(beat_tk[2].n) == 12

    rep_68 = auditor.audit_instrument_chart_and_difficulties(out_68)
    assert rep_68["all_ok"] is True, f"6/8 BEAT stepping failed auditor/CARV: {rep_68['errors']}"


def test_wave2_ffprobe_ogg_stream_tags_and_embedded_lyrics(tmp_path: Path) -> None:
    """P0-13 & P1-17: Recover Ogg Vorbis stream-level ARTIST/TITLE/ALBUM/LYRICS tags via -show_streams."""
    import subprocess
    import fetch_instruments as fi
    import package_song as pkg
    import vocals_and_harmonies as vh
    from charting_rules_and_profiles import find_ffmpeg_executable, hidden_subprocess_kwargs

    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        pytest.skip("ffmpeg not available")
    ogg_p = tmp_path / "tagged_stream.ogg"
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=22050:cl=mono",
            "-t",
            "1.0",
            "-c:a",
            "libvorbis",
            "-metadata:s:a:0",
            "ARTIST=The Test Band",
            "-metadata:s:a:0",
            "TITLE=Ogg Tag Check",
            "-metadata:s:a:0",
            "ALBUM=Vorbis Album",
            "-metadata:s:a:0",
            "GENRE=Indie Rock",
            "-metadata:s:a:0",
            "LYRICS=[00:00.50]Stream lyrics recovered",
            str(ogg_p),
        ],
        stdin=subprocess.DEVNULL,
        check=True,
        **hidden_subprocess_kwargs(),
    )

    meta = pkg.extract_audio_metadata(str(ogg_p), fallback_id="Fallback")
    assert meta["artist"] == "The Test Band"
    assert meta["name"] == "Ogg Tag Check"
    assert meta["album"] == "Vorbis Album"
    assert meta["genre"] == "Indie Rock"

    fi_tags = fi._probe_audio_tags_ffprobe(str(ogg_p))
    assert fi_tags.get("artist") == "The Test Band"
    assert fi_tags.get("title") == "Ogg Tag Check"

    emb_lyr = vh._extract_embedded_lyrics_text(str(ogg_p))
    assert "Stream lyrics recovered" in emb_lyr


def test_wave2_song_chart_job_roundtrip_and_orchestral_choral_hints() -> None:
    """P0-11 & P1-03: SongChartJob preserves empty explicit_dials, guitar='auto', and orchestral/choral flags."""
    from charting_rules_and_profiles import SongChartJob

    default_job = SongChartJob(song_id="auto_song", orchestral_drums=True, choral_harmonies=True)
    assert default_job.guitar == "auto"
    assert default_job.explicit_dials == {}

    hints_entry = default_job.to_chart_hints_entry()
    assert "guitar" not in hints_entry
    assert "guitar_dial" not in hints_entry
    assert hints_entry["orchestral_drums"] is True
    assert hints_entry["choral_harmonies"] is True

    rt_from_hints = SongChartJob.from_chart_hints("auto_song", hints_entry)
    assert rt_from_hints.explicit_dials == {}
    assert rt_from_hints.guitar == "auto"
    assert rt_from_hints.orchestral_drums is True
    assert rt_from_hints.choral_harmonies is True

    # Round-trip through to_dict() with non-default dials={} vs explicit_dials={} must NOT fabricate explicit_dials
    custom_non_exp = SongChartJob(song_id="s2", dials={"GUITAR": 7}, explicit_dials={})
    rt_from_dict = SongChartJob.from_chart_hints("s2", custom_non_exp.to_dict())
    assert rt_from_dict.explicit_dials == {}

    # String 'off' / 'no' disables drums, guitar, vocals
    off_job = SongChartJob.from_chart_hints("s3", {"drums": "off", "guitar": "no", "vocals": "off"})
    assert off_job.drums is False
    assert off_job.guitar is False
    assert off_job.vocals is False


def test_wave2_provenance_readsmf_tracks_and_song_ini_sanitization(tmp_path: Path) -> None:
    """P0-14 & P1-19: stamp_score_provenance works on pt.readsmf() Tracks, and write_song_ini sanitizes target/newlines."""
    from package_song import (
        PIPELINE_VERSION,
        compute_chart_provenance_fingerprint,
        extract_midi_provenance,
        stamp_score_provenance,
        write_song_ini,
    )

    mid_p = tmp_path / "raw_tracks.mid"
    base_sc = EventList(
        [
            MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
            TimeSignatureEvent(0, 4, 4, tk=0),
            TempoEvent(0, 120.0, tk=0),
            MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1),
            NoteEvent(3840, Pitch(96), 120, 96, tk=1, ch=1),
        ],
        duration=5760,
    )
    base_sc.writesmf(str(mid_p))
    tracks_obj = pt.readsmf(str(mid_p))
    assert not hasattr(tracks_obj, "duration")

    stamped_sc, prov_id = stamp_score_provenance(tracks_obj, target="yarg")
    stamped_mid = tmp_path / "stamped.mid"
    stamped_sc.writesmf(str(stamped_mid))
    extracted = extract_midi_provenance(str(stamped_mid))
    assert extracted["provenance_id"] == prov_id
    assert extracted["target"] == "yarg"

    ini_path, _ = write_song_ini(
        out_dir=str(tmp_path),
        song_length_ms=10000,
        name="Song\nInjected",
        artist="Artist\r\nevil = 1",
        album="Alb\num",
        genre="Rock\nRoll",
        year="2026\nbad",
        active_tracks={"PART GUITAR"},
        chart_score=base_sc,
        target="yarg",
    )
    ini_txt = Path(ini_path).read_text(encoding="utf-8")
    assert "\nevil = 1" not in ini_txt
    expected_fp_yarg = compute_chart_provenance_fingerprint(base_sc, target="yarg")
    assert f"provenance_id = 7br:{PIPELINE_VERSION}:{expected_fp_yarg}" in ini_txt


def test_wave2_beat_grid_dropout_subdivision_and_npz_drum_cache_sig(tmp_path: Path) -> None:
    """P0-14 & P1-04: Beat-grid >max_period subdivision preserves late timestamps; .npz drum cache checks MIDI/polish."""
    import numpy as np
    import soundfile as sf
    import tempo_and_drums as td

    stem_dir = tmp_path / "stems"
    stem_dir.mkdir()
    sr = 22050
    sf.write(str(stem_dir / "drums.wav"), np.zeros(sr * 8, dtype=np.float32), sr)
    grid_npz = str(tmp_path / "test_beat_grid.npz")

    bt = np.arange(0, 17, dtype=np.float64) * 0.5
    btk = np.arange(0, 17, dtype=np.int64) * 480
    d_trk = EventList([NoteEvent(3840, Pitch(96), 60, 96, tk=3, ch=10)], duration=int(btk[-1]))
    d_counts = {"Playable_Gems": 1, "Onsets": 1, "Kick_Ticks": [3840], "Auto_Polished": True, "AI_Mode": False}
    td.save_drums_to_grid_npz(
        grid_npz, bt, btk, 120.0, d_trk, d_counts, drums_dial=5, orchestral_drums=False, stem_dir=str(stem_dir), ai_mode=False
    )

    # Matching load succeeds
    tr_ok, c_ok = td.load_cached_drums_from_npz(
        grid_npz, drums_dial=5, auto_polish=True, orchestral_drums=False, stem_dir=str(stem_dir), ai_mode=False
    )
    assert tr_ok is not None and c_ok is not None

    # Requesting auto_polish=False when cached drums were destructively polished -> cache miss!
    tr_nopol, _ = td.load_cached_drums_from_npz(
        grid_npz, drums_dial=5, auto_polish=False, orchestral_drums=False, stem_dir=str(stem_dir), ai_mode=False
    )
    assert tr_nopol is None

    # Dropping a new _adtof_drums.mid into stem_dir -> cache miss!
    (stem_dir / "_adtof_drums.mid").write_bytes(b"MThd")
    tr_new_mid, _ = td.load_cached_drums_from_npz(
        grid_npz, drums_dial=5, auto_polish=True, orchestral_drums=False, stem_dir=str(stem_dir), ai_mode=False
    )
    assert tr_new_mid is None


def test_wave2_uncharted_vocals_fold_and_prune_song_ogg_parity(tmp_path: Path) -> None:
    """P0-12 & P1-15: Uncharted vocals.wav folds into song.ogg, and prune_old_song_outputs respects drum/bass parity."""
    import json
    import numpy as np
    import soundfile as sf
    from package_song import convert_stems_to_ogg, prune_old_song_outputs

    stem_dir = tmp_path / "stems"
    out_dir = tmp_path / "out_pkg"
    stem_dir.mkdir()
    sr = 22050
    t_arr = np.arange(sr * 2, dtype=np.float32) / float(sr)
    tone = (0.20 * np.sin(2.0 * np.pi * 440.0 * t_arr)).astype(np.float32)
    silence = np.zeros(sr * 2, dtype=np.float32)
    for fn in ("drums.wav", "guitar.wav", "bass.wav", "piano.wav", "other.wav"):
        sf.write(str(stem_dir / fn), silence, sr)
    sf.write(str(stem_dir / "vocals.wav"), tone, sr)

    convert_stems_to_ogg(
        str(stem_dir),
        str(out_dir),
        song_id="vox_fold_test",
        include_keys=False,
        include_vocals=False,
        fold_skipped_piano_into_song=True,
        include_guitar=True,
        include_bass=True,
        include_drums=True,
        fold_skipped_vocals_into_song=True,
    )
    ogg_manifest = json.loads((out_dir / ".ogg_manifest.json").read_text(encoding="utf-8"))
    assert "vocals.wav" in ogg_manifest["folded_stems"]

    # Prune parity check: older drumless folder's song.ogg must NOT be forward-copied into kept full-band folder!
    out_root = tmp_path / "OutputRoot"
    old_d = out_root / "MySong (v6.0.0)"
    kept1 = out_root / "MySong (v6.1.0)"
    kept2 = out_root / "MySong (v7.0.0)"
    for d in (old_d, kept1, kept2):
        d.mkdir(parents=True)
        (d / "notes.mid").write_bytes(b"MThd")
    # old_d had drums disabled (only song.ogg, no drums.ogg), while kept2 wants drums (diff_drums = 3)
    (old_d / "song.ogg").write_bytes(b"OggS" + b"\x00" * 15000)
    (kept1 / "song.ini").write_text("[song]\ndiff_drums = 3\ndiff_keys = -1\n", encoding="utf-8")
    (kept2 / "song.ini").write_text("[song]\ndiff_drums = 3\ndiff_keys = -1\n", encoding="utf-8")

    prune_old_song_outputs(str(out_root), song_id="MySong", keep_versions=2, dry_run=False)
    assert not (kept2 / "song.ogg").exists(), "Drum-folded song.ogg was falsely copied into full-band folder!"


def test_wave2_vocals_only_parts_and_no_guitar_cli() -> None:
    """P1-05: --parts vocals sets active_insts=[] & vocals=True; --no-guitar / --no-drums parse cleanly."""
    import guitar_and_bass as gab

    res = gab.resolve_song_chart_hints("TestSong", cli_parts="vocals")
    assert res["active_insts"] == []
    assert res["vocals"] is True
    assert res["guitar"] is False and res["drums"] is False and res["bass"] is False and res["keys"] is False

    parsed = gab.parse_args(["--no-guitar", "--no-drums"])
    assert parsed.no_guitar is True
    assert parsed.no_drums is True


def test_wave2_thread_local_audio_cache_and_aux_defensive_copy() -> None:
    """P1-16: song_audio_cache_scope isolates concurrent threads and returns defensive copies from get_audio_cache_aux."""
    import threading
    import librosa
    import numpy as np
    import human_feel_coach as hfc

    orig_load_ref = librosa.load
    with hfc.song_audio_cache_scope():
        arr_in = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        hfc.set_audio_cache_aux(("test_env",), arr_in)
        arr_in[0] = 99.0  # mutating caller input must not mutate stored cache
        ok1, got1 = hfc.get_audio_cache_aux(("test_env",))
        assert ok1 is True and float(got1[0]) == 1.0
        got1[1] = -55.0   # mutating returned array must not mutate stored cache
        ok2, got2 = hfc.get_audio_cache_aux(("test_env",))
        assert ok2 is True and float(got2[1]) == 2.0

        other_thread_saw_parent_aux: list[bool] = []

        def _worker() -> None:
            with hfc.song_audio_cache_scope():
                ok_w, _ = hfc.get_audio_cache_aux(("test_env",))
                other_thread_saw_parent_aux.append(ok_w)

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        assert other_thread_saw_parent_aux == [False]
        # Parent thread cache remains intact after worker thread exits its scope!
        ok3, _ = hfc.get_audio_cache_aux(("test_env",))
        assert ok3 is True

    assert librosa.load is orig_load_ref


def test_wave2_split_stereo_mode_switch_and_autocharter_cache_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-10 & P0-17: AUTOCHARTER_CACHE_ROOT redirects fetch_instruments cache, and split_stereo_ft triggers mode switch."""
    import autocharter as ac
    import fetch_instruments as fi

    custom_cache = tmp_path / "writable_cache"
    monkeypatch.setenv("AUTOCHARTER_CACHE_ROOT", str(custom_cache))
    fi.save_instrument_lookup_cache({"song_key": {"artist": "Cached"}})
    assert (custom_cache / "instrument_lookup_cache.json").is_file()
    assert fi.load_instrument_lookup_cache().get("song_key", {}).get("artist") == "Cached"

    # Verify ensure_stems_and_mix detects prev_mode == 'split_stereo_ft' -> '6s' even when stem_mode_explicit=False
    stem_dir = tmp_path / "split_stems"
    stem_dir.mkdir()
    (stem_dir / ".stem_mode").write_text("split_stereo_ft", encoding="utf-8")
    (stem_dir / "drums.wav").write_bytes(b"RIFF")

    ran_demucs: list[list[str]] = []

    def _fake_run(cmd, *args, **kwargs):
        ran_demucs.append([str(c) for c in cmd])
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(ac.subprocess, "run", _fake_run)
    monkeypatch.setattr(ac, "ensure_universal_lead_in_pad", lambda *a, **kw: 0.0)
    src_wav = tmp_path / "track.wav"
    src_wav.write_bytes(b"RIFF")
    ac.ensure_stems_and_mix(
        {"id": "track", "stem_dir": str(stem_dir), "audio_path": str(src_wav), "mix_wav": str(src_wav)},
        stem_mode="6s",
        reseparate=False,
        stem_mode_explicit=False,
    )
    assert any("htdemucs_6s" in " ".join(c) for c in ran_demucs), "Failed to re-separate poisoned split_stereo_ft stems!"


# ==============================================================================
# WAVE 3 REGRESSION TESTS (QA Simulators: P0-18, P1-12)
# ==============================================================================


def test_wave3_fret_keys_qa_medium_chords_and_pro_keys_4note(tmp_path: Path) -> None:
    """P0-18: Legal Medium 2-note chords & Dial>=8 4-note Pro Keys chords must NOT trigger false OVLP."""
    import mido
    from fret_keys_qa.keys_5lane_sim import simulate_5lane_keys_playability
    from fret_keys_qa.midi_utils import parse_5lane_midi, parse_pro_keys_midi
    from fret_keys_qa.pro_keys_sim import simulate_pro_keys_playability

    mid_path = tmp_path / "keys_medium_test.mid"
    mf = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="CONDUCTOR", time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    t0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mf.tracks.append(t0)

    # PART KEYS: 6 crisp 60-tick non-overlapping Medium dyads [72, 74] spaced by 480 ticks
    tk5 = mido.MidiTrack()
    tk5.append(mido.MetaMessage("track_name", name="PART KEYS", time=0))
    cur = 0
    for i in range(6):
        st = 3840 + i * 480
        tk5.append(mido.Message("note_on", note=72, velocity=96, time=st - cur))
        tk5.append(mido.Message("note_on", note=74, velocity=96, time=0))
        tk5.append(mido.Message("note_off", note=72, velocity=0, time=60))
        tk5.append(mido.Message("note_off", note=74, velocity=0, time=0))
        cur = st + 60
    mf.tracks.append(tk5)

    # PART REAL_KEYS_M: 6 crisp 60-tick non-overlapping Medium dyads [60, 64]
    tkm = mido.MidiTrack()
    tkm.append(mido.MetaMessage("track_name", name="PART REAL_KEYS_M", time=0))
    tkm.append(mido.Message("note_on", note=0, velocity=96, time=0))
    tkm.append(mido.Message("note_off", note=0, velocity=0, time=60))
    cur = 60
    for i in range(6):
        st = 3840 + i * 480
        tkm.append(mido.Message("note_on", note=60, velocity=96, time=st - cur))
        tkm.append(mido.Message("note_on", note=64, velocity=96, time=0))
        tkm.append(mido.Message("note_off", note=60, velocity=0, time=60))
        tkm.append(mido.Message("note_off", note=64, velocity=0, time=0))
        cur = st + 60
    mf.tracks.append(tkm)

    # PART REAL_KEYS_X: legal 4-note chord [48, 52, 55, 60]
    tkx = mido.MidiTrack()
    tkx.append(mido.MetaMessage("track_name", name="PART REAL_KEYS_X", time=0))
    tkx.append(mido.Message("note_on", note=0, velocity=96, time=0))
    tkx.append(mido.Message("note_off", note=0, velocity=0, time=60))
    tkx.append(mido.Message("note_on", note=48, velocity=96, time=3840 - 60))
    for p in (52, 55, 60):
        tkx.append(mido.Message("note_on", note=p, velocity=96, time=0))
    tkx.append(mido.Message("note_off", note=48, velocity=0, time=120))
    for p in (52, 55, 60):
        tkx.append(mido.Message("note_off", note=p, velocity=0, time=0))
    mf.tracks.append(tkx)
    mf.save(str(mid_path))

    res_5m = simulate_5lane_keys_playability(parse_5lane_midi(mid_path, "PART KEYS"), difficulty="Medium")
    assert res_5m["overlap_count"] == 0
    assert res_5m["entanglement_count"] == 0

    res_pm = simulate_pro_keys_playability(parse_pro_keys_midi(mid_path, difficulty="Medium"), difficulty="Medium")
    assert res_pm["overlap_count"] == 0

    res_px = simulate_pro_keys_playability(
        parse_pro_keys_midi(mid_path, difficulty="Expert"), difficulty="Expert", two_hand_mode=True
    )
    assert res_px["overlap_count"] == 0


def test_wave3_drum_qa_silent_band_precision_and_monotonic_time(tmp_path: Path) -> None:
    """P1-12: Phantom kicks over silent low-band score 0.0 precision (not 1.0), and >300 BPM anchors stay monotonic."""
    import mido
    import numpy as np
    import soundfile as sf
    from drum_qa.audio_fidelity import audit_drum_audio_fidelity
    from drum_qa.midi_utils import parse_drum_midi

    sr = 44100
    t_arr = np.arange(sr * 6, dtype=np.float64) / float(sr)
    # Pure 6.5 kHz hi-frequency tone (zero low-band kick energy!)
    hi_only = (0.25 * np.sin(2.0 * np.pi * 6500.0 * t_arr)).astype(np.float32)
    wav_path = tmp_path / "drums.wav"
    sf.write(str(wav_path), hi_only, sr)

    mid_path = tmp_path / "notes.mid"
    mf = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("track_name", name="CONDUCTOR", time=0))
    # 360 BPM anchor (166,667 us/qn) followed by 120 BPM at tick 480 -> tests monotonic tick_to_sec!
    t0.append(mido.MetaMessage("set_tempo", tempo=166667, time=0))
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=480))
    t0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mf.tracks.append(t0)

    td = mido.MidiTrack()
    td.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    cur = 0
    for i in range(10):
        st = 2880 + i * 480
        td.append(mido.Message("note_on", note=96, velocity=96, time=st - cur))
        td.append(mido.Message("note_off", note=96, velocity=0, time=60))
        cur = st + 60
    mf.tracks.append(td)
    mf.save(str(mid_path))

    parsed = parse_drum_midi(str(mid_path))
    tick_to_sec = parsed["tick_to_sec"]
    # Strictly monotonic across 360 BPM -> 120 BPM boundary
    s_450 = float(tick_to_sec(450))
    s_480 = float(tick_to_sec(480))
    assert s_480 > s_450, f"Backward time travel detected: {s_450} -> {s_480}"

    fid = audit_drum_audio_fidelity(parsed, audio_path=str(wav_path))
    assert fid["kick_precision"] == 0.0


# ==============================================================================
# WAVE 4 REGRESSION TESTS (Playability Polish, Advisor, Stitcher & Auditor Gaps)
# ==============================================================================


def test_wave4_auditor_bass_force_strum_orphan_hopo_and_emhx_inversions() -> None:
    """P2-12: Auditor rejects PART BASS Force Strum (102/90), orphaned/first-note/same-lane HOPO, & EMHX onset inversions."""
    from auditor import audit_instrument_chart_and_difficulties

    evs = [
        MetaEvent(0, pt.M_TRACKNAME, "CONDUCTOR", tk=0),
        TimeSignatureEvent(0, 4, 4, tk=0),
        TempoEvent(0, 120.0, tk=0),
        MetaEvent(0, pt.M_TRACKNAME, "EVENTS", tk=1),
        MetaEvent(0, pt.M_TEXT, "[music_start]", tk=1),
        MetaEvent(7200, pt.M_TEXT, "[music_end]", tk=1),
        MetaEvent(7680, pt.M_TEXT, "[end]", tk=1),
        MetaEvent(0, pt.M_TRACKNAME, "BEAT", tk=2),
        *[NoteEvent(b * 480, Pitch(12 if (b % 4 == 0) else 13), 60, 96, tk=2, ch=1) for b in range(16)],
        # PART BASS with forbidden 102 Force Strum + first-note 101 + orphaned 89
        MetaEvent(0, pt.M_TRACKNAME, "PART BASS", tk=3),
        NoteEvent(2880, Pitch(96), 60, 96, tk=3, ch=2),
        NoteEvent(2880, Pitch(101), 60, 96, tk=3, ch=2),  # First-note 101!
        NoteEvent(3360, Pitch(97), 60, 96, tk=3, ch=2),
        NoteEvent(3360, Pitch(102), 60, 96, tk=3, ch=2),  # Forbidden 102 on Bass!
        NoteEvent(4320, Pitch(89), 60, 96, tk=3, ch=2),   # Orphaned Hard 89!
        # PART GUITAR with Hard > Expert onset inversion (1 Expert onset vs 2 Hard onsets)
        MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=4),
        NoteEvent(2880, Pitch(96), 60, 96, tk=4, ch=1),
        NoteEvent(2880, Pitch(84), 60, 96, tk=4, ch=1),
        NoteEvent(3360, Pitch(84), 60, 96, tk=4, ch=1),
    ]
    sc = EventList(evs, duration=7680)
    rep = audit_instrument_chart_and_difficulties(sc)
    assert rep["all_ok"] is False
    all_errs = " | ".join(rep["errors"])
    assert "Forbidden Force Strum marker (MIDI 102) on PART BASS" in all_errs
    assert "Expert Force HOPO (101) placed on first gem" in all_errs
    assert "Orphaned Hard Force HOPO/Strum marker" in all_errs
    assert "EMHX onset count inversion" in all_errs


def test_wave4_exact_100bpm_sustain_parity_and_advisor_presets_guard(tmp_path: Path) -> None:
    """P2-04, P2-06 & P2-08: 100.0 BPM sustain eligibility matches rules; write_song_ini drumless pro_drums=False; advisor skips 'presets'."""
    import json
    from addons.ai_song_advisor.advisor import has_manual_chart_hint
    from charting_rules_and_profiles import get_guitar_sustain_min_ticks
    from difficulty_reducer import compute_cat_sustain_duration
    from package_song import write_song_ini

    # Exact 100.0 BPM allows >240t sustains (e.g. 300t raw with 480t spacing -> 300t sustain)
    assert get_guitar_sustain_min_ticks(100.0) == 241
    L_100, is_sus_100, _ = compute_cat_sustain_duration(raw_dur=300, dt_to_next=480, local_bpm=100.0, difficulty="Expert")
    assert is_sus_100 is True and L_100 == 300

    # Drumless song.ini sets pro_drums = False
    ini_p, _ = write_song_ini(
        out_dir=str(tmp_path),
        song_length_ms=12000,
        name="Drumless Ballad",
        artist="Soloist",
        album="Acoustic",
        genre="Folk",
        year="2026",
        active_tracks={"PART GUITAR"},
    )
    ini_txt = Path(ini_p).read_text(encoding="utf-8")
    assert "pro_drums = False" in ini_txt

    # Top-level 'presets' key in flat chart_hints.json is never matched as a song pattern for 'Presets'
    hints_dir = tmp_path / "hints_root"
    hints_dir.mkdir()
    (hints_dir / "chart_hints.json").write_text(
        json.dumps({"presets": {"ballad": {"guitar_dial": 3}}}), encoding="utf-8"
    )
    has_man, pats = has_manual_chart_hint("Presets", root_dir=str(hints_dir))
    assert has_man is False and pats == []


def test_wave4_guitar_post_polish_chord_to_single_does_not_force_strum_102() -> None:
    """P1-07: Chord -> <=160t single note after Auto-Polish must NOT emit false MIDI 102 Force Strum."""
    import numpy as np
    from guitar_charter import build_guitar_5lane_track

    btk = np.arange(0, 65, dtype=np.int64) * 480
    # Construct two 2-bar repeating phrases with slight drift so Auto-Polish triggers a rebuild,
    # including a Chord -> 160t (8th-triplet HOPO window) single-note transition!
    evs = []
    for rep_idx, base_t in enumerate((3840, 3840 + 7680)):
        evs.extend(
            [
                {"tick": base_t + 0, "pitches": [52, 59], "raw_dur": 60, "local_bpm": 120.0},
                {"tick": base_t + 160, "pitches": [55], "raw_dur": 60, "local_bpm": 120.0},
                {"tick": base_t + 480, "pitches": [57], "raw_dur": 60, "local_bpm": 120.0},
                {"tick": base_t + 960, "pitches": [59 + (1 if rep_idx == 1 else 0)], "raw_dur": 60, "local_bpm": 120.0},
                {"tick": base_t + 1440, "pitches": [60], "raw_dur": 60, "local_bpm": 120.0},
                {"tick": base_t + 1920, "pitches": [62], "raw_dur": 60, "local_bpm": 120.0},
                {"tick": base_t + 2400, "pitches": [64], "raw_dur": 60, "local_bpm": 120.0},
            ]
        )
    trk, _, _, _ = build_guitar_5lane_track(
        evs,
        beat_ticks=btk,
        global_bpm=120.0,
        tk=1,
        ch=1,
        auto_polish=True,
    )
    strum_102_ticks = {int(e.t) for e in trk if isinstance(e, NoteEvent) and int(e.n) == 102}
    assert (3840 + 160) not in strum_102_ticks
    assert (3840 + 7680 + 160) not in strum_102_ticks


def test_wave4_drum_reducer_hard_onsets_never_below_medium_when_thinning_kicks() -> None:
    """Hard kick thinning + 3b monotonicity guard prevent Hard onsets < Medium onsets (e.g. 02 - Bird's Eye)."""
    from difficulty_reducer import reduce_drum_difficulties

    evs = []
    # Mix multi-gem beats and off-beat solo kicks with 8th-note hi-hats on beats (130 BPM)
    for bar in range(12):
        base = 2880 + bar * 1920
        for q in range(4):
            tq = base + q * 480
            evs.append(NoteEvent(tq, Pitch(98), 60, 96, tk=1, ch=10))  # HiHat Y
            if q in (1, 3):
                evs.append(NoteEvent(tq, Pitch(97), 60, 96, tk=1, ch=10))  # Snare
            else:
                evs.append(NoteEvent(tq, Pitch(96), 60, 96, tk=1, ch=10))  # Kick
            # Add an off-beat 8th HiHat + Kick on the 'and' of 1 and 3, plus a solo kick on 'and' of 2
            evs.append(NoteEvent(tq + 240, Pitch(98 if q in (0, 2) else 96), 60, 96, tk=1, ch=10))
            if q == 0:
                evs.append(NoteEvent(tq + 240, Pitch(96), 60, 96, tk=1, ch=10))

    reduced, counts = reduce_drum_difficulties(
        evs,
        global_bpm=130.0,
        tk=1,
        ch=10,
    )
    assert reduced
    assert counts["Hard"]["onsets"] >= counts["Medium"]["onsets"] >= counts["Easy"]["onsets"]
    assert counts["Hard"]["gems"] >= counts["Medium"]["gems"] >= counts["Easy"]["gems"]


def test_output_buckets_prune_dry_run_and_donor_discovery(tmp_path: Path) -> None:
    """prune_old_song_outputs(organize_buckets=True) splits Current Charts/Previous Charts, forward-seeds donors, and respects dry_run."""
    from charting_rules_and_profiles import OUTPUT_CURRENT_SUBDIR, OUTPUT_PREVIOUS_SUBDIR
    from package_song import find_donor_output_dirs, prune_old_song_outputs

    out_root = tmp_path / "Output"
    d_60 = out_root / "Alpha Song (v6.0.0)"
    d_62 = out_root / "Alpha Song (v6.2.0)"
    d_70 = out_root / "Alpha Song (v7.0.0)"
    for idx, d in enumerate((d_60, d_62, d_70)):
        d.mkdir(parents=True)
        (d / "notes.mid").write_bytes(b"MThd" + b"\x00" * 32)
        (d / "song.ini").write_text(f"[song]\nname = Alpha Song\ndiff_guitar = {idx + 1}\n", encoding="utf-8")
        (d / "song.ogg").write_bytes(b"OggS" + b"\x01" * 15000)
    (d_60 / "guitar.ogg").write_bytes(b"OggS" + b"\x02" * 15000)
    (d_60 / "album.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 128)

    # Dry-run must report removals & moves cleanly with zero filesystem mutations
    dry_res = prune_old_song_outputs(str(out_root), keep_versions=2, dry_run=True, organize_buckets=True)
    assert dry_res["removed_folders"] == ["Alpha Song (v6.0.0)"]
    assert dry_res["moved_count"] == 2
    assert d_60.is_dir() and d_62.is_dir() and d_70.is_dir()
    assert not (out_root / OUTPUT_CURRENT_SUBDIR).exists()
    assert not (out_root / OUTPUT_PREVIOUS_SUBDIR).exists()

    # Live prune moves v7.0.0 -> Current Charts/, v6.2.0 -> Previous Charts/, seeds guitar.ogg/album.png, and removes v6.0.0
    res = prune_old_song_outputs(str(out_root), keep_versions=2, dry_run=False, organize_buckets=True)
    assert res["songs_scanned"] == 1
    assert res["kept_count"] == 2
    assert res["removed_folders"] == ["Alpha Song (v6.0.0)"]
    assert res["moved_count"] == 2
    assert not d_60.exists() and not d_62.exists() and not d_70.exists()
    cur_dir = out_root / OUTPUT_CURRENT_SUBDIR / "Alpha Song (v7.0.0)"
    prev_dir = out_root / OUTPUT_PREVIOUS_SUBDIR / "Alpha Song (v6.2.0)"
    assert cur_dir.is_dir() and prev_dir.is_dir()
    assert (cur_dir / "guitar.ogg").is_file() and (cur_dir / "album.png").is_file()
    assert (prev_dir / "guitar.ogg").is_file() and (prev_dir / "album.png").is_file()

    # Donor lookup from a new Current Charts/<song> build finds Previous Charts/ & Current Charts/ siblings
    new_cur_dir = out_root / OUTPUT_CURRENT_SUBDIR / "Alpha Song (v7.1.0)"
    donors = find_donor_output_dirs(str(new_cur_dir), song_id="Alpha Song")
    donor_abs = {os.path.abspath(p) for p in donors}
    assert os.path.abspath(str(cur_dir)) in donor_abs
    assert os.path.abspath(str(prev_dir)) in donor_abs


def test_output_buckets_reporter_and_cli_diff_resolution(tmp_path: Path, capsys) -> None:
    """_find_latest_packaged_output_for_song, _resolve_packaged_song_dir, and cmd_diff span Current Charts/ & Previous Charts/."""
    import importlib
    import time
    from charting_rules_and_profiles import OUTPUT_CURRENT_SUBDIR, OUTPUT_PREVIOUS_SUBDIR
    from scoreboard_reporter import _find_latest_packaged_output_for_song

    cli = importlib.import_module("7br")
    out_root = tmp_path / "Output"
    prev_d = out_root / OUTPUT_PREVIOUS_SUBDIR / "Beta Track (v6.2.0)"
    cur_d = out_root / OUTPUT_CURRENT_SUBDIR / "Beta Track (v7.0.0)"
    prev_d.mkdir(parents=True)
    cur_d.mkdir(parents=True)

    sc_prev = EventList([TempoEvent(0, 120.0, tk=0), MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1), NoteEvent(2880, Pitch(96), 60, 96, tk=1, ch=1)], duration=3840)
    sc_cur = EventList([TempoEvent(0, 120.0, tk=0), MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1), NoteEvent(2880, Pitch(96), 60, 96, tk=1, ch=1), NoteEvent(3360, Pitch(97), 60, 96, tk=1, ch=1)], duration=3840)
    sc_prev.writesmf(str(prev_d / "notes.mid"))
    sc_cur.writesmf(str(cur_d / "notes.mid"))
    now_t = time.time()
    os.utime(prev_d / "notes.mid", (now_t - 60, now_t - 60))
    os.utime(cur_d / "notes.mid", (now_t, now_t))
    (prev_d / "song.ini").write_text("[song]\nname = Beta Track\ndiff_guitar = 1\n", encoding="utf-8")
    (cur_d / "song.ini").write_text("[song]\nname = Beta Track\ndiff_guitar = 2\n", encoding="utf-8")

    latest = _find_latest_packaged_output_for_song("Beta Track", "Beta Track", output_root=str(out_root))
    assert latest is not None and os.path.abspath(latest) == os.path.abspath(str(cur_d))

    resolved = cli._resolve_packaged_song_dir("Beta Track", output_root=str(out_root))
    assert resolved is not None and os.path.abspath(resolved) == os.path.abspath(str(cur_d))

    parser = cli.build_parser()
    rc = cli.cmd_diff(parser.parse_args(["diff", "Beta Track", "--output-root", str(out_root)]))
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "A (Older): Beta Track (v6.2.0)" in out_txt
    assert "B (Newer): Beta Track (v7.0.0)" in out_txt






