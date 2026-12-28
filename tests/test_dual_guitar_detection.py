import os
import sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import guitar_charter as gc
import human_feel_coach as hfc


def _synth_plucked_line(
    sr: int,
    dur_sec: float,
    note_specs: list[tuple[float, float, list[float]]],
    amp: float = 0.14,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Synthesize deterministic plucked guitar notes `(start_sec, dur_sec, freqs_hz)` with harmonics."""
    n = int(round(dur_sec * sr))
    y = np.zeros(n, dtype=np.float32)
    for t0, ndur, freqs in note_specs:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round((t0 + ndur) * sr)))
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        env = np.minimum(1.0, t / 0.008) * np.exp(-5.0 * t)
        sig = np.zeros_like(t)
        for f in freqs:
            sig += (
                0.65 * np.sin(2.0 * np.pi * f * t + phase_offset)
                + 0.25 * np.sin(2.0 * np.pi * 2.0 * f * t + 1.7 * phase_offset)
                + 0.10 * np.sin(2.0 * np.pi * 3.0 * f * t + 2.3 * phase_offset)
            )
        sig /= max(1.0, float(len(freqs)))
        y[i0:i1] += (amp * env * sig).astype(np.float32)
    return y


def _make_rhythm_chords(sr: int, dur_sec: float = 24.0, phase_offset: float = 0.0, amp: float = 0.16) -> np.ndarray:
    # Steady 2 Hz quarter-note power chords alternating E3/B3 (165/247 Hz) and G3/D4 (196/294 Hz)
    specs = []
    t = 0.5
    bar = 0
    while t < dur_sec - 0.5:
        freqs = [164.8, 246.9, 329.6] if (bar // 4) % 2 == 0 else [196.0, 293.7, 392.0]
        specs.append((t, 0.45, freqs))
        t += 0.5
        bar += 1
    return _synth_plucked_line(sr, dur_sec, specs, amp=amp, phase_offset=phase_offset)


def _make_lead_melody(sr: int, dur_sec: float = 24.0, amp: float = 0.15) -> np.ndarray:
    # Syncopated higher-register melodic lead line on completely different rhythm & pitches
    lead_freqs = [587.3, 659.3, 784.0, 880.0, 740.0, 659.3, 523.3]
    specs = []
    t = 0.72
    idx = 0
    while t < dur_sec - 0.5:
        step = 0.31 if (idx % 3 != 2) else 0.68
        f = lead_freqs[idx % len(lead_freqs)]
        specs.append((t, min(0.35, step * 0.9), [f]))
        t += step
        idx += 1
    return _synth_plucked_line(sr, dur_sec, specs, amp=amp, phase_offset=0.4)


def test_detect_dual_guitar_presence_rejects_single_mono_fx_and_double_tracked(tmp_path):
    """Single-guitar mono, Haas delay, stereo EQ mic, reverb, one-sided pan, silent, and
    identical double-tracked L/R unison guitars MUST all be rejected."""
    sr = 22050
    dur = 24.0
    rhy = _make_rhythm_chords(sr, dur, phase_offset=0.0, amp=0.18)

    # 1. Mono single guitar (identical L == R)
    p_mono = tmp_path / "mono_guitar.wav"
    sf.write(str(p_mono), np.column_stack([rhy, rhy]), sr, subtype="PCM_16")
    res_mono = gc.detect_dual_guitar_presence(str(p_mono), auto_discover_split_stems=False)
    assert res_mono["has_dual_guitars"] is False
    assert res_mono["source"] == "none"

    # 2. Haas 15ms stereo widener on a single guitar (lr_corr ~ 0, but same onsets & chroma!)
    sh15 = int(round(0.015 * sr))
    rhy_haas = np.concatenate([np.zeros(sh15, dtype=np.float32), rhy[:-sh15]])
    p_haas = tmp_path / "haas_guitar.wav"
    sf.write(str(p_haas), np.column_stack([rhy, rhy_haas]), sr, subtype="PCM_16")
    res_haas = gc.detect_dual_guitar_presence(str(p_haas), auto_discover_split_stems=False)
    assert res_haas["has_dual_guitars"] is False

    # 3. Stereo warm/bright mic EQ pair on a single guitar
    y_warm = gc.bandpass_filter(rhy, sr, 90.0, 1400.0)
    y_bright = gc.bandpass_filter(rhy, sr, 350.0, 4000.0)
    p_eq = tmp_path / "stereo_eq_guitar.wav"
    sf.write(str(p_eq), np.column_stack([y_warm, y_bright]), sr, subtype="PCM_16")
    res_eq = gc.detect_dual_guitar_presence(str(p_eq), auto_discover_split_stems=False)
    assert res_eq["has_dual_guitars"] is False

    # 4. Double-tracked identical unison rhythm guitar (uncorrelated phase takes playing exact same notes!)
    rhy_take2 = _make_rhythm_chords(sr, dur, phase_offset=1.85, amp=0.17)
    p_dt = tmp_path / "double_tracked_unison.wav"
    sf.write(str(p_dt), np.column_stack([rhy, rhy_take2]), sr, subtype="PCM_16")
    res_dt = gc.detect_dual_guitar_presence(str(p_dt), auto_discover_split_stems=False)
    assert res_dt["has_dual_guitars"] is False

    # 5. Single guitar hard-panned left with silent right
    p_one = tmp_path / "one_sided_guitar.wav"
    sf.write(str(p_one), np.column_stack([rhy, np.zeros_like(rhy)]), sr, subtype="PCM_16")
    res_one = gc.detect_dual_guitar_presence(str(p_one), auto_discover_split_stems=False)
    assert res_one["has_dual_guitars"] is False

    # 6. Near-silent guitar stem (piano/synth song)
    p_sil = tmp_path / "silent_guitar.wav"
    sf.write(str(p_sil), np.zeros((int(sr * dur), 2), dtype=np.float32), sr, subtype="PCM_16")
    res_sil = gc.detect_dual_guitar_presence(str(p_sil), auto_discover_split_stems=False)
    assert res_sil["has_dual_guitars"] is False


def test_detect_dual_guitar_presence_accepts_panned_twin_guitars_and_split_stems(tmp_path):
    """Genuine stereo panned twin guitars AND independent lead_guitar/rhythm_guitar split stems
    MUST be detected, while single-guitar silent-rhythm bleed splits MUST be rejected."""
    sr = 22050
    dur = 24.0
    rhy = _make_rhythm_chords(sr, dur, phase_offset=0.0, amp=0.16)
    lead = _make_lead_melody(sr, dur, amp=0.15)

    # 1. Local stereo twin guitars (75% Left rhythm + 75% Right lead)
    yL = 0.85 * rhy + 0.20 * lead
    yR = 0.20 * rhy + 0.85 * lead
    p_twin = tmp_path / "twin_stereo" / "guitar.wav"
    p_twin.parent.mkdir()
    sf.write(str(p_twin), np.column_stack([yL, yR]), sr, subtype="PCM_16")
    res_twin = gc.detect_dual_guitar_presence(str(p_twin))
    assert res_twin["has_dual_guitars"] is True
    assert res_twin["source"] == "stereo_guitar"
    assert res_twin["confidence"] >= 0.35

    # 2. Explicit split stems (e.g., DeFormer e_guitar/ac_guitar or multistem pack) even when `guitar.wav` is mono!
    sp_dir = tmp_path / "split_ok"
    sp_dir.mkdir()
    mono_sum = 0.5 * (rhy + lead)
    sf.write(str(sp_dir / "guitar.wav"), np.column_stack([mono_sum, mono_sum]), sr, subtype="PCM_16")
    sf.write(str(sp_dir / "lead_guitar.wav"), np.column_stack([lead, lead]), sr, subtype="PCM_16")
    sf.write(str(sp_dir / "rhythm_guitar.wav"), np.column_stack([rhy, rhy]), sr, subtype="PCM_16")
    # By default (auto_discover_split_stems=False), stale lead_guitar.wav/rhythm_guitar.wav are NOT auto-discovered
    res_ignored = gc.detect_dual_guitar_presence(str(sp_dir / "guitar.wav"))
    assert res_ignored["has_dual_guitars"] is False
    # When explicit split stem paths are passed, dual guitars are cleanly detected
    res_split = gc.detect_dual_guitar_presence(
        str(sp_dir / "guitar.wav"),
        lead_guitar_wav=str(sp_dir / "lead_guitar.wav"),
        rhythm_guitar_wav=str(sp_dir / "rhythm_guitar.wav"),
    )
    assert res_split["has_dual_guitars"] is True
    assert res_split["source"] == "split_stems"
    assert res_split["metrics"]["split_passed"] is True

    # 3. Single-guitar split where rhythm stem is faint bleed (< 0.004 RMS)
    bleed_dir = tmp_path / "split_bleed"
    bleed_dir.mkdir()
    sf.write(str(bleed_dir / "guitar.wav"), np.column_stack([lead, lead]), sr, subtype="PCM_16")
    sf.write(str(bleed_dir / "lead_guitar.wav"), np.column_stack([lead, lead]), sr, subtype="PCM_16")
    sf.write(str(bleed_dir / "rhythm_guitar.wav"), np.column_stack([0.01 * lead, 0.01 * lead]), sr, subtype="PCM_16")
    res_bleed = gc.detect_dual_guitar_presence(
        str(bleed_dir / "guitar.wav"),
        lead_guitar_wav=str(bleed_dir / "lead_guitar.wav"),
        rhythm_guitar_wav=str(bleed_dir / "rhythm_guitar.wav"),
    )
    assert res_bleed["has_dual_guitars"] is False
    assert res_bleed["metrics"]["split_passed"] is False


def test_detect_dual_guitar_presence_rejects_mono_register_split_and_sparse_solo_trio(tmp_path):
    """Regression tests for explicit split stems:
    1. Single mono arpeggiated/strummed guitar sliced into upper-band and lower-band stems
       with correlated pick attacks MUST be rejected.
    2. Single-guitar 3-piece trio with only a brief solo (<12% simultaneous dual-guitar frames,
       like Rush 'Tom Sawyer') MUST be rejected by the split-stem simultaneous activity gate."""
    sr = 22050
    dur = 24.0
    # 1. Single mono guitar playing full chords (low + high strings struck together -> high oLag)
    mono_full = _make_rhythm_chords(sr, dur, phase_offset=0.0, amp=0.22)
    upper_slice = gc.bandpass_filter(mono_full, sr, 700.0, 4200.0)
    lower_slice = gc.bandpass_filter(mono_full, sr, 90.0, 480.0)
    # Boost both slices to realistic stem RMS (~0.04)
    upper_slice = (upper_slice * (0.040 / max(1e-6, float(np.sqrt(np.mean(upper_slice ** 2)))))).astype(np.float32)
    lower_slice = (lower_slice * (0.045 / max(1e-6, float(np.sqrt(np.mean(lower_slice ** 2)))))).astype(np.float32)

    mono_dir = tmp_path / "mono_register_split"
    mono_dir.mkdir()
    sf.write(str(mono_dir / "guitar.wav"), np.column_stack([mono_full, mono_full]), sr, subtype="PCM_16")
    sf.write(str(mono_dir / "lead_guitar.wav"), np.column_stack([upper_slice, upper_slice]), sr, subtype="PCM_16")
    sf.write(str(mono_dir / "rhythm_guitar.wav"), np.column_stack([lower_slice, lower_slice]), sr, subtype="PCM_16")

    res_mono_slice = gc.detect_dual_guitar_presence(
        str(mono_dir / "guitar.wav"),
        lead_guitar_wav=str(mono_dir / "lead_guitar.wav"),
        rhythm_guitar_wav=str(mono_dir / "rhythm_guitar.wav"),
    )
    assert res_mono_slice["has_dual_guitars"] is False
    assert res_mono_slice["metrics"]["split_passed"] is False

    # 2. Single-guitar trio with a short 1.2s solo out of 24s (both_active_frac ~ 5% < 12%)
    rhy_full = _make_rhythm_chords(sr, dur, phase_offset=0.0, amp=0.16)
    lead_brief = np.zeros_like(rhy_full)
    lead_raw = _make_lead_melody(sr, dur, amp=0.18)
    s0, s1 = int(10.0 * sr), int(11.5 * sr)
    lead_brief[s0:s1] = lead_raw[s0:s1]
    trio_dir = tmp_path / "trio_brief_solo"
    trio_dir.mkdir()
    # Slight stereo chorus on single guitar (lr_corr < 0.85, same rhythm)
    sh10 = int(0.010 * sr)
    rhy_r = np.concatenate([np.zeros(sh10, dtype=np.float32), rhy_full[:-sh10]])
    sf.write(str(trio_dir / "guitar.wav"), np.column_stack([rhy_full + lead_brief, rhy_r + lead_brief]), sr, subtype="PCM_16")
    sf.write(str(trio_dir / "lead_guitar.wav"), np.column_stack([lead_brief, lead_brief]), sr, subtype="PCM_16")
    sf.write(str(trio_dir / "rhythm_guitar.wav"), np.column_stack([rhy_full, rhy_r]), sr, subtype="PCM_16")

    res_trio = gc.detect_dual_guitar_presence(
        str(trio_dir / "guitar.wav"),
        lead_guitar_wav=str(trio_dir / "lead_guitar.wav"),
        rhythm_guitar_wav=str(trio_dir / "rhythm_guitar.wav"),
    )
    assert res_trio["has_dual_guitars"] is False
    assert res_trio["metrics"]["split_passed"] is False
    assert res_trio["metrics"]["both_active_frac"] < 0.12


def test_extract_guitar_ignores_stale_lead_and_rhythm_wav_files(tmp_path, capsys):
    """Regression test: stale `lead_guitar.wav` / `rhythm_guitar.wav` files in `stem_dir`
    must be completely ignored so `PART GUITAR` and `PART RHYTHM` stay cleanly on `guitar.wav`."""
    sr = 22050
    dur = 16.0
    lead = _make_lead_melody(sr, dur, amp=0.22)
    rhy_bleed = (0.004 * lead).astype(np.float32)

    sf.write(str(tmp_path / "guitar.wav"), np.column_stack([lead, lead]), sr, subtype="PCM_16")
    sf.write(str(tmp_path / "lead_guitar.wav"), np.column_stack([lead, lead]), sr, subtype="PCM_16")
    sf.write(str(tmp_path / "rhythm_guitar.wav"), np.column_stack([rhy_bleed, rhy_bleed]), sr, subtype="PCM_16")

    beat_times = np.arange(0.0, dur, 0.5, dtype=np.float64)
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480

    gc.extract_guitar_cqt_notes(
        wav_path=str(tmp_path / "guitar.wav"),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        guitar_voice="rhythm_counter",
        suppress_other_rescue=True,
    )
    out_default = capsys.readouterr().out
    assert "[LeadRhythmSplit]" not in out_default


def test_evaluate_rhythm_guitar_divergence_vetoes_clones_and_sparse_tracks():
    """Post-extraction divergence guard vetoes near-duplicate clones and sparse scraps while
    allowing genuinely distinct rhythm tracks."""
    lead_evs = [
        {"tick": 2880 + i * 240, "pitches": [64 + (i % 5)]}
        for i in range(80)
    ]

    # 1. Near-identical clone (exact same ticks + pitches within <= 1 st)
    clone_evs = [
        {"tick": 2880 + i * 240 + (0 if i % 4 else 15), "pitches": [64 + (i % 5)]}
        for i in range(78)
    ]
    res_clone = gc.evaluate_rhythm_guitar_divergence(lead_evs, clone_evs)
    assert res_clone["is_distinct"] is False
    assert res_clone["onset_match_sym"] >= 0.82
    assert res_clone["pitch_match_rate"] >= 0.80

    # 2. Sparse rhythm scraps (only 5 onsets vs 80 lead)
    res_sparse = gc.evaluate_rhythm_guitar_divergence(lead_evs, lead_evs[:5])
    assert res_sparse["is_distinct"] is False

    # 3. Genuine distinct rhythm guitar (quarter-note low power chords on E2/B2 vs 8th-note high lead)
    distinct_rhy = [
        {"tick": 2880 + i * 480, "pitches": [40, 47] if (i % 4 < 2) else [45, 52]}
        for i in range(40)
    ]
    res_distinct = gc.evaluate_rhythm_guitar_divergence(lead_evs, distinct_rhy)
    assert res_distinct["is_distinct"] is True


def test_charter_notes_md_renders_rhythm_guitar_detection_status(tmp_path):
    """CHARTER_NOTES.md renders both emitted and auto-skipped PART RHYTHM diagnostics cleanly."""
    feel = {
        "status": "ok",
        "analyzed_notes": 200,
        "musical_coverage": 0.90,
        "total_repeating_riffs": 4,
        "human_flow_score": 93.0,
        "strain_score": 97.0,
        "riff_consistency_score": 88.0,
        "human_flow_cell": "93.0% (Riff: 88.0%)",
        "riff_lock_cell": "2 locked / 0 smoothed",
        "friction_points": [],
        "recommendations": [],
    }
    pol_skip = {
        "locked_windows_count": 2,
        "snapped_notes_count": 8,
        "smoothed_notes_count": 0,
        "rhythm_guitar_detection": {
            "requested": True,
            "emitted": False,
            "source": "none",
            "reason": "mono/narrow-stereo guitar (lr_corr=+0.910 >= 0.85)",
        },
    }
    p1 = hfc.write_charter_notes_md(str(tmp_path), "Single Acoustic", pol_skip, feel, {"diff_guitar": 2})
    txt1 = open(p1, "r", encoding="utf-8").read()
    assert "Auto-skipped `PART RHYTHM`" in txt1
    assert "lr_corr=+0.910" in txt1

    sub2 = tmp_path / "twin"
    sub2.mkdir()
    pol_emit = {
        "locked_windows_count": 2,
        "snapped_notes_count": 8,
        "smoothed_notes_count": 0,
        "rhythm_guitar_detection": {
            "requested": True,
            "emitted": True,
            "source": "split_stems",
            "reason": "independent lead/rhythm stems (oLag=0.29, div=90%)",
        },
    }
    p2 = hfc.write_charter_notes_md(str(sub2), "Twin Country", pol_emit, feel, {"diff_guitar": 2, "diff_rhythm": 2})
    txt2 = open(p2, "r", encoding="utf-8").read()
    assert "Emitted `PART RHYTHM`" in txt2
    assert "split_stems" in txt2


def test_7br_benchmark_and_queue_forward_rhythm_and_bass_flags(monkeypatch):
    """Verify `7br.py benchmark` and `7br.py queue` parse and forward `--rhythm-track`
    and `--bass-companion-mode` to `autocharter.py`."""
    import importlib
    import subprocess
    import types

    cli = importlib.import_module("7br")
    parser = cli.build_parser()

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, check=False):
        seen_cmds.append(list(cmd))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_run)

    b_args = parser.parse_args(
        ["benchmark", "--target", "yarg", "--rhythm-track", "--bass-companion-mode", "off"]
    )
    assert cli.cmd_benchmark(b_args) == 0
    assert "--target" in seen_cmds[-1] and "yarg" in seen_cmds[-1]
    assert "--rhythm-track" in seen_cmds[-1]
    assert "--bass-companion-mode" in seen_cmds[-1] and "off" in seen_cmds[-1]

    import autocharter as ac

    monkeypatch.setattr(
        ac,
        "discover_songs",
        lambda **kw: [{"id": "SongA"}, {"id": "SongB"}, {"id": "SongC"}, {"id": "SongD"}],
    )
    q_args = parser.parse_args(
        ["queue", "--wave", "1", "--target", "clonehero", "--rhythm-track", "--bass-companion-mode", "mid_only"]
    )
    assert cli.cmd_queue(q_args) == 0
    assert "--target" in seen_cmds[-1] and "clonehero" in seen_cmds[-1]
    assert "--rhythm-track" in seen_cmds[-1]
    assert "--bass-companion-mode" in seen_cmds[-1] and "mid_only" in seen_cmds[-1]


def test_overdrive_coordinator_includes_rhythm_with_zero_endgame_unison_collisions():
    """Regression test (Fun, Fun, Fun): PART RHYTHM Overdrive (MIDI 116) must be coordinated
    with GUITAR/BASS/DRUMS/KEYS so it never collides with another instrument after unison_cutoff."""
    import pytakt as pt
    import guitar_and_bass as gab

    n_bars = 112
    bar_ticks = 1920
    beat_ticks = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480

    def _mk_trk(tk: int, ch: int, bad_late_od: bool = False) -> pt.EventList:
        evs: list[pt.Event] = []
        for m in range(2, n_bars - 2):
            for b in (0, 1, 2, 3):
                evs.append(pt.NoteEvent(m * bar_ticks + b * 480, pt.Pitch(96 + (b % 4)), 60, 100, tk=tk, ch=ch))
        if bad_late_od:
            evs.append(pt.NoteEvent(101 * bar_ticks, pt.Pitch(116), bar_ticks, 100, tk=tk, ch=ch))
        return pt.EventList(evs, duration=int(beat_ticks[-1]))

    built = {
        "guitar": _mk_trk(1, 1),
        "rhythm": _mk_trk(5, 4, bad_late_od=True),
        "bass": _mk_trk(2, 2),
        "drums": _mk_trk(3, 10),
        "keys": _mk_trk(4, 3, bad_late_od=True),
    }
    out, stats = gab.coordinate_band_overdrive_and_unisons(built, beat_ticks=beat_ticks, ticks_per_measure=bar_ticks)
    assert "rhythm" in stats["counts_by_inst"] and stats["counts_by_inst"]["rhythm"] >= 1

    solo_cutoff = (n_bars - 8) * bar_ticks
    unison_cutoff = (n_bars - 12) * bar_ticks
    by_bar: dict[int, set[str]] = {}
    for ik, trk in out.items():
        for ev in trk:
            if isinstance(ev, pt.NoteEvent) and int(ev.n) == 116:
                assert int(ev.t) < solo_cutoff, f"{ik} violated solo OD cutoff at tick {ev.t}"
                by_bar.setdefault(int(ev.t) // bar_ticks, set()).add(ik)
    for m_idx, iset in by_bar.items():
        if len(iset) >= 2:
            assert m_idx * bar_ticks < unison_cutoff, f"Endgame unison OD collision at bar {m_idx}: {iset}"


