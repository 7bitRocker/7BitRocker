"""
Comprehensive offline unit & integration tests for the Automated Drum Playability QA suite:
  - `drum_qa.midi_utils`
  - `drum_qa.sticking_sim`
  - `drum_qa.audio_fidelity`
  - `drum_qa.highway_strip`
  - `drum_qa.preview_synth`
  - `drum_qa.reference_bench`
  - Closed `auditor.py` structural checks + `human_feel_coach.py` integration + `7br.py` CLI
"""

from __future__ import annotations

import ast
import math
import os
import sys
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import auditor
import human_feel_coach as hfc
from drum_qa import (
    audit_drum_audio_fidelity,
    audit_drum_groove_coherence,
    compare_drums_to_reference,
    discover_drum_gold_standards,
    evaluate_drum_playability,
    is_stfs_con_file,
    parse_drum_midi,
    render_drum_highway_strip,
    simulate_drum_sticking,
    synthesize_drum_preview,
)


def _write_synthetic_drum_midi(
    path: Path,
    events: list[tuple[int, int, int, int]],
    *,
    bpm: float = 120.0,
    texts: list[tuple[int, str]] | None = None,
    lead_in_ticks: int = 3840,
    end_tick: int = 19200,
    include_beat: bool = True,
) -> Path:
    """Write a minimal valid RB3-compliant Format-1 MIDI with Track 0, PART DRUMS, EVENTS, BEAT."""
    mf = mido.MidiFile(ticks_per_beat=480, type=1)
    tempo_us = int(round(60_000_000.0 / float(bpm)))

    # Track 0: CONDUCTOR
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    t0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, clocks_per_click=24, notated_32nd_notes_per_beat=8, time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(t0)

    # Track 1: PART DRUMS
    td = mido.MidiTrack()
    td.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    raw_msgs: list[tuple[int, int, mido.Message]] = []
    for t_ev, pitch, dur, vel in events:
        t_abs = int(t_ev) + int(lead_in_ticks)
        raw_msgs.append((t_abs, 1, mido.Message("note_on", channel=9, note=int(pitch), velocity=int(vel), time=0)))
        raw_msgs.append((t_abs + max(30, int(dur)), 0, mido.Message("note_off", channel=9, note=int(pitch), velocity=0, time=0)))
    for t_tx, txt in (texts or []):
        raw_msgs.append((int(t_tx) + int(lead_in_ticks), 0, mido.MetaMessage("text", text=txt, time=0)))
    raw_msgs.sort(key=lambda x: (x[0], x[1]))
    cur_t = 0
    for t_abs, _prio, msg in raw_msgs:
        msg.time = max(0, t_abs - cur_t)
        cur_t = t_abs
        td.append(msg)
    td.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(td)

    eff_end = max(end_tick, cur_t + 960)
    # Track 2: EVENTS
    te = mido.MidiTrack()
    te.append(mido.MetaMessage("track_name", name="EVENTS", time=0))
    te.append(mido.MetaMessage("text", text="[music_start]", time=min(1920, lead_in_ticks)))
    te.append(mido.MetaMessage("text", text="[music_end]", time=max(0, eff_end - 480 - min(1920, lead_in_ticks))))
    te.append(mido.MetaMessage("text", text="[end]", time=480))
    te.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(te)

    # Track 3: BEAT
    if include_beat:
        tb = mido.MidiTrack()
        tb.append(mido.MetaMessage("track_name", name="BEAT", time=0))
        b_cur = 0
        for bt in range(0, eff_end - 480, 480):
            p_b = 12 if (bt % 1920) == 0 else 13
            tb.append(mido.Message("note_on", channel=0, note=p_b, velocity=96, time=bt - b_cur))
            tb.append(mido.Message("note_off", channel=0, note=p_b, velocity=0, time=60))
            b_cur = bt + 60
        tb.append(mido.MetaMessage("end_of_track", time=0))
        mf.tracks.append(tb)

    mf.save(str(path))
    return path


def _build_clean_rock_events(n_bars: int = 8) -> list[tuple[int, int, int, int]]:
    evs: list[tuple[int, int, int, int]] = []
    for b in range(n_bars):
        bt = b * 1920
        for step in range(8):
            t = bt + step * 240
            evs.append((t, 98, 60, 96))  # Yellow Hi-Hat 8ths
            if step in (0, 4):
                evs.append((t, 96, 60, 100))  # Kick on 1 & 3
            if step in (2, 6):
                evs.append((t, 97, 60, 110))  # Snare on 2 & 4
    return evs


def test_drum_qa_leaf_package_acyclic():
    """Verify `drum_qa` imports zero non-leaf root AutoCharter modules."""
    forbidden = {
        "7br",
        "autocharter",
        "auditor",
        "human_feel_coach",
        "tempo_and_drums",
        "guitar_charter",
        "bass_charter",
        "keys_and_synths",
        "guitar_and_bass",
        "difficulty_reducer",
        "package_song",
        "scoreboard_reporter",
        "stitch_album",
        "fetch_lyrics",
        "fetch_instruments",
        "vocals_and_harmonies",
    }
    dq_dir = ROOT_DIR / "drum_qa"
    for py_f in dq_dir.glob("*.py"):
        tree = ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert al.name.split(".")[0] not in forbidden, f"{py_f.name} imports {al.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_f.name} imports {node.module}"


def test_sticking_sim_clean_vs_crossovers_whips_disco_and_kick_fatigue(tmp_path: Path):
    """Verify sticking solver catches crossovers, cymbal-tom whips, unflipped disco, 1X kick bursts, and awkward fill exits."""
    # 1. Clean 8-bar rock beat -> 0 faults, score >= 95
    clean_mid = _write_synthetic_drum_midi(tmp_path / "clean.mid", _build_clean_rock_events(8), bpm=120.0)
    stk_clean = simulate_drum_sticking(parse_drum_midi(str(clean_mid)))
    assert stk_clean["crossover_count"] == 0
    assert stk_clean["cym_tom_whip_count"] == 0
    assert stk_clean["teleport_count"] == 0
    assert stk_clean["sticking_flow_score"] >= 95.0

    # 2. Forced arm crossover + rapid Hat_Y -> Tom_Y vertical whip + awkward Floor Tom -> Ride exit
    bad_evs = _build_clean_rock_events(4)
    # Bar 2 (offset 1920):
    # - Snare (97) + Floor Tom (100+112) simultaneously followed immediately (120t = 125ms at 120 BPM, or 160 BPM -> 93ms!)
    # - Hat_Y (98) -> Tom_Y (98+110) in 120t while Snare is also struck -> forces WHIP
    # - Fill ending on Tom_G (100+112) at tick 3720 (480t before bar 3 at 3840) -> Ride (99) at 3840 -> EXIT
    bad_evs.extend(
        [
            (2040, 97, 60, 100),
            (2040, 100, 60, 100),
            (2040, 112, 60, 100),  # Floor Tom + Snare
            (2160, 98, 60, 100),
            (2160, 110, 60, 100),  # Tom_Y 120t after Hat_Y at 1920 -> WHIP
            (3600, 99, 60, 100),
            (3600, 111, 60, 100),  # Tom_B
            (3720, 100, 60, 100),
            (3720, 112, 60, 100),  # Tom_G
            (3840, 99, 60, 100),   # Blue Ride on next bar downbeat -> awkward exit!
        ]
    )
    # Remove clean events at those exact ticks to isolate pattern cleanly
    bad_mid = _write_synthetic_drum_midi(tmp_path / "bad_stick.mid", bad_evs, bpm=150.0)
    stk_bad = simulate_drum_sticking(parse_drum_midi(str(bad_mid)))
    assert stk_bad["cym_tom_whip_count"] >= 1 or stk_bad["teleport_count"] >= 1
    assert stk_bad["awkward_fill_exits"] >= 1
    assert stk_bad["sticking_flow_score"] < stk_clean["sticking_flow_score"]

    # 3. Unflipped vs properly [mix 3 drums0d]-wrapped 16th-note Disco beat (2 bars at 130 BPM)
    disco_raw: list[tuple[int, int, int, int]] = []
    disco_flipped: list[tuple[int, int, int, int]] = []
    for b in range(2):
        bt = b * 1920
        for s in range(16):
            t = bt + s * 120
            disco_raw.append((t, 98, 60, 96))     # Unflipped Hat_Y 16ths
            disco_flipped.append((t, 97, 60, 96)) # Flipped Hat -> Red (97)
            if s in (4, 12):
                disco_raw.append((t, 97, 60, 110))
                disco_flipped.append((t, 98, 60, 110))
                disco_flipped.append((t, 110, 60, 110))
            if s in (0, 8):
                disco_raw.append((t, 96, 60, 100))
                disco_flipped.append((t, 96, 60, 100))

    raw_d_mid = _write_synthetic_drum_midi(tmp_path / "disco_unflipped.mid", disco_raw, bpm=130.0)
    stk_raw_d = simulate_drum_sticking(parse_drum_midi(str(raw_d_mid)))
    assert len(stk_raw_d["unflipped_disco_bars"]) >= 2

    flp_d_mid = _write_synthetic_drum_midi(
        tmp_path / "disco_flipped.mid",
        disco_flipped,
        bpm=130.0,
        texts=[(0, "[mix 3 drums0d]"), (3840, "[mix 3 drums0]")],
    )
    stk_flp_d = simulate_drum_sticking(parse_drum_midi(str(flp_d_mid)))
    assert len(stk_flp_d["unflipped_disco_bars"]) == 0
    assert stk_flp_d["sticking_flow_score"] >= 95.0

    # 4. 1X Kick burst fatigue (4 consecutive 16th kicks at 150 BPM -> 100 ms spacing)
    k_evs = _build_clean_rock_events(4)
    for k_t in (1920, 2040, 2160, 2280):
        k_evs.append((k_t, 96, 60, 100))
    k_mid = _write_synthetic_drum_midi(tmp_path / "kick_burst.mid", k_evs, bpm=150.0)
    stk_k = simulate_drum_sticking(parse_drum_midi(str(k_mid)))
    assert stk_k["kick_burst_count"] >= 1
    assert stk_k["foot_fatigue_score"] < 100.0


def test_groove_coherence_and_audio_fidelity(tmp_path: Path):
    """Verify cymbal jitter, crash spam, per-band Kick/Snare/Crash audio fidelity, and Phantom/Missing groove checks."""
    # 1. Cymbal jitter + Crash spam
    spam_evs: list[tuple[int, int, int, int]] = []
    for b in range(6):
        bt = b * 1920
        for s in range(8):
            t = bt + s * 240
            # Alternate Hat_Y and Ride_B rapidly every 8th note -> jitter
            spam_evs.append((t, 98 if (s % 2 == 0) else 99, 60, 96))
            # Spam Crash_G on every beat + offbeat -> rapid crash clusters & spam
            if s % 2 == 0 or s == 1:
                spam_evs.append((t, 100, 60, 100))
            if s in (2, 6):
                spam_evs.append((t, 97, 60, 100))
            if s in (0, 4):
                spam_evs.append((t, 96, 60, 100))
    spam_mid = _write_synthetic_drum_midi(tmp_path / "spam.mid", spam_evs, bpm=140.0)
    grv_spam = audit_drum_groove_coherence(parse_drum_midi(str(spam_mid)))
    assert len(grv_spam["cymbal_jitter_bars"]) >= 4
    assert grv_spam["crash_spam_flagged"] is True
    assert grv_spam["groove_coherence_score"] < 80.0

    # Canonical RB3 Open Hi-Hat on Blue (`Yh-Br-Yh-Yh-Yh-Yh-Br-Yh`) must NOT flag jitter
    open_hat_evs: list[tuple[int, int, int, int]] = []
    for bar in range(4):
        bt = 3840 + bar * 1920
        open_hat_evs.append((bt, 120, 96, 96))
        open_hat_evs.append((bt + 960, 120, 96, 96))
        open_hat_evs.append((bt + 480, 120, 97, 96))
        open_hat_evs.append((bt + 1440, 120, 97, 96))
        for step in range(8):
            note = 99 if step in (1, 6) else 98
            open_hat_evs.append((bt + step * 240, 120, note, 96))
    open_hat_mid = _write_synthetic_drum_midi(tmp_path / "open_hat.mid", open_hat_evs, bpm=120.0)
    grv_open = audit_drum_groove_coherence(parse_drum_midi(str(open_hat_mid)))
    assert grv_open["cymbal_jitter_bars"] == []

    # 2. Audio fidelity verification against synthetic drums.wav
    #    16 bars at 120 BPM (4-bar lead-in = 7680t = 8.0s; total 36.0s):
    #    - b=0..3 (Bars 5..8, 8.0..16.0s): normal Kick + Snare + Crash downbeat -> audio & MIDI both active
    #    - b=4..7 (Bars 9..12, 16.0..24.0s): SILENT drums.wav while MIDI charts dense 16ths -> Drum Phantom Grind!
    #    - b=8..11 (Bars 13..16, 24.0..32.0s): LOUD drums.wav while MIDI has 0 notes -> Missing Drum Groove!
    sr = 22050
    dur_s = 36.0
    n_samp = int(dur_s * sr)
    y = np.zeros(n_samp, dtype=np.float32)
    rng = np.random.default_rng(7)

    def _add_kick(t_s: float) -> None:
        i0 = int(round(t_s * sr))
        tt = np.arange(int(0.12 * sr), dtype=np.float32) / float(sr)
        sig = 0.65 * np.sin(2.0 * np.pi * 65.0 * tt) * np.exp(-tt / 0.045)
        e = min(n_samp, i0 + len(sig))
        if e > i0 >= 0:
            y[i0:e] += sig[: e - i0]

    def _add_snare(t_s: float) -> None:
        i0 = int(round(t_s * sr))
        tt = np.arange(int(0.12 * sr), dtype=np.float32) / float(sr)
        sig = 0.45 * np.sin(2.0 * np.pi * 700.0 * tt) * np.exp(-tt / 0.035) + 0.25 * rng.standard_normal(len(tt)).astype(np.float32) * np.exp(-tt / 0.03)
        e = min(n_samp, i0 + len(sig))
        if e > i0 >= 0:
            y[i0:e] += sig[: e - i0]

    def _add_crash(t_s: float) -> None:
        i0 = int(round(t_s * sr))
        tt = np.arange(int(0.45 * sr), dtype=np.float32) / float(sr)
        sig = 0.45 * np.sin(2.0 * np.pi * 7200.0 * tt) * np.exp(-tt / 0.16)
        e = min(n_samp, i0 + len(sig))
        if e > i0 >= 0:
            y[i0:e] += sig[: e - i0]

    aud_evs: list[tuple[int, int, int, int]] = []
    # Active bars 0..3 relative to 4-bar lead-in 7680 (8.0s -> 16.0s)
    for b in range(4):
        bt = b * 1920
        for s in range(4):
            t_tk = bt + s * 480
            t_sec = 8.0 + float(t_tk) / 960.0
            if s in (0, 2):
                aud_evs.append((t_tk, 96, 60, 100))
                _add_kick(t_sec)
            if s in (1, 3):
                aud_evs.append((t_tk, 97, 60, 100))
                _add_snare(t_sec)
            if b == 0 and s == 0:
                aud_evs.append((t_tk, 100, 60, 100))
                _add_crash(t_sec)
            else:
                aud_evs.append((t_tk, 98, 60, 96))

    # Phantom grind bars 4..7 (16.0s..24.0s): dense MIDI 16ths, 0 audio!
    for b in range(4, 8):
        bt = b * 1920
        for s in range(16):
            aud_evs.append((bt + s * 120, 98, 60, 96))

    # Missing groove bars 8..11 (24.0s..32.0s): loud audio, 0 MIDI notes!
    for b in range(8, 12):
        for s in range(4):
            t_sec = 8.0 + float(b * 1920 + s * 480) / 960.0
            if s in (0, 2):
                _add_kick(t_sec)
            else:
                _add_snare(t_sec)

    # Trailing anchor bar 12 (32.0s) so interior missing-groove check triggers cleanly
    aud_evs.append((12 * 1920, 96, 60, 100))
    _add_kick(8.0 + float(12 * 1920) / 960.0)

    aud_mid = _write_synthetic_drum_midi(tmp_path / "audio_fid.mid", aud_evs, bpm=120.0, lead_in_ticks=7680, end_tick=18 * 1920)
    sf.write(str(tmp_path / "drums.wav"), y, sr)
    aud_rep = audit_drum_audio_fidelity(parse_drum_midi(str(aud_mid)), out_dir=str(tmp_path))
    assert aud_rep["status"] == "ok"
    assert aud_rep["kick_precision"] >= 0.85
    assert aud_rep["snare_precision"] >= 0.85
    assert aud_rep["crash_acoustic_precision"] >= 0.85
    assert len(aud_rep["drum_phantom_grind_bars"]) >= 1
    assert len(aud_rep["drum_missing_groove_bars"]) >= 1


def test_auditor_closed_structural_drum_checks(tmp_path: Path):
    """Verify new hard CARV errors & Hard-difficulty warnings in `auditor.py`."""
    base_evs = _build_clean_rock_events(4)
    # Add Hard, Medium, Easy valid monotonic tracks
    emhx_evs = list(base_evs)
    for t_ev, p, d, v in base_evs:
        if p in (96, 97, 98):
            emhx_evs.append((t_ev, p - 12, d, v))
        if p in (97, 98) and (t_ev % 480) == 0:
            emhx_evs.append((t_ev, p - 24, d, v))
        if p == 96 and (t_ev % 960) == 0:
            emhx_evs.append((t_ev, p - 36, d, v))

    # 1. Orphan Pro Tom 110 without matching gem at tick 120 -> FAIL
    m_orph = _write_synthetic_drum_midi(tmp_path / "orphan_tom.mid", emhx_evs + [(120, 110, 60, 96)])
    r_orph = auditor.audit_instrument_chart_and_difficulties(str(m_orph))
    assert r_orph["all_ok"] is False
    assert any("Orphan Pro Tom marker (110)" in e for e in r_orph["errors"])

    # 2. Pro Tom duration mismatch (Expert 98 is 60t, Pro Tom 110 is 90t) -> FAIL
    m_dur = _write_synthetic_drum_midi(tmp_path / "dur_tom.mid", emhx_evs + [(0, 110, 90, 96)])
    r_dur = auditor.audit_instrument_chart_and_difficulties(str(m_dur))
    assert r_dur["all_ok"] is False
    assert any("duration 90t != Expert gem duration 60t" in e for e in r_dur["errors"])

    # 3. Unclosed [mix 3 drums0d] -> FAIL
    m_mix = _write_synthetic_drum_midi(tmp_path / "bad_mix.mid", emhx_evs, texts=[(0, "[mix 3 drums0d]")])
    r_mix = auditor.audit_instrument_chart_and_difficulties(str(m_mix))
    assert r_mix["all_ok"] is False
    assert any("Unclosed [mix 3 drums0d]" in e for e in r_mix["errors"])

    # 4. Non-monotonic EMHX (Hard has extra onsets > Expert) -> FAIL
    inv_evs = list(emhx_evs) + [(120, 85, 60, 96), (360, 85, 60, 96), (600, 85, 60, 96)]
    # Ensure Expert does not have onsets at 120, 360, 600 -> Hard > Expert? Wait: clean has 8ths (0,240,480...),
    # so add 20 extra Hard ticks to exceed Expert's 32 onsets
    for k in range(20):
        inv_evs.append((120 + k * 240, 85, 60, 96))
    m_inv = _write_synthetic_drum_midi(tmp_path / "inv_emhx.mid", inv_evs)
    r_inv = auditor.audit_instrument_chart_and_difficulties(str(m_inv))
    assert r_inv["all_ok"] is False
    assert any("EMHX onset count inversion" in e for e in r_inv["errors"])

    # 5. Hard 16th-note roll at 150 BPM -> non-fatal warning
    roll_evs = list(emhx_evs) + [(120, 85, 60, 96), (360, 85, 60, 96), (120, 97, 60, 96), (360, 97, 60, 96)]
    m_roll = _write_synthetic_drum_midi(tmp_path / "hard_roll_warn.mid", roll_evs, bpm=150.0)
    r_roll = auditor.audit_instrument_chart_and_difficulties(str(m_roll))
    assert r_roll["all_ok"] is True
    assert any("Hard 16th roll" in w for w in r_roll["warnings"])


def test_highway_strip_preview_synth_reference_and_coach(tmp_path: Path):
    """Verify ASCII strip, headphones preview (`solo`, `ab`, `replace`), reference comparator, and `CHARTER_NOTES.md`."""
    evs = _build_clean_rock_events(6)
    mid_p = _write_synthetic_drum_midi(tmp_path / "notes.mid", evs, bpm=120.0, lead_in_ticks=3840)

    # Create synthetic stems for ab and replace modes (WAV avoids libsndfile Win32 Vorbis encode stack limit)
    sr = 44100
    n_s = int(16.0 * sr)
    t = np.arange(n_s, dtype=np.float32) / float(sr)
    sf.write(str(tmp_path / "drums.wav"), 0.15 * np.sin(2.0 * np.pi * 100.0 * t), sr)
    sf.write(str(tmp_path / "guitar.wav"), 0.15 * np.sin(2.0 * np.pi * 330.0 * t), sr)

    rep = evaluate_drum_playability(str(mid_p), out_dir=str(tmp_path))
    assert rep["status"] == "ok"
    strip = render_drum_highway_strip(rep["per_onset_sticking"], bar_start=3, bar_end=4)
    assert "Cym (Yh/Br/Gc)" in strip
    assert "Stick (L/R/B)" in strip

    for mode in ("solo", "ab", "replace"):
        out_wav = tmp_path / f"prev_{mode}.wav"
        p_res = synthesize_drum_preview(str(tmp_path), out_wav=str(out_wav), mode=mode, bars=(3, 4), add_click=(mode == "solo"))
        assert out_wav.is_file()
        data, s_r = sf.read(str(out_wav), dtype="float32", always_2d=True)
        assert s_r == 44100
        assert data.shape[1] == 2
        assert float(np.max(np.abs(data))) <= 0.95
        assert p_res["hits_rendered"] > 0

    # Reference comparator with 4.0s lead-in shift (3840t at 120 BPM = 4.0s vs 0t = 0.0s)
    ref_mid = _write_synthetic_drum_midi(tmp_path / "ref.mid", evs, bpm=120.0, lead_in_ticks=0)
    cmp_res = compare_drums_to_reference(str(mid_p), str(ref_mid), tol_ms=35.0)
    assert cmp_res["status"] == "ok"
    assert abs(cmp_res["estimated_offset_sec"] - 4.0) <= 0.03
    assert cmp_res["metrics"]["overall"]["f1"] >= 0.98

    # Human-feel coach + CHARTER_NOTES.md integration
    feel = hfc.evaluate_human_feel_and_triage(str(mid_p), out_dir=str(tmp_path))
    assert feel["drum_flow_score"] is not None
    notes_md = hfc.write_charter_notes_md(str(tmp_path), "Synthetic Drum Test", {}, feel)
    md_txt = Path(notes_md).read_text(encoding="utf-8")
    assert "## 5. Virtual Drummer Playability Audit" in md_txt
    assert "Drum Flow %" in md_txt


def test_7br_drum_cli_subcommands_smoke(tmp_path: Path):
    """Verify `7br.py drum-audit` and `7br.py drum-preview` CLI parser and execution."""
    import importlib.util

    cli_path = ROOT_DIR / "7br.py"
    spec = importlib.util.spec_from_file_location("seven_br_test", str(cli_path))
    assert spec and spec.loader
    seven_br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seven_br)

    mid_p = _write_synthetic_drum_midi(tmp_path / "notes.mid", _build_clean_rock_events(4), bpm=120.0)
    parser = seven_br.build_parser()

    ns_aud = parser.parse_args(["drum-audit", str(mid_p), "--strip-bars", "3-4"])
    assert seven_br.cmd_drum_audit(ns_aud) == 0

    out_wav = tmp_path / "cli_preview.wav"
    ns_prev = parser.parse_args(["drum-preview", str(mid_p), "--mode", "solo", "--out", str(out_wav)])
    assert seven_br.cmd_drum_preview(ns_prev) == 0
    assert out_wav.is_file()


def test_tom_sawyer_harmonix_gold_standard_and_stfs_reader():
    """Verify Harmonix Rush - Tom Sawyer gold standard scoring, STFS CON reader, and affine alignment."""
    gold_standards = dict(discover_drum_gold_standards())
    assert "Rush - Tom Sawyer (Original Version)" in gold_standards
    ref_p = Path(gold_standards["Rush - Tom Sawyer (Original Version)"])
    assert ref_p.is_file()

    ref_rep = evaluate_drum_playability(str(ref_p))
    assert ref_rep["status"] == "ok"
    assert ref_rep["drum_flow_score"] >= 90.0
    assert ref_rep["sticking"]["sticking_flow_score"] >= 98.0
    assert ref_rep["sticking"]["crossover_count"] == 0
    assert ref_rep["sticking"]["cym_tom_whip_count"] == 0
    assert len(ref_rep["groove"]["cymbal_jitter_bars"]) == 0
    assert ref_rep["groove"]["crash_spam_flagged"] is False

    con_p = r"G:\My Drive\AutoCharter_Bridge\MVSEP_test\Drum Gold Standards\Rush - Tom Sawyer (Original Version)"
    if os.path.isfile(con_p):
        assert is_stfs_con_file(con_p) is True
        con_rep = evaluate_drum_playability(con_p)
        assert con_rep["status"] == "ok"
        assert math.isclose(con_rep["drum_flow_score"], ref_rep["drum_flow_score"], abs_tol=1e-6)

    from charting_rules_and_profiles import OUTPUT_CURRENT_SUBDIR, PIPELINE_VERSION

    out_root = ROOT_DIR / "Output"
    gen_p = out_root / OUTPUT_CURRENT_SUBDIR / f"B2.0 20 - Tom Sawyer ({PIPELINE_VERSION})" / "notes.mid"
    if not gen_p.is_file():
        gen_p = out_root / f"B2.0 20 - Tom Sawyer ({PIPELINE_VERSION})" / "notes.mid"
    if not gen_p.is_file() and out_root.is_dir():
        cand_mids = sorted(
            (
                p
                for pat in (
                    f"{OUTPUT_CURRENT_SUBDIR}/B2.0 20 - Tom Sawyer (*)/notes.mid",
                    "B2.0 20 - Tom Sawyer (*)/notes.mid",
                )
                for p in out_root.glob(pat)
                if p.is_file()
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if cand_mids:
            gen_p = cand_mids[0]
    if gen_p.is_file():
        res = compare_drums_to_reference(str(gen_p), str(ref_p))
        assert res["status"] == "ok"
        assert -2.05 <= res["estimated_offset_sec"] <= -1.65
        assert 1.001 <= res["estimated_time_scale"] <= 1.005
        assert res["metrics"]["overall"]["f1"] >= 0.88
        assert res["metrics"]["kick"]["f1"] >= 0.85
        assert res["metrics"]["snare"]["f1"] >= 0.85
        assert res["metrics"]["cymbals"]["f1"] >= 0.85
        assert res["metrics"]["toms"]["f1"] >= 0.60
        assert math.isfinite(res["gen_drum_flow_score"])


def test_hybrid_drums_no_dsp_tom_theft_wash_crash_despam_and_whip_relief(tmp_path: Path):
    """
    Verify v5.8.0 drum charter fixes:
      1. Resonant 220 Hz snares / kick+hat grooves with 0 GM toms must NOT be stolen into Toms.
      2. Fast-tempo cymbal wash tracks with >=50% raw GM 49 Crash tags get de-spammed below crash-spam thresholds.
      3. High-BPM same-lane Cymbal <-> Tom 16th vertical whips get relieved.
    """
    import pytakt as pt
    import tempo_and_drums as td

    sr = 44100
    rng = np.random.default_rng(123)

    def _make_gm_midi(path: Path, bpm: float, raw_evs: list[tuple[int, int, int]]) -> str:
        mf = mido.MidiFile(ticks_per_beat=480)
        t0 = mido.MidiTrack()
        t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
        mf.tracks.append(t0)
        t1 = mido.MidiTrack()
        msgs: list[tuple[int, str, int, int]] = []
        for tk, pitch, vel in raw_evs:
            msgs.append((tk, "note_on", pitch, vel))
            msgs.append((tk + 60, "note_off", pitch, 0))
        msgs.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
        prev = 0
        for tk, tp, gp, gv in msgs:
            t1.append(mido.Message(tp, channel=9, note=gp, velocity=gv, time=tk - prev))
            prev = tk
        mf.tracks.append(t1)
        mf.save(str(path))
        return str(path)

    def _add_drum_hit(buf: np.ndarray, t0: float, kind: str, amp: float = 0.7) -> None:
        i0 = int(round(t0 * sr))
        if i0 < 0 or i0 >= len(buf) - int(0.30 * sr):
            return
        if kind == "kick":
            ln = int(0.11 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            sig = amp * np.sin(2.0 * np.pi * 68.0 * tt) * np.exp(-tt / 0.032)
        elif kind == "snare_resonant":
            ln = int(0.14 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            body = 0.85 * np.sin(2.0 * np.pi * 220.0 * tt) * np.exp(-tt / 0.055)
            snap = 0.35 * rng.standard_normal(ln).astype(np.float32) * np.exp(-tt / 0.035)
            sig = amp * (body + snap)
        else:  # crash_wash / hat
            ln = int(0.22 * sr) if kind == "crash_wash" else int(0.05 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            decay = 0.095 if kind == "crash_wash" else 0.015
            nz = rng.standard_normal(ln).astype(np.float32)
            # Emphasize 3-9 kHz energy cleanly
            sig = amp * 0.45 * nz * np.exp(-tt / decay)
        buf[i0 : i0 + ln] += sig

    # 1. No DSP Tom theft on 160 BPM resonant-snare rock beat (0 GM Toms in MIDI)
    bpm1 = 160.0
    beat_s1 = 60.0 / bpm1
    n_beats1 = 44  # ~16.5s
    bt_times1 = np.arange(n_beats1 + 1, dtype=np.float64) * beat_s1
    bt_ticks1 = np.arange(n_beats1 + 1, dtype=np.int64) * 480
    y1 = np.zeros(int((bt_times1[-1] + 0.5) * sr), dtype=np.float32)
    evs1: list[tuple[int, int, int]] = []
    for b_idx in range(8, n_beats1 - 2, 4):
        for off_b, gp, kind in (
            (0, 36, "kick"),
            (1, 38, "snare_resonant"),
            (2, 36, "kick"),
            (3, 38, "snare_resonant"),
        ):
            t_s = (b_idx + off_b) * beat_s1
            tk = (b_idx + off_b) * 480
            evs1.append((tk, gp, 110))
            _add_drum_hit(y1, t_s, kind, 0.75)
        for s_step in range(8):
            t_s = (b_idx + 0.5 * s_step) * beat_s1
            tk = b_idx * 480 + s_step * 240
            evs1.append((tk, 42, 95))
            _add_drum_hit(y1, t_s, "hat", 0.50)

    mid1 = _make_gm_midi(tmp_path / "no_tom_theft.mid", bpm1, evs1)
    _trk1, cnt1 = td.build_hybrid_drums_from_midi(
        midi_path=mid1,
        y=y1,
        sr=sr,
        beat_times=bt_times1,
        beat_ticks=bt_ticks1,
        mix_wav=None,
        lead_in_pad_sec=0.0,
    )
    assert cnt1["Snare"] >= 6
    assert cnt1["Toms_Total"] == 0

    # 2. Wash-song crash de-spamming at 220 BPM (raw MIDI tags >=50% of cymbals as GM 49 Crash)
    bpm2 = 220.0
    beat_s2 = 60.0 / bpm2
    n_beats2 = 160  # ~43.6s (~40 bars)
    bt_times2 = np.arange(n_beats2 + 1, dtype=np.float64) * beat_s2
    bt_ticks2 = np.arange(n_beats2 + 1, dtype=np.int64) * 480
    y2 = np.zeros(int((bt_times2[-1] + 0.5) * sr), dtype=np.float32)
    evs2: list[tuple[int, int, int]] = []
    for b_idx in range(12, n_beats2 - 4, 4):
        for off_b, gp, kind in ((0, 36, "kick"), (1, 38, "snare_resonant"), (2, 36, "kick"), (3, 38, "snare_resonant")):
            evs2.append(((b_idx + off_b) * 480, gp, 110))
            _add_drum_hit(y2, (b_idx + off_b) * beat_s2, kind, 0.70)
        for s_step in range(8):
            tk = b_idx * 480 + s_step * 240
            t_s = (b_idx + 0.5 * s_step) * beat_s2
            # Tag downbeat + beats 2, 3, 4 (>=50% of cymbals) as raw GM 49 Crash
            if s_step % 2 == 0:
                evs2.append((tk, 49, 105))
                _add_drum_hit(y2, t_s, "crash_wash", 0.65 if s_step == 0 else 0.55)
            else:
                evs2.append((tk, 46, 95))
                _add_drum_hit(y2, t_s, "crash_wash", 0.52)

    mid2 = _make_gm_midi(tmp_path / "wash_spam.mid", bpm2, evs2)
    trk2, cnt2 = td.build_hybrid_drums_from_midi(
        midi_path=mid2,
        y=y2,
        sr=sr,
        beat_times=bt_times2,
        beat_ticks=bt_ticks2,
        mix_wav=None,
        lead_in_pad_sec=0.0,
    )
    assert cnt2["Demoted_Crashes"] > 0
    rb_wash_mid = tmp_path / "rb_wash_out.mid"
    cond2 = td.build_dynamic_conductor(bt_times2, bpm2, "Wash Test", [("PART DRUMS", 3, 10)])
    full2 = pt.EventList(list(cond2) + list(trk2), duration=int(bt_ticks2[-1]))
    full2.writesmf(str(rb_wash_mid))
    grv2 = audit_drum_groove_coherence(parse_drum_midi(str(rb_wash_mid)))
    assert grv2["crash_spam_flagged"] is False

    # 3. Same-lane vertical whip relief at 180 BPM (Hat_Y at 3840 -> Tom_Y at 3960, dt=83 ms)
    _sn, hh_out, _rd, _cr, _toms, veto_stats = td.apply_expert_drum_playability_vetoes(
        snare_ticks=[4320],
        hihat_ticks=[3840, 4800],
        ride_ticks=[],
        crash_ticks=[],
        tom_assignments={3960: (td.PITCH_TOM_Y_GEM, td.PITCH_TOM_Y, "Tom_Y")},
        global_bpm=180.0,
    )
    assert 3840 not in hh_out
    assert veto_stats["cym_tom_whip_relieved"] >= 1


def test_v590_local_hat_retention_gap_rescue_whip_and_halftime_b3(tmp_path: Path):
    """
    Verify v5.9.0 drum & QA additions:
      1. Quiet verse 8th-note closed Hi-Hats survive when loud chorus cymbals dominate global median.
      2. Steady-groove 8th-note Hi-Hat gaps (6/8 MIDI notes vs 8/8 acoustic hits) are rescued.
      3. Real-time <=120 ms Cymbal <-> Tom whip relief works at 220 BPM for dt = 160 ticks (~91 ms).
      4. Half-time Beat-3 backbeats pass backbeat check, while an isolated Beat-3 dropout still flags.
    """
    import tempo_and_drums as td

    sr = 44100
    rng = np.random.default_rng(77)

    def _make_gm_midi(path: Path, bpm: float, raw_evs: list[tuple[int, int, int]]) -> str:
        mf = mido.MidiFile(ticks_per_beat=480)
        t0 = mido.MidiTrack()
        t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
        mf.tracks.append(t0)
        t1 = mido.MidiTrack()
        msgs: list[tuple[int, str, int, int]] = []
        for tk, pitch, vel in raw_evs:
            msgs.append((tk, "note_on", pitch, vel))
            msgs.append((tk + 60, "note_off", pitch, 0))
        msgs.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
        prev = 0
        for tk, tp, gp, gv in msgs:
            t1.append(mido.Message(tp, channel=9, note=gp, velocity=gv, time=tk - prev))
            prev = tk
        mf.tracks.append(t1)
        mf.save(str(path))
        return str(path)

    def _synth_hat_kick_snare(buf: np.ndarray, t0: float, kind: str, amp: float) -> None:
        i0 = int(round(t0 * sr))
        if i0 < 0 or i0 >= len(buf) - int(0.25 * sr):
            return
        if kind == "kick":
            ln = int(0.10 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            buf[i0 : i0 + ln] += amp * np.sin(2.0 * np.pi * 68.0 * tt) * np.exp(-tt / 0.03)
        elif kind == "snare":
            ln = int(0.11 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            buf[i0 : i0 + ln] += amp * (
                0.7 * np.sin(2.0 * np.pi * 200.0 * tt) * np.exp(-tt / 0.03)
                + 0.4 * rng.standard_normal(ln).astype(np.float32) * np.exp(-tt / 0.025)
            )
        else:  # high-band cymbal / hi-hat
            ln = int(0.055 * sr)
            tt = np.arange(ln, dtype=np.float32) / float(sr)
            nz = rng.standard_normal(ln).astype(np.float32)
            # High-pass emphasize >6 kHz using first-order difference so rms_hat_short stays crisp
            hp = np.diff(nz, prepend=0.0)
            buf[i0 : i0 + ln] += amp * 0.65 * hp * np.exp(-tt / 0.018)

    # 1. Local-bar quiet verse Hi-Hat retention (7 loud chorus bars @ amp=0.95 + 6 quiet verse bars @ amp=0.20)
    bpm1 = 150.0
    beat_s1 = 60.0 / bpm1
    n_bars1 = 15  # start at bar 2 (3.20s > 2.60s), 7 chorus + 6 verse = 13 active bars
    n_beats1 = n_bars1 * 4
    bt_times1 = np.arange(n_beats1 + 1, dtype=np.float64) * beat_s1
    bt_ticks1 = np.arange(n_beats1 + 1, dtype=np.int64) * 480
    y1 = np.zeros(int((bt_times1[-1] + 0.5) * sr), dtype=np.float32)
    evs1: list[tuple[int, int, int]] = []
    for bar_i in range(2, n_bars1):
        b0 = bar_i * 4
        amp_cym = 0.95 if bar_i < 9 else 0.20
        for off_b, gp, knd in ((0, 36, "kick"), (1, 38, "snare"), (2, 36, "kick"), (3, 38, "snare")):
            evs1.append(((b0 + off_b) * 480, gp, 100))
            _synth_hat_kick_snare(y1, (b0 + off_b) * beat_s1, knd, 0.55)
        for st in range(8):
            tk = b0 * 480 + st * 240
            ts = (b0 + 0.5 * st) * beat_s1
            evs1.append((tk, 42, 96))
            _synth_hat_kick_snare(y1, ts, "hat", amp_cym)

    mid1 = _make_gm_midi(tmp_path / "quiet_verse_hats.mid", bpm1, evs1)
    _t1, cnt1 = td.build_hybrid_drums_from_midi(
        midi_path=mid1, y=y1, sr=sr, beat_times=bt_times1, beat_ticks=bt_ticks1, mix_wav=None, lead_in_pad_sec=0.0
    )
    assert cnt1["HiHat_Y"] >= 88  # both 56 chorus + >=36 of 48 quiet verse hats retained

    # 2. Steady-groove 8th-note cymbal gap rescue (6/8 MIDI notes vs 8/8 acoustic hits across 6 bars)
    bpm2 = 160.0
    beat_s2 = 60.0 / bpm2
    n_bars2 = 8  # start at bar 2 (3.0s > 2.60s) -> 6 active bars
    n_beats2 = n_bars2 * 4
    bt_times2 = np.arange(n_beats2 + 1, dtype=np.float64) * beat_s2
    bt_ticks2 = np.arange(n_beats2 + 1, dtype=np.int64) * 480
    y2 = np.zeros(int((bt_times2[-1] + 0.5) * sr), dtype=np.float32)
    evs2: list[tuple[int, int, int]] = []
    for bar_i in range(2, n_bars2):
        b0 = bar_i * 4
        for off_b, gp, knd in ((0, 36, "kick"), (1, 38, "snare"), (2, 36, "kick"), (3, 38, "snare")):
            evs2.append(((b0 + off_b) * 480, gp, 100))
            _synth_hat_kick_snare(y2, (b0 + off_b) * beat_s2, knd, 0.45)
        for st in range(8):
            tk = b0 * 480 + st * 240
            ts = (b0 + 0.5 * st) * beat_s2
            _synth_hat_kick_snare(y2, ts, "hat", 0.70)
            if st not in (3, 7):  # omit 2 of 8 steps from raw MIDI
                evs2.append((tk, 42, 96))

    mid2 = _make_gm_midi(tmp_path / "gap_rescue_hats.mid", bpm2, evs2)
    _t2, cnt2 = td.build_hybrid_drums_from_midi(
        midi_path=mid2, y=y2, sr=sr, beat_times=bt_times2, beat_ticks=bt_ticks2, mix_wav=None, lead_in_pad_sec=0.0
    )
    assert cnt2["HiHat_Y"] >= 7 * 6

    # 3. Real-time <= 120 ms whip relief at 220 BPM (Hat_Y @ 3840, Tom_Y @ 4000 -> dt=160t = 90.9 ms)
    _sn, hh3, _rd, _cr, _tm, vs3 = td.apply_expert_drum_playability_vetoes(
        snare_ticks=[4320],
        hihat_ticks=[3840, 4800],
        ride_ticks=[],
        crash_ticks=[],
        tom_assignments={4000: (td.PITCH_TOM_Y_GEM, td.PITCH_TOM_Y, "Tom_Y")},
        global_bpm=220.0,
    )
    assert 3840 not in hh3
    assert vs3["cym_tom_whip_relieved"] >= 1

    # 4. Half-time Beat-3 backbeat recognition vs isolated Beat-3 dropout
    ht_evs_clean: list[tuple[int, int, int, int]] = []
    ht_evs_drop: list[tuple[int, int, int, int]] = []
    for b in range(8):
        bt = b * 1920
        row_evs = [(bt, 96, 60, 100), (bt + 480, 96, 60, 100)] + [
            (bt + st * 240, 98, 60, 96) for st in range(8)
        ]
        ht_evs_clean.extend(row_evs + [(bt + 960, 97, 60, 110)])
        ht_evs_drop.extend(row_evs if b == 4 else (row_evs + [(bt + 960, 97, 60, 110)]))

    ht_clean_mid = _write_synthetic_drum_midi(tmp_path / "ht_clean.mid", ht_evs_clean, bpm=174.0)
    grv_ht_clean = audit_drum_groove_coherence(parse_drum_midi(str(ht_clean_mid)))
    assert grv_ht_clean["backbeat_drop_bars"] == []

    ht_drop_mid = _write_synthetic_drum_midi(tmp_path / "ht_drop.mid", ht_evs_drop, bpm=174.0)
    grv_ht_drop = audit_drum_groove_coherence(parse_drum_midi(str(ht_drop_mid)))
    assert 7 in grv_ht_drop["backbeat_drop_bars"]


def test_v600_adtof_single_class_toms_kick_stomp_and_no_dsp_tom_theft(tmp_path: Path):
    """
    Verify v6.0.0 ADTOF neural-tom integration guards:
      1. Single-class GM 47 toms sort across Tom_Y / Tom_B / Tom_G by local fill spectral centroid.
      2. Sub-120 Hz loud kick-stomps tagged as GM 47 in MIDI get reclassified to Kick (0 false Toms).
      3. Blind DSP tom rescue stays disabled when `is_neural_tom_midi=True`.
    """
    import tempo_and_drums as td

    sr = 44100
    rng = np.random.default_rng(2026)
    bpm = 150.0
    beat_s = 60.0 / bpm
    n_bars = 8
    n_beats = n_bars * 4
    bt_times = np.arange(n_beats + 1, dtype=np.float64) * beat_s
    bt_ticks = np.arange(n_beats + 1, dtype=np.int64) * 480

    def _make_gm_midi(path: Path, raw_evs: list[tuple[int, int, int]]) -> str:
        mf = mido.MidiFile(ticks_per_beat=480)
        t0 = mido.MidiTrack()
        t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
        mf.tracks.append(t0)
        t1 = mido.MidiTrack()
        msgs: list[tuple[int, str, int, int]] = []
        for tk, pitch, vel in raw_evs:
            msgs.append((tk, "note_on", pitch, vel))
            msgs.append((tk + 60, "note_off", pitch, 0))
        msgs.sort(key=lambda x: (x[0], 0 if x[1] == "note_off" else 1, x[2]))
        prev = 0
        for tk, tp, gp, gv in msgs:
            t1.append(mido.Message(tp, channel=9, note=gp, velocity=gv, time=tk - prev))
            prev = tk
        mf.tracks.append(t1)
        mf.save(str(path))
        return str(path)

    def _add_tone(buf: np.ndarray, t0: float, freq: float, amp: float = 0.70, noise: float = 0.0) -> None:
        i0 = int(round(t0 * sr))
        ln = int(0.12 * sr)
        if i0 < 0 or i0 + ln >= len(buf):
            return
        tt = np.arange(ln, dtype=np.float32) / float(sr)
        sig = amp * np.sin(2.0 * np.pi * freq * tt) * np.exp(-tt / 0.045)
        if noise > 0.0:
            sig += noise * rng.standard_normal(ln).astype(np.float32) * np.exp(-tt / 0.025)
        buf[i0 : i0 + ln] += sig

    # 1. Single-class GM 47 sorting across Tom_Y (360 Hz), Tom_B (240 Hz), Tom_G (155 Hz)
    y1 = np.zeros(int((bt_times[-1] + 0.5) * sr), dtype=np.float32)
    evs1: list[tuple[int, int, int]] = []
    for bar_i in range(2, 6):
        b0 = bar_i * 4
        evs1.append((b0 * 480, 35, 100))
        _add_tone(y1, b0 * beat_s, 68.0, 0.75)
        evs1.append(((b0 + 1) * 480, 38, 100))
        _add_tone(y1, (b0 + 1) * beat_s, 200.0, 0.45, noise=0.35)
        evs1.append(((b0 + 2) * 480, 35, 100))
        _add_tone(y1, (b0 + 2) * beat_s, 68.0, 0.75)
        evs1.append(((b0 + 3) * 480, 38, 100))
        _add_tone(y1, (b0 + 3) * beat_s, 200.0, 0.45, noise=0.35)
    # 3-hit descending tom fill in bar 6 (single GM 47 pitch in MIDI, descending audio frequencies)
    fill_t0 = 6 * 4 * 480
    for step_t, f_hz in ((0, 360.0), (240, 240.0), (480, 155.0)):
        evs1.append((fill_t0 + step_t, 47, 105))
        _add_tone(y1, (fill_t0 + step_t) * beat_s / 480.0, f_hz, 0.75)

    mid1 = _make_gm_midi(tmp_path / "adtof_single_tom_class.mid", evs1)
    _t1, cnt1 = td.build_hybrid_drums_from_midi(
        midi_path=mid1,
        y=y1,
        sr=sr,
        beat_times=bt_times,
        beat_ticks=bt_ticks,
        mix_wav=None,
        lead_in_pad_sec=0.0,
        is_neural_tom_midi=True,
    )
    assert cnt1["Drum_Transcriber"] == "adtof_pytorch"
    assert cnt1["Tom_Y"] >= 1 and cnt1["Tom_B"] >= 1 and cnt1["Tom_G"] >= 1

    # 2. Kick-stomp reclassification guard (68 Hz stomp tagged as GM 47 -> reclassified to Kick)
    y2 = np.zeros(int((bt_times[-1] + 0.5) * sr), dtype=np.float32)
    evs2: list[tuple[int, int, int]] = []
    for bar_i in range(2, 6):
        b0 = bar_i * 4
        evs2.append((b0 * 480, 35, 100))
        _add_tone(y2, b0 * beat_s, 68.0, 0.80)
        evs2.append(((b0 + 1) * 480, 38, 100))
        _add_tone(y2, (b0 + 1) * beat_s, 200.0, 0.40, noise=0.30)
        # False GM 47 over a true 68 Hz stomp kick
        evs2.append(((b0 + 2) * 480, 47, 100))
        _add_tone(y2, (b0 + 2) * beat_s, 68.0, 0.80)
        evs2.append(((b0 + 3) * 480, 38, 100))
        _add_tone(y2, (b0 + 3) * beat_s, 200.0, 0.40, noise=0.30)

    mid2 = _make_gm_midi(tmp_path / "adtof_kick_stomp.mid", evs2)
    _t2, cnt2 = td.build_hybrid_drums_from_midi(
        midi_path=mid2,
        y=y2,
        sr=sr,
        beat_times=bt_times,
        beat_ticks=bt_ticks,
        mix_wav=None,
        lead_in_pad_sec=0.0,
        is_neural_tom_midi=True,
    )
    assert cnt2["Kick"] >= 6
    assert cnt2["Toms_Total"] == 0

    # 3. No blind DSP tom hallucination when is_neural_tom_midi=True and MIDI has 0 toms
    y3 = np.zeros(int((bt_times[-1] + 0.5) * sr), dtype=np.float32)
    evs3: list[tuple[int, int, int]] = []
    for bar_i in range(2, 6):
        b0 = bar_i * 4
        evs3.append((b0 * 480, 35, 100))
        _add_tone(y3, b0 * beat_s, 68.0, 0.70)
        # Unmapped resonant 220 Hz pulse in between without GM 47 in MIDI -> DSP must NOT invent toms
        _add_tone(y3, (b0 + 0.5) * beat_s, 220.0, 0.75)
        evs3.append(((b0 + 1) * 480, 38, 100))
        _add_tone(y3, (b0 + 1) * beat_s, 220.0, 0.50, noise=0.30)

    mid3 = _make_gm_midi(tmp_path / "adtof_no_dsp_tom.mid", evs3)
    _t3, cnt3 = td.build_hybrid_drums_from_midi(
        midi_path=mid3,
        y=y3,
        sr=sr,
        beat_times=bt_times,
        beat_ticks=bt_ticks,
        mix_wav=None,
        lead_in_pad_sec=0.0,
        is_neural_tom_midi=True,
    )
    assert cnt3["Toms_Total"] == 0

    # 4. Neural Snare-over-Tom co-fire priority (simultaneous GM 38 + GM 47 on backbeats keeps Snare 97)
    y4 = np.zeros(int((bt_times[-1] + 0.5) * sr), dtype=np.float32)
    evs4: list[tuple[int, int, int]] = []
    for bar_i in range(2, 6):
        b0 = bar_i * 4
        evs4.append((b0 * 480, 35, 100))
        _add_tone(y4, b0 * beat_s, 68.0, 0.75)
        evs4.append(((b0 + 1) * 480, 38, 100))
        evs4.append(((b0 + 1) * 480, 47, 100))
        _add_tone(y4, (b0 + 1) * beat_s, 205.0, 0.50, noise=0.35)
        evs4.append(((b0 + 2) * 480, 35, 100))
        _add_tone(y4, (b0 + 2) * beat_s, 68.0, 0.75)
        evs4.append(((b0 + 3) * 480, 38, 100))
        evs4.append(((b0 + 3) * 480, 47, 100))
        _add_tone(y4, (b0 + 3) * beat_s, 205.0, 0.50, noise=0.35)

    mid4 = _make_gm_midi(tmp_path / "adtof_snare_over_tom_cofire.mid", evs4)
    _t4, cnt4 = td.build_hybrid_drums_from_midi(
        midi_path=mid4,
        y=y4,
        sr=sr,
        beat_times=bt_times,
        beat_ticks=bt_ticks,
        mix_wav=None,
        lead_in_pad_sec=0.0,
        is_neural_tom_midi=True,
    )
    assert cnt4["Snare"] >= 6
    assert cnt4["Toms_Total"] == 0
