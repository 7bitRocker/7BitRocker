"""Unit tests for v6.0.0 architecture refactor, presets, SongChartJob, and Option A1 strided riff locking."""
from __future__ import annotations

import ast
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import auditor
import autocharter
import charting_rules_and_profiles as crp
import difficulty_reducer as dr
import guitar_and_bass as gb
import guitar_charter as gc
import human_feel_coach as hfc
import package_song
import tempo_and_drums as td


REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_16_MODULES = {
    "7br.py",
    "auditor.py",
    "autocharter.py",
    "bass_charter.py",
    "charting_rules_and_profiles.py",
    "difficulty_reducer.py",
    "fetch_instruments.py",
    "fetch_lyrics.py",
    "guitar_and_bass.py",
    "guitar_charter.py",
    "human_feel_coach.py",
    "keys_and_synths.py",
    "package_song.py",
    "scoreboard_reporter.py",
    "stitch_album.py",
    "tempo_and_drums.py",
    "vocals_and_harmonies.py",
}


def test_v600_versions_and_acyclic_16_module_ast_dag() -> None:
    """Confirm v8.0.0 pipeline version, preserved beat/drum cache versions, and 0-cycle 16-module DAG."""
    assert crp.PIPELINE_VERSION == "v8.0.0"
    assert td.DRUM_ENGINE_VERSION == "v6.0.1"
    assert td.BEAT_GRID_VERSION == "v5.8.0"

    py_files = {p.name for p in REPO_ROOT.glob("*.py")}
    assert py_files == EXPECTED_16_MODULES

    mod_names = {p.stem for p in REPO_ROOT.glob("*.py")}
    graph: dict[str, set[str]] = {m: set() for m in mod_names}
    for fname in EXPECTED_16_MODULES:
        stem = Path(fname).stem
        tree = ast.parse((REPO_ROOT / fname).read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in mod_names and top != stem:
                        graph[stem].add(top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in mod_names and top != stem:
                    graph[stem].add(top)

    state: dict[str, int] = {}

    def _has_cycle(node: str) -> bool:
        st = state.get(node, 0)
        if st == 1:
            return True
        if st == 2:
            return False
        state[node] = 1
        for nxt in sorted(graph[node]):
            if _has_cycle(nxt):
                return True
        state[node] = 2
        return False

    assert not any(_has_cycle(m) for m in sorted(mod_names))


def test_chart_hints_presets_expansion_and_unknown_warning(tmp_path: Path, capsys) -> None:
    """Verify named preset inheritance, multi-preset layering, unknown-preset warning, and song-hint parity."""
    hints_path = REPO_ROOT / "chart_hints.json"
    raw = json.loads(hints_path.read_text(encoding="utf-8"))
    assert raw["_version"] == "v8.0.0"
    assert {
        "guitar_band_instrumental",
        "piano_instrumental",
        "folk_piano_guitar_merge",
        "piano_ballad_two_handed",
        "acoustic_duo_merge",
    }.issubset(set(raw.get("presets", {}).keys()))
    assert len(raw.get("songs", {})) == 33

    expanded = gb.load_chart_hints(root_dir=str(REPO_ROOT), input_dir=str(tmp_path))
    assert len(expanded) == 33

    # Multi-preset list entry ("*Footprint Of Feelings*") inherits folk_piano_guitar_merge + piano_instrumental
    resolved_fpf = gb.resolve_song_chart_hints(
        "Footprint Of Feelings", title="Footprint Of Feelings", hints_map=expanded
    )
    assert resolved_fpf["has_manual_hint"] is True
    assert resolved_fpf["keys"] == "two_handed_boost"
    assert resolved_fpf["guitar_merge_other"] is True
    assert resolved_fpf["vocals"] is False

    # Single-preset entry ("*05 - Cry*") inherits piano_ballad_two_handed
    resolved_cry = gb.resolve_song_chart_hints("05 - Cry", title="Cry", hints_map=expanded)
    assert resolved_cry["has_manual_hint"] is True
    assert resolved_cry["profile"] == "two_handed_keys"
    assert resolved_cry["keys"] == "two_handed_boost"

    # Single-preset + inline override entry ("*Moonlit Sailor*")
    resolved_moonlit = gb.resolve_song_chart_hints(
        "Moonlit Sailor", title="Moonlit Sailor", hints_map=expanded
    )
    assert resolved_moonlit["has_manual_hint"] is True
    assert resolved_moonlit["profile"] == "guitar_band_no_keys"
    assert resolved_moonlit["vocals"] is False
    assert resolved_moonlit["fold_disabled_keys_into_guitar"] is True
    assert resolved_moonlit["active_insts"] == ["guitar", "bass", "drums"]
    assert expanded["*Moonlit Sailor*"]["benchmark_exempt"] is True

    # Confirm all 32 song entries match as manual hints with no unexpanded preset keys
    for pat, entry in expanded.items():
        assert "preset" not in entry and "presets" not in entry
        clean_name = pat.strip("*").strip()
        assert gb.resolve_song_chart_hints(clean_name, title=clean_name, hints_map=expanded)["has_manual_hint"] is True

    # Custom hints with preset list layering, explicit override, and unknown preset warning
    custom_hints = tmp_path / "custom_hints.json"
    custom_hints.write_text(
        json.dumps(
            {
                "presets": {
                    "base_a": {"profile": "full_band", "vocals": False, "guitar_dial": 4},
                    "layer_b": {"guitar_merge_other": True, "guitar_dial": 6},
                },
                "songs": {
                    "my_song": {
                        "presets": ["base_a", "layer_b", "missing_preset_name"],
                        "guitar_dial": 7,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_custom = gb.load_chart_hints(
        root_dir=str(tmp_path), input_dir=str(tmp_path), extra_hints_path=str(custom_hints)
    )
    err_out = capsys.readouterr().err
    assert "missing_preset_name" in err_out
    assert "my_song" in loaded_custom
    assert loaded_custom["my_song"]["vocals"] is False
    assert loaded_custom["my_song"]["guitar_merge_other"] is True
    assert loaded_custom["my_song"]["guitar_dial"] == 7


def _make_bar_pattern(bar_idx: int, lanes: list[int], pitches: list[int], n_notes: int = 2) -> list[dict]:
    """Create evenly spaced note slices within a 4/4 bar (1920 ticks/bar)."""
    evs: list[dict] = []
    step = 1920 // max(1, n_notes)
    for k in range(n_notes):
        evs.append(
            {
                "tick": bar_idx * 1920 + k * step,
                "lanes": [lanes[k % len(lanes)]],
                "pitches": [pitches[k % len(pitches)]],
                "L": 60,
            }
        )
    return evs


def test_compute_bar_synchronous_chroma_and_strided_riff_locking() -> None:
    """Verify bar-synchronous chroma shape/similarity and cross-phase 4-bar + Pass-2 2-bar riff locking."""
    # Synthesize 8 bars @ 120 BPM (2.0 sec/bar, 16.0s total) at sr=11025:
    # Bars 0,1 and Bars 6,7 share identical C-major chord tones; middle bars play different harmony.
    sr = 11025
    bar_sec = 2.0
    total_sec = 16.0
    t = np.arange(int(total_sec * sr), dtype=np.float32) / sr
    y = np.zeros_like(t)
    c_freqs = (261.63, 329.63, 392.00)  # C4-E4-G4
    f_freqs = (174.61, 220.00, 293.66)  # F3-A3-D4
    for b in range(8):
        s0, s1 = int(b * bar_sec * sr), int((b + 1) * bar_sec * sr)
        freqs = c_freqs if b in (0, 1, 6, 7) else f_freqs
        for fq in freqs:
            y[s0:s1] += 0.25 * np.sin(2.0 * np.pi * fq * t[s0:s1])

    beat_times = np.arange(33, dtype=np.float64) * 0.5
    beat_ticks = np.arange(33, dtype=np.int64) * 480
    chroma = hfc.compute_bar_synchronous_chroma(
        (y, sr), beat_times=beat_times, beat_ticks=beat_ticks, total_ticks=8 * 1920 - 1, sr=sr
    )
    assert chroma is not None
    assert chroma.shape == (12, 8)
    col_norms = np.linalg.norm(chroma, axis=0)
    assert np.allclose(col_norms, 1.0, atol=1e-4)
    assert float(np.dot(chroma[:, 0], chroma[:, 6])) > 0.90
    assert float(np.dot(chroma[:, 0], chroma[:, 3])) < 0.60

    # Cross-phase 4-bar lock (bars 0..3 -> bars 6..9, note bar 6 % 4 == 2!)
    # Plus Pass-2 2-bar hook lock on unlocked bars 10..11 -> bars 12..13 (6 onsets >= MIN_2BAR_RIFF_ONSETS)
    total_bars = 14
    synth_chroma = np.zeros((12, total_bars), dtype=np.float32)
    vec_a = np.zeros(12, dtype=np.float32)
    vec_a[[0, 4, 7]] = 1.0 / np.sqrt(3.0)
    vec_b = np.zeros(12, dtype=np.float32)
    vec_b[[2, 5, 9]] = 1.0 / np.sqrt(3.0)
    vec_hook = np.zeros(12, dtype=np.float32)
    vec_hook[[7, 11, 2]] = 1.0 / np.sqrt(3.0)

    for b in (0, 1, 2, 3, 6, 7, 8, 9):
        synth_chroma[:, b] = vec_a
    for b in (4, 5):
        synth_chroma[:, b] = vec_b
    for b in (10, 11, 12, 13):
        synth_chroma[:, b] = vec_hook

    events: list[dict] = []
    # Canonical 4-bar riff at bars 0..3 (8 notes: 0->1->2->3 pattern, low strain)
    for b in range(4):
        events.extend(_make_bar_pattern(b, [b % 3, (b % 3) + 1], [60 + (b % 3) * 2, 62 + (b % 3) * 2], n_notes=2))
    # Bridge bars 4..5 with unrelated pitches
    for b in (4, 5):
        events.extend(_make_bar_pattern(b, [4, 0], [72, 50], n_notes=2))
    # Cross-phase repeat at bars 6..9 drifted up +1 lane ([1,2,..]) -> should snap to bars 0..3!
    for b_off in range(4):
        b = 6 + b_off
        events.extend(
            _make_bar_pattern(
                b,
                [(b_off % 3) + 1, min(4, (b_off % 3) + 2)],
                [60 + (b_off % 3) * 2, 62 + (b_off % 3) * 2],
                n_notes=2,
            )
        )
    # 2-bar hook at bars 10..11 (6 notes -> >= 6 MIN_2BAR_RIFF_ONSETS) and drifted repeat at bars 12..13
    for b in (10, 11):
        events.extend(_make_bar_pattern(b, [0, 1, 2], [64, 66, 68], n_notes=3))
    for b in (12, 13):
        events.extend(_make_bar_pattern(b, [1, 2, 3], [64, 66, 68], n_notes=3))

    locked_evs, log = hfc.lock_repeating_riffs(
        events,
        tempo_bpm=120.0,
        total_ticks=total_bars * 1920,
        instrument="GUITAR",
        audio_chroma=synth_chroma,
    )
    assert log["locked_windows_count"] >= 2
    assert log["snapped_notes_count"] >= 10

    bar6_9_lanes = [e["lanes"] for e in locked_evs if 6 * 1920 <= e["tick"] < 10 * 1920]
    bar0_3_lanes = [e["lanes"] for e in locked_evs if 0 <= e["tick"] < 4 * 1920]
    assert bar6_9_lanes == bar0_3_lanes

    bar10_11_lanes = [e["lanes"] for e in locked_evs if 10 * 1920 <= e["tick"] < 12 * 1920]
    bar12_13_lanes = [e["lanes"] for e in locked_evs if 12 * 1920 <= e["tick"] < 14 * 1920]
    assert bar12_13_lanes == bar10_11_lanes


def test_lock_repeating_riffs_guards_anti_transposition_protected_and_chords() -> None:
    """Confirm Anti-Transposition, protected_ranges, chord cardinality, and legal chord guards hold."""
    # 1) Anti-transposition: identical chroma vector, identical rhythm, but bars 4..7 transposed +3 semitones
    transposed_evs: list[dict] = []
    for b in range(4):
        transposed_evs.extend(_make_bar_pattern(b, [0, 1], [60, 62], n_notes=2))
    for b in range(4, 8):
        transposed_evs.extend(_make_bar_pattern(b, [2, 3], [63, 65], n_notes=2))

    # Even with matching chroma < 0.84 (and note transposition detector via pitch diff), transposed phrases must NOT lock
    low_chroma = np.zeros((12, 8), dtype=np.float32)
    low_chroma[0, :4] = 1.0
    low_chroma[3, 4:] = 1.0
    out_trans, log_trans = hfc.lock_repeating_riffs(
        transposed_evs, tempo_bpm=120.0, total_ticks=8 * 1920, instrument="GUITAR", audio_chroma=low_chroma
    )
    assert log_trans["locked_windows_count"] == 0
    assert [e["lanes"] for e in out_trans] == [e["lanes"] for e in transposed_evs]

    # 2) protected_ranges + chord cardinality + is_legal_5lane_chord preservation
    vec_c = np.zeros((12, 8), dtype=np.float32)
    vec_c[[0, 4, 7], :] = 1.0 / np.sqrt(3.0)

    protected_and_chords: list[dict] = []
    for b in range(4):
        protected_and_chords.append({"tick": b * 1920, "lanes": [0, 2], "pitches": [60, 67], "L": 120})
        protected_and_chords.append({"tick": b * 1920 + 960, "lanes": [1], "pitches": [64], "L": 60})
    # Drifted repeat in bars 4..7 where bar 5 is inside protected_ranges
    for b in range(4, 8):
        protected_and_chords.append({"tick": b * 1920, "lanes": [2, 4], "pitches": [60, 67], "L": 120})
        protected_and_chords.append({"tick": b * 1920 + 960, "lanes": [3], "pitches": [64], "L": 60})

    prot_start, prot_end = 5 * 1920, 5 * 1920 + 1919
    orig_snapshot = copy.deepcopy(protected_and_chords)
    out_prot, _ = hfc.lock_repeating_riffs(
        protected_and_chords,
        tempo_bpm=120.0,
        total_ticks=8 * 1920,
        instrument="GUITAR",
        audio_chroma=vec_c,
        protected_ranges=[(prot_start, prot_end)],
    )
    for orig_ev, new_ev in zip(orig_snapshot, out_prot):
        assert len(new_ev["lanes"]) == len(orig_ev["lanes"])
        if len(new_ev["lanes"]) >= 2:
            assert crp.is_legal_5lane_chord("GUITAR", "EXPERT", new_ev["lanes"])
        if prot_start <= orig_ev["tick"] <= prot_end:
            assert new_ev["lanes"] == orig_ev["lanes"]


def test_song_chart_job_explicit_dials_and_runner(monkeypatch) -> None:
    """Verify SongChartJob clamping, explicit_dials serialization, and forwarding in run_pipeline_for_job."""
    job = crp.SongChartJob(
        song_id="test_song",
        tag="v6.0.0",
        profile="full_band",
        dials={"guitar": 9, "drums": 4},
        explicit_dials={"guitar": 15, "pro_keys": -2, "drums": None},
    )
    assert job.explicit_dials == {"GUITAR": 10, "PRO_KEYS_25": 1}
    assert job.dials["GUITAR"] == 10
    assert job.dials["PRO_KEYS_25"] == 1
    assert job.dials["DRUMS"] == 4
    d = job.to_dict()
    assert d["explicit_dials"] == {"GUITAR": 10, "PRO_KEYS_25": 1}

    captured: dict = {}

    def _fake_run_pipeline_for_song(**kwargs):
        captured.update(kwargs)
        return True

    monkeypatch.setattr(autocharter, "run_pipeline_for_song", _fake_run_pipeline_for_song)
    ok = autocharter.run_pipeline_for_job(
        job=job,
        song_entry={"id": "test_song", "title": "Test Song"},
        genre_key="rock",
    )
    assert ok is True
    assert captured["guitar_dial"] == 10
    assert captured["pro_keys_dial"] == 1
    assert captured["bass_dial"] is None
    assert captured["drums_dial"] is None
    assert captured["keys_dial"] is None


def test_difficulty_reduction_profiles_single_source_of_truth() -> None:
    """Confirm DIFFICULTY_REDUCTION_PROFILES drives both difficulty_reducer and auditor constants."""
    for diff_k in ("EXPERT", "HARD", "MEDIUM", "EASY"):
        expected_lo, expected_hi = crp.DIFFICULTY_REDUCTION_PROFILES["GUITAR_BASS"][diff_k]["midi_pitch_range"]
        cap = diff_k.capitalize()
        assert dr.DIFF_BASE_PITCH[cap] == expected_lo
        assert auditor.DIFF_RANGES[cap] == (expected_lo, expected_hi)


def test_in_process_stage_execution_and_argv_parsers() -> None:
    """Verify _run_stage_in_process captures stdout/stderr cleanly and stage parse_args accepts argv."""
    # Direct stage main capture & return code
    def _ok_main(argv: list[str]) -> int:
        print(f"OUT:{','.join(argv)}")
        print("ERR:note", file=sys.stderr)
        return 0

    rc, out_txt, err_txt = autocharter._run_stage_in_process(_ok_main, ["--flag", "val"], stage_label="test")
    assert rc == 0
    assert "OUT:--flag,val" in out_txt
    assert "ERR:note" in err_txt

    def _exit_nonzero_main(argv: list[str]) -> int:
        raise SystemExit(2)

    rc_nocheck, _, _ = autocharter._run_stage_in_process(
        _exit_nonzero_main, [], check=False, stage_label="test_fail"
    )
    assert rc_nocheck == 2
    with pytest.raises(RuntimeError):
        autocharter._run_stage_in_process(_exit_nonzero_main, [], check=True, stage_label="test_fail")

    # Stage argv parsers must parse isolated lists without reading pytest sys.argv
    ns_td = td.parse_args(["--stem-dir", "stems", "--mix-wav", "mix.wav", "--drums-dial", "6"])
    assert ns_td.stem_dir == "stems" and ns_td.mix_wav == "mix.wav" and ns_td.drums_dial == 6

    ns_gb = gb.parse_args(["--stem-dir", "stems", "--target", "rb3", "--guitar-dial", "5"])
    assert ns_gb.stem_dir == "stems" and ns_gb.target == "rb3" and ns_gb.guitar_dial == 5

    ns_pkg = package_song.parse_args(["--midi-in", "notes.mid", "--stem-dir", "stems", "--target", "yarg"])
    assert ns_pkg.midi_in == "notes.mid" and ns_pkg.stem_dir == "stems" and ns_pkg.target == "yarg"

    assert auditor.main([]) == 0


def test_soft_guitar_contrast_masked_rescue_gates_quiet_bleed_and_recovers_soft_chords() -> None:
    """Verify soft-guitar rescue recovers contrast-masked soft chords while gating quiet bleed, dense choruses, loud climaxes, and fade-outs."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    # 80 beats at 120 BPM (0.5s/beat) -> 5 four-bar windows over 40.0s
    beat_times = np.arange(81, dtype=np.float64) * 0.5
    n_samples = int(40.5 * sr)
    n_frames = 1 + n_samples // hop

    def _sec_to_frame(t_sec: float) -> int:
        return int(round(t_sec * sr / hop))

    y_raw = np.zeros(n_samples, dtype=np.float32)
    rms = np.full(n_frames, 0.001, dtype=np.float32)
    onset_env = np.full(n_frames, 0.02, dtype=np.float64)
    cqt_mag = np.full((53, n_frames), 0.01, dtype=np.float64)

    # Section 1 (beats 0..15 -> 0.0..8.0s, silent 0..4s then audible soft chords 4.0..8.0s; wait: let beat 16..31 be Sec 1, 32..47 Sec 2)
    # Wait: use beats 0..15 (0..8s) for bleed/lead-in, OR cleaner: beats 8..23 (4.0..12.0s) won't align to range(0, len-4, 16)!
    # `range(0, len-4, 16)` uses [0..16], [16..32], [32..48] = [0..8s], [8..16s], [16..24s]:
    #   - Window 0 (0.0s..8.0s, bars 1-4): audible soft guitar (raw RMS ~0.015, rms ~0.085), 4 soft chord attacks at 3.0, 4.0, 5.0, 6.0s
    s0_i0, s0_i1 = _sec_to_frame(0.0) * hop, _sec_to_frame(8.0) * hop
    t_s0 = np.arange(s0_i1 - s0_i0, dtype=np.float32) / sr
    y_raw[s0_i0:s0_i1] = 0.021 * np.sin(2.0 * np.pi * 220.0 * t_s0)  # RMS ~ 0.015 > 0.0055
    f_s0_0, f_s0_1 = _sec_to_frame(0.0), _sec_to_frame(8.0)
    rms[f_s0_0:f_s0_1] = 0.085
    soft_pitches = [8, 15, 17, 13]  # C3 -> G3 -> A3 -> F3 shifts in CQT bins
    for t_atk, p_bin in zip((3.0, 4.0, 5.0, 6.0), soft_pitches):
        fa = _sec_to_frame(t_atk)
        onset_env[fa - 1 : fa + 2] = [0.40, 0.85, 0.45]
        cqt_mag[p_bin, fa : min(n_frames, fa + 18)] = 2.0

    #   - Window 1 (8.0s..16.0s, bars 5-8): loud chorus (raw RMS ~0.025, rms ~0.100, 24 strong onsets anchoring global p95 >= 2.2)
    s1_i0, s1_i1 = _sec_to_frame(8.0) * hop, _sec_to_frame(16.0) * hop
    t_s1 = np.arange(s1_i1 - s1_i0, dtype=np.float32) / sr
    y_raw[s1_i0:s1_i1] = 0.036 * np.sin(2.0 * np.pi * 330.0 * t_s1)  # RMS ~ 0.025
    f_s1_0, f_s1_1 = _sec_to_frame(8.0), _sec_to_frame(16.0)
    rms[f_s1_0:f_s1_1] = 0.100
    loud_frames = []
    for k in range(24):
        fl = _sec_to_frame(8.15 + k * 0.32)
        onset_env[fl - 2 : fl + 3] = [0.8, 2.2, 3.2, 2.2, 0.8]
        cqt_mag[10 + (k % 5), fl : min(n_frames, fl + 10)] = 3.0
        loud_frames.append(fl)

    #   - Window 2 (16.0s..24.0s, bars 9-12): quiet bleed rest (raw RMS ~0.002 < 0.0055, rms ~0.015 < 0.50*med), zero initial onsets
    s2_i0, s2_i1 = _sec_to_frame(16.0) * hop, _sec_to_frame(24.0) * hop
    t_s2 = np.arange(s2_i1 - s2_i0, dtype=np.float32) / sr
    y_raw[s2_i0:s2_i1] = 0.0028 * np.sin(2.0 * np.pi * 220.0 * t_s2)  # RMS ~ 0.002
    f_s2_0, f_s2_1 = _sec_to_frame(16.0), _sec_to_frame(24.0)
    rms[f_s2_0:f_s2_1] = 0.015
    for t_bleed in (17.0, 18.0, 19.0, 20.0):
        fb = _sec_to_frame(t_bleed)
        onset_env[fb - 1 : fb + 2] = [0.25, 0.55, 0.25]
        cqt_mag[12, fb : min(n_frames, fb + 12)] = 1.5

    #   - Window 3 (24.0s..32.0s, bars 13-16): loud distorted climax wall-of-sound (rms=0.150 > 1.15*med, 0 initial onsets)
    s3_i0, s3_i1 = _sec_to_frame(24.0) * hop, _sec_to_frame(32.0) * hop
    t_s3 = np.arange(s3_i1 - s3_i0, dtype=np.float32) / sr
    y_raw[s3_i0:s3_i1] = 0.050 * np.sin(2.0 * np.pi * 260.0 * t_s3)
    f_s3_0, f_s3_1 = _sec_to_frame(24.0), _sec_to_frame(32.0)
    rms[f_s3_0:f_s3_1] = 0.150
    for k, t_wall in enumerate((25.0, 26.5, 28.0, 29.5)):
        fw = _sec_to_frame(t_wall)
        onset_env[fw - 1 : fw + 2] = [0.25, 0.55, 0.25]
        cqt_mag[14 + k, fw : min(n_frames, fw + 14)] = 2.5

    #   - Window 4 (32.0s..40.0s, bars 17-20): decaying fade-out tail (2s loud 0.125 -> 6s quiet 0.010, seg_med < 0.45*med)
    s4_i0, s4_mid, s4_i1 = _sec_to_frame(32.0) * hop, _sec_to_frame(34.0) * hop, _sec_to_frame(40.0) * hop
    t_s4a = np.arange(s4_mid - s4_i0, dtype=np.float32) / sr
    t_s4b = np.arange(s4_i1 - s4_mid, dtype=np.float32) / sr
    y_raw[s4_i0:s4_mid] = 0.050 * np.sin(2.0 * np.pi * 220.0 * t_s4a)
    y_raw[s4_mid:s4_i1] = 0.0014 * np.sin(2.0 * np.pi * 220.0 * t_s4b)
    f_s4_0, f_s4_mid, f_s4_1 = _sec_to_frame(32.0), _sec_to_frame(34.0), _sec_to_frame(40.0)
    rms[f_s4_0:f_s4_mid] = 0.125
    rms[f_s4_mid:f_s4_1] = 0.010
    for k, t_fade in enumerate((32.5, 33.0, 33.5, 34.5)):
        ff = _sec_to_frame(t_fade)
        onset_env[ff - 1 : ff + 2] = [0.25, 0.55, 0.25]
        cqt_mag[18 + k, ff : min(n_frames, ff + 14)] = 2.0

    merged, stats = gc._rescue_contrast_masked_soft_guitar_onsets(
        onset_frames=np.array(loud_frames, dtype=np.int64),
        onset_env=onset_env,
        rms=rms,
        y_raw=y_raw,
        cqt_mag=cqt_mag,
        beat_times=beat_times,
        mix_rms=None,
        mix_floor=0.0,
        stem_floor=0.01,
        piano_muted_mask=None,
        sr=sr,
        hop_length=hop,
    )

    sec1_rescued = [int(f) for f in merged if f_s0_0 <= int(f) < f_s0_1]
    sec2_total = [int(f) for f in merged if f_s1_0 <= int(f) < f_s1_1]
    sec3_bleed = [int(f) for f in merged if f_s2_0 <= int(f) < f_s2_1]
    sec4_climax = [int(f) for f in merged if f_s3_0 <= int(f) < f_s3_1]
    sec5_fadeout = [int(f) for f in merged if f_s4_0 <= int(f) < f_s4_1]

    assert stats["rescued_windows"] == 1
    assert len(sec1_rescued) >= 2
    assert sec2_total == loud_frames
    assert len(sec3_bleed) == 0
    assert len(sec4_climax) == 0
    assert len(sec5_fadeout) == 0

    _, masked_stats = gc._rescue_contrast_masked_soft_guitar_onsets(
        onset_frames=np.array(loud_frames, dtype=np.int64),
        onset_env=onset_env,
        rms=rms,
        y_raw=y_raw,
        cqt_mag=cqt_mag,
        beat_times=beat_times,
        mix_rms=None,
        mix_floor=0.0,
        stem_floor=0.01,
        piano_muted_mask=None,
        crescendo_plateau_climax_mask=np.ones(n_frames, dtype=bool),
        sr=sr,
        hop_length=hop,
    )
    assert masked_stats["rescued_onsets"] == 0


def test_rhythm_split_fallback_preserves_full_band_guitar() -> None:
    """Confirm RhythmSplit Fallback only overwrites PART GUITAR on drumless tracks, not full-band drums tracks."""
    assert gb._should_rhythm_split_fallback_overwrite_guitar(
        {"drums_enabled": True}, ["guitar", "bass", "drums", "keys"]
    ) is False
    assert gb._should_rhythm_split_fallback_overwrite_guitar(
        {"drums_enabled": False}, ["guitar", "bass"]
    ) is True
    assert gb._should_rhythm_split_fallback_overwrite_guitar(
        {"drums_enabled": True}, ["guitar", "bass"]
    ) is True
    assert gb._should_allow_full_band_sparse_bass_fallback(
        0, 76, 713, {"drums_enabled": True}, ["guitar", "bass", "drums"]
    ) is True
    assert gb._should_allow_full_band_sparse_bass_fallback(
        20, 76, 713, {"drums_enabled": True}, ["guitar", "bass", "drums"]
    ) is False
    assert gb._should_allow_full_band_sparse_bass_fallback(
        0, 76, 713, {"drums_enabled": False}, ["guitar", "bass"]
    ) is False


def test_spotlight_lead_guitar_solo_rescue_recovers_vocal_free_solo_and_skips_instrumentals() -> None:
    """Verify LeadSoloRescue recovers vocal-free loud solo attacks while skipping vocal bars, instrumentals, and climaxes."""
    sr = gc.CQT_SR
    hop = gc.HOP_LENGTH
    beat_times = np.arange(49, dtype=np.float64) * 0.5  # 24.0s across 12 four-beat bars at 120 BPM
    n_samples = int(24.5 * sr)
    n_frames = 1 + n_samples // hop

    def _sec_to_frame(t_sec: float) -> int:
        return int(round(t_sec * sr / hop))

    t_audio = np.arange(n_samples, dtype=np.float32) / sr
    y_raw = 0.025 * np.sin(2.0 * np.pi * 220.0 * t_audio)
    yv_hygiene = 0.060 * np.sin(2.0 * np.pi * 300.0 * t_audio)
    rms = np.full(n_frames, 0.080, dtype=np.float32)
    onset_env = np.full(n_frames, 0.020, dtype=np.float64)
    cqt_mag = np.full((53, n_frames), 0.010, dtype=np.float64)

    # Bar 4 (6.0s..8.0s, beats 12..16): vocal-free spotlight guitar solo
    s_solo_0, s_solo_1 = _sec_to_frame(6.0) * hop, _sec_to_frame(8.0) * hop
    y_raw[s_solo_0:s_solo_1] = 0.056 * np.sin(2.0 * np.pi * 293.66 * t_audio[s_solo_0:s_solo_1])
    yv_hygiene[s_solo_0:s_solo_1] = 0.0
    f_solo_0, f_solo_1 = _sec_to_frame(6.0), _sec_to_frame(8.0)
    rms[f_solo_0:f_solo_1] = 0.180

    fa0 = _sec_to_frame(6.05)
    onset_env[fa0] = 1.60
    cqt_mag[12, fa0 : min(n_frames, fa0 + 8)] = 2.0
    initial_frames = [fa0]

    # 3 distinct-pitch attacks + 2 repeated-pitch double-stop re-attacks with sharp onset valley (val_r >= 4.0)
    for t_atk, p_bin in zip((6.30, 6.55, 6.80), (15, 17, 19)):
        fa = _sec_to_frame(t_atk)
        onset_env[fa] = 0.90
        cqt_mag[p_bin, fa : min(n_frames, fa + 8)] = 2.2
    for t_rep in (7.05, 7.30):
        fa = _sec_to_frame(t_rep)
        onset_env[fa] = 0.90
        cqt_mag[19, max(0, fa - 3) : fa] = 2.2
        cqt_mag[19, fa : min(n_frames, fa + 8)] = 2.1  # fr_rat ~ 0.24 >= 0.18 with sharp val_r = 45.0

    # Bars 5..12 (8.0s..24.0s): vocal verse with loud verse peaks anchoring global p95
    for k in range(16):
        fv = _sec_to_frame(8.25 + k * 0.95)
        onset_env[max(0, fv - 1) : min(n_frames, fv + 3)] = [0.8, 2.8, 3.2, 1.0][: min(n_frames, fv + 3) - max(0, fv - 1)]
        cqt_mag[8 + (k % 4), fv : min(n_frames, fv + 8)] = 2.5
        initial_frames.append(fv)

    merged, stats = gc._rescue_spotlight_lead_guitar_solo_onsets(
        onset_frames=np.array(initial_frames, dtype=np.int64),
        onset_env=onset_env,
        rms=rms,
        y_raw=y_raw,
        yv_hygiene=yv_hygiene,
        cqt_mag=cqt_mag,
        beat_times=beat_times,
        mix_rms=None,
        mix_floor=0.0,
        stem_floor=0.01,
        piano_muted_mask=None,
        crescendo_plateau_climax_mask=None,
        sr=sr,
        hop_length=hop,
    )
    solo_rescued = [int(f) for f in merged if f_solo_0 <= int(f) < f_solo_1 and int(f) not in initial_frames]
    verse_rescued = [int(f) for f in merged if (int(f) < f_solo_0 or int(f) >= f_solo_1) and int(f) not in initial_frames]

    assert stats["rescued_bars"] == 1
    assert len(solo_rescued) >= 3
    assert len(verse_rescued) == 0

    # Instrumental guard: silent vocal stem must yield 0 rescued onsets
    _, inst_stats = gc._rescue_spotlight_lead_guitar_solo_onsets(
        onset_frames=np.array(initial_frames, dtype=np.int64),
        onset_env=onset_env,
        rms=rms,
        y_raw=y_raw,
        yv_hygiene=np.zeros_like(y_raw),
        cqt_mag=cqt_mag,
        beat_times=beat_times,
        mix_rms=None,
        mix_floor=0.0,
        stem_floor=0.01,
        sr=sr,
        hop_length=hop,
    )
    assert inst_stats["rescued_onsets"] == 0

    # MacroCrescendo climax exclusion guard must yield 0 rescued onsets
    _, climax_stats = gc._rescue_spotlight_lead_guitar_solo_onsets(
        onset_frames=np.array(initial_frames, dtype=np.int64),
        onset_env=onset_env,
        rms=rms,
        y_raw=y_raw,
        yv_hygiene=yv_hygiene,
        cqt_mag=cqt_mag,
        beat_times=beat_times,
        mix_rms=None,
        mix_floor=0.0,
        stem_floor=0.01,
        crescendo_plateau_climax_mask=np.ones(n_frames, dtype=bool),
        sr=sr,
        hop_length=hop,
    )
    assert climax_stats["rescued_onsets"] == 0


def test_auto_detect_genre_rejects_punchy_electric_bass_from_folk_banjo() -> None:
    """Confirm punchy electric bass routes surf/classic rock out of folk_banjo while preserving true folk/banjo."""
    sleigh_like = {
        "guitar": {"rms": 0.0655, "crest": 3.70, "sustain_duty": 0.31, "hi_pluck_ratio": 1.12, "active": True},
        "bass": {"rms": 0.0147, "crest": 3.40, "active": True},
        "piano": {"rms": 0.0045, "active": False},
        "other": {"rms": 0.0064, "crest": 2.40, "sustain_duty": 0.50, "hi_pluck_ratio": 0.40, "active": False},
    }
    assert gb.auto_detect_genre("nonexistent_sleigh_dir", sleigh_like, verbose=False) == "classic_rock"

    warm_folk = {
        "guitar": {"rms": 0.0649, "crest": 3.42, "sustain_duty": 0.33, "hi_pluck_ratio": 1.21, "active": True},
        "bass": {"rms": 0.1593, "crest": 2.15, "active": True},
        "piano": {"rms": 0.0001, "active": False},
        "other": {"rms": 0.0253, "crest": 2.90, "sustain_duty": 0.40, "hi_pluck_ratio": 0.90, "active": True},
    }
    assert gb.auto_detect_genre("nonexistent_folk_dir", warm_folk, verbose=False) == "folk_banjo"

    solo_banjo = {
        "guitar": {"rms": 0.0550, "crest": 3.60, "sustain_duty": 0.25, "hi_pluck_ratio": 1.35, "active": True},
        "bass": {"rms": 0.0020, "crest": 3.40, "active": False},
        "piano": {"rms": 0.0005, "active": False},
        "other": {"rms": 0.0150, "crest": 3.20, "sustain_duty": 0.30, "hi_pluck_ratio": 1.10, "active": True},
    }
    assert gb.auto_detect_genre("nonexistent_banjo_dir", solo_banjo, verbose=False) == "folk_banjo"


def test_stereo_spotlight_isolates_panned_lead_over_rhythm(tmp_path: Path) -> None:
    """Verify asymmetrically panned lead-over-rhythm cancels shared backup rhythm while balanced dual stereo does not."""
    sr = gc.CQT_SR
    dur_sec = 24.0
    n_samp = int(dur_sec * sr)
    t = np.arange(n_samp, dtype=np.float32) / float(sr)

    # Rhythmic backup strums (center/right): gentle-decay chords in 440-660 Hz every 0.25s
    rhythm = np.zeros(n_samp, dtype=np.float32)
    step_rhythm = int(0.25 * sr)
    for k, s0 in enumerate(range(0, n_samp, step_rhythm)):
        seg_n = min(step_rhythm, n_samp - s0)
        tt = np.arange(seg_n, dtype=np.float32) / float(sr)
        env = np.exp(-tt / 0.22).astype(np.float32)
        f_base = 440.0 if (k % 2 == 0) else 523.25
        rhythm[s0 : s0 + seg_n] = 0.14 * env * (
            np.sin(2.0 * np.pi * f_base * tt) + 0.7 * np.sin(2.0 * np.pi * (1.5 * f_base) * tt)
        )

    # Sharp panned lead plucks (Left): low fundamentals 147-220 Hz + crisp upper harmonics 2x/3x
    lead = np.zeros(n_samp, dtype=np.float32)
    step_lead = int(0.20 * sr)
    lead_freqs = (146.83, 164.81, 196.00, 220.00)
    for k, s0 in enumerate(range(0, n_samp, step_lead)):
        seg_n = min(step_lead, n_samp - s0)
        tt = np.arange(seg_n, dtype=np.float32) / float(sr)
        env = np.exp(-tt / 0.045).astype(np.float32)
        f0 = lead_freqs[k % len(lead_freqs)]
        lead[s0 : s0 + seg_n] = 0.24 * env * (
            np.sin(2.0 * np.pi * f0 * tt)
            + 0.55 * np.sin(2.0 * np.pi * (2.0 * f0) * tt)
            + 0.45 * np.sin(2.0 * np.pi * (3.0 * f0) * tt)
        )

    # Add steady floor hum to guarantee non-zero variance everywhere
    y_L = lead + 0.85 * rhythm + 0.002 * np.sin(2.0 * np.pi * 110.0 * t)
    y_R = rhythm + 0.002 * np.sin(2.0 * np.pi * 110.0 * t)
    panned_wav = tmp_path / "panned_lead_over_rhythm.wav"
    gc._sf.write(str(panned_wav), np.column_stack([y_L, y_R]), sr)

    y_out, _, stats = gc.build_stereo_spotlight_guitar_signal(str(panned_wav), sr=sr, win_sec=1.0)
    assert stats["is_stereo_split"] is True
    assert stats["panned_lead_isolated"] is True
    assert stats["lead_side"] == "Left"

    def _lead_to_rhythm_ratio(sig: np.ndarray) -> float:
        lo = gc.bandpass_filter(sig, sr, 110.0, 250.0)
        hi = gc.bandpass_filter(sig, sr, 400.0, 800.0)
        return float(np.sqrt(np.mean(lo * lo))) / max(float(np.sqrt(np.mean(hi * hi))), 1e-8)

    y_mono = 0.5 * (y_L + y_R)
    assert _lead_to_rhythm_ratio(y_out) > 1.8 * _lead_to_rhythm_ratio(y_mono)

    # Balanced dual-guitar alternating L/R plucks every 1.0s must NOT activate panned_lead_isolated
    y_bal_L = np.zeros(n_samp, dtype=np.float32)
    y_bal_R = np.zeros(n_samp, dtype=np.float32)
    for sec_i in range(int(dur_sec)):
        s0 = sec_i * sr
        s1 = min(n_samp, (sec_i + 1) * sr)
        target = y_bal_L if (sec_i % 2 == 0) else y_bal_R
        for sub_off in range(0, s1 - s0, step_lead):
            seg_n = min(step_lead, s1 - s0 - sub_off)
            tt = np.arange(seg_n, dtype=np.float32) / float(sr)
            target[s0 + sub_off : s0 + sub_off + seg_n] = 0.25 * np.exp(-tt / 0.04) * np.sin(
                2.0 * np.pi * 523.25 * tt
            )
    bal_wav = tmp_path / "balanced_dual_stereo.wav"
    gc._sf.write(str(bal_wav), np.column_stack([y_bal_L + 0.001, y_bal_R - 0.001]), sr)

    _, _, bal_stats = gc.build_stereo_spotlight_guitar_signal(str(bal_wav), sr=sr, win_sec=1.0)
    assert bal_stats["is_stereo_split"] is True
    assert bal_stats["panned_lead_isolated"] is False


def test_decode_melodic_guitar_pitch_voice_prevents_octave_pingpong_and_allows_section_reset() -> None:
    """Verify phrase-level pitch Viterbi avoids octave ping-pongs while allowing register shifts across rests."""
    n_bins = 53
    midi_min = 36

    def _slice(peaks: dict[int, float]) -> np.ndarray:
        arr = np.zeros(n_bins, dtype=np.float64)
        for p_midi, amp in peaks.items():
            arr[p_midi - midi_min] = amp
        return arr

    # Phrase 1 (t=4.00..5.00s): melodic G4/A4 line with momentary stronger C3 bleed and G5 harmonic ghost
    sieved = [
        _slice({67: 1.00}),                       # G4
        _slice({69: 1.00}),                       # A4
        _slice({67: 0.85, 48: 1.00}),             # C3 slightly louder, G4 continues line
        _slice({69: 0.80, 79: 1.00, 67: 0.45}),   # G5 >= E5 with G4 (-12) fundamental active
        _slice({67: 1.00}),                       # G4
        # Phrase 2 after >1.25s rest (t=7.00..7.50s): legitimate shift down to C3 riff
        _slice({48: 1.00}),
        _slice({48: 1.00}),
        _slice({50: 1.00}),
    ]
    times = [4.00, 4.25, 4.50, 4.75, 5.00, 7.00, 7.25, 7.50]
    decoded_midi = [
        midi_min + b for b in gc._decode_melodic_guitar_pitch_voice(sieved, times, midi_min=midi_min)
    ]
    assert decoded_midi[:5] == [67, 69, 67, 69, 67]
    assert decoded_midi[5:] == [48, 48, 50]


def test_detect_cqt_pitch_trills_rejects_vibrato_shimmer_and_keeps_discrete_trill() -> None:
    """Confirm 1-semitone vibrato shimmer is rejected while genuine discrete trills are detected."""
    sr = gc.CQT_SR
    beat_times = np.arange(0, 32, dtype=np.float64) * 0.4  # 150 BPM
    beat_ticks = np.arange(0, 32, dtype=np.int64) * 480

    # 1. Near-parity 1-semitone vibrato boundary shimmer (1.05x) must NOT become a trill
    cqt_vib = np.full((53, 24), 0.05, dtype=np.float64)
    for idx_f in range(12):
        f_abs = 6 + idx_f
        if idx_f % 2 == 0:
            cqt_vib[20, f_abs] = 1.05
            cqt_vib[21, f_abs] = 1.00
        else:
            cqt_vib[20, f_abs] = 1.00
            cqt_vib[21, f_abs] = 1.05
    assert gc.detect_cqt_pitch_trills(cqt_vib, 36, 6, 18, sr, beat_times, beat_ticks) == []

    # 2. Clear 2-semitone discrete alternating trill (holding >=2 frames per note, >=1.6x dominance, >=2.50s)
    cqt_tr = np.full((53, 200), 0.02, dtype=np.float64)
    for idx_f in range(12):
        f_abs = 150 + idx_f
        high_b = 20 if ((idx_f // 2) % 2 == 0) else 22
        low_b = 22 if high_b == 20 else 20
        cqt_tr[high_b, f_abs] = 1.80
        cqt_tr[low_b, f_abs] = 0.25
    trills = gc.detect_cqt_pitch_trills(cqt_tr, 36, 150, 162, sr, beat_times, beat_ticks)
    assert len(trills) >= 3
    assert all(ev.get("is_trill") is True for ev in trills)


def test_macro_crescendo_rejects_short_4bar_bridge_in_long_song() -> None:
    """Confirm a short 4-bar quiet bridge in a 90-bar track does not trigger full-track MacroCrescendo."""
    bar_rms = np.full(90, 0.62, dtype=np.float64)
    bar_rms[50:54] = 0.24   # Only 4 quiet bridge bars (< min_build_len=6 for >=60-bar songs)
    bar_rms[54:70] = 0.72   # Plateau-like level
    bar_rms[70:86] = 0.95   # Chorus-like level
    bar_rms[86:90] = 0.55
    arc = gc.detect_macro_crescendo_arc(bar_rms)
    assert arc["has_macro_arc"] is False


def test_phrase_pitch_mem_never_inverts_melodic_contour() -> None:
    """Ensure phrase pitch memory does not invert ascending step contours in Expert guitar lanes."""
    from pytakt import NoteEvent

    beat_ticks = np.arange(0, 64, dtype=np.int64) * 480
    pitches_seq = [47, 48, 55, 67, 67, 67, 69, 70, 67, 69, 67, 63, 65, 69, 70]
    evs = [
        {
            "tick": 3840 + i * 240,
            "pitches": [p],
            "raw_dur": 120,
            "attack_rms": 0.9,
            "local_bpm": 150.0,
        }
        for i, p in enumerate(pitches_seq)
    ]
    trk, _, _, _ = gc.build_guitar_5lane_track(evs, beat_ticks=beat_ticks, global_bpm=150.0, tk=1, ch=1)
    by_tick: dict[int, int] = {}
    for ne in trk:
        if isinstance(ne, NoteEvent) and 96 <= int(ne.n) <= 100:
            by_tick[int(ne.t)] = int(ne.n) - 96
    lanes = [by_tick[3840 + i * 240] for i in range(len(pitches_seq))]
    # Final 3 ascending notes [65, 69, 70] must step upward monotonically in lanes (never invert downward)
    assert lanes[-3] < lanes[-2] < lanes[-1], f"Unexpected melodic lane inversion in {lanes}"


def test_viterbi_chord_span_and_interior_owner_bump_prevent_false_wraps() -> None:
    """Verify interior-only owner bumps and aligned chord span prevent O->R and G->B false wraps."""
    from pytakt import NoteEvent

    beat_ticks = np.arange(0, 64, dtype=np.int64) * 480

    def _compile_lanes(pitch_items: list[list[int]]) -> list[list[int]]:
        evs = [
            {
                "tick": 3840 + i * 240,
                "pitches": list(p_l),
                "raw_dur": 120,
                "attack_rms": 0.9,
                "local_bpm": 150.0,
            }
            for i, p_l in enumerate(pitch_items)
        ]
        trk, _, _, _ = gc.build_guitar_5lane_track(
            evs, beat_ticks=beat_ticks, global_bpm=150.0, tk=1, ch=1
        )
        by_t: dict[int, list[int]] = {}
        for ne in trk:
            if isinstance(ne, NoteEvent) and 96 <= int(ne.n) <= 100:
                by_t.setdefault(int(ne.t), []).append(int(ne.n) - 96)
        return [sorted(by_t[3840 + i * 240]) for i in range(len(pitch_items))]

    # (a) Rising close contour [C4 -> A3 -> D4 -> E4] stays ascending cleanly without O->R wrap on D4->E4
    lanes_a = _compile_lanes([[60], [57], [62], [64]])
    assert lanes_a[-3][0] < lanes_a[-2][0] < lanes_a[-1][0], (
        f"Expected smooth ascending lanes on [57, 62, 64], got {lanes_a}"
    )

    # (b) ds=9 high chord [57, 66] allows 1-3 upper voicing so descending [53, 50] descends cleanly without G->B wrap
    lanes_b = _compile_lanes([[57, 66], [53], [50]])
    assert len(lanes_b[0]) == 2
    assert lanes_b[0][0] > lanes_b[1][0] > lanes_b[2][0], (
        f"Expected descending lanes after ds=9 chord [57, 66] -> [53] -> [50], got {lanes_b}"
    )


