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
    "tempo_and_drums.py",
    "vocals_and_harmonies.py",
}


def test_v600_versions_and_acyclic_16_module_ast_dag() -> None:
    """Confirm v6.0.0 pipeline version, preserved beat/drum cache versions, and 0-cycle 16-module DAG."""
    assert crp.PIPELINE_VERSION == "v6.0.0"
    assert td.DRUM_ENGINE_VERSION == "v5.7.0"
    assert td.BEAT_GRID_VERSION == "v5.7.0"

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
    """Verify named preset inheritance, multi-preset layering, unknown-preset warning, and 32-song parity."""
    hints_path = REPO_ROOT / "chart_hints.json"
    raw = json.loads(hints_path.read_text(encoding="utf-8"))
    assert raw["_version"] == "v6.0.0"
    assert {
        "guitar_band_instrumental",
        "piano_instrumental",
        "folk_piano_guitar_merge",
        "piano_ballad_two_handed",
        "acoustic_duo_merge",
    }.issubset(set(raw.get("presets", {}).keys()))
    assert len(raw.get("songs", {})) == 32

    expanded = gb.load_chart_hints(root_dir=str(REPO_ROOT), input_dir=str(tmp_path))
    assert len(expanded) == 32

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
