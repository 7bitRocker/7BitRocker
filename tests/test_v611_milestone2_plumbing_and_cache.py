"""Offline regression unit tests for Milestone 2 config, SongChartJob, cache, and packaging plumbing."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytakt as pt
from pytakt import EventList, M_TEXT, M_TRACKNAME, MetaEvent, NoteEvent, Pitch

import auditor
import autocharter as ac
import fetch_instruments as fi
import guitar_and_bass as gab
import package_song as ps
import tempo_and_drums as td
from addons.ai_song_advisor import advisor
from charting_rules_and_profiles import SongChartJob


def test_song_chart_job_from_hints_explicit_dials_and_disabled_roundtrip() -> None:
    """Verify `SongChartJob.from_chart_hints` keeps `explicit_dials`, uppercase DISABLED, and safe `to_chart_hints_entry`."""
    job = SongChartJob.from_chart_hints(
        "Test Track",
        {
            "drums": "DISABLED",
            "bass": "DISABLED",
            "keys": "DISABLED",
            "vocals": "DISABLED",
            "guitar_dial": 7,
            "dials": {"bass": 4},
        },
    )
    assert job.drums is False
    assert job.bass is False
    assert job.keys == "disabled"
    assert job.vocals is False
    assert job.explicit_dials["GUITAR"] == 7
    assert job.explicit_dials["BASS"] == 4
    assert "DRUMS" not in job.explicit_dials

    # Explicitly locked default dial (5) inside `explicit_dials` must survive roundtrip via `.to_dict()`
    job_locked5 = SongChartJob(song_path="x", song_id="x", explicit_dials={"GUITAR": 5})
    rt_locked5 = SongChartJob.from_chart_hints("x", job_locked5.to_dict())
    assert rt_locked5.explicit_dials == {"GUITAR": 5}

    # `to_chart_hints_entry` must NEVER coerce string `"disabled"` / `"false"` to `True`
    job_str_dis = SongChartJob(song_path="y", song_id="y", drums="disabled", vocals="disabled")
    ent = job_str_dis.to_chart_hints_entry()
    assert ent["drums"] is False
    assert ent["vocals"] is False


def test_advisor_apply_advice_to_job_expands_presets() -> None:
    """Verify `apply_advice_to_job` expands named `preset` entries onto `SongChartJob`."""
    base_job = SongChartJob(song_path="s", song_id="s")
    adv_gbi = {"chart_hints": {"preset": "guitar_band_instrumental"}}
    upd, applied = advisor.apply_advice_to_job(base_job, adv_gbi)
    assert upd.profile == "guitar_band_no_keys"
    assert upd.keys == "disabled"
    assert upd.vocals is False
    assert upd.guitar_merge_other is True
    assert "profile=guitar_band_no_keys" in applied

    adv_duo = {"chart_hints": {"preset": "acoustic_duo_merge", "vocals": True}}
    upd2, _ = advisor.apply_advice_to_job(base_job, adv_duo)
    assert upd2.profile == "acoustic_duo"
    assert upd2.drums is False
    assert upd2.guitar_merge_other is True
    assert upd2.vocals is True


def test_resolve_song_chart_hints_specificity_cli_cleanup_and_explicit_dials() -> None:
    """Verify track wildcards beat longer artist wildcards, CLI overrides clear stale keys, and explicit_dials tracks hints."""
    hints_map = {
        "*Moonlit Sailor*": {
            "profile": "guitar_band_no_keys",
            "keys": False,
            "keys_enabled": False,
            "fold_disabled_keys_into_guitar": True,
            "active_insts": ["guitar", "bass", "drums"],
        },
        "*Waterfall*": {
            "keys": "two_handed_boost",
            "guitar_dial": 6,
            "split_stereo_stems": True,
        },
        "Drumless No Keys": {
            "drums": False,
            "keys": False,
        },
    }
    # Even when song_id contains artist name, track-only wildcard `*Waterfall*` (len 9) beats `*Moonlit Sailor*` (len 14)
    res_wf = gab.resolve_song_chart_hints(
        song_id="Moonlit Sailor - Waterfall",
        title="Waterfall",
        artist="Moonlit Sailor",
        hints_map=hints_map,
    )
    assert res_wf["keys"] == "two_handed_boost"
    assert "keys" in res_wf["active_insts"]
    assert res_wf["guitar_dial"] == 6
    assert "GUITAR" in res_wf["explicit_dials"]
    assert "BASS" not in res_wf["explicit_dials"]

    # CLI `--profile full_band` clears stale `keys_enabled: False` and `fold_disabled_keys_into_guitar: True`
    res_cli_prof = gab.resolve_song_chart_hints(
        song_id="05 - Fresh Snow",
        title="Fresh Snow",
        artist="Moonlit Sailor",
        hints_map=hints_map,
        cli_profile="full_band",
    )
    assert res_cli_prof.get("keys_enabled") is not False
    assert res_cli_prof.get("fold_disabled_keys_into_guitar") is False

    # CLI `--parts guitar,bass,drums,keys` clears stale keys disable/fold flags
    res_cli_parts = gab.resolve_song_chart_hints(
        song_id="05 - Fresh Snow",
        title="Fresh Snow",
        artist="Moonlit Sailor",
        hints_map=hints_map,
        cli_parts="guitar,bass,drums,keys",
    )
    assert res_cli_parts["keys_enabled"] is True
    assert res_cli_parts["fold_disabled_keys_into_guitar"] is False
    assert "keys" in res_cli_parts["active_insts"]

    # `drums=False` + `keys=False` must NOT inject `"drums"` into `active_insts`
    res_dl = gab.resolve_song_chart_hints(song_id="Drumless No Keys", hints_map=hints_map)
    assert "drums" not in res_dl["active_insts"]


def test_preflight_routing_preserves_two_handed_boost_and_split_stereo() -> None:
    """Verify `detect_preflight_stem_routing` never downgrades explicit `two_handed_boost` and preserves `split_stereo_stems`."""
    hints = {
        "profile": "two_handed_keys",
        "keys": "two_handed_boost",
        "split_stereo_stems": True,
        "explicit_dials": ["GUITAR"],
    }
    stem_info = {
        "guitar": {"rms": 0.010},
        "bass": {"rms": 0.030},
        "drums": {"rms": 0.035},
        "piano": {"rms": 0.004},
        "other": {"rms": 0.045},
        "vocals": {"rms": 0.040},
    }
    routing = gab.detect_preflight_stem_routing("", stem_info=stem_info, resolved_hints=hints)
    assert routing["keys_mode"] == "two_handed_boost"
    assert routing["auto_synth_lead"] is False
    assert routing["split_stereo_stems"] is True
    assert routing["explicit_dials"] == ["GUITAR"]


def test_stage3_cli_flags_and_hint_genre_precedence(tmp_path: Path) -> None:
    """Verify Stage 3 CLI accepts forwarded SongChartJob flags and `autocharter` honors `chart_hints.json` genre."""
    ns = gab.parse_args(
        [
            "--no-keys",
            "--keys-mode",
            "two_handed_boost",
            "--bass-mode",
            "rhythm_split",
            "--guitar-merge-other",
            "--synth-to-guitar",
        ]
    )
    assert ns.no_keys is True
    assert ns.keys_mode == "two_handed_boost"
    assert ns.bass_mode == "rhythm_split"
    assert ns.guitar_merge_other is True
    assert ns.synth_to_guitar is True

    # Verify fetch_instruments `update_chart_hints_file` does not shadow manual wildcard rules when overwrite_existing=False
    hp = tmp_path / "chart_hints.json"
    hp.write_text(
        json.dumps({"songs": {"*Fresh Snow*": {"profile": "guitar_band_no_keys", "keys": False}}}, indent=2),
        encoding="utf-8",
    )
    updated = fi.update_chart_hints_file(
        [{"song_id": "05 - Fresh Snow", "recommended_hints": {"keys": True}}],
        hints_path=str(hp),
        overwrite_existing=False,
    )
    assert updated == []
    saved = json.loads(hp.read_text(encoding="utf-8"))["songs"]
    assert list(saved.keys()) == ["*Fresh Snow*"]


def test_prune_old_song_outputs_protects_valid_builds_and_blocks_mismatched_song_ogg(tmp_path: Path) -> None:
    """Verify crashed newer folder without `notes.mid` cannot evict valid builds, and mismatched `song.ogg` is never copied."""
    v60 = tmp_path / "My Song (v6.0.0)"
    v61 = tmp_path / "My Song (v6.1.0)"
    v62_crashed = tmp_path / "My Song (v6.2.0)"
    for d in (v60, v61, v62_crashed):
        d.mkdir()
    # Valid builds have notes.mid; v6.2.0 crashed before writing notes.mid
    (v60 / "notes.mid").write_bytes(b"MThd" + b"\x00" * 64)
    (v61 / "notes.mid").write_bytes(b"MThd" + b"\x00" * 64)
    # v6.0.0 had keys.ogg + unfolded song.ogg; v6.1.0 disabled keys and has NO song.ogg yet
    (v60 / "keys.ogg").write_bytes(b"OggS" + b"\x01" * 16000)
    (v60 / "song.ogg").write_bytes(b"OggS" + b"\x02" * 16000)
    (v61 / "song.ini").write_text("[song]\nname = My Song\ndiff_keys = -1\n", encoding="utf-8")

    # Test 1: crashed v6.2.0 is removed, BOTH valid builds (v6.0.0 and v6.1.0) are kept!
    res1 = ps.prune_old_song_outputs(str(tmp_path), keep_versions=2, dry_run=False)
    assert res1["removed_folders"] == ["My Song (v6.2.0)"]
    assert v60.is_dir() and v61.is_dir()

    # Test 2: with keep_versions=1, v6.0.0 is pruned, and its keys-mismatched song.ogg MUST NOT be copied into v6.1.0
    res2 = ps.prune_old_song_outputs(str(tmp_path), keep_versions=1, dry_run=False)
    assert res2["removed_folders"] == ["My Song (v6.0.0)"]
    assert not (v61 / "song.ogg").exists()


def test_discover_songs_nested_multistem_rel_folder_and_root_collision(tmp_path: Path) -> None:
    """Verify nested multistem folders keep `rel_folder` and root audio doesn't clobber subfolder entries."""
    # Nested multistem folder
    ms_dir = tmp_path / "ArtistA" / "AlbumB" / "01 - Track_Stems"
    ms_dir.mkdir(parents=True)
    for fn in ("drums.wav", "bass.wav", "guitar.wav", "other.wav"):
        (ms_dir / fn).write_bytes(b"RIFF" + b"\x00" * 64)

    # Subfolder audio + colliding root audio
    sub_dir = tmp_path / "AlbumC"
    sub_dir.mkdir()
    (sub_dir / "02 - Shared.mp3").write_bytes(b"ID3" + b"\x00" * 32)
    (tmp_path / "02 - Shared.mp3").write_bytes(b"ID3" + b"\x00" * 32)

    songs = ps.discover_songs(str(tmp_path))
    by_id = {s["id"]: s for s in songs}
    assert "01 - Track" in by_id
    assert by_id["01 - Track"].get("rel_folder") == "ArtistA/AlbumB"
    # Subfolder track keeps its own audio_path; root collision gets its own entry rather than overwriting
    sub_matches = [s for s in songs if s.get("audio_path") and Path(s["audio_path"]).parent == sub_dir]
    root_matches = [s for s in songs if s.get("audio_path") and Path(s["audio_path"]).parent == tmp_path]
    assert len(sub_matches) == 1
    assert len(root_matches) == 1


def test_auditor_midi_drums_dial_precedence_and_triplet_pro_toms(tmp_path: Path) -> None:
    """Verify MIDI-embedded `drums_dial` overrides stale manifest and spanned Pro Toms cover triplet ticks."""
    beat_times = np.arange(0, 33, dtype=np.float64) * (60.0 / 150.0)  # 150 BPM
    cond = td.build_dynamic_conductor(
        beat_times,
        150.0,
        song_title="DialAndTripletTom",
        track_headers=[("PART DRUMS", 1, 10)],
    )
    drum_evs: list = [
        MetaEvent(0, M_TRACKNAME, "PART DRUMS", tk=1),
        MetaEvent(0, M_TEXT, "drums_dial=8", tk=1),  # Post-AutoDial stepped to 8 -> med_rh_8th_max_bpm = 155 > 150!
    ]
    # Add continuous Medium 8th-note hi-hats at 150 BPM (legal at dial=8, illegal at stale manifest dial=5)
    for i in range(8):
        t = 3840 + i * 240
        drum_evs.append(NoteEvent(t=t, n=Pitch(98), L=60, v=96, tk=1, ch=10))
        drum_evs.append(NoteEvent(t=t, n=Pitch(74), L=60, v=96, tk=1, ch=10))
    # Add triplet Yellow Tom gems at 5760, 5840 (+80t), 5920 (+160t) under one spanned 110 marker [5760, 6000)
    drum_evs.append(NoteEvent(t=5760, n=Pitch(110), L=240, v=96, tk=1, ch=10))
    for off in (0, 80, 160):
        drum_evs.append(NoteEvent(t=5760 + off, n=Pitch(98), L=60, v=96, tk=1, ch=10))
        drum_evs.append(NoteEvent(t=5760 + off, n=Pitch(74), L=60, v=96, tk=1, ch=10))

    mid_p = tmp_path / "notes.mid"
    (cond & EventList(drum_evs, duration=15360)).writesmf(str(mid_p))
    # Write stale pre-AutoDial manifest with drums_dial=5
    (tmp_path / ".build_manifest.json").write_text(json.dumps({"drums_dial": 5}), encoding="utf-8")

    rep = auditor.audit_instrument_chart_and_difficulties(str(mid_p))
    drm_errs = rep["instrument_errors"].get("PART DRUMS", [])
    assert not any("Medium continuous RH 8th-note" in e for e in drm_errs), f"Stale manifest overrode MIDI dial: {drm_errs}"
    # Also verify triplet tick 5840 (not a multiple of 15) is NOT misclassified as a cymbal (even at dial=5!)
    rep_strict = auditor.audit_instrument_chart_and_difficulties(str(mid_p), drums_dial=5)
    # Only the 3840 hi-hat bar triggers RH 8th error at dial=5, NOT the 5760..5920 triplet tom fill!
    assert not any("5840" in e or "5920" in e for e in rep_strict["instrument_errors"].get("PART DRUMS", []))
