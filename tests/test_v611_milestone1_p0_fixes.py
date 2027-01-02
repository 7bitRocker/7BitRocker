"""Offline regression unit tests for Milestone 1 P0 correctness, CARV compliance, and safety fixes."""
from __future__ import annotations

import configparser
import inspect
import json
from pathlib import Path
from typing import Any

import mido
import numpy as np
import pytest
import soundfile as sf
from pytakt import EventList, M_TEXT, M_TRACKNAME, MetaEvent, NoteEvent, Pitch, tempo, timesig, title, trackname
import pytakt as pt

import auditor
import autocharter as ac
import difficulty_reducer as dr
import fetch_instruments as fi
import guitar_and_bass as gab
import human_feel_coach as hfc
import keys_and_synths as ks
import package_song as ps
import stitch_album as sa
import tempo_and_drums as td
import vocals_and_harmonies as vh
from addons.ai_song_advisor import advisor, schema as adv_schema
from charting_rules_and_profiles import is_legal_5lane_chord

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_stage3_grid_out_meter_and_stage2_sys_import() -> None:
    """Verify `tempo_and_drums` imports `sys` and `guitar_and_bass` reads `args.grid_out` for meter."""
    assert hasattr(td, "sys")
    target_fn = getattr(gab, "_generate_guitar_and_bass_tracks_impl", gab.generate_guitar_and_bass_tracks)
    src = inspect.getsource(target_fn)
    assert 'getattr(args, "grid_out", None)' in src


def test_package_song_preserves_drum_solo_103_pro_toms_and_valid_song_ini(tmp_path: Path) -> None:
    """Verify Stage 4 never truncates Drum Solos (`103`) or spanned Pro Toms (`110-112`), and writes valid INI."""
    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5  # 16 bars at 120 BPM
    cond = td.build_dynamic_conductor(
        beat_times,
        120.0,
        song_title="SoloTest",
        track_headers=[("PART DRUMS", 1, 10)],
        time_sig_num=4,
        time_sig_den=4,
    )
    drum_evs: list[Any] = [
        MetaEvent(0, M_TRACKNAME, "PART DRUMS", tk=1),
        # Playable snare > 120t SHOULD still be clamped to 60t
        NoteEvent(t=3840, n=Pitch(97), L=240, v=96, tk=1, ch=10),
        # Spanned Pro Tom marker (110) covering 480t MUST NOT be truncated to 60t
        NoteEvent(t=5760, n=Pitch(98), L=60, v=96, tk=1, ch=10),
        NoteEvent(t=6000, n=Pitch(98), L=60, v=96, tk=1, ch=10),
        NoteEvent(t=5760, n=Pitch(110), L=480, v=96, tk=1, ch=10),
        # Drum Solo marker (103) spanning 2 full bars MUST keep L=3840 and block Drum Fills
        NoteEvent(t=9600, n=Pitch(103), L=3840, v=96, tk=1, ch=10),
        # Crash at end of solo bar to tempt fill placement if 103 were crushed
        NoteEvent(t=11520, n=Pitch(100), L=60, v=110, tk=1, ch=10),
        NoteEvent(t=13440, n=Pitch(100), L=60, v=110, tk=1, ch=10),
        NoteEvent(t=26880, n=Pitch(96), L=60, v=96, tk=1, ch=10),
    ]
    score = cond & EventList(drum_evs, duration=30720)
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480
    out_score, _ = ps.build_drum_fills_events_and_beat(score, beat_times, beat_ticks, global_bpm=120.0)

    out_notes = [ev for ev in out_score.stream() if isinstance(ev, NoteEvent)]
    snare_3840 = [ev for ev in out_notes if int(ev.t) == 3840 and int(ev.n) == 97]
    tom_110 = [ev for ev in out_notes if int(ev.t) == 5760 and int(ev.n) == 110]
    solo_103 = [ev for ev in out_notes if int(ev.t) == 9600 and int(ev.n) == 103]
    fills_in_solo = [
        ev for ev in out_notes
        if 120 <= int(ev.n) <= 124 and not ((int(ev.t) + int(ev.L)) <= 9600 or int(ev.t) >= 13440)
    ]
    assert len(snare_3840) == 1 and int(snare_3840[0].L) == 60
    assert len(tom_110) == 1 and int(tom_110[0].L) == 480
    assert len(solo_103) == 1 and int(solo_103[0].L) == 3840
    assert fills_in_solo == []

    # Verify song.ini has valid single-line `loading_phrase` parseable by configparser
    ini_dir = tmp_path / "pkg"
    ini_dir.mkdir()
    ps.write_song_ini(
        str(ini_dir),
        song_length_ms=60000,
        name="Test Song",
        artist="Test Band",
        album="Test Album",
        genre="Rock",
        year="2026",
        bpm=120.0,
        timestamp="20261126",
        tag="v6.1.0",
        gem_counts={"Expert": 500, "Hard": 400, "Medium": 300, "Easy": 150},
    )
    ini_text = (ini_dir / "song.ini").read_text(encoding="utf-8")
    cp = configparser.ConfigParser(interpolation=None)
    cp.read_string(ini_text)
    lp = cp["song"]["loading_phrase"]
    assert cp["song"]["charter"] == "7bitrocker.com"
    assert lp == ps.DEFAULT_LOADING_PHRASE
    assert "\n" not in lp

    # Explicit multi-line loading_phrase is flattened to single-line with `<br>`
    ini_dir_ml = tmp_path / "pkg_ml"
    ini_dir_ml.mkdir()
    ps.write_song_ini(
        str(ini_dir_ml),
        song_length_ms=60000,
        name="Test Song",
        artist="Test Band",
        album="Test Album",
        genre="Rock",
        year="2026",
        bpm=120.0,
        loading_phrase="Line 1\nLine 2",
    )
    cp_ml = configparser.ConfigParser(interpolation=None)
    cp_ml.read_string((ini_dir_ml / "song.ini").read_text(encoding="utf-8"))
    assert cp_ml["song"]["loading_phrase"] == "Line 1<br>Line 2"
    assert "\n" not in cp_ml["song"]["loading_phrase"]


def test_lead_in_pad_short_window_prepends_and_atomic_abort(tmp_path: Path, monkeypatch) -> None:
    """Verify `0.05 < pad_sec <= 0.25s` prepends silence instead of tail-padding, and failed writes rollback cleanly."""
    sr = 44100
    dur_s = 2.0
    n_orig = int(sr * dur_s)
    pad_sec = 0.15
    pad_samples = int(round(pad_sec * sr))

    stem_dir = tmp_path / "stems"
    stem_dir.mkdir()
    # Unpadded mix with impulse at 0.50s
    y_mix = np.zeros((n_orig, 2), dtype=np.float32)
    imp_idx = int(0.50 * sr)
    y_mix[imp_idx : imp_idx + 200, :] = 0.8
    mix_wav = tmp_path / "mix.wav"
    sf.write(str(mix_wav), y_mix, sr, subtype="PCM_16")

    # Padded stems (length = n_orig + pad_samples)
    y_stem_padded = np.zeros((n_orig + pad_samples, 2), dtype=np.float32)
    y_stem_padded[imp_idx + pad_samples : imp_idx + pad_samples + 200, :] = 0.5
    sf.write(str(stem_dir / "guitar.wav"), y_stem_padded, sr, subtype="PCM_16")

    out_mix, _ = ac._ensure_padded_mix_wav(str(stem_dir), str(mix_wav), pad_sec, reseparate=True)
    y_out, _ = sf.read(out_mix, always_2d=True, dtype="float32")
    assert len(y_out) == n_orig + pad_samples
    first_loud = int(np.argmax(np.abs(y_out[:, 0]) > 0.2))
    assert abs(first_loud - (imp_idx + pad_samples)) <= 4

    # Atomic abort check: if second stem write raises, first stem stays untouched & marker is not written
    s2_dir = tmp_path / "stems_abort"
    s2_dir.mkdir()
    y_short = np.zeros((sr * 4, 2), dtype=np.float32)
    y_short[int(0.50 * sr) : int(0.80 * sr), :] = 0.6
    sf.write(str(s2_dir / "drums.wav"), y_short, sr, subtype="PCM_16")
    sf.write(str(s2_dir / "bass.wav"), y_short, sr, subtype="PCM_16")
    orig_drums_len = sf.info(str(s2_dir / "drums.wav")).frames

    real_sf_write = sf.write
    calls = {"n": 0}

    def _failing_write(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("Simulated disk failure on 2nd stem")
        return real_sf_write(path, *args, **kwargs)

    monkeypatch.setattr(sf, "write", _failing_write)
    ac.ensure_universal_lead_in_pad(str(s2_dir), str(mix_wav), target_start_sec=3.65, reseparate=False)
    assert sf.info(str(s2_dir / "drums.wav")).frames == orig_drums_len
    assert not (s2_dir / ".lead_in_pad_sec").exists()


def test_lane_consistency_guards_legal_guitar_chords() -> None:
    """Verify `_enforce_rbn_lane_consistency` never re-introduces illegal Hard 1-5 or Medium 1-4 Guitar chords."""
    exp_lanes = [0, 1, 4]
    hard_cands = [
        {"tick": 3840, "lanes": [0, 3], "unexp_dur": 60, "expert_src_lanes": [0, 4]},
        {"tick": 4320, "lanes": [1], "unexp_dur": 60, "expert_src_lanes": [1]},
        {"tick": 4800, "lanes": [4], "unexp_dur": 60, "expert_src_lanes": [4]},
    ]
    dr._enforce_rbn_lane_consistency(
        hard_cands, exp_lanes, lanes_key="lanes", instrument="PART GUITAR", difficulty="HARD"
    )
    assert is_legal_5lane_chord("PART GUITAR", "HARD", hard_cands[0]["lanes"])
    assert set(hard_cands[0]["lanes"]).issubset(set(exp_lanes))

    med_cands = [
        {"tick": 3840, "lanes": [1, 3], "unexp_dur": 60, "expert_src_lanes": [1, 4]},
        {"tick": 4320, "lanes": [0], "unexp_dur": 60, "expert_src_lanes": [0]},
        {"tick": 4800, "lanes": [4], "unexp_dur": 60, "expert_src_lanes": [4]},
    ]
    dr._enforce_rbn_lane_consistency(
        med_cands, exp_lanes, lanes_key="lanes", instrument="PART GUITAR", difficulty="MEDIUM"
    )
    assert is_legal_5lane_chord("PART GUITAR", "MEDIUM", med_cands[0]["lanes"])
    assert set(med_cands[0]["lanes"]).issubset(set(exp_lanes))


def test_pro_keys_hme_respects_pro_pitch_ends_and_viewport_shift_safety() -> None:
    """Verify H/M/E never stretch Expert taps past `pro_pitch_ends`, and X/H shifts never clip earlier notes."""
    # 1. Expert note has raw tick_end=3840, but Expert clamped pitch 60 to a 60t tap (1980)
    ev1 = ks.KeyEvent(
        tick_start=3840,
        tick_end=5760,
        pitches=[60],
        melody_pitch=60,
        pro_pitch_ends={60: 3900},
    )
    ev2 = ks.KeyEvent(
        tick_start=5760,
        tick_end=6720,
        pitches=[64],
        melody_pitch=64,
        pro_pitch_ends={64: 6720},
    )
    pk_map, _ = dr.reduce_pro_keys_difficulties(
        [ev1, ev2],
        shifts_x=[(0, 5)],
        max_tick=9600,
        global_bpm=120.0,
        viewport_table={k: (v[0], v[1]) for k, v in ks.PRO_KEYS_VIEWPORTS.items()},
    )
    for trk_k in ("PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E"):
        n_3840 = [e for e in pk_map[trk_k] if int(e.t) == 3840 and 48 <= int(e.n) <= 72]
        assert len(n_3840) == 1
        assert int(n_3840[0].L) <= 60

    # 2. Viewport shift with unaligned earliest_t = 3960 must NOT floor-snap backward onto note 48 at 3840
    evs_shift = [
        ks.KeyEvent(tick_start=3840, tick_end=3960, pitches=[48], melody_pitch=48, pro_pitch_ends={48: 3960}),
        ks.KeyEvent(tick_start=5880, tick_end=6240, pitches=[70], melody_pitch=70, pro_pitch_ends={70: 6240}),
        ks.KeyEvent(tick_start=6360, tick_end=6720, pitches=[72], melody_pitch=72, pro_pitch_ends={72: 6720}),
        ks.KeyEvent(tick_start=6840, tick_end=7200, pitches=[70], melody_pitch=70, pro_pitch_ends={70: 7200}),
        ks.KeyEvent(tick_start=7800, tick_end=8160, pitches=[69], melody_pitch=69, pro_pitch_ends={69: 8160}),
    ]
    pk_tracks, _ = ks.build_pro_keys_tracks(
        evs_shift,
        beat_ticks=np.arange(0, 25, dtype=np.int64) * 480,
        global_bpm=120.0,
        tick_to_bpm_fn=lambda _t: 120.0,
        overdrive_spans=[],
        solo_spans=[],
    )
    # Audit both X and H through auditor.audit_pro_keys_tracks
    beat_times = np.arange(0, 25, dtype=np.float64) * 0.5
    cond = td.build_dynamic_conductor(
        beat_times,
        120.0,
        song_title="PKShiftTest",
        track_headers=[
            ("PART REAL_KEYS_X", 1, 3),
            ("PART REAL_KEYS_H", 2, 3),
            ("PART REAL_KEYS_M", 3, 3),
            ("PART REAL_KEYS_E", 4, 3),
        ],
    )
    full = cond
    for idx_t, k_nm in enumerate(("PART REAL_KEYS_X", "PART REAL_KEYS_H", "PART REAL_KEYS_M", "PART REAL_KEYS_E"), start=1):
        evs_tk = [MetaEvent(0, M_TRACKNAME, k_nm, tk=idx_t)]
        for ev in pk_tracks[k_nm]:
            if isinstance(ev, NoteEvent):
                evs_tk.append(NoteEvent(t=int(ev.t), n=ev.n, L=int(ev.L), v=int(ev.v), tk=idx_t, ch=3))
        full = full & EventList(evs_tk, duration=11520)
    _, pk_errors = auditor.audit_pro_keys_tracks(full)
    assert pk_errors == [], f"Pro Keys audit errors: {pk_errors}"


def test_stitched_medium_pro_keys_enforces_zero_sustain_overlaps() -> None:
    """Verify stitched `PART REAL_KEYS_M` has zero cross-tick sustain overlaps."""
    raw_evs = [
        MetaEvent(0, M_TRACKNAME, "PART REAL_KEYS_M", tk=1),
        NoteEvent(t=0, n=Pitch(5), L=120, v=96, tk=1, ch=3),
        NoteEvent(t=3840, n=Pitch(60), L=960, v=96, tk=1, ch=3),
        NoteEvent(t=4320, n=Pitch(64), L=960, v=96, tk=1, ch=3),
        NoteEvent(t=4800, n=Pitch(67), L=480, v=96, tk=1, ch=3),
    ]
    repaired = sa._repair_stitched_pro_keys_medium_easy(raw_evs, "PART REAL_KEYS_M", tk_num=1, fixed_shift=5)
    beat_times = np.arange(0, 17, dtype=np.float64) * 0.5
    cond = td.build_dynamic_conductor(
        beat_times, 120.0, song_title="StitchPKM", track_headers=[("PART REAL_KEYS_M", 1, 3)]
    )
    score = cond & EventList(repaired, duration=7680)
    _, pk_errors = auditor.audit_pro_keys_tracks(score)
    assert pk_errors == [], f"Stitched Medium Pro Keys errors: {pk_errors}"


def test_phased_120t_hard_drums_preserves_hihats_and_groove_kicks() -> None:
    """Verify `+120t`-phased 180 BPM drum grooves keep Hard quarter-beat Hi-Hats & don't misclassify snares as fills."""
    exp_evs: list[NoteEvent] = []
    # 4 bars starting at 3840 + 120 = 3960, with 8th-note hi-hats on +120/+360 and kicks/snares on quarters
    for bar in range(4):
        b0 = 3840 + bar * 1920
        for step in range(8):
            t = b0 + 120 + step * 240
            exp_evs.append(NoteEvent(t=t, n=Pitch(98), L=60, v=96, tk=1, ch=10))  # Hi-Hat
            if step in (0, 4):
                exp_evs.append(NoteEvent(t=t, n=Pitch(96), L=60, v=96, tk=1, ch=10))  # Kick
            if step in (2, 6):
                exp_evs.append(NoteEvent(t=t, n=Pitch(97), L=60, v=96, tk=1, ch=10))  # Snare
    reduced, _ = dr.reduce_drum_difficulties(exp_evs, global_bpm=180.0)
    hard_hats = [ev for ev in reduced if isinstance(ev, NoteEvent) and int(ev.n) == 86]
    hard_kicks = [ev for ev in reduced if isinstance(ev, NoteEvent) and int(ev.n) == 84]
    assert len(hard_hats) >= 12  # Quarter-beat Hi-Hats preserved (previously 0!)
    assert len(hard_kicks) >= 4  # Groove kicks not wiped as bogus off-16th snare fills


def test_drum_polish_collision_guard_drums2x_eval_and_roll_disco_npz(tmp_path: Path) -> None:
    """Verify Floor Tom collision guard, `PART DRUMS_2X` evaluation, crash-terminated rolls, and Disco NPZ reload."""
    # 1. Floor Tom (100+112) co-located with Yellow Hi-Hat (98) must NOT create duplicate 98 or 110
    drum_evs = [
        NoteEvent(t=3840, n=Pitch(97), L=60, v=96, tk=1, ch=10),
        NoteEvent(t=3840, n=Pitch(98), L=60, v=96, tk=1, ch=10),  # Hi-Hat
        NoteEvent(t=3840, n=Pitch(100), L=60, v=96, tk=1, ch=10),  # Floor Tom
        NoteEvent(t=3840, n=Pitch(112), L=60, v=96, tk=1, ch=10),
        NoteEvent(t=3960, n=Pitch(98), L=60, v=96, tk=1, ch=10),  # Fast Hi-Hat
    ]
    smoothed, _ = hfc.smooth_biomechanical_micro_stutters(drum_evs, tempo_map_or_bpm=180.0, instrument="DRUMS")
    at_3840 = [int(ev.n) for ev in smoothed if int(ev.t) == 3840]
    assert at_3840.count(98) == 1
    assert 110 not in at_3840

    # 2. `PART DRUMS_2X`-only MIDI must evaluate all notes (not just note #1)
    mf = mido.MidiFile(ticks_per_beat=480)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mf.tracks.append(t0)
    t1 = mido.MidiTrack()
    t1.append(mido.MetaMessage("track_name", name="PART DRUMS_2X", time=0))
    cur_t = 0
    for i in range(16):
        tk = 3840 + i * 240
        t1.append(mido.Message("note_on", note=96, velocity=96, time=tk - cur_t))
        t1.append(mido.Message("note_off", note=96, velocity=0, time=60))
        cur_t = tk + 60
    mf.tracks.append(t1)
    mid_2x = tmp_path / "drums2x_only.mid"
    mf.save(str(mid_2x))
    feel = hfc.evaluate_human_feel_and_triage(str(mid_2x))
    assert feel["analyzed_notes"] >= 16

    # 3. 8-hit snare roll followed 120t later by a downbeat crash still emits a single-pad MIDI 126 roll lane
    roll_src = [NoteEvent(t=3840 + i * 120, n=Pitch(97), L=60, v=96, tk=1, ch=10) for i in range(8)]
    roll_src.append(NoteEvent(t=3840 + 8 * 120, n=Pitch(100), L=60, v=110, tk=1, ch=10))
    rolls = td.generate_drum_roll_lanes(roll_src, max_tick=9600, tk=1, ch=10)
    assert len(rolls) == 1
    assert int(rolls[0].n) == 126
    assert int(rolls[0].t) == 3840
    assert int(rolls[0].t + rolls[0].L) < 3840 + 8 * 120

    # 4. Cached Disco-Flipped NPZ reloaded with auto_polish=True preserves Disco Flip & real Snare/Hi-Hat animations
    disco_src: list[NoteEvent] = []
    for bar in range(2):
        b0 = 3840 + bar * 1920
        for s16 in range(16):
            t = b0 + s16 * 120
            disco_src.append(NoteEvent(t=t, n=Pitch(98), L=60, v=96, tk=1, ch=10))  # 16th Hi-Hats
            if s16 in (4, 12):
                disco_src.append(NoteEvent(t=t, n=Pitch(97), L=60, v=96, tk=1, ch=10))  # Backbeat Snares
    flipped, disco_meta, n_bars = td.apply_disco_flip_to_expert_drums(disco_src, tk=1, ch=10)
    assert n_bars == 2 and len(disco_meta) == 2
    anim_orig = td.generate_drum_avatar_animations(disco_src, tk=1, ch=10)
    trk_save = EventList(td.build_drum_mix_text_events(tk=1, ch=10) + disco_meta + anim_orig + flipped, duration=9600)
    npz_p = tmp_path / "disco_grid.npz"
    bt = np.arange(0, 21, dtype=np.float64) * 0.5
    btk = np.arange(0, 21, dtype=np.int64) * 480
    # Deliberately omit Auto_Polished to exercise the unflip -> polish -> animate -> reflip path
    td.save_drums_to_grid_npz(str(npz_p), bt, btk, 120.0, trk_save, {"Drum_Dial": 5, "Playable_Gems": len(flipped)})
    reloaded, _ = td.load_cached_drums_from_npz(str(npz_p), auto_polish=True)
    assert reloaded is not None
    # Backbeat at 3840 + 480 = 4320 must still have flipped snare (98+110) AND snare animation (26-29), NOT tom anim (46-51)
    at_4320 = [int(e.n) for e in reloaded if isinstance(e, NoteEvent) and int(e.t) == 4320]
    assert 98 in at_4320 and 110 in at_4320
    assert any(26 <= p <= 29 for p in at_4320)
    assert not any(46 <= p <= 51 for p in at_4320)


def test_vocals_rbn_control_chars_phrase_split_and_buffer_guards() -> None:
    """Verify RBN control-char sanitization and phrase splitter/buffer non-overlap guards."""
    fmt = vh.LyricFormatter()
    norm = fmt.normalize_lyric_line("100% #1 $20 + ^ = well-known")
    for ch in ("#", "^", "%", "$", "+", "="):
        assert ch not in norm
    assert "well-known" in norm

    # Oversized > 5760t phrase with a '+' melisma at 6720 and hyphenated 'ba-' -> 'by' at 8640:
    # must NOT split immediately before '+' or immediately after 'ba-'
    tubes = [
        vh.VocalNoteTube(start_tick=3840, end_tick=4320, start_sec=4.0, end_sec=4.5, midi_pitch=60, lyric="Hold", phrase_id=0),
        vh.VocalNoteTube(start_tick=6720, end_tick=7200, start_sec=7.0, end_sec=7.5, midi_pitch=62, lyric="+", phrase_id=0),
        vh.VocalNoteTube(start_tick=7680, end_tick=8160, start_sec=8.0, end_sec=8.5, midi_pitch=64, lyric="ba-", phrase_id=0),
        vh.VocalNoteTube(start_tick=9600, end_tick=10080, start_sec=10.0, end_sec=10.5, midi_pitch=64, lyric="by", phrase_id=0),
        vh.VocalNoteTube(start_tick=11040, end_tick=11520, start_sec=11.5, end_sec=12.0, midi_pitch=65, lyric="now", phrase_id=0),
    ]
    spans = vh.build_phrase_markers_and_overdrive(tubes, global_bpm=120.0)
    # Check strictly non-overlapping MIDI 105 spans
    for i in range(len(spans) - 1):
        assert spans[i].end_tick < spans[i + 1].start_tick
    # Verify no phrase starts with '+' or ends with '-' / '='
    for sp in spans:
        in_sp = sorted([n for n in tubes if sp.start_tick <= n.start_tick and n.end_tick <= sp.end_tick], key=lambda x: x.start_tick)
        if in_sp:
            assert in_sp[0].lyric.strip() != "+"
            assert not in_sp[-1].lyric.strip().endswith(("-", "="))


def test_fetch_instruments_mb_url_transkun_stream_and_advisor_safety(tmp_path: Path, monkeypatch) -> None:
    """Verify MusicBrainz `inc` encoding, Transkun `.stream()` counting, preset vetoes, and malformed JSON safety."""
    captured_urls: list[str] = []

    class _FakeResp:
        status_code = 200

        def __init__(self, payload: dict[str, Any]):
            self._p = payload

        def json(self):
            return self._p

    def _fake_get(url: str, headers=None, timeout=None):
        captured_urls.append(url)
        if "/recording/?" in url:
            return _FakeResp({"recordings": [{"id": "rec-123", "title": '12" Mix', "artist-credit": [{"name": "Band"}]}]})
        return _FakeResp({"relations": [{"type": "instrument", "attributes": ["piano"]}]})

    monkeypatch.setattr(fi, "_throttle_musicbrainz", lambda: None)
    monkeypatch.setattr(fi.requests, "get", _fake_get)
    mb_res = fi.query_musicbrainz_instruments_and_tags("Band", '12" Mix')
    assert mb_res["ok"] is True
    assert mb_res["instruments"] == ["piano"]
    assert len(captured_urls) == 2
    assert "%2B" not in captured_urls[1]
    assert "artist-credits+releases+tags+artist-rels+work-rels" in captured_urls[1]

    # Transkun fingerprint: None when absent, positive count via .stream() when present
    s_dir = tmp_path / "tk_stems"
    s_dir.mkdir()
    fp_no_tk = fi.analyze_stem_instrument_fingerprint(str(s_dir))
    assert fp_no_tk["transkun_piano_notes"] is None

    sc_tk = (
        title("TK")
        & timesig(4, 4)
        & trackname("Piano", tk=1, ch=1)
        & tempo(120.0, duration=1920)
        & EventList([NoteEvent(t=480, n=Pitch(60), L=240, v=90, tk=1, ch=1) for _ in range(5)], duration=1920)
    )
    sc_tk.writesmf(str(s_dir / "_transkun_piano.mid"))
    fp_with_tk = fi.analyze_stem_instrument_fingerprint(str(s_dir))
    assert fp_with_tk["transkun_piano_notes"] == 5

    # Advisor schema: `None` and legacy `0` transkun_piano_notes must NOT disable strong piano veto; preset vetoes apply
    assert adv_schema._coerce_optional_bool("none") is None
    for tk_val in (None, 0):
        res_p = adv_schema.sanitize_and_veto_advice(
            {"hints": {"preset": "guitar_band_instrumental"}, "confidence": 0.90},
            stem_fp={
                "stem_dir_exists": True,
                "vocals_rms": 0.050,
                "piano_rms": 0.035,
                "other_rms": 0.010,
                "is_ghost_piano": False,
                "transkun_piano_notes": tk_val,
            },
        )
        assert "preset" not in res_p["chart_hints"]
        assert "keys" not in res_p["chart_hints"]
        assert len(res_p["vetoes"]) >= 2

    # Malformed JSON must raise ValueError instead of silently wiping chart_hints.json
    bad_json = tmp_path / "chart_hints.json"
    bad_json.write_text("{ malformed json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON"):
        advisor._load_or_init_json(str(bad_json), {"songs": {}})


def test_auditor_tracks_stream_sync_drift_and_utf8_lockfile(tmp_path: Path) -> None:
    """Verify `auditor` handles `pt.Tracks` via `.stream()`, zero sync block drift, and clean UTF-8 lockfile."""
    # 1. `pt.readsmf()` returns `pt.Tracks` — `audit_instrument_chart_and_difficulties` must not fail or misread notes
    sc = (
        title("TracksTest")
        & timesig(4, 4)
        & trackname("PART GUITAR", tk=1, ch=1)
        & tempo(120.0, duration=7680)
        & EventList([NoteEvent(t=3840 + i * 480, n=Pitch(96 + (i % 5)), L=60, v=96, tk=1, ch=1) for i in range(4)], duration=7680)
    )
    mid_p = tmp_path / "tracks.mid"
    sc.writesmf(str(mid_p))
    loaded_tracks = pt.readsmf(str(mid_p))
    rep = auditor.audit_instrument_chart_and_difficulties(loaded_tracks)
    assert rep["human_feel_status"] == "unavailable"  # has_playable_notes is True (not forced to insufficient_data)

    # 2. 32-second 44.1 kHz impulse train across 4x 8-second blocks must show ~0ms sync bias (no 8-sample/block drift)
    sr = 44100
    n_s = sr * 32
    y = np.zeros((n_s, 2), dtype=np.float32)
    beat_times = np.arange(0, 64, dtype=np.float64) * 0.5  # 120 BPM
    for t_b in beat_times[8:]:
        i0 = int(round(t_b * sr))
        if i0 + 100 < n_s:
            y[i0 : i0 + 80, :] = 0.85
    sync_dir = tmp_path / "sync_pkg"
    sync_dir.mkdir()
    ogg_p = sync_dir / "drums.ogg"
    # Write PCM WAV payload into drums.ogg (libsndfile reads by header; avoids Windows libvorbis stack overflow)
    sf.write(str(ogg_p), y, sr, format="WAV", subtype="PCM_16")
    # Build matching MIDI grid at 120 BPM
    cond = td.build_dynamic_conductor(beat_times, 120.0, song_title="Sync32", track_headers=[("PART DRUMS", 1, 10)])
    d_evs = [MetaEvent(0, M_TRACKNAME, "PART DRUMS", tk=1)] + [
        NoteEvent(t=int(bi * 480), n=Pitch(96), L=60, v=96, tk=1, ch=10) for bi in range(8, 60)
    ]
    sync_mid = sync_dir / "notes.mid"
    (cond & EventList(d_evs, duration=30720)).writesmf(str(sync_mid))
    sync_rep = auditor._measure_audio_transient_sync(str(sync_mid), pt.readsmf(str(sync_mid)))
    assert sync_rep is not None
    assert abs(float(sync_rep["bias_ms"])) < 5.0
    assert float(sync_rep["median_ms"]) < 5.0

    # 3. Clean UTF-8 requirements-lock.txt without file:/// URIs or banned legacy packages
    lock_txt = (REPO_ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
    assert "file:///" not in lock_txt
    for banned in ("basic-pitch", "onnxruntime", "audio-separator", "pygame"):
        assert banned not in lock_txt.lower()
