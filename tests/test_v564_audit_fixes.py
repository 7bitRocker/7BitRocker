"""
Milestone 1 (`v5.6.4`) Regression Tests — Multi-Target Output, P0 Bug Fixes & Honest Telemetry.
"""

from __future__ import annotations

import csv
import io
import json
import os

import numpy as np
import pytest
import pytakt as pt
import soundfile as sf
from pytakt import EventList, M_TEXT, M_TRACKNAME, MetaEvent, NoteEvent, Pitch

import auditor
import autocharter as ac
import charting_rules_and_profiles as crp
import fetch_instruments as fi
import fetch_lyrics as fl
import guitar_and_bass as gab
import human_feel_coach as hfc
import package_song as pkg
import scoreboard_reporter as sr_rep
import vocals_and_harmonies as vh


def _make_base_band_score(total_bars: int = 16, bpm: float = 120.0) -> EventList:
    """Build a valid multi-track Stage-3 Format-1 EventList with Guitar, Bass, and Drums."""
    end_tick = total_bars * 1920
    evs: list = [
        MetaEvent(0, M_TRACKNAME, "CONDUCTOR", tk=0),
        pt.TempoEvent(0, bpm, tk=0),
        MetaEvent(0, pt.M_TIMESIG, (4, 2, 24, 8), tk=0),
        MetaEvent(0, M_TRACKNAME, "PART GUITAR", tk=1),
        MetaEvent(0, M_TRACKNAME, "PART BASS", tk=2),
        MetaEvent(0, M_TRACKNAME, "PART DRUMS", tk=3),
    ]
    # Add YARG [ld_range_shift] text marker on Guitar to verify rb3 strips vs yarg preserves
    evs.append(MetaEvent(3840, M_TEXT, "[ld_range_shift 1 1 4]", tk=1))
    for bar in range(2, total_bars - 1):
        b0 = bar * 1920
        for step in range(4):
            t_ev = b0 + step * 480
            lane = step % 3
            for base_p in (60, 72, 84, 96):
                p_g = base_p + lane
                evs.append(NoteEvent(t=t_ev, n=Pitch(p_g), L=60, v=96, tk=1, ch=1))
                evs.append(NoteEvent(t=t_ev, n=Pitch(p_g), L=60, v=96, tk=2, ch=2))
        # Extra 8th-note offbeats on Expert/Hard so difficulty counts follow realistic progression
        evs.append(NoteEvent(t=b0 + 240, n=Pitch(97), L=60, v=96, tk=1, ch=1))
        evs.append(NoteEvent(t=b0 + 240, n=Pitch(97), L=60, v=96, tk=2, ch=2))
        # Drums: Kick on beats 1 & 3 across Expert(96), Hard(84), Medium(72), Easy(60)
        for beat_off in (0, 960):
            t_k = b0 + beat_off
            evs.append(NoteEvent(t=t_k, n=Pitch(96), L=60, v=96, tk=3, ch=10))
            evs.append(NoteEvent(t=t_k, n=Pitch(84), L=60, v=96, tk=3, ch=10))
            evs.append(NoteEvent(t=t_k, n=Pitch(72), L=60, v=96, tk=3, ch=10))
            evs.append(NoteEvent(t=t_k, n=Pitch(60), L=60, v=96, tk=3, ch=10))
        # Hi-hat on Expert/Hard (beats 1, 2, 3, 4 on Expert; beats 1, 3 on Hard)
        for beat_off in (0, 480, 960, 1440):
            evs.append(NoteEvent(t=b0 + beat_off, n=Pitch(98), L=60, v=96, tk=3, ch=10))
        for beat_off in (0, 960):
            evs.append(NoteEvent(t=b0 + beat_off, n=Pitch(86), L=60, v=96, tk=3, ch=10))
        # Snare on beats 2 & 4
        for beat_off in (480, 1440):
            t_s = b0 + beat_off
            evs.append(NoteEvent(t=t_s, n=Pitch(97), L=60, v=96, tk=3, ch=10))
            evs.append(NoteEvent(t=t_s, n=Pitch(85), L=60, v=96, tk=3, ch=10))
            evs.append(NoteEvent(t=t_s, n=Pitch(73), L=60, v=96, tk=3, ch=10))
            evs.append(NoteEvent(t=t_s, n=Pitch(61), L=60, v=96, tk=3, ch=10))
    evs.sort(key=lambda e: (int(e.t), int(getattr(e, "tk", 0))))
    return EventList(evs, duration=end_tick)


def test_v564_multitarget_rb3_yarg_clonehero_and_job_parsing(tmp_path):
    """Verify --target rb3 (default strict), yarg (+[ld_range_shift]), and clonehero (+EVENTS lyrics)."""
    assert crp.PIPELINE_VERSION == "v6.2.0"
    assert crp.normalize_output_target(None) == "rb3"
    assert crp.normalize_output_target("YARG") == "yarg"
    assert crp.normalize_output_target("ch") == "clonehero"
    with pytest.raises(ValueError):
        crp.normalize_output_target("invalid_target")

    # SongChartJob boolean-string parsing fix ("false" must not evaluate True!)
    job = crp.SongChartJob.from_chart_hints(
        "test_song",
        {"guitar": "false", "auto_polish": "false", "auto_dial": "0", "target": "yarg"},
    )
    assert job.guitar is False
    assert job.auto_polish is False
    assert job.auto_dial is False
    assert job.target == "yarg"
    assert job.to_dict()["target"] == "yarg"
    assert job.to_chart_hints_entry()["target"] == "yarg"

    # Build synthetic vocal stem (16 clear syllable nuclei across 4 phrases) + LRC so Stage 5 activates
    sr = 22050
    dur_s = 32.0
    t_arr = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    y_vox = np.zeros_like(t_arr)
    for phrase_start in (4.0, 10.0, 16.0, 22.0):
        for syl_idx in range(4):
            seg_s = phrase_start + syl_idx * 0.75
            seg_e = seg_s + 0.45
            m = (t_arr >= seg_s) & (t_arr <= seg_e)
            f0 = 330.0 + 30.0 * syl_idx
            y_vox[m] = (
                0.28 * np.sin(2.0 * np.pi * f0 * t_arr[m])
                + 0.14 * np.sin(2.0 * np.pi * (2.0 * f0) * t_arr[m])
                + 0.07 * np.sin(2.0 * np.pi * (3.0 * f0) * t_arr[m])
            ).astype(np.float32)
    y_other = (0.04 * np.sin(2.0 * np.pi * 110.0 * t_arr)).astype(np.float32)
    stem_dir = tmp_path / "stems"
    stem_dir.mkdir()
    sf.write(str(stem_dir / "vocals.wav"), np.column_stack([y_vox, y_vox]), sr, subtype="PCM_16")
    sf.write(str(stem_dir / "other.wav"), np.column_stack([y_other, y_other]), sr, subtype="PCM_16")
    (stem_dir / "lyrics.lrc").write_text(
        "[00:04.00] Hello world to-day\n"
        "[00:10.00] Sing a clear line\n"
        "[00:16.00] Keep the beat strong\n"
        "[00:22.00] End on the bar\n",
        encoding="utf-8",
    )

    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480

    # 1. Default RB3 target: 0 Clone Hero EVENTS lyrics, 0 [ld_range_shift], passes rb3 audit
    score_rb3, sum_rb3 = pkg.build_drum_fills_events_and_beat(
        _make_base_band_score(16),
        beat_times,
        beat_ticks,
        stem_dir=str(stem_dir),
        global_bpm=120.0,
        song_title="TargetTest",
        target="rb3",
    )
    ev_texts_rb3 = [
        str(e.value)
        for e in score_rb3.stream()
        if getattr(e, "mtype", None) == M_TEXT and int(getattr(e, "tk", -1)) == sum_rb3["events_tk"]
    ]
    assert not any(tx in ("[phrase_start]", "[phrase_end]") or tx.startswith("[lyric ") for tx in ev_texts_rb3)
    assert not any("[prc_horn_solo]" in tx for tx in ev_texts_rb3)
    gtr_texts_rb3 = [
        str(e.value)
        for e in score_rb3.stream()
        if getattr(e, "mtype", None) == M_TEXT and int(getattr(e, "tk", -1)) == 1
    ]
    assert not any("ld_range_shift" in tx for tx in gtr_texts_rb3)
    mid_rb3 = str(tmp_path / "rb3.mid")
    score_rb3.writesmf(mid_rb3)
    assert auditor.audit_chart(mid_rb3, target="rb3") is True

    # 2. YARG target: preserves [ld_range_shift], 0 Clone Hero EVENTS lyrics, passes yarg audit (fails strict rb3)
    score_yarg, sum_yarg = pkg.build_drum_fills_events_and_beat(
        _make_base_band_score(16),
        beat_times,
        beat_ticks,
        stem_dir=str(stem_dir),
        global_bpm=120.0,
        song_title="TargetTest",
        target="yarg",
    )
    gtr_texts_yarg = [
        str(e.value)
        for e in score_yarg.stream()
        if getattr(e, "mtype", None) == M_TEXT and int(getattr(e, "tk", -1)) == 1
    ]
    assert any("ld_range_shift" in tx for tx in gtr_texts_yarg)
    mid_yarg = str(tmp_path / "yarg.mid")
    score_yarg.writesmf(mid_yarg)
    assert auditor.audit_chart(mid_yarg, target="yarg") is True
    assert auditor.compute_carv_scorecard(score_yarg, target="rb3")["all_ok"] is False

    # 3. Clone Hero target: mirrors [phrase_start]/[lyric ...] on EVENTS, passes clonehero audit (fails strict rb3)
    score_ch, sum_ch = pkg.build_drum_fills_events_and_beat(
        _make_base_band_score(16),
        beat_times,
        beat_ticks,
        stem_dir=str(stem_dir),
        global_bpm=120.0,
        song_title="TargetTest",
        target="clonehero",
    )
    ev_texts_ch = [
        str(e.value)
        for e in score_ch.stream()
        if getattr(e, "mtype", None) == M_TEXT and int(getattr(e, "tk", -1)) == sum_ch["events_tk"]
    ]
    assert "[phrase_start]" in ev_texts_ch
    assert any(tx.startswith("[lyric ") for tx in ev_texts_ch)
    mid_ch = str(tmp_path / "ch.mid")
    score_ch.writesmf(mid_ch)
    assert auditor.audit_chart(mid_ch, target="clonehero") is True
    assert auditor.compute_carv_scorecard(score_ch, target="rb3")["all_ok"] is False


def test_v564_drum_activation_lanes_retain_kicks_and_hard_3limb():
    """Verify H/M/E kicks inside MIDI 120-124 activation lanes are NOT deleted and Hard 3-limb hits are legal."""
    base_score = _make_base_band_score(16)
    beat_times = np.arange(0, 65, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, 65, dtype=np.int64) * 480

    final_score, summary = pkg.build_drum_fills_events_and_beat(
        base_score,
        beat_times,
        beat_ticks,
        stem_dir=None,
        global_bpm=120.0,
        song_title="DrumFillKickTest",
        force_instrumental=True,
        target="rb3",
    )
    assert summary["drum_fills"] >= 1
    fill_spans = [
        (int(ev.t), int(ev.t + ev.L))
        for ev in final_score.stream()
        if isinstance(ev, NoteEvent) and int(ev.tk) == 3 and int(ev.n) == 120
    ]
    assert fill_spans
    fs, fe = fill_spans[0]
    for kick_p in (96, 84, 72, 60):
        kicks_in_lane = [
            ev
            for ev in final_score.stream()
            if isinstance(ev, NoteEvent) and int(ev.tk) == 3 and int(ev.n) == kick_p and fs <= int(ev.t) < fe
        ]
        assert len(kicks_in_lane) >= 2, f"Expected kicks (MIDI {kick_p}) retained inside 120-124 lane [{fs}, {fe})"

    assert auditor._is_illegal_chord("PART DRUMS", "Hard", [0, 1, 2]) is False
    assert auditor._is_illegal_chord("PART DRUMS", "Hard", [0, 1, 2, 4]) is True
    assert auditor._is_illegal_chord("PART DRUMS", "Medium", [0, 1, 2]) is True
    assert auditor.compute_carv_scorecard(final_score, target="rb3")["all_ok"] is True
    assert auditor.audit_instrument_chart_and_difficulties(final_score, target="rb3")["all_ok"] is True


def test_v564_vocal_sentinel_od_gap_and_harm1_sync():
    """Verify consonant-gap sentinel fix, finalized >=0.60s Vocal OD gaps, and PART VOCALS/HARM1 OD parity."""
    # 1. Consonant-gap bridging in detect_active_vocal_phrases (0.20s silent consonant dip must bridge into 1 phrase)
    sr = vh.SR
    dur_s = 8.0
    t_arr = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    y_form = np.zeros_like(t_arr)
    for s0, s1 in ((3.0, 4.0), (4.20, 5.20)):
        m = (t_arr >= s0) & (t_arr <= s1)
        y_form[m] = (0.30 * np.sin(2.0 * np.pi * 300.0 * t_arr[m])).astype(np.float32)
    phrases = vh.detect_active_vocal_phrases(y_form, sr=sr, min_rest_sec=0.38)
    assert len(phrases) == 1, f"Expected 0.20s consonant dip bridged into 1 phrase, got {phrases}"

    # 2. Finalized Track-0 OD gap check: tight phrases (only 0.30s apart after snapping) must NOT get OD
    beat_times = np.arange(0, 81, dtype=np.float64) * 0.5  # 120 BPM (480t = 0.50s)
    beat_ticks = np.arange(0, 81, dtype=np.int64) * 480
    tight_tubes: list[vh.VocalNoteTube] = []
    for p_i in range(6):
        # Place each phrase 1920t apart with note ending at +1560t -> strong-beat snap pushes end to +1680t (only 240t = 0.25s gap)
        base_t = 3840 + p_i * 1920
        tight_tubes.append(
            vh.VocalNoteTube(
                lyric="La",
                midi_pitch=60,
                start_sec=base_t / 960.0,
                end_sec=(base_t + 1500) / 960.0,
                phrase_id=p_i,
                unpitched=False,
                start_tick=base_t,
                end_tick=base_t + 1500,
            )
        )
    spans = vh.build_phrase_markers_and_overdrive(
        tight_tubes,
        global_bpm=120.0,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
    )
    for idx_s, sp in enumerate(spans):
        if sp.is_overdrive and idx_s + 1 < len(spans):
            gap_s = float(np.interp(spans[idx_s + 1].start_tick, beat_ticks, beat_times)) - float(
                np.interp(sp.end_tick, beat_ticks, beat_times)
            )
            assert gap_s >= 0.60, f"Vocal OD phrase {idx_s} violated >=0.60s rest gap ({gap_s:.3f}s)"

    # 3. Auditor catches <0.60s Vocal OD gap & PART VOCALS / HARM1 OD desync
    bad_vox = EventList(
        [
            MetaEvent(0, M_TRACKNAME, "CONDUCTOR", tk=0),
            pt.TempoEvent(0, 120.0, tk=0),
            MetaEvent(0, M_TRACKNAME, "PART VOCALS", tk=1),
            NoteEvent(3840, Pitch(105), 1680, 100, tk=1, ch=4),
            NoteEvent(3840, Pitch(116), 1680, 100, tk=1, ch=4),  # only 240t = 0.25s before next phrase at 5760!
            NoteEvent(3900, Pitch(60), 480, 100, tk=1, ch=4),
            MetaEvent(3900, pt.M_LYRIC, "Hi", tk=1),
            NoteEvent(5760, Pitch(105), 960, 100, tk=1, ch=4),
            NoteEvent(5820, Pitch(62), 480, 100, tk=1, ch=4),
            MetaEvent(5820, pt.M_LYRIC, "There", tk=1),
        ],
        duration=7680,
    )
    v_errs = auditor.audit_vocal_tracks(bad_vox)
    assert any("0.60s" in e for e in v_errs), f"Expected <0.60s OD gap error, got {v_errs}"


def test_v564_fetch_lyrics_and_fetch_instruments_fixes(monkeypatch, tmp_path):
    """Verify fetch_lyrics List NameError fix, duration ranking, and fetch_instruments MB throttling + cache hygiene."""
    # 1. strip_lrc_timestamps_to_text must NOT raise NameError
    plain = fl.strip_lrc_timestamps_to_text("[ar:Artist]\n[00:10.50] Hello <00:10.80>world\n[00:14.00] Second line\n")
    assert plain == "Hello world\nSecond line"

    # 2. query_lrclib ranks /api/search by closest duration match
    def _fake_get_json(url, retries=1, timeout=4.0):
        if "/api/get" in url:
            return {"trackName": "Wrong Song Entirely", "artistName": "Nobody", "syncedLyrics": "[00:01.00] Bad"}
        return [
            {"trackName": "My Track", "artistName": "My Artist", "albumName": "Live", "duration": 260.0, "syncedLyrics": "[00:01.00] Live"},
            {"trackName": "My Track", "artistName": "My Artist", "albumName": "Studio", "duration": 210.0, "syncedLyrics": "[00:01.00] Studio"},
        ]

    monkeypatch.setattr(fl, "_http_get_json", _fake_get_json)
    rec = fl.query_lrclib("My Artist", "My Track", album="", duration_sec=211.0)
    assert rec is not None and rec["albumName"] == "Studio"

    # 3. fetch_instruments User-Agent matches PIPELINE_VERSION & transient HTTP errors don't poison cache
    assert crp.PIPELINE_VERSION.lstrip("v") in fi.USER_AGENT
    sleeps: list[float] = []
    monkeypatch.setattr(fi.time, "sleep", lambda s: sleeps.append(float(s)))
    fi._LAST_MB_REQUEST_TS = fi.time.monotonic()
    fi._throttle_musicbrainz(min_interval_sec=1.1)
    assert sleeps and sleeps[0] > 0.5

    cache_p = tmp_path / "inst_cache.json"
    monkeypatch.setattr(fi, "INSTRUMENT_CACHE_PATH", str(cache_p))
    monkeypatch.setattr(fi, "query_itunes_metadata", lambda *a, **kw: {"ok": False, "error": "timeout"})
    monkeypatch.setattr(fi, "query_musicbrainz_instruments_and_tags", lambda *a, **kw: {"ok": False, "error": "503", "transient_error": True})
    fi.discover_song_instruments("TransientTest", stems_root=str(tmp_path), offline=False)
    assert not cache_p.exists() or "TransientTest" not in json.loads(cache_p.read_text(encoding="utf-8"))


def test_v564_honest_telemetry_bass_rules_packaging_and_lead_in(tmp_path):
    """Verify Bass rule alignment, honest Human Flow, dial step-up cap, BEAT/preview_start_time, CSV escaping, and atomic lead-in."""
    # 1. PART BASS chord legality aligned with DIFFICULTY_REDUCTION_PROFILES
    assert crp.is_legal_5lane_chord("PART BASS", "EXPERT", [0, 2]) is True
    assert crp.is_legal_5lane_chord("PART BASS", "EXPERT", [0, 3]) is False
    assert crp.is_legal_5lane_chord("PART BASS", "HARD", [0, 2]) is False
    assert crp.is_legal_5lane_chord("PART BASS", "MEDIUM", [0, 1]) is False

    # 2. Honest Human Flow % & scoreboard aggregation exclude Riff: insufficient_data
    summary = sr_rep._compute_library_health_stats(
        [
            {"status": "PASS", "transition_familiarity": 0.90, "human_flow_cell": "88.0% (Riff: 85.0%)", "riff_lock_cell": "2 locked / 1 smoothed"},
            {"status": "PASS", "transition_familiarity": 0.95, "human_flow_cell": "Ergo: 100.0% (Riff: insufficient_data)", "riff_lock_cell": "0 locked / 0 smoothed"},
        ]
    )
    assert abs(summary["mean_human_flow_pct"] - 88.0) < 1e-6

    # 3. Source= regex preserves parenthesized names + dashboard card finds `- [Bar ` checkpoints
    parsed_sc = sr_rep._parse_scorecard_text(
        "Stage 5 Vocals/Harmonies : PART VOCALS=50 notes (10 phrases, 2 OD, HARM1=0, HARM2=0, Source=Tier 4 (Acoustic Fallback))\n"
    )
    assert parsed_sc["lyric_tier"] == "Tier 4 (Acoustic Fallback)"

    card_dir = tmp_path / "card_pkg"
    card_dir.mkdir()
    (card_dir / "CHARTER_NOTES.md").write_text(
        "## 3. Moonscraper / YARG Review Checkpoints\n"
        "- [Bar 5–8 | 0:12 | PART GUITAR] Anchor Whiplash\n",
        encoding="utf-8",
    )
    card_txt = sr_rep.format_charter_dashboard_card(str(card_dir), song_id="Test")
    assert "1 checkpoint(s) -> CHARTER_NOTES.md" in card_txt

    # 4. Calibrate dial never triggers Phantom Grind on stem_rms_env=None and never steps dial 9 -> 7 upward
    bt_t = np.arange(0, 65, dtype=np.float64) * 0.5
    bt_k = np.arange(0, 65, dtype=np.int64) * 480
    dense_evs = [{"tick": 3840 + i * 120, "lanes": [0], "L": 60} for i in range(60)]
    new_d, reason = hfc.calibrate_instrument_dial_closed_loop(
        stem_rms_env=None,
        other_rms_env=None,
        compiled_events=dense_evs,
        current_dial=9,
        instrument="BASS",
        duration_sec=32.0,
        beat_times=bt_t,
        beat_ticks=bt_k,
    )
    assert new_d >= 9, f"Expected dial >= 9 (never stepping down from 9 to 7), got {new_d} ({reason})"

    # 5. preview_start_time clamped on short tracks
    ini_dir = tmp_path / "short_ini"
    ini_dir.mkdir()
    ini_p, _ = pkg.write_song_ini(
        out_dir=str(ini_dir),
        song_length_ms=30000,
        name="Short",
        artist="Tester",
        album="EP",
        genre="Rock",
        year="2026",
    )
    assert "preview_start_time = 10000\n" in open(ini_p, "r", encoding="utf-8").read()

    # 6. ensure_universal_lead_in_pad defaults to 3.65s and NEVER mutates external mix_wav in place
    sr_l = 22050
    y_sig = (0.30 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr_l * 6, dtype=np.float32) / sr_l)).astype(np.float32)
    ext_mix = tmp_path / "external_source.wav"
    sf.write(str(ext_mix), np.column_stack([y_sig, y_sig]), sr_l, subtype="PCM_16")
    orig_mix_frames = sf.info(str(ext_mix)).frames
    s_dir = tmp_path / "stems_365"
    s_dir.mkdir()
    for fn in ("drums.wav", "bass.wav", "guitar.wav", "piano.wav", "vocals.wav", "other.wav"):
        sf.write(str(s_dir / fn), np.column_stack([y_sig, y_sig]), sr_l, subtype="PCM_16")
    pad_s = ac.ensure_universal_lead_in_pad(str(s_dir), str(ext_mix))
    assert pad_s >= 3.55
    assert sf.info(str(ext_mix)).frames == orig_mix_frames, "External source mix_wav must NEVER be mutated in place"
    assert (s_dir / "mix_padded.wav").is_file()

    # 7. --parts keys overrides keyless profile to keys_enabled=True
    res_h = gab.resolve_song_chart_hints(
        song_id="AnySong",
        title="AnySong",
        hints_map={},
        cli_profile="guitar_band_no_keys",
        cli_parts="guitar,keys",
    )
    assert res_h["keys_enabled"] is True
