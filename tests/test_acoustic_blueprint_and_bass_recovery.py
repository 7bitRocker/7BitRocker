import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import guitar_and_bass as gab
import bass_charter as bc
import human_feel_coach as hfc


def _make_pulsed_sine(sr: int, dur_sec: float, freq_hz: float, amp: float = 0.14, pulse_hz: float = 2.0) -> np.ndarray:
    t = np.arange(int(round(dur_sec * sr)), dtype=np.float64) / float(sr)
    # Periodic bass plucks with crisp decay envelopes
    phase = (t * pulse_hz) % 1.0
    env = np.exp(-3.5 * phase)
    return (amp * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_build_acoustic_song_blueprint_detects_bass_in_guitar_and_respects_guards():
    """Verify Pre-Chart Acoustic Blueprint detects bass-in-guitar misrouting on active-bass songs
    and rejects short 4-bar drumless breaks and rhythm_split acoustic tracks."""
    sr = 11025
    # 40 bars at 120 BPM (2.0s/bar = 80s + 4s lead-in = 84s)
    n_bars = 40
    beat_times = 4.0 + np.arange(0, n_bars * 4 + 1, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480
    total_samples = int(round((beat_times[-1] + 2.0) * sr))

    y_bass = np.zeros(total_samples, dtype=np.float32)
    y_guitar = np.zeros(total_samples, dtype=np.float32)
    y_drums = np.zeros(total_samples, dtype=np.float32)

    def _bar_slice(b0: int, b1: int) -> slice:
        return slice(int(beat_times[b0 * 4] * sr), int(beat_times[b1 * 4] * sr))

    # Active bass in bars 0..11 and 24..39 (28/40 = 70% bars, RMS ~ 0.10)
    for b0, b1 in ((0, 12), (24, 40)):
        sl = _bar_slice(b0, b1)
        dur = (sl.stop - sl.start) / float(sr)
        y_bass[sl] = _make_pulsed_sine(sr, dur, 98.0, amp=0.18)[: sl.stop - sl.start]
        # Bright guitar (440 Hz)
        y_guitar[sl] = _make_pulsed_sine(sr, dur, 440.0, amp=0.14)[: sl.stop - sl.start]
        y_drums[sl] = _make_pulsed_sine(sr, dur, 180.0, amp=0.08)[: sl.stop - sl.start]

    # Bars 12..23 (12 bars): bass.wav muted to silence while guitar.wav carries warm 98 Hz (G2) bass!
    sl_mis = _bar_slice(12, 24)
    dur_mis = (sl_mis.stop - sl_mis.start) / float(sr)
    y_guitar[sl_mis] = (
        _make_pulsed_sine(sr, dur_mis, 98.0, amp=0.16)[: sl_mis.stop - sl_mis.start]
        + _make_pulsed_sine(sr, dur_mis, 440.0, amp=0.08)[: sl_mis.stop - sl_mis.start]
    )
    y_drums[sl_mis] = _make_pulsed_sine(sr, dur_mis, 180.0, amp=0.08)[: sl_mis.stop - sl_mis.start]

    bp = gab.build_acoustic_song_blueprint(
        stem_dir=None,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        routing={"bass_mode": "standard"},
        sr=sr,
        hop_length=256,
        y_bass=y_bass,
        y_guitar=y_guitar,
        y_drums=y_drums,
    )
    assert "bass_in_guitar_recovery" in bp["active_rules"]
    assert len(bp["bass_in_guitar_bars"]) >= 10
    assert all(11 <= b <= 24 for b in bp["bass_in_guitar_bars"])
    assert len(bp["summary"]["bass_in_guitar_spans"]) >= 1

    # Guard 1: rhythm_split must never trigger bass_in_guitar_recovery
    bp_rs = gab.build_acoustic_song_blueprint(
        stem_dir=None,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        routing={"bass_mode": "rhythm_split"},
        sr=sr,
        hop_length=256,
        y_bass=y_bass,
        y_guitar=y_guitar,
        y_drums=y_drums,
    )
    assert bp_rs["bass_in_guitar_bars"] == []

    # Guard 2: short 4-bar drumless break must not trigger bass_in_guitar_recovery (protects Fresh Snow)
    y_bass_short = y_bass.copy()
    y_drums_short = y_drums.copy()
    sl_keep = _bar_slice(12, 20)
    y_bass_short[sl_keep] = _make_pulsed_sine(sr, (sl_keep.stop - sl_keep.start) / float(sr), 98.0, amp=0.18)[: sl_keep.stop - sl_keep.start]
    sl_4bar = _bar_slice(20, 24)
    y_drums_short[sl_4bar] = 0.0
    bp_short = gab.build_acoustic_song_blueprint(
        stem_dir=None,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        routing={"bass_mode": "standard"},
        sr=sr,
        hop_length=256,
        y_bass=y_bass_short,
        y_guitar=y_guitar,
        y_drums=y_drums_short,
    )
    assert bp_short["bass_in_guitar_bars"] == []


def test_recover_misrouted_bass_from_guitar_extracts_true_sub180_pitches_cleanly():
    """Verify `recover_misrouted_bass_from_guitar` recovers pulsed G2/A2 (98/110 Hz) bass lines
    strictly inside misrouted bars as is_true_bass=True with >= 240t spacing."""
    sr = bc.CQT_SR
    n_bars = 24
    beat_times = 4.0 + np.arange(0, n_bars * 4 + 1, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480
    total_samples = int(round((beat_times[-1] + 2.0) * sr))
    y_guitar = np.zeros(total_samples, dtype=np.float32)

    # Real bass events in bars 0..5 and 16..23 (28 true bass notes >= 20 guard)
    real_bass = []
    for m in list(range(0, 6)) + list(range(16, 24)):
        for b in (0, 2):
            real_bass.append(
                {
                    "tick": m * 1920 + b * 480,
                    "tick_raw": float(m * 1920 + b * 480),
                    "pitches": [41],
                    "raw_dur": 480,
                    "rel_offset": 3,
                    "strength": 1.0,
                    "attack_rms": 0.12,
                    "is_true_bass": True,
                }
            )

    # Misrouted bars 6..15: bars 6..10 play pulsed G2 (98 Hz = MIDI 43), bars 11..15 play pulsed A2 (110 Hz = MIDI 45)
    for b0, b1, freq in ((6, 11, 98.0), (11, 16, 110.0)):
        i0 = int(beat_times[b0 * 4] * sr)
        i1 = int(beat_times[b1 * 4] * sr)
        y_guitar[i0:i1] = (
            _make_pulsed_sine(sr, (i1 - i0) / float(sr), freq, amp=0.16, pulse_hz=2.0)[: i1 - i0]
            + _make_pulsed_sine(sr, (i1 - i0) / float(sr), 440.0, amp=0.06, pulse_hz=4.0)[: i1 - i0]
        )

    combined, stats = bc.recover_misrouted_bass_from_guitar(
        bass_events=real_bass,
        misrouted_bars=list(range(6, 16)),
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        y_guitar=y_guitar,
        sr=sr,
        ticks_per_beat=480,
        beats_per_bar=4,
    )
    assert stats["recovered_notes"] >= 16
    assert stats["recovered_bars"] >= 8

    rec_evs = [e for e in combined if e.get("is_misrouted_bass", False)]
    assert len(rec_evs) == stats["recovered_notes"]
    assert all(e["is_true_bass"] is True and e["is_guitar_crossover"] is False for e in rec_evs)
    # Check pitch accuracy: G2 (~43) in bars 6..10 and A2 (~45) in bars 11..15
    p_g2 = [e["pitches"][0] for e in rec_evs if 6 * 1920 <= e["tick"] < 11 * 1920]
    p_a2 = [e["pitches"][0] for e in rec_evs if 11 * 1920 <= e["tick"] < 16 * 1920]
    assert p_g2 and abs(float(np.median(p_g2)) - 43.0) <= 1.0
    assert p_a2 and abs(float(np.median(p_a2)) - 45.0) <= 1.0
    # Verify strictly >= 240t spacing across all combined notes
    ticks_all = [int(e["tick"]) for e in sorted(combined, key=lambda x: int(x["tick"]))]
    assert all((ticks_all[i + 1] - ticks_all[i]) >= 240 for i in range(len(ticks_all) - 1))


def test_integrate_long_drought_bass_companion_allocates_budget_proportionally_across_runs():
    """When intro + multiple mid-song droughts exceed the 35% companion cap, an intro drought must
    never consume 100% of the budget and starve mid-song droughts to zero notes."""
    bar_ticks = 1920
    n_bars = 120
    beat_times = 4.0 + np.arange(0, n_bars * 4 + 1, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480

    # Real bass in bars 30..44 (15 bars * 4 = 60 notes) and 85..99 (15 bars * 4 = 60 notes) -> 120 real notes
    # 35% cap -> floor((0.35 / 0.65) * 120) = 64 companion notes max across:
    #   Intro drought: bars 2..29 (28 bars * 4 = 112 candidate notes > 64!)
    #   Mid drought 1: bars 45..84 (40 bars * 4 = 160 candidate notes)
    #   Mid drought 2: bars 100..118 (19 bars * 4 = 76 candidate notes)
    real_bass = []
    for m in list(range(30, 45)) + list(range(85, 100)):
        for b in range(4):
            real_bass.append(
                {
                    "tick": m * bar_ticks + b * 480,
                    "tick_raw": float(m * bar_ticks + b * 480),
                    "pitches": [40],
                    "raw_dur": 360,
                    "rel_offset": 3,
                    "strength": 1.0,
                    "attack_rms": 0.6,
                    "is_true_bass": True,
                }
            )

    guitar_evs = []
    for m in range(2, n_bars):
        for b in range(4):
            guitar_evs.append(
                {
                    "tick": m * bar_ticks + b * 480,
                    "tick_raw": float(m * bar_ticks + b * 480),
                    "pitches": [52, 59],
                    "raw_dur": 360,
                    "rel_offset": 3,
                    "strength": 1.0,
                    "attack_rms": 0.7,
                }
            )

    out, stats = bc.integrate_long_drought_bass_companion(
        bass_events=real_bass,
        guitar_events=guitar_evs,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        guitar_gem_count=800,
    )
    comp = [e for e in out if e.get("is_guitar_crossover", False)]
    assert len(comp) == 64  # exact 35% cap
    intro_c = [e for e in comp if e["tick"] < 30 * bar_ticks]
    mid1_c = [e for e in comp if 45 * bar_ticks <= e["tick"] < 85 * bar_ticks]
    mid2_c = [e for e in comp if e["tick"] >= 100 * bar_ticks]
    # All three runs must receive substantial proportional shares (previously intro ate all 64 and mid1/mid2 got 0!)
    assert len(intro_c) >= 15
    assert len(mid1_c) >= 20
    assert len(mid2_c) >= 8


def test_charter_notes_md_renders_acoustic_blueprint(tmp_path):
    """Verify CHARTER_NOTES.md renders the Pre-Chart Acoustic Blueprint section cleanly."""
    pol = {
        "locked_windows_count": 2,
        "snapped_notes_count": 10,
        "smoothed_notes_count": 1,
        "acoustic_blueprint": {
            "song_archetype": "post_rock_crescendo",
            "active_rules": ["bass_in_guitar_recovery", "macro_crescendo_climax"],
            "bass_in_guitar_bar_count": 130,
            "bass_in_guitar_spans": [[9, 44], [54, 91]],
            "compressed_wall_bar_count": 46,
            "compressed_wall_spans": [[246, 291]],
            "quiet_valley_bar_count": 40,
            "quiet_valley_spans": [[214, 244]],
        },
    }
    feel = {
        "status": "ok",
        "analyzed_notes": 500,
        "musical_coverage": 0.92,
        "total_repeating_riffs": 10,
        "human_flow_score": 94.0,
        "strain_score": 98.0,
        "riff_consistency_score": 90.0,
        "human_flow_cell": "94.0% (Riff: 90.0%)",
        "riff_lock_cell": "2 locked / 1 smoothed",
        "friction_points": [],
        "recommendations": [],
    }
    md_path = hfc.write_charter_notes_md(str(tmp_path), "Test Post-Rock", pol, feel, {"diff_guitar": 2, "diff_bass": 2})
    txt = open(md_path, "r", encoding="utf-8").read()
    assert "Pre-Chart Acoustic Blueprint" in txt
    assert "post_rock_crescendo" in txt
    assert "Bass-in-Guitar Sub-180 Hz Recovery" in txt
    assert "Bars 54–91" in txt


def test_acoustic_blueprint_sub105_rejects_clean_guitar_and_guards_solo_intro():
    """Verify the 40-105 Hz sub-bass gate rejects lone clean guitar (147 Hz D3 / 220 Hz A3)
    even when 105-160 Hz energy is strong, and flags quiet solo-guitar intros before bar 18."""
    sr = 11025
    n_bars = 44
    beat_times = 4.0 + np.arange(0, n_bars * 4 + 1, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480
    total_samples = int(round((beat_times[-1] + 2.0) * sr))

    y_bass = np.zeros(total_samples, dtype=np.float32)
    y_guitar = np.zeros(total_samples, dtype=np.float32)
    y_drums = np.zeros(total_samples, dtype=np.float32)

    def _bar_slice(b0: int, b1: int) -> slice:
        return slice(int(beat_times[b0 * 4] * sr), int(beat_times[b1 * 4] * sr))

    # Bars 0..11 (12-bar quiet clean solo-guitar intro, 147 Hz D3 + 220 Hz A3, NO sub-105 Hz, NO drums)
    sl_intro = _bar_slice(0, 12)
    dur_i = (sl_intro.stop - sl_intro.start) / float(sr)
    y_guitar[sl_intro] = (
        _make_pulsed_sine(sr, dur_i, 147.0, amp=0.055)[: sl_intro.stop - sl_intro.start]
        + _make_pulsed_sine(sr, dur_i, 220.0, amp=0.045)[: sl_intro.stop - sl_intro.start]
    )

    # Bars 12..43: Full band enters with real bass (82 Hz E2), loud guitar (330 Hz), and drums
    sl_band = _bar_slice(12, 44)
    dur_b = (sl_band.stop - sl_band.start) / float(sr)
    y_bass[sl_band] = _make_pulsed_sine(sr, dur_b, 82.4, amp=0.18)[: sl_band.stop - sl_band.start]
    y_guitar[sl_band] = _make_pulsed_sine(sr, dur_b, 330.0, amp=0.22)[: sl_band.stop - sl_band.start]
    y_drums[sl_band] = _make_pulsed_sine(sr, dur_b, 180.0, amp=0.18)[: sl_band.stop - sl_band.start]

    bp = gab.build_acoustic_song_blueprint(
        stem_dir=None,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        routing={"bass_mode": "standard"},
        sr=sr,
        hop_length=256,
        y_bass=y_bass,
        y_guitar=y_guitar,
        y_drums=y_drums,
    )
    # 147 Hz clean guitar must NOT trigger bass_in_guitar_recovery!
    assert bp["bass_in_guitar_bars"] == []
    # Quiet solo-guitar intro (bars 0..11) MUST be flagged by solo_guitar_intro_guard!
    assert "solo_guitar_intro_guard" in bp["active_rules"]
    assert len(bp["solo_guitar_intro_bars"]) >= 10
    assert all(b < 12 for b in bp["solo_guitar_intro_bars"])

    # Verify integrate_long_drought_bass_companion respects exclude_intro_bars
    bar_ticks = 1920
    real_bass = [
        {"tick": m * bar_ticks + b * 480, "tick_raw": float(m * bar_ticks + b * 480), "pitches": [40], "raw_dur": 360, "attack_rms": 0.6, "is_true_bass": True}
        for m in range(12, 44)
        for b in (0, 2)
    ]
    guitar_evs = [
        {"tick": m * bar_ticks + b * 480, "tick_raw": float(m * bar_ticks + b * 480), "pitches": [52, 59], "raw_dur": 360, "attack_rms": 0.6}
        for m in range(2, 44)
        for b in range(4)
    ]
    out_guarded, st_guarded = bc.integrate_long_drought_bass_companion(
        bass_events=real_bass,
        guitar_events=guitar_evs,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        guitar_gem_count=400,
        exclude_intro_bars=bp["solo_guitar_intro_bars"],
    )
    assert st_guarded["intro_drought_runs"] == 0
    assert st_guarded["companion_notes"] == 0
    assert len(out_guarded) == len(real_bass)


def test_bass_companion_mid_only_and_part_rhythm_audit_and_song_ini(tmp_path):
    """Verify Option 3 (`allow_intro_drought=False`) keeps intros silent while keeping mid-song droughts,
    and Option 2 (`PART RHYTHM`) passes CARV audit and emits `diff_rhythm` in `song.ini`."""
    import auditor as aud
    import package_song as ps
    import pytakt as pt

    bar_ticks = 1920
    n_bars = 40
    beat_times = 4.0 + np.arange(0, n_bars * 4 + 1, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480

    # Real bass in bars 10..15 and 28..35 -> 10-bar intro drought + 12-bar mid drought
    real_bass = [
        {"tick": m * bar_ticks + b * 480, "tick_raw": float(m * bar_ticks + b * 480), "pitches": [40], "raw_dur": 360, "attack_rms": 0.6, "is_true_bass": True}
        for m in list(range(10, 16)) + list(range(28, 36))
        for b in (0, 2)
    ]
    guitar_evs = [
        {"tick": m * bar_ticks + b * 480, "tick_raw": float(m * bar_ticks + b * 480), "pitches": [52, 59], "raw_dur": 360, "attack_rms": 0.6}
        for m in range(2, n_bars)
        for b in range(4)
    ]

    out_mid, st_mid = bc.integrate_long_drought_bass_companion(
        bass_events=real_bass,
        guitar_events=guitar_evs,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        guitar_gem_count=400,
        allow_intro_drought=False,
    )
    assert st_mid["intro_drought_runs"] == 0
    assert st_mid["mid_drought_runs"] == 1
    comp_mid = [e for e in out_mid if e.get("is_guitar_crossover", False)]
    assert len(comp_mid) > 0
    assert all(int(e["tick"]) >= 16 * bar_ticks for e in comp_mid)

    # Verify PART RHYTHM CARV audit + write_song_ini diff_rhythm
    trks = [("PART GUITAR", 1, 1), ("PART RHYTHM", 2, 4), ("PART BASS", 3, 2)]
    cond = gab.build_dynamic_conductor(beat_times, 120.0, song_title="Test Twin", track_headers=trks)
    g_trk, _, _, _ = gab.build_guitar_5lane_track(guitar_evs[:40], beat_ticks=beat_ticks, global_bpm=120.0, tk=1, ch=1)
    r_trk, _, _, _ = gab.build_guitar_5lane_track(guitar_evs[:40], beat_ticks=beat_ticks, global_bpm=120.0, tk=2, ch=4)
    b_trk, _, _, _ = gab.build_bass_5lane_track(real_bass, beat_ticks=beat_ticks, global_bpm=120.0, tk=3, ch=2)
    score = cond & g_trk & r_trk & b_trk

    tiers = aud.compute_song_ini_difficulty_tiers(score)
    assert "diff_rhythm" in tiers and tiers["diff_rhythm"] >= 0
    carv = aud.compute_carv_scorecard(score, target="yarg")
    assert carv["all_ok"] is True
    assert any(r["instrument"] == "PART RHYTHM" and r["ok"] is True for r in carv["carv_rows"])

    ini_p, _ = ps.write_song_ini(
        out_dir=str(tmp_path),
        song_length_ms=90000,
        name="Test Twin",
        artist="Test",
        album="Test",
        genre="Rock",
        year="2003",
        active_tracks={"PART GUITAR", "PART RHYTHM", "PART BASS"},
        chart_score=score,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        diff_rhythm_override=2,
        target="yarg",
    )
    ini_txt = open(ini_p, "r", encoding="utf-8").read()
    assert "diff_rhythm = 2" in ini_txt

    # Without PART RHYTHM, diff_rhythm must NOT appear in song.ini
    tmp2 = tmp_path / "no_rhy"
    tmp2.mkdir()
    ini_p2, _ = ps.write_song_ini(
        out_dir=str(tmp2),
        song_length_ms=90000,
        name="Test Single",
        artist="Test",
        album="Test",
        genre="Rock",
        year="2003",
        active_tracks={"PART GUITAR", "PART BASS"},
        target="rb3",
    )
    assert "diff_rhythm" not in open(ini_p2, "r", encoding="utf-8").read()


def test_authentic_bass_mode_disables_companion_fill_and_auto_rhythm_split(tmp_path):
    """Authentic-bass mode (`allow_companion_fill=False` / `bass_companion_mode='off'`) adds zero guitar
    companion notes and prevents auto-inventing `rhythm_split` on bassless acoustic tracks."""
    import soundfile as sf

    bar_ticks = 1920
    n_bars = 40
    beat_times = 4.0 + np.arange(0, n_bars * 4 + 1, dtype=np.float64) * 0.5
    beat_ticks = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480

    real_bass = [
        {"tick": m * bar_ticks + b * 480, "tick_raw": float(m * bar_ticks + b * 480), "pitches": [40], "raw_dur": 360, "attack_rms": 0.6, "is_true_bass": True}
        for m in list(range(10, 16)) + list(range(28, 36))
        for b in (0, 2)
    ]
    guitar_evs = [
        {"tick": m * bar_ticks + b * 480, "tick_raw": float(m * bar_ticks + b * 480), "pitches": [52, 59], "raw_dur": 360, "attack_rms": 0.6}
        for m in range(2, n_bars)
        for b in range(4)
    ]

    # Confirm baseline with allow_companion_fill=True does add companion notes
    _, st_on = bc.integrate_long_drought_bass_companion(
        bass_events=real_bass,
        guitar_events=guitar_evs,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        guitar_gem_count=400,
        allow_companion_fill=True,
    )
    assert st_on["companion_notes"] > 0

    # With allow_companion_fill=False, zero companion notes are invented
    out_off, st_off = bc.integrate_long_drought_bass_companion(
        bass_events=real_bass,
        guitar_events=guitar_evs,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        guitar_gem_count=400,
        allow_companion_fill=False,
    )
    assert st_off["companion_notes"] == 0
    assert not any(e.get("is_guitar_crossover", False) for e in out_off)

    # Bassless polyphonic acoustic stem: 'off' keeps standard (auto-skips silent bass), 'auto' splits
    sr = 11025
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    y_gtr = (0.08 * np.sin(2.0 * np.pi * 165.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    y_zero = np.zeros_like(y_gtr)
    sf.write(str(tmp_path / "guitar.wav"), y_gtr, sr, subtype="PCM_16")
    sf.write(str(tmp_path / "bass.wav"), y_zero, sr, subtype="PCM_16")
    sf.write(str(tmp_path / "drums.wav"), y_zero, sr, subtype="PCM_16")
    sf.write(str(tmp_path / "piano.wav"), y_zero, sr, subtype="PCM_16")
    sf.write(str(tmp_path / "other.wav"), y_zero, sr, subtype="PCM_16")
    sf.write(str(tmp_path / "vocals.wav"), y_zero, sr, subtype="PCM_16")
    sf.write(str(tmp_path / "mix_padded.wav"), y_gtr, sr, subtype="PCM_16")

    si = {
        "guitar": {"rms": float(np.sqrt(np.mean(y_gtr * y_gtr))), "active": True},
        "bass": {"rms": 0.0, "active": False},
        "drums": {"rms": 0.0, "active": False},
        "piano": {"rms": 0.0, "active": False},
        "other": {"rms": 0.0, "active": False},
        "vocals": {"rms": 0.0, "active": False},
    }
    r_off = gab.detect_preflight_stem_routing(str(tmp_path), stem_info=si, resolved_hints={}, bass_companion_mode="off")
    assert r_off["bass_mode"] == "standard"
    assert r_off["auto_acoustic_duo"] is False

    r_auto = gab.detect_preflight_stem_routing(str(tmp_path), stem_info=si, resolved_hints={}, bass_companion_mode="auto")
    assert r_auto["bass_mode"] == "rhythm_split"
    assert r_auto["auto_acoustic_duo"] is True
