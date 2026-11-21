"""
Milestone 2 (`v5.7.0`) Regression Tests — Dynamic Meter/Downbeats, Exact-Tempo Count-In,
Musical Crowd Choreography, Audio-Segmented Sections, Beat-Normalized Viterbi, Strided Riff Locking,
and Difficulty Reducer Cleanup.
"""

from __future__ import annotations

import numpy as np
import pytakt as pt
import soundfile as sf
from pytakt import EventList, M_TEXT, M_TRACKNAME, MetaEvent, NoteEvent, Pitch

import auditor
import charting_rules_and_profiles as crp
import difficulty_reducer as dr
import guitar_charter as gc
import human_feel_coach as hfc
import package_song as pkg
import tempo_and_drums as td


def _synth_accented_beats(
    bpm: float,
    beats_per_bar: int,
    n_bars: int,
    start_sec: float = 3.65,
    sr: int = 22050,
    chord_changes: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a clean multi-band percussive + harmonic track with true meter accents."""
    beat_per = 60.0 / float(bpm)
    total_beats = beats_per_bar * n_bars
    dur_sec = start_sec + total_beats * beat_per + 2.0
    n_samp = int(round(dur_sec * sr))
    y = np.zeros(n_samp, dtype=np.float32)

    burst_k = int(0.095 * sr)
    t_k = np.arange(burst_k, dtype=np.float32) / float(sr)
    kick_wav = (0.95 * np.sin(2.0 * np.pi * 68.0 * t_k * np.exp(-t_k * 8.0)) * np.exp(-t_k / 0.025)).astype(np.float32)

    burst_s = int(0.065 * sr)
    t_s = np.arange(burst_s, dtype=np.float32) / float(sr)
    rng = np.random.default_rng(77)
    snare_wav = (
        (0.45 * np.sin(2.0 * np.pi * 420.0 * t_s) + 0.55 * rng.standard_normal(burst_s))
        * np.exp(-t_s / 0.015)
    ).astype(np.float32)

    chord_roots = [130.81, 164.81, 174.61, 196.00]  # C3, E3, F3, G3
    beat_times_true = []
    for k in range(total_beats):
        t_b = start_sec + k * beat_per
        beat_times_true.append(t_b)
        s0 = int(round(t_b * sr))
        in_bar = k % beats_per_bar
        bar_i = k // beats_per_bar

        if in_bar == 0:
            s1 = min(n_samp, s0 + burst_k)
            y[s0:s1] += 1.00 * kick_wav[: s1 - s0]
        elif beats_per_bar == 4 and in_bar in (1, 3):
            s1 = min(n_samp, s0 + burst_s)
            y[s0:s1] += 0.72 * snare_wav[: s1 - s0]
        elif beats_per_bar == 4 and in_bar == 2:
            s1 = min(n_samp, s0 + burst_k)
            y[s0:s1] += 0.55 * kick_wav[: s1 - s0]
        else:
            # 3/4 waltz beats 2 & 3: light snare/chick pulse (zero low kick)
            s1 = min(n_samp, s0 + burst_s)
            y[s0:s1] += 0.34 * snare_wav[: s1 - s0]

        if chord_changes and in_bar == 0:
            f_root = chord_roots[bar_i % len(chord_roots)]
            bar_len = int(round(beats_per_bar * beat_per * sr))
            c1 = min(n_samp, s0 + bar_len)
            tc = np.arange(c1 - s0, dtype=np.float32) / float(sr)
            env_c = np.exp(-tc / max(0.35, 0.7 * beats_per_bar * beat_per)).astype(np.float32)
            chord_sig = (
                0.14 * np.sin(2.0 * np.pi * f_root * tc)
                + 0.10 * np.sin(2.0 * np.pi * (f_root * 1.2599) * tc)
                + 0.10 * np.sin(2.0 * np.pi * (f_root * 1.4983) * tc)
            ).astype(np.float32) * env_c
            y[s0:c1] += chord_sig

    y = np.clip(y, -0.98, 0.98).astype(np.float32)
    return y, np.asarray(beat_times_true, dtype=np.float64)


def test_v570_dynamic_meter_3_4_waltz_vs_4_4_and_beat_track(tmp_path):
    """Verify pure-DSP meter detection distinguishes 3/4 waltz from 4/4 rock and wires M_TIMESIG + BEAT 12/13."""
    sr = 22050
    y_waltz, bt_waltz = _synth_accented_beats(bpm=120.0, beats_per_bar=3, n_bars=12, start_sec=3.65, sr=sr)
    meter_w = td.detect_meter_and_downbeats(y_waltz, sr=sr, core_beats=bt_waltz, global_bpm=120.0)
    assert meter_w["time_sig_num"] == 3 and meter_w["time_sig_den"] == 4
    assert meter_w["beats_per_bar"] == 3

    y_rock, bt_rock = _synth_accented_beats(bpm=120.0, beats_per_bar=4, n_bars=10, start_sec=3.65, sr=sr)
    meter_r = td.detect_meter_and_downbeats(y_rock, sr=sr, core_beats=bt_rock, global_bpm=120.0)
    assert meter_r["time_sig_num"] == 4 and meter_r["time_sig_den"] == 4
    assert meter_r["beats_per_bar"] == 4

    # Full Stage-2 -> Stage-4 -> Auditor pipeline on 3/4 waltz: M_TIMESIG(3,4) + BEAT 12 every 1440 ticks!
    grid_p = str(tmp_path / "waltz_beat_grid.npz")
    bt_out, btk_out, bpm_out = td.extract_beat_grid(y_waltz, sr=sr, grid_out=grid_p)
    ts_num, ts_den, bpb = td.load_beat_grid_meter(grid_p)
    assert (ts_num, ts_den, bpb) == (3, 4, 3)

    cond = td.build_dynamic_conductor(
        bt_out,
        bpm_out,
        song_title="WaltzTest",
        track_headers=[("PART GUITAR", 1, 1)],
        time_sig_num=ts_num,
        time_sig_den=ts_den,
    )
    # Build minimal valid 3/4 PART GUITAR notes starting on bar 3 (tick 3 * 1440 = 4320)
    gtr_evs = []
    for bar in range(3, 12):
        for step in range(3):
            t_ev = bar * 1440 + step * 480
            for base_p in (60, 72, 84, 96):
                gtr_evs.append(NoteEvent(t=t_ev, n=Pitch(base_p + step), L=60, v=96, tk=1, ch=1))
    base_score = cond & EventList(gtr_evs, duration=int(btk_out[-1]))
    final_score, summary = pkg.build_drum_fills_events_and_beat(
        base_score,
        bt_out,
        btk_out,
        stem_dir=None,
        global_bpm=bpm_out,
        song_title="WaltzTest",
        force_instrumental=True,
        target="rb3",
    )
    assert summary["time_signature"] == "3/4"
    assert summary["beats_per_bar"] == 3
    beat_12_ticks = sorted(
        int(ev.t)
        for ev in final_score.stream()
        if isinstance(ev, NoteEvent) and int(ev.tk) == summary["beat_tk"] and int(ev.n) == 12
    )
    assert len(beat_12_ticks) >= 10
    assert all((beat_12_ticks[i + 1] - beat_12_ticks[i]) == 1440 for i in range(len(beat_12_ticks) - 1))
    sc_card = auditor.compute_carv_scorecard(final_score, target="rb3")
    assert sc_card["all_ok"] is True
    assert sc_card["tempo_stats"]["time_signature"] == "3/4"


def test_v570_exact_tempo_count_in_and_tempo_coalescing():
    """Verify exact-tempo count-in eliminates +-40 BPM entrance cliffs and preserves 0.000 ms anchor."""
    sr = 22050
    # 138.4 BPM with 3.65s lead-in (previously B03 rushed to 175.8 BPM into Bar 1!)
    bpm_ref = 138.4
    per_ref = 60.0 / bpm_ref
    y_138, true_bt = _synth_accented_beats(bpm=bpm_ref, beats_per_bar=4, n_bars=10, start_sec=3.65, sr=sr)
    bt, btk, bpm_est = td.extract_beat_grid(y_138, sr=sr)
    assert abs(bpm_est - bpm_ref) <= 1.0

    # Find beat index corresponding to the first music hit (~3.65s)
    idx_ent = int(np.argmin(np.abs(bt - 3.65)))
    assert idx_ent >= 4
    # Final count-in bar right before song entrance must match opening song tempo (zero +-40 BPM cliff!)
    countin_bar_diffs = np.diff(bt[idx_ent - 4 : idx_ent + 1])
    countin_bpms = 60.0 / countin_bar_diffs
    assert np.all(np.abs(countin_bpms - bpm_ref) <= 3.0), (
        f"Expected final count-in bar near {bpm_ref} BPM, got {countin_bpms}"
    )

    # Verify build_dynamic_conductor coalesces consecutive identical tempo intervals cleanly
    const_bt = np.arange(0, 65, dtype=np.float64) * 0.5  # exact 120.0 BPM
    cond = td.build_dynamic_conductor(const_bt, 120.0, song_title="CoalesceTest", track_headers=[("PART GUITAR", 1, 1)])
    tempo_evs = [ev for ev in cond.stream() if getattr(ev, "mtype", None) == pt.M_TEMPO]
    assert len(tempo_evs) == 1, f"Expected 1 coalesced tempo event for constant 120 BPM, got {len(tempo_evs)}"


def test_v570_musical_crowd_choreography_and_audio_sections(tmp_path):
    """Verify quiet/drumless ballads get 0 [crowd_clap], while sustained loud steady choruses clap cleanly."""
    # 1. Quiet / drumless ballad -> 0 [crowd_clap], opens [crowd_mellow] + [crowd_noclap]
    n_bars = 24
    bt_t = np.arange(0, n_bars * 4 + 1, dtype=np.float64) * 0.5
    bt_k = np.arange(0, n_bars * 4 + 1, dtype=np.int64) * 480
    ballad_notes = [
        NoteEvent(t=m * 1920, n=Pitch(96), L=480, v=96, tk=1, ch=1) for m in range(2, n_bars - 1)
    ]
    crowd_b, sec_b = pkg.build_musical_crowd_and_sections(
        beat_times=bt_t,
        beat_ticks=bt_k,
        total_measures=n_bars,
        first_measure_idx=2,
        last_active_measure_idx=n_bars - 2,
        ticks_per_measure=1920,
        beats_per_bar=4,
        time_sig_num=4,
        time_sig_den=4,
        playable_notes=ballad_notes,
        drums_tk=None,
        active_tracks={"PART GUITAR"},
        vocal_summary={"active": False, "phrase_spans": [], "section_markers": []},
        stem_dir=None,
    )
    assert not any(tx == "[crowd_clap]" for _, tx in crowd_b)
    assert any(t == 2 * 1920 and tx == "[crowd_mellow]" for t, tx in crowd_b)
    assert any(t == 2 * 1920 and tx == "[crowd_noclap]" for t, tx in crowd_b)
    assert not any("[prc_horn_solo]" in tx for _, tx in sec_b)

    # 2. Full rock arrangement: quiet intro/verse (bars 2..7), LOUD steady chorus (bars 8..15), quiet outro (bars 16..22)
    sr = 22050
    dur_s = float(bt_t[-1]) + 0.5
    t_arr = np.arange(int(round(dur_s * sr)), dtype=np.float32) / float(sr)
    y_mix = np.zeros_like(t_arr)
    y_drm = np.zeros_like(t_arr)
    y_gtr = np.zeros_like(t_arr)
    for m in range(2, n_bars - 1):
        s0 = int(round(m * 2.0 * sr))
        s1 = min(len(t_arr), int(round((m + 1) * 2.0 * sr)))
        if 8 <= m < 16:
            amp_m, amp_d = 0.55, 0.45  # loud chorus
            f_ch = 261.63
        else:
            amp_m, amp_d = 0.14, 0.12  # quiet verse / outro
            f_ch = 196.00
        y_mix[s0:s1] = (amp_m * np.sin(2.0 * np.pi * f_ch * t_arr[s0:s1])).astype(np.float32)
        y_drm[s0:s1] = (amp_d * np.sin(2.0 * np.pi * 110.0 * t_arr[s0:s1])).astype(np.float32)
        y_gtr[s0:s1] = (amp_m * 0.7 * np.sin(2.0 * np.pi * (f_ch * 1.5) * t_arr[s0:s1])).astype(np.float32)

    s_dir = tmp_path / "rock_stems"
    s_dir.mkdir()
    sf.write(str(s_dir / "mix_padded.wav"), np.column_stack([y_mix, y_mix]), sr, subtype="PCM_16")
    sf.write(str(s_dir / "drums.wav"), np.column_stack([y_drm, y_drm]), sr, subtype="PCM_16")
    sf.write(str(s_dir / "guitar.wav"), np.column_stack([y_gtr, y_gtr]), sr, subtype="PCM_16")

    rock_notes = []
    for m in range(2, n_bars - 1):
        b0 = m * 1920
        rock_notes.append(NoteEvent(t=b0, n=Pitch(96), L=60, v=96, tk=1, ch=1))
        # Steady drum groove (Kick beats 1&3, Snare beats 2&4, Hats on all 4)
        for bo in (0, 960):
            rock_notes.append(NoteEvent(t=b0 + bo, n=Pitch(96), L=60, v=96, tk=3, ch=10))
        for bo in (480, 1440):
            rock_notes.append(NoteEvent(t=b0 + bo, n=Pitch(97), L=60, v=96, tk=3, ch=10))
        for bo in (0, 480, 960, 1440):
            rock_notes.append(NoteEvent(t=b0 + bo, n=Pitch(98), L=60, v=96, tk=3, ch=10))

    crowd_r, sec_r = pkg.build_musical_crowd_and_sections(
        beat_times=bt_t,
        beat_ticks=bt_k,
        total_measures=n_bars,
        first_measure_idx=2,
        last_active_measure_idx=n_bars - 2,
        ticks_per_measure=1920,
        beats_per_bar=4,
        time_sig_num=4,
        time_sig_den=4,
        playable_notes=rock_notes,
        drums_tk=3,
        active_tracks={"PART GUITAR", "PART DRUMS"},
        vocal_summary={"active": False, "phrase_spans": [], "section_markers": []},
        stem_dir=str(s_dir),
    )
    clap_ticks = [t for t, tx in crowd_r if tx == "[crowd_clap]"]
    noclap_ticks = [t for t, tx in crowd_r if tx == "[crowd_noclap]"]
    assert len(clap_ticks) == 1, f"Expected 1 chorus clap window, got {crowd_r}"
    # Clap MUST start inside the loud chorus (bars 8..15 -> ticks 15360..30720), NEVER in quiet verse/outro!
    assert 8 * 1920 <= clap_ticks[0] <= 12 * 1920
    assert any(t > clap_ticks[0] and t <= 16 * 1920 for t in noclap_ticks)
    assert len(sec_r) >= 3 and not any("[prc_horn_solo]" in tx for _, tx in sec_r)


def test_v570_viterbi_ergonomics_force_strums_strided_riffs_and_reducers():
    """Verify beat-normalized Viterbi narrow-span window, explicit MIDI 102 Force Strums, +-2st riff lock, and reducer fixes."""
    # 1. Narrow 3-semitone guitar riff (MIDI 60, 62, 63) must stay inside a compact <= 3-lane window (never G..O 0..4!)
    narrow_evs = []
    p_seq = [60, 62, 63, 62, 60, 62, 63, 62] * 2
    for idx, p in enumerate(p_seq):
        narrow_evs.append(
            {
                "tick": 3840 + idx * 240,
                "pitches": [p],
                "raw_dur": 120,
                "attack_rms": 0.5,
                "local_bpm": 120.0,
            }
        )
    bt_k = np.arange(0, 65, dtype=np.int64) * 480
    trk_n, _, _, _ = gc.build_guitar_5lane_track(narrow_evs, bt_k, global_bpm=120.0, tk=1, ch=1)
    used_lanes = sorted({int(ev.n) - 96 for ev in trk_n if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100})
    assert (max(used_lanes) - min(used_lanes)) <= 2, f"Narrow 3st riff stretched too wide: lanes={used_lanes}"

    # 2. Rapid 16th run > 3 consecutive HOPOs emits explicit MIDI 102 Force Strum on the chain break!
    fast_evs = [
        {
            "tick": 3840 + i * 120,
            "pitches": [60 + (i % 4)],
            "raw_dur": 60,
            "attack_rms": 0.5,
            "local_bpm": 120.0,
        }
        for i in range(10)
    ]
    trk_f, hopo_c, fstrum_c, _ = gc.build_guitar_5lane_track(fast_evs, bt_k, global_bpm=120.0, tk=1, ch=1)
    assert fstrum_c >= 1, "Expected explicit MIDI 102 Force Strum when consecutive 16th HOPO cap resets"
    assert any(isinstance(ev, NoteEvent) and int(ev.n) == 102 for ev in trk_f)

    # 3. CQT +-1st jitter-tolerant lock_repeating_riffs snaps drifted phrase even when pitch drifted by +1st!
    riff_evs = []
    # Bar 1..4 canonical riff (ticks 0..7680)
    base_pattern = [(0, 60, [0]), (480, 62, [1]), (960, 64, [2]), (1440, 62, [1])]
    for rep in range(4):
        for off, mp, lns in base_pattern:
            riff_evs.append({"tick": rep * 1920 + off, "lanes": list(lns), "pitches": [mp], "L": 60})
    # Bar 5..8 drifted copy (ticks 7680..15360): lane drifted on beat 3 (Y->B) AND pitch jittered +1st (64->65)!
    for rep in range(4):
        for off, mp, lns in base_pattern:
            drifted_l = [3] if (off == 960 and rep < 2) else list(lns)
            drifted_p = [mp + 1] if (off == 960 and rep < 2) else [mp]
            riff_evs.append({"tick": 7680 + rep * 1920 + off, "lanes": drifted_l, "pitches": drifted_p, "L": 60})
    locked_evs, lock_log = hfc.lock_repeating_riffs(riff_evs, instrument="GUITAR", total_ticks=15360)
    assert lock_log["locked_windows_count"] >= 1 and lock_log["snapped_notes_count"] >= 2, (
        f"Expected +-1st CQT-jittered repeating riff to lock, got {lock_log}"
    )

    # 4. Difficulty reducer fixes:
    # (a) Hard sustain gap at <= 70 BPM is 120t (Expert stays 60t)
    L_exp, sus_e, _ = dr.compute_cat_sustain_duration(raw_dur=420, dt_to_next=480, local_bpm=65.0, difficulty="Expert")
    L_hrd, sus_h, _ = dr.compute_cat_sustain_duration(raw_dur=420, dt_to_next=480, local_bpm=65.0, difficulty="Hard")
    assert sus_e is True and L_exp == 420  # 480 - 60 = 420
    assert sus_h is True and L_hrd == 360  # 480 - 120 = 360 (RB3 Ch. 12 Hard gap)

    # (b) Sub-bar drum fill detection preserves Beat 1 groove kick before Beat 3-4 tom fill on Hard!
    drum_exp = [
        # Bar 2: Beat 1 Kick + Hat (groove!), Beat 2 Snare, Beat 3-4 Tom Fill (Yellow + Blue + Green toms)
        NoteEvent(t=3840, n=Pitch(96), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=3840, n=Pitch(98), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=4320, n=Pitch(97), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=4800, n=Pitch(98), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=4800, n=Pitch(110), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=5040, n=Pitch(99), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=5040, n=Pitch(111), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=5280, n=Pitch(100), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=5280, n=Pitch(112), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=5280, n=Pitch(96), L=60, v=100, tk=3, ch=10),  # kick INSIDE the tom fill -> stripped on Hard
        # Bar 3: Downbeat crash + kick
        NoteEvent(t=5760, n=Pitch(96), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=5760, n=Pitch(100), L=60, v=100, tk=3, ch=10),
    ]
    red_drm, _ = dr.reduce_drum_difficulties(drum_exp, tk=3, ch=10, global_bpm=120.0)
    hard_kicks = sorted(int(ev.t) for ev in red_drm if isinstance(ev, NoteEvent) and int(ev.n) == 84)
    assert 3840 in hard_kicks, f"Beat 1 groove kick before Beat 3-4 tom fill must be preserved on Hard, got {hard_kicks}"
    assert 5280 not in hard_kicks, f"Kick inside Beat 3-4 tom fill should be stripped on Hard, got {hard_kicks}"


def test_v570_vocal_phrase_split_preserves_phrase_id():
    """Verify splitting an oversized (>5760t) vocal phrase assigns valid sequential phrase_ids without TypeError."""
    import vocals_and_harmonies as vh

    # Two vocal phrases whose gap is tight enough to trigger fallback merge (>5760t), then split cleanly
    tubes = []
    # 10 notes spanning ticks 3840..11280 with a clean 360-tick gap around tick 7440..7800
    for i in range(5):
        t0 = 3840 + i * 720
        tubes.append(
            vh.VocalNoteTube(
                start_tick=t0,
                end_tick=t0 + 480,
                midi_pitch=60 + (i % 4),
                lyric=f"la{i}",
                start_sec=t0 / 960.0,
                end_sec=(t0 + 480) / 960.0,
                phrase_id=0,
                unpitched=False,
            )
        )
    for i in range(5):
        t0 = 7800 + i * 720
        tubes.append(
            vh.VocalNoteTube(
                start_tick=t0,
                end_tick=t0 + 480,
                midi_pitch=62 + (i % 4),
                lyric=f"da{i}",
                start_sec=t0 / 960.0,
                end_sec=(t0 + 480) / 960.0,
                phrase_id=0,  # Same initial phrase_id -> 7440+ tick single span -> triggers split_merged!
                unpitched=False,
            )
        )
    spans = vh.build_phrase_markers_and_overdrive(tubes, global_bpm=120.0)
    assert len(spans) >= 2, f"Expected oversized >5760t vocal phrase to split cleanly, got {spans}"
    assert [sp.phrase_id for sp in spans] == list(range(len(spans)))
    assert all((sp.end_tick - sp.start_tick) <= 5760 for sp in spans)


def test_v570_easy_drums_subbar_fill_never_mixes_kick_and_hat_cymbal():
    """Verify Easy Drums in a non-loud Kick+Snare bar with a sub-bar tom fill never emits Hat/Ride Cymbal + Kick."""
    # Reproduces B04 bar 134 / B09 bar 13: Kick on beat 1, Blue Tom on beat 3, bare Yellow Hi-Hat on beat 4 inside fill!
    bar0 = 3840  # measure 2
    drum_exp = [
        NoteEvent(t=bar0 + 0, n=Pitch(96), L=60, v=100, tk=3, ch=10),      # Beat 1: Kick
        NoteEvent(t=bar0 + 0, n=Pitch(98), L=60, v=100, tk=3, ch=10),      # Beat 1: Yellow Hi-Hat
        NoteEvent(t=bar0 + 360, n=Pitch(98), L=60, v=100, tk=3, ch=10),    # Beat 1.75: Yellow Tom
        NoteEvent(t=bar0 + 360, n=Pitch(110), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=bar0 + 960, n=Pitch(99), L=60, v=100, tk=3, ch=10),    # Beat 3: Blue Tom
        NoteEvent(t=bar0 + 960, n=Pitch(111), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=bar0 + 1320, n=Pitch(100), L=60, v=100, tk=3, ch=10),  # Beat 3.75: Green Tom
        NoteEvent(t=bar0 + 1320, n=Pitch(112), L=60, v=100, tk=3, ch=10),
        NoteEvent(t=bar0 + 1440, n=Pitch(98), L=60, v=100, tk=3, ch=10),   # Beat 4: Bare Yellow Hi-Hat (NO 110!)
        NoteEvent(t=bar0 + 1800, n=Pitch(98), L=60, v=100, tk=3, ch=10),   # Beat 4.75: Yellow Tom
        NoteEvent(t=bar0 + 1800, n=Pitch(110), L=60, v=100, tk=3, ch=10),
    ]
    red_drm, _ = dr.reduce_drum_difficulties(drum_exp, tk=3, ch=10, global_bpm=108.0)
    all_evs = drum_exp + red_drm
    tom_110 = {int(ev.t) for ev in all_evs if isinstance(ev, NoteEvent) and int(ev.n) == 110}
    tom_111 = {int(ev.t) for ev in all_evs if isinstance(ev, NoteEvent) and int(ev.n) == 111}
    easy_kicks = {int(ev.t) for ev in red_drm if isinstance(ev, NoteEvent) and int(ev.n) == 60}
    easy_hat_ride = {
        int(ev.t)
        for ev in red_drm
        if isinstance(ev, NoteEvent)
        and ((int(ev.n) == 62 and int(ev.t) not in tom_110) or (int(ev.n) == 63 and int(ev.t) not in tom_111))
    }
    assert (bar0 + 1440) not in tom_110, "Must NEVER emit track-wide MIDI 110 on an Expert Yellow Hi-Hat tick!"
    assert not (easy_kicks and easy_hat_ride), (
        f"Easy Drums mixed Kick {easy_kicks} and Hat/Ride Cymbal {easy_hat_ride} in the same measure!"
    )


def test_v571_macro_crescendo_rejects_intro_fadein_climax():
    """Verify detect_macro_crescendo_arc rejects an Agape-like intro fade-in climax while keeping real late climaxes."""
    # 1. Agape-like 100-bar envelope: silent lead-in bars 0..2, rising 3..6, solo intro peak 7..22, steady verse 23..99
    bar_rms_intro = np.full(100, 0.62, dtype=np.float64)
    bar_rms_intro[0:3] = 0.0
    bar_rms_intro[3:7] = np.array([0.25, 0.45, 0.65, 0.85])
    bar_rms_intro[7:23] = 1.00
    arc_intro = gc.detect_macro_crescendo_arc(bar_rms_intro)
    assert arc_intro["has_macro_arc"] is False, (
        f"Opening intro peak must NOT be classified as a rock macro-crescendo climax: {arc_intro}"
    )

    # 2. Genuine late-song macro-crescendo: active 0..55 (0.55), quiet valley 56..68 (0.20->0.48), plateau 69..75 (0.72), climax 76..92 (0.98)
    bar_rms_late = np.full(100, 0.55, dtype=np.float64)
    bar_rms_late[56:64] = 0.22
    bar_rms_late[64:69] = np.linspace(0.30, 0.50, 5)
    bar_rms_late[69:76] = 0.72
    bar_rms_late[76:93] = 0.98
    bar_rms_late[93:100] = 0.45
    arc_late = gc.detect_macro_crescendo_arc(bar_rms_late)
    assert arc_late["has_macro_arc"] is True
    assert arc_late["climax_bars"] and arc_late["climax_bars"][0] >= 76


def test_v571_medium_fast_chord_switch_cooldown():
    """Verify Medium retains repeated identical chords at 150 BPM but collapses rapid <960t alternating chord shapes."""
    # (a) Repeated identical [0, 2] chords every 480t at 150 BPM -> Medium preserves chords
    rep_evs = [
        {"tick": 3840 + i * 480, "lanes": [0, 2], "L": 60, "local_bpm": 150.0, "pitches": [52, 59]}
        for i in range(12)
    ]
    red_rep, _ = dr.reduce_5lane_difficulties(rep_evs, 360, 120, tk=1, ch=0, medium_mode="quarter", global_bpm=150.0)
    med_rep_by_t: dict[int, list[int]] = {}
    for ev in red_rep:
        if isinstance(ev, NoteEvent) and 72 <= int(ev.n) <= 76:
            med_rep_by_t.setdefault(int(ev.t), []).append(int(ev.n) - 72)
    rep_chords = sum(1 for lns in med_rep_by_t.values() if len(lns) > 1)
    assert rep_chords >= 8, f"Expected repeated same-shape Medium chords to stay intact, got {rep_chords}"

    # (b) Alternating different chord shapes every 480t at 150 BPM -> Medium enforces >= 960t switch cooldown
    alt_shapes = [[0, 2], [1, 3], [2, 4], [0, 2], [1, 3], [2, 4], [0, 2], [1, 3]]
    alt_evs = [
        {
            "tick": 3840 + i * 480,
            "lanes": list(alt_shapes[i]),
            "L": 60,
            "local_bpm": 150.0,
            "pitches": [52 + alt_shapes[i][0] * 2, 59 + alt_shapes[i][0] * 2],
        }
        for i in range(len(alt_shapes))
    ]
    red_alt, _ = dr.reduce_5lane_difficulties(alt_evs, 360, 120, tk=1, ch=0, medium_mode="quarter", global_bpm=150.0)
    med_alt_by_t: dict[int, list[int]] = {}
    for ev in red_alt:
        if isinstance(ev, NoteEvent) and 72 <= int(ev.n) <= 76:
            med_alt_by_t.setdefault(int(ev.t), []).append(int(ev.n) - 72)
    med_alt_chords = sorted((t, tuple(sorted(lns))) for t, lns in med_alt_by_t.items() if len(lns) > 1)
    for idx_c in range(1, len(med_alt_chords)):
        t_prev_c, sh_prev = med_alt_chords[idx_c - 1]
        t_cur_c, sh_cur = med_alt_chords[idx_c]
        if sh_cur != sh_prev:
            assert (t_cur_c - t_prev_c) >= 960, (
                f"Medium different-shape chord switch too fast ({t_cur_c - t_prev_c}t < 960t): {med_alt_chords}"
            )


def test_v571_other_dominated_rhythm_split_and_synth_mirror_gap():
    """Verify local flux normalization keeps other-dominated rhythm_split steady and synth mirror honors >= 75ms gaps."""
    import bass_charter as bc
    import keys_and_synths as ks

    # 1. Synthetic other-dominated stream: 0..12s clean sharp plucks, 12..24s plucks + loud sustained pad
    sr = 22050
    dur = 26.0
    t_arr = np.arange(int(round(dur * sr)), dtype=np.float32) / float(sr)
    y_gtr = np.zeros_like(t_arr)  # near-silent guitar stem
    y_oth = np.zeros_like(t_arr)
    for k, tk_s in enumerate(np.arange(1.0, 24.0, 0.40)):
        i0 = int(round(tk_s * sr))
        env_len = min(int(0.32 * sr), len(t_arr) - i0)
        if env_len <= 0:
            continue
        loc_t = np.arange(env_len, dtype=np.float32) / float(sr)
        f0 = 130.81 if (k % 2 == 0) else 196.00  # C3 / G3
        pluck = 0.50 * np.exp(-loc_t / 0.12) * (
            np.sin(2.0 * np.pi * f0 * loc_t) + 0.6 * np.sin(2.0 * np.pi * 2.0 * f0 * loc_t)
        )
        y_oth[i0 : i0 + env_len] += pluck.astype(np.float32)
    # Sustained orchestral pad across 12..24s raising the spectral floor without drowning pluck RMS
    s_pad0, s_pad1 = int(12.0 * sr), int(24.0 * sr)
    t_pad = t_arr[s_pad0:s_pad1]
    y_oth[s_pad0:s_pad1] += (
        0.13 * np.sin(2.0 * np.pi * 523.25 * t_pad) + 0.11 * np.sin(2.0 * np.pi * 659.25 * t_pad)
    ).astype(np.float32)

    beat_times = np.arange(0.0, 26.0, 0.5, dtype=np.float64)
    beat_ticks = np.arange(len(beat_times), dtype=np.int64) * 480
    _, lo_evs, _, _ = bc.extract_dual_guitar_rhythm_split(
        y_guitar=y_gtr,
        y_other=y_oth,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        reclaim_drums_transients=False,
    )
    lo_first_half = sum(1 for e in lo_evs if int(e["tick"]) < 24 * 480)
    lo_second_half = sum(1 for e in lo_evs if int(e["tick"]) >= 24 * 480)
    assert lo_first_half >= 4 and lo_second_half >= 0.45 * lo_first_half, (
        f"Lower voice starved when pad entered: first_half={lo_first_half}, second_half={lo_second_half}"
    )

    # 2. compile_key_events_to_guitar_mirror_track enforces >= 75ms sustain gap at 155 BPM (>= 93t, grid 120t) and passes CARV
    k_evs = [
        ks.KeyEvent(
            tick_start=3840 + i * 960,
            tick_end=3840 + (i + 1) * 960,
            pitches=[60 + (i % 5)],
            raw_pitches=[60 + (i % 5)],
            melody_pitch=60 + (i % 5),
            attack_rms=0.6,
        )
        for i in range(12)
    ]
    bt_k = np.arange(0, 65, dtype=np.int64) * 480
    bt_s = bt_k.astype(np.float64) * (60.0 / (155.0 * 480.0))
    m_trk, _, _, m_stats = ks.compile_key_events_to_guitar_mirror_track(
        key_events=k_evs,
        beat_ticks=bt_k,
        global_bpm=155.0,
        tk=1,
        ch=1,
    )
    assert m_stats["playable_gems"] > 0
    exp_notes = sorted(
        [(int(ev.t), int(ev.t) + int(ev.L)) for ev in m_trk if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100]
    )
    for j in range(1, len(exp_notes)):
        gap_t = exp_notes[j][0] - exp_notes[j - 1][1]
        assert gap_t >= 93, f"Sustain gap {gap_t}t < 75ms floor (93t at 155 BPM)!"
    # CARV + Profile track check via auditor
    cond = td.build_dynamic_conductor(bt_s, 155.0, song_title="MirrorTest", track_headers=[("PART GUITAR", 1, 1)])
    base_sc = cond & m_trk
    final_sc, _ = pkg.build_drum_fills_events_and_beat(
        base_sc,
        bt_s,
        bt_k,
        stem_dir=None,
        global_bpm=155.0,
        song_title="MirrorTest",
        force_instrumental=True,
        target="rb3",
    )
    carv = auditor.compute_carv_scorecard(final_sc, target="rb3")
    assert carv["all_ok"], f"Synth mirror PART GUITAR failed CARV: {carv}"
    prof = auditor.audit_instrument_chart_and_difficulties(final_sc, target="rb3")
    assert prof["all_ok"], f"Synth mirror PART GUITAR failed Profile audit: {prof}"
