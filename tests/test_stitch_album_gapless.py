"""Unit tests for continuous / gapless album stitching in `stitch_album.py`."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytakt as pt
import soundfile as sf
from pytakt import EventList, MetaEvent, NoteEvent, Pitch

import stitch_album as sa
from auditor import compute_carv_scorecard


def _write_tone_ogg(path: Path, lead_silence_sec: float, tone_sec: float, freq_hz: float = 440.0, sr: int = 44100) -> None:
    lead_n = int(round(lead_silence_sec * sr))
    tone_n = int(round(tone_sec * sr))
    t_arr = np.arange(tone_n, dtype=np.float32) / float(sr)
    tone_1d = (0.35 * np.sin(2.0 * np.pi * freq_hz * t_arr)).astype(np.float32)
    tone_2d = np.stack([tone_1d, tone_1d], axis=1)
    if lead_n > 0:
        pcm = np.concatenate([np.zeros((lead_n, 2), dtype=np.float32), tone_2d], axis=0)
    else:
        pcm = tone_2d
    with sf.SoundFile(str(path), mode="w", samplerate=sr, channels=2, format="OGG", subtype="VORBIS") as wf:
        wf.write(pcm)


def test_stitch_audio_stems_trims_lead_in_on_subsequent_tracks_only(tmp_path: Path) -> None:
    """Track 0 retains its full lead-in, while Track 1's 3.65s lead-in pad is stripped for continuous audio."""
    sr = 44100
    pkg0 = tmp_path / "01_Track_Zero (v7.0.0)"
    pkg1 = tmp_path / "02_Track_One (v7.0.0)"
    out_dir = tmp_path / "Stitched"
    pkg0.mkdir()
    pkg1.mkdir()

    _write_tone_ogg(pkg0 / "song.ogg", lead_silence_sec=3.65, tone_sec=2.00, freq_hz=440.0, sr=sr)
    _write_tone_ogg(pkg1 / "song.ogg", lead_silence_sec=3.65, tone_sec=2.00, freq_hz=523.25, sr=sr)
    (pkg1 / ".lead_in_pad_sec").write_text("3.6500", encoding="utf-8")

    meta = sa.stitch_audio_stems([str(pkg0), str(pkg1)], str(out_dir), target_sr=sr, trim_lead_in=True)
    assert meta["trim_sec"][0] == 0.0
    assert 3.55 <= meta["trim_sec"][1] <= 3.70

    stitched, sr_out = sf.read(str(out_dir / "song.ogg"), dtype="float32", always_2d=True)
    assert sr_out == sr
    mono = np.max(np.abs(stitched), axis=1)

    # Track 0 still starts with ~3.65s lead-in silence
    first_nz = int(np.where(mono > 1e-3)[0][0])
    assert abs((first_nz / sr) - 3.65) <= 0.05

    # Across the seam at t_start_sec[1] (~5.65s), there must be < 50 ms of silence
    seam_idx = int(round(meta["t_start_sec"][1] * sr))
    win = mono[max(0, seam_idx - int(0.05 * sr)) : min(len(mono), seam_idx + int(0.05 * sr))]
    quiet_frames = int(np.sum(win <= 1e-3))
    assert (quiet_frames / float(sr)) < 0.05


def test_stitch_album_gapless_tight_seam_and_pickup_bar_passes_carv(tmp_path: Path) -> None:
    """
    Track 0 has a playable note 0.25s before its audio ends; Track 1 has a 3.65s lead-in pad
    with a pickup note at 3.35s (`ci_dur < trim_sec`). Continuous stitching must absorb the
    pickup bar, hit <= 20 ms seam drift, keep >= 2.50s first gem, and pass RB3 CARV.
    """
    sr = 44100
    pkg0 = tmp_path / "01_First (v7.0.0)"
    pkg1 = tmp_path / "02_Second (v7.0.0)"
    out_dir = tmp_path / "Gapless_Album"
    pkg0.mkdir()
    pkg1.mkdir()

    # Track 0: 3.65s silence + 4.35s tone = 8.00s (4 bars @ 120 BPM)
    _write_tone_ogg(pkg0 / "song.ogg", lead_silence_sec=3.65, tone_sec=4.35, freq_hz=440.0, sr=sr)
    # Track 1: 3.65s silence + 4.35s tone = 8.00s (4 bars @ 120 BPM)
    _write_tone_ogg(pkg1 / "song.ogg", lead_silence_sec=3.65, tone_sec=4.35, freq_hz=587.33, sr=sr)
    (pkg1 / ".lead_in_pad_sec").write_text("3.6500", encoding="utf-8")

    def _build_track_midi(
        pkg: Path,
        note_ticks: list[int],
        vocal_phrases: list[tuple[int, int, list[tuple[int, int, int]]]],
        total_ticks: int = 7680,
    ) -> None:
        hdrs = (
            pt.title(pkg.name)
            & pt.timesig(4, 4)
            & pt.tempo(120.0)
            & pt.trackname("PART GUITAR", tk=1, ch=1)
            & pt.trackname("PART VOCALS", tk=2, ch=4)
            & pt.trackname("EVENTS", tk=3, ch=1)
            & pt.trackname("BEAT", tk=4, ch=1)
        )
        evs: list = list(hdrs.stream())
        for t_n in note_ticks:
            evs.append(NoteEvent(t=t_n, n=Pitch(96), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t_n, n=Pitch(84), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t_n, n=Pitch(72), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t_n, n=Pitch(60), L=60, v=96, tk=1, ch=1))
        for p_start, p_len, v_notes in vocal_phrases:
            evs.append(NoteEvent(t=p_start, n=Pitch(105), L=p_len, v=96, tk=2, ch=4))
            for vt, vp, vl in v_notes:
                evs.append(NoteEvent(t=vt, n=Pitch(vp), L=vl, v=96, tk=2, ch=4))
                evs.append(MetaEvent(vt, pt.M_LYRIC, "la", tk=2))
        evs.extend([
            MetaEvent(note_ticks[0], pt.M_TEXT, "[music_start]", tk=3),
            MetaEvent(note_ticks[0], pt.M_TEXT, "[prc_sec]", tk=3),
            MetaEvent(total_ticks - 60, pt.M_TEXT, "[music_end]", tk=3),
            MetaEvent(total_ticks, pt.M_TEXT, "[end]", tk=3),
        ])
        for bt in range(0, total_ticks - 480 + 1, 480):
            evs.append(NoteEvent(t=bt, n=Pitch(12 if bt % 1920 == 0 else 13), L=60, v=96, tk=4, ch=1))
        EventList(evs, duration=total_ticks).writesmf(str(pkg / "notes.mid"))

    # Track 0: notes at bar 3 (3840t = 2.0s? no, 120 BPM -> 2.0s/bar, so tick 3840=2.0s, 5760=3.0s, 7200=3.75s? wait: 15.0s? No, 8.00s=16 beats=7680t!)
    # At 120 BPM, 1 beat = 0.50s = 480t. 3.65s = 7.3 beats = 3504t -> bar 3 starts at 3840t (4.00s >= 2.50s), last beat at 7200t (7.50s)
    # Put a note at tick 7320 (7.625s -> 0.375s before 8.00s end, with another at 5760t = 6.00s)
    _build_track_midi(
        pkg0,
        note_ticks=[3840, 5760, 7320],
        vocal_phrases=[(3840, 1440, [(3840, 60, 240)]), (5760, 1440, [(5760, 62, 240)])],
    )
    # Track 1: 120 BPM, pickup note at tick 3360 (3.50s, inside bar 2 [1920..3840), while trim_sec = 3.65s -> ci_bar=1920 (2.00s < 3.65s), pickup k=3 -> ci_end=3360 (3.50s), pickup_beats=1 -> wait k in 1..2 -> k=2 gives 2880t (3.00s), pickup_beats=2!)
    _build_track_midi(
        pkg1,
        note_ticks=[3360, 3840, 5760],
        vocal_phrases=[(3840, 1440, [(3840, 64, 240)])],
    )

    res_dir, ok = sa.stitch_album(
        package_dirs=[str(pkg0), str(pkg1)],
        out_dir=str(out_dir),
        name="Gapless Test",
        artist="Test",
        album="Test",
        target="rb3",
        run_audit=True,
        trim_lead_in=True,
    )
    assert ok is True
    out_mid = os.path.join(res_dir, "notes.mid")
    sc = pt.readsmf(out_mid)
    rep = compute_carv_scorecard(sc, target="rb3")
    assert rep["all_ok"] is True
    assert rep["tempo_stats"]["first_gem_sec"] >= 2.50
    assert rep["tempo_stats"]["events_after_end"] == 0
    assert len(rep["beat_measure_errors"]) == 0
    assert len(rep["vocal_errors"]) == 0

    ev_texts = [str(getattr(e, "value", "")).strip() for e in sc.stream() if getattr(e, "mtype", None) == pt.M_TEXT]
    assert sum(1 for x in ev_texts if x == "[end]") == 1

    # Verify seam drift <= 20 ms
    audio_meta = sa.stitch_audio_stems([str(pkg0), str(pkg1)], str(tmp_path / "probe"), target_sr=sr, trim_lead_in=True)
    _, midi_meta = sa.stitch_midi_tracks(
        [str(pkg0), str(pkg1)],
        t_start_sec=audio_meta["t_start_sec"],
        track_durations_sec=audio_meta["track_durations_sec"],
        trim_sec=audio_meta["trim_sec"],
    )
    assert all(abs(float(s["drift_ms"])) <= 20.0 for s in midi_meta["seams"]), midi_meta["seams"]


def test_stitch_album_harm1_silent_harm2_active_phrase_passes_carv(tmp_path: Path) -> None:
    """A HARM1 MIDI 105 phrase that covers backing HARM2 notes while HARM1 is silent must survive stitching."""
    sr = 44100
    pkg0 = tmp_path / "01_Harm (v7.0.0)"
    pkg1 = tmp_path / "02_Next (v7.0.0)"
    out_dir = tmp_path / "Harm_Album"
    pkg0.mkdir()
    pkg1.mkdir()

    _write_tone_ogg(pkg0 / "song.ogg", lead_silence_sec=3.65, tone_sec=4.35, freq_hz=440.0, sr=sr)
    _write_tone_ogg(pkg1 / "song.ogg", lead_silence_sec=3.65, tone_sec=4.35, freq_hz=523.25, sr=sr)
    (pkg1 / ".lead_in_pad_sec").write_text("3.6500", encoding="utf-8")

    def _make_harm_pkg(pkg: Path, with_harm2_only_phrase: bool) -> None:
        total_t = 7680
        hdrs = (
            pt.title(pkg.name)
            & pt.timesig(4, 4)
            & pt.tempo(120.0)
            & pt.trackname("PART GUITAR", tk=1, ch=1)
            & pt.trackname("PART VOCALS", tk=2, ch=4)
            & pt.trackname("HARM1", tk=3, ch=5)
            & pt.trackname("HARM2", tk=4, ch=6)
            & pt.trackname("EVENTS", tk=5, ch=1)
            & pt.trackname("BEAT", tk=6, ch=1)
        )
        evs: list = list(hdrs.stream())
        for t_n in (3840, 5760):
            evs.append(NoteEvent(t=t_n, n=Pitch(96), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t_n, n=Pitch(84), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t_n, n=Pitch(72), L=60, v=96, tk=1, ch=1))
            evs.append(NoteEvent(t=t_n, n=Pitch(60), L=60, v=96, tk=1, ch=1))
        # Lead phrase at 3840..5280 on PART VOCALS & HARM1
        for tk_v, ch_v in ((2, 4), (3, 5)):
            evs.append(NoteEvent(t=3840, n=Pitch(105), L=1440, v=96, tk=tk_v, ch=ch_v))
            evs.append(NoteEvent(t=3840, n=Pitch(60), L=240, v=96, tk=tk_v, ch=ch_v))
            evs.append(MetaEvent(3840, pt.M_LYRIC, "lead", tk=tk_v))
        if with_harm2_only_phrase:
            # HARM1 covers 5760..7200 with MIDI 105, but only HARM2 sings inside it
            evs.append(NoteEvent(t=5760, n=Pitch(105), L=1440, v=96, tk=3, ch=5))
            evs.append(NoteEvent(t=5760, n=Pitch(105), L=1440, v=96, tk=4, ch=6))
            evs.append(NoteEvent(t=5760, n=Pitch(64), L=240, v=96, tk=4, ch=6))
            evs.append(MetaEvent(5760, pt.M_LYRIC, "ooh", tk=4))
        else:
            evs.append(NoteEvent(t=3840, n=Pitch(105), L=1440, v=96, tk=4, ch=6))
            evs.append(NoteEvent(t=3840, n=Pitch(64), L=240, v=96, tk=4, ch=6))
            evs.append(MetaEvent(3840, pt.M_LYRIC, "harmony", tk=4))
        evs.extend([
            MetaEvent(3840, pt.M_TEXT, "[music_start]", tk=5),
            MetaEvent(3840, pt.M_TEXT, "[prc_sec]", tk=5),
            MetaEvent(total_t - 60, pt.M_TEXT, "[music_end]", tk=5),
            MetaEvent(total_t, pt.M_TEXT, "[end]", tk=5),
        ])
        for bt in range(0, total_t - 480 + 1, 480):
            evs.append(NoteEvent(t=bt, n=Pitch(12 if bt % 1920 == 0 else 13), L=60, v=96, tk=6, ch=1))
        EventList(evs, duration=total_t).writesmf(str(pkg / "notes.mid"))

    _make_harm_pkg(pkg0, with_harm2_only_phrase=True)
    _make_harm_pkg(pkg1, with_harm2_only_phrase=False)

    res_dir, ok = sa.stitch_album(
        package_dirs=[str(pkg0), str(pkg1)],
        out_dir=str(out_dir),
        name="Harmony Test",
        artist="Test",
        album="Test",
        target="rb3",
        run_audit=True,
        trim_lead_in=True,
    )
    assert ok is True
    sc = pt.readsmf(os.path.join(res_dir, "notes.mid"))
    rep = compute_carv_scorecard(sc, target="rb3")
    assert rep["all_ok"] is True
    assert len(rep["vocal_errors"]) == 0
    tk_map = {int(e.tk): str(e.value).strip() for e in sc.stream() if getattr(e, "mtype", None) == pt.M_TRACKNAME}
    h2_notes = [e for e in sc.stream() if isinstance(e, NoteEvent) and tk_map.get(int(e.tk)) == "HARM2" and 36 <= int(e.n) <= 83]
    assert len(h2_notes) == 2


def test_stitch_album_odd_beat_bridge_hits_zero_drift(tmp_path: Path) -> None:
    """A 0.45s bridge after an odd-beat 3/4 track ((base_tk // 480) % 4 == 1) must use a 2/4 bar with < 5 ms drift."""
    sr = 44100
    pkg0 = tmp_path / "01_OddMeter (v7.0.0)"
    pkg1 = tmp_path / "02_NextFour (v7.0.0)"
    out_dir = tmp_path / "Odd_Bridge_Album"
    pkg0.mkdir()
    pkg1.mkdir()

    # Track 0: 7 bars of 3/4 @ 120 BPM = 21 beats = 10.50s, plus 0.45s tail = 10.95s audio
    _write_tone_ogg(pkg0 / "song.ogg", lead_silence_sec=3.65, tone_sec=7.30, freq_hz=440.0, sr=sr)
    # Track 1: 3.65s lead-in pad + 4.35s tone = 8.00s
    _write_tone_ogg(pkg1 / "song.ogg", lead_silence_sec=3.65, tone_sec=4.35, freq_hz=523.25, sr=sr)
    (pkg1 / ".lead_in_pad_sec").write_text("3.6500", encoding="utf-8")

    # Track 0 MIDI: 3/4 @ 120 BPM, 7 bars = 10080t (10.50s), notes at bar 3 (2880t=3.0s) and bar 6 (7200t=7.5s)
    t0_total = 10080
    hdrs0 = (
        pt.title("Odd")
        & pt.timesig(3, 4)
        & pt.tempo(120.0)
        & pt.trackname("PART GUITAR", tk=1, ch=1)
        & pt.trackname("EVENTS", tk=2, ch=1)
        & pt.trackname("BEAT", tk=3, ch=1)
    )
    evs0: list = list(hdrs0.stream())
    for tn in (2880, 7200):
        for b in (96, 84, 72, 60):
            evs0.append(NoteEvent(t=tn, n=Pitch(b), L=60, v=96, tk=1, ch=1))
    evs0.extend([
        MetaEvent(2880, pt.M_TEXT, "[music_start]", tk=2),
        MetaEvent(2880, pt.M_TEXT, "[prc_odd]", tk=2),
        MetaEvent(t0_total - 60, pt.M_TEXT, "[music_end]", tk=2),
        MetaEvent(t0_total, pt.M_TEXT, "[end]", tk=2),
    ])
    for bt in range(0, t0_total - 480 + 1, 480):
        evs0.append(NoteEvent(t=bt, n=Pitch(12 if bt % 1440 == 0 else 13), L=60, v=96, tk=3, ch=1))
    EventList(evs0, duration=t0_total).writesmf(str(pkg0 / "notes.mid"))

    # Track 1 MIDI: 4/4 @ 120 BPM, ci_end = 3840t (4.00s) -> ci_dur - trim_sec = 0.35s? Wait: make BPM=131.5 so ci=3.65s or use 2 bars @ 131.507 BPM = 3.65s!
    # Wait: if BPM = 131.50685, 8 beats = 3840t = 3.650s -> ci_dur - trim_sec = 0.0s -> rem_ci_sec = 0.45s!
    t1_total = 7680
    hdrs1 = (
        pt.title("Four")
        & pt.timesig(4, 4)
        & pt.tempo(131.50685)
        & pt.trackname("PART GUITAR", tk=1, ch=1)
        & pt.trackname("EVENTS", tk=2, ch=1)
        & pt.trackname("BEAT", tk=3, ch=1)
    )
    evs1: list = list(hdrs1.stream())
    for tn in (3840, 5760):
        for b in (96, 84, 72, 60):
            evs1.append(NoteEvent(t=tn, n=Pitch(b), L=60, v=96, tk=1, ch=1))
    evs1.extend([
        MetaEvent(3840, pt.M_TEXT, "[music_start]", tk=2),
        MetaEvent(3840, pt.M_TEXT, "[prc_four]", tk=2),
        MetaEvent(t1_total - 60, pt.M_TEXT, "[music_end]", tk=2),
        MetaEvent(t1_total, pt.M_TEXT, "[end]", tk=2),
    ])
    for bt in range(0, t1_total - 480 + 1, 480):
        evs1.append(NoteEvent(t=bt, n=Pitch(12 if bt % 1920 == 0 else 13), L=60, v=96, tk=3, ch=1))
    EventList(evs1, duration=t1_total).writesmf(str(pkg1 / "notes.mid"))

    audio_meta = sa.stitch_audio_stems([str(pkg0), str(pkg1)], str(tmp_path / "probe"), target_sr=sr, trim_lead_in=True)
    sc_out, midi_meta = sa.stitch_midi_tracks(
        [str(pkg0), str(pkg1)],
        t_start_sec=audio_meta["t_start_sec"],
        track_durations_sec=audio_meta["track_durations_sec"],
        trim_sec=audio_meta["trim_sec"],
    )
    assert all(abs(float(s["drift_ms"])) < 5.0 for s in midi_meta["seams"]), midi_meta["seams"]
    rep = compute_carv_scorecard(sc_out, target="rb3")
    assert rep["all_ok"] is True
