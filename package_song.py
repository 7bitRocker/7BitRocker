import os
import re
import shutil
import argparse
import subprocess
import numpy as np
import soundfile as sf
import pytakt as pt
from pytakt import Pitch, NoteEvent, MetaEvent, EventList, M_TRACKNAME, M_TEXT
from vocals_and_harmonies import build_vocals_and_harmonies_tracks

# ==========================================
# DEFAULT CONSTANTS & PATHS
# ==========================================
DEFAULT_GRID_NPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "beat_grids", "agape_beat_grid.npz")
DEFAULT_MIDI_IN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes.mid")
DEFAULT_STEM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stems_demucs", "htdemucs_6s", "01 - Agape")
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Output", "Bear's Den - Agape")

TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920  # 4 beats * 480 ticks
BEAT_NOTE_LEN = 60
NOTE_VELOCITY = 100
FIRST_GEM_MIN_SEC = 2.50

DRUMS_TRACK = 3
DRUMS_CHANNEL = 10
KEYS_TRACK = 4
KEYS_CHANNEL = 3
EVENTS_TRACK = 5
EVENTS_CHANNEL = 1
BEAT_TRACK = 6
BEAT_CHANNEL = 1

PITCH_OVERDRIVE = 116
DRUM_FILL_PITCHES = [Pitch(120), Pitch(121), Pitch(122), Pitch(123), Pitch(124)]
PITCH_BEAT_DOWNBEAT = Pitch(12)
PITCH_BEAT_SUBBEAT = Pitch(13)

PRACTICE_SECTIONS = [
    "[prc_intro]",
    "[prc_verse_1]",
    "[prc_chorus_1]",
    "[prc_verse_2]",
    "[prc_chorus_2]",
    "[prc_bridge]",
    "[prc_horn_solo]",
    "[prc_outro]",
]


def find_ffmpeg_executable() -> str | None:
    """Locate ffmpeg executable on PATH or common Windows/Conda locations."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe

    candidates = [
        r"C:\Users\aebur\miniconda3\envs\autocharter\Library\bin\ffmpeg.exe",
        r"C:\Users\aebur\miniconda3\Library\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def find_ffprobe_executable() -> str | None:
    """Locate ffprobe executable on PATH or alongside ffmpeg."""
    exe = shutil.which("ffprobe")
    if exe:
        return exe

    ffmpeg_exe = find_ffmpeg_executable()
    if ffmpeg_exe:
        cand = os.path.join(os.path.dirname(ffmpeg_exe), "ffprobe.exe" if os.name == "nt" else "ffprobe")
        if os.path.exists(cand):
            return cand

    candidates = [
        r"C:\Users\aebur\miniconda3\envs\autocharter\Library\bin\ffprobe.exe",
        r"C:\Users\aebur\miniconda3\Library\bin\ffprobe.exe",
        r"C:\ffmpeg\bin\ffprobe.exe",
        r"C:\Program Files\ffmpeg\bin\ffprobe.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def extract_audio_metadata(
    audio_path: str | None,
    fallback_id: str = "",
    artist_hint: str = "",
    album_hint: str = "",
) -> dict:
    """
    Extract ID3 / container metadata (`name`, `artist`, `album`, `genre`, `year`, `album_track`)
    via `ffprobe` (or `mutagen` if installed), falling back to filename (`NN - Title`) and
    parent folder hierarchy (`Artist/Album/NN - Title.mp3`).
    """
    import re
    import json

    base_str = fallback_id
    if not base_str and audio_path:
        base_str = os.path.splitext(os.path.basename(audio_path))[0]

    default_track_num = None
    default_title = base_str
    m_fn = re.match(r"^\s*(\d{1,3})\s*[-._)\s]+\s*(.+?)\s*$", base_str)
    if m_fn:
        default_track_num = int(m_fn.group(1))
        default_title = m_fn.group(2).strip()

    if audio_path and not (artist_hint and album_hint):
        parent_dir = os.path.dirname(os.path.abspath(audio_path))
        parent_name = os.path.basename(parent_dir)
        grandparent_dir = os.path.dirname(parent_dir)
        grandparent_name = os.path.basename(grandparent_dir)
        if parent_name.lower() != "test songs":
            if grandparent_name.lower() != "test songs" and grandparent_name:
                artist_hint = artist_hint or grandparent_name
                album_hint = album_hint or parent_name
            else:
                artist_hint = artist_hint or parent_name
                album_hint = album_hint or parent_name

    meta = {
        "name": default_title or fallback_id or "Unknown Track",
        "artist": artist_hint or "Unknown Artist",
        "album": album_hint or "Unknown Album",
        "genre": "",
        "year": "",
        "album_track": default_track_num,
    }

    if not audio_path or not os.path.exists(audio_path):
        return meta

    raw_tags = {}
    ffprobe_exe = find_ffprobe_executable()
    if ffprobe_exe:
        try:
            res = subprocess.run(
                [ffprobe_exe, "-v", "quiet", "-print_format", "json", "-show_format", audio_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res.returncode == 0 and res.stdout:
                data = json.loads(res.stdout)
                fmt_tags = data.get("format", {}).get("tags", {}) or {}
                raw_tags = {str(k).lower(): str(v).strip() for k, v in fmt_tags.items() if v is not None}
        except Exception:
            raw_tags = {}

    if not raw_tags:
        try:
            import mutagen  # type: ignore

            mf = mutagen.File(audio_path, easy=True)
            if mf and mf.tags:
                for k, v in mf.tags.items():
                    if isinstance(v, list) and v:
                        raw_tags[str(k).lower()] = str(v[0]).strip()
                    elif v:
                        raw_tags[str(k).lower()] = str(v).strip()
        except Exception:
            pass

    if raw_tags.get("title"):
        meta["name"] = raw_tags["title"]
    if raw_tags.get("artist") or raw_tags.get("album_artist") or raw_tags.get("albumartist"):
        meta["artist"] = (
            raw_tags.get("artist")
            or raw_tags.get("album_artist")
            or raw_tags.get("albumartist")
            or meta["artist"]
        )
    if raw_tags.get("album"):
        meta["album"] = raw_tags["album"]
    if raw_tags.get("genre"):
        meta["genre"] = raw_tags["genre"]

    date_raw = raw_tags.get("date") or raw_tags.get("year") or raw_tags.get("tyer") or ""
    if date_raw:
        m_yr = re.search(r"\b(19\d{2}|20\d{2})\b", date_raw)
        meta["year"] = m_yr.group(1) if m_yr else date_raw[:4]

    trk_raw = raw_tags.get("track") or raw_tags.get("tracknumber") or raw_tags.get("trck") or ""
    if trk_raw:
        m_trk = re.match(r"^\s*(\d+)", trk_raw)
        if m_trk:
            meta["album_track"] = int(m_trk.group(1))

    return meta


def export_album_art(
    audio_path: str | None,
    out_dir: str,
    album_dir: str | None = None,
) -> str | None:
    """
    Copy or extract album cover art into `<out_dir>/album.png` from either:
      1. A folder image (`album.png`, `cover.png`, `folder.jpg`, `cover.jpg`, `album.jpg`) in `album_dir`
         (or the directory containing `audio_path`), or
      2. Embedded ID3 APIC / MP4 / FLAC cover art inside `audio_path` via `ffmpeg`.
    Returns path to `album.png` if created, else `None`.
    """
    os.makedirs(out_dir, exist_ok=True)
    dst_png = os.path.join(out_dir, "album.png")
    ffmpeg_exe = find_ffmpeg_executable()

    search_dirs = []
    if album_dir and os.path.isdir(album_dir):
        search_dirs.append(album_dir)
    if audio_path and os.path.exists(audio_path):
        a_dir = os.path.dirname(os.path.abspath(audio_path))
        if a_dir not in search_dirs:
            search_dirs.append(a_dir)

    candidate_names = (
        "album.png",
        "cover.png",
        "folder.png",
        "front.png",
        "folder.jpg",
        "cover.jpg",
        "album.jpg",
        "front.jpg",
        "folder.jpeg",
        "cover.jpeg",
        "album.jpeg",
    )
    for s_dir in search_dirs:
        try:
            entries_lower = {f.lower(): os.path.join(s_dir, f) for f in os.listdir(s_dir)}
        except Exception:
            continue
        for c_name in candidate_names:
            if c_name in entries_lower:
                src_img = entries_lower[c_name]
                if src_img.lower().endswith(".png"):
                    shutil.copy2(src_img, dst_png)
                    return dst_png
                if ffmpeg_exe:
                    res = subprocess.run(
                        [ffmpeg_exe, "-y", "-loglevel", "error", "-i", src_img, "-frames:v", "1", dst_png],
                        capture_output=True,
                        check=False,
                    )
                    if res.returncode == 0 and os.path.exists(dst_png) and os.path.getsize(dst_png) > 0:
                        return dst_png

    if audio_path and os.path.exists(audio_path) and ffmpeg_exe:
        res = subprocess.run(
            [ffmpeg_exe, "-y", "-loglevel", "error", "-i", audio_path, "-an", "-frames:v", "1", dst_png],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0 and os.path.exists(dst_png) and os.path.getsize(dst_png) > 0:
            return dst_png
        if os.path.exists(dst_png) and os.path.getsize(dst_png) == 0:
            try:
                os.remove(dst_png)
            except Exception:
                pass

    return None


def build_drum_fills_events_and_beat(
    base_score: EventList,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    stem_dir: str | None = None,
    global_bpm: float = 120.0,
    song_title: str = "Song",
    force_instrumental: bool = False,
    use_whisper: bool = False,
    lyrics_path: str | None = None,
    audio_path: str | None = None,
    album_dir: str | None = None,
    song_id: str = "",
) -> tuple[EventList, dict]:
    """
    Dynamically detect active instrument tracks (PART GUITAR, PART BASS, PART DRUMS, PART KEYS)
    in `base_score`, add Drum Fill lanes (Pitches 120-124) if PART DRUMS is present, run Stage 5
    Vocals & Harmonies (`PART VOCALS`, `HARM1`, `HARM2`), and append EVENTS and BEAT tracks.
    """
    beat_times = np.asarray(beat_times, dtype=np.float64)
    beat_ticks = np.asarray(beat_ticks, dtype=np.int64)
    full_stem_duration_sec = 0.0
    if stem_dir and os.path.isdir(stem_dir):
        for _s_fn in ("drums.wav", "guitar.wav", "vocals.wav", "other.wav", "bass.wav", "piano.wav"):
            _sp = os.path.join(stem_dir, _s_fn)
            if os.path.isfile(_sp):
                try:
                    full_stem_duration_sec = max(full_stem_duration_sec, float(sf.info(_sp).duration))
                except Exception:
                    pass

    ext_period = 60.0 / max(float(global_bpm), 40.0)
    if len(beat_times) >= 2 and full_stem_duration_sec > 0.0 and float(beat_times[-1]) < full_stem_duration_sec + 1.0:
        rem_sec = (full_stem_duration_sec + 1.0) - float(beat_times[-1])
        n_ext_beats = max(4, int(np.ceil(rem_sec / ext_period / 4.0)) * 4)
        ext_times = float(beat_times[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.float64) * ext_period
        ext_ticks = int(beat_ticks[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.int64) * TICKS_PER_BEAT
        beat_times = np.concatenate([beat_times, ext_times])
        beat_ticks = np.concatenate([beat_ticks, ext_ticks])

    end_tick = int(beat_ticks[-1])
    total_measures = end_tick // TICKS_PER_MEASURE

    # 1. Discover track names and track numbers from base_score
    track_name_by_tk = {}
    for ev in base_score.stream():
        if getattr(ev, "mtype", None) == M_TRACKNAME:
            val = str(getattr(ev, "value", "")).strip()
            tk_num = int(getattr(ev, "tk", 0))
            if val in (
                "PART GUITAR",
                "PART BASS",
                "PART DRUMS",
                "PART KEYS",
                "PART VOCALS",
                "HARM1",
                "HARM2",
                "EVENTS",
                "BEAT",
            ):
                track_name_by_tk[tk_num] = val

    inst_tks = {
        tk_num: name
        for tk_num, name in track_name_by_tk.items()
        if name in ("PART GUITAR", "PART BASS", "PART DRUMS", "PART KEYS")
    }
    drums_tk = next((tk_num for tk_num, name in inst_tks.items() if name == "PART DRUMS"), None)
    max_inst_tk = max(inst_tks.keys()) if inst_tks else 3
    next_tk = max_inst_tk + 1

    # Build Track-0 piecewise-linear tick -> seconds mapping to strictly enforce the 2.50s gamertag rule
    tempo_events = sorted(
        [ev for ev in base_score.stream() if getattr(ev, "mtype", None) == pt.M_TEMPO],
        key=lambda e: int(e.t),
    )
    anchor_ticks = [0]
    anchor_secs = [0.0]
    if tempo_events:
        cur_tick = 0
        cur_sec = 0.0
        cur_bpm = float(tempo_events[0].value)
        for tev in tempo_events:
            t_ev = int(tev.t)
            if t_ev > cur_tick:
                cur_sec += ((t_ev - cur_tick) / float(TICKS_PER_BEAT)) * (60.0 / max(cur_bpm, 1e-6))
                cur_tick = t_ev
                anchor_ticks.append(cur_tick)
                anchor_secs.append(cur_sec)
            cur_bpm = float(tev.value)
        if end_tick + TICKS_PER_MEASURE * 4 > cur_tick:
            last_t = end_tick + TICKS_PER_MEASURE * 4
            cur_sec += ((last_t - cur_tick) / float(TICKS_PER_BEAT)) * (60.0 / max(cur_bpm, 1e-6))
            anchor_ticks.append(last_t)
            anchor_secs.append(cur_sec)
        a_ticks = np.asarray(anchor_ticks, dtype=np.float64)
        a_secs = np.asarray(anchor_secs, dtype=np.float64)
    else:
        a_ticks = np.asarray(beat_ticks, dtype=np.float64)
        a_secs = np.asarray(beat_times, dtype=np.float64)

    min_tick_track0_250s = int(np.ceil(float(np.interp(FIRST_GEM_MIN_SEC, a_secs, a_ticks))))
    min_tick_grid_250s = int(np.ceil(float(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))))
    min_gem_tick = max(min_tick_track0_250s, min_tick_grid_250s)

    # Identify multi-instrument Unison Overdrive measures across PART GUITAR / BASS / DRUMS / KEYS
    unison_od_measures: set[int] = set()
    if total_measures >= 20:
        od_tracks_by_measure: dict[int, set[int]] = {}
        for ev in base_score.stream():
            if isinstance(ev, NoteEvent) and int(ev.n) == int(PITCH_OVERDRIVE):
                tk_num = int(getattr(ev, "tk", 0))
                if tk_num in inst_tks and int(ev.t) < end_tick:
                    m_idx = int(ev.t) // TICKS_PER_MEASURE
                    od_tracks_by_measure.setdefault(m_idx, set()).add(tk_num)
        unison_od_measures = {m for m, tks in od_tracks_by_measure.items() if len(tks) >= 2}

    unison_cutoff_tick = (total_measures - 12) * TICKS_PER_MEASURE
    solo_od_cutoff_tick = (total_measures - 8) * TICKS_PER_MEASURE

    cleaned_events = []
    playable_notes = []
    drum_od_intervals = []

    for ev in base_score.stream():
        tk_num = int(getattr(ev, "tk", 0))
        t_name = track_name_by_tk.get(tk_num, "")
        if t_name in ("PART VOCALS", "HARM1", "HARM2", "EVENTS", "BEAT") or tk_num > max_inst_tk:
            continue
        if (
            getattr(ev, "mtype", None) == M_TRACKNAME
            and str(getattr(ev, "value", "")).strip() in ("PART VOCALS", "HARM1", "HARM2", "EVENTS", "BEAT")
        ):
            continue
        if isinstance(ev, NoteEvent) and 120 <= int(ev.n) <= 124:
            # Strip any pre-existing fill notes on PART DRUMS (rebuilt below) or stray 120-124 on 5-lane tracks
            continue
        if (
            getattr(ev, "mtype", None) == M_TEXT
            and "ld_range_shift" in str(getattr(ev, "value", ""))
        ):
            continue
        if isinstance(ev, NoteEvent) and t_name in ("PART GUITAR", "PART BASS") and int(ev.n) in (126, 127):
            continue
        if isinstance(ev, NoteEvent) and t_name == "PART KEYS" and int(ev.n) in (89, 90, 102, 126, 127):
            continue
        if getattr(ev, "mtype", None) == pt.M_EOT:
            continue

        if int(ev.t) >= end_tick:
            continue
        if isinstance(ev, NoteEvent):
            p = int(ev.n)
            # Enforce 12-measure Unison OD cutoff & 8-measure Solo OD cutoff on full-length songs (>= 20 measures)
            if total_measures >= 20 and tk_num in inst_tks and p == int(PITCH_OVERDRIVE):
                m_idx = int(ev.t) // TICKS_PER_MEASURE
                if int(ev.t) >= solo_od_cutoff_tick:
                    continue
                if m_idx in unison_od_measures and int(ev.t) >= unison_cutoff_tick:
                    continue
            if tk_num in inst_tks and 60 <= p <= 112 and int(ev.t) < min_gem_tick:
                continue
            if int(ev.t + ev.L) > end_tick:
                ev.L = max(1, end_tick - int(ev.t))
            if tk_num in inst_tks and 60 <= p <= 112:
                if int(ev.L) < 30:
                    continue
                if t_name == "PART DRUMS":
                    if int(ev.L) > 120:
                        ev.L = 60
                elif 120 < int(ev.L) <= 240:
                    ev.L = 60
            if tk_num in inst_tks and 60 <= p <= 100:
                playable_notes.append(ev)
            if drums_tk is not None and tk_num == drums_tk and p in (PITCH_OVERDRIVE, 103):
                drum_od_intervals.append((int(ev.t), int(ev.t + ev.L)))

        cleaned_events.append(ev)

    # 2. Drum Fills (on PART DRUMS if included): Every 8 measures starting at measure 8, stopping 4 measures before end
    drum_fill_events = []
    drum_fill_count = 0

    crash_activation_ticks = set()
    kick_activation_ticks = set()
    if drums_tk is not None:
        for ev in playable_notes:
            if getattr(ev, "tk", 0) == drums_tk:
                p_n = int(ev.n)
                if p_n == 100:
                    crash_activation_ticks.add(int(ev.t))
                elif p_n == 96:
                    kick_activation_ticks.add(int(ev.t))

    if drums_tk is not None:
        for m in range(8, max(8, total_measures - 4), 4):
            fill_start = m * TICKS_PER_MEASURE

            fill_end = fill_start + TICKS_PER_MEASURE
            possible_crashes = [
                t for t in crash_activation_ticks if fill_start < t <= fill_start + TICKS_PER_MEASURE + 960
            ]
            if possible_crashes:
                fill_end = min(possible_crashes)
            else:
                possible_kicks = [
                    t for t in kick_activation_ticks if fill_start < t <= fill_start + TICKS_PER_MEASURE + 960
                ]
                if possible_kicks:
                    fill_end = min(possible_kicks)
                else:
                    fill_end = fill_start + TICKS_PER_MEASURE

            guard_start = fill_start - TICKS_PER_BEAT
            guard_end = fill_end + TICKS_PER_BEAT

            touches_od = any(
                not (od_end <= guard_start or od_start >= guard_end)
                for od_start, od_end in drum_od_intervals
            )

            if not touches_od:
                drum_fill_count += 1
                for p_fill in DRUM_FILL_PITCHES:
                    drum_fill_events.append(
                        NoteEvent(
                            t=fill_start,
                            n=p_fill,
                            L=max(120, fill_end - fill_start),
                            v=NOTE_VELOCITY,
                            tk=drums_tk,
                            ch=DRUMS_CHANNEL,
                        )
                    )

    active_tracks = set(inst_tks.values())
    out_score = EventList(cleaned_events + drum_fill_events, duration=end_tick)

    # 2b. Stage 5: PART VOCALS, HARM1, and HARM2
    if stem_dir and os.path.isdir(stem_dir):
        vocal_tracks, vocal_summary = build_vocals_and_harmonies_tracks(
            stem_dir=stem_dir,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            song_title=song_title,
            start_track_num=next_tk,
            force_instrumental=force_instrumental,
            use_whisper=use_whisper,
            lyrics_path=lyrics_path,
            audio_path=audio_path,
            album_dir=album_dir,
            song_id=song_id,
        )
    else:
        vocal_tracks, vocal_summary = [], {
            "active": False,
            "reason": "No stem_dir provided",
            "lyric_source": "None",
            "part_vocals_notes": 0,
            "harm1_notes": 0,
            "harm2_notes": 0,
            "phrases": 0,
            "overdrive_phrases": 0,
            "talkie_notes": 0,
            "melisma_notes": 0,
            "lead_tubes": [],
            "phrase_spans": [],
            "section_markers": [],
        }

    for v_trk in vocal_tracks:
        out_score = out_score & v_trk
        next_tk += 1

    events_tk = next_tk
    beat_tk = next_tk + 1

    # 3. EVENTS Track (tk=events_tk, ch=1)
    if playable_notes:
        first_note_tick = min(int(ev.t) for ev in playable_notes)
        last_note_start_tick = max(int(ev.t) for ev in playable_notes)
        last_note_end_tick = max(int(ev.t + ev.L) for ev in playable_notes)
    else:
        first_note_tick = TICKS_PER_MEASURE
        last_note_start_tick = end_tick - 2 * TICKS_PER_MEASURE
        last_note_end_tick = end_tick - TICKS_PER_MEASURE

    if vocal_summary["active"] and vocal_summary["phrase_spans"]:
        first_vox_tick = min(int(sp.start_tick) for sp in vocal_summary["phrase_spans"])
        last_vox_end_tick = max(int(sp.end_tick) for sp in vocal_summary["phrase_spans"])
        first_note_tick = min(first_note_tick, first_vox_tick)
        last_note_end_tick = max(last_note_end_tick, last_vox_end_tick)

    last_playable_note_sec = (
        float(np.interp(last_note_end_tick, beat_ticks, beat_times)) if len(beat_times) >= 2 else 0.0
    )
    target_end_sec = max(last_playable_note_sec + 1.0, full_stem_duration_sec)
    if len(beat_times) >= 2 and float(beat_times[-1]) < target_end_sec:
        rem_sec = target_end_sec - float(beat_times[-1])
        n_ext_beats = max(4, int(np.ceil(rem_sec / ext_period / 4.0)) * 4)
        ext_times = float(beat_times[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.float64) * ext_period
        ext_ticks = int(beat_ticks[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.int64) * TICKS_PER_BEAT
        beat_times = np.concatenate([beat_times, ext_times])
        beat_ticks = np.concatenate([beat_ticks, ext_ticks])
        end_tick = int(beat_ticks[-1])
    if last_note_end_tick + TICKS_PER_MEASURE > end_tick:
        extra_m = int(np.ceil((last_note_end_tick + TICKS_PER_MEASURE - end_tick) / float(TICKS_PER_MEASURE)))
        n_ext_beats = max(4, extra_m * 4)
        if len(beat_times) >= 2:
            ext_times = float(beat_times[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.float64) * ext_period
            ext_ticks = int(beat_ticks[-1]) + np.arange(1, n_ext_beats + 1, dtype=np.int64) * TICKS_PER_BEAT
            beat_times = np.concatenate([beat_times, ext_times])
            beat_ticks = np.concatenate([beat_ticks, ext_ticks])
        end_tick = int(beat_ticks[-1]) if len(beat_ticks) > 0 else (last_note_end_tick + TICKS_PER_MEASURE)

    min_tick_250s = int(np.interp(FIRST_GEM_MIN_SEC, beat_times, beat_ticks))
    first_measure_tick = (first_note_tick // TICKS_PER_MEASURE) * TICKS_PER_MEASURE
    while first_measure_tick < min_tick_250s:
        first_measure_tick += TICKS_PER_MEASURE

    crowd_noclap_tick = max(
        first_measure_tick + TICKS_PER_MEASURE,
        ((last_note_start_tick // TICKS_PER_MEASURE) - 1) * TICKS_PER_MEASURE,
    )
    music_end_tick = min(end_tick - 60, max(crowd_noclap_tick + 120, last_note_end_tick))

    events_track = [
        MetaEvent(0, M_TRACKNAME, "EVENTS", tk=events_tk, ch=EVENTS_CHANNEL),
        MetaEvent(first_measure_tick, M_TEXT, "[music_start]", tk=events_tk, ch=EVENTS_CHANNEL),
        MetaEvent(first_measure_tick, M_TEXT, "[crowd_normal]", tk=events_tk, ch=EVENTS_CHANNEL),
    ]

    if vocal_summary["active"]:
        active_tracks.add("PART VOCALS")
        if vocal_summary["harm2_notes"] > 0:
            active_tracks.add("HARM1")
            active_tracks.add("HARM2")

        # Mirror clean display lyrics into EVENTS track for Clone Hero compatibility
        for sp in vocal_summary["phrase_spans"]:
            events_track.append(MetaEvent(int(sp.start_tick), M_TEXT, "[phrase_start]", tk=events_tk))
            events_track.append(MetaEvent(int(sp.end_tick), M_TEXT, "[phrase_end]", tk=events_tk))

        for tube in vocal_summary["lead_tubes"]:
            if tube.lyric == "+":
                continue
            clean_ch_lyric = tube.lyric.rstrip("#^$%").replace("=", "-")
            if clean_ch_lyric:
                events_track.append(
                    MetaEvent(int(tube.start_tick), M_TEXT, f"[lyric {clean_ch_lyric}]", tk=events_tk)
                )

    first_prc_m = first_measure_tick // TICKS_PER_MEASURE
    last_prc_m = max(first_prc_m + len(PRACTICE_SECTIONS), (music_end_tick // TICKS_PER_MEASURE) - 2)
    seen_prc_m = set()
    lyric_sec_markers = vocal_summary.get("section_markers") or []

    if lyric_sec_markers:
        tag_counts: dict[str, int] = {}
        prc_count = 0
        for sec_time_s, raw_tag in lyric_sec_markers:
            raw_tick = float(np.interp(sec_time_s, beat_times, beat_ticks))
            m_int = max(first_prc_m, int(round(raw_tick / float(TICKS_PER_MEASURE))))
            while m_int in seen_prc_m:
                m_int += 1
            seen_prc_m.add(m_int)
            sec_tick = min(end_tick - TICKS_PER_MEASURE, m_int * TICKS_PER_MEASURE)
            base_tag = raw_tag.strip("[]")
            tag_counts[base_tag] = tag_counts.get(base_tag, 0) + 1
            if tag_counts[base_tag] > 1 and not base_tag[-1].isdigit():
                final_sec_name = f"[{base_tag}_{tag_counts[base_tag]}]"
            else:
                final_sec_name = f"[{base_tag}]"
            events_track.append(
                MetaEvent(sec_tick, M_TEXT, final_sec_name, tk=events_tk, ch=EVENTS_CHANNEL)
            )
            prc_count += 1
    else:
        prc_measures = np.linspace(first_prc_m, last_prc_m, len(PRACTICE_SECTIONS), dtype=int)
        for sec_name, m_idx in zip(PRACTICE_SECTIONS, prc_measures):
            m_int = int(m_idx)
            while m_int in seen_prc_m:
                m_int += 1
            seen_prc_m.add(m_int)
            sec_tick = min(end_tick - TICKS_PER_MEASURE, m_int * TICKS_PER_MEASURE)
            events_track.append(
                MetaEvent(sec_tick, M_TEXT, sec_name, tk=events_tk, ch=EVENTS_CHANNEL)
            )
        prc_count = len(PRACTICE_SECTIONS)

    events_track.extend(
        [
            MetaEvent(crowd_noclap_tick, M_TEXT, "[crowd_noclap]", tk=events_tk, ch=EVENTS_CHANNEL),
            MetaEvent(music_end_tick, M_TEXT, "[music_end]", tk=events_tk, ch=EVENTS_CHANNEL),
            MetaEvent(end_tick, M_TEXT, "[end]", tk=events_tk, ch=EVENTS_CHANNEL),
        ]
    )
    events_track.sort(key=lambda e: int(e.t))

    # 4. BEAT Track (tk=beat_tk, ch=1)
    beat_list = [MetaEvent(0, M_TRACKNAME, "BEAT", tk=beat_tk, ch=BEAT_CHANNEL)]
    beat_note_count = 0
    # Ensure BEAT ends 1 beat before [end] in EVENTS
    max_beat_tick = end_tick - TICKS_PER_BEAT
    for b_tick in range(0, max_beat_tick + 1, TICKS_PER_BEAT):
        p_beat = PITCH_BEAT_DOWNBEAT if (b_tick % TICKS_PER_MEASURE == 0) else PITCH_BEAT_SUBBEAT
        beat_list.append(
            NoteEvent(
                t=b_tick,
                n=p_beat,
                L=BEAT_NOTE_LEN,
                v=NOTE_VELOCITY,
                tk=beat_tk,
                ch=BEAT_CHANNEL,
            )
        )
        beat_note_count += 1

    out_score = out_score & EventList(events_track, duration=end_tick) & EventList(beat_list, duration=end_tick)
    final_evs = list(out_score)
    final_evs.sort(key=lambda e: (int(e.t), getattr(e, "tk", 0)))
    final_score = EventList(final_evs, duration=end_tick)

    summary = {
        "drum_fills": drum_fill_count,
        "drum_fill_notes": len(drum_fill_events),
        "events_count": len(events_track) - 1,
        "practice_sections": prc_count,
        "beat_markers": beat_note_count,
        "end_tick": end_tick,
        "min_song_length_ms": int(round(target_end_sec * 1000.0)),
        "events_tk": events_tk,
        "beat_tk": beat_tk,
        "total_tracks": beat_tk + 1,
        "active_tracks": active_tracks,
        "vocal_summary": vocal_summary,
    }
    return final_score, summary


def convert_stems_to_ogg(
    stem_dir: str,
    out_dir: str,
    song_id: str = "",
    include_keys: bool = True,
    include_vocals: bool = True,
    fold_skipped_piano_into_song: bool = True,
) -> int:
    """
    Export guitar.ogg, bass.ogg, drums.ogg, keys.ogg (from piano.wav when include_keys=True),
    vocals.ogg (when include_vocals=True), and song.ogg (from other.wav, or other.wav + piano.wav
    when include_keys=False and fold_skipped_piano_into_song=True).
    Returns exact song duration in milliseconds.
    """
    os.makedirs(out_dir, exist_ok=True)
    ffmpeg_exe = find_ffmpeg_executable()

    stem_mappings = [
        ("guitar.wav", "guitar.ogg"),
        ("bass.wav", "bass.ogg"),
        ("drums.wav", "drums.ogg"),
    ]
    if include_keys:
        stem_mappings.append(("piano.wav", "keys.ogg"))
    else:
        stale_keys = os.path.join(out_dir, "keys.ogg")
        if os.path.exists(stale_keys):
            try:
                os.remove(stale_keys)
            except Exception:
                pass

    if include_vocals:
        stem_mappings.append(("vocals.wav", "vocals.ogg"))
    else:
        stale_vocs = os.path.join(out_dir, "vocals.ogg")
        if os.path.exists(stale_vocs):
            try:
                os.remove(stale_vocs)
            except Exception:
                pass

    stem_mappings.append(("other.wav", "song.ogg"))

    info = sf.info(os.path.join(stem_dir, "drums.wav"))
    song_length_ms = int(round(info.duration * 1000.0))

    import glob
    parent_dir = os.path.dirname(os.path.abspath(out_dir))
    raw_base_prefix = os.path.basename(os.path.abspath(out_dir)).split(" [")[0].lower()
    base_prefix = re.sub(r"^b\d{1,2}-\s*", "", raw_base_prefix).strip()
    clean_song_id = re.sub(r"^b\d{1,2}-\s*", "", (song_id or "").lower().split(" [")[0]).strip()
    drums_wav_mtime = os.path.getmtime(os.path.join(stem_dir, "drums.wav"))
    existing_dir = None
    for d in glob.glob(os.path.join(parent_dir, "*")):
        if os.path.isdir(d) and os.path.abspath(d) != os.path.abspath(out_dir):
            d_song_prefix = re.sub(r"^b\d{1,2}-\s*", "", os.path.basename(d).lower().split(" [")[0]).strip()
            match_id = bool(clean_song_id) and (d_song_prefix == clean_song_id)
            match_prefix = bool(base_prefix) and (d_song_prefix == base_prefix)
            d_drums_ogg = os.path.join(d, "drums.ogg")
            if (match_id or match_prefix) and os.path.exists(d_drums_ogg):
                if bool(include_keys) != os.path.exists(os.path.join(d, "keys.ogg")):
                    continue
                all_valid = True
                for src_name, dst_name in stem_mappings:
                    cand_ogg = os.path.join(d, dst_name)
                    src_wav = os.path.join(stem_dir, src_name)
                    req_mtime = drums_wav_mtime
                    if os.path.isfile(src_wav):
                        req_mtime = max(req_mtime, os.path.getmtime(src_wav))
                    if (
                        not os.path.isfile(cand_ogg)
                        or os.path.getsize(cand_ogg) <= 0
                        or os.path.getmtime(cand_ogg) < req_mtime
                    ):
                        all_valid = False
                        break
                if not all_valid:
                    continue
                try:
                    ogg_dur = float(sf.info(d_drums_ogg).duration)
                except Exception:
                    ogg_dur = -1.0
                if ogg_dur > 0.0 and abs(ogg_dur - float(info.duration)) <= 0.05:
                    existing_dir = d
                    break

    if existing_dir:
        print(f"Reusing existing .ogg stems from '{existing_dir}'...", flush=True)
        for _, dst_name in stem_mappings:
            old_ogg = os.path.join(existing_dir, dst_name)
            new_ogg = os.path.join(out_dir, dst_name)
            if os.path.exists(old_ogg):
                try:
                    if os.path.exists(new_ogg):
                        os.remove(new_ogg)
                    os.link(old_ogg, new_ogg)
                except Exception:
                    shutil.copy2(old_ogg, new_ogg)
        return song_length_ms

    # Preserve auto-skipped ghost piano audio in song.ogg when encoding fresh .ogg stems
    if not include_keys and fold_skipped_piano_into_song:
        piano_wav = os.path.join(stem_dir, "piano.wav")
        other_wav = os.path.join(stem_dir, "other.wav")
        if os.path.isfile(piano_wav) and os.path.isfile(other_wav):
            try:
                y_p, sr_p = sf.read(piano_wav, always_2d=True, dtype="float32")
                p_rms = float(np.sqrt(np.mean(y_p ** 2))) if y_p.size > 0 else 0.0
                if p_rms >= 0.0005:
                    folded_wav = os.path.join(stem_dir, "other_with_piano.wav")
                    need_fold = (
                        not os.path.isfile(folded_wav)
                        or os.path.getmtime(folded_wav) < max(os.path.getmtime(piano_wav), os.path.getmtime(other_wav))
                    )
                    if need_fold:
                        other_info = sf.info(other_wav)
                        y_o, sr_o = sf.read(other_wav, always_2d=True, dtype="float32")
                        if int(sr_o) == int(sr_p):
                            n_ch = y_o.shape[1]
                            if y_p.shape[1] == 1 and n_ch == 2:
                                y_p_use = np.repeat(y_p, 2, axis=1)
                            elif y_p.shape[1] > n_ch:
                                y_p_use = y_p[:, :n_ch]
                            else:
                                y_p_use = y_p
                            n_min = min(len(y_o), len(y_p_use))
                            y_mix = y_o.copy()
                            y_mix[:n_min] += y_p_use[:n_min]
                            pk = float(np.max(np.abs(y_mix))) if y_mix.size > 0 else 0.0
                            if pk > 0.95:
                                y_mix *= float(0.95 / pk)
                            out_arr = y_mix[:, 0] if other_info.channels == 1 else y_mix
                            sf.write(folded_wav, out_arr, sr_o, subtype=other_info.subtype)
                    if os.path.isfile(folded_wav):
                        stem_mappings = [
                            ("other_with_piano.wav", dst_n) if dst_n == "song.ogg" else (src_n, dst_n)
                            for src_n, dst_n in stem_mappings
                        ]
            except Exception:
                pass

    if ffmpeg_exe:
        print(f"Using ffmpeg at '{ffmpeg_exe}' to encode Ogg Vorbis (-q:a 6)...", flush=True)
        for src_name, dst_name in stem_mappings:
            src_path = os.path.join(stem_dir, src_name)
            dst_path = os.path.join(out_dir, dst_name)
            if os.path.exists(dst_path):
                try:
                    os.remove(dst_path)
                except Exception:
                    pass
            cmd = [
                ffmpeg_exe,
                "-y",
                "-loglevel",
                "error",
                "-i",
                src_path,
                "-c:a",
                "libvorbis",
                "-q:a",
                "6",
                dst_path,
            ]
            subprocess.run(cmd, check=True)
    else:
        print("ffmpeg not found on PATH; encoding Ogg Vorbis directly via libsndfile (soundfile)...", flush=True)
        for src_name, dst_name in stem_mappings:
            src_path = os.path.join(stem_dir, src_name)
            dst_path = os.path.join(out_dir, dst_name)
            if os.path.exists(dst_path):
                try:
                    os.remove(dst_path)
                except Exception:
                    pass
            data, sr = sf.read(src_path, dtype="float32")
            sf.write(dst_path, data, sr, format="OGG", subtype="VORBIS")

    return song_length_ms


def map_csc_score_to_tier(score_val: float) -> int:
    """Map continuous CSC difficulty score to calibrated 0..6 song.ini tier."""
    s = float(score_val)
    if s < 1.8:
        return 0
    if s < 3.0:
        return 1
    if s < 4.4:
        return 2
    if s < 5.8:
        return 3
    if s < 7.5:
        return 4
    if s < 9.5:
        return 5
    return 6


def compute_csc_5lane_difficulty(
    score: EventList,
    track_name: str,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
) -> tuple[int, dict]:
    """
    v5.4 Multi-Factor CSC `diff_guitar` & `diff_bass` Calculator:
      Evaluates active 2-second sliding windows of the Expert chart (MIDI 96-100 + 101/102):
        score = 0.45 * nps_95 + 0.80 * anchor_vel + 2.50 * alt_strum_density + 0.65 * hopo_entropy
      and maps `score` onto tiers 0..6 (-1 if track has 0 Expert notes).
    """
    target_tk = None
    for ev in score.stream():
        if getattr(ev, "mtype", None) == M_TRACKNAME and str(getattr(ev, "value", "")).strip() == track_name:
            target_tk = int(getattr(ev, "tk", 0))
            break
    if target_tk is None:
        return -1, {"score": 0.0, "nps_95": 0.0, "anchor_vel": 0.0, "alt_strum_density": 0.0, "hopo_entropy": 0.0}

    gems_by_tick: dict[int, list[int]] = {}
    hopo_101_ticks: set[int] = set()
    strum_102_ticks: set[int] = set()
    for ev in score.stream():
        if isinstance(ev, NoteEvent) and int(getattr(ev, "tk", -1)) == target_tk:
            p = int(ev.n)
            t = int(ev.t)
            if 96 <= p <= 100:
                gems_by_tick.setdefault(t, []).append(p - 96)
            elif p == 101:
                hopo_101_ticks.add(t)
            elif p == 102:
                strum_102_ticks.add(t)

    if not gems_by_tick:
        return -1, {"score": 0.0, "nps_95": 0.0, "anchor_vel": 0.0, "alt_strum_density": 0.0, "hopo_entropy": 0.0}

    ticks_sorted = sorted(gems_by_tick.keys())
    lanes_list = [sorted(set(gems_by_tick[t])) for t in ticks_sorted]
    ticks_arr = np.asarray(ticks_sorted, dtype=np.float64)

    if beat_times is not None and beat_ticks is not None and len(beat_times) >= 2 and len(beat_ticks) >= 2:
        secs_arr = np.interp(ticks_arr, np.asarray(beat_ticks, dtype=np.float64), np.asarray(beat_times, dtype=np.float64))
    else:
        from auditor import _build_tick_to_sec_converter
        t2s, _ = _build_tick_to_sec_converter(score)
        secs_arr = np.asarray(t2s(ticks_arr), dtype=np.float64)

    n_on = len(ticks_sorted)
    is_hopo = [False] * n_on
    is_strum = [True] * n_on
    for k in range(1, n_on):
        dt_t = ticks_sorted[k] - ticks_sorted[k - 1]
        single_diff = len(lanes_list[k]) == 1 and len(lanes_list[k - 1]) == 1 and lanes_list[k] != lanes_list[k - 1]
        if single_diff and (ticks_sorted[k] in hopo_101_ticks or (dt_t <= 160 and ticks_sorted[k] not in strum_102_ticks)):
            is_hopo[k] = True
            is_strum[k] = False

    win_sec = 2.0
    step_sec = 0.5
    t_min = float(secs_arr[0])
    t_max = float(secs_arr[-1])
    starts = np.arange(t_min, max(t_min + 0.01, t_max - 0.25), step_sec)
    if starts.size == 0:
        starts = np.array([t_min], dtype=np.float64)

    win_nps = []
    win_anchor_vel = []
    win_alt_strum = []
    win_hopo_ent = []

    min_active = 2 if n_on >= 2 else 1
    for w0 in starts:
        w1 = w0 + win_sec
        idxs = [int(i) for i in np.where((secs_arr >= w0) & (secs_arr < w1))[0]]
        if len(idxs) < min_active:
            continue
        win_nps.append(float(len(idxs)) / win_sec)

        anchor_disp = 0.0
        fast_strums = 0
        hopo_transitions = []
        first_lanes = lanes_list[idxs[0]]
        hand_anchor = 1 if max(first_lanes) >= 4 and min(first_lanes) >= 1 else 0
        for pos in range(1, len(idxs)):
            k_cur = idxs[pos]
            k_prv = idxs[pos - 1]
            cur_l = lanes_list[k_cur]
            prv_l = lanes_list[k_prv]
            new_anchor = hand_anchor
            if max(cur_l) > hand_anchor + 3:
                new_anchor = max(cur_l) - 3
            if min(cur_l) < new_anchor:
                new_anchor = min(cur_l)
            box_shift = float(abs(new_anchor - hand_anchor))
            hand_anchor = new_anchor
            root_diff = abs(min(cur_l) - min(prv_l))
            if len(cur_l) >= 2 and len(prv_l) >= 2:
                anchor_disp += max(box_shift, 0.50 * float(root_diff))
            elif root_diff >= 3:
                anchor_disp += max(box_shift, 0.35 * float(root_diff - 1))
            else:
                anchor_disp += box_shift

            dt_t = ticks_sorted[k_cur] - ticks_sorted[k_prv]
            dt_s = float(secs_arr[k_cur] - secs_arr[k_prv])
            if is_strum[k_cur] and is_strum[k_prv] and dt_t <= 160 and 0.0 < dt_s <= 0.155:
                fast_strums += 1
            if is_hopo[k_cur]:
                hopo_transitions.append((min(prv_l), min(cur_l)))

        win_anchor_vel.append(anchor_disp / win_sec)
        win_alt_strum.append(float(fast_strums) / float(max(1, len(idxs))))
        if len(hopo_transitions) >= 2:
            _, cnts = np.unique(np.asarray(hopo_transitions, dtype=np.int32), axis=0, return_counts=True)
            probs = cnts.astype(np.float64) / float(np.sum(cnts))
            ent = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
            hopo_ratio = float(len(hopo_transitions)) / float(max(1, len(idxs) - 1))
            win_hopo_ent.append(ent * hopo_ratio)
        else:
            win_hopo_ent.append(0.0)

    if not win_nps:
        dur_span = max(win_sec, t_max - t_min)
        nps_95 = float(n_on) / dur_span
        anchor_vel = 0.0
        alt_strum_density = 0.0
        hopo_entropy = 0.0
    else:
        nps_95 = float(np.percentile(win_nps, 95))
        anchor_vel = float(np.percentile(win_anchor_vel, 90))
        alt_strum_density = float(np.percentile(win_alt_strum, 95))
        hopo_entropy = float(np.percentile(win_hopo_ent, 90))

    score_val = (
        0.45 * nps_95
        + 0.80 * anchor_vel
        + 2.50 * alt_strum_density
        + 0.65 * hopo_entropy
    )
    tier = map_csc_score_to_tier(score_val)
    return tier, {
        "score": round(float(score_val), 3),
        "nps_95": round(nps_95, 3),
        "anchor_vel": round(anchor_vel, 3),
        "alt_strum_density": round(alt_strum_density, 3),
        "hopo_entropy": round(hopo_entropy, 3),
    }


def write_song_ini(
    out_dir: str,
    song_length_ms: int,
    name: str,
    artist: str,
    album: str,
    genre: str,
    year: str,
    active_tracks: set[str] | None = None,
    timestamp: str = "",
    tag: str = "",
    bpm: float = 120.0,
    gem_counts: dict | None = None,
    album_track: int | str | None = None,
    playlist: str = "",
    playlist_track: int | str | None = None,
    chart_score: EventList | None = None,
    beat_times: np.ndarray | None = None,
    beat_ticks: np.ndarray | None = None,
    diff_guitar_override: int | None = None,
    diff_bass_override: int | None = None,
):
    """Write standard Clone Hero / YARG song.ini configuration based on included instrument tracks."""
    if active_tracks is None:
        active_tracks = {"PART GUITAR", "PART BASS", "PART DRUMS", "PART KEYS"}
    if "PART GUITAR" not in active_tracks:
        diff_g = -1
    elif diff_guitar_override is not None:
        diff_g = int(diff_guitar_override)
    elif chart_score is not None:
        csc_g, _ = compute_csc_5lane_difficulty(chart_score, "PART GUITAR", beat_times=beat_times, beat_ticks=beat_ticks)
        diff_g = csc_g if csc_g >= 0 else 3
    else:
        diff_g = 3

    if "PART BASS" not in active_tracks:
        diff_b = -1
    elif diff_bass_override is not None:
        diff_b = int(diff_bass_override)
    elif chart_score is not None:
        csc_b, _ = compute_csc_5lane_difficulty(chart_score, "PART BASS", beat_times=beat_times, beat_ticks=beat_ticks)
        diff_b = csc_b if csc_b >= 0 else 2
    else:
        diff_b = 2
    diff_d = 3 if "PART DRUMS" in active_tracks else -1
    diff_k = 3 if "PART KEYS" in active_tracks else -1
    diff_v = 3 if "PART VOCALS" in active_tracks else -1
    diff_vh = 3 if "HARM2" in active_tracks else -1

    full_name = name
    charter = "AutoCharter"
    loading_phrase = "AutoCharter Generated Chart"

    if timestamp and tag:
        full_name = f"{name} [{timestamp} | {tag}]"
        charter = f"AutoCharter ({tag} | {timestamp})"

        if gem_counts:
            counts_str = " | ".join(
                f"{k}: {v}" for k, v in gem_counts.items() if k in ["Expert", "Hard", "Medium", "Easy"]
            )
            loading_phrase = f"Build: {timestamp} | BPM: {bpm:.1f}\nGems: {counts_str}"
        else:
            loading_phrase = f"Build: {timestamp} | BPM: {bpm:.1f}"

    album_track_line = ""
    if album_track is not None and str(album_track).strip() != "":
        try:
            trk_int = int(str(album_track).strip())
            if trk_int > 0:
                album_track_line = f"album_track = {trk_int}\n"
        except Exception:
            pass

    playlist_lines = ""
    if playlist and str(playlist).strip():
        playlist_lines += f"playlist = {str(playlist).strip()}\n"
    if playlist_track is not None and str(playlist_track).strip() != "":
        try:
            pl_trk_int = int(str(playlist_track).strip())
            if pl_trk_int > 0:
                playlist_lines += f"playlist_track = {pl_trk_int}\n"
        except Exception:
            pass

    ini_path = os.path.join(out_dir, "song.ini")
    ini_content = f"""[song]
name = {full_name}
artist = {artist}
album = {album}
genre = {genre}
year = {year}
{album_track_line}{playlist_lines}charter = {charter}
song_length = {song_length_ms}
preview_start_time = 45000
pro_drums = True
diff_guitar = {diff_g}
diff_bass = {diff_b}
diff_drums = {diff_d}
diff_drums_real = {diff_d}
diff_keys = {diff_k}
diff_vocals = {diff_v}
diff_vocals_harm = {diff_vh}
diff_band = 3
loading_phrase = {loading_phrase}
"""
    with open(ini_path, "w", encoding="utf-8") as f:
        f.write(ini_content)
    return ini_path, diff_k


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 4: Add Drum Fills, EVENTS & BEAT tracks, encode .ogg stems, and package song.ini"
    )
    parser.add_argument("--stem-dir", default=DEFAULT_STEM_DIR, help="Path to separated 6-stem directory")
    parser.add_argument("--grid-out", default=DEFAULT_GRID_NPZ, help="Path to beat grid .npz file")
    parser.add_argument("--midi-in", default=DEFAULT_MIDI_IN, help="Input MIDI path")
    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR, help="Output Clone Hero / YARG song folder")
    parser.add_argument("--name", default="Agape", help="Song title for song.ini")
    parser.add_argument("--artist", default="Bear's Den", help="Artist name for song.ini")
    parser.add_argument("--album", default="Islands", help="Album name for song.ini")
    parser.add_argument("--genre", default="Indie Folk", help="Genre for song.ini")
    parser.add_argument("--year", default="2014", help="Release year for song.ini")
    parser.add_argument("--album-track", default="", help="Album track number for song.ini")
    parser.add_argument("--audio-path", default="", help="Source audio file path for ID3 tags / cover art")
    parser.add_argument("--album-dir", default="", help="Source album directory for folder cover art")
    parser.add_argument("--lyrics", default="", help="Explicit path to synced .lrc or plain .txt lyrics file")
    parser.add_argument(
        "--no-vocals",
        "--instrumental",
        dest="no_vocals",
        action="store_true",
        help="Omit vocals.ogg from the packaged output folder",
    )
    parser.add_argument(
        "--whisper",
        action="store_true",
        help="Enable Whisper transcription fallback when no .lrc/.txt/ID3 lyrics exist",
    )
    parser.add_argument(
        "--mute-keys-audio",
        action="store_true",
        help="Do not fold piano.wav into song.ogg when PART KEYS is explicitly excluded (--no-keys)",
    )
    parser.add_argument("--timestamp", default="", help="Build timestamp")
    parser.add_argument("--tag", default="", help="Build tag")
    parser.add_argument("--bpm", default=120.0, type=float, help="Global BPM")
    parser.add_argument("--gem-counts", default="", help="JSON string of gem counts")
    parser.add_argument("--song-id", default="", help="Original Song ID for ogg reuse")
    parser.add_argument("--playlist", default="", help="Playlist name for song.ini (e.g. '7-Bit Rocker Benchmark')")
    parser.add_argument("--playlist-track", default="", help="Playlist track order number for song.ini")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    output_notes_mid = os.path.join(args.out_dir, "notes.mid")

    print(f"1. Loading beat grid ('{args.grid_out}') and MIDI ('{args.midi_in}')...", flush=True)
    grid_data = np.load(args.grid_out)
    beat_times = grid_data["beat_times"]
    beat_ticks = grid_data["beat_ticks"]
    base_score = pt.readsmf(args.midi_in)

    print("2. Adding Drum Fills (120-124), Stage 5 Vocals/Harmonies, EVENTS track, and BEAT track...", flush=True)
    final_score, midi_summary = build_drum_fills_events_and_beat(
        base_score,
        beat_times,
        beat_ticks,
        stem_dir=args.stem_dir,
        global_bpm=args.bpm,
        song_title=args.name,
        force_instrumental=args.no_vocals,
        use_whisper=args.whisper,
        lyrics_path=args.lyrics or None,
        audio_path=args.audio_path or None,
        album_dir=args.album_dir or None,
        song_id=args.song_id,
    )

    if os.path.abspath(args.midi_in) != os.path.abspath(output_notes_mid):
        final_score.writesmf(args.midi_in)
    final_score.writesmf(output_notes_mid)
    vox_sum = midi_summary.get("vocal_summary", {})
    if vox_sum.get("active"):
        vox_line = (
            f"   - Stage 5 Vocals/Harmonies : PART VOCALS={vox_sum['part_vocals_notes']} notes "
            f"({vox_sum['phrases']} phrases, {vox_sum['overdrive_phrases']} OD, "
            f"HARM1={vox_sum['harm1_notes']}, HARM2={vox_sum['harm2_notes']}, "
            f"Source={vox_sum.get('lyric_source', 'Auto')})\n"
        )
    else:
        vox_line = f"   - Stage 5 Vocals/Harmonies : Skipped ({vox_sum.get('reason', 'Inactive')})\n"
    print(
        f"   Saved {midi_summary['total_tracks']}-track Format-1 SMF to '{output_notes_mid}'\n"
        f"   - Active Instruments       : {', '.join(sorted(midi_summary['active_tracks']))}\n"
        f"   - Drum Fill Lanes (120-124): {midi_summary['drum_fills']} fills ({midi_summary['drum_fill_notes']} NoteEvents)\n"
        f"{vox_line}"
        f"   - EVENTS Track (tk={midi_summary['events_tk']})      : {midi_summary['events_count']} text events ({midi_summary['practice_sections']} practice sections)\n"
        f"   - BEAT Track (tk={midi_summary['beat_tk']})        : {midi_summary['beat_markers']} beat markers (Pitch 12/13)",
        flush=True,
    )

    print("3. Converting separated stems to multi-track Ogg Vorbis files...", flush=True)
    has_keys = "PART KEYS" in midi_summary["active_tracks"]
    song_length_ms = convert_stems_to_ogg(
        args.stem_dir,
        args.out_dir,
        song_id=args.song_id,
        include_keys=has_keys,
        include_vocals=not args.no_vocals,
        fold_skipped_piano_into_song=not args.mute_keys_audio,
    )

    art_path = export_album_art(
        audio_path=args.audio_path or None,
        out_dir=args.out_dir,
        album_dir=args.album_dir or None,
    )
    if art_path:
        print(f"   Extracted/copied album cover art -> '{art_path}'", flush=True)

    import json
    gem_counts = {}
    if args.gem_counts:
        try:
            gem_counts = json.loads(args.gem_counts)
        except Exception:
            pass

    song_length_ms = max(int(song_length_ms), int(midi_summary.get("min_song_length_ms", 0)))
    csc_g_tier, csc_g_info = compute_csc_5lane_difficulty(
        final_score, "PART GUITAR", beat_times=beat_times, beat_ticks=beat_ticks
    )
    csc_b_tier, csc_b_info = compute_csc_5lane_difficulty(
        final_score, "PART BASS", beat_times=beat_times, beat_ticks=beat_ticks
    )
    ini_path, diff_k = write_song_ini(
        out_dir=args.out_dir,
        song_length_ms=song_length_ms,
        name=args.name,
        artist=args.artist,
        album=args.album,
        genre=args.genre,
        year=args.year,
        active_tracks=midi_summary["active_tracks"],
        timestamp=args.timestamp,
        tag=args.tag,
        bpm=args.bpm,
        gem_counts=gem_counts,
        album_track=args.album_track,
        playlist=args.playlist,
        playlist_track=args.playlist_track,
        chart_score=final_score,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        diff_guitar_override=(csc_g_tier if csc_g_tier >= 0 else None),
        diff_bass_override=(csc_b_tier if csc_b_tier >= 0 else None),
    )
    print(
        f"4. Generated '{ini_path}' (song_length = {song_length_ms} ms, "
        f"diff_guitar = {csc_g_tier} [CSC={csc_g_info['score']:.2f}], "
        f"diff_bass = {csc_b_tier} [CSC={csc_b_info['score']:.2f}], "
        f"diff_keys = {diff_k})...",
        flush=True,
    )

    print(f"\n=== PACKAGED SONG DIRECTORY: {args.out_dir} ===", flush=True)
    for fname in sorted(os.listdir(args.out_dir)):
        fpath = os.path.join(args.out_dir, fname)
        size_bytes = os.path.getsize(fpath)
        size_kb = size_bytes / 1024.0
        size_mb = size_kb / 1024.0
        if size_mb >= 1.0:
            print(f"  - {fname:<15} : {size_bytes:>10,} bytes ({size_mb:.2f} MB)", flush=True)
        else:
            print(f"  - {fname:<15} : {size_bytes:>10,} bytes ({size_kb:.2f} KB)", flush=True)


if __name__ == "__main__":
    main()
