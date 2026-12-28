"""Clone Hero .chart parser and .chart -> RB3-compliant .mid converter."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field

from seven_bit_rocker.converter.formats.midi import (
    MidiEvent,
    MidiFile,
    MidiTrack,
    estimate_midi_duration_ms,
    serialize_midi,
)

RB3_PPQ = 480

# Mapping from .chart section name -> (RB3 track name, base MIDI note for 5-lane)
_CHART_DIFF_MAP: dict[str, tuple[str, int]] = {
    "EasySingle": ("PART GUITAR", 60),
    "MediumSingle": ("PART GUITAR", 72),
    "HardSingle": ("PART GUITAR", 84),
    "ExpertSingle": ("PART GUITAR", 96),
    "EasyDoubleBass": ("PART BASS", 60),
    "MediumDoubleBass": ("PART BASS", 72),
    "HardDoubleBass": ("PART BASS", 84),
    "ExpertDoubleBass": ("PART BASS", 96),
    "EasyDrums": ("PART DRUMS", 60),
    "MediumDrums": ("PART DRUMS", 72),
    "HardDrums": ("PART DRUMS", 84),
    "ExpertDrums": ("PART DRUMS", 96),
    "EasyKeyboard": ("PART KEYS", 60),
    "MediumKeyboard": ("PART KEYS", 72),
    "HardKeyboard": ("PART KEYS", 84),
    "ExpertKeyboard": ("PART KEYS", 96),
}


@dataclass
class ChartNote:
    tick: int
    lane: int
    length: int


@dataclass
class ChartSpecial:
    tick: int
    kind: int
    length: int


@dataclass
class ParsedChart:
    song_props: dict[str, str] = field(default_factory=dict)
    tempos: list[tuple[int, int]] = field(default_factory=list)  # (tick, bpm*1000)
    time_sigs: list[tuple[int, int, int]] = field(default_factory=list)  # (tick, num, den_pow2)
    events: list[tuple[int, str]] = field(default_factory=list)
    sections: dict[str, tuple[list[ChartNote], list[ChartSpecial]]] = field(default_factory=dict)

    @property
    def resolution(self) -> int:
        try:
            return max(1, int(self.song_props.get("Resolution", "192")))
        except ValueError:
            return 192

    @property
    def instruments(self) -> list[str]:
        found: list[str] = []
        mapping = {
            "Single": "guitar",
            "DoubleBass": "bass",
            "Drums": "drums",
            "Keyboard": "keys",
        }
        for sec, (notes, _) in self.sections.items():
            if not notes:
                continue
            for suffix, inst in mapping.items():
                if sec.endswith(suffix) and inst not in found:
                    found.append(inst)
        return found


_PROP_RE = re.compile(r'^\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*$')
_SYNC_RE = re.compile(r'^\s*(\d+)\s*=\s*([A-Z]+)\s+(.+?)\s*$')
_EVENT_RE = re.compile(r'^\s*(\d+)\s*=\s*E\s+"?(.*?)"?\s*$')
_NOTE_RE = re.compile(r'^\s*(\d+)\s*=\s*N\s+(\d+)\s+(\d+)\s*$')
_SPEC_RE = re.compile(r'^\s*(\d+)\s*=\s*S\s+(\d+)\s+(\d+)\s*$')


def parse_chart(raw: bytes | str) -> ParsedChart:
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    else:
        text = raw.lstrip("\ufeff")

    chart = ParsedChart()
    current_sec = ""
    in_block = False

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            current_sec = s[1:-1]
            in_block = False
            continue
        if s == "{":
            in_block = True
            if current_sec in _CHART_DIFF_MAP and current_sec not in chart.sections:
                chart.sections[current_sec] = ([], [])
            continue
        if s == "}":
            in_block = False
            continue
        if not in_block:
            continue

        if current_sec == "Song":
            m = _PROP_RE.match(s)
            if m:
                k = m.group(1)
                v = m.group(2).strip()
                if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                    v = v[1:-1]
                chart.song_props[k] = v
        elif current_sec == "SyncTrack":
            m = _SYNC_RE.match(s)
            if m:
                tick = int(m.group(1))
                kind = m.group(2)
                args = m.group(3).split()
                if kind == "B" and args:
                    chart.tempos.append((tick, int(args[0])))
                elif kind == "TS" and args:
                    num = int(args[0])
                    den_pow = int(args[1]) if len(args) > 1 else 2
                    chart.time_sigs.append((tick, num, den_pow))
        elif current_sec == "Events":
            m = _EVENT_RE.match(s)
            if m:
                chart.events.append((int(m.group(1)), m.group(2).strip()))
        elif current_sec in _CHART_DIFF_MAP:
            mn = _NOTE_RE.match(s)
            if mn:
                notes, _ = chart.sections[current_sec]
                notes.append(ChartNote(int(mn.group(1)), int(mn.group(2)), int(mn.group(3))))
                continue
            ms = _SPEC_RE.match(s)
            if ms:
                _, specs = chart.sections[current_sec]
                specs.append(ChartSpecial(int(ms.group(1)), int(ms.group(2)), int(ms.group(3))))

    if not chart.tempos:
        chart.tempos.append((0, 120000))
    if not chart.time_sigs:
        chart.time_sigs.append((0, 4, 2))
    return chart


def _scale_tick(tick: int, src_res: int) -> int:
    return int(round((tick * RB3_PPQ) / src_res))


def _add_note(events: list[MidiEvent], tick: int, length: int, pitch: int, vel: int = 100) -> None:
    dur = max(1, length)
    events.append(MidiEvent(tick=tick, kind="channel", status=0x90, channel=0, data1=pitch, data2=vel))
    events.append(MidiEvent(tick=tick + dur, kind="channel", status=0x80, channel=0, data1=pitch, data2=0))


def chart_to_midi(chart: ParsedChart, fallback_duration_ms: int = 0) -> tuple[MidiFile, int]:
    """Convert a ParsedChart into an RB3-compliant 480 PPQ MidiFile and return (midi, duration_ms)."""
    src_res = chart.resolution
    midi = MidiFile(format_type=1, ticks_per_beat=RB3_PPQ)

    # Track 0: Tempo + Time Signatures
    tempo_track = MidiTrack()
    tempo_track.set_name(chart.song_props.get("Name", "Tempo Map"))
    for tick, bpm_milli in sorted(chart.tempos, key=lambda x: x[0]):
        bpm = max(1.0, bpm_milli / 1000.0)
        us_per_beat = int(round(60_000_000.0 / bpm))
        b3 = struct.pack(">I", us_per_beat)[1:]  # 24-bit BE
        tempo_track.events.append(
            MidiEvent(tick=_scale_tick(tick, src_res), kind="meta", meta_type=0x51, data=b3)
        )
    for tick, num, den_pow in sorted(chart.time_sigs, key=lambda x: x[0]):
        ts_bytes = bytes([max(1, num) & 0xFF, max(0, den_pow) & 0xFF, 24, 8])
        tempo_track.events.append(
            MidiEvent(tick=_scale_tick(tick, src_res), kind="meta", meta_type=0x58, data=ts_bytes)
        )
    midi.tracks.append(tempo_track)

    max_note_tick = 0
    track_events: dict[str, list[MidiEvent]] = {}

    for sec_name, (notes, specials) in chart.sections.items():
        if not notes:
            continue
        rb_track_name, base_pitch = _CHART_DIFF_MAP[sec_name]
        evs = track_events.setdefault(rb_track_name, [])
        is_drums = rb_track_name == "PART DRUMS"

        # Group notes by tick so forced HOPO / strum / cymbal modifiers can inspect chord
        by_tick: dict[int, list[ChartNote]] = {}
        for n in notes:
            by_tick.setdefault(n.tick, []).append(n)

        for raw_tick, tick_notes in sorted(by_tick.items(), key=lambda x: x[0]):
            t_rb = _scale_tick(raw_tick, src_res)
            lanes = {n.lane: max(1, _scale_tick(n.length, src_res)) for n in tick_notes}
            default_len = max(60, min(lanes.values())) if lanes else 60

            if is_drums:
                # Lanes: 0=kick, 1=red, 2=yellow, 3=blue, 4=green (5 in 5-lane CH -> green)
                # 32=double kick -> map to kick (base+0); 66/67/68 = pro cymbal flags for Y/B/G
                has_cym_y = 66 in lanes
                has_cym_b = 67 in lanes
                has_cym_g = 68 in lanes
                for lane, dur in lanes.items():
                    if lane in (0, 1, 2, 3, 4):
                        pitch = base_pitch + lane
                        _add_note(evs, t_rb, dur, pitch)
                        max_note_tick = max(max_note_tick, t_rb + dur)
                    elif lane == 5:
                        _add_note(evs, t_rb, dur, base_pitch + 4)
                        max_note_tick = max(max_note_tick, t_rb + dur)
                    elif lane == 32:
                        _add_note(evs, t_rb, dur, base_pitch)
                        max_note_tick = max(max_note_tick, t_rb + dur)
                # RB3 pro-drum cymbal tom markers (110=Y, 111=B, 112=G; note-on means TOM,
                # wait: in RB3, 110/111/112 ON = TOM (non-cymbal), OFF = cymbal, or vice-versa?
                # Actually in RB3 MIDI spec, 110/111/112 are TOM markers; Expert/all-diff cymbal charts
                # only emit 110/111/112 for non-cymbals if pro-drums, OR if cymbal markers exist on yellow/blue/green
                # we emit tom markers for any Y/B/G that are NOT flagged as cymbals when pro-drums is active!)
                if has_cym_y or has_cym_b or has_cym_g:
                    if 2 in lanes and not has_cym_y:
                        _add_note(evs, t_rb, lanes[2], 110)
                    if 3 in lanes and not has_cym_b:
                        _add_note(evs, t_rb, lanes[3], 111)
                    if (4 in lanes or 5 in lanes) and not has_cym_g:
                        _add_note(evs, t_rb, lanes.get(4, lanes.get(5, default_len)), 112)
            else:
                # Guitar / Bass / Keys
                # Lanes 0..4 -> base_pitch + 0..4, lane 7 -> open note (RB3 maps open or green; use base+0)
                # Lane 5 -> force invert HOPO (emit base+5 for Expert/Hard), Lane 6 -> tap (note 104)
                for lane, dur in lanes.items():
                    if 0 <= lane <= 4:
                        _add_note(evs, t_rb, dur, base_pitch + lane)
                        max_note_tick = max(max_note_tick, t_rb + dur)
                    elif lane == 7:
                        _add_note(evs, t_rb, dur, base_pitch)
                        max_note_tick = max(max_note_tick, t_rb + dur)
                    elif lane == 5:
                        _add_note(evs, t_rb, default_len, base_pitch + 5)
                    elif lane == 6 and rb_track_name in ("PART GUITAR", "PART BASS"):
                        _add_note(evs, t_rb, default_len, 104)

        # Star Power / Overdrive phrases: S 2 <tick> <len> -> MIDI note 116
        for sp in specials:
            if sp.kind == 2:
                t_rb = _scale_tick(sp.tick, src_res)
                dur = max(120, _scale_tick(sp.length, src_res))
                _add_note(evs, t_rb, dur, 116)
                max_note_tick = max(max_note_tick, t_rb + dur)

    for trk_name, evs in track_events.items():
        trk = MidiTrack(events=evs)
        trk.set_name(trk_name)
        midi.tracks.append(trk)

    # Determine end tick (at least max_note_tick + 2 beats, or fallback audio duration)
    end_tick = max(max_note_tick + RB3_PPQ * 2, RB3_PPQ * 8)
    if fallback_duration_ms > 0:
        cur_ms = estimate_midi_duration_ms(midi)
        if cur_ms < fallback_duration_ms:
            last_bpm_milli = sorted(chart.tempos, key=lambda x: x[0])[-1][1]
            bpm = max(1.0, last_bpm_milli / 1000.0)
            extra_ticks = int(round(((fallback_duration_ms - cur_ms) / 1000.0) * (bpm / 60.0) * RB3_PPQ))
            end_tick = max(end_tick, max_note_tick + extra_ticks)

    # BEAT track (note 12 = measure downbeat, note 13 = upbeat)
    beat_evs: list[MidiEvent] = []
    tick_cursor = 0
    beat_idx = 0
    ts_num = chart.time_sigs[0][1] if chart.time_sigs else 4
    while tick_cursor < end_tick:
        pitch = 12 if (beat_idx % max(1, ts_num) == 0) else 13
        _add_note(beat_evs, tick_cursor, 60, pitch, vel=96)
        tick_cursor += RB3_PPQ
        beat_idx += 1
    beat_trk = MidiTrack(events=beat_evs)
    beat_trk.set_name("BEAT")
    midi.tracks.append(beat_trk)

    # EVENTS track ([music_start], [prc_...], [music_end], [end])
    ev_list: list[MidiEvent] = [
        MidiEvent(tick=0, kind="meta", meta_type=0x01, data=b"[music_start]")
    ]
    for raw_tick, text in sorted(chart.events, key=lambda x: x[0]):
        t_rb = _scale_tick(raw_tick, src_res)
        if text.lower().startswith("section "):
            sec_label = text[8:].strip().lower().replace(" ", "_")
            sec_label = re.sub(r"[^a-z0-9_]", "", sec_label) or "section"
            ev_list.append(
                MidiEvent(tick=t_rb, kind="meta", meta_type=0x01, data=f"[prc_{sec_label}]".encode("utf-8"))
            )
    music_end_tick = max(RB3_PPQ * 4, end_tick - RB3_PPQ)
    ev_list.append(MidiEvent(tick=music_end_tick, kind="meta", meta_type=0x01, data=b"[music_end]"))
    ev_list.append(MidiEvent(tick=end_tick, kind="meta", meta_type=0x01, data=b"[end]"))
    events_trk = MidiTrack(events=ev_list)
    events_trk.set_name("EVENTS")
    midi.tracks.append(events_trk)

    duration_ms = max(estimate_midi_duration_ms(midi), fallback_duration_ms)
    return midi, duration_ms


def chart_bytes_to_midi_bytes(raw: bytes | str, fallback_duration_ms: int = 0) -> tuple[bytes, int, ParsedChart]:
    chart = parse_chart(raw)
    midi, dur_ms = chart_to_midi(chart, fallback_duration_ms=fallback_duration_ms)
    return serialize_midi(midi), dur_ms, chart
