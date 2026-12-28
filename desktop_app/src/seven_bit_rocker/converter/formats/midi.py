"""Pure-Python Standard MIDI File (SMF Type 0 / Type 1) reader and writer."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field


class MidiError(Exception):
    pass


@dataclass
class MidiEvent:
    tick: int
    kind: str  # "meta", "channel", "sysex"
    # For meta: meta_type (int), data (bytes)
    # For channel: status (int, e.g. 0x90), channel (int), data1 (int), data2 (int | None)
    # For sysex: status (int), data (bytes)
    meta_type: int = 0
    status: int = 0
    channel: int = 0
    data1: int = 0
    data2: int | None = None
    data: bytes = b""


@dataclass
class MidiTrack:
    events: list[MidiEvent] = field(default_factory=list)

    @property
    def name(self) -> str:
        for ev in self.events:
            if ev.kind == "meta" and ev.meta_type == 0x03:
                return ev.data.decode("utf-8", errors="replace").strip("\x00")
        return ""

    def set_name(self, name: str) -> None:
        encoded = name.encode("utf-8")
        for ev in self.events:
            if ev.kind == "meta" and ev.meta_type == 0x03:
                ev.data = encoded
                return
        self.events.insert(0, MidiEvent(tick=0, kind="meta", meta_type=0x03, data=encoded))


@dataclass
class MidiFile:
    format_type: int = 1
    ticks_per_beat: int = 480
    tracks: list[MidiTrack] = field(default_factory=list)

    def get_track(self, name: str) -> MidiTrack | None:
        target = name.strip().lower()
        for t in self.tracks:
            if t.name.strip().lower() == target:
                return t
        return None


def _read_vlq(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        if pos >= len(buf):
            raise MidiError("Unexpected EOF reading VLQ")
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def _write_vlq(val: int) -> bytes:
    if val < 0:
        val = 0
    out = [val & 0x7F]
    val >>= 7
    while val > 0:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.reverse()
    return bytes(out)


def parse_midi(data: bytes) -> MidiFile:
    if len(data) < 14 or data[0:4] != b"MThd":
        raise MidiError("Invalid MIDI header (missing MThd)")
    hdr_len = struct.unpack_from(">I", data, 4)[0]
    fmt, n_tracks, division = struct.unpack_from(">HHH", data, 8)
    if division & 0x8000:
        raise MidiError("SMPTE MIDI time division is not supported")
    pos = 8 + hdr_len
    tracks: list[MidiTrack] = []

    for _ in range(n_tracks):
        if pos + 8 > len(data):
            break
        chunk_id = data[pos : pos + 4]
        chunk_len = struct.unpack_from(">I", data, pos + 4)[0]
        pos += 8
        chunk = data[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_id != b"MTrk":
            continue

        t_pos = 0
        t_len = len(chunk)
        tick = 0
        running_status = 0
        events: list[MidiEvent] = []

        while t_pos < t_len:
            delta, t_pos = _read_vlq(chunk, t_pos)
            tick += delta
            if t_pos >= t_len:
                break
            status = chunk[t_pos]
            if status < 0x80:
                if running_status == 0:
                    raise MidiError("MIDI running status used before status byte")
                status = running_status
            else:
                t_pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if t_pos >= t_len:
                    break
                meta_type = chunk[t_pos]
                t_pos += 1
                length, t_pos = _read_vlq(chunk, t_pos)
                mdata = chunk[t_pos : t_pos + length]
                t_pos += length
                if meta_type == 0x2F:
                    events.append(MidiEvent(tick=tick, kind="meta", meta_type=0x2F))
                    break
                events.append(MidiEvent(tick=tick, kind="meta", meta_type=meta_type, data=mdata))
            elif status in (0xF0, 0xF7):
                length, t_pos = _read_vlq(chunk, t_pos)
                sdata = chunk[t_pos : t_pos + length]
                t_pos += length
                events.append(MidiEvent(tick=tick, kind="sysex", status=status, data=sdata))
            else:
                ev_type = status & 0xF0
                ch = status & 0x0F
                if t_pos >= t_len:
                    break
                d1 = chunk[t_pos]
                t_pos += 1
                d2: int | None = None
                if ev_type not in (0xC0, 0xD0):
                    if t_pos < t_len:
                        d2 = chunk[t_pos]
                        t_pos += 1
                events.append(
                    MidiEvent(
                        tick=tick,
                        kind="channel",
                        status=ev_type,
                        channel=ch,
                        data1=d1,
                        data2=d2,
                    )
                )

        tracks.append(MidiTrack(events=events))

    return MidiFile(format_type=fmt, ticks_per_beat=division, tracks=tracks)


def serialize_midi(midi: MidiFile) -> bytes:
    out = bytearray()
    out.extend(b"MThd")
    out.extend(struct.pack(">IHHH", 6, midi.format_type, len(midi.tracks), midi.ticks_per_beat))

    for track in midi.tracks:
        # Sort stably by tick, ensuring End-of-Track (0x2F) is last
        non_eot = [e for e in track.events if not (e.kind == "meta" and e.meta_type == 0x2F)]
        non_eot.sort(key=lambda e: e.tick)
        max_tick = non_eot[-1].tick if non_eot else 0
        eot = MidiEvent(tick=max_tick, kind="meta", meta_type=0x2F)
        ordered = non_eot + [eot]

        tbuf = bytearray()
        prev_tick = 0
        for ev in ordered:
            delta = max(0, ev.tick - prev_tick)
            prev_tick = ev.tick
            tbuf.extend(_write_vlq(delta))
            if ev.kind == "meta":
                tbuf.append(0xFF)
                tbuf.append(ev.meta_type & 0x7F)
                tbuf.extend(_write_vlq(len(ev.data)))
                tbuf.extend(ev.data)
            elif ev.kind == "sysex":
                tbuf.append(ev.status or 0xF0)
                tbuf.extend(_write_vlq(len(ev.data)))
                tbuf.extend(ev.data)
            elif ev.kind == "channel":
                tbuf.append((ev.status & 0xF0) | (ev.channel & 0x0F))
                tbuf.append(ev.data1 & 0x7F)
                if (ev.status & 0xF0) not in (0xC0, 0xD0):
                    tbuf.append((ev.data2 if ev.data2 is not None else 0) & 0x7F)

        out.extend(b"MTrk")
        out.extend(struct.pack(">I", len(tbuf)))
        out.extend(tbuf)

    return bytes(out)


def detect_instruments_from_midi(midi: MidiFile) -> list[str]:
    """Return canonical instrument names present in an RB3/CH MIDI."""
    mapping = {
        "part guitar": "guitar",
        "part bass": "bass",
        "part drums": "drums",
        "part real_drums": "drums",
        "part vocals": "vocals",
        "part keys": "keys",
        "part real_keys_x": "pro_keys",
        "part real_guitar": "pro_guitar",
        "part real_bass": "pro_bass",
    }
    found: list[str] = []
    for t in midi.tracks:
        name = t.name.strip().lower()
        inst = mapping.get(name)
        if inst and inst not in found:
            # Verify it actually has note events
            if any(e.kind == "channel" and e.status == 0x90 and (e.data2 or 0) > 0 for e in t.events):
                found.append(inst)
    return found


def estimate_midi_duration_ms(midi: MidiFile) -> int:
    """Compute song duration in ms from tempo map and maximum event tick."""
    tpb = midi.ticks_per_beat or 480
    tempos: list[tuple[int, int]] = [(0, 500000)]  # (tick, us_per_beat)
    max_tick = 0
    for trk in midi.tracks:
        for ev in trk.events:
            if ev.tick > max_tick:
                max_tick = ev.tick
            if ev.kind == "meta" and ev.meta_type == 0x51 and len(ev.data) == 3:
                us = (ev.data[0] << 16) | (ev.data[1] << 8) | ev.data[2]
                tempos.append((ev.tick, max(1000, us)))

    tempos.sort(key=lambda x: x[0])
    # Deduplicate same-tick tempos keeping latest
    dedup: list[tuple[int, int]] = []
    for t, us in tempos:
        if dedup and dedup[-1][0] == t:
            dedup[-1] = (t, us)
        else:
            dedup.append((t, us))

    total_us = 0.0
    for i, (t0, us) in enumerate(dedup):
        t1 = dedup[i + 1][0] if i + 1 < len(dedup) else max_tick
        if t1 > t0:
            total_us += ((t1 - t0) / tpb) * us
    return int(round(total_us / 1000.0))
