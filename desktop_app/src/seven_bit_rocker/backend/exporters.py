"""Multi-platform rhythm-game chart exporters & 7-Bit Transformer conversion core.

Supports converting and packaging AutoCharter's 480-PPQN `notes.mid` output folder into:
  1. `yarg_folder`     — Ready-to-play YARG Song Folder (`notes.mid` + `.ogg` stems + `song.ini`)
  2. `clonehero_chart` — Clone Hero & Moonscraper Folder (`notes.mid` + `notes.chart` + `.ogg` stems)
  3. `sng_package`     — Single-file `.sng` v1 binary container (official `SNGPKG` spec for YARG & CH)
  4. `rb3_authoring`   — Strict Rock Band 3 / Magma / REAPER / C3 authoring package

Designed with zero mandatory third-party dependencies (pure Python stdlib + optional NumPy XOR
acceleration) so this module can also power the standalone 7-Bit Transformer utility.
"""

from __future__ import annotations

import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExportFormatSpec:
    """Metadata describing a selectable output platform/format in the 7BR UI."""

    key: str
    label: str
    short_label: str
    pipeline_target: str  # "rb3" | "yarg" | "clonehero"
    description: str


EXPORT_FORMATS: tuple[ExportFormatSpec, ...] = (
    ExportFormatSpec(
        key="yarg_folder",
        label="YARG — Song Folder (notes.mid + Multi-Stem .ogg)",
        short_label="YARG FOLDER",
        pipeline_target="yarg",
        description="Ready-to-play YARG song folder with Lead + Rhythm Guitar, Authentic Bass, Pro Drums, Pro Keys & Vocals/Harmonies.",
    ),
    ExportFormatSpec(
        key="clonehero_chart",
        label="Clone Hero / Moonscraper — Folder (notes.chart + notes.mid + .ogg)",
        short_label="CLONE HERO + .CHART",
        pipeline_target="clonehero",
        description="Includes notes.mid + synced Moonscraper notes.chart (480 res) with Lead + Rhythm Guitar & Authentic Bass.",
    ),
    ExportFormatSpec(
        key="sng_package",
        label="Single-File .sng Package (YARG & Clone Hero v1.1+)",
        short_label="SINGLE-FILE .SNG",
        pipeline_target="yarg",
        description="Packs audio stems, album art, song.ini & Lead/Rhythm/Bass chart into a single drag-and-drop .sng file.",
    ),
    ExportFormatSpec(
        key="rb3_authoring",
        label="Rock Band 3 — Magma / REAPER Authoring Pack (Strict CARV MIDI)",
        short_label="RB3 AUTHORING",
        pipeline_target="rb3",
        description="Strict RBN 2.0 / Magma / CARV-compliant 480-PPQN notes.mid (Lead Guitar + Combined Bass companion).",
    ),
)

EXPORT_FORMAT_BY_KEY: dict[str, ExportFormatSpec] = {spec.key: spec for spec in EXPORT_FORMATS}
DEFAULT_EXPORT_FORMAT: str = "yarg_folder"


def normalize_export_format(key: str | None) -> ExportFormatSpec:
    """Resolve an export format key (with forgiving aliases) to its canonical ExportFormatSpec."""
    raw = (key or DEFAULT_EXPORT_FORMAT).strip().lower()
    aliases = {
        "yarg": "yarg_folder",
        "yarg_folder": "yarg_folder",
        "clonehero": "clonehero_chart",
        "clonehero_chart": "clonehero_chart",
        "ch": "clonehero_chart",
        "chart": "clonehero_chart",
        "sng": "sng_package",
        "sng_package": "sng_package",
        "rb3": "rb3_authoring",
        "rb3_authoring": "rb3_authoring",
    }
    resolved = aliases.get(raw, DEFAULT_EXPORT_FORMAT)
    return EXPORT_FORMAT_BY_KEY[resolved]


# ==============================================================================
# 1. PURE-STDLIB STANDARD MIDI FILE (SMF) READER
# ==============================================================================


def _read_vlq(buf: memoryview, pos: int) -> tuple[int, int]:
    """Read a big-endian MIDI variable-length quantity starting at `pos`."""
    value = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Truncated MIDI variable-length quantity.")
        b = buf[pos]
        pos += 1
        value = (value << 7) | (b & 0x7F)
        if not (b & 0x80):
            return value, pos


def read_smf_raw(midi_bytes: bytes) -> tuple[int, list[list[tuple[int, str, tuple]]]]:
    """Parse a Format-0/1 Standard MIDI File into `(tpqn, tracks)`.

    Each track is a list of `(abs_tick, kind, payload)` tuples where `kind` is one of:
      - `"track_name"`: `(name_str,)`
      - `"text"`:       `(text_str,)`
      - `"lyric"`:      `(lyric_str,)`
      - `"tempo"`:      `(mpqn_int,)`
      - `"timesig"`:    `(numerator, denom_pow2)`
      - `"note_on"`:    `(channel, pitch, velocity)`
      - `"note_off"`:   `(channel, pitch)`
      - `"sysex"`:      `(raw_bytes,)`
    """
    mv = memoryview(midi_bytes)
    if len(mv) < 14 or bytes(mv[0:4]) != b"MThd":
        raise ValueError("Invalid MIDI file: missing MThd header.")
    hdr_len, _fmt, n_tracks, division = struct.unpack(">IHHH", mv[4:14])
    if division & 0x8000:
        raise ValueError("SMPTE timecode MIDI files are not supported.")
    tpqn = int(division)
    pos = 8 + hdr_len
    tracks: list[list[tuple[int, str, tuple]]] = []

    for _ in range(n_tracks):
        if pos + 8 > len(mv):
            break
        chunk_id = bytes(mv[pos : pos + 4])
        chunk_len = struct.unpack(">I", mv[pos + 4 : pos + 8])[0]
        pos += 8
        end_pos = min(len(mv), pos + chunk_len)
        if chunk_id != b"MTrk":
            pos = end_pos
            continue

        events: list[tuple[int, str, tuple]] = []
        t_pos = pos
        abs_tick = 0
        running_status = 0

        while t_pos < end_pos:
            delta, t_pos = _read_vlq(mv, t_pos)
            abs_tick += delta
            if t_pos >= end_pos:
                break
            status = mv[t_pos]
            if status < 0x80:
                if not running_status:
                    raise ValueError("Invalid MIDI running status.")
                status = running_status
            else:
                t_pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:  # Meta event
                if t_pos >= end_pos:
                    break
                meta_type = mv[t_pos]
                t_pos += 1
                meta_len, t_pos = _read_vlq(mv, t_pos)
                payload = bytes(mv[t_pos : t_pos + meta_len])
                t_pos += meta_len
                if meta_type == 0x03:
                    events.append((abs_tick, "track_name", (payload.decode("utf-8", errors="replace").strip(),)))
                elif meta_type == 0x01:
                    events.append((abs_tick, "text", (payload.decode("utf-8", errors="replace"),)))
                elif meta_type == 0x05:
                    events.append((abs_tick, "lyric", (payload.decode("utf-8", errors="replace"),)))
                elif meta_type == 0x51 and len(payload) == 3:
                    mpqn = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                    events.append((abs_tick, "tempo", (mpqn,)))
                elif meta_type == 0x58 and len(payload) >= 2:
                    events.append((abs_tick, "timesig", (int(payload[0]), int(payload[1]))))
            elif status in (0xF0, 0xF7):  # SysEx
                syx_len, t_pos = _read_vlq(mv, t_pos)
                syx_data = bytes(mv[t_pos : t_pos + syx_len])
                t_pos += syx_len
                events.append((abs_tick, "sysex", (syx_data,)))
            else:
                hi = status & 0xF0
                ch = status & 0x0F
                if hi in (0xC0, 0xD0):
                    t_pos += 1
                elif hi == 0x90:
                    pitch = mv[t_pos]
                    vel = mv[t_pos + 1]
                    t_pos += 2
                    if vel > 0:
                        events.append((abs_tick, "note_on", (ch, int(pitch), int(vel))))
                    else:
                        events.append((abs_tick, "note_off", (ch, int(pitch))))
                elif hi == 0x80:
                    pitch = mv[t_pos]
                    t_pos += 2
                    events.append((abs_tick, "note_off", (ch, int(pitch))))
                else:
                    t_pos += 2

        tracks.append(events)
        pos = end_pos

    return tpqn, tracks


def _pair_midi_notes(events: list[tuple[int, str, tuple]]) -> list[tuple[int, int, int, int]]:
    """Pair note_on / note_off events into sorted `(start_tick, end_tick, pitch, velocity)` tuples."""
    active: dict[tuple[int, int], list[tuple[int, int]]] = {}
    notes: list[tuple[int, int, int, int]] = []
    for tick, kind, payload in events:
        if kind == "note_on":
            ch, pitch, vel = payload
            active.setdefault((ch, pitch), []).append((tick, vel))
        elif kind == "note_off":
            ch, pitch = payload
            stack = active.get((ch, pitch))
            if stack:
                start_tick, vel = stack.pop(0)
                notes.append((start_tick, max(start_tick, tick), pitch, vel))
    for (_ch, pitch), leftovers in active.items():
        for start_tick, vel in leftovers:
            notes.append((start_tick, start_tick + 60, pitch, vel))
    notes.sort(key=lambda x: (x[0], x[2], x[1]))
    return notes


# ==============================================================================
# 2. SONG.INI METADATA PARSER
# ==============================================================================


def parse_song_ini(ini_path: Path) -> dict[str, str]:
    """Parse key=value pairs from a Clone Hero / YARG `song.ini` file."""
    meta: dict[str, str] = {}
    if not ini_path.is_file():
        return meta
    raw = ini_path.read_text(encoding="utf-8", errors="replace")
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("[", ";", "#")) or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        key_clean = k.strip().lower()
        val_clean = v.strip()
        if key_clean:
            meta[key_clean] = val_clean
    return meta


# ==============================================================================
# 3. NOTES.MID -> MOONSCRAPER / CLONE HERO NOTES.CHART CONVERTER
# ==============================================================================

_FIVE_LANE_TRACK_MAP: tuple[tuple[str, str], ...] = (
    ("PART GUITAR", "Single"),
    ("PART BASS", "DoubleBass"),
    ("PART RHYTHM", "DoubleRhythm"),
    ("PART KEYS", "Keyboard"),
)

_DIFF_BASES: tuple[tuple[str, int, int | None, int | None], ...] = (
    ("Expert", 96, 101, 102),
    ("Hard", 84, 89, 90),
    ("Medium", 72, None, None),
    ("Easy", 60, None, None),
)


def _scale_tick(tick: int, src_tpqn: int, dst_res: int = 480) -> int:
    if src_tpqn == dst_res:
        return tick
    return int(round((tick * dst_res) / float(src_tpqn)))


def _escape_chart_str(text: str) -> str:
    return text.replace("\\", "").replace('"', "'").replace("\r", " ").replace("\n", " ").strip()


def _format_prc_section(raw_text: str) -> str | None:
    """Convert `[prc_verse_1]` or `[section Chorus 1]` into a clean Moonscraper section label."""
    inner = raw_text.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1].strip()
    low = inner.lower()
    if low.startswith("prc_"):
        label = inner[4:].replace("_", " ").strip().title()
        return label or "Section"
    if low.startswith("section "):
        return inner[8:].strip() or "Section"
    return None


def _build_5lane_chart_sections(
    events: list[tuple[int, str, tuple]],
    suffix: str,
    src_tpqn: int,
    dst_res: int = 480,
) -> list[tuple[str, list[str]]]:
    """Convert a 5-lane RB3 MIDI track into Moonscraper `[<Diff><Suffix>]` blocks."""
    notes = _pair_midi_notes(events)
    if not notes:
        return []

    # Shared track-wide markers (Overdrive 116 -> S 2, Solo 103 -> E solo / E soloend)
    star_phrases: list[tuple[int, int]] = []
    solo_spans: list[tuple[int, int]] = []
    tap_spans: list[tuple[int, int]] = []

    # Check Phase Shift / CH SysEx tap markers (`PS\x00\x00\xff\x04\x01` = on, `\x00` = off)
    tap_open: int | None = None
    for tick, kind, payload in events:
        if kind == "sysex":
            data = payload[0]
            if len(data) >= 7 and data[:2] == b"PS" and data[4] in (0xFF, 0x00, 0x01, 0x02, 0x03) and data[5] == 0x04:
                s_tick = _scale_tick(tick, src_tpqn, dst_res)
                if data[6] == 1 and tap_open is None:
                    tap_open = s_tick
                elif data[6] == 0 and tap_open is not None:
                    tap_spans.append((tap_open, max(tap_open, s_tick)))
                    tap_open = None

    for s_raw, e_raw, pitch, _vel in notes:
        s = _scale_tick(s_raw, src_tpqn, dst_res)
        e = _scale_tick(e_raw, src_tpqn, dst_res)
        if pitch == 116:
            star_phrases.append((s, max(1, e - s)))
        elif pitch == 103:
            solo_spans.append((s, max(s + 1, e)))

    hopo_cutoff = int((65 * dst_res) // 192)  # 162 ticks at 480 res (standard CH/RB HOPO threshold)
    min_sustain_gate = int((120 * dst_res) // 480)  # <= 120 ticks is non-sustained tap/strum in RB3

    built_sections: list[tuple[str, list[str]]] = []
    for diff_name, base_pitch, force_hopo_p, force_strum_p in _DIFF_BASES:
        by_tick: dict[int, list[tuple[int, int]]] = {}
        hopo_spans: list[tuple[int, int]] = []
        strum_spans: list[tuple[int, int]] = []

        for s_raw, e_raw, pitch, _vel in notes:
            s = _scale_tick(s_raw, src_tpqn, dst_res)
            e = _scale_tick(e_raw, src_tpqn, dst_res)
            if base_pitch <= pitch <= base_pitch + 4:
                fret = pitch - base_pitch
                dur = (e - s) if (e - s) > min_sustain_gate else 0
                by_tick.setdefault(s, []).append((fret, dur))
            elif force_hopo_p is not None and pitch == force_hopo_p:
                hopo_spans.append((s, e))
            elif force_strum_p is not None and pitch == force_strum_p:
                strum_spans.append((s, e))

        if not by_tick:
            continue

        def _covered(tick_val: int, spans: list[tuple[int, int]]) -> bool:
            return any(a <= tick_val <= max(a, b - 1) for a, b in spans)

        entries: list[tuple[int, int, str]] = []  # (tick, sort_order, line)
        prev_tick: int | None = None
        prev_frets: set[int] = set()

        for tick_val in sorted(by_tick):
            chord = sorted({f: d for f, d in by_tick[tick_val]}.items())
            frets = {f for f, _ in chord}
            for fret, dur in chord:
                entries.append((tick_val, fret, f"  {tick_val} = N {fret} {dur}"))

            is_tap = _covered(tick_val, tap_spans)
            if is_tap:
                entries.append((tick_val, 6, f"  {tick_val} = N 6 0"))
            else:
                natural_hopo = (
                    prev_tick is not None
                    and len(frets) == 1
                    and (tick_val - prev_tick) <= hopo_cutoff
                    and frets != prev_frets
                )
                want_hopo = _covered(tick_val, hopo_spans)
                want_strum = _covered(tick_val, strum_spans)
                if (want_hopo and not natural_hopo) or (want_strum and natural_hopo):
                    entries.append((tick_val, 5, f"  {tick_val} = N 5 0"))

            prev_tick = tick_val
            prev_frets = frets

        for s_tick, s_dur in star_phrases:
            entries.append((s_tick, 20, f"  {s_tick} = S 2 {s_dur}"))
        for solo_s, solo_e in solo_spans:
            entries.append((solo_s, 21, f"  {solo_s} = E solo"))
            entries.append((solo_e, 22, f"  {solo_e} = E soloend"))

        entries.sort(key=lambda item: (item[0], item[1]))
        built_sections.append((f"{diff_name}{suffix}", [item[2] for item in entries]))

    return built_sections


def _build_drums_chart_sections(
    drum_events: list[tuple[int, str, tuple]],
    drum_2x_events: list[tuple[int, str, tuple]] | None,
    src_tpqn: int,
    dst_res: int = 480,
) -> list[tuple[str, list[str]]]:
    """Convert RB3 `PART DRUMS` (+ optional `PART DRUMS_2X` double-kick) into `[<Diff>Drums]` blocks."""
    notes = _pair_midi_notes(drum_events)
    if not notes:
        return []

    extra_2x_kicks: set[int] = set()
    if drum_2x_events:
        kicks_1x = {
            _scale_tick(s, src_tpqn, dst_res)
            for s, _e, p, _v in notes
            if p == 96
        }
        for s_2x, _e_2x, p_2x, _v_2x in _pair_midi_notes(drum_2x_events):
            if p_2x in (95, 96):
                t_2x = _scale_tick(s_2x, src_tpqn, dst_res)
                if t_2x not in kicks_1x:
                    extra_2x_kicks.add(t_2x)

    tom_spans: dict[int, list[tuple[int, int]]] = {2: [], 3: [], 4: []}  # Y=110->2, B=111->3, G=112->4
    star_phrases: list[tuple[int, int]] = []
    solo_spans: list[tuple[int, int]] = []
    roll_lanes: list[tuple[int, int, int]] = []
    disco_spans: list[tuple[int, int]] = []

    disco_open: int | None = None
    max_scaled_tick = 0
    for raw_tick, kind, payload in drum_events:
        t_scaled = _scale_tick(raw_tick, src_tpqn, dst_res)
        max_scaled_tick = max(max_scaled_tick, t_scaled)
        if kind == "text" and payload:
            txt = str(payload[0]).strip().lower()
            if txt.startswith("[") and txt.endswith("]"):
                txt = txt[1:-1].strip()
            parts = txt.split()
            if len(parts) >= 3 and parts[0] == "mix" and parts[1] == "3":
                mode = parts[2]
                if mode.endswith("d"):
                    if disco_open is None:
                        disco_open = t_scaled
                else:
                    if disco_open is not None:
                        if t_scaled > disco_open:
                            disco_spans.append((disco_open, t_scaled))
                        disco_open = None

    for s_raw, e_raw, pitch, _vel in notes:
        s = _scale_tick(s_raw, src_tpqn, dst_res)
        e = _scale_tick(e_raw, src_tpqn, dst_res)
        max_scaled_tick = max(max_scaled_tick, e)
        if pitch in (110, 111, 112):
            tom_spans[pitch - 108].append((s, e))
        elif pitch == 116:
            star_phrases.append((s, max(1, e - s)))
        elif pitch == 103:
            solo_spans.append((s, max(s + 1, e)))
        elif pitch in (126, 127):
            roll_lanes.append((s, max(1, e - s), 65 if pitch == 126 else 66))

    if disco_open is not None:
        disco_spans.append((disco_open, max_scaled_tick + 1))

    def _in_disco(tick_val: int) -> bool:
        return any(a <= tick_val < b for a, b in disco_spans)

    def _is_tom(lane: int, tick_val: int) -> bool:
        return any(a <= tick_val <= max(a, b - 1) for a, b in tom_spans.get(lane, ()))

    built_sections: list[tuple[str, list[str]]] = []
    for diff_name, base_pitch, _fh, _fs in _DIFF_BASES:
        by_tick: dict[int, set[int]] = {}
        for s_raw, _e_raw, pitch, _vel in notes:
            if base_pitch <= pitch <= base_pitch + 4:
                s = _scale_tick(s_raw, src_tpqn, dst_res)
                by_tick.setdefault(s, set()).add(pitch - base_pitch)
            elif diff_name == "Expert" and pitch == 95:
                s = _scale_tick(s_raw, src_tpqn, dst_res)
                extra_2x_kicks.add(s)

        if not by_tick and not (diff_name == "Expert" and extra_2x_kicks):
            continue

        entries: list[tuple[int, int, str]] = []
        for tick_val in sorted(by_tick):
            raw_lanes = sorted(by_tick[tick_val])
            in_disco = _in_disco(tick_val)
            # In RB3 `[mix 3 drums0d]` spans, Expert swaps Red (1=Hi-Hat) <-> Yellow (2=Snare+110),
            # while H/M/E are already un-flipped in MIDI and ignore Expert's track-wide 110 marker.
            mapped_lanes: list[tuple[int, bool]] = []  # (out_lane, force_cymbal_2)
            for raw_lane in raw_lanes:
                if in_disco and diff_name == "Expert":
                    if raw_lane == 1:
                        mapped_lanes.append((2, True))
                    elif raw_lane == 2:
                        mapped_lanes.append((1, False))
                    else:
                        mapped_lanes.append((raw_lane, False))
                else:
                    mapped_lanes.append((raw_lane, bool(in_disco and raw_lane == 2)))

            dedup_map: dict[int, bool] = {}
            for out_lane, force_cym2 in mapped_lanes:
                dedup_map[out_lane] = dedup_map.get(out_lane, False) or force_cym2

            for lane in sorted(dedup_map):
                entries.append((tick_val, lane, f"  {tick_val} = N {lane} 0"))
                if lane in (2, 3, 4):
                    is_cym = True if dedup_map[lane] else (not _is_tom(lane, tick_val))
                    if is_cym:
                        cym_note = 64 + lane  # 2->66 (Y cym), 3->67 (B cym), 4->68 (G cym)
                        entries.append((tick_val, cym_note, f"  {tick_val} = N {cym_note} 0"))

        if diff_name == "Expert":
            for k2_tick in sorted(extra_2x_kicks):
                entries.append((k2_tick, 32, f"  {k2_tick} = N 32 0"))
            for r_tick, r_dur, r_code in roll_lanes:
                entries.append((r_tick, r_code + 10, f"  {r_tick} = S {r_code} {r_dur}"))

        for s_tick, s_dur in star_phrases:
            entries.append((s_tick, 80, f"  {s_tick} = S 2 {s_dur}"))
        for solo_s, solo_e in solo_spans:
            entries.append((solo_s, 81, f"  {solo_s} = E solo"))
            entries.append((solo_e, 82, f"  {solo_e} = E soloend"))

        entries.sort(key=lambda item: (item[0], item[1]))
        built_sections.append((f"{diff_name}Drums", [item[2] for item in entries]))

    return built_sections


def midi_to_moonscraper_chart(
    midi_path: Path,
    song_ini_path: Path | None = None,
    out_chart_path: Path | None = None,
) -> Path:
    """Convert an AutoCharter/RB3 480-PPQN `notes.mid` into a Moonscraper & Clone Hero `notes.chart`."""
    midi_path = Path(midi_path)
    out_dir = midi_path.parent
    target_chart = Path(out_chart_path) if out_chart_path else (out_dir / "notes.chart")
    ini_meta = parse_song_ini(Path(song_ini_path) if song_ini_path else (out_dir / "song.ini"))

    src_tpqn, tracks = read_smf_raw(midi_path.read_bytes())
    dst_res = 480

    tracks_by_name: dict[str, list[tuple[int, str, tuple]]] = {}
    conductor_events = tracks[0] if tracks else []
    for idx, trk in enumerate(tracks):
        t_name = ""
        for _tick, kind, payload in trk:
            if kind == "track_name":
                t_name = payload[0].upper()
                break
        if t_name:
            tracks_by_name[t_name] = trk
        elif idx == 0:
            conductor_events = trk

    # 1. [Song] metadata block
    title = _escape_chart_str(ini_meta.get("name", out_dir.name))
    artist = _escape_chart_str(ini_meta.get("artist", "Unknown Artist"))
    album = _escape_chart_str(ini_meta.get("album", ""))
    year_raw = _escape_chart_str(ini_meta.get("year", ""))
    year_fmt = f", {year_raw}" if year_raw and not year_raw.startswith(",") else year_raw
    charter = _escape_chart_str(ini_meta.get("charter", "7-Bit Rocker"))
    genre = _escape_chart_str(ini_meta.get("genre", "Rock"))

    preview_sec = 0.0
    try:
        preview_ms = float(ini_meta.get("preview_start_time", "0") or 0)
        if preview_ms > 0:
            preview_sec = round(preview_ms / 1000.0, 3)
    except ValueError:
        preview_sec = 0.0

    song_lines = [
        "[Song]",
        "{",
        f'  Name = "{title}"',
        f'  Artist = "{artist}"',
        f'  Charter = "{charter}"',
    ]
    if album:
        song_lines.append(f'  Album = "{album}"')
    if year_fmt:
        song_lines.append(f'  Year = "{year_fmt}"')
    song_lines.extend(
        [
            "  Offset = 0",
            f"  Resolution = {dst_res}",
            "  Player2 = bass",
            "  Difficulty = 0",
            f"  PreviewStart = {preview_sec:g}",
            "  PreviewEnd = 0",
            f'  Genre = "{genre}"',
            '  MediaType = "cd"',
        ]
    )
    stream_fields = (
        ("MusicStream", "song.ogg"),
        ("GuitarStream", "guitar.ogg"),
        ("BassStream", "bass.ogg"),
        ("RhythmStream", "rhythm.ogg"),
        ("KeysStream", "keys.ogg"),
        ("DrumStream", "drums.ogg"),
        ("VocalStream", "vocals.ogg"),
        ("CrowdStream", "crowd.ogg"),
        ("AlbumArt", "album.png"),
    )
    for field_key, filename in stream_fields:
        if (out_dir / filename).is_file():
            song_lines.append(f'  {field_key} = "{filename}"')
    song_lines.append("}")

    # 2. [SyncTrack] block
    sync_entries: list[tuple[int, int, str]] = []
    has_ts_zero = False
    has_bpm_zero = False
    for tick, kind, payload in conductor_events:
        s_tick = _scale_tick(tick, src_tpqn, dst_res)
        if kind == "timesig":
            num, dd_pow2 = payload
            if s_tick == 0:
                has_ts_zero = True
            if dd_pow2 == 2:
                sync_entries.append((s_tick, 0, f"  {s_tick} = TS {num}"))
            else:
                sync_entries.append((s_tick, 0, f"  {s_tick} = TS {num} {dd_pow2}"))
        elif kind == "tempo":
            mpqn = max(1, int(payload[0]))
            milli_bpm = int(round((60_000_000.0 / mpqn) * 1000.0))
            if s_tick == 0:
                has_bpm_zero = True
            sync_entries.append((s_tick, 1, f"  {s_tick} = B {milli_bpm}"))

    if not has_ts_zero:
        sync_entries.append((0, 0, "  0 = TS 4"))
    if not has_bpm_zero:
        sync_entries.append((0, 1, "  0 = B 120000"))
    sync_entries.sort(key=lambda item: (item[0], item[1]))

    # 3. [Events] block (sections + optional lyrics)
    event_entries: list[tuple[int, str]] = []
    seen_sections_at_tick: set[int] = set()
    events_trk = tracks_by_name.get("EVENTS", [])
    for tick, kind, payload in events_trk:
        if kind not in ("text", "lyric"):
            continue
        s_tick = _scale_tick(tick, src_tpqn, dst_res)
        raw_ev = payload[0].strip()
        if not raw_ev:
            continue
        sec_label = _format_prc_section(raw_ev)
        if sec_label is not None:
            if s_tick not in seen_sections_at_tick:
                seen_sections_at_tick.add(s_tick)
                event_entries.append((s_tick, f'  {s_tick} = E "section {_escape_chart_str(sec_label)}"'))
            continue
        inner = raw_ev[1:-1].strip() if (raw_ev.startswith("[") and raw_ev.endswith("]")) else raw_ev
        if inner:
            event_entries.append((s_tick, f'  {s_tick} = E "{_escape_chart_str(inner)}"'))

    # If EVENTS had no lyric markers (e.g., strict RB3/YARG target), mirror PART VOCALS lyrics cleanly
    has_lyric_events = any('"lyric ' in ln for _, ln in event_entries)
    vocals_trk = tracks_by_name.get("PART VOCALS")
    if vocals_trk and not has_lyric_events:
        for tick, kind, payload in vocals_trk:
            if kind == "lyric":
                lyr = _escape_chart_str(payload[0])
                if lyr and not lyr.startswith("["):
                    s_tick = _scale_tick(tick, src_tpqn, dst_res)
                    event_entries.append((s_tick, f'  {s_tick} = E "lyric {lyr}"'))
        for s_raw, e_raw, pitch, _vel in _pair_midi_notes(vocals_trk):
            if pitch == 105:
                ps = _scale_tick(s_raw, src_tpqn, dst_res)
                pe = _scale_tick(e_raw, src_tpqn, dst_res)
                event_entries.append((ps, f'  {ps} = E "phrase_start"'))
                event_entries.append((pe, f'  {pe} = E "phrase_end"'))

    event_entries.sort(key=lambda item: item[0])

    # 4. Instrument chart sections
    inst_blocks: list[tuple[str, list[str]]] = []
    for midi_name, chart_suffix in _FIVE_LANE_TRACK_MAP:
        if midi_name in tracks_by_name:
            inst_blocks.extend(
                _build_5lane_chart_sections(tracks_by_name[midi_name], chart_suffix, src_tpqn, dst_res)
            )

    if "PART DRUMS" in tracks_by_name:
        inst_blocks.extend(
            _build_drums_chart_sections(
                tracks_by_name["PART DRUMS"],
                tracks_by_name.get("PART DRUMS_2X"),
                src_tpqn,
                dst_res,
            )
        )

    # Assemble complete .chart file
    out_lines: list[str] = []
    out_lines.extend(song_lines)
    out_lines.append("[SyncTrack]")
    out_lines.append("{")
    out_lines.extend(line for _, _, line in sync_entries)
    out_lines.append("}")
    out_lines.append("[Events]")
    out_lines.append("{")
    out_lines.extend(line for _, line in event_entries)
    out_lines.append("}")

    for block_name, block_lines in inst_blocks:
        out_lines.append(f"[{block_name}]")
        out_lines.append("{")
        out_lines.extend(block_lines)
        out_lines.append("}")

    target_chart.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return target_chart


# ==============================================================================
# 4. SNG v1 BINARY CONTAINER ENCODER & DECODER (`SNGPKG` OFFICIAL SPEC)
# ==============================================================================

SNG_MAGIC = b"SNGPKG"
SNG_VERSION = 1

_SNG_REGISTERED_LOWERCASE: frozenset[str] = frozenset(
    {
        "notes.chart",
        "notes.mid",
        "album.png",
        "album.jpg",
        "album.jpeg",
        "background.png",
        "background.jpg",
        "background.jpeg",
        "highway.png",
        "highway.jpg",
        "highway.jpeg",
        "guitar.ogg",
        "guitar.opus",
        "guitar.wav",
        "guitar.mp3",
        "bass.ogg",
        "bass.opus",
        "bass.wav",
        "bass.mp3",
        "rhythm.ogg",
        "rhythm.opus",
        "rhythm.wav",
        "rhythm.mp3",
        "vocals.ogg",
        "vocals.opus",
        "vocals.wav",
        "vocals.mp3",
        "vocals_1.ogg",
        "vocals_2.ogg",
        "drums.ogg",
        "drums.opus",
        "drums.wav",
        "drums.mp3",
        "drums_1.ogg",
        "drums_2.ogg",
        "drums_3.ogg",
        "drums_4.ogg",
        "keys.ogg",
        "keys.opus",
        "keys.wav",
        "keys.mp3",
        "song.ogg",
        "song.opus",
        "song.wav",
        "song.mp3",
        "crowd.ogg",
        "crowd.opus",
        "crowd.wav",
        "crowd.mp3",
        "preview.ogg",
        "preview.opus",
        "preview.wav",
        "preview.mp3",
    }
)


def _xor_mask_payload(raw_bytes: bytes, xor_mask: bytes) -> bytes:
    """Apply (or remove) SNG v1 XOR masking: `masked[i] = raw[i] ^ xor_mask[i % 16] ^ (i & 0xFF)`."""
    if not raw_bytes:
        return b""
    if len(xor_mask) != 16:
        raise ValueError("SNG xor_mask must be exactly 16 bytes.")

    # Period of `(xor_mask[i % 16] ^ (i & 0xFF))` is strictly 256 bytes!
    lut256 = bytes((xor_mask[i & 0x0F] ^ (i & 0xFF)) for i in range(256))
    n = len(raw_bytes)
    try:
        import numpy as np

        src_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        lut_arr = np.frombuffer(lut256, dtype=np.uint8)
        reps = (n + 255) // 256
        key_arr = np.tile(lut_arr, reps)[:n]
        return np.bitwise_xor(src_arr, key_arr).tobytes()
    except ImportError:
        full_blocks, rem = divmod(n, 256)
        key_stream = lut256 * full_blocks + lut256[:rem]
        return (int.from_bytes(raw_bytes, "little") ^ int.from_bytes(key_stream, "little")).to_bytes(
            n, "little"
        )


def _sanitize_sng_meta_key(key: str) -> str:
    return key.replace("\x00", "").replace(";", "").replace("=", "").replace("\r", "").replace("\n", "").strip()


def _sanitize_sng_meta_val(val: str) -> str:
    return val.replace("\x00", "").replace(";", ",").replace("\r", " ").replace("\n", " ").strip()


def pack_sng_archive(
    song_dir: Path,
    out_sng_path: Path | None = None,
    *,
    xor_mask: bytes | None = None,
    remove_bundled_sources: bool = False,
) -> Path:
    """Bundle a compiled song folder (`song.ini`, `notes.mid`, `.ogg` stems, `album.png`) into a `.sng` v1 file."""
    song_dir = Path(song_dir)
    ini_path = song_dir / "song.ini"
    meta = dict(parse_song_ini(ini_path))
    pad_marker_file = song_dir / ".lead_in_pad_sec"
    if pad_marker_file.is_file():
        try:
            pad_txt = pad_marker_file.read_text(encoding="utf-8").strip()
            float(pad_txt)
            meta["sevenbr_lead_in_pad_sec"] = pad_txt
        except (OSError, ValueError):
            pass

    if out_sng_path is None:
        artist = meta.get("artist", "").strip()
        title = meta.get("name", song_dir.name).strip()
        raw_base = f"{artist} - {title}" if artist and artist != "Unknown Artist" else title
        safe_base = re.sub(r'[<>:"/\\|?*]+', "_", raw_base).strip(" .") or "7br_song"
        out_sng_path = song_dir / f"{safe_base}.sng"
    else:
        out_sng_path = Path(out_sng_path)

    mask = xor_mask if (xor_mask is not None and len(xor_mask) == 16) else os.urandom(16)

    # Collect packable gameplay files (skipping song.ini, hidden dotfiles, existing .sng, and human reports)
    bundled_paths: list[tuple[str, Path]] = []
    for item in sorted(song_dir.iterdir()):
        if not item.is_file():
            continue
        name = item.name
        low = name.lower()
        if (
            low == "song.ini"
            or low.startswith(".")
            or low.startswith("_")
            or low.endswith((".sng", ".txt", ".md"))
        ):
            continue
        arc_name = low if low in _SNG_REGISTERED_LOWERCASE else name
        encoded_arc = arc_name.encode("utf-8")
        if len(encoded_arc) > 255:
            continue
        bundled_paths.append((arc_name, item))

    if not bundled_paths:
        raise ValueError(f"No chart or audio files found in '{song_dir}' to bundle into .sng.")

    # 1. Header: "SNGPKG" (6B) + version uint32 (4B) + xorMask (16B) = 26 bytes
    header_bytes = SNG_MAGIC + struct.pack("<I", SNG_VERSION) + mask

    # 2. Metadata section
    meta_pairs_buf = bytearray()
    valid_meta_count = 0
    for k, v in meta.items():
        sk = _sanitize_sng_meta_key(k)
        sv = _sanitize_sng_meta_val(v)
        if not sk:
            continue
        kb = sk.encode("utf-8")
        vb = sv.encode("utf-8")
        meta_pairs_buf.extend(struct.pack("<i", len(kb)))
        meta_pairs_buf.extend(kb)
        meta_pairs_buf.extend(struct.pack("<i", len(vb)))
        meta_pairs_buf.extend(vb)
        valid_meta_count += 1

    metadata_body = struct.pack("<Q", valid_meta_count) + bytes(meta_pairs_buf)
    metadata_section = struct.pack("<Q", len(metadata_body)) + metadata_body

    # 3. Pre-calculate FileIndex size so each FileMeta knows its exact absolute `contentsIndex`
    file_sizes = [p.stat().st_size for _, p in bundled_paths]
    file_meta_entries_size = sum(1 + len(arc.encode("utf-8")) + 16 for arc, _ in bundled_paths)
    file_index_body_len = 8 + file_meta_entries_size
    # FileData starts with an 8-byte uint64 `fileDataLen`, followed immediately by concatenated masked files
    first_file_offset = len(header_bytes) + len(metadata_section) + 8 + file_index_body_len + 8

    file_index_buf = bytearray()
    file_index_buf.extend(struct.pack("<Q", len(bundled_paths)))
    running_offset = first_file_offset
    for (arc_name, _p), f_size in zip(bundled_paths, file_sizes):
        nb = arc_name.encode("utf-8")
        file_index_buf.extend(struct.pack("<B", len(nb)))
        file_index_buf.extend(nb)
        file_index_buf.extend(struct.pack("<QQ", f_size, running_offset))
        running_offset += f_size

    file_index_section = struct.pack("<Q", len(file_index_buf)) + bytes(file_index_buf)
    total_file_data_len = sum(file_sizes)

    out_sng_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_sng = out_sng_path.with_suffix(".sng.tmp")
    with tmp_sng.open("wb") as fh:
        fh.write(header_bytes)
        fh.write(metadata_section)
        fh.write(file_index_section)
        fh.write(struct.pack("<Q", total_file_data_len))
        chunk_sz = 1048576  # 1 MiB (exact multiple of 256-byte per-file XOR period)
        for _arc_name, src_file in bundled_paths:
            with src_file.open("rb") as sfh:
                while True:
                    blk = sfh.read(chunk_sz)
                    if not blk:
                        break
                    fh.write(_xor_mask_payload(blk, mask))

    os.replace(tmp_sng, out_sng_path)

    # Prevent duplicate song scans in YARG/Clone Hero when exporting a single-file .sng
    # Only unlink known compiled package artifacts (never arbitrary user audio files).
    if remove_bundled_sources:
        safe_package_artifacts = set(_SNG_REGISTERED_LOWERCASE) | {
            "notes.mid",
            "notes.chart",
            "song.ini",
            "rhythm.ogg",
            "album.png",
            "album.jpg",
            "album.jpeg",
            "background.png",
            "background.jpg",
        }
        for _arc_name, src_file in bundled_paths:
            if src_file.name.lower() in safe_package_artifacts:
                try:
                    src_file.unlink()
                except OSError:
                    pass
        if ini_path.is_file():
            try:
                ini_path.unlink()
            except OSError:
                pass

    return out_sng_path


def read_sng_metadata(sng_path: Path) -> dict[str, str]:
    """Read only the lowercase Metadata key-value block from an `.sng` v1 header without unpacking audio."""
    path = Path(sng_path)
    if not path.is_file():
        return {}
    with path.open("rb") as fh:
        header = fh.read(26)
        if len(header) < 26 or header[0:6] != SNG_MAGIC:
            raise ValueError("Invalid .sng file: missing SNGPKG header.")
        version = struct.unpack("<I", header[6:10])[0]
        if version != SNG_VERSION:
            raise ValueError(f"Unsupported .sng version: {version}")
        meta_len_raw = fh.read(8)
        if len(meta_len_raw) < 8:
            raise ValueError("Corrupt .sng file: truncated metadata header.")
        meta_len = struct.unpack("<Q", meta_len_raw)[0]
        if meta_len < 8 or meta_len > 16 * 1024 * 1024:
            raise ValueError("Corrupt .sng file: invalid metadata section bounds.")
        meta_block = fh.read(meta_len)
        if len(meta_block) < meta_len:
            raise ValueError("Corrupt .sng file: truncated metadata block.")

    mv = memoryview(meta_block)
    meta_count = struct.unpack("<Q", mv[0:8])[0]
    if meta_count > 10_000:
        raise ValueError("Corrupt .sng file: unreasonable metadata key count.")
    m_pos = 8
    meta_end = len(mv)
    metadata: dict[str, str] = {}
    for _ in range(meta_count):
        if m_pos + 4 > meta_end:
            raise ValueError("Corrupt .sng file: truncated metadata key length.")
        k_len = struct.unpack("<i", mv[m_pos : m_pos + 4])[0]
        m_pos += 4
        if k_len < 0 or m_pos + k_len + 4 > meta_end:
            raise ValueError("Corrupt .sng file: invalid metadata key bounds.")
        key = bytes(mv[m_pos : m_pos + k_len]).decode("utf-8", errors="replace").strip().lower()
        m_pos += k_len
        v_len = struct.unpack("<i", mv[m_pos : m_pos + 4])[0]
        m_pos += 4
        if v_len < 0 or m_pos + v_len > meta_end:
            raise ValueError("Corrupt .sng file: invalid metadata value bounds.")
        val = bytes(mv[m_pos : m_pos + v_len]).decode("utf-8", errors="replace").strip()
        m_pos += v_len
        if key:
            metadata[key] = val
    return metadata


def unpack_sng_archive(sng_path: Path, extract_dir: Path) -> tuple[dict[str, str], list[Path]]:
    """Decode an `.sng` v1 archive back into `(metadata_dict, extracted_files)` (7-Bit Transformer helper)."""
    raw = Path(sng_path).read_bytes()
    mv = memoryview(raw)
    total_len = len(mv)
    if total_len < 26 or bytes(mv[0:6]) != SNG_MAGIC:
        raise ValueError("Invalid .sng file: missing SNGPKG header.")
    version = struct.unpack("<I", mv[6:10])[0]
    if version != SNG_VERSION:
        raise ValueError(f"Unsupported .sng version: {version}")
    mask = bytes(mv[10:26])
    pos = 26

    # Metadata
    if pos + 8 > total_len:
        raise ValueError("Corrupt .sng file: truncated metadata header.")
    meta_len = struct.unpack("<Q", mv[pos : pos + 8])[0]
    pos += 8
    meta_end = pos + meta_len
    if meta_len < 8 or meta_end > total_len:
        raise ValueError("Corrupt .sng file: invalid metadata section bounds.")
    meta_count = struct.unpack("<Q", mv[pos : pos + 8])[0]
    if meta_count > 10_000:
        raise ValueError("Corrupt .sng file: unreasonable metadata key count.")
    m_pos = pos + 8
    metadata: dict[str, str] = {}
    for _ in range(meta_count):
        if m_pos + 4 > meta_end:
            raise ValueError("Corrupt .sng file: truncated metadata key length.")
        k_len = struct.unpack("<i", mv[m_pos : m_pos + 4])[0]
        m_pos += 4
        if k_len < 0 or m_pos + k_len + 4 > meta_end:
            raise ValueError("Corrupt .sng file: invalid metadata key bounds.")
        key = bytes(mv[m_pos : m_pos + k_len]).decode("utf-8", errors="replace")
        m_pos += k_len
        v_len = struct.unpack("<i", mv[m_pos : m_pos + 4])[0]
        m_pos += 4
        if v_len < 0 or m_pos + v_len > meta_end:
            raise ValueError("Corrupt .sng file: invalid metadata value bounds.")
        val = bytes(mv[m_pos : m_pos + v_len]).decode("utf-8", errors="replace")
        m_pos += v_len
        metadata[key] = val
    pos = meta_end

    # FileIndex
    if pos + 8 > total_len:
        raise ValueError("Corrupt .sng file: truncated file index header.")
    fmeta_len = struct.unpack("<Q", mv[pos : pos + 8])[0]
    pos += 8
    fmeta_end = pos + fmeta_len
    if fmeta_len < 8 or fmeta_end > total_len:
        raise ValueError("Corrupt .sng file: invalid file index section bounds.")
    f_count = struct.unpack("<Q", mv[pos : pos + 8])[0]
    if f_count > 10_000:
        raise ValueError("Corrupt .sng file: unreasonable file count.")
    f_pos = pos + 8
    entries: list[tuple[str, int, int]] = []
    for _ in range(f_count):
        if f_pos + 1 > fmeta_end:
            raise ValueError("Corrupt .sng file: truncated file entry name length.")
        fn_len = mv[f_pos]
        f_pos += 1
        if f_pos + fn_len + 16 > fmeta_end:
            raise ValueError("Corrupt .sng file: truncated file index entry.")
        fname = bytes(mv[f_pos : f_pos + fn_len]).decode("utf-8", errors="replace")
        f_pos += fn_len
        c_len, c_idx = struct.unpack("<QQ", mv[f_pos : f_pos + 16])
        f_pos += 16
        if c_idx < fmeta_end or c_idx + c_len > total_len:
            raise ValueError("Corrupt .sng file: file payload slice out of bounds.")
        entries.append((fname, int(c_len), int(c_idx)))
    pos = fmeta_end

    extract_dir = Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if metadata:
        pad_restored = metadata.pop("sevenbr_lead_in_pad_sec", "").strip()
        if pad_restored:
            try:
                float(pad_restored)
                (extract_dir / ".lead_in_pad_sec").write_text(f"{pad_restored}\n", encoding="utf-8")
            except ValueError:
                pass
        ini_lines = ["[song]"] + [f"{k} = {v}" for k, v in metadata.items()]
        ini_out = extract_dir / "song.ini"
        ini_out.write_text("\n".join(ini_lines) + "\n", encoding="utf-8")
        written.append(ini_out)

    for fname, c_len, c_idx in entries:
        safe_rel = Path(fname.replace("\\", "/")).name
        if not safe_rel or safe_rel in (".", ".."):
            raise ValueError("Corrupt .sng file: invalid archived filename.")
        dest = extract_dir / safe_rel
        masked_slice = bytes(mv[c_idx : c_idx + c_len])
        dest.write_bytes(_xor_mask_payload(masked_slice, mask))
        written.append(dest)

    return metadata, written


# ==============================================================================
# 5. UNIFIED POST-PACKAGE FORMAT FINALIZER
# ==============================================================================


def _unlink_quiet(path: Path) -> None:
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def apply_export_format(
    output_dir: Path,
    export_format_key: str,
    *,
    protected_source_path: Path | None = None,
) -> Path:
    """Apply format-specific conversions to a compiled AutoCharter folder and return primary artifact path."""
    output_dir = Path(output_dir)
    spec = normalize_export_format(export_format_key)
    midi_path = output_dir / "notes.mid"
    ini_path = output_dir / "song.ini"

    if not midi_path.is_file():
        raise FileNotFoundError(f"Expected compiled MIDI not found at '{midi_path}'.")

    # Remove stale .sng packages from any previous export into the same folder
    for stale_sng in output_dir.glob("*.sng"):
        _unlink_quiet(stale_sng)

    if spec.key == "clonehero_chart":
        return midi_to_moonscraper_chart(midi_path=midi_path, song_ini_path=ini_path)

    # Remove stale notes.chart when targeting pure MIDI / .sng formats so scanners don't duplicate
    _unlink_quiet(output_dir / "notes.chart")

    if spec.key == "sng_package":
        allow_cleanup = True
        if protected_source_path is not None:
            p_src = Path(protected_source_path).resolve()
            src_dir_chk = p_src if p_src.is_dir() else p_src.parent
            if os.path.normcase(str(output_dir.resolve())) == os.path.normcase(str(src_dir_chk)):
                allow_cleanup = False
        return pack_sng_archive(song_dir=output_dir, remove_bundled_sources=allow_cleanup)

    return midi_path
