"""AutoCharter Chart Sheet Viewer & Multi-Chart Comparator.

Standalone local web application for inspecting and comparing rhythm-game
`notes.mid` charts on a 5-line musical staff ("paper music" / conductor's
score layout) with exact note-on / note-off sustain bars, diff highlighting,
strange-sustain detection, and synced multi-stem audio playback.

Zero third-party Python dependencies required (runs on standard library Python 3).

Usage:
    python tools/chart_sheet_viewer.py
    python tools/chart_sheet_viewer.py "Output/Current Charts/02 - Bird's Eye (v7.1.0)" ...
    python tools/chart_sheet_viewer.py --port 8765 --no-browser
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import mimetypes
import os
import re
import socketserver
import struct
import sys
import threading
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHARTS_DIR = REPO_ROOT / "Output" / "Current Charts"
DEFORMER_CACHE_DIR = REPO_ROOT / "cache" / "deformer_ab"
HTML_FILE = Path(__file__).resolve().with_name("chart_sheet_viewer.html")

SUPPORTED_TRACKS = (
    "PART GUITAR",
    "PART BASS",
    "PART RHYTHM",
    "PART KEYS",
    "PART DRUMS",
    "PART DRUMS_2X",
)

DIFF_BASES = {
    "Expert": 96,
    "Hard": 84,
    "Medium": 72,
    "Easy": 60,
}

AUDIO_STEM_ORDER = (
    "song",
    "guitar",
    "rhythm",
    "bass",
    "drums",
    "drums_1",
    "drums_2",
    "drums_3",
    "drums_4",
    "keys",
    "vocals",
    "vocals_1",
    "vocals_2",
    "crowd",
)


# ---------------------------------------------------------------------------
# Pure-Python Standard MIDI File (Format-0 / Format-1) Parser
# ---------------------------------------------------------------------------


def _read_vlq(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def parse_smf(midi_path: Path) -> dict[str, Any]:
    """Parse a Standard MIDI File into tracks, tempo events, time sigs, and notes."""
    data = midi_path.read_bytes()
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError(f"Not a valid MIDI file: {midi_path}")

    hdr_len = struct.unpack(">I", data[4:8])[0]
    fmt, ntrks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE time division is not supported")
    tpqn = int(division)

    pos = 8 + hdr_len
    tracks: list[dict[str, Any]] = []

    for trk_idx in range(ntrks):
        if pos + 8 > len(data) or data[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        trk_end = min(len(data), pos + 8 + trk_len)
        pos += 8

        tick = 0
        running_status = 0
        trk_name = f"Track {trk_idx}"
        active_notes: dict[tuple[int, int], list[tuple[int, int]]] = {}
        notes: list[dict[str, int]] = []
        tempos: list[tuple[int, float]] = []
        time_sigs: list[tuple[int, int, int]] = []
        texts: list[tuple[int, str]] = []

        while pos < trk_end:
            delta, pos = _read_vlq(data, pos)
            tick += delta
            if pos >= trk_end:
                break

            status = data[pos]
            if status < 0x80:
                status = running_status
            else:
                pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if pos >= trk_end:
                    break
                meta_type = data[pos]
                pos += 1
                length, pos = _read_vlq(data, pos)
                payload = data[pos : pos + length]
                pos += length

                if meta_type == 0x03:
                    trk_name = payload.decode("utf-8", errors="replace").strip()
                elif meta_type in (0x01, 0x05, 0x06):
                    txt = payload.decode("utf-8", errors="replace").strip()
                    if txt:
                        texts.append((tick, txt))
                elif meta_type == 0x51 and len(payload) == 3:
                    uspq = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                    if uspq > 0:
                        tempos.append((tick, 60_000_000.0 / float(uspq)))
                elif meta_type == 0x58 and len(payload) >= 2:
                    num = int(payload[0])
                    den = 1 << int(payload[1])
                    time_sigs.append((tick, num, den))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                length, pos = _read_vlq(data, pos)
                pos += length
            else:
                etype = status & 0xF0
                ch = status & 0x0F
                if etype in (0xC0, 0xD0):
                    pos += 1
                elif etype in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if pos + 2 > trk_end:
                        break
                    d1 = data[pos]
                    d2 = data[pos + 1]
                    pos += 2
                    if etype == 0x90 and d2 > 0:
                        active_notes.setdefault((ch, d1), []).append((tick, d2))
                    elif etype == 0x80 or (etype == 0x90 and d2 == 0):
                        stack = active_notes.get((ch, d1))
                        if stack:
                            start_t, vel = stack.pop(0)
                            notes.append(
                                {
                                    "t": start_t,
                                    "l": max(1, tick - start_t),
                                    "n": d1,
                                    "v": vel,
                                }
                            )
                else:
                    break

        # Close any dangling notes cleanly at end of track
        for (_, pitch), stack in active_notes.items():
            for start_t, vel in stack:
                notes.append({"t": start_t, "l": max(1, tick - start_t), "n": pitch, "v": vel})

        notes.sort(key=lambda x: (x["t"], x["n"]))
        tracks.append(
            {
                "index": trk_idx,
                "name": trk_name,
                "notes": notes,
                "tempos": tempos,
                "time_sigs": time_sigs,
                "texts": texts,
                "end_tick": tick,
            }
        )
        pos = trk_end

    return {"format": fmt, "tpqn": tpqn, "tracks": tracks}


class TempoMap:
    """Fast piecewise-linear MIDI tick <-> seconds converter."""

    def __init__(self, tpqn: int, tempos: list[tuple[int, float]]) -> None:
        self.tpqn = max(1, int(tpqn))
        raw = sorted(tempos, key=lambda x: x[0]) if tempos else [(0, 120.0)]
        # Deduplicate same-tick tempos (keep last)
        dedup: list[tuple[int, float]] = []
        for t, bpm in raw:
            if dedup and dedup[-1][0] == t:
                dedup[-1] = (t, bpm)
            else:
                dedup.append((t, bpm))
        if dedup[0][0] > 0:
            dedup.insert(0, (0, dedup[0][1]))

        self.points: list[tuple[int, float, float]] = []  # (tick, sec, bpm)
        cur_t = 0
        cur_s = 0.0
        cur_bpm = dedup[0][1]
        for t, bpm in dedup:
            cur_s += (t - cur_t) / float(self.tpqn) * (60.0 / cur_bpm)
            cur_t = t
            cur_bpm = bpm
            self.points.append((cur_t, cur_s, cur_bpm))

    def tick_to_sec(self, tick: float) -> float:
        lo, hi = 0, len(self.points) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.points[mid][0] <= tick:
                lo = mid
            else:
                hi = mid - 1
        t0, s0, bpm = self.points[lo]
        return s0 + (tick - t0) / float(self.tpqn) * (60.0 / bpm)

    def bpm_at(self, tick: float) -> float:
        lo, hi = 0, len(self.points) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.points[mid][0] <= tick:
                lo = mid
            else:
                hi = mid - 1
        return self.points[lo][2]


def _format_section_label(raw: str) -> str | None:
    s = raw.strip()
    m = re.match(r"^\[(?:section|prc_)\s*([^\]]+)\]$", s, flags=re.IGNORECASE)
    if s.lower().startswith("[prc_"):
        inner = s[5:-1].strip() if s.endswith("]") else s[5:].strip()
        return inner.replace("_", " ").title()
    if m:
        return m.group(1).strip().replace("_", " ").title()
    return None


def _overlaps_any(tick: int, ranges: list[tuple[int, int]]) -> bool:
    for a, b in ranges:
        if a <= tick < b:
            return True
    return False


def build_chart_payload(chart_dir: Path, chart_id: str) -> dict[str, Any]:
    """Parse `notes.mid` and `song.ini` from a chart directory into a UI JSON payload."""
    midi_path = chart_dir / "notes.mid"
    smf = parse_smf(midi_path)
    tpqn = smf["tpqn"]

    # Collect tempo and time signature events (normally in Track 0)
    tempos: list[tuple[int, float]] = []
    time_sigs: list[tuple[int, int, int]] = []
    sections: list[dict[str, Any]] = []
    end_event_tick = 0

    for trk in smf["tracks"]:
        tempos.extend(trk["tempos"])
        time_sigs.extend(trk["time_sigs"])
        if trk["name"].upper() == "EVENTS":
            for tk, txt in trk["texts"]:
                if txt.strip().lower() == "[end]":
                    end_event_tick = max(end_event_tick, tk)
                else:
                    lbl = _format_section_label(txt)
                    if lbl:
                        sections.append({"tick": tk, "label": lbl})

    tmap = TempoMap(tpqn, tempos)

    # Determine full chart span in ticks
    max_note_tick = end_event_tick
    for trk in smf["tracks"]:
        if trk["name"] in SUPPORTED_TRACKS and trk["notes"]:
            last = max(n["t"] + n["l"] for n in trk["notes"])
            max_note_tick = max(max_note_tick, last)
    if max_note_tick <= 0:
        max_note_tick = tpqn * 16

    # Build bar grid respecting time signature changes
    ts_sorted = sorted(time_sigs, key=lambda x: x[0]) if time_sigs else [(0, 4, 4)]
    ts_dedup: list[tuple[int, int, int]] = []
    for t, num, den in ts_sorted:
        if ts_dedup and ts_dedup[-1][0] == t:
            ts_dedup[-1] = (t, num, den)
        else:
            ts_dedup.append((t, num, den))
    if ts_dedup[0][0] > 0:
        ts_dedup.insert(0, (0, 4, 4))

    bars: list[dict[str, Any]] = []
    cur_t = 0
    bar_num = 1
    ts_idx = 0
    num, den = ts_dedup[0][1], ts_dedup[0][2]

    while cur_t < max_note_tick + tpqn:
        while ts_idx + 1 < len(ts_dedup) and ts_dedup[ts_idx + 1][0] <= cur_t:
            ts_idx += 1
            num, den = ts_dedup[ts_idx][1], ts_dedup[ts_idx][2]
        bar_len = int(round(tpqn * 4.0 * num / den))
        if bar_len <= 0:
            bar_len = tpqn * 4
        # Respect mid-run time signature change if one starts strictly inside this bar
        next_t = cur_t + bar_len
        if ts_idx + 1 < len(ts_dedup) and cur_t < ts_dedup[ts_idx + 1][0] < next_t:
            next_t = ts_dedup[ts_idx + 1][0]

        sec0 = tmap.tick_to_sec(cur_t)
        sec1 = tmap.tick_to_sec(next_t)
        bars.append(
            {
                "bar": bar_num,
                "tick": cur_t,
                "endTick": next_t,
                "len": next_t - cur_t,
                "sec": round(sec0, 4),
                "endSec": round(sec1, 4),
                "num": num,
                "den": den,
                "bpm": round(tmap.bpm_at(cur_t), 2),
            }
        )
        cur_t = next_t
        bar_num += 1
        if bar_num > 12000:
            break

    # Attach section markers with exact sec
    for sec_ev in sections:
        sec_ev["sec"] = round(tmap.tick_to_sec(sec_ev["tick"]), 3)
    sections.sort(key=lambda x: x["tick"])

    # Parse instrument tracks
    tracks_out: dict[str, dict[str, Any]] = {}
    for trk in smf["tracks"]:
        name = trk["name"]
        if name not in SUPPORTED_TRACKS:
            continue

        is_drums = "DRUMS" in name
        notes = trk["notes"]

        # Shared track markers
        od_ranges = [(n["t"], n["t"] + n["l"]) for n in notes if n["n"] == 116]
        solo_ranges = [(n["t"], n["t"] + n["l"]) for n in notes if n["n"] == 103]
        tom_ranges: dict[int, list[tuple[int, int]]] = {
            2: [(n["t"], n["t"] + n["l"]) for n in notes if n["n"] == 110],
            3: [(n["t"], n["t"] + n["l"]) for n in notes if n["n"] == 111],
            4: [(n["t"], n["t"] + n["l"]) for n in notes if n["n"] == 112],
        }

        diffs_out: dict[str, Any] = {}
        for diff_name, base in DIFF_BASES.items():
            # Group gems by onset tick
            by_tick: dict[int, list[dict[str, Any]]] = {}
            for n in notes:
                p = n["n"]
                if base <= p <= base + 4:
                    lane = p - base
                    by_tick.setdefault(n["t"], []).append(
                        {
                            "lane": lane,
                            "dur": n["l"],
                            "vel": n["v"],
                        }
                    )
            if not by_tick:
                continue

            # Force HOPO / Strum markers (Expert 101/102, Hard 89/90; never on PART KEYS or DRUMS)
            is_keys_trk = name == "PART KEYS"
            force_hopo: list[tuple[int, int]] = []
            force_strum: list[tuple[int, int]] = []
            if not is_drums and not is_keys_trk and diff_name in ("Expert", "Hard"):
                force_hopo = [(n["t"], n["t"] + n["l"]) for n in notes if n["n"] == base + 5]
                force_strum = [(n["t"], n["t"] + n["l"]) for n in notes if n["n"] == base + 6]

            hopo_thresh = int(round(tpqn * (170.0 / 480.0)))
            events: list[dict[str, Any]] = []
            prev_tick: int | None = None
            prev_lanes: list[int] = []

            for tk in sorted(by_tick.keys()):
                raw_gems = by_tick[tk]
                # Deduplicate same lane at same tick (keep longest)
                lane_dur: dict[int, int] = {}
                for g in raw_gems:
                    ln = g["lane"]
                    lane_dur[ln] = max(lane_dur.get(ln, 0), g["dur"])
                lanes = sorted(lane_dur.keys())
                max_dur = max(lane_dur.values())
                is_chord = len(lanes) > 1

                # HOPO calculation (RB3 / YARG rules: single note after chord containing same fret is NOT an auto-HOPO; Keys has no HOPOs)
                hopo = False
                forced_strum = False
                if not is_drums and not is_keys_trk:
                    if _overlaps_any(tk, force_strum):
                        hopo = False
                        forced_strum = True
                    elif _overlaps_any(tk, force_hopo):
                        hopo = True
                    elif (
                        not is_chord
                        and prev_tick is not None
                        and (tk - prev_tick) <= hopo_thresh
                        and (lanes[0] not in prev_lanes)
                    ):
                        hopo = True

                # Drum tom markers
                toms: list[int] = []
                if is_drums:
                    for ln in lanes:
                        if ln in tom_ranges and _overlaps_any(tk, tom_ranges[ln]):
                            toms.append(ln)

                sec0 = tmap.tick_to_sec(tk)
                sec1 = tmap.tick_to_sec(tk + max_dur)
                events.append(
                    {
                        "t": tk,
                        "d": max_dur,
                        "s": round(sec0, 4),
                        "e": round(sec1, 4),
                        "lanes": lanes,
                        "durs": [lane_dur[ln] for ln in lanes],
                        "sus": max_dur > int(round(tpqn * 0.25)),
                        "hopo": hopo,
                        "fstrum": forced_strum,
                        "toms": toms,
                    }
                )
                prev_tick = tk
                prev_lanes = lanes

            diffs_out[diff_name] = {
                "onsets": len(events),
                "gems": sum(len(ev["lanes"]) for ev in events),
                "chords": sum(1 for ev in events if len(ev["lanes"]) > 1),
                "sustains": sum(1 for ev in events if ev["sus"]),
                "events": events,
            }

        if diffs_out:
            tracks_out[name] = {
                "isDrums": is_drums,
                "od": [{"t": a, "e": b} for a, b in od_ranges],
                "solo": [{"t": a, "e": b} for a, b in solo_ranges],
                "difficulties": diffs_out,
            }

    meta = parse_song_ini(chart_dir / "song.ini")
    stems = discover_audio_stems(chart_dir)
    total_sec = bars[-1]["endSec"] if bars else 0.0

    return {
        "id": chart_id,
        "folder": chart_dir.name,
        "path": str(chart_dir),
        "name": meta.get("name") or chart_dir.name,
        "artist": meta.get("artist", ""),
        "album": meta.get("album", ""),
        "tpqn": tpqn,
        "durationSec": round(total_sec, 3),
        "bars": bars,
        "sections": sections,
        "tracks": tracks_out,
        "stems": stems,
    }


def parse_song_ini(ini_path: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    if not ini_path.is_file():
        return meta
    for raw in ini_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" in raw:
            k, v = raw.split("=", 1)
            meta[k.strip().lower()] = v.strip()
    return meta


def _find_deformer_cache_dir(folder_name: str) -> Path | None:
    if not DEFORMER_CACHE_DIR.is_dir():
        return None
    base = re.sub(r"\s*\(v[^)]*\)\s*$", "", folder_name, flags=re.IGNORECASE).strip()
    direct = DEFORMER_CACHE_DIR / base
    if direct.is_dir():
        return direct
    # Strip benchmark/track prefixes like "B2.0 01 - Agape" -> "Agape"
    stripped = re.sub(r"^(?:B\d+(?:\.\d+)?\s+)?(?:\d+\s*-\s*)?", "", base, flags=re.IGNORECASE).strip()
    if stripped:
        cand = DEFORMER_CACHE_DIR / stripped
        if cand.is_dir():
            return cand
    low_base = base.lower()
    for d in DEFORMER_CACHE_DIR.iterdir():
        if d.is_dir() and not d.name.startswith(("_", "LR_")) and d.name.lower() in low_base:
            return d
    return None


def discover_audio_stems(chart_dir: Path) -> list[dict[str, str]]:
    """Discover playable audio stems in the chart folder plus optional DeFormer A/B stems."""
    found: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    # 1. Standard chart folder stems (.ogg, .wav, .mp3, .opus)
    for stem_name in AUDIO_STEM_ORDER:
        for ext in (".ogg", ".wav", ".opus", ".mp3"):
            p = chart_dir / f"{stem_name}{ext}"
            if p.is_file():
                found.append(
                    {
                        "key": stem_name,
                        "label": stem_name.replace("_", " ").title(),
                        "group": "mix",
                        "file": p.name,
                    }
                )
                seen_keys.add(stem_name)
                break

    # 2. Optional DeFormer granular guitar stems in cache/deformer_ab/<song>/
    df_dir = _find_deformer_cache_dir(chart_dir.name)
    if df_dir is not None:
        for stem_key, label in (
            ("ac_guitar", "DeFormer Acoustic Guitar"),
            ("e_guitar", "DeFormer Electric Guitar"),
            ("guitar", "DeFormer Combined Guitar"),
        ):
            p = df_dir / f"{stem_key}.wav"
            if p.is_file():
                k = f"df_{stem_key}"
                if k not in seen_keys:
                    found.append(
                        {
                            "key": k,
                            "label": label,
                            "group": "deformer",
                            "file": p.name,
                        }
                    )
                    seen_keys.add(k)

    return found


ALLOWED_DEFORMER_PREVIEW_STEMS = frozenset({"df_ac_guitar", "df_e_guitar", "df_guitar"})
ALLOWED_STANDARD_STEMS = frozenset(AUDIO_STEM_ORDER)


def _is_contained_in(child_path: Path, parent_dir: Path) -> bool:
    try:
        return child_path.resolve().is_relative_to(parent_dir.resolve())
    except (OSError, ValueError):
        return False


def resolve_stem_path(chart_dir: Path, stem_key: str) -> Path | None:
    clean_key = str(stem_key or "").strip().lower()
    if clean_key in ALLOWED_DEFORMER_PREVIEW_STEMS:
        df_dir = _find_deformer_cache_dir(chart_dir.name)
        if df_dir is None:
            return None
        fname = clean_key[3:] + ".wav"
        p = (df_dir / fname).resolve()
        return p if (p.is_file() and _is_contained_in(p, df_dir)) else None
    if clean_key not in ALLOWED_STANDARD_STEMS:
        return None
    base_resolved = chart_dir.resolve()
    for ext in (".ogg", ".wav", ".opus", ".mp3"):
        p = (base_resolved / f"{clean_key}{ext}").resolve()
        if p.is_file() and _is_contained_in(p, base_resolved):
            return p
    return None


# ---------------------------------------------------------------------------
# Chart Registry & HTTP Server
# ---------------------------------------------------------------------------


class ChartRegistry:
    def __init__(self, scan_dirs: list[Path], pinned_charts: list[Path]) -> None:
        self._lock = threading.RLock()
        self.scan_dirs = [d.resolve() for d in scan_dirs if d.is_dir()]
        self.pinned_charts = [c.resolve() for c in pinned_charts if (c / "notes.mid").is_file()]
        self.by_id: dict[str, Path] = {}
        self.cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self.refresh()

    @staticmethod
    def _make_id(p: Path) -> str:
        return hashlib.sha1(str(p.resolve()).lower().encode("utf-8")).hexdigest()[:12]

    def get_chart_dir(self, chart_id: str) -> Path | None:
        with self._lock:
            return self.by_id.get(chart_id)

    def add_chart_dir(self, path_str: str) -> dict[str, Any]:
        with self._lock:
            p = Path(path_str.strip().strip('"')).expanduser()
            if p.is_file() and p.name.lower() == "notes.mid":
                p = p.parent
            p = p.resolve()
            if not (p / "notes.mid").is_file():
                raise FileNotFoundError(f"No notes.mid found in: {p}")
            if p not in self.pinned_charts:
                self.pinned_charts.append(p)
            self.refresh()
            cid = self._make_id(p)
            return self._summarize(cid, p)

    def _summarize(self, cid: str, p: Path) -> dict[str, Any]:
        meta = parse_song_ini(p / "song.ini")
        return {
            "id": cid,
            "folder": p.name,
            "name": meta.get("name") or p.name,
            "artist": meta.get("artist", ""),
            "path": str(p),
            "mtime": round((p / "notes.mid").stat().st_mtime, 2),
            "pinned": p in self.pinned_charts,
        }

    def refresh(self) -> list[dict[str, Any]]:
        with self._lock:
            found: list[Path] = []
            seen: set[Path] = set()

            for p in self.pinned_charts:
                if (p / "notes.mid").is_file() and p not in seen:
                    found.append(p)
                    seen.add(p)

            for root in self.scan_dirs:
                if (root / "notes.mid").is_file() and root not in seen:
                    found.append(root)
                    seen.add(root)
                try:
                    children = sorted(root.iterdir(), key=lambda x: x.name.lower())
                except OSError:
                    children = []
                for child in children:
                    if child.is_dir() and (child / "notes.mid").is_file():
                        rc = child.resolve()
                        if rc not in seen:
                            found.append(rc)
                            seen.add(rc)

            self.by_id = {self._make_id(p): p for p in found}
            return [self._summarize(self._make_id(p), p) for p in found]

    def get_chart(self, chart_id: str) -> dict[str, Any]:
        with self._lock:
            p = self.by_id.get(chart_id)
            if p is None:
                raise KeyError(f"Unknown chart id: {chart_id}")
            mtime = (p / "notes.mid").stat().st_mtime
            cached = self.cache.get(chart_id)
            if cached is not None and cached[0] == mtime:
                return cached[1]
        payload = build_chart_payload(p, chart_id)
        with self._lock:
            self.cache[chart_id] = (mtime, payload)
        return payload


def make_handler(registry: ChartRegistry, initial_ids: list[str], initial_time: float | None):
    class ViewerHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep console quiet unless error
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file_with_range(self, file_path: Path) -> None:
            if not file_path.is_file():
                self.send_error(404, "Audio file not found")
                return
            size = file_path.stat().st_size
            ctype, _ = mimetypes.guess_type(str(file_path))
            if not ctype:
                ext = file_path.suffix.lower()
                ctype = {
                    ".ogg": "audio/ogg",
                    ".wav": "audio/wav",
                    ".mp3": "audio/mpeg",
                    ".opus": "audio/ogg",
                }.get(ext, "application/octet-stream")

            if size == 0:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            range_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            status = 200
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                a_s, _, b_s = spec.partition("-")
                try:
                    if a_s:
                        start = max(0, int(a_s))
                        end = min(size - 1, int(b_s)) if b_s else size - 1
                    elif b_s:
                        tail = int(b_s)
                        if tail <= 0:
                            raise ValueError("Invalid suffix range")
                        start = max(0, size - tail)
                        end = size - 1
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = 206

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()

            with file_path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        break
                    remaining -= len(chunk)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path in ("/", "/index.html"):
                if not HTML_FILE.is_file():
                    self.send_error(500, f"Missing UI file: {HTML_FILE}")
                    return
                html = HTML_FILE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/charts":
                charts = registry.refresh()
                self._send_json(
                    {
                        "charts": charts,
                        "initialIds": initial_ids,
                        "initialTime": initial_time,
                        "scanDirs": [str(d) for d in registry.scan_dirs],
                    }
                )
                return

            if parsed.path == "/api/chart":
                cid = (qs.get("id") or [""])[0]
                try:
                    payload = registry.get_chart(cid)
                    self._send_json(payload)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=404)
                return

            if parsed.path == "/api/audio":
                cid = (qs.get("id") or [""])[0]
                stem = (qs.get("stem") or ["song"])[0]
                chart_dir = registry.get_chart_dir(cid)
                if chart_dir is None:
                    self.send_error(404, "Unknown chart id")
                    return
                stem_path = resolve_stem_path(chart_dir, stem)
                if stem_path is None:
                    self.send_error(404, f"Stem not found: {stem}")
                    return
                self._send_file_with_range(stem_path)
                return

            self.send_error(404, "Not found")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/add":
                client_ip = str(self.client_address[0]) if self.client_address else ""
                if client_ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                    self._send_json(
                        {"error": "Adding local filesystem paths is restricted to loopback clients."},
                        status=403,
                    )
                    return
                host_hdr = (self.headers.get("Host") or "").split(":")[0].strip().lower()
                if host_hdr and host_hdr not in ("127.0.0.1", "localhost", "[::1]"):
                    self._send_json({"error": "Rejected unexpected Host header."}, status=403)
                    return
                origin_hdr = (self.headers.get("Origin") or "").strip()
                if origin_hdr:
                    op = urllib.parse.urlparse(origin_hdr)
                    if (op.hostname or "").lower() not in ("127.0.0.1", "localhost", "::1"):
                        self._send_json({"error": "Cross-origin POST rejected."}, status=403)
                        return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length < 0 or length > 65536:
                        self._send_json({"error": "Request payload too large."}, status=413)
                        return
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    body = json.loads(raw.decode("utf-8"))
                    info = registry.add_chart_dir(body.get("path", ""))
                    self._send_json({"chart": info})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return
            self.send_error(404, "Not found")

    return ViewerHandler


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AutoCharter Chart Sheet Viewer — paper-music 5-fret chart inspector & A/B comparator."
    )
    parser.add_argument(
        "charts",
        nargs="*",
        help="Optional chart folders (or notes.mid paths) to pre-select on startup.",
    )
    parser.add_argument(
        "--dir",
        action="append",
        default=[],
        help="Additional song library folder(s) to scan (defaults to Output/Current Charts).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Local HTTP port (default: 8765; 0 picks any free port).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=None,
        help="Optional startup jump timestamp in seconds (e.g., 129 for 2:09).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without automatically opening a browser tab.",
    )
    args = parser.parse_args(argv)

    scan_dirs = [Path(d) for d in args.dir]
    if DEFAULT_CHARTS_DIR.is_dir():
        scan_dirs.insert(0, DEFAULT_CHARTS_DIR)

    pinned: list[Path] = []
    for raw in args.charts:
        p = Path(raw)
        if p.is_file() and p.name.lower() == "notes.mid":
            p = p.parent
        if (p / "notes.mid").is_file():
            pinned.append(p.resolve())
        else:
            print(f"[warn] Skipping path without notes.mid: {raw}", file=sys.stderr)

    registry = ChartRegistry(scan_dirs=scan_dirs, pinned_charts=pinned)
    initial_ids = [ChartRegistry._make_id(p) for p in pinned]

    # If no explicit charts passed, auto-select all Bird's Eye A/B charts if present, else first 3
    if not initial_ids:
        all_charts = registry.refresh()
        birdseye = [c["id"] for c in all_charts if "bird's eye" in c["folder"].lower() or "birds eye" in c["folder"].lower()]
        if birdseye:
            initial_ids = birdseye[:4]
        else:
            initial_ids = [c["id"] for c in all_charts[:3]]

    handler_cls = make_handler(registry, initial_ids=initial_ids, initial_time=args.time)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"

    print(f"AutoCharter Chart Sheet Viewer running at {url}", flush=True)
    print(f"Discovered {len(registry.by_id)} chart(s). Pre-selected: {len(initial_ids)}.", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    if not args.no_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Chart Sheet Viewer.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
