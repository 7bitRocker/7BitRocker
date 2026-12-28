"""Standalone isolated Mock DSP Engine for fast UI smoke testing without audio DSP libs."""

from __future__ import annotations

import re
import struct
import time
from pathlib import Path

from ..runtime.paths import INSTRUMENT_LABELS, STITCHED_ALBUM_MARKER
from .exporters import (
    apply_export_format,
    normalize_export_format,
    parse_song_ini,
    read_sng_metadata,
)
from .interface import (
    AlbumStitchConfig,
    CancelCheck,
    ChartCancelledError,
    ChartJobConfig,
    ChartResult,
    ProgressCallback,
    ProgressUpdate,
)


def _vlq(val: int) -> bytes:
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def _build_minimal_preview_midi(
    instruments: tuple[str, ...],
    *,
    include_rhythm: bool = False,
) -> bytes:
    """Construct a valid Format-1 480-PPQN Standard MIDI File for preview & exporter tests."""
    tracks: list[bytes] = []

    # Track 0: Conductor (4/4 @ 120 BPM)
    t0 = bytearray()
    t0 += _vlq(0) + b"\xFF\x03\x09CONDUCTOR"
    t0 += _vlq(0) + b"\xFF\x58\x04\x04\x02\x18\x08"
    t0 += _vlq(0) + b"\xFF\x51\x03" + (500_000).to_bytes(3, "big")
    t0 += _vlq(0) + b"\xFF\x2F\x00"
    tracks.append(bytes(t0))

    # Track 1: EVENTS
    ev = bytearray()
    ev += _vlq(0) + b"\xFF\x03\x06EVENTS"
    sec = b"[prc_intro]"
    ev += _vlq(0) + b"\xFF\x01" + _vlq(len(sec)) + sec
    ev += _vlq(3840) + b"\xFF\x2F\x00"
    tracks.append(bytes(ev))

    name_map = {
        "guitar": b"PART GUITAR",
        "rhythm": b"PART RHYTHM",
        "bass": b"PART BASS",
        "drums": b"PART DRUMS",
        "keys": b"PART KEYS",
    }
    ordered_insts = list(instruments)
    if include_rhythm and "guitar" in ordered_insts and "rhythm" not in ordered_insts:
        ordered_insts.insert(ordered_insts.index("guitar") + 1, "rhythm")
    for inst in ordered_insts:
        t_name = name_map.get(inst)
        if not t_name:
            continue
        tb = bytearray()
        tb += _vlq(0) + b"\xFF\x03" + _vlq(len(t_name)) + t_name
        last_tick = 0
        for i in range(5):
            start_t = 1920 + i * 480
            end_t = start_t + 60
            pitch = 96 + (i % 5)
            tb += _vlq(start_t - last_tick) + bytes([0x90, pitch, 96])
            tb += _vlq(end_t - start_t) + bytes([0x80, pitch, 0])
            last_tick = end_t
        tb += _vlq(60) + b"\xFF\x2F\x00"
        tracks.append(bytes(tb))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), 480)
    chunks = [b"MTrk" + struct.pack(">I", len(trk)) + trk for trk in tracks]
    return header + b"".join(chunks)


class MockDSPEngine:
    """Fast simulated engine used by UI unit tests or when DSP libraries aren't installed."""

    engine_name = "UI Preview Simulator (Mock Engine)"
    is_mock = True

    def __init__(self, step_delay_seconds: float = 0.22) -> None:
        self._step_delay = max(0.0, step_delay_seconds)

    def _sleep_or_cancel(self, duration: float, is_cancelled: CancelCheck) -> None:
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            if is_cancelled():
                raise ChartCancelledError("Charting cancelled by user.")
            time.sleep(min(0.04, max(0.0, deadline - time.monotonic())))

    def run(
        self,
        config: ChartJobConfig,
        on_progress: ProgressCallback,
        is_cancelled: CancelCheck,
    ) -> ChartResult:
        started = time.monotonic()
        instruments = config.instruments or ("guitar",)
        fmt_spec = normalize_export_format(config.export_format)
        eff_rhythm_track, eff_bass_mode = config.resolved_guitar_bass_routing()

        mode_label = (
            "Pre-Split Stems Folder" if config.input_mode == "stems_folder" else "Full Mix Audio"
        )
        print(f"[7BR UI Preview] Mode: {mode_label} | Format: {fmt_spec.short_label}")

        stages: list[tuple[int, str, str]] = [
            (10, "Loading Cartridge Audio…", f"Inspecting {config.input_path.name} locally…"),
            (32, "Analyzing Tempo & Beat Grid…", "Estimating BPM and downbeats…"),
        ]

        span_start = 44
        span_end = 82
        count = max(1, len(instruments))
        for idx, inst in enumerate(instruments):
            pct = span_start + int(((idx + 1) / count) * (span_end - span_start))
            label = INSTRUMENT_LABELS.get(inst, inst.title())
            dial_str = "AUTO-DIAL" if config.auto_dial else f"{config.difficulty_for(inst)}/10"
            verb = {
                "guitar": "Mapping Lead Guitar…",
                "bass": "Mapping Bass Groove…",
                "drums": "Mapping Drum Kit & Kicks…",
                "keys": "Mapping Keys & Synth Lines…",
                "vocals": "Mapping Vocal Melody…",
            }.get(inst, f"Mapping {label}…")
            stages.append((pct, verb, f"{label} difficulty: {dial_str}"))

        stages.append(
            (94, f"Exporting {fmt_spec.short_label}…", f"Saving preview package to {config.output_dir.name}")
        )

        for pct, stage_text, detail_text in stages:
            if is_cancelled():
                raise ChartCancelledError("Charting cancelled by user.")
            print(f"[7BR {pct:3d}%] {stage_text} ({detail_text})")
            on_progress(ProgressUpdate(percent=pct, stage=stage_text, detail=detail_text))
            self._sleep_or_cancel(self._step_delay, is_cancelled)

        if is_cancelled():
            raise ChartCancelledError("Charting cancelled by user.")

        output_dir = config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        song_title = (
            config.input_path.name
            if config.input_mode == "stems_folder"
            else config.input_path.stem
        )
        midi_path = output_dir / "notes.mid"
        ini_path = output_dir / "song.ini"
        notes_md_path = output_dir / "CHARTER_NOTES.md"

        midi_path.write_bytes(
            _build_minimal_preview_midi(instruments, include_rhythm=eff_rhythm_track)
        )
        ini_path.write_text(
            self._build_preview_song_ini(
                song_title, instruments, config, include_rhythm=eff_rhythm_track
            ),
            encoding="utf-8",
        )
        notes_md_path.write_text(
            (
                f"# 7-Bit Rocker Charter Notes — {song_title}\n\n"
                "- **Mode:** UI Preview Simulator\n"
                f"- **Export Format:** {fmt_spec.label}\n"
                f"- **Instruments:** {', '.join(INSTRUMENT_LABELS.get(i, i) for i in instruments)}"
                f"{' (+ Rhythm Guitar)' if eff_rhythm_track else ''}\n"
                f"- **Bass Companion Mode:** `{eff_bass_mode}`\n"
            ),
            encoding="utf-8",
        )

        primary_artifact = apply_export_format(output_dir, fmt_spec.key)
        generated = tuple(sorted(p for p in output_dir.iterdir() if p.is_file()))

        on_progress(ProgressUpdate(percent=100, stage="Stage Clear!", detail="Chart package ready."))
        elapsed = time.monotonic() - started
        inst_names = ", ".join(INSTRUMENT_LABELS.get(i, i.title()) for i in instruments)
        summary = (
            f"Preview {fmt_spec.short_label} created for '{song_title}' ({inst_names}) "
            f"in {elapsed:.1f}s."
        )

        return ChartResult(
            output_dir=output_dir,
            chart_file=primary_artifact,
            generated_files=generated,
            instruments_charted=tuple(instruments),
            elapsed_seconds=elapsed,
            summary=summary,
            export_format=fmt_spec.key,
            bpm=120.0,
            carv_passed=True,
            human_flow_pct=95.0,
            charter_notes_path=notes_md_path if notes_md_path.is_file() else None,
            is_mock_preview=True,
        )

    @staticmethod
    def _build_preview_song_ini(
        song_title: str,
        instruments: tuple[str, ...],
        config: ChartJobConfig,
        *,
        include_rhythm: bool = False,
    ) -> str:
        lines = [
            "[song]",
            f"name = {song_title}",
            "artist = 7-Bit Rocker UI Preview",
            "album = Preview Build",
            "charter = 7-Bit Rocker",
            f"diff_guitar = {config.difficulty_for('guitar') if 'guitar' in instruments else -1}",
        ]
        if include_rhythm:
            lines.append(f"diff_rhythm = {config.difficulty_for('guitar')}")
        lines.extend(
            [
                f"diff_bass = {config.difficulty_for('bass') if 'bass' in instruments else -1}",
                f"diff_drums = {config.difficulty_for('drums') if 'drums' in instruments else -1}",
                f"diff_keys = {config.difficulty_for('keys') if 'keys' in instruments else -1}",
                f"diff_vocals = {config.difficulty_for('vocals') if 'vocals' in instruments else -1}",
                "loading_phrase = Chart Less, Rock More — The Last Bit is Up to You!",
            ]
        )
        return "\n".join(lines) + "\n"

    def stitch_album(
        self,
        config: AlbumStitchConfig,
        on_progress: ProgressCallback,
        is_cancelled: CancelCheck,
    ) -> ChartResult:
        started = time.monotonic()
        if is_cancelled():
            raise ChartCancelledError("Album stitching cancelled by user.")
        if len(config.package_paths) < 2:
            raise ValueError("Select at least 2 charted song packages to stitch a continuous album.")

        fmt_spec = normalize_export_format(config.export_format)
        first_meta: dict[str, str] = {}
        for pkg in config.package_paths:
            p = Path(pkg)
            if p.is_dir() and (p / "song.ini").is_file():
                first_meta = parse_song_ini(p / "song.ini")
            elif p.is_file() and p.suffix.lower() == ".sng":
                try:
                    first_meta = read_sng_metadata(p)
                except ValueError:
                    first_meta = {}
            elif p.is_dir():
                sngs = sorted(p.glob("*.sng"))
                if sngs:
                    try:
                        first_meta = read_sng_metadata(sngs[0])
                    except ValueError:
                        first_meta = {}
            if first_meta:
                break

        out_clean = re.sub(r"\s*\[7BR\]\s*$", "", config.output_dir.name.strip(), flags=re.IGNORECASE)
        out_clean = re.sub(r"\s*\(full album\)\s*$", "", out_clean.strip(), flags=re.IGNORECASE).strip()
        album = str(config.album or "").strip() or first_meta.get("album", "").strip() or out_clean or "Full Album"
        name = str(config.name or "").strip() or f"{album} (Full Album)"
        artist = str(config.artist or "").strip() or first_meta.get("artist", "").strip() or "Various Artists"
        genre = str(config.genre or "").strip() or first_meta.get("genre", "").strip() or "Rock"
        year = str(config.year or "").strip() or first_meta.get("year", "").strip()

        stages = [
            (15, "Preparing Album Tracks…", f"Reading {len(config.package_paths)} charted package(s)…"),
            (55, "Stitching Continuous Album Audio & MIDI…", f"Combining into '{name}'…"),
            (92, f"Exporting {fmt_spec.short_label}…", f"Saving preview album to {config.output_dir.name}"),
        ]
        for pct, stage_text, detail_text in stages:
            if is_cancelled():
                raise ChartCancelledError("Album stitching cancelled by user.")
            print(f"[7BR STITCH {pct:3d}%] {stage_text} ({detail_text})")
            on_progress(ProgressUpdate(percent=pct, stage=stage_text, detail=detail_text))
            self._sleep_or_cancel(self._step_delay, is_cancelled)

        output_dir = config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "notes.mid").write_bytes(_build_minimal_preview_midi(("guitar", "bass", "drums")))
        ini_lines = [
            "[song]",
            f"name = {name}",
            f"artist = {artist}",
            f"album = {album}",
            f"genre = {genre}",
        ]
        if year:
            ini_lines.append(f"year = {year}")
        ini_lines.extend(
            [
                "charter = 7-Bit Rocker",
                "diff_guitar = 3",
                "diff_bass = 2",
                "diff_drums = 3",
                "loading_phrase = Chart Less, Rock More — The Last Bit is Up to You!",
            ]
        )
        (output_dir / "song.ini").write_text("\n".join(ini_lines) + "\n", encoding="utf-8")
        (output_dir / STITCHED_ALBUM_MARKER).write_text("stitched_album\n", encoding="utf-8")

        primary_artifact = apply_export_format(output_dir, fmt_spec.key)
        generated = tuple(sorted(p for p in output_dir.iterdir() if p.is_file() and not p.name.startswith(".")))
        on_progress(ProgressUpdate(percent=100, stage="Stage Clear!", detail="Full album preview ready."))
        elapsed = time.monotonic() - started
        summary = (
            f"Stitched {len(config.package_paths)} tracks into '{name}' -> "
            f"{fmt_spec.short_label} in {elapsed:.1f}s."
        )
        return ChartResult(
            output_dir=output_dir,
            chart_file=primary_artifact,
            generated_files=generated,
            instruments_charted=("guitar", "bass", "drums"),
            elapsed_seconds=elapsed,
            summary=summary,
            export_format=fmt_spec.key,
            bpm=120.0,
            carv_passed=True,
            human_flow_pct=95.0,
            is_mock_preview=True,
            stitched_output_dir=output_dir,
        )
