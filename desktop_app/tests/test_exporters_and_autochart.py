"""Tests for multi-format exporters (`notes.chart`, `.sng`) and real AutoCharterEngine integration."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
SRC = ROOT / "src"
for _p in (SRC, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from seven_bit_rocker.backend import (
    AutoCharterEngine,
    ChartJobConfig,
    ProgressUpdate,
    apply_export_format,
    midi_to_moonscraper_chart,
    pack_sng_archive,
    unpack_sng_archive,
)


def _vlq(val: int) -> bytes:
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def _encode_track(raw_events: list[tuple[int, bytes]]) -> bytes:
    raw_events.sort(key=lambda item: item[0])
    buf = bytearray()
    prev = 0
    for tick, payload in raw_events:
        buf += _vlq(max(0, tick - prev)) + payload
        prev = tick
    buf += _vlq(0) + b"\xFF\x2F\x00"
    return bytes(buf)


def _build_synthetic_rb3_midi(out_path: Path) -> None:
    """Create a synthetic Format-1 480-PPQN MIDI exercising 4/4+6/8, sections, HOPO, Toms & 2x kicks."""
    # Track 0: CONDUCTOR
    t0 = _encode_track(
        [
            (0, b"\xFF\x03\x09CONDUCTOR"),
            (0, b"\xFF\x58\x04\x04\x02\x18\x08"),  # 4/4
            (0, b"\xFF\x51\x03" + (500_000).to_bytes(3, "big")),  # 120 BPM
            (1920, b"\xFF\x58\x04\x06\x03\x18\x08"),  # 6/8 -> TS 6 3
            (1920, b"\xFF\x51\x03" + (400_000).to_bytes(3, "big")),  # 150 BPM
        ]
    )

    # Track 1: EVENTS
    sec = b"[prc_verse_1]"
    ev = _encode_track(
        [
            (0, b"\xFF\x03\x06EVENTS"),
            (1920, b"\xFF\x01" + _vlq(len(sec)) + sec),
        ]
    )

    # Track 2: PART GUITAR (non-sustained 60t gem, sustained 480t gem, Force HOPO 101, Overdrive 116)
    gtr = _encode_track(
        [
            (0, b"\xFF\x03\x0bPART GUITAR"),
            (1920, bytes([0x90, 96, 96])),
            (1980, bytes([0x80, 96, 0])),  # 60 ticks -> dur 0
            (2400, bytes([0x90, 98, 96])),
            (2880, bytes([0x80, 98, 0])),  # 480 ticks -> dur 480
            (2400, bytes([0x90, 101, 96])),  # Force HOPO on tick 2400 (note: 2400-1920=480 > 162 -> emits N 5 0)
            (2460, bytes([0x80, 101, 0])),
            (1920, bytes([0x90, 116, 96])),  # Overdrive phrase
            (2880, bytes([0x80, 116, 0])),
        ]
    )

    # Track 3: PART DRUMS (Kick 96, Red 97, Y cymbal 98, B tom 99+111, G cymbal 100)
    drm = _encode_track(
        [
            (0, b"\xFF\x03\x0aPART DRUMS"),
            (1920, bytes([0x90, 96, 96])),
            (1980, bytes([0x80, 96, 0])),
            (1920, bytes([0x90, 98, 96])),  # Y cymbal -> N 2 0 + N 66 0
            (1980, bytes([0x80, 98, 0])),
            (2160, bytes([0x90, 97, 96])),  # Red -> N 1 0
            (2220, bytes([0x80, 97, 0])),
            (2400, bytes([0x90, 99, 96])),  # Blue tom -> N 3 0 (NO N 67 0 because 111 active)
            (2460, bytes([0x80, 99, 0])),
            (2400, bytes([0x90, 111, 96])),
            (2460, bytes([0x80, 111, 0])),
            (2640, bytes([0x90, 100, 96])),  # G cymbal -> N 4 0 + N 68 0
            (2700, bytes([0x80, 100, 0])),
        ]
    )

    # Track 4: PART DRUMS_2X (extra kick at 2040 -> N 32 0)
    drm2x = _encode_track(
        [
            (0, b"\xFF\x03\x0dPART DRUMS_2X"),
            (1920, bytes([0x90, 96, 96])),
            (1980, bytes([0x80, 96, 0])),
            (2040, bytes([0x90, 96, 96])),
            (2100, bytes([0x80, 96, 0])),
        ]
    )

    tracks = [t0, ev, gtr, drm, drm2x]
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), 480)
    chunks = [b"MTrk" + struct.pack(">I", len(t)) + t for t in tracks]
    out_path.write_bytes(header + b"".join(chunks))


def test_midi_to_moonscraper_chart_conversion(tmp_path: Path) -> None:
    midi_path = tmp_path / "notes.mid"
    ini_path = tmp_path / "song.ini"
    _build_synthetic_rb3_midi(midi_path)
    ini_path.write_text(
        "[song]\nname = Test Riff\nartist = 7BR Band\ngenre = Indie Rock\nyear = 2026\n",
        encoding="utf-8",
    )

    chart_path = midi_to_moonscraper_chart(midi_path, song_ini_path=ini_path)
    assert chart_path == tmp_path / "notes.chart"
    text = chart_path.read_text(encoding="utf-8")

    # SyncTrack & Resolution
    assert "Resolution = 480" in text
    assert "0 = TS 4" in text
    assert "0 = B 120000" in text
    assert "1920 = TS 6 3" in text
    assert "1920 = B 150000" in text

    # Events section label
    assert '1920 = E "section Verse 1"' in text

    # Guitar notes, sustained duration, Force HOPO, and Star Power
    assert "[ExpertSingle]" in text
    assert "1920 = N 0 0" in text
    assert "2400 = N 2 480" in text
    assert "2400 = N 5 0" in text
    assert "1920 = S 2 960" in text

    # Drums Pro Cymbals vs Pro Toms + 2x Kick
    assert "[ExpertDrums]" in text
    assert "1920 = N 66 0" in text  # Yellow cymbal
    assert "2400 = N 3 0" in text
    assert "2400 = N 67 0" not in text  # Blue was marked as Tom (111)
    assert "2640 = N 68 0" in text  # Green cymbal
    assert "2040 = N 32 0" in text  # Extra 2x Kick


def test_sng_pack_and_unpack_round_trip(tmp_path: Path) -> None:
    song_dir = tmp_path / "My_Song"
    song_dir.mkdir()
    (song_dir / "song.ini").write_text(
        "[song]\nname = Neon Pulse\nartist = Retro Wave\ncharter = 7-Bit Rocker\n",
        encoding="utf-8",
    )
    midi_bytes = b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x01\xe0"
    ogg_bytes = b"OggS\x00\x02fake-audio-payload" * 37
    png_bytes = b"\x89PNG\r\n\x1a\nfake-art"
    notes_md = song_dir / "CHARTER_NOTES.md"
    notes_md.write_text("# Charter Notes\n", encoding="utf-8")

    (song_dir / "notes.mid").write_bytes(midi_bytes)
    (song_dir / "song.ogg").write_bytes(ogg_bytes)
    (song_dir / "album.png").write_bytes(png_bytes)

    sng_path = pack_sng_archive(song_dir, remove_bundled_sources=True)
    assert sng_path.name == "Retro Wave - Neon Pulse.sng"
    assert sng_path.is_file()
    raw_hdr = sng_path.read_bytes()[:10]
    assert raw_hdr[:6] == b"SNGPKG"
    assert struct.unpack("<I", raw_hdr[6:10])[0] == 1

    # Loose bundled gameplay sources removed; human CHARTER_NOTES.md preserved
    assert not (song_dir / "song.ini").exists()
    assert not (song_dir / "notes.mid").exists()
    assert not (song_dir / "song.ogg").exists()
    assert notes_md.is_file()

    # Unpack and verify byte-for-byte restoration
    extract_dir = tmp_path / "extracted"
    meta, extracted = unpack_sng_archive(sng_path, extract_dir)
    assert meta["name"] == "Neon Pulse"
    assert meta["artist"] == "Retro Wave"
    assert (extract_dir / "notes.mid").read_bytes() == midi_bytes
    assert (extract_dir / "song.ogg").read_bytes() == ogg_bytes
    assert (extract_dir / "album.png").read_bytes() == png_bytes
    assert len(extracted) == 4


def _synthesize_test_stems(stems_dir: Path, duration_sec: float = 12.0, sr: int = 44100) -> None:
    """Write a clean 120-BPM 12-second 6-stem fixture for real AutoCharterEngine integration tests."""
    stems_dir.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_sec * sr)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    drums = np.zeros(n_samples, dtype=np.float32)
    bass = np.zeros(n_samples, dtype=np.float32)
    guitar = np.zeros(n_samples, dtype=np.float32)
    piano = np.zeros(n_samples, dtype=np.float32)

    beat_dur = 0.5  # 120 BPM
    n_beats = int(duration_sec / beat_dur)
    for b in range(n_beats):
        idx = int(b * beat_dur * sr)
        hit_len = min(int(0.18 * sr), n_samples - idx)
        if hit_len <= 0:
            continue
        ht = np.arange(hit_len, dtype=np.float32) / float(sr)
        if b % 2 == 0:
            # Kick pulse (65 Hz decaying thump)
            drums[idx : idx + hit_len] += 0.75 * np.sin(2 * np.pi * 65.0 * ht) * np.exp(-18.0 * ht)
        else:
            # Snare burst (200 Hz + broadband noise)
            rng = np.random.default_rng(100 + b)
            drums[idx : idx + hit_len] += (
                0.35 * np.sin(2 * np.pi * 200.0 * ht) + 0.30 * rng.standard_normal(hit_len).astype(np.float32)
            ) * np.exp(-22.0 * ht)

        # Bass root note on each beat (E2 = 82.4 Hz)
        note_len = min(int(0.42 * sr), n_samples - idx)
        nt = np.arange(note_len, dtype=np.float32) / float(sr)
        bass[idx : idx + note_len] += 0.45 * np.sin(2 * np.pi * 82.41 * nt) * np.exp(-3.0 * nt)

        # Guitar melody alternating E4 (329.6), G4 (392.0), A4 (440.0), B4 (493.9)
        freq = (329.63, 392.00, 440.00, 493.88)[b % 4]
        guitar[idx : idx + note_len] += 0.38 * np.sin(2 * np.pi * freq * nt) * np.exp(-3.5 * nt)

    # Quiet pad in piano/other & silent vocals
    piano += 0.08 * np.sin(2 * np.pi * 261.63 * t)
    silent = np.zeros((n_samples, 2), dtype=np.float32)

    for name, mono in (
        ("drums.wav", drums),
        ("bass.wav", bass),
        ("guitar.wav", guitar),
        ("piano.wav", piano),
        ("other.wav", piano * 0.5),
    ):
        stereo = np.column_stack([mono, mono]).astype(np.float32)
        sf.write(str(stems_dir / name), stereo, sr, subtype="PCM_16")
    sf.write(str(stems_dir / "vocals.wav"), silent, sr, subtype="PCM_16")


def test_real_autochart_engine_end_to_end_on_synthetic_stems(tmp_path: Path) -> None:
    stems_dir = tmp_path / "Synth_Test_Track"
    _synthesize_test_stems(stems_dir)

    out_dir = tmp_path / "Synth_Test_Track [7BR]"
    cache_root = tmp_path / "isolated_cache"

    # Snapshot root Output/ and benchmarks/ counts so we verify zero leakage into repo root
    root_output = REPO_ROOT / "Output"
    before_out = set(p.name for p in root_output.iterdir()) if root_output.is_dir() else set()

    engine = AutoCharterEngine(cache_root=cache_root)
    cfg = ChartJobConfig(
        input_path=stems_dir,
        output_dir=out_dir,
        input_mode="stems_folder",
        instruments=("guitar", "bass", "drums", "keys"),
        export_format="clonehero_chart",
        auto_dial=True,
        auto_polish=True,
    )
    updates: list[ProgressUpdate] = []
    result = engine.run(cfg, on_progress=updates.append, is_cancelled=lambda: False)

    assert result.is_mock_preview is False
    assert result.output_dir == out_dir
    assert result.bpm > 0.0
    assert (out_dir / "notes.mid").is_file()
    assert (out_dir / "notes.chart").is_file()
    assert (out_dir / "song.ini").is_file()
    assert (out_dir / "song.ogg").is_file()
    assert (out_dir / "audit_report.txt").is_file()
    assert (out_dir / "CHARTER_NOTES.md").is_file()
    assert updates and updates[-1].percent == 100
    percents = [u.percent for u in updates]
    assert percents == sorted(percents)

    # Also verify converting the compiled folder into .sng works cleanly
    sng_out = apply_export_format(out_dir, "sng_package")
    assert sng_out.suffix == ".sng"
    assert sng_out.is_file()

    # Zero leakage into repo Output/
    after_out = set(p.name for p in root_output.iterdir()) if root_output.is_dir() else set()
    assert after_out == before_out


def test_wave3_exporter_disco_flip_stale_cleanup_and_sng_bounds(tmp_path: Path) -> None:
    """P1-18: Disco flip un-flips Expert Red/Yellow in notes.chart, apply_export_format removes stale artifacts, and unpack_sng checks bounds."""
    midi_path = tmp_path / "notes.mid"
    ini_path = tmp_path / "song.ini"
    ini_path.write_text("[song]\nname = Disco Test\nartist = 7BR\n", encoding="utf-8")

    t0 = _encode_track(
        [
            (0, b"\xFF\x03\x09CONDUCTOR"),
            (0, b"\xFF\x58\x04\x04\x02\x18\x08"),
            (0, b"\xFF\x51\x03" + (500_000).to_bytes(3, "big")),
        ]
    )
    open_tag = b"[mix 3 drums0d]"
    close_tag = b"[mix 3 drums0]"
    drm = _encode_track(
        [
            (0, b"\xFF\x03\x0aPART DRUMS"),
            (1920, b"\xFF\x01" + _vlq(len(open_tag)) + open_tag),
            # Beat 1: Expert Red (97) = Disco Hi-Hat -> should become Yellow Cymbal (N 2 0 + N 66 0)
            (1920, bytes([0x90, 97, 96])),
            (1980, bytes([0x80, 97, 0])),
            # Beat 2: Expert Red (97) + Yellow (98) + 110 + Hard Red (85) + Yellow (86)
            (2400, bytes([0x90, 97, 96])),
            (2460, bytes([0x80, 97, 0])),
            (2400, bytes([0x90, 98, 96])),
            (2460, bytes([0x80, 98, 0])),
            (2400, bytes([0x90, 110, 96])),
            (2460, bytes([0x80, 110, 0])),
            (2400, bytes([0x90, 85, 96])),
            (2460, bytes([0x80, 85, 0])),
            (2400, bytes([0x90, 86, 96])),
            (2460, bytes([0x80, 86, 0])),
            (3840, b"\xFF\x01" + _vlq(len(close_tag)) + close_tag),
        ]
    )
    header = b"MThd" + struct.pack(">IHHH", 6, 1, 2, 480)
    midi_path.write_bytes(header + b"MTrk" + struct.pack(">I", len(t0)) + t0 + b"MTrk" + struct.pack(">I", len(drm)) + drm)

    # Plant a stale .sng file before exporting clonehero_chart
    stale_sng = tmp_path / "Old.sng"
    stale_sng.write_bytes(b"SNGPKG")
    chart_out = apply_export_format(tmp_path, "clonehero_chart")
    assert not stale_sng.exists()
    chart_txt = chart_out.read_text(encoding="utf-8")
    exp_sec = chart_txt.split("[ExpertDrums]", 1)[1].split("[", 1)[0]
    hard_sec = chart_txt.split("[HardDrums]", 1)[1].split("[", 1)[0]
    assert "1920 = N 2 0" in exp_sec and "1920 = N 66 0" in exp_sec
    assert "1920 = N 1 0" not in exp_sec
    assert "2400 = N 1 0" in exp_sec and "2400 = N 2 0" in exp_sec and "2400 = N 66 0" in exp_sec
    # Hard Beat 2 keeps Snare (1) + Yellow Cymbal (2 + 66), ignoring Expert's Disco 110!
    assert "2400 = N 1 0" in hard_sec and "2400 = N 2 0" in hard_sec and "2400 = N 66 0" in hard_sec

    # Switching back to yarg_folder removes stale notes.chart
    apply_export_format(tmp_path, "yarg_folder")
    assert not (tmp_path / "notes.chart").exists()

    # Corrupt .sng negative/overflow metadata bounds raise clean ValueError
    corrupt_sng = tmp_path / "corrupt.sng"
    bad_payload = b"SNGPKG" + struct.pack("<I", 1) + (b"\x00" * 16) + struct.pack("<QQi", 16, 1, -5) + (b"\x00" * 16)
    corrupt_sng.write_bytes(bad_payload)
    with pytest.raises(ValueError, match="Corrupt .sng"):
        unpack_sng_archive(corrupt_sng, tmp_path / "bad_extract")


def test_autochart_engine_stitch_album_folders_and_sng(tmp_path: Path) -> None:
    import pytakt as pt
    from pytakt import EventList, MetaEvent, NoteEvent, Pitch
    from seven_bit_rocker.backend import AlbumStitchConfig, read_sng_metadata
    from seven_bit_rocker.backend.exporters import parse_song_ini
    from seven_bit_rocker.runtime.paths import STITCHED_ALBUM_MARKER

    sr = 44100

    def _write_tone_ogg(path: Path, lead_s: float, tone_s: float, freq: float) -> None:
        lead_n = int(round(lead_s * sr))
        tone_n = int(round(tone_s * sr))
        t_arr = np.arange(tone_n, dtype=np.float32) / float(sr)
        wave = (0.3 * np.sin(2.0 * np.pi * freq * t_arr)).astype(np.float32)
        pcm = np.stack([wave, wave], axis=1)
        if lead_n > 0:
            pcm = np.concatenate([np.zeros((lead_n, 2), dtype=np.float32), pcm], axis=0)
        with sf.SoundFile(str(path), mode="w", samplerate=sr, channels=2, format="OGG", subtype="VORBIS") as wf:
            wf.write(pcm)

    def _build_valid_pkg(pkg_dir: Path, title: str, freq: float, note_ticks: list[int], total_ticks: int = 7680) -> None:
        pkg_dir.mkdir()
        _write_tone_ogg(pkg_dir / "song.ogg", lead_s=3.65, tone_s=4.35, freq=freq)
        (pkg_dir / ".lead_in_pad_sec").write_text("3.6500", encoding="utf-8")
        (pkg_dir / "song.ini").write_text(
            f"[song]\nname = {title}\nartist = Test Artist\nalbum = Test Record\ngenre = Synth Rock\nyear = 2025\n",
            encoding="utf-8",
        )
        hdrs = (
            pt.title(title)
            & pt.timesig(4, 4)
            & pt.tempo(120.0)
            & pt.trackname("PART GUITAR", tk=1, ch=1)
            & pt.trackname("EVENTS", tk=2, ch=1)
            & pt.trackname("BEAT", tk=3, ch=1)
        )
        evs: list = list(hdrs.stream())
        for t_n in note_ticks:
            for p_base in (96, 84, 72, 60):
                evs.append(NoteEvent(t=t_n, n=Pitch(p_base), L=60, v=96, tk=1, ch=1))
        evs.extend(
            [
                MetaEvent(note_ticks[0], pt.M_TEXT, "[music_start]", tk=2),
                MetaEvent(note_ticks[0], pt.M_TEXT, "[prc_sec]", tk=2),
                MetaEvent(total_ticks - 60, pt.M_TEXT, "[music_end]", tk=2),
                MetaEvent(total_ticks, pt.M_TEXT, "[end]", tk=2),
            ]
        )
        for bt in range(0, total_ticks - 480 + 1, 480):
            evs.append(NoteEvent(t=bt, n=Pitch(12 if bt % 1920 == 0 else 13), L=60, v=96, tk=3, ch=1))
        EventList(evs, duration=total_ticks).writesmf(str(pkg_dir / "notes.mid"))

    pkg0 = tmp_path / "01 First [7BR]"
    pkg1 = tmp_path / "02 Second [7BR]"
    _build_valid_pkg(pkg0, "01 First", 440.0, [3840, 5760, 7200])
    _build_valid_pkg(pkg1, "02 Second", 587.33, [3840, 5760])

    engine = AutoCharterEngine(cache_root=tmp_path / "cache")
    seen_pcts: list[int] = []

    # 1. Stitch compiled folders -> clonehero_chart
    out_ch = tmp_path / "Stitched CH [7BR]"
    res_ch = engine.stitch_album(
        AlbumStitchConfig(
            package_paths=(pkg0, pkg1),
            output_dir=out_ch,
            name="Test Record (Full Album)",
            artist="Custom Artist",
            album="Test Record",
            genre="Synth Rock",
            year="2025",
            export_format="clonehero_chart",
            trim_lead_in=True,
            run_audit=True,
        ),
        on_progress=lambda u: seen_pcts.append(u.percent),
        is_cancelled=lambda: False,
    )
    assert res_ch.carv_passed is True
    assert res_ch.stitched_output_dir == out_ch.resolve()
    assert (out_ch / "notes.mid").is_file()
    assert (out_ch / "notes.chart").is_file()
    assert (out_ch / "song.ogg").is_file()
    assert (out_ch / STITCHED_ALBUM_MARKER).is_file()
    ch_ini = parse_song_ini(out_ch / "song.ini")
    assert ch_ini["artist"] == "Custom Artist"
    assert ch_ini["album"] == "Test Record"
    assert ch_ini["name"] == "Test Record (Full Album)"
    assert seen_pcts[-1] == 100

    # 2. Pack both tracks as .sng (removing bundled sources) and stitch -> sng_package
    sng0 = pack_sng_archive(pkg0, remove_bundled_sources=True)
    sng1 = pack_sng_archive(pkg1, remove_bundled_sources=True)
    assert read_sng_metadata(sng0)["artist"] == "Test Artist"
    assert read_sng_metadata(sng1)["album"] == "Test Record"

    out_sng = tmp_path / "Stitched SNG [7BR]"
    res_sng = engine.stitch_album(
        AlbumStitchConfig(
            package_paths=(sng0, sng1),
            output_dir=out_sng,
            name="Test Record SNG Album",
            artist="",
            album="",
            export_format="sng_package",
            trim_lead_in=True,
            run_audit=True,
        ),
        on_progress=lambda _u: None,
        is_cancelled=lambda: False,
    )
    assert res_sng.carv_passed is True
    assert res_sng.chart_file.suffix.lower() == ".sng"
    assert res_sng.chart_file.is_file()
    assert (out_sng / STITCHED_ALBUM_MARKER).is_file()

    unpacked_dir = tmp_path / "unpacked_stitched"
    meta_u, files_u = unpack_sng_archive(res_sng.chart_file, unpacked_dir)
    assert meta_u["artist"] == "Test Artist"
    assert meta_u["album"] == "Test Record"
    assert meta_u["name"] == "Test Record SNG Album"
    names_u = {p.name.lower() for p in files_u}
    assert "notes.mid" in names_u
    assert "song.ogg" in names_u


