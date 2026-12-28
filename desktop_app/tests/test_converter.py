"""Unit, round-trip, and PySide6 UI tests for the built-in Format Converter (7-Bit Mixer)."""

from __future__ import annotations

import math
import os
import random
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from seven_bit_rocker.converter import (
    AudioOutputMode,
    ConvertOptions,
    OutputTarget,
    StfsBuilder,
    StfsReader,
    convert_songs_sync,
    find_ffmpeg,
    find_ffprobe,
    load_songs_from_paths,
    verify_con_signature,
)
from seven_bit_rocker.converter.formats.stfs import _rev_quadwords


# ---------------------------------------------------------------------------
# Helpers: Pure-Python RSA-1024 Keypair & Synthetic Song Folder
# ---------------------------------------------------------------------------


def _is_probable_prime(n: int, rng: random.Random, k: int = 16) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(k):
        a = rng.randrange(2, n - 2)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _gen_prime_512(rng: random.Random, e: int = 0x10001) -> int:
    while True:
        cand = rng.getrandbits(512) | (1 << 511) | 1
        if math.gcd(cand - 1, e) == 1 and _is_probable_prime(cand, rng):
            return cand


def _vlq(val: int) -> bytes:
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


def _build_minimal_midi(tpqn: int = 480) -> bytes:
    """Build a valid 480-TPQN Format-1 SMF with conductor + PART GUITAR Expert notes."""
    def _trk(events: list[bytes]) -> bytes:
        body = b"".join(events)
        return b"MTrk" + struct.pack(">I", len(body)) + body

    # Track 0: tempo 120 BPM (500000 uspq), 4/4, end
    t0 = _trk([
        b"\x00\xFF\x51\x03" + (500_000).to_bytes(3, "big"),
        b"\x00\xFF\x58\x04\x04\x02\x18\x08",
        b"\x00\xFF\x2F\x00",
    ])
    # Track 1: PART GUITAR with Expert Green/Red notes
    name = b"PART GUITAR"
    t1_events = [
        b"\x00\xFF\x03" + _vlq(len(name)) + name,
        _vlq(tpqn * 6) + b"\x90\x60\x60",  # Green (96) at beat 6 (3.0s)
        _vlq(120) + b"\x80\x60\x00",
        _vlq(360) + b"\x90\x61\x60",  # Red (97) at beat 7
        _vlq(120) + b"\x80\x61\x00",
        b"\x00\xFF\x2F\x00",
    ]
    t1 = _trk(t1_events)
    header = b"MThd" + struct.pack(">IHHH", 6, 1, 2, tpqn)
    return header + t0 + t1


def _make_synthetic_song_folder(base_dir: Path) -> Path:
    song_dir = base_dir / "Test Artist - Synth Riff"
    song_dir.mkdir(parents=True, exist_ok=True)
    (song_dir / "song.ini").write_text(
        "[song]\n"
        "name = Synth Riff\n"
        "artist = Test Artist\n"
        "album = Test LP\n"
        "genre = Rock\n"
        "year = 2026\n"
        "charter = 7BR\n"
        "song_length = 4500\n",
        encoding="utf-8",
    )
    (song_dir / "notes.mid").write_bytes(_build_minimal_midi())

    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    sine = 0.1 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([sine, sine], axis=1)
    sf.write(str(song_dir / "guitar.wav"), stereo, sr)
    sf.write(str(song_dir / "song.wav"), stereo * 0.25, sr)

    img = Image.new("RGBA", (64, 64), (20, 80, 180, 255))
    img.save(song_dir / "album.png", format="PNG")
    return song_dir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_stfs_pure_python_rsa_signing_and_verify(tmp_path: Path) -> None:
    """Verify pure-Python KV.bin RSA-1024 signing passes verify_con_signature with no cryptography pkg."""
    rng = random.Random(20261227)
    e = 0x10001
    p = _gen_prime_512(rng, e)
    q = _gen_prime_512(rng, e)
    while q == p:
        q = _gen_prime_512(rng, e)
    if p < q:
        p, q = q, p
    n = p * q
    dp = pow(e, -1, p - 1)
    dq = pow(e, -1, q - 1)
    qi = pow(q, -1, p)

    def to_xecrypt(val: int, length: int) -> bytes:
        return _rev_quadwords(val.to_bytes(length, "big"))

    kv = bytearray(0x4000)
    cert = bytearray(0x1A8)
    struct.pack_into(">H", cert, 0x00, 0x01A8)
    cert[0x02:0x07] = b"\x09\x12\xBA\x26\xE3"
    cert[0x1C:0x24] = b"09-18-06"
    struct.pack_into(">I", cert, 0x24, e)
    cert[0x28:0xA8] = to_xecrypt(n, 128)
    kv[0x9C8 : 0x9C8 + 0x1A8] = cert

    struct.pack_into(">II", kv, 0x298, 16, e)
    off = 0x2A0
    for val, size in ((n, 128), (p, 64), (q, 64), (dp, 64), (dq, 64), (qi, 64)):
        kv[off : off + size] = to_xecrypt(val, size)
        off += size

    kv_path = tmp_path / "KV.bin"
    kv_path.write_bytes(bytes(kv))

    con_path = tmp_path / "pure_signed_con"
    builder = StfsBuilder(display_name="Pure Python Signed", kv_path=kv_path)
    builder.add_file("songs/songs.dta", b'(pure_song (name "Pure Test"))\n')
    builder.write(con_path)

    assert verify_con_signature(con_path) is True
    with StfsReader(con_path) as reader:
        ok, errs = reader.verify_integrity()
        assert ok, f"STFS integrity failed: {errs}"


def test_ch_to_rb3_con_to_yarg_ch_and_sng_roundtrip(tmp_path: Path) -> None:
    """Round-trip a synthetic CH/YARG folder through RB3 Single CON, YARG, Clone Hero, and .sng."""
    if not (find_ffmpeg() and find_ffprobe()):
        pytest.skip("ffmpeg/ffprobe required for audio mux/demux round-trip")

    src_dir = _make_synthetic_song_folder(tmp_path / "src")
    songs, errors = load_songs_from_paths([src_dir], scratch_root=tmp_path / "scratch")
    assert not errors
    assert len(songs) == 1
    assert "guitar" in songs[0].instruments

    # 1. CH/YARG -> RB3 Single CON
    rb3_out = tmp_path / "out_rb3"
    job_rb3 = convert_songs_sync(
        songs,
        ConvertOptions(output_dir=rb3_out, target=OutputTarget.RB3_SINGLE),
    )
    assert job_rb3.status == "completed", job_rb3.error
    con_path = Path(job_rb3.output_files[0])
    assert con_path.is_file()
    with StfsReader(con_path) as reader:
        ok, errs = reader.verify_integrity()
        assert ok, errs

    # Re-read RB3 CON back into converter
    reloaded_rb3, rb3_errs = load_songs_from_paths([con_path], scratch_root=tmp_path / "scratch")
    assert not rb3_errs
    assert len(reloaded_rb3) == 1
    assert reloaded_rb3[0].metadata.name == "Synth Riff"

    # 2. RB3 CON -> YARG Folder (separated stems)
    yarg_out = tmp_path / "out_yarg"
    job_yarg = convert_songs_sync(
        reloaded_rb3,
        ConvertOptions(
            output_dir=yarg_out,
            target=OutputTarget.YARG_FOLDER,
            audio_mode=AudioOutputMode.STEMS,
        ),
    )
    assert job_yarg.status == "completed", job_yarg.error
    yarg_dir = Path(job_yarg.output_files[0])
    assert (yarg_dir / "notes.mid").is_file()
    assert (yarg_dir / "song.ini").is_file()
    assert (yarg_dir / "album.png").is_file()
    assert any(yarg_dir.glob("*.ogg"))

    # 3. Source -> Clone Hero Folder (notes.chart + notes.mid)
    ch_out = tmp_path / "out_ch"
    job_ch = convert_songs_sync(
        songs,
        ConvertOptions(
            output_dir=ch_out,
            target=OutputTarget.CLONE_HERO,
            audio_mode=AudioOutputMode.STEMS,
        ),
    )
    assert job_ch.status == "completed", job_ch.error
    ch_dir = Path(job_ch.output_files[0])
    assert (ch_dir / "notes.chart").is_file()
    assert (ch_dir / "notes.mid").is_file()
    assert (ch_dir / "song.ini").is_file()
    assert any(p.suffix.lower() in (".ogg", ".wav") for p in ch_dir.iterdir())

    # 4. Source -> Single-File .sng Package
    sng_out = tmp_path / "out_sng"
    job_sng = convert_songs_sync(
        songs,
        ConvertOptions(
            output_dir=sng_out,
            target=OutputTarget.SNG_PACKAGE,
            audio_mode=AudioOutputMode.STEMS,
        ),
    )
    assert job_sng.status == "completed", job_sng.error
    sng_path = Path(job_sng.output_files[0])
    assert sng_path.is_file()
    assert sng_path.suffix.lower() == ".sng"
    assert sng_path.read_bytes()[:6] == b"SNGPKG"

    reloaded_sng, sng_errs = load_songs_from_paths([sng_path], scratch_root=tmp_path / "scratch")
    assert not sng_errs
    assert len(reloaded_sng) == 1
    assert reloaded_sng[0].metadata.name == "Synth Riff"


def test_converter_tab_ui_smoke(tmp_path: Path) -> None:
    """Exercise ConverterTab target toggles, queueing, and real QThread conversions."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    from seven_bit_rocker.runtime.sfx import SoundEffects
    from seven_bit_rocker.ui.tabs.converter_tab import ConverterTab
    from seven_bit_rocker.ui.theme import build_stylesheet, load_retro_fonts

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(build_stylesheet(load_retro_fonts()))

    src_dir = _make_synthetic_song_folder(tmp_path / "ui_src")
    out_dir = tmp_path / "ui_out"

    tab = ConverterTab(sfx=SoundEffects(enabled=False))
    tab._output_dir_edit.setText(str(out_dir))
    tab._sync_output_dir_from_edit()

    added, errs = tab.add_paths([src_dir])
    assert not errs
    assert added == 1
    assert tab._queue_list.count() == 1
    assert tab._convert_btn.isEnabled() is True

    # Verify panel toggling across all 4 targets
    tab.set_target(OutputTarget.YARG_FOLDER)
    assert tab._pc_options_panel.isHidden() is False
    assert tab._rb3_options_panel.isHidden() is True
    assert tab._keep_chart_cb.isHidden() is True

    tab.set_target(OutputTarget.CLONE_HERO)
    assert tab._pc_options_panel.isHidden() is False
    assert tab._rb3_options_panel.isHidden() is True
    assert tab._keep_chart_cb.isHidden() is False

    tab.set_target(OutputTarget.SNG_PACKAGE)
    assert tab._pc_options_panel.isHidden() is False
    assert tab._rb3_options_panel.isHidden() is True

    tab.set_target(OutputTarget.RB3_SINGLE)
    assert tab._pc_options_panel.isHidden() is True
    assert tab._rb3_options_panel.isHidden() is False

    # Run .sng conversion via real ConverterWorker QThread
    tab.set_target(OutputTarget.SNG_PACKAGE)
    tab._start_conversion()
    deadline = time.monotonic() + 10.0
    while tab._worker is not None and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert tab._last_job is not None
    assert tab._last_job.status == "completed", tab._last_job.error
    assert any(out_dir.glob("*.sng"))

    # Run YARG folder conversion via real ConverterWorker QThread
    tab.set_target(OutputTarget.YARG_FOLDER)
    tab._start_conversion()
    deadline = time.monotonic() + 10.0
    while tab._worker is not None and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.02)

    assert tab._last_job is not None
    assert tab._last_job.status == "completed", tab._last_job.error
    assert tab._open_studio_btn.isEnabled() is True
    yarg_result_dir = Path(tab._last_job.output_files[0])
    assert (yarg_result_dir / "notes.mid").is_file()

    tab.shutdown_worker()
    tab.close()
