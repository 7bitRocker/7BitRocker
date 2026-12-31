"""Regression tests for v7.0.0 licensing hygiene, mutagen removal, and CARV-safe provenance."""
from __future__ import annotations

import ast
import json
import types
from pathlib import Path

import numpy as np
import pytakt as pt

import auditor
import fetch_instruments as fi
import fetch_lyrics as fl
import package_song as ps
from charting_rules_and_profiles import PIPELINE_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "build",
    "dist",
    "release",
    "legacy",
    "__pycache__",
    ".pytest_cache",
    "_local_archive",
    "Output",
    "Output_Archive",
    "stems_demucs",
    "Benchmark Songs",
    "Test Songs",
    "Visual Elements",
    "cache",
    "reference",
    "tests",
}


def test_zero_mutagen_imports_and_clean_lockfile() -> None:
    """Verify zero `mutagen` imports across active production `.py` files and clean requirements."""
    prod_py = sorted(
        p
        for p in REPO_ROOT.rglob("*.py")
        if not any(part in EXCLUDE_DIRS for part in p.parts)
    )
    assert len(prod_py) >= 35
    for p in prod_py:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "mutagen", f"Found mutagen import in {p}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "mutagen", f"Found mutagen from-import in {p}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "import_module" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and arg0.value == "mutagen":
                        raise AssertionError(f"Found dynamic import_module('mutagen') in {p}")

    req_txt = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "mutagen" not in req_txt.lower()
    lock_txt = (REPO_ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
    assert "adtof-pytorch" not in lock_txt.lower()
    assert "mutagen" not in lock_txt.lower()


def test_agplv3_license_and_notice_docs_present_and_valid() -> None:
    """Verify verbatim GNU AGPLv3 `LICENSE`, `NOTICE`, MIT `cloud_worker/LICENSE`, and clean `README.md`."""
    lic_p = REPO_ROOT / "LICENSE"
    notice_p = REPO_ROOT / "NOTICE"
    comm_p = REPO_ROOT / "COMMERCIAL_LICENSE.md"
    worker_lic_p = REPO_ROOT / "cloud_worker" / "LICENSE"
    readme_p = REPO_ROOT / "README.md"
    assert lic_p.is_file()
    assert notice_p.is_file()
    assert not comm_p.exists()
    assert worker_lic_p.is_file()

    lic_txt = lic_p.read_text(encoding="utf-8")
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in lic_txt
    assert "Version 3, 19 November 2007" in lic_txt
    assert "END OF TERMS AND CONDITIONS" in lic_txt

    notice_txt = notice_p.read_text(encoding="utf-8")
    assert "Second Chance Audio LLC" in notice_txt
    assert "Section 7" in notice_txt
    assert "7-Bit Rocker" in notice_txt
    assert "CC-BY-NC 4.0" in notice_txt
    assert "https://github.com/facebookresearch/DeFormer" in notice_txt

    worker_lic_txt = worker_lic_p.read_text(encoding="utf-8")
    assert "MIT License" in worker_lic_txt

    readme_txt = readme_p.read_text(encoding="utf-8")
    assert "AGPLv3" in readme_txt
    assert "NOTICE" in readme_txt
    assert "COMMERCIAL_LICENSE.md" not in readme_txt


def test_zero_deformer_imports_in_core_app() -> None:
    """Verify zero `deformer` imports exist anywhere outside standalone MIT `cloud_worker/`."""
    core_exclude = EXCLUDE_DIRS | {"cloud_worker"}
    prod_py = sorted(
        p
        for p in REPO_ROOT.rglob("*.py")
        if not any(part in core_exclude for part in p.parts)
    )
    assert len(prod_py) >= 35
    for p in prod_py:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] != "deformer", f"Found deformer import in {p}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] != "deformer", f"Found deformer from-import in {p}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "import_module" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and str(arg0.value).split(".")[0] == "deformer":
                        raise AssertionError(f"Found dynamic import_module('deformer') in {p}")


def test_deformer_worker_hf_token_auth_and_gate_error(tmp_path: Path, monkeypatch) -> None:
    """Verify `_ensure_deformer_weights` sends `HF_TOKEN` bearer auth and reports gated HTTP 401/403 cleanly."""
    import io
    import urllib.error
    import urllib.request

    from cloud_worker import modal_stem_worker as msw

    seen_headers: dict[str, str] = {}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _mock_urlopen_ok(req, timeout=600):
        seen_headers.clear()
        for k, v in req.header_items():
            seen_headers[k.lower()] = v
        # Return >= 50 MB without writing huge buffer by patching getsize below
        return _FakeResp(b"fake-ckpt-bytes")

    monkeypatch.setenv("HF_TOKEN", "hf_test_tok")
    monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen_ok)
    monkeypatch.setattr(msw.os.path, "getsize", lambda _p: 60_000_000)
    out_p = msw._ensure_deformer_weights("deformer_s", str(tmp_path / "models_ok"))
    assert out_p.endswith("deformer_s.pt")
    assert seen_headers.get("authorization") == "Bearer hf_test_tok"

    def _mock_urlopen_401(_req, timeout=600):
        raise urllib.error.HTTPError(
            url="https://huggingface.co/facebook/DeFormer/resolve/main/deformer_s.pt",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen_401)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    import pytest

    with pytest.raises(RuntimeError, match=r"huggingface\.co/facebook/DeFormer"):
        msw._ensure_deformer_weights("deformer_s", str(tmp_path / "models_401"))


def test_ffprobe_metadata_and_duration_without_mutagen(tmp_path: Path, monkeypatch) -> None:
    """Verify `fetch_instruments` and `fetch_lyrics` read tags and duration cleanly via `ffprobe`."""
    song_dir = tmp_path / "songs"
    song_dir.mkdir()
    mp3_p = song_dir / "03 - Golden Hour.mp3"
    mp3_p.write_bytes(b"ID3" + b"\x00" * 64)

    monkeypatch.setattr(fi, "_find_ffprobe_exe", lambda: "mock_ffprobe")
    monkeypatch.setattr(
        fi.subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "format": {
                        "duration": "215.42",
                        "tags": {
                            "ARTIST": "Test Band",
                            "TITLE": "Golden Hour",
                            "ALBUM": "Test LP",
                            "GENRE": "Indie Rock",
                        },
                    }
                }
            ),
        ),
    )
    meta = fi.extract_local_audio_metadata("03 - Golden Hour", input_dirs=[str(song_dir)])
    assert meta["artist"] == "Test Band"
    assert meta["title"] == "Golden Hour"
    assert meta["album"] == "Test LP"
    assert meta["genre"] == "Indie Rock"

    import shutil
    import subprocess

    monkeypatch.setattr(shutil, "which", lambda exe: "mock_ffprobe" if exe == "ffprobe" else None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"format": {"duration": "215.42"}}),
        ),
    )
    dur = fl.get_unpadded_track_duration_sec({"audio_path": str(mp3_p)})
    assert dur is not None and abs(dur - 215.42) < 1e-6


def test_provenance_metadata_midi_song_ini_and_carv_compliance(tmp_path: Path) -> None:
    """Verify Track 0 MIDI provenance, idempotency, `song.ini` parity, and CARV pass across all targets."""
    bt_times = np.arange(0, 17, dtype=np.float64) * 0.5
    bt_ticks = np.arange(0, 17, dtype=np.int64) * 480

    base_score = pt.EventList(
        [
            pt.TempoEvent(0, 120.0, tk=0),
            pt.MetaEvent(0, pt.M_TIMESIG, b"\x04\x02\x18\x08", tk=0),
            pt.MetaEvent(0, pt.M_TRACKNAME, "PART GUITAR", tk=1),
            pt.NoteEvent(3840, pt.Pitch(96), 120, 96, tk=1, ch=1),
            pt.NoteEvent(4320, pt.Pitch(97), 120, 96, tk=1, ch=1),
            pt.NoteEvent(4800, pt.Pitch(98), 120, 96, tk=1, ch=1),
        ],
        duration=7680,
    )

    for tgt in ("rb3", "yarg", "clonehero"):
        packaged, summary = ps.build_drum_fills_events_and_beat(
            base_score,
            bt_times,
            bt_ticks,
            global_bpm=120.0,
            song_title="Provenance Check",
            force_instrumental=True,
            target=tgt,
        )
        prov_id = summary.get("provenance_id", "")
        assert prov_id.startswith(f"7br:{PIPELINE_VERSION}:")

        # Idempotent re-stamping must not duplicate Track 0 provenance tags
        re_stamped, prov_id_2 = ps.stamp_score_provenance(packaged, version_label=PIPELINE_VERSION, target=tgt)
        assert prov_id_2 == prov_id
        t0_tags = [
            ev
            for ev in re_stamped.stream()
            if int(getattr(ev, "tk", 0)) == 0
            and getattr(ev, "mtype", None) == pt.M_TEXT
            and str(getattr(ev, "value", "")).startswith("7br_provenance=")
        ]
        assert len(t0_tags) == 1

        mid_path = tmp_path / f"notes_{tgt}.mid"
        re_stamped.writesmf(str(mid_path))

        from_file = ps.extract_midi_provenance(str(mid_path))
        from_score = ps.extract_midi_provenance(re_stamped)
        assert from_file == from_score
        assert from_file["engine"] == "7-Bit Rocker"
        assert from_file["ver"] == PIPELINE_VERSION
        assert from_file["target"] == tgt
        assert from_file["provenance_id"] == prov_id
        assert "Second Chance Audio LLC" in from_file["copyright"]

        carv = auditor.compute_carv_scorecard(pt.readsmf(str(mid_path)), target=tgt)
        assert not carv.get("critical_issues"), f"CARV critical issues for {tgt}: {carv.get('critical_issues')}"
        assert not carv.get("events_after_end")

        out_dir = tmp_path / f"pkg_{tgt}"
        out_dir.mkdir()
        ini_p, _ = ps.write_song_ini(
            out_dir=str(out_dir),
            song_length_ms=8000,
            name="Provenance Check",
            artist="Test Artist",
            album="Test Album",
            genre="Rock",
            year="2026",
            active_tracks=summary["active_tracks"],
            chart_score=re_stamped,
            provenance_id=prov_id,
        )
        ini_txt = Path(ini_p).read_text(encoding="utf-8")
        assert f"generator = 7-Bit Rocker ({PIPELINE_VERSION})\n" in ini_txt
        assert "generator_url = https://github.com/7bitRocker/7BitRocker\n" in ini_txt
        assert f"provenance_id = {prov_id}\n" in ini_txt
