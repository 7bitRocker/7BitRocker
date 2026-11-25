"""Offline unit tests for the removable `addons/ai_song_advisor` add-on."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from addons.ai_song_advisor import advisor, backends, schema
from charting_rules_and_profiles import SongChartJob

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_7br_cli_module():
    path_7br = REPO_ROOT / "7br.py"
    spec = importlib.util.spec_from_file_location("seven_bit_rocker_cli_addon_test", str(path_7br))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_schema_sanitization_dial_clamping_and_audio_veto_rails() -> None:
    """Verify dial clamping [4, 7], low-confidence suppression, and all audio-evidence veto rails."""
    # 1. Dial clamping + unknown field stripping + neutral dial 5 omission
    res_clamp = schema.sanitize_and_veto_advice(
        {
            "metadata": {"artist": "Chuck Berry", "title": "Run, Rudolph, Run", "year": "1958 single", "extra": "drop"},
            "hints": {
                "profile": "full_band",
                "guitar_dial": 10,
                "bass_dial": 1,
                "drums_dial": 5,
                "keys_dial": "6",
                "unknown_key": 999,
            },
            "confidence": 0.90,
            "rationale": "Vintage rock n roll",
            "arrangement_notes": ["Hot guitar solo"],
        },
        stem_fp={"stem_dir_exists": False},
    )
    assert res_clamp["metadata"] == {"artist": "Chuck Berry", "title": "Run, Rudolph, Run", "year": "1958"}
    assert res_clamp["chart_hints"] == {"profile": "full_band", "guitar_dial": 7, "bass_dial": 4, "keys_dial": 6}
    assert "unknown_key" not in res_clamp["chart_hints"]

    # 2. Audio-evidence veto rails block hallucinations against separated stem RMS
    res_veto_active = schema.sanitize_and_veto_advice(
        {
            "metadata": {"artist": "Band", "title": "Track"},
            "hints": {
                "profile": "acoustic_duo",
                "preset": "acoustic_duo_merge",
                "vocals": False,
                "drums": False,
                "bass": "rhythm_split",
                "keys": False,
                "guitar": False,
            },
            "confidence": 0.85,
            "rationale": "Claims acoustic guitar-free instrumental",
            "arrangement_notes": [],
        },
        stem_fp={
            "stem_dir_exists": True,
            "vocals_rms": 0.055,
            "drums_rms": 0.032,
            "is_drumless": False,
            "bass_sub180_p95": 0.002,
            "piano_rms": 0.030,
            "is_ghost_piano": False,
            "guitar_rms": 0.050,
            "other_rms": 0.020,
        },
    )
    ch = res_veto_active["chart_hints"]
    assert "vocals" not in ch
    assert "drums" not in ch
    assert "bass" not in ch
    assert "keys" not in ch
    assert "guitar" not in ch
    assert "preset" not in ch
    assert "profile" not in ch
    assert len(res_veto_active["vetoes"]) >= 5

    # Also test veto against vocals=True on silent vocals and two_handed_boost on silent piano/other
    res_veto_quiet = schema.sanitize_and_veto_advice(
        {
            "metadata": {},
            "hints": {"vocals": True, "keys": "two_handed_boost"},
            "confidence": 0.80,
            "rationale": "Test quiet stem vetoes",
            "arrangement_notes": [],
        },
        stem_fp={
            "stem_dir_exists": True,
            "vocals_rms": 0.0005,
            "piano_rms": 0.0010,
            "other_rms": 0.0020,
        },
    )
    assert res_veto_quiet["chart_hints"] == {}
    assert len(res_veto_quiet["vetoes"]) == 2

    # 3. Low confidence clears chart_hints while retaining verified metadata
    res_low_conf = schema.sanitize_and_veto_advice(
        {
            "metadata": {"artist": "The Temptations", "title": "Rudolph"},
            "hints": {"guitar_dial": 6},
            "confidence": 0.42,
            "rationale": "Uncertain match",
            "arrangement_notes": [],
        },
        stem_fp={"stem_dir_exists": False},
        min_confidence=0.60,
    )
    assert res_low_conf["metadata"] == {"artist": "The Temptations", "title": "Rudolph"}
    assert res_low_conf["chart_hints"] == {}
    assert any("min_confidence" in v for v in res_low_conf["vetoes"])


def test_apply_and_clear_preserves_manual_hints_and_metadata(tmp_path: Path) -> None:
    """Verify AI tags never overwrite manual chart_hints.json/album_metadata.json and clear cleanly."""
    hints_path = tmp_path / "chart_hints.json"
    meta_path = tmp_path / "album_metadata.json"

    hints_path.write_text(
        json.dumps(
            {
                "_version": "v6.0.0",
                "presets": {},
                "songs": {
                    "*08 Jingle Bells*": {"vocals": False},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    meta_path.write_text(
        json.dumps(
            {
                "songs": {
                    "08 Jingle Bells": {"artist": "Manual Artist", "name": "Jingle Bells"},
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    advice_list = [
        {
            "song_id": "08 Jingle Bells",
            "backend": "gemini",
            "confidence": 0.90,
            "rationale": "Manual entry already exists",
            "metadata": {"artist": "AI Artist", "title": "AI Title", "year": "1960"},
            "chart_hints": {"guitar_dial": 6},
        },
        {
            "song_id": "*08 Jingle Bells*",
            "backend": "gemini",
            "confidence": 0.90,
            "rationale": "Should not overwrite manual pattern",
            "metadata": {},
            "chart_hints": {"vocals": True},
        },
        {
            "song_id": "02 Run, Rudolph, Run",
            "backend": "heuristic",
            "confidence": 0.78,
            "rationale": "Vintage rock n roll",
            "metadata": {"artist": "Chuck Berry", "title": "Run, Rudolph, Run", "year": "1958", "genre_ini": "Rock 'n' Roll"},
            "chart_hints": {"profile": "full_band", "guitar_dial": 6},
        },
    ]

    summary = advisor.apply_advice_to_album_files(advice_list, str(tmp_path))
    assert "02 Run, Rudolph, Run" in summary["hints_written"]
    assert "08 Jingle Bells" in summary["skipped_manual_hints"]
    assert "*08 Jingle Bells*" in summary["skipped_manual_hints"]
    assert "08 Jingle Bells" in summary["skipped_manual_metadata"]

    written_hints = json.loads(hints_path.read_text(encoding="utf-8"))["songs"]
    assert written_hints["*08 Jingle Bells*"] == {"vocals": False}
    assert written_hints["02 Run, Rudolph, Run"]["_source"] == schema.AI_SOURCE_TAG
    assert written_hints["02 Run, Rudolph, Run"]["guitar_dial"] == 6

    written_meta = json.loads(meta_path.read_text(encoding="utf-8"))["songs"]
    assert written_meta["08 Jingle Bells"] == {"artist": "Manual Artist", "name": "Jingle Bells"}
    assert written_meta["02 Run, Rudolph, Run"]["name"] == "Run, Rudolph, Run"
    assert written_meta["02 Run, Rudolph, Run"]["_source"] == schema.AI_SOURCE_TAG

    has_man, man_pats = advisor.has_manual_chart_hint("08 Jingle Bells", root_dir=str(tmp_path), input_dir=str(tmp_path))
    assert has_man is True and "*08 Jingle Bells*" in man_pats
    has_ai_only, _ = advisor.has_manual_chart_hint("02 Run, Rudolph, Run", root_dir=str(tmp_path), input_dir=str(tmp_path))
    assert has_ai_only is False

    # clear_ai_entries deletes ONLY AI-tagged records
    cleared = advisor.clear_ai_entries(str(tmp_path))
    assert cleared == {"hints_removed": 1, "metadata_removed": 1}
    assert "*08 Jingle Bells*" in json.loads(hints_path.read_text(encoding="utf-8"))["songs"]
    assert "02 Run, Rudolph, Run" not in json.loads(hints_path.read_text(encoding="utf-8"))["songs"]
    assert "08 Jingle Bells" in json.loads(meta_path.read_text(encoding="utf-8"))["songs"]
    assert "02 Run, Rudolph, Run" not in json.loads(meta_path.read_text(encoding="utf-8"))["songs"]


def test_backends_gemini_sdk_rest_openai_ollama_and_heuristic_fallback(monkeypatch, tmp_path: Path) -> None:
    """Verify Gemini SDK & REST Interactions, OpenAI, Ollama, heuristic fallback, and cache hits."""
    sample_ctx = {
        "song_id": "02 Run, Rudolph, Run",
        "artist": "Chuck Berry",
        "title": "Run, Rudolph, Run",
        "album": "Time-Life",
        "year": "1958",
        "genre": "Rock 'n' Roll",
        "local_meta": {"artist": "Chuck Berry", "title": "Run, Rudolph, Run", "genre": "Rock 'n' Roll"},
        "itunes": {"ok": True, "artist": "Chuck Berry", "title": "Run Rudolph Run", "genre": "Rock & Roll"},
        "musicbrainz": {"ok": True, "tags": ["rock and roll"], "instruments": ["electric guitar", "piano", "drums"]},
        "wikipedia": {"ok": True, "description": "1958 single by Chuck Berry", "extract": "Christmas rock and roll guitar solo."},
        "stem_fingerprint": {
            "stem_dir_exists": True,
            "guitar_rms": 0.052,
            "bass_rms": 0.0058,
            "bass_sub180_p95": 0.0018,
            "drums_rms": 0.032,
            "piano_rms": 0.0098,
            "other_rms": 0.0214,
            "vocals_rms": 0.062,
            "mix_rms": 0.145,
            "guitar_stereo_decorr": 0.02,
            "bass_gtr_gap_pct": -88.8,
            "is_acoustic_thumb_bass": False,
            "is_ghost_piano": False,
            "is_drumless": False,
            "is_dual_guitar_or_bassless_duo": True,
        },
    }

    fake_payload = {
        "metadata": {"artist": "Chuck Berry", "title": "Run, Rudolph, Run", "album": "Time-Life", "year": "1958", "genre_ini": "Rock 'n' Roll"},
        "hints": {"profile": "full_band", "guitar_dial": 6},
        "confidence": 0.91,
        "rationale": "Full band rock and roll with lead guitar solo",
        "arrangement_notes": ["Keep drums & full-band guitar intact"],
    }

    # 1. Gemini via google-genai SDK mock
    sdk_calls: list[dict[str, Any]] = []

    class _FakeInteractions:
        def create(self, **kwargs):
            sdk_calls.append(kwargs)
            return types.SimpleNamespace(output_text=json.dumps(fake_payload))

    class _FakeClient:
        def __init__(self, api_key: str):
            self.api_key = api_key
            self.interactions = _FakeInteractions()

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient  # type: ignore[attr-defined]
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem-key")

    b_gem, r_gem = backends.run_backend(sample_ctx, backend="gemini")
    assert b_gem == "gemini"
    assert r_gem["hints"]["guitar_dial"] == 6
    assert sdk_calls[0]["model"] == "gemini-4-hydrogen"
    assert sdk_calls[0]["tools"] == [{"type": "google_search"}]
    assert sdk_calls[0]["store"] is False

    # 2. Gemini via REST fallback when google-genai is unavailable
    monkeypatch.setitem(sys.modules, "google", None)
    monkeypatch.setitem(sys.modules, "google.genai", None)
    post_calls: list[dict[str, Any]] = []

    def _fake_post(url: str, headers=None, json=None, timeout=None):
        post_calls.append({"url": url, "headers": headers or {}, "json": json or {}})
        import json as _json

        class _Resp:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self_inner):
                if "interactions" in url:
                    return {"steps": [{"type": "model_output", "content": [{"text": _json.dumps(fake_payload)}]}]}
                if "chat/completions" in url:
                    return {"choices": [{"message": {"content": _json.dumps(fake_payload)}}]}
                return {"message": {"content": _json.dumps(fake_payload)}}

        return _Resp()

    monkeypatch.setattr(backends.requests, "post", _fake_post)
    b_rest, r_rest = backends.run_backend(sample_ctx, backend="gemini")
    assert b_rest == "gemini" and r_rest["confidence"] == 0.91
    assert "generativelanguage.googleapis.com/v1beta/interactions" in post_calls[-1]["url"]
    assert post_calls[-1]["headers"]["x-goog-api-key"] == "fake-gem-key"
    assert post_calls[-1]["json"]["model"] == "gemini-4-hydrogen"

    # 3. OpenAI & Ollama backends
    monkeypatch.setenv("OPENAI_API_KEY", "fake-oai-key")
    b_oai, r_oai = backends.run_backend(sample_ctx, backend="openai")
    assert b_oai == "openai" and r_oai["hints"]["profile"] == "full_band"
    assert post_calls[-1]["url"].endswith("/chat/completions")

    b_oll, r_oll = backends.run_backend(sample_ctx, backend="ollama")
    assert b_oll == "ollama" and r_oll["hints"]["profile"] == "full_band"
    assert post_calls[-1]["url"].endswith("/api/chat")

    # 4. Heuristic backend respects full-band drums (no acoustic rhythm_split)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(backends, "_probe_ollama", lambda *a, **k: False)
    b_heur, r_heur = backends.run_backend(sample_ctx, backend="auto", offline=True)
    assert b_heur == "heuristic"
    assert r_heur["hints"].get("bass") != "rhythm_split"
    assert r_heur["hints"].get("profile") == "full_band"
    assert r_heur["hints"].get("guitar_dial") == 6

    # 5. Disk cache hit on repeat advise_song calls
    cache_file = tmp_path / "adv_cache.json"
    monkeypatch.setattr(advisor, "gather_song_context", lambda *a, **k: sample_ctx)
    call_count = {"n": 0}

    def _counting_backend(*a, **k):
        call_count["n"] += 1
        return "heuristic", fake_payload

    monkeypatch.setattr(advisor, "run_backend", _counting_backend)
    first = advisor.advise_song("02 Run, Rudolph, Run", cache_path=str(cache_file))
    second = advisor.advise_song("02 Run, Rudolph, Run", cache_path=str(cache_file))
    assert call_count["n"] == 1
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["chart_hints"]["guitar_dial"] == 6


def test_apply_advice_to_job_respects_cli_overrides_and_manual_hints() -> None:
    """Verify explicit CLI flags and manual chart_hints always beat AI Song Advisor suggestions."""
    base_job = SongChartJob(
        song_path="test_song",
        song_id="test_song",
        profile="auto",
        explicit_dials={"GUITAR": 8},
    )
    adv = {
        "chart_hints": {
            "profile": "guitar_band_no_keys",
            "keys": False,
            "vocals": False,
            "orchestral_drums": True,
            "guitar_dial": 6,
            "bass_dial": 7,
        }
    }

    # Explicit CLI `profile` & `GUITAR` dial protected; `keys`, `vocals`, `orchestral_drums`, `bass_dial` apply
    updated, applied = advisor.apply_advice_to_job(
        base_job,
        adv,
        explicit_cli_flags={"profile"},
        has_manual_hint=False,
    )
    assert updated.profile == "auto"
    assert updated.dials["GUITAR"] == 8 and updated.explicit_dials["GUITAR"] == 8
    assert updated.dials["BASS"] == 7 and updated.explicit_dials["BASS"] == 7
    assert updated.keys == "disabled"
    assert updated.vocals is False
    assert updated.orchestral_drums is True
    assert "bass_dial=7" in applied and "profile=guitar_band_no_keys" not in applied

    # When manual chart_hints.json rule exists, nothing is applied
    unchanged, none_applied = advisor.apply_advice_to_job(
        base_job,
        adv,
        explicit_cli_flags=set(),
        has_manual_hint=True,
    )
    assert none_applied == []
    assert unchanged.profile == "auto" and unchanged.vocals == "auto"


def test_7br_graceful_behavior_when_addon_removed(monkeypatch, capsys) -> None:
    """Verify `7br.py` degrades cleanly when `addons/ai_song_advisor` is missing/removed."""
    cli = _load_7br_cli_module()
    parser = cli.build_parser()

    ns_adv = parser.parse_args(["advise", "02 Run, Rudolph, Run", "--backend", "heuristic"])
    assert ns_adv.subcommand == "advise" and ns_adv.song == "02 Run, Rudolph, Run"

    ns_chart = parser.parse_args(["chart", "02 Run, Rudolph, Run", "--ai-advise", "--ai-backend", "heuristic"])
    assert ns_chart.ai_advise is True and ns_chart.ai_backend == "heuristic"

    monkeypatch.setattr(cli, "_load_ai_song_advisor", lambda: None)
    rc = cli.cmd_advise(ns_adv)
    err = capsys.readouterr().err
    assert rc == 1
    assert "not installed" in err.lower()
