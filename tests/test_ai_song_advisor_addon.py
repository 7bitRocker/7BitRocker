"""Offline unit tests for the removable `addons/ai_song_advisor` add-on."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from addons.ai_song_advisor import advisor, backends, cli as advisor_cli, schema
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
    monkeypatch.setattr(backends, "DEFAULT_DOTENV_PATH", str(tmp_path / "nonexistent.env"))
    monkeypatch.delenv("GEMINI_ADVISOR_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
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

    # 4. Heuristic backend respects full-band drums & sets guitar_voice without forcing guitar_dial
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(backends, "_probe_ollama", lambda *a, **k: False)
    b_heur, r_heur = backends.run_backend(sample_ctx, backend="auto", offline=True)
    assert b_heur == "heuristic"
    assert r_heur["hints"].get("bass") != "rhythm_split"
    assert r_heur["hints"].get("profile") == "full_band"
    assert r_heur["hints"].get("guitar_voice") == "lead_priority"
    assert "guitar_dial" not in r_heur["hints"]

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
    """Verify explicit CLI flags, manual chart_hints, and `allow_ai_dials=False` AutoDial protection."""
    base_job = SongChartJob(
        song_path="test_song",
        song_id="test_song",
        profile="auto",
        explicit_dials={"GUITAR": 8},
    )
    adv = {
        "chart_hints": {
            "profile": "guitar_band_no_keys",
            "genre": "classic_rock",
            "guitar_voice": "lead_priority",
            "keys": False,
            "vocals": False,
            "orchestral_drums": True,
            "guitar_dial": 6,
            "bass_dial": 7,
        }
    }

    # Default allow_ai_dials=False keeps AutoDial intact (no AI dial overrides) while applying genre & guitar_voice
    updated_safe, applied_safe = advisor.apply_advice_to_job(
        base_job,
        adv,
        explicit_cli_flags={"profile"},
        has_manual_hint=False,
    )
    assert updated_safe.profile == "auto"
    assert updated_safe.genre == "classic_rock"
    assert updated_safe.guitar_voice == "lead_priority"
    assert updated_safe.dials["GUITAR"] == 8
    assert "BASS" not in updated_safe.explicit_dials
    assert updated_safe.dials["BASS"] == 5
    assert updated_safe.keys == "disabled"
    assert updated_safe.vocals is False
    assert updated_safe.orchestral_drums is True
    assert "bass_dial=7" not in applied_safe and "genre=classic_rock" in applied_safe and "guitar_voice=lead_priority" in applied_safe

    # Opt-in allow_ai_dials=True permits non-conflicting AI dial overrides
    updated, applied = advisor.apply_advice_to_job(
        base_job,
        adv,
        explicit_cli_flags={"profile"},
        has_manual_hint=False,
        allow_ai_dials=True,
    )
    assert updated.dials["GUITAR"] == 8 and updated.explicit_dials["GUITAR"] == 8
    assert updated.dials["BASS"] == 7 and updated.explicit_dials["BASS"] == 7
    assert "bass_dial=7" in applied and "profile=guitar_band_no_keys" not in applied

    # When manual chart_hints.json rule exists, nothing is applied
    unchanged, none_applied = advisor.apply_advice_to_job(
        base_job,
        adv,
        explicit_cli_flags=set(),
        has_manual_hint=True,
    )
    assert none_applied == []
    assert unchanged.profile == "auto" and unchanged.vocals == "auto" and unchanged.genre == "auto"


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


def test_discover_targets_prefers_exact_track_id_over_fuzzy_queue_match(monkeypatch, tmp_path: Path) -> None:
    """Verify `18 Sleigh Ride` resolves exact stem ID instead of fuzzy-matching `05 Sleigh Ride` in queue."""
    import autocharter as ac
    import fetch_instruments as fi

    queue_dir = tmp_path / "queue"
    bench_dir = tmp_path / "bench"
    test_dir = tmp_path / "test_songs"
    stems_dir = tmp_path / "stems"
    queue_dir.mkdir()
    bench_dir.mkdir()
    test_dir.mkdir()
    stems_dir.mkdir()

    (queue_dir / "05 Sleigh Ride.mp3").write_bytes(b"ID3")
    exact_stem = stems_dir / "18 Sleigh Ride"
    exact_stem.mkdir()
    (exact_stem / "guitar.wav").write_bytes(b"RIFF")

    monkeypatch.setattr(ac, "BENCHMARK_SONGS_DIR", str(bench_dir))
    monkeypatch.setattr(ac, "DEFAULT_CHART_QUEUE_DIR", str(queue_dir))
    monkeypatch.setattr(ac, "TEST_SONGS_DIR", str(test_dir))
    monkeypatch.setattr(fi, "DEFAULT_STEMS_ROOT", str(stems_dir))

    hits = advisor_cli._discover_targets("18 Sleigh Ride", "")
    assert len(hits) == 1
    assert hits[0]["id"] == "18 Sleigh Ride"
    assert Path(hits[0]["stem_dir"]) == exact_stem

    # Normalized `stem_dir` (`guitar.wav`) must take precedence over unnormalized Colab `raw_stems_dir`
    colab_dir = tmp_path / "colab_raw"
    colab_dir.mkdir()
    (colab_dir / "04_Guitar.wav").write_bytes(b"RIFF")
    resolved = advisor_cli._resolve_normalized_stem_dir({"stem_dir": str(exact_stem), "raw_stems_dir": str(colab_dir)})
    assert Path(resolved) == exact_stem


def test_heuristic_advice_vintage_rock_and_surf_instrumental() -> None:
    """Verify heuristic backend emits tailored hints for `02 Run, Rudolph, Run` and `18 Sleigh Ride`."""
    rudolph_ctx = {
        "song_id": "02 Run, Rudolph, Run",
        "artist": "Chuck Berry",
        "title": "Run, Rudolph, Run",
        "album": "The Rock 'n' Roll Era: Jingle Bell Rock",
        "year": "1958",
        "genre": "Rock & Roll / Holiday",
        "local_meta": {"artist": "Chuck Berry", "title": "Run, Rudolph, Run", "genre": "Rock & Roll / Holiday"},
        "itunes": {"ok": False},
        "musicbrainz": {"ok": False},
        "wikipedia": {"ok": False},
        "stem_fingerprint": {
            "stem_dir_exists": True,
            "guitar_rms": 0.052,
            "bass_rms": 0.006,
            "bass_sub180_p95": 0.0018,
            "drums_rms": 0.032,
            "piano_rms": 0.0098,
            "other_rms": 0.0214,
            "vocals_rms": 0.062,
            "is_drumless": False,
        },
    }
    _, rudolph_raw = backends.run_backend(rudolph_ctx, backend="heuristic")
    assert rudolph_raw["hints"].get("profile") == "full_band"
    assert rudolph_raw["hints"].get("genre") == "classic_rock"
    assert rudolph_raw["hints"].get("guitar_voice") == "lead_priority"
    assert "guitar_dial" not in rudolph_raw["hints"]

    sleigh_ctx = {
        "song_id": "18 Sleigh Ride",
        "artist": "The Ventures",
        "title": "Sleigh Ride",
        "album": "The Rock 'n' Roll Era: Jingle Bell Rock",
        "year": "1965",
        "genre": "Surf Rock / Instrumental",
        "local_meta": {"artist": "The Ventures", "title": "Sleigh Ride", "genre": "Surf Rock / Instrumental"},
        "itunes": {"ok": False},
        "musicbrainz": {"ok": False},
        "wikipedia": {"ok": False},
        "stem_fingerprint": {
            "stem_dir_exists": True,
            "guitar_rms": 0.0655,
            "bass_rms": 0.0147,
            "bass_sub180_p95": 0.0022,
            "drums_rms": 0.0320,
            "piano_rms": 0.0045,
            "other_rms": 0.0064,
            "vocals_rms": 0.0001,
            "is_drumless": False,
        },
    }
    _, sleigh_raw = backends.run_backend(sleigh_ctx, backend="heuristic")
    assert sleigh_raw["hints"].get("vocals") is False
    assert sleigh_raw["hints"].get("profile") == "full_band"
    assert sleigh_raw["hints"].get("genre") == "classic_rock"
    assert sleigh_raw["hints"].get("guitar_voice") == "lead_priority"
    assert "guitar_dial" not in sleigh_raw["hints"]

    motown_ctx = {
        "song_id": "04 Go Tell It on the Mountain",
        "artist": "Smokey Robinson & The Miracles",
        "title": "Go Tell It on the Mountain",
        "year": "1970",
        "genre": "Motown / Soul",
        "itunes": {"ok": False},
        "musicbrainz": {"ok": False},
        "wikipedia": {"ok": False},
        "stem_fingerprint": {
            "stem_dir_exists": True,
            "guitar_rms": 0.0191,
            "bass_rms": 0.0594,
            "bass_sub180_p95": 0.0420,
            "drums_rms": 0.0392,
            "piano_rms": 0.0119,
            "other_rms": 0.0260,
            "vocals_rms": 0.0897,
            "is_drumless": False,
        },
    }
    _, motown_raw = backends.run_backend(motown_ctx, backend="heuristic")
    assert motown_raw["hints"].get("profile") == "full_band"
    assert motown_raw["hints"].get("guitar_voice") == "rhythm_pocket"
    assert "guitar_dial" not in motown_raw["hints"]


def test_gemini_dotenv_neon_thinking_and_free_tier_fallback(monkeypatch, tmp_path: Path) -> None:
    """Verify `.env` config loading, `gemini-4-neon` + `thinking_level`, and free-tier `google_search` fallback."""
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "# Local API config\n"
        'GEMINI_API_KEY="dotenv-test-key"\n'
        "GEMINI_ADVISOR_MODEL=gemini-4-neon\n"
        "GEMINI_THINKING_LEVEL=medium\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(backends, "DEFAULT_DOTENV_PATH", str(dotenv_file))
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_ADVISOR_MODEL", "GEMINI_THINKING_LEVEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(sys.modules, "google", None)
    monkeypatch.setitem(sys.modules, "google.genai", None)

    calls: list[dict[str, Any]] = []
    fake_payload = {
        "metadata": {"artist": "The Ventures", "title": "Sleigh Ride", "album": "JBR", "year": "1965", "genre_ini": "Surf Rock"},
        "hints": {"profile": "classic_rock", "vocals": False, "guitar_dial": 6},
        "confidence": 0.89,
        "rationale": "Dual-guitar surf instrumental",
        "arrangement_notes": ["Spotlight Left channel lead"],
    }

    def _fake_post(url: str, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers or {}, "json": json or {}})
        import json as _json

        class _ErrResp:
            status_code = 403

            def raise_for_status(self):
                raise RuntimeError("403 google_search unavailable on free tier")

        class _OkResp:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"steps": [{"type": "model_output", "content": [{"text": _json.dumps(fake_payload)}]}]}

        if len(calls) == 1:
            return _ErrResp()
        return _OkResp()

    monkeypatch.setattr(backends.requests, "post", _fake_post)
    sample_ctx = {
        "song_id": "18 Sleigh Ride",
        "artist": "The Ventures",
        "title": "Sleigh Ride",
        "album": "The Rock 'n' Roll Era: Jingle Bell Rock",
        "year": "1965",
        "genre": "Surf Rock / Instrumental",
        "stem_fingerprint": {"stem_dir_exists": True, "guitar_rms": 0.0655, "vocals_rms": 0.0001},
    }

    used_backend, res = backends.run_backend(sample_ctx, backend="auto")
    assert used_backend == "gemini"
    assert len(calls) == 2
    assert calls[0]["headers"]["x-goog-api-key"] == "dotenv-test-key"
    assert calls[0]["json"]["model"] == "gemini-4-neon"
    assert calls[0]["json"]["generation_config"] == {"thinking_level": "medium"}
    assert calls[0]["json"]["tools"] == [{"type": "google_search"}]
    assert "tools" not in calls[1]["json"]
    assert res["hints"]["guitar_dial"] == 6
    assert any("free-tier fallback" in note for note in res.get("arrangement_notes", []))


def test_version_suffix_creates_separate_song_folder_and_ini_title(tmp_path: Path) -> None:
    """Verify `--version-suffix` isolates output folders and updates `song.ini` + `7br.py` CLI parsing."""
    import autocharter as ac
    import package_song as ps
    from charting_rules_and_profiles import PIPELINE_VERSION

    assert ac._resolve_effective_version_label("") == PIPELINE_VERSION
    assert ac._resolve_effective_version_label("none") == PIPELINE_VERSION
    assert ac._resolve_effective_version_label("ai") == f"{PIPELINE_VERSION}-ai"
    assert ac._resolve_effective_version_label(" ai-neon ") == f"{PIPELINE_VERSION}-ai-neon"

    base_dir = tmp_path / "18 Sleigh Ride (v6.0.0)"
    ai_dir = tmp_path / "18 Sleigh Ride (v6.0.0-ai)"
    base_dir.mkdir()
    ai_dir.mkdir()

    ps.write_song_ini(
        out_dir=str(base_dir),
        song_length_ms=145000,
        name="Sleigh Ride",
        artist="The Ventures",
        album="Jingle Bell Rock",
        genre="Surf Rock",
        year="1965",
        timestamp="2026-11-25 12:00",
        tag="classic_rock",
    )
    ps.write_song_ini(
        out_dir=str(ai_dir),
        song_length_ms=145000,
        name="Sleigh Ride",
        artist="The Ventures",
        album="Jingle Bell Rock",
        genre="Surf Rock",
        year="1965",
        timestamp="2026-11-25 12:00",
        tag="classic_rock",
        version_label="v6.0.0-ai",
    )
    base_ini = (base_dir / "song.ini").read_text(encoding="utf-8")
    ai_ini = (ai_dir / "song.ini").read_text(encoding="utf-8")
    assert f"name = {ps.format_song_ini_title('Sleigh Ride', PIPELINE_VERSION)}" in base_ini
    assert "name = V6.0-ai Sleigh Ride" in ai_ini
    assert "charter = AutoCharter (v6.0.0-ai | classic_rock | 2026-11-25 12:00)" in ai_ini

    job = SongChartJob(song_id="18 Sleigh Ride", version_suffix="ai-neon")
    assert job.to_dict()["version_suffix"] == "ai-neon"
    assert SongChartJob.from_chart_hints("18 Sleigh Ride", job.to_dict()).version_suffix == "ai-neon"

    cli = _load_7br_cli_module()
    parser = cli.build_parser()
    ns = parser.parse_args(
        [
            "chart",
            "18 Sleigh Ride",
            "--input-dir",
            str(tmp_path),
            "--ai-advise",
            "--ai-model",
            "gemini-4-neon",
            "--ai-thinking",
            "medium",
            "--version-suffix",
            "ai-neon",
        ]
    )
    assert ns.input_dir == str(tmp_path)
    assert ns.ai_advise is True
    assert ns.ai_model == "gemini-4-neon"
    assert ns.ai_thinking == "medium"
    assert ns.version_suffix == "ai-neon"


def test_smart_auto_router_selection_escalation_and_free_tier_fallback(monkeypatch, tmp_path: Path) -> None:
    """Verify `--model auto` routes clean tracks to Hydrogen, complex tracks to Neon, and escalates/falls back cleanly."""
    monkeypatch.setattr(backends, "DEFAULT_DOTENV_PATH", str(tmp_path / "nonexistent.env"))
    monkeypatch.delenv("GEMINI_ADVISOR_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    clean_ctx = {
        "song_id": "06 - Campus",
        "artist": "Vampire Weekend",
        "title": "Campus",
        "genre": "Indie Rock",
        "itunes": {"ok": True, "genre": "Indie Rock"},
        "musicbrainz": {"ok": True, "tags": ["indie rock"]},
        "wikipedia": {"ok": False},
        "stem_fingerprint": {
            "stem_dir_exists": True,
            "guitar_rms": 0.0798,
            "bass_rms": 0.1670,
            "bass_sub180_p95": 0.2582,
            "drums_rms": 0.1372,
            "piano_rms": 0.0050,
            "other_rms": 0.0308,
            "vocals_rms": 0.0971,
            "guitar_stereo_decorr": 0.700,
            "guitar_side_mid_ratio": 0.735,
            "is_ghost_piano": True,
            "is_drumless": False,
            "is_dual_guitar_or_bassless_duo": False,
            "is_acoustic_thumb_bass": False,
        },
    }
    rudolph_ctx = {
        "song_id": "02 Run, Rudolph, Run",
        "artist": "Chuck Berry",
        "title": "Run, Rudolph, Run",
        "year": "1958",
        "genre": "Rock & Roll",
        "itunes": {"ok": True},
        "stem_fingerprint": {
            "stem_dir_exists": True,
            "guitar_rms": 0.0520,
            "bass_rms": 0.0059,
            "bass_sub180_p95": 0.00474,
            "drums_rms": 0.0330,
            "piano_rms": 0.0099,
            "other_rms": 0.0216,
            "vocals_rms": 0.0637,
            "guitar_stereo_decorr": 0.000,
            "guitar_side_mid_ratio": 0.013,
            "is_ghost_piano": False,
            "is_drumless": False,
        },
    }
    sleigh_ctx = {
        "song_id": "18 Sleigh Ride",
        "artist": "The Ventures",
        "title": "Sleigh Ride",
        "year": "1965",
        "genre": "Surf Rock / Instrumental",
        "itunes": {"ok": True},
        "stem_fingerprint": {
            "stem_dir_exists": True,
            "guitar_rms": 0.0671,
            "bass_rms": 0.0147,
            "bass_sub180_p95": 0.0301,
            "drums_rms": 0.0323,
            "piano_rms": 0.0000,
            "other_rms": 0.0000,
            "vocals_rms": 0.0001,
            "guitar_stereo_decorr": 0.296,
            "guitar_side_mid_ratio": 0.422,
            "is_ghost_piano": False,
            "is_drumless": False,
        },
    }

    m_clean, t_clean, _ = backends.select_gemini_model_for_song(clean_ctx, requested_model="auto")
    assert m_clean == "gemini-4-hydrogen" and t_clean == "low"

    m_rud, t_rud, r_rud = backends.select_gemini_model_for_song(rudolph_ctx, requested_model="auto")
    assert m_rud == "gemini-4-neon" and t_rud == "medium"
    assert any("vintage/thin-bass" in r for r in r_rud)

    m_sl, t_sl, r_sl = backends.select_gemini_model_for_song(sleigh_ctx, requested_model="auto")
    assert m_sl == "gemini-4-neon" and t_sl == "medium"
    assert any("dual-guitar" in r for r in r_sl)

    # Mock REST transport for escalation (Hydrogen conf=0.62 -> Neon) & fallback (Neon 403 -> Hydrogen)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-router-key")
    monkeypatch.setitem(sys.modules, "google", None)
    monkeypatch.setitem(sys.modules, "google.genai", None)
    calls: list[dict[str, Any]] = []

    def _mock_post(url: str, headers=None, json=None, timeout=None):
        calls.append({"url": url, "json": json or {}})
        import json as _json

        req_model = (json or {}).get("model", "")
        scenario = monkeypatch._scenario_mode  # type: ignore[attr-defined]

        class _Ok:
            status_code = 200

            def __init__(self, payload: dict[str, Any]) -> None:
                self._payload = payload

            def raise_for_status(self):
                return None

            def json(self):
                return {"steps": [{"type": "model_output", "content": [{"text": _json.dumps(self._payload)}]}]}

        class _Err:
            status_code = 403

            def raise_for_status(self):
                raise RuntimeError("403 Forbidden: neon unavailable on free tier")

        if scenario == "escalate":
            if req_model == "gemini-4-hydrogen":
                return _Ok(
                    {
                        "metadata": {"artist": "Vampire Weekend", "title": "Campus", "album": "VW", "year": "2008", "genre_ini": "Indie Rock"},
                        "hints": {},
                        "confidence": 0.62,
                        "rationale": "Uncertain indie mix",
                        "arrangement_notes": [],
                    }
                )
            return _Ok(
                {
                    "metadata": {"artist": "Vampire Weekend", "title": "Campus", "album": "VW", "year": "2008", "genre_ini": "Indie Rock"},
                    "hints": {"profile": "indie_rock"},
                    "confidence": 0.90,
                    "rationale": "Confirmed indie rock arrangement",
                    "arrangement_notes": [],
                }
            )

        # Scenario "fallback": Neon rejected on free tier (both with & without search), Hydrogen succeeds
        if req_model == "gemini-4-neon":
            return _Err()
        return _Ok(
            {
                "metadata": {"artist": "Chuck Berry", "title": "Run, Rudolph, Run", "album": "Chess", "year": "1958", "genre_ini": "Rock & Roll"},
                "hints": {"keys": False},
                "confidence": 0.85,
                "rationale": "Mono 1958 rock & roll",
                "arrangement_notes": [],
            }
        )

    monkeypatch.setattr(backends.requests, "post", _mock_post)

    monkeypatch._scenario_mode = "escalate"  # type: ignore[attr-defined]
    b1, res1 = backends.run_backend(clean_ctx, backend="gemini", model="auto")
    assert b1 == "gemini"
    assert calls[0]["json"]["model"] == "gemini-4-hydrogen"
    assert calls[0]["json"]["generation_config"] == {"thinking_level": "low"}
    assert calls[1]["json"]["model"] == "gemini-4-neon"
    assert res1["_resolved_model"] == "gemini-4-neon"
    assert "escalated->neon" in res1["_routing_reasons"]

    calls.clear()
    monkeypatch._scenario_mode = "fallback"  # type: ignore[attr-defined]
    b2, res2 = backends.run_backend(rudolph_ctx, backend="gemini", model="auto")
    assert b2 == "gemini"
    assert [c["json"]["model"] for c in calls[:2]] == ["gemini-4-neon", "gemini-4-neon"]
    assert calls[-1]["json"]["model"] == "gemini-4-hydrogen"
    assert res2["_resolved_model"] == "gemini-4-hydrogen"
    assert "fallback->hydrogen" in res2["_routing_reasons"]
    assert any("fell back to gemini-4-hydrogen" in n for n in res2["arrangement_notes"])


def test_schema_clears_explicit_standard_bass_on_thin_mono_stem() -> None:
    """Verify `bass='standard'` is cleared on thin mono bass stems while kept on normal bass stems."""
    thin_out = schema.sanitize_and_veto_advice(
        {
            "metadata": {"artist": "Chuck Berry", "title": "Run, Rudolph, Run"},
            "hints": {"profile": "full_band", "bass": "standard", "keys": False},
            "confidence": 0.90,
            "rationale": "Thin mono upright bass",
            "arrangement_notes": [],
        },
        stem_fp={"stem_dir_exists": True, "bass_rms": 0.0059, "bass_sub180_p95": 0.00474, "piano_rms": 0.0099},
    )
    assert "bass" not in thin_out["chart_hints"]
    assert thin_out["chart_hints"]["keys"] is False
    assert any("bass='standard'" in v for v in thin_out["vetoes"])

    normal_out = schema.sanitize_and_veto_advice(
        {
            "metadata": {"artist": "Band", "title": "Track"},
            "hints": {"bass": "standard", "keys": False},
            "confidence": 0.90,
            "rationale": "Normal active bass",
            "arrangement_notes": [],
        },
        stem_fp={"stem_dir_exists": True, "bass_rms": 0.045, "bass_sub180_p95": 0.030, "piano_rms": 0.004},
    )
    assert normal_out["chart_hints"]["bass"] == "standard"

    # Sparse cameo piano allows keys=False even above 0.022 RMS, while accidental guitar_merge_other is vetoed
    cameo_out = schema.sanitize_and_veto_advice(
        {
            "metadata": {"artist": "Rock Band", "title": "Cameo Keys"},
            "hints": {"profile": "classic_rock", "keys": False, "guitar_merge_other": True},
            "confidence": 0.90,
            "rationale": "Sparse piano cameo with active horns/other",
            "arrangement_notes": [],
        },
        stem_fp={
            "stem_dir_exists": True,
            "piano_rms": 0.025,
            "other_rms": 0.022,
            "is_ghost_piano": False,
            "transkun_piano_notes": 42,
        },
    )
    assert "profile" not in cameo_out["chart_hints"]
    assert cameo_out["chart_hints"].get("genre") == "classic_rock"
    assert cameo_out["chart_hints"].get("keys") is False
    assert "guitar_merge_other" not in cameo_out["chart_hints"]
    assert any("guitar_merge_other" in v for v in cameo_out["vetoes"])
