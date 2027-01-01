"""
Stage 3 -- Cross-Stem Orchestrator & Backward-Compatible Facade (v5.4.4).

Coordinates:
  - Pre-flight stem routing, `chart_hints.json` profiles, and zero-config ratio detection
  - Pre-song multi-stem activity, genre, ghost-piano, acoustic-bleed, and AI-mode analysis
  - `guitar_charter.py` (`PART GUITAR` pure-DSP CQT transcription & RB3 dyad 5-lane compiler)
  - `bass_charter.py` (`PART BASS` `< 200 Hz` phase-locked transcription, dual-guitar split & Expert 2-note sustain chords)
  - `tempo_and_drums.py` (`Track 0` conductor & `PART DRUMS`)
  - `keys_and_synths.py` (`PART KEYS` split-hand piano & `other.wav` synth-lead recovery)

Re-exports all public and unit-tested symbols from `guitar_charter` and `bass_charter`
with strictly acyclic imports.
"""

import os
import sys
import time
import json
import fnmatch
import argparse
import numpy as np
import soundfile as _sf
if not hasattr(_sf, "SoundFileRuntimeError"):
    _sf.SoundFileRuntimeError = getattr(_sf, "LibsndfileError", RuntimeError)  # type: ignore[attr-defined]
import librosa
from pytakt import NoteEvent, EventList

from charting_rules_and_profiles import (
    DEFAULT_INSTRUMENT_DIAL,
    DEFAULT_OUTPUT_TARGET,
    DIFFICULTY_REDUCTION_PROFILES,
    EXPERT_CHARTING_RULES,
    HARD_MIN_FIRST_GEM_SEC,
    OUTPUT_TARGET_PROFILES,
    PIPELINE_VERSION,
    SongChartJob,
    VALID_GENRES,
    VALID_GUITAR_VOICES,
    VALID_OUTPUT_TARGETS,
    clamp_instrument_dial,
    has_benchmark_prefix,
    normalize_genre,
    normalize_guitar_voice,
    normalize_output_target,
    resolve_instrument_dial_params,
)
from human_feel_coach import (
    _fast_stem_window_rms,
    calibrate_instrument_dial_closed_loop,
    compute_bar_synchronous_chroma,
    song_audio_cache_scope,
)
from tempo_and_drums import (
    DEFAULT_STEM_DIR,
    DEFAULT_MIX_WAV,
    DEFAULT_GRID_NPZ,
    DEFAULT_TITLE,
    DRUM_ENGINE_VERSION,
    build_dynamic_conductor,
    build_drums_2x_track,
    compute_sliding_window_rms_p95,
    detect_multiband_drums,
    extract_other_percussive_foldin,
    load_beat_grid_meter,
    load_cached_drums_from_npz,
    make_track0_tick_to_bpm_fn,
    save_drums_to_grid_npz,
)
from guitar_charter import (
    DEFAULT_OUTPUT_MID,
    CQT_SR,
    DRUMS_SR,
    HOP_LENGTH,
    BINS_PER_OCTAVE,
    TICKS_PER_BEAT,
    TICKS_PER_MEASURE,
    SECTION_WINDOW_TICKS,
    GRID_24TH,
    GRID_16TH,
    GRID_12TH,
    GRID_8TH,
    GRID_4TH,
    GRID_HALF,
    TAP_GATE_TICKS,
    FIRST_GEM_MIN_SEC,
    NOTE_VELOCITY,
    FREEFORM_LANE_VELOCITY,
    EXPERT_PITCHES,
    PITCH_FORCE_HOPO,
    PITCH_SOLO,
    PITCH_OVERDRIVE,
    PITCH_TRILL_LANE,
    generate_fretboard_anim_and_handmaps,
    generate_5lane_trill_and_tremolo_lanes,
    generate_5lane_solo_markers,
    bandpass_filter,
    highpass_filter,
    get_tempo_sustain_params,
    sanitize_guitar_chord_lanes,
    apply_discrete_pitch_bend_leading_16ths,
    enforce_chord_alignment_and_zero_overlaps,
    harmonic_sieve,
    measure_rms_attack_and_release,
    clamp_guitar_frequency_window,
    prune_simultaneous_harmonic_ghosts,
    prune_decay_tail_harmonic_ghosts,
    mask_vocal_guitar_bleed,
    enforce_polyphony_and_min_duration,
    run_guitar_cqt_hygiene,
    evaluate_palm_mute_flag,
    select_rb3_chord_shape,
    resolve_isolated_16th_pairs,
    apply_magnetic_grid_gravity,
    auto_calibrate_onsets,
    route_lead_dominance,
    synthesize_ai_rhythm_pocket,
    enforce_riff_consistency,
    detect_and_tag_trill_sequences,
    detect_cqt_pitch_trills,
    compute_macro_bar_rms as _compute_macro_bar_rms,
    detect_macro_crescendo_arc,
    apply_macro_crescendo_subdivision,
    compute_piano_cross_bleed_dominance_mask,
    rescue_windowed_other_guitar_and_strums,
    build_stereo_spotlight_guitar_signal,
    detect_dual_guitar_presence,
    resolve_deformer_guitar_pair_mode,
    build_deformer_smart_guitar_handoff_wav,
    has_raw_deformer_granular_stems,
    evaluate_rhythm_guitar_divergence,
    extract_guitar_cqt_notes,
    extract_ai_guitar_pocket_anchors,
    build_guitar_5lane_track,
)
from bass_charter import (
    lowpass_sub200_filter,
    align_bass_onsets_to_sub200_rising_edge,
    compute_dual_band_bass_envelopes,
    should_merge_bass_same_pitch_sustain,
    detect_legato_bass_pitch_shifts,
    suppress_bass_kick_and_guitar_bleed,
    apply_bass_pocket_and_crescendo_subdivision,
    collapse_bass_16th_flurries,
    route_bass_secondary_guitar,
    recover_low_synth_bass_notes,
    recover_misrouted_bass_from_guitar,
    integrate_long_drought_bass_companion,
    select_bass_2note_chord_shape,
    enrich_bass_long_sustain_chords,
    extract_dual_guitar_rhythm_split,
    extract_full_band_low_register_bass,
    extract_bass_f0_notes,
    sanitize_bass_open_notes_and_hopos,
    build_bass_5lane_track,
)


GENRE_PRESETS = {
    "indie_rock": {
        "label": "Indie Rock / Pop Rock (e.g., Campus)",
        "guitar_delta": 0.165,
        "guitar_wait": 3,
        "banjo_mode": False,
        "lead_blend_piano": True,
        "bass_delta": 0.10,
        "bass_wait": 3,
        "medium_mode": "quarter",
        "force_include_keys": False,
    },
    "folk_banjo": {
        "label": "Folk / Acoustic / Banjo (e.g., Agape)",
        "guitar_delta": 0.165,
        "guitar_wait": 3,
        "banjo_mode": True,
        "lead_blend_piano": False,
        "bass_delta": 0.12,
        "bass_wait": 4,
        "medium_mode": "folk_balanced",
        "force_include_keys": False,
    },
    "classic_rock": {
        "label": "Classic / Alt Rock",
        "guitar_delta": 0.13,
        "guitar_wait": 3,
        "banjo_mode": False,
        "lead_blend_piano": False,
        "bass_delta": 0.065,
        "bass_wait": 3,
        "medium_mode": "quarter",
        "force_include_keys": False,
    },
    "keys_indie": {
        "label": "Keys / Synth-Driven Indie",
        "guitar_delta": 0.14,
        "guitar_wait": 3,
        "banjo_mode": False,
        "lead_blend_piano": True,
        "bass_delta": 0.065,
        "bass_wait": 3,
        "medium_mode": "quarter",
        "force_include_keys": True,
    },
}


CHART_PROFILES: dict[str, dict] = {
    "full_band": {},
    "acoustic_duo": {
        "drums": False,
        "guitar": True,
        "bass": "rhythm_split",
        "keys": False,
        "guitar_merge_other": True,
    },
    "piano_ballad": {
        "drums": False,
        "guitar": False,
        "keys": "two_handed_boost",
        "lyrics_guard": "strict_audio_align",
    },
    "guitar_band_no_keys": {
        "guitar": True,
        "keys": False,
        "guitar_merge_other": True,
    },
    "synth_heavy": {
        "keys": "synth_lead",
        "synth_to_guitar": True,
    },
    "two_handed_keys": {
        "keys": "two_handed_boost",
    },
}

SUPPORTED_CHART_PROFILES = tuple(CHART_PROFILES.keys())


def load_chart_hints(
    root_dir: str | None = None,
    input_dir: str | None = None,
    extra_hints_path: str | None = None,
) -> dict[str, dict]:
    """
    Upgrade 1.1 (`chart_hints.json` Loader):
      Automatically loads `C:\\AutoCharter\\chart_hints.json` (`root_dir`) and merges any
      local `chart_hints.json` found inside `input_dir` (plus optional `extra_hints_path`).
    """
    base_root = root_dir or os.path.dirname(os.path.abspath(__file__))
    candidate_paths: list[str] = []
    root_hints = os.path.join(base_root, "chart_hints.json")
    if os.path.isfile(root_hints):
        candidate_paths.append(os.path.abspath(root_hints))
    if input_dir and os.path.isdir(input_dir):
        local_hints = os.path.join(input_dir, "chart_hints.json")
        if os.path.isfile(local_hints) and os.path.abspath(local_hints) not in candidate_paths:
            candidate_paths.append(os.path.abspath(local_hints))
    if extra_hints_path and os.path.isfile(extra_hints_path):
        abs_extra = os.path.abspath(extra_hints_path)
        if abs_extra not in candidate_paths:
            candidate_paths.append(abs_extra)

    loaded_objs: list[dict] = []
    presets_map: dict[str, dict] = {}
    for hp in candidate_paths:
        try:
            with open(hp, "r", encoding="utf-8") as f:
                raw_obj = json.load(f)
        except Exception:
            continue
        if not isinstance(raw_obj, dict):
            continue
        loaded_objs.append(raw_obj)
        raw_presets = raw_obj.get("presets")
        if isinstance(raw_presets, dict):
            for p_name, p_cfg in raw_presets.items():
                p_key = str(p_name).strip()
                if p_key and not p_key.startswith("_") and isinstance(p_cfg, dict):
                    if p_key in presets_map:
                        presets_map[p_key] = {**presets_map[p_key], **p_cfg}
                    else:
                        presets_map[p_key] = dict(p_cfg)

    presets_lower = {k.lower(): k for k in presets_map}
    merged: dict[str, dict] = {}
    for raw_obj in loaded_objs:
        has_songs_block = isinstance(raw_obj.get("songs"), dict)
        entries_src = raw_obj.get("songs") if has_songs_block else raw_obj
        for k, v in entries_src.items():
            k_str = str(k).strip()
            if (
                not k_str
                or k_str.startswith("_")
                or (not has_songs_block and k_str == "presets")
                or not isinstance(v, dict)
            ):
                continue
            preset_names: list[str] = []
            single_p = v.get("preset")
            if isinstance(single_p, str) and single_p.strip():
                preset_names.append(single_p.strip())
            multi_p = v.get("presets")
            if isinstance(multi_p, (list, tuple)):
                for mp in multi_p:
                    mp_s = str(mp or "").strip()
                    if mp_s and mp_s not in preset_names:
                        preset_names.append(mp_s)
            expanded_v: dict = {}
            for p_nm in preset_names:
                resolved_p_key = p_nm if p_nm in presets_map else presets_lower.get(p_nm.lower())
                if resolved_p_key is not None:
                    expanded_v.update(presets_map[resolved_p_key])
                else:
                    print(
                        f"  [ChartHints Warning] Unknown preset '{p_nm}' referenced for '{k_str}'",
                        file=sys.stderr,
                        flush=True,
                    )
            for ek, ev in v.items():
                if ek in ("preset", "presets"):
                    continue
                expanded_v[ek] = ev
            if k_str in merged:
                merged[k_str] = {**merged[k_str], **expanded_v}
            else:
                merged[k_str] = dict(expanded_v)
    return merged


def _pattern_matches_candidate(pattern: str, candidate: str) -> bool:
    pat_low = str(pattern or "").strip().lower()
    cand_low = str(candidate or "").strip().lower()
    if not pat_low or not cand_low:
        return False
    if pat_low == cand_low:
        return True
    if any(ch in pat_low for ch in ("*", "?", "[")):
        return bool(fnmatch.fnmatchcase(cand_low, pat_low))
    return pat_low in cand_low


def resolve_song_chart_hints(
    song_id: str,
    title: str = "",
    hints_map: dict[str, dict] | None = None,
    cli_profile: str | None = None,
    cli_parts: str | None = None,
    artist: str = "",
    cli_dial: int | None = None,
    cli_guitar_dial: int | None = None,
    cli_bass_dial: int | None = None,
    cli_drums_dial: int | None = None,
    cli_keys_dial: int | None = None,
    cli_pro_keys_dial: int | None = None,
    is_benchmark: bool = False,
    cli_guitar_voice: str | None = None,
    cli_genre: str | None = None,
    album: str = "",
) -> dict:
    """
    Upgrade 1.1:
      Matches `hints_map` keys against `song_id`, `title`, or `artist` via case-insensitive
      exact, `fnmatch` wildcard, or substring matching, expands `"profile"` from
      `CHART_PROFILES`, applies CLI overrides (`--profile` and `--parts`), and resolves
      per-instrument difficulty dials (`1..10`, default `5`) with precedence:
      explicit per-instrument CLI > explicit `--dial` CLI > per-instrument `chart_hints.json`
      > `"dial"` in `chart_hints.json` > default `5`.
    """
    matched_keys: list[str] = []
    combined_raw: dict = {}
    song_or_title_cands = [c for c in (song_id, title) if c and str(c).strip()]
    candidates = [c for c in (song_id, title, artist, album) if c and str(c).strip()]
    eff_is_benchmark = bool(
        is_benchmark
        or any(has_benchmark_prefix(c) for c in song_or_title_cands)
    )

    if isinstance(hints_map, dict) and candidates:
        matching_items: list[tuple[int, int, int, int, int, int, str, dict]] = []
        for idx_ord, (pat, cfg) in enumerate(hints_map.items()):
            if not isinstance(cfg, dict):
                continue
            if eff_is_benchmark and bool(cfg.get("benchmark_exempt", False)):
                continue
            if any(_pattern_matches_candidate(pat, c) for c in candidates):
                clean_len = len(str(pat).replace("*", "").replace("?", "").strip())
                is_exact = int(any(str(pat).strip().lower() == str(c).strip().lower() for c in candidates))
                is_exact_track = int(
                    any(str(pat).strip().lower() == str(c).strip().lower() for c in song_or_title_cands)
                )
                matched_track = int(any(_pattern_matches_candidate(pat, c) for c in song_or_title_cands))
                matched_artist = int(bool(artist and _pattern_matches_candidate(pat, artist)))
                matched_album = int(bool(album and _pattern_matches_candidate(pat, album)))
                is_track_only = int(bool(matched_track and not matched_artist and not matched_album))
                matching_items.append(
                    (is_exact_track, is_track_only, is_exact, matched_track, clean_len, idx_ord, pat, cfg)
                )
        # Apply broader artist/album wildcards first and track-specific song hints last
        matching_items.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5]))
        for _, _, _, _, _, _, pat, cfg in matching_items:
            matched_keys.append(pat)
            cfg_clean = {k: v for k, v in cfg.items() if k != "benchmark_exempt"}
            keys_override = cfg_clean.get("keys")
            reenables_keys = keys_override not in (None, False, "disabled") or (cfg_clean.get("keys_enabled") is True)
            if reenables_keys:
                combined_raw.pop("keys_enabled", None)
                combined_raw.pop("fold_disabled_keys_into_guitar", None)
                if "profile" not in cfg_clean and combined_raw.get("profile") == "guitar_band_no_keys":
                    combined_raw["profile"] = (
                        "two_handed_keys" if keys_override == "two_handed_boost" else "full_band"
                    )
                if "active_insts" not in cfg_clean and isinstance(combined_raw.get("active_insts"), list):
                    prev_ai = list(combined_raw["active_insts"])
                    if "keys" not in prev_ai:
                        combined_raw["active_insts"] = prev_ai + ["keys"]
            if "profile" in cfg_clean and str(cfg_clean["profile"]).strip() in CHART_PROFILES:
                prof_name = str(cfg_clean["profile"]).strip()
                combined_raw = {**combined_raw, **CHART_PROFILES[prof_name], **cfg_clean, "profile": prof_name}
            else:
                combined_raw = {**combined_raw, **cfg_clean}

    resolved: dict = {"profile": str(combined_raw.get("profile", "full_band")).strip() or "full_band"}
    base_prof = CHART_PROFILES.get(resolved["profile"], {})
    resolved.update(base_prof)
    resolved.update(combined_raw)

    if cli_profile and str(cli_profile).strip():
        p_clean = str(cli_profile).strip().lower()
        if p_clean in CHART_PROFILES:
            prof_cfg = CHART_PROFILES[p_clean]
            resolved["profile"] = p_clean
            if p_clean != "guitar_band_no_keys":
                if prof_cfg.get("keys") is not False:
                    resolved.pop("keys_enabled", None)
                    if resolved.get("keys") in (False, "disabled"):
                        resolved.pop("keys", None)
                if prof_cfg.get("fold_disabled_keys_into_guitar") is not True:
                    resolved["fold_disabled_keys_into_guitar"] = False
                resolved.pop("active_insts", None)
            resolved.update(prof_cfg)

    if resolved.get("keys_enabled") is False or resolved.get("keys") in (False, "disabled"):
        resolved["keys"] = False
        resolved["keys_enabled"] = False
        default_no_keys_insts = [p_nm for p_nm in ("guitar", "bass", "drums") if resolved.get(p_nm) is not False]
        resolved.setdefault("active_insts", default_no_keys_insts)
    if resolved.get("profile") == "guitar_band_no_keys" or resolved.get("fold_disabled_keys_into_guitar") is True:
        resolved.setdefault("fold_disabled_keys_into_guitar", True)
        resolved.setdefault("guitar_merge_other", True)
        default_gbnk_insts = [p_nm for p_nm in ("guitar", "bass", "drums") if resolved.get(p_nm) is not False]
        resolved.setdefault("active_insts", default_gbnk_insts)
    else:
        resolved.setdefault("fold_disabled_keys_into_guitar", False)

    if cli_parts is not None and str(cli_parts).strip() != "":
        tokens = [
            t.strip().lower()
            for t in str(cli_parts).replace(";", ",").split(",")
            if t.strip()
        ]
        part_names = ("drums", "guitar", "bass", "keys")
        has_vox_only_tok = any(t in ("vocals", "vocals-only", "vocals_only") for t in tokens)
        if any(t in part_names for t in tokens):
            for p_nm in part_names:
                if p_nm in tokens:
                    cur_v = resolved.get(p_nm)
                    if cur_v is False or cur_v is None or cur_v == "disabled":
                        resolved[p_nm] = True
                else:
                    resolved[p_nm] = False
            if "keys" in tokens:
                resolved["keys_enabled"] = True
                resolved["fold_disabled_keys_into_guitar"] = False
            else:
                resolved["keys_enabled"] = False
            resolved["active_insts"] = [p_nm for p_nm in ("guitar", "bass", "drums", "keys") if resolved.get(p_nm) is not False and p_nm in tokens]
        elif has_vox_only_tok:
            for p_nm in part_names:
                resolved[p_nm] = False
            resolved["keys_enabled"] = False
            resolved["fold_disabled_keys_into_guitar"] = False
            resolved["active_insts"] = []
        if has_vox_only_tok:
            resolved["vocals"] = True
        elif any(t in ("no_vocals", "no-vocals", "instrumental") for t in tokens):
            resolved["vocals"] = False

    hint_global_dial = combined_raw.get("dial")
    explicit_dials_list: list[str] = []

    def _pick_dial(cli_specific: int | None, hint_key: str, canon_key: str) -> int:
        if cli_specific is not None:
            explicit_dials_list.append(canon_key)
            return clamp_instrument_dial(cli_specific)
        if cli_dial is not None:
            explicit_dials_list.append(canon_key)
            return clamp_instrument_dial(cli_dial)
        if combined_raw.get(hint_key) is not None:
            explicit_dials_list.append(canon_key)
            return clamp_instrument_dial(combined_raw.get(hint_key))
        if hint_global_dial is not None:
            explicit_dials_list.append(canon_key)
            return clamp_instrument_dial(hint_global_dial)
        return DEFAULT_INSTRUMENT_DIAL

    resolved["dial"] = clamp_instrument_dial(cli_dial if cli_dial is not None else hint_global_dial)
    resolved["guitar_dial"] = _pick_dial(cli_guitar_dial, "guitar_dial", "GUITAR")
    resolved["bass_dial"] = _pick_dial(cli_bass_dial, "bass_dial", "BASS")
    resolved["drums_dial"] = _pick_dial(cli_drums_dial, "drums_dial", "DRUMS")
    resolved["keys_dial"] = _pick_dial(cli_keys_dial, "keys_dial", "KEYS_5LANE")
    resolved["pro_keys_dial"] = _pick_dial(cli_pro_keys_dial, "pro_keys_dial", "PRO_KEYS_25")
    resolved["explicit_dials"] = sorted(set(explicit_dials_list))

    resolved["guitar_voice"] = normalize_guitar_voice(
        cli_guitar_voice
        if (cli_guitar_voice and str(cli_guitar_voice).strip().lower() not in ("", "auto"))
        else combined_raw.get("guitar_voice", "auto")
    )
    resolved["genre"] = normalize_genre(
        cli_genre
        if (cli_genre and str(cli_genre).strip().lower() not in ("", "auto"))
        else combined_raw.get("genre", "auto")
    )
    resolved["matched_patterns"] = matched_keys
    resolved["has_manual_hint"] = bool(matched_keys or (cli_profile and str(cli_profile).strip()))
    return resolved


def detect_preflight_stem_routing(
    stem_dir: str,
    mix_wav: str | None = None,
    stem_info: dict[str, dict] | None = None,
    resolved_hints: dict | None = None,
    orchestral_drums: bool = False,
    group_play_drums: bool = False,
    bass_companion_mode: str = "auto",
) -> dict:
    """
    Upgrade 1.2 & 1.3 (Pre-Flight Stem Ratio Detection & Disabled-Part Energy Re-Routing):
      - Auto-Drumless Detection (when `"drums"` not explicitly configured):
        If `drums.wav` RMS energy is `< 2.0%` (`< -17 dB`) of `mix_padded.wav` RMS and lacks
        true sub-120 Hz kick transients, sets `drums_enabled = False` and routes `drums.wav`
        high-frequency transients back into guitar/keys onset detectors.
      - Auto-Acoustic Duo Detection (when `"bass"` not explicitly configured):
        If `bass.wav` has near-zero sub-180 Hz fundamental energy across the track while
        `guitar.wav` (or `guitar.wav + other.wav`) is active and polyphonic, sets
        `bass_mode = "rhythm_split"`.
      - Auto Synth-Lead Detection (when `"keys"` not explicitly disabled):
        Activates `keys_mode = "synth_lead"` when `other.wav` dominates `guitar.wav` (`>= 1.5x`)
        with quiet `piano.wav` or exhibits independent synth harmonic stacks.
      - Disabled-Part Stem Energy Re-Routing:
        - `guitar == False` -> suppress `PART GUITAR`, fold `guitar.wav + other.wav` upper-register into Keys.
        - `keys == False` -> suppress `PART KEYS`, fold `other.wav + piano.wav (>= 180 Hz)` into Guitar.
    """
    hints = dict(resolved_hints or {})
    if stem_info is None and stem_dir and os.path.isdir(stem_dir):
        stem_info = inspect_stem_activity(stem_dir)
    stem_info = stem_info or {}

    g_rms = float(stem_info.get("guitar", {}).get("rms", 0.0))
    b_rms = float(stem_info.get("bass", {}).get("rms", 0.0))
    d_rms = float(stem_info.get("drums", {}).get("rms", 0.0))
    p_rms = float(stem_info.get("piano", {}).get("rms", 0.0))
    o_rms = float(stem_info.get("other", {}).get("rms", 0.0))
    v_rms = float(stem_info.get("vocals", {}).get("rms", 0.0))

    mix_rms = 0.0
    mix_candidates = []
    if stem_dir and os.path.isdir(stem_dir):
        mix_candidates.append(os.path.join(stem_dir, "mix_padded.wav"))
    if mix_wav and os.path.isfile(mix_wav):
        mix_candidates.append(mix_wav)
    for mp in mix_candidates:
        if mp and os.path.isfile(mp):
            try:
                y_m, _ = librosa.load(mp, sr=11025, mono=True)
                if y_m.size > 0:
                    mix_rms = float(np.sqrt(np.mean(y_m ** 2)))
                    break
            except Exception:
                pass
    if mix_rms <= 1e-6:
        mix_rms = float(np.sqrt(g_rms**2 + b_rms**2 + d_rms**2 + p_rms**2 + o_rms**2 + v_rms**2))

    # 1. Drums routing
    auto_drumless = False
    drums_p95_5s = 0.0
    drums_hint = hints.get("drums", None)
    if drums_hint not in (None, "auto"):
        drums_enabled = bool(drums_hint)
    elif group_play_drums:
        drums_enabled = True
    elif orchestral_drums and stem_dir and os.path.isdir(stem_dir):
        drums_enabled = True
        d_wav = os.path.join(stem_dir, "drums.wav")
        o_wav = os.path.join(stem_dir, "other.wav")
        try:
            y_d_p = librosa.load(d_wav, sr=11025, mono=True)[0] if os.path.isfile(d_wav) else np.zeros(11025, dtype=np.float32)
            drums_p95_5s = compute_sliding_window_rms_p95(y_d_p, sr=11025, window_sec=5.0, hop_sec=0.5)
            if drums_p95_5s < 0.0018 and os.path.isfile(o_wav) and not has_raw_deformer_granular_stems(stem_dir):
                y_o_f = extract_other_percussive_foldin(o_wav, sr=11025, target_len=len(y_d_p))
                y_comb_p = (y_d_p + y_o_f) if (y_o_f.size == y_d_p.size and y_o_f.size > 0) else y_d_p
                drums_p95_5s = compute_sliding_window_rms_p95(y_comb_p, sr=11025, window_sec=5.0, hop_sec=0.5)
        except Exception:
            drums_p95_5s = max(d_rms, 0.0)
        if drums_p95_5s < 0.0018:
            drums_enabled = False
            auto_drumless = True
    else:
        drums_enabled = True
        if mix_rms > 1e-5:
            amp_ratio = d_rms / mix_rms
            power_ratio = amp_ratio ** 2  # -17 dB == 2.0% power (0.02)
            if amp_ratio < 0.02 or power_ratio < 0.02:
                has_sub120_kicks = False
                d_wav = os.path.join(stem_dir, "drums.wav") if stem_dir else ""
                if d_wav and os.path.isfile(d_wav) and d_rms >= 0.0015:
                    try:
                        y_d, sr_d = librosa.load(d_wav, sr=11025, mono=True)
                        if y_d.size > 512:
                            y_sub = lowpass_sub200_filter(y_d, sr_d, cutoff_hz=120.0)
                            sub_p95 = float(np.percentile(np.abs(y_sub), 95))
                            sub_env = librosa.onset.onset_strength(y=y_sub, sr=sr_d, hop_length=256)
                            if sub_p95 >= 0.010 and sub_env.size >= 8:
                                k_pks = librosa.util.peak_pick(
                                    sub_env,
                                    pre_max=2,
                                    post_max=2,
                                    pre_avg=4,
                                    post_avg=4,
                                    delta=max(0.15, float(np.percentile(sub_env, 85))),
                                    wait=4,
                                )
                                sub_rms = librosa.feature.rms(y=y_sub, hop_length=256)[0]
                                valid_k = [
                                    int(p)
                                    for p in k_pks
                                    if int(p) < len(sub_rms) and float(sub_rms[int(p)]) >= 0.012
                                ]
                                has_sub120_kicks = len(valid_k) >= 12
                    except Exception:
                        has_sub120_kicks = False
                if not has_sub120_kicks:
                    drums_enabled = False
                    auto_drumless = True

    reclaim_drumless_transients = bool((not drums_enabled) and d_rms >= 0.0005)

    # 2. Guitar, Bass & Solo-Piano routing ("standard" | "rhythm_split" | False)
    guitar_hint = hints.get("guitar", None)
    bass_hint = hints.get("bass", None)
    keys_hint_raw = hints.get("keys", None)
    if keys_hint_raw is None and "keys_enabled" in hints:
        keys_hint_raw = hints.get("keys_enabled")

    auto_solo_piano = bool(
        (guitar_hint is None)
        and (bass_hint is None)
        and (keys_hint_raw not in (False, "disabled"))
        and (hints.get("keys_enabled") is not False)
        and (not drums_enabled)
        and (p_rms >= 0.025)
        and (g_rms < 0.012)
        and (g_rms < 0.15 * p_rms)
        and (b_rms < 0.005)
        and (b_rms < 0.08 * p_rms)
    )

    if auto_solo_piano:
        guitar_enabled = False
        bass_enabled = False
        bass_mode = "disabled"
        auto_acoustic_duo = False
    else:
        guitar_enabled = True if guitar_hint is None else bool(guitar_hint)

        auto_acoustic_duo = False
        if bass_hint == "rhythm_split":
            bass_enabled = True
            bass_mode = "rhythm_split"
        elif bass_hint in (False, "disabled"):
            bass_enabled = False
            bass_mode = "disabled"
        elif bass_hint in (True, "standard"):
            bass_enabled = True
            bass_mode = "standard"
        else:
            bass_enabled = True
            bass_mode = "standard"
            go_rms = float(np.sqrt(g_rms**2 + o_rms**2))
            if guitar_enabled and go_rms >= 0.015 and b_rms < 0.012 and b_rms < 0.12 * max(go_rms, 1e-6):
                sub180_rms = 0.0
                sub180_p95 = 0.0
                b_wav = os.path.join(stem_dir, "bass.wav") if stem_dir else ""
                if b_wav and os.path.isfile(b_wav) and b_rms > 1e-5:
                    try:
                        y_b, sr_b = librosa.load(b_wav, sr=11025, mono=True)
                        if y_b.size > 512:
                            y_b180 = lowpass_sub200_filter(y_b, sr_b, cutoff_hz=180.0)
                            sub180_rms = float(np.sqrt(np.mean(y_b180 ** 2)))
                            sub180_p95 = float(np.percentile(np.abs(y_b180), 95))
                    except Exception:
                        pass
                near_zero_sub180 = (sub180_rms < 0.0022) and (sub180_p95 < 0.0045)
                is_poly_gtr = False
                g_wav = os.path.join(stem_dir, "guitar.wav") if stem_dir else ""
                o_wav = os.path.join(stem_dir, "other.wav") if stem_dir else ""
                if near_zero_sub180 and g_wav and os.path.isfile(g_wav):
                    try:
                        y_g, sr_g = librosa.load(g_wav, sr=11025, mono=True)
                        if o_wav and os.path.isfile(o_wav) and o_rms > 1e-4:
                            y_o, _ = librosa.load(o_wav, sr=sr_g, mono=True)
                            n_m = min(len(y_g), len(y_o))
                            y_go = y_g[:n_m] + y_o[:n_m]
                        else:
                            y_go = y_g
                        if y_go.size > 1024:
                            y_lo_g = bandpass_filter(y_go, sr_g, 80.0, 280.0)
                            y_hi_g = bandpass_filter(y_go, sr_g, 280.0, 1800.0)
                            lo_r = float(np.sqrt(np.mean(y_lo_g ** 2)))
                            hi_r = float(np.sqrt(np.mean(y_hi_g ** 2)))
                            is_poly_gtr = (lo_r >= 0.0025) and (hi_r >= 0.0025)
                    except Exception:
                        is_poly_gtr = g_rms >= 0.025
                if (
                    near_zero_sub180
                    and is_poly_gtr
                    and str(bass_companion_mode or "auto").strip().lower() != "off"
                ):
                    bass_mode = "rhythm_split"
                    auto_acoustic_duo = True

    # 4. Keys routing ("standard" | "two_handed_boost" | "synth_lead" | False)
    auto_synth_lead = False
    keys_hint = hints.get("keys", None)
    if keys_hint is None and "keys_enabled" in hints:
        keys_hint = hints.get("keys_enabled")
    if keys_hint in (False, "disabled") or hints.get("keys_enabled") is False:
        keys_enabled = False
        keys_mode = "disabled"
    elif keys_hint in ("two_handed_boost", "synth_lead"):
        keys_enabled = True
        keys_mode = str(keys_hint)
    elif keys_hint in (True, "standard"):
        keys_enabled = True
        keys_mode = "standard"
    elif auto_solo_piano:
        keys_enabled = True
        keys_mode = "standard"
    else:
        keys_enabled = None  # defer to standard ghost-piano / stem-activity gate unless synth_lead triggers
        keys_mode = "standard"

    if keys_hint not in (False, "disabled") and hints.get("keys_enabled") is not False and keys_mode not in ("synth_lead", "two_handed_boost"):
        p_wav = os.path.join(stem_dir, "piano.wav") if stem_dir else ""
        o_wav = os.path.join(stem_dir, "other.wav") if stem_dir else ""
        g_wav = os.path.join(stem_dir, "guitar.wav") if stem_dir else ""
        if o_rms >= 0.008 and p_rms < 0.015 and o_rms >= 0.65 * max(g_rms, 1e-6):
            if o_rms >= 1.5 * max(g_rms, 1e-6) and p_rms < 0.012:
                keys_enabled = True
                keys_mode = "synth_lead"
                auto_synth_lead = True
            elif o_wav and os.path.isfile(o_wav):
                try:
                    from keys_and_synths import detect_synth_lead_mode

                    sl_info = detect_synth_lead_mode(
                        piano_wav=p_wav if os.path.isfile(p_wav) else None,
                        other_wav=o_wav,
                        guitar_wav=g_wav if os.path.isfile(g_wav) else None,
                    )
                    if sl_info.get("synth_lead", False) or sl_info.get("is_synth_lead", False):
                        keys_enabled = True
                        keys_mode = "synth_lead"
                        auto_synth_lead = True
                except Exception:
                    pass

    fold_guitar_into_keys = bool((not guitar_enabled) and (not auto_solo_piano))
    fold_disabled_keys_into_guitar = bool(
        hints.get("fold_disabled_keys_into_guitar", False)
        or str(hints.get("profile", "")).strip().lower() == "guitar_band_no_keys"
    )
    guitar_merge_other = bool(hints.get("guitar_merge_other", False) or fold_disabled_keys_into_guitar)
    synth_to_guitar = bool(hints.get("synth_to_guitar", False))
    lyrics_guard = str(hints.get("lyrics_guard", "") or "").strip()
    hint_active_insts = hints.get("active_insts")
    if isinstance(hint_active_insts, list) and hint_active_insts:
        resolved_active_insts = [str(x).strip().lower() for x in hint_active_insts if str(x).strip()]
    else:
        resolved_active_insts = [
            inst_nm
            for inst_nm, en_flag in (
                ("guitar", guitar_enabled),
                ("bass", bass_enabled),
                ("drums", drums_enabled),
                ("keys", keys_enabled is not False),
            )
            if en_flag
        ]

    return {
        "profile": str(hints.get("profile", "full_band")),
        "matched_patterns": list(hints.get("matched_patterns", [])),
        "active_insts": resolved_active_insts,
        "drums_enabled": drums_enabled,
        "auto_drumless": auto_drumless,
        "reclaim_drumless_transients": reclaim_drumless_transients,
        "guitar_enabled": guitar_enabled,
        "guitar_explicit_false": bool(guitar_hint is False),
        "bass_enabled": bass_enabled,
        "bass_explicit": bass_hint is not None,
        "bass_mode": bass_mode,
        "auto_acoustic_duo": auto_acoustic_duo,
        "keys_enabled": keys_enabled,
        "keys_explicit": keys_hint is not None,
        "keys_mode": keys_mode,
        "auto_synth_lead": auto_synth_lead,
        "auto_solo_piano": auto_solo_piano,
        "fold_guitar_into_keys": fold_guitar_into_keys,
        "fold_disabled_keys_into_guitar": fold_disabled_keys_into_guitar,
        "guitar_merge_other": guitar_merge_other,
        "synth_to_guitar": synth_to_guitar,
        "guitar_voice": normalize_guitar_voice(hints.get("guitar_voice", "auto")),
        "genre": normalize_genre(hints.get("genre", "auto")),
        "split_stereo_stems": bool(hints.get("split_stereo_stems", False)),
        "orchestral_drums": bool(orchestral_drums or hints.get("orchestral_drums", False)),
        "choral_harmonies": bool(
            hints.get("choral_harmonies", False) or orchestral_drums or hints.get("orchestral_drums", False)
        ),
        "explicit_dials": list(hints.get("explicit_dials", [])),
        "vocals": hints.get("vocals"),
        "vocals_enabled": (True if hints.get("vocals") is None else bool(hints.get("vocals"))),
        "lyrics_guard": lyrics_guard,
        "mix_rms": mix_rms,
        "drums_rms": d_rms,
        "guitar_dial": clamp_instrument_dial(hints.get("guitar_dial", DEFAULT_INSTRUMENT_DIAL)),
        "bass_dial": clamp_instrument_dial(hints.get("bass_dial", DEFAULT_INSTRUMENT_DIAL)),
        "drums_dial": clamp_instrument_dial(hints.get("drums_dial", DEFAULT_INSTRUMENT_DIAL)),
        "keys_dial": clamp_instrument_dial(hints.get("keys_dial", DEFAULT_INSTRUMENT_DIAL)),
        "pro_keys_dial": clamp_instrument_dial(hints.get("pro_keys_dial", DEFAULT_INSTRUMENT_DIAL)),
    }


def inspect_stem_activity(stem_dir: str) -> dict[str, dict]:
    """
    Preliminary Acoustic Song Analyzer:
      Inspects RMS, 95th-percentile amplitude, crest factor, sustain duty cycle,
      high-pluck ratio (800-4500 Hz vs 120-700 Hz), and 2-second window RMS profiles
      across separated stems in `stem_dir` to auto-detect silent/empty stems,
      classify song genre, and detect AI/vocal-ducked stem dynamics.
      Caches results in `<stem_dir>/.stem_analysis_cache.json` keyed by file mtimes/sizes.
    """
    import json

    stem_names = ["guitar", "bass", "drums", "piano", "other", "vocals"]
    cache_file = os.path.join(stem_dir, ".stem_analysis_cache.json") if (stem_dir and os.path.isdir(stem_dir)) else ""
    mode_file = os.path.join(stem_dir, ".stem_mode") if stem_dir else ""
    stem_mode_val = "6s"
    if mode_file and os.path.exists(mode_file):
        try:
            with open(mode_file, "r", encoding="utf-8") as f:
                stem_mode_val = f.read().strip() or "6s"
        except Exception:
            stem_mode_val = "6s"

    lead_in_pad_sec = 0.0
    if stem_dir:
        pad_file = os.path.join(stem_dir, ".lead_in_pad_sec")
        if os.path.exists(pad_file):
            try:
                lead_in_pad_sec = max(0.0, float(open(pad_file, "r", encoding="utf-8").read().strip()))
            except Exception:
                lead_in_pad_sec = 0.0

    stem_sig = {
        "stem_mode": stem_mode_val,
        "lead_in_pad_sec": round(lead_in_pad_sec, 4),
        "module_mtime": round(float(os.path.getmtime(os.path.abspath(__file__))), 3),
    }
    has_any_real_wav = False
    if stem_dir and os.path.isdir(stem_dir):
        for s_name in stem_names:
            wp = os.path.join(stem_dir, f"{s_name}.wav")
            if os.path.exists(wp):
                has_any_real_wav = True
                try:
                    st = os.stat(wp)
                    stem_sig[s_name] = [round(float(st.st_mtime), 3), int(st.st_size)]
                except Exception:
                    stem_sig[s_name] = [0.0, 0]
            else:
                stem_sig[s_name] = None

    if cache_file and has_any_real_wav and os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as cf:
                cached_payload = json.load(cf)
            if (
                isinstance(cached_payload, dict)
                and cached_payload.get("cache_version") == "v5.7.0"
                and cached_payload.get("stem_sig") == stem_sig
                and isinstance(cached_payload.get("info"), dict)
            ):
                return cached_payload["info"]
        except Exception:
            pass

    info = {}
    win_samples = 2 * 11025
    loaded_waves: dict[str, np.ndarray] = {}
    lead_in_pad_samples = int(round(lead_in_pad_sec * 11025.0))

    for stem_name in stem_names:
        wav_p = os.path.join(stem_dir, f"{stem_name}.wav") if stem_dir else ""
        if wav_p and os.path.exists(wav_p):
            y_s = np.zeros(0, dtype=np.float32)
            sr_s = 11025
            for _attempt in range(3):
                try:
                    y_s, sr_s = librosa.load(wav_p, sr=11025, mono=True)
                    break
                except Exception:
                    if _attempt == 2:
                        raise
                    time.sleep(0.15 * (_attempt + 1))
            # Strip synthetic lead-in silence so global RMS/crest/genre thresholds are 100% invariant to pad length
            if lead_in_pad_samples > 0 and y_s.size > lead_in_pad_samples + sr_s:
                y_s = y_s[lead_in_pad_samples:]
            if stem_name in ("guitar", "piano", "bass", "drums"):
                loaded_waves[stem_name] = y_s
            abs_y = np.abs(y_s)
            rms_val = float(np.sqrt(np.mean(y_s**2))) if y_s.size > 0 else 0.0
            p95_val = float(np.percentile(abs_y, 95)) if y_s.size > 0 else 0.0
            max_val = float(np.max(abs_y)) if y_s.size > 0 else 0.0
            if stem_name == "drums":
                is_active = rms_val >= 0.0035
            else:
                is_active = (rms_val >= 0.0012) or (p95_val >= 0.003 and max_val >= 0.025)

            nz = abs_y[abs_y > 1e-4]
            amp_crest = float(p95_val / (float(np.mean(nz)) + 1e-6)) if nz.size > 0 else 1.0
            if y_s.size > 256 and rms_val > 1e-4:
                o_env = librosa.onset.onset_strength(y=y_s, sr=sr_s, hop_length=256)
                pos_o = o_env[o_env > 1e-7]
                o_crest = float(np.percentile(o_env, 95) / (float(np.mean(pos_o)) + 1e-6)) if pos_o.size > 0 else 1.0
            else:
                o_crest = 1.0

            if stem_name == "bass":
                crest_val = o_crest
            elif stem_name in ("guitar", "other"):
                crest_val = max(amp_crest, o_crest * 1.11)
            else:
                crest_val = max(amp_crest, o_crest)

            f_rms = librosa.feature.rms(y=y_s, hop_length=256)[0] if y_s.size > 256 else np.zeros(1)
            act_f = f_rms[f_rms > max(1e-4, 0.08 * p95_val)]
            sustain_duty = float(np.mean(act_f > 0.55 * p95_val)) if act_f.size > 0 else 0.0

            hi_pluck_ratio = 0.0
            if stem_name in ("guitar", "other") and rms_val > 1e-4 and y_s.size > 512:
                y_hi = bandpass_filter(y_s, sr_s, 800.0, 4500.0)
                y_lo = bandpass_filter(y_s, sr_s, 120.0, 700.0)
                flux_hi = float(np.mean(librosa.onset.onset_strength(y=y_hi, sr=sr_s, hop_length=256)))
                rms_lo = float(np.sqrt(np.mean(y_lo**2)))
                rms_hi = float(np.sqrt(np.mean(y_hi**2)))
                hi_pluck_ratio = float((rms_hi * (1.0 + flux_hi)) / (rms_lo + 1e-5))

            n_wins = max(1, len(y_s) // win_samples)
            win_rms = [
                float(np.sqrt(np.mean(y_s[w * win_samples : (w + 1) * win_samples] ** 2)))
                for w in range(n_wins)
            ]
            w_arr = np.asarray(win_rms, dtype=np.float64)
            w_energy = np.square(w_arr) * (o_crest if o_crest > 0 else 1.0)
            pos_we = w_energy[w_energy > 1e-12]
            p90_we = float(np.percentile(pos_we, 90)) if pos_we.size > 0 else 1.0
            active_bar_ratio = float(np.mean(w_energy >= 0.15 * p90_we)) if w_energy.size > 0 else 0.0
            audible_bar_ratio = (
                float(np.mean((w_arr >= 0.0012) & (w_energy >= 0.15 * p90_we)))
                if w_energy.size > 0
                else 0.0
            )
            spec_cent_hz = (
                float(np.median(librosa.feature.spectral_centroid(y=y_s, sr=sr_s, hop_length=256)[0]))
                if (y_s.size > 512 and rms_val > 1e-4)
                else 0.0
            )

            info[stem_name] = {
                "rms": rms_val,
                "p95": p95_val,
                "max": max_val,
                "active": is_active,
                "crest": crest_val,
                "o_crest": o_crest,
                "sustain_duty": sustain_duty,
                "hi_pluck_ratio": hi_pluck_ratio,
                "spectral_centroid_hz": spec_cent_hz,
                "win_rms": win_rms,
                "active_bar_ratio": audible_bar_ratio if stem_name == "piano" else active_bar_ratio,
                "raw_active_bar_ratio": active_bar_ratio,
                "audible_bar_ratio": audible_bar_ratio,
                "stem_mode": stem_mode_val,
            }
        else:
            info[stem_name] = {
                "rms": 0.0,
                "p95": 0.0,
                "max": 0.0,
                "active": False,
                "crest": 1.0,
                "o_crest": 1.0,
                "sustain_duty": 0.0,
                "hi_pluck_ratio": 0.0,
                "spectral_centroid_hz": 0.0,
                "win_rms": [],
                "active_bar_ratio": 0.0,
                "raw_active_bar_ratio": 0.0,
                "audible_bar_ratio": 0.0,
                "stem_mode": stem_mode_val,
            }

    if has_any_real_wav:
        try:
            detect_ai_music_profile(stem_dir, info, ai_mode_arg="auto")
            ghost_res = detect_ghost_piano_bleed(
                stem_dir,
                info,
                y_guitar=loaded_waves.get("guitar"),
                y_piano=loaded_waves.get("piano"),
                sr=11025,
            )
            info["piano"]["env_corr"] = float(ghost_res.get("env_corr", 0.0))
            info["piano"]["onset_coincidence"] = float(ghost_res.get("onset_coincidence", 0.0))
            info["piano"]["has_polyphonic_chords"] = bool(ghost_res.get("has_polyphonic_chords", False))
            info["piano"]["has_independent_sustain"] = bool(ghost_res.get("has_independent_sustain", False))
            info["ghost_info"] = ghost_res
            acoustic_bleed_res = detect_acoustic_guitar_percussion_and_bass_bleed(
                stem_dir,
                info,
            )
            info["acoustic_bleed_info"] = acoustic_bleed_res
            if cache_file:
                tmp_cf = f"{cache_file}.{os.getpid()}.tmp"
                try:
                    with open(tmp_cf, "w", encoding="utf-8") as cf:
                        json.dump(
                            {"cache_version": "v5.7.0", "stem_sig": stem_sig, "info": info},
                            cf,
                        )
                    os.replace(tmp_cf, cache_file)
                except Exception:
                    if os.path.exists(tmp_cf):
                        try:
                            os.remove(tmp_cf)
                        except Exception:
                            pass
        except Exception:
            pass

    return info


def detect_ghost_piano_bleed(
    stem_dir: str,
    stem_info: dict[str, dict] | None = None,
    y_guitar: np.ndarray | None = None,
    y_piano: np.ndarray | None = None,
    sr: int = 11025,
) -> dict:
    """
    Reclaim "Ghost Piano" High-Register / Acoustic Guitar Bleed (v4.7 / v4.9):
      In Demucs single-file mode (`.stem_mode != "multistem"`), inspects `piano.wav` vs `guitar.wav`
      and flags `is_ghost_piano = True` (summing `piano.wav` back into `guitar.wav` and skipping
      `PART KEYS`) when `other.wav` is not carrying an independent synth/orchestral lead and ANY of:
        1. Low Relative Energy: `piano.rms < 0.22 * guitar.rms` and `piano_active_bars <= 0.50`
           (or `guitar_hi_pluck_ratio >= 1.25`).
        2. High Guitar-to-Piano Envelope Correlation / Coincidence (Guitar Bleed Mirroring):
           `piano.rms < 0.45 * guitar.rms` AND either frame/window RMS envelope correlation OR
           onset coincidence within `+/- 45 ms` between `piano.wav` and `guitar.wav` is `>= 0.55`.
    """
    if stem_info is None:
        stem_info = inspect_stem_activity(stem_dir) if stem_dir else {}

    g_info = stem_info.get("guitar", {})
    p_info = stem_info.get("piano", {})
    o_info = stem_info.get("other", {})

    mode_str = str(
        p_info.get("stem_mode", g_info.get("stem_mode", stem_info.get("stem_mode", "6s")))
    ).strip().lower()
    if stem_dir and os.path.exists(os.path.join(stem_dir, ".stem_mode")):
        try:
            with open(os.path.join(stem_dir, ".stem_mode"), "r", encoding="utf-8") as f:
                mode_str = f.read().strip().lower() or mode_str
        except Exception:
            pass

    g_rms = float(g_info.get("rms", 0.0))
    p_rms = float(p_info.get("rms", 0.0))
    o_rms = float(o_info.get("rms", 0.0))
    g_pluck = float(g_info.get("hi_pluck_ratio", 0.0))
    p_active = bool(p_info.get("active", p_rms >= 0.0012))

    w_p = np.asarray(p_info.get("win_rms", []), dtype=np.float64)
    w_g = np.asarray(g_info.get("win_rms", []), dtype=np.float64)
    if "audible_bar_ratio" in p_info:
        p_bar_ratio = float(p_info["audible_bar_ratio"])
    elif "active_bar_ratio" in p_info:
        p_bar_ratio = float(p_info["active_bar_ratio"])
    elif "active_bars_pct" in p_info:
        p_bar_ratio = float(p_info["active_bars_pct"]) / 100.0
    elif w_p.size > 0:
        we = np.square(w_p)
        pos_we = we[we > 1e-12]
        p90_we = float(np.percentile(pos_we, 90)) if pos_we.size > 0 else 1.0
        p_bar_ratio = float(np.mean((w_p >= 0.0012) & (we >= 0.15 * p90_we)))
    else:
        p_bar_ratio = 1.0 if p_active else 0.0

    env_corr = float(p_info.get("env_corr", 0.0))
    onset_coincidence = float(p_info.get("onset_coincidence", 0.0))
    has_polyphonic_chords = bool(p_info.get("has_polyphonic_chords", False))
    has_independent_sustain = bool(p_info.get("has_independent_sustain", False))

    # Compute window-level correlation if win_rms arrays are present
    if env_corr == 0.0 and w_g.size >= 3 and w_p.size >= 3:
        nw = min(w_g.size, w_p.size)
        if float(np.std(w_g[:nw])) > 1e-8 and float(np.std(w_p[:nw])) > 1e-8:
            c_win = float(np.corrcoef(w_g[:nw], w_p[:nw])[0, 1])
            if np.isfinite(c_win):
                env_corr = max(env_corr, c_win)

    # Compute frame-level RMS envelope correlation, +/- 45ms onset coincidence, polyphonic chord stacks,
    # and independent harmonic sustain when audio is available
    _has_raw_df = bool(
        (stem_dir and has_raw_deformer_granular_stems(stem_dir))
        or p_info.get("deformer_granular", False)
    )
    pa_rms = float(p_info.get("piano_acoustic_rms", -1.0))
    ks_rms = float(p_info.get("keys_synth_rms", -1.0))
    if _has_raw_df and stem_dir and (pa_rms < 0.0 or ks_rms < 0.0):
        import soundfile as _sf_df

        def _fast_df_rms(wav_name: str) -> float:
            w_p = os.path.join(stem_dir, wav_name)
            if not os.path.isfile(w_p):
                return -1.0
            try:
                y_raw, _ = _sf_df.read(w_p, dtype="float32")
                if y_raw.size == 0:
                    return 0.0
                if y_raw.ndim > 1:
                    y_raw = y_raw.mean(axis=1)
                y_ds = y_raw[::4]
                return float(np.sqrt(np.mean(y_ds * y_ds))) if y_ds.size > 0 else 0.0
            except Exception:
                return -1.0

        if pa_rms < 0.0:
            pa_rms = _fast_df_rms("piano_acoustic.wav")
        if ks_rms < 0.0:
            ks_rms = _fast_df_rms("keys_synth.wav")

    p_p95 = float(p_info.get("p95", 0.0))
    if p_p95 <= 0.0 and w_p.size > 0:
        p_p95 = float(np.percentile(w_p, 95))

    need_audio_metrics = ("env_corr" not in p_info and "onset_coincidence" not in p_info)
    need_indep_check = ("has_independent_sustain" not in p_info) and _has_raw_df
    need_poly_check = (
        ("has_polyphonic_chords" not in p_info and "has_independent_sustain" not in p_info)
        and (y_piano is not None or (stem_dir and max(env_corr, onset_coincidence) >= 0.55))
    )
    need_df_whistle_check = bool(
        _has_raw_df
        and mode_str != "multistem"
        and p_active
        and pa_rms >= 0.0
        and pa_rms < 0.0040
        and ks_rms >= 2.0 * max(pa_rms, 1e-6)
    )
    if (
        mode_str != "multistem"
        and p_active
        and (
            (g_rms >= 0.01 and p_rms < 0.45 * g_rms and (need_audio_metrics or need_poly_check or need_indep_check))
            or need_df_whistle_check
        )
    ):
        yg_arr = y_guitar
        yp_arr = y_piano
        sr_use = int(sr)
        if (yg_arr is None or yp_arr is None) and stem_dir:
            g_wav = os.path.join(stem_dir, "guitar.wav")
            p_wav = os.path.join(stem_dir, "piano.wav")
            if os.path.exists(g_wav) and os.path.exists(p_wav):
                try:
                    yg_arr, sr_use = librosa.load(g_wav, sr=11025, mono=True)
                    yp_arr, _ = librosa.load(p_wav, sr=sr_use, mono=True)
                except Exception:
                    yg_arr, yp_arr = None, None

        if yp_arr is not None and len(yp_arr) > 1024:
            hop = 256
            rp = librosa.feature.rms(y=yp_arr, hop_length=hop)[0]
            p95_p = float(np.percentile(rp, 95)) if rp.size > 0 else 0.0
            p_p95 = max(p_p95, p95_p)
            try:
                cqt_p = np.abs(
                    librosa.cqt(
                        yp_arr,
                        sr=sr_use,
                        hop_length=hop,
                        fmin=float(librosa.note_to_hz("C3")),
                        n_bins=37,
                        bins_per_octave=12,
                    )
                )
                n_cf = min(cqt_p.shape[1], len(rp))
                act_p_idx = np.where(rp[:n_cf] >= max(0.0015, 0.22 * p95_p))[0]
                if act_p_idx.size >= 4:
                    poly_hits = 0
                    for fi in act_p_idx:
                        col = cqt_p[:, int(fi)]
                        f_max = float(np.max(col))
                        if f_max <= 1e-6:
                            continue
                        pks: list[int] = []
                        for bi in range(1, len(col) - 1):
                            if col[bi] >= 0.36 * f_max and col[bi] > col[bi - 1] and col[bi] >= col[bi + 1]:
                                pks.append(bi)
                        if len(pks) >= 2:
                            non_oct = 0
                            base_b = pks[0]
                            for bk in pks[1:]:
                                diff_b = bk - base_b
                                if diff_b >= 2 and (diff_b not in (12, 24) or col[bk] >= 0.72 * col[base_b]):
                                    non_oct += 1
                            if non_oct >= 1:
                                poly_hits += 1
                    if (poly_hits / float(act_p_idx.size)) >= 0.22 and poly_hits >= 4:
                        has_polyphonic_chords = True
            except Exception:
                pass

        if yg_arr is not None and yp_arr is not None and len(yg_arr) > 512 and len(yp_arr) > 512:
            hop = 256
            rg = librosa.feature.rms(y=yg_arr, hop_length=hop)[0]
            rp = librosa.feature.rms(y=yp_arr, hop_length=hop)[0]
            nf = min(len(rg), len(rp))
            if nf >= 8:
                p95_p = float(np.percentile(rp[:nf], 95))
                p95_g = float(np.percentile(rg[:nf], 95))
                act_mask = rp[:nf] >= max(0.0015, 0.18 * p95_p)
                if "has_independent_sustain" not in p_info and int(np.sum(act_mask)) >= 8 and p95_p > 1e-6 and p95_g > 1e-6:
                    rp_norm = rp[:nf] / p95_p
                    rg_norm = rg[:nf] / p95_g
                    indep_frames = (rp_norm[act_mask] >= 0.28) & (
                        (rg_norm[act_mask] <= 0.14) | (rp_norm[act_mask] >= 1.85 * rg_norm[act_mask])
                    )
                    if float(np.mean(indep_frames)) >= 0.18:
                        has_independent_sustain = True

                if need_audio_metrics:
                    if float(np.std(rg[:nf])) > 1e-8 and float(np.std(rp[:nf])) > 1e-8:
                        c_frm = float(np.corrcoef(rg[:nf], rp[:nf])[0, 1])
                        if np.isfinite(c_frm):
                            env_corr = max(env_corr, c_frm)
                    if int(np.sum(act_mask)) >= 8:
                        rg_act = rg[:nf][act_mask]
                        rp_act = rp[:nf][act_mask]
                        if float(np.std(rg_act)) > 1e-8 and float(np.std(rp_act)) > 1e-8:
                            c_act = float(np.corrcoef(rg_act, rp_act)[0, 1])
                            if np.isfinite(c_act):
                                env_corr = max(env_corr, c_act)

                    og_env = librosa.onset.onset_strength(y=yg_arr, sr=sr_use, hop_length=hop)
                    op_env = librosa.onset.onset_strength(y=yp_arr, sr=sr_use, hop_length=hop)
                    nfo = min(nf, len(og_env), len(op_env))
                    if nfo >= 8:
                        op_peaks = librosa.util.peak_pick(
                            op_env[:nfo],
                            pre_max=2,
                            post_max=2,
                            pre_avg=4,
                            post_avg=4,
                            delta=float(np.percentile(op_env[:nfo], 85)),
                            wait=3,
                        )
                        op_peaks = [int(p) for p in op_peaks if rp[int(p)] >= max(0.0015, 0.20 * p95_p)]
                        og_peaks = librosa.util.peak_pick(
                            og_env[:nfo],
                            pre_max=2,
                            post_max=2,
                            pre_avg=4,
                            post_avg=4,
                            delta=float(np.percentile(og_env[:nfo], 60)),
                            wait=2,
                        )
                        og_peaks = [int(p) for p in og_peaks if rg[int(p)] >= max(0.0015, 0.12 * p95_g)]
                        if len(op_peaks) > 0 and len(og_peaks) > 0:
                            og_arr_p = np.asarray(og_peaks, dtype=np.int64)
                            tol_frames = max(1, int(round(0.045 * sr_use / float(hop))))
                            onset_coincidence = float(
                                np.mean([np.min(np.abs(og_arr_p - p)) <= tol_frames for p in op_peaks])
                            )

    is_df_high_whistle = False
    if (
        need_df_whistle_check
        and yp_arr is not None
        and len(yp_arr) > 2048
    ):
        try:
            from scipy.signal import welch as _welch_df

            freqs_w, psd_w = _welch_df(yp_arr, fs=sr_use, nperseg=min(2048, len(yp_arr)))
            m_tot = (freqs_w >= 100.0) & (freqs_w <= 4500.0)
            tot_psd = float(np.sum(psd_w[m_tot])) + 1e-12
            lo_frac = float(np.sum(psd_w[(freqs_w >= 130.0) & (freqs_w <= 800.0)])) / tot_psd
            hi_frac = float(np.sum(psd_w[(freqs_w >= 880.0) & (freqs_w <= 4500.0)])) / tot_psd
            is_df_high_whistle = bool(hi_frac >= 0.85 and lo_frac <= 0.12)
        except Exception:
            is_df_high_whistle = False

    rms_ratio = p_rms / max(g_rms, 1e-6)
    if _has_raw_df:
        # On DeFormer 12-stem folders, `other.wav` is wind+strings+pitched_perc+sitar+sfx (never keyboard),
        # so do NOT apply `has_strong_other_keys`. Reject:
        #   1. Guitar-locked `keys_synth` residuals when `piano_acoustic` is near-silent and sustain is absent/inaudible.
        #   2. Whisper-quiet DF12 bleed (even if self-normalized sustain looked high) when `piano_acoustic < 0.0055`.
        #   3. Pure high-octave (> G5) chordless Moog whistle/siren stems (`hi_frac >= 0.85, lo_frac <= 0.12`).
        is_df_synth_only = bool(pa_rms >= 0.0 and pa_rms < 0.0060 and ks_rms >= 2.0 * max(pa_rms, 1e-6))
        has_audible_indep_sustain = bool(has_independent_sustain and (p_rms >= 0.010 or p_p95 >= 0.018))
        is_df_synth_bleed = bool(
            mode_str != "multistem"
            and p_active
            and is_df_synth_only
            and g_rms >= 0.015
            and p_rms < 0.45 * g_rms
            and not has_audible_indep_sustain
            and (p_rms < 0.22 * g_rms or max(env_corr, onset_coincidence) >= 0.65)
        )
        is_df_low_bleed = bool(
            mode_str != "multistem"
            and p_active
            and g_rms >= 0.015
            and pa_rms >= 0.0
            and pa_rms < 0.0055
            and (
                (p_rms < 0.0065 and p_rms < 0.25 * g_rms)
                or (p_rms < 0.12 * g_rms and (p_p95 <= 0.0 or p_p95 < 0.014))
            )
        )
        is_ghost = bool(is_df_synth_bleed or is_df_low_bleed or is_df_high_whistle)
        reason_str = (
            "deformer_keys_synth_whistle"
            if (is_df_high_whistle and not is_df_synth_bleed and not is_df_low_bleed)
            else ("deformer_keys_synth_bleed" if is_ghost else "independent_keys")
        )
    else:
        # Do not treat piano.wav as ghost guitar bleed if other.wav carries a major synth/orchestral lead (>= 65% of guitar RMS and >= 0.025)
        has_strong_other_keys = (o_rms >= 0.025) and (o_rms >= 0.65 * g_rms)
        is_ai_mode = bool((stem_info.get("ai_profile") or {}).get("ai_mode", False))
        ai_faint_piano_bleed = bool(is_ai_mode and p_active and (p_rms < 0.0045) and not has_strong_other_keys)

        # Part 1A: Do NOT flag piano.wav as ghost guitar bleed from correlated rhythm/onsets
        # when piano.wav (>= 0.0050 RMS) exhibits genuine polyphonic chord stacks or independent harmonic sustain.
        is_independent_sectional_keys = bool(
            p_rms >= 0.012
            and has_polyphonic_chords
            and has_independent_sustain
            and env_corr < 0.15
            and onset_coincidence < 0.30
        )
        rule1_low_energy = (
            (p_rms < 0.22 * g_rms)
            and (p_bar_ratio <= 0.50 or g_pluck >= 1.25)
            and not is_independent_sectional_keys
        )
        rule2_correlated_bleed = (
            (p_rms < 0.45 * g_rms)
            and ((p_rms < 0.0050) or not (has_polyphonic_chords or has_independent_sustain))
            and (max(env_corr, onset_coincidence) >= 0.55)
        )

        is_ghost = bool(
            ai_faint_piano_bleed
            or (
                mode_str != "multistem"
                and p_active
                and g_rms >= 0.01
                and not has_strong_other_keys
                and (rule1_low_energy or rule2_correlated_bleed)
            )
        )
        reason_str = (
            "ai_faint_guitar_bleed"
            if (is_ghost and ai_faint_piano_bleed)
            else (
                "correlated_guitar_bleed"
                if (is_ghost and rule2_correlated_bleed and not rule1_low_energy)
                else ("low_energy_guitar_bleed" if is_ghost else "independent_keys")
            )
        )
    return {
        "is_ghost_piano": is_ghost,
        "reason": reason_str,
        "stem_mode": mode_str,
        "guitar_rms": g_rms,
        "piano_rms": p_rms,
        "rms_ratio": rms_ratio,
        "piano_active_bar_ratio": p_bar_ratio,
        "guitar_hi_pluck_ratio": g_pluck,
        "env_corr": env_corr,
        "onset_coincidence": onset_coincidence,
        "has_polyphonic_chords": has_polyphonic_chords,
        "has_independent_sustain": has_independent_sustain,
        "piano_acoustic_rms": pa_rms,
        "keys_synth_rms": ks_rms,
        "is_deformer_keys_synth_bleed": bool(_has_raw_df and is_ghost),
        "is_deformer_high_whistle": bool(_has_raw_df and is_df_high_whistle),
    }


def detect_acoustic_guitar_percussion_and_bass_bleed(
    stem_dir: str,
    stem_info: dict[str, dict] | None = None,
    y_guitar: np.ndarray | None = None,
    y_drums: np.ndarray | None = None,
    y_bass: np.ndarray | None = None,
    sr: int = 24050,
) -> dict:
    """
    General Acoustic Guitar Body-Slap & Low-String Bleed Gate (v5.2):
      - Acoustic Body-Slap Drum Bleed (`is_acoustic_slap_drums`):
        In single-file Demucs mode (`stem_mode != "multistem"`), when `drums.rms < 0.025`
        and `guitar.rms >= 0.04`:
          1. Measures the high-frequency metallic cymbal sizzle ratio on `drums.wav`
             (`rms_5500_12000Hz / max(drums_rms, 1e-6)`) and frame-level RMS envelope
             correlation + `+/- 45ms` onset coincidence between `drums.wav` and `guitar.wav`.
          2. Flags `is_acoustic_slap_drums = True` when `drums.wav` lacks metallic cymbal sizzle
             (`hat_ratio < 0.12`) AND (`drums.rms < 0.28 * guitar.rms`) AND
             (`max(env_corr, onset_coincidence) >= 0.52`).
      - Acoustic Low-String Bass Bleed (`is_acoustic_thumb_bass`):
        In single-file Demucs mode (`stem_mode != "multistem"`), when `is_acoustic_slap_drums`
        is `True` (or `drums` is inactive/skipped) AND `bass.rms < 0.035` AND
        `bass.rms < 0.45 * guitar.rms`:
          1. Computes frame-level RMS envelope correlation and `+/- 45ms` onset coincidence
             between `bass.wav` (`50-350 Hz`) and `guitar.wav` (`80-350 Hz`).
          2. If `max(env_corr, onset_coincidence) >= 0.55`, flags `is_acoustic_thumb_bass = True`
             so `PART BASS` is auto-skipped and `0.35 * bass.wav` is reclaimed into `guitar.wav`.
    """
    if stem_info is None:
        stem_info = inspect_stem_activity(stem_dir) if stem_dir else {}

    if (
        isinstance(stem_info, dict)
        and isinstance(stem_info.get("acoustic_bleed_info"), dict)
        and y_guitar is None
        and y_drums is None
        and y_bass is None
    ):
        return stem_info["acoustic_bleed_info"]

    g_info = stem_info.get("guitar", {}) if isinstance(stem_info, dict) else {}
    d_info = stem_info.get("drums", {}) if isinstance(stem_info, dict) else {}
    b_info = stem_info.get("bass", {}) if isinstance(stem_info, dict) else {}

    mode_str = str(
        d_info.get("stem_mode", g_info.get("stem_mode", stem_info.get("stem_mode", "6s")))
    ).strip().lower()
    if stem_dir and os.path.exists(os.path.join(stem_dir, ".stem_mode")):
        try:
            with open(os.path.join(stem_dir, ".stem_mode"), "r", encoding="utf-8") as f:
                mode_str = f.read().strip().lower() or mode_str
        except Exception:
            pass

    g_rms = float(g_info.get("rms", 0.0))
    d_rms = float(d_info.get("rms", 0.0))
    b_rms = float(b_info.get("rms", 0.0))

    if g_rms == 0.0 and y_guitar is not None and y_guitar.size > 0:
        g_rms = float(np.sqrt(np.mean(y_guitar**2)))
    if d_rms == 0.0 and y_drums is not None and y_drums.size > 0:
        d_rms = float(np.sqrt(np.mean(y_drums**2)))
    if b_rms == 0.0 and y_bass is not None and y_bass.size > 0:
        b_rms = float(np.sqrt(np.mean(y_bass**2)))

    hat_ratio = float(d_info.get("hat_ratio", 0.0))
    drums_env_corr = float(d_info.get("env_corr", 0.0))
    drums_onset_coincidence = float(d_info.get("onset_coincidence", 0.0))
    is_acoustic_slap_drums = False

    yg_loaded: np.ndarray | None = y_guitar
    sr_loaded = int(sr)

    # 1. Evaluate Acoustic Body-Slap Drum Bleed
    if (
        mode_str != "multistem"
        and 0.0 < d_rms < 0.025
        and g_rms >= 0.04
        and d_rms < 0.28 * g_rms
    ):
        yd_arr = y_drums
        if (yg_loaded is None or yd_arr is None) and stem_dir:
            g_wav = os.path.join(stem_dir, "guitar.wav")
            d_wav = os.path.join(stem_dir, "drums.wav")
            if os.path.exists(g_wav) and os.path.exists(d_wav):
                try:
                    yg_loaded, sr_loaded = librosa.load(g_wav, sr=max(16000, int(sr)), mono=True)
                    yd_arr, _ = librosa.load(d_wav, sr=sr_loaded, mono=True)
                    if g_rms == 0.0 and yg_loaded.size > 0:
                        g_rms = float(np.sqrt(np.mean(yg_loaded**2)))
                    if d_rms == 0.0 and yd_arr.size > 0:
                        d_rms = float(np.sqrt(np.mean(yd_arr**2)))
                except Exception:
                    yd_arr = None

        if yg_loaded is not None and yd_arr is not None and len(yg_loaded) > 512 and len(yd_arr) > 512:
            hop_d = 512 if sr_loaded >= 16000 else 256
            high_cut = min(12000.0, 0.48 * float(sr_loaded))
            if high_cut > 5600.0:
                yd_hat = bandpass_filter(yd_arr, sr_loaded, 5500.0, high_cut)
                r_hat = librosa.feature.rms(y=yd_hat, hop_length=hop_d)[0]
                rms_5500_12000 = float(np.mean(r_hat))
                hat_ratio = rms_5500_12000 / max(d_rms, 1e-6)
            else:
                hat_ratio = 0.0

            rg = librosa.feature.rms(y=yg_loaded, hop_length=hop_d)[0]
            rd = librosa.feature.rms(y=yd_arr, hop_length=hop_d)[0]
            nf = min(len(rg), len(rd))
            if nf >= 8:
                if float(np.std(rg[:nf])) > 1e-8 and float(np.std(rd[:nf])) > 1e-8:
                    c_frm = float(np.corrcoef(rg[:nf], rd[:nf])[0, 1])
                    if np.isfinite(c_frm):
                        drums_env_corr = max(drums_env_corr, c_frm)
                p95_d = float(np.percentile(rd[:nf], 95))
                p95_g = float(np.percentile(rg[:nf], 95))
                act_mask = rd[:nf] >= max(0.001, 0.18 * p95_d)
                if int(np.sum(act_mask)) >= 8:
                    rg_act = rg[:nf][act_mask]
                    rd_act = rd[:nf][act_mask]
                    if float(np.std(rg_act)) > 1e-8 and float(np.std(rd_act)) > 1e-8:
                        c_act = float(np.corrcoef(rg_act, rd_act)[0, 1])
                        if np.isfinite(c_act):
                            drums_env_corr = max(drums_env_corr, c_act)

                og_env = librosa.onset.onset_strength(y=yg_loaded, sr=sr_loaded, hop_length=hop_d)
                od_env = librosa.onset.onset_strength(y=yd_arr, sr=sr_loaded, hop_length=hop_d)
                nfo = min(nf, len(og_env), len(od_env))
                if nfo >= 8:
                    od_peaks = librosa.util.peak_pick(
                        od_env[:nfo],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(od_env[:nfo], 85)),
                        wait=3,
                    )
                    od_peaks = [int(p) for p in od_peaks if rd[int(p)] >= max(0.001, 0.20 * p95_d)]
                    og_peaks = librosa.util.peak_pick(
                        og_env[:nfo],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(og_env[:nfo], 50)),
                        wait=2,
                    )
                    og_peaks = [int(p) for p in og_peaks if rg[int(p)] >= max(0.001, 0.10 * p95_g)]
                    if len(od_peaks) > 0 and len(og_peaks) > 0:
                        og_arr_p = np.asarray(og_peaks, dtype=np.int64)
                        tol_frames = max(1, int(round(0.045 * sr_loaded / float(hop_d))))
                        drums_onset_coincidence = float(
                            np.mean([np.min(np.abs(og_arr_p - p)) <= tol_frames for p in od_peaks])
                        )

        is_acoustic_slap_drums = bool(
            hat_ratio < 0.12
            and (d_rms < 0.28 * g_rms)
            and (max(drums_env_corr, drums_onset_coincidence) >= 0.52)
        )

    # 2. Evaluate Acoustic Low-String Bass Bleed
    bass_env_corr = float(b_info.get("env_corr", 0.0))
    bass_onset_coincidence = float(b_info.get("onset_coincidence", 0.0))
    is_acoustic_thumb_bass = False
    drums_inactive_or_slap = (
        is_acoustic_slap_drums
        or (not bool(d_info.get("active", d_rms >= 0.0035)))
        or (d_rms < 0.0035)
    )

    if (
        mode_str != "multistem"
        and drums_inactive_or_slap
        and 0.0 < b_rms < 0.035
        and g_rms >= 0.01
        and b_rms < 0.45 * g_rms
    ):
        yb_arr = y_bass
        if (yg_loaded is None or yb_arr is None) and stem_dir:
            g_wav = os.path.join(stem_dir, "guitar.wav")
            b_wav = os.path.join(stem_dir, "bass.wav")
            if os.path.exists(g_wav) and os.path.exists(b_wav):
                try:
                    if yg_loaded is None:
                        yg_loaded, sr_loaded = librosa.load(g_wav, sr=11025, mono=True)
                    yb_arr, _ = librosa.load(b_wav, sr=sr_loaded, mono=True)
                except Exception:
                    yb_arr = None

        if yg_loaded is not None and yb_arr is not None and len(yg_loaded) > 512 and len(yb_arr) > 512:
            hop_b = 512 if sr_loaded >= 16000 else 256
            yb_lo = bandpass_filter(yb_arr, sr_loaded, 50.0, 350.0)
            yg_lo = bandpass_filter(yg_loaded, sr_loaded, 80.0, 350.0)
            rbl = librosa.feature.rms(y=yb_lo, hop_length=hop_b)[0]
            rgl = librosa.feature.rms(y=yg_lo, hop_length=hop_b)[0]
            nf_b = min(len(rbl), len(rgl))
            if nf_b >= 8:
                if float(np.std(rbl[:nf_b])) > 1e-8 and float(np.std(rgl[:nf_b])) > 1e-8:
                    c_b = float(np.corrcoef(rbl[:nf_b], rgl[:nf_b])[0, 1])
                    if np.isfinite(c_b):
                        bass_env_corr = max(bass_env_corr, c_b)
                p95_bl = float(np.percentile(rbl[:nf_b], 95))
                p95_gl = float(np.percentile(rgl[:nf_b], 95))
                act_b = rbl[:nf_b] >= 0.18 * p95_bl
                if int(np.sum(act_b)) >= 8:
                    rbl_act = rbl[:nf_b][act_b]
                    rgl_act = rgl[:nf_b][act_b]
                    if float(np.std(rbl_act)) > 1e-8 and float(np.std(rgl_act)) > 1e-8:
                        c_b_act = float(np.corrcoef(rbl_act, rgl_act)[0, 1])
                        if np.isfinite(c_b_act):
                            bass_env_corr = max(bass_env_corr, c_b_act)

                obl_env = librosa.onset.onset_strength(y=yb_lo, sr=sr_loaded, hop_length=hop_b)
                ogl_env = librosa.onset.onset_strength(y=yg_lo, sr=sr_loaded, hop_length=hop_b)
                nf_ob = min(nf_b, len(obl_env), len(ogl_env))
                if nf_ob >= 8:
                    b_peaks = librosa.util.peak_pick(
                        obl_env[:nf_ob],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(obl_env[:nf_ob], 85)),
                        wait=3,
                    )
                    b_peaks = [int(p) for p in b_peaks if rbl[int(p)] >= 0.20 * p95_bl]
                    g_peaks = librosa.util.peak_pick(
                        ogl_env[:nf_ob],
                        pre_max=2,
                        post_max=2,
                        pre_avg=4,
                        post_avg=4,
                        delta=float(np.percentile(ogl_env[:nf_ob], 50)),
                        wait=2,
                    )
                    g_peaks = [int(p) for p in g_peaks if rgl[int(p)] >= 0.10 * p95_gl]
                    if len(b_peaks) > 0 and len(g_peaks) > 0:
                        g_arr_p = np.asarray(g_peaks, dtype=np.int64)
                        tol_frames_b = max(1, int(round(0.045 * sr_loaded / float(hop_b))))
                        bass_onset_coincidence = float(
                            np.mean([np.min(np.abs(g_arr_p - p)) <= tol_frames_b for p in b_peaks])
                        )

        is_acoustic_thumb_bass = bool(max(bass_env_corr, bass_onset_coincidence) >= 0.55)

    res = {
        "is_acoustic_slap_drums": is_acoustic_slap_drums,
        "is_acoustic_thumb_bass": is_acoustic_thumb_bass,
        "stem_mode": mode_str,
        "guitar_rms": g_rms,
        "drums_rms": d_rms,
        "bass_rms": b_rms,
        "drums_to_guitar_ratio": d_rms / max(g_rms, 1e-6),
        "bass_to_guitar_ratio": b_rms / max(g_rms, 1e-6),
        "hat_ratio": hat_ratio,
        "drums_env_corr": drums_env_corr,
        "drums_onset_coincidence": drums_onset_coincidence,
        "bass_env_corr": bass_env_corr,
        "bass_onset_coincidence": bass_onset_coincidence,
    }
    if isinstance(stem_info, dict):
        stem_info["acoustic_bleed_info"] = res
    return res



def detect_ai_music_profile(
    stem_dir: str,
    stem_info: dict[str, dict] | None = None,
    ai_mode_arg: str = "auto",
) -> dict:
    """
    Auto-Detect AI / Vocal-Ducked Tracks in `[PreAnalysis]`:
      Evaluates 2-second windows across `vocals`, `guitar`, `other`, `piano`, and `bass`
      stems and flags `ai_mode = True` when `--ai-mode on` is passed OR when `--ai-mode auto`
      detects at least 2 of 3 AI acoustic signatures:
        1. Midrange Vocal Ducking: `vocals` is active while `guitar + other` drops below
           25% of its 90th-percentile energy (< 50% RMS, or < 35% combined RMS) in >= 40%
           of vocal-active windows while `bass` remains active (>= 70% active windows).
        2. Bass vs. Guitar Activity Gap: `bass` active window ratio exceeds `guitar + piano`
           active window ratio by >= 35%.
        3. Low Midrange Stem Crest / Washy `other.wav`: `other.wav` has low transient crest
           (< 2.30) or sparse midrange instrumentation behind high-duty vocals.
    """
    if stem_info is None:
        stem_info = inspect_stem_activity(stem_dir)

    g_info = stem_info.get("guitar", {})
    b_info = stem_info.get("bass", {})
    p_info = stem_info.get("piano", {})
    o_info = stem_info.get("other", {})
    v_info = stem_info.get("vocals", {})

    w_g = np.asarray(g_info.get("win_rms", []), dtype=np.float64)
    w_b = np.asarray(b_info.get("win_rms", []), dtype=np.float64)
    w_p = np.asarray(p_info.get("win_rms", []), dtype=np.float64)
    w_o = np.asarray(o_info.get("win_rms", []), dtype=np.float64)
    w_v = np.asarray(v_info.get("win_rms", []), dtype=np.float64)

    min_w = min(len(w_g), len(w_b), len(w_v)) if (len(w_g) > 0 and len(w_b) > 0 and len(w_v) > 0) else 0
    if min_w >= 4:
        w_g = w_g[:min_w]
        w_b = w_b[:min_w]
        w_v = w_v[:min_w]
        w_p = w_p[:min_w] if len(w_p) >= min_w else np.zeros(min_w, dtype=np.float64)
        w_o = w_o[:min_w] if len(w_o) >= min_w else np.zeros(min_w, dtype=np.float64)

        def _active_mask(arr: np.ndarray) -> tuple[np.ndarray, float]:
            p90 = float(np.percentile(arr, 90)) if arr.size > 0 else 0.0
            if p90 < 0.0015:
                return np.zeros_like(arr, dtype=bool), p90
            return arr >= 0.18 * p90, p90

        v_act, _ = _active_mask(w_v)
        b_act, _ = _active_mask(w_b)
        gp_arr = np.sqrt(w_g**2 + w_p**2)
        gp_act, _ = _active_mask(gp_arr)
        go_energy = w_g**2 + w_o**2 + w_p**2
        go_p90_energy = float(np.percentile(go_energy, 90)) if go_energy.size > 0 else 0.0

        v_cnt = int(np.sum(v_act))
        if v_cnt > 0 and go_p90_energy > 1e-9:
            vocal_duck_ratio = float(np.mean(go_energy[v_act] < 0.25 * go_p90_energy))
        else:
            vocal_duck_ratio = 0.0

        bass_active_ratio = float(np.mean(b_act))
        gp_active_ratio = float(np.mean(gp_act))
        vocal_active_ratio = float(np.mean(v_act))
    else:
        vocal_duck_ratio = float(stem_info.get("vocal_duck_ratio", 0.0))
        bass_active_ratio = float(b_info.get("active_ratio", 0.90 if b_info.get("active", False) else 0.0))
        gp_active_ratio = float(g_info.get("active_ratio", 0.80 if g_info.get("active", False) else 0.0))
        vocal_active_ratio = float(v_info.get("active_ratio", 0.80 if v_info.get("active", False) else 0.0))

    bass_gtr_gap = bass_active_ratio - gp_active_ratio
    other_crest = float(o_info.get("o_crest", o_info.get("crest", 2.50)))
    guitar_rms = float(g_info.get("rms", 0.0))
    bass_rms = float(b_info.get("rms", 0.0))
    piano_rms = float(p_info.get("rms", 0.0))
    other_rms = float(o_info.get("rms", 0.0))
    vocals_rms = float(v_info.get("rms", 0.0))

    sig_ducking = (vocal_duck_ratio >= 0.40) and (bass_active_ratio >= 0.70)
    sig_gap = bass_gtr_gap >= 0.35
    sig_washy_mid = (other_crest < 2.30) or (
        vocal_active_ratio >= 0.75 and gp_active_ratio <= 0.55 and other_rms < 0.55 * max(vocals_rms, 1e-6)
    )

    # Signature 4: Hyper-Compressed AI Bass Dominance + Sparse Auxiliary Stems (or Severe Vocal Ducking >= 50%)
    bass_dominance = bass_rms >= 1.55 * max(guitar_rms, 1e-4)
    low_aux_stems = (piano_rms + other_rms) < 0.20 * max(guitar_rms + bass_rms, 1e-6)
    ultra_sparse_aux = (piano_rms + other_rms) < 0.09 * max(guitar_rms + bass_rms, 1e-6)
    sig_bass_dom_ai = bass_dominance and (
        (low_aux_stems and (vocal_duck_ratio >= 0.42 or ultra_sparse_aux))
        or (vocal_duck_ratio >= 0.50)
    )

    signatures_matched = int(sig_ducking) + int(sig_gap) + int(sig_washy_mid) + int(sig_bass_dom_ai)

    mode_clean = str(ai_mode_arg).strip().lower()
    if mode_clean == "on":
        ai_mode = True
    elif mode_clean == "off":
        ai_mode = False
    else:
        ai_mode = bool(
            (sig_ducking and sig_gap)
            or (sig_ducking and sig_washy_mid)
            or sig_bass_dom_ai
        )

    profile = {
        "ai_mode": bool(ai_mode),
        "signatures_matched": int(signatures_matched),
        "vocal_duck_ratio": float(vocal_duck_ratio),
        "bass_active_ratio": float(bass_active_ratio),
        "gp_active_ratio": float(gp_active_ratio),
        "bass_gtr_gap": float(bass_gtr_gap),
        "other_crest": float(other_crest),
    }
    stem_info["ai_profile"] = profile
    return profile


def auto_detect_genre(
    stem_dir: str,
    stem_info: dict[str, dict] | None = None,
    ai_mode_arg: str = "auto",
    verbose: bool = True,
) -> str:
    """
    Preliminary Acoustic Song Analyzer:
      Classify genre charting preset purely from separated stem physics (`crest`, `sustain_duty`,
      `hi_pluck_ratio`, and relative stem RMS) without any hardcoded song or folder names,
      and evaluate AI / vocal-ducked track signatures.
    """
    if stem_info is None:
        stem_info = inspect_stem_activity(stem_dir)

    ai_prof = detect_ai_music_profile(stem_dir, stem_info, ai_mode_arg=ai_mode_arg)

    g = stem_info.get("guitar", {})
    b = stem_info.get("bass", {})
    p = stem_info.get("piano", {})
    o = stem_info.get("other", {})

    g_rms = float(g.get("rms", 0.0))
    b_rms = float(b.get("rms", 0.0))
    p_rms = float(p.get("rms", 0.0))
    o_rms = float(o.get("rms", 0.0))

    g_crest = float(g.get("crest", 1.0))
    b_crest = float(b.get("crest", 1.0))
    o_crest = float(o.get("crest", 1.0))

    g_duty = float(g.get("sustain_duty", 0.0))
    o_duty = float(o.get("sustain_duty", 0.0))

    g_pluck = float(g.get("hi_pluck_ratio", 0.0))
    o_pluck = float(o.get("hi_pluck_ratio", 0.0))

    has_spiky_pluck = (
        (g_crest >= 3.15 and g_duty < 0.42 and g_pluck >= 1.00)
        or (o_crest >= 3.15 and o_duty < 0.42 and o_pluck >= 1.00)
    )
    # Punchy electric bass (crest >= 2.65 with active RMS >= 0.006) must not trigger folk_banjo;
    # warm folk bass (crest < 2.65) or genuinely bass-less acoustic banjo (rms < 0.006) qualifies.
    warm_bass = (b_crest < 2.65) or (b_rms < 0.006)
    quiet_piano = p_rms < 0.005

    if has_spiky_pluck and warm_bass and quiet_piano:
        chosen = "folk_banjo"
    elif bool(p.get("active", False)) and p_rms >= 0.008 and p_rms >= 0.35 * g_rms:
        chosen = "keys_indie"
    elif g_rms >= 1.65 * max(o_rms, 1e-6) and quiet_piano:
        chosen = "classic_rock"
    else:
        chosen = "indie_rock"

    if verbose:
        print(
            f"  [PreAnalysis] gtr(rms={g_rms:.4f}, crest={g_crest:.2f}, duty={g_duty:.2f}, pluck={g_pluck:.2f}) | "
            f"bass(rms={b_rms:.4f}, crest={b_crest:.2f}) | piano(rms={p_rms:.4f}) | other(rms={o_rms:.4f}) -> "
            f"preset='{chosen}' | ai_mode={ai_prof['ai_mode']} "
            f"(vocal_duck_ratio={ai_prof['vocal_duck_ratio']:.2f}, bass_gtr_gap={ai_prof['bass_gtr_gap']*100.0:.0f}%)",
            flush=True,
        )
    return chosen




def _bars_to_1idx_spans(bars: list[int] | set[int]) -> list[tuple[int, int]]:
    """Collapse sorted 0-indexed bar numbers into inclusive 1-indexed `(start_bar, end_bar)` spans."""
    spans: list[tuple[int, int]] = []
    for b_idx in sorted(set(int(b) for b in bars if int(b) >= 0)):
        b1 = b_idx + 1
        if spans and b1 == spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], b1)
        else:
            spans.append((b1, b1))
    return spans


def build_acoustic_song_blueprint(
    stem_dir: str | None,
    beat_times: np.ndarray | None,
    beat_ticks: np.ndarray | None = None,
    stem_info: dict[str, dict] | None = None,
    routing: dict | None = None,
    is_acoustic_thumb_bass: bool = False,
    beats_per_bar: int = 4,
    sr: int = 11025,
    hop_length: int = 256,
    y_bass: np.ndarray | None = None,
    y_guitar: np.ndarray | None = None,
    y_drums: np.ndarray | None = None,
) -> dict:
    """
    Pre-Chart Acoustic Song Blueprint Scanner (v7.0.0, 100% Pure DSP):
      Scans separated stems bar-by-bar against the Stage 2 beat grid BEFORE Stage 3 compiles
      any instrument, classifying structural regimes and stem-separation anomalies so downstream
      compilers apply song-tailored custom rules automatically:
        1. `bass_in_guitar_bars`: Contiguous runs (`>= 6` bars, or `>= 4` bars when drums are
           active) where `bass.wav` drops to silence (`< max(0.002, 0.06 * p75_bass_rms)`) while
           `guitar.wav` carries strong pitched sub-160 Hz bass fundamentals (`>= max(0.018, 0.18 * p75_bass_rms)`
           and `sub160 / full >= 0.30`) on a song with active electric bass (`p75 >= 0.040`, `>= 25%` bars).
        2. `compressed_wall_bars`: Contiguous `>= 4`-bar peak-loudness distorted wall-of-sound
           guitar spans (`rms >= max(0.055, 0.82 * p90_g)`, `crest <= 5.5`, `p25/p90 >= 0.50`).
        3. `quiet_valley_bars`: Contiguous `>= 6`-bar deep dynamic valleys (`macro_rms < 0.35 * p90`).
        4. `macro_crescendo_arc`: Long-horizon post-rock/crescendo build -> plateau -> climax map.
    """
    empty_summary = {
        "song_archetype": "standard_band",
        "active_rules": [],
        "total_bars": 0,
        "bass_in_guitar_bar_count": 0,
        "bass_in_guitar_spans": [],
        "solo_guitar_intro_bar_count": 0,
        "solo_guitar_intro_spans": [],
        "compressed_wall_bar_count": 0,
        "compressed_wall_spans": [],
        "quiet_valley_bar_count": 0,
        "quiet_valley_spans": [],
        "has_macro_crescendo": False,
        "macro_crescendo_climax_spans": [],
    }
    empty_bp = {
        "song_archetype": "standard_band",
        "active_rules": [],
        "total_bars": 0,
        "bass_in_guitar_bars": [],
        "bass_in_guitar_spans": [],
        "solo_guitar_intro_bars": [],
        "solo_guitar_intro_spans": [],
        "compressed_wall_bars": [],
        "compressed_wall_spans": [],
        "quiet_valley_bars": [],
        "quiet_valley_spans": [],
        "macro_crescendo_arc": {"has_macro_arc": False, "build_bars": [], "plateau_bars": [], "climax_bars": []},
        "g_sub160_bar_rms": [],
        "g_sub105_bar_rms": [],
        "summary": empty_summary,
    }
    b_step = max(2, int(beats_per_bar))
    if beat_times is None or len(beat_times) < b_step * 4 + 1:
        return empty_bp

    def _load_mono(arr_in: np.ndarray | None, fname: str) -> np.ndarray | None:
        if arr_in is not None:
            a = np.asarray(arr_in, dtype=np.float32)
            if a.ndim == 2:
                a = 0.5 * (a[0] + a[1]) if a.shape[0] <= 4 else np.mean(a, axis=1)
            return a if a.size > 512 else None
        if stem_dir:
            wp = os.path.join(stem_dir, fname)
            if os.path.isfile(wp):
                try:
                    a, _ = librosa.load(wp, sr=sr, mono=True)
                    return a if a.size > 512 else None
                except Exception:
                    return None
        return None

    yg = _load_mono(y_guitar, "guitar.wav")
    if yg is None:
        return empty_bp
    yb = _load_mono(y_bass, "bass.wav")
    yd = _load_mono(y_drums, "drums.wav")

    n_samples = len(yg)
    if yb is not None:
        n_samples = min(n_samples, len(yb))
    if yd is not None:
        n_samples = min(n_samples, len(yd))
    yg = yg[:n_samples]
    yb = yb[:n_samples] if yb is not None else np.zeros(n_samples, dtype=np.float32)
    yd = yd[:n_samples] if yd is not None else np.zeros(n_samples, dtype=np.float32)

    n_bars = (len(beat_times) - 1) // b_step
    if n_bars < 8:
        return empty_bp

    yg_sub = bandpass_filter(yg, sr, 45.0, 160.0)
    yg_sub105 = bandpass_filter(yg, sr, 40.0, 105.0)
    rg_full = librosa.feature.rms(y=yg, hop_length=hop_length)[0]
    rg_sub = librosa.feature.rms(y=yg_sub, hop_length=hop_length)[0]
    rg_sub105 = librosa.feature.rms(y=yg_sub105, hop_length=hop_length)[0]
    rb_full = librosa.feature.rms(y=yb, hop_length=hop_length)[0]
    rd_full = librosa.feature.rms(y=yd, hop_length=hop_length)[0]

    b_bar_rms = np.zeros(n_bars, dtype=np.float64)
    g_bar_rms = np.zeros(n_bars, dtype=np.float64)
    g_sub160_bar_rms = np.zeros(n_bars, dtype=np.float64)
    g_sub105_bar_rms = np.zeros(n_bars, dtype=np.float64)
    d_bar_rms = np.zeros(n_bars, dtype=np.float64)
    g_bar_crest = np.full(n_bars, 99.0, dtype=np.float64)
    g_bar_wall = np.zeros(n_bars, dtype=np.float64)

    n_f = min(len(rg_full), len(rg_sub), len(rg_sub105), len(rb_full), len(rd_full))
    for m in range(n_bars):
        s0 = float(beat_times[m * b_step])
        s1 = float(beat_times[min(len(beat_times) - 1, (m + 1) * b_step)])
        if s1 <= s0:
            continue
        f0 = max(0, int(librosa.time_to_frames(s0, sr=sr, hop_length=hop_length)))
        f1 = min(n_f, int(librosa.time_to_frames(s1, sr=sr, hop_length=hop_length)))
        if f1 <= f0:
            continue
        b_bar_rms[m] = float(np.sqrt(np.mean(rb_full[f0:f1] ** 2)))
        g_bar_rms[m] = float(np.sqrt(np.mean(rg_full[f0:f1] ** 2)))
        g_sub160_bar_rms[m] = float(np.sqrt(np.mean(rg_sub[f0:f1] ** 2)))
        g_sub105_bar_rms[m] = float(np.sqrt(np.mean(rg_sub105[f0:f1] ** 2)))
        d_bar_rms[m] = float(np.sqrt(np.mean(rd_full[f0:f1] ** 2)))
        rg_m = rg_full[f0:f1]
        if rg_m.size >= 4:
            p25_g, p90_g_m = np.percentile(rg_m, [25, 90])
            g_bar_wall[m] = float(p25_g) / max(float(p90_g_m), 1e-6)
        i0 = max(0, int(round(s0 * sr)))
        i1 = min(n_samples, int(round(s1 * sr)))
        if i1 > i0:
            y_seg = yg[i0:i1]
            rr = float(np.sqrt(np.mean(y_seg ** 2)))
            if rr > 1e-5:
                g_bar_crest[m] = float(np.max(np.abs(y_seg))) / rr

    # 1. Bass-in-Guitar Stem-Misrouting Scanner (requires true 40-105 Hz sub-bass energy to reject bare guitar E/A/D strings)
    bass_mode_eff = str((routing or {}).get("bass_mode", "standard")).strip().lower()
    bass_in_guitar_bars: list[int] = []
    solo_guitar_intro_bars: list[int] = []
    pos_b = b_bar_rms[b_bar_rms > 0.005]
    pos_g_all = g_bar_rms[g_bar_rms > 0.005]
    p90_g_all = float(np.percentile(pos_g_all, 90)) if pos_g_all.size > 0 else 0.0
    pos_d_all = d_bar_rms[d_bar_rms > 0.010]
    p90_d_all = float(np.percentile(pos_d_all, 90)) if pos_d_all.size > 0 else 0.0
    has_active_electric_bass = (
        bass_mode_eff != "rhythm_split"
        and not bool(is_acoustic_thumb_bass)
        and pos_b.size >= max(12, int(0.25 * n_bars))
        and float(np.percentile(pos_b, 75)) >= 0.040
    )
    if has_active_electric_bass:
        p75_b = float(np.percentile(pos_b, 75))
        sil_b_thr = max(0.0020, 0.06 * p75_b)
        min_g_sub = max(0.018, 0.18 * p75_b)
        min_g_sub105 = max(0.0080, 0.08 * p75_b)
        sub_ratio = g_sub160_bar_rms / np.maximum(g_bar_rms, 1e-6)
        sub105_ratio = g_sub105_bar_rms / np.maximum(g_sub160_bar_rms, 1e-6)
        cand_mask = (
            (b_bar_rms < sil_b_thr)
            & (g_sub160_bar_rms >= min_g_sub)
            & (sub_ratio >= 0.30)
            & (g_sub105_bar_rms >= min_g_sub105)
            & (sub105_ratio >= 0.22)
        )
        # Bridge single 1-bar dips where bass is still silent and sub-105 Hz energy stays audible
        for m in range(1, n_bars - 1):
            if (not cand_mask[m]) and cand_mask[m - 1] and cand_mask[m + 1]:
                if (
                    b_bar_rms[m] < sil_b_thr
                    and g_sub160_bar_rms[m] >= 0.012
                    and g_sub105_bar_rms[m] >= 0.0060
                ):
                    cand_mask[m] = True
        cur_run: list[int] = []
        for m in range(n_bars):
            if cand_mask[m]:
                cur_run.append(m)
            else:
                if cur_run:
                    if len(cur_run) >= 6 or (len(cur_run) >= 4 and float(np.median(d_bar_rms[cur_run])) >= 0.025):
                        bass_in_guitar_bars.extend(cur_run)
                    cur_run = []
        if cur_run:
            if len(cur_run) >= 6 or (len(cur_run) >= 4 and float(np.median(d_bar_rms[cur_run])) >= 0.025):
                bass_in_guitar_bars.extend(cur_run)

        # 1b. Quiet Solo-Guitar Intro Guard:
        # When real electric bass enters naturally within the first 18 bars (~30-35s) of a full-band
        # track with drums, keep leading quiet solo-guitar intro bars (silent bass, zero 40-105 Hz
        # sub-bass, subdued drums) free from guitar-to-bass companion bleed.
        if pos_d_all.size >= 8 and p90_g_all >= 0.030:
            active_b_thr = max(0.012, 0.15 * p75_b)
            first_active_b_bar = next((m for m in range(n_bars) if b_bar_rms[m] >= active_b_thr), n_bars)
            if 4 <= first_active_b_bar <= 18:
                soft_drum_thr = max(0.045, 0.35 * p90_d_all)
                intro_prefix: list[int] = []
                for m in range(first_active_b_bar):
                    if (
                        b_bar_rms[m] < sil_b_thr
                        and g_sub105_bar_rms[m] < 0.0060
                        and g_bar_rms[m] < 0.55 * p90_g_all
                        and d_bar_rms[m] < soft_drum_thr
                    ):
                        intro_prefix.append(m)
                    else:
                        break
                audible_intro = [m for m in intro_prefix if g_bar_rms[m] >= 0.004]
                if len(audible_intro) >= 4:
                    solo_guitar_intro_bars = intro_prefix

    # 2. Compressed Distorted Wall-of-Sound Guitar Scanner
    compressed_wall_bars: list[int] = []
    pos_g = g_bar_rms[g_bar_rms > 0.005]
    if pos_g.size >= 8:
        p90_g = float(np.percentile(pos_g, 90))
        wall_mask = (
            (g_bar_rms >= max(0.055, 0.82 * p90_g))
            & (g_bar_crest <= 5.5)
            & (g_bar_wall >= 0.50)
        )
        cur_w: list[int] = []
        for m in range(n_bars):
            if wall_mask[m]:
                cur_w.append(m)
            else:
                if len(cur_w) >= 4:
                    compressed_wall_bars.extend(cur_w)
                cur_w = []
        if len(cur_w) >= 4:
            compressed_wall_bars.extend(cur_w)

    # 3. Quiet Dynamic Valleys & Macro-Crescendo Arc
    macro_bar_rms = _compute_macro_bar_rms(yg, sr, beat_times, yd if float(np.max(np.abs(yd))) > 1e-5 else None)
    macro_arc = detect_macro_crescendo_arc(macro_bar_rms, beat_times)
    quiet_valley_bars: list[int] = []
    m_arr = np.asarray(macro_bar_rms, dtype=np.float64)
    pos_m = m_arr[m_arr > 1e-4]
    if pos_m.size >= 8:
        p90_m = float(np.percentile(pos_m, 90))
        val_mask = m_arr < 0.35 * p90_m
        cur_v: list[int] = []
        for m in range(len(m_arr)):
            if val_mask[m]:
                cur_v.append(m)
            else:
                if len(cur_v) >= 6:
                    quiet_valley_bars.extend(cur_v)
                cur_v = []
        if len(cur_v) >= 6:
            quiet_valley_bars.extend(cur_v)

    has_mc = bool(macro_arc.get("has_macro_arc", False))
    active_rules: list[str] = []
    if bass_in_guitar_bars:
        active_rules.append("bass_in_guitar_recovery")
    if solo_guitar_intro_bars:
        active_rules.append("solo_guitar_intro_guard")
    if has_mc:
        active_rules.append("macro_crescendo_climax")
    if compressed_wall_bars:
        active_rules.append("compressed_wall_guitar_rescue")
    if quiet_valley_bars:
        active_rules.append("quiet_valley_sensitivity")

    if has_mc and len(quiet_valley_bars) >= 8:
        archetype = "post_rock_crescendo"
    elif has_mc:
        archetype = "crescendo_rock"
    elif len(compressed_wall_bars) >= max(8, int(0.20 * n_bars)):
        archetype = "wall_of_sound"
    elif len(quiet_valley_bars) >= 8 and len(compressed_wall_bars) >= 4:
        archetype = "dynamic_contrast"
    elif len(bass_in_guitar_bars) >= 12:
        archetype = "bass_misrouted_rock"
    else:
        archetype = "standard_band"

    bg_spans = _bars_to_1idx_spans(bass_in_guitar_bars)
    sgi_spans = _bars_to_1idx_spans(solo_guitar_intro_bars)
    cw_spans = _bars_to_1idx_spans(compressed_wall_bars)
    qv_spans = _bars_to_1idx_spans(quiet_valley_bars)
    mc_climax_spans = _bars_to_1idx_spans(macro_arc.get("climax_bars", [])) if has_mc else []

    summary = {
        "song_archetype": archetype,
        "active_rules": list(active_rules),
        "total_bars": int(n_bars),
        "bass_in_guitar_bar_count": len(bass_in_guitar_bars),
        "bass_in_guitar_spans": [list(sp) for sp in bg_spans],
        "solo_guitar_intro_bar_count": len(solo_guitar_intro_bars),
        "solo_guitar_intro_spans": [list(sp) for sp in sgi_spans],
        "compressed_wall_bar_count": len(compressed_wall_bars),
        "compressed_wall_spans": [list(sp) for sp in cw_spans],
        "quiet_valley_bar_count": len(quiet_valley_bars),
        "quiet_valley_spans": [list(sp) for sp in qv_spans],
        "has_macro_crescendo": has_mc,
        "macro_crescendo_climax_spans": [list(sp) for sp in mc_climax_spans],
    }
    return {
        "song_archetype": archetype,
        "active_rules": active_rules,
        "total_bars": int(n_bars),
        "bass_in_guitar_bars": bass_in_guitar_bars,
        "bass_in_guitar_spans": bg_spans,
        "solo_guitar_intro_bars": solo_guitar_intro_bars,
        "solo_guitar_intro_spans": sgi_spans,
        "compressed_wall_bars": compressed_wall_bars,
        "compressed_wall_spans": cw_spans,
        "quiet_valley_bars": quiet_valley_bars,
        "quiet_valley_spans": qv_spans,
        "macro_crescendo_arc": macro_arc,
        "g_sub160_bar_rms": [float(v) for v in g_sub160_bar_rms],
        "g_sub105_bar_rms": [float(v) for v in g_sub105_bar_rms],
        "summary": summary,
    }


def extract_cqt_notes(
    wav_path: str,
    midi_min: int = 40,
    midi_max: int = 88,
    delta: float = 0.14,
    wait: int = 3,
    polyphonic_chords: bool = True,
    beat_times: np.ndarray = None,
    beat_ticks: np.ndarray = None,
    bass_emphasis: bool = False,
    blend_piano_path: str | None = None,
    lead_blend_piano: bool = False,
    keys_other_blend_path: str | None = None,
    banjo_other_path: str | None = None,
    banjo_mode: bool = False,
    fmin_note: str | None = None,
    n_bins: int | None = None,
    max_chord_notes: int = 2,
    mix_wav: str | None = DEFAULT_MIX_WAV,
    intensity: str = "standard",
    other_hook_path: str | None = None,
    ai_mode: bool = False,
    reclaim_ghost_piano: bool = False,
    reclaim_thumb_bass: bool = False,
    macro_arc: dict | None = None,
    kick_ticks: list[int] | np.ndarray | None = None,
    guitar_target_nps: float | None = None,
    guitar_merge_other: bool = False,
    fold_disabled_keys: bool = False,
    reclaim_drumless_transients: bool = False,
    piano_dominance_gate: bool = True,
    piano_bleed_guard_path: str | None = None,
    out_rescued_audio: dict | None = None,
    guitar_dial: int = DEFAULT_INSTRUMENT_DIAL,
    bass_dial: int = DEFAULT_INSTRUMENT_DIAL,
    guitar_voice: str = "auto",
    beats_per_bar: int = 4,
    allow_ghost_autodetect: bool = True,
    suppress_other_rescue: bool = False,
    _pre_dial_cache: dict | None = None,
) -> list[dict]:
    """
    Backward-compatible CQT dispatcher:
      - Routes `bass_emphasis=True` directly to `bass_charter.extract_bass_f0_notes`.
      - Routes Guitar / Keys CQT calls to `guitar_charter.extract_guitar_cqt_notes`.
    """
    if bass_emphasis:
        return extract_bass_f0_notes(
            wav_path=wav_path,
            midi_min=midi_min,
            midi_max=midi_max,
            delta=delta,
            wait=wait,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            mix_wav=mix_wav,
            intensity=intensity,
            ai_mode=ai_mode,
            macro_arc=macro_arc,
            kick_ticks=kick_ticks,
            guitar_target_nps=guitar_target_nps,
            bass_dial=bass_dial,
            _pre_dial_cache=_pre_dial_cache,
        )
    return extract_guitar_cqt_notes(
        wav_path=wav_path,
        midi_min=midi_min,
        midi_max=midi_max,
        delta=delta,
        wait=wait,
        polyphonic_chords=polyphonic_chords,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        bass_emphasis=False,
        blend_piano_path=blend_piano_path,
        lead_blend_piano=lead_blend_piano,
        keys_other_blend_path=keys_other_blend_path,
        banjo_other_path=banjo_other_path,
        banjo_mode=banjo_mode,
        fmin_note=fmin_note,
        n_bins=n_bins,
        max_chord_notes=max_chord_notes,
        mix_wav=mix_wav,
        intensity=intensity,
        other_hook_path=other_hook_path,
        ai_mode=ai_mode,
        reclaim_ghost_piano=reclaim_ghost_piano,
        reclaim_thumb_bass=reclaim_thumb_bass,
        macro_arc=macro_arc,
        kick_ticks=kick_ticks,
        ghost_detector_fn=(detect_ghost_piano_bleed if allow_ghost_autodetect else None),
        acoustic_bleed_detector_fn=detect_acoustic_guitar_percussion_and_bass_bleed,
        guitar_merge_other=guitar_merge_other,
        fold_disabled_keys=fold_disabled_keys,
        reclaim_drumless_transients=reclaim_drumless_transients,
        piano_dominance_gate=bool(piano_dominance_gate if piano_bleed_guard_path is None else bool(piano_bleed_guard_path)),
        out_rescued_audio=out_rescued_audio,
        guitar_dial=guitar_dial,
        guitar_voice=guitar_voice,
        beats_per_bar=beats_per_bar,
        suppress_other_rescue=suppress_other_rescue,
        _pre_dial_cache=_pre_dial_cache,
    )


def build_5lane_track(
    events: list[dict],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int,
    ch: int,
    medium_mode: str = "quarter",
    is_bass: bool | None = None,
    dial: int = DEFAULT_INSTRUMENT_DIAL,
):
    """
    Backward-compatible 5-lane compiler dispatcher:
      - Routes `PART BASS` (`is_bass=True`, `ch == 2`, or `tk == 2` when `ch != 1`)
        to `bass_charter.build_bass_5lane_track`.
      - Routes `PART GUITAR` to `guitar_charter.build_guitar_5lane_track`.
    """
    use_bass = bool(is_bass) if is_bass is not None else (int(ch) == 2 or (int(tk) == 2 and int(ch) != 1))
    if use_bass:
        return build_bass_5lane_track(
            events=events,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            tk=tk,
            ch=ch,
            medium_mode=medium_mode,
            bass_dial=dial,
        )
    return build_guitar_5lane_track(
        events=events,
        beat_ticks=beat_ticks,
        global_bpm=global_bpm,
        tk=tk,
        ch=ch,
        medium_mode=medium_mode,
        guitar_dial=dial,
    )


def build_5lane_keys_track(
    events: list[dict],
    beat_ticks: np.ndarray,
    global_bpm: float,
    tk: int = 4,
    ch: int = 3,
    keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
    pro_keys_dial: int = DEFAULT_INSTRUMENT_DIAL,
):
    """
    Build 5-Lane PART KEYS track (tk=4, ch=3) following Chapter 15 of the RB3 Customs Book.
    Delegates directly to `keys_and_synths`.
    """
    from keys_and_synths import (
        KeyEvent,
        apply_broken_chord_and_sustain_rules,
        compile_key_events_to_5lane_track,
        map_pro_to_5lane_keys,
    )

    key_events = [
        KeyEvent(
            tick_start=int(ev["tick"]),
            tick_end=int(ev["tick"]) + int(ev["raw_dur"]),
            pitches=list(ev["pitches"]),
            raw_pitches=list(ev["pitches"]),
            attack_rms=float(ev.get("attack_rms", 1.0)),
            riff_cluster_id=ev.get("riff_cluster_id"),
            riff_slot=ev.get("riff_slot"),
            locked_lane=ev.get("locked_lane"),
        )
        for ev in events
    ]
    map_pro_to_5lane_keys(key_events)
    apply_broken_chord_and_sustain_rules(key_events, lambda _t: float(global_bpm), allow_broken_chords=True)
    return compile_key_events_to_5lane_track(
        key_events=key_events,
        beat_ticks=beat_ticks,
        global_bpm=global_bpm,
        tick_to_bpm_fn=lambda _t: float(global_bpm),
        tk=tk,
        ch=ch,
        keys_dial=keys_dial,
        pro_keys_dial=pro_keys_dial,
    )


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Stage 3: Melodic CQT Transcription (Guitar, Bass, Keys) & 4-Difficulty RB3 Chart Compiler"
    )
    parser.add_argument(
        "--stem-dir",
        default=DEFAULT_STEM_DIR,
        help="Path to separated Demucs 6-stem directory",
    )
    parser.add_argument(
        "--mix-wav",
        default=DEFAULT_MIX_WAV,
        help="Path to full-mix WAV for audibility gating",
    )
    parser.add_argument(
        "--grid-out",
        default=DEFAULT_GRID_NPZ,
        help="Path to saved beat grid .npz file",
    )
    parser.add_argument(
        "--midi-out",
        default=DEFAULT_OUTPUT_MID,
        help="Output MIDI path for Format-1 SMF",
    )
    parser.add_argument(
        "--title",
        default=DEFAULT_TITLE,
        help="Song title for Track 0 metadata",
    )
    parser.add_argument(
        "--artist",
        default="",
        help="Optional song artist metadata for chart_hints.json wildcard matching",
    )
    parser.add_argument(
        "--genre",
        default="auto",
        choices=list(VALID_GENRES),
        help="Genre charting preset ('auto' detects folk_banjo vs indie_rock from stem profile)",
    )
    parser.add_argument(
        "--guitar-voice",
        default="auto",
        choices=list(VALID_GUITAR_VOICES),
        help="Orthogonal PART GUITAR voice spotlighting mode (auto, lead_priority, rhythm_pocket, left, right)",
    )
    parser.add_argument(
        "--instruments",
        default="guitar,bass,drums,keys",
        help="Comma-separated instruments to include (e.g. 'guitar,bass,drums,keys')",
    )
    parser.add_argument(
        "--profile",
        default="",
        choices=["", *SUPPORTED_CHART_PROFILES],
        help="Optional v5.4.4 instrument routing profile override",
    )
    parser.add_argument(
        "--parts",
        default=None,
        help="Optional explicit active parts list override (e.g. 'guitar,bass,drums')",
    )
    parser.add_argument(
        "--input-dir",
        default="",
        help="Optional playtest input directory containing a local chart_hints.json",
    )
    parser.add_argument(
        "--hints-json",
        default="",
        help="Optional explicit path to a chart_hints.json file",
    )
    parser.add_argument(
        "--no-auto-skip-empty",
        action="store_true",
        help="Disable automatic skipping of silent/empty stems (such as empty piano.wav)",
    )
    parser.add_argument(
        "--force-keys",
        action="store_true",
        help="Force inclusion of PART KEYS even if piano.wav is quiet or flagged as ghost piano",
    )
    parser.add_argument(
        "--no-keys",
        action="store_true",
        help="Explicitly disable PART KEYS without forcing guitar_merge_other",
    )
    parser.add_argument(
        "--no-guitar",
        action="store_true",
        help="Explicitly disable PART GUITAR (including SynthMirror)",
    )
    parser.add_argument(
        "--no-drums",
        action="store_true",
        help="Explicitly disable PART DRUMS and suppress kick ducking",
    )
    parser.add_argument(
        "--keys-mode",
        default="",
        choices=["", "standard", "two_handed_boost", "synth_lead", "disabled"],
        help="Explicit PART KEYS mode override (forwarded from SongChartJob / AI Song Advisor)",
    )
    parser.add_argument(
        "--bass-mode",
        default="",
        choices=["", "standard", "rhythm_split", "disabled"],
        help="Explicit PART BASS mode override (forwarded from SongChartJob / AI Song Advisor)",
    )
    parser.add_argument(
        "--guitar-merge-other",
        action="store_true",
        help="Explicitly fold audible other.wav guitar riffs into PART GUITAR",
    )
    parser.add_argument(
        "--synth-to-guitar",
        action="store_true",
        help="Explicitly enable SynthMirror onto PART GUITAR",
    )
    parser.add_argument(
        "--lead-blend-piano",
        action="store_true",
        help="Force gap-gated blend of piano.wav into PART GUITAR",
    )
    parser.add_argument(
        "--banjo-mode",
        action="store_true",
        help="Force Banjo-Lead Priority Mode on PART GUITAR",
    )
    parser.add_argument(
        "--intensity",
        default="standard",
        choices=["chill", "standard", "technical"],
        help="Auto-calibrating onset density target ('chill'=0.82x, 'standard'=1.0x, 'technical'=1.20x)",
    )
    parser.add_argument(
        "--ai-mode",
        default="auto",
        choices=["auto", "on", "off"],
        help="AI / vocal-ducked track compensation mode ('auto', 'on', 'off')",
    )
    parser.add_argument(
        "--refresh-drums",
        action="store_true",
        help="Force re-running v5.0 detect_multiband_drums while reusing cached beat_times from --grid-out",
    )
    parser.add_argument(
        "--allow-bass-guitar-crossover",
        action="store_true",
        help="Opt-in Guitar-to-Bass rest crossover (disabled by default in v5.4.2 so bass rests stay silent)",
    )
    parser.add_argument(
        "--no-bass-drought-companion",
        action="store_true",
        help="Disable v5.4.3 Long-Drought Bass Companion & Upper-Neck Recovery",
    )
    parser.add_argument(
        "--bass-companion-mode",
        default="off",
        choices=["auto", "mid_only", "off"],
        help=(
            "Controls PART BASS Long-Drought Companion behavior: 'off' (default, authentic bass + upper-neck & sub-105Hz "
            "misroute recovery only, zero guitar borrowing), 'mid_only' (zero intro borrowing, mid-song companion only), "
            "or 'auto' (intro + mid-song companion, respects solo_guitar_intro_guard)"
        ),
    )
    parser.add_argument(
        "--rhythm-track",
        action="store_true",
        default=False,
        help=(
            "Opt-in native Clone Hero / YARG PART RHYTHM 5-fret second-guitar track "
            "(pure stereo counter-voice auto-gated on guitar.wav, or explicit --rhythm-guitar-wav; "
            "ignored on --target rb3)"
        ),
    )
    parser.add_argument(
        "--rhythm-guitar-wav",
        default=None,
        help=(
            "Optional explicit isolated rhythm guitar stem WAV (e.g., DeFormer ac_guitar.wav) "
            "for PART RHYTHM when --rhythm-track is enabled"
        ),
    )
    parser.add_argument(
        "--deformer-guitar-mode",
        default="smart_handoff",
        choices=("smart_handoff", "dual", "combined"),
        help=(
            "Guitar routing mode when DeFormer 12-stem granular WAVs (e_guitar.wav + ac_guitar.wav) "
            "are present: 'smart_handoff' (default, clean single-guitar bar-boundary backbone/handoff), "
            "'dual' (e_guitar lead + ac_guitar rhythm), or 'combined' (summed canonical guitar.wav)"
        ),
    )
    parser.add_argument(
        "--disable-transkun",
        action="store_true",
        default=False,
        help="Bypass Transkun piano MIDI transcription in Stage 3 (used by Ensemble Mode when piano is inactive).",
    )
    parser.add_argument(
        "--dial",
        type=int,
        default=None,
        help="Global difficulty dial (1..10, default 5) applied to instruments without an explicit --<inst>-dial",
    )
    parser.add_argument(
        "--guitar-dial",
        type=int,
        default=None,
        help="PART GUITAR difficulty dial (1..10, default 5)",
    )
    parser.add_argument(
        "--bass-dial",
        type=int,
        default=None,
        help="PART BASS difficulty dial (1..10, default 5)",
    )
    parser.add_argument(
        "--drums-dial",
        type=int,
        default=None,
        help="PART DRUMS / PART DRUMS_2X difficulty dial (1..10, default 5)",
    )
    parser.add_argument(
        "--keys-dial",
        type=int,
        default=None,
        help="5-Lane PART KEYS difficulty dial (1..10, default 5)",
    )
    parser.add_argument(
        "--pro-keys-dial",
        type=int,
        default=None,
        help="25-Key Pro Keys (PART REAL_KEYS_X/H/M/E) difficulty dial (1..10, default 5)",
    )
    parser.add_argument(
        "--auto-polish",
        dest="auto_polish",
        action="store_true",
        default=False,
        help="Enable Human-Feel Coach pre-reducer Riff-Locking & Biomechanical Micro-Stutter Smoothing",
    )
    parser.add_argument(
        "--no-auto-polish",
        dest="auto_polish",
        action="store_false",
        help="Disable Human-Feel Coach auto-polish pass",
    )
    parser.add_argument(
        "--auto-dial",
        action="store_true",
        default=False,
        help="Enable closed-loop single-step instrument dial calibration (Phantom Grind / Missing Hooks / Bass Blandness)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        default=False,
        help="Benchmark mode: exempt benchmark_exempt chart_hints.json entries so official B01..B10 baselines remain isolated",
    )
    parser.add_argument(
        "--orchestral-drums",
        action="store_true",
        default=False,
        help="Opt-in DED-80 orchestral percussion classifier + HPSS other.wav fold-in + sliding-window gate",
    )
    parser.add_argument(
        "--group-play-drums",
        action="store_true",
        default=False,
        help="Opt-in Group-Play Percussion Assist & Pro-Drums Groove Smoother for orchestral/ballad tracks",
    )
    parser.add_argument(
        "--target",
        default=DEFAULT_OUTPUT_TARGET,
        choices=list(VALID_OUTPUT_TARGETS),
        help="MIDI output target ecosystem: 'rb3' (default strict RB3/Magma + YARG-safe), 'yarg' (+ [ld_range_shift]), or 'clonehero' (+ EVENTS lyrics)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open Pytakt Piano Roll viewer after writing MIDI",
    )
    return parser.parse_args(argv)


def _reassign_track_events(track_el: EventList, new_tk: int, new_ch: int) -> EventList:
    out_evs = []
    for ev in track_el:
        ev.tk = int(new_tk)
        if hasattr(ev, "ch"):
            ev.ch = int(new_ch)
        out_evs.append(ev)
    return EventList(out_evs, duration=getattr(track_el, "duration", 0))


def coordinate_band_overdrive_and_unisons(
    built_tracks_by_inst: dict[str, EventList],
    beat_ticks: np.ndarray | None = None,
    pro_keys_tracks: dict[str, EventList] | None = None,
    ticks_per_measure: int = TICKS_PER_MEASURE,
) -> tuple[dict[str, EventList], dict]:
    """
    Part 3.5 — Master Band Unison & Overdrive Coordinator (v5.7.0, Meter-Aware):
      Coordinates Overdrive (`MIDI 116`) across active instrument tracks
      (`PART GUITAR`, `PART BASS`, `PART DRUMS`, `PART KEYS` + `PART REAL_KEYS_X`)
      using dynamic `ticks_per_measure` (`1440` in `3/4`/`6/8`, `1920` in `4/4`, `960` in `2/4`).
    """
    bar_ticks = max(2 * TICKS_PER_BEAT, int(ticks_per_measure))
    beats_per_bar_od = max(2.0, float(bar_ticks) / float(TICKS_PER_BEAT))
    primary_order = [ik for ik in ("guitar", "rhythm", "bass", "drums", "keys") if ik in built_tracks_by_inst]
    if not primary_order:
        return built_tracks_by_inst, {"unison_bars": [], "solo_bars_by_inst": {}, "counts_by_inst": {}}

    max_tick = (
        int(beat_ticks[-1])
        if (beat_ticks is not None and len(beat_ticks) > 0)
        else max((int(getattr(trk, "duration", 0)) for trk in built_tracks_by_inst.values()), default=0)
    )
    total_measures = max(1, max_tick // bar_ticks)
    if total_measures >= 20:
        solo_cutoff_bar = max(3, total_measures - 8)
        unison_cutoff_bar = max(3, total_measures - 12)
    else:
        solo_cutoff_bar = max(2, total_measures - 1)
        unison_cutoff_bar = max(2, total_measures - 2)

    bar_onsets: dict[str, dict[int, int]] = {ik: {} for ik in primary_order}
    tk_ch_by_inst: dict[str, tuple[int, int]] = {}
    default_ch = {"guitar": 1, "rhythm": 4, "bass": 2, "drums": 10, "keys": 3}
    drum_blocked_bars: set[int] = set()

    for idx_i, ik in enumerate(primary_order, start=1):
        trk = built_tracks_by_inst[ik]
        found_tk = idx_i
        found_ch = default_ch.get(ik, 1)
        onset_ticks_by_m: dict[int, set[int]] = {}
        for ev in trk:
            if hasattr(ev, "tk"):
                found_tk = int(ev.tk)
            if hasattr(ev, "ch"):
                found_ch = int(ev.ch)
            if isinstance(ev, NoteEvent):
                p = int(ev.n)
                t0 = int(ev.t)
                m_idx = t0 // bar_ticks
                if 96 <= p <= 100 and 0 <= m_idx < total_measures:
                    onset_ticks_by_m.setdefault(m_idx, set()).add(t0)
                elif ik == "drums" and (p == 103 or 120 <= p <= 124):
                    m_end = max(m_idx, (t0 + max(1, int(ev.L)) - 1) // bar_ticks)
                    for mb in range(max(0, m_idx - 1), min(total_measures, m_end + 2)):
                        drum_blocked_bars.add(mb)
        tk_ch_by_inst[ik] = (found_tk, found_ch)
        for m_idx, t_set in onset_ticks_by_m.items():
            bar_onsets[ik][m_idx] = len(t_set)

    target_count: dict[str, int] = {}
    active_bars_by_inst: dict[str, list[int]] = {}
    for ik in primary_order:
        act_m = [m for m in range(2, solo_cutoff_bar) if bar_onsets[ik].get(m, 0) >= 2]
        if not act_m:
            act_m = [m for m in range(2, solo_cutoff_bar) if bar_onsets[ik].get(m, 0) >= 1]
        active_bars_by_inst[ik] = act_m
        if not act_m:
            target_count[ik] = 0
        else:
            # ~1 phrase per 40 active beats
            est = int(round((beats_per_bar_od * len(act_m)) / 40.0))
            max_cap = max(1, min(10, max(1, (solo_cutoff_bar - 2) // 5)))
            target_count[ik] = max(1, min(max_cap, est))

    assigned_by_inst: dict[str, set[int]] = {ik: set() for ik in primary_order}
    occupied_bars: set[int] = set()
    unison_bars_chosen: list[int] = []

    if len(primary_order) == 1:
        ik0 = primary_order[0]
        act_m = [
            m for m in active_bars_by_inst[ik0]
            if not (ik0 == "drums" and m in drum_blocked_bars)
        ]
        n_want = target_count[ik0]
        if act_m and n_want > 0:
            bounds = np.linspace(0, len(act_m), n_want + 1, dtype=int)
            for w_i in range(n_want):
                seg = act_m[int(bounds[w_i]) : max(int(bounds[w_i]) + 1, int(bounds[w_i + 1]))]
                cands = [
                    m for m in seg
                    if m not in occupied_bars
                    and all(abs(m - pm) >= 4 for pm in assigned_by_inst[ik0])
                ]
                if not cands:
                    cands = [
                        m for m in act_m
                        if m not in occupied_bars
                        and all(abs(m - pm) >= 3 for pm in assigned_by_inst[ik0])
                    ]
                if cands:
                    best_m = max(
                        cands,
                        key=lambda m: (
                            bar_onsets[ik0].get(m, 0) - (2.5 if (ik0 == "drums" and m >= 8 and m % 4 == 0) else 0.0),
                            -m,
                        ),
                    )
                    assigned_by_inst[ik0].add(best_m)
                    occupied_bars.add(best_m)
    else:
        # Identify valid Full-Band (or core Guitar+Bass+Drums subset when optional Keys/Rhythm < 2 notes) Unison candidate measures
        unison_cands: dict[int, tuple[list[str], float]] = {}
        opt_unison_parts = {"keys", "rhythm"}
        core_unison_parts = [ik for ik in primary_order if ik not in opt_unison_parts]
        for m in range(2, unison_cutoff_bar):
            if "drums" in primary_order and m in drum_blocked_bars:
                continue
            if all(bar_onsets[ik].get(m, 0) >= 2 for ik in primary_order):
                parts = list(primary_order)
            elif (
                len(core_unison_parts) >= 3
                and all(bar_onsets[ik].get(m, 0) >= 2 for ik in core_unison_parts)
            ):
                parts = [
                    ik
                    for ik in primary_order
                    if (ik not in opt_unison_parts) or (bar_onsets[ik].get(m, 0) >= 2)
                ]
            else:
                continue
            fill_pen = 4.0 if ("drums" in parts and (m >= 8 and m % 4 == 0)) else 0.0
            full_bonus = 4.0 if len(parts) == len(primary_order) else 0.0
            score_u = float(sum(bar_onsets[ik].get(m, 0) for ik in parts)) + full_bonus - fill_pen
            unison_cands[m] = (parts, score_u)

        all_act_union = sorted({m for ik in primary_order for m in active_bars_by_inst[ik]})
        first_bar = all_act_union[0] if all_act_union else 2
        max_tgt = max((target_count[ik] for ik in primary_order), default=0)
        n_unison_slots = min(len(unison_cands), max(1, (max_tgt + 1) // 2)) if unison_cands and max_tgt > 0 else 0

        # Step 1: Select evenly spaced Unison anchors across [first_bar, unison_cutoff_bar)
        # leaving gap windows between them for strictly non-overlapping Single-Instrument phrases
        if n_unison_slots > 0:
            u_sorted = sorted(unison_cands.keys())
            u_bounds = np.linspace(first_bar, max(first_bar + 1, unison_cutoff_bar), n_unison_slots + 1, dtype=int)
            for s_idx in range(n_unison_slots):
                w_lo = int(u_bounds[s_idx])
                w_hi = max(w_lo + 1, int(u_bounds[s_idx + 1]))
                in_win = [
                    m for m in u_sorted
                    if w_lo <= m < w_hi
                    and all(abs(m - pu) >= max(5, len(primary_order) + 2) for pu in unison_bars_chosen)
                ]
                if not in_win:
                    in_win = [
                        m for m in u_sorted
                        if all(abs(m - pu) >= max(5, len(primary_order) + 2) for pu in unison_bars_chosen)
                    ]
                if in_win:
                    best_u = max(in_win, key=lambda m: (unison_cands[m][1], -abs(m - (w_lo + w_hi) // 2)))
                    unison_bars_chosen.append(best_u)
                    occupied_bars.add(best_u)
                    for ik_p in unison_cands[best_u][0]:
                        assigned_by_inst[ik_p].add(best_u)
            unison_bars_chosen.sort()

        # Step 2: Interleave strictly non-overlapping Single-Instrument phrases in the gap windows
        # between Unison anchors (and before the first / after the last Unison up to solo_cutoff_bar)
        gap_anchors = [first_bar - 1] + unison_bars_chosen + [solo_cutoff_bar]
        for g_idx in range(len(gap_anchors) - 1):
            g_lo = max(2, gap_anchors[g_idx] + (2 if g_idx > 0 else 1))
            g_hi = min(solo_cutoff_bar, gap_anchors[g_idx + 1] - (1 if g_idx + 1 < len(gap_anchors) - 1 else 0))
            if g_hi <= g_lo:
                continue
            rot_order = primary_order[g_idx % len(primary_order) :] + primary_order[: g_idx % len(primary_order)]
            for ik in rot_order:
                if len(assigned_by_inst[ik]) >= target_count[ik]:
                    continue
                cands_s = [
                    m for m in range(g_lo, g_hi)
                    if m not in occupied_bars
                    and bar_onsets[ik].get(m, 0) >= 2
                    and not (ik == "drums" and m in drum_blocked_bars)
                    and all(abs(m - pm) >= 4 for pm in assigned_by_inst[ik])
                ]
                if cands_s:
                    best_s = max(
                        cands_s,
                        key=lambda m: (
                            bar_onsets[ik].get(m, 0) - (3.0 if (ik == "drums" and m >= 8 and m % 4 == 0) else 0.0),
                            -min((abs(m - ob) for ob in occupied_bars), default=0) * -0.1,
                        ),
                    )
                    assigned_by_inst[ik].add(best_s)
                    occupied_bars.add(best_s)

        # Step 3: Top-up any instrument still short of target_count on remaining free bars < solo_cutoff_bar
        for ik in primary_order:
            while len(assigned_by_inst[ik]) < target_count[ik]:
                min_notes_req = 2 if len(assigned_by_inst[ik]) > 0 else 1
                cands_extra = [
                    m for m in range(2, solo_cutoff_bar)
                    if m not in occupied_bars
                    and bar_onsets[ik].get(m, 0) >= min_notes_req
                    and not (ik == "drums" and m in drum_blocked_bars)
                    and all(abs(m - pm) >= 4 for pm in assigned_by_inst[ik])
                ]
                if not cands_extra:
                    break
                # Spread evenly into largest gap of this instrument's phrases
                existing_sorted = sorted(assigned_by_inst[ik])
                best_extra = max(
                    cands_extra,
                    key=lambda m: (
                        min((abs(m - pm) for pm in existing_sorted), default=12) * 0.5
                        + bar_onsets[ik].get(m, 0)
                        - (3.0 if (ik == "drums" and m >= 8 and m % 4 == 0) else 0.0)
                    ),
                )
                assigned_by_inst[ik].add(best_extra)
                occupied_bars.add(best_extra)

    # Rewrite MIDI 116 events across all active primary tracks
    updated_tracks = dict(built_tracks_by_inst)
    for ik in primary_order:
        trk = built_tracks_by_inst[ik]
        tk_cur, ch_cur = tk_ch_by_inst[ik]
        kept_evs = [
            ev for ev in trk
            if not (isinstance(ev, NoteEvent) and int(ev.n) == int(PITCH_OVERDRIVE))
        ]
        for m in sorted(assigned_by_inst[ik]):
            kept_evs.append(
                NoteEvent(
                    t=int(m * bar_ticks),
                    n=PITCH_OVERDRIVE,
                    L=bar_ticks,
                    v=NOTE_VELOCITY,
                    tk=tk_cur,
                    ch=ch_cur,
                )
            )
        kept_evs.sort(
            key=lambda e: (int(e.t), 0 if not isinstance(e, NoteEvent) else 1, int(getattr(e, "n", 0)))
        )
        updated_tracks[ik] = EventList(kept_evs, duration=int(getattr(trk, "duration", max_tick)))

    # Keep PART KEYS and PART REAL_KEYS_X Overdrive (MIDI 116) 100% tick-identical
    if "keys" in assigned_by_inst and pro_keys_tracks and "PART REAL_KEYS_X" in pro_keys_tracks:
        rkx_trk = pro_keys_tracks["PART REAL_KEYS_X"]
        rkx_tk = 1
        rkx_ch = 3
        for ev in rkx_trk:
            if hasattr(ev, "tk"):
                rkx_tk = int(ev.tk)
            if hasattr(ev, "ch"):
                rkx_ch = int(ev.ch)
            break
        rkx_kept = [
            ev for ev in rkx_trk
            if not (isinstance(ev, NoteEvent) and int(ev.n) == int(PITCH_OVERDRIVE))
        ]
        for m in sorted(assigned_by_inst["keys"]):
            rkx_kept.append(
                NoteEvent(
                    t=int(m * bar_ticks),
                    n=PITCH_OVERDRIVE,
                    L=bar_ticks,
                    v=NOTE_VELOCITY,
                    tk=rkx_tk,
                    ch=rkx_ch,
                )
            )
        rkx_kept.sort(
            key=lambda e: (int(e.t), 0 if not isinstance(e, NoteEvent) else 1, int(getattr(e, "n", 0)))
        )
        pro_keys_tracks["PART REAL_KEYS_X"] = EventList(
            rkx_kept, duration=int(getattr(rkx_trk, "duration", max_tick))
        )

    solo_bars_by_inst = {
        ik: sorted(m for m in assigned_by_inst[ik] if m not in set(unison_bars_chosen))
        for ik in primary_order
    }
    stats = {
        "unison_bars": sorted(unison_bars_chosen),
        "solo_bars_by_inst": solo_bars_by_inst,
        "counts_by_inst": {ik: len(assigned_by_inst[ik]) for ik in primary_order},
    }
    return updated_tracks, stats


def detect_asymmetric_stereo_other_lead(
    stem_info: dict,
    other_wav: str | None,
    guitar_voice: str = "auto",
    sr: int = CQT_SR,
) -> dict:
    """
    Detect when `guitar.wav` is near-silent (< 0.005 RMS) while stereo `other.wav` carries
    a strongly asymmetric panned lead voice (e.g., Left clavinet vs Right horn/comping),
    returning `{"use_stereo_other_lead": bool, "lead_side": str, ...}`.
    """
    res = {
        "use_stereo_other_lead": False,
        "lead_side": "",
        "lr_corr": 1.0,
        "left_wins": 0,
        "right_wins": 0,
        "total_wins": 0,
    }
    if str(guitar_voice or "auto").strip().lower() != "auto":
        return res
    g_rms_cur = float(stem_info.get("guitar", {}).get("rms", 0.0))
    o_rms_cur = float(stem_info.get("other", {}).get("rms", 0.0))
    if not (
        other_wav
        and os.path.exists(other_wav)
        and g_rms_cur < 0.005
        and o_rms_cur >= max(0.025, 4.0 * max(g_rms_cur, 1e-6))
    ):
        return res

    _, _, o_st_probe = build_stereo_spotlight_guitar_signal(other_wav, sr=sr)
    o_tot_w = int(o_st_probe.get("total_wins", 0))
    o_lw = int(o_st_probe.get("left_wins", 0))
    o_rw = int(o_st_probe.get("right_wins", 0))
    o_dom = max(o_lw, o_rw)
    o_sub = min(o_lw, o_rw)
    lr_corr = float(o_st_probe.get("lr_corr", 1.0))
    res.update({
        "lr_corr": lr_corr,
        "left_wins": o_lw,
        "right_wins": o_rw,
        "total_wins": o_tot_w,
    })
    if (
        bool(o_st_probe.get("is_stereo_split", False))
        and lr_corr < 0.70
        and o_tot_w >= 20
        and o_dom >= 2.5 * max(o_sub, 1)
        and (float(o_dom) / float(max(o_tot_w, 1))) >= 0.45
    ):
        res["use_stereo_other_lead"] = True
        res["lead_side"] = "left" if o_lw > o_rw else "right"
    return res


def _compile_stage3_guitar(ctx: dict, build_headers_fn) -> None:
    """Extract, solve, polish, auto-dial, and compile Stage 3 PART GUITAR."""
    args = ctx["args"]
    routing = ctx["routing"]
    stem_info = ctx["stem_info"]
    preset = ctx["preset"]
    beat_times = ctx["beat_times"]
    beat_ticks = ctx["beat_ticks"]
    global_bpm = ctx["global_bpm"]
    kick_ticks_arr = ctx["kick_ticks_arr"]
    guitar_wav = ctx["guitar_wav"]
    piano_wav = ctx["piano_wav"]
    other_wav = ctx["other_wav"]
    bass_wav = ctx["bass_wav"]
    g_dial = ctx["g_dial"]
    b_dial = ctx["b_dial"]
    use_ai_mode = ctx["use_ai_mode"]
    is_ghost_piano = ctx["is_ghost_piano"]
    reclaim_ghost_into_guitar = bool(ctx.get("reclaim_ghost_into_guitar", is_ghost_piano))
    is_acoustic_thumb_bass = ctx["is_acoustic_thumb_bass"]
    use_banjo_mode = ctx["use_banjo_mode"]
    use_piano_blend = ctx["use_piano_blend"]
    medium_mode = ctx["medium_mode"]
    emit_yarg_ld = ctx["emit_yarg_ld"]
    use_auto_polish = ctx["use_auto_polish"]
    use_auto_dial = ctx["use_auto_dial"]
    polish_summary_by_inst = ctx["polish_summary_by_inst"]
    auto_dial_adjustments = ctx["auto_dial_adjustments"]
    active_insts = ctx["active_insts"]
    track_headers = ctx["track_headers"]
    tk_lookup = ctx["tk_lookup"]
    built_tracks_by_inst = ctx["built_tracks_by_inst"]
    raw_guitar_events_for_bass = ctx["raw_guitar_events_for_bass"]
    rescued_gtr_box = ctx["rescued_gtr_box"]
    guitar_playable_gems = ctx["guitar_playable_gems"]
    song_dur_est = ctx["song_dur_est"]
    use_rhythm_split = ctx["use_rhythm_split"]
    upper_evs = ctx["upper_evs"]
    guitar_bar_chroma = None
    guitar_events: list[dict] = []
    guitar_stats: dict = {}
    guitar_track = None
    ctx["stereo_other_lead_transcribed"] = False
    if "guitar" in tk_lookup:
        g_tk, g_ch = tk_lookup["guitar"]
        gtr_src_wav = guitar_wav
        gtr_voice_eff = str(routing.get("guitar_voice", "auto"))
        _raw_df_g = has_raw_deformer_granular_stems(args.stem_dir)
        suppress_other_for_synth_keys = bool(
            _raw_df_g
            or (
                routing["keys_mode"] == "synth_lead"
                and not routing["guitar_merge_other"]
                and not routing["fold_disabled_keys_into_guitar"]
                and not use_banjo_mode
            )
        )
        gtr_other_hook: str | None = None if suppress_other_for_synth_keys else other_wav
        if use_rhythm_split:
            mode_desc = "Dual-Guitar Upper Voice (Lead/Melody & Top Voicings)"
            guitar_events = upper_evs
        else:
            st_other_res = (
                {"use_stereo_other_lead": False}
                if _raw_df_g
                else detect_asymmetric_stereo_other_lead(
                    stem_info=stem_info,
                    other_wav=other_wav,
                    guitar_voice=gtr_voice_eff,
                    sr=CQT_SR,
                )
            )
            if st_other_res["use_stereo_other_lead"]:
                gtr_src_wav = other_wav
                gtr_voice_eff = str(st_other_res["lead_side"])
                gtr_other_hook = None
                ctx["stereo_other_lead_transcribed"] = True
                print(
                    f"  [StereoOtherLead] PART GUITAR: routing asymmetric stereo other.wav "
                    f"({gtr_voice_eff} {st_other_res['left_wins']}L/{st_other_res['right_wins']}R, "
                    f"corr={st_other_res['lr_corr']:.3f}) directly to PART GUITAR",
                    flush=True,
                )
            mode_desc = (
                "Asymmetric Stereo Other-Lead Recovery"
                if ctx["stereo_other_lead_transcribed"]
                else (
                    "Banjo-Lead Priority Mode"
                    if use_banjo_mode
                    else (
                        "Folded Disabled-Keys + Guitar/Other Composite"
                        if routing["fold_disabled_keys_into_guitar"]
                        else (
                            "Reclaimed Ghost-Piano + Guitar Stem"
                            if reclaim_ghost_into_guitar
                            else ("Gap-Gated Piano Hook Blend" if use_piano_blend else "Pure Guitar Stem")
                        )
                    )
                )
            )
            if routing["guitar_merge_other"] and not ctx["stereo_other_lead_transcribed"]:
                mode_desc += " + Windowed Other Rescue"
            if routing["reclaim_drumless_transients"]:
                mode_desc += " + Reclaimed Drumless Pick Transients"
            if is_acoustic_thumb_bass:
                mode_desc += " + Reclaimed Acoustic Thumb-Bass"
            if use_ai_mode:
                mode_desc += " + AI Anti-Ducking & Rhythm Pocket"
            print(f"Transcribing PART GUITAR (tk={g_tk}, ch={g_ch} | {mode_desc}, Medium={medium_mode}, Intensity={args.intensity})...", flush=True)
            piano_guard_p = (
                piano_wav
                if (
                    "keys" in tk_lookup
                    and not is_ghost_piano
                    and not routing["fold_disabled_keys_into_guitar"]
                    and os.path.exists(piano_wav)
                )
                else None
            )
            guitar_cqt_kwargs = {
                "wav_path": gtr_src_wav,
                "midi_min": 36,
                "midi_max": 88,
                "delta": preset["guitar_delta"],
                "wait": preset["guitar_wait"],
                "polyphonic_chords": True,
                "beat_times": beat_times,
                "beat_ticks": beat_ticks,
                "bass_emphasis": False,
                "blend_piano_path": piano_wav if use_piano_blend else None,
                "lead_blend_piano": use_piano_blend,
                "banjo_other_path": other_wav if use_banjo_mode else None,
                "banjo_mode": use_banjo_mode,
                "max_chord_notes": 2,
                "mix_wav": args.mix_wav,
                "intensity": args.intensity,
                "other_hook_path": gtr_other_hook,
                "ai_mode": use_ai_mode,
                "reclaim_ghost_piano": reclaim_ghost_into_guitar,
                "reclaim_thumb_bass": is_acoustic_thumb_bass,
                "guitar_merge_other": routing["guitar_merge_other"] and not ctx["stereo_other_lead_transcribed"],
                "fold_disabled_keys": routing["fold_disabled_keys_into_guitar"],
                "reclaim_drumless_transients": routing["reclaim_drumless_transients"],
                "piano_dominance_gate": (piano_guard_p is not None),
                "out_rescued_audio": rescued_gtr_box,
                "guitar_dial": g_dial,
                "bass_dial": b_dial,
                "guitar_voice": gtr_voice_eff,
                "beats_per_bar": int(ctx.get("beats_per_bar", 4)),
                "allow_ghost_autodetect": (not bool(args.force_keys or (routing["keys_enabled"] is True))),
                "suppress_other_rescue": suppress_other_for_synth_keys,
                "_pre_dial_cache": {},
            }
            guitar_events = extract_cqt_notes(**guitar_cqt_kwargs)
            ai_pocket_anchors_cached = None
            if use_ai_mode and os.path.exists(bass_wav):
                ai_pocket_anchors_cached = extract_ai_guitar_pocket_anchors(
                    bass_wav=bass_wav,
                    delta=preset["bass_delta"],
                    wait=preset["bass_wait"],
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    mix_wav=args.mix_wav,
                    intensity=args.intensity,
                    kick_ticks=kick_ticks_arr,
                    reclaim_ghost_piano=reclaim_ghost_into_guitar,
                )
                guitar_events, pocket_cnt, pocket_bars = synthesize_ai_rhythm_pocket(
                    guitar_events,
                    ai_pocket_anchors_cached,
                    ticks_per_beat=TICKS_PER_BEAT,
                    beat_times=beat_times,
                    kick_ticks=kick_ticks_arr,
                )
                if pocket_cnt > 0:
                    guitar_events = enforce_riff_consistency(
                        guitar_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role="guitar"
                    )
                    print(
                        f"  [AIMode] PART GUITAR: synthesized {pocket_cnt} Rhythm Pocket root-chug notes "
                        f"across {pocket_bars} vocal-ducked measures",
                        flush=True,
                    )

        if use_rhythm_split:
            print(f"Transcribing PART GUITAR (tk={g_tk}, ch={g_ch} | {mode_desc}, Medium={medium_mode}, Intensity={args.intensity})...", flush=True)

        raw_guitar_events_for_bass = [
            dict(ev, pitches=list(ev.get("pitches", [60]))) for ev in guitar_events
        ]
        bar_ticks_g = int(ctx.get("bar_ticks", TICKS_PER_MEASURE))
        guitar_bar_chroma = None
        if use_auto_polish and guitar_events:
            y_g_ch = rescued_gtr_box.get("y_guitar_composite")
            sr_g_ch = rescued_gtr_box.get("sr", CQT_SR)
            g_ch_src = (y_g_ch, sr_g_ch) if (y_g_ch is not None and len(y_g_ch) >= 4096) else guitar_wav
            guitar_bar_chroma = compute_bar_synchronous_chroma(
                g_ch_src,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                total_ticks=int(beat_ticks[-1]) if len(beat_ticks) > 0 else None,
                ticks_per_measure=bar_ticks_g,
            )
        min_fg_gtr = (
            int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
            if len(beat_times) >= 2 and float(beat_times[-1]) > HARD_MIN_FIRST_GEM_SEC
            else 0
        )
        track0_bpm_fn_g = make_track0_tick_to_bpm_fn(beat_times, global_bpm)
        guitar_track, guitar_hopos, guitar_force_strums, guitar_stats = build_guitar_5lane_track(
            guitar_events,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            tk=g_tk,
            ch=g_ch,
            medium_mode=medium_mode,
            guitar_dial=g_dial,
            auto_polish=use_auto_polish,
            emit_ld_range_shift=emit_yarg_ld,
            audio_chroma=guitar_bar_chroma,
            ticks_per_measure=bar_ticks_g,
            tick_to_bpm_fn=track0_bpm_fn_g,
            min_first_gem_tick=min_fg_gtr,
        )
        explicit_dials_set = set(routing.get("explicit_dials", []))
        if (
            use_auto_dial
            and guitar_events
            and getattr(args, "dial", None) is None
            and getattr(args, "guitar_dial", None) is None
            and "GUITAR" not in explicit_dials_set
        ):
            n_4bar_wins_g = max(4, (int(beat_ticks[-1]) // bar_ticks_g) // 4) if len(beat_ticks) > 0 else 20
            g_win_rms = _fast_stem_window_rms(gtr_src_wav, n_4bar_wins_g)
            if g_win_rms is None:
                g_win_rms = stem_info.get(
                    "other" if ctx.get("stereo_other_lead_transcribed") else "guitar", {}
                ).get("win_rms", [])
            o_win_rms = (
                []
                if ctx.get("stereo_other_lead_transcribed")
                else _fast_stem_window_rms(other_wav, n_4bar_wins_g)
            )
            if o_win_rms is None:
                o_win_rms = stem_info.get("other", {}).get("win_rms", [])
            g_exp_notes = [
                ev for ev in guitar_track if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100
            ]
            new_g_dial, g_dial_reason = calibrate_instrument_dial_closed_loop(
                stem_rms_env=g_win_rms,
                other_rms_env=o_win_rms,
                compiled_events=g_exp_notes,
                current_dial=g_dial,
                instrument="GUITAR",
                duration_sec=song_dur_est,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                ticks_per_measure=bar_ticks_g,
            )
            if new_g_dial != g_dial:
                auto_dial_adjustments.append(
                    {"instrument": "GUITAR", "old_dial": g_dial, "new_dial": new_g_dial, "reason": g_dial_reason}
                )
                print(
                    f"  [AutoDial] PART GUITAR: stepped dial {g_dial} -> {new_g_dial} ({g_dial_reason})",
                    flush=True,
                )
                g_dial = new_g_dial
                routing["guitar_dial"] = g_dial
                if not use_rhythm_split:
                    guitar_cqt_kwargs["guitar_dial"] = g_dial
                    guitar_events = extract_cqt_notes(**guitar_cqt_kwargs)
                    if use_ai_mode and os.path.exists(bass_wav):
                        ai_pocket_anchors_re = (
                            ai_pocket_anchors_cached
                            if ai_pocket_anchors_cached is not None
                            else extract_ai_guitar_pocket_anchors(
                                bass_wav=bass_wav,
                                delta=preset["bass_delta"],
                                wait=preset["bass_wait"],
                                beat_times=beat_times,
                                beat_ticks=beat_ticks,
                                mix_wav=args.mix_wav,
                                intensity=args.intensity,
                                kick_ticks=kick_ticks_arr,
                                reclaim_ghost_piano=reclaim_ghost_into_guitar,
                            )
                        )
                        guitar_events, pocket_cnt_re, pocket_bars_re = synthesize_ai_rhythm_pocket(
                            guitar_events,
                            ai_pocket_anchors_re,
                            ticks_per_beat=TICKS_PER_BEAT,
                            beat_times=beat_times,
                            kick_ticks=kick_ticks_arr,
                        )
                        if pocket_cnt_re > 0:
                            guitar_events = enforce_riff_consistency(
                                guitar_events, beat_times=beat_times, ticks_per_beat=TICKS_PER_BEAT, role="guitar"
                            )
                            print(
                                f"  [AIMode] PART GUITAR (AutoDial): synthesized {pocket_cnt_re} Rhythm Pocket root-chug notes "
                                f"across {pocket_bars_re} vocal-ducked measures",
                                flush=True,
                            )
                    raw_guitar_events_for_bass = [
                        dict(ev, pitches=list(ev.get("pitches", [60]))) for ev in guitar_events
                    ]
                guitar_track, guitar_hopos, guitar_force_strums, guitar_stats = build_guitar_5lane_track(
                    guitar_events,
                    beat_ticks=beat_ticks,
                    global_bpm=global_bpm,
                    tk=g_tk,
                    ch=g_ch,
                    medium_mode=medium_mode,
                    guitar_dial=g_dial,
                    auto_polish=use_auto_polish,
                    emit_ld_range_shift=emit_yarg_ld,
                    audio_chroma=guitar_bar_chroma,
                    ticks_per_measure=bar_ticks_g,
                    tick_to_bpm_fn=track0_bpm_fn_g,
                    min_first_gem_tick=min_fg_gtr,
                )
        polish_summary_by_inst["guitar"] = dict(
            guitar_stats.get("polish_summary") or {"riffs_locked": 0, "stutters_smoothed": 0}
        )
        guitar_playable_gems = int(guitar_stats["playable_gems"])
        if guitar_playable_gems == 0 and not args.no_auto_skip_empty:
            print("  Auto-skipped empty PART GUITAR after piano-bleed gating (0 active gems)", flush=True)
            active_insts = [inst_k for inst_k in active_insts if inst_k != "guitar"]
            track_headers, tk_lookup = build_headers_fn(active_insts)
        else:
            built_tracks_by_inst["guitar"] = guitar_track
            g_diff = guitar_stats["difficulties"]
            pm_col = int(guitar_stats.get("palm_mute_collapsed", 0))
            pk_col = int(guitar_stats.get("pickup_collapsed", 0))
            tot_col = int(guitar_stats.get("collapsed_chords", 0))
            trip_cl = int(guitar_stats.get("triplet_160_clamped", 0))
            print(
                f"  [GuitarCollapse] PART GUITAR: palm_mute_collapsed={pm_col}, "
                f"pickup_collapsed={pk_col}, pm_and_pickup_collapsed={pm_col + pk_col}, total_collapsed={tot_col}",
                flush=True,
            )
            print(
                f"  [TripletClamp] PART GUITAR: clamped_160_ticks={trip_cl}",
                flush=True,
            )
            print(
                f"PART GUITAR (tk={g_tk}, ch={g_ch}):\n"
                f"  - Expert (96-100): {guitar_stats['playable_gems']} gems ({guitar_stats['onset_events']} onsets: "
                f"{guitar_stats['single_notes']} single, {guitar_stats['chords']} chords, "
                f"{guitar_stats['collapsed_chords']} collapsed) | Sustains: {guitar_stats['sustain_events']} ({guitar_stats['sustain_gems']} gems) | "
                f"HOPOs (101): {guitar_hopos} | Force Strums (102): {guitar_force_strums}\n"
                f"  - Hard   (84-88) : {g_diff['Hard']['gems']} gems ({g_diff['Hard']['onsets']} onsets, {g_diff['Hard']['chords']} chords, "
                f"{g_diff['Hard']['sustains']} sustains, {g_diff['Hard']['hopos']} HOPOs, {g_diff['Hard'].get('force_strums', 0)} Force Strums)\n"
                f"  - Medium (72-76) : {g_diff['Medium']['gems']} gems ({g_diff['Medium']['onsets']} onsets, {g_diff['Medium']['chords']} chords, "
                f"{g_diff['Medium']['sustains']} sustains, {g_diff['Medium']['orange_gems']} isolated Orange)\n"
                f"  - Easy   (60-62) : {g_diff['Easy']['gems']} gems ({g_diff['Easy']['onsets']} onsets, {g_diff['Easy']['chords']} chords, "
                f"{g_diff['Easy']['sustains']} sustains)\n"
                f"  - Markers        : Overdrive (116): {guitar_stats['overdrive_phrases']}",
                flush=True,
            )

    ctx["active_insts"] = active_insts
    ctx["track_headers"] = track_headers
    ctx["tk_lookup"] = tk_lookup
    ctx["g_dial"] = g_dial
    ctx["guitar_playable_gems"] = guitar_playable_gems
    ctx["guitar_bar_chroma"] = guitar_bar_chroma
    ctx["guitar_events"] = guitar_events
    ctx["guitar_stats"] = guitar_stats
    ctx["guitar_track"] = guitar_track
    ctx["raw_guitar_events_for_bass"] = raw_guitar_events_for_bass


def _should_rhythm_split_fallback_overwrite_guitar(
    routing: dict,
    active_insts: list[str] | tuple[str, ...],
) -> bool:
    """Only replace compiled PART GUITAR during RhythmSplit Fallback on drumless acoustic duos."""
    return not bool(routing.get("drums_enabled", False) and ("drums" in active_insts))


def _should_allow_full_band_sparse_bass_fallback(
    raw_bass_stem_count: int,
    cur_bass_count: int,
    guitar_playable_gems: int | None,
    routing: dict,
    active_insts: list[str] | tuple[str, ...],
    bass_rms: float | None = None,
    guitar_rms: float | None = None,
) -> bool:
    """
    Allow full-band RhythmSplit Fallback (`bass` only, keeping `PART GUITAR` intact) when
    `bass.wav` yielded `0` sub-180Hz notes (or only weak mono Demucs bleed `< 0.015` RMS) and
    sparse synth/bleed recovery falls far short of the guitar chart.
    """
    if cur_bass_count < 10:
        return True
    if (
        not _should_rhythm_split_fallback_overwrite_guitar(routing, active_insts)
        and guitar_playable_gems is not None
        and guitar_playable_gems >= 150
        and cur_bass_count < max(10, int(0.22 * guitar_playable_gems))
    ):
        if raw_bass_stem_count == 0:
            return True
        if (
            bass_rms is not None
            and float(bass_rms) < 0.015
            and (guitar_rms is None or float(guitar_rms) <= 1e-6 or float(bass_rms) <= 0.30 * float(guitar_rms))
            and raw_bass_stem_count < max(80, int(0.15 * guitar_playable_gems))
        ):
            return True
    return False


def _compile_stage3_bass(ctx: dict, build_headers_fn) -> None:
    """Extract, solve, polish, auto-dial, and compile Stage 3 PART BASS (including rhythm split)."""
    args = ctx["args"]
    routing = ctx["routing"]
    stem_info = ctx["stem_info"]
    preset = ctx["preset"]
    beat_times = ctx["beat_times"]
    beat_ticks = ctx["beat_ticks"]
    global_bpm = ctx["global_bpm"]
    kick_ticks_arr = ctx["kick_ticks_arr"]
    guitar_wav = ctx["guitar_wav"]
    bass_wav = ctx["bass_wav"]
    drums_wav = ctx["drums_wav"]
    piano_wav = ctx["piano_wav"]
    other_wav = ctx["other_wav"]
    g_dial = ctx["g_dial"]
    b_dial = ctx["b_dial"]
    use_ai_mode = ctx["use_ai_mode"]
    medium_mode = ctx["medium_mode"]
    emit_yarg_ld = ctx["emit_yarg_ld"]
    use_auto_polish = ctx["use_auto_polish"]
    use_auto_dial = ctx["use_auto_dial"]
    polish_summary_by_inst = ctx["polish_summary_by_inst"]
    auto_dial_adjustments = ctx["auto_dial_adjustments"]
    active_insts = ctx["active_insts"]
    track_headers = ctx["track_headers"]
    tk_lookup = ctx["tk_lookup"]
    built_tracks_by_inst = ctx["built_tracks_by_inst"]
    companion_bass_bar_spans = ctx["companion_bass_bar_spans"]
    raw_guitar_events_for_bass = ctx["raw_guitar_events_for_bass"]
    rescued_gtr_box = ctx["rescued_gtr_box"]
    guitar_playable_gems = ctx["guitar_playable_gems"]
    guitar_ref_target_nps = ctx["guitar_ref_target_nps"]
    song_dur_est = ctx["song_dur_est"]
    rhythm_split_lower_events = ctx["rhythm_split_lower_events"]
    rhythm_split_cqt_mag = ctx["rhythm_split_cqt_mag"]
    guitar_bar_chroma = ctx["guitar_bar_chroma"]
    guitar_events = ctx["guitar_events"]
    guitar_stats = ctx["guitar_stats"]
    guitar_track = ctx["guitar_track"]
    active_bass_pitches_by_bar: dict[int, list[int]] = {}

    if "bass" in tk_lookup:
        b_tk, b_ch = tk_lookup["bass"]
        bass_ctx: dict = {}
        raw_bass_stem_count = 0
        bass_comp_mode = str(getattr(args, "bass_companion_mode", "off") or "off").strip().lower()
        if rhythm_split_lower_events is not None:
            print(
                f"Transcribing PART BASS (tk={b_tk}, ch={b_ch} | Dual-Guitar Lower Voice Rhythm/Thumb Split, Intensity={args.intensity})...",
                flush=True,
            )
            bass_events = list(rhythm_split_lower_events)
            bass_events, bass_chord_stats = enrich_bass_long_sustain_chords(
                events=bass_events,
                cqt_mag=rhythm_split_cqt_mag,
                midi_min=36,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                ticks_per_beat=TICKS_PER_BEAT,
                rhythm_split=True,
                bass_dial=b_dial,
            )
        else:
            print(
                f"Transcribing PART BASS (tk={b_tk}, ch={b_ch} | Sub-200Hz Phase-Locked Gate, Intensity={args.intensity})...",
                flush=True,
            )
            bass_pre_dial_cache: dict = {}
            bass_events = extract_bass_f0_notes(
                wav_path=bass_wav,
                midi_min=28,
                midi_max=62,
                delta=preset["bass_delta"],
                wait=preset["bass_wait"],
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                mix_wav=args.mix_wav,
                intensity=args.intensity,
                ai_mode=use_ai_mode,
                kick_ticks=kick_ticks_arr,
                guitar_target_nps=guitar_ref_target_nps,
                out_context=bass_ctx,
                bass_dial=b_dial,
                _pre_dial_cache=bass_pre_dial_cache,
            )
            # v7.0.0 Pre-Chart Acoustic Blueprint: Sub-180 Hz Bass-in-Guitar Misroute Recovery
            _raw_df_b = has_raw_deformer_granular_stems(args.stem_dir)
            _canon_gtr_b = ctx.get("canon_guitar_wav") or guitar_wav
            _eff_other_b = None if _raw_df_b else other_wav
            acoustic_bp_b = ctx.get("acoustic_blueprint") or {}
            bp_misrouted_bars = acoustic_bp_b.get("bass_in_guitar_bars") or []
            bp_solo_intro_bars = acoustic_bp_b.get("solo_guitar_intro_bars") or None
            bp_bass_gtr_src = _canon_gtr_b if os.path.isfile(_canon_gtr_b) else guitar_wav
            misroute_recovered_bars: set[int] = set()
            if (
                bp_misrouted_bars
                and not getattr(args, "allow_bass_guitar_crossover", False)
            ):
                bass_events, misroute_stats = recover_misrouted_bass_from_guitar(
                    bass_events=bass_events,
                    misrouted_bars=bp_misrouted_bars,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    guitar_wav=bp_bass_gtr_src,
                    mix_wav=args.mix_wav,
                    ticks_per_beat=TICKS_PER_BEAT,
                    beats_per_bar=int(ctx.get("beats_per_bar", 4)),
                )
                raw_rec_bars = misroute_stats.get("recovered_bar_indices")
                if raw_rec_bars is None:
                    rb_fallback = misroute_stats.get("recovered_bars")
                    raw_rec_bars = rb_fallback if isinstance(rb_fallback, (list, tuple, set)) else []
                misroute_recovered_bars = set(int(b) for b in raw_rec_bars)
                if misroute_stats["recovered_notes"] > 0:
                    print(
                        f"  [BassMisrouteRescue] PART BASS: recovered +{misroute_stats['recovered_notes']} true sub-180Hz "
                        f"bass notes from {os.path.basename(bp_bass_gtr_src)} across {misroute_stats['recovered_bars']} bars "
                        f"({len(misroute_stats['recovered_bar_spans'])} span(s))",
                        flush=True,
                    )
            # v5.4.3/v5.4.4: True Bass First + Upper-Neck Recovery + optional Long-Drought Companion
            allow_comp_pass = (
                not getattr(args, "no_bass_drought_companion", False)
                and not getattr(args, "allow_bass_guitar_crossover", False)
            )
            allow_intro_comp = bass_comp_mode != "mid_only"
            allow_comp_fill = bass_comp_mode != "off"
            if allow_comp_pass:
                bass_events, drought_stats = integrate_long_drought_bass_companion(
                    bass_events=bass_events,
                    guitar_events=raw_guitar_events_for_bass,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    bass_wav=bass_wav,
                    guitar_wav=bp_bass_gtr_src,
                    other_wav=_eff_other_b,
                    mix_wav=args.mix_wav,
                    ticks_per_beat=TICKS_PER_BEAT,
                    guitar_gem_count=guitar_playable_gems,
                    y_guitar_composite=rescued_gtr_box.get("y_guitar_composite"),
                    exclude_intro_bars=bp_solo_intro_bars,
                    allow_intro_drought=allow_intro_comp,
                    allow_companion_fill=allow_comp_fill,
                )
                companion_bass_bar_spans = [
                    (int(s[0]), int(s[1])) for s in drought_stats.get("companion_bar_spans", [])
                ]
                if drought_stats["upper_neck_notes"] > 0 or drought_stats["companion_notes"] > 0:
                    print(
                        f"  [BassDroughtCompanion] PART BASS: +{drought_stats['upper_neck_notes']} upper-neck bass notes "
                        f"({drought_stats['upper_neck_bars']} bars) | +{drought_stats['companion_notes']} drought companion notes "
                        f"({drought_stats['companion_bars']} bars, intro_runs={drought_stats['intro_drought_runs']}, "
                        f"mid_runs={drought_stats['mid_drought_runs']})",
                        flush=True,
                    )
            # v5.4.2 legacy opt-in Guitar-to-Bass rest crossover
            if getattr(args, "allow_bass_guitar_crossover", False) and raw_guitar_events_for_bass:
                bass_events, xover_cnt, xover_bars = route_bass_secondary_guitar(
                    bass_events=bass_events,
                    guitar_events=raw_guitar_events_for_bass,
                    ticks_per_beat=TICKS_PER_BEAT,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    guitar_wav=guitar_wav,
                    other_wav=other_wav,
                    mix_wav=args.mix_wav,
                    min_empty_measures=2,
                )
                if xover_cnt > 0:
                    print(
                        f"  [BassCrossover] PART BASS: routed {xover_cnt} secondary guitar notes "
                        f"across {xover_bars} bass-dropout measures (clean handoff to real bass)",
                        flush=True,
                    )

            keys_is_active = "keys" in tk_lookup
            raw_bass_stem_count = len(bass_events)
            bass_events, synth_rec_cnt, synth_rec_bars = recover_low_synth_bass_notes(
                bass_events=bass_events,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                piano_wav=None if keys_is_active else piano_wav,
                other_wav=other_wav,
                mix_wav=args.mix_wav,
                ticks_per_beat=TICKS_PER_BEAT,
                keys_active=keys_is_active,
                bass_stem_active=(len(bass_events) > 0),
            )
            if synth_rec_cnt > 0:
                print(
                    f"  [SynthBassRecovery] PART BASS: recovered {synth_rec_cnt} low synth-bass notes "
                    f"(35-150 Hz) across {synth_rec_bars} empty-bass measures",
                    flush=True,
                )

            bass_events, bass_chord_stats = enrich_bass_long_sustain_chords(
                events=bass_events,
                cqt_mag=bass_ctx.get("cqt_mag"),
                midi_min=int(bass_ctx.get("midi_min", 28)),
                sr=int(bass_ctx.get("sr", CQT_SR)),
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                ticks_per_beat=TICKS_PER_BEAT,
                rhythm_split=False,
                bass_dial=b_dial,
            )

        if bass_chord_stats.get("upgraded_chords", 0) > 0:
            print(
                f"  [BassSustainChords] PART BASS: upgraded {bass_chord_stats['upgraded_chords']} long sustains "
                f"(out of {bass_chord_stats['eligible_sustains']} eligible, max_cap={bass_chord_stats['max_allowed']}) "
                f"to Expert 2-note double-stops",
                flush=True,
            )

        if (
            _should_allow_full_band_sparse_bass_fallback(
                raw_bass_stem_count=(raw_bass_stem_count if rhythm_split_lower_events is None else len(bass_events)),
                cur_bass_count=len(bass_events),
                guitar_playable_gems=guitar_playable_gems,
                routing=routing,
                active_insts=active_insts,
                bass_rms=(
                    float((stem_info.get("bass") or {}).get("rms", 0.0))
                    if isinstance(stem_info, dict) and "bass" in stem_info
                    else None
                ),
                guitar_rms=(
                    float((stem_info.get("guitar") or {}).get("rms", 0.0))
                    if isinstance(stem_info, dict) and "guitar" in stem_info
                    else None
                ),
            )
            and rhythm_split_lower_events is None
            and bass_comp_mode != "off"
            and not routing.get("bass_explicit", False)
            and guitar_playable_gems is not None
            and guitar_playable_gems >= 150
            and "guitar" in built_tracks_by_inst
            and "guitar" in tk_lookup
            and os.path.exists(guitar_wav)
        ):
            overwrite_guitar = _should_rhythm_split_fallback_overwrite_guitar(routing, active_insts)
            if overwrite_guitar:
                print(
                    f"  [RhythmSplit Fallback] Sub-180Hz bass stem silent ({len(bass_events)} notes) while PART GUITAR active "
                    f"({guitar_playable_gems} gems) -> splitting dual-guitar voices into PART GUITAR (upper) + PART BASS (lower)...",
                    flush=True,
                )
                upper_evs, lower_evs, rhythm_split_cqt_mag, split_stats = extract_dual_guitar_rhythm_split(
                    guitar_wav=guitar_wav,
                    other_wav=other_wav if os.path.exists(other_wav) else None,
                    drums_wav=drums_wav if (routing["reclaim_drumless_transients"] and os.path.exists(drums_wav)) else None,
                    mix_wav=args.mix_wav,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    intensity=args.intensity,
                    reclaim_drums_transients=routing["reclaim_drumless_transients"],
                    guitar_dial=g_dial,
                    bass_dial=b_dial,
                )
                fallback_midi_min = 36
            else:
                print(
                    f"  [FullBandBassFallback] Sub-180Hz bass stem silent/sparse ({len(bass_events)} notes) on full-band track "
                    f"(drums active) -> extracting 45-240Hz walking bass while preserving compiled PART GUITAR "
                    f"({guitar_playable_gems} gems)...",
                    flush=True,
                )
                upper_evs = []
                lower_evs, rhythm_split_cqt_mag, split_stats = extract_full_band_low_register_bass(
                    guitar_wav=guitar_wav,
                    bass_wav=bass_wav if os.path.exists(bass_wav) else None,
                    other_wav=other_wav if os.path.exists(other_wav) else None,
                    mix_wav=args.mix_wav,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    bass_dial=b_dial,
                )
                fallback_midi_min = int(split_stats.get("midi_min", 28))
            if lower_evs:
                use_rhythm_split = True
                routing["bass_mode"] = "rhythm_split"
                rhythm_split_lower_events = lower_evs
                if overwrite_guitar:
                    routing["auto_acoustic_duo"] = True
                    if upper_evs:
                        g_tk_fb, g_ch_fb = tk_lookup["guitar"]
                        guitar_events = upper_evs
                        guitar_track, guitar_hopos, guitar_force_strums, guitar_stats = build_guitar_5lane_track(
                            guitar_events,
                            beat_ticks=beat_ticks,
                            global_bpm=global_bpm,
                            tk=g_tk_fb,
                            ch=g_ch_fb,
                            medium_mode=medium_mode,
                            guitar_dial=g_dial,
                            auto_polish=use_auto_polish,
                            emit_ld_range_shift=emit_yarg_ld,
                            audio_chroma=guitar_bar_chroma,
                        )
                        built_tracks_by_inst["guitar"] = guitar_track
                        guitar_playable_gems = int(guitar_stats["playable_gems"])
                        polish_summary_by_inst["guitar"] = dict(
                            guitar_stats.get("polish_summary") or {"riffs_locked": 0, "stutters_smoothed": 0}
                        )
                bass_events, bass_chord_stats = enrich_bass_long_sustain_chords(
                    events=list(lower_evs),
                    cqt_mag=rhythm_split_cqt_mag,
                    midi_min=fallback_midi_min,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    ticks_per_beat=TICKS_PER_BEAT,
                    rhythm_split=True,
                    bass_dial=b_dial,
                )

        if not bass_events and not args.no_auto_skip_empty:
            print(
                "  Auto-skipped silent sub-180Hz bass stem: PART BASS (0 active sub-bass notes)",
                flush=True,
            )
            active_insts = [inst_k for inst_k in active_insts if inst_k != "bass"]
            track_headers, tk_lookup = build_headers_fn(active_insts)
        else:
            bar_ticks_main = 4 * TICKS_PER_BEAT
            for b_ev in bass_events:
                if (
                    b_ev.get("is_guitar_crossover", False)
                    or b_ev.get("is_upper_neck_bass", False)
                    or b_ev.get("is_rhythm_split", False)
                ):
                    continue
                b_bar_idx = int(b_ev["tick"]) // bar_ticks_main
                active_bass_pitches_by_bar.setdefault(b_bar_idx, []).extend(
                    int(p) for p in b_ev.get("pitches", [])
                )
            bar_ticks_b = int(ctx.get("bar_ticks", TICKS_PER_MEASURE))
            bass_bar_chroma = None
            if use_auto_polish and bass_events:
                b_ch_src = guitar_wav if rhythm_split_lower_events is not None else bass_wav
                bass_bar_chroma = compute_bar_synchronous_chroma(
                    b_ch_src,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    total_ticks=int(beat_ticks[-1]) if len(beat_ticks) > 0 else None,
                    ticks_per_measure=bar_ticks_b,
                )
            track0_bpm_fn_b = make_track0_tick_to_bpm_fn(beat_times, global_bpm)
            bass_track, bass_hopos, bass_force_strums, bass_stats = build_bass_5lane_track(
                bass_events,
                beat_ticks=beat_ticks,
                global_bpm=global_bpm,
                tk=b_tk,
                ch=b_ch,
                medium_mode="quarter",
                bass_dial=b_dial,
                auto_polish=use_auto_polish,
                emit_ld_range_shift=emit_yarg_ld,
                audio_chroma=bass_bar_chroma,
                ticks_per_measure=bar_ticks_b,
                tick_to_bpm_fn=track0_bpm_fn_b,
            )
            explicit_dials_set_b = set(routing.get("explicit_dials", []))
            if (
                use_auto_dial
                and bass_events
                and getattr(args, "dial", None) is None
                and getattr(args, "bass_dial", None) is None
                and "BASS" not in explicit_dials_set_b
            ):
                n_4bar_wins_b = max(4, (int(beat_ticks[-1]) // bar_ticks_b) // 4) if len(beat_ticks) > 0 else 20
                b_ref_wav = guitar_wav if rhythm_split_lower_events is not None else bass_wav
                b_win_rms = _fast_stem_window_rms(b_ref_wav, n_4bar_wins_b)
                if b_win_rms is None:
                    b_win_rms = stem_info.get("guitar" if rhythm_split_lower_events is not None else "bass", {}).get("win_rms", [])
                # Account for Blueprint-detected bass-in-guitar recovery spans (only bars where notes were actually recovered)
                bp_b_sub = (ctx.get("acoustic_blueprint") or {}).get("g_sub160_bar_rms") or []
                bp_b_bars = misroute_recovered_bars if rhythm_split_lower_events is None else set()
                if bp_b_bars and bp_b_sub and b_win_rms is not None and len(b_win_rms) > 0:
                    b_win_rms = list(b_win_rms)
                    for w_idx_b in range(len(b_win_rms)):
                        wb0 = w_idx_b * 4
                        wb1 = min(len(bp_b_sub), wb0 + 4)
                        if any(m in bp_b_bars for m in range(wb0, wb1)):
                            sub_w = float(np.mean(bp_b_sub[wb0:wb1])) if wb1 > wb0 else 0.0
                            b_win_rms[w_idx_b] = max(float(b_win_rms[w_idx_b]), sub_w)
                _raw_df_b_ad = has_raw_deformer_granular_stems(args.stem_dir)
                o_win_rms = (
                    [0.0] * len(b_win_rms)
                    if (_raw_df_b_ad and b_win_rms is not None)
                    else _fast_stem_window_rms(other_wav, n_4bar_wins_b)
                )
                if o_win_rms is None:
                    o_win_rms = [0.0] * (len(b_win_rms) if b_win_rms else 0) if _raw_df_b_ad else stem_info.get("other", {}).get("win_rms", [])
                b_exp_notes = [
                    ev for ev in bass_track if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100
                ]
                new_b_dial, b_dial_reason = calibrate_instrument_dial_closed_loop(
                    stem_rms_env=b_win_rms,
                    other_rms_env=o_win_rms,
                    compiled_events=b_exp_notes,
                    current_dial=b_dial,
                    instrument="BASS",
                    duration_sec=song_dur_est,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    ticks_per_measure=bar_ticks_b,
                )
                if new_b_dial != b_dial:
                    auto_dial_adjustments.append(
                        {"instrument": "BASS", "old_dial": b_dial, "new_dial": new_b_dial, "reason": b_dial_reason}
                    )
                    print(
                        f"  [AutoDial] PART BASS: stepped dial {b_dial} -> {new_b_dial} ({b_dial_reason})",
                        flush=True,
                    )
                    b_dial = new_b_dial
                    routing["bass_dial"] = b_dial
                    if rhythm_split_lower_events is None:
                        bass_events = extract_bass_f0_notes(
                            wav_path=bass_wav,
                            midi_min=28,
                            midi_max=62,
                            delta=preset["bass_delta"],
                            wait=preset["bass_wait"],
                            beat_times=beat_times,
                            beat_ticks=beat_ticks,
                            mix_wav=args.mix_wav,
                            intensity=args.intensity,
                            ai_mode=use_ai_mode,
                            kick_ticks=kick_ticks_arr,
                            guitar_target_nps=guitar_ref_target_nps,
                            out_context=bass_ctx,
                            bass_dial=b_dial,
                            _pre_dial_cache=bass_pre_dial_cache,
                        )
                        if (
                            bp_misrouted_bars
                            and not getattr(args, "allow_bass_guitar_crossover", False)
                        ):
                            bass_events, _ = recover_misrouted_bass_from_guitar(
                                bass_events=bass_events,
                                misrouted_bars=bp_misrouted_bars,
                                beat_times=beat_times,
                                beat_ticks=beat_ticks,
                                guitar_wav=bp_bass_gtr_src,
                                mix_wav=args.mix_wav,
                                ticks_per_beat=TICKS_PER_BEAT,
                                beats_per_bar=int(ctx.get("beats_per_bar", 4)),
                            )
                        if allow_comp_pass:
                            bass_events, drought_stats_re = integrate_long_drought_bass_companion(
                                bass_events=bass_events,
                                guitar_events=raw_guitar_events_for_bass,
                                beat_times=beat_times,
                                beat_ticks=beat_ticks,
                                bass_wav=bass_wav,
                                guitar_wav=bp_bass_gtr_src,
                                other_wav=_eff_other_b,
                                mix_wav=args.mix_wav,
                                ticks_per_beat=TICKS_PER_BEAT,
                                guitar_gem_count=guitar_playable_gems,
                                y_guitar_composite=rescued_gtr_box.get("y_guitar_composite"),
                                exclude_intro_bars=bp_solo_intro_bars,
                                allow_intro_drought=allow_intro_comp,
                            )
                            companion_bass_bar_spans = [
                                (int(s[0]), int(s[1])) for s in drought_stats_re.get("companion_bar_spans", [])
                            ]
                        bass_events, _, _ = recover_low_synth_bass_notes(
                            bass_events=bass_events,
                            beat_times=beat_times,
                            beat_ticks=beat_ticks,
                            piano_wav=None if ("keys" in tk_lookup) else piano_wav,
                            other_wav=other_wav,
                            mix_wav=args.mix_wav,
                            ticks_per_beat=TICKS_PER_BEAT,
                            keys_active=("keys" in tk_lookup),
                            bass_stem_active=(len(bass_events) > 0),
                        )
                        bass_events, bass_chord_stats = enrich_bass_long_sustain_chords(
                            events=bass_events,
                            cqt_mag=bass_ctx.get("cqt_mag"),
                            midi_min=int(bass_ctx.get("midi_min", 28)),
                            sr=int(bass_ctx.get("sr", CQT_SR)),
                            beat_times=beat_times,
                            beat_ticks=beat_ticks,
                            ticks_per_beat=TICKS_PER_BEAT,
                            rhythm_split=False,
                            bass_dial=b_dial,
                        )
                    bass_track, bass_hopos, bass_force_strums, bass_stats = build_bass_5lane_track(
                        bass_events,
                        beat_ticks=beat_ticks,
                        global_bpm=global_bpm,
                        tk=b_tk,
                        ch=b_ch,
                        medium_mode="quarter",
                        bass_dial=b_dial,
                        auto_polish=use_auto_polish,
                        emit_ld_range_shift=emit_yarg_ld,
                        audio_chroma=bass_bar_chroma,
                        ticks_per_measure=bar_ticks_b,
                        tick_to_bpm_fn=track0_bpm_fn_b,
                    )
            polish_summary_by_inst["bass"] = dict(
                bass_stats.get("polish_summary") or {"riffs_locked": 0, "stutters_smoothed": 0}
            )
            built_tracks_by_inst["bass"] = bass_track
            b_diff = bass_stats["difficulties"]
            print(
                f"PART BASS (tk={b_tk}, ch={b_ch}):\n"
                f"  - Expert (96-100): {bass_stats['playable_gems']} gems ({bass_stats['onset_events']} onsets: "
                f"{bass_stats['single_notes']} single, {bass_stats['chords']} chords) | "
                f"Sustains: {bass_stats['sustain_events']} ({bass_stats['sustain_gems']} gems) | "
                f"HOPOs (101): {bass_hopos} | Force Strums (102): {bass_force_strums}\n"
                f"  - Hard   (84-88) : {b_diff['Hard']['gems']} gems ({b_diff['Hard']['onsets']} onsets, {b_diff['Hard']['sustains']} sustains, {b_diff['Hard']['hopos']} HOPOs)\n"
                f"  - Medium (72-76) : {b_diff['Medium']['gems']} gems ({b_diff['Medium']['onsets']} onsets, {b_diff['Medium']['sustains']} sustains, {b_diff['Medium']['orange_gems']} isolated Orange)\n"
                f"  - Easy   (60-62) : {b_diff['Easy']['gems']} gems ({b_diff['Easy']['onsets']} onsets, {b_diff['Easy']['sustains']} sustains)\n"
                f"  - Markers        : Overdrive (116): {bass_stats['overdrive_phrases']}",
                flush=True,
            )

    ctx["active_insts"] = active_insts
    ctx["track_headers"] = track_headers
    ctx["tk_lookup"] = tk_lookup
    ctx["b_dial"] = b_dial
    ctx["active_bass_pitches_by_bar"] = active_bass_pitches_by_bar
    ctx["companion_bass_bar_spans"] = companion_bass_bar_spans
    ctx["guitar_playable_gems"] = guitar_playable_gems
    ctx["guitar_events"] = guitar_events
    ctx["guitar_stats"] = guitar_stats
    ctx["guitar_track"] = guitar_track


def _compile_stage3_drums(ctx: dict) -> None:
    """Compile or reuse Stage 2/3 PART DRUMS with auto-dial and auto-polish."""
    args = ctx["args"]
    routing = ctx["routing"]
    stem_info = ctx["stem_info"]
    beat_times = ctx["beat_times"]
    beat_ticks = ctx["beat_ticks"]
    global_bpm = ctx["global_bpm"]
    drums_wav = ctx["drums_wav"]
    d_dial = ctx["d_dial"]
    use_ai_mode = ctx["use_ai_mode"]
    use_auto_polish = ctx["use_auto_polish"]
    use_auto_dial = ctx["use_auto_dial"]
    polish_summary_by_inst = ctx["polish_summary_by_inst"]
    auto_dial_adjustments = ctx["auto_dial_adjustments"]
    pre_drums_track = ctx["pre_drums_track"]
    pre_drum_counts = ctx["pre_drum_counts"]
    tk_lookup = ctx["tk_lookup"]
    built_tracks_by_inst = ctx["built_tracks_by_inst"]
    song_dur_est = ctx["song_dur_est"]
    final_drum_counts: dict | None = None
    pro_keys_tracks_map: dict[str, EventList] = {}
    pro_keys_stats_map: dict = {}

    if "drums" in tk_lookup:
        d_tk, d_ch = tk_lookup["drums"]
        drums_midi_arg = None
        if pre_drums_track is not None and pre_drum_counts is not None:
            drums_track, drum_counts = pre_drums_track, pre_drum_counts
            drums_track = _reassign_track_events(drums_track, d_tk, d_ch)
            print(f"Loaded cached Stage 2 PART DRUMS from '{args.grid_out}' (tk={d_tk}, ch={d_ch})...", flush=True)
        else:
            use_orch_drums = bool(ctx.get("use_orchestral_drums", False))
            use_gp_drums = bool(ctx.get("use_group_play_drums", False))
            print(
                f"Detecting multiband PART DRUMS (tk={d_tk}, ch={d_ch} | "
                f"{'Group-Play Assist' if use_gp_drums else ('Orchestral DED-80' if use_orch_drums else 'Pro Toms, Crash, 4 Difficulties')})...",
                flush=True,
            )
            y_drums, sr_drums = (
                librosa.load(drums_wav, sr=DRUMS_SR, mono=True)
                if os.path.exists(drums_wav)
                else (np.zeros(int(max(1.0, float(beat_times[-1])) * DRUMS_SR), dtype=np.float32), DRUMS_SR)
            )
            drums_track, drum_counts = detect_multiband_drums(
                y_drums,
                sr_drums,
                beat_times,
                beat_ticks,
                mix_wav=args.mix_wav,
                ai_mode=use_ai_mode,
                stem_dir=args.stem_dir,
                drums_midi=drums_midi_arg,
                drums_dial=d_dial,
                auto_polish=use_auto_polish,
                orchestral_drums=use_orch_drums,
                ticks_per_measure=int(ctx.get("bar_ticks", TICKS_PER_MEASURE)),
                group_play_drums=use_gp_drums,
            )
            save_drums_to_grid_npz(
                args.grid_out,
                beat_times,
                beat_ticks,
                global_bpm,
                drums_track,
                drum_counts,
                drums_dial=d_dial,
                auto_polish=use_auto_polish,
                orchestral_drums=use_orch_drums,
                stem_dir=args.stem_dir,
                ai_mode=use_ai_mode,
                group_play_drums=use_gp_drums,
            )
            drums_track = _reassign_track_events(drums_track, d_tk, d_ch)
        explicit_dials_set_d = set(routing.get("explicit_dials", []))
        if (
            use_auto_dial
            and not bool(ctx.get("use_group_play_drums", False))
            and drums_track
            and getattr(args, "dial", None) is None
            and getattr(args, "drums_dial", None) is None
            and "DRUMS" not in explicit_dials_set_d
        ):
            d_win_rms = stem_info.get("drums", {}).get("win_rms", [])
            d_exp_notes = [
                ev for ev in drums_track if hasattr(ev, "n") and hasattr(ev, "t") and 96 <= int(ev.n) <= 100
            ]
            new_d_dial, d_dial_reason = calibrate_instrument_dial_closed_loop(
                stem_rms_env=d_win_rms,
                other_rms_env=None,
                compiled_events=d_exp_notes,
                current_dial=d_dial,
                instrument="DRUMS",
                duration_sec=song_dur_est,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                ticks_per_measure=int(ctx.get("bar_ticks", TICKS_PER_MEASURE)),
            )
            if new_d_dial != d_dial:
                auto_dial_adjustments.append(
                    {"instrument": "DRUMS", "old_dial": d_dial, "new_dial": new_d_dial, "reason": d_dial_reason}
                )
                print(
                    f"  [AutoDial] PART DRUMS: stepped dial {d_dial} -> {new_d_dial} ({d_dial_reason})",
                    flush=True,
                )
                d_dial = new_d_dial
                routing["drums_dial"] = d_dial
                use_orch_drums = bool(ctx.get("use_orchestral_drums", False))
                y_drums_ad, sr_drums_ad = (
                    librosa.load(drums_wav, sr=DRUMS_SR, mono=True)
                    if os.path.exists(drums_wav)
                    else (np.zeros(int(max(1.0, float(beat_times[-1])) * DRUMS_SR), dtype=np.float32), DRUMS_SR)
                )
                drums_track, drum_counts = detect_multiband_drums(
                    y_drums_ad,
                    sr_drums_ad,
                    beat_times,
                    beat_ticks,
                    mix_wav=args.mix_wav,
                    ai_mode=use_ai_mode,
                    stem_dir=args.stem_dir,
                    drums_midi=drums_midi_arg,
                    drums_dial=d_dial,
                    auto_polish=use_auto_polish,
                    orchestral_drums=use_orch_drums,
                    ticks_per_measure=int(ctx.get("bar_ticks", TICKS_PER_MEASURE)),
                )
                save_drums_to_grid_npz(
                    args.grid_out, beat_times, beat_ticks, global_bpm, drums_track, drum_counts, drums_dial=d_dial, orchestral_drums=use_orch_drums
                )
                drums_track = _reassign_track_events(drums_track, d_tk, d_ch)
        built_tracks_by_inst["drums"] = drums_track
        final_drum_counts = drum_counts
        polish_summary_by_inst["drums"] = dict(
            drum_counts.get("Polish_Summary") or {"riffs_locked": 0, "stutters_smoothed": 0}
        )
        d_diff = drum_counts["Difficulties"]
        kicks_2x_total = len(drum_counts.get("Kick_Ticks_2X", []))
        print(
            f"PART DRUMS (tk={d_tk}, ch={d_ch}):\n"
            f"  - Expert (96-100): {drum_counts['Playable_Gems']} gems "
            f"(Kick_1X(96)={drum_counts['Kick']} [-{drum_counts['Kick_Fatigue_Dropped']} paced, Kick_2X={kicks_2x_total}], "
            f"Snare(97)={drum_counts['Snare']} [-{drum_counts.get('Snare_Ghost_Dropped', 0)} ghost], "
            f"HiHat_Y(98)={drum_counts['Hi-Hat']}, Ride_B(99)={drum_counts.get('Ride', 0)}, Crash_G(100)={drum_counts['Crash']}, "
            f"Pro Toms={drum_counts['Toms_Total']} [Tom_Y(110)={drum_counts['Tom_Y']}, Tom_B(111)={drum_counts['Tom_B']}, Tom_G(112)={drum_counts['Tom_G']}])\n"
            f"  - Hard   (84-88) : {d_diff['Hard']['gems']} gems ({d_diff['Hard']['onsets']} onsets, {d_diff['Hard']['kicks']} kicks)\n"
            f"  - Medium (72-76) : {d_diff['Medium']['gems']} gems ({d_diff['Medium']['onsets']} onsets, {d_diff['Medium']['kicks']} kicks)\n"
            f"  - Easy   (60-64) : {d_diff['Easy']['gems']} gems ({d_diff['Easy']['onsets']} onsets, {d_diff['Easy']['kicks']} kicks)\n"
            f"  - Markers        : Overdrive (116): {drum_counts['Overdrive_Phrases']} | Roll Lanes (126): {drum_counts.get('Roll_Lanes', 0)}",
            flush=True,
        )

    ctx["d_dial"] = d_dial
    ctx["final_drum_counts"] = final_drum_counts
    ctx["pro_keys_tracks_map"] = pro_keys_tracks_map
    ctx["pro_keys_stats_map"] = pro_keys_stats_map


def _compile_stage3_keys_and_mirror(ctx: dict, build_headers_fn) -> None:
    """Compile Stage 3 PART KEYS (5-lane + Pro Keys) and optional Synth-to-Guitar mirror."""
    args = ctx["args"]
    routing = ctx["routing"]
    stem_info = ctx["stem_info"]
    beat_times = ctx["beat_times"]
    beat_ticks = ctx["beat_ticks"]
    global_bpm = ctx["global_bpm"]
    kick_ticks_arr = ctx["kick_ticks_arr"]
    guitar_wav = ctx["guitar_wav"]
    drums_wav = ctx["drums_wav"]
    piano_wav = ctx["piano_wav"]
    other_wav = ctx["other_wav"]
    g_dial = ctx["g_dial"]
    k_dial = ctx["k_dial"]
    pk_dial = ctx["pk_dial"]
    medium_mode = ctx["medium_mode"]
    emit_yarg_ld = ctx["emit_yarg_ld"]
    use_auto_polish = ctx["use_auto_polish"]
    use_auto_dial = ctx["use_auto_dial"]
    polish_summary_by_inst = ctx["polish_summary_by_inst"]
    auto_dial_adjustments = ctx["auto_dial_adjustments"]
    cli_parts_set = ctx["cli_parts_set"]
    active_insts = ctx["active_insts"]
    track_headers = ctx["track_headers"]
    tk_lookup = ctx["tk_lookup"]
    built_tracks_by_inst = ctx["built_tracks_by_inst"]
    guitar_playable_gems = ctx["guitar_playable_gems"]
    active_bass_pitches_by_bar = ctx["active_bass_pitches_by_bar"]
    pro_keys_tracks_map = ctx["pro_keys_tracks_map"]
    pro_keys_stats_map = ctx["pro_keys_stats_map"]
    mirrored_synth_to_guitar = ctx["mirrored_synth_to_guitar"]
    song_dur_est = ctx["song_dur_est"]
    if "keys" in tk_lookup:
        from keys_and_synths import (
            compile_key_events_to_guitar_mirror_track,
            make_tempo_interpolators,
            transcribe_and_build_keys_track,
        )

        k_tk, k_ch = tk_lookup["keys"]
        keys_mode_label = (
            "Synth-Lead Direct Other.wav Recovery"
            if routing["keys_mode"] == "synth_lead"
            else (
                "Harmonix Pro-Keys-First + Time-Domain Guitar/Other Sum"
                if routing["fold_guitar_into_keys"]
                else (
                    "Harmonix Pro-Keys-First Two-Handed Handoff"
                    if routing["keys_mode"] == "two_handed_boost"
                    else "Harmonix Pro-Keys-First Per-Key Hammer Flux"
                )
            )
        )
        print(
            f"Transcribing PART KEYS + PART REAL_KEYS_X/H/M/E (tk={k_tk}, ch={k_ch} | {keys_mode_label}, Broken Chords, Intensity={args.intensity})...",
            flush=True,
        )
        bar_ticks_k = int(ctx.get("bar_ticks", TICKS_PER_MEASURE))
        _disable_tk_flag = bool(getattr(args, "disable_transkun", False))
        _canon_gtr_k = ctx.get("canon_guitar_wav") or guitar_wav
        keys_track, keys_hopos, keys_force_strums, keys_stats, key_events_list = transcribe_and_build_keys_track(
            piano_wav=piano_wav,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            global_bpm=global_bpm,
            tk=k_tk,
            ch=k_ch,
            other_wav=other_wav,
            guitar_wav=_canon_gtr_k,
            mix_wav=args.mix_wav,
            intensity=args.intensity,
            kick_ticks=kick_ticks_arr,
            active_bass_pitches_by_bar=active_bass_pitches_by_bar or None,
            keys_mode=routing["keys_mode"],
            fold_guitar_into_keys=routing["fold_guitar_into_keys"],
            drums_reclaim_wav=drums_wav if (routing["reclaim_drumless_transients"] and os.path.exists(drums_wav)) else None,
            keys_dial=k_dial,
            pro_keys_dial=pk_dial,
            auto_polish=use_auto_polish,
            ticks_per_measure=bar_ticks_k,
            disable_transkun=_disable_tk_flag,
        )
        explicit_dials_set_k = set(routing.get("explicit_dials", []))
        if (
            use_auto_dial
            and key_events_list
            and getattr(args, "dial", None) is None
            and getattr(args, "keys_dial", None) is None
            and "KEYS_5LANE" not in explicit_dials_set_k
        ):
            n_4bar_wins_k = max(4, (int(beat_ticks[-1]) // bar_ticks_k) // 4) if len(beat_ticks) > 0 else 20
            p_win_rms = _fast_stem_window_rms(piano_wav, n_4bar_wins_k)
            if p_win_rms is None:
                p_win_rms = stem_info.get("piano", {}).get("win_rms", [])
            o_win_rms = _fast_stem_window_rms(other_wav, n_4bar_wins_k)
            if o_win_rms is None:
                o_win_rms = stem_info.get("other", {}).get("win_rms", [])
            # In `synth_lead` mode, PART KEYS transcribes `other.wav`; in hybrid synth-fill mode, combine `max(piano, other)`
            if keys_stats.get("hybrid_synth_fill", False) and len(p_win_rms) > 0 and len(o_win_rms) > 0:
                k_cal_stem_rms = [max(float(a), float(b)) for a, b in zip(p_win_rms, o_win_rms)]
                k_cal_other_rms = o_win_rms
            elif routing["keys_mode"] == "synth_lead":
                k_cal_stem_rms = o_win_rms
                k_cal_other_rms = p_win_rms
            else:
                k_cal_stem_rms = p_win_rms
                k_cal_other_rms = o_win_rms
            k_exp_notes = [
                ev for ev in keys_track if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100
            ]
            new_k_dial, k_dial_reason = calibrate_instrument_dial_closed_loop(
                stem_rms_env=k_cal_stem_rms,
                other_rms_env=k_cal_other_rms,
                compiled_events=k_exp_notes,
                current_dial=k_dial,
                instrument="KEYS_5LANE",
                duration_sec=song_dur_est,
                keys_mode=routing["keys_mode"],
                raw_midi_path=args.stem_dir,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                ticks_per_measure=bar_ticks_k,
            )
            if new_k_dial != k_dial:
                auto_dial_adjustments.append(
                    {"instrument": "KEYS_5LANE", "old_dial": k_dial, "new_dial": new_k_dial, "reason": k_dial_reason}
                )
                print(
                    f"  [AutoDial] PART KEYS: stepped dial {k_dial} -> {new_k_dial} ({k_dial_reason})",
                    flush=True,
                )
                k_dial = new_k_dial
                routing["keys_dial"] = k_dial
                keys_track, keys_hopos, keys_force_strums, keys_stats, key_events_list = transcribe_and_build_keys_track(
                    piano_wav=piano_wav,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    global_bpm=global_bpm,
                    tk=k_tk,
                    ch=k_ch,
                    other_wav=other_wav,
                    guitar_wav=_canon_gtr_k,
                    mix_wav=args.mix_wav,
                    intensity=args.intensity,
                    kick_ticks=kick_ticks_arr,
                    active_bass_pitches_by_bar=active_bass_pitches_by_bar or None,
                    keys_mode=routing["keys_mode"],
                    fold_guitar_into_keys=routing["fold_guitar_into_keys"],
                    drums_reclaim_wav=drums_wav if (routing["reclaim_drumless_transients"] and os.path.exists(drums_wav)) else None,
                    keys_dial=k_dial,
                    pro_keys_dial=pk_dial,
                    auto_polish=use_auto_polish,
                    ticks_per_measure=bar_ticks_k,
                    disable_transkun=_disable_tk_flag,
                )
        polish_summary_by_inst["keys"] = dict(
            keys_stats.get("polish_summary") or {"riffs_locked": 0, "stutters_smoothed": 0}
        )
        k_gems_compiled = int(keys_stats.get("playable_gems", 0))
        k_onsets_compiled = int(keys_stats.get("onset_events", k_gems_compiled))
        song_dur_k = float(beat_times[-1] - beat_times[0]) if len(beat_times) >= 2 else 180.0
        k_nps_overall = float(k_onsets_compiled) / max(song_dur_k, 1.0)
        total_k_bars = max(
            1,
            (int(beat_ticks[-1]) // bar_ticks_k) if len(beat_ticks) > 0 else 1,
        )
        active_k_bars = len(
            {
                int(ev.t) // bar_ticks_k
                for ev in keys_track
                if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100
            }
        )
        k_bar_ratio = float(active_k_bars) / float(total_k_bars)
        is_auto_keys_gate = bool(
            not args.no_auto_skip_empty
            and not args.force_keys
            and routing["keys_enabled"] is None
            and routing["keys_mode"] == "standard"
            and not bool((ctx.get("preset") or {}).get("force_include_keys", False))
        )
        if is_auto_keys_gate and (
            (k_gems_compiled < 45 and k_bar_ratio < 0.15)
            or (song_dur_k >= 90.0 and k_onsets_compiled < 60 and k_nps_overall < 0.35 and k_bar_ratio < 0.35)
        ):
            print(
                f"  [SparseKeysSkip] Auto-skipped sparse PART KEYS ({k_onsets_compiled} onsets / {k_gems_compiled} gems across "
                f"{active_k_bars}/{total_k_bars} bars = {k_bar_ratio * 100.0:.1f}%, {k_nps_overall:.2f} NPS; "
                f"piano audio preserved in song.ogg without folding into guitar)",
                flush=True,
            )
            active_insts = [inst_k for inst_k in active_insts if inst_k != "keys"]
            track_headers, tk_lookup = build_headers_fn(active_insts)
            pro_keys_tracks_map = {}
            pro_keys_stats_map = {}
            ctx["active_insts"] = active_insts
            ctx["track_headers"] = track_headers
            ctx["tk_lookup"] = tk_lookup
            ctx["k_dial"] = k_dial
            ctx["guitar_playable_gems"] = guitar_playable_gems
            ctx["pro_keys_tracks_map"] = pro_keys_tracks_map
            ctx["pro_keys_stats_map"] = pro_keys_stats_map
            ctx["mirrored_synth_to_guitar"] = mirrored_synth_to_guitar
            return

        built_tracks_by_inst["keys"] = keys_track
        pro_keys_tracks_map = dict(keys_stats.get("pro_keys_tracks") or {})
        pro_keys_stats_map = dict(keys_stats.get("pro_keys_stats") or {})
        k_diff = keys_stats["difficulties"]
        pk_x_info = pro_keys_stats_map.get("PART REAL_KEYS_X", {})
        pk_h_info = pro_keys_stats_map.get("PART REAL_KEYS_H", {})
        pk_m_info = pro_keys_stats_map.get("PART REAL_KEYS_M", {})
        pk_e_info = pro_keys_stats_map.get("PART REAL_KEYS_E", {})
        print(
            f"PART KEYS (tk={k_tk}, ch={k_ch}):\n"
            f"  - Expert (96-100): {keys_stats['playable_gems']} gems ({keys_stats['onset_events']} onsets: "
            f"{keys_stats['single_notes']} single, {keys_stats['chords']} chords [{keys_stats['dyads']} dyads, {keys_stats['triads']} triads]) | "
            f"Sustains: {keys_stats['sustain_events']} ({keys_stats['sustain_gems']} gems, {keys_stats.get('broken_chords', 0)} broken) | "
            f"HOPOs (101): {keys_hopos} | Force Strums (102): {keys_force_strums}\n"
            f"  - Hard   (84-88) : {k_diff['Hard']['gems']} gems ({k_diff['Hard']['onsets']} onsets, {k_diff['Hard']['chords']} chords [{k_diff['Hard']['triads']} triads], "
            f"{k_diff['Hard']['sustains']} sustains, {k_diff['Hard']['hopos']} HOPOs)\n"
            f"  - Medium (72-76) : {k_diff['Medium']['gems']} gems ({k_diff['Medium']['onsets']} onsets, {k_diff['Medium']['chords']} chords, "
            f"{k_diff['Medium']['sustains']} sustains)\n"
            f"  - Easy   (60-64) : {k_diff['Easy']['gems']} gems ({k_diff['Easy']['onsets']} onsets, {k_diff['Easy']['chords']} chords, "
            f"{k_diff['Easy']['sustains']} sustains)\n"
            f"  - Pro Keys (48-72): X={pk_x_info.get('gems', 0)} gems ({pk_x_info.get('chords', 0)} chords, {pk_x_info.get('shifts', 0)} shifts) | "
            f"H={pk_h_info.get('gems', 0)} | M={pk_m_info.get('gems', 0)} (vp={pk_m_info.get('fixed_viewport', 0)}) | E={pk_e_info.get('gems', 0)}\n"
            f"  - Markers        : Overdrive (116): {keys_stats['overdrive_phrases']}",
            flush=True,
        )

        # Upgrade 4.2: Mirror synth-lead chart onto PART GUITAR when guitar.wav has 0 active chartable sections,
        # when synth_to_guitar=True, or when other.wav completely dominates a near-silent guitar.wav in synth_lead mode
        g_rms_mirror = float(stem_info.get("guitar", {}).get("rms", 0.0))
        o_rms_mirror = float(stem_info.get("other", {}).get("rms", 0.0))
        auto_synth_guitar_mirror = bool(
            (routing["keys_mode"] == "synth_lead" or keys_stats.get("synth_lead", False))
            and not bool(ctx.get("stereo_other_lead_transcribed", False))
            and g_rms_mirror < 0.005
            and o_rms_mirror >= 4.0 * max(g_rms_mirror, 1e-6)
        )
        can_mirror_guitar = bool(
            key_events_list
            and (routing["keys_mode"] == "synth_lead" or keys_stats.get("synth_lead", False) or routing["synth_to_guitar"])
            and not routing["guitar_explicit_false"]
            and (not cli_parts_set or "guitar" in cli_parts_set)
            and (
                guitar_playable_gems is None
                or guitar_playable_gems == 0
                or (
                    routing["synth_to_guitar"]
                    and float(stem_info.get("guitar", {}).get("rms", 0.0)) < 0.0025
                )
                or auto_synth_guitar_mirror
            )
        )
        if can_mirror_guitar:
            if "guitar" not in active_insts:
                active_insts = ["guitar"] + [ik for ik in active_insts if ik != "guitar"]
                track_headers, tk_lookup = build_headers_fn(active_insts)
            mg_tk, mg_ch = tk_lookup["guitar"]
            _, mirror_tick_to_bpm_fn = make_tempo_interpolators(beat_times, beat_ticks, global_bpm)
            mirror_bar_chroma = None
            if use_auto_polish and key_events_list:
                m_ch_src = other_wav if os.path.isfile(other_wav) else piano_wav
                mirror_bar_chroma = compute_bar_synchronous_chroma(
                    m_ch_src,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    total_ticks=int(beat_ticks[-1]) if len(beat_ticks) > 0 else None,
                    ticks_per_measure=bar_ticks_k,
                )
            mirror_trk, mirror_hopos, mirror_fstrums, mirror_stats = compile_key_events_to_guitar_mirror_track(
                key_events=key_events_list,
                beat_ticks=beat_ticks,
                global_bpm=global_bpm,
                tick_to_bpm_fn=mirror_tick_to_bpm_fn,
                tk=mg_tk,
                ch=mg_ch,
                medium_mode=medium_mode,
                guitar_dial=g_dial,
                auto_polish=use_auto_polish,
                emit_ld_range_shift=emit_yarg_ld,
                audio_chroma=mirror_bar_chroma,
                ticks_per_measure=bar_ticks_k,
            )
            if int(mirror_stats.get("playable_gems", 0)) > 0:
                built_tracks_by_inst["guitar"] = mirror_trk
                guitar_playable_gems = int(mirror_stats["playable_gems"])
                mirrored_synth_to_guitar = True
                polish_summary_by_inst["guitar"] = dict(
                    mirror_stats.get("polish_summary") or {"riffs_locked": 0, "stutters_smoothed": 0}
                )
                mg_diff = mirror_stats["difficulties"]
                print(
                    f"  [SynthMirror v5.5.0] Mirrored synth-lead onto PART GUITAR (tk={mg_tk}, ch={mg_ch}):\n"
                    f"PART GUITAR (tk={mg_tk}, ch={mg_ch}):\n"
                    f"  - Expert (96-100): {mirror_stats['playable_gems']} gems ({mirror_stats['onset_events']} onsets: "
                    f"{mirror_stats['single_notes']} single, {mirror_stats['chords']} chords, "
                    f"{mirror_stats['collapsed_chords']} collapsed) | Sustains: {mirror_stats['sustain_events']} ({mirror_stats['sustain_gems']} gems) | "
                    f"HOPOs (101): {mirror_hopos} | Force Strums (102): {mirror_fstrums}\n"
                    f"  - Hard   (84-88) : {mg_diff['Hard']['gems']} gems ({mg_diff['Hard']['onsets']} onsets, {mg_diff['Hard']['chords']} chords, "
                    f"{mg_diff['Hard']['sustains']} sustains, {mg_diff['Hard']['hopos']} HOPOs, {mg_diff['Hard'].get('force_strums', 0)} Force Strums)\n"
                    f"  - Medium (72-76) : {mg_diff['Medium']['gems']} gems ({mg_diff['Medium']['onsets']} onsets, {mg_diff['Medium']['chords']} chords, "
                    f"{mg_diff['Medium']['sustains']} sustains, {mg_diff['Medium']['orange_gems']} isolated Orange)\n"
                    f"  - Easy   (60-62) : {mg_diff['Easy']['gems']} gems ({mg_diff['Easy']['onsets']} onsets, {mg_diff['Easy']['chords']} chords, "
                    f"{mg_diff['Easy']['sustains']} sustains)\n"
                    f"  - Markers        : Overdrive (116): {mirror_stats['overdrive_phrases']}",
                    flush=True,
                )

    ctx["active_insts"] = active_insts
    ctx["track_headers"] = track_headers
    ctx["tk_lookup"] = tk_lookup
    ctx["k_dial"] = k_dial
    ctx["guitar_playable_gems"] = guitar_playable_gems
    ctx["pro_keys_tracks_map"] = pro_keys_tracks_map
    ctx["pro_keys_stats_map"] = pro_keys_stats_map
    ctx["mirrored_synth_to_guitar"] = mirrored_synth_to_guitar


def generate_guitar_and_bass_tracks(args) -> EventList:
    """Orchestrate Stage-3 transcription & compilation across Guitar, Bass, Drums, and Keys."""
    with song_audio_cache_scope():
        return _generate_guitar_and_bass_tracks_impl(args)


def _generate_guitar_and_bass_tracks_impl(args) -> EventList:
    """Internal implementation of Stage-3 orchestration running inside `song_audio_cache_scope()`."""
    guitar_wav = os.path.join(args.stem_dir, "guitar.wav")
    piano_wav = os.path.join(args.stem_dir, "piano.wav")
    other_wav = os.path.join(args.stem_dir, "other.wav")
    bass_wav = os.path.join(args.stem_dir, "bass.wav")
    drums_wav = os.path.join(args.stem_dir, "drums.wav")

    stem_info = inspect_stem_activity(args.stem_dir)
    song_id_hint = os.path.basename(os.path.normpath(args.stem_dir)) if args.stem_dir else args.title
    hints_map = load_chart_hints(
        input_dir=getattr(args, "input_dir", "") or None,
        extra_hints_path=getattr(args, "hints_json", "") or None,
    )
    midi_out_parent = os.path.basename(os.path.dirname(os.path.abspath(getattr(args, "midi_out", "") or "")))
    stage3_is_benchmark = bool(
        getattr(args, "benchmark", False)
        or has_benchmark_prefix(midi_out_parent)
    )
    resolved_hints = resolve_song_chart_hints(
        song_id=song_id_hint,
        title=args.title,
        hints_map=hints_map,
        cli_profile=getattr(args, "profile", "") or None,
        cli_parts=getattr(args, "parts", None),
        artist=getattr(args, "artist", "") or "",
        cli_dial=getattr(args, "dial", None),
        cli_guitar_dial=getattr(args, "guitar_dial", None),
        cli_bass_dial=getattr(args, "bass_dial", None),
        cli_drums_dial=getattr(args, "drums_dial", None),
        cli_keys_dial=getattr(args, "keys_dial", None),
        cli_pro_keys_dial=getattr(args, "pro_keys_dial", None),
        is_benchmark=stage3_is_benchmark,
        cli_guitar_voice=getattr(args, "guitar_voice", None),
        cli_genre=(None if getattr(args, "genre", "auto") == "auto" else getattr(args, "genre", None)),
    )
    # Apply explicit Stage 3 CLI overrides forwarded from SongChartJob / AI Song Advisor
    if getattr(args, "no_guitar", False):
        resolved_hints["guitar"] = False
        if isinstance(resolved_hints.get("active_insts"), list):
            resolved_hints["active_insts"] = [x for x in resolved_hints["active_insts"] if x != "guitar"]
    if getattr(args, "no_drums", False):
        resolved_hints["drums"] = False
        if isinstance(resolved_hints.get("active_insts"), list):
            resolved_hints["active_insts"] = [x for x in resolved_hints["active_insts"] if x != "drums"]
    if getattr(args, "no_keys", False):
        resolved_hints["keys"] = False
        resolved_hints["keys_enabled"] = False
        if isinstance(resolved_hints.get("active_insts"), list):
            resolved_hints["active_insts"] = [x for x in resolved_hints["active_insts"] if x != "keys"]
    cli_keys_mode = str(getattr(args, "keys_mode", "") or "").strip().lower()
    if cli_keys_mode:
        if cli_keys_mode == "disabled":
            resolved_hints["keys"] = False
            resolved_hints["keys_enabled"] = False
        else:
            resolved_hints["keys"] = cli_keys_mode
            resolved_hints["keys_enabled"] = True
            resolved_hints["fold_disabled_keys_into_guitar"] = False
    cli_bass_mode = str(getattr(args, "bass_mode", "") or "").strip().lower()
    if cli_bass_mode:
        resolved_hints["bass"] = False if cli_bass_mode == "disabled" else cli_bass_mode
    if getattr(args, "guitar_merge_other", False):
        resolved_hints["guitar_merge_other"] = True
    if getattr(args, "synth_to_guitar", False):
        resolved_hints["synth_to_guitar"] = True

    out_target = normalize_output_target(getattr(args, "target", DEFAULT_OUTPUT_TARGET))
    emit_yarg_ld = bool(OUTPUT_TARGET_PROFILES[out_target]["emit_yarg_ld_range_shift"])
    g_dial = int(resolved_hints["guitar_dial"])
    b_dial = int(resolved_hints["bass_dial"])
    d_dial = int(resolved_hints["drums_dial"])
    k_dial = int(resolved_hints["keys_dial"])
    pk_dial = int(resolved_hints["pro_keys_dial"])
    if any(dv != DEFAULT_INSTRUMENT_DIAL for dv in (g_dial, b_dial, d_dial, k_dial, pk_dial)):
        print(
            f"  [InstrumentDials] guitar={g_dial}, bass={b_dial}, drums={d_dial}, keys={k_dial}, pro_keys={pk_dial}",
            flush=True,
        )
    use_orch_drums = bool(getattr(args, "orchestral_drums", False) or resolved_hints.get("orchestral_drums", False))
    use_group_play_drums = bool(
        getattr(args, "group_play_drums", False)
        or resolved_hints.get("group_play_drums", False)
        or resolved_hints.get("ensemble_mode", False)
    )
    routing = detect_preflight_stem_routing(
        args.stem_dir,
        mix_wav=args.mix_wav,
        stem_info=stem_info,
        resolved_hints=resolved_hints,
        orchestral_drums=use_orch_drums,
        group_play_drums=use_group_play_drums,
        bass_companion_mode=str(getattr(args, "bass_companion_mode", "off") or "off").strip().lower(),
    )
    if (
        routing["matched_patterns"]
        or routing["profile"] != "full_band"
        or routing["auto_drumless"]
        or routing["auto_acoustic_duo"]
        or routing["auto_synth_lead"]
        or (not routing["guitar_enabled"])
        or (routing["keys_enabled"] is False)
        or (not routing["vocals_enabled"])
    ):
        print(
            f"  [PreFlight v5.4.4] profile='{routing['profile']}' "
            f"(matched={routing['matched_patterns'] or ['auto']}) | "
            f"drums={routing['drums_enabled']} (auto_drumless={routing['auto_drumless']}) | "
            f"guitar={routing['guitar_enabled']} (merge_other={routing['guitar_merge_other']}) | "
            f"bass='{routing['bass_mode']}' (auto_duo={routing['auto_acoustic_duo']}) | "
            f"keys='{routing['keys_mode']}' (auto_synth={routing['auto_synth_lead']}) | "
            f"vocals={routing['vocals_enabled']} | "
            f"lyrics_guard='{routing['lyrics_guard'] or 'default'}'",
            flush=True,
        )

    detected_genre = auto_detect_genre(args.stem_dir, stem_info, ai_mode_arg=args.ai_mode)
    ai_prof = stem_info.get("ai_profile") or detect_ai_music_profile(args.stem_dir, stem_info, ai_mode_arg=args.ai_mode)
    stem_info["ai_profile"] = ai_prof
    use_ai_mode = bool(ai_prof["ai_mode"])
    _has_raw_df_stage3 = has_raw_deformer_granular_stems(args.stem_dir)
    ghost_info = detect_ghost_piano_bleed(args.stem_dir, stem_info)
    piano_rms_val = float(stem_info.get("piano", {}).get("rms", 0.0))
    other_rms_val = float(stem_info.get("other", {}).get("rms", 0.0))
    guitar_rms_val = float(stem_info.get("guitar", {}).get("rms", 0.0))
    has_strong_other_keys_gate = (other_rms_val >= 0.025) and (other_rms_val >= 0.65 * guitar_rms_val)
    force_keys_active = bool(args.force_keys or (routing["keys_enabled"] is True))
    is_ghost_piano = bool(
        (
            bool(ghost_info.get("is_ghost_piano", False))
            or (not _has_raw_df_stage3 and use_ai_mode and piano_rms_val < 0.0045 and not has_strong_other_keys_gate)
        )
        and not force_keys_active
    )
    reclaim_ghost_into_guitar = bool(is_ghost_piano and not _has_raw_df_stage3)
    if is_ghost_piano and detected_genre == "keys_indie":
        detected_genre = (
            "classic_rock"
            if (guitar_rms_val >= 1.65 * max(other_rms_val, 1e-6) and piano_rms_val < 0.005)
            else "indie_rock"
        )
    acoustic_bleed_info = detect_acoustic_guitar_percussion_and_bass_bleed(args.stem_dir, stem_info)
    is_acoustic_slap_drums = bool(acoustic_bleed_info.get("is_acoustic_slap_drums", False))
    is_acoustic_thumb_bass = bool(
        acoustic_bleed_info.get("is_acoustic_thumb_bass", False)
        and routing["bass_mode"] != "rhythm_split"
        and not routing["bass_explicit"]
    )
    hint_genre = str(routing.get("genre", "auto") or "auto").strip().lower()
    genre_key = (
        args.genre
        if args.genre != "auto"
        else (hint_genre if hint_genre in GENRE_PRESETS else detected_genre)
    )
    preset = GENRE_PRESETS[genre_key]

    use_banjo_mode = bool(args.banjo_mode or preset["banjo_mode"])
    use_piano_blend = bool(args.lead_blend_piano or preset["lead_blend_piano"] or reclaim_ghost_into_guitar)
    medium_mode = preset["medium_mode"]

    print(f"Loading beat grid from '{args.grid_out}'...", flush=True)
    with np.load(args.grid_out) as grid_data:
        beat_times = np.array(grid_data["beat_times"], copy=True)
        beat_ticks = np.array(grid_data["beat_ticks"], copy=True)
        global_bpm = float(grid_data["global_bpm"])
        kick_ticks_arr = list(grid_data["kick_ticks"]) if "kick_ticks" in grid_data else None
    if not routing["drums_enabled"]:
        kick_ticks_arr = None
    _ts_n_ctx, _ts_d_ctx, _bpb_ctx = load_beat_grid_meter(getattr(args, "grid_out", None))
    _bar_ticks_ctx = max(TICKS_PER_BEAT, int(round(int(_ts_n_ctx) * (4.0 * TICKS_PER_BEAT / float(max(1, int(_ts_d_ctx)))))))

    # v8.0.0 DeFormer 12-Stem Guitar Router (`smart_handoff` [default] | `dual` | `combined`):
    # When isolated `e_guitar.wav` + `ac_guitar.wav` exist (and Ensemble Mode isn't overriding),
    # route Stage 3 analysis cleanly while leaving canonical `guitar.wav` intact for Stage 4 audio.
    canon_guitar_wav = guitar_wav
    deformer_guitar_mode = str(getattr(args, "deformer_guitar_mode", "smart_handoff") or "smart_handoff").strip().lower()
    can_emit_part_rhythm = bool(getattr(args, "rhythm_track", False) and out_target != "rb3")
    if deformer_guitar_mode == "dual" and not can_emit_part_rhythm:
        print(
            f"  [DeFormerDualRouter] PART RHYTHM unavailable (rhythm_track={bool(getattr(args, 'rhythm_track', False))}, "
            f"target='{out_target}') -> falling back to unified 'smart_handoff' so acoustic guitar isn't dropped",
            flush=True,
        )
        deformer_guitar_mode = "smart_handoff"
    deformer_routing_info: dict = {}
    deformer_suppress_rhythm_split = False
    deformer_auto_rhythm_wav: str | None = None
    _has_df_guitar_pair = (
        os.path.isfile(os.path.join(args.stem_dir, "e_guitar.wav"))
        and os.path.isfile(os.path.join(args.stem_dir, "ac_guitar.wav"))
        and not bool(resolved_hints.get("ensemble_mode", False))
        and _has_raw_df_stage3
        and routing["guitar_enabled"]
    )
    if _has_df_guitar_pair and deformer_guitar_mode == "smart_handoff":
        df_ho_wav = os.path.join(args.stem_dir, "_deformer_smart_guitar.wav")
        deformer_routing_info = build_deformer_smart_guitar_handoff_wav(
            stem_dir=args.stem_dir,
            beat_times=beat_times,
            out_wav=df_ho_wav,
            beats_per_bar=int(_bpb_ctx),
        )
        if deformer_routing_info.get("applied") and os.path.isfile(df_ho_wav):
            guitar_wav = df_ho_wav
            deformer_suppress_rhythm_split = True
            print(
                f"  [DeFormerSmartHandoff] mode='{deformer_routing_info['mode']}' "
                f"(e_rms={deformer_routing_info['rms_e']:.3f}, ac_rms={deformer_routing_info['rms_a']:.3f}, "
                f"handoff_spans={deformer_routing_info['spans']}) -> single unified PART GUITAR",
                flush=True,
            )
    elif _has_df_guitar_pair and deformer_guitar_mode == "dual":
        pair_info = resolve_deformer_guitar_pair_mode(args.stem_dir)
        deformer_routing_info = pair_info
        if pair_info.get("available") and not pair_info.get("no_guitar"):
            if pair_info.get("ac_only"):
                guitar_wav = pair_info["ac_guitar_wav"]
                deformer_suppress_rhythm_split = True
                print(
                    f"  [DeFormerDualRouter] acoustic-only fallback (e_rms={pair_info['rms_e']:.3f}, "
                    f"ac_rms={pair_info['rms_a']:.3f}) -> PART GUITAR = ac_guitar.wav",
                    flush=True,
                )
            else:
                # Pre-verify dual-guitar eligibility before committing PART GUITAR to e_guitar.wav alone
                cand_rhy_df = pair_info["ac_guitar_wav"] if float(pair_info.get("rms_a", 0.0)) >= 0.008 else None
                pre_dual_chk = detect_dual_guitar_presence(
                    guitar_wav=(canon_guitar_wav if os.path.isfile(canon_guitar_wav) else pair_info["e_guitar_wav"]),
                    lead_guitar_wav=(pair_info["e_guitar_wav"] if cand_rhy_df else None),
                    rhythm_guitar_wav=cand_rhy_df,
                    auto_discover_split_stems=False,
                )
                if not pre_dual_chk.get("has_dual_guitars", False) and float(pair_info.get("rms_a", 0.0)) >= 0.008:
                    df_ho_wav = os.path.join(args.stem_dir, "_deformer_smart_guitar.wav")
                    ho_fb = build_deformer_smart_guitar_handoff_wav(
                        stem_dir=args.stem_dir,
                        beat_times=beat_times,
                        out_wav=df_ho_wav,
                        beats_per_bar=int(_bpb_ctx),
                    )
                    if ho_fb.get("applied") and os.path.isfile(df_ho_wav):
                        guitar_wav = df_ho_wav
                        deformer_suppress_rhythm_split = True
                        deformer_routing_info = ho_fb
                        print(
                            f"  [DeFormerDualRouter] Split vetoed ({pre_dual_chk.get('reason')}) -> "
                            f"falling back to Smart Handoff so acoustic sections stay playable",
                            flush=True,
                        )
                    else:
                        guitar_wav = canon_guitar_wav
                else:
                    guitar_wav = pair_info["e_guitar_wav"]
                    deformer_auto_rhythm_wav = cand_rhy_df
                    print(
                        f"  [DeFormerDualRouter] PART GUITAR = e_guitar.wav (rms={pair_info['rms_e']:.3f}) | "
                        f"PART RHYTHM = {'ac_guitar.wav' if deformer_auto_rhythm_wav else 'stereo e_guitar'} "
                        f"(ac_rms={pair_info['rms_a']:.3f})",
                        flush=True,
                    )

    use_auto_polish = bool(getattr(args, "auto_polish", False))
    use_auto_dial = bool(getattr(args, "auto_dial", False))
    polish_summary_by_inst: dict[str, dict] = {
        "guitar": {"riffs_locked": 0, "stutters_smoothed": 0},
        "bass": {"riffs_locked": 0, "stutters_smoothed": 0},
        "drums": {"riffs_locked": 0, "stutters_smoothed": 0},
        "keys": {"riffs_locked": 0, "stutters_smoothed": 0},
    }
    auto_dial_adjustments: list[dict] = []

    if args.refresh_drums or not routing["drums_enabled"]:
        pre_drums_track, pre_drum_counts = None, None
    else:
        pre_drums_track, pre_drum_counts = load_cached_drums_from_npz(
            args.grid_out,
            drums_dial=d_dial,
            auto_polish=use_auto_polish,
            orchestral_drums=use_orch_drums,
            stem_dir=args.stem_dir,
            ai_mode=use_ai_mode,
            group_play_drums=use_group_play_drums,
        )
    drums_rms_val = float(stem_info.get("drums", {}).get("rms", 0.0))
    drums_gate_ok = bool(drums_rms_val >= 0.0035 and not is_acoustic_slap_drums)
    if use_group_play_drums:
        drums_gate_ok = True
    elif use_orch_drums:
        min_orch_p95 = 0.0018 if d_dial >= 6 else 0.0025
        if pre_drum_counts is not None and "Drums_P95_5s" in pre_drum_counts:
            orch_p95_val = float(pre_drum_counts["Drums_P95_5s"])
        else:
            y_dr_chk = librosa.load(drums_wav, sr=11025, mono=True)[0] if os.path.exists(drums_wav) else np.zeros(11025, dtype=np.float32)
            orch_p95_val = compute_sliding_window_rms_p95(y_dr_chk, sr=11025, window_sec=5.0, hop_sec=0.5)
            if orch_p95_val < min_orch_p95 and os.path.exists(other_wav) and not _has_raw_df_stage3:
                y_o_chk = extract_other_percussive_foldin(other_wav, sr=11025, target_len=len(y_dr_chk))
                y_comb_chk = (y_dr_chk + y_o_chk) if (y_o_chk.size == y_dr_chk.size and y_o_chk.size > 0) else y_dr_chk
                orch_p95_val = compute_sliding_window_rms_p95(y_comb_chk, sr=11025, window_sec=5.0, hop_sec=0.5)
        drums_gate_ok = bool(orch_p95_val >= min_orch_p95)
    if (
        routing["drums_enabled"]
        and pre_drum_counts is None
        and drums_gate_ok
        and (os.path.exists(drums_wav) or use_orch_drums)
    ):
        print(
            f"Upgrading Stage 2 PART DRUMS cache to {DRUM_ENGINE_VERSION} (reusing cached beat_times from '{args.grid_out}')...",
            flush=True,
        )
        y_dr_pre, sr_dr_pre = (
            librosa.load(drums_wav, sr=DRUMS_SR, mono=True)
            if os.path.exists(drums_wav)
            else (np.zeros(int(max(1.0, float(beat_times[-1])) * DRUMS_SR), dtype=np.float32), DRUMS_SR)
        )
        pre_drums_track, pre_drum_counts = detect_multiband_drums(
            y_dr_pre,
            sr_dr_pre,
            beat_times,
            beat_ticks,
            mix_wav=args.mix_wav,
            ai_mode=use_ai_mode,
            stem_dir=args.stem_dir,
            drums_midi=None,
            drums_dial=d_dial,
            auto_polish=use_auto_polish,
            orchestral_drums=use_orch_drums,
            ticks_per_measure=_bar_ticks_ctx,
            group_play_drums=use_group_play_drums,
        )
        save_drums_to_grid_npz(
            args.grid_out,
            beat_times,
            beat_ticks,
            global_bpm,
            pre_drums_track,
            pre_drum_counts,
            drums_dial=d_dial,
            auto_polish=use_auto_polish,
            orchestral_drums=use_orch_drums,
            stem_dir=args.stem_dir,
            ai_mode=use_ai_mode,
            group_play_drums=use_group_play_drums,
        )
        kick_ticks_arr = list(pre_drum_counts.get("Kick_Ticks", []))

    if pre_drum_counts is not None:
        if "Onsets" in pre_drum_counts:
            drum_onset_cnt = int(pre_drum_counts["Onsets"])
        elif pre_drums_track is not None:
            drum_onset_cnt = len({int(ev.t) for ev in pre_drums_track if isinstance(ev, NoteEvent) and 96 <= int(ev.n) <= 100})
        else:
            drum_onset_cnt = int(pre_drum_counts.get("Playable_Gems", 0))
    else:
        drum_onset_cnt = 0

    requested_insts = [
        s.strip().lower() for s in args.instruments.split(",") if s.strip()
    ]
    cli_parts_set = (
        {t.strip().lower() for t in str(getattr(args, "parts", "") or "").replace(";", ",").split(",") if t.strip()}
        if getattr(args, "parts", None)
        else set()
    )
    if force_keys_active and "keys" not in requested_insts and (not cli_parts_set or "keys" in cli_parts_set):
        requested_insts.append("keys")
    if routing["bass_mode"] == "rhythm_split" and "bass" not in requested_insts and (not cli_parts_set or "bass" in cli_parts_set):
        requested_insts.append("bass")

    active_insts = []
    skipped_insts = []
    ghost_skipped_msg = ""
    drumless_skipped_msg = ""
    thumb_bass_skipped_msg = ""
    for inst in ["guitar", "bass", "drums", "keys"]:
        if inst not in requested_insts:
            continue
        if inst == "guitar" and not routing["guitar_enabled"]:
            skipped_insts.append("PART GUITAR (suppressed via pre-flight routing -> folded into PART KEYS)")
            continue
        if inst == "bass" and not routing["bass_enabled"]:
            skipped_insts.append("PART BASS (suppressed via pre-flight routing)")
            continue
        if inst == "drums" and not routing["drums_enabled"]:
            drumless_skipped_msg = (
                f"Suppressed drumless stem via pre-flight routing (reclaiming high-freq transients): "
                f"PART DRUMS (drums_rms={drums_rms_val:.4f}, mix_rms={routing['mix_rms']:.4f})"
            )
            continue
        if inst == "keys" and routing["keys_enabled"] is False:
            skipped_insts.append("PART KEYS (suppressed via pre-flight routing -> folded >=180Hz into PART GUITAR)")
            continue

        if inst == "bass" and routing["bass_mode"] == "rhythm_split":
            active_insts.append(inst)
            continue
        if inst == "keys" and routing["keys_enabled"] is True:
            active_insts.append(inst)
            continue

        stem_key = "piano" if inst == "keys" else inst
        is_stem_active = stem_info.get(stem_key, {}).get("active", False)
        if inst == "bass" and is_acoustic_thumb_bass and not args.no_auto_skip_empty:
            thumb_bass_skipped_msg = (
                f"Auto-skipped acoustic thumb-bass bleed (reclaimed 0.35x into PART GUITAR): "
                f"PART BASS (bass_rms={acoustic_bleed_info['bass_rms']:.4f} = "
                f"{acoustic_bleed_info['bass_to_guitar_ratio']*100.0:.1f}% of guitar_rms={acoustic_bleed_info['guitar_rms']:.4f}, "
                f"env_corr={acoustic_bleed_info.get('bass_env_corr', 0.0):.2f}, "
                f"onset_coin={acoustic_bleed_info.get('bass_onset_coincidence', 0.0)*100.0:.0f}%)"
            )
            continue
        if inst == "drums" and not args.no_auto_skip_empty:
            if not use_orch_drums:
                if is_acoustic_slap_drums:
                    drumless_skipped_msg = (
                        f"Auto-skipped percussive guitar-slap bleed in drums.wav: "
                        f"PART DRUMS (drums_rms={acoustic_bleed_info['drums_rms']:.4f} = "
                        f"{acoustic_bleed_info['drums_to_guitar_ratio']*100.0:.1f}% of guitar_rms={acoustic_bleed_info['guitar_rms']:.4f}, "
                        f"hat_ratio={acoustic_bleed_info.get('hat_ratio', 0.0):.3f}, "
                        f"env_corr={acoustic_bleed_info.get('drums_env_corr', 0.0):.2f}, "
                        f"onset_coin={acoustic_bleed_info.get('drums_onset_coincidence', 0.0)*100.0:.0f}%)"
                    )
                    continue
                if drums_rms_val < 0.0035 or drum_onset_cnt < 25:
                    drumless_skipped_msg = (
                        f"Auto-skipped silent drum stem (acoustic/drumless track): "
                        f"PART DRUMS (drums_rms={drums_rms_val:.4f}, onsets={drum_onset_cnt})"
                    )
                    continue
            else:
                if (not drums_gate_ok) or drum_onset_cnt < 8:
                    drumless_skipped_msg = (
                        f"Auto-skipped silent orchestral drum stem: "
                        f"PART DRUMS (drums_rms={drums_rms_val:.4f}, onsets={drum_onset_cnt})"
                    )
                    continue
        if inst == "keys" and is_ghost_piano and not args.no_auto_skip_empty and not force_keys_active:
            if str(ghost_info.get("reason", "")).startswith("deformer_keys_synth_"):
                ghost_label = (
                    "DeFormer high-octave keys_synth whistle"
                    if ghost_info.get("reason") == "deformer_keys_synth_whistle"
                    else "DeFormer keys_synth bleed"
                )
                ghost_skipped_msg = (
                    f"Auto-skipped {ghost_label} (preserved in song.ogg without polluting guitar): "
                    f"PART KEYS (piano_rms={ghost_info['piano_rms']:.4f} [ac={ghost_info.get('piano_acoustic_rms', 0.0):.4f}, "
                    f"ks={ghost_info.get('keys_synth_rms', 0.0):.4f}] = "
                    f"{ghost_info['rms_ratio']*100.0:.1f}% of guitar_rms={ghost_info['guitar_rms']:.4f}, "
                    f"env_corr={ghost_info.get('env_corr', 0.0):.2f}, "
                    f"onset_coin={ghost_info.get('onset_coincidence', 0.0)*100.0:.0f}%)"
                )
            else:
                ghost_skipped_msg = (
                    f"Auto-skipped ghost piano stem (reclaimed into PART GUITAR): "
                    f"PART KEYS (piano_rms={ghost_info['piano_rms']:.4f} = "
                    f"{ghost_info['rms_ratio']*100.0:.1f}% of guitar_rms={ghost_info['guitar_rms']:.4f}, "
                    f"active_bars={ghost_info['piano_active_bar_ratio']*100.0:.0f}%, "
                    f"env_corr={ghost_info.get('env_corr', 0.0):.2f}, "
                    f"onset_coin={ghost_info.get('onset_coincidence', 0.0)*100.0:.0f}%)"
                )
            continue
        if (
            not args.no_auto_skip_empty
            and not is_stem_active
            and not (inst == "drums" and use_orch_drums and drums_gate_ok)
            and not (inst == "keys" and (preset.get("force_include_keys", False) or force_keys_active))
        ):
            skipped_insts.append(
                f"PART {inst.upper()} ({stem_key}.wav silent: RMS={stem_info.get(stem_key, {}).get('rms', 0.0):.5f})"
            )
            continue
        active_insts.append(inst)

    if "drums" not in active_insts:
        kick_ticks_arr = None
        if drums_rms_val >= 0.0005:
            routing["reclaim_drumless_transients"] = True

    print(
        f"Loaded {len(beat_times)} beat anchors | Global BPM: {global_bpm:.2f} "
        f"| Genre Preset: {genre_key} ({preset['label']}) | AI Mode: {use_ai_mode}",
        flush=True,
    )
    if skipped_insts:
        print(f"Auto-skipped empty stems: {', '.join(skipped_insts)}", flush=True)
    if drumless_skipped_msg:
        print(drumless_skipped_msg, flush=True)
    if thumb_bass_skipped_msg:
        print(thumb_bass_skipped_msg, flush=True)
    if ghost_skipped_msg:
        print(ghost_skipped_msg, flush=True)

    inst_meta_map = {
        "guitar": ("PART GUITAR", 1),
        "bass": ("PART BASS", 2),
        "drums": ("PART DRUMS", 10),
        "keys": ("PART KEYS", 3),
    }

    def _build_headers_and_lookup(inst_list: list[str]):
        headers = []
        lookup = {}
        for idx_tk, inst_k in enumerate(inst_list, start=1):
            t_name, ch_num = inst_meta_map[inst_k]
            headers.append((t_name, idx_tk, ch_num))
            lookup[inst_k] = (idx_tk, ch_num)
        return headers, lookup

    track_headers, tk_lookup = _build_headers_and_lookup(active_insts)

    # Prevent PART GUITAR from double-charting piano.wav when PART KEYS is active
    use_piano_blend = bool(
        args.lead_blend_piano
        or reclaim_ghost_into_guitar
        or routing["fold_disabled_keys_into_guitar"]
        or (preset["lead_blend_piano"] and "keys" not in tk_lookup)
    )

    print(
        f"Building Track 0 dynamic conductor score for '{args.title}' "
        f"(Tracks: {', '.join(t[0] for t in track_headers)})...",
        flush=True,
    )
    conductor_track = build_dynamic_conductor(
        beat_times, global_bpm, song_title=args.title, track_headers=track_headers
    )

    print(f"\n=== FULL 4-DIFFICULTY RB3 CUSTOMS CHART SUMMARY ({args.title} | {genre_key}) ===", flush=True)

    built_tracks_by_inst: dict[str, EventList] = {}
    companion_bass_bar_spans: list[tuple[int, int]] = []
    raw_guitar_events_for_bass = []
    rescued_gtr_box: dict = {}
    guitar_playable_gems: int | None = None
    rhythm_split_lower_events: list[dict] | None = None
    rhythm_split_cqt_mag: np.ndarray | None = None
    mirrored_synth_to_guitar = False

    intensity_scale = {"chill": 0.82, "standard": 1.0, "technical": 1.20}.get(args.intensity, 1.0)
    g_nps_dial_scale = float(resolve_instrument_dial_params("GUITAR", g_dial)["nps_scale"])
    song_dur_est = float(beat_times[-1] - beat_times[0]) if len(beat_times) >= 2 else 180.0
    g_crest_est = float(stem_info.get("guitar", {}).get("crest", 2.5))
    guitar_ref_target_nps = (
        2.30 * intensity_scale
        if g_crest_est < 3.10
        else ((2.02 if song_dur_est > 180.0 else 2.95) * intensity_scale)
    ) * g_nps_dial_scale

    use_rhythm_split = bool(
        routing["bass_mode"] == "rhythm_split"
        and "guitar" in tk_lookup
        and "bass" in tk_lookup
        and os.path.exists(guitar_wav)
    )
    if use_rhythm_split:
        upper_evs, lower_evs, rhythm_split_cqt_mag, split_stats = extract_dual_guitar_rhythm_split(
            guitar_wav=guitar_wav,
            other_wav=other_wav if os.path.exists(other_wav) else None,
            drums_wav=drums_wav if (routing["reclaim_drumless_transients"] and os.path.exists(drums_wav)) else None,
            mix_wav=args.mix_wav,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            intensity=args.intensity,
            reclaim_drums_transients=routing["reclaim_drumless_transients"],
            guitar_dial=g_dial,
            bass_dial=b_dial,
        )
        rhythm_split_lower_events = lower_evs
        print(
            f"  [RhythmSplit v5.4.4] Dual-Guitar Voice Split: upper_events={split_stats['upper_events']}, "
            f"lower_events={split_stats['lower_events']} (median_split_midi={split_stats['median_split_midi']:.1f})",
            flush=True,
        )


    acoustic_blueprint = build_acoustic_song_blueprint(
        stem_dir=args.stem_dir,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        stem_info=stem_info,
        routing=routing,
        is_acoustic_thumb_bass=is_acoustic_thumb_bass,
        beats_per_bar=int(_bpb_ctx),
    )
    if acoustic_blueprint.get("active_rules"):
        bp_parts = [
            f"archetype='{acoustic_blueprint['song_archetype']}'",
            f"rules=[{', '.join(acoustic_blueprint['active_rules'])}]",
        ]
        if acoustic_blueprint["bass_in_guitar_bars"]:
            bg_fmt = ", ".join(
                f"{b0}-{b1}" if b0 != b1 else f"{b0}"
                for b0, b1 in acoustic_blueprint["bass_in_guitar_spans"][:6]
            )
            bp_parts.append(
                f"bass_in_guitar={len(acoustic_blueprint['bass_in_guitar_bars'])} bars (Bars {bg_fmt})"
            )
        if acoustic_blueprint.get("solo_guitar_intro_bars"):
            sgi_fmt = ", ".join(
                f"{b0}-{b1}" if b0 != b1 else f"{b0}"
                for b0, b1 in acoustic_blueprint.get("solo_guitar_intro_spans", [])[:4]
            )
            bp_parts.append(
                f"solo_guitar_intro={len(acoustic_blueprint['solo_guitar_intro_bars'])} bars (Bars {sgi_fmt})"
            )
        if acoustic_blueprint["compressed_wall_bars"]:
            bp_parts.append(f"loud_wall={len(acoustic_blueprint['compressed_wall_bars'])} bars")
        if acoustic_blueprint["quiet_valley_bars"]:
            bp_parts.append(f"quiet_valleys={len(acoustic_blueprint['quiet_valley_bars'])} bars")
        print(f"  [AcousticBlueprint] {' | '.join(bp_parts)}", flush=True)

    stage_ctx = {
        "args": args,
        "routing": routing,
        "stem_info": stem_info,
        "acoustic_blueprint": acoustic_blueprint,
        "preset": preset,
        "beat_times": beat_times,
        "beat_ticks": beat_ticks,
        "global_bpm": global_bpm,
        "beats_per_bar": int(_bpb_ctx),
        "bar_ticks": int(_bar_ticks_ctx),
        "kick_ticks_arr": kick_ticks_arr,
        "guitar_wav": guitar_wav,
        "bass_wav": bass_wav,
        "drums_wav": drums_wav,
        "piano_wav": piano_wav,
        "other_wav": other_wav,
        "g_dial": g_dial,
        "b_dial": b_dial,
        "d_dial": d_dial,
        "k_dial": k_dial,
        "pk_dial": pk_dial,
        "canon_guitar_wav": canon_guitar_wav,
        "use_ai_mode": use_ai_mode,
        "is_ghost_piano": is_ghost_piano,
        "reclaim_ghost_into_guitar": reclaim_ghost_into_guitar,
        "is_acoustic_thumb_bass": is_acoustic_thumb_bass,
        "use_banjo_mode": use_banjo_mode,
        "use_piano_blend": use_piano_blend,
        "medium_mode": medium_mode,
        "emit_yarg_ld": emit_yarg_ld,
        "use_auto_polish": use_auto_polish,
        "use_auto_dial": use_auto_dial,
        "use_orchestral_drums": use_orch_drums,
        "use_group_play_drums": use_group_play_drums,
        "polish_summary_by_inst": polish_summary_by_inst,
        "auto_dial_adjustments": auto_dial_adjustments,
        "pre_drums_track": pre_drums_track,
        "pre_drum_counts": pre_drum_counts,
        "cli_parts_set": cli_parts_set,
        "active_insts": active_insts,
        "track_headers": track_headers,
        "tk_lookup": tk_lookup,
        "built_tracks_by_inst": built_tracks_by_inst,
        "companion_bass_bar_spans": companion_bass_bar_spans,
        "raw_guitar_events_for_bass": raw_guitar_events_for_bass,
        "rescued_gtr_box": rescued_gtr_box,
        "guitar_playable_gems": guitar_playable_gems,
        "guitar_ref_target_nps": guitar_ref_target_nps,
        "song_dur_est": song_dur_est,
        "use_rhythm_split": use_rhythm_split,
        "upper_evs": upper_evs if use_rhythm_split else [],
        "rhythm_split_lower_events": rhythm_split_lower_events,
        "rhythm_split_cqt_mag": rhythm_split_cqt_mag,
        "mirrored_synth_to_guitar": mirrored_synth_to_guitar,
        "guitar_bar_chroma": None,
        "guitar_events": [],
        "guitar_stats": {},
        "guitar_track": None,
        "active_bass_pitches_by_bar": {},
        "final_drum_counts": None,
        "pro_keys_tracks_map": {},
        "pro_keys_stats_map": {},
    }
    _compile_stage3_guitar(stage_ctx, _build_headers_and_lookup)
    _compile_stage3_bass(stage_ctx, _build_headers_and_lookup)
    _compile_stage3_drums(stage_ctx)
    _compile_stage3_keys_and_mirror(stage_ctx, _build_headers_and_lookup)
    active_insts = stage_ctx["active_insts"]
    track_headers = stage_ctx["track_headers"]
    tk_lookup = stage_ctx["tk_lookup"]
    companion_bass_bar_spans = stage_ctx["companion_bass_bar_spans"]
    final_drum_counts = stage_ctx["final_drum_counts"]
    pro_keys_tracks_map = stage_ctx["pro_keys_tracks_map"]
    mirrored_synth_to_guitar = stage_ctx["mirrored_synth_to_guitar"]

    # Opt-in Clone Hero / YARG native PART RHYTHM second-guitar track (Option 2; never emitted on strict RB3)
    # Compiled BEFORE Part 3.5 Overdrive coordination so PART RHYTHM participates in synchronized
    # Band Unisons and strictly obeys endgame solo/unison Overdrive cutoffs (CARV compliance).
    rhythm_guitar_detection: dict | None = None
    rhy_trk_compiled: EventList | None = None
    if bool(getattr(args, "rhythm_track", False)) and "guitar" in built_tracks_by_inst and os.path.exists(guitar_wav):
        if out_target == "rb3":
            rhythm_guitar_detection = {
                "requested": True,
                "emitted": False,
                "source": "none",
                "confidence": 0.0,
                "reason": "skipped on strict rb3 target",
            }
            print(
                "  [PartRhythm] Skipping --rhythm-track on --target rb3 (strict RB3/Magma does not support PART RHYTHM; use --target yarg or clonehero).",
                flush=True,
            )
        elif mirrored_synth_to_guitar:
            rhythm_guitar_detection = {
                "requested": True,
                "emitted": False,
                "source": "none",
                "confidence": 0.0,
                "reason": "PART GUITAR is SynthMirror (no live dual guitars)",
            }
            print(
                "  [PartRhythmAutoGate] Skipped PART RHYTHM: PART GUITAR is SynthMirror (no live dual guitars).",
                flush=True,
            )
        elif str(routing.get("bass_mode", "")).strip().lower() == "rhythm_split":
            rhythm_guitar_detection = {
                "requested": True,
                "emitted": False,
                "source": "none",
                "confidence": 0.0,
                "reason": "solo acoustic rhythm_split track (PART BASS already carries lower guitar voice)",
            }
            print(
                "  [PartRhythmAutoGate] Skipped PART RHYTHM: solo acoustic rhythm_split track "
                "(PART BASS already carries lower guitar voice).",
                flush=True,
            )
        elif deformer_suppress_rhythm_split and not getattr(args, "rhythm_guitar_wav", None):
            rhythm_guitar_detection = {
                "requested": True,
                "emitted": False,
                "source": "deformer_smart_handoff",
                "confidence": 0.0,
                "reason": "DeFormer Smart Handoff mode active (unified single PART GUITAR)",
            }
            print(
                "  [PartRhythmAutoGate] Skipped PART RHYTHM: DeFormer Smart Handoff mode active "
                "(use --deformer-guitar-mode dual to split e_guitar + ac_guitar).",
                flush=True,
            )
        else:
            explicit_rhy_wav = getattr(args, "rhythm_guitar_wav", None) or deformer_auto_rhythm_wav
            if not explicit_rhy_wav:
                cand_ingested_rhy = os.path.join(args.stem_dir, "rhythm_guitar.wav")
                if os.path.isfile(cand_ingested_rhy):
                    explicit_rhy_wav = cand_ingested_rhy
            use_explicit_rhy = bool(explicit_rhy_wav and os.path.isfile(explicit_rhy_wav))
            cand_lead_for_det = guitar_wav
            if use_explicit_rhy and os.path.isfile(os.path.join(args.stem_dir, "lead_guitar.wav")):
                cand_lead_for_det = os.path.join(args.stem_dir, "lead_guitar.wav")
            dual_det = detect_dual_guitar_presence(
                guitar_wav=(canon_guitar_wav if os.path.isfile(canon_guitar_wav) else guitar_wav),
                lead_guitar_wav=(cand_lead_for_det if use_explicit_rhy else None),
                rhythm_guitar_wav=(explicit_rhy_wav if use_explicit_rhy else None),
                auto_discover_split_stems=False,
            )
            if not dual_det.get("has_dual_guitars", False):
                rhythm_guitar_detection = {
                    "requested": True,
                    "emitted": False,
                    "source": str(dual_det.get("source", "none")),
                    "confidence": float(dual_det.get("confidence", 0.0)),
                    "reason": str(dual_det.get("reason", "single guitar detected")),
                    "metrics": dict(dual_det.get("metrics") or {}),
                }
                print(
                    f"  [PartRhythmAutoGate] Skipped PART RHYTHM: {rhythm_guitar_detection['reason']}",
                    flush=True,
                )
            else:
                rhy_bar_ticks = int(stage_ctx.get("bar_ticks", TICKS_PER_MEASURE))
                accepted_split = str(dual_det.get("source", "")) == "split_stems" and use_explicit_rhy
                rhy_src_wav = explicit_rhy_wav if accepted_split else (canon_guitar_wav if os.path.isfile(canon_guitar_wav) else guitar_wav)
                rhy_voice = "auto" if accepted_split else "rhythm_counter"
                rhy_mode_lbl = (
                    f"Isolated Stem ({os.path.basename(rhy_src_wav)})"
                    if accepted_split
                    else "Pure Stereo Counter-Guitar"
                )
                print(
                    f"  [PartRhythmAutoGate] Detected dual guitars (source={dual_det['source']}, "
                    f"conf={dual_det['confidence']:.2f} | {dual_det['reason']}) -> compiling PART RHYTHM",
                    flush=True,
                )
                print(
                    f"Transcribing PART RHYTHM (ch=4 | {rhy_mode_lbl}, "
                    f"Medium={medium_mode}, Intensity={args.intensity})...",
                    flush=True,
                )
                rhy_events = extract_cqt_notes(
                    wav_path=rhy_src_wav,
                    midi_min=36,
                    midi_max=88,
                    delta=preset["guitar_delta"],
                    wait=preset["guitar_wait"],
                    polyphonic_chords=True,
                    beat_times=beat_times,
                    beat_ticks=beat_ticks,
                    bass_emphasis=False,
                    max_chord_notes=2,
                    mix_wav=args.mix_wav,
                    intensity=args.intensity,
                    ai_mode=use_ai_mode,
                    guitar_dial=g_dial,
                    bass_dial=b_dial,
                    guitar_voice=rhy_voice,
                    beats_per_bar=int(stage_ctx.get("beats_per_bar", 4)),
                    allow_ghost_autodetect=False,
                    suppress_other_rescue=True,
                )
                lead_evs_ref = stage_ctx.get("guitar_events") or []
                div_eval = evaluate_rhythm_guitar_divergence(lead_evs_ref, rhy_events or [], tick_tol=60)
                if not rhy_events or not div_eval.get("is_distinct", False):
                    rhythm_guitar_detection = {
                        "requested": True,
                        "emitted": False,
                        "source": str(dual_det.get("source", "none")),
                        "confidence": float(dual_det.get("confidence", 0.0)),
                        "reason": f"post-extraction veto: {div_eval.get('reason', 'not distinct from PART GUITAR')}",
                        "metrics": dict(dual_det.get("metrics") or {}),
                        "divergence": dict(div_eval),
                    }
                    print(
                        f"  [PartRhythmAutoGate] Skipped PART RHYTHM: {rhythm_guitar_detection['reason']}",
                        flush=True,
                    )
                else:
                    rhy_bar_chroma = None
                    if use_auto_polish:
                        rhy_bar_chroma = compute_bar_synchronous_chroma(
                            rhy_src_wav,
                            beat_times=beat_times,
                            beat_ticks=beat_ticks,
                            total_ticks=int(beat_ticks[-1]) if len(beat_ticks) > 0 else None,
                            ticks_per_measure=rhy_bar_ticks,
                        )
                    min_fg_rhy = (
                        int(np.ceil(float(np.interp(HARD_MIN_FIRST_GEM_SEC, beat_times, beat_ticks))))
                        if len(beat_times) >= 2 and float(beat_times[-1]) > HARD_MIN_FIRST_GEM_SEC
                        else 0
                    )
                    rhy_trk, rhy_hopos, rhy_fstrums, rhy_stats = build_guitar_5lane_track(
                        rhy_events,
                        beat_ticks=beat_ticks,
                        global_bpm=global_bpm,
                        tk=1,
                        ch=4,
                        medium_mode=medium_mode,
                        guitar_dial=g_dial,
                        auto_polish=use_auto_polish,
                        emit_ld_range_shift=emit_yarg_ld,
                        audio_chroma=rhy_bar_chroma,
                        ticks_per_measure=rhy_bar_ticks,
                        tick_to_bpm_fn=make_track0_tick_to_bpm_fn(beat_times, global_bpm),
                        min_first_gem_tick=min_fg_rhy,
                    )
                    if int(rhy_stats.get("playable_gems", 0)) > 0:
                        rhy_trk_compiled = rhy_trk
                        rhythm_guitar_detection = {
                            "requested": True,
                            "emitted": True,
                            "source": str(dual_det.get("source", "none")),
                            "confidence": float(dual_det.get("confidence", 0.0)),
                            "reason": str(dual_det.get("reason", "")),
                            "metrics": dict(dual_det.get("metrics") or {}),
                            "divergence": dict(div_eval),
                        }
                        r_diff = rhy_stats["difficulties"]
                        print(
                            f"PART RHYTHM (ch=4):\n"
                            f"  - Expert (96-100): {rhy_stats['playable_gems']} gems ({rhy_stats['onset_events']} onsets: "
                            f"{rhy_stats['single_notes']} single, {rhy_stats['chords']} chords) | "
                            f"Sustains: {rhy_stats['sustain_events']} ({rhy_stats['sustain_gems']} gems) | "
                            f"HOPOs (101): {rhy_hopos} | Force Strums (102): {rhy_fstrums}\n"
                            f"  - Hard   (84-88) : {r_diff['Hard']['gems']} gems ({r_diff['Hard']['onsets']} onsets, {r_diff['Hard']['chords']} chords)\n"
                            f"  - Medium (72-76) : {r_diff['Medium']['gems']} gems ({r_diff['Medium']['onsets']} onsets, {r_diff['Medium']['chords']} chords)\n"
                            f"  - Easy   (60-62) : {r_diff['Easy']['gems']} gems ({r_diff['Easy']['onsets']} onsets)\n"
                            f"  - Markers        : Overdrive (116): {rhy_stats['overdrive_phrases']}",
                            flush=True,
                        )
                    else:
                        rhythm_guitar_detection = {
                            "requested": True,
                            "emitted": False,
                            "source": str(dual_det.get("source", "none")),
                            "confidence": float(dual_det.get("confidence", 0.0)),
                            "reason": "0 playable rhythm gems after compilation",
                            "metrics": dict(dual_det.get("metrics") or {}),
                            "divergence": dict(div_eval),
                        }

    # Part 3.5: Master Band Unison & Overdrive Coordinator across active instruments (meter-aware)
    grid_meter_path = getattr(args, "grid_out", None) or getattr(args, "grid_in", None)
    ts_num, ts_den, beats_per_bar_dyn = load_beat_grid_meter(grid_meter_path)
    bar_ticks_dyn = max(
        2 * TICKS_PER_BEAT,
        int(round(int(ts_num) * (4.0 * TICKS_PER_BEAT / float(max(1, int(ts_den)))))),
    )
    active_insts = [ik for ik in active_insts if ik in built_tracks_by_inst]
    od_coord_input = dict(built_tracks_by_inst)
    if rhy_trk_compiled is not None:
        od_coord_input["rhythm"] = rhy_trk_compiled
    od_coord_out, od_coord_stats = coordinate_band_overdrive_and_unisons(
        built_tracks_by_inst=od_coord_input,
        beat_ticks=beat_ticks,
        pro_keys_tracks=pro_keys_tracks_map,
        ticks_per_measure=bar_ticks_dyn,
    )
    if "rhythm" in od_coord_out:
        rhy_trk_compiled = od_coord_out.pop("rhythm")
    built_tracks_by_inst = od_coord_out
    if od_coord_stats.get("counts_by_inst"):
        coord_od_summary = ", ".join(
            f"{ik.upper()}={cnt}" for ik, cnt in od_coord_stats["counts_by_inst"].items()
        )
        print(
            f"  [OverdriveCoordinator {PIPELINE_VERSION}] meter={ts_num}/{ts_den} | unisons={len(od_coord_stats['unison_bars'])} "
            f"(bars={od_coord_stats['unison_bars']}) | final Overdrive (116): {coord_od_summary}",
            flush=True,
        )

    # Build auxiliary RB3/C3 tracks: PART DRUMS_2X, PART REAL_KEYS_X/H/M/E + PART KEYS_ANIM_RH/LH, and PART RHYTHM
    extra_named_tracks: list[tuple[str, int, EventList]] = []
    if "drums" in built_tracks_by_inst and final_drum_counts is not None:
        drums_2x_trk = build_drums_2x_track(
            built_tracks_by_inst["drums"],
            final_drum_counts,
            tk=1,
            ch=10,
            always_emit=True,
        )
        if drums_2x_trk is not None and len(drums_2x_trk) > 0:
            extra_named_tracks.append(("PART DRUMS_2X", 10, drums_2x_trk))

    if "keys" in built_tracks_by_inst and pro_keys_tracks_map:
        for pk_name in (
            "PART REAL_KEYS_X",
            "PART REAL_KEYS_H",
            "PART REAL_KEYS_M",
            "PART REAL_KEYS_E",
            "PART KEYS_ANIM_RH",
            "PART KEYS_ANIM_LH",
        ):
            pk_trk = pro_keys_tracks_map.get(pk_name)
            if pk_trk is not None and len(pk_trk) > 0:
                extra_named_tracks.append((pk_name, 3, pk_trk))

    if rhy_trk_compiled is not None and len(rhy_trk_compiled) > 0:
        extra_named_tracks.append(("PART RHYTHM", 4, rhy_trk_compiled))

    # Assemble final Track 0 conductor + contiguous instrument & auxiliary tracks (tk=1..N)
    track_headers, tk_lookup = _build_headers_and_lookup(active_insts)
    next_extra_tk = len(track_headers) + 1
    extra_aligned_tracks: list[EventList] = []
    for ex_name, ex_ch, ex_trk in extra_named_tracks:
        track_headers.append((ex_name, next_extra_tk, ex_ch))
        extra_aligned_tracks.append(_reassign_track_events(ex_trk, next_extra_tk, ex_ch))
        next_extra_tk += 1

    conductor_track = build_dynamic_conductor(
        beat_times,
        global_bpm,
        song_title=args.title,
        track_headers=track_headers,
        time_sig_num=ts_num,
        time_sig_den=ts_den,
    )
    full_chart = conductor_track
    for inst_k in active_insts:
        tk_num, ch_num = tk_lookup[inst_k]
        aligned_trk = _reassign_track_events(built_tracks_by_inst[inst_k], tk_num, ch_num)
        full_chart = full_chart & aligned_trk
    for ex_aligned in extra_aligned_tracks:
        full_chart = full_chart & ex_aligned

    out_dir_mid = os.path.dirname(os.path.abspath(args.midi_out))
    os.makedirs(out_dir_mid, exist_ok=True)
    # Write per-build `_resolved_chart_hints.json` into `out_dir_mid` (never shared `stem_dir`, preventing
    # benchmark vs. playtest parallel write races).
    hints_out_p = os.path.join(out_dir_mid, "_resolved_chart_hints.json")
    tmp_hints_p = f"{hints_out_p}.{os.getpid()}.tmp"
    try:
        with open(tmp_hints_p, "w", encoding="utf-8") as hf:
            json.dump(
                {
                    **routing,
                    "target": out_target,
                    "time_signature": f"{ts_num}/{ts_den}",
                    "beats_per_bar": int(beats_per_bar_dyn),
                    "active_insts": active_insts,
                    "mirrored_synth_to_guitar": mirrored_synth_to_guitar,
                },
                hf,
                indent=2,
            )
        os.replace(tmp_hints_p, hints_out_p)
    except Exception:
        if os.path.exists(tmp_hints_p):
            try:
                os.remove(tmp_hints_p)
            except Exception:
                pass

    full_chart.writesmf(args.midi_out)

    def _pol_l(inst_k: str) -> int:
        d = polish_summary_by_inst.get(inst_k) or {}
        return int(d.get("riffs_locked", d.get("locked_windows_count", 0)))

    def _pol_s(inst_k: str) -> int:
        d = polish_summary_by_inst.get(inst_k) or {}
        return int(d.get("stutters_smoothed", d.get("smoothed_notes_count", 0)))

    def _pol_n(inst_k: str) -> int:
        d = polish_summary_by_inst.get(inst_k) or {}
        return int(d.get("notes_snapped", d.get("snapped_notes_count", 0)))

    total_riffs_locked = sum(_pol_l(ik) for ik in polish_summary_by_inst)
    total_notes_snapped = sum(_pol_n(ik) for ik in polish_summary_by_inst)
    total_stutters_smoothed = sum(_pol_s(ik) for ik in polish_summary_by_inst)
    polish_payload = {
        "auto_polish": use_auto_polish,
        "auto_dial": use_auto_dial,
        "target": out_target,
        "bass_mode": str(routing.get("bass_mode", "standard")),
        "total_riffs_locked": total_riffs_locked,
        "total_notes_snapped": total_notes_snapped,
        "total_stutters_smoothed": total_stutters_smoothed,
        "locked_windows_count": total_riffs_locked,
        "snapped_notes_count": total_notes_snapped,
        "smoothed_notes_count": total_stutters_smoothed,
        "by_instrument": polish_summary_by_inst,
        "per_instrument": polish_summary_by_inst,
        "auto_dial_adjustments": auto_dial_adjustments,
        "companion_bass_bar_spans": [list(sp) for sp in companion_bass_bar_spans],
        "acoustic_blueprint": acoustic_blueprint.get("summary", {}),
        "rhythm_guitar_detection": rhythm_guitar_detection or {},
    }
    if use_auto_polish or use_auto_dial:
        print(
            f"  [HumanFeelCoach] Auto-Polish: {total_riffs_locked} riffs locked, "
            f"{total_stutters_smoothed} micro-stutters smoothed "
            f"(G={_pol_l('guitar')}L/{_pol_s('guitar')}S, "
            f"B={_pol_l('bass')}L/{_pol_s('bass')}S, "
            f"D={_pol_s('drums')}S, "
            f"K={_pol_l('keys')}L/{_pol_s('keys')}S)",
            flush=True,
        )
    try:
        out_dir_mid = os.path.dirname(os.path.abspath(args.midi_out))
        pol_json_p = os.path.join(out_dir_mid, ".polish_summary.json")
        with open(pol_json_p, "w", encoding="utf-8") as pf_out:
            json.dump(polish_payload, pf_out, indent=2)
    except Exception:
        pass

    print(
        f"\nWrote {len(track_headers) + 1}-track, 4-difficulty Format-1 SMF to '{args.midi_out}'.",
        flush=True,
    )

    if args.show:
        print("Opening Piano Roll viewer (--show)...", flush=True)
        full_chart.show()

    return full_chart


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    return generate_guitar_and_bass_tracks(args)


if __name__ == "__main__":
    main()
