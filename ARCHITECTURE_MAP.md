# 7-Bit Rocker (`v7.0.0`) — 17-Module AST Architecture Map (`ARCHITECTURE_MAP.md`)

Auto-generated via Python `ast` inspection (`scoreboard_reporter.generate_architecture_map_md()` / `python 7br.py map`).
- **Active Root Modules:** `17` (Topological Leaf -> Orchestrator -> CLI Order)
- **Total Pipeline Source Lines:** `61,285` lines
- **Internal Import Graph Verification:** **`0` import cycles (`100%` Strictly Acyclic DAG)**

---

## 1. [`charting_rules_and_profiles.py`](charting_rules_and_profiles.py) (`1,396` lines) — Internal Imports: *(None — Pure Leaf)* *(showing `11/19` top-level defs)*
- **`L82-L86`** `format_benchmark_prefix(bench_idx)` — Format the canonical benchmark prefix (e.g., `'B2.0 01 - '`) for 1-based `bench_idx`.
- **`L111-L114`** `normalize_guitar_voice(val)` — Normalize and validate an orthogonal `guitar_voice` routing hint.
- **`L153-L169`** `normalize_output_target(target)` — Normalize and validate an output target string into `('rb3', 'yarg', 'clonehero')`.
- **`L789-L795`** `get_guitar_sustain_min_ticks(bpm, instrument)` — Return the post-gap 'Reasonable to Whammy' minimum sustain duration (ticks)
- **`L798-L814`** `get_guitar_sustain_gap_ticks(bpm, difficulty, instrument)` — Return the mandatory CAT/RBN pre-onset sustain tail gap (ticks) for Guitar/Bass
- **`L817-L833`** `get_keys_chord_release_gap_ticks(bpm, difficulty)` — Return the BPM-scaled no-sustain-pedal chord release gap (ticks) for 5-Lane `PART KEYS`
- **`L836-L862`** `classify_5lane_chord_type(lanes)` — Classify a 5-lane gem set (`0..4`) into canonical RBN chord categories:
- **`L865-L911`** `is_legal_5lane_chord(track_or_instrument, difficulty, lanes)` — Validate whether `lanes` (`0..4`) is a legal 5-lane chord for the given instrument
- **`L923-L934`** `clamp_instrument_dial(val)` — Clamp an instrument difficulty dial into `[1..10]`, defaulting `None` to `5`.
- **`L951-L1097`** `resolve_instrument_dial_params(instrument, dial)` — Deterministically map per-instrument difficulty `dial` (`1..10`, where `5`
- **`L1132-L1395`** `class SongChartJob` — Canonical UI-ready and CLI-ready configuration object for a single song charting job. (methods: `to_dict, from_chart_hints, to_chart_hints_entry`)

## 2. [`human_feel_coach.py`](human_feel_coach.py) (`3,190` lines) — Internal Imports: `charting_rules_and_profiles` *(showing `11/35` top-level defs)*
- **`L260-L289`** `song_audio_cache_scope()` — Re-entrant, thread-safe per-song cache scope for `librosa.load()` and derived audio
- **`L470-L576`** `compute_bar_synchronous_chroma(audio_or_path, beat_times, beat_ticks, total_ticks, sr, tick_to_sec_fn, ...)` — Compute L2-normalized 12-bin bar-synchronous chroma `(12, total_bars)` aligned to the
- **`L716-L1250`** `lock_repeating_riffs(events, tempo_bpm, total_ticks, instrument, audio_chroma, protected_ranges, ...)` — Identify repeating 4-bar (`7680`t) and 2-bar (`3840`t) phrases using 1-bar-strided
- **`L1283-L1631`** `smooth_biomechanical_micro_stutters(events, tempo_map_or_bpm, instrument, protected_ranges)` — Smooth biomechanical micro-stutters and isolated anchor whiplash on Expert events
- **`L1634-L1681`** `apply_auto_polish_pass(events, tempo_bpm, total_ticks, instrument, audio_chroma, protected_ranges, ...)` — Execute pre-reducer Closed-Loop Auto-Polish (`lock_repeating_riffs` +
- **`L1684-L1696`** `class _DialCalibrationResult` — Int subclass that also supports tuple unpacking `(new_dial, reason)` for callers expecting a reason string.
- **`L1846-L2059`** `calibrate_instrument_dial_closed_loop(stem_rms_env, other_rms_env, compiled_events, current_dial, instrument, duration_sec, ...)` — Closed-loop `--auto-dial` perceptual calibrator (`4..7`):
- **`L2125-L2814`** `evaluate_human_feel_and_triage(midi_path, out_dir, polish_metadata)` — Evaluate `notes.mid` (and optional `.ogg` stems + `.polish_summary.json` in `out_dir`)
- **`L2817-L3059`** `write_charter_notes_md(out_dir, song_title, polish_summary, feel_report, song_ini_tiers)` — Persist `.polish_summary.json` and write `CHARTER_NOTES.md` inside `out_dir`.
- **`L3119-L3143`** `write_playtest_triage_md(results, out_md_path)` — Write `benchmarks/PLAYTEST_TRIAGE.md` ranked by friction priority (real friction & lowest score first).
- **`L3146-L3186`** `main()` — Top-level function `main`.

## 3. [`difficulty_reducer.py`](difficulty_reducer.py) (`4,216` lines) — Internal Imports: `charting_rules_and_profiles` *(showing `7/14` top-level defs)*
- **`L51-L111`** `compute_cat_sustain_duration(raw_dur, dt_to_next, local_bpm, difficulty)` — v5.5.0 CAT / RBN 2.0 Sustain Eligibility, 75 ms-Floored Sustain Gap & <= 120-Tick Unsustained Clamp:
- **`L486-L1434`** `reduce_5lane_difficulties(resolved_events, min_sustain_ticks, sustain_gap_ticks, tk, ch, medium_mode, ...)` — v5.5.0 Unified RBN / C3 Multi-Difficulty Reducer for PART GUITAR & PART BASS:
- **`L1437-L1808`** `_reduce_keys_hard(resolved_events, exp_annotated, exp_ticks, n_exp, bpm_val, tk, ...)` — Reduce 5-lane PART KEYS events to Hard (MIDI 84-88).
- **`L1811-L2174`** `_reduce_keys_medium(exp_annotated, exp_ticks, n_exp, bpm_val, tk, ch, ...)` — Reduce 5-lane PART KEYS events to Medium (MIDI 72-76).
- **`L2463-L2626`** `reduce_keys_difficulties(resolved_events, global_bpm, tk, ch, profile_mode, dial)` — v5.5.3 Biomechanical & Rhythm-Preserving RBN / C3 5-Lane PART KEYS Multi-Difficulty Reducer:
- **`L2629-L3524`** `reduce_drum_difficulties(expert_note_events, tk, ch, global_bpm, dial, tick_to_bpm_fn, ...)` — RBN / C3 Multi-Difficulty Reducer for PART DRUMS:
- **`L3527-L4216`** `reduce_pro_keys_difficulties(work_evs, shifts_x, max_tick, global_bpm, tick_to_bpm_fn, ch, ...)` — RBN / C3 25-Key Pro Keys Multi-Difficulty Reducer (`PRO_KEYS_25` -> `PART REAL_KEYS_H/M/E`):

## 4. [`tempo_and_drums.py`](tempo_and_drums.py) (`6,547` lines) — Internal Imports: `charting_rules_and_profiles`, `difficulty_reducer`, `human_feel_coach` *(showing `11/52` top-level defs)*
- **`L484-L727`** `detect_meter_and_downbeats(y_track, sr, core_beats, global_bpm, stem_dir, mix_wav)` — Pure-DSP Dynamic Meter & Downbeat Phase Estimator (v5.7.0):
- **`L750-L1191`** `extract_beat_grid(y, sr, grid_out, stem_dir, mix_wav, y_fallback)` — Extract beat grid with start_bpm=148.0, verify half-time via snare backbeat phase + native 2x
- **`L1532-L1799`** `classify_3way_cymbals(cym_candidates, tom_tick_set, kick_tick_set, snare_by_tick, ticks_per_measure, drums_dial)` — 3-Way Pro Cymbal Classifier (`Hi-Hat 98` vs `Ride 99` vs `Crash 100`) +
- **`L1933-L2136`** `pace_single_pedal_kicks(raw_kick_ticks, tom_tick_set, global_bpm, drums_dial)` — v5.5.5 Balanced Single-Pedal (1x) Kick Pacing & No Kicks in Fast Tom Fills:
- **`L2139-L2350`** `apply_expert_drum_playability_vetoes(snare_ticks, hihat_ticks, ride_ticks, crash_ticks, tom_assignments, global_bpm)` — Enforce Deterministic STRUM / RBN 2.0 Expert Drum Playability Rules (v5.5):
- **`L2435-L2565`** `apply_disco_flip_to_expert_drums(expert_note_events, tk, ch)` — Enforce `EXPERT_CHARTING_RULES["DRUMS"]["disco_flip_16th_hats"]`:
- **`L3269-L3485`** `classify_orchestral_hit(seg, sr, state, onset_sec, ioi_sec, has_snare_backbeat)` — Pure-DSP spectral + pitch-salience + temporal classifier for `--orchestral-drums` (DED-80 Pro Drums).
- **`L4018-L4588`** `detect_multiband_drums(y, sr, beat_times, beat_ticks, mix_wav, ai_mode, ...)` — Stage 2 Drum Compiler (v5.5.5):
- **`L5718-L6079`** `build_hybrid_drums_from_midi(midi_path, y, sr, beat_times, beat_ticks, mix_wav, ...)` — Hybrid (`MIDI Framework + DSP Audio Gate + RBN/C3 Rules`) `PART DRUMS` Compiler:
- **`L6188-L6342`** `load_cached_drums_from_npz(grid_out, tk, ch, required_version, drums_dial, auto_polish, ...)` — Load cached Stage 2 drum NoteEvents and counts from `<song>_beat_grid.npz` if `beat_grid_version`, `drum_engine_version`, `Orchest`...
- **`L6419-L6543`** `main(argv)` — Top-level function `main`.

## 5. [`guitar_charter.py`](guitar_charter.py) (`9,816` lines) — Internal Imports: `charting_rules_and_profiles`, `difficulty_reducer`, `human_feel_coach`, `tempo_and_drums` *(showing `11/62` top-level defs)*
- **`L829-L976`** `mask_vocal_guitar_bleed(notes, y_vocals, guitar_onset_env, sr, hop_length, section_bounds_sec, ...)` — Pure-DSP CQT Hygiene — Vocal-Guitar Bleed Masking:
- **`L1438-L1713`** `auto_calibrate_onsets(onset_env, sr, hop_length, beat_times, role, intensity, ...)` — 100% offline, local CPU Auto-Calibrating Stem Profiler:
- **`L2016-L2227`** `rescue_windowed_other_guitar_and_strums(y_guitar, y_other, y_piano, sr, hop_length, win_sec, ...)` — Upgrade 5.2 (v5.4.4): Windowed `other.wav` Guitar Rescue & Periodic Acoustic Strum Detector.
- **`L2406-L2518`** `synthesize_ai_rhythm_pocket(guitar_events, bass_events, ticks_per_beat, beat_times, kick_ticks)` — Strategy 4 -- "Rhythm Pocket" Root-Chug Fallback for AI Midrange Dropouts:
- **`L2521-L2833`** `enforce_riff_consistency(notes, beat_times, ticks_per_beat, role)` — Measure-Level Riff Consistency / Self-Similarity Locking:
- **`L2892-L3034`** `detect_legato_guitar_pitch_shifts(cqt_mag, rms_frames, midi_min, f_start, f_rel, f_next, ...)` — Legato Pitch-Shift Sustain Splitter for PART GUITAR:
- **`L3176-L3328`** `detect_macro_crescendo_arc(bar_rms, beat_times)` — Long-Horizon Macro-Crescendo & 3-Stage Climax Detector (v4.7):
- **`L3331-L3600`** `apply_macro_crescendo_subdivision(events, arc_info, cqt_mag, cqt_ghost_piano, midi_min, sr, ...)` — 3-Stage Macro-Crescendo & Climax Subdivision Engine (v4.7):
- **`L4272-L4513`** `build_stereo_spotlight_guitar_signal(wav_path, sr, win_sec, guitar_voice, out_stereo_channels)` — Stereo Left/Right Riff Spotlight Selector for Dual-Guitar Mixes:
- **`L8140-L8259`** `extract_guitar_cqt_notes(wav_path, midi_min, midi_max, delta, wait, polyphonic_chords, ...)` — Extract CQT note events with:
- **`L8738-L9814`** `build_guitar_5lane_track(events, beat_ticks, global_bpm, tk, ch, medium_mode, ...)` — Build 5-lane PART GUITAR / PART BASS track with upgraded playability:

## 6. [`bass_charter.py`](bass_charter.py) (`4,987` lines) — Internal Imports: `charting_rules_and_profiles`, `difficulty_reducer`, `guitar_charter`, `human_feel_coach`, `tempo_and_drums` *(showing `11/20` top-level defs)*
- **`L189-L392`** `compute_dual_band_bass_envelopes(y_raw, sr, stem_floor)` — Sub-180 Hz Fundamental-Gated Dual-Band Bass Envelope Extractor (v5.4.2):
- **`L754-L978`** `apply_bass_pocket_and_crescendo_subdivision(events, arc_info, kick_ticks, rms_sub, pluck_valley_ratio, cqt_mag, ...)` — Authentic Pocket Sustain Re-Plucking Engine (v5.4.2):
- **`L1074-L1350`** `route_bass_secondary_guitar(bass_events, guitar_events, ticks_per_beat, beat_times, beat_ticks, guitar_wav, ...)` — Optional Secondary Guitar-2 Crossover Utility (Disabled by default in v5.4.2 live charting
- **`L1353-L1623`** `recover_low_synth_bass_notes(bass_events, beat_times, beat_ticks, piano_wav, other_wav, mix_wav, ...)` — Restricted Sub-150 Hz Synth-Bass Recovery (v5.4.2):
- **`L1626-L1895`** `recover_upper_neck_bass_notes(bass_events, beat_times, beat_ticks, bass_wav, guitar_wav, mix_wav, ...)` — Stage 1b -- Upper-Neck Post-Rock Melodic Bass Recovery (`150-320 Hz`, `MIDI 50..64` in `bass.wav`):
- **`L1898-L2432`** `integrate_long_drought_bass_companion(bass_events, guitar_events, beat_times, beat_ticks, bass_wav, guitar_wav, ...)` — v5.4.3 4-Stage "True Bass First + Long-Drought Companion + Velvet Handoff":
- **`L2435-L3058`** `extract_bass_f0_notes(wav_path, midi_min, midi_max, delta, wait, beat_times, ...)` — Dedicated Authentic Bass Fundamental (`f0`) Extractor (v5.4.2):
- **`L3079-L3277`** `enrich_bass_long_sustain_chords(events, cqt_mag, midi_min, sr, beat_times, beat_ticks, ...)` — Upgrade 3 (v5.4.4): Long-Sustain Double-Stop Enricher for Expert `PART BASS`
- **`L3406-L3952`** `extract_dual_guitar_rhythm_split(guitar_wav, other_wav, drums_wav, mix_wav, y_guitar, y_other, ...)` — Upgrade 2 (v5.4.4): Dual-Guitar Voice Split for Drumless/Bassless Acoustic Duos (`bass_mode == "rhythm_split"`).
- **`L3955-L4223`** `extract_full_band_low_register_bass(guitar_wav, bass_wav, other_wav, mix_wav, y_guitar, y_bass, ...)` — Full-Band Low-Register Walking-Bass Fallback (45-240 Hz):
- **`L4292-L4987`** `build_bass_5lane_track(events, beat_ticks, global_bpm, tk, ch, medium_mode, ...)` — Monophonic Pocket-Locked 5-Lane PART BASS Compiler (v5.4.2+):

## 7. [`keys_and_synths.py`](keys_and_synths.py) (`4,713` lines) — Internal Imports: `charting_rules_and_profiles`, `difficulty_reducer`, `human_feel_coach` *(showing `11/29` top-level defs)*
- **`L99-L118`** `class KeyEvent` — Class definition.
- **`L162-L289`** `detect_synth_lead_mode(piano_wav, other_wav, guitar_wav, y_piano, y_other, y_guitar, ...)` — Detect whether `other.wav` carries a primary pitched synth lead / brass /
- **`L534-L675`** `auto_calibrate_keys_onsets(onset_env, sr, hop_length, active_frame_mask, keys_mode, fold_guitar_into_keys, ...)` — v5.5.1 Breathable Melody-First Piano Density Calibrator:
- **`L678-L926`** `schedule_pro_keys_viewports_viterbi(events, trans_cost, rbn_strict, max_notes_override, max_span_override)` — Part 1C (v5.5.0): Viterbi 10-White-Key Viewport Lane Shift Scheduler (`MIDI 0, 2, 4, 5, 7, 9`).
- **`L1187-L2056`** `extract_playable_keys_cqt(y_keys, sr, time_to_tick_fn, tick_to_bpm_fn, y_guitar, y_other, ...)` — v5.5.1 Melody-First Piano & Synth Extractor:
- **`L2086-L2400`** `map_pro_to_5lane_keys(events)` — v5.5.2 Full RBN 5-Lane `PART KEYS` Chord & Voice-Leading Viterbi Compiler:
- **`L2655-L3015`** `build_pro_keys_tracks(key_events, beat_ticks, global_bpm, tick_to_bpm_fn, overdrive_spans, solo_spans, ...)` — Part 1C (v5.5.0): Build RB3 Multi-Difficulty 25-Key Pro Keys & Avatar Animation Tracks:
- **`L3018-L3351`** `compile_key_events_to_5lane_track(key_events, beat_ticks, global_bpm, tick_to_bpm_fn, tk, ch, ...)` — Compile a list of `KeyEvent` objects into a 4-difficulty RB3/YARG `PART KEYS` Pytakt `EventList`
- **`L3354-L3612`** `compile_key_events_to_guitar_mirror_track(key_events, beat_ticks, global_bpm, tick_to_bpm_fn, tk, ch, ...)` — Mirror a `synth_lead` `KeyEvent` list onto `PART GUITAR` (`tk=1, ch=0`)
- **`L3686-L4233`** `load_transkun_midi_events(midi_path, time_to_tick_fn, tick_to_bpm_fn, pad_sec, y_piano, sr, ...)` — v5.5.2 Expert-Faithful Transkun Polyphonic Piano MIDI Compiler:
- **`L4423-L4713`** `transcribe_and_build_keys_track(piano_wav, beat_times, beat_ticks, global_bpm, tk, ch, ...)` — End-to-end Stage 3 Harmonix Pro-Keys-First Keyboard & Synth Pipeline (v5.5.0):

## 8. [`guitar_and_bass.py`](guitar_and_bass.py) (`4,493` lines) — Internal Imports: `bass_charter`, `charting_rules_and_profiles`, `guitar_charter`, `human_feel_coach`, `keys_and_synths`, `tempo_and_drums` *(showing `11/25` top-level defs)*
- **`L230-L318`** `load_chart_hints(root_dir, input_dir, extra_hints_path)` — Upgrade 1.1 (`chart_hints.json` Loader):
- **`L333-L508`** `resolve_song_chart_hints(song_id, title, hints_map, cli_profile, cli_parts, artist, ...)` — Upgrade 1.1:
- **`L511-L812`** `detect_preflight_stem_routing(stem_dir, mix_wav, stem_info, resolved_hints, orchestral_drums)` — Upgrade 1.2 & 1.3 (Pre-Flight Stem Ratio Detection & Disabled-Part Energy Re-Routing):
- **`L815-L1033`** `inspect_stem_activity(stem_dir)` — Preliminary Acoustic Song Analyzer:
- **`L1036-L1295`** `detect_ghost_piano_bleed(stem_dir, stem_info, y_guitar, y_piano, sr)` — Reclaim "Ghost Piano" High-Register / Acoustic Guitar Bleed (v4.7 / v4.9):
- **`L1298-L1562`** `detect_acoustic_guitar_percussion_and_bass_bleed(stem_dir, stem_info, y_guitar, y_drums, y_bass, sr)` — General Acoustic Guitar Body-Slap & Low-String Bleed Gate (v5.2):
- **`L1566-L1682`** `detect_ai_music_profile(stem_dir, stem_info, ai_mode_arg)` — Auto-Detect AI / Vocal-Ducked Tracks in `[PreAnalysis]`:
- **`L1685-L1748`** `auto_detect_genre(stem_dir, stem_info, ai_mode_arg, verbose)` — Preliminary Acoustic Song Analyzer:
- **`L1753-L1852`** `extract_cqt_notes(wav_path, midi_min, midi_max, delta, wait, polyphonic_chords, ...)` — Backward-compatible CQT dispatcher:
- **`L1940-L2164`** `parse_args(argv)` — Top-level function `parse_args`.
- **`L2177-L2464`** `coordinate_band_overdrive_and_unisons(built_tracks_by_inst, beat_ticks, pro_keys_tracks, ticks_per_measure)` — Part 3.5 — Master Band Unison & Overdrive Coordinator (v5.7.0, Meter-Aware):

## 9. [`fetch_lyrics.py`](fetch_lyrics.py) (`644` lines) — Internal Imports: `charting_rules_and_profiles`, `package_song`, `vocals_and_harmonies` *(showing `8/10` top-level defs)*
- **`L53-L66`** `_tokens_match(query_str, candidate_str)` — Verify normalized substring containment or >= 50% alphanumeric token overlap.
- **`L88-L100`** `_http_get_json(url, retries, timeout)` — Perform GET request with fast fail on HTTP 502/503/504 or 4.0s timeout (`max_retries = 1`).
- **`L103-L256`** `query_lrclib(artist, track, album, duration_sec, status_out)` — Query LRCLIB `/api/get` and `/api/search` (with parenthetical-stripped fallback) and fast-fail on HTTP 502/503/504.
- **`L263-L333`** `get_unpadded_track_duration_sec(song_entry)` — Measure the unpadded source track duration in seconds for LRCLIB version-guard validation.
- **`L336-L350`** `strip_lrc_timestamps_to_text(synced_lrc)` — Strip `[mm:ss.xx]` timestamps and LRC metadata tags from `syncedLyrics`, returning clean Tier-2 plain text.
- **`L353-L403`** `evaluate_lrclib_version_sync_guard(song_id, track_name, unpadded_duration_sec, record)` — Upgrade 6.1 -- Duration & Version-Modifier Guard:
- **`L406-L585`** `fetch_and_save_for_song(song_entry, overwrite, known_metadata)` — Fetch lyrics from LRCLIB for `song_entry` and write `.lrc` (or `.txt`) sidecars.
- **`L588-L640`** `main()` — Top-level function `main`.

## 10. [`fetch_instruments.py`](fetch_instruments.py) (`863` lines) — Internal Imports: `charting_rules_and_profiles`, `guitar_and_bass` *(showing `11/15` top-level defs)*
- **`L77-L101`** `clean_song_title(song_id)` — Extract (artist_guess, clean_title) from a song folder/filename such as:
- **`L148-L233`** `extract_local_audio_metadata(song_id, input_dirs)` — Inspect source audio files (via `ffprobe`) and existing `Output/<song_id>*/song.ini`
- **`L236-L244`** `load_instrument_lookup_cache(cache_path)` — Top-level function `load_instrument_lookup_cache`.
- **`L257-L300`** `query_itunes_metadata(artist, title, raw_song_id)` — Query the iTunes Search API (`https://itunes.apple.com/search`) with a 4.0s timeout
- **`L303-L401`** `query_musicbrainz_instruments_and_tags(artist, title, raw_song_id)` — Query MusicBrainz Recording API (`https://musicbrainz.org/ws/2/recording/`) with a 4.0s timeout
- **`L404-L552`** `analyze_stem_instrument_fingerprint(stem_dir)` — Compute the fast local Stereo & Sub-Bass Stem Fingerprint on `stems_demucs/htdemucs_6s/<song>/`:
- **`L555-L663`** `recommend_chart_hints_from_discovery(song_id, local_meta, itunes_info, mb_info, stem_fp)` — Synthesize Web Metadata (MusicBrainz + iTunes + ID3 tags) and the Local Stem Fingerprint
- **`L666-L712`** `discover_song_instruments(song_id, stems_root, input_dirs, offline, overwrite_cache)` — Run full Web + Stem Instrument Discovery for `song_id`.
- **`L715-L782`** `update_chart_hints_file(discoveries, hints_path, overwrite_existing)` — Safely merge non-empty `recommended_hints` from `discoveries` into `chart_hints.json`.
- **`L785-L797`** `parse_args(argv)` — Top-level function `parse_args`.
- **`L800-L859`** `main(argv)` — Top-level function `main`.

## 11. [`vocals_and_harmonies.py`](vocals_and_harmonies.py) (`5,587` lines) — Internal Imports: *(None — Pure Leaf)* *(showing `11/47` top-level defs)*
- **`L143-L148`** `class TimedWord` — Class definition.
- **`L152-L160`** `class VocalNoteTube` — Class definition.
- **`L164-L171`** `class VocalPhraseSpan` — Class definition.
- **`L175-L180`** `class ParsedLyricBundle` — Class definition.
- **`L194-L394`** `evaluate_vocal_activity_gate(vocal_wav_path, stem_dir, force_instrumental, is_backing_stem, _companion_cache)` — 4-Stage Instrumental / Vocal-Activity Gate ("Fresh Snow" & "Great Fairy" Guard).
- **`L400-L596`** `class LyricFormatter` — Applies Rock Band 3 / YARG / Clone Hero hyphenation, contraction, and talkie rules. (methods: `normalize_lyric_line, capitalize_lyric_token, clean_and_syllabify_word, _split_single_token, _regex_vowel_syllabify`)
- **`L602-L973`** `class MelodicPitchExtractor` — Extracts F0 via pYIN, applies Delta-F0 Subharmonic Correction (SHC), and resolves notes. (methods: `extract_clean_f0, subharmonic_correction, resolve_word_to_tubes`)
- **`L2465-L2895`** `parse_and_align_lyrics_file(lyrics_path, y_formant, phrase_spans, formatter, sr, hop_length, ...)` — Loads a synced .lrc or plain .txt lyric file and aligns every word and syllable using
- **`L3746-L4239`** `build_phrase_markers_and_overdrive(tubes, extra_harmony_tubes, max_end_tick, global_bpm, beat_times, beat_ticks)` — Constructs MIDI 105 Phrase Markers and MIDI 116 Overdrive markers (v5.5.0):
- **`L4981-L5198`** `transcribe_stem_to_tubes(wav_path, y_vox, y_formant, stem_dir, song_title, beat_times, ...)` — Full stem-to-quantized-VocalNoteTubes pipeline for Lead or Backing vocal audio.
- **`L5204-L5587`** `build_vocals_and_harmonies_tracks(stem_dir, beat_times, beat_ticks, global_bpm, song_title, start_track_num, ...)` — Evaluates Lead and Backing vocal stems in `stem_dir` using the 4-Tier Lyric Ingestion Cascade:

## 12. [`package_song.py`](package_song.py) (`3,356` lines) — Internal Imports: `auditor`, `charting_rules_and_profiles`, `vocals_and_harmonies` *(showing `11/27` top-level defs)*
- **`L179-L384`** `discover_songs(test_songs_dir, demucs_6s_dir, only_in_test_dir, benchmark_mode, benchmark_songs_dir)` — Discover all songs in `test_songs_dir` (including Multi-Stem folders and nested Artist/Album subfolders)
- **`L387-L470`** `match_songs_query(songs, query, album_mode)` — Match `--song` or `--album` against an Artist/Album subfolder name or semicolon-separated song queries.
- **`L585-L753`** `prune_old_song_outputs(output_root, song_id, keep_versions, dry_run)` — Rolling N-Version `Output/` Retention (`keep_versions=2` by default):
- **`L896-L999`** `extract_audio_metadata(audio_path, fallback_id, artist_hint, album_hint)` — Extract ID3 / container metadata (`name`, `artist`, `album`, `genre`, `year`, `album_track`)
- **`L1002-L1084`** `export_album_art(audio_path, out_dir, album_dir, song_id)` — Copy or extract album cover art into `<out_dir>/album.png` from either:
- **`L1124-L1592`** `build_musical_crowd_and_sections(beat_times, beat_ticks, total_measures, first_measure_idx, last_active_measure_idx, ticks_per_measure, ...)` — v5.7.0 Energy- & Groove-Aware Crowd Choreography Director + Audio-Segmented `[prc_*]` Sections:
- **`L1733-L2336`** `build_drum_fills_events_and_beat(base_score, beat_times, beat_ticks, stem_dir, global_bpm, song_title, ...)` — Dynamically detect meter (`M_TIMESIG`) and active instrument tracks (PART GUITAR, PART BASS,
- **`L2339-L2910`** `convert_stems_to_ogg(stem_dir, out_dir, song_id, include_keys, include_vocals, fold_skipped_piano_into_song, ...)` — Upgrade 7.1 & 7.2:
- **`L2913-L3109`** `write_song_ini(out_dir, song_length_ms, name, artist, album, genre, ...)` — Write standard Clone Hero / YARG song.ini configuration based on included instrument tracks.
- **`L3112-L3183`** `parse_args(argv)` — Top-level function `parse_args`.
- **`L3186-L3352`** `main(argv)` — Top-level function `main`.

## 13. [`scoreboard_reporter.py`](scoreboard_reporter.py) (`1,141` lines) — Internal Imports: `charting_rules_and_profiles`, `package_song` *(showing `9/18` top-level defs)*
- **`L139-L285`** `_parse_scorecard_text(text, fallback_song_id)` — Parse key metrics from a combined Stage 3 + Stage 4 + Stage 5 scorecard text file.
- **`L383-L516`** `_build_scoreboard_markdown_from_dir(scorecards_dir, title_line, intro_line, out_md_path)` — Build a slim, de-bloated summary + linked scorecard index Markdown document from all `.txt`
- **`L519-L530`** `regenerate_scoreboard_md(benchmarks_dir, scorecards_dir)` — Regenerate `benchmarks/SCOREBOARD.md` from all per-song scorecards in `benchmarks/scorecards/`.
- **`L533-L547`** `regenerate_playtest_md(playtest_scorecards_dir, playtest_songs_md)` — Regenerate `benchmarks/PLAYTEST_SONGS.md` from all non-benchmark playtest scorecards in `benchmarks/playtest_scorecards/`.
- **`L550-L634`** `archive_benchmark_snapshot(tag, append_to_history_md, milestone_note, benchmarks_dir, scorecards_dir, history_dir, ...)` — Archive a copy of `benchmarks/SCOREBOARD.md` and `benchmarks/scorecards/*.txt` into
- **`L637-L662`** `prune_stale_benchmark_scorecards(active_songs, pre_tag, scorecards_dir)` — Before a full `--benchmark` run, archive any existing `SCOREBOARD.md` + `scorecards/*.txt`
- **`L760-L848`** `record_audit_benchmark(song_id, genre_key, global_bpm, timestamp_str, final_tag, out_dir, ...)` — Save combined Stage 3 + Stage 4 scorecard, update CSV history, and regenerate `SCOREBOARD.md` (or `PLAYTEST_SONGS.md` in playtest...
- **`L851-L922`** `format_charter_dashboard_card(out_dir, song_id)` — Build a clean 10-line Charter's Dashboard Summary Card from a compiled `Output/<song>` package:
- **`L977-L1140`** `generate_architecture_map_md(root_dir, out_path, max_items_per_module)` — Scan all 17 root `.py` modules via Python's `ast` module, verify `0` import cycles,

## 14. [`auditor.py`](auditor.py) (`3,098` lines) — Internal Imports: `charting_rules_and_profiles`, `human_feel_coach` *(showing `11/22` top-level defs)*
- **`L166-L315`** `audit_vocal_tracks(score)` — Verifies RB3 / YARG Magma compliance on PART VOCALS, HARM1, and HARM2.
- **`L349-L584`** `audit_pro_keys_tracks(score, rbn_strict_expert)` — Validate RB3 / Magma / C3 Pro Keys tracks (`PART REAL_KEYS_X/H/M/E` & `PART KEYS_ANIM_RH/LH`):
- **`L587-L699`** `_compute_instrument_cge_metrics(expert_onsets, ticks_to_sec, is_drums)` — Compute ChartGenEval playability metrics for a single instrument's Expert track.
- **`L702-L775`** `get_chart_gen_eval_metrics(score_or_path)` — Compute ChartGenEval playability metrics across all active Expert tracks in `score_or_path`:
- **`L913-L1367`** `compute_carv_scorecard(score, target)` — Compute comprehensive RB3 CARV/Magma & ChartGenEval scorecard data from `score`.
- **`L1391-L1653`** `audit_chart(midi_path, target)` — Run the comprehensive RB3 CARV/Magma + ChartGenEval Playability Scorecard on `midi_path`,
- **`L1694-L1696`** `map_csc_score_to_tier(score_val)` — Map continuous instrument complexity score onto calibrated 0..6 song.ini tier.
- **`L1699-L1903`** `compute_csc_5lane_difficulty(score, track_name, beat_times, beat_ticks)` — Unified Multi-Factor CSC & RBN 5-Lane Tier Calculator (`PART GUITAR`, `PART BASS`, `PART KEYS`):
- **`L1906-L2090`** `compute_song_ini_difficulty_tiers(score_or_path, beat_times, beat_ticks, diff_overrides)` — Calculate dynamic 0..6 `song.ini` tier ratings (`-1` when track is absent or empty):
- **`L2093-L3075`** `audit_instrument_chart_and_difficulties(score_or_path, beat_times, beat_ticks, rbn_strict_pro_keys, allow_yarg_ld_range_shift, drums_dial, ...)` — Comprehensive per-instrument & EMHX difficulty validator checking generated charts against
- **`L3078-L3094`** `main(argv)` — Top-level function `main`.

## 15. [`autocharter.py`](autocharter.py) (`3,742` lines) — Internal Imports: `auditor`, `charting_rules_and_profiles`, `fetch_lyrics`, `guitar_and_bass`, `human_feel_coach`, `package_song`, `scoreboard_reporter`, `tempo_and_drums`, `vocals_and_harmonies` *(showing `11/28` top-level defs)*
- **`L175-L507`** `ingest_multistem_folder(raw_stems_dir, stem_dir, mix_wav, fold_keys_and_other_into_guitar)` — Decode a multi-stem export folder (e.g., Suno 12-stem MP3/WAV or UVR5/Colab folder) via `ffmpeg`
- **`L511-L560`** `fuse_hybrid_demucs_stems(ft_dir, s6_dir, out_dir)` — Fuse `htdemucs_ft` (clean 4-stem drums, bass, vocals, other) with `htdemucs_6s`
- **`L716-L936`** `ensure_universal_lead_in_pad(stem_dir, mix_wav, target_start_sec, reseparate, grid_npz)` — Universal Multiplatform Lead-In Normalizer (RB3 Xbox 360 / Magma / YARG / Clone Hero):
- **`L939-L1006`** `precondition_audio_to_mix_wav(src_audio, mix_wav, ffmpeg_exe)` — Decode `src_audio` into 44.1 kHz 16-bit stereo PCM `mix_wav` with bitrate-adaptive
- **`L1009-L1091`** `separate_split_stereo_stems(src_wav, stem_dir, demucs_exe, threads)` — Split a stereo audio file into independent Left and Right dual-mono WAVs, run
- **`L1148-L1514`** `ensure_stems_and_mix(song_entry, stem_mode, reseparate, fold_keys_and_other_into_guitar, no_keys, profile, ...)` — Ensure 44.1kHz stereo mix WAV and Demucs stem separation (`hybrid`, `6s`, or `split_stereo_ft`) exist for `song_entry`.
- **`L1517-L1676`** `batch_preseparate_stems(songs, stem_mode, reseparate, split_stereo_stems)` — When running a multi-song batch in 6-stem Demucs mode, stage each pending track under an
- **`L1860-L1983`** `run_pipeline_for_job(job, song_entry, genre_key, instruments, auto_skip_empty, intensity, ...)` — Execute the AutoCharter Stage 2-4 pipeline directly from a canonical `SongChartJob`
- **`L2965-L3068`** `interactive_menu()` — Interactive terminal wizard for selecting Song, Genre preset, and Instruments.
- **`L3071-L3342`** `parse_args()` — Top-level function `parse_args`.
- **`L3591-L3738`** `main()` — Top-level function `main`.

## 16. [`stitch_album.py`](stitch_album.py) (`1,705` lines) — Internal Imports: `auditor`, `charting_rules_and_profiles`, `package_song` *(showing `8/17` top-level defs)*
- **`L98-L155`** `discover_album_packages(album_dir, output_root, packages)` — Resolve ordered compiled song package folders (`notes.mid` + `song.ogg`):
- **`L178-L343`** `stitch_audio_stems(package_dirs, out_dir, target_sr, reuse_audio)` — Sample-accurately concatenate compiled `.ogg` stems across `package_dirs`, inserting
- **`L430-L604`** `_smooth_pro_keys_hard_seams(events, tk_num)` — Preserve in-song Pro Keys Hard melodies while folding cross-song/rest phrases (`>= 960` ticks)
- **`L607-L773`** `_repair_stitched_pro_keys_medium_easy(events, trk_name, tk_num, fixed_shift)` — Enforce RB3 Magma/CARV single fixed white-key viewport shift in `{0, 5, 9}` at tick 0
- **`L873-L1538`** `stitch_midi_tracks(package_dirs, t_start_sec, track_durations_sec, album_title, out_target)` — Merge compiled Format-1 SMFs from `package_dirs` onto one sample-locked `480` TPQN
- **`L1541-L1630`** `stitch_album(package_dirs, out_dir, name, artist, album, genre, ...)` — End-to-end stitcher: merges compiled audio `.ogg` stems and `notes.mid`, writes `song.ini`
- **`L1633-L1675`** `parse_args(argv)` — Top-level function `parse_args`.
- **`L1678-L1701`** `main(argv)` — Top-level function `main`.

## 17. [`7br.py`](7br.py) (`1,791` lines) — Internal Imports: `autocharter`, `charting_rules_and_profiles`, `human_feel_coach`, `package_song`, `scoreboard_reporter`, `stitch_album` *(showing `11/25` top-level defs)*
- **`L239-L494`** `cmd_chart(args)` — Compile & audit a single song (or substring match) and print the 10-line Charter's Dashboard Summary Card.
- **`L530-L588`** `cmd_queue(args)` — Run the playtest queue in safe chunked waves (`15–21` songs/wave).
- **`L591-L699`** `cmd_triage(args)` — Scan the compiled library, refresh `benchmarks/PLAYTEST_TRIAGE.md`, and print top YARG playtest priorities.
- **`L728-L755`** `cmd_clean(args)` — Run `prune_old_song_outputs()` and clean temporary root scratch files.
- **`L770-L953`** `cmd_doctor(args)` — Verify Python dependencies, FFmpeg/FFprobe/Demucs binaries, optional sidecars, and 16-module acyclic AST topology.
- **`L1032-L1094`** `cmd_diff(args)` — Compare two `Output/` builds (either `--a` vs `--b` or the 2 newest folders matching `<song>`).
- **`L1097-L1130`** `cmd_stitch_album(args)` — Merge compiled packages into a single playable, zero-drift Full Album folder and run CARV audit.
- **`L1186-L1306`** `cmd_drum_audit(args)` — Run the Virtual Drummer, Groove Coherence & Audio-Fidelity Drum Playability Audit.
- **`L1309-L1348`** `cmd_drum_preview(args)` — Render an offline headphones drum playtest WAV (`replace`, `ab`, or `solo`).
- **`L1351-L1487`** `cmd_fret_audit(args)` — Run the Virtual Guitarist & Keyboardist Playability Audit.
- **`L1490-L1781`** `build_parser()` — Top-level function `build_parser`.
