# 7-Bit Rocker (`v5.7.0`) — 16-Module AST Architecture Map (`ARCHITECTURE_MAP.md`)

Auto-generated via Python `ast` inspection (`scoreboard_reporter.generate_architecture_map_md()` / `python 7br.py map`).
- **Active Root Modules:** `16` (Topological Leaf -> Orchestrator -> CLI Order)
- **Total Pipeline Source Lines:** `49,272` lines
- **Internal Import Graph Verification:** **`0` import cycles (`100%` Strictly Acyclic DAG)**

---

## 1. [`charting_rules_and_profiles.py`](charting_rules_and_profiles.py) (`1,216` lines) — Internal Imports: *(None — Pure Leaf)* *(showing `11/13` top-level defs)*
- **`L75-L91`** `normalize_output_target(target)` — Normalize and validate an output target string into `('rb3', 'yarg', 'clonehero')`.
- **`L711-L717`** `get_guitar_sustain_min_ticks(bpm, instrument)` — Return the post-gap 'Reasonable to Whammy' minimum sustain duration (ticks)
- **`L720-L736`** `get_guitar_sustain_gap_ticks(bpm, difficulty, instrument)` — Return the mandatory CAT/RBN pre-onset sustain tail gap (ticks) for Guitar/Bass
- **`L739-L755`** `get_keys_chord_release_gap_ticks(bpm, difficulty)` — Return the BPM-scaled no-sustain-pedal chord release gap (ticks) for 5-Lane `PART KEYS`
- **`L758-L784`** `classify_5lane_chord_type(lanes)` — Classify a 5-lane gem set (`0..4`) into canonical RBN chord categories:
- **`L787-L833`** `is_legal_5lane_chord(track_or_instrument, difficulty, lanes)` — Validate whether `lanes` (`0..4`) is a legal 5-lane chord for the given instrument
- **`L845-L856`** `clamp_instrument_dial(val)` — Clamp an instrument difficulty dial into `[1..10]`, defaulting `None` to `5`.
- **`L859-L870`** `_lerp_dial(d, v1, v5, v10)` — Piecewise linear interpolation across `1..5` and `5..10`, returning `v5`
- **`L873-L1019`** `resolve_instrument_dial_params(instrument, dial)` — Deterministically map per-instrument difficulty `dial` (`1..10`, where `5`
- **`L1037-L1050`** `_coerce_bool_hint(val, default)` — Safely parse boolean hint values including string literals like `'false'`/`'0'`.
- **`L1054-L1215`** `class SongChartJob` — Canonical UI-ready and CLI-ready configuration object for a single song charting job. (methods: `to_dict, from_chart_hints, to_chart_hints_entry`)

## 2. [`human_feel_coach.py`](human_feel_coach.py) (`2,492` lines) — Internal Imports: `charting_rules_and_profiles` *(showing `11/28` top-level defs)*
- **`L142-L235`** `_extract_5lane_onset_slices(events)` — Normalize `events` into onset slices `[{'tick': int, 'lanes': list[int], 'pitches': list[int], 'refs': list}]`.
- **`L424-L760`** `lock_repeating_riffs(events, tempo_bpm, total_ticks, instrument, audio_chroma, protected_ranges)` — Segment `events` into 4-bar windows (`7680` ticks at `TPQN = 480`), identify repeating
- **`L793-L1137`** `smooth_biomechanical_micro_stutters(events, tempo_map_or_bpm, instrument, protected_ranges)` — Smooth biomechanical micro-stutters and isolated anchor whiplash on Expert events
- **`L1140-L1185`** `apply_auto_polish_pass(events, tempo_bpm, total_ticks, instrument, audio_chroma, protected_ranges)` — Execute pre-reducer Closed-Loop Auto-Polish (`lock_repeating_riffs` +
- **`L1188-L1200`** `class _DialCalibrationResult` — Int subclass that also supports tuple unpacking `(new_dial, reason)` for callers expecting a reason string.
- **`L1350-L1561`** `calibrate_instrument_dial_closed_loop(stem_rms_env, other_rms_env, compiled_events, current_dial, instrument, duration_sec, ...)` — Closed-loop `--auto-dial` perceptual calibrator (`4..7`):
- **`L1627-L2212`** `evaluate_human_feel_and_triage(midi_path, out_dir, polish_metadata)` — Evaluate `notes.mid` (and optional `.ogg` stems + `.polish_summary.json` in `out_dir`)
- **`L2215-L2361`** `write_charter_notes_md(out_dir, song_title, polish_summary, feel_report, song_ini_tiers)` — Persist `.polish_summary.json` and write `CHARTER_NOTES.md` inside `out_dir`.
- **`L2403-L2418`** `compute_triage_sort_key(r)` — Canonical review-priority sort key shared by `write_playtest_triage_md` and `7br.py triage`.
- **`L2421-L2445`** `write_playtest_triage_md(results, out_md_path)` — Write `benchmarks/PLAYTEST_TRIAGE.md` ranked by friction priority (real friction & lowest score first).
- **`L2448-L2488`** `main()` — Top-level function `main`.

## 3. [`difficulty_reducer.py`](difficulty_reducer.py) (`3,975` lines) — Internal Imports: `charting_rules_and_profiles` *(showing `7/11` top-level defs)*
- **`L52-L121`** `compute_cat_sustain_duration(raw_dur, dt_to_next, local_bpm, difficulty)` — v5.5.0 CAT / RBN 2.0 Sustain Eligibility, 75 ms-Floored Sustain Gap & <= 120-Tick Unsustained Clamp:
- **`L206-L273`** `_rewrap_monotonic_single_notes(candidates, allowed_lanes, max_step_dt, max_jump)` — Re-wrap linear monotonic single-note motion after thinning (e.g. 16ths -> 8ths on Hard,
- **`L276-L448`** `_enforce_rbn_lane_consistency(candidates, expert_used_lanes, lanes_key, max_window_span, min_shift_rest_ticks)` — RBN / Magma 5-Lane Color Consistency Rule (4-Tier Priority List):
- **`L451-L1378`** `reduce_5lane_difficulties(resolved_events, min_sustain_ticks, sustain_gap_ticks, tk, ch, medium_mode, ...)` — v5.5.0 Unified RBN / C3 Multi-Difficulty Reducer for PART GUITAR & PART BASS:
- **`L1381-L2440`** `reduce_keys_difficulties(resolved_events, global_bpm, tk, ch, profile_mode, dial)` — v5.5.3 Biomechanical & Rhythm-Preserving RBN / C3 5-Lane PART KEYS Multi-Difficulty Reducer:
- **`L2443-L3318`** `reduce_drum_difficulties(expert_note_events, tk, ch, global_bpm, dial, tick_to_bpm_fn)` — RBN / C3 Multi-Difficulty Reducer for PART DRUMS:
- **`L3321-L3975`** `reduce_pro_keys_difficulties(work_evs, shifts_x, max_tick, global_bpm, tick_to_bpm_fn, ch, ...)` — RBN / C3 25-Key Pro Keys Multi-Difficulty Reducer (`PRO_KEYS_25` -> `PART REAL_KEYS_H/M/E`):

## 4. [`tempo_and_drums.py`](tempo_and_drums.py) (`4,934` lines) — Internal Imports: `charting_rules_and_profiles`, `difficulty_reducer`, `human_feel_coach` *(showing `11/39` top-level defs)*
- **`L478-L716`** `detect_meter_and_downbeats(y_track, sr, core_beats, global_bpm, stem_dir, mix_wav)` — Pure-DSP Dynamic Meter & Downbeat Phase Estimator (v5.7.0):
- **`L739-L1179`** `extract_beat_grid(y, sr, grid_out, stem_dir, mix_wav, y_fallback)` — Extract beat grid with start_bpm=148.0, verify half-time via snare backbeat phase + native 2x
- **`L1507-L1774`** `classify_3way_cymbals(cym_candidates, tom_tick_set, kick_tick_set, snare_by_tick, ticks_per_measure, drums_dial)` — 3-Way Pro Cymbal Classifier (`Hi-Hat 98` vs `Ride 99` vs `Crash 100`) +
- **`L1908-L2111`** `pace_single_pedal_kicks(raw_kick_ticks, tom_tick_set, global_bpm, drums_dial)` — v5.5.5 Balanced Single-Pedal (1x) Kick Pacing & No Kicks in Fast Tom Fills:
- **`L2114-L2309`** `apply_expert_drum_playability_vetoes(snare_ticks, hihat_ticks, ride_ticks, crash_ticks, tom_assignments, global_bpm)` — Enforce Deterministic STRUM / RBN 2.0 Expert Drum Playability Rules (v5.5):
- **`L2394-L2524`** `apply_disco_flip_to_expert_drums(expert_note_events, tk, ch)` — Enforce `EXPERT_CHARTING_RULES["DRUMS"]["disco_flip_16th_hats"]`:
- **`L2793-L2909`** `load_or_run_drumscript_midi(drums_wav, stem_dir, explicit_midi_path, run_if_missing, drumscript_outputs_dir, bridge_stems_root)` — Auto-discover or execute `DrumScript` on `<stem_dir>/drums.wav`, caching `<stem_dir>/_drumscript_drums.mid`
- **`L2912-L3412`** `detect_multiband_drums(y, sr, beat_times, beat_ticks, mix_wav, ai_mode, ...)` — Stage 2 Drum Compiler (v5.5.5):
- **`L3441-L4510`** `build_hybrid_drums_from_midi(midi_path, y, sr, beat_times, beat_ticks, mix_wav, ...)` — Hybrid (`MIDI Framework + DSP Audio Gate + RBN/C3 Rules`) `PART DRUMS` Compiler:
- **`L4611-L4740`** `load_cached_drums_from_npz(grid_out, tk, ch, required_version, drums_dial, auto_polish)` — Load cached Stage 2 drum NoteEvents and counts from `<song>_beat_grid.npz` if `beat_grid_version`, `drum_engine_version`, and `Dru...
- **`L4812-L4930`** `main()` — Top-level function `main`.

## 5. [`guitar_charter.py`](guitar_charter.py) (`6,912` lines) — Internal Imports: `charting_rules_and_profiles`, `difficulty_reducer`, `human_feel_coach`, `tempo_and_drums` *(showing `11/47` top-level defs)*
- **`L817-L957`** `mask_vocal_guitar_bleed(notes, y_vocals, guitar_onset_env, sr, hop_length, section_bounds_sec, ...)` — Pure-DSP CQT Hygiene — Vocal-Guitar Bleed Masking:
- **`L1331-L1606`** `auto_calibrate_onsets(onset_env, sr, hop_length, beat_times, role, intensity, ...)` — 100% offline, local CPU Auto-Calibrating Stem Profiler:
- **`L1609-L1720`** `route_lead_dominance(guitar_events, hook_events, beat_times, ticks_per_beat, min_gap_sec, salience_ratio)` — Symbolic Note-Event Lead Dominance Router:
- **`L1807-L1948`** `rescue_windowed_other_guitar_and_strums(y_guitar, y_other, y_piano, sr, hop_length, win_sec, ...)` — Upgrade 5.2 (v5.4.4): Windowed `other.wav` Guitar Rescue & Periodic Acoustic Strum Detector.
- **`L2127-L2239`** `synthesize_ai_rhythm_pocket(guitar_events, bass_events, ticks_per_beat, beat_times, kick_ticks)` — Strategy 4 -- "Rhythm Pocket" Root-Chug Fallback for AI Midrange Dropouts:
- **`L2242-L2554`** `enforce_riff_consistency(notes, beat_times, ticks_per_beat, role)` — Measure-Level Riff Consistency / Self-Similarity Locking:
- **`L2613-L2755`** `detect_legato_guitar_pitch_shifts(cqt_mag, rms_frames, midi_min, f_start, f_rel, f_next, ...)` — Legato Pitch-Shift Sustain Splitter for PART GUITAR:
- **`L2861-L3012`** `detect_macro_crescendo_arc(bar_rms, beat_times)` — Long-Horizon Macro-Crescendo & 3-Stage Climax Detector (v4.7):
- **`L3015-L3261`** `apply_macro_crescendo_subdivision(events, arc_info, cqt_mag, cqt_ghost_piano, midi_min, sr, ...)` — 3-Stage Macro-Crescendo & Climax Subdivision Engine (v4.7):
- **`L4105-L5793`** `extract_guitar_cqt_notes(wav_path, midi_min, midi_max, delta, wait, polyphonic_chords, ...)` — Extract CQT note events with:
- **`L5836-L6910`** `build_guitar_5lane_track(events, beat_ticks, global_bpm, tk, ch, medium_mode, ...)` — Build 5-lane PART GUITAR / PART BASS track with upgraded playability:

## 6. [`bass_charter.py`](bass_charter.py) (`4,408` lines) — Internal Imports: `charting_rules_and_profiles`, `difficulty_reducer`, `guitar_charter`, `human_feel_coach`, `tempo_and_drums` *(showing `11/18` top-level defs)*
- **`L189-L367`** `compute_dual_band_bass_envelopes(y_raw, sr, stem_floor)` — Sub-180 Hz Fundamental-Gated Dual-Band Bass Envelope Extractor (v5.4.2):
- **`L416-L600`** `detect_legato_bass_pitch_shifts(cqt_mag, rms_sub, midi_min, n_fund_bins, f_start, f_end, ...)` — Legato Bass Pitch-Shift Scanner (v5.4.2):
- **`L723-L923`** `apply_bass_pocket_and_crescendo_subdivision(events, arc_info, kick_ticks, rms_sub, pluck_valley_ratio, cqt_mag, ...)` — Authentic Pocket Sustain Re-Plucking Engine (v5.4.2):
- **`L1019-L1295`** `route_bass_secondary_guitar(bass_events, guitar_events, ticks_per_beat, beat_times, beat_ticks, guitar_wav, ...)` — Optional Secondary Guitar-2 Crossover Utility (Disabled by default in v5.4.2 live charting
- **`L1298-L1568`** `recover_low_synth_bass_notes(bass_events, beat_times, beat_ticks, piano_wav, other_wav, mix_wav, ...)` — Restricted Sub-150 Hz Synth-Bass Recovery (v5.4.2):
- **`L1571-L1840`** `recover_upper_neck_bass_notes(bass_events, beat_times, beat_ticks, bass_wav, guitar_wav, mix_wav, ...)` — Stage 1b -- Upper-Neck Post-Rock Melodic Bass Recovery (`150-320 Hz`, `MIDI 50..64` in `bass.wav`):
- **`L1843-L2377`** `integrate_long_drought_bass_companion(bass_events, guitar_events, beat_times, beat_ticks, bass_wav, guitar_wav, ...)` — v5.4.3 4-Stage "True Bass First + Long-Drought Companion + Velvet Handoff":
- **`L2380-L2982`** `extract_bass_f0_notes(wav_path, midi_min, midi_max, delta, wait, beat_times, ...)` — Dedicated Authentic Bass Fundamental (`f0`) Extractor (v5.4.2):
- **`L3003-L3201`** `enrich_bass_long_sustain_chords(events, cqt_mag, midi_min, sr, beat_times, beat_ticks, ...)` — Upgrade 3 (v5.4.4): Long-Sustain Double-Stop Enricher for Expert `PART BASS`
- **`L3204-L3648`** `extract_dual_guitar_rhythm_split(guitar_wav, other_wav, drums_wav, mix_wav, y_guitar, y_other, ...)` — Upgrade 2 (v5.4.4): Dual-Guitar Voice Split for Drumless/Bassless Acoustic Duos (`bass_mode == "rhythm_split"`).
- **`L3717-L4408`** `build_bass_5lane_track(events, beat_ticks, global_bpm, tk, ch, medium_mode, ...)` — Monophonic Pocket-Locked 5-Lane PART BASS Compiler (v5.4.2+):

## 7. [`keys_and_synths.py`](keys_and_synths.py) (`4,362` lines) — Internal Imports: `charting_rules_and_profiles`, `difficulty_reducer`, `human_feel_coach` *(showing `11/28` top-level defs)*
- **`L99-L118`** `class KeyEvent` — Class definition.
- **`L162-L289`** `detect_synth_lead_mode(piano_wav, other_wav, guitar_wav, y_piano, y_other, y_guitar, ...)` — Detect whether `other.wav` carries a primary pitched synth lead / brass /
- **`L534-L675`** `auto_calibrate_keys_onsets(onset_env, sr, hop_length, active_frame_mask, keys_mode, fold_guitar_into_keys, ...)` — v5.5.1 Breathable Melody-First Piano Density Calibrator:
- **`L678-L914`** `schedule_pro_keys_viewports_viterbi(events, trans_cost, rbn_strict, max_notes_override, max_span_override)` — Part 1C (v5.5.0): Viterbi 10-White-Key Viewport Lane Shift Scheduler (`MIDI 0, 2, 4, 5, 7, 9`).
- **`L1175-L1900`** `extract_playable_keys_cqt(y_keys, sr, time_to_tick_fn, tick_to_bpm_fn, y_guitar, y_other, ...)` — v5.5.1 Melody-First Piano & Synth Extractor:
- **`L1930-L2244`** `map_pro_to_5lane_keys(events)` — v5.5.2 Full RBN 5-Lane `PART KEYS` Chord & Voice-Leading Viterbi Compiler:
- **`L2499-L2859`** `build_pro_keys_tracks(key_events, beat_ticks, global_bpm, tick_to_bpm_fn, overdrive_spans, solo_spans, ...)` — Part 1C (v5.5.0): Build RB3 Multi-Difficulty 25-Key Pro Keys & Avatar Animation Tracks:
- **`L2862-L3191`** `compile_key_events_to_5lane_track(key_events, beat_ticks, global_bpm, tick_to_bpm_fn, tk, ch, ...)` — Compile a list of `KeyEvent` objects into a 4-difficulty RB3/YARG `PART KEYS` Pytakt `EventList`
- **`L3194-L3447`** `compile_key_events_to_guitar_mirror_track(key_events, beat_ticks, global_bpm, tick_to_bpm_fn, tk, ch, ...)` — Mirror a `synth_lead` `KeyEvent` list onto `PART GUITAR` (`tk=1, ch=0`)
- **`L3521-L4068`** `load_transkun_midi_events(midi_path, time_to_tick_fn, tick_to_bpm_fn, pad_sec, y_piano, sr, ...)` — v5.5.2 Expert-Faithful Transkun Polyphonic Piano MIDI Compiler:
- **`L4157-L4362`** `transcribe_and_build_keys_track(piano_wav, beat_times, beat_ticks, global_bpm, tk, ch, ...)` — End-to-end Stage 3 Harmonix Pro-Keys-First Keyboard & Synth Pipeline (v5.5.0):

## 8. [`guitar_and_bass.py`](guitar_and_bass.py) (`3,651` lines) — Internal Imports: `bass_charter`, `charting_rules_and_profiles`, `guitar_charter`, `human_feel_coach`, `keys_and_synths`, `tempo_and_drums` *(showing `11/17` top-level defs)*
- **`L281-L417`** `resolve_song_chart_hints(song_id, title, hints_map, cli_profile, cli_parts, artist, ...)` — Upgrade 1.1:
- **`L420-L672`** `detect_preflight_stem_routing(stem_dir, mix_wav, stem_info, resolved_hints)` — Upgrade 1.2 & 1.3 (Pre-Flight Stem Ratio Detection & Disabled-Part Energy Re-Routing):
- **`L675-L893`** `inspect_stem_activity(stem_dir)` — Preliminary Acoustic Song Analyzer:
- **`L896-L1144`** `detect_ghost_piano_bleed(stem_dir, stem_info, y_guitar, y_piano, sr)` — Reclaim "Ghost Piano" High-Register / Acoustic Guitar Bleed (v4.7 / v4.9):
- **`L1147-L1411`** `detect_acoustic_guitar_percussion_and_bass_bleed(stem_dir, stem_info, y_guitar, y_drums, y_bass, sr)` — General Acoustic Guitar Body-Slap & Low-String Bleed Gate (v5.2):
- **`L1415-L1531`** `detect_ai_music_profile(stem_dir, stem_info, ai_mode_arg)` — Auto-Detect AI / Vocal-Ducked Tracks in `[PreAnalysis]`:
- **`L1534-L1595`** `auto_detect_genre(stem_dir, stem_info, ai_mode_arg, verbose)` — Preliminary Acoustic Song Analyzer:
- **`L1600-L1692`** `extract_cqt_notes(wav_path, midi_min, midi_max, delta, wait, polyphonic_chords, ...)` — Backward-compatible CQT dispatcher:
- **`L1780-L1965`** `parse_args()` — Top-level function `parse_args`.
- **`L1978-L2265`** `coordinate_band_overdrive_and_unisons(built_tracks_by_inst, beat_ticks, pro_keys_tracks, ticks_per_measure)` — Part 3.5 — Master Band Unison & Overdrive Coordinator (v5.7.0, Meter-Aware):
- **`L2268-L3642`** `generate_guitar_and_bass_tracks(args)` — Orchestrate Stage-3 transcription & compilation across Guitar, Bass, Drums, and Keys.

## 9. [`fetch_lyrics.py`](fetch_lyrics.py) (`554` lines) — Internal Imports: `charting_rules_and_profiles`, `package_song`, `vocals_and_harmonies` *(showing `8/10` top-level defs)*
- **`L52-L65`** `_tokens_match(query_str, candidate_str)` — Verify normalized substring containment or >= 50% alphanumeric token overlap.
- **`L87-L99`** `_http_get_json(url, retries, timeout)` — Perform GET request with fast fail on HTTP 502/503/504 or 4.0s timeout (`max_retries = 1`).
- **`L102-L219`** `query_lrclib(artist, track, album, duration_sec)` — Query LRCLIB `/api/get` and `/api/search` (with parenthetical-stripped fallback) and fast-fail on HTTP 502/503/504.
- **`L226-L270`** `get_unpadded_track_duration_sec(song_entry)` — Measure the unpadded source track duration in seconds for LRCLIB version-guard validation.
- **`L273-L287`** `strip_lrc_timestamps_to_text(synced_lrc)` — Strip `[mm:ss.xx]` timestamps and LRC metadata tags from `syncedLyrics`, returning clean Tier-2 plain text.
- **`L290-L340`** `evaluate_lrclib_version_sync_guard(song_id, track_name, unpadded_duration_sec, record)` — Upgrade 6.1 -- Duration & Version-Modifier Guard:
- **`L343-L495`** `fetch_and_save_for_song(song_entry, overwrite, known_metadata)` — Fetch lyrics from LRCLIB for `song_entry` and write `.lrc` (or `.txt`) sidecars.
- **`L498-L550`** `main()` — Top-level function `main`.

## 10. [`fetch_instruments.py`](fetch_instruments.py) (`812` lines) — Internal Imports: `charting_rules_and_profiles`, `guitar_and_bass` *(showing `11/13` top-level defs)*
- **`L75-L99`** `clean_song_title(song_id)` — Extract (artist_guess, clean_title) from a song folder/filename such as:
- **`L102-L199`** `extract_local_audio_metadata(song_id, input_dirs)` — Inspect source audio files (via `mutagen`) and existing `Output/<song_id>*/song.ini`
- **`L202-L210`** `load_instrument_lookup_cache(cache_path)` — Top-level function `load_instrument_lookup_cache`.
- **`L223-L266`** `query_itunes_metadata(artist, title, raw_song_id)` — Query the iTunes Search API (`https://itunes.apple.com/search`) with a 4.0s timeout
- **`L269-L362`** `query_musicbrainz_instruments_and_tags(artist, title, raw_song_id)` — Query MusicBrainz Recording API (`https://musicbrainz.org/ws/2/recording/`) with a 4.0s timeout
- **`L365-L512`** `analyze_stem_instrument_fingerprint(stem_dir)` — Compute the fast local Stereo & Sub-Bass Stem Fingerprint on `stems_demucs/htdemucs_6s/<song>/`:
- **`L515-L623`** `recommend_chart_hints_from_discovery(song_id, local_meta, itunes_info, mb_info, stem_fp)` — Synthesize Web Metadata (MusicBrainz + iTunes + ID3 tags) and the Local Stem Fingerprint
- **`L626-L672`** `discover_song_instruments(song_id, stems_root, input_dirs, offline, overwrite_cache)` — Run full Web + Stem Instrument Discovery for `song_id`.
- **`L675-L731`** `update_chart_hints_file(discoveries, hints_path, overwrite_existing)` — Safely merge non-empty `recommended_hints` from `discoveries` into `chart_hints.json`.
- **`L734-L746`** `parse_args(argv)` — Top-level function `parse_args`.
- **`L749-L808`** `main(argv)` — Top-level function `main`.

## 11. [`vocals_and_harmonies.py`](vocals_and_harmonies.py) (`5,094` lines) — Internal Imports: *(None — Pure Leaf)* *(showing `11/43` top-level defs)*
- **`L148-L153`** `class TimedWord` — Class definition.
- **`L157-L165`** `class VocalNoteTube` — Class definition.
- **`L169-L176`** `class VocalPhraseSpan` — Class definition.
- **`L180-L185`** `class ParsedLyricBundle` — Class definition.
- **`L199-L386`** `evaluate_vocal_activity_gate(vocal_wav_path, stem_dir, force_instrumental, is_backing_stem)` — 4-Stage Instrumental / Vocal-Activity Gate ("Fresh Snow" & "Great Fairy" Guard).
- **`L392-L586`** `class LyricFormatter` — Applies Rock Band 3 / YARG / Clone Hero hyphenation, contraction, and talkie rules. (methods: `normalize_lyric_line, capitalize_lyric_token, clean_and_syllabify_word, _split_single_token, _regex_vowel_syllabify`)
- **`L592-L963`** `class MelodicPitchExtractor` — Extracts F0 via pYIN, applies Delta-F0 Subharmonic Correction (SHC), and resolves notes. (methods: `extract_clean_f0, subharmonic_correction, resolve_word_to_tubes`)
- **`L2433-L2863`** `parse_and_align_lyrics_file(lyrics_path, y_formant, phrase_spans, formatter, sr, hop_length, ...)` — Loads a synced .lrc or plain .txt lyric file and aligns every word and syllable using
- **`L3704-L4167`** `build_phrase_markers_and_overdrive(tubes, extra_harmony_tubes, max_end_tick, global_bpm, beat_times, beat_ticks)` — Constructs MIDI 105 Phrase Markers and MIDI 116 Overdrive markers (v5.5.0):
- **`L4549-L4766`** `transcribe_stem_to_tubes(wav_path, y_vox, y_formant, stem_dir, song_title, beat_times, ...)` — Full stem-to-quantized-VocalNoteTubes pipeline for Lead or Backing vocal audio.
- **`L4772-L5094`** `build_vocals_and_harmonies_tracks(stem_dir, beat_times, beat_ticks, global_bpm, song_title, start_track_num, ...)` — Evaluates Lead and Backing vocal stems in `stem_dir` using the 4-Tier Lyric Ingestion Cascade:

## 12. [`package_song.py`](package_song.py) (`2,978` lines) — Internal Imports: `auditor`, `charting_rules_and_profiles`, `vocals_and_harmonies` *(showing `11/22` top-level defs)*
- **`L105-L287`** `discover_songs(test_songs_dir, demucs_6s_dir, only_in_test_dir, benchmark_mode, benchmark_songs_dir)` — Discover all songs in `test_songs_dir` (including Multi-Stem folders and nested Artist/Album subfolders)
- **`L290-L373`** `match_songs_query(songs, query, album_mode)` — Match `--song` or `--album` against an Artist/Album subfolder name or semicolon-separated song queries.
- **`L488-L654`** `prune_old_song_outputs(output_root, song_id, keep_versions, dry_run)` — Rolling N-Version `Output/` Retention (`keep_versions=2` by default):
- **`L799-L907`** `extract_audio_metadata(audio_path, fallback_id, artist_hint, album_hint)` — Extract ID3 / container metadata (`name`, `artist`, `album`, `genre`, `year`, `album_track`)
- **`L910-L992`** `export_album_art(audio_path, out_dir, album_dir, song_id)` — Copy or extract album cover art into `<out_dir>/album.png` from either:
- **`L1032-L1500`** `build_musical_crowd_and_sections(beat_times, beat_ticks, total_measures, first_measure_idx, last_active_measure_idx, ticks_per_measure, ...)` — v5.7.0 Energy- & Groove-Aware Crowd Choreography Director + Audio-Segmented `[prc_*]` Sections:
- **`L1503-L2039`** `build_drum_fills_events_and_beat(base_score, beat_times, beat_ticks, stem_dir, global_bpm, song_title, ...)` — Dynamically detect meter (`M_TIMESIG`) and active instrument tracks (PART GUITAR, PART BASS,
- **`L2042-L2588`** `convert_stems_to_ogg(stem_dir, out_dir, song_id, include_keys, include_vocals, fold_skipped_piano_into_song, ...)` — Upgrade 7.1 & 7.2:
- **`L2591-L2752`** `write_song_ini(out_dir, song_length_ms, name, artist, album, genre, ...)` — Write standard Clone Hero / YARG song.ini configuration based on included instrument tracks.
- **`L2755-L2813`** `parse_args()` — Top-level function `parse_args`.
- **`L2816-L2974`** `main()` — Top-level function `main`.

## 13. [`scoreboard_reporter.py`](scoreboard_reporter.py) (`1,131` lines) — Internal Imports: `package_song` *(showing `9/18` top-level defs)*
- **`L139-L285`** `_parse_scorecard_text(text, fallback_song_id)` — Parse key metrics from a combined Stage 3 + Stage 4 + Stage 5 scorecard text file.
- **`L383-L516`** `_build_scoreboard_markdown_from_dir(scorecards_dir, title_line, intro_line, out_md_path)` — Build a slim, de-bloated summary + linked scorecard index Markdown document from all `.txt`
- **`L519-L530`** `regenerate_scoreboard_md(benchmarks_dir, scorecards_dir)` — Regenerate `benchmarks/SCOREBOARD.md` from all per-song scorecards in `benchmarks/scorecards/`.
- **`L533-L547`** `regenerate_playtest_md(playtest_scorecards_dir, playtest_songs_md)` — Regenerate `benchmarks/PLAYTEST_SONGS.md` from all non-benchmark playtest scorecards in `benchmarks/playtest_scorecards/`.
- **`L550-L634`** `archive_benchmark_snapshot(tag, append_to_history_md, milestone_note, benchmarks_dir, scorecards_dir, history_dir, ...)` — Archive a copy of `benchmarks/SCOREBOARD.md` and `benchmarks/scorecards/*.txt` into
- **`L637-L662`** `prune_stale_benchmark_scorecards(active_songs, pre_tag, scorecards_dir)` — Before a full `--benchmark` run, archive any existing `SCOREBOARD.md` + `scorecards/*.txt`
- **`L760-L848`** `record_audit_benchmark(song_id, genre_key, global_bpm, timestamp_str, final_tag, out_dir, ...)` — Save combined Stage 3 + Stage 4 scorecard, update CSV history, and regenerate `SCOREBOARD.md` (or `PLAYTEST_SONGS.md` in playtest ...
- **`L851-L922`** `format_charter_dashboard_card(out_dir, song_id)` — Build a clean 10-line Charter's Dashboard Summary Card from a compiled `Output/<song>` package:
- **`L970-L1130`** `generate_architecture_map_md(root_dir, out_path, max_items_per_module)` — Scan all 16 root `.py` modules via Python's `ast` module, verify `0` import cycles,

## 14. [`auditor.py`](auditor.py) (`2,720` lines) — Internal Imports: `charting_rules_and_profiles`, `human_feel_coach` *(showing `11/22` top-level defs)*
- **`L166-L315`** `audit_vocal_tracks(score)` — Verifies RB3 / YARG Magma compliance on PART VOCALS, HARM1, and HARM2.
- **`L349-L572`** `audit_pro_keys_tracks(score, rbn_strict_expert)` — Validate RB3 / Magma / C3 Pro Keys tracks (`PART REAL_KEYS_X/H/M/E` & `PART KEYS_ANIM_RH/LH`):
- **`L575-L687`** `_compute_instrument_cge_metrics(expert_onsets, ticks_to_sec, is_drums)` — Compute ChartGenEval playability metrics for a single instrument's Expert track.
- **`L690-L763`** `get_chart_gen_eval_metrics(score_or_path)` — Compute ChartGenEval playability metrics across all active Expert tracks in `score_or_path`:
- **`L894-L1348`** `compute_carv_scorecard(score, target)` — Compute comprehensive RB3 CARV/Magma & ChartGenEval scorecard data from `score`.
- **`L1372-L1565`** `audit_chart(midi_path, target)` — Run the comprehensive RB3 CARV/Magma + ChartGenEval Playability Scorecard on `midi_path`,
- **`L1568-L1577`** `print_audit_metrics(midi_path)` — Backwards-compatible helper to print key-value ChartGenEval metrics for `midi_path`.
- **`L1618-L1620`** `map_csc_score_to_tier(score_val)` — Map continuous instrument complexity score onto calibrated 0..6 song.ini tier.
- **`L1623-L1816`** `compute_csc_5lane_difficulty(score, track_name, beat_times, beat_ticks)` — Unified Multi-Factor CSC & RBN 5-Lane Tier Calculator (`PART GUITAR`, `PART BASS`, `PART KEYS`):
- **`L1819-L1993`** `compute_song_ini_difficulty_tiers(score_or_path, beat_times, beat_ticks)` — Calculate dynamic 0..6 `song.ini` tier ratings (`-1` when track is absent or empty):
- **`L1996-L2701`** `audit_instrument_chart_and_difficulties(score_or_path, beat_times, beat_ticks, rbn_strict_pro_keys, allow_yarg_ld_range_shift, drums_dial, ...)` — Comprehensive per-instrument & EMHX difficulty validator checking generated charts against

## 15. [`autocharter.py`](autocharter.py) (`3,054` lines) — Internal Imports: `charting_rules_and_profiles`, `fetch_lyrics`, `guitar_and_bass`, `package_song`, `scoreboard_reporter`, `tempo_and_drums`, `vocals_and_harmonies` *(showing `11/22` top-level defs)*
- **`L96-L131`** `resolve_requested_instruments(instruments_arg, parts_arg, no_keys, force_keys, instrumental)` — Resolve active chart instruments and packaging flags from CLI part toggles:
- **`L162-L494`** `ingest_multistem_folder(raw_stems_dir, stem_dir, mix_wav, fold_keys_and_other_into_guitar)` — Decode a multi-stem export folder (e.g., Suno 12-stem MP3/WAV or UVR5/Colab folder) via `ffmpeg`
- **`L498-L547`** `fuse_hybrid_demucs_stems(ft_dir, s6_dir, out_dir)` — Fuse `htdemucs_ft` (clean 4-stem drums, bass, vocals, other) with `htdemucs_6s`
- **`L699-L886`** `ensure_universal_lead_in_pad(stem_dir, mix_wav, target_start_sec, reseparate, grid_npz)` — Universal Multiplatform Lead-In Normalizer (RB3 Xbox 360 / Magma / YARG / Clone Hero):
- **`L889-L956`** `precondition_audio_to_mix_wav(src_audio, mix_wav, ffmpeg_exe)` — Decode `src_audio` into 44.1 kHz 16-bit stereo PCM `mix_wav` with bitrate-adaptive
- **`L959-L1243`** `ensure_stems_and_mix(song_entry, stem_mode, reseparate, fold_keys_and_other_into_guitar, no_keys, profile, ...)` — Ensure 44.1kHz stereo mix WAV and Demucs stem separation (`hybrid` or `6s`) exist for `song_entry`.
- **`L1246-L1381`** `batch_preseparate_stems(songs, stem_mode, reseparate)` — When running a multi-song batch in 6-stem Demucs mode, stage each pending track under an
- **`L1503-L2320`** `run_pipeline_for_song(song_entry, genre_key, instruments, auto_skip_empty, tag, keep_versions, ...)` — Run Stage 2 (if needed), Stage 3 (`guitar_and_bass.py`), and Stage 4 (`package_song.py`).
- **`L2323-L2426`** `interactive_menu()` — Interactive terminal wizard for selecting Song, Genre preset, and Instruments.
- **`L2429-L2671`** `parse_args()` — Top-level function `parse_args`.
- **`L2913-L3050`** `main()` — Top-level function `main`.

## 16. [`7br.py`](7br.py) (`979` lines) — Internal Imports: `autocharter`, `charting_rules_and_profiles`, `human_feel_coach`, `package_song`, `scoreboard_reporter` *(showing `11/16` top-level defs)*
- **`L78-L94`** `clean_root_scratch_files(root_dir, dry_run)` — Remove temporary scratch/debug files from `root_dir`.
- **`L143-L261`** `cmd_chart(args)` — Compile & audit a single song (or substring match) and print the 10-line Charter's Dashboard Summary Card.
- **`L264-L281`** `cmd_benchmark(args)` — Run the 10-song official benchmark (`SCOREBOARD.md`).
- **`L284-L294`** `slice_songs_into_waves(songs, total_waves)` — Split a playtest queue into `total_waves` (`4`) balanced waves (`~15–21` songs/wave).
- **`L297-L355`** `cmd_queue(args)` — Run the playtest queue in safe chunked waves (`15–21` songs/wave).
- **`L358-L465`** `cmd_triage(args)` — Scan the compiled library, refresh `benchmarks/PLAYTEST_TRIAGE.md`, and print top YARG playtest priorities.
- **`L468-L479`** `cmd_instruments(args)` — Run `fetch_instruments.py` to discover song instrumentation from Web + Stems.
- **`L494-L520`** `cmd_clean(args)` — Run `prune_old_song_outputs()` and clean temporary root scratch files.
- **`L535-L710`** `cmd_doctor(args)` — Verify Python dependencies, FFmpeg/FFprobe/Demucs binaries, optional sidecars, and 16-module acyclic AST topology.
- **`L789-L851`** `cmd_diff(args)` — Compare two `Output/` builds (either `--a` vs `--b` or the 2 newest folders matching `<song>`).
- **`L854-L969`** `build_parser()` — Top-level function `build_parser`.
