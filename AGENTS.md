# AutoCharter Workspace Rules (Google Antigravity & GitHub Jules)

## 1. Project Overview & Philosophy
AutoCharter (**7-Bit Rocker**, `v8.0.0`) is an automated Python rhythm-game charting pipeline in `C:\AutoCharter` targeting **Rock Band 3 Customs (Magma/CARV)** (default `--target rb3`), **YARG** (`--target yarg`), and **Clone Hero** (`--target clonehero`) Format-1 Standard MIDI Files (`notes.mid` at `480` ticks per quarter note).
Our primary engineering goal is **ergonomic human playability and strict RB3/C3 authoring compliance**, never naive 1-to-1 acoustic transcription.

**Mandatory Domain & Architecture Reference:**
Always consult @[AutoCharter Playability & RB3/C3 Authoring Reference](research_report.md) and [`STATE.md`](STATE.md) before modifying beat grids, conductor tempo maps, drum filters, 5-lane fretboard mappers, Pro Keys/5-lane keys compilers, vocal/harmony tubes, sustain gaps, difficulty reducers, or MIDI packaging logic.

---

## CORE ARCHITECTURAL INVARIANTS (DO NOT VIOLATE)
1. **100% Pure DSP / Zero Neural Networks Inside Instrument Compilers:**
   * `guitar_charter.py`, `bass_charter.py`, `guitar_and_bass.py`, `tempo_and_drums.py`, `keys_and_synths.py`, `human_feel_coach.py`, and `difficulty_reducer.py` must use **100% deterministic DSP (`librosa`, `scipy`, `numpy`) and ZERO neural networks** for note transcription and 5-fret/drum/keys compilation (optional external `ADTOF-PyTorch` `_adtof_drums.mid`, `DrumScript` `_drumscript_drums.mid`, and `Transkun` `_transkun_piano.mid` pre-transcribed MIDIs are ingested purely as cached symbolic inputs verified against DSP audio gates).
   * **Never** import, load, cache, or run `Basic Pitch` (`basic_pitch`), `ONNX` (`onnxruntime`), `CloneCharter`, `MERT`, or `Beat This!` inside instrument charting scripts.
2. **17-Module Strictly Acyclic DAG (`0` Import Cycles):**
   * All `17` root `.py` modules must maintain **`0` cyclic imports under full `ast.walk`** (verified via `python 7br.py doctor` and `python 7br.py map`), with `charting_rules_and_profiles.py` and `vocals_and_harmonies.py` remaining pure zero-internal-import leaves (`addons/ai_song_advisor` remains optional and decoupled).
3. **Onset & Chord Gate Authority (`auto_calibrate_onsets` + CQT `fresh_attack`):**
   * `auto_calibrate_onsets` and the CQT `fresh_attack` (`0.55 * prev_sieved_slice`, `0.74` secondary-peak threshold on Guitar) harmonic sieve are the **sole authoritative onset and chord detectors**.
   * **Never** inject external uncalibrated onsets after `auto_calibrate_onsets`, and **never** override `fresh_attack` with external pitch/chord clusters. Pure-DSP CQT hygiene (`MIDI 36..88` frequency clamping, `+12/+19/+24` harmonic overtone ghost pruning, and `vocals.wav` `300–3000 Hz` crosstalk bleed masking) may only pre-filter CQT candidates at calibrated onset frames.
   * **Never** enable per-section `r_swing` ternary grid switching on `PART GUITAR` unless a global Track-0 tempo/drum analyzer explicitly flags the entire song as a true shuffle/triplet meter, and **never** run destructive single-stem section role arbitration that deletes upper-register melody notes.
4. **Playability Guardrails (`PART GUITAR` & `PART BASS`):**
   * **Chord & Double-Stop Rules (`0` `G+O` Triads):** Standard `PART GUITAR` strumming uses interval-proportional 2-note dyads (`1-2`, `1-3`, `1-4`) plus biomechanically-gated, progression-aware Expert 3-note triads (`GRY`, `RYB`, `YBO`, `GRB`, `GYB`, `RBO`, `RYO`) detected via harmonic chroma and spread voicing (`120`-tick pre-mutation neighbor chord collapse, **`0` `G+O` triads** across Guitar and Bass). `PART BASS` keeps pocket/rhythm motion monophonic (`0` 3-note triads, `0` open notes, `0` MIDI `102`/`90` force strums, `0` `[ld_range_shift]` events) while permitting **secondary-harmonic-verified 2-note double-stops on sustained Expert bass notes** (`enrich_bass_long_sustain_chords`, reduced cleanly on lower difficulties per CAT/RBN chord rules).
   * **Cluster-Safe Riff Consistency & Auto-Polish Guards:** `enforce_riff_consistency()` must accumulate deletions by stable event identity across all clusters before filtering once and require explicit low transcription confidence/prominence before snapping `1..2`-semitone turnaround variations. `lock_repeating_riffs()` must honor `protected_ranges` (trill/tremolo lanes) and matching chord cardinality/interval structure.
   * **Authentic `PART BASS` Sub-180 Hz Pocket, Long-Drought Companion & Velvet Handoff:**
     * **True Bass First & Short-Rest Silence:** Normal 1-to-5 bar mid-song bass rests MUST remain **100% silent** (`0` companion notes), bassless tracks (`< 20` real bass notes, except explicit `bass_mode == "rhythm_split"` acoustic duos) produce `0` companion notes, and `piano.wav` is never pulled into `PART BASS` when `PART KEYS` is active (`recover_low_synth_bass_notes` only recovers `< 150 Hz` synth sub-bass from `other.wav` when `bass.wav` is genuinely absent/inactive and `sub_150_rms >= 2.0 * upper_mid_rms`).
     * **Long-Drought Companion & Velvet Handoff (`integrate_long_drought_bass_companion`):** Keep thresholds untouched: when `>= 20` real bass notes exist, recover upper-neck `150–320 Hz` melodic bass (`recover_upper_neck_bass_notes`) first, then route monophonic `GRID_8TH`/`GRID_4TH` (`<= 4` notes/bar, `0` `<= 120t` pairs, `<= 35%` cap) `80–360 Hz` companion notes (`guitar.wav` + `0.55 * other.wav`) ONLY inside **`>= 4`-bar Intro droughts** or **`>= 6`-bar Mid-Song/Outro droughts**, enforcing a **`1,920`-tick (1-bar) Entry Breath**, a **`960`-tick (2-beat) Exit Breath**, and a **Register-Drop Lane Bridge** (`Y/B/O` `2..4` -> `G/R` `0..1`), reporting handoff bar spans in `CHARTER_NOTES.md`.
     * **Sub-180 Hz Fundamental Gate & Pocket Density:** Scale `250–1200 Hz` pluck envelopes relative to the `35–280 Hz` sub-bass peak, require `35–180 Hz` fundamental RMS `>= 0.18 * median_active_sub_rms`, suppress `+/- 35 ms` kick/guitar low-end bleed, collapse un-replucked `<= 120`-tick 16th flurries, and lock 4-measure bass pitches to fixed lanes.
   * **Sustain & Tap Clamps:** Clamp all unsustained gems (including `160`-tick triplets) to `[30, 120]` ticks (`0` notes in `(120, 240]` ticks), preserve pre-gap sustain eligibility (`240 / 360 / 600` ticks), and enforce tempo-scaled CAT sustain gaps with a **`75 ms` minimum gap floor** (`0` overlaps on Guitar/Bass).
   * **4-Measure Phrase Memory Bound:** Reset guitar and bass phrase pitch/chord memory at every `SECTION_WINDOW_TICKS` (`4` measures = `7,680` ticks) boundary or `> 1.0 s` rest gap.

---

## 2. Active 17-Module Acyclic Architecture (Root Directory)
Keep all `17` active pipeline, discovery, reporting, auditing, album-stitching, and CLI modules in `C:\AutoCharter` (see [`ARCHITECTURE_MAP.md`](ARCHITECTURE_MAP.md)):
1. **`charting_rules_and_profiles.py`:** Pure stdlib leaf (`PIPELINE_VERSION = "v8.0.0"`, `TPQN = 480`, `EXPERT_CHARTING_RULES`, `DIFFICULTY_REDUCTION_PROFILES`, `1..10` dial resolvers, `SongChartJob`).
2. **`human_feel_coach.py`:** Shared meter-aware `compute_bar_synchronous_chroma`, bounded per-song audio cache scope, Stage 3.5 / 4.5 Auto-Polish (`lock_repeating_riffs`, `smooth_biomechanical_micro_stutters`), Track-0 conductor-synced `calibrate_instrument_dial_closed_loop`, honest `Human Flow %` / coverage reporting (`unavailable` / `insufficient_data` / `evaluation_failed`), `CHARTER_NOTES.md`, and `PLAYTEST_TRIAGE.md`.
3. **`difficulty_reducer.py`:** Unified RBN/C3/CAT EMHX reducer across Guitar/Bass, meter-aware Drums, 5-Lane Keys, and sustain-aware 25-Key Pro Keys.
4. **`tempo_and_drums.py`:** Stage 2 causal rising-edge beat grid (`extract_beat_grid`, `BEAT_GRID_VERSION = "v5.8.0"`, dynamic pure-DSP meter/downbeat detection `4/4|3/4|6/8|2/4`, exact-tempo bar-aligned count-in, native `2x` re-tracking, centered `[0.25, 0.50, 0.25]` period smoothing + clamped trusted-anchor pinning + single-beat dropout repair), dynamic `CONDUCTOR` with tempo coalescing, and 3-Way Pro Drums + `PART DRUMS_2X` (`DRUM_ENGINE_VERSION = "v6.0.1"`, optional `ADTOF-PyTorch` / `DrumScript` symbolic ingestion gated by DSP audio checks).
5. **`guitar_charter.py`:** Stage 3a pure-DSP `PART GUITAR` compiler, pick-attack rising-edge phase lock, cluster-safe `enforce_riff_consistency`, Viterbi 5-lane solver, ergonomic fast-transition guardrails, and `MIDI 40–59` fret-hand animations.
6. **`bass_charter.py`:** Stage 3a pure-DSP `PART BASS` compiler, vectorized `< 180 Hz` fundamental-gated extraction, `enrich_bass_long_sustain_chords`, `rhythm_split` acoustic duo split, and Velvet Handoff companion bass.
7. **`keys_and_synths.py`:** Stage 3b sustain-aware 25-Key Pro Keys (`PART REAL_KEYS_X/H/M/E` + `PART KEYS_ANIM_RH/LH`) & decoupled 25-state Viterbi 5-Lane `PART KEYS` compiler (`Transkun` + CQT fallback).
8. **`guitar_and_bass.py`:** Stage 3 cross-stem orchestrator, dynamic meter propagation, specificity-ordered `chart_hints.json` resolver (`benchmark_exempt` isolation for `B01..B13`), pre-flight stem router, and Master Band Unison & Overdrive Coordinator.
9. **`fetch_lyrics.py`:** Standalone LRCLIB `.lrc` / `.txt` lyric fetcher and version/duration sync guard.
10. **`fetch_instruments.py`:** Standalone Web (MusicBrainz + iTunes + ID3) + local Stereo/Sub-Bass Stem Fingerprint discovery tool.
11. **`vocals_and_harmonies.py`:** Pure zero-internal-import leaf for Stage 5 `PART VOCALS`, `HARM1`, and `HARM2` (`MIDI 36–83`, lazy `torch`/`torchaudio` 4-tier `MMS_FA` CTC alignment, SHA-256 `_mms_fa_emissions.meta.json`, stem-backed unisons & pitch-verified harmonies).
12. **`package_song.py`:** Stage 4 RB3/Clone Hero/YARG packager, Drum Fills (`120–124`), `EVENTS` & odd-meter-safe `BEAT`, uncharted-stem-preserving `song.ogg` mixing, strict Vorbis validation with v2 `.ogg_manifest.json`, CSC `song.ini` tiers, and `prune_old_song_outputs(keep_versions=2)`.
13. **`scoreboard_reporter.py`:** Acyclic scorecard parser, `SCOREBOARD.md` / `PLAYTEST_SONGS.md` / `SCOREBOARD_HISTORY.md` generator, Charter's Dashboard Summary Card, and `ARCHITECTURE_MAP.md` generator.
14. **`auditor.py`:** RB3/Magma/CARV + ChartGenEval validator (`audit_chart`, dynamic Track-0 meter checks, full-sustain `audit_pro_keys_tracks`, `audit_vocal_tracks`, `audit_instrument_chart_and_difficulties`, `compute_song_ini_difficulty_tiers`).
15. **`stitch_album.py`:** Zero-drift gapless full-album stitcher combining compiled song packages into unified RB3/YARG album charts.
16. **`autocharter.py`:** Stage 1–5 master orchestrator (MP3 pre-conditioning, `song_id`-isolated batch Demucs staging, `--split-stereo-stems`, `_multistem_ingest_manifest.json`, `3.65s` lead-in normalizer (`>= 3.50s` RB3/YARG/CH rule), `--target rb3|yarg|clonehero`, `.build_manifest.json` fast-reuse).
17. **`7br.py`:** Unified CLI (`chart`, `benchmark`, `queue --wave 1..4`, `triage`, `drum-audit`, `drum-preview`, `fret-audit`, `instruments`, `lyrics`, `clean`, `map`, `doctor`, `diff`, `stitch-album`, `advise`).

* **Automated Playability QA Suites (`drum_qa/` & `fret_keys_qa/`):** Standalone sticking/groove/audio-fidelity drum auditor & preview synthesizer (`drum_qa/`) and virtual guitarist/bassist/keyboardist biomechanics & triad-voicing auditor (`fret_keys_qa/`).
* **Ensemble Routing & Inspection Tools (`ensemble_routing/` & `tools/`):** Orchestral / Ensemble Mode isolated stem routing (`stem_router.py`) and Group-Play Drum Assist (`drum_assist.py`), plus standalone HTML5 Canvas Chart Sheet Viewer (`tools/chart_sheet_viewer.py`).
* **Optional Add-On (`addons/ai_song_advisor/`):** Decoupled LLM-assisted routing/metadata advisor (`--ai-advise` / `7br.py advise`).
* **Ignored Legacy Folder (`legacy/`):** Do not modify or import from `legacy/` unless explicitly instructed.

---

## 3. Strict Rhythm-Game MIDI & RB3/C3 Invariants
Every code change must preserve and enforce these non-negotiable specifications from `research_report.md`:
* **Resolution & Timing:** `TICKS_PER_QUARTER = 480` (`1/8 = 240`, `1/16 = 120`, `1/32 = 60`, `1/64 = 30`). Non-sustained single gems must **never exceed `120` ticks** and never be shorter than `30` ticks.
* **Track 0 Conductor & Beat Grid:**
  * Tempo markers must stay within **`[40.0, 300.0] BPM`**, integrating to `beat_times` with **zero cumulative timing drift** (`< 1 ms` end-to-end).
  * Source-transient-to-grid alignment must be measured separately from conductor self-agreement (`measure_transient_to_grid_alignment()`).
  * Lead-in silence before `core_beats[0]` must preserve `core_beats[0:]` (`anchor_idx = 0`) and back-extrapolate `4 * n_meas` count-in beats so `core_beats[0]` lands on **`tick % 1920 == 0`** with `0.000 ms` error.
  * **First-Gem Rule:** No playable gems or vocal notes may appear before **`2.50 seconds`** into the audio.
* **Note Velocity:** Default velocity is `96`–`100` (strictly `> 40`). Never emit velocity `<= 40`. Use velocity `41–50` on Trill (`127`), Strum (`126`), and Roll (`126`/`127`) markers when targeting both Expert and Hard.
* **5-Lane Guitar, Bass & Keys (`PART GUITAR`, `PART BASS`, `PART KEYS`) & 25-Key Pro Keys (`PART REAL_KEYS_*`):**
  * **No Overlapping Notes** on Guitar or Bass (5-Lane Keys allows up to 3 overlapping notes; Pro Keys forbids same-pitch overlaps and enforces per-difficulty polyphony/span caps).
  * **Sustain-Aware Pro Keys Range Shifts (`MIDI 0, 2, 4, 5, 7, 9`):** Every sounding Pro Keys pitch (`MIDI 48..72`) must remain strictly inside the active 10-white-key viewport across its **entire `[start_tick, end_tick)` sustain duration** (schedule viewport shifts after held notes release or clamp incompatible sustain tails cleanly prior to the shift boundary; verified by `audit_pro_keys_tracks()`).
  * **Prohibited Chords:** Never emit 4+ note chords on 5-lane tracks. On `PART GUITAR` and `PART BASS`, **never emit 3-note chords that include both Green (`0`) and Orange (`4`)** (only allowed on `PART KEYS`). On Hard, no 3-note chords (Guitar/Bass) and no `Green+Orange` (`1-5`) chords. On Medium, no 3-note, `1-5` (`GO`), or `1-4` (`GB`, `RO`) chords. On Easy, **zero chords**.
  * **Tempo-Scaled Sustain Lengths & Gaps:** Enforce minimum sustain lengths (`240 / 360 / 600` ticks) and mandatory pre-onset sustain gaps (`60–240` ticks on Expert/Hard, `240–480` ticks on Medium, `480` ticks on Easy; BPM-scaled chord release gap on `PART KEYS`).
* **Pro Drums (`PART DRUMS` & `PART DRUMS_2X`):**
  * Yellow (`98`), Blue (`99`), and Green (`100`) default to Cymbals; pair with exact-tick Pro Tom markers (`110, 111, 112`) for Toms.
  * **Hard:** Remove all kicks during fills; unflip disco beats; cap 16th rolls to `< 140 BPM` with even hit counts.
  * **Medium:** **Zero 3-limb hits**; no kicks/snares between right-hand timekeeping 8th notes; no off-beat crash+kick pairs; no timekeeping 8ths at `>= 140 BPM`; max 1 kick/bar at `>= 170 BPM`.
  * **Easy:** **Zero kicks paired with any other gem** (`60` is always solo).
* **Vocals & Harmonies (`PART VOCALS`, `HARM1`, `HARM2`):**
  * Playable vocal pitches must stay strictly within **`MIDI 36` (`C1`) to `MIDI 83` (`B4`)**, with zero overlapping note tubes on the same track and every note paired with a matching-tick `M_LYRIC` event (`+` for melisma continuations, trailing `#` or `^` for unpitched talkies, `$` on overlapping counter-lyrics).
  * **Stem-Backed Unisons & Non-Invented Harmonies:** Preserve genuine unison doubles (`HARM2 == HARM1`) when backed by separated backing-stem or strong voiced parenthetical stem evidence; require independent backing-vocal or secondary harmonic CQT pitch evidence for pitched non-unison harmonies/countermelodies; **never** unconditionally shift unisons or parenthetical backing lyrics by `+3` semitones; and omit uncertain/silent extra harmony notes.
  * Phrase markers (`105`) must span `>= 480` ticks (`<= 5760` ticks merged ensemble cap), contain `>= 1` vocal note on `PART VOCALS` and `HARM2`, and match any `116` Vocal Overdrive phrase tick-for-tick.
* **Fills, Overdrive, Backing Audio, `EVENTS` & `BEAT`:**
  * Drum Fills (`120–124`) must **never** overlap or touch Drum Overdrive (`116`) or Drum Solos (`103`), ending on the exact tick where the activation crash begins.
  * Disabling playable parts (`--parts`, `--no-keys`) must fold every uncharted audible non-vocal stem (`guitar.wav`, `bass.wav`, `drums.wav`, and `piano.wav` unless `--mute-keys-audio`) once into `song.ogg` while honoring `--instrumental`.
  * `EVENTS` must end with `[end]` after all notes/events on all tracks; `BEAT` (`12` downbeat, `13` upbeat) must end 1 beat before `[end]`.

---

## 4. Verification, Batch Execution & Handoff Workflow
* Always run Python and `pytest` inside the `autocharter` Conda environment (`C:\Users\aebur\miniconda3\envs\autocharter\python.exe`).
* Run `python 7br.py doctor`, `python 7br.py map`, and `pytest -q` (`185+` tests across `tests/test_*.py`) before running benchmarks.
* **Separate Background Batch Runs:** Never chain `7br.py benchmark` and `7br.py queue` in a single blocking command; run `7br.py queue --wave 1..4` in chunked waves (`15–21` songs/wave).
* **Milestone State Baton:** Keep `STATE.md` and `requirements-lock.txt` synchronized with the active `PIPELINE_VERSION`, `SCOREBOARD.md`, and `PLAYTEST_TRIAGE.md` tables at the close of each milestone.
