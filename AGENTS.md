# AutoCharter Workspace Rules (Google Antigravity & GitHub Jules)

## 1. Project Overview & Philosophy
AutoCharter (**7-Bit Rocker**, `v5.4.3`) is an automated Python rhythm-game charting pipeline in `C:\AutoCharter` targeting **Rock Band 3 Customs (Magma/CARV)**, **Clone Hero**, and **YARG** Format-1 Standard MIDI Files (`notes.mid` at `480` ticks per quarter note).
Our primary engineering goal is **ergonomic human playability and strict RB3/C3 authoring compliance**, never naive 1-to-1 acoustic transcription.

**Mandatory Domain & Architecture Reference:**
Always consult @[AutoCharter Playability & RB3/C3 Authoring Reference](research_report.md) before modifying beat grids, conductor tempo maps, drum filters, 5-lane fretboard mappers, keys arbitrage, vocal/harmony tubes, sustain gaps, difficulty reducers, or MIDI packaging logic.

---

## CORE ARCHITECTURAL INVARIANTS (DO NOT VIOLATE)
1. **100% Pure DSP / Zero Neural Networks for Instrument Charting:**
   * `guitar_charter.py`, `bass_charter.py`, `guitar_and_bass.py`, `tempo_and_drums.py`, `keys_and_synths.py`, and `difficulty_reducer.py` must use **100% deterministic DSP (`librosa`, `scipy`, `numpy`) and ZERO neural networks** for note transcription and 5-fret/drum mapping.
   * **Never** import, load, cache, or run `Basic Pitch` (`basic_pitch`), `ONNX` (`onnxruntime`), `CloneCharter`, `MERT`, `Beat This!`, or neural sequence-to-sequence models in instrument charting scripts.
2. **Onset & Chord Gate Authority (`auto_calibrate_onsets` + CQT `fresh_attack`):**
   * `auto_calibrate_onsets` and the CQT `fresh_attack` (`0.55 * prev_sieved_slice`, `0.74` secondary-peak threshold on Guitar) harmonic sieve are the **sole authoritative onset and chord detectors**.
   * **Never** inject external uncalibrated onsets after `auto_calibrate_onsets`, and **never** override `fresh_attack` with external pitch/chord clusters. Pure-DSP CQT hygiene (`MIDI 36..88` frequency clamping, `+12/+19/+24` harmonic overtone ghost pruning, and `vocals.wav` `300–3000 Hz` crosstalk bleed masking) may only pre-filter CQT candidates at the calibrated onset frames.
   * **Never** enable per-section `r_swing` ternary grid switching on `PART GUITAR` unless a global Track-0 tempo/drum analyzer explicitly flags the entire song as a true shuffle/triplet meter, and **never** run destructive single-stem section role arbitration that deletes upper-register melody notes.
3. **Playability Guardrails (`PART GUITAR` & `PART BASS`):**
   * **2-Note Dyad Cap (`max_chord_notes=2`):** Standard `PART GUITAR` strumming uses interval-proportional 2-note dyads (`1-2`, `1-3`, `1-4`) with unconditional `120`-tick pre-mutation neighbor chord collapse (`0` 3-note triad spam and **`0` `G+O` triads** across Guitar and Bass). `PART BASS` is strictly monophonic (`0` chords, `0` open notes, `0` MIDI `102`/`90` force strums, `0` `[ld_range_shift]` events).
   * **Authentic `PART BASS` Sub-180 Hz Pocket, Long-Drought Companion & Velvet Handoff (`v5.4.3`):**
     * **True Bass First & Short-Rest Silence:** Normal 1-to-5 bar mid-song bass rests MUST remain **100% silent** (`0` companion notes), bassless tracks (`< 20` real bass notes) produce `0` companion notes, and `piano.wav` is never pulled into `PART BASS` when `PART KEYS` is active (`recover_low_synth_bass_notes` only recovers `< 150 Hz` synth sub-bass from `other.wav` when `bass.wav` is genuinely absent/inactive and `sub_150_rms >= 2.0 * upper_mid_rms`).
     * **Long-Drought Companion & Velvet Handoff (`integrate_long_drought_bass_companion`):** When `>= 20` real bass notes exist, recover upper-neck `150–320 Hz` melodic bass (`recover_upper_neck_bass_notes`) first, then route monophonic `GRID_8TH`/`GRID_4TH` (`<= 4` notes/bar, `0` `<= 120t` pairs, `<= 35%` cap) `80–360 Hz` companion notes (`guitar.wav` + `0.55 * other.wav`) ONLY inside **`>= 4`-bar Intro droughts** or **`>= 6`-bar Mid-Song/Outro droughts**, enforcing a **`1,920`-tick (1-bar) Entry Breath**, a **`960`-tick (2-beat) Exit Breath**, and a **Register-Drop Lane Bridge** (`Y/B/O` `2..4` -> `G/R` `0..1` when real bass drops).
     * **Sub-180 Hz Fundamental Gate & Pocket Density:** Scale `250–1200 Hz` pluck envelopes relative to the `35–280 Hz` sub-bass peak (never peak-normalize `250–1200 Hz` independently to `1.0`), require `35–180 Hz` fundamental RMS `>= 0.18 * median_active_sub_rms`, and calibrate Bass `target_nps` to **`1.15..1.65` NPS** (`<= 0.85 * guitar_target_nps`).
     * **Zero Synthetic Drum/Guitar Bass Pulses & Flurry Collapse:** Never synthesize bass notes from `guitar.wav` + `drums.wav` macro-crescendos or `kick_ticks` subdivisions; suppress `+/- 35 ms` kick/guitar low-end bleed; require `>= 2` semitones sustained `>= 180 ms` with `>= 240`-tick clearance for legato bass shifts; collapse `<= 120`-tick 16th flurries unless every note has strong independently re-plucked `< 180 Hz` fundamental energy (`>= 0.55 * median_active_sub_rms`); and lock 4-measure bass pitches to fixed lanes (`0` lane changes on identical pitches).
   * **Sustain & Tap Clamps:** Clamp all unsustained gems (including `160`-tick triplets) to `[30, 120]` ticks (`0` notes in `(120, 240]` ticks), preserve pre-gap sustain eligibility (`240 / 360 / 600` ticks with post-gap `>= max(241, min_elig - req_gap)` so quarter-note sustains survive), and enforce tempo-scaled CAT sustain gaps with a **`75 ms` minimum gap floor** (`0` overlaps).
   * **4-Measure Phrase Memory Bound:** Reset guitar and bass phrase pitch/chord memory at every `SECTION_WINDOW_TICKS` (`4` measures = `7,680` ticks) boundary or `> 1.0 s` rest gap so verse-to-chorus transitions re-anchor cleanly without pinning consecutive different pitches to the same fret lane.

---

## 2. Active 5-Stage Pipeline Architecture (Root Directory)
Keep all 11 active pipeline and verification scripts in the root directory so CLI paths and cross-module imports remain intact:
1. **`autocharter.py` (Stage 1 & Master Orchestrator):** Discovers songs across `Test Songs/`, `Benchmark Songs/` (`--benchmark`), custom queues (`--input-dir` / `--chart-queue`), multi-stem folders, and album subfolders (`--album`); normalizes 44.1 kHz 16-bit stereo reference WAVs with universal `2.70s` lead-in clearance (`*_fixed.wav`); runs 6-stem Demucs separation (`drums, bass, guitar, piano, vocals, other`); runs the interactive menu; chains Stages 2–5; and updates `benchmarks/SCOREBOARD.md`, `benchmarks/PLAYTEST_SONGS.md`, and `benchmarks/SCOREBOARD_HISTORY.md`.
2. **`tempo_and_drums.py` (Stage 2 — Beat Grid, Conductor & 3-Way Pro Drums):** Extracts `cache/beat_grids/<song>_beat_grid.npz` (`beat_times`, `beat_ticks`, `global_bpm`), builds Track 0 (`build_dynamic_conductor` with `<68 BPM` auto-doubling), and compiles multiband 3-Way Pro Drums (`detect_multiband_drums` with Yellow Hi-Hat `98`, Blue Ride `99`, Green Crash `100`, Pro Tom markers `110–112`, measure-level right-hand cohesion, and snare-wire de-bleed filtering).
3. **`guitar_charter.py` (Stage 3a — Dedicated Pure-DSP `PART GUITAR` Charter & Shared 5-Lane Primitives):** Implements pure-DSP Guitar CQT hygiene (`MIDI 36..88`, harmonic overtone pruning, vocal-bleed masking), palm-mute detection, interval-proportional RB3 dyad voicing, lead/hook routing, trill detection, guitar macro-crescendo, `extract_guitar_cqt_notes`, and stateful Viterbi `build_guitar_5lane_track` (`0` imports from `bass_charter` or `guitar_and_bass`).
4. **`bass_charter.py` (Stage 3a — Dedicated Pure-DSP `PART BASS` Charter):** Implements `< 180 Hz` fundamental-gated dual-band bass envelope extraction, kick/guitar low-end de-bleed (`suppress_bass_kick_and_guitar_bleed`), strict `>= 180 ms` / `>= 2`-semitone legato shift detection, `<= 120`-tick flurry collapse (`collapse_bass_16th_flurries`), `< 150 Hz` synth-bass recovery, `extract_bass_f0_notes`, and 4-measure pocket-locked monophonic `build_bass_5lane_track` (`0` imports from `guitar_and_bass`).
5. **`guitar_and_bass.py` (Stage 3 — Cross-Stem Orchestrator & Backward-Compatible Facade):** Inspects stem activity (`.stem_analysis_cache.json`), detects ghost-piano bleed, acoustic guitar slap/thumb bleed, and AI/vocal-ducked tracks, applies `GENRE_PRESETS` (`indie_rock`, `folk_banjo`, `classic_rock`, `keys_indie`), coordinates `guitar_charter.py`, `bass_charter.py`, `tempo_and_drums.py`, and `keys_and_synths.py` into `notes.mid`, and re-exports all public symbols acyclically.
6. **`keys_and_synths.py` (Stage 3b — 5-Lane `PART KEYS` Engine):** Performs Skyline-Shell polyphonic keys/synth transcription, CQT upper-register keys arbitrage against `guitar.wav` / `other.wav`, broken-chord overlap tracking (up to 3 overlapping lanes), and 4-bar phrase lane hashing.
7. **`difficulty_reducer.py` (Active Module — RB3/CAT Reductions):** Deterministically reduces Expert charts into Hard (`84–88`), Medium (`72–76`), and Easy (`60–64`) across Guitar, Bass, Keys, and Drums while enforcing RB3/CARV chord, limb, sustain-gap, and lane-consistency rules.
8. **`package_song.py` (Stage 4 — Fills, Stage 5 Vocals Hook, `EVENTS`, `BEAT` & OGG Packaging):** Injects Drum Fill lanes (`120–124`), invokes Stage 5 Vocals & Harmonies, builds the `EVENTS` and `BEAT` (`12`/`13`) tracks, writes the final Format-1 `notes.mid`, transcodes multi-track `.ogg` stems (with full tail padding), extracts cover art (`album.png`), and writes `song.ini`.
9. **`vocals_and_harmonies.py` (Stage 5 — `PART VOCALS`, `HARM1` & `HARM2` Engine):** Gates instrumental/bleed stems, extracts `pYIN` vocal contours (`MIDI 36–83`) with subharmonic correction, aligns lyrics via Tier 1 `.lrc`, Tier 2 `.txt`/ID3 + offline `torchaudio` `MMS_FA` CTC phoneme/syllable forced alignment, Tier 3 Whisper (`--whisper`), or Tier 4 acoustic vowel-nucleus fallback, and compiles `PART VOCALS`, `HARM1`, and CQT parallel-duet `HARM2` with melismas (`+`), talkies (`#`/`^`), phrase markers (`105`), and overdrive (`116`).
10. **`fetch_lyrics.py` (Lyric Acquisition Utility):** Queries LRCLIB (`https://lrclib.net/api/`) for synced `.lrc` (Tier 1) or plain `.txt` (Tier 2) sidecar lyrics automatically during pipeline runs or standalone CLI invocation.
11. **`auditor.py` (CARV / Magma & ChartGenEval Playability Auditor):** Audits packaged `notes.mid` files across all instruments, difficulties, and vocal/harmony tracks for strict RB3/Magma/CARV compliance, transition familiarity, and density-spike limits.

* **Ignored Legacy Folder (`legacy/`):** `legacy/chart_compiler.py`, `legacy/auto_charter.py`, and `legacy/vibe_prototype.py` are archived prototypes. Do not modify or import from `legacy/` unless explicitly instructed.

---

## 3. Strict Rhythm-Game MIDI & RB3/C3 Invariants
Every code change must preserve and enforce these non-negotiable specifications from `research_report.md`:
* **Resolution & Timing:** `TICKS_PER_QUARTER = 480` (`1/8 = 240`, `1/16 = 120`, `1/32 = 60`, `1/64 = 30`). Non-sustained single gems must **never exceed `120` ticks** and never be shorter than `30` ticks.
* **Track 0 Conductor & Beat Grid:**
  * Tempo markers must stay within **`[40.0, 300.0] BPM`**.
  * Track 0 tempo events must integrate to the exact measure/beat durations in `beat_times` with **zero cumulative timing drift** (`< 1 ms` end-to-end).
  * Lead-in silence before the first detected beat must be back-extrapolated in bar-aligned beat periods (`tick % 1920 == 0` on downbeats), never inserted as a single arbitrary `0.0s` beat.
  * **First-Gem Rule:** No playable gems or vocal notes may appear before **`2.50 seconds`** into the audio.
* **Note Velocity:** Default velocity is `96`–`100` (strictly `> 40`). Never emit velocity `<= 40`. Use velocity `41–50` (e.g. `45` or `50`) on Trill (`127`), Strum (`126`), and Roll (`126`/`127`) markers when targeting both Expert and Hard.
* **5-Lane Guitar, Bass & Keys (`PART GUITAR`, `PART BASS`, `PART KEYS`):**
  * **No Overlapping Notes** on Guitar or Bass (Keys allows up to 3 overlapping notes).
  * **Stateful Path Optimization (Viterbi):** Single-note and dyad fret assignment must preserve melodic contour, keep identical pitches on the same fret, wrap ascending/descending scales cleanly in 3- or 4-note groups instead of rail-pinning at Green (`0`) or Orange (`4`), and align pickup notes to the lowest fret of the following chord.
  * **Prohibited Chords:** Never emit 4+ note chords. On `PART GUITAR` and `PART BASS`, **never emit 3-note chords that include both Green (`0`) and Orange (`4`)** (only allowed on `PART KEYS`). On Hard, no 3-note chords (Guitar/Bass) and no `Green+Orange` (`1-5`) chords. On Medium, no 3-note, `1-5` (`GO`), or `1-4` (`GB`, `RO`) chords. On Easy, **zero chords**.
  * **Tempo-Scaled Sustain Lengths & Gaps:** Enforce minimum sustain lengths (`240` ticks at `40–70 BPM`, `360` ticks at `71–160 BPM`, `600` ticks at `161–300 BPM`) and mandatory pre-onset sustain gaps (`60–240` ticks on Expert/Hard, `240–480` ticks on Medium, `480` ticks on Easy; minimum `240`-tick chord gap on Keys).
  * **Lane Consistency:** `PART KEYS` keeps all Expert-used lanes (`0–4`) across Hard, Medium, and Easy (and unused Expert colors never appear in lower difficulties), while `PART GUITAR` and `PART BASS` use 5 lanes (`0–4`) on Expert, 4-fret hand boxes (`0–3` or `1–4`) on Hard, `GRYB` (`0–3`) + 1 isolated Orange (`4`) on Medium, and `GRY` (`0–2`) on Easy.
* **Pro Drums (`PART DRUMS`):**
  * Yellow (`98`), Blue (`99`), and Green (`100`) default to Cymbals; pair with exact-tick Pro Tom markers (`110, 111, 112`) for Toms.
  * **Hard:** Remove all kicks during fills; unflip disco beats; cap 16th rolls to `< 140 BPM` with even hit counts.
  * **Medium:** **Zero 3-limb hits**; no kicks/snares between right-hand timekeeping 8th notes; no off-beat crash+kick pairs; no timekeeping 8ths at `>= 140 BPM`; max 1 kick/bar at `>= 170 BPM`.
  * **Easy:** **Zero kicks paired with any other gem** (`60` is always solo); use Kick+Snare in verses/quiet sections and 2-Hand (no kick) in choruses/loud sections.
* **Vocals & Harmonies (`PART VOCALS`, `HARM1`, `HARM2`):**
  * Playable vocal pitches must stay strictly within **`MIDI 36` (`C1`) to `MIDI 83` (`B4`)**, with zero overlapping note tubes on the same track and every note paired with a matching-tick `M_LYRIC` event (`+` for melisma continuations, trailing `#` or `^` for unpitched talkies).
  * Phrase markers (`105`) must span `>= 480` ticks (`<= 5760` ticks merged ensemble cap) with `>= 30`-tick inter-phrase gaps, fully enclosing all vocal notes; Vocal Overdrive (`116`) must match its host `105` phrase marker tick-for-tick.
* **Fills, Overdrive, `EVENTS` & `BEAT`:**
  * Drum Fills (`120–124`) must **never** overlap or touch Drum Overdrive (`116`) or Drum Solos (`103`), and must end on the exact tick where the activation crash begins.
  * Target ~1 Overdrive/Unison phrase per 40 active beats (10 bars in `4/4`); no Unisons in the final 12 bars; no Overdrive in the final 8 bars.
  * `EVENTS` must end with `[end]` after all notes/events on all tracks; `BEAT` (`12` downbeat, `13` upbeat) must end 1 beat before `[end]`.

---

## 4. Verification & Testing Workflow
* Always run Python and `pytest` inside the `autocharter` Conda environment (`C:\Users\aebur\miniconda3\envs\autocharter\python.exe -m pytest`).
* Keep official 10-song benchmark evaluations (`--benchmark --audit`, updating `benchmarks/SCOREBOARD.md`) cleanly separated from ad-hoc playtest queues (`--input-dir` / `--chart-queue --audit`, updating `benchmarks/PLAYTEST_SONGS.md`).
* When modifying charting, vocal alignment, or reduction logic, write or run deterministic unit/auditor tests in `tests/test_autocharter.py` verifying zero CARV/Magma rule violations before finalizing changes.

---

## Coordinator & Long-Running Batch Execution Rules
* **Separate Background Batch Runs (Prevent `wsasend` / Stream Timeouts):** Never chain `--benchmark` (10 songs) and `--chart-queue` (20 songs) in a single blocking command. Always execute them as separate background commands (logging stdout/stderr to a log file and monitoring/awaiting completion) so multi-minute CPU runs never trigger `wsasend` or cloud stream disconnects.
* **Smart Cache Reuse (Avoid Unnecessary `--no-cache`):** Avoid global `--no-cache` unless Stage 1/2 changed or a full clean-slate rebuild is explicitly requested (`autocharter.py` automatically tracks `compiler_modules` mtimes to recompile `notes.mid`). Always reuse cached Demucs stems (`stems_demucs/`), beat grids (`cache/beat_grids/`), encoded `.ogg` stems, and `_mms_fa_emissions.npy` during Stage 3/4/5 iteration.
* **Milestone State Baton & Handoff:** At the end of every milestone, automatically update `C:\AutoCharter\STATE.md` with the latest version baseline, test/CARV counts, module architecture, graveyard items, and `benchmarks/SCOREBOARD.md` summary table, and print a concise **10-line Coordinator Summary for Gemini**.
