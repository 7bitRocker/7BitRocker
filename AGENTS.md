# AutoCharter Workspace Rules (Google Antigravity & GitHub Jules)

## 1. Project Overview & Philosophy
AutoCharter is an automated Python rhythm-game charting pipeline in `C:\AutoCharter` targeting **Rock Band 3 Customs (Magma/CARV)**, **Clone Hero**, and **YARG** Format-1 Standard MIDI Files (`notes.mid` at `480` ticks per quarter note).
Our primary engineering goal is **ergonomic human playability and strict RB3/C3 authoring compliance**, never naive 1-to-1 acoustic transcription.

**Mandatory Domain & Architecture Reference:**
Always consult @[AutoCharter Playability & RB3/C3 Authoring Reference](research_report.md) before modifying beat grids, conductor tempo maps, drum filters, 5-lane fretboard mappers, sustain gaps, difficulty reducers, or MIDI packaging logic.

---

## 2. Active 4-Stage Pipeline Architecture (Root Directory)
Keep all 5 active pipeline scripts in the root directory so CLI paths and cross-module imports remain intact:
1. **`autocharter.py` (Stage 1 & Master Orchestrator):** Discovers songs in `Test Songs/` and `stems_demucs/htdemucs_6s/`, ensures 44.1 kHz 16-bit stereo reference WAVs (`*_fixed.wav`) and 6-stem Demucs separation (`drums, bass, guitar, piano, vocals, other`), runs the interactive menu, and chains Stages 2–4.
2. **`tempo_and_drums.py` (Stage 2 — Beat Grid, Conductor & Pro Drums):** Extracts `<song>_beat_grid.npz` (`beat_times`, `beat_ticks`, `global_bpm`), builds Track 0 (`build_dynamic_conductor`), and compiles multiband Pro Drums (`detect_multiband_drums`).
3. **`guitar_and_bass.py` (Stage 3 — Melodic Transcription & 5-Lane Compiler):** Inspects stem activity, applies `GENRE_PRESETS` (`indie_rock`, `folk_banjo`, `classic_rock`, `keys_indie`), extracts melodic/chord events, and compiles `PART GUITAR`, `PART BASS`, `PART DRUMS`, and `PART KEYS` into `notes.mid`.
4. **`difficulty_reducer.py` (Active Module — RB3/CAT Reductions):** Deterministically reduces Expert charts into Hard (`84–88`), Medium (`72–76`), and Easy (`60–64`) across Guitar, Bass, Keys, and Drums.
5. **`package_song.py` (Stage 4 — Fills, EVENTS, BEAT & OGG Packaging):** Injects Drum Fill lanes (`120–124`), builds the `EVENTS` and `BEAT` (`12`/`13`) tracks, writes the final Format-1 `notes.mid`, transcodes `.ogg` stems, and writes `song.ini`.

* **Ignored Legacy Folder (`legacy/`):** `legacy/chart_compiler.py`, `legacy/auto_charter.py`, and `legacy/vibe_prototype.py` are archived prototypes. Do not modify or import from `legacy/` unless explicitly instructed.

---

## 3. Strict Rhythm-Game MIDI & RB3/C3 Invariants
Every code change must preserve and enforce these non-negotiable specifications from `research_report.md`:
* **Resolution & Timing:** `TICKS_PER_QUARTER = 480` (`1/8 = 240`, `1/16 = 120`, `1/32 = 60`, `1/64 = 30`). Non-sustained single gems must **never exceed `120` ticks** and never be shorter than `30` ticks.
* **Track 0 Conductor & Beat Grid:**
  * Tempo markers must stay within **`[40.0, 300.0] BPM`**.
  * Track 0 tempo events must integrate to the exact measure/beat durations in `beat_times` with **zero cumulative timing drift** (`< 1 ms` end-to-end).
  * Lead-in silence before the first detected beat must be back-extrapolated in bar-aligned beat periods (`tick % 1920 == 0` on downbeats), never inserted as a single arbitrary `0.0s` beat.
  * **First-Gem Rule:** No playable gems may appear before **`2.50 seconds`** into the audio.
* **Note Velocity:** Default velocity is `96`. Never emit velocity `<= 40`. Use velocity `50` (`41–50`) on Trill (`127`), Strum (`126`), and Roll (`126`/`127`) markers when targeting both Expert and Hard.
* **5-Lane Guitar, Bass & Keys (`PART GUITAR`, `PART BASS`, `PART KEYS`):**
  * **No Overlapping Notes** on Guitar or Bass (Keys allows up to 3 overlapping notes).
  * **Stateful Path Optimization (Viterbi):** Single-note and dyad fret assignment must preserve melodic contour, keep identical pitches on the same fret, wrap ascending/descending scales cleanly in 3- or 4-note groups instead of rail-pinning at Green (`0`) or Orange (`4`), and align pickup notes to the lowest fret of the following chord.
  * **Prohibited Chords:** Never emit 4+ note chords. On `PART GUITAR` and `PART BASS`, **never emit 3-note chords that include both Green (`0`) and Orange (`4`)** (only allowed on `PART KEYS`). On Hard, no 3-note chords (Guitar/Bass) and no `Green+Orange` (`1-5`) chords. On Medium, no 3-note, `1-5` (`GO`), or `1-4` (`GB`, `RO`) chords. On Easy, **zero chords**.
  * **Tempo-Scaled Sustain Lengths & Gaps:** Enforce minimum sustain lengths (`240` ticks at `40–70 BPM`, `360` ticks at `71–160 BPM`, `600` ticks at `161–300 BPM`) and mandatory pre-onset sustain gaps (`60–240` ticks on Expert/Hard, `240–480` ticks on Medium, `480` ticks on Easy; minimum `240`-tick chord gap on Keys).
  * **Lane Consistency:** Every fret color (`0–4`) used in Expert must appear at least once in Hard, Medium, and Easy (and unused Expert colors must never appear in lower difficulties).
* **Pro Drums (`PART DRUMS`):**
  * Yellow (`98`), Blue (`99`), and Green (`100`) default to Cymbals; pair with exact-tick Pro Tom markers (`110, 111, 112`) for Toms.
  * **Hard:** Remove all kicks during fills; unflip disco beats; cap 16th rolls to `< 140 BPM` with even hit counts.
  * **Medium:** **Zero 3-limb hits**; no kicks/snares between right-hand timekeeping 8th notes; no off-beat crash+kick pairs; no timekeeping 8ths at `>= 140 BPM`; max 1 kick/bar at `>= 170 BPM`.
  * **Easy:** **Zero kicks paired with any other gem** (`60` is always solo); use Kick+Snare in verses/quiet sections and 2-Hand (no kick) in choruses/loud sections.
* **Fills, Overdrive, `EVENTS` & `BEAT`:**
  * Drum Fills (`120–124`) must **never** overlap or touch Drum Overdrive (`116`) or Drum Solos (`103`), and must end on the exact tick where the activation crash begins.
  * Target ~1 Overdrive/Unison phrase per 40 active beats (10 bars in `4/4`); no Unisons in the final 12 bars; no Overdrive in the final 8 bars.
  * `EVENTS` must end with `[end]` after all notes/events on all tracks; `BEAT` (`12` downbeat, `13` upbeat) must end 1 beat before `[end]`.

---

## 4. Verification & Testing Workflow
* Always run Python and `pytest` inside the workspace virtual environment.
* When modifying charting or reduction logic, write or run deterministic unit/auditor tests verifying zero CARV/Magma rule violations before finalizing changes.