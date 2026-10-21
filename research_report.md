# AutoCharter Architecture: Playability-First MIR & Official RB3/C3 Authoring Reference

This document serves as the primary engineering and domain reference for `C:\AutoCharter`. It synthesizes two foundational pillars:
1. **Part I: Deep Research Report on Modern MIR, Neural Auto-Charting, and Combinatorial Solvers** (moving beyond brittle `librosa` heuristics to ergonomic, playable charts).
2. **Part II: Official Rock Band 3 / C3 / CAT / YARG Authoring Specifications** (distilled from Michael Lane's *Rock Band 3 Customs Book v1.0.07*, Harmonix RBN 2.0 documentation, CARV/Joule validation rules, and YARG standards).

---

# PART I: BEYOND DEMUCS & LIBROSA — PLAYABILITY-FIRST CHARTING ARCHITECTURE

## 1. Why Naive Signal Processing (`librosa`) Fails Playability
Traditional audio-to-chart scripts rely on `Demucs`/`UVR5` stem separation followed by `librosa` signal processing (`beat_track`, `onset_detect`, `pyin`, `cqt`). While mathematically sound for acoustic analysis, this pipeline fails rhythm-game playability for four reasons:
1. **Unanchored Beat Phase & Tempo Drift:** `librosa.beat.beat_track` uses a static transition prior and lacks downbeat/barline awareness. Prepending `0.0s` as a beat or smoothing measure tempos independently of note interpolation causes cumulative timing drift across a 4-minute track.
2. **Stem Bleed & Hallucinated Transients:** Separated stems (`htdemucs_6s`) suffer from kick-drum bleed into `bass.wav`, vocal/guitar crosstalk, and phase artifacts. Spectral flux peak-pickers (`onset_detect`) blindly chart bleed during quiet verses.
3. **Stateless / Greedy Pitch-to-Fret Mapping:** Mapping 24+ guitar frets onto 5 colored buttons (`Green=0` to `Orange=4`) using local section quantiles or greedy backward clamping causes **rail pinning** (pinning ascending scales onto Orange `4 -> 4 -> 4`, which falsely triggers same-lane forced strums) and **narrow-range stretching** (stretching a 2-semitone pedal riff across all 5 lanes).
4. **Absence of Biomechanical & Game-Engine Constraints:** Playable charts require lookahead path planning (pickup notes leading into chord roots), strict sustain-gap enforcement, limb-independence limits on drums, and Magma/CARV-compliant MIDI invariants.

---

## 2. End-to-End Neural Auto-Charting Ecosystems

### 2.1 `STRUM` (Spectral Transcription & Rhythm Understanding Model) & `OCTAVE Studio`
* **Architecture:** Hybrid neural-heuristic system trained on ~5,000 human-authored Clone Hero and YARG charts across 8 instruments and 4 difficulties.
* **Sub-Models:**
  * **Drums (`TwoStageDrumsCRNN` V14 + 6-Model `OnsetClassifier` Ensemble):** Detects percussion onsets on 128-bin Mel spectrograms ($93.9\%$ F1) and classifies hits across 8 lanes using an ensemble of Mel + CQT classifiers (`V2, V4, V6, V12c, V15, V16`), followed by a Tom-Refinement CNN and 5 deterministic playability rules (e.g., crash/ride co-stack veto, kick-suppresses-floor-tom bleed filter).
  * **Guitar/Bass (`OnsetCRNN` V2 + `PitchToFretMapper` V4 + `SectionRouter`):** Uses neural onset detection on isolated stems, a dynamic `SectionRouter` to raise peak-picking thresholds during quiet verses (preventing bleed clutter) and lower them during solos, and a learned `PitchToFretMapper`.
* **Limitation for AutoCharter:** By default, STRUM falls back to `librosa.pyin` unless optional neural flags are enabled, and black-box neural fret prediction can still violate strict RB3/Magma chord and sustain rules without a deterministic post-compiler.

### 2.2 Sequence-to-Sequence & Transformer Chart Generators
* **`Fretformer` / `Autochart`:** Maps audio features directly into idiomatic 5-fret highway patterns across all difficulties without an intermediate MIDI step.
* **`CloneCharter` (`AutoCharterModel`):** Encoder-decoder Transformer on Hugging Face framing 5-fret charting as sequence-to-sequence translation conditioned on prior hand positions.
* **`AutoChartDTX` / `PulseChart` / `Ataraxia`:** Specialized drum (`DTXMania`) and 4-key/5-key (`StepMania`, `osu!mania`, `Clone Hero`) neural/browser chart generators.

---

## 3. Modern Neural MIR Replacements for `librosa`

### 3.1 Beat, Downbeat, Tatum & Structural Segmentation (Stage 2 Upgrades)
* **`Beat This!` (CPJKU):** Alternating frequency-wise and time-wise Transformer beat/downbeat tracker trained across 16 datasets. Eliminates rigid Dynamic Bayesian Network (DBN) post-processing, allowing it to track live rock/indie tempo fluctuations, rubato, and odd meters (`3/4`, `6/8`, `7/8`, `12/8`) while identifying true **downbeats** (Beat 1 of each measure).
* **`Explore This!`:** Extends `Beat This!` with a 12-candidate mixture-of-experts head to predict a learned **tatum grid** (8th/16th subdivisions) for sub-beat quantization.
* **`All-In-One` (`all-in-one-infer` / `harmonix-all`):** Built on `HTDemucs` 4-stem spectrograms and dilated neighborhood attention (`NATTEN`). Jointly predicts BPM, beats, downbeats, metrical bar positions, and **functional section labels** (`intro`, `verse`, `chorus`, `bridge`, `outro`, `inst`, `silence`)—directly powering RB3 `[prc_*]` EVENTS markers and section-aware bleed gating.
* **`SongFormer` & `BeatNet`:** Transformer Music Structure Analysis (`SongFormer`) and causal CRNN particle-filtering beat tracker (`BeatNet`).

### 3.2 Polyphonic Pitch, Chord & Drum Transcription (Stage 2 & 3 Upgrades)
* **Spotify `Basic Pitch`:** Ultra-lightweight (<17k params) Harmonic Constant-Q Transform (HCQT) CNN that jointly predicts polyphonic note onsets, multipitch sustain frames, and continuous string pitch bends. Ideal for replacing raw `librosa` CQT peak picking on guitar, bass, and keys stems.
* **`Omnizart` (`chord`, `vocal`, `drum`):** Chord Transformer (`omnizart chord`) segments 25 macro chord classes every $230\text{ ms}$ to anchor rhythm-guitar chord voicings; `omnizart vocal` segments continuous vocal contours into discrete MIDI note tubes.
* **Neural Drum Transcribers (`OaF-Drums`, `ADTLib`, `DrumTranscriptor`):** Google Magenta's `Onsets and Frames for Drums` (`OaF-Drums`) jointly predicts 7 drum classes and **per-hit velocity**, allowing automatic suppression of ghost notes ($v \le 40$) that aren't audible in the full mix. `ADTLib` (`SA-BRNN`) and `DrumTranscriptor` (`DT-Ensemble`) provide high-precision Kick, Snare, and Hi-Hat onset extraction.

---

## 4. Combinatorial Solvers & Playability Auditing

### 4.1 Stateful Viterbi Fretboard Decoder (Stage 3 Core Solver)
Instead of mapping vertical pitch slices via local 4-bar quantiles and greedy backward clamping, pitch-to-5-lane assignment is formulated as a **Viterbi Dynamic Programming shortest-path problem** over state space $s_t \in \{0, 1, 2, 3, 4\}$ (`Green` through `Orange`) for single notes and valid chord shapes $c_t$ for dyads/triads:
$$\min_{s_1, \dots, s_T} \sum_{t=1}^{T} E_{\text{unary}}(s_t \mid p_t, q_{\text{sec}}) + \sum_{t=2}^{T} E_{\text{trans}}(s_{t-1}, s_t \mid \Delta p_t, \Delta \tau_t)$$
* **Unary Anchor Cost ($E_{\text{unary}}$):** Softly anchors pitch $p_t$ to its global/section pitch rank without stretching narrow-span riffs ($\le 4$ semitones) across all 5 lanes.
* **Ergonomic Velocity Cost:** Penalizes physical hand displacement inversely proportional to inter-onset time $\Delta \tau_t = \max(\tau_t - \tau_{t-1}, 60\text{ ticks})$:
  $$E_{\text{ergo}} = \lambda_{\text{jump}} \frac{(s_t - s_{t-1})^2}{\Delta \tau_t}$$
* **Melodic Contour & Clean Scale Wrapping:**
  * If $\Delta p_t = 0$ (repeated pitch): $s_t = s_{t-1}$ with zero cost ($E_{\text{trans}} = 0$). **Never** change lanes on identical pitches or pin different pitches to the same lane during a fast run.
  * If $\Delta p_t > 0$ (ascending pitch): require $s_t > s_{t-1}$ (zero contour penalty). If $s_{t-1} = 4$ (Orange ceiling), permit a **clean melodic wrap** to $s_t \in \{1, 2\}$ (producing 3-note or 4-note scale groups like `1-2-3-4 -> 1-2-3-4` or `2-3-4 -> 1-2-3`) at a low wrap cost, while heavily penalizing rail-pinning ($4 \to 4$), which would falsely trigger a forced strum (`102`) and break HOPO chains.
  * If $\Delta p_t < 0$ (descending pitch): require $s_t < s_{t-1}$, or wrap cleanly from $s_{t-1} = 0$ (Green floor) up to $s_t \in \{2, 3\}$.
* **Bidirectional Chord Pickup Alignment:** Because Viterbi optimizes globally across the phrase, an 8th/16th pickup note preceding a chord naturally aligns to the **lowest fret of the destination chord** (matching official Harmonix authoring rules).

### 4.2 Closed-Loop Playability Auditing (`ChartGenEval` & `CARV` / `Joule`)
* **`ChartGenEval` Metrics:** Audits generated charts without ground-truth references using Multi-Grid Phase Offset, Timing Clean Rate, 99th-Percentile Tail Timing Error (`timing-error p99`), Transition Familiarity, 4-Gram Typicality, and Density-Spike Limits.
* **Symbolic Compilers (`Convert Hero`, `gtrsnipe`, `Onyx`, `CAT`, `CARV`, `Joule`):** Enforce hard Magma and RBN 2.0 constraints prior to packaging.

---

# PART II: OFFICIAL ROCK BAND 3 / C3 / CAT / YARG AUTHORING SPECIFICATIONS
*(Extracted from Michael Lane's **Rock Band 3 Customs Book v1.0.07** / RBN 2.0 / C3 Docs)*

## 1. Global MIDI, Audio & Tempo Map Invariants (Chapters 5, 6, 7, 8, 22)

### 1.1 Standard MIDI & Grid Resolution
* **Time Division:** Strictly **`480` ticks per quarter note** (Magma throws `Time division must be 480 ticks per quarter` otherwise).
  * Whole note ($4\text{ beats}$ in $4/4$): `1920` ticks
  * Half note ($2\text{ beats}$): `960` ticks
  * Quarter note ($1\text{ beat}$): `480` ticks
  * Eighth note ($1/8$): `240` ticks (`1/8` triplet = `160` ticks)
  * Sixteenth note ($1/16$): `120` ticks (`1/16` triplet = `80` ticks)
  * Thirty-second note ($1/32$): `60` ticks (`1/32` triplet = `40` ticks)
  * Sixty-fourth note ($1/64$): `30` ticks
* **Minimum / Maximum Single-Gem Size:**
  * Non-sustained single gems must **never exceed a 16th note (`120` ticks)**. (Magma throws `Gem at [xx:xx:xx] has a duration of 160 ticks; max is 120` if an un-sustained 8th-note triplet or longer is left at grid length).
  * No note may be shorter than a **1/64th note (`30` ticks)**.
* **Note Velocity Rules:**
  * Default note velocity in RB3 MIDI tracks is **`96`**.
  * **Never use a note velocity of `40` or lower** (`v <= 40`), or Magma will throw a note-spacing compile error.
  * **Velocity `41–50` (typically `50`):** Used on Trill Markers (`127`), Strum/Tremolo Markers (`126`), and Drum Roll Markers (`126`/`127`) so the free-form lane activates on **both Expert and Hard** difficulties. Velocity `96` restricts the marker to **Expert only**.

### 1.2 Tempo Map & Count-In Rules
* **BPM Bounds:** Every tempo marker in Track 0 (`CONDUCTOR`) must stay strictly within **`40.0 BPM` to `300.0 BPM`**. Anything outside `[40, 300]` fails Magma compilation.
* **First-Gem 2.50-Second Rule:** **No playable gems may appear earlier than `2.50 seconds` into the song** (`Gems cannot appear before 2.50 seconds into the song`, required for the 3-second in-game gamertag display).
* **Count-In Measure Standards:**
  * Standard tempo ($\le 160\text{ BPM}$): **2-measure count-in** (song starts at Measure `3.1.00`).
  * Fast tempo ($> 160\text{ BPM}$): **3-measure count-in**.
  * Very fast tempo ($> 210\text{ BPM}$): **4-measure count-in**.
  * The count-in measures (`1.1`, `2.1`) **must match the BPM of the first song measure (`3.1`)**.
* **Time Signature Rules:**
  * Time signature changes **must only occur at the start of a measure** (barline boundary). Mid-measure time signature changes corrupt the MIDI grid.
  * **Prohibited Short Time Signatures:** Never author `1/4` or `3/8` measures in the final MIDI, because every measure requires at least one **Downbeat (`12`)** and one **Upbeat (`13`)** in the `BEAT` track. Merge short measures (e.g., `2/4 + 3/8 -> 7/8`).
* **Transient Attack Alignment ("Tab to Transient" Rule):**
  * Tempo markers must align to the **onset attack** of the drum transient (where the beater/stick strikes the head), **not** the loudest waveform peak (which lags $+8\text{ ms}$ to $+16\text{ ms}$ behind the attack).
  * Sync tolerance between drum transients and the MIDI grid must be **$< 20\text{ ms}$** ($30\text{ ms}+$ is noticeably out of sync).

### 1.3 Stem Separation & Full-Mix Audibility Rules
* **Audio Specs:** Song and stem WAVs must be `44100 Hz`, `16-bit` or `24-bit` stereo/mono; Dryvox WAVs for Magma lip-sync must be `16000 Hz`, `16-bit` mono; loudness target is `-6.4 dBFS` average (W1 Limiter ceiling `-0.0 dB`, threshold `-3.7` to `-8.9 dB`).
* **Full-Mix Audibility Gate ("Author to the Full Mix"):**
  * Separated stems (`htdemucs_6s`, `UVR5`) expose ghost notes, quiet off-beat 8th-note hi-hats, and kick-into-bass bleed that are masked in the master mix.
  * **Never chart hits or bass notes from an isolated stem that cannot be heard in the full band mix.**

---

## 2. Drum Authoring Specifications (`PART DRUMS` & `PART DRUMS_2X` — Chapter 11)

### 2.1 MIDI Note Mapping & Pro Drums Architecture
| Element | MIDI Note(s) | Description / Behavior |
| :--- | :--- | :--- |
| **Expert Gems** | `96` (Kick/Orange), `97` (Red/Snare), `98` (Yellow), `99` (Blue), `100` (Green) | Yellow (`98`), Blue (`99`), and Green (`100`) **default to Pro Cymbals** (Hi-Hat, Ride, Crash). |
| **Hard Gems** | `84` (Kick), `85` (Red), `86` (Yellow), `87` (Blue), `88` (Green) | Single-pedal kick only (even in `PART DRUMS_2X`). |
| **Medium Gems** | `72` (Kick), `73` (Red), `74` (Yellow), `75` (Blue), `76` (Green) | Skeleton groove; no 3-limb hits; no kicks in fills. |
| **Easy Gems** | `60` (Kick), `61` (Red), `62` (Yellow), `63` (Blue), `64` (Green) | 2-limb maximum; **never pair Kick (`60`) with any hand gem**. |
| **Pro Tom Markers** | `110` (Yellow Tom), `111` (Blue Tom), `112` (Green Tom) | Must be placed at the exact tick/duration of `Y/B/G` gems across all difficulties to render as Toms instead of Cymbals. |
| **Solo Marker** | `103` (G6) | Marks Drum Solo start/end. **Never place Drum Fills inside a Drum Solo.** |
| **Overdrive Marker** | `116` (G#7) | White energy phrase. **Never overlap or touch a Drum Fill.** |
| **Drum Fill Lanes** | `120, 121, 122, 123, 124` (C8–E8) | All 5 notes must be authored together. Ends **exactly where the Overdrive activation crash starts** (do not overlap the activation note). |
| **Standard Roll (1-Lane)** | `126` (F#8) | Single-pad roll lane (`v=96` Expert only; `v=41–50` Expert+Hard). |
| **Special Roll (2-Lane)** | `127` (G8) | Two-pad roll/cymbal swell lane (`v=96` Expert only; `v=41–50` Expert+Hard). |
| **Drum Animations** | `24–25` (Kick/Hi-Hat Pedal), `26–29` (Snare L/R), `30–31` (Hi-Hat L/R), `34–41, 44–45` (Crashes), `42–43` (Ride), `46–51` (Toms 1–3 L/R) | Character kit animations. Note `33` (Left-hand percussion) is broken in RB3—always use `32` (Right-hand percussion). |

### 2.2 Expert Drum Playability & Sticking Rules
1. **Sticking & Anti-Crossover Rule:** Assume a right-handed drummer (`L` = Left hand, `R` = Right hand). Avoid forcing the player to cross hands (e.g., after a `Yellow -> Blue -> Green` tom fill, put the following crash on **Green**, not Blue). When wrapping a 6-tom descending fill across the 3 RB toms (`Y, B, G`), start the second wrap with the left hand so hands do not cross.
2. **Note Consistency vs. Context Contrast:** If a section rides on the Blue Ride cymbal (`99`) and transitions into a rack tom fill that would normally also be Blue (`99`), move the tom fill to **Yellow (`98` + `110`)** so the fill feels distinct from the ride pattern.
3. **Flams:** Chart snare flams as simultaneous **Red + Yellow (`97 + 98`)** with a **Yellow Pro Tom marker (`110`)**. Chart tom flams as simultaneous **Yellow + Blue (`98 + 99`)** or **Blue + Green (`99 + 100`)** tom gems.
4. **Disco Beats ("16 Beat") & Disco Flip:**
   * When the drummer plays alternating 16th-note hi-hats (`RLRL`) with the right hand hitting the snare on beats 2 and 4, playing hi-hat on Yellow and snare on Red forces a hand crossover on a stock RB kit.
   * **Disco Flip Solution:** Flip Expert basic gems so **Hi-Hat is on Red (`97`)** and **Snare is on Yellow (`98`)**, wrapped in text events `[mix 3 drums0d]` (start) and `[mix 3 drums0]` (end). Pro Drums automatically un-flips them in-game and adjusts note scoring weights (`Kick=3`, `Snare=2`, `Cymbals/Toms=1`).
   * **Hard Difficulty Unflip:** On Hard, **unflip** disco beats back to standard Red Snare + Yellow 8th-note Hi-Hats ("8 Beat").
5. **Hi-Hat & Crash Nuances:**
   * Chart strongly accented Open Hi-Hats on **Blue (`99`)** only if there are no competing Blue toms/rides in that section.
   * Chart **Double Crashes** as simultaneous **Yellow + Green (`98 + 100`)** cymbals.
   * **Left-Foot Hi-Hat Pedal:** Do **not** chart left-foot hi-hat pedal splashes as playable gems unless the drummer is keeping time *exclusively* with the left foot and playing nothing else.
6. **Single-Pedal vs. Double-Bass (`PART DRUMS` vs. `PART DRUMS_2X`):**
   * The stock RB pedal lacks dual-spring rebound; continuous 16th-note single-pedal kicks cause rapid foot fatigue.
   * In `PART DRUMS` (1x), thin 2x 16th-note kick runs to 8th notes or 3-note groups (`CAT Reduce 2x bass pedal`). Keep Hard, Medium, and Easy identical (1x pedal) across both tracks.

### 2.3 Drum Difficulty Reduction Rules (Hard, Medium, Easy)
* **Hard (`84–88`):**
  * Full limb independence (kicks/snares can fall between right-hand 8th-note hi-hats up to `170 BPM`).
  * Allow short 1–2 beat 16th-note rolls (`RLRL`) only when tempo is **`< 140 BPM`**, and force an **even number of hits** starting on an 8th/quarter grid line.
  * **Remove all kicks (`84`) during drum fills.**
  * Reduce kick count to roughly halfway between Expert and Medium (~75% of Expert); remove kicks paired with off-beat crashes; put all crashes on Green; unflip disco beats to 8th-note rock beats; convert 2-hand snare flams to single-hand Red snares if followed immediately by a crash.
* **Medium (`72–76`):**
  * **No 3-Limb Hits Allowed:** Never place Kick + Snare + Cymbal/Tom on the same tick (remove the Kick on snare+crash hits).
  * **Limited Limb Independence:** Do **not** place kicks or snares *between* right-hand timekeeping 8th notes (kicks and snares must land *on* the right-hand grid or in gaps).
  * **Tempo Caps:** No right-hand timekeeping 8th notes at **`>= 140 BPM`** (reduce to quarter notes). At **`>= 100–110 BPM`**, keep kicks on quarter notes only. At **`>= 170 BPM`**, cap kicks to **at most 1 kick per measure**.
  * Pair **downbeat crashes** with a kick, but **never pair syncopated/off-beat crashes with a kick**.
  * Reduce all 16th-note fills to 8th notes (playable with one hand); remove all kicks from fills; at fast tempos, remove the gem immediately following a crash so the player can reset their hand.
* **Easy (`60–64`):**
  * **Strict 2-Limb Cap & Zero Kick-Pairing Rule:** **Never pair a Kick (`60`) with any other gem on the same tick** (no kicks under crashes, snares, or hi-hats).
  * **Section-Based Groove Selection:**
    * **Quiet sections / Verses:** Chart as a **Kick + Snare (`60` and `61`)** beat (no cymbals).
    * **Loud sections / Choruses:** Chart as a **2-Hand (`61` Snare + `62/64` Cymbal)** beat (zero kicks).
  * At **`>= 170 BPM`**, maximum 1 kick per measure.

---

## 3. 5-Lane Guitar, Bass & Keys Authoring Specifications (Chapters 12, 13, 15)

### 3.1 MIDI Note Mapping (`PART GUITAR`, `PART BASS`, `PART KEYS`)
* **Expert (`96–100`), Hard (`84–88`), Medium (`72–76`), Easy (`60–64`):** `Green` (`+0`), `Red` (`+1`), `Yellow` (`+2`), `Blue` (`+3`), `Orange` (`+4`).
* **Force HOPO On (`101` Expert / `89` Hard):** Forces Hammer-On/Pull-Off on notes/chords slower than the automatic 16th-note (`170 ticks` / `120 ticks`) threshold. Must match the exact tick and duration of the gem. (Note: Hard forced HOPOs are supported on Guitar/Bass, **not** on Keys).
* **Force Strum / HOPO Off (`102` Expert / `90` Hard):** Forces a strummed gem inside a fast run. **Consecutive notes of the same color are NEVER automatic HOPOs.**
* **Solo Marker (`103`):** Marks Guitar/Bass/Keys solo sections. If a solo is at the end of the song or right before a BRE, end the solo marker slightly early so the solo bonus popup does not get cut off.
* **Overdrive (`116`), BRE (`120–124`), Strum/Tremolo Lane (`126`, Guitar/Bass only), Trill Lane (`127`, Guitar/Bass/Keys).**
* **Left-Hand Fretboard Animations (`PART GUITAR` / `PART BASS`):** MIDI notes `40` (E1, Fret 1/Lowest) to `59` (B2, Fret 12+/Highest) set character left-hand neck position.

### 3.2 Sustain Duration & Sustain Gap Rules (CAT / RBN 2.0 Standard)
* **No Overlapping Notes on Guitar/Bass:** Single notes and chords on `PART GUITAR` and `PART BASS` must **never overlap** (`5-Lane Keys` allows up to 3 overlapping notes for broken chords).
* **Minimum Sustain Length by Tempo:**
  * **`40 – 70 BPM`:** Minimum sustain length = `1/8` note (`240` ticks).
  * **`71 – 160 BPM`:** Minimum sustain length = `3/16` note (`360` ticks). (Below `100 BPM`, `> 240` ticks is acceptable; above `100 BPM`, notes must be `> 360` ticks to sustain).
  * **`161 – 300 BPM`:** Minimum sustain length = `5/16` note (`600` ticks).
  * Any note shorter than the minimum sustain threshold must be truncated to a crisp non-sustained gem ($\le 120$ ticks, e.g., `20–60` ticks).
* **Mandatory Sustain Tail Gap (Before Next Note Onset):**

| Tempo Range | Expert Sustain Gap | Hard Sustain Gap | Medium Sustain Gap | Easy Sustain Gap |
| :--- | :--- | :--- | :--- | :--- |
| **`40 – 70 BPM`** | `1/32` note (`60` ticks) | `1/16` note (`120` ticks) | `1/8` note (`240` ticks) | `1/4` note (`480` ticks) |
| **`71 – 160 BPM`** | `1/16` note (`120` ticks) | `1/16` note (`120` ticks) | `1/8` – `1/4` (`240–480` ticks) | `1/4` note (`480` ticks) |
| **`161 – 300 BPM`** | `1/8` note (`240` ticks) | `1/8` note (`240` ticks) | `3/16` – `1/4` (`360–480` ticks) | `1/4` note (`480` ticks) |

* **5-Lane Keys Chord Gap Rule:** Because RB3 Keys has no sustain pedal, leave at least an **8th-note gap (`240` ticks)** between sustained chords on `PART KEYS` so the stem does not mute during chord transitions, and **never sustain quarter-note chords on Keys**.

### 3.3 Chord Voicing & Difficulty Rules
* **5 Basic Chord Types & Their Musical Feel:**
  * **`1-2` Chords (`GR, RY, YB, BO`):** Dyads (thirds/fourths), small chords, and stepping stones for conveying motion in fast chord progressions.
  * **`1-3` Chords (`GY, RB, YO`):** Standard power chords and full bar chords (the workhorse chords of Rock Band).
  * **`1-4` Chords (`GB, RO`):** Open octaves, suspended (`sus2`/`sus4`) chords, and wide power-chord intervals anchored over a pedal root.
  * **`1-5` Chords (`GO` — Green + Orange):** Wide octaves. **Strictly Expert-only**; use sparingly.
  * **3-Note Chords (Triads):** Used for big, resonant, augmented, diminished, or 7th chords.
    * **CRITICAL GUITAR/BASS PROHIBITION:** **3-note chords containing BOTH Green and Orange (`G+R+O`, `G+Y+O`, `G+B+O`) are STRICTLY FORBIDDEN on `PART GUITAR` and `PART BASS` across all difficulties** (CARV error). They are **only** permitted on `PART KEYS`. Valid Guitar/Bass 3-note chords are strictly `GRY`, `RYB`, `YBO`, `GRB`, `GYB`, `RBO`, `RYO`.
* **Chord Rules by Difficulty:**
  * **Expert:** Up to 3-note chords (no `G+X+O` on Guitar/Bass); `1-5` (`GO`) allowed sparingly; palm-muted chords and percussive strums must be charted as **single notes on the lowest note of the chord**.
  * **Hard:** **No 3-note chords** on Guitar/Bass (reduce to `1-4` or `1-3` dyads; 3-note chords are allowed on Hard Keys). **No Green+Orange (`1-5`) chords** (reduce to `1-4` or `1-2`). Reduce chord-to-chord HOPOs to single-note-to-chord HOPOs. Reduce 8th-note pickup chords before a chord change to single notes.
  * **Medium:** **No 3-note chords**, **no `1-5` (`GO`) chords**, and **no `1-4` (`GB` or `RO`) chords** (CARV error). Allowed Medium chords are strictly 2-note `1-2` (`GR, RY, YB, BO`) and `1-3` (`GY, RB, YO`). Avoid fast chord changes.
  * **Easy:** **Zero chords allowed** on Easy across Guitar, Bass, and Keys (reduce all chords to single root notes).

### 3.4 Melodic Wrapping, Pickup Notes, Bends & Trills
1. **Preserve Motion Over Strict Pitch Consistency:** Keep repeating notes/chords on the same gem color when possible, **but always prioritize melodic motion** (ascending pitch $\to$ higher fret; descending pitch $\to$ lower fret) even if it breaks absolute pitch-to-color consistency.
2. **Wrapping Long Scales:** When a melody has more than 5 notes, wrap into clean 3-note (`O-B-Y -> B-Y-R -> Y-R-G`) or 4-note (`O-B-Y-R -> B-Y-R-G`) groups. Whenever 16th notes are thinned to 8th notes (Hard) or quarter notes (Medium), **re-wrap the remaining notes** so the reduced pattern still moves linearly in the direction of the melody.
3. **Pickup Notes Between Chords:** Chart 8th/16th pickup strums between chords as a **single note on the lowest fret of the destination chord** (not on Hard).
4. **Pitch Bends & Grace Notes:** Chart melodic pitch bends and keyboard grace notes by placing a **16th note (`120` ticks) one gem lower** at the start of the target sustained gem (automatically creates a 16th-note HOPO into the sustain).
5. **Trill (`127`) & Strum/Tremolo (`126`) Free-Form Lanes:**
   * Players must alternate/strum at $\le 160\text{ ms}$ per hit ($\ge 93\text{ BPM}$ for 16th notes) to keep the free-form lane active.
   * **Trill Marker (`127`):** Must start on the first note of the trill and extend **just past the start of the final note** (`+1` to `+5` ticks into the final note). Never use 3-note trills (breaks the engine).
   * **Strum/Tremolo Marker (`126`):** Must **not** cover the final note of the tremolo.

### 3.5 Lane Consistency, Medium Orange Gems & YARG Range Shifts
* **Lane Consistency Rule:** Every gem color used in Expert (`G, R, Y, B, O`) **must appear at least once** in Hard, Medium, and Easy. Conversely, any gem color *absent* in Expert must never appear in lower difficulties.
* **Gem Focus by Difficulty:**
  * **Guitar & Bass:** Expert/Hard = 5 frets (`GRYBO`); Medium = 4 frets at a time (`GRYB` default, shifting to `RYBO` for high sections/Orange gems); Easy = 3 frets at a time (`GRY` default, shifting to `YBO` or `RYB`).
  * **5-Lane Keys:** Uses all 5 lanes (`GRYBO`) across all difficulties (no hand-shift restriction).
* **Medium Orange Gem Priority List:** Add Orange gems to Medium intentionally where the player has at least a **quarter-note (`480` ticks) rest** to shift their hand: (1) unique guitar/bass slide, solo peak, or outro hit, (2) a low-repetition high riff shifted onto `RYBO`, (3) a variation in a repeating riff.
* **YARG Range Shift Text Events (Optional):**
  * Placed in `PART GUITAR` / `PART BASS` for Easy (`diff=0`) and Medium (`diff=1`) only:
    * `[ld_range_shift 0 1]` (Easy `GRY`), `[ld_range_shift 0 3]` (Easy `YBO`)
    * `[ld_range_shift 1 1]` (Medium `GRYB`), `[ld_range_shift 1 2]` (Medium `RYBO`)
  * Always place initial range shifts at `1.1.00`. Leave a 1-measure gap on Easy and a half-measure gap on Medium before a range shift, and never place an Overdrive phrase inside a range-shift gap.

### 3.6 Hard, Medium & Easy Step-Down Density Rules (5-Lane)
* **Hard:** Remove 16th/32nd-note strumming and subtle variations; **at `>= 160 BPM`, thin continuous 8th notes** by removing every 4th 8th note per half-measure or the last 8th note of each measure (unless the 8th notes carry melodic motion); reduce 16th-note triplets by removing either the 2nd or 3rd note of each triplet; eliminate fast `Green <-> Orange` jumps (`>= 180 BPM`). **Never extend remaining notes to fill the space of removed notes.**
* **Medium:** Remove remaining 8th notes to focus on strong quarter-note beats (keep syncopated off-beats only if essential to the groove, leaving space around them); reduce triplets to only the **downbeat of each triplet**; avoid quick jumps (`Green -> Blue/Orange`, `Red -> Orange`).
* **Easy:** Remove quarter notes to leave **half-note (`960` ticks) spacing** between gems; zero chords.

---

## 4. Pro Keys & Vocals Specifications (Chapters 14, 16, 18)

### 4.1 Pro Keys (`PART REAL_KEYS_X / _H / _M / _E`)
* **Pitch Range:** 2-octave playable range from **MIDI `48` (`C2`) to `72` (`C4`)** (note: C3 Template labels `48–72` as `C2–C4`).
* **6 White-Key Lane Shifts:** Pro Keys displays 10 white keys at a time. Every Pro Keys track (`X, H, M, E`) **must have a starting lane-shift note at `1.1.00`** before any playable notes:
  * MIDI `0` (`C2–E3` Primary), `2` (`D2–F3`), `4` (`E2–G3`), `5` (`F2–A3` Primary), `7` (`G2–B3`), `9` (`A2–C4` Primary).
  * Place subsequent lane shifts on `X` and `H` **1 measure (`1920` ticks) before** the first note of the new range. **No lane shifts allowed on Medium or Easy** (fold all notes into the single starting 10-white-key range).
* **Chord & Interval Jump Limits:**
  * **Expert:** Up to 4-note chords within 1 octave (`12` semitones); up to 4 overlapping notes.
  * **Hard:** 2–3 note chords within 7 white keys (`11` semitones); max interval jump = 7 white keys (`11` semitones).
  * **Medium:** Max 2-note chords within 6 white keys (`9` semitones); quarter-note spacing; max jump = `9` semitones.
  * **Easy:** Single notes only; half-note spacing; max jump = 5 white keys (`7` semitones).
* **Overdrive Sync Rule:** Overdrive (`116`) and Unison phrases in `PART REAL_KEYS_X` and `PART KEYS` **must be 100% identical**.

### 4.2 Vocals & Harmonies (`PART VOCALS`, `HARM1`, `HARM2`, `HARM3`)
* **Pitch Range & Grid:** MIDI notes **`36` (`C1`) to `84` (`C5`)** (avoid `84`/`C5` for RB Blitz compatibility). Quantize to a **`1/64` grid (`30` ticks)** (`1/128` or `15` ticks below `90 BPM`).
* **Vowel Duration Rule:** Chart only the **sung vowel sound** of each syllable—do not include leading or trailing consonants (except the very end of long leading sibilants like `"Sh"`/`"S"` so the note doesn't feel late).
* **Note Spacing & Slides (`+`):**
  * **Never allow two vocal note tubes to touch with zero gap.** Always leave at least a `1/64` (`30` ticks) or `1/32` (`60` ticks) gap.
  * When a single syllable changes pitch (slide/melisma), split it into multiple note tubes separated by a small gap and assign a **`+` lyric event** to the continuation notes.
  * **RB3 Pitched-to-Talky Combo Bug:** If a phrase ends with a pitched note and the next phrase starts with a non-pitched talky (`#` or `^`), leave at least a **16th-note (`120` ticks) gap** between the phrases.
* **Phrase Markers (`105` / `A6`) & Vocal Overdrive (`116` / `G#7`):**
  * Phrase markers (`105`) group 1 breath of lyrics (~2 measures), minimum length = **1 quarter note (`480` ticks)**, starting/ending on quarter or 8th-note beats with a small `15–30` tick buffer around the note tubes.
  * Leave **`> 0.6 seconds`** between phrase markers where Overdrive deployment is needed.
  * Place **1 Vocal Overdrive phrase (`116`) roughly every 5 vocal phrases**, matching `PART VOCALS` and `HARM1` identically. Vocals are **never** part of instrument Unison phrases.
  * **Harmonies:** `HARM1` phrase markers must extend to cover all notes in `HARM1`, `HARM2`, and `HARM3`. `HARM2` phrase markers cover `HARM2` and `HARM3`. `HARM3` has **no** phrase markers.

---

## 5. Drum Fills, Overdrive, Unisons, BRE & Track Packaging (Chapters 17, 19, 21, 22)

### 5.1 Drum Fills (`120–124`) vs. Overdrive (`116`) & Unisons
1. **Drum Fill Placement:** Typically 1 measure long placed every **4 measures** (or 2-bar fills every 8 bars in fast songs; half-bar fills every 2 bars below `80 BPM`), aligned to musical transitions.
2. **Strict Non-Overlap Rules (CARV & Magma):**
   * **Never place Drum Fills inside a Drum Solo (`103`).**
   * **Never overlap a Drum Fill (`120–124`) with a Drum Overdrive/Unison phrase (`116`).**
   * **Never place a Drum Overdrive phrase immediately after or touching a Drum Fill** (the fill's activation crash on the downbeat will overwrite the first Overdrive gem and force the drummer to deploy immediately).
3. **Overdrive & Unison Frequency and End-of-Song Cutoff:**
   * Target **1 Overdrive/Unison phrase (~1 measure long) every 40 active beats** (every **10 measures in `4/4`**, 13 measures in `3/4` or `7/8`, 20 measures in `2/4`).
   * Maintain roughly a **1:1 ratio** between single-instrument Overdrive phrases and full-band Unison phrases.
   * **No Unison phrases in the last 12 measures** of the song; **no Overdrive phrases in the last 8 measures** of the song.

### 5.2 `EVENTS` Track & `BEAT` Track Invariants
* **Mandatory `EVENTS` Text Events:**
  * `[music_start]`: Placed when the band/main riff enters (after the count-in).
  * `[prc_*]`: Practice section markers (at least one `[prc_intro]`, `[prc_verse*]`, `[prc_chorus*]`, `[prc_bridge*]`, or `[prc_outro*]` is required for Magma venue autogeneration; every practice section in a song should use a unique tag such as `[prc_verse_1]`, `[prc_verse_2]`).
  * `[crowd_realtime]`, `[crowd_mellow]`, `[crowd_normal]`, `[crowd_intense]`, `[crowd_clap]`, `[crowd_noclap]` (place `[crowd_noclap]` right before the final note of the song).
  * `[music_end]`: Placed right after the last note of the song.
  * `[end]`: Placed after all audio stems have completely faded out. **CRITICAL: No MIDI notes, tempo markers, or text events may exist on ANY track after `[end]`** (`Found event(s) after the [end] event`).
* **Mandatory `BEAT` Track (`12` & `13`):**
  * Pitch `12` (`C0`) = **Downbeat** (Beat 1 of every measure).
  * Pitch `13` (`C#0`) = **Upbeat** (all other beats in the measure).
  * Every measure must contain at least one `12` and one `13`. The final `BEAT` note must end **at least 1 beat before `[end]`**.