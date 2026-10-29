# 7-Bit Rocker (AutoCharter) — Project State Baton (`STATE.md`)
**Last Updated:** 2026-10-29 | **Current Baseline:** `v5.4.2`
**Repo:** `C:\AutoCharter` (`https://github.com/aeburger30/7BitRocker.git`)
**Validation Status:** `40/40` `pytest` Unit Tests PASS | `30/30` CARV PASS (10 Benchmark + 20 Playtest)

---

## 1. Core Guardrails & Coordinator Rules
1. **100% Offline Pure-DSP Instrument Transcription:** Conda (`autocharter`) stack only (`librosa`, `scipy`, `numpy`, `soundfile`, `pytakt`, `mido`, `torch`/`torchaudio` MMS_FA for Stage 5 vocals only, `demucs`, `ffmpeg`, `pyphen`, `pytest`). Zero neural networks (`Basic Pitch` / `ONNX`) in instrument charting. Only `fetch_lyrics.py` touches the network (LRCLIB).
2. **Playability Over Raw Transcription:** *"7-Bit Rocker nails the 7 bits of musical foundation and playability automatically—the last bit is up to the charter in Moonscraper/YARG."*
3. **Cache Preservation & Background Batch Safety:** Never chain `--benchmark` (10 songs) and `--chart-queue` (20 songs) in one blocking command; run them as separate background tasks to avoid `wsasend` stream disconnects. Avoid global `--no-cache` unless Stage 1/2 changed—always reuse cached stems (`stems_demucs/`), beat grids (`cache/beat_grids/`), `.ogg` files, and `_mms_fa_emissions.npy`.
4. **Benchmark Gating:** Validate DSP updates against the 10-song official benchmark suite (`benchmarks/SCOREBOARD.md`) and 40-test `pytest` suite (`0` CARV regressions allowed before merging to `main`).

---

## 2. Active 11-Module Pipeline Architecture (`v5.4.2`)
All 11 active pipeline & verification scripts live in `C:\AutoCharter` with strictly acyclic Stage-3 imports (`guitar_charter` -> `bass_charter` -> `guitar_and_bass`):
1. **`autocharter.py` (Stage 1 & Master Orchestrator):** Song/album/multistem discovery, universal `2.70s` lead-in audio normalizer (`*_fixed.wav`), 6-stem Demucs runner, mtime-aware incremental build cache, and scoreboard/history archiver (`PIPELINE_VERSION = "v5.4.2"`).
2. **`tempo_and_drums.py` (Stage 2 — Beat Grid, Conductor & 3-Way Pro Drums):** Beat grid extractor (`cache/beat_grids/`), snare backbeat half/quarter-time verifier, Track 0 dynamic conductor (`<68 BPM` auto-doubling), and 7-piece RB3 Pro Drums (`98` Yellow Hi-Hat, `99` Blue Ride, `100` Green Crash, `110–112` Pro Toms, snare ghost filter, measure right-hand cohesion).
3. **`guitar_charter.py` (Stage 3a — Dedicated `PART GUITAR` Charter & Shared 5-Lane Primitives):** Pure-DSP Guitar CQT hygiene (`MIDI 36..88` clamping, `+12/+19/+24` harmonic overtone pruning, vocal-bleed masking), palm-mute detection, interval-proportional RB3 2-note dyad voicing, lead/hook routing, trill detection, guitar macro-crescendo, `extract_guitar_cqt_notes`, stateful Viterbi `build_guitar_5lane_track`, and shared DSP/grid primitives (`0` imports from `bass_charter` or `guitar_and_bass`).
4. **`bass_charter.py` (Stage 3a — Dedicated `PART BASS` Engine):** `35–180 Hz` fundamental-gated dual-band envelope extraction (`compute_dual_band_bass_envelopes`), `1.15..1.65` target NPS calibration (`<= 0.85 * guitar_target_nps`), `+/- 35 ms` kick/guitar low-end de-bleed (`suppress_bass_kick_and_guitar_bleed`), strict `>= 180 ms` / `>= 2`-semitone legato shift detection, `>= 960`-tick genuine `>= 1.35x` RMS peak-over-trough sustain re-plucking, multi-note `<= 120`-tick flurry collapse (`collapse_bass_16th_flurries`), `< 150 Hz` absent-stem synth-bass recovery, `extract_bass_f0_notes`, and 4-measure pocket-locked monophonic `build_bass_5lane_track` (`0` imports from `guitar_and_bass`).
5. **`guitar_and_bass.py` (Stage 3 — Cross-Stem Orchestrator & Backward-Compatible Facade):** Pre-song stem activity/genre/AI/ghost-piano/acoustic-bleed analysis (`.stem_analysis_cache.json`), cross-stem Stage-3 orchestration (`generate_guitar_and_bass_tracks`), and full backward-compatible re-exports (`extract_cqt_notes`, `build_5lane_track`, etc.).
6. **`keys_and_synths.py` (Stage 3b — 5-Lane `PART KEYS` Engine):** `>= 260 Hz` CQT `other.wav` + `piano.wav` arbitrage, Skyline-Shell polyphonic right-hand filter, `< MIDI 55` active-bass de-duplication, 3-lane broken chords, and 4-bar phrase lane hashing.
7. **`difficulty_reducer.py` (RB3 / CAT Difficulty Reducer):** Deterministic Expert -> Hard, Medium, and Easy reductions across Guitar, Bass, Keys, and Drums with CAT tempo-scaled sustain lengths, `75 ms` sustain-gap floors, and `[30, 120]`-tick unsustained gem clamps.
8. **`vocals_and_harmonies.py` (Stage 5 — `PART VOCALS`, `HARM1` & `HARM2` Engine):** `pYIN` vocal contours (`MIDI 36..83`), 4-tier lyric alignment (Tier 1 `.lrc`, Tier 2 `.txt`/ID3 + offline `torchaudio` `MMS_FA` CTC forced aligner, Tier 3 `--whisper`, Tier 4 acoustic fallback), parallel-duet `HARM2`, melismas (`+`), talkies (`#`/`^`), and `105`/`116` phrase markers.
9. **`fetch_lyrics.py` (Lyric Acquisition Utility):** LRCLIB synced `.lrc` / plain `.txt` sidecar fetcher.
10. **`package_song.py` (Stage 4 — Fills, Events, Multi-Factor CSC Tiers & OGG Packager):** Drum Fill lanes (`120–124`), Stage 5 vocal merger, `EVENTS` and `BEAT` (`12`/`13`) tracks, multi-factor CSC `0..6` difficulty tier calculator, full-tail-padded `.ogg` encoder, `album.png`, and `song.ini`.
11. **`auditor.py` (CARV / Magma & ChartGenEval Playability Auditor):** Strict RB3/Magma/CARV invariant validator and ChartGenEval playability scorecard generator (backed by `40` automated unit & integration tests in `tests/test_autocharter.py`).

---

## 3. The Graveyard (Rejected / Rolled-Back Approaches — DO NOT RE-INTRODUCE)
* **(a) `v5.4.0` Guitar Chord Bloat & Neural/ONNX Onset Injection:** Basic Pitch / ONNX onset injection, 3-note triad spam, per-section `r_swing` ternary grid switching, and destructive section role arbitration caused severe "wall-of-notes" regressions; permanently purged in `v5.4.1`.
* **(b) Automatic Guitar-to-Bass Rest Crossover & Synthetic Guitar+Drum Macro-Crescendo Bass Pulses:** Injecting `guitar.wav` crossover notes during intentional bass dropouts or subdividing bass sustains from `guitar.wav` + `drums.wav` crescendos / `kick_ticks` destroyed song dynamics and inflated `PART BASS` above `PART GUITAR`; disabled in `v5.4.2`.
* **(c) Uncapped Bass Sustain Re-Plucking Without `35–180 Hz` Fundamental Gating:** Independently peak-normalizing `250–1200 Hz` to `1.0` or using first-difference `onset_sub` ratios (`os_pk / os_val`) to split sustains caused midrange bleed chatter in rests and `+400` machine-gun 8th-note re-plucks on fast rock stems; replaced in `v5.4.2` with `35–180 Hz` RMS gating (`>= 0.18 * median_active_sub_rms`) and true `>= 1.35x` RMS peak-over-trough sustain re-articulation.
* **(d) Un-Gated Full-Spectrum `other.wav` Folding:** Introduces broadband hiss and vocal/drum crosstalk; `other.wav` usage must remain strictly frequency-gated (`>= 260 Hz` for Keys arbitrage; `35–150 Hz` with `sub_150_rms >= 2.0 * upper_mid_rms` only when `bass.wav` is genuinely absent).

---

## 4. `v5.4.2` Official 10-Song Benchmark Scoreboard (`10 / 10` CARV PASS)

| Song | Genre Preset | AI Mode | BPM | Guitar Gems (E / H / M / B) | Bass (Exp) | Drums (Exp) | Keys (Exp) | PART VOCALS (Notes / Phr / OD / + / #) | HARM1 / HARM2 | Lyric Tier | Familiarity | Density Spike | CARV Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **B01- 01 - Agape** | `folk_banjo` | `False` | `150.1` | `673 / 567 / 450 / 266` | `259` | `1006` | *(skipped)* | `317` (`35p` / `7od` / `9+` / `18#`) | `317 / 80` | `Tier 1 (.lrc: 01 - Agape.lrc)` | `95.55%` | `3.00x` | **PASS** |
| **B02- 01 - Great Fairy Fountain (From _The Legend of Zelda_ Skyward Sword_) [Cover]** | `keys_indie` | `False` | `130.0` | `245 / 206 / 147 / 83` | *(skipped)* | *(skipped)* | `235` | *(skipped)* | `0 / 0` | `Instrumental (Gated)` | `97.31%` | `2.50x` | **PASS** |
| **B03- 01 - Move on Up (Single Edit)** | `indie_rock` | `False` | `138.4` | `458 / 382 / 303 / 155` | `223` | `1829` | `303` | `188` (`20p` / `6od` / `14+` / `0#`) | `188 / 34` | `Tier 1 (.lrc: 01 - Move on Up (Single Edit)` | `95.64%` | `2.67x` | **PASS** |
| **B04- 05 - Fresh Snow** | `indie_rock` | `False` | `108.0` | `1114 / 886 / 721 / 263` | `304` | `1036` | *(skipped)* | *(skipped)* | `0 / 0` | `Instrumental (Gated)` | `95.44%` | `2.00x` | **PASS** |
| **B05- 05 - More Than Words** | `classic_rock` | `False` | `91.0` | `773 / 644 / 475 / 229` | *(skipped)* | *(skipped)* | *(skipped)* | `281` (`35p` / `5od` / `19+` / `6#`) | `281 / 101` | `Tier 1 (.lrc: 05 - More Than Words.lrc)` | `91.61%` | `3.00x` | **PASS** |
| **B06- 05 - Stolen (Single Version)** | `classic_rock` | `False` | `101.5` | `561 / 480 / 317 / 146` | `318` | `1037` | *(skipped)* | `199` (`28p` / `7od` / `6+` / `3#`) | `199 / 68` | `Tier 1 (.lrc: 05 - Stolen (Single Version)` | `94.30%` | `2.33x` | **PASS** |
| **B07- 06 - Campus** | `indie_rock` | `False` | `163.0` | `557 / 437 / 344 / 155` | `320` | `1052` | *(skipped)* | `289` (`30p` / `5od` / `14+` / `0#`) | `289 / 17` | `Tier 1 (.lrc: 06 - Campus.lrc)` | `95.71%` | `3.67x` | **PASS** |
| **B08- 07 - Still Breathing** | `classic_rock` | `False` | `150.2` | `1001 / 797 / 641 / 234` | `195` | `1617` | *(skipped)* | `468` (`56p` / `7od` / `39+` / `1#`) | `468 / 62` | `Tier 1 (.lrc: 07 - Still Breathing.lrc)` | `96.73%` | `2.50x` | **PASS** |
| **B09- 08 - All Alright** | `keys_indie` | `False` | `106.5` | `563 / 438 / 348 / 174` | `250` | `1227` | `283` | `488` (`52p` / `7od` / `28+` / `0#`) | `488 / 98` | `Tier 1 (.lrc: 08 - All Alright.lrc)` | `95.08%` | `4.00x` | **PASS** |
| **B10- Get Back 4 Pizza (TMNT)** | `classic_rock` | `True` | `176.0` | `600 / 496 / 398 / 242` | `328` | `1141` | `157` | `500` (`140p` / `7od` / `15+` / `1#`) | `500 / 138` | `Tier 4 (Acoustic Fallback)` | `97.72%` | `7.00x` | **PASS** |
