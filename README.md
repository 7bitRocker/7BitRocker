# 7-Bit Rocker (`AutoCharter v5.6.2`)

**Playability-First Automated Rhythm-Game Charting Pipeline for Rock Band 3 Customs (Magma/CARV), YARG, and Clone Hero**

7-Bit Rocker (`AutoCharter`) transforms full-mix songs or multi-stem folders into ergonomic, human-playable, 4-difficulty multi-instrument rhythm-game packages (`notes.mid` at `480` PPQN, multi-track `.ogg` stems, cover art `album.png`, and `song.ini`).

Unlike naive 1-to-1 acoustic MIDI transcribers, AutoCharter enforces **Rock Band 3 / RBN 2.0 / C3 / CARV authoring invariants** end-to-end: zero-drift dynamic tempo maps, universal `2.70s` first-gem clearance, stateful Viterbi 5-lane fretboard path planning, 3-Way Pro Cymbals (`Hi-Hat` / `Ride` / `Crash`) + Pro Toms, 25-key Pro Keys + 5-lane `PART KEYS`, offline `MMS_FA` CTC forced-aligned `PART VOCALS` + `HARM1`/`HARM2`, closed-loop Human-Feel Auto-Polish & Auto-Dial calibration, and deterministic Hard/Medium/Easy CAT difficulty reductions.

---

## Key Highlights (`v5.6.2`)

* **100% CARV / Magma Pass Rate:** Validated across the [10-Song Multi-Genre Official Benchmark Suite](benchmarks/SCOREBOARD.md) (`10/10 PASS`) and [Playtest Library](benchmarks/PLAYTEST_SONGS.md) (`100% PASS`), plus comprehensive deterministic `pytest` invariant tests.
* **Full Band + Harmonies (`EMHX`):**
  * `PART GUITAR` & `PART BASS` — Stateful Viterbi 5-lane pitch-to-fret solver, chord-voicing validator (zero forbidden `G+O` triads), tempo-scaled sustain gaps, pocket bass re-plucking, and HOPO/strum markers (`101`/`102`).
  * `PART DRUMS` — 3-Way Pro Cymbals (`98` Yellow Hi-Hat, `99` Blue Ride, `100` Green Crash), exact-tick Pro Tom markers (`110–112`), measure-level right-hand cohesion, snare-wire de-bleed filtering, and non-overlapping Drum Fill lanes (`120–124`).
  * `PART KEYS` — Skyline-Shell polyphonic transcription, ghost-piano bleed reclamation into `PART GUITAR`, and CQT upper-register keys arbitrage.
  * `PART VOCALS`, `HARM1` & `HARM2` — 4-tier lyric alignment (`.lrc` synced -> `.txt`/ID3 + offline `torchaudio` `MMS_FA` CTC phoneme/syllable forced alignment -> optional Whisper -> zero-hallucination acoustic vowel-nucleus fallback), automatic LRCLIB fetching, melismas (`+`), talkies (`#`/`^`), and CQT parallel-duet harmonies.

---

## 5-Stage Pipeline Architecture

All active modules live in the repository root for direct CLI execution and clean cross-module imports:

| Stage / Role | Script | Description |
| :--- | :--- | :--- |
| **Stage 1 & Orchestrator** | [`autocharter.py`](autocharter.py) | Discovers songs/albums/multi-stem folders, normalizes `44.1 kHz` 16-bit WAVs with `2.70s` lead-in clearance, runs `htdemucs_6s` (or hybrid) 6-stem separation, chains Stages 2–5, and updates benchmark/playtest scoreboards. |
| **Stage 2: Tempo & Pro Drums** | [`tempo_and_drums.py`](tempo_and_drums.py) | Extracts bar-aligned beat grids (`cache/beat_grids/*_beat_grid.npz`), builds zero-drift Track 0 `CONDUCTOR` tempo maps (`40–300 BPM`, `<68 BPM` auto-doubling), and compiles 3-Way Pro Drums. |
| **Stage 3a: Guitar & Bass** | [`guitar_and_bass.py`](guitar_and_bass.py) | Profiles stem activity, detects genre presets (`indie_rock`, `folk_banjo`, `classic_rock`, `keys_indie`) and AI/vocal-ducked mixes, and compiles Viterbi-optimized `PART GUITAR` and `PART BASS`. |
| **Stage 3b: 5-Lane Keys** | [`keys_and_synths.py`](keys_and_synths.py) | Compiles 5-lane `PART KEYS` with broken-chord sustain support (up to 3 overlapping lanes) and CQT upper-register keys arbitrage. |
| **Difficulty Reductions** | [`difficulty_reducer.py`](difficulty_reducer.py) | Deterministically reduces Expert (`96–100`) charts to Hard (`84–88`), Medium (`72–76`), and Easy (`60–64`) across Guitar, Bass, Keys, and Drums per RB3/CAT specifications. |
| **Stage 4: Packaging** | [`package_song.py`](package_song.py) | Injects Drum Fill lanes (`120–124`), triggers Stage 5 Vocals/Harmonies, builds `EVENTS` (`[prc_*]`, `[end]`) and `BEAT` (`12`/`13`), transcodes padded `.ogg` stems, extracts `album.png`, and writes `song.ini`. |
| **Stage 5: Vocals & Harmonies** | [`vocals_and_harmonies.py`](vocals_and_harmonies.py) | Compiles `PART VOCALS`, `HARM1`, and `HARM2` (`MIDI 36–83`) with `MMS_FA` CTC syllable alignment, phrase markers (`105`), and vocal overdrive (`116`). |
| **Lyric Fetcher** | [`fetch_lyrics.py`](fetch_lyrics.py) | Queries LRCLIB for synced `.lrc` or plain `.txt` sidecar lyrics. |
| **CARV / Playability Auditor** | [`auditor.py`](auditor.py) | Verifies RB3/Magma/CARV MIDI invariants, vocal tube/phrase legality, transition familiarity, and density-spike ratios. |

For deep domain specifications and MIR design rationale, see [`research_report.md`](research_report.md) and [`AGENTS.md`](AGENTS.md).

---

## Setup & Installation

1. **Create and activate the Conda environment (Python 3.10+ recommended):**
   ```powershell
   conda create -n autocharter python=3.10 -y
   conda activate autocharter
   pip install -r requirements.txt
   ```
2. **Ensure `ffmpeg` is installed** on your system `PATH` (used for 44.1 kHz WAV normalization and multi-track `.ogg` Vorbis encoding; `imageio-ffmpeg` is also supported as a fallback).

---

## CLI Usage

### 1. Interactive Terminal Menu
Place audio files (`.mp3`, `.flac`, `.wav`, `.ogg`), album subfolders, or multi-stem folders inside `Test Songs/` and run:
```powershell
python autocharter.py
```

### 2. Chart a Specific Song, Album, or External Playtest Queue
```powershell
# Chart a single song with CARV auditing
python autocharter.py --song "06 - Campus" --audit

# Batch-chart an entire album subfolder in track-number order
python autocharter.py --album "Dashboard Confessional" --audit

# Chart songs from a custom folder (updates benchmarks/PLAYTEST_SONGS.md without touching SCOREBOARD.md)
python autocharter.py --input-dir "C:\Path\To\Songs" --audit

# Shortcut for the default local chart queue folder
python autocharter.py --chart-queue --audit
```

### 3. Useful Part & Pipeline Overrides
```powershell
# Explicit instrument selection or part toggles
python autocharter.py --song "My Song" --parts guitar,bass,drums --instrumental
python autocharter.py --song "My Song" --force-keys --lyrics "path\to\lyrics.lrc"

# Re-run only Stage 4/5 vocals & packaging on an existing chart
python autocharter.py --song "My Song" --vocals-only --audit
```

### 4. Official 10-Song Benchmark Suite & Unit Tests
```powershell
# Run the 10-song official benchmark suite (Benchmark Songs/) and archive a snapshot
python autocharter.py --benchmark --audit --tag v5.3.2

# Run the deterministic unit & CARV invariant test suite
pytest -q
```

---

## Repository Layout

* [`benchmarks/SCOREBOARD.md`](benchmarks/SCOREBOARD.md) — Current `B01–B10` multi-genre official benchmark table and full Stage 3/4/5 CARV scorecards.
* [`benchmarks/SCOREBOARD_HISTORY.md`](benchmarks/SCOREBOARD_HISTORY.md) — Chronological progression across versions (`v4.1` -> `v5.3.2`) with archived snapshots in [`benchmarks/history/`](benchmarks/history/).
* [`benchmarks/PLAYTEST_SONGS.md`](benchmarks/PLAYTEST_SONGS.md) — Non-benchmark playtest queue audit results.
* [`tests/test_autocharter.py`](tests/test_autocharter.py) — Deterministic unit and CARV auditor regression tests (`35` tests).
* [`research_report.md`](research_report.md) — Playability-First MIR research & official RB3 / C3 / RBN 2.0 authoring specification reference.
* [`AGENTS.md`](AGENTS.md) — Engineering rules and MIDI invariants for AI coding agents (Google Antigravity & GitHub Jules).

*(Note: Local audio inputs (`Test Songs/`, `Benchmark Songs/`), separated stems (`stems_demucs/`), and compiled chart packages (`Output/`, `Output_Archive/`) are intentionally excluded via [`.gitignore`](.gitignore) to keep the repository lightweight and free of copyrighted media.)*
