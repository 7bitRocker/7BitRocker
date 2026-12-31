# 7-Bit Rocker (`AutoCharter v8.0.0`)

**Playability-First Automated Rhythm-Game Charting Pipeline & Desktop App for Rock Band 3 Customs (Magma/CARV), YARG, and Clone Hero**

**Website:** <https://7bitrocker.com> &middot; **Downloads:** [GitHub Releases](https://github.com/7bitRocker/7BitRocker/releases/latest) &middot; **Maintainer:** [@secondchance-dev](https://github.com/secondchance-dev) (Second Chance Audio LLC)

7-Bit Rocker (`AutoCharter v8.0.0`) transforms full-mix songs or multi-stem folders into ergonomic, human-playable, 4-difficulty (`EMHX`) multi-instrument rhythm-game packages (`notes.mid` at `480` PPQN, synchronized Moonscraper `notes.chart`, single-file `.sng` archives, multi-track `.ogg` Vorbis stems, cover art `album.png`, `CHARTER_NOTES.md`, and `song.ini`) via either the retro 16-bit desktop GUI (`python 7br.py gui`) or the unified CLI (`--target rb3|yarg|clonehero`).

> **How Charts Are Built:** 7-Bit Rocker generates notes directly from your song's audio transients, harmonic pitch contours, Viterbi fretboard pathing, and official RB3/RBN/CARV authoring rules — **it was not built by scraping or training on community-authored charts**. Optional audio helpers (such as `Demucs` stem separation or `MMS_FA` lyric alignment) operate strictly on audio waveforms and remain unbundled under their upstream licenses.

Unlike naive 1-to-1 acoustic MIDI transcribers, 7-Bit Rocker enforces **Rock Band 3 / RBN 2.0 / C3 / CARV authoring invariants** end-to-end: causal transient-anchored beat grids with dynamic pure-DSP meter/downbeat detection (`4/4`, `3/4`, `6/8`, `2/4`, `5/8`, `7/8`) propagated dynamically across Track 0 `CONDUCTOR`, Stage 2–3 compilers, Coach, Packager, and Auditor (`BEAT_GRID_VERSION = "v5.8.0"`), tempo-coalesced Track 0 `CONDUCTOR` maps, universal `3.65s` first-gem clearance (`>= 3.50s` RB3 Audition / YARG / CH rule), beat-normalized stateful Viterbi 5-lane fretboard path planning, progression-aware spread triad voicings & harmonic chroma triad detection (`PART GUITAR`), bar-synchronous audio chroma verified 1-bar-strided repeating-riff locking, Stereo-Aware Vocal-Free Solo Isolation + Rolling Beat-Rate Arpeggio Rescue (`PART GUITAR`), Sparse-Bass Swell & Lower-Voice Bass-Walk Rescue (`PART BASS`), 3-Way Pro Cymbals + Pro Toms + `PART DRUMS_2X` (`DRUM_ENGINE_VERSION = "v6.0.1"` with optional `ADTOF-PyTorch` neural drum transcription & DSP audio gates), Hybrid Acoustic Piano + Tonal Synth Gap-Fill + Dynamic `synth_lead` Organ Recovery (`PART REAL_KEYS_X/H/M/E` & `PART KEYS`), offline `MMS_FA` CTC forced-aligned `PART VOCALS` + stem-verified `HARM1`/`HARM2`, energy- & groove-aware `[crowd_*]` choreography + neutral audio-segmented `[prc_*]` sections, dead ambient outro trimming (`[OutroTrim]`), automated Drum & Fret/Keys playability QA suites (`drum_qa/` & `fret_keys_qa/`), closed-loop Human-Feel Auto-Polish & Track-0 Auto-Dial calibration, full-album gapless stitching (`stitch_album.py`), optional decoupled `addons/ai_song_advisor` routing advisor (`--ai-advise`), resumable Colab GPU `BS-Roformer-SW` 6-stem batch separation (`AutoCharter_BS_Roformer_SW.ipynb`), and deterministic Hard/Medium/Easy CAT difficulty reductions derived from a single `DIFFICULTY_REDUCTION_PROFILES` source of truth.

---

## Key Highlights (`v8.0.0`)

* **100% CARV / Magma Pass Rate, `98.61%` Mean Familiarity & 372-Test Regression Suite:** Validated across the [20-Song Multi-Genre Official Benchmark 2.0 Suite](benchmarks/SCOREBOARD.md) (`20/20 PASS`, `98.61%` Mean Familiarity, `93.8%` Mean Human Flow %, `86.9%` Mean Riff Consistency %, `191` riffs locked / `10` micro-stutters smoothed), [Drum Playability Report](benchmarks/DRUM_PLAYABILITY_REPORT.md) (`92.7%` Mean Drum Flow %, `99.9%` Sticking, `0` Crash-Spam), [Fret & Keys Playability Report](benchmarks/FRET_KEYS_PLAYABILITY_REPORT.md) (`100.0%` Mean Guitar Flow %, `100.0%` Mean Bass Flow %, `99.9%` Mean 5L Keys %, `99.3%` Mean Pro Keys %, `175` Expert Guitar triads, `0` illegal chords/overlaps), [160-Song Playtest Library](benchmarks/PLAYTEST_SONGS.md) (`160/160 PASS`, `98.79%` Mean Familiarity), `334` deterministic root `pytest` invariant & outcome-driven regression tests across `29` test modules, and `38` desktop UI/backend tests across `4` modules in [`desktop_app/tests/`](desktop_app/tests/) (`372` total).
* **Opt-In BYO Meta DeFormer 12-Stem & Smart Single-Guitar Handoff (`smart_handoff`):** Routes `deformer_m` / `deformer_paper_adv` via your personal Modal H100 worker (`7br-deformer-separate`, `0.98` headroom bus scaling) to unlock isolated electric vs. acoustic guitar, piano vs. synth, brass, strings, pitched percussion, and SFX stems, using bar-boundary `smart_handoff` (default; plus `dual` and `combined` modes) with silent-backbone dropout rescue and non-Ensemble `other.wav`/`sfx.wav` bleed suppression.
* **Orchestral Ensemble Mode & Group-Play Drum Assist (`ensemble_routing/`):** Dedicated orchestral/holiday/jazz stem routing and percussion assist preserving RB3 Pro Tom spans, clamped roll gate lengths, `2/4` bar bounds, and disco-flip round-trip safety.
* **Main-Singer Live Stage Banter & Crowd Guard:** Acoustic-corroborated filtering on `PART VOCALS` removes live stage chatter and crowd singalong tails across all stems while protecting `trust_lrc` choral/medley tracks and untimed studio lyrics.
* **Standalone Chart Sheet Viewer (`tools/chart_sheet_viewer.py`):** Zero-dependency local HTML5 Canvas 5-line musical staff viewer with synchronized multi-stem WebAudio playback, sustain-bar diffing, and strict `PART KEYS` HOPO suppression.
* **Resumable Colab GPU `BS-Roformer-SW` 6-Stem Batch Workflow (`AutoCharter_BS_Roformer_SW.ipynb`):** Separates full song libraries on Colab T4 GPU (`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`) with `SKIP_EXISTING` resume support, feeding clean 6-stem folders directly into AutoCharter.
* **User-Selectable Output Target (`--target rb3|yarg|clonehero`):** Strict Magma/RB3/YARG compliance by default (`rb3` emits zero Clone Hero lyric/phrase `EVENTS` strings; `0` automatic solo markers `MIDI 103`/`115`/`[prc_*_solo]` by default; preserved `MIDI 120–124` drum fill lanes; `yarg` adds clean YARG target metadata; `clonehero` enables Clone Hero `[lyric ...]` / `[phrase_start]` / `[phrase_end]` mirroring).
* **Strictly Acyclic 17-Module DAG & In-Process Stage 2–5 Execution (`0` Import Cycles):** Verified via full `ast.walk` in `python 7br.py doctor` and auto-documented in [`ARCHITECTURE_MAP.md`](ARCHITECTURE_MAP.md); `autocharter.py` runs `SongChartJob` execution through Stages 2–5 directly in-process (opt-out via `AUTOCHARTER_SUBPROCESS_STAGES=1`) with per-song bounded stem audio caching.
* **Full Band + Pro Keys + Harmonies (`EMHX`):**
  * `PART GUITAR` & `PART BASS` — Stereo-aware vocal-free solo isolation (`_detect_and_isolate_stereo_solo_bars`), solo sustain-continuation merger, rolling beat-rate arpeggio recovery (`[RollingArpeggioRescue]`), pick-attack rising-edge phase lock, beat-normalized stateful Viterbi 5-lane pitch-to-fret solver with narrow-span lane windowing (`0` forbidden `G+O` triads), bar-synchronous audio chroma 1-bar-strided riff locking, sub-180 Hz fundamental-gated bass pocket with sparse-bass swell & lower-voice bass-walk rescue, secondary-harmonic-verified long-sustain double-stops (`enrich_bass_long_sustain_chords`), Velvet Handoff long-drought companion bass, tempo-scaled CAT sustain gaps, and explicit HOPO/Force Strum markers (`101`/`102`).
  * `PART DRUMS` & `PART DRUMS_2X` — Causal rising-edge transient beat grids with dynamic meter detection (`4/4|3/4|6/8|2/4`), exact-tempo bar-aligned count-ins, 3-Way Pro Cymbals (`98` Yellow Hi-Hat, `99` Blue Ride, `100` Green Crash) with snare-crack-gated tom rescue & hybrid crash verification, exact-tick Pro Tom markers (`110–112`), Disco Flip (`[mix 3 drums0d]`), single-pedal vs. 2x kick pacing, kit avatar animations (`MIDI 24–51`), and non-overlapping Drum Fill lanes (`120–124`, preserving Hard/Medium/Easy groove kicks).
  * `PART REAL_KEYS_X/H/M/E` & `PART KEYS` — Sustain-aware Viterbi 10-white-key Pro Keys viewport scheduling (`MIDI 0, 2, 4, 5, 7, 9`, zero mid-sustain viewport clipping), Hybrid Acoustic Piano + Tonal Synth Gap-Fill (`[HybridKeysSynthFill]` merging `Transkun` acoustic piano with `other.wav` tonal synth hooks), Dynamic `synth_lead` Organ Attack-Body / Legato Chord-Change / Drought-Bridge Rescue (`8.0s` hold cap), and decoupled 25-state beat-normalized Viterbi 5-lane `PART KEYS` with BPM-scaled chord release gaps.
  * `PART VOCALS`, `HARM1` & `HARM2` — 4-tier lyric alignment (`.lrc` synced -> `.txt`/ID3 + offline `torchaudio` `MMS_FA` CTC forced alignment -> optional Whisper -> acoustic vowel-nucleus fallback), SHA-256 fingerprinted `_mms_fa_emissions.npy` caching, melismas (`+`), talkies (`#`/`^`), `>= 0.60s` OD-to-next-phrase gap enforcement, genuine stem-backed unisons, and pitch-verified parallel harmonies/countermelodies (zero invented `+3`-semitone shifts).
  * **Musical `EVENTS` Choreography & Backing-Mix Fidelity:** Energy- & groove-aware `[crowd_mellow]`/`[crowd_normal]`/`[crowd_intense]`/`[crowd_clap]`/`[crowd_noclap]` (zero clapping on quiet ballads/intros), bar-synchronous chroma/energy novelty `[prc_*]` sections, backing-mix unity routing for omitted stems inside `song.ogg`, and rolling 2-version `Output/` retention (`keep_versions=2`).

---

## 17-Module Acyclic Architecture

All `17` active pipeline, auditing, discovery, album-stitching, and CLI modules live in the repository root in a strictly acyclic topological DAG (`0` import cycles; optional decoupled `addons/ai_song_advisor` add-on; see [`ARCHITECTURE_MAP.md`](ARCHITECTURE_MAP.md)):

| # | Module | Architectural Role |
| :---: | :--- | :--- |
| 1 | [`charting_rules_and_profiles.py`](charting_rules_and_profiles.py) | Pure stdlib leaf defining `PIPELINE_VERSION = "v8.0.0"`, `TPQN = 480`, `VALID_OUTPUT_TARGETS`, `EXPERT_CHARTING_RULES`, `DIFFICULTY_REDUCTION_PROFILES`, `1..10` instrument dial resolvers, and `SongChartJob` (`explicit_dials`, `genre`, `guitar_voice`, `split_stereo_stems`). |
| 2 | [`human_feel_coach.py`](human_feel_coach.py) | Shared meter-aware `compute_bar_synchronous_chroma()` extractor, bounded per-song audio cache scope, Stage 3.5 / 4.5 Auto-Polish (`lock_repeating_riffs` + `smooth_biomechanical_micro_stutters`), Track-0 conductor-synced `--auto-dial`, Track-0 bar-chroma-verified `Human Flow %` / `Riff Consistency %`, `CHARTER_NOTES.md`, and `PLAYTEST_TRIAGE.md`. |
| 3 | [`difficulty_reducer.py`](difficulty_reducer.py) | Unified RBN / C3 / CAT EMHX difficulty reducer driven by `DIFFICULTY_REDUCTION_PROFILES` across Guitar/Bass, meter-aware Drums (sub-bar fill detection, strict Easy 2-limb separation, `110` Expert-cymbal protection), decomposed 5-Lane Keys (`_reduce_keys_hard`/`_medium`/`_easy`), and sustain-aware 25-Key Pro Keys. |
| 4 | [`tempo_and_drums.py`](tempo_and_drums.py) | Stage 2 causal transient beat-grid extractor (`extract_beat_grid`, `BEAT_GRID_VERSION = "v5.8.0"`), pure-DSP `detect_meter_and_downbeats` (`4/4|3/4|6/8|2/4`), exact-tempo bar-aligned count-in, Track 0 tempo-coalesced dynamic `CONDUCTOR`, decomposed 3-Way Pro Drums + `PART DRUMS_2X` (`DRUM_ENGINE_VERSION = "v6.0.1"`), `ADTOF-PyTorch` / `DrumScript` neural ingestion & transient re-anchoring, and `argv`-ready `parse_args`/`main`. |
| 5 | [`guitar_charter.py`](guitar_charter.py) | Stage 3a pure-DSP `PART GUITAR` compiler (decomposed `extract_guitar_cqt_notes` + clean `build_guitar_5lane_track`): stereo spotlighting, mono `lead_priority` rescue, pick-attack rising-edge phase lock, peak-relative vocal-bleed masking, cluster-safe `enforce_riff_consistency`, beat-normalized Viterbi 5-lane fretboard solver with narrow-span windowing, ergonomic fast-transition guardrails, explicit `MIDI 102` Force Strums, and `MIDI 40–59` fret-hand animations. |
| 6 | [`bass_charter.py`](bass_charter.py) | Stage 3a pure-DSP `PART BASS` compiler: vectorized `35–180 Hz` fundamental-gated extraction, silent-tail sustain clamping, beat-normalized Viterbi 5-lane solver, long-sustain harmonic double-stops (`enrich_bass_long_sustain_chords`), `rhythm_split` acoustic duo split, bar-chroma riff locking, and Velvet Handoff long-drought companion bass. |
| 7 | [`keys_and_synths.py`](keys_and_synths.py) | Stage 3b sustain-aware 25-Key Pro Keys (`PART REAL_KEYS_X/H/M/E` + `PART KEYS_ANIM_RH/LH`) & 25-state beat-normalized Viterbi 5-Lane `PART KEYS` + `SynthMirror` compiler (`Transkun` + CQT fallback, bar-chroma riff locking). |
| 8 | [`guitar_and_bass.py`](guitar_and_bass.py) | Decomposed Stage 3 cross-stem orchestrator (`_compile_stage3_guitar`/`_bass`/`_drums`/`_keys_and_mirror`), dynamic meter propagation, lead-in-invariant `inspect_stem_activity`, named-preset `chart_hints.json` resolver, pre-flight stem router, ghost-piano bleed detector, meter-aware Master Band Unison & Overdrive Coordinator, and `argv`-ready `parse_args`/`main`. |
| 9 | [`fetch_lyrics.py`](fetch_lyrics.py) | Standalone LRCLIB synced `.lrc` / plain `.txt` lyric sidecar fetcher with token & duration-sync guards (`evaluate_lrclib_version_sync_guard`). |
| 10 | [`fetch_instruments.py`](fetch_instruments.py) | Standalone Web (MusicBrainz + iTunes + ID3) + local Stereo/Sub-Bass Stem Fingerprint instrument & routing discovery utility. |
| 11 | [`vocals_and_harmonies.py`](vocals_and_harmonies.py) | Pure leaf Stage 5 `PART VOCALS`, `HARM1`, and `HARM2` compiler (`MIDI 36–83`, lazy `torch`/`torchaudio` 4-tier `MMS_FA` CTC alignment, SHA-256 emission cache metadata, `>= 0.60s` OD phrase spacing, `<= 5760t` phrase splitting, stem-backed unisons & pitch-verified harmonies). |
| 12 | [`package_song.py`](package_song.py) | Stage 4 RB3/YARG/Clone Hero packager (`--target rb3|yarg|clonehero`, `argv`-ready `parse_args`/`main`): meter-aware Drum Fills (`120–124`, preserving H/M/E kicks), musical `[crowd_*]` choreography & neutral audio-segmented `[prc_*]` `EVENTS` + odd-meter-safe `BEAT`, backing-preserving `.ogg` Vorbis encoding with v2 `.ogg_manifest.json`, `album.png`, CSC `song.ini` tiers, and `prune_old_song_outputs`. |
| 13 | [`scoreboard_reporter.py`](scoreboard_reporter.py) | Acyclic scoreboard & atomic helper module (`_atomic_write_text`, `_find_latest_packaged_output_for_song`, `SCOREBOARD.md` / `PLAYTEST_SONGS.md` / `SCOREBOARD_HISTORY.md` generator, Charter's Dashboard Summary Card, and AST `ARCHITECTURE_MAP.md` builder). |
| 14 | [`auditor.py`](auditor.py) | Comprehensive target-aware RB3/Magma/CARV + ChartGenEval validator driven by `DIFFICULTY_REDUCTION_PROFILES` (`audit_chart`, dynamic Track-0 `M_TIMESIG`, real-audio transient sync telemetry, `audit_pro_keys_tracks`, `audit_vocal_tracks`, `audit_instrument_chart_and_difficulties`, `argv`-ready `main`). |
| 15 | [`stitch_album.py`](stitch_album.py) | Zero-drift gapless full-album stitcher combining compiled song packages into unified RB3/YARG album charts with parallel `ffmpeg` Vorbis streaming and seam-clamped Pro Keys/HOPO alignment. |
| 16 | [`autocharter.py`](autocharter.py) | Stage 1–5 master orchestrator routing `SongChartJob` execution (`run_pipeline_for_job`) with in-process Stage 2–5 execution (`_run_stage_in_process`), MP3 pre-conditioning, `song_id`-isolated batch `htdemucs_6s` separation, dual-mono `--split-stereo-stems`, manifest-tracked multistem ingestion, `3.65s` lead-in normalization (`>= 3.50s` rule), `--target rb3|yarg|clonehero`, and `.build_manifest.json` fast-reuse. |
| 17 | [`7br.py`](7br.py) | Unified CLI entrypoint (`chart`, `benchmark`, `queue`, `triage`, `drum-audit`, `drum-preview`, `fret-audit`, `instruments`, `lyrics`, `clean`, `map`, `doctor`, `diff`, `stitch-album`, `advise`) building canonical `SongChartJob` instances with `--target rb3|yarg|clonehero`. |

For deep domain specifications and MIR design rationale, see [`research_report.md`](research_report.md), [`AGENTS.md`](AGENTS.md), and [`STATE.md`](STATE.md).

---

## Setup & Installation

1. **Create and activate the Conda environment (Python 3.10+ recommended):**
   ```powershell
   conda create -n autocharter python=3.10 -y
   conda activate autocharter
   pip install -r requirements.txt
   # Or install exact pinned versions for bit-for-bit reproducibility:
   pip install -r requirements-lock.txt
   ```
2. **Verify environment, external binaries (`ffmpeg`, `ffprobe`, `demucs`), and 17-module DAG health:**
   ```powershell
   python 7br.py doctor
   ```

---

## Desktop App (`desktop_app/` / `python 7br.py gui`)

Launch the retro 16-bit PySide6 desktop app directly from the repository:

```powershell
# Launch the full desktop GUI (Intro -> Start Screen -> Auto-Charter)
python 7br.py gui

# Useful launch flags
python 7br.py gui --skip-intro
python 7br.py gui --direct-charter --mute
```

**Selectable Export Formats (Step 2 & Settings):**
* **YARG — Song Folder:** Ready-to-play `notes.mid` (`480` PPQN + `[ld_range_shift]`) + multi-track `.ogg` stems + `song.ini` + `album.png`.
* **Clone Hero / Moonscraper — Folder (`.chart` + `.mid`):** Emits both `notes.mid` and a synchronized `480`-resolution `notes.chart` (with Pro Drum cymbals `66/67/68`, 2x Kick `32`, Star Power, and HOPO/Strum/Tap flags).
* **Single-File `.sng` Package:** Bundles stems, metadata, album art, and chart into a single official `SNGPKG` v1 `.sng` file for YARG & Clone Hero v1.1+.
* **Rock Band 3 — Authoring Pack:** Strict Magma/CARV-compliant `notes.mid` + stems + `CHARTER_NOTES.md` ready for REAPER, Magma, or Onyx.

**Built-In Format Converter (`3. CONVERTER` — 7-Bit Mixer):**
* Offline drag-and-drop batch conversion between **YARG Folder**, **Clone Hero Folder**, **Single-File `.sng`**, and **Rock Band 3 Single CON** packages (supports unencrypted `0x0A` MOGG / raw Ogg Vorbis; cleanly refuses encrypted MOGGs).

**Optional `$0` Cloud & LAN GPU Stem Separation (`4. SETTINGS` / [`cloud_worker/`](cloud_worker/README.md)):**
* 7-Bit Rocker runs locally on your PC by default (offline after the one-time local model weight download; optional GitHub release check can be toggled in `4. SETTINGS`), or you can point `4. SETTINGS` at a free Google Colab T4 GPU notebook ([`7Bit_Rocker_Colab_GPU_Stemmer.ipynb`](cloud_worker/7Bit_Rocker_Colab_GPU_Stemmer.ipynb)), a personal Bring-Your-Own Modal L4 GPU worker ([`modal_stem_worker.py`](cloud_worker/modal_stem_worker.py)), or a self-hosted gaming PC over LAN (`--serve-local`).

To package a standalone instant-boot Windows `onedir` release archive and one-click Inno Setup installer (`.zip` + `Setup.exe`):
```powershell
.\desktop_app\build_release.ps1                    # Standalone AGPLv3 release (ZIP + Setup .exe)
.\desktop_app\build_release.ps1 -InstallerOnly     # Build Setup .exe from existing release ZIP
.\desktop_app\build_release.ps1 -SkipInstaller     # Build portable ZIP only
```

### First-Run Model Downloads & Local Cache

No neural weights are bundled inside the installer or this repository. Required runtime helpers download once on first use and are cached locally:
* **Desktop App cache path:** `%LOCALAPPDATA%\7-Bit Rocker\models` (Windows) or `~/.cache/7-Bit Rocker/models` (macOS/Linux)
* **CLI (`7br.py`) cache path:** `~/.cache/torch/hub/checkpoints` (or `$TORCH_HOME`)
* **One-time download sizes:**
  * **`HTDemucs 6-Stem`** (`htdemucs_6s`, `5c90dfd2-34c22ccb.th`): **~52.4 MB** — downloaded once on your first local CPU run.
  * **`torchaudio MMS_FA` vocal aligner** (`model.pt`): **~1.2 GB (`1,203.6 MB`)** — downloaded once on the first vocal track that needs CTC forced alignment from plain `.txt` or desynced `.lrc` lyrics (skipped on instrumental songs and synced `.lrc` tracks).
  * **`BS-Roformer-SW`** (`BS-Roformer-SW.ckpt`): **~667 MB** — only downloaded locally if you run local CUDA GPU Roformer (remote Colab/Modal workers download it on the cloud GPU instead).
* **Windows SmartScreen:** Because this is an unsigned indie open-source release, Windows Defender SmartScreen may display *"Windows protected your PC"*. You can click **More info → Run anyway**, verify the SHA-256 checksums published on [GitHub Releases](https://github.com/7bitRocker/7BitRocker/releases/latest), or run directly from Python source above.

---

## Unified CLI Usage (`7br.py`)

`7br.py` provides a streamlined interface across all pipeline workflows:

```powershell
# 1. Verify dependencies, binaries, chart_hints.json, and 0 AST import cycles
python 7br.py doctor

# 2. Chart & CARV-audit a single song (with optional target, part, dial, or lyric overrides)
python 7br.py chart "06 - Campus"
python 7br.py chart "My Song" --target rb3 --parts guitar,bass,drums --instrumental --dial 6
python 7br.py chart "My Song" --target clonehero

# 3. Run the 20-song official Benchmark 2.0 suite (updates benchmarks/SCOREBOARD.md)
python 7br.py benchmark --workers 4 --tag v8.0.0

# 4. Run the non-benchmark playtest queue in safe chunked waves (15-21 songs/wave)
python 7br.py queue --workers 4 --wave 1
python 7br.py queue --workers 4 --wave 2

# 5. Rank compiled songs by playtest friction & run Drum / Fret & Keys QA audits
python 7br.py triage
python 7br.py drum-audit --benchmark
python 7br.py fret-audit --benchmark
python 7br.py drum-preview "B2.0 20 - Tom Sawyer"

# 6. Discover instrumentation (Web + Stem Fingerprints), AI routing advice, or LRCLIB sidecar lyrics
python 7br.py instruments --song "My Song"
python 7br.py advise "My Song"
python 7br.py lyrics --song "My Song"

# 7. Stitch a gapless full-album package, prune Output/, regenerate ARCHITECTURE_MAP.md, or diff two builds
python 7br.py stitch-album "Test Songs/My Album"
python 7br.py clean
python 7br.py map
python 7br.py diff "06 - Campus"
```

Direct `autocharter.py` invocation (interactive terminal menu via `python autocharter.py`, `--album`, `--input-dir`, `--vocals-only`) remains fully supported.

### Deterministic Unit & CARV Invariant Tests
```powershell
pytest -q
```

---

## Repository Layout

* [`site/`](site/) — Zero-build retro 16-bit static website for [`7bitrocker.com`](https://7bitrocker.com) (Cloudflare Pages).
* [`desktop_app/`](desktop_app/) — Integrated PySide6 retro SNES desktop shell (`app_main.py`, `exporters.py`, `autochart_engine.py`, `cloud_stem_client.py`, built-in `converter/`, PyInstaller `onedir` spec, and `38`-test UI/backend suite).
* [`ensemble_routing/`](ensemble_routing/) — Orchestral / Ensemble Mode isolated stem routing (`stem_router.py`) and RB3-safe Group-Play Drum Assist (`drum_assist.py`).
* [`tools/`](tools/) — Standalone zero-dependency HTML5 Canvas Chart Sheet Viewer & multi-chart comparator ([`chart_sheet_viewer.py`](tools/chart_sheet_viewer.py), [`chart_sheet_viewer.html`](tools/chart_sheet_viewer.html), [`Launch Chart Sheet Viewer.bat`](tools/Launch%20Chart%20Sheet%20Viewer.bat)).
* [`cloud_worker/`](cloud_worker/) — Optional `$0` Cloud & LAN GPU stem separation helpers ([`7Bit_Rocker_Colab_GPU_Stemmer.ipynb`](cloud_worker/7Bit_Rocker_Colab_GPU_Stemmer.ipynb), BYO [`modal_stem_worker.py`](cloud_worker/modal_stem_worker.py), and `--serve-local` LAN worker; see [`cloud_worker/README.md`](cloud_worker/README.md)).
* [`ARCHITECTURE_MAP.md`](ARCHITECTURE_MAP.md) — Auto-generated 17-module AST dependency & line-range map (`python 7br.py map`).
* [`STATE.md`](STATE.md) — Current `v8.0.0` baseline state baton, architectural guardrails, graveyard rules, and benchmark/triage summary tables.
* [`AutoCharter_BS_Roformer_SW.ipynb`](AutoCharter_BS_Roformer_SW.ipynb) — Resumable Colab T4 GPU `BS-Roformer-SW` 6-stem batch separator notebook (`MyDrive/AutoCharter_Bridge`).
* [`benchmarks/SCOREBOARD.md`](benchmarks/SCOREBOARD.md) — Official Benchmark 2.0 multi-genre benchmark table and linked Stage 3/4/5 CARV scorecards.
* [`benchmarks/DRUM_PLAYABILITY_REPORT.md`](benchmarks/DRUM_PLAYABILITY_REPORT.md) & [`benchmarks/FRET_KEYS_PLAYABILITY_REPORT.md`](benchmarks/FRET_KEYS_PLAYABILITY_REPORT.md) — Automated Drum and Fret/Keys playability & Harmonix gold-standard QA reports (`drum_qa/`, `fret_keys_qa/`).
* [`benchmarks/SCOREBOARD_HISTORY.md`](benchmarks/SCOREBOARD_HISTORY.md) — Chronological progression across versions (`v4.1` -> `v8.0.0`) with archived snapshots in [`benchmarks/history/`](benchmarks/history/).
* [`benchmarks/PLAYTEST_SONGS.md`](benchmarks/PLAYTEST_SONGS.md) & [`benchmarks/PLAYTEST_TRIAGE.md`](benchmarks/PLAYTEST_TRIAGE.md) — Playtest library audit results and ranked YARG playtest triage queue.
* [`addons/ai_song_advisor/`](addons/ai_song_advisor/) — Optional decoupled AI song metadata & routing advisor (`--ai-advise` / `7br.py advise`).
* [`tests/`](tests/) — `334` deterministic unit, CARV auditor, Drum QA, Fret & Keys QA, Human-Feel Coach, gapless album stitcher, local/GPU speedup, Ensemble Mode, DeFormer handoff, and outcome-driven regression tests across `29` test modules (`test_acoustic_blueprint_and_bass_recovery.py`, `test_ai_song_advisor_addon.py`, `test_autocharter.py`, `test_drum_playability_qa.py`, `test_dual_guitar_detection.py`, `test_ensemble_mode_and_drum_assist.py`, `test_fret_keys_qa.py`, `test_human_feel_coach.py`, `test_instrument_rules_and_profiles.py`, `test_local_speedups_and_gpu.py`, `test_loud_wall_and_macro_crescendo.py`, `test_stitch_album_gapless.py`, `test_v563_phase_a_regressions.py`, `test_v564_audit_fixes.py`, `test_v570_cli_audit_cleanup.py`, `test_v570_meter_crowd_playability.py`, `test_v600_refactor_and_riff_lock.py`, `test_v601_vintage_and_pocket_guitar.py`, `test_v611_milestone1_p0_fixes.py`, `test_v611_milestone2_plumbing_and_cache.py`, `test_v611_milestone3_performance.py`, `test_v611_milestone4_meter_and_hygiene.py`, `test_v612_wave1_routing_meter_hygiene.py`, `test_v613_wave2_guitar_lead_sustain.py`, `test_v614_stereo_solo_isolation.py`, `test_v615_playtest_fixes.py`, `test_v700_audit_wave_fixes.py`, `test_v700_licensing_and_provenance.py`, `test_v800_deformer_handoff_and_guards.py`).
* [`requirements.txt`](requirements.txt) & [`requirements-lock.txt`](requirements-lock.txt) — Top-level and exact pinned Conda/pip dependency specifications.
* [`research_report.md`](research_report.md) & [`AGENTS.md`](AGENTS.md) — Playability-First MIR research, official RB3 / C3 / RBN 2.0 authoring specifications, and AI agent engineering rules.
* [`LICENSE`](LICENSE), [`NOTICE`](NOTICE) & [`cloud_worker/LICENSE`](cloud_worker/LICENSE) — GNU AGPLv3 license, Section 7(b) attribution & trademark notices, and MIT license for standalone external GPU workers.

*(Note: Local audio inputs (`Test Songs/`, `Benchmark Songs/`), separated stems (`stems_demucs/`), and compiled chart packages (`Output/`, `Output_Archive/`) are intentionally excluded via [`.gitignore`](.gitignore) to keep the repository lightweight and free of copyrighted media.)*

---

## Chart Provenance & Community Database Protection

To protect manual charting communities and curated databases (such as **Chorus Encore** and **RhythmVerse**) from accidental unedited auto-chart submissions, every chart generated by `7-Bit Rocker` embeds lightweight, idempotent, 100% CARV/Magma/RB3/YARG/Clone Hero-compliant provenance metadata (`stamp_score_provenance` / `extract_midi_provenance` in [`package_song.py`](package_song.py)):

* **`notes.mid` (Track 0, tick `0`):**
  * `M_COPYRIGHT`: `Generated by 7-Bit Rocker (<ver>) | Second Chance Audio LLC | https://github.com/7bitRocker/7BitRocker`
  * `M_TEXT`: `7br_provenance=v1|engine=7-Bit Rocker|ver=<ver>|target=<target>|build=<12-hex-sha256>`
* **`song.ini`:** `charter = 7-Bit Rocker`, `generator = 7-Bit Rocker (<ver>)`, `generator_url = https://github.com/7bitRocker/7BitRocker`, and `provenance_id = 7br:<ver>:<12-hex-sha256>`
* **`notes.chart` (Clone Hero export):** `Charter = "7-Bit Rocker"`

`<build>` is a deterministic 12-hex-char SHA-256 fingerprint computed over sorted playable `(track, tick, pitch, length)` note tuples. It lets reviewers and automated curation tools distinguish raw, unedited auto-charts from charts that have been edited or verified by a human charter (while remaining cooperative metadata rather than DRM).

### Chart Credit & Community Etiquette
The GNU AGPLv3 covers the `7-Bit Rocker` software, **not** the song charts you generate with it—your charts are yours to play, edit, share, or sell. As a courtesy to the community (and to keep curated databases clean), we kindly ask that you leave `generator` / `generator_url` intact in `song.ini` (or credit *"Charted with 7-Bit Rocker — <https://7bitrocker.com>"*) and leave `charter = 7-Bit Rocker` on unedited auto-charts.

---

## License (GNU AGPLv3 + Attribution & Trademark Notice)

**Copyright (C) 2026 Second Chance Audio LLC.**

`7-Bit Rocker` (`AutoCharter`) is free and open-source software licensed exclusively under the **GNU Affero General Public License v3.0 (AGPLv3)** ([`LICENSE`](LICENSE)):
* **Free for Players & Charters:** Download, run, modify, and use `7-Bit Rocker` freely to generate charts (including personal, shared, or commissioned charts).
* **Anti-Wrapper Copyleft (Section 13):** Anyone who distributes a modified version—or offers a modified version over a network (web app, SaaS, or hosted API)—must publish the complete corresponding source code under **GNU AGPLv3**.
* **Attribution & Trademark Notice ([`NOTICE`](NOTICE)):** Under AGPLv3 Section 7(b) & 7(e), forks and hosted derivative services must preserve copyright notices and visibly credit **7-Bit Rocker** (<https://7bitrocker.com>), and must use a distinct product name and logo.
* **MIT-Licensed External GPU Workers:** Standalone BYO remote GPU helpers in [`cloud_worker/`](cloud_worker/) and the companion Colab notebooks are separately licensed under the **MIT License** ([`cloud_worker/LICENSE`](cloud_worker/LICENSE)) and communicate with `7-Bit Rocker` solely out-of-process over HTTP (`.zip`/`.wav`/`.flac`).

Contributions are accepted under GNU AGPLv3 (or MIT for `cloud_worker/` and Colab notebooks) with no commercial CLA required—see [`CONTRIBUTING.md`](CONTRIBUTING.md).

### Unbundled Third-Party Neural Weights & External Tools
* `7-Bit Rocker`'s core instrument compilers are **100% deterministic pure DSP** (not trained on community rhythm-game charts).
* **No neural network weights are bundled in this repository or desktop installer.** Optional runtime helpers remain separate under their respective upstream licenses:
  * **`Meta DeFormer`** (12-stem separation) by **Or Tal & Yossi Adi / Meta FAIR** — **`CC-BY-NC 4.0`** for personal, non-commercial use ([GitHub](https://github.com/facebookresearch/DeFormer) &middot; [Hugging Face access form](https://huggingface.co/facebook/DeFormer) &middot; [License](https://creativecommons.org/licenses/by-nc/4.0/)). Gated behind Meta's Hugging Face form; runs strictly on the user's own external GPU worker using their personal `HF_TOKEN`.
  * **`Demucs`** (`htdemucs_6s` / `htdemucs_ft`): MIT-licensed code; pre-trained MUSDB-trained weights are restricted to **non-commercial research/personal use** (per upstream `facebookresearch/demucs` issues [#327](https://github.com/facebookresearch/demucs/issues/327) and [#384](https://github.com/facebookresearch/demucs/issues/384)).
  * **`BS-Roformer-SW`**, **`torchaudio MMS_FA`** (`CC-BY-NC 4.0` weights), **`ADTOF-PyTorch`** (`CC-BY-NC-SA 4.0` weights), **`DrumScript`**, **`Transkun`**, **`faster-whisper`** (MIT), and external CLI binaries (`ffmpeg`/`ffprobe`).
* See [`NOTICE`](NOTICE) for the complete attribution, trademark, and third-party dependency breakdown.
