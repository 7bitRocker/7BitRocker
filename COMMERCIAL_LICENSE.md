# Dual-Licensing & Commercial Licensing (`7-Bit Rocker` / `AutoCharter`)

**Copyright (C) 2026 Second Chance Audio LLC. All rights reserved.**

`7-Bit Rocker` (`AutoCharter`) is available under a **dual-licensing model** designed to give the rhythm-game community free, open-source access to run, study, and improve the pipeline while preserving commercial licensing rights for **Second Chance Audio LLC**.

---

## 1. Two Licensing Options

### Option 1: Open-Source Community Tier — GNU GPLv3
* **License File:** [`LICENSE`](LICENSE) (GNU General Public License, Version 3)
* **Who It's For:** Individual charters, rhythm-game hobbyists, researchers, and open-source contributors.
* **Key Terms:** You may freely download, run, modify, and redistribute `7-Bit Rocker` under the terms of the **GNU GPLv3**. Any modified version or combined software application that incorporates `7-Bit Rocker` and is distributed or conveyed to others must also be licensed in full under the **GNU GPLv3**, with complete source code made available.

### Option 2: Commercial / Enterprise Proprietary License
* **Licensor:** Second Chance Audio LLC
* **Who It's For:** Studios, game developers, music tools, SaaS platforms, or commercial products that wish to embed or integrate `7-Bit Rocker`'s DSP charting engine into closed-source, proprietary, or commercially distributed software **without** GPLv3 copyleft disclosure obligations.
* **Key Terms:** Granted exclusively via a separate written commercial agreement with Second Chance Audio LLC.

---

## 2. Clean-Room Pure-DSP Engine Architecture

`7-Bit Rocker`'s core instrument compilers and playability/auditing modules—[`guitar_charter.py`](guitar_charter.py), [`bass_charter.py`](bass_charter.py), [`keys_and_synths.py`](keys_and_synths.py), [`tempo_and_drums.py`](tempo_and_drums.py), [`difficulty_reducer.py`](difficulty_reducer.py), [`human_feel_coach.py`](human_feel_coach.py), [`auditor.py`](auditor.py), and [`package_song.py`](package_song.py)—are **100% deterministic signal processing (DSP) and combinatorial optimization** algorithms built on permissively licensed core libraries (`numpy`, `scipy`, `librosa`, `soundfile` Python bindings, `pytakt`, `mido`, `requests` — BSD / MIT / ISC / Apache-2.0).

* **Zero Training on Community Charts:** The charting algorithms in this repository are rule-based DSP, spectral/CQT analysis, and Viterbi dynamic-programming solvers—they are **not** neural networks trained on community-authored Clone Hero, YARG, or Rock Band charts.
* **No GPL-Only Metadata Libraries:** Audio tag and duration probing uses external `ffprobe` CLI calls rather than GPL-licensed Python taggers (`mutagen` is not used).

---

## 3. Unbundled Third-Party Neural Weights & Optional Tools

This repository contains **zero bundled neural network weights or checkpoints**. Any optional third-party AI/ML models used for stem separation, lyric alignment, or external MIDI pre-transcription are **unbundled**: end users obtain or invoke them separately at runtime under each upstream author's own license.

| Component | Role in Pipeline | Upstream Code / Weights License | Commercial / Clean-Room Status |
| :--- | :--- | :--- | :--- |
| **`Demucs`** (`htdemucs_6s` / `htdemucs_ft`) | Optional Stage 1 stem separation | MIT code; third-party model weights | Downloaded at runtime if user runs Demucs; unbundled |
| **`BS-Roformer-SW`** (`modal_stem_worker.py` / Colab) | Optional 6-stem separation | Third-party `audio-separator` / model weights | User-run externally on BYO GPU / Colab; unbundled |
| **`Meta DeFormer`** (`deformer_m` / `deformer_paper_adv`) | Optional BYO Remote GPU 12-stem separation | **CC-BY-NC 4.0** (Meta FAIR code & weights) | **Strictly opt-in & unbundled**; user-hosted on private Modal/LAN GPU; disabled in Commercial Edition |
| **`torchaudio` `MMS_FA`** | Optional Stage 5 CTC lyric alignment | BSD code; **CC-BY-NC 4.0** weights | Non-commercial weights; commercial licensees use `.lrc`/DSP or cleared aligners |
| **`ADTOF-PyTorch`** (`adtof-pytorch`) | Optional drum MIDI pre-transcriber | Derivative of ADTOF (**CC-BY-NC-SA 4.0** dataset/weights) | **Strictly optional & unbundled** (`AUTOCHARTER_USE_ADTOF=0` disables; pure-DSP drum engine active) |
| **`DrumScript` / `Transkun`** | Optional external drum / piano MIDI tools | External third-party tools | Strictly optional subprocesses; pure-DSP compilers work without them |
| **`faster-whisper`** | Optional Tier 3 lyric transcription | MIT code; upstream Whisper weights | Strictly optional; unbundled |

Commercial licensees either supply their own commercially cleared stem-separation / alignment models or operate `7-Bit Rocker`'s pure-DSP charting compilers directly on licensed stems and `.lrc` lyric files.

---

## 4. External CLI Tools & Dynamic LGPL / MPL Dependencies

* **`ffmpeg` & `ffprobe`:** Invoked solely as external command-line subprocesses for audio transcoding, probing, and album art extraction—never statically linked into `7-Bit Rocker`. Commercial integrators must supply an LGPL-compliant `ffmpeg`/`ffprobe` build (without `--enable-gpl` / `--enable-nonfree` codecs) or configure their own audio encoder.
* **Dynamic Weak-Copyleft Python Dependencies:** Core audio I/O and resampling transitively use `libsndfile` (LGPL-2.1, via `soundfile`) and `soxr` (LGPL-2.1-or-later, via `librosa`), and optional hyphenation uses `pyphen` (tri-licensed GPLv2+ / LGPLv2.1+ / MPL 1.1, with a pure-Python fallback). Commercial distributors packaging standalone binaries must preserve standard LGPL/MPL attribution notices and dynamic linking requirements.

---

## 5. Output Provenance Metadata

Compiled packages embed lightweight, non-intrusive provenance metadata in:
* **`notes.mid` (Track 0):** Standard SMF Copyright (`M_COPYRIGHT`) and Text (`M_TEXT`, `7br_provenance=v1|...`) meta events at tick `0` (100% compliant with RB3 / Magma / CARV / YARG / Clone Hero).
* **`song.ini`:** `generator`, `generator_url`, and `provenance_id` keys inside `[song]`.

---

## 6. Contributor License Agreement (CLA) Notice

To preserve the ability to offer `7-Bit Rocker` under both **GNU GPLv3** and **Commercial Licenses**, external contributors submitting pull requests or patches must agree to a Contributor License Agreement (CLA) granting **Second Chance Audio LLC** the non-exclusive right to re-license contributed changes under both tiers.

---

## 7. Commercial Licensing Inquiries

To request a commercial/enterprise license, OEM integration terms, or custom DSP charting support, contact:
* **Entity:** Second Chance Audio LLC
* **Project:** `7-Bit Rocker` (`AutoCharter`) — <https://github.com/aeburger30/7BitRocker>

*(Disclaimer: This document describes the project's licensing policy and technical dependency boundaries and does not constitute formal legal advice.)*
