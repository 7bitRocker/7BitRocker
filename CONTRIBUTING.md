# Contributing to 7-Bit Rocker (`AutoCharter`)

Thank you for your interest in contributing to **7-Bit Rocker**! Whether you are reporting a bug, tuning playability rules, or submitting a pull request, please follow the guidelines below.

---

## 1. Reporting Bugs & Opening Issues

Before opening a bug report or pull request:
1. Run `python 7br.py doctor` to verify your local environment, external binaries (`ffmpeg`, `ffprobe`), and the acyclic module DAG (`0` import cycles).
2. Include the song characteristics (BPM, meter, mono/stereo, stem source such as `htdemucs_6s`, `BS-Roformer-SW`, or studio multitracks) and the `v<major>.<minor>.<patch>` engine/app version.
3. For chart quality issues, share the relevant section of `CHARTER_NOTES.md`, `drum_qa` / `fret_keys_qa` output, or exact bar/timestamp — **do not upload copyrighted audio files**.

---

## 2. Pull Requests & Verification

1. Fork the repository and create a topic branch from `main`.
2. Keep changes focused and preserve the strictly acyclic module architecture (`python 7br.py doctor`).
3. Add or update deterministic regression tests under `tests/` or `desktop_app/tests/`.
4. Run the test suite before submitting:
   ```powershell
   pytest -q
   ```

---

## 3. License & Contributions (GNU AGPLv3)

**Copyright (C) 2026 Second Chance Audio LLC.**

`7-Bit Rocker` is free and open-source software licensed exclusively under the **GNU Affero General Public License v3.0 (AGPLv3)** ([`LICENSE`](LICENSE)), with additional attribution and trademark notices in [`NOTICE`](NOTICE). Standalone remote GPU worker helpers under `cloud_worker/` and the companion Colab notebooks are separately licensed under the **MIT License** ([`cloud_worker/LICENSE`](cloud_worker/LICENSE)).

By submitting a pull request, patch, or other contribution to this repository:
- You retain copyright ownership of your own original contribution.
- You agree that your contribution will be licensed under the **GNU AGPLv3** ([`LICENSE`](LICENSE)) for the main project (or the **MIT License** for standalone helpers in `cloud_worker/` and Colab notebooks), with **no commercial/proprietary CLA required**.
- You confirm that your contribution is your own original work (or that you have the right to submit it under these terms) and does not incorporate license-incompatible third-party code or model weights.

---

## 4. No Copyrighted Media & Clean-Room DSP Rules

- **Never commit copyrighted media:** Do not commit commercial MP3/FLAC/WAV audio files, separated stems, compiled copyrighted song charts, or personal API keys / `.env` files.
- **No bundled neural weights:** Do not commit pre-trained neural network weights or checkpoints (especially non-commercial or `CC-BY-NC` weights such as `Demucs`, `Meta DeFormer`, `MMS_FA`, or `ADTOF-PyTorch`). Optional runtime helpers remain unbundled.
- **Playability-first deterministic core:** Core instrument compilers (`guitar_charter.py`, `bass_charter.py`, `keys_and_synths.py`, `tempo_and_drums.py`, `difficulty_reducer.py`) must remain deterministic pure-DSP / combinatorial algorithms with zero training on community-authored rhythm-game charts.
