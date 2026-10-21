# AutoCharter — Agent & Project Context

## Environment & Hardware
- **Python Interpreter**: `C:\Users\aebur\miniconda3\envs\autocharter\python.exe` (Conda env: `autocharter`)
- **CPU**: AMD Ryzen 7 8745HS (8 Cores / 16 Threads, AVX-512 support; use `-j 8` for CPU multiprocessing)
- **GPU**: AMD Radeon 780M iGPU (accelerated via `onnxruntime-directml`)

## Architecture
- **Pipeline**: 100% deterministic offline symbolic audio-to-chart pipeline.
- **Active Pipeline Files** (root workspace):
  - `autocharter.py` — Interactive CLI wizard & batch pipeline orchestrator (Demucs separation + Stages 2–4)
  - `tempo_and_drums.py` — Stage 2: Beat grid extraction (`.npz`), Track 0 dynamic tempo conductor, and multiband Pro Drums
  - `guitar_and_bass.py` — Stage 3: Melodic CQT transcription (`PART GUITAR`, `PART BASS`, `PART KEYS`), 5-lane mapping, and SMF export
  - `difficulty_reducer.py` — Rule-based RB3 difficulty reducer (Hard, Medium, Easy) for 5-lane Guitar/Bass, Keys, and Drums
  - `package_song.py` — Stage 4: Drum Fills, `EVENTS` & `BEAT` tracks, `.ogg` stem encoding, and `song.ini` packaging
- **Legacy Directory (`legacy/`)**: Contains inactive early prototypes (`chart_compiler.py`, `auto_charter.py`, `vibe_prototype.py`). Ignore `legacy/` unless explicitly requested.
- **Core Libraries**:
  - `librosa` — audio loading, beat tracking, onset detection, spectral analysis
  - `scipy` — zero-phase Butterworth filtering (`scipy.signal.butter` + `sosfiltfilt`), signal processing
  - `numpy` — vectorized numerical operations, grid interpolation, `.npz` serialization
  - `pytakt` (`1.2.2` with `cmidiio`) — symbolic music representation, EventList/NoteEvent construction, tempo maps, Format-1 Standard MIDI File (`.mid`) export

## MIDI Specification (`notes.mid`)
- **Format**: Format-1 Standard MIDI File (SMF)
- **Resolution**: `480` ticks per beat (quarter note = `480` ticks, 16th note = `120` ticks)
- **Track Layout**:
  - `tk=0`: Conductor Track (tempo map, time signatures, track name meta events)
  - `tk=1, ch=1`: `PART GUITAR`
  - `tk=2, ch=2`: `PART BASS`
  - `tk=3, ch=10`: `PART DRUMS`
- **5-Lane Expert Gem Pitches**:
  - `96` (C7): Lane 1 (Green / Kick)
  - `97` (C#7): Lane 2 (Red / Snare)
  - `98` (D7): Lane 3 (Yellow / Hi-Hat)
  - `99` (D#7): Lane 4 (Blue)
  - `100` (E7): Lane 5 (Orange)

## Audio Stems (`01 - Agape`)
- **Demucs 6-Stem (`htdemucs_6s`)**: `C:\AutoCharter\stems_demucs\htdemucs_6s\01 - Agape\`
- **UVR5 Stems**: `C:\AutoCharter\stems_uvr5\`
