# 7-Bit Rocker (7BR) — Retro SNES Desktop App

**"Chart Less, Rock More"** — *"The Last Bit is Up to You"*

PySide6 retro 16-bit desktop frontend for **AutoCharter `v7.0.0`**, featuring multi-platform exports (**YARG Folder**, **Clone Hero + Moonscraper `.chart`**, **Single-File `.sng`**, and **Rock Band 3 Authoring Pack**), closed-loop Auto-Dial, windowed console & subprocess guards, and instant-boot `onedir` Windows packaging.

## Quick Start

```powershell
# Launch via the unified AutoCharter CLI (from repository root):
python 7br.py gui
python 7br.py gui --skip-intro

# Or run directly:
python desktop_app\app_main.py --skip-intro
```

## Running Tests

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
pytest -v desktop_app\tests
```

## Building a Standalone Windows Release

```powershell
.\desktop_app\build_release.ps1                     # Full GPLv3 community edition (onedir)
.\desktop_app\build_release.ps1 -Edition commercial # Clean-room pure-DSP commercial edition
```
