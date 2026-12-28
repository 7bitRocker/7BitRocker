# 7-Bit Rocker (7BR) — Retro SNES Desktop App

**"Chart Less, Rock More"** — *"The Last Bit is Up to You"*

PySide6 retro 16-bit desktop frontend for **AutoCharter `v8.0.0`**, featuring multi-platform exports (**YARG Folder**, **Clone Hero + Moonscraper `.chart`**, **Single-File `.sng`**, and **Rock Band 3 Authoring Pack**), a built-in offline **Format Converter (`3. CONVERTER` — 7-Bit Mixer)** for batch conversion between YARG, Clone Hero, `.sng`, and RB3 Single CON packages (unencrypted MOGG only), closed-loop Auto-Dial, windowed console & subprocess guards, and instant-boot `onedir` Windows packaging.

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

Outputs both a portable `.zip` and (when Inno Setup 6 is installed) a one-click Windows Setup `.exe` installer (`7-Bit-Rocker-Setup-v<ver>-win64.exe`):

```powershell
.\desktop_app\build_release.ps1                     # Full GPLv3 community edition (ZIP + Setup .exe)
.\desktop_app\build_release.ps1 -Edition commercial # Clean-room pure-DSP commercial edition
.\desktop_app\build_release.ps1 -InstallerOnly      # Build Setup .exe from existing release ZIP
.\desktop_app\build_release.ps1 -SkipInstaller      # Build portable ZIP only
```
