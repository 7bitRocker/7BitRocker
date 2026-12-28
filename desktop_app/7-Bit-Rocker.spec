# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build specification for 7-Bit Rocker Desktop App (`AutoCharter v8.0.0`).

Defaults to `onedir` mode (`SEVENBR_BUNDLE_MODE=onedir`) for instant (<1s) desktop startup,
and supports `SEVENBR_EDITION=full` (default GPLv3 community release with Demucs & MMS_FA)
or `SEVENBR_EDITION=commercial` (clean-room pure-DSP OEM edition).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

DESKTOP_ROOT = Path(SPECPATH).resolve()
REPO_ROOT = DESKTOP_ROOT.parent
SRC_DIR = DESKTOP_ROOT / "src"
ASSETS_DIR = DESKTOP_ROOT / "assets"
ICON_FILE = ASSETS_DIR / "icons" / "7br_icon.ico"

for _p in (SRC_DIR, DESKTOP_ROOT, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import seven_bit_rocker  # noqa: E402, F401  (preloads System32 ICU in Conda envs)

BUNDLE_MODE = os.environ.get("SEVENBR_BUNDLE_MODE", "onedir").strip().lower()
EDITION = os.environ.get("SEVENBR_EDITION", "full").strip().lower()

datas: list[tuple[str, str]] = [
    (str(ASSETS_DIR), "assets"),
]
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = collect_submodules("seven_bit_rocker") + [
    # Explicit Pillow image plugins for Converter cover-art / png_xbox encoding
    # (avoid collect_submodules("PIL") so excluded tkinter/PyQt adapters are not pulled in).
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.PngImagePlugin",
    "PIL.JpegImagePlugin",
    "PIL.BmpImagePlugin",
    "PIL.WebPImagePlugin",
]

# Explicitly collect essential PySide6 Qt plugins (Conda-forge ICU shadowing can cause
# PyInstaller's isolated hook subprocess to miss QLibraryInfo.PluginsPath).
_pyside_spec = importlib.util.find_spec("PySide6")
if _pyside_spec is not None and _pyside_spec.origin:
    _pyside_dir = Path(_pyside_spec.origin).resolve().parent
    _plugins_root = _pyside_dir / "plugins"
    _SKIP_QT_PLUGINS = ("ffmpegmediaplugin", "qpdf", "qsvg", "qtvirtualkeyboard")
    for _plugin_sub in ("platforms", "styles", "imageformats", "multimedia", "tls"):
        _sub_dir = _plugins_root / _plugin_sub
        if _sub_dir.is_dir():
            for _dll in sorted(_sub_dir.glob("*.dll")):
                if not _dll.name.lower().startswith(_SKIP_QT_PLUGINS):
                    binaries.append((str(_dll), f"PySide6/plugins/{_plugin_sub}"))

# Bundle the 17 acyclic root AutoCharter modules + chart_hints.json
_AUTOCHARTER_MODULES = (
    "7br",
    "autocharter",
    "charting_rules_and_profiles",
    "human_feel_coach",
    "tempo_and_drums",
    "guitar_charter",
    "bass_charter",
    "guitar_and_bass",
    "keys_and_synths",
    "difficulty_reducer",
    "fetch_instruments",
    "fetch_lyrics",
    "vocals_and_harmonies",
    "package_song",
    "auditor",
    "scoreboard_reporter",
    "stitch_album",
)
for mod_name in _AUTOCHARTER_MODULES:
    mod_file = REPO_ROOT / f"{mod_name}.py"
    if mod_file.is_file():
        datas.append((str(mod_file), "."))
        if mod_name != "7br":
            hiddenimports.append(mod_name)

_ensemble_pkg_dir = REPO_ROOT / "ensemble_routing"
if _ensemble_pkg_dir.is_dir():
    datas.append((str(_ensemble_pkg_dir), "ensemble_routing"))
    hiddenimports.extend(collect_submodules("ensemble_routing"))

hints_json = REPO_ROOT / "chart_hints.json"
if hints_json.is_file():
    datas.append((str(hints_json), "."))

# Bundle edition-appropriate license texts into root of distribution
if EDITION == "commercial":
    comm_lic = REPO_ROOT / "COMMERCIAL_LICENSE.md"
    if comm_lic.is_file():
        datas.append((str(comm_lic), "."))
else:
    gpl_lic = REPO_ROOT / "LICENSE"
    if gpl_lic.is_file():
        datas.append((str(gpl_lic), "."))


def _is_gpl_tainted_ffmpeg(exe_path: str) -> bool:
    """Return True if `ffmpeg`/`ffprobe -version` reports `--enable-gpl` or `--enable-nonfree`."""
    try:
        res = subprocess.run(
            [exe_path, "-version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=10,
            check=False,
        )
        banner = (res.stdout or b"").decode("utf-8", errors="replace").lower()
        return ("--enable-gpl" in banner) or ("--enable-nonfree" in banner)
    except Exception:
        return True


# Bundle external ffmpeg.exe & ffprobe.exe into bin/ if available (LGPL-verified in commercial builds)
for cli_tool in ("ffmpeg", "ffprobe"):
    resolved_cli = shutil.which(cli_tool)
    if resolved_cli and Path(resolved_cli).is_file():
        if EDITION == "commercial" and os.environ.get("SEVENBR_ALLOW_GPL_FFMPEG") != "1":
            if _is_gpl_tainted_ffmpeg(resolved_cli):
                print(
                    f"[7BR spec] Skipping GPL/nonfree {cli_tool} in commercial build: {resolved_cli} "
                    "(provide an LGPL-only FFmpeg build on PATH to bundle in commercial releases)."
                )
                continue
        print(f"[7BR spec] Bundling external audio CLI into bin/: {resolved_cli}")
        binaries.append((resolved_cli, "bin"))

# Core DSP & Symbolic MIDI hooks (always collected when installed)
_CORE_PACKAGES = ("numpy", "scipy", "soundfile", "librosa", "pytakt", "mido", "pyphen", "requests")
_FULL_EDITION_PACKAGES = ("torch", "torchaudio", "demucs")
_PACKAGES_TO_COLLECT = (
    _CORE_PACKAGES if EDITION == "commercial" else (*_CORE_PACKAGES, *_FULL_EDITION_PACKAGES)
)

for pkg in _PACKAGES_TO_COLLECT:
    if importlib.util.find_spec(pkg) is not None:
        print(f"[7BR spec] Collecting package hooks ({EDITION} edition): {pkg}")
        datas += collect_data_files(pkg)
        binaries += collect_dynamic_libs(pkg)
        hiddenimports += collect_submodules(pkg)
        if pkg == "soundfile" and importlib.util.find_spec("_soundfile_data") is not None:
            datas += collect_data_files("_soundfile_data")
            binaries += collect_dynamic_libs("_soundfile_data")
            hiddenimports.append("_soundfile_data")
    else:
        print(f"[7BR spec] Skipping optional package (not installed): {pkg}")

excludes = [
    "PyQt5",
    "PyQt6",
    "PySide2",
    "pygame",
    "tkinter",
    "matplotlib",
    "adtof_pytorch",  # Strictly unbundled per COMMERCIAL_LICENSE.md
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DAnimation",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuick3D",
    "PySide6.QtQml",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtMultimediaQuick",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSerialBus",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtTextToSpeech",
    "PySide6.QtVirtualKeyboard",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtNetworkAuth",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
    "PySide6.QtDBus",
]

if EDITION == "commercial":
    excludes.extend(["torch", "torchaudio", "demucs", "faster_whisper"])

a = Analysis(
    [str(DESKTOP_ROOT / "app_main.py")],
    pathex=[str(REPO_ROOT), str(DESKTOP_ROOT), str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(DESKTOP_ROOT / "rthook_win_icu.py")],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

_DROP_BINARY_PREFIXES = (
    "icuuc",
    "icuin",
    "icudt",
    "qt6webengine",
    "qt6quick",
    "qt6qml",
    "qt63d",
    "qt6pdf",
    "qt6multimediawidgets",
    "qt6multimediaquick",
    "ffmpegmediaplugin",
    "qt6charts",
    "qt6graphs",
    "qt6designer",
    "qt6sql",
    "qt6bluetooth",
    "qt6positioning",
    "qt6location",
    "qt6sensors",
    "qt6serial",
    "qt6opengl",
    "qt6svg",
    "qt6test",
    "qt6xml",
    "qt6virtualkeyboard",
    "qt6shadertools",
    "opengl32sw",
    "d3dcompiler",
)

a.binaries = [
    entry
    for entry in a.binaries
    if not Path(entry[0]).name.lower().startswith(_DROP_BINARY_PREFIXES)
]

pyz = PYZ(a.pure)

if BUNDLE_MODE == "onedir":
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="7-Bit-Rocker",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        icon=str(ICON_FILE),
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="7-Bit-Rocker",
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="7-Bit-Rocker",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        icon=str(ICON_FILE),
    )
