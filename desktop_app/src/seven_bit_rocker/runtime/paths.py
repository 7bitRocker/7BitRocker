"""Asset resolution (PyInstaller sys._MEIPASS-safe), repo root discovery, and audio/stem inspection."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".ogg", ".flac", ".m4a"}
)
SUPPORTED_LYRIC_EXTENSIONS: frozenset[str] = frozenset({".lrc", ".txt"})

INSTRUMENT_KEYS: tuple[str, ...] = ("guitar", "bass", "drums", "keys", "vocals")
INSTRUMENT_LABELS: dict[str, str] = {
    "guitar": "Guitar",
    "bass": "Bass",
    "drums": "Drums",
    "keys": "Keys",
    "vocals": "Vocals",
}

_STEM_PATTERNS: dict[str, re.Pattern[str]] = {
    "guitar": re.compile(
        r"^(?!.*(?:vocal|vox|voice|sing|harm|choir)).*(?:guitar|gtr|(?:^|[\s_.-])(?:lead|rhythm)(?:$|[\s_.-]))",
        re.IGNORECASE,
    ),
    "bass": re.compile(
        r"^(?!.*(?:drum|kick|perc|kit)).*(?:\bbass\b|(?:^|[\s_.-])bass(?:$|[\s_.-])|sub_bass)",
        re.IGNORECASE,
    ),
    "drums": re.compile(r"(drum|perc|kit|\bkick\b|(?:^|[\s_.-])kick(?:$|[\s_.-]))", re.IGNORECASE),
    "keys": re.compile(r"(key|piano|synth|organ|strings|brass|other)", re.IGNORECASE),
    "vocals": re.compile(r"(vocal|vox|voice|sing|harm|choir)", re.IGNORECASE),
}

_STEM_MATCH_ORDER: tuple[str, ...] = ("vocals", "drums", "keys", "bass", "guitar")


def project_root() -> Path:
    """Resolve the desktop_app runtime root (containing assets/), supporting PyInstaller & dev."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    # desktop_app/src/seven_bit_rocker/runtime/paths.py -> desktop_app/ is 3 parents up
    return Path(__file__).resolve().parents[3]


def autocharter_repo_root() -> Path:
    """Resolve the root directory containing the 17 AutoCharter pipeline modules (`autocharter.py`)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass)
        if (cand / "autocharter.py").is_file():
            return cand
    # In unified repo layout, C:\AutoCharter is parent of desktop_app/
    desktop_dir = Path(__file__).resolve().parents[3]
    parent_repo = desktop_dir.parent
    if (parent_repo / "autocharter.py").is_file():
        return parent_repo
    return desktop_dir


def local_appdata_root() -> Path:
    """Return writable local cache/model directory under %LOCALAPPDATA% or ~/.cache."""
    local_app = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    if local_app:
        return Path(local_app) / "7-Bit Rocker"
    return Path.home() / ".cache" / "7-Bit Rocker"


def asset_path(*relative_parts: str) -> Path:
    """Resolve a bundled file under assets/ in both dev and compiled .exe environments."""
    return project_root() / "assets" / Path(*relative_parts)


def _discover_sidecar_lyrics(target_path: Path) -> Path | None:
    """Find an adjacent `.lrc` (preferred) or `.txt` lyric file matching `target_path`."""
    if target_path.is_file():
        parent = target_path.parent
        stem = target_path.stem
        for ext in (".lrc", ".txt"):
            cand = parent / f"{stem}{ext}"
            if cand.is_file() and not cand.name.upper().startswith(("README", "UI_PREVIEW", "AUDIT")):
                return cand
    elif target_path.is_dir():
        for ext in (".lrc", ".txt"):
            matches = sorted(
                p
                for p in target_path.iterdir()
                if p.is_file()
                and p.suffix.lower() == ext
                and not p.name.upper().startswith(("README", "UI_PREVIEW", "AUDIT", "LICENSE"))
            )
            if matches:
                return matches[0]
    return None


@dataclass(frozen=True)
class InputSourceInfo:
    """Normalized description of a loaded full-mix audio file or pre-split stems folder."""

    path: Path
    mode: str  # "full_mix" or "stems_folder"
    display_name: str
    detected_stems: dict[str, Path] = field(default_factory=dict)
    extra_audio_files: list[Path] = field(default_factory=list)
    detected_lyrics: Path | None = None
    origin_path: Path | None = None

    @property
    def is_stems(self) -> bool:
        return self.mode == "stems_folder"

    @property
    def audio_file_count(self) -> int:
        if self.mode == "full_mix":
            return 1
        return len(self.detected_stems) + len(self.extra_audio_files)


def _unpack_stem_pack_zip_to_cache(zip_path: Path) -> tuple[Path, str]:
    """Unpack a `<Song>_7BR_Stems.zip` archive into local cache and return `(extracted_dir, clean_title)`."""
    import hashlib
    import shutil
    import zipfile

    st = zip_path.stat()
    key_raw = f"{str(zip_path).lower()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
    digest = hashlib.sha256(key_raw).hexdigest()[:10]
    raw_stem = re.sub(r"(?i)[_-]?7br[_-]?stems$", "", zip_path.stem).strip(" _-") or zip_path.stem
    safe_folder = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_stem)[:40].strip("_") or "stem_pack"
    dest_dir = local_appdata_root() / "cache" / "stem_packs" / f"{safe_folder}_{digest}"

    existing_audio = (
        [p for p in dest_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS]
        if dest_dir.is_dir()
        else []
    )
    if not existing_audio:
        tmp_dir = dest_dir.parent / f".{dest_dir.name}.tmp_{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        resolved_tmp = tmp_dir.resolve()
        allowed_exts = set(SUPPORTED_AUDIO_EXTENSIONS) | {".json", ".lrc", ".txt", ".mid"}
        found_audio = 0
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                for zi in zf.infolist():
                    if zi.is_dir():
                        continue
                    parts = [
                        pt
                        for pt in zi.filename.replace("\\", "/").split("/")
                        if pt and pt not in (".", "..")
                    ]
                    if not parts or parts[0].startswith("__MACOSX"):
                        continue
                    leaf = parts[-1]
                    if leaf.startswith("."):
                        continue
                    ext_low = Path(leaf).suffix.lower()
                    if ext_low not in allowed_exts:
                        continue
                    out_p = (resolved_tmp / leaf).resolve()
                    if out_p.parent != resolved_tmp:
                        raise ValueError(f"Unsafe archive entry rejected: {zi.filename}")
                    with zf.open(zi, "r") as src_f, open(out_p, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    if ext_low in SUPPORTED_AUDIO_EXTENSIONS:
                        found_audio += 1
        except zipfile.BadZipFile as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise ValueError(f"Corrupt or unreadable ZIP stem pack: {zip_path.name}") from exc

        if found_audio == 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
            raise ValueError(
                f"No audio stems found inside '{zip_path.name}'. Expected a Stem Pack ZIP containing {supported}."
            )
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        tmp_dir.rename(dest_dir)

    return dest_dir, raw_stem


def inspect_input_path(raw_path: str | Path) -> InputSourceInfo:
    """Validate and classify a dropped or browsed audio file, stems folder, or `.zip` stem pack."""
    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise ValueError(f"Path does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() == ".zip":
            unpacked_dir, clean_title = _unpack_stem_pack_zip_to_cache(path)
            dir_info = inspect_input_path(unpacked_dir)
            sidecar_lyr = dir_info.detected_lyrics or _discover_sidecar_lyrics(path)
            return InputSourceInfo(
                path=dir_info.path,
                mode="stems_folder",
                display_name=f"{clean_title} (Stem Pack ZIP)",
                detected_stems=dir_info.detected_stems,
                extra_audio_files=dir_info.extra_audio_files,
                detected_lyrics=sidecar_lyr,
                origin_path=path,
            )
        if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
            raise ValueError(
                f"Unsupported file format '{path.suffix or '(none)'}'. Supported: {supported} (or Stem Pack .zip)"
            )
        return InputSourceInfo(
            path=path,
            mode="full_mix",
            display_name=path.name,
            detected_lyrics=_discover_sidecar_lyrics(path),
        )

    if path.is_dir():
        audio_files = sorted(
            p
            for p in path.iterdir()
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
            and not p.name.lower().startswith("mix_padded")
        )
        if not audio_files:
            supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
            raise ValueError(
                f"No audio stems found in '{path.name}'. Drop a folder containing {supported} files."
            )

        # Prefer dedicated piano/keys/synth files before falling back to `other.*` for Keys
        detected: dict[str, Path] = {}
        extras: list[Path] = []
        other_candidates: list[Path] = []
        explicit_keys_re = re.compile(r"(key|piano|synth|organ)", re.IGNORECASE)

        for audio_file in audio_files:
            stem_name = audio_file.stem
            low_stem = stem_name.lower()
            if low_stem in ("other", "03_other", "other_with_piano"):
                other_candidates.append(audio_file)
                continue

            matched_key: str | None = None
            for key in _STEM_MATCH_ORDER:
                if key == "keys":
                    if key not in detected and explicit_keys_re.search(stem_name):
                        matched_key = key
                        break
                elif key not in detected and _STEM_PATTERNS[key].search(stem_name):
                    matched_key = key
                    break
            if matched_key:
                detected[matched_key] = audio_file
            else:
                extras.append(audio_file)

        for other_f in other_candidates:
            if "keys" not in detected:
                detected["keys"] = other_f
            else:
                extras.append(other_f)

        return InputSourceInfo(
            path=path,
            mode="stems_folder",
            display_name=path.name,
            detected_stems=detected,
            extra_audio_files=extras,
            detected_lyrics=_discover_sidecar_lyrics(path),
        )

    raise ValueError(f"Unsupported path type: {path}")


def default_output_dir_for_input(raw_path: str | Path) -> Path:
    """Compute a clean default output subfolder right next to the input file or stems folder."""
    path = Path(raw_path).expanduser().resolve()
    if path.is_dir():
        base_name = path.name
        parent = path.parent
    else:
        base_name = path.stem
        if path.suffix.lower() == ".zip":
            base_name = re.sub(r"(?i)[_-]?7br[_-]?stems$", "", base_name).strip(" _-") or base_name
        parent = path.parent

    safe_name = re.sub(r'[<>:"/\\|?*]+', "_", base_name).strip(" .") or "7br_track"
    return parent / f"{safe_name} [7BR]"
