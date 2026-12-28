"""Asset resolution (PyInstaller sys._MEIPASS-safe), repo root discovery, and audio/stem inspection."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".ogg", ".flac", ".m4a"}
)
SUPPORTED_LYRIC_EXTENSIONS: frozenset[str] = frozenset({".lrc", ".txt"})
STITCHED_ALBUM_MARKER: str = ".7br_stitched_album"

_SINGLE_COMPILED_ERROR: str = (
    "Select a folder containing at least 2 charted tracks "
    "(or drop 2+ charted song folders / .sng files) to stitch a continuous album."
)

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
    """Normalized description of a loaded full-mix file, stems folder, or album/batch folder."""

    path: Path
    mode: str  # "full_mix", "stems_folder", "album_folder", "compiled_package", or "compiled_album"
    display_name: str
    detected_stems: dict[str, Path] = field(default_factory=dict)
    extra_audio_files: list[Path] = field(default_factory=list)
    detected_lyrics: Path | None = None
    origin_path: Path | None = None
    batch_items: tuple[InputSourceInfo, ...] = ()

    @property
    def is_stems(self) -> bool:
        return self.mode == "stems_folder"

    @property
    def is_batch(self) -> bool:
        return self.mode == "album_folder" and len(self.batch_items) > 0

    @property
    def is_compiled_album(self) -> bool:
        return self.mode == "compiled_album" and len(self.batch_items) >= 2

    @property
    def track_count(self) -> int:
        return len(self.batch_items) if (self.is_batch or self.is_compiled_album) else 1

    @property
    def audio_file_count(self) -> int:
        if self.is_batch or self.is_compiled_album:
            return len(self.batch_items)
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


def _natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    """Sort filenames naturally so Track 2 precedes Track 10."""
    return [
        (0, int(tok)) if tok.isdigit() else (1, tok.lower())
        for tok in re.split(r"(\d+)", path.name)
        if tok
    ]


_KNOWN_AUX_STEM_RE = re.compile(
    r"(?:^|[\s_.-])("
    r"e_guitar|ac_guitar|guitar_electric|guitar_acoustic|electric_guitar|acoustic_guitar|"
    r"lead_guitar|rhythm_guitar|guitar_lead|guitar_rhythm|"
    r"piano_acoustic|keys_synth|vocals_lead|vocals_backing|lead_vocals|backing_vocals|harmony|"
    r"wind|winds|woodwind|woodwinds|brass|horn|horns|strings|string|"
    r"pitched_perc|percussion|perc|sitar|sfx|fx|other|mix_padded"
    r")(?:$|[\s_.-])",
    re.IGNORECASE,
)


def _is_stems_directory(
    path: Path,
    audio_files: list[Path],
    detected: dict[str, Path],
    extras: list[Path],
) -> bool:
    """Return True if `path` looks like a single song's pre-split stems folder rather than an album."""
    if (path / "7br_stem_pack.json").is_file() or (path / ".stem_mode").is_file():
        return True
    if len(audio_files) > 18:
        return False
    if len(audio_files) == 1:
        if len(detected) != 1:
            return False
        # A single numbered song file like `01 - Guitar Solo.mp3` is an album/single folder, not a stem
        return not bool(re.match(r"^\d{1,2}\s*[-.]\s+", audio_files[0].stem))
    if any(re.match(r"^\d{1,2}\s+-\s+", p.stem) for p in detected.values()):
        return False
    unknown_extras = [
        p
        for p in extras
        if not (
            _KNOWN_AUX_STEM_RE.search(p.stem)
            or any(pat.search(p.stem) for pat in _STEM_PATTERNS.values())
        )
    ]
    known_aux_cnt = len(extras) - len(unknown_extras)
    return (
        len(detected) >= 2
        and (len(detected) + known_aux_cnt) >= len(unknown_extras)
        and len(unknown_extras) <= 2
    )


def is_stitched_album_dir(path: Path) -> bool:
    """Return True if `path` looks like an already-stitched full-album package directory."""
    p = Path(path)
    if not p.is_dir():
        return False
    return (p / STITCHED_ALBUM_MARKER).is_file() or "(full album)" in p.name.lower()


def is_compiled_package_dir(path: Path) -> bool:
    """Return True if `path` is a single compiled song package folder (`notes.mid` + `song.ini`/`.ogg`, or `.sng`)."""
    p = Path(path)
    if not p.is_dir():
        return False
    try:
        entries = list(p.iterdir())
    except OSError:
        return False
    has_mid = False
    has_ini = False
    has_ogg = False
    sng_count = 0
    has_non_ogg_audio = False
    for ent in entries:
        if not ent.is_file():
            continue
        low = ent.name.lower()
        ext = ent.suffix.lower()
        if low == "notes.mid":
            has_mid = True
        elif low == "song.ini":
            has_ini = True
        elif ext == ".ogg":
            has_ogg = True
        elif ext == ".sng":
            sng_count += 1
        elif ext in SUPPORTED_AUDIO_EXTENSIONS:
            has_non_ogg_audio = True
    if has_mid and (has_ini or has_ogg):
        return True
    if sng_count >= 1 and not has_non_ogg_audio and not has_mid:
        return True
    return False


def _clean_compiled_package_title(path: Path) -> str:
    """Strip trailing `[7BR]` and `(vX.Y.Z...)` build tags from a compiled package folder or `.sng` name."""
    raw = path.stem if (path.is_file() or path.suffix.lower() == ".sng") else path.name
    cleaned = re.sub(r"\s*\[7BR\]\s*$", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\(v\d+\.\d+\.\d+[^)]*\)\s*$", "", cleaned.strip(), flags=re.IGNORECASE)
    return cleaned.strip() or raw.strip() or path.name


def _inspect_compiled_package(path: Path) -> InputSourceInfo | None:
    """Return a `compiled_package` InputSourceInfo if `path` is a compiled song folder or `.sng` file."""
    if path.is_file() and path.suffix.lower() == ".sng":
        return InputSourceInfo(
            path=path,
            mode="compiled_package",
            display_name=_clean_compiled_package_title(path),
        )
    if is_compiled_package_dir(path):
        return InputSourceInfo(
            path=path,
            mode="compiled_package",
            display_name=_clean_compiled_package_title(path),
        )
    return None


def inspect_input_path(raw_path: str | Path) -> InputSourceInfo:
    """Validate and classify a dropped or browsed audio file, stems folder, album folder, compiled album, or `.zip` stem pack."""
    path = Path(raw_path).expanduser().resolve()
    if not path.exists():
        raise ValueError(f"Path does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() == ".sng":
            raise ValueError(_SINGLE_COMPILED_ERROR)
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
        # Check compiled RB3/YARG/CH package BEFORE scanning .ogg files as raw stems!
        if is_compiled_package_dir(path):
            raise ValueError(_SINGLE_COMPILED_ERROR)

        audio_files = sorted(
            (
                p
                for p in path.iterdir()
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
                and not p.name.lower().startswith("mix_padded")
            ),
            key=_natural_sort_key,
        )
        zip_files = sorted(
            (p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".zip"),
            key=_natural_sort_key,
        )

        if audio_files:
            # Prefer dedicated piano/keys/synth files before falling back to `other.*` for Keys
            detected: dict[str, Path] = {}
            extras: list[Path] = []
            other_candidates: list[Path] = []
            explicit_keys_re = re.compile(r"(key|piano|synth|organ)", re.IGNORECASE)

            for audio_file in audio_files:
                stem_name = audio_file.stem
                low_stem = stem_name.lower().strip()
                if low_stem in ("other", "03_other", "other_with_piano"):
                    other_candidates.append(audio_file)
                    continue
                if low_stem in ("sfx", "fx", "applause", "crowd"):
                    extras.append(audio_file)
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
                # Only treat `other.*` as Keys on 4-stem Demucs packs where `guitar` was not separated
                if "keys" not in detected and "guitar" not in detected:
                    detected["keys"] = other_f
                else:
                    extras.append(other_f)

            if _is_stems_directory(path, audio_files, detected, extras) and not zip_files:
                return InputSourceInfo(
                    path=path,
                    mode="stems_folder",
                    display_name=path.name,
                    detected_stems=detected,
                    extra_audio_files=extras,
                    detected_lyrics=_discover_sidecar_lyrics(path),
                )

            batch_items: list[InputSourceInfo] = [inspect_input_path(f) for f in audio_files]
            for zf in zip_files:
                try:
                    batch_items.append(inspect_input_path(zf))
                except ValueError:
                    pass
            return InputSourceInfo(
                path=path,
                mode="album_folder",
                display_name=path.name,
                batch_items=tuple(batch_items),
            )

        # No loose top-level audio files: look for stem-pack .zips or per-song subfolders (Album of stems/discs)
        batch_items = []
        for zf in zip_files:
            try:
                batch_items.append(inspect_input_path(zf))
            except ValueError:
                pass
        child_dirs = sorted(
            (
                d
                for d in path.iterdir()
                if d.is_dir()
                and not d.name.startswith(".")
                and not d.name.endswith("[7BR]")
                and d.name.lower() not in ("output", "__pycache__")
            ),
            key=_natural_sort_key,
        )
        for child in child_dirs:
            try:
                child_info = inspect_input_path(child)
            except ValueError:
                continue
            if child_info.is_batch:
                batch_items.extend(child_info.batch_items)
            else:
                batch_items.append(child_info)

        if batch_items:
            return InputSourceInfo(
                path=path,
                mode="album_folder",
                display_name=path.name,
                batch_items=tuple(batch_items),
            )

        # Fallback: inspect for already-charted song packages (`notes.mid` + `song.ini`/`.ogg` or `.sng`)
        compiled_candidates: list[Path] = sorted(
            (
                p
                for p in path.iterdir()
                if not p.name.startswith(".")
                and (
                    (p.is_file() and p.suffix.lower() == ".sng")
                    or (p.is_dir() and not is_stitched_album_dir(p))
                )
            ),
            key=_natural_sort_key,
        )
        compiled_items: list[InputSourceInfo] = []
        for cand in compiled_candidates:
            pkg_info = _inspect_compiled_package(cand)
            if pkg_info is not None:
                compiled_items.append(pkg_info)
        if len(compiled_items) >= 2:
            return InputSourceInfo(
                path=path,
                mode="compiled_album",
                display_name=_clean_compiled_package_title(path),
                batch_items=tuple(compiled_items),
            )
        if len(compiled_items) == 1:
            raise ValueError(_SINGLE_COMPILED_ERROR)

        supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
        raise ValueError(
            f"No audio stems found in '{path.name}' (and no album songs or stem packs). Drop a folder containing {supported} files."
        )

    raise ValueError(f"Unsupported path type: {path}")


def inspect_input_paths(raw_paths: Sequence[str | Path]) -> InputSourceInfo:
    """Validate and normalize one or more dropped/selected files or folders into a single source, batch, or compiled album."""
    cleaned = [p for p in raw_paths if str(p or "").strip()]
    if not cleaned:
        raise ValueError("No input files or folders selected.")
    if len(cleaned) == 1:
        return inspect_input_path(cleaned[0])

    compiled_items: list[InputSourceInfo] = []
    seen_compiled: set[Path] = set()
    raw_items: list[InputSourceInfo] = []
    seen_raw: set[Path] = set()

    for raw in cleaned:
        resolved = Path(raw).expanduser().resolve()
        if not resolved.exists():
            raise ValueError(f"Path does not exist: {resolved}")
        pkg_info = _inspect_compiled_package(resolved)
        if pkg_info is not None:
            uniq_c = pkg_info.path.resolve()
            if uniq_c not in seen_compiled:
                seen_compiled.add(uniq_c)
                compiled_items.append(pkg_info)
            continue

        info = inspect_input_path(resolved)
        if info.is_compiled_album:
            for cand in info.batch_items:
                uniq_c = cand.path.resolve()
                if uniq_c not in seen_compiled:
                    seen_compiled.add(uniq_c)
                    compiled_items.append(cand)
        else:
            candidates = info.batch_items if info.is_batch else (info,)
            for cand in candidates:
                uniq_r = (cand.origin_path or cand.path).resolve()
                if uniq_r not in seen_raw:
                    seen_raw.add(uniq_r)
                    raw_items.append(cand)

    if compiled_items and raw_items:
        raise ValueError(
            "Cannot mix uncharted audio files with already-charted song packages in the same selection."
        )

    if compiled_items:
        if len(compiled_items) < 2:
            raise ValueError(_SINGLE_COMPILED_ERROR)
        compiled_items.sort(key=lambda it: _natural_sort_key(it.origin_path or it.path))
        parents = [str(it.path.parent) for it in compiled_items]
        try:
            common_parent = Path(os.path.commonpath(parents))
        except ValueError:
            common_parent = compiled_items[0].path.parent
        return InputSourceInfo(
            path=common_parent,
            mode="compiled_album",
            display_name=f"Selected Charted Album ({len(compiled_items)} tracks)",
            batch_items=tuple(compiled_items),
            origin_path=None,
        )

    if len(raw_items) == 1:
        return raw_items[0]

    raw_items.sort(key=lambda it: _natural_sort_key(it.origin_path or it.path))
    parents = [str((it.origin_path or it.path).parent) for it in raw_items]
    try:
        common_parent = Path(os.path.commonpath(parents))
    except ValueError:
        common_parent = (raw_items[0].origin_path or raw_items[0].path).parent

    return InputSourceInfo(
        path=common_parent,
        mode="album_folder",
        display_name=f"Selected Batch ({len(raw_items)} tracks)",
        batch_items=tuple(raw_items),
        origin_path=None,
    )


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
