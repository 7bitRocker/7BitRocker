"""100% local JSON settings persistence for 7-Bit Rocker."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from ..backend.exporters import DEFAULT_EXPORT_FORMAT, normalize_export_format


def default_settings_path() -> Path:
    """Return the local user settings file under %APPDATA% (Windows) or ~/.config."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "7-Bit Rocker" / "settings.json"
    return Path.home() / ".config" / "7-Bit Rocker" / "settings.json"


@dataclass
class AppSettings:
    """User-configurable preferences persisted strictly on the local machine."""

    play_intro_on_startup: bool = True
    sfx_enabled: bool = True
    check_updates_on_startup: bool = True
    use_custom_default_output: bool = False
    custom_default_output_dir: str = ""
    last_output_dir: str = ""
    default_export_format: str = DEFAULT_EXPORT_FORMAT
    default_ch_yarg_rhythm_track: bool = True
    default_ensemble_mode: bool = False
    default_auto_dial: bool = True
    default_difficulty: int = 5
    auto_open_output_on_complete: bool = False
    local_stem_mode: str = "auto"
    use_cloud_stem_endpoint: bool = False
    cloud_stem_endpoint_url: str = ""
    cloud_stem_auth_token: str = ""
    cloud_stem_model: str = "bs_roformer_sw"

    def clamp(self) -> None:
        self.last_output_dir = str(self.last_output_dir or "").strip()
        self.default_difficulty = max(1, min(10, int(self.default_difficulty)))
        self.default_export_format = normalize_export_format(self.default_export_format).key
        if self.local_stem_mode not in ("auto", "roformer", "6s"):
            self.local_stem_mode = "auto"
        self.cloud_stem_endpoint_url = str(self.cloud_stem_endpoint_url or "").strip()
        self.cloud_stem_auth_token = str(self.cloud_stem_auth_token or "").strip()
        if self.cloud_stem_model not in ("bs_roformer_sw", "htdemucs_6s", "deformer_m", "deformer_paper_adv", "deformer_s"):
            self.cloud_stem_model = "bs_roformer_sw"

    def save(self, path: Path | None = None) -> Path:
        self.clamp()
        target = path or default_settings_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> AppSettings:
        target = path or default_settings_path()
        if not target.is_file():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return cls()
            cfg = cls(
                play_intro_on_startup=bool(raw.get("play_intro_on_startup", True)),
                sfx_enabled=bool(raw.get("sfx_enabled", True)),
                check_updates_on_startup=bool(raw.get("check_updates_on_startup", True)),
                use_custom_default_output=bool(raw.get("use_custom_default_output", False)),
                custom_default_output_dir=str(raw.get("custom_default_output_dir", "") or ""),
                last_output_dir=str(raw.get("last_output_dir", "") or ""),
                default_export_format=str(
                    raw.get("default_export_format", DEFAULT_EXPORT_FORMAT) or DEFAULT_EXPORT_FORMAT
                ),
                default_ch_yarg_rhythm_track=bool(raw.get("default_ch_yarg_rhythm_track", True)),
                default_ensemble_mode=bool(raw.get("default_ensemble_mode", False)),
                default_auto_dial=bool(raw.get("default_auto_dial", True)),
                default_difficulty=int(raw.get("default_difficulty", 5)),
                auto_open_output_on_complete=bool(raw.get("auto_open_output_on_complete", False)),
                local_stem_mode=str(raw.get("local_stem_mode", "auto") or "auto"),
                use_cloud_stem_endpoint=bool(raw.get("use_cloud_stem_endpoint", False)),
                cloud_stem_endpoint_url=str(raw.get("cloud_stem_endpoint_url", "") or ""),
                cloud_stem_auth_token=str(raw.get("cloud_stem_auth_token", "") or ""),
                cloud_stem_model=str(raw.get("cloud_stem_model", "bs_roformer_sw") or "bs_roformer_sw"),
            )
            cfg.clamp()
            return cfg
        except Exception:
            return cls()
