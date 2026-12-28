"""Runtime utilities: asset resolution, windowed console safety, and retro SFX."""

from .console_guard import NullSafeStream, install_windowed_stream_guard, redirect_std_streams
from .paths import (
    SUPPORTED_AUDIO_EXTENSIONS,
    InputSourceInfo,
    asset_path,
    default_output_dir_for_input,
    inspect_input_path,
    inspect_input_paths,
)
from .settings import AppSettings, default_settings_path
from .sfx import SoundEffects

__all__ = [
    "SUPPORTED_AUDIO_EXTENSIONS",
    "AppSettings",
    "InputSourceInfo",
    "NullSafeStream",
    "SoundEffects",
    "asset_path",
    "default_output_dir_for_input",
    "default_settings_path",
    "inspect_input_path",
    "inspect_input_paths",
    "install_windowed_stream_guard",
    "redirect_std_streams",
]
