"""Reusable retro 16-bit custom PySide6 widgets for 7-Bit Rocker."""

from .band_stage import (
    BAND_LINEUP,
    BAND_STAGE_CYCLE,
    INSTRUMENT_TO_BAND_ROLE,
    BandLineupStage,
    BandSpriteWidget,
    resolve_band_role_for_stage,
)
from .cartridge_drop import CartridgeDropZone
from .retro_progress import ProcessingStageWidget, RetroEqualizerWidget, SegmentedProgressBar
from .update_banner import UpdateBanner

__all__ = [
    "BAND_LINEUP",
    "BAND_STAGE_CYCLE",
    "INSTRUMENT_TO_BAND_ROLE",
    "BandLineupStage",
    "BandSpriteWidget",
    "CartridgeDropZone",
    "ProcessingStageWidget",
    "RetroEqualizerWidget",
    "SegmentedProgressBar",
    "UpdateBanner",
    "resolve_band_role_for_stage",
]
