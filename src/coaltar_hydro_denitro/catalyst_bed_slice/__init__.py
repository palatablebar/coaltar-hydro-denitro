"""Catalyst bed telemetry intake, causal windowing, and canonical shard slicing."""

from .contracts import (
    FEATURE_NAMES,
    BedShard,
    BedSlicePolicy,
    BedSliceResult,
    BedTelemetrySample,
    TelemetryValidationError,
)
from .service import CatalystBedSlicer

__all__ = [
    "FEATURE_NAMES",
    "BedShard",
    "BedSlicePolicy",
    "BedSliceResult",
    "BedTelemetrySample",
    "CatalystBedSlicer",
    "TelemetryValidationError",
]
