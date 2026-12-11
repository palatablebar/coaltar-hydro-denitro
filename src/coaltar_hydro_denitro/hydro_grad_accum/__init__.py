"""Diagonal second-moment damped micro-batch gradient accumulator."""

from .contracts import (
    GradAccumConfig,
    GradGenerationError,
    GradStepReceipt,
    OptimizerState,
    StagedGradientBuffer,
)
from .service import HydroGradientAccumulator

__all__ = [
    "GradAccumConfig",
    "GradGenerationError",
    "GradStepReceipt",
    "HydroGradientAccumulator",
    "OptimizerState",
    "StagedGradientBuffer",
]
