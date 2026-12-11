"""Per-train exact sufficient-statistic windows with a deterministic merge barrier."""

from .contracts import (
    MergeDecision,
    TrainEvalReport,
    TrainSuffAccumulator,
    TrainWindowError,
    TrainWindowState,
    WindowEvalSnapshot,
    WindowMergePolicy,
)
from .service import TrainEvalWindowEngine

__all__ = [
    "MergeDecision",
    "TrainEvalReport",
    "TrainEvalWindowEngine",
    "TrainSuffAccumulator",
    "TrainWindowError",
    "TrainWindowState",
    "WindowEvalSnapshot",
    "WindowMergePolicy",
]
