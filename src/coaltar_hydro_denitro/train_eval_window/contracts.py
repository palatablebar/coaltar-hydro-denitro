"""Data contracts for per-train evaluation windows and the deterministic merge barrier."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Mapping

from ..denitro_scale_norm.contracts import ScaledFeatureStats


class TrainWindowError(RuntimeError):
    """Raised on invalid per-train window merge, retraction, or snapshot restore."""


@dataclass(frozen=True)
class WindowMergePolicy:
    """Deterministic thresholds deciding when a window evaluation materializes.

    The merge barrier is result-neutral: exact sufficient statistics merge
    associatively and commutatively, so any barrier placement yields the same
    evaluation. These thresholds therefore only trade materialization latency
    against amortized evaluation cost.
    """

    max_pending_samples: int = 1024
    min_pending_samples: int = 1

    def __post_init__(self) -> None:
        if self.max_pending_samples < 1:
            raise ValueError("max_pending_samples must be positive")
        if self.min_pending_samples < 1:
            raise ValueError("min_pending_samples must be positive")
        if self.min_pending_samples > self.max_pending_samples:
            raise ValueError("min_pending_samples must not exceed max_pending_samples")


@dataclass(frozen=True)
class MergeDecision:
    """Merge-barrier verdict with machine-readable triggers and human rationale."""

    materialize: bool
    triggers: tuple[str, ...]
    pending_samples: int
    known_trains: tuple[str, ...]
    reported_trains: tuple[str, ...]
    rationale: str

    def to_dict(self) -> dict[str, object]:
        """Serialize the decision with its justification for audit responses."""
        return {
            "materialize": self.materialize,
            "triggers": list(self.triggers),
            "pending_samples": self.pending_samples,
            "known_trains": list(self.known_trains),
            "reported_trains": list(self.reported_trains),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class TrainSuffAccumulator:
    """Exact per-train sufficient statistics over valid active bed readings.

    Shifted central moments stay unweighted (mirroring ``denitro_scale_norm``);
    fold sums carry sample weights (mirroring ``reactor_shard_fold``) but remain
    UNSCALED so scaling is applied deterministically at evaluation time from the
    merged moments. All decimal arithmetic runs under a 50-digit local context,
    keeping every sum exact for industrial baselines far above the variance scale.

    Sample identity tracking and duplicate/retraction validation stay upstream
    (``catalyst_bed_slice`` intake, ``reactor_shard_fold`` committed-ID checks,
    and ledger batch-key idempotency), so this reducer carries no per-sample
    state and stays O(1) in memory per train.
    """

    count: int
    anchors: tuple[Decimal, Decimal, Decimal, Decimal]
    shifted_sums: tuple[Decimal, Decimal, Decimal, Decimal]
    shifted_sq_sums: tuple[Decimal, Decimal, Decimal, Decimal]
    weight_sum: Decimal
    feature_weight_sums: tuple[Decimal, Decimal, Decimal, Decimal]
    feature_weight_sq_sums: tuple[Decimal, Decimal, Decimal, Decimal]
    target_sum: Decimal
    target_weight_sum: Decimal
    cross_weight_sums: tuple[Decimal, Decimal, Decimal, Decimal]
    first_cycle_hour: float | None
    last_cycle_hour: float | None

    @classmethod
    def empty(cls) -> "TrainSuffAccumulator":
        """Create the neutral (zero-sample) accumulator."""
        zero4: tuple[Decimal, ...] = (Decimal(0), Decimal(0), Decimal(0), Decimal(0))
        return cls(
            count=0,
            anchors=(zero4[0], zero4[1], zero4[2], zero4[3]),
            shifted_sums=(zero4[0], zero4[1], zero4[2], zero4[3]),
            shifted_sq_sums=(zero4[0], zero4[1], zero4[2], zero4[3]),
            weight_sum=Decimal(0),
            feature_weight_sums=(zero4[0], zero4[1], zero4[2], zero4[3]),
            feature_weight_sq_sums=(zero4[0], zero4[1], zero4[2], zero4[3]),
            target_sum=Decimal(0),
            target_weight_sum=Decimal(0),
            cross_weight_sums=(zero4[0], zero4[1], zero4[2], zero4[3]),
            first_cycle_hour=None,
            last_cycle_hour=None,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize exact decimal fields losslessly for checkpoint storage."""
        return {
            "count": self.count,
            "anchors": [str(v) for v in self.anchors],
            "shifted_sums": [str(v) for v in self.shifted_sums],
            "shifted_sq_sums": [str(v) for v in self.shifted_sq_sums],
            "weight_sum": str(self.weight_sum),
            "feature_weight_sums": [str(v) for v in self.feature_weight_sums],
            "feature_weight_sq_sums": [str(v) for v in self.feature_weight_sq_sums],
            "target_sum": str(self.target_sum),
            "target_weight_sum": str(self.target_weight_sum),
            "cross_weight_sums": [str(v) for v in self.cross_weight_sums],
            "first_cycle_hour": self.first_cycle_hour,
            "last_cycle_hour": self.last_cycle_hour,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "TrainSuffAccumulator":
        """Restore exact decimal fields from a serialized checkpoint dictionary."""

        def _d4(key: str) -> tuple[Decimal, Decimal, Decimal, Decimal]:
            vals = tuple(Decimal(str(v)) for v in payload[key])  # type: ignore[index]
            return (vals[0], vals[1], vals[2], vals[3])

        first_raw = payload["first_cycle_hour"]
        last_raw = payload["last_cycle_hour"]
        return cls(
            count=int(payload["count"]),  # type: ignore[arg-type]
            anchors=_d4("anchors"),
            shifted_sums=_d4("shifted_sums"),
            shifted_sq_sums=_d4("shifted_sq_sums"),
            weight_sum=Decimal(str(payload["weight_sum"])),
            feature_weight_sums=_d4("feature_weight_sums"),
            feature_weight_sq_sums=_d4("feature_weight_sq_sums"),
            target_sum=Decimal(str(payload["target_sum"])),
            target_weight_sum=Decimal(str(payload["target_weight_sum"])),
            cross_weight_sums=_d4("cross_weight_sums"),
            first_cycle_hour=None if first_raw is None else float(first_raw),  # type: ignore[arg-type]
            last_cycle_hour=None if last_raw is None else float(last_raw),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class TrainWindowState:
    """Versioned per-train window state with merge-barrier cursors."""

    generation: int
    trains: Mapping[str, TrainSuffAccumulator]
    pending_samples: int
    materialized_count: int
    known_trains: tuple[str, ...]
    reported_trains: tuple[str, ...]

    @classmethod
    def empty(cls, generation: int = 0) -> "TrainWindowState":
        """Create an empty window state for a given generation."""
        return cls(
            generation=generation,
            trains={},
            pending_samples=0,
            materialized_count=0,
            known_trains=(),
            reported_trains=(),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize window state for SQLite checkpoint persistence."""
        return {
            "generation": self.generation,
            "trains": {name: self.trains[name].to_dict() for name in sorted(self.trains)},
            "pending_samples": self.pending_samples,
            "materialized_count": self.materialized_count,
            "known_trains": list(self.known_trains),
            "reported_trains": list(self.reported_trains),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "TrainWindowState":
        """Reconstruct window state from a saved checkpoint JSON payload."""
        raw_trains = payload["trains"]
        trains = {
            str(name): TrainSuffAccumulator.from_dict(acc) for name, acc in raw_trains.items()  # type: ignore[union-attr]
        }
        return cls(
            generation=int(payload["generation"]),  # type: ignore[arg-type]
            trains=trains,
            pending_samples=int(payload["pending_samples"]),  # type: ignore[arg-type]
            materialized_count=int(payload["materialized_count"]),  # type: ignore[arg-type]
            known_trains=tuple(str(t) for t in payload["known_trains"]),  # type: ignore[union-attr]
            reported_trains=tuple(str(t) for t in payload["reported_trains"]),  # type: ignore[union-attr]
        )


@dataclass(frozen=True)
class TrainEvalReport:
    """Deterministic denitrogenation evaluation for one train or the merged fleet."""

    scope: str
    active_count: int
    total_weight: Decimal
    mean_denitro_rate: Decimal
    mean_features: tuple[Decimal, Decimal, Decimal, Decimal]
    mean_cross: tuple[Decimal, Decimal, Decimal, Decimal]
    readout_digest: str
    feature_stats: tuple[ScaledFeatureStats, ...]
    coking_index: float
    quarantined: bool
    first_cycle_hour: float | None
    last_cycle_hour: float | None

    def to_dict(self) -> dict[str, object]:
        """Serialize the evaluation report to a JSON-ready dictionary."""
        return {
            "scope": self.scope,
            "active_count": self.active_count,
            "total_weight": str(self.total_weight),
            "mean_denitro_rate": str(self.mean_denitro_rate),
            "mean_features": [str(v) for v in self.mean_features],
            "mean_cross": [str(v) for v in self.mean_cross],
            "readout_digest": self.readout_digest,
            "feature_stats": [
                {
                    "feature": s.feature_name,
                    "count": s.count,
                    "mean": str(s.mean),
                    "variance": str(s.variance),
                    "std_dev": str(s.std_dev),
                    "fallback": s.scale_fallback_used,
                    "is_empty": s.is_empty,
                }
                for s in self.feature_stats
            ],
            "coking_index": self.coking_index,
            "quarantined": self.quarantined,
            "first_cycle_hour": self.first_cycle_hour,
            "last_cycle_hour": self.last_cycle_hour,
        }


@dataclass(frozen=True)
class WindowEvalSnapshot:
    """Full deterministic evaluation across every known train plus merged scope."""

    generation: int
    overall: TrainEvalReport
    trains: tuple[TrainEvalReport, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize the full window evaluation to a JSON-ready dictionary."""
        return {
            "generation": self.generation,
            "overall": self.overall.to_dict(),
            "trains": [t.to_dict() for t in self.trains],
        }
