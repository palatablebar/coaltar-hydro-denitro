"""Data contracts for exact rational bed folding and late-bed retraction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Mapping


class ShardFoldError(RuntimeError):
    """Raised on fold generation conflict, duplicate sample ID, or invalid retraction."""


def _pair_to_fraction(pair: object) -> Fraction:
    return Fraction(int(pair[0]), int(pair[1]))


def _fraction_to_pair(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


@dataclass(frozen=True)
class ShardFoldState:
    """Lossless rational accumulator across active hydrocracking bed samples."""

    generation: int
    active_count: int
    total_weight: Fraction
    weighted_feature_sums: tuple[Fraction, Fraction, Fraction, Fraction]
    weighted_feature_sq_sums: tuple[Fraction, Fraction, Fraction, Fraction]
    weighted_target_sum: Fraction
    weighted_cross_sums: tuple[Fraction, Fraction, Fraction, Fraction]
    committed_sample_ids: frozenset[str]

    @classmethod
    def empty(cls, generation: int = 0) -> "ShardFoldState":
        """Create an empty rational fold state."""
        zero4 = (Fraction(0), Fraction(0), Fraction(0), Fraction(0))
        return cls(
            generation=generation,
            active_count=0,
            total_weight=Fraction(0),
            weighted_feature_sums=zero4,
            weighted_feature_sq_sums=zero4,
            weighted_target_sum=Fraction(0),
            weighted_cross_sums=zero4,
            committed_sample_ids=frozenset(),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize exact rational accumulator state for checkpoint persistence."""
        return {
            "generation": self.generation,
            "active_count": self.active_count,
            "total_weight": _fraction_to_pair(self.total_weight),
            "weighted_feature_sums": [_fraction_to_pair(v) for v in self.weighted_feature_sums],
            "weighted_feature_sq_sums": [
                _fraction_to_pair(v) for v in self.weighted_feature_sq_sums
            ],
            "weighted_target_sum": _fraction_to_pair(self.weighted_target_sum),
            "weighted_cross_sums": [_fraction_to_pair(v) for v in self.weighted_cross_sums],
            "committed_sample_ids": sorted(self.committed_sample_ids),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ShardFoldState":
        """Reconstruct exact rational accumulator state from checkpoint JSON."""
        f_sums = tuple(_pair_to_fraction(p) for p in payload["weighted_feature_sums"])
        f_sq = tuple(_pair_to_fraction(p) for p in payload["weighted_feature_sq_sums"])
        c_sums = tuple(_pair_to_fraction(p) for p in payload["weighted_cross_sums"])
        return cls(
            generation=int(payload["generation"]),
            active_count=int(payload["active_count"]),
            total_weight=_pair_to_fraction(payload["total_weight"]),
            weighted_feature_sums=(f_sums[0], f_sums[1], f_sums[2], f_sums[3]),
            weighted_feature_sq_sums=(f_sq[0], f_sq[1], f_sq[2], f_sq[3]),
            weighted_target_sum=_pair_to_fraction(payload["weighted_target_sum"]),
            weighted_cross_sums=(c_sums[0], c_sums[1], c_sums[2], c_sums[3]),
            committed_sample_ids=frozenset(str(sid) for sid in payload["committed_sample_ids"]),
        )


@dataclass(frozen=True)
class RetractionDelta:
    """Exact negative rational delta produced when retracting late bed samples."""

    retracted_ids: tuple[str, ...]
    retracted_count: int
    weight_delta: Fraction
    feature_sum_deltas: tuple[Fraction, Fraction, Fraction, Fraction]
    feature_sq_deltas: tuple[Fraction, Fraction, Fraction, Fraction]
    target_sum_delta: Fraction
    cross_sum_deltas: tuple[Fraction, Fraction, Fraction, Fraction]


@dataclass(frozen=True)
class FoldQuantizedReadout:
    """Quantized 11-decimal readout of exact rational shard fold aggregates."""

    generation: int
    active_count: int
    total_weight: Decimal
    mean_features: tuple[Decimal, Decimal, Decimal, Decimal]
    mean_target: Decimal
    mean_cross: tuple[Decimal, Decimal, Decimal, Decimal]
    readout_digest: str
