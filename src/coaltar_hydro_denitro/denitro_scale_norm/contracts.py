"""Contracts for shifted central-moment feature scaling and checkpointing."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Mapping

from ..catalyst_bed_slice.contracts import FEATURE_NAMES, BedTelemetrySample


class ScalerGenerationError(RuntimeError):
    """Raised when scaling state receives a stale catalyst generation update."""


@dataclass(frozen=True)
class FeatureMomentAccumulator:
    """Exact rational shifted central-moment accumulator for one process feature."""

    count: int
    anchor: Fraction
    shifted_sum: Fraction
    shifted_sq_sum: Fraction

    @classmethod
    def empty(cls) -> "FeatureMomentAccumulator":
        """Create an empty accumulator with neutral rational state."""
        return cls(
            count=0,
            anchor=Fraction(0),
            shifted_sum=Fraction(0),
            shifted_sq_sum=Fraction(0),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize exact rational fields losslessly."""
        return {
            "count": self.count,
            "anchor": [self.anchor.numerator, self.anchor.denominator],
            "shifted_sum": [self.shifted_sum.numerator, self.shifted_sum.denominator],
            "shifted_sq_sum": [self.shifted_sq_sum.numerator, self.shifted_sq_sum.denominator],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FeatureMomentAccumulator":
        """Restore exact rational fields from serialized dictionary."""
        anchor_pair = payload["anchor"]
        s1_pair = payload["shifted_sum"]
        s2_pair = payload["shifted_sq_sum"]
        return cls(
            count=int(payload["count"]),
            anchor=Fraction(int(anchor_pair[0]), int(anchor_pair[1])),
            shifted_sum=Fraction(int(s1_pair[0]), int(s1_pair[1])),
            shifted_sq_sum=Fraction(int(s2_pair[0]), int(s2_pair[1])),
        )


@dataclass(frozen=True)
class ScalerMomentState:
    """Versioned multi-feature scaling state across all four hydrocracking inputs."""

    generation: int
    active_count: int
    features: tuple[FeatureMomentAccumulator, ...]

    @classmethod
    def empty(cls, generation: int = 0) -> "ScalerMomentState":
        """Construct an empty four-feature scaling state for a given generation."""
        return cls(
            generation=generation,
            active_count=0,
            features=tuple(FeatureMomentAccumulator.empty() for _ in FEATURE_NAMES),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize full multi-feature state for SQLite checkpoint storage."""
        return {
            "generation": self.generation,
            "active_count": self.active_count,
            "features": [acc.to_dict() for acc in self.features],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ScalerMomentState":
        """Reconstruct multi-feature state from a saved checkpoint."""
        raw_features = payload["features"]
        return cls(
            generation=int(payload["generation"]),
            active_count=int(payload["active_count"]),
            features=tuple(FeatureMomentAccumulator.from_dict(item) for item in raw_features),
        )


@dataclass(frozen=True)
class ScaledFeatureStats:
    """Quantized mean, variance, and scale factor summary for one feature."""

    feature_name: str
    count: int
    mean: Decimal
    variance: Decimal
    std_dev: Decimal
    scale_fallback_used: bool
    is_empty: bool


@dataclass(frozen=True)
class ScaledBedSample:
    """Active catalyst bed telemetry paired with normalized feature values."""

    sample: BedTelemetrySample
    scaled_features: tuple[Fraction, Fraction, Fraction, Fraction]
    quantized_features: tuple[Decimal, Decimal, Decimal, Decimal]
