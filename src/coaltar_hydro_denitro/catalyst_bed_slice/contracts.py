"""Data contracts for fixed-bed hydrocracking telemetry intake and slicing."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_NAMES: tuple[str, str, str, str] = (
    "bed_temp_c",
    "h2_partial_mpa",
    "lhsv_per_hr",
    "feed_nitrogen_ppm",
)


class TelemetryValidationError(ValueError):
    """Raised when active catalyst bed telemetry violates strict intake rules."""


@dataclass(frozen=True)
class BedTelemetrySample:
    """Single observation from a coal tar hydrocracking catalyst bed tier."""

    reactor_train: str
    bed_tier: int
    sample_seq: int
    run_cycle_hour: float
    bed_temp_c: float
    h2_partial_mpa: float
    lhsv_per_hr: float
    feed_nitrogen_ppm: float
    observed_denitro_rate: float
    is_bypassed: bool = False
    sample_weight: float = 1.0

    @property
    def canonical_key(self) -> tuple[str, int, int]:
        """Return deterministic ordering key across trains, tiers, and sequence."""
        return (self.reactor_train, self.bed_tier, self.sample_seq)

    @property
    def sample_id(self) -> str:
        """Return stable string identifier for ledger tracking and retraction."""
        return f"{self.reactor_train}:B{self.bed_tier}:{self.sample_seq}"

    @property
    def bed_key(self) -> str:
        """Return reactor-train and bed-tier grouping identifier."""
        return f"{self.reactor_train}:B{self.bed_tier}"

    @property
    def feature_vector(self) -> tuple[float, float, float, float]:
        """Return the four hydrocracking process features in canonical order."""
        return (
            self.bed_temp_c,
            self.h2_partial_mpa,
            self.lhsv_per_hr,
            self.feed_nitrogen_ppm,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize the telemetry sample to a plain dictionary."""
        return {
            "reactor_train": self.reactor_train,
            "bed_tier": self.bed_tier,
            "sample_seq": self.sample_seq,
            "run_cycle_hour": self.run_cycle_hour,
            "bed_temp_c": self.bed_temp_c,
            "h2_partial_mpa": self.h2_partial_mpa,
            "lhsv_per_hr": self.lhsv_per_hr,
            "feed_nitrogen_ppm": self.feed_nitrogen_ppm,
            "observed_denitro_rate": self.observed_denitro_rate,
            "is_bypassed": self.is_bypassed,
            "sample_weight": self.sample_weight,
        }


@dataclass(frozen=True)
class BedSlicePolicy:
    """Intake filtering and deterministic sharding policy."""

    cutoff_cycle_hour: float | None = None
    num_shards: int = 4
    strict_non_finite: bool = False
    max_denitro_rate: float = 1.0
    min_denitro_rate: float = 0.0


@dataclass(frozen=True)
class BedShard:
    """Canonically ordered shard of active catalyst bed telemetry samples."""

    shard_index: int
    samples: tuple[BedTelemetrySample, ...]
    digest: str


@dataclass(frozen=True)
class BedSliceResult:
    """Validated and canonically sorted output of telemetry intake."""

    active_samples: tuple[BedTelemetrySample, ...]
    bypassed_count: int
    non_finite_count: int
    future_window_count: int
    rejected_ids: tuple[str, ...]
    canonical_digest: str
    cutoff_cycle_hour: float | None
