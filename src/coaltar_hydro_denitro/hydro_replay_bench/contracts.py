"""Data contracts for six-mode parity, fault replay, and memory benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ModeParityOutcome:
    """Numerical output captured for one execution topology."""

    mode_name: str
    active_count: int
    readout_digest: str
    mean_target: Decimal
    weights: tuple[Decimal, Decimal, Decimal, Decimal]
    bias: Decimal
    max_abs_diff: Decimal

    def to_dict(self) -> dict[str, object]:
        """Serialize parity outcome to JSON-ready dictionary."""
        return {
            "mode_name": self.mode_name,
            "active_count": self.active_count,
            "readout_digest": self.readout_digest,
            "mean_target": str(self.mean_target),
            "weights": [str(w) for w in self.weights],
            "bias": str(self.bias),
            "max_abs_diff": str(self.max_abs_diff),
        }


@dataclass(frozen=True)
class SixModeParityReport:
    """Cross-topology numerical equivalence report across six execution modes."""

    all_modes_identical: bool
    max_abs_diff: Decimal
    reference_digest: str
    modes: tuple[ModeParityOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize six-mode parity report."""
        return {
            "all_modes_identical": self.all_modes_identical,
            "max_abs_diff": str(self.max_abs_diff),
            "reference_digest": self.reference_digest,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class FaultScenarioCheck:
    """Single fault-injection verification result."""

    scenario: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Serialize single fault check."""
        return {
            "scenario": self.scenario,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated outcome of parity, fencing, retraction, and rollback fault replay."""

    all_passed: bool
    parity_identical: bool
    checks: tuple[FaultScenarioCheck, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize full fault-replay report."""
        return {
            "all_passed": self.all_passed,
            "parity_identical": self.parity_identical,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class MemoryBenchReport:
    """Throughput, P95 latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    readout_digest: str

    def to_dict(self) -> dict[str, object]:
        """Serialize benchmark metrics to JSON-ready dictionary."""
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 3),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "readout_digest": self.readout_digest,
        }
