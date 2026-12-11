"""Data contracts and exception hierarchy for the SQLite WAL checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass, field


class LedgerError(RuntimeError):
    """Base error for checkpoint ledger persistence failures."""


class GenerationConflictError(LedgerError):
    """Raised when optimistic generation locking detects a stale caller."""


class BatchKeyConflictError(LedgerError):
    """Raised when an existing batch_key is reused with a different payload digest."""


class RollbackTargetError(LedgerError):
    """Raised when a rollback references a non-existent or invalid generation."""


class RetractionConflictError(LedgerError):
    """Raised when a retraction key is reused with conflicting bed identifiers."""


@dataclass(frozen=True)
class GenerationRecord:
    """Persisted multi-module checkpoint state for a single catalyst generation."""

    generation_id: int
    parent_generation: int | None
    restored_from_generation: int | None
    step_index: int
    status: str
    scaler_snapshot: dict[str, object]
    fold_snapshot: dict[str, object]
    optimizer_snapshot: dict[str, object]
    drift_snapshot: dict[str, object]
    digest: str
    created_at: str
    eval_snapshot: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CommitReceipt:
    """Idempotent commit receipt returned from catalyst_commits."""

    batch_key: str
    generation_id: int
    payload_hash: str
    sample_count: int
    replayed: bool
    response_payload: dict[str, object]


@dataclass(frozen=True)
class RetractionReceipt:
    """Audit receipt returned from retracted_beds after late-bed retraction."""

    retraction_key: str
    batch_key: str
    generation_id: int
    retracted_sample_ids: tuple[str, ...]
    reason: str
    replayed: bool
