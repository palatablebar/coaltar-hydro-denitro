"""Unit tests for bed_ckpt_ledger SQLite WAL persistence, locking, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from coaltar_hydro_denitro.bed_ckpt_ledger import (
    BatchKeyConflictError,
    BedCheckpointLedger,
    GenerationConflictError,
    RetractionConflictError,
    RollbackTargetError,
)


def _snap(tag: str) -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
    return (
        {"scaler": tag},
        {"fold": tag},
        {"weights": tag},
        {"drift": tag},
    )


class TestBedCkptLedger(unittest.TestCase):
    """Verify WAL mode, optimistic locking, idempotency, retraction, and fenced rollback."""

    def test_file_backed_sqlite_enables_wal_and_persists_genesis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "ledger.sqlite")
            ledger = BedCheckpointLedger(db_file)
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                genesis = ledger.ensure_genesis_generation(*_snap("g0"))
                self.assertEqual(genesis.generation_id, 0)
                self.assertEqual(genesis.status, "active")
            finally:
                ledger.close()

            reopened = BedCheckpointLedger(db_file)
            try:
                active = reopened.get_active_generation()
                self.assertEqual(active.generation_id, 0)
            finally:
                reopened.close()

    def test_idempotent_batch_key_replay_and_payload_conflict(self) -> None:
        ledger = BedCheckpointLedger(":memory:")
        try:
            ledger.ensure_genesis_generation(*_snap("g0"))
            sc, fd, op, dr = _snap("g1")
            r1 = ledger.commit_generation(
                batch_key="k-001",
                payload_hash="sha-aaa",
                expected_generation=0,
                step_index=1,
                sample_count=5,
                scaler_snapshot=sc,
                fold_snapshot=fd,
                optimizer_snapshot=op,
                drift_snapshot=dr,
                response_payload={"step": 1},
            )
            self.assertFalse(r1.replayed)
            self.assertEqual(r1.generation_id, 1)

            r2 = ledger.commit_generation(
                batch_key="k-001",
                payload_hash="sha-aaa",
                expected_generation=0,
                step_index=1,
                sample_count=5,
                scaler_snapshot=sc,
                fold_snapshot=fd,
                optimizer_snapshot=op,
                drift_snapshot=dr,
                response_payload={"step": 1},
            )
            self.assertTrue(r2.replayed)
            self.assertEqual(r2.generation_id, 1)

            with self.assertRaises(BatchKeyConflictError):
                ledger.commit_generation(
                    batch_key="k-001",
                    payload_hash="sha-different",
                    expected_generation=1,
                    step_index=2,
                    sample_count=5,
                    scaler_snapshot=sc,
                    fold_snapshot=fd,
                    optimizer_snapshot=op,
                    drift_snapshot=dr,
                    response_payload={"step": 2},
                )
        finally:
            ledger.close()

    def test_optimistic_generation_lock_rejects_stale_writer(self) -> None:
        ledger = BedCheckpointLedger(":memory:")
        try:
            ledger.ensure_genesis_generation(*_snap("g0"))
            sc1, fd1, op1, dr1 = _snap("g1")
            ledger.commit_generation(
                batch_key="k-1",
                payload_hash="h1",
                expected_generation=0,
                step_index=1,
                sample_count=3,
                scaler_snapshot=sc1,
                fold_snapshot=fd1,
                optimizer_snapshot=op1,
                drift_snapshot=dr1,
                response_payload={},
            )
            with self.assertRaises(GenerationConflictError):
                ledger.commit_generation(
                    batch_key="k-2",
                    payload_hash="h2",
                    expected_generation=0,
                    step_index=2,
                    sample_count=3,
                    scaler_snapshot=sc1,
                    fold_snapshot=fd1,
                    optimizer_snapshot=op1,
                    drift_snapshot=dr1,
                    response_payload={},
                )
        finally:
            ledger.close()

    def test_rollback_creates_fenced_generation_and_restores_snapshots(self) -> None:
        ledger = BedCheckpointLedger(":memory:")
        try:
            ledger.ensure_genesis_generation(*_snap("g0"))
            for step in (1, 2):
                sc, fd, op, dr = _snap(f"g{step}")
                ledger.commit_generation(
                    batch_key=f"k-{step}",
                    payload_hash=f"h-{step}",
                    expected_generation=step - 1,
                    step_index=step,
                    sample_count=4,
                    scaler_snapshot=sc,
                    fold_snapshot=fd,
                    optimizer_snapshot=op,
                    drift_snapshot=dr,
                    response_payload={},
                )

            restored = ledger.rollback_to_generation(target_generation=1, expected_generation=2)
            self.assertEqual(restored.generation_id, 3)
            self.assertEqual(restored.restored_from_generation, 1)
            self.assertEqual(restored.step_index, 1)
            self.assertEqual(restored.optimizer_snapshot, {"weights": "g1"})
            self.assertEqual(ledger.get_generation(2).status, "rolled_back")

            # Stale worker referencing old gen 2 or gen 1 must be fenced out
            with self.assertRaises(GenerationConflictError):
                ledger.commit_generation(
                    batch_key="k-stale",
                    payload_hash="h-stale",
                    expected_generation=2,
                    step_index=2,
                    sample_count=1,
                    scaler_snapshot={},
                    fold_snapshot={},
                    optimizer_snapshot={},
                    drift_snapshot={},
                    response_payload={},
                )
        finally:
            ledger.close()

    def test_retraction_idempotency_and_conflict_detection(self) -> None:
        ledger = BedCheckpointLedger(":memory:")
        try:
            ledger.ensure_genesis_generation(*_snap("g0"))
            sc, fd, op, dr = _snap("g1-ret")
            rec1 = ledger.record_retraction(
                retraction_key="ret-1",
                batch_key="b-1",
                expected_generation=0,
                step_index=0,
                retracted_sample_ids=["TRAIN-A:B1:2", "TRAIN-A:B1:1"],
                reason="lab_recheck",
                scaler_snapshot=sc,
                fold_snapshot=fd,
                optimizer_snapshot=op,
                drift_snapshot=dr,
            )
            self.assertFalse(rec1.replayed)
            self.assertEqual(rec1.generation_id, 1)

            rec2 = ledger.record_retraction(
                retraction_key="ret-1",
                batch_key="b-1",
                expected_generation=0,
                step_index=0,
                retracted_sample_ids=["TRAIN-A:B1:1", "TRAIN-A:B1:2"],
                reason="lab_recheck",
                scaler_snapshot=sc,
                fold_snapshot=fd,
                optimizer_snapshot=op,
                drift_snapshot=dr,
            )
            self.assertTrue(rec2.replayed)

            with self.assertRaises(RetractionConflictError):
                ledger.record_retraction(
                    retraction_key="ret-1",
                    batch_key="b-1",
                    expected_generation=1,
                    step_index=0,
                    retracted_sample_ids=["TRAIN-A:B1:99"],
                    reason="mismatch",
                    scaler_snapshot=sc,
                    fold_snapshot=fd,
                    optimizer_snapshot=op,
                    drift_snapshot=dr,
                )
        finally:
            ledger.close()

    def test_invalid_rollback_target_raises_error(self) -> None:
        ledger = BedCheckpointLedger(":memory:")
        try:
            ledger.ensure_genesis_generation(*_snap("g0"))
            with self.assertRaises(RollbackTargetError):
                ledger.rollback_to_generation(target_generation=99)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
