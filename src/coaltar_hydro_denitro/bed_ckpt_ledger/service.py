"""SQLite WAL checkpoint ledger with optimistic generation locking, retraction, and rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Mapping, Sequence

from .contracts import (
    BatchKeyConflictError,
    CommitReceipt,
    GenerationConflictError,
    GenerationRecord,
    RetractionConflictError,
    RetractionReceipt,
    RollbackTargetError,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _dump(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _digest(s_json: str, f_json: str, w_json: str, d_json: str) -> str:
    return hashlib.sha256(f"{s_json}|{f_json}|{w_json}|{d_json}".encode("utf-8")).hexdigest()


class BedCheckpointLedger:
    """Transactional SQLite WAL store for catalyst bed generations, commits, and retractions."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._initialize_schema()

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def _initialize_schema(self) -> str:
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS bed_generations ("
                    "generation_id INTEGER PRIMARY KEY, parent_generation INTEGER, "
                    "restored_from_generation INTEGER, step_index INTEGER NOT NULL, "
                    "status TEXT NOT NULL, weights_json TEXT NOT NULL, scaler_json TEXT NOT NULL, "
                    "fold_json TEXT NOT NULL, drift_json TEXT NOT NULL, digest TEXT NOT NULL, "
                    "created_at TEXT NOT NULL, eval_json TEXT NOT NULL DEFAULT '')"
                )
                gen_cols = {
                    str(row[1])
                    for row in self._conn.execute("PRAGMA table_info(bed_generations)").fetchall()
                }
                if "eval_json" not in gen_cols:
                    self._conn.execute(
                        "ALTER TABLE bed_generations ADD COLUMN eval_json TEXT NOT NULL DEFAULT ''"
                    )
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS catalyst_commits ("
                    "batch_key TEXT PRIMARY KEY, generation_id INTEGER NOT NULL, payload_hash TEXT NOT NULL, "
                    "sample_count INTEGER NOT NULL, commit_status TEXT NOT NULL, response_json TEXT NOT NULL, "
                    "created_at TEXT NOT NULL, FOREIGN KEY(generation_id) REFERENCES bed_generations(generation_id))"
                )
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS retracted_beds ("
                    "retraction_key TEXT PRIMARY KEY, batch_key TEXT NOT NULL, generation_id INTEGER NOT NULL, "
                    "retracted_sample_ids_json TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL, "
                    "FOREIGN KEY(generation_id) REFERENCES bed_generations(generation_id))"
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return str(mode_row[0]).lower() if mode_row is not None else "unknown"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _to_record(row: sqlite3.Row) -> GenerationRecord:
        eval_raw = row["eval_json"] if "eval_json" in row.keys() else ""
        return GenerationRecord(
            int(row["generation_id"]),
            None if row["parent_generation"] is None else int(row["parent_generation"]),
            None if row["restored_from_generation"] is None else int(row["restored_from_generation"]),
            int(row["step_index"]), str(row["status"]),
            json.loads(str(row["scaler_json"])), json.loads(str(row["fold_json"])),
            json.loads(str(row["weights_json"])), json.loads(str(row["drift_json"])),
            str(row["digest"]), str(row["created_at"]),
            json.loads(eval_raw) if eval_raw else {},
        )

    def _active_row(self) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM bed_generations WHERE status = 'active' ORDER BY generation_id DESC LIMIT 1"
        ).fetchone()

    def _insert_generation(
        self, gen_id: int, parent: int | None, restored_from: int | None, step: int,
        s_j: str, f_j: str, w_j: str, d_j: str, digest: str, now: str, e_j: str = "",
    ) -> None:
        self._conn.execute(
            "INSERT INTO bed_generations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (gen_id, parent, restored_from, step, "active", w_j, s_j, f_j, d_j, digest, now, e_j),
        )

    def _advance_generation(
        self, expected_generation: int, step_index: int,
        scaler_snapshot: Mapping[str, object], fold_snapshot: Mapping[str, object],
        optimizer_snapshot: Mapping[str, object], drift_snapshot: Mapping[str, object],
        lock_label: str, eval_snapshot: Mapping[str, object] | None = None,
    ) -> tuple[int, str, str]:
        active = self._active_row()
        if active is None or int(active["generation_id"]) != expected_generation:
            cur = None if active is None else int(active["generation_id"])
            raise GenerationConflictError(f"{lock_label} failed: expected {expected_generation}, active {cur}")
        max_row = self._conn.execute("SELECT COALESCE(MAX(generation_id), -1) AS m FROM bed_generations").fetchone()
        next_gen = int(max_row["m"]) + 1
        s_j, f_j, w_j, d_j = _dump(scaler_snapshot), _dump(fold_snapshot), _dump(optimizer_snapshot), _dump(drift_snapshot)
        e_j = "" if eval_snapshot is None else _dump(eval_snapshot)
        digest, now = _digest(s_j, f_j, w_j, d_j), _utc_now()
        self._conn.execute("UPDATE bed_generations SET status = 'superseded' WHERE generation_id = ?", (expected_generation,))
        self._insert_generation(next_gen, expected_generation, None, step_index, s_j, f_j, w_j, d_j, digest, now, e_j)
        return next_gen, digest, now

    def ensure_genesis_generation(
        self, scaler_snapshot: Mapping[str, object], fold_snapshot: Mapping[str, object],
        optimizer_snapshot: Mapping[str, object], drift_snapshot: Mapping[str, object],
        eval_snapshot: Mapping[str, object] | None = None,
    ) -> GenerationRecord:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._active_row()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return self._to_record(existing)
                s_j, f_j = _dump(scaler_snapshot), _dump(fold_snapshot)
                w_j, d_j = _dump(optimizer_snapshot), _dump(drift_snapshot)
                e_j = "" if eval_snapshot is None else _dump(eval_snapshot)
                self._insert_generation(0, None, None, 0, s_j, f_j, w_j, d_j, _digest(s_j, f_j, w_j, d_j), _utc_now(), e_j)
                row = self._conn.execute("SELECT * FROM bed_generations WHERE generation_id = 0").fetchone()
                self._conn.execute("COMMIT")
                return self._to_record(row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_active_generation(self) -> GenerationRecord:
        with self._lock:
            row = self._active_row()
            if row is None:
                raise RollbackTargetError("No active generation found in checkpoint ledger")
            return self._to_record(row)

    def get_generation(self, generation_id: int) -> GenerationRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM bed_generations WHERE generation_id = ?", (generation_id,)).fetchone()
            return None if row is None else self._to_record(row)

    def list_generations(self) -> tuple[GenerationRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM bed_generations ORDER BY generation_id ASC").fetchall()
            return tuple(self._to_record(row) for row in rows)

    def check_batch_idempotency(self, batch_key: str, payload_hash: str) -> CommitReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM catalyst_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                return None
            if str(row["payload_hash"]) != payload_hash:
                raise BatchKeyConflictError(f"Batch key '{batch_key}' conflicts with committed digest")
            return CommitReceipt(
                str(row["batch_key"]), int(row["generation_id"]), str(row["payload_hash"]),
                int(row["sample_count"]), True, json.loads(str(row["response_json"])),
            )

    def commit_generation(
        self, batch_key: str, payload_hash: str, expected_generation: int, step_index: int, sample_count: int,
        scaler_snapshot: Mapping[str, object], fold_snapshot: Mapping[str, object],
        optimizer_snapshot: Mapping[str, object], drift_snapshot: Mapping[str, object],
        response_payload: Mapping[str, object],
        eval_snapshot: Mapping[str, object] | None = None,
    ) -> CommitReceipt:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM catalyst_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) != payload_hash:
                        raise BatchKeyConflictError(f"Batch key '{batch_key}' conflicts with committed digest")
                    self._conn.execute("COMMIT")
                    return CommitReceipt(
                        str(existing["batch_key"]), int(existing["generation_id"]), str(existing["payload_hash"]),
                        int(existing["sample_count"]), True, json.loads(str(existing["response_json"])),
                    )
                next_gen, digest, now = self._advance_generation(
                    expected_generation, step_index, scaler_snapshot, fold_snapshot,
                    optimizer_snapshot, drift_snapshot, "Optimistic lock",
                    eval_snapshot=eval_snapshot,
                )
                enriched = {**response_payload, "generation_id": next_gen, "checkpoint_digest": digest}
                self._conn.execute(
                    "INSERT INTO catalyst_commits VALUES (?,?,?,?,?,?,?)",
                    (batch_key, next_gen, payload_hash, sample_count, "committed", _dump(enriched), now),
                )
                self._conn.execute("COMMIT")
                return CommitReceipt(batch_key, next_gen, payload_hash, sample_count, False, enriched)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_retraction(
        self, retraction_key: str, batch_key: str, expected_generation: int, step_index: int,
        retracted_sample_ids: Sequence[str], reason: str,
        scaler_snapshot: Mapping[str, object], fold_snapshot: Mapping[str, object],
        optimizer_snapshot: Mapping[str, object], drift_snapshot: Mapping[str, object],
        eval_snapshot: Mapping[str, object] | None = None,
    ) -> RetractionReceipt:
        sorted_ids = tuple(sorted(set(str(sid) for sid in retracted_sample_ids)))
        ids_json = json.dumps(list(sorted_ids), separators=(",", ":"))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM retracted_beds WHERE retraction_key = ?", (retraction_key,)).fetchone()
                if existing is not None:
                    if str(existing["retracted_sample_ids_json"]) != ids_json:
                        raise RetractionConflictError(f"Retraction key '{retraction_key}' conflicts with existing IDs")
                    self._conn.execute("COMMIT")
                    return RetractionReceipt(
                        str(existing["retraction_key"]), str(existing["batch_key"]), int(existing["generation_id"]),
                        tuple(json.loads(str(existing["retracted_sample_ids_json"]))), str(existing["reason"]), True,
                    )
                next_gen, _, now = self._advance_generation(
                    expected_generation, step_index, scaler_snapshot, fold_snapshot,
                    optimizer_snapshot, drift_snapshot, "Retraction lock",
                    eval_snapshot=eval_snapshot,
                )
                self._conn.execute(
                    "INSERT INTO retracted_beds VALUES (?,?,?,?,?,?)",
                    (retraction_key, batch_key, next_gen, ids_json, reason, now),
                )
                self._conn.execute("COMMIT")
                return RetractionReceipt(retraction_key, batch_key, next_gen, sorted_ids, reason, False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_generation(
        self, target_generation: int, expected_generation: int | None = None,
    ) -> GenerationRecord:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self._active_row()
                if active is None:
                    raise RollbackTargetError("No active generation present to roll back")
                active_gen = int(active["generation_id"])
                if expected_generation is not None and active_gen != expected_generation:
                    raise GenerationConflictError(f"Rollback lock failed: expected {expected_generation}, active {active_gen}")
                target = self._conn.execute(
                    "SELECT * FROM bed_generations WHERE generation_id = ?", (target_generation,)
                ).fetchone()
                if target is None or target_generation > active_gen:
                    raise RollbackTargetError(f"Invalid rollback target generation: {target_generation}")
                max_row = self._conn.execute("SELECT COALESCE(MAX(generation_id), -1) AS m FROM bed_generations").fetchone()
                fenced_gen = int(max_row["m"]) + 1
                self._conn.execute(
                    "UPDATE bed_generations SET status = 'rolled_back' "
                    "WHERE generation_id > ? AND status IN ('active', 'superseded')",
                    (target_generation,),
                )
                self._conn.execute(
                    "UPDATE bed_generations SET status = 'superseded' WHERE generation_id = ? AND status = 'active'",
                    (target_generation,),
                )
                self._insert_generation(
                    fenced_gen, active_gen, target_generation, int(target["step_index"]),
                    str(target["scaler_json"]), str(target["fold_json"]),
                    str(target["weights_json"]), str(target["drift_json"]),
                    str(target["digest"]), _utc_now(),
                    str(target["eval_json"]) if "eval_json" in target.keys() else "",
                )
                new_row = self._conn.execute("SELECT * FROM bed_generations WHERE generation_id = ?", (fenced_gen,)).fetchone()
                self._conn.execute("COMMIT")
                return self._to_record(new_row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
