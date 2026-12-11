"""End-to-end orchestration pipeline for coal tar hydrocracking denitrogenation."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Mapping, Sequence

from .bed_ckpt_ledger import BedCheckpointLedger, GenerationConflictError
from .catalyst_bed_slice import BedSlicePolicy, BedTelemetrySample, CatalystBedSlicer
from .coking_drift_gate import CokingDriftConfig, CokingDriftGate
from .denitro_scale_norm import DenitroScaleNormalizer
from .hydro_grad_accum import GradAccumConfig, HydroGradientAccumulator
from .reactor_shard_fold import ReactorShardFolder
from .train_eval_window import TrainEvalWindowEngine, WindowMergePolicy


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime configuration parameters loaded from config/defaults.json."""

    cutoff_cycle_hour: float | None = 720.0
    num_shards: int = 4
    quantize_decimals: int = 11
    base_learning_rate: float = 0.05
    cycle_decay_rate: float = 0.02
    l2_regularization: float = 0.001
    max_grad_norm: float = 2.5
    second_moment_beta: float = 0.9
    damping_epsilon: float = 1e-8
    drift_alert_threshold: float = 0.35
    quarantine_z_threshold: float = 3.5
    coking_temp_baseline_c: float = 395.0
    coking_pressure_baseline_mpa: float = 15.0
    db_path: str = ":memory:"
    window_max_samples: int = 1024
    window_min_samples: int = 1

    @classmethod
    def from_json_file(cls, path: Path | str | None = None) -> "PipelineConfig":
        if path is None:
            candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
            if not candidate.is_file():
                return cls()
            path = candidate
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = {
            "cutoff_cycle_hour": raw.get("cutoff_cycle_hour", 720.0),
            "num_shards": int(raw.get("num_shards", 4)),
            "quantize_decimals": int(raw.get("quantize_decimals", 11)),
            "base_learning_rate": float(raw.get("base_learning_rate", 0.05)),
            "cycle_decay_rate": float(raw.get("cycle_decay_rate", 0.02)),
            "l2_regularization": float(raw.get("l2_regularization", 0.001)),
            "max_grad_norm": float(raw.get("max_grad_norm", 2.5)),
            "second_moment_beta": float(raw.get("second_moment_beta", 0.9)),
            "damping_epsilon": float(raw.get("damping_epsilon", 1e-8)),
            "drift_alert_threshold": float(raw.get("drift_alert_threshold", 0.35)),
            "quarantine_z_threshold": float(raw.get("quarantine_z_threshold", 3.5)),
            "coking_temp_baseline_c": float(raw.get("coking_temp_baseline_c", 395.0)),
            "coking_pressure_baseline_mpa": float(raw.get("coking_pressure_baseline_mpa", 15.0)),
            "db_path": str(raw.get("db_path", ":memory:")),
            "window_max_samples": int(raw.get("window_max_samples", 1024)),
            "window_min_samples": int(raw.get("window_min_samples", 1)),
        }
        return cls(**fields)


def _eval_dict(snapshot: object) -> dict[str, object]:
    """Serialize a window evaluation without ledger-sequence metadata."""
    return {
        "overall": snapshot.overall.to_dict(),
        "trains": [t.to_dict() for t in snapshot.trains],
    }


def _payload_hash(records: Sequence[BedTelemetrySample | Mapping[str, object]], cutoff: float | None) -> str:
    canonical = [item.to_dict() if isinstance(item, BedTelemetrySample) else dict(item) for item in records]
    blob = json.dumps({"cutoff": cutoff, "records": canonical}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class HydroDenitroPipeline:
    """Coordinates intake, scaling, rational folding, gradient steps, drift gating, and ledgering."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        cfg = config or PipelineConfig()
        self._config = cfg
        self._lock = threading.RLock()
        self._slicer = CatalystBedSlicer(BedSlicePolicy(cutoff_cycle_hour=cfg.cutoff_cycle_hour, num_shards=cfg.num_shards))
        self._scaler = DenitroScaleNormalizer(quantize_decimals=cfg.quantize_decimals)
        self._folder = ReactorShardFolder(quantize_decimals=cfg.quantize_decimals)
        self._grad = HydroGradientAccumulator(
            GradAccumConfig(
                Decimal(str(cfg.base_learning_rate)), Decimal(str(cfg.cycle_decay_rate)),
                Decimal(str(cfg.l2_regularization)), Decimal(str(cfg.max_grad_norm)),
                Decimal(str(cfg.second_moment_beta)), Decimal(str(cfg.damping_epsilon)),
                cfg.quantize_decimals,
            )
        )
        self._drift = CokingDriftGate(
            CokingDriftConfig(
                cfg.drift_alert_threshold, cfg.quarantine_z_threshold,
                cfg.coking_temp_baseline_c, cfg.coking_pressure_baseline_mpa,
            )
        )
        self._window = TrainEvalWindowEngine(
            quantize_decimals=cfg.quantize_decimals,
            policy=WindowMergePolicy(
                max_pending_samples=cfg.window_max_samples,
                min_pending_samples=cfg.window_min_samples,
            ),
            drift_config=self._drift.config,
        )
        self._ledger = BedCheckpointLedger(cfg.db_path)
        active = self._ledger.ensure_genesis_generation(
            *self._snapshots(), eval_snapshot=self._window.export_snapshot()
        )
        self._sync_modules(active)

    @property
    def ledger(self) -> BedCheckpointLedger:
        return self._ledger

    def close(self) -> None:
        with self._lock:
            self._ledger.close()

    def _snapshots(self) -> tuple[dict[str, object], dict[str, object], dict[str, object], dict[str, object]]:
        return (
            self._scaler.export_snapshot(), self._folder.export_snapshot(),
            self._grad.export_snapshot(), self._drift.export_snapshot(),
        )

    def _sync_modules(self, record: object) -> None:
        gen_id = record.generation_id
        self._scaler.restore_snapshot(record.scaler_snapshot, gen_id)
        self._folder.restore_snapshot(record.fold_snapshot, gen_id)
        self._grad.restore_snapshot(record.optimizer_snapshot, gen_id)
        self._drift.restore_snapshot(record.drift_snapshot, gen_id)
        self._window.restore_snapshot(record.eval_snapshot, gen_id)

    def stage_uncommitted_micro_batch(
        self,
        raw_records: Sequence[BedTelemetrySample | Mapping[str, object]],
        expected_generation: int | None = None,
        cutoff_cycle_hour: float | None = None,
    ) -> int:
        with self._lock:
            active = self._ledger.get_active_generation()
            exp_gen = active.generation_id if expected_generation is None else expected_generation
            if exp_gen != active.generation_id:
                raise GenerationConflictError(f"Staging failed: expected {exp_gen}, active {active.generation_id}")
            eff_cutoff = self._config.cutoff_cycle_hour if cutoff_cycle_hour is None else cutoff_cycle_hour
            sliced = self._slicer.intake_and_filter(raw_records, BedSlicePolicy(eff_cutoff, self._config.num_shards))
            return self._grad.stage_micro_batch(self._scaler.transform_samples(sliced.active_samples), exp_gen).staged_count

    def commit_batch(
        self,
        batch_key: str,
        raw_records: Sequence[BedTelemetrySample | Mapping[str, object]],
        expected_generation: int | None = None,
        cutoff_cycle_hour: float | None = None,
    ) -> dict[str, object]:
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            eff_cutoff = self._config.cutoff_cycle_hour if cutoff_cycle_hour is None else cutoff_cycle_hour
            p_hash = _payload_hash(raw_records, eff_cutoff)
            replayed = self._ledger.check_batch_idempotency(batch_key, p_hash)
            if replayed is not None:
                return {**replayed.response_payload, "replayed": True}

            active = self._ledger.get_active_generation()
            exp_gen = active.generation_id if expected_generation is None else expected_generation
            if exp_gen != active.generation_id:
                raise GenerationConflictError(f"Optimistic lock failed: expected {exp_gen}, active {active.generation_id}")

            sliced = self._slicer.intake_and_filter(raw_records, BedSlicePolicy(eff_cutoff, self._config.num_shards))
            if not sliced.active_samples:
                raise ValueError("No valid active catalyst bed samples remained after intake filtering")

            next_gen = exp_gen + 1
            try:
                self._scaler.update(sliced.active_samples, exp_gen, next_gen)
                scaled = self._scaler.transform_samples(sliced.active_samples)
                self._folder.accumulate(scaled, exp_gen, next_gen)
                self._grad.stage_micro_batch(scaled, exp_gen)
                step = self._grad.finalize_step(exp_gen, next_gen)
                readout = self._folder.quantize_readout()
                drift = self._drift.evaluate_batch(sliced.active_samples, readout, exp_gen, next_gen)
                merge_decision = self._window.merge_samples(sliced.active_samples, generation=next_gen)
                if merge_decision.materialize:
                    self._window.materialize(generation=next_gen)
                evaluation = self._window.evaluate_all()
                body: dict[str, object] = {
                    "batch_key": batch_key, "replayed": False, "step_index": step.step_index,
                    "active_samples_committed": len(sliced.active_samples),
                    "bypassed_ignored": sliced.bypassed_count, "non_finite_rejected": sliced.non_finite_count,
                    "future_window_excluded": sliced.future_window_count,
                    "readout_digest": readout.readout_digest, "mean_target": str(readout.mean_target),
                    "weights": [str(w) for w in step.weights], "bias": str(step.bias),
                    "mean_loss": str(step.mean_loss), "grad_clipped": step.was_clipped,
                    "drift_magnitude": drift.drift_magnitude, "drift_alert": drift.drift_alert,
                    "quarantined_beds": list(drift.quarantined_beds),
                    "normalized_weights": dict(drift.normalized_weights),
                    "evaluation": _eval_dict(evaluation),
                    "merge_decision": merge_decision.to_dict(),
                }
                receipt = self._ledger.commit_generation(
                    batch_key, p_hash, exp_gen, step.step_index, len(sliced.active_samples),
                    *self._snapshots(), body, eval_snapshot=self._window.export_snapshot(),
                )
                self._sync_modules(self._ledger.get_active_generation())
                return {**receipt.response_payload, "replayed": receipt.replayed}
            except Exception:
                self._sync_modules(active)
                raise

    def retract_samples(
        self,
        retraction_key: str,
        batch_key: str,
        raw_records: Sequence[BedTelemetrySample | Mapping[str, object]],
        reason: str = "late_lab_assay_correction",
        expected_generation: int | None = None,
    ) -> dict[str, object]:
        with self._lock:
            active = self._ledger.get_active_generation()
            exp_gen = active.generation_id if expected_generation is None else expected_generation
            if exp_gen != active.generation_id:
                raise GenerationConflictError(f"Retraction lock failed: expected {exp_gen}, active {active.generation_id}")
            sliced = self._slicer.intake_and_filter(raw_records, BedSlicePolicy(None, self._config.num_shards))
            next_gen = exp_gen + 1
            try:
                scaled_before = self._scaler.transform_samples(sliced.active_samples)
                delta = self._folder.apply_retraction(scaled_before, exp_gen, next_gen)
                self._scaler.retract_samples(sliced.active_samples, exp_gen, next_gen)
                self._window.subtract_samples(sliced.active_samples, generation=next_gen)
                receipt = self._ledger.record_retraction(
                    retraction_key, batch_key, exp_gen, self._grad.state.step_index,
                    delta.retracted_ids, reason, *self._snapshots(),
                    eval_snapshot=self._window.export_snapshot(),
                )
                self._sync_modules(self._ledger.get_active_generation())
                readout = self._folder.quantize_readout()
                return {
                    "retraction_key": receipt.retraction_key, "batch_key": receipt.batch_key,
                    "generation_id": receipt.generation_id, "retracted_sample_ids": list(receipt.retracted_sample_ids),
                    "reason": receipt.reason, "replayed": receipt.replayed,
                    "remaining_active_count": readout.active_count, "readout_digest": readout.readout_digest,
                    "evaluation": _eval_dict(self._window.evaluate_all()),
                }
            except Exception:
                self._sync_modules(active)
                raise

    def rollback_to_generation(self, target_generation: int, expected_generation: int | None = None) -> dict[str, object]:
        with self._lock:
            restored = self._ledger.rollback_to_generation(target_generation, expected_generation)
            self._sync_modules(restored)
            readout = self._folder.quantize_readout()
            return {
                "generation_id": restored.generation_id,
                "restored_from_generation": restored.restored_from_generation,
                "step_index": restored.step_index,
                "staged_buffer_count": self._grad.staged_buffer.staged_count,
                "active_sample_count": readout.active_count,
                "readout_digest": readout.readout_digest,
                "weights": [str(w) for w in self._grad.state.weights],
                "bias": str(self._grad.state.bias),
                "quarantined_beds": sorted(self._drift.state.quarantined_beds),
            }

    def get_evaluation(self) -> dict[str, object]:
        """Deterministic per-train and overall denitrogenation evaluation.

        Derived on demand from the merged exact sufficient statistics, so the
        report is identical for any split, ordering, or crash-resume sequence of
        the same valid readings. Each train is scaled and assessed exclusively
        from its own valid (non-bypassed, in-window) readings.
        """
        with self._lock:
            active = self._ledger.get_active_generation()
            decision = self._window.decide("read")
            if decision.materialize:
                self._window.materialize(generation=active.generation_id)
            snapshot = self._window.evaluate_all()
            return {
                "generation_id": active.generation_id,
                "overall": snapshot.overall.to_dict(),
                "trains": [t.to_dict() for t in snapshot.trains],
                "merge_decision": decision.to_dict(),
                "materialized_count": self._window.state.materialized_count,
            }

    def get_state(self) -> dict[str, object]:
        with self._lock:
            active = self._ledger.get_active_generation()
            readout = self._folder.quantize_readout()
            evaluation = self._window.evaluate_all()
            return {
                "generation_id": active.generation_id,
                "restored_from_generation": active.restored_from_generation,
                "step_index": self._grad.state.step_index,
                "journal_mode": self._ledger.journal_mode,
                "total_generations": len(self._ledger.list_generations()),
                "active_sample_count": readout.active_count,
                "readout_digest": readout.readout_digest,
                "mean_target": str(readout.mean_target),
                "weights": [str(w) for w in self._grad.state.weights],
                "bias": str(self._grad.state.bias),
                "staged_buffer_count": self._grad.staged_buffer.staged_count,
                "drift_magnitude": self._drift.state.last_drift_magnitude,
                "quarantined_beds": sorted(self._drift.state.quarantined_beds),
                "feature_stats": [
                    {"feature": s.feature_name, "mean": str(s.mean), "variance": str(s.variance),
                     "std_dev": str(s.std_dev), "fallback": s.scale_fallback_used}
                    for s in self._scaler.snapshot_stats()
                ],
                "window_evaluation": {
                    "pending_samples": self._window.state.pending_samples,
                    "materialized_count": self._window.state.materialized_count,
                    "known_trains": list(self._window.state.known_trains),
                    "overall_readout_digest": evaluation.overall.readout_digest,
                    "train_readout_digests": {
                        t.scope: t.readout_digest for t in evaluation.trains
                    },
                },
            }
