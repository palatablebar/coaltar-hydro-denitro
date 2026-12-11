"""Six-mode parity engine, fault-replay suite, and O(N) memory benchmark service."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Sequence

from ..bed_ckpt_ledger.contracts import BatchKeyConflictError, GenerationConflictError
from ..bed_ckpt_ledger.service import BedCheckpointLedger
from ..catalyst_bed_slice.contracts import BedSlicePolicy, BedTelemetrySample
from ..catalyst_bed_slice.service import CatalystBedSlicer
from ..coking_drift_gate.service import CokingDriftGate
from ..denitro_scale_norm.service import DenitroScaleNormalizer
from ..hydro_grad_accum.service import HydroGradientAccumulator
from ..reactor_shard_fold.service import ReactorShardFolder
from ..train_eval_window.service import TrainEvalWindowEngine
from .contracts import (
    FaultReplayReport,
    FaultScenarioCheck,
    MemoryBenchReport,
    ModeParityOutcome,
    SixModeParityReport,
)


class HydroReplayBenchmarker:
    """Verifies six-mode algebraic parity, rollback fencing, and bounded memory scaling."""

    def __init__(self, quantize_decimals: int = 11) -> None:
        self._quantize_decimals = quantize_decimals
        self._slicer = CatalystBedSlicer()

    def generate_synthetic_bed_samples(
        self,
        count: int = 24,
        seed: int = 42,
        base_temp_offset: float = 0.0,
    ) -> tuple[BedTelemetrySample, ...]:
        """Generate deterministic coal tar hydrocracking catalyst bed observations."""
        rng = random.Random(seed)
        trains = ("TRAIN-A", "TRAIN-B")
        samples: list[BedTelemetrySample] = []
        for idx in range(count):
            tier = (idx % 4) + 1
            h2_mpa = round(14.2 + rng.uniform(-0.8, 1.4), 4)
            lhsv = round(0.55 + rng.uniform(-0.12, 0.25), 4)
            rate = max(
                0.70,
                min(0.99, round(0.91 + 0.012 * (h2_mpa - 14.5) - 0.06 * (lhsv - 0.6) + rng.uniform(-0.015, 0.015), 5)),
            )
            samples.append(
                BedTelemetrySample(
                    reactor_train=trains[idx % 2],
                    bed_tier=tier,
                    sample_seq=idx + 1,
                    run_cycle_hour=round(12.0 + idx * 4.5, 3),
                    bed_temp_c=round(388.0 + tier * 3.2 + rng.uniform(-2.5, 2.5) + base_temp_offset, 4),
                    h2_partial_mpa=h2_mpa,
                    lhsv_per_hr=lhsv,
                    feed_nitrogen_ppm=round(4200.0 + rng.uniform(-750.0, 1250.0), 3),
                    observed_denitro_rate=rate,
                    is_bypassed=False,
                    sample_weight=round(1.0 + (idx % 3) * 0.25, 2),
                )
            )
        return tuple(samples)

    def _run_chunked_pipeline(
        self,
        chunks: Sequence[Sequence[BedTelemetrySample]],
    ) -> tuple[int, str, Decimal, tuple[Decimal, Decimal, Decimal, Decimal], Decimal]:
        scaler = DenitroScaleNormalizer(quantize_decimals=self._quantize_decimals)
        filtered: list[tuple[BedTelemetrySample, ...]] = []
        for chunk in chunks:
            sliced = self._slicer.intake_and_filter(chunk, BedSlicePolicy(cutoff_cycle_hour=None))
            filtered.append(sliced.active_samples)
            scaler.update(sliced.active_samples)
        folder = ReactorShardFolder(quantize_decimals=self._quantize_decimals)
        grad = HydroGradientAccumulator()
        for active_chunk in filtered:
            if not active_chunk:
                continue
            scaled = scaler.transform_samples(active_chunk)
            folder.accumulate(scaled)
            grad.stage_micro_batch(scaled)
        readout = folder.quantize_readout()
        receipt = grad.finalize_step()
        return readout.active_count, readout.readout_digest, readout.mean_target, receipt.weights, receipt.bias

    def run_six_mode_parity(
        self,
        samples: Sequence[BedTelemetrySample] | None = None,
        batch_size: int = 3,
        num_shards: int = 4,
        seed: int = 2026,
    ) -> SixModeParityReport:
        base = tuple(samples) if samples is not None else self.generate_synthetic_bed_samples(18, seed=seed)
        shuffled = list(base)
        random.Random(seed).shuffle(shuffled)
        shards = self._slicer.split_into_shards(base, num_shards=num_shards)
        padded = self._slicer.inject_bypassed_padding(base, pad_every=2)
        plans: list[tuple[str, Sequence[Sequence[BedTelemetrySample]]]] = [
            ("single_item", self._slicer.slice_micro_batches(base, 1)),
            ("micro_batch", self._slicer.slice_micro_batches(base, max(2, batch_size))),
            ("full_batch", (base,)),
            ("shuffled", self._slicer.slice_micro_batches(shuffled, max(2, batch_size))),
            ("sharded", tuple(s.samples for s in shards)),
            ("padded", self._slicer.slice_micro_batches(padded, max(2, batch_size + 1))),
        ]
        results = [(name, self._run_chunked_pipeline(plan)) for name, plan in plans]
        ref_count, ref_digest, ref_t, ref_w, ref_b = results[0][1]
        outcomes: list[ModeParityOutcome] = []
        max_diff = Decimal("0")
        identical = True
        for name, (cnt, digest, mean_t, weights, bias) in results:
            mode_diff = max([abs(mean_t - ref_t), abs(bias - ref_b), *(abs(weights[i] - ref_w[i]) for i in range(4))])
            max_diff = max(max_diff, mode_diff)
            if cnt != ref_count or digest != ref_digest or mode_diff != Decimal("0"):
                identical = False
            outcomes.append(ModeParityOutcome(name, cnt, digest, mean_t, weights, bias, mode_diff))
        return SixModeParityReport(identical, max_diff, ref_digest, tuple(outcomes))

    def _verify_ledger_faults(self, part_a: Sequence[BedTelemetrySample]) -> tuple[FaultScenarioCheck, FaultScenarioCheck]:
        ledger = BedCheckpointLedger(":memory:")
        try:
            sc, fd, gr, dg = DenitroScaleNormalizer(), ReactorShardFolder(), HydroGradientAccumulator(), CokingDriftGate()
            ledger.ensure_genesis_generation(sc.export_snapshot(), fd.export_snapshot(), gr.export_snapshot(), dg.export_snapshot())
            sc.update(part_a, expected_generation=0, next_generation=1)
            scaled_a = sc.transform_samples(part_a)
            fd.accumulate(scaled_a, expected_generation=0, next_generation=1)
            gr.stage_micro_batch(scaled_a, expected_generation=0)
            gr.finalize_step(expected_generation=0, next_generation=1)
            dg.evaluate_batch(part_a, fd.quantize_readout(), expected_generation=0, next_generation=1)

            snaps = (sc.export_snapshot(), fd.export_snapshot(), gr.export_snapshot(), dg.export_snapshot())
            rec1 = ledger.commit_generation("batch-1", "hash-a", 0, 1, len(part_a), *snaps, {"ok": True})
            rep = ledger.commit_generation("batch-1", "hash-a", 0, 1, len(part_a), *snaps, {"ok": True})
            conflict = False
            try:
                ledger.commit_generation("batch-1", "hash-bad", 1, 2, 1, *snaps, {})
            except BatchKeyConflictError:
                conflict = True
            chk_idem = FaultScenarioCheck(
                "idempotent_replay_and_conflict",
                (not rec1.replayed and rep.replayed and conflict),
                f"gen={rec1.generation_id} replayed={rep.replayed} conflict={conflict}",
            )

            gr.stage_micro_batch(scaled_a, expected_generation=1)
            rb = ledger.rollback_to_generation(target_generation=0, expected_generation=1)
            sc.restore_snapshot(rb.scaler_snapshot, rb.generation_id)
            fd.restore_snapshot(rb.fold_snapshot, rb.generation_id)
            gr.restore_snapshot(rb.optimizer_snapshot, rb.generation_id)
            dg.restore_snapshot(rb.drift_snapshot, rb.generation_id)
            fenced = False
            try:
                ledger.commit_generation("batch-stale", "h-stale", 1, 2, 1, *snaps, {})
            except GenerationConflictError:
                fenced = True
            wipe_ok = gr.staged_buffer.staged_count == 0 and sc.state.active_count == 0 and fd.state.active_count == 0 and fenced
            chk_rb = FaultScenarioCheck(
                "staged_wipe_and_rollback_fencing",
                wipe_ok,
                f"fenced_gen={rb.generation_id} staged={gr.staged_buffer.staged_count} stale_blocked={fenced}",
            )
            return chk_idem, chk_rb
        finally:
            ledger.close()

    def run_fault_replay(self, samples: Sequence[BedTelemetrySample] | None = None) -> FaultReplayReport:
        dataset = tuple(samples) if samples is not None else self.generate_synthetic_bed_samples(16, seed=77)
        parity = self.run_six_mode_parity(dataset, batch_size=3, num_shards=4, seed=77)
        checks: list[FaultScenarioCheck] = [
            FaultScenarioCheck(
                "six_mode_parity",
                parity.all_modes_identical and parity.max_abs_diff == Decimal("0"),
                f"digest={parity.reference_digest[:12]} max_diff={parity.max_abs_diff}",
            )
        ]

        sc_p, sc_s = DenitroScaleNormalizer(), DenitroScaleNormalizer()
        sc_p.update(self.generate_synthetic_bed_samples(12, seed=19, base_temp_offset=0.0))
        sc_s.update(self.generate_synthetic_bed_samples(12, seed=19, base_temp_offset=1.0e7))
        vp, vs = sc_p.snapshot_stats()[0].variance, sc_s.snapshot_stats()[0].variance
        checks.append(FaultScenarioCheck("large_offset_shift_invariance", vp == vs and vp > Decimal("0"), f"plain_var={vp} shifted_var={vs}"))

        part_a, part_b = dataset[:10], dataset[10:14]
        sc_ref, sc_ret = DenitroScaleNormalizer(), DenitroScaleNormalizer()
        sc_ref.update(part_a)
        sc_ret.update(part_a)
        sc_ret.update(part_b)
        sc_ret.retract_samples(part_b)
        f_ref, f_ret = ReactorShardFolder(), ReactorShardFolder()
        f_ref.accumulate(sc_ref.transform_samples(part_a))
        f_ret.accumulate(sc_ret.transform_samples(part_a))
        scaled_b = sc_ret.transform_samples(part_b)
        f_ret.accumulate(scaled_b)
        f_ret.apply_retraction(scaled_b)
        checks.append(
            FaultScenarioCheck(
                "late_bed_retraction_equivalence",
                f_ref.quantize_readout().readout_digest == f_ret.quantize_readout().readout_digest,
                f"ref_digest={f_ref.quantize_readout().readout_digest[:12]}",
            )
        )

        checks.extend(self._verify_ledger_faults(part_a))

        gate = CokingDriftGate()
        hi = gate.normalize_bed_weights({"TRAIN-A:B1": 1200.0, "TRAIN-A:B2": 1199.0})
        lo = gate.normalize_bed_weights({"TRAIN-A:B1": -1200.0, "TRAIN-A:B2": -1201.0})
        safe = all(math.isfinite(v) for v in (*hi.values(), *lo.values())) and abs(sum(hi.values()) - 1.0) < 1e-6 and abs(sum(lo.values()) - 1.0) < 1e-6
        checks.append(FaultScenarioCheck("extreme_score_normalization_safety", safe, f"hi_sum={sum(hi.values()):.6f} lo_sum={sum(lo.values()):.6f}"))
        return FaultReplayReport(all(c.passed for c in checks), parity.all_modes_identical, tuple(checks))

    def run_memory_benchmark(self, items: int = 300, batches: int = 15, seed: int = 42) -> MemoryBenchReport:
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        batch_size = max(1, (items + batches - 1) // batches)
        chunks = self._slicer.slice_micro_batches(self.generate_synthetic_bed_samples(items, seed=seed), batch_size)
        tracemalloc.start()
        try:
            scaler, folder, grad = DenitroScaleNormalizer(self._quantize_decimals), ReactorShardFolder(self._quantize_decimals), HydroGradientAccumulator()
            latencies: list[float] = []
            t0 = time.perf_counter()
            for chunk in chunks:
                bt0 = time.perf_counter()
                sliced = self._slicer.intake_and_filter(chunk, BedSlicePolicy(cutoff_cycle_hour=None))
                scaler.update(sliced.active_samples)
                scaled = scaler.transform_samples(sliced.active_samples)
                folder.accumulate(scaled)
                grad.stage_micro_batch(scaled)
                grad.finalize_step()
                latencies.append((time.perf_counter() - bt0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            readout = folder.quantize_readout()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        latencies.sort()
        p95_idx = min(len(latencies) - 1, max(0, int(math.ceil(0.95 * len(latencies))) - 1))
        throughput = items / (elapsed_ms / 1000.0) if elapsed_ms > 0 else float(items)
        return MemoryBenchReport(items, len(chunks), elapsed_ms, throughput, latencies[p95_idx], peak_bytes / 1024.0, peak_bytes / float(items), readout.readout_digest)

    def run_window_eval_benchmark(self, items: int = 1000, batches: int = 20, seed: int = 42) -> MemoryBenchReport:
        """Profile the merge-only submit path plus one deterministic window evaluation.

        Each chunk is filtered and merged into per-train exact sufficient
        statistics (no scaling, folding, or gradient math on the submit path);
        the evaluation is derived exactly once at the end. This is the cost
        profile that must stay at or below the legacy per-chunk pipeline.
        """
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        batch_size = max(1, (items + batches - 1) // batches)
        chunks = self._slicer.slice_micro_batches(self.generate_synthetic_bed_samples(items, seed=seed), batch_size)
        engine = TrainEvalWindowEngine(quantize_decimals=self._quantize_decimals)
        tracemalloc.start()
        try:
            latencies = []
            t0 = time.perf_counter()
            for chunk in chunks:
                bt0 = time.perf_counter()
                sliced = self._slicer.intake_and_filter(chunk, BedSlicePolicy(cutoff_cycle_hour=None))
                engine.merge_samples(sliced.active_samples)
                latencies.append((time.perf_counter() - bt0) * 1000.0)
            snapshot = engine.evaluate_all()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        latencies.sort()
        p95_idx = min(len(latencies) - 1, max(0, int(math.ceil(0.95 * len(latencies))) - 1))
        throughput = items / (elapsed_ms / 1000.0) if elapsed_ms > 0 else float(items)
        return MemoryBenchReport(items, len(chunks), elapsed_ms, throughput, latencies[p95_idx], peak_bytes / 1024.0, peak_bytes / float(items), snapshot.overall.readout_digest)
