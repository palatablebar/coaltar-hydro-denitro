"""Unit tests for train_eval_window deterministic per-train evaluation and merge barrier."""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from decimal import Decimal

from coaltar_hydro_denitro.catalyst_bed_slice import (
    BedSlicePolicy,
    BedTelemetrySample,
    CatalystBedSlicer,
)
from coaltar_hydro_denitro.denitro_scale_norm import DenitroScaleNormalizer
from coaltar_hydro_denitro.http_api import HydroApiDispatcher
from coaltar_hydro_denitro.hydro_replay_bench import HydroReplayBenchmarker
from coaltar_hydro_denitro.pipeline import HydroDenitroPipeline, PipelineConfig
from coaltar_hydro_denitro.reactor_shard_fold import ReactorShardFolder
from coaltar_hydro_denitro.train_eval_window import (
    TrainEvalWindowEngine,
    TrainWindowError,
    WindowMergePolicy,
)

_NO_CUTOFF = 1.0e9


def _sample(
    train: str,
    seq: int,
    n_ppm: float,
    rate: float,
    tier: int = 1,
    cycle: float | None = None,
    weight: float = 1.0,
    bypassed: bool = False,
) -> BedTelemetrySample:
    return BedTelemetrySample(
        reactor_train=train,
        bed_tier=tier,
        sample_seq=seq,
        run_cycle_hour=10.0 + seq if cycle is None else cycle,
        bed_temp_c=395.0 + (seq % 7) * 0.5,
        h2_partial_mpa=15.0 + (seq % 3) * 0.2,
        lhsv_per_hr=0.6,
        feed_nitrogen_ppm=n_ppm,
        observed_denitro_rate=rate,
        is_bypassed=bypassed,
        sample_weight=weight,
    )


def _train_rows(train: str, count: int, n_ppm: float, rate: float) -> list[BedTelemetrySample]:
    return [
        _sample(train, i + 1, n_ppm + i * 2.0, rate - (n_ppm / 1.0e7) + (i % 5) * 0.001)
        for i in range(count)
    ]


class TestTrainEvalWindowEngine(unittest.TestCase):
    """Verify split/order/resume neutrality and per-train isolation at engine level."""

    def setUp(self) -> None:
        self.bench = HydroReplayBenchmarker()
        self.slicer = CatalystBedSlicer()
        raw = self.bench.generate_synthetic_bed_samples(count=120, seed=7)
        self.active = self.slicer.intake_and_filter(
            raw, BedSlicePolicy(cutoff_cycle_hour=None)
        ).active_samples

    def test_split_shuffle_and_snapshot_resume_match_whole(self) -> None:
        whole = TrainEvalWindowEngine()
        whole.merge_samples(self.active)
        ref = whole.evaluate_all()

        chunked = TrainEvalWindowEngine()
        for off in range(0, len(self.active), 17):
            chunked.merge_samples(self.active[off : off + 17])
        self.assertEqual(
            chunked.evaluate_overall().readout_digest, ref.overall.readout_digest
        )

        shuffled = list(self.active)
        random.Random(99).shuffle(shuffled)
        shuf = TrainEvalWindowEngine()
        for off in range(0, len(shuffled), 23):
            shuf.merge_samples(shuffled[off : off + 23])
        self.assertEqual(
            shuf.evaluate_overall().readout_digest, ref.overall.readout_digest
        )

        first = TrainEvalWindowEngine()
        first.merge_samples(self.active[:50])
        snapshot = first.export_snapshot()
        resumed = TrainEvalWindowEngine()
        resumed.restore_snapshot(snapshot, active_generation=9)
        resumed.merge_samples(self.active[50:])
        self.assertEqual(
            resumed.evaluate_overall().readout_digest, ref.overall.readout_digest
        )
        self.assertEqual(
            [t.readout_digest for t in resumed.evaluate_all().trains],
            [t.readout_digest for t in ref.trains],
        )

    def test_overall_digest_matches_legacy_whole_batch_fold(self) -> None:
        scaler = DenitroScaleNormalizer()
        scaler.update(self.active)
        folder = ReactorShardFolder()
        folder.accumulate(scaler.transform_samples(self.active))
        legacy = folder.quantize_readout()

        engine = TrainEvalWindowEngine()
        engine.merge_samples(self.active)
        overall = engine.evaluate_overall()
        self.assertEqual(overall.readout_digest, legacy.readout_digest)
        self.assertEqual(overall.mean_denitro_rate, legacy.mean_target)
        self.assertEqual(overall.mean_features, legacy.mean_features)
        self.assertEqual(overall.active_count, legacy.active_count)

    def test_per_train_evaluation_uses_only_own_readings(self) -> None:
        hi = _train_rows("TRAIN-HI", 40, 9200.0, 0.78)
        lo = _train_rows("TRAIN-LO", 40, 640.0, 0.95)

        joint = TrainEvalWindowEngine()
        joint.merge_samples(hi + lo)
        lo_joint = joint.evaluate_train("TRAIN-LO")

        solo = TrainEvalWindowEngine()
        solo.merge_samples(lo)
        lo_solo = solo.evaluate_train("TRAIN-LO")

        self.assertEqual(lo_joint, lo_solo)
        n_stats = {
            s.feature_name: s for s in lo_joint.feature_stats
        }["feed_nitrogen_ppm"]
        self.assertAlmostEqual(float(n_stats.mean), 640.0 + 2.0 * 19.5, places=6)

        # The legacy global scaler, by contrast, is skewed by the high-N train.
        global_scaler = DenitroScaleNormalizer()
        global_scaler.update(hi + lo)
        g_stats = global_scaler.snapshot_stats()[3]
        self.assertNotAlmostEqual(float(g_stats.mean), float(n_stats.mean), places=3)

    def test_retraction_and_unknown_train_errors(self) -> None:
        rows_a = _train_rows("TRAIN-A", 20, 3000.0, 0.9)
        rows_b = [
            BedTelemetrySample(**{**r.to_dict(), "sample_seq": 100 + i})
            for i, r in enumerate(_train_rows("TRAIN-A", 20, 3000.0, 0.9))
        ]
        engine = TrainEvalWindowEngine()
        engine.merge_samples(rows_a)
        digest_a = engine.evaluate_train("TRAIN-A").readout_digest
        engine.merge_samples(rows_b)
        engine.subtract_samples(rows_b)
        self.assertEqual(engine.evaluate_train("TRAIN-A").readout_digest, digest_a)

        with self.assertRaises(TrainWindowError):
            engine.evaluate_train("TRAIN-UNKNOWN")
        # Count guard: retracting more samples than merged is rejected.
        with self.assertRaises(TrainWindowError):
            engine.subtract_samples(_train_rows("TRAIN-A", 25, 3000.0, 0.9))
        with self.assertRaises(TrainWindowError):
            engine.subtract_samples(_train_rows("TRAIN-GHOST", 3, 1.0, 0.5))

    def test_empty_window_evaluation_is_zeroed(self) -> None:
        engine = TrainEvalWindowEngine()
        snap = engine.evaluate_all()
        self.assertEqual(snap.overall.active_count, 0)
        self.assertEqual(snap.overall.mean_denitro_rate, Decimal("0").quantize(Decimal("1e-11")))
        self.assertEqual(snap.trains, ())
        self.assertFalse(snap.overall.quarantined)

    def test_merge_policy_triggers_and_rationale(self) -> None:
        # Budget backstop: a silent known train suppresses completeness, so the
        # size budget (not a wait) eventually materializes the window.
        engine = TrainEvalWindowEngine(
            policy=WindowMergePolicy(max_pending_samples=5, min_pending_samples=1)
        )
        engine.merge_samples(
            _train_rows("TRAIN-A", 1, 1000.0, 0.9) + _train_rows("TRAIN-B", 1, 1000.0, 0.9)
        )
        engine.materialize()
        for _ in range(4):
            decision = engine.merge_samples(_train_rows("TRAIN-A", 1, 1000.0, 0.9))
            self.assertFalse(decision.materialize)
            self.assertIn("keep accumulating", decision.rationale)
        decision = engine.merge_samples(_train_rows("TRAIN-A", 1, 1000.0, 0.9))
        self.assertTrue(decision.materialize)
        self.assertIn("sample_budget", decision.triggers)
        self.assertIn("result-neutral", decision.rationale)

        # Completeness: fires exactly when every known train has reported.
        engine2 = TrainEvalWindowEngine(
            policy=WindowMergePolicy(max_pending_samples=1000, min_pending_samples=1)
        )
        engine2.merge_samples(
            _train_rows("TRAIN-A", 3, 1000.0, 0.9) + _train_rows("TRAIN-B", 3, 1000.0, 0.9)
        )
        engine2.materialize()
        engine2.merge_samples(_train_rows("TRAIN-A", 3, 1000.0, 0.9))
        self.assertNotIn("train_completeness", engine2.decide("commit").triggers)
        engine2.merge_samples(_train_rows("TRAIN-B", 3, 1000.0, 0.9))
        self.assertIn("train_completeness", engine2.decide("commit").triggers)

        # Read pull: an evaluation request materializes lazily instead of blocking.
        engine3 = TrainEvalWindowEngine(
            policy=WindowMergePolicy(max_pending_samples=1000, min_pending_samples=2)
        )
        engine3.merge_samples(_train_rows("TRAIN-A", 1, 1000.0, 0.9))
        self.assertFalse(engine3.decide("commit").materialize)
        read_decision = engine3.decide("read")
        self.assertTrue(read_decision.materialize)
        self.assertIn("read_pull", read_decision.triggers)

        with self.assertRaises(ValueError):
            WindowMergePolicy(max_pending_samples=0)
        with self.assertRaises(ValueError):
            WindowMergePolicy(max_pending_samples=2, min_pending_samples=5)


class TestTrainEvalWindowPipeline(unittest.TestCase):
    """Verify crash-resume, ordering, exclusion, and HTTP surface at pipeline level."""

    def setUp(self) -> None:
        self.bench = HydroReplayBenchmarker()
        self.samples = self.bench.generate_synthetic_bed_samples(count=240, seed=11)

    def _eval_view(self, pipe: HydroDenitroPipeline) -> dict[str, object]:
        report = pipe.get_evaluation()
        return {
            "overall_digest": report["overall"]["readout_digest"],
            "overall_rate": report["overall"]["mean_denitro_rate"],
            "train_digests": {t["scope"]: t["readout_digest"] for t in report["trains"]},
            "train_rates": {t["scope"]: t["mean_denitro_rate"] for t in report["trains"]},
        }

    def test_crash_resume_matches_whole_batch(self) -> None:
        whole = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            rec_whole = whole.commit_batch(
                "whole", self.samples, expected_generation=0, cutoff_cycle_hour=_NO_CUTOFF
            )
            ref = self._eval_view(whole)
        finally:
            whole.close()

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "ledger.sqlite")
            part = HydroDenitroPipeline(PipelineConfig(db_path=db_file))
            rec = part.commit_batch(
                "part-1", self.samples[:100], expected_generation=0, cutoff_cycle_hour=_NO_CUTOFF
            )
            part.close()  # simulate service interruption

            resumed = HydroDenitroPipeline(PipelineConfig(db_path=db_file))
            try:
                rec_resumed = resumed.commit_batch(
                    "part-2",
                    self.samples[100:],
                    expected_generation=rec["generation_id"],
                    cutoff_cycle_hour=_NO_CUTOFF,
                )
                self.assertEqual(self._eval_view(resumed), ref)
                # The commit receipt evaluation itself must match the whole-batch receipt.
                self.assertEqual(rec_resumed["evaluation"], rec_whole["evaluation"])
            finally:
                resumed.close()

    def test_out_of_order_split_matches_whole_batch(self) -> None:
        whole = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            whole.commit_batch("whole", self.samples, expected_generation=0, cutoff_cycle_hour=_NO_CUTOFF)
            ref = self._eval_view(whole)
        finally:
            whole.close()

        split = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            gen = 0
            for chunk in (self.samples[160:], self.samples[:80], self.samples[80:160]):
                rec = split.commit_batch(f"oo-{gen}", chunk, expected_generation=gen, cutoff_cycle_hour=_NO_CUTOFF)
                gen = rec["generation_id"]
            self.assertEqual(self._eval_view(split), ref)
        finally:
            split.close()

    def test_joint_high_low_nitrogen_trains_stay_isolated(self) -> None:
        hi = [r.to_dict() for r in _train_rows("TRAIN-HI", 30, 9000.0, 0.76)]
        lo = [r.to_dict() for r in _train_rows("TRAIN-LO", 30, 700.0, 0.95)]

        joint = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        solo = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            joint.commit_batch("joint", hi + lo, expected_generation=0, cutoff_cycle_hour=_NO_CUTOFF)
            solo.commit_batch("solo", lo, expected_generation=0, cutoff_cycle_hour=_NO_CUTOFF)
            lo_joint = {t["scope"]: t for t in joint.get_evaluation()["trains"]}["TRAIN-LO"]
            lo_solo = {t["scope"]: t for t in solo.get_evaluation()["trains"]}["TRAIN-LO"]
            self.assertEqual(lo_joint, lo_solo)
        finally:
            joint.close()
            solo.close()

    def test_bypassed_and_beyond_cutoff_readings_excluded(self) -> None:
        valid = [s.to_dict() for s in self.samples[:60]]
        tampered = [s.to_dict() for s in self.samples[:60]]
        tampered.append(
            BedTelemetrySample(**{**self.samples[0].to_dict(), "sample_seq": 900001, "is_bypassed": True}).to_dict()
        )
        tampered.append(
            BedTelemetrySample(**{**self.samples[1].to_dict(), "sample_seq": 900002, "run_cycle_hour": 99999.0}).to_dict()
        )

        clean = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        dirty = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            clean.commit_batch("clean", valid, expected_generation=0, cutoff_cycle_hour=720.0)
            rec = dirty.commit_batch("dirty", tampered, expected_generation=0, cutoff_cycle_hour=720.0)
            self.assertEqual(rec["bypassed_ignored"], 1)
            self.assertEqual(rec["future_window_excluded"], 1)
            self.assertEqual(self._eval_view(dirty), self._eval_view(clean))
        finally:
            clean.close()
            dirty.close()

    def test_retraction_and_rollback_restore_evaluation(self) -> None:
        pipe = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            first = pipe.commit_batch("b1", self.samples[:120], expected_generation=0, cutoff_cycle_hour=_NO_CUTOFF)
            after_first = self._eval_view(pipe)
            second = pipe.commit_batch(
                "b2", self.samples[120:200], expected_generation=first["generation_id"], cutoff_cycle_hour=_NO_CUTOFF
            )
            pipe.retract_samples(
                retraction_key="ret-1",
                batch_key="b2",
                raw_records=self.samples[120:200],
                expected_generation=second["generation_id"],
            )
            self.assertEqual(self._eval_view(pipe), after_first)

            pipe.commit_batch("b3", self.samples[120:200], expected_generation=first["generation_id"] + 2, cutoff_cycle_hour=_NO_CUTOFF)
            pipe.rollback_to_generation(target_generation=first["generation_id"])
            self.assertEqual(self._eval_view(pipe), after_first)
        finally:
            pipe.close()

    def test_idempotent_replay_returns_identical_evaluation(self) -> None:
        pipe = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            rec1 = pipe.commit_batch("same", self.samples[:80], expected_generation=0, cutoff_cycle_hour=_NO_CUTOFF)
            rec2 = pipe.commit_batch("same", self.samples[:80], expected_generation=0, cutoff_cycle_hour=_NO_CUTOFF)
            self.assertTrue(rec2["replayed"])
            self.assertEqual(rec1["evaluation"], rec2["evaluation"])
            self.assertEqual(rec1["merge_decision"], rec2["merge_decision"])
        finally:
            pipe.close()

    def test_http_eval_endpoint_reports_trains_and_rationale(self) -> None:
        pipe = HydroDenitroPipeline(PipelineConfig(db_path=":memory:"))
        try:
            dispatcher = HydroApiDispatcher(pipeline=pipe, benchmarker=self.bench)
            body = json.dumps(
                {
                    "batch_key": "api-eval",
                    "records": [s.to_dict() for s in self.samples[:40]],
                    "cutoff_cycle_hour": _NO_CUTOFF,
                }
            ).encode("utf-8")
            status, _ = dispatcher.dispatch("POST", "/api/v1/beds/commit", body)
            self.assertEqual(status, 200)

            status, report = dispatcher.dispatch("GET", "/api/v1/beds/eval")
            self.assertEqual(status, 200)
            self.assertIn("overall", report)
            self.assertIn("merge_decision", report)
            self.assertIn("rationale", report["merge_decision"])
            scopes = {t["scope"] for t in report["trains"]}
            self.assertEqual(scopes, {"TRAIN-A", "TRAIN-B"})

            status, routes = dispatcher.dispatch("GET", "/routes")
            self.assertEqual(status, 200)
            self.assertIn("/api/v1/beds/eval", {r["path"] for r in routes["routes"]})
        finally:
            pipe.close()


class TestTrainEvalWindowBenchmark(unittest.TestCase):
    """Verify the merge+evaluate path stays at or below the current 1000-sample cost."""

    def test_window_benchmark_not_above_legacy_bench(self) -> None:
        bench = HydroReplayBenchmarker()
        legacy = bench.run_memory_benchmark(items=1000, batches=20, seed=42)
        window = bench.run_window_eval_benchmark(items=1000, batches=20, seed=42)
        self.assertLessEqual(window.elapsed_ms, legacy.elapsed_ms)
        self.assertLessEqual(window.peak_memory_kib, legacy.peak_memory_kib)
        self.assertGreater(legacy.elapsed_ms, 0.0)
        self.assertGreater(window.peak_memory_kib, 0.0)

    def test_window_benchmark_digest_matches_whole_batch_fold(self) -> None:
        bench = HydroReplayBenchmarker()
        slicer = CatalystBedSlicer()
        raw = bench.generate_synthetic_bed_samples(1000, seed=42)
        active = slicer.intake_and_filter(raw, BedSlicePolicy(cutoff_cycle_hour=None)).active_samples
        scaler = DenitroScaleNormalizer()
        scaler.update(active)
        folder = ReactorShardFolder()
        folder.accumulate(scaler.transform_samples(active))
        report = bench.run_window_eval_benchmark(items=1000, batches=20, seed=42)
        self.assertEqual(report.readout_digest, folder.quantize_readout().readout_digest)


if __name__ == "__main__":
    unittest.main()
