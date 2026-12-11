"""Unit tests for hydro_grad_accum damped micro-batch gradient accumulation."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from coaltar_hydro_denitro.catalyst_bed_slice import BedTelemetrySample
from coaltar_hydro_denitro.denitro_scale_norm import DenitroScaleNormalizer
from coaltar_hydro_denitro.hydro_grad_accum import (
    GradAccumConfig,
    GradGenerationError,
    HydroGradientAccumulator,
)


def _scaled_dataset(count: int = 12):
    samples = [
        BedTelemetrySample(
            reactor_train="TRAIN-A",
            bed_tier=(i % 4) + 1,
            sample_seq=i + 1,
            run_cycle_hour=float((i + 1) * 15),
            bed_temp_c=391.0 + i * 1.4,
            h2_partial_mpa=14.8 + (i % 3) * 0.5,
            lhsv_per_hr=0.52 + (i % 4) * 0.08,
            feed_nitrogen_ppm=4300.0 + i * 95.0,
            observed_denitro_rate=0.90 + (i % 3) * 0.025,
            sample_weight=1.0 + (i % 2) * 0.5,
        )
        for i in range(count)
    ]
    scaler = DenitroScaleNormalizer()
    scaler.update(samples)
    return scaler.transform_samples(samples)


class TestHydroGradAccum(unittest.TestCase):
    """Verify micro-batch equivalence, L2 clipping, cycle decay, and rollback wipe."""

    def setUp(self) -> None:
        self.scaled = _scaled_dataset(12)

    def test_single_micro_full_and_shuffled_steps_are_bit_identical(self) -> None:
        full = HydroGradientAccumulator()
        full.stage_micro_batch(self.scaled)
        rec_full = full.finalize_step()

        single = HydroGradientAccumulator()
        for item in self.scaled:
            single.stage_micro_batch([item])
        rec_single = single.finalize_step()

        shuffled = list(self.scaled)
        random.Random(2026).shuffle(shuffled)
        micro = HydroGradientAccumulator()
        for i in range(0, len(shuffled), 4):
            micro.stage_micro_batch(shuffled[i : i + 4])
        rec_micro = micro.finalize_step()

        self.assertEqual(rec_full.weights, rec_single.weights)
        self.assertEqual(rec_full.bias, rec_single.bias)
        self.assertEqual(rec_full.weights, rec_micro.weights)
        self.assertEqual(rec_full.bias, rec_micro.bias)

    def test_l2_norm_clipping_triggers_on_large_gradients(self) -> None:
        cfg = GradAccumConfig(max_grad_norm=Decimal("0.01"))
        acc = HydroGradientAccumulator(config=cfg)
        acc.stage_micro_batch(self.scaled)
        receipt = acc.finalize_step()
        self.assertTrue(receipt.was_clipped)
        self.assertGreater(receipt.grad_norm_before_clip, Decimal("0.01"))

    def test_cycle_decay_reduces_effective_learning_rate(self) -> None:
        acc = HydroGradientAccumulator(
            GradAccumConfig(base_learning_rate=Decimal("0.10"), cycle_decay_rate=Decimal("0.25"))
        )
        acc.stage_micro_batch(self.scaled[:6])
        r1 = acc.finalize_step()
        acc.stage_micro_batch(self.scaled[6:])
        r2 = acc.finalize_step()
        self.assertGreater(r1.effective_lr, r2.effective_lr)
        self.assertEqual(r2.step_index, 2)

    def test_rollback_restore_wipes_staged_micro_batch_buffer(self) -> None:
        acc = HydroGradientAccumulator(initial_generation=0)
        snap0 = acc.export_snapshot()
        acc.stage_micro_batch(self.scaled[:6], expected_generation=0)
        acc.finalize_step(expected_generation=0, next_generation=1)

        acc.stage_micro_batch(self.scaled[6:], expected_generation=1)
        self.assertEqual(acc.staged_buffer.staged_count, 6)

        acc.restore_snapshot(snap0, active_generation=2)
        self.assertEqual(acc.staged_buffer.staged_count, 0)
        self.assertEqual(acc.state.step_index, 0)
        self.assertEqual(acc.state.generation, 2)

    def test_generation_fencing_blocks_stale_staging_and_step(self) -> None:
        acc = HydroGradientAccumulator(initial_generation=1)
        with self.assertRaises(GradGenerationError):
            acc.stage_micro_batch(self.scaled[:3], expected_generation=0)
        acc.stage_micro_batch(self.scaled[:3], expected_generation=1)
        with self.assertRaises(GradGenerationError):
            acc.finalize_step(expected_generation=0)

    def test_empty_staged_finalize_raises_and_prediction_works(self) -> None:
        acc = HydroGradientAccumulator()
        with self.assertRaises(ValueError):
            acc.finalize_step()
        pred = acc.predict_rate(self.scaled[0].scaled_features)
        self.assertEqual(pred, Decimal("0.85000000000"))


if __name__ == "__main__":
    unittest.main()
