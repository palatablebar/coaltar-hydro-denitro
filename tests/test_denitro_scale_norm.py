"""Unit tests for denitro_scale_norm shifted central-moment scaling."""

from __future__ import annotations

import unittest
from decimal import Decimal

from coaltar_hydro_denitro.catalyst_bed_slice import BedTelemetrySample
from coaltar_hydro_denitro.denitro_scale_norm import (
    DenitroScaleNormalizer,
    ScalerGenerationError,
)


def _bed(seq: int, temp: float, h2: float = 15.0, lhsv: float = 0.6, n_ppm: float = 4500.0) -> BedTelemetrySample:
    return BedTelemetrySample(
        reactor_train="TRAIN-A",
        bed_tier=(seq % 3) + 1,
        sample_seq=seq,
        run_cycle_hour=float(seq * 10),
        bed_temp_c=temp,
        h2_partial_mpa=h2,
        lhsv_per_hr=lhsv,
        feed_nitrogen_ppm=n_ppm,
        observed_denitro_rate=0.92,
    )


class TestDenitroScaleNorm(unittest.TestCase):
    """Verify shift invariance, zero-variance/empty safety, batch merge parity, and retraction."""

    def test_large_offset_shift_invariance_resists_cancellation(self) -> None:
        deltas = [0.1, 0.4, 0.9, 1.6, 2.5, 3.6]
        plain = [_bed(i + 1, 390.0 + d) for i, d in enumerate(deltas)]
        shifted = [_bed(i + 1, 1.0e8 + 390.0 + d) for i, d in enumerate(deltas)]

        sc_plain = DenitroScaleNormalizer()
        sc_shift = DenitroScaleNormalizer()
        sc_plain.update(plain)
        sc_shift.update(shifted)

        stat_plain = sc_plain.snapshot_stats()[0]
        stat_shift = sc_shift.snapshot_stats()[0]
        self.assertEqual(stat_plain.variance, stat_shift.variance)
        self.assertEqual(stat_plain.std_dev, stat_shift.std_dev)
        self.assertGreater(stat_plain.variance, Decimal("0"))

        norm_plain = [s.quantized_features[0] for s in sc_plain.transform_samples(plain)]
        norm_shift = [s.quantized_features[0] for s in sc_shift.transform_samples(shifted)]
        self.assertEqual(norm_plain, norm_shift)

    def test_incremental_merge_matches_full_batch_and_shuffled_order(self) -> None:
        samples = [_bed(i, 385.0 + i * 1.7, 14.0 + i * 0.3, 0.5 + i * 0.04, 4000.0 + i * 120.0) for i in range(1, 10)]
        full = DenitroScaleNormalizer()
        full.update(samples)

        micro = DenitroScaleNormalizer()
        for start in range(0, len(samples), 2):
            micro.update(samples[start : start + 2])

        rev = DenitroScaleNormalizer()
        for row in reversed(samples):
            rev.update([row])

        self.assertEqual(full.snapshot_stats(), micro.snapshot_stats())
        self.assertEqual(full.snapshot_stats(), rev.snapshot_stats())

    def test_zero_variance_uses_safe_unit_scale_fallback(self) -> None:
        constant = [_bed(i, 400.0, 15.0, 0.65, 5000.0) for i in range(1, 5)]
        scaler = DenitroScaleNormalizer()
        scaler.update(constant)
        stats = scaler.snapshot_stats()
        for st in stats:
            self.assertEqual(st.variance, Decimal("0.00000000000"))
            self.assertEqual(st.std_dev, Decimal("1.00000000000"))
            self.assertTrue(st.scale_fallback_used)
            self.assertFalse(st.is_empty)
        transformed = scaler.transform_samples(constant)
        for item in transformed:
            self.assertEqual(item.quantized_features, (Decimal("0.00000000000"),) * 4)

    def test_empty_bed_state_returns_safe_defaults(self) -> None:
        scaler = DenitroScaleNormalizer()
        stats = scaler.snapshot_stats()
        self.assertEqual(len(stats), 4)
        for st in stats:
            self.assertTrue(st.is_empty)
            self.assertEqual(st.mean, Decimal("0.00000000000"))
            self.assertEqual(st.std_dev, Decimal("1.00000000000"))

    def test_exact_retraction_restores_prior_moments(self) -> None:
        part_a = [_bed(i, 390.0 + i * 2.1, 14.5 + i * 0.2) for i in range(1, 6)]
        part_b = [_bed(i, 415.0 + i * 3.3, 13.1 + i * 0.1) for i in range(6, 9)]

        ref = DenitroScaleNormalizer()
        ref.update(part_a)

        live = DenitroScaleNormalizer()
        live.update(part_a)
        live.update(part_b)
        live.retract_samples(part_b)

        self.assertEqual(live.snapshot_stats(), ref.snapshot_stats())
        self.assertEqual(live.state.active_count, len(part_a))

    def test_generation_fencing_and_checkpoint_restore(self) -> None:
        samples = [_bed(1, 392.0), _bed(2, 398.0)]
        scaler = DenitroScaleNormalizer(initial_generation=0)
        snap0 = scaler.export_snapshot()
        scaler.update(samples, expected_generation=0, next_generation=1)

        with self.assertRaises(ScalerGenerationError):
            scaler.update(samples, expected_generation=0, next_generation=2)

        scaler.restore_snapshot(snap0, active_generation=2)
        self.assertEqual(scaler.state.generation, 2)
        self.assertEqual(scaler.state.active_count, 0)


if __name__ == "__main__":
    unittest.main()
