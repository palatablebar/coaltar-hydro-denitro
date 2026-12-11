"""Unit tests for coking_drift_gate drift alerts, extreme scores, and quarantine."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from coaltar_hydro_denitro.catalyst_bed_slice import BedTelemetrySample
from coaltar_hydro_denitro.coking_drift_gate import (
    CokingDriftConfig,
    CokingDriftGate,
    DriftGateGenerationError,
)
from coaltar_hydro_denitro.reactor_shard_fold import FoldQuantizedReadout


def _readout(mean_target: str = "0.93000000000", gen: int = 0) -> FoldQuantizedReadout:
    zero = Decimal("0.00000000000")
    return FoldQuantizedReadout(
        generation=gen,
        active_count=4,
        total_weight=Decimal("4.00000000000"),
        mean_features=(zero, zero, zero, zero),
        mean_target=Decimal(mean_target),
        mean_cross=(zero, zero, zero, zero),
        readout_digest="0" * 64,
    )


def _bed_row(train: str, tier: int, seq: int, temp: float, h2: float, rate: float) -> BedTelemetrySample:
    return BedTelemetrySample(
        reactor_train=train,
        bed_tier=tier,
        sample_seq=seq,
        run_cycle_hour=float(seq * 10),
        bed_temp_c=temp,
        h2_partial_mpa=h2,
        lhsv_per_hr=0.6,
        feed_nitrogen_ppm=4500.0,
        observed_denitro_rate=rate,
    )


class TestCokingDriftGate(unittest.TestCase):
    """Verify overflow/underflow-safe weights, coking quarantine, drift alerts, and fencing."""

    def test_extreme_high_and_low_scores_normalize_without_overflow_or_nan(self) -> None:
        gate = CokingDriftGate()
        hi = gate.normalize_bed_weights({"A:B1": 1500.0, "A:B2": 1499.0, "A:B3": 1498.0})
        lo = gate.normalize_bed_weights({"A:B1": -1500.0, "A:B2": -1501.0, "A:B3": -1502.0})
        self.assertTrue(all(math.isfinite(v) for v in hi.values()))
        self.assertTrue(all(math.isfinite(v) for v in lo.values()))
        self.assertAlmostEqual(sum(hi.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(lo.values()), 1.0, places=6)
        self.assertEqual(hi, lo)

    def test_coked_outlier_bed_is_quarantined_with_zero_weight(self) -> None:
        gate = CokingDriftGate(CokingDriftConfig(quarantine_z_threshold=3.0))
        batch = [
            _bed_row("TRAIN-A", 1, 1, 394.0, 15.1, 0.94),
            _bed_row("TRAIN-A", 2, 2, 395.0, 15.0, 0.93),
            _bed_row("TRAIN-A", 3, 3, 396.0, 14.9, 0.92),
            _bed_row("TRAIN-B", 1, 4, 395.5, 15.0, 0.93),
            _bed_row("TRAIN-B", 4, 5, 458.0, 9.5, 0.32),
        ]
        report = gate.evaluate_batch(batch, _readout("0.81000000000"))
        self.assertIn("TRAIN-B:B4", report.quarantined_beds)
        self.assertEqual(report.normalized_weights["TRAIN-B:B4"], 0.0)
        self.assertEqual(report.healthy_bed_count, 4)
        self.assertAlmostEqual(sum(report.normalized_weights.values()), 1.0, places=6)

    def test_cross_batch_drift_triggers_alert_against_baseline(self) -> None:
        gate = CokingDriftGate(CokingDriftConfig(drift_alert_threshold=0.25))
        healthy = [
            _bed_row("TRAIN-A", 1, 1, 392.0, 15.2, 0.95),
            _bed_row("TRAIN-A", 2, 2, 394.0, 15.0, 0.94),
        ]
        r1 = gate.evaluate_batch(healthy, _readout("0.94500000000"), expected_generation=0, next_generation=1)
        self.assertFalse(r1.drift_alert)
        self.assertEqual(r1.drift_magnitude, 0.0)

        drifted = [
            _bed_row("TRAIN-A", 1, 3, 412.0, 14.2, 0.78),
            _bed_row("TRAIN-A", 2, 4, 414.0, 14.0, 0.76),
        ]
        r2 = gate.evaluate_batch(drifted, _readout("0.77000000000"), expected_generation=1, next_generation=2)
        self.assertTrue(r2.drift_alert)
        self.assertGreater(r2.drift_magnitude, 0.25)

    def test_empty_batch_and_all_quarantined_return_safe_zero_weights(self) -> None:
        gate = CokingDriftGate()
        rep = gate.evaluate_batch([], _readout("0.00000000000"))
        self.assertEqual(rep.healthy_bed_count, 0)
        self.assertEqual(rep.normalized_weights, {})
        all_q = gate.normalize_bed_weights({"A:B1": -1.0, "A:B2": -2.0}, quarantined=("A:B1", "A:B2"))
        self.assertEqual(all_q, {"A:B1": 0.0, "A:B2": 0.0})

    def test_generation_fencing_and_rollback_clears_post_rollback_quarantine(self) -> None:
        gate = CokingDriftGate(initial_generation=0)
        snap0 = gate.export_snapshot()
        bad_batch = [
            _bed_row("TRAIN-A", 1, 1, 394.0, 15.0, 0.94),
            _bed_row("TRAIN-B", 4, 2, 465.0, 9.0, 0.25),
        ]
        gate.evaluate_batch(bad_batch, _readout(), expected_generation=0, next_generation=1)
        self.assertIn("TRAIN-B:B4", gate.state.quarantined_beds)

        with self.assertRaises(DriftGateGenerationError):
            gate.evaluate_batch(bad_batch, _readout(), expected_generation=0, next_generation=2)

        gate.restore_snapshot(snap0, active_generation=2)
        self.assertEqual(gate.state.generation, 2)
        self.assertEqual(len(gate.state.quarantined_beds), 0)

    def test_non_finite_score_raises_value_error(self) -> None:
        gate = CokingDriftGate()
        with self.assertRaises(ValueError):
            gate.normalize_bed_weights({"A:B1": float("nan")})


if __name__ == "__main__":
    unittest.main()
