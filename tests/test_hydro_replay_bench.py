"""Unit tests for hydro_replay_bench six-mode parity, fault replay, and benchmark."""

from __future__ import annotations

import unittest
from decimal import Decimal

from coaltar_hydro_denitro.hydro_replay_bench import HydroReplayBenchmarker


class TestHydroReplayBench(unittest.TestCase):
    """Verify six-mode parity, fault-replay suite, and bounded-memory benchmark."""

    def setUp(self) -> None:
        self.bench = HydroReplayBenchmarker()

    def test_six_mode_parity_exact_zero_drift(self) -> None:
        report = self.bench.run_six_mode_parity(batch_size=3, num_shards=4, seed=1512)
        self.assertTrue(report.all_modes_identical)
        self.assertEqual(report.max_abs_diff, Decimal("0"))
        self.assertEqual(len(report.modes), 6)
        digests = {mode.readout_digest for mode in report.modes}
        self.assertEqual(len(digests), 1)

    def test_six_mode_parity_holds_under_large_temperature_offset(self) -> None:
        shifted = self.bench.generate_synthetic_bed_samples(
            count=15,
            seed=99,
            base_temp_offset=1.0e7,
        )
        report = self.bench.run_six_mode_parity(samples=shifted, batch_size=4, num_shards=3, seed=99)
        self.assertTrue(report.all_modes_identical)
        self.assertEqual(report.max_abs_diff, Decimal("0"))

    def test_fault_replay_suite_passes_all_six_checks(self) -> None:
        report = self.bench.run_fault_replay()
        self.assertTrue(report.all_passed)
        self.assertTrue(report.parity_identical)
        self.assertEqual(len(report.checks), 6)
        self.assertTrue(all(check.passed for check in report.checks))

    def test_memory_benchmark_reports_positive_metrics_and_bounded_memory(self) -> None:
        small = self.bench.run_memory_benchmark(items=60, batches=6, seed=11)
        large = self.bench.run_memory_benchmark(items=240, batches=12, seed=11)
        self.assertGreater(small.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(small.p95_batch_latency_ms, 0.0)
        self.assertGreater(small.peak_memory_kib, 0.0)
        self.assertLess(large.bytes_per_item, small.bytes_per_item * 4.0)

    def test_synthetic_generator_is_deterministic_per_seed(self) -> None:
        a = self.bench.generate_synthetic_bed_samples(count=10, seed=55)
        b = self.bench.generate_synthetic_bed_samples(count=10, seed=55)
        self.assertEqual(a, b)

    def test_invalid_benchmark_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.bench.run_memory_benchmark(items=0, batches=5)
        with self.assertRaises(ValueError):
            self.bench.run_memory_benchmark(items=10, batches=0)


if __name__ == "__main__":
    unittest.main()
