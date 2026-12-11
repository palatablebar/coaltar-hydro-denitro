"""Unit tests for catalyst_bed_slice intake, masking, causal cutoff, and sharding."""

from __future__ import annotations

import unittest

from coaltar_hydro_denitro.catalyst_bed_slice import (
    BedSlicePolicy,
    BedTelemetrySample,
    CatalystBedSlicer,
    TelemetryValidationError,
)


def _sample(
    train: str = "TRAIN-A",
    tier: int = 1,
    seq: int = 1,
    cycle_hr: float = 48.0,
    temp: float = 396.0,
    h2: float = 15.2,
    lhsv: float = 0.62,
    n_ppm: float = 4800.0,
    rate: float = 0.93,
    bypassed: bool = False,
    weight: float = 1.0,
) -> BedTelemetrySample:
    return BedTelemetrySample(
        reactor_train=train,
        bed_tier=tier,
        sample_seq=seq,
        run_cycle_hour=cycle_hr,
        bed_temp_c=temp,
        h2_partial_mpa=h2,
        lhsv_per_hr=lhsv,
        feed_nitrogen_ppm=n_ppm,
        observed_denitro_rate=rate,
        is_bypassed=bypassed,
        sample_weight=weight,
    )


class TestCatalystBedSlice(unittest.TestCase):
    """Verify intake validation, causal run-cycle windowing, padding isolation, and sharding."""

    def setUp(self) -> None:
        self.slicer = CatalystBedSlicer()

    def test_canonical_sorting_and_digest_invariance(self) -> None:
        rows = [
            _sample("TRAIN-B", 2, 5),
            _sample("TRAIN-A", 1, 2),
            _sample("TRAIN-A", 1, 1),
            _sample("TRAIN-B", 1, 3),
        ]
        res_a = self.slicer.intake_and_filter(rows)
        res_b = self.slicer.intake_and_filter(list(reversed(rows)))
        self.assertEqual([r.canonical_key for r in res_a.active_samples], [
            ("TRAIN-A", 1, 1),
            ("TRAIN-A", 1, 2),
            ("TRAIN-B", 1, 3),
            ("TRAIN-B", 2, 5),
        ])
        self.assertEqual(res_a.canonical_digest, res_b.canonical_digest)

    def test_causal_run_cycle_cutoff_excludes_future_records(self) -> None:
        rows = [
            _sample(seq=1, cycle_hr=100.0),
            _sample(seq=2, cycle_hr=240.0),
            _sample(seq=3, cycle_hr=240.01),
            _sample(seq=4, cycle_hr=500.0),
        ]
        res = self.slicer.intake_and_filter(rows, BedSlicePolicy(cutoff_cycle_hour=240.0))
        self.assertEqual(len(res.active_samples), 2)
        self.assertEqual(res.future_window_count, 2)
        self.assertIn("TRAIN-A:B1:3", res.rejected_ids)

    def test_bypassed_padding_with_non_finite_sentinels_is_isolated(self) -> None:
        active = [_sample(seq=1), _sample(seq=2), _sample(seq=3)]
        padded = self.slicer.inject_bypassed_padding(active, pad_every=1)
        res_plain = self.slicer.intake_and_filter(active)
        res_padded = self.slicer.intake_and_filter(padded)
        self.assertEqual(res_padded.bypassed_count, 3)
        self.assertEqual(res_padded.non_finite_count, 0)
        self.assertEqual(res_plain.canonical_digest, res_padded.canonical_digest)

    def test_non_finite_and_out_of_bound_active_records_rejected(self) -> None:
        rows = [
            _sample(seq=1, temp=float("nan")),
            _sample(seq=2, h2=float("inf")),
            _sample(seq=3, weight=0.0),
            _sample(seq=4, rate=1.25),
            _sample(seq=5, rate=0.91),
        ]
        res = self.slicer.intake_and_filter(rows, BedSlicePolicy(strict_non_finite=False))
        self.assertEqual(len(res.active_samples), 1)
        self.assertEqual(res.non_finite_count, 4)
        self.assertEqual(res.active_samples[0].sample_seq, 5)
        with self.assertRaises(TelemetryValidationError):
            self.slicer.intake_and_filter(rows, BedSlicePolicy(strict_non_finite=True))

    def test_deterministic_sharding_across_input_permutations(self) -> None:
        rows = [_sample(train="TRAIN-A" if i % 2 == 0 else "TRAIN-B", tier=(i % 4) + 1, seq=i) for i in range(1, 17)]
        shards_a = self.slicer.split_into_shards(rows, num_shards=4)
        shards_b = self.slicer.split_into_shards(list(reversed(rows)), num_shards=4)
        self.assertEqual([s.digest for s in shards_a], [s.digest for s in shards_b])
        self.assertEqual(sum(len(s.samples) for s in shards_a), 16)

    def test_parse_sample_dict_and_validation_errors(self) -> None:
        parsed = self.slicer.parse_sample(_sample(seq=9).to_dict())
        self.assertEqual(parsed.sample_id, "TRAIN-A:B1:9")
        with self.assertRaises(TelemetryValidationError):
            self.slicer.parse_sample({"reactor_train": "", "bed_tier": 1, "sample_seq": 1})
        with self.assertRaises(TelemetryValidationError):
            self.slicer.slice_micro_batches([parsed], batch_size=0)


if __name__ == "__main__":
    unittest.main()
