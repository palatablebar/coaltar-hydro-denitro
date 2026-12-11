"""Unit tests for reactor_shard_fold exact rational reduction and retraction."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from coaltar_hydro_denitro.catalyst_bed_slice import BedTelemetrySample, CatalystBedSlicer
from coaltar_hydro_denitro.denitro_scale_norm import DenitroScaleNormalizer
from coaltar_hydro_denitro.reactor_shard_fold import ReactorShardFolder, ShardFoldError


def _make_dataset(count: int = 12) -> tuple[BedTelemetrySample, ...]:
    return tuple(
        BedTelemetrySample(
            reactor_train="TRAIN-A" if i % 2 == 0 else "TRAIN-B",
            bed_tier=(i % 4) + 1,
            sample_seq=i + 1,
            run_cycle_hour=float((i + 1) * 12),
            bed_temp_c=390.0 + i * 1.5,
            h2_partial_mpa=14.5 + (i % 5) * 0.4,
            lhsv_per_hr=0.55 + (i % 3) * 0.1,
            feed_nitrogen_ppm=4100.0 + i * 150.0,
            observed_denitro_rate=0.88 + (i % 4) * 0.02,
            sample_weight=1.0 + (i % 3) * 0.5,
        )
        for i in range(count)
    )


class TestReactorShardFold(unittest.TestCase):
    """Verify exact rational order invariance, multi-shard fold, retraction, and fencing."""

    def setUp(self) -> None:
        self.samples = _make_dataset(12)
        self.scaler = DenitroScaleNormalizer()
        self.scaler.update(self.samples)
        self.scaled = self.scaler.transform_samples(self.samples)

    def test_single_micro_full_and_shuffled_fold_identical(self) -> None:
        full_folder = ReactorShardFolder()
        full_folder.accumulate(self.scaled)
        ref = full_folder.quantize_readout()

        single_folder = ReactorShardFolder()
        for item in self.scaled:
            single_folder.accumulate([item])

        shuffled = list(self.scaled)
        random.Random(101).shuffle(shuffled)
        shuf_folder = ReactorShardFolder()
        for idx in range(0, len(shuffled), 3):
            shuf_folder.accumulate(shuffled[idx : idx + 3])

        self.assertEqual(ref.readout_digest, single_folder.quantize_readout().readout_digest)
        self.assertEqual(ref.readout_digest, shuf_folder.quantize_readout().readout_digest)
        self.assertEqual(ref.mean_features, shuf_folder.quantize_readout().mean_features)

    def test_multi_shard_fold_matches_global_reduction(self) -> None:
        slicer = CatalystBedSlicer()
        shards = slicer.split_into_shards(self.samples, num_shards=4)
        folder = ReactorShardFolder()
        shard_states = [
            folder.fold_scaled_batch(self.scaler.transform_samples(sh.samples))
            for sh in shards
        ]
        folded = folder.fold_many_shards(reversed(shard_states))
        direct = folder.fold_scaled_batch(self.scaled)
        self.assertEqual(
            folder.quantize_readout(folded).readout_digest,
            folder.quantize_readout(direct).readout_digest,
        )

    def test_duplicate_sample_id_rejected(self) -> None:
        folder = ReactorShardFolder()
        folder.accumulate(self.scaled[:4])
        with self.assertRaises(ShardFoldError):
            folder.accumulate(self.scaled[2:6])

    def test_late_bed_retraction_restores_exact_subset_state(self) -> None:
        ref = ReactorShardFolder()
        ref.accumulate(self.scaled[:8])

        live = ReactorShardFolder()
        live.accumulate(self.scaled[:8])
        live.accumulate(self.scaled[8:])
        delta = live.apply_retraction(self.scaled[8:])
        self.assertEqual(delta.retracted_count, 4)
        self.assertEqual(
            live.quantize_readout().readout_digest,
            ref.quantize_readout().readout_digest,
        )
        with self.assertRaises(ShardFoldError):
            live.apply_retraction(self.scaled[8:])

    def test_empty_fold_readout_returns_zeroes(self) -> None:
        folder = ReactorShardFolder()
        readout = folder.quantize_readout()
        self.assertEqual(readout.active_count, 0)
        self.assertEqual(readout.mean_target, Decimal("0.00000000000"))

    def test_snapshot_roundtrip_and_generation_fencing(self) -> None:
        folder = ReactorShardFolder(initial_generation=0)
        snap0 = folder.export_snapshot()
        folder.accumulate(self.scaled[:5], expected_generation=0, next_generation=1)
        with self.assertRaises(ShardFoldError):
            folder.accumulate(self.scaled[5:], expected_generation=0, next_generation=2)
        folder.restore_snapshot(snap0, active_generation=3)
        self.assertEqual(folder.state.generation, 3)
        self.assertEqual(folder.state.active_count, 0)


if __name__ == "__main__":
    unittest.main()
