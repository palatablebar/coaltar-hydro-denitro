"""Telemetry intake validation, causal run-cycle filtering, and canonical sharding."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping

from .contracts import (
    BedShard,
    BedSlicePolicy,
    BedSliceResult,
    BedTelemetrySample,
    TelemetryValidationError,
)


class CatalystBedSlicer:
    """Normalizes fixed-bed hydrocracking records into canonical deterministic slices."""

    def __init__(self, default_policy: BedSlicePolicy | None = None) -> None:
        self._default_policy = default_policy or BedSlicePolicy()

    @property
    def default_policy(self) -> BedSlicePolicy:
        """Return default slicing policy."""
        return self._default_policy

    def parse_sample(self, raw: Mapping[str, object]) -> BedTelemetrySample:
        """Parse a dictionary payload into a typed BedTelemetrySample."""
        try:
            reactor_train = str(raw["reactor_train"]).strip()
            bed_tier = int(raw["bed_tier"])
            sample_seq = int(raw["sample_seq"])
            run_cycle_hour = float(raw["run_cycle_hour"])
            bed_temp_c = float(raw["bed_temp_c"])
            h2_partial_mpa = float(raw["h2_partial_mpa"])
            lhsv_per_hr = float(raw["lhsv_per_hr"])
            feed_nitrogen_ppm = float(raw["feed_nitrogen_ppm"])
            observed_denitro_rate = float(raw["observed_denitro_rate"])
            is_bypassed = bool(raw.get("is_bypassed", False))
            sample_weight = float(raw.get("sample_weight", 1.0))
        except (KeyError, TypeError, ValueError) as exc:
            raise TelemetryValidationError(f"Malformed telemetry record: {exc}") from exc

        if not reactor_train:
            raise TelemetryValidationError("reactor_train must be non-empty")
        if bed_tier < 0:
            raise TelemetryValidationError("bed_tier must be non-negative")
        if sample_seq < 0:
            raise TelemetryValidationError("sample_seq must be non-negative")

        return BedTelemetrySample(
            reactor_train=reactor_train,
            bed_tier=bed_tier,
            sample_seq=sample_seq,
            run_cycle_hour=run_cycle_hour,
            bed_temp_c=bed_temp_c,
            h2_partial_mpa=h2_partial_mpa,
            lhsv_per_hr=lhsv_per_hr,
            feed_nitrogen_ppm=feed_nitrogen_ppm,
            observed_denitro_rate=observed_denitro_rate,
            is_bypassed=is_bypassed,
            sample_weight=sample_weight,
        )

    def _is_active_record_valid(
        self,
        sample: BedTelemetrySample,
        policy: BedSlicePolicy,
    ) -> bool:
        """Verify all numeric fields are finite and within physical operating bounds."""
        numeric_fields = (
            sample.run_cycle_hour,
            sample.bed_temp_c,
            sample.h2_partial_mpa,
            sample.lhsv_per_hr,
            sample.feed_nitrogen_ppm,
            sample.observed_denitro_rate,
            sample.sample_weight,
        )
        if not all(math.isfinite(val) for val in numeric_fields):
            return False
        if sample.sample_weight <= 0.0:
            return False
        if not (policy.min_denitro_rate <= sample.observed_denitro_rate <= policy.max_denitro_rate):
            return False
        return True

    def intake_and_filter(
        self,
        records: Iterable[BedTelemetrySample | Mapping[str, object]],
        policy: BedSlicePolicy | None = None,
    ) -> BedSliceResult:
        """Filter bypassed, non-finite, and future-window rows, then sort canonically."""
        active_policy = policy or self._default_policy
        if active_policy.cutoff_cycle_hour is not None and not math.isfinite(
            active_policy.cutoff_cycle_hour
        ):
            raise TelemetryValidationError("cutoff_cycle_hour must be finite when provided")

        bypassed_count = 0
        non_finite_count = 0
        future_window_count = 0
        rejected_ids: list[str] = []
        valid_by_key: dict[tuple[str, int, int], BedTelemetrySample] = {}

        for item in records:
            sample = item if isinstance(item, BedTelemetrySample) else self.parse_sample(item)
            if sample.is_bypassed:
                bypassed_count += 1
                continue

            if not self._is_active_record_valid(sample, active_policy):
                non_finite_count += 1
                rejected_ids.append(sample.sample_id)
                if active_policy.strict_non_finite:
                    raise TelemetryValidationError(
                        f"Active telemetry sample {sample.sample_id} failed numeric validation"
                    )
                continue

            if (
                active_policy.cutoff_cycle_hour is not None
                and sample.run_cycle_hour > active_policy.cutoff_cycle_hour
            ):
                future_window_count += 1
                rejected_ids.append(sample.sample_id)
                continue

            valid_by_key[sample.canonical_key] = sample

        sorted_keys = sorted(valid_by_key.keys())
        active_samples = tuple(valid_by_key[key] for key in sorted_keys)
        rejected_ids.sort()
        canonical_digest = self.compute_samples_digest(active_samples)

        return BedSliceResult(
            active_samples=active_samples,
            bypassed_count=bypassed_count,
            non_finite_count=non_finite_count,
            future_window_count=future_window_count,
            rejected_ids=tuple(rejected_ids),
            canonical_digest=canonical_digest,
            cutoff_cycle_hour=active_policy.cutoff_cycle_hour,
        )

    def compute_samples_digest(self, samples: Iterable[BedTelemetrySample]) -> str:
        """Compute deterministic SHA-256 digest over canonically ordered samples."""
        ordered = sorted(samples, key=lambda row: row.canonical_key)
        canonical_payload = [
            [
                row.reactor_train,
                row.bed_tier,
                row.sample_seq,
                repr(row.run_cycle_hour),
                repr(row.bed_temp_c),
                repr(row.h2_partial_mpa),
                repr(row.lhsv_per_hr),
                repr(row.feed_nitrogen_ppm),
                repr(row.observed_denitro_rate),
                repr(row.sample_weight),
            ]
            for row in ordered
        ]
        encoded = json.dumps(canonical_payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    def split_into_shards(
        self,
        samples: Iterable[BedTelemetrySample],
        num_shards: int | None = None,
    ) -> tuple[BedShard, ...]:
        """Deterministically assign active samples across shards by canonical key hash."""
        shard_count = num_shards if num_shards is not None else self._default_policy.num_shards
        if shard_count <= 0:
            raise TelemetryValidationError("num_shards must be positive")

        buckets: list[list[BedTelemetrySample]] = [[] for _ in range(shard_count)]
        ordered = sorted(
            (row for row in samples if not row.is_bypassed),
            key=lambda row: row.canonical_key,
        )
        for sample in ordered:
            key_bytes = f"{sample.reactor_train}|{sample.bed_tier}|{sample.sample_seq}".encode(
                "utf-8"
            )
            bucket_idx = int(hashlib.blake2b(key_bytes, digest_size=8).hexdigest(), 16) % shard_count
            buckets[bucket_idx].append(sample)

        shards: list[BedShard] = []
        for idx, bucket in enumerate(buckets):
            bucket.sort(key=lambda row: row.canonical_key)
            shard_tuple = tuple(bucket)
            shards.append(
                BedShard(
                    shard_index=idx,
                    samples=shard_tuple,
                    digest=self.compute_samples_digest(shard_tuple),
                )
            )
        return tuple(shards)

    def slice_micro_batches(
        self,
        samples: Iterable[BedTelemetrySample],
        batch_size: int,
    ) -> tuple[tuple[BedTelemetrySample, ...], ...]:
        """Partition samples into sequential micro-batches of at most batch_size."""
        if batch_size <= 0:
            raise TelemetryValidationError("batch_size must be positive")
        sample_list = list(samples)
        if not sample_list:
            return ()
        return tuple(
            tuple(sample_list[offset : offset + batch_size])
            for offset in range(0, len(sample_list), batch_size)
        )

    def inject_bypassed_padding(
        self,
        samples: Iterable[BedTelemetrySample],
        pad_every: int = 2,
    ) -> tuple[BedTelemetrySample, ...]:
        """Interleave bypassed sentinel beds containing non-finite placeholders."""
        if pad_every <= 0:
            raise TelemetryValidationError("pad_every must be positive")
        padded: list[BedTelemetrySample] = []
        pad_seq = 900000
        for idx, sample in enumerate(samples):
            padded.append(sample)
            if (idx + 1) % pad_every == 0:
                padded.append(
                    BedTelemetrySample(
                        reactor_train="PAD-BYPASS",
                        bed_tier=99,
                        sample_seq=pad_seq,
                        run_cycle_hour=float("inf"),
                        bed_temp_c=float("nan"),
                        h2_partial_mpa=1.0e12,
                        lhsv_per_hr=-999.0,
                        feed_nitrogen_ppm=float("-inf"),
                        observed_denitro_rate=float("nan"),
                        is_bypassed=True,
                        sample_weight=0.0,
                    )
                )
                pad_seq += 1
        return tuple(padded)
