"""Exact rational shard reduction and retraction service."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Iterable, Mapping

from ..denitro_scale_norm.contracts import ScaledBedSample
from .contracts import (
    FoldQuantizedReadout,
    RetractionDelta,
    ShardFoldError,
    ShardFoldState,
)


def _to_frac(value: float) -> Fraction:
    return Fraction(Decimal(repr(value)))


def _quantize(value: Fraction, quant: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 38
        return (Decimal(value.numerator) / Decimal(value.denominator)).quantize(quant, rounding=ROUND_HALF_EVEN)


class ReactorShardFolder:
    """Maintains order-invariant exact rational reductions across reactor bed shards."""

    def __init__(self, quantize_decimals: int = 11, initial_generation: int = 0) -> None:
        if quantize_decimals < 4 or quantize_decimals > 18:
            raise ValueError("quantize_decimals must be between 4 and 18")
        self._quant = Decimal(10) ** (-quantize_decimals)
        self._state = ShardFoldState.empty(generation=initial_generation)

    @property
    def state(self) -> ShardFoldState:
        return self._state

    def _check_generation(self, expected_generation: int | None) -> None:
        if expected_generation is not None and expected_generation != self._state.generation:
            raise ShardFoldError(
                f"Fold generation mismatch: expected {expected_generation}, active {self._state.generation}"
            )

    def fold_scaled_batch(
        self,
        scaled_samples: Iterable[ScaledBedSample],
        generation: int | None = None,
    ) -> ShardFoldState:
        target_gen = self._state.generation if generation is None else generation
        count = 0
        total_w = Fraction(0)
        f_sums = [Fraction(0)] * 4
        f_sq = [Fraction(0)] * 4
        t_sum = Fraction(0)
        c_sums = [Fraction(0)] * 4
        seen: set[str] = set()

        for item in scaled_samples:
            sample = item.sample
            if sample.is_bypassed:
                continue
            sid = sample.sample_id
            if sid in seen:
                raise ShardFoldError(f"Duplicate sample_id within shard fold: {sid}")
            seen.add(sid)
            w = _to_frac(sample.sample_weight)
            t = _to_frac(sample.observed_denitro_rate)
            count += 1
            total_w += w
            t_sum += w * t
            for idx in range(4):
                feat = item.scaled_features[idx]
                f_sums[idx] += w * feat
                f_sq[idx] += w * feat * feat
                c_sums[idx] += w * feat * t

        return ShardFoldState(
            generation=target_gen,
            active_count=count,
            total_weight=total_w,
            weighted_feature_sums=(f_sums[0], f_sums[1], f_sums[2], f_sums[3]),
            weighted_feature_sq_sums=(f_sq[0], f_sq[1], f_sq[2], f_sq[3]),
            weighted_target_sum=t_sum,
            weighted_cross_sums=(c_sums[0], c_sums[1], c_sums[2], c_sums[3]),
            committed_sample_ids=frozenset(seen),
        )

    def merge_fold_states(
        self,
        left: ShardFoldState,
        right: ShardFoldState,
        target_generation: int | None = None,
    ) -> ShardFoldState:
        overlap = left.committed_sample_ids.intersection(right.committed_sample_ids)
        if overlap:
            raise ShardFoldError(f"Duplicate sample IDs across merged shards: {', '.join(sorted(overlap)[:4])}")
        gen = left.generation if target_generation is None else target_generation
        f_s = tuple(left.weighted_feature_sums[i] + right.weighted_feature_sums[i] for i in range(4))
        f_q = tuple(left.weighted_feature_sq_sums[i] + right.weighted_feature_sq_sums[i] for i in range(4))
        c_s = tuple(left.weighted_cross_sums[i] + right.weighted_cross_sums[i] for i in range(4))
        return ShardFoldState(
            generation=gen,
            active_count=left.active_count + right.active_count,
            total_weight=left.total_weight + right.total_weight,
            weighted_feature_sums=(f_s[0], f_s[1], f_s[2], f_s[3]),
            weighted_feature_sq_sums=(f_q[0], f_q[1], f_q[2], f_q[3]),
            weighted_target_sum=left.weighted_target_sum + right.weighted_target_sum,
            weighted_cross_sums=(c_s[0], c_s[1], c_s[2], c_s[3]),
            committed_sample_ids=left.committed_sample_ids.union(right.committed_sample_ids),
        )

    def fold_many_shards(
        self,
        shard_states: Iterable[ShardFoldState],
        target_generation: int | None = None,
    ) -> ShardFoldState:
        gen = self._state.generation if target_generation is None else target_generation
        combined = ShardFoldState.empty(generation=gen)
        for shard in shard_states:
            combined = self.merge_fold_states(combined, shard, target_generation=gen)
        return combined

    def accumulate(
        self,
        scaled_samples: Iterable[ScaledBedSample],
        expected_generation: int | None = None,
        next_generation: int | None = None,
    ) -> ShardFoldState:
        self._check_generation(expected_generation)
        new_gen = self._state.generation if next_generation is None else next_generation
        batch_fold = self.fold_scaled_batch(scaled_samples, generation=new_gen)
        self._state = self.merge_fold_states(self._state, batch_fold, target_generation=new_gen)
        return self._state

    def compute_retraction_delta(self, retracted_samples: Iterable[ScaledBedSample]) -> RetractionDelta:
        folded = self.fold_scaled_batch(retracted_samples, generation=self._state.generation)
        return RetractionDelta(
            retracted_ids=tuple(sorted(folded.committed_sample_ids)),
            retracted_count=folded.active_count,
            weight_delta=-folded.total_weight,
            feature_sum_deltas=tuple(-v for v in folded.weighted_feature_sums),
            feature_sq_deltas=tuple(-v for v in folded.weighted_feature_sq_sums),
            target_sum_delta=-folded.weighted_target_sum,
            cross_sum_deltas=tuple(-v for v in folded.weighted_cross_sums),
        )

    def apply_retraction(
        self,
        retracted_samples: Iterable[ScaledBedSample],
        expected_generation: int | None = None,
        next_generation: int | None = None,
    ) -> RetractionDelta:
        self._check_generation(expected_generation)
        delta = self.compute_retraction_delta(retracted_samples)
        if delta.retracted_count == 0:
            return delta
        missing = set(delta.retracted_ids).difference(self._state.committed_sample_ids)
        if missing:
            raise ShardFoldError(f"Cannot retract uncommitted or retracted IDs: {', '.join(sorted(missing)[:4])}")
        new_gen = self._state.generation if next_generation is None else next_generation
        cur = self._state
        new_count = cur.active_count - delta.retracted_count
        if new_count == 0:
            self._state = ShardFoldState.empty(generation=new_gen)
            return delta
        f_s = tuple(cur.weighted_feature_sums[i] + delta.feature_sum_deltas[i] for i in range(4))
        f_q = tuple(cur.weighted_feature_sq_sums[i] + delta.feature_sq_deltas[i] for i in range(4))
        c_s = tuple(cur.weighted_cross_sums[i] + delta.cross_sum_deltas[i] for i in range(4))
        self._state = ShardFoldState(
            generation=new_gen,
            active_count=new_count,
            total_weight=cur.total_weight + delta.weight_delta,
            weighted_feature_sums=(f_s[0], f_s[1], f_s[2], f_s[3]),
            weighted_feature_sq_sums=(f_q[0], f_q[1], f_q[2], f_q[3]),
            weighted_target_sum=cur.weighted_target_sum + delta.target_sum_delta,
            weighted_cross_sums=(c_s[0], c_s[1], c_s[2], c_s[3]),
            committed_sample_ids=cur.committed_sample_ids.difference(delta.retracted_ids),
        )
        return delta

    def quantize_readout(self, state: ShardFoldState | None = None) -> FoldQuantizedReadout:
        target = state or self._state
        zero = Decimal("0").quantize(self._quant)
        if target.active_count == 0 or target.total_weight == 0:
            mean_f, mean_t, mean_c, total_w = (zero, zero, zero, zero), zero, (zero, zero, zero, zero), zero
        else:
            total_w = _quantize(target.total_weight, self._quant)
            mean_f = tuple(_quantize(target.weighted_feature_sums[i] / target.total_weight, self._quant) for i in range(4))
            mean_t = _quantize(target.weighted_target_sum / target.total_weight, self._quant)
            mean_c = tuple(_quantize(target.weighted_cross_sums[i] / target.total_weight, self._quant) for i in range(4))
        payload = {
            "active_count": target.active_count,
            "total_weight": str(total_w),
            "mean_features": [str(v) for v in mean_f],
            "mean_target": str(mean_t),
            "mean_cross": [str(v) for v in mean_c],
        }
        digest = hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()
        return FoldQuantizedReadout(
            target.generation, target.active_count, total_w,
            (mean_f[0], mean_f[1], mean_f[2], mean_f[3]), mean_t,
            (mean_c[0], mean_c[1], mean_c[2], mean_c[3]), digest,
        )

    def export_snapshot(self) -> dict[str, object]:
        return self._state.to_dict()

    def restore_snapshot(self, payload: Mapping[str, object], active_generation: int) -> None:
        r = ShardFoldState.from_dict(payload)
        self._state = ShardFoldState(
            active_generation, r.active_count, r.total_weight, r.weighted_feature_sums,
            r.weighted_feature_sq_sums, r.weighted_target_sum, r.weighted_cross_sums, r.committed_sample_ids,
        )
