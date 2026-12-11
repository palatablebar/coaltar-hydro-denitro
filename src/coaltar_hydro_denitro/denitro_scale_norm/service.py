"""First-active-bed shifted central-moment scaling service."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Iterable, Mapping

from ..catalyst_bed_slice.contracts import FEATURE_NAMES, BedTelemetrySample
from .contracts import (
    FeatureMomentAccumulator,
    ScaledBedSample,
    ScaledFeatureStats,
    ScalerGenerationError,
    ScalerMomentState,
)


def _to_frac(value: float) -> Fraction:
    return Fraction(Decimal(repr(value)))


def _quantize(value: Fraction, quant: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 38
        return (Decimal(value.numerator) / Decimal(value.denominator)).quantize(quant, rounding=ROUND_HALF_EVEN)


class DenitroScaleNormalizer:
    """Computes shift-invariant feature moments and safe normalized hydrocracking inputs."""

    def __init__(self, quantize_decimals: int = 11, initial_generation: int = 0) -> None:
        if quantize_decimals < 4 or quantize_decimals > 18:
            raise ValueError("quantize_decimals must be between 4 and 18")
        self._quant = Decimal(10) ** (-quantize_decimals)
        self._state = ScalerMomentState.empty(generation=initial_generation)

    @property
    def state(self) -> ScalerMomentState:
        return self._state

    def _validate_generation(self, expected_generation: int | None) -> None:
        if expected_generation is not None and expected_generation != self._state.generation:
            raise ScalerGenerationError(
                f"Scaler generation mismatch: expected {expected_generation}, active {self._state.generation}"
            )

    def build_batch_state(
        self,
        samples: Iterable[BedTelemetrySample],
        generation: int | None = None,
    ) -> ScalerMomentState:
        """Build shifted central-moment accumulators anchored at the first active bed."""
        active = sorted((row for row in samples if not row.is_bypassed), key=lambda row: row.canonical_key)
        target_gen = self._state.generation if generation is None else generation
        if not active:
            return ScalerMomentState.empty(generation=target_gen)

        anchors = tuple(_to_frac(val) for val in active[0].feature_vector)
        s1 = [Fraction(0) for _ in FEATURE_NAMES]
        s2 = [Fraction(0) for _ in FEATURE_NAMES]
        for row in active:
            vec = row.feature_vector
            for idx in range(len(FEATURE_NAMES)):
                diff = _to_frac(vec[idx]) - anchors[idx]
                s1[idx] += diff
                s2[idx] += diff * diff

        n = len(active)
        accs = tuple(
            FeatureMomentAccumulator(count=n, anchor=anchors[i], shifted_sum=s1[i], shifted_sq_sum=s2[i])
            for i in range(len(FEATURE_NAMES))
        )
        return ScalerMomentState(generation=target_gen, active_count=n, features=accs)

    @staticmethod
    def _rebase(acc: FeatureMomentAccumulator, target_anchor: Fraction) -> tuple[Fraction, Fraction]:
        delta = acc.anchor - target_anchor
        rebased_s1 = acc.shifted_sum + acc.count * delta
        rebased_s2 = acc.shifted_sq_sum + 2 * delta * acc.shifted_sum + acc.count * delta * delta
        return rebased_s1, rebased_s2

    @classmethod
    def _merge_pair(cls, left: FeatureMomentAccumulator, right: FeatureMomentAccumulator) -> FeatureMomentAccumulator:
        if left.count == 0:
            return right
        if right.count == 0:
            return left
        r_s1, r_s2 = cls._rebase(right, left.anchor)
        return FeatureMomentAccumulator(
            count=left.count + right.count,
            anchor=left.anchor,
            shifted_sum=left.shifted_sum + r_s1,
            shifted_sq_sum=left.shifted_sq_sum + r_s2,
        )

    @classmethod
    def _subtract_pair(cls, cur: FeatureMomentAccumulator, rem: FeatureMomentAccumulator) -> FeatureMomentAccumulator:
        if rem.count == 0:
            return cur
        if rem.count > cur.count:
            raise ValueError("Cannot retract more samples than currently accumulated")
        remaining = cur.count - rem.count
        if remaining == 0:
            return FeatureMomentAccumulator.empty()
        r_s1, r_s2 = cls._rebase(rem, cur.anchor)
        return FeatureMomentAccumulator(
            count=remaining,
            anchor=cur.anchor,
            shifted_sum=cur.shifted_sum - r_s1,
            shifted_sq_sum=cur.shifted_sq_sum - r_s2,
        )

    def merge_states(
        self,
        left: ScalerMomentState,
        right: ScalerMomentState,
        target_generation: int | None = None,
    ) -> ScalerMomentState:
        gen = left.generation if target_generation is None else target_generation
        if left.active_count == 0:
            return ScalerMomentState(gen, right.active_count, right.features)
        if right.active_count == 0:
            return ScalerMomentState(gen, left.active_count, left.features)
        merged = tuple(self._merge_pair(left.features[i], right.features[i]) for i in range(len(FEATURE_NAMES)))
        return ScalerMomentState(gen, left.active_count + right.active_count, merged)

    def update(
        self,
        samples: Iterable[BedTelemetrySample],
        expected_generation: int | None = None,
        next_generation: int | None = None,
    ) -> ScalerMomentState:
        self._validate_generation(expected_generation)
        batch_state = self.build_batch_state(samples, generation=self._state.generation)
        new_gen = self._state.generation if next_generation is None else next_generation
        self._state = self.merge_states(self._state, batch_state, target_generation=new_gen)
        return self._state

    def retract_samples(
        self,
        samples: Iterable[BedTelemetrySample],
        expected_generation: int | None = None,
        next_generation: int | None = None,
    ) -> ScalerMomentState:
        self._validate_generation(expected_generation)
        removed = self.build_batch_state(samples, generation=self._state.generation)
        new_gen = self._state.generation if next_generation is None else next_generation
        if removed.active_count == 0:
            self._state = ScalerMomentState(new_gen, self._state.active_count, self._state.features)
            return self._state
        updated = tuple(self._subtract_pair(self._state.features[i], removed.features[i]) for i in range(len(FEATURE_NAMES)))
        self._state = ScalerMomentState(new_gen, self._state.active_count - removed.active_count, updated)
        return self._state

    @staticmethod
    def _exact_mean_var(acc: FeatureMomentAccumulator) -> tuple[Fraction, Fraction]:
        if acc.count == 0:
            return Fraction(0), Fraction(0)
        exact_mean = acc.anchor + acc.shifted_sum / acc.count
        exact_var = (acc.shifted_sq_sum - (acc.shifted_sum * acc.shifted_sum) / acc.count) / acc.count
        return exact_mean, (Fraction(0) if exact_var < 0 else exact_var)

    def snapshot_stats(self, state: ScalerMomentState | None = None) -> tuple[ScaledFeatureStats, ...]:
        target = state or self._state
        zero = Decimal("0").quantize(self._quant)
        unit = Decimal("1").quantize(self._quant)
        results: list[ScaledFeatureStats] = []
        for idx, name in enumerate(FEATURE_NAMES):
            acc = target.features[idx]
            if acc.count == 0:
                results.append(ScaledFeatureStats(name, 0, zero, zero, unit, True, True))
                continue
            exact_mean, exact_var = self._exact_mean_var(acc)
            q_mean, q_var = _quantize(exact_mean, self._quant), _quantize(exact_var, self._quant)
            if exact_var == 0:
                results.append(ScaledFeatureStats(name, acc.count, q_mean, zero, unit, True, False))
                continue
            with localcontext() as ctx:
                ctx.prec = 38
                std_dec = (Decimal(exact_var.numerator) / Decimal(exact_var.denominator)).sqrt().quantize(
                    self._quant, rounding=ROUND_HALF_EVEN
                )
            fallback = std_dec == 0
            results.append(ScaledFeatureStats(name, acc.count, q_mean, q_var, unit if fallback else std_dec, fallback, False))
        return tuple(results)

    def transform_samples(
        self,
        samples: Iterable[BedTelemetrySample],
        state: ScalerMomentState | None = None,
    ) -> tuple[ScaledBedSample, ...]:
        target = state or self._state
        stats = self.snapshot_stats(target)
        means = [self._exact_mean_var(acc)[0] for acc in target.features]
        scales = [Fraction(st.std_dev) for st in stats]
        transformed: list[ScaledBedSample] = []
        for sample in samples:
            if sample.is_bypassed:
                continue
            vec = sample.feature_vector
            s_fracs = tuple(
                Fraction(0) if (stats[i].is_empty or stats[i].scale_fallback_used) else (_to_frac(vec[i]) - means[i]) / scales[i]
                for i in range(len(FEATURE_NAMES))
            )
            s_decs = tuple(_quantize(v, self._quant) for v in s_fracs)
            transformed.append(
                ScaledBedSample(
                    sample=sample,
                    scaled_features=(s_fracs[0], s_fracs[1], s_fracs[2], s_fracs[3]),
                    quantized_features=(s_decs[0], s_decs[1], s_decs[2], s_decs[3]),
                )
            )
        return tuple(transformed)

    def export_snapshot(self) -> dict[str, object]:
        return self._state.to_dict()

    def restore_snapshot(self, payload: Mapping[str, object], active_generation: int) -> None:
        restored = ScalerMomentState.from_dict(payload)
        self._state = ScalerMomentState(active_generation, restored.active_count, restored.features)
