"""Per-train exact sufficient-statistic windows and the deterministic merge barrier."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Iterable

from ..catalyst_bed_slice.contracts import BedTelemetrySample
from ..coking_drift_gate.contracts import CokingDriftConfig
from ..denitro_scale_norm.contracts import (
    FeatureMomentAccumulator,
    ScalerMomentState,
)
from ..denitro_scale_norm.service import DenitroScaleNormalizer
from .contracts import (
    MergeDecision,
    TrainEvalReport,
    TrainSuffAccumulator,
    TrainWindowError,
    TrainWindowState,
    WindowEvalSnapshot,
    WindowMergePolicy,
)

_SUM_PREC = 50

_RATIONALE_BASE = (
    "Merge barrier is result-neutral: exact per-train sufficient statistics merge "
    "associatively and commutatively, so any split, ordering, or crash-resume "
    "sequence of the same valid readings yields an identical evaluation. Barrier "
    "placement therefore only trades materialization latency against amortized "
    "evaluation cost."
)


def _to_dec(value: float) -> Decimal:
    """Exact decimal of a telemetry float via shortest repr (matches legacy scaling)."""
    return Decimal(repr(value))


def _quantize(value: Fraction, quant: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 38
        return (Decimal(value.numerator) / Decimal(value.denominator)).quantize(
            quant, rounding=ROUND_HALF_EVEN
        )


def build_train_accumulator(samples: Iterable[BedTelemetrySample]) -> TrainSuffAccumulator:
    """Fold valid active samples of one train into exact sufficient statistics."""
    active = sorted((s for s in samples if not s.is_bypassed), key=lambda row: row.canonical_key)
    if not active:
        return TrainSuffAccumulator.empty()
    with localcontext() as ctx:
        ctx.prec = _SUM_PREC
        first_vec = active[0].feature_vector
        a0 = _to_dec(first_vec[0])
        a1 = _to_dec(first_vec[1])
        a2 = _to_dec(first_vec[2])
        a3 = _to_dec(first_vec[3])
        s1_0 = s1_1 = s1_2 = s1_3 = Decimal(0)
        s2_0 = s2_1 = s2_2 = s2_3 = Decimal(0)
        fw_0 = fw_1 = fw_2 = fw_3 = Decimal(0)
        fw2_0 = fw2_1 = fw2_2 = fw2_3 = Decimal(0)
        cx_0 = cx_1 = cx_2 = cx_3 = Decimal(0)
        w_sum = Decimal(0)
        t_sum = Decimal(0)
        wt_sum = Decimal(0)
        first_h: float | None = None
        last_h: float | None = None
        for row in active:
            w = _to_dec(row.sample_weight)
            t = _to_dec(row.observed_denitro_rate)
            w_sum += w
            t_sum += t
            wt_sum += w * t
            x0 = _to_dec(row.bed_temp_c)
            d0 = x0 - a0
            wx0 = w * x0
            s1_0 += d0
            s2_0 += d0 * d0
            fw_0 += wx0
            fw2_0 += wx0 * x0
            cx_0 += wx0 * t
            x1 = _to_dec(row.h2_partial_mpa)
            d1 = x1 - a1
            wx1 = w * x1
            s1_1 += d1
            s2_1 += d1 * d1
            fw_1 += wx1
            fw2_1 += wx1 * x1
            cx_1 += wx1 * t
            x2 = _to_dec(row.lhsv_per_hr)
            d2 = x2 - a2
            wx2 = w * x2
            s1_2 += d2
            s2_2 += d2 * d2
            fw_2 += wx2
            fw2_2 += wx2 * x2
            cx_2 += wx2 * t
            x3 = _to_dec(row.feed_nitrogen_ppm)
            d3 = x3 - a3
            wx3 = w * x3
            s1_3 += d3
            s2_3 += d3 * d3
            fw_3 += wx3
            fw2_3 += wx3 * x3
            cx_3 += wx3 * t
            hour = row.run_cycle_hour
            if first_h is None or hour < first_h:
                first_h = hour
            if last_h is None or hour > last_h:
                last_h = hour
        return TrainSuffAccumulator(
            count=len(active),
            anchors=(a0, a1, a2, a3),
            shifted_sums=(s1_0, s1_1, s1_2, s1_3),
            shifted_sq_sums=(s2_0, s2_1, s2_2, s2_3),
            weight_sum=w_sum,
            feature_weight_sums=(fw_0, fw_1, fw_2, fw_3),
            feature_weight_sq_sums=(fw2_0, fw2_1, fw2_2, fw2_3),
            target_sum=t_sum,
            target_weight_sum=wt_sum,
            cross_weight_sums=(cx_0, cx_1, cx_2, cx_3),
            first_cycle_hour=first_h,
            last_cycle_hour=last_h,
        )


def merge_train_accumulators(
    left: TrainSuffAccumulator, right: TrainSuffAccumulator
) -> TrainSuffAccumulator:
    """Associatively merge two accumulators, rebasing moments into the left anchor."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    with localcontext() as ctx:
        ctx.prec = _SUM_PREC
        s1: list[Decimal] = []
        s2: list[Decimal] = []
        for idx in range(4):
            delta = right.anchors[idx] - left.anchors[idx]
            r_s1 = right.shifted_sums[idx] + right.count * delta
            r_s2 = (
                right.shifted_sq_sums[idx]
                + 2 * delta * right.shifted_sums[idx]
                + right.count * delta * delta
            )
            s1.append(left.shifted_sums[idx] + r_s1)
            s2.append(left.shifted_sq_sums[idx] + r_s2)
        first_h = left.first_cycle_hour
        if right.first_cycle_hour is not None and (first_h is None or right.first_cycle_hour < first_h):
            first_h = right.first_cycle_hour
        last_h = left.last_cycle_hour
        if right.last_cycle_hour is not None and (last_h is None or right.last_cycle_hour > last_h):
            last_h = right.last_cycle_hour
        return TrainSuffAccumulator(
            count=left.count + right.count,
            anchors=left.anchors,
            shifted_sums=(s1[0], s1[1], s1[2], s1[3]),
            shifted_sq_sums=(s2[0], s2[1], s2[2], s2[3]),
            weight_sum=left.weight_sum + right.weight_sum,
            feature_weight_sums=tuple(
                left.feature_weight_sums[i] + right.feature_weight_sums[i] for i in range(4)
            ),  # type: ignore[misc]
            feature_weight_sq_sums=tuple(
                left.feature_weight_sq_sums[i] + right.feature_weight_sq_sums[i] for i in range(4)
            ),  # type: ignore[misc]
            target_sum=left.target_sum + right.target_sum,
            target_weight_sum=left.target_weight_sum + right.target_weight_sum,
            cross_weight_sums=tuple(
                left.cross_weight_sums[i] + right.cross_weight_sums[i] for i in range(4)
            ),  # type: ignore[misc]
            first_cycle_hour=first_h,
            last_cycle_hour=last_h,
        )


def subtract_train_accumulator(
    current: TrainSuffAccumulator, removed: TrainSuffAccumulator
) -> TrainSuffAccumulator:
    """Subtract a previously merged accumulator exactly (late-bed retraction).

    Identity validation of the retracted rows happens upstream (the shard fold
    checks committed sample IDs before this reducer runs), so only the count
    guard is enforced here.
    """
    if removed.count == 0:
        return current
    if removed.count > current.count:
        raise TrainWindowError("Cannot retract more samples than currently merged")
    remaining = current.count - removed.count
    if remaining == 0:
        return TrainSuffAccumulator.empty()
    with localcontext() as ctx:
        ctx.prec = _SUM_PREC
        s1: list[Decimal] = []
        s2: list[Decimal] = []
        for idx in range(4):
            delta = removed.anchors[idx] - current.anchors[idx]
            r_s1 = removed.shifted_sums[idx] + removed.count * delta
            r_s2 = (
                removed.shifted_sq_sums[idx]
                + 2 * delta * removed.shifted_sums[idx]
                + removed.count * delta * delta
            )
            s1.append(current.shifted_sums[idx] - r_s1)
            s2.append(current.shifted_sq_sums[idx] - r_s2)
        return TrainSuffAccumulator(
            count=remaining,
            anchors=current.anchors,
            shifted_sums=(s1[0], s1[1], s1[2], s1[3]),
            shifted_sq_sums=(s2[0], s2[1], s2[2], s2[3]),
            weight_sum=current.weight_sum - removed.weight_sum,
            feature_weight_sums=tuple(
                current.feature_weight_sums[i] - removed.feature_weight_sums[i] for i in range(4)
            ),  # type: ignore[misc]
            feature_weight_sq_sums=tuple(
                current.feature_weight_sq_sums[i] - removed.feature_weight_sq_sums[i] for i in range(4)
            ),  # type: ignore[misc]
            target_sum=current.target_sum - removed.target_sum,
            target_weight_sum=current.target_weight_sum - removed.target_weight_sum,
            cross_weight_sums=tuple(
                current.cross_weight_sums[i] - removed.cross_weight_sums[i] for i in range(4)
            ),  # type: ignore[misc]
            first_cycle_hour=current.first_cycle_hour,
            last_cycle_hour=current.last_cycle_hour,
        )


class TrainEvalWindowEngine:
    """Merges per-train sufficient statistics and derives deterministic evaluations.

    Commits only merge exact sufficient statistics (O(batch) work, no scaling or
    gradient math on the submit path). Evaluations are derived on demand from the
    merged state, so any split, ordering, or crash-resume sequence of the same
    valid readings produces bit-identical reports, and each train is scaled and
    assessed exclusively from its own valid readings.
    """

    def __init__(
        self,
        quantize_decimals: int = 11,
        policy: WindowMergePolicy | None = None,
        drift_config: CokingDriftConfig | None = None,
        initial_generation: int = 0,
    ) -> None:
        if quantize_decimals < 4 or quantize_decimals > 18:
            raise ValueError("quantize_decimals must be between 4 and 18")
        self._quant = Decimal(10) ** (-quantize_decimals)
        self._policy = policy or WindowMergePolicy()
        self._drift_config = drift_config or CokingDriftConfig()
        self._stats_scaler = DenitroScaleNormalizer(quantize_decimals=quantize_decimals)
        self._state = TrainWindowState.empty(generation=initial_generation)

    @property
    def state(self) -> TrainWindowState:
        """Return the current versioned window state."""
        return self._state

    @property
    def policy(self) -> WindowMergePolicy:
        """Return the active merge-barrier policy thresholds."""
        return self._policy

    def merge_samples(
        self, samples: Iterable[BedTelemetrySample], generation: int | None = None
    ) -> MergeDecision:
        """Merge valid active samples into per-train accumulators (O(batch), no scaling)."""
        by_train: dict[str, list[BedTelemetrySample]] = {}
        for row in samples:
            if row.is_bypassed:
                continue
            by_train.setdefault(row.reactor_train, []).append(row)
        if not by_train:
            return self.decide("commit")

        trains = dict(self._state.trains)
        reported = set(self._state.reported_trains)
        added = 0
        for name in sorted(by_train):
            existing = trains.get(name, TrainSuffAccumulator.empty())
            batch = build_train_accumulator(by_train[name])
            trains[name] = merge_train_accumulators(existing, batch)
            added += batch.count
            reported.add(name)
        known = tuple(sorted(set(self._state.known_trains) | set(by_train)))
        self._state = TrainWindowState(
            generation=self._state.generation if generation is None else generation,
            trains=trains,
            pending_samples=self._state.pending_samples + added,
            materialized_count=self._state.materialized_count,
            known_trains=known,
            reported_trains=tuple(sorted(reported)),
        )
        return self.decide("commit")

    def subtract_samples(
        self, samples: Iterable[BedTelemetrySample], generation: int | None = None
    ) -> int:
        """Exactly remove previously merged samples (late retraction) per train."""
        by_train: dict[str, list[BedTelemetrySample]] = {}
        for row in samples:
            if row.is_bypassed:
                continue
            by_train.setdefault(row.reactor_train, []).append(row)
        if not by_train:
            return 0

        trains = dict(self._state.trains)
        removed_total = 0
        for name in sorted(by_train):
            existing = trains.get(name)
            if existing is None or existing.count == 0:
                raise TrainWindowError(f"Cannot retract samples for unknown train: {name}")
            removed = build_train_accumulator(by_train[name])
            updated = subtract_train_accumulator(existing, removed)
            removed_total += removed.count
            if updated.count == 0:
                del trains[name]
            else:
                trains[name] = updated
        self._state = TrainWindowState(
            generation=self._state.generation if generation is None else generation,
            trains=trains,
            pending_samples=self._state.pending_samples,
            materialized_count=self._state.materialized_count,
            known_trains=self._state.known_trains,
            reported_trains=self._state.reported_trains,
        )
        return removed_total

    def decide(self, context: str) -> MergeDecision:
        """Deterministically decide whether the window evaluation materializes now."""
        st = self._state
        triggers: list[str] = []
        reasons: list[str] = []
        if st.pending_samples >= self._policy.max_pending_samples:
            triggers.append("sample_budget")
            reasons.append(
                f"pending {st.pending_samples} >= budget {self._policy.max_pending_samples}: "
                "materialize to bound memory and amortize evaluation cost"
            )
        if (
            st.pending_samples >= self._policy.min_pending_samples
            and st.known_trains
            and set(st.reported_trains) >= set(st.known_trains)
        ):
            triggers.append("train_completeness")
            reasons.append(
                "every known train has reported since the last materialization: "
                "ready trains are never held waiting for laggards"
            )
        if context == "read" and st.pending_samples > 0:
            triggers.append("read_pull")
            reasons.append(
                "evaluation requested with pending samples: materialize lazily on "
                "read rather than blocking the submit path"
            )
        if not triggers:
            reasons.append(
                "below every threshold: keep accumulating; commits never wait and "
                "per-train evaluation stays deferred"
            )
        rationale = " ".join([_RATIONALE_BASE, *reasons])
        return MergeDecision(
            materialize=bool(triggers),
            triggers=tuple(triggers),
            pending_samples=st.pending_samples,
            known_trains=st.known_trains,
            reported_trains=st.reported_trains,
            rationale=rationale,
        )

    def materialize(self, generation: int | None = None) -> TrainWindowState:
        """Close the current window: reset pending cursors, keep merged statistics."""
        self._state = TrainWindowState(
            generation=self._state.generation if generation is None else generation,
            trains=self._state.trains,
            pending_samples=0,
            materialized_count=self._state.materialized_count + 1,
            known_trains=self._state.known_trains,
            reported_trains=(),
        )
        return self._state

    def _moment_state(self, accum: TrainSuffAccumulator) -> ScalerMomentState:
        feats = tuple(
            FeatureMomentAccumulator(
                count=accum.count,
                anchor=Fraction(accum.anchors[idx]),
                shifted_sum=Fraction(accum.shifted_sums[idx]),
                shifted_sq_sum=Fraction(accum.shifted_sq_sums[idx]),
            )
            for idx in range(4)
        )
        return ScalerMomentState(self._state.generation, accum.count, feats)

    def _evaluate_accumulator(self, scope: str, accum: TrainSuffAccumulator) -> TrainEvalReport:
        state = self._moment_state(accum)
        stats = self._stats_scaler.snapshot_stats(state)
        means = [
            DenitroScaleNormalizer._exact_mean_var(state.features[idx])[0] for idx in range(4)
        ]
        zero = Decimal("0").quantize(self._quant)
        w = Fraction(accum.weight_sum)
        t_wsum = Fraction(accum.target_weight_sum)
        if accum.count == 0 or w == 0:
            total_w = zero
            mean_t = zero
            mean_f = (zero, zero, zero, zero)
            mean_c = (zero, zero, zero, zero)
        else:
            total_w = _quantize(w, self._quant)
            mean_t = _quantize(t_wsum / w, self._quant)
            mf: list[Decimal] = []
            mc: list[Decimal] = []
            for idx in range(4):
                if stats[idx].is_empty or stats[idx].scale_fallback_used:
                    mf.append(zero)
                    mc.append(zero)
                    continue
                scale = Fraction(stats[idx].std_dev)
                f_sum = Fraction(accum.feature_weight_sums[idx])
                mf.append(_quantize((f_sum - means[idx] * w) / (scale * w), self._quant))
                c_sum = Fraction(accum.cross_weight_sums[idx])
                mc.append(_quantize((c_sum - means[idx] * t_wsum) / (scale * w), self._quant))
            mean_f = (mf[0], mf[1], mf[2], mf[3])
            mean_c = (mc[0], mc[1], mc[2], mc[3])
        payload = {
            "active_count": accum.count,
            "total_weight": str(total_w),
            "mean_features": [str(v) for v in mean_f],
            "mean_target": str(mean_t),
            "mean_cross": [str(v) for v in mean_c],
        }
        digest = hashlib.sha256(
            json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ).hexdigest()

        coking_index = 0.0
        if accum.count > 0:
            cfg = self._drift_config
            mean_temp = float(stats[0].mean)
            mean_press = float(stats[1].mean)
            mean_rate = float(accum.target_sum) / accum.count
            coking_index = (
                max(0.0, (mean_temp - cfg.coking_temp_baseline_c) / 10.0)
                + max(0.0, (cfg.coking_pressure_baseline_mpa - mean_press) / 2.0)
                + max(0.0, (1.0 - mean_rate) * 6.0)
            )
        quarantined = bool(
            accum.count > 0 and coking_index >= self._drift_config.absolute_coking_cutoff
        )
        return TrainEvalReport(
            scope=scope,
            active_count=accum.count,
            total_weight=total_w,
            mean_denitro_rate=mean_t,
            mean_features=mean_f,
            mean_cross=mean_c,
            readout_digest=digest,
            feature_stats=stats,
            coking_index=round(coking_index, 6),
            quarantined=quarantined,
            first_cycle_hour=accum.first_cycle_hour,
            last_cycle_hour=accum.last_cycle_hour,
        )

    def evaluate_train(self, reactor_train: str) -> TrainEvalReport:
        """Derive the deterministic evaluation for one train from its own readings."""
        accum = self._state.trains.get(reactor_train)
        if accum is None:
            raise TrainWindowError(f"Unknown reactor train: {reactor_train}")
        return self._evaluate_accumulator(reactor_train, accum)

    def evaluate_overall(self) -> TrainEvalReport:
        """Derive the merged all-train evaluation (identical to whole-batch compute)."""
        merged = TrainSuffAccumulator.empty()
        for name in sorted(self._state.trains):
            merged = merge_train_accumulators(merged, self._state.trains[name])
        return self._evaluate_accumulator("ALL", merged)

    def evaluate_all(self) -> WindowEvalSnapshot:
        """Derive the overall and every per-train evaluation deterministically."""
        overall = self.evaluate_overall()
        trains = tuple(
            self._evaluate_accumulator(name, self._state.trains[name])
            for name in sorted(self._state.trains)
        )
        return WindowEvalSnapshot(self._state.generation, overall, trains)

    def export_snapshot(self) -> dict[str, object]:
        """Serialize the window state for SQLite checkpoint persistence."""
        return self._state.to_dict()

    def restore_snapshot(self, payload: object, active_generation: int) -> None:
        """Restore window state from a checkpoint, fencing to the active generation."""
        if not payload:
            self._state = TrainWindowState.empty(generation=active_generation)
            return
        restored = TrainWindowState.from_dict(payload)  # type: ignore[arg-type]
        self._state = TrainWindowState(
            generation=active_generation,
            trains=restored.trains,
            pending_samples=restored.pending_samples,
            materialized_count=restored.materialized_count,
            known_trains=restored.known_trains,
            reported_trains=restored.reported_trains,
        )
