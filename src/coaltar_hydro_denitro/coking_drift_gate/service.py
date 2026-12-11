"""Catalyst coking drift detection, max-shifted weight normalization, and quarantine."""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Mapping

from ..catalyst_bed_slice.contracts import BedTelemetrySample
from ..reactor_shard_fold.contracts import FoldQuantizedReadout
from .contracts import (
    BedCokingStatus,
    CokingDriftConfig,
    CokingGateReport,
    DriftGateGenerationError,
    DriftGateState,
)


class CokingDriftGate:
    """Monitors cross-batch coking drift and quarantines severely fouled catalyst beds."""

    def __init__(
        self,
        config: CokingDriftConfig | None = None,
        initial_generation: int = 0,
    ) -> None:
        self._config = config or CokingDriftConfig()
        self._state = DriftGateState.initial(generation=initial_generation)

    @property
    def config(self) -> CokingDriftConfig:
        """Return immutable drift detection thresholds."""
        return self._config

    @property
    def state(self) -> DriftGateState:
        """Return current catalyst-versioned drift gate state."""
        return self._state

    def _check_generation(self, expected_generation: int | None) -> None:
        if expected_generation is not None and expected_generation != self._state.generation:
            raise DriftGateGenerationError(
                f"Drift gate generation mismatch: expected {expected_generation}, "
                f"active {self._state.generation}"
            )

    def normalize_bed_weights(
        self,
        raw_scores: Mapping[str, float],
        quarantined: Iterable[str] = (),
    ) -> dict[str, float]:
        """Compute overflow/underflow-safe max-shifted exponential weights across active beds."""
        quarantined_set = set(quarantined)
        ordered_keys = sorted(raw_scores.keys())
        if not ordered_keys:
            return {}

        active_scores: dict[str, float] = {}
        for key in ordered_keys:
            score = float(raw_scores[key])
            if not math.isfinite(score):
                raise ValueError(f"Non-finite bed health score for {key}")
            if key not in quarantined_set:
                active_scores[key] = score

        if not active_scores:
            return {key: 0.0 for key in ordered_keys}

        max_score = max(active_scores.values())
        unnormalized: dict[str, float] = {}
        for key, score in active_scores.items():
            shifted = score - max_score
            clamped = shifted if shifted > -700.0 else -700.0
            unnormalized[key] = math.exp(clamped)

        denom = sum(unnormalized.values())
        weights: dict[str, float] = {}
        for key in ordered_keys:
            if key in active_scores and denom > 0.0:
                weights[key] = round(unnormalized[key] / denom, 11)
            else:
                weights[key] = 0.0
        return weights

    def _compute_bed_coking_index(self, samples: list[BedTelemetrySample]) -> tuple[float, float, float]:
        """Compute bed mean temperature, mean denitro rate, and composite coking severity index."""
        n = len(samples)
        mean_temp = sum(row.bed_temp_c for row in samples) / n
        mean_press = sum(row.h2_partial_mpa for row in samples) / n
        mean_rate = sum(row.observed_denitro_rate for row in samples) / n

        temp_excursion = max(0.0, (mean_temp - self._config.coking_temp_baseline_c) / 10.0)
        press_drop = max(0.0, (self._config.coking_pressure_baseline_mpa - mean_press) / 2.0)
        conversion_loss = max(0.0, (1.0 - mean_rate) * 6.0)
        coking_index = temp_excursion + press_drop + conversion_loss
        return mean_temp, mean_rate, coking_index

    def evaluate_batch(
        self,
        samples: Iterable[BedTelemetrySample],
        readout: FoldQuantizedReadout,
        expected_generation: int | None = None,
        next_generation: int | None = None,
    ) -> CokingGateReport:
        """Evaluate cross-batch coking drift, quarantine outlier beds, and update gate state."""
        self._check_generation(expected_generation)
        target_gen = self._state.generation if next_generation is None else next_generation

        grouped: dict[str, list[BedTelemetrySample]] = {}
        for row in samples:
            if row.is_bypassed:
                continue
            grouped.setdefault(row.bed_key, []).append(row)

        if not grouped:
            self._state = DriftGateState(
                generation=target_gen,
                baseline_denitro_rate=self._state.baseline_denitro_rate,
                baseline_temp_c=self._state.baseline_temp_c,
                quarantined_beds=self._state.quarantined_beds,
                evaluations_count=self._state.evaluations_count + 1,
                last_drift_magnitude=0.0,
            )
            return CokingGateReport(
                generation=target_gen,
                drift_magnitude=0.0,
                drift_alert=False,
                healthy_bed_count=0,
                quarantined_beds=tuple(sorted(self._state.quarantined_beds)),
                bed_statuses=(),
                normalized_weights={},
            )

        bed_metrics: dict[str, tuple[int, float, float, float]] = {}
        for bed_key in sorted(grouped.keys()):
            rows = grouped[bed_key]
            mean_t, mean_r, coking_idx = self._compute_bed_coking_index(rows)
            bed_metrics[bed_key] = (len(rows), mean_t, mean_r, coking_idx)

        indices = [metrics[3] for metrics in bed_metrics.values()]
        median_idx = statistics.median(indices)
        abs_devs = [abs(val - median_idx) for val in indices]
        mad = statistics.median(abs_devs)
        robust_scale = max(1.4826 * mad, 0.25)

        quarantined_set = set(self._state.quarantined_beds)
        health_scores: dict[str, float] = {}
        bed_z_scores: dict[str, float] = {}
        reasons: dict[str, str] = {}

        for bed_key, (_, _, _, coking_idx) in bed_metrics.items():
            z_val = (coking_idx - median_idx) / robust_scale
            bed_z_scores[bed_key] = z_val
            if (
                coking_idx >= self._config.absolute_coking_cutoff
                or z_val > self._config.quarantine_z_threshold
            ):
                quarantined_set.add(bed_key)
                reasons[bed_key] = "coking_outlier_quarantined"
            elif bed_key in quarantined_set:
                reasons[bed_key] = "retained_quarantine"
            else:
                reasons[bed_key] = "nominal"
            health_scores[bed_key] = -coking_idx

        normalized_weights = self.normalize_bed_weights(health_scores, quarantined=quarantined_set)

        healthy_temps = [
            metrics[1] for bk, metrics in bed_metrics.items() if bk not in quarantined_set
        ]
        healthy_rates = [
            metrics[2] for bk, metrics in bed_metrics.items() if bk not in quarantined_set
        ]
        batch_temp = (
            sum(healthy_temps) / len(healthy_temps)
            if healthy_temps
            else sum(m[1] for m in bed_metrics.values()) / len(bed_metrics)
        )
        batch_rate = (
            sum(healthy_rates) / len(healthy_rates)
            if healthy_rates
            else float(readout.mean_target)
        )

        if self._state.baseline_denitro_rate is None or self._state.baseline_temp_c is None:
            baseline_rate = batch_rate
            baseline_temp = batch_temp
            drift_mag = 0.0
        else:
            baseline_rate = self._state.baseline_denitro_rate
            baseline_temp = self._state.baseline_temp_c
            rate_shift = abs(batch_rate - baseline_rate) * 2.5
            temp_shift = abs(batch_temp - baseline_temp) / 25.0
            drift_mag = round(rate_shift + temp_shift, 8)

        drift_alert = drift_mag > self._config.drift_alert_threshold
        self._state = DriftGateState(
            generation=target_gen,
            baseline_denitro_rate=baseline_rate,
            baseline_temp_c=baseline_temp,
            quarantined_beds=frozenset(quarantined_set),
            evaluations_count=self._state.evaluations_count + 1,
            last_drift_magnitude=drift_mag,
        )

        statuses = tuple(
            BedCokingStatus(
                bed_key=bk,
                sample_count=bed_metrics[bk][0],
                mean_temp_c=round(bed_metrics[bk][1], 6),
                mean_denitro_rate=round(bed_metrics[bk][2], 6),
                coking_index=round(bed_metrics[bk][3], 6),
                z_score=round(bed_z_scores[bk], 6),
                quarantined=(bk in quarantined_set),
                normalized_weight=normalized_weights[bk],
                reason=reasons[bk],
            )
            for bk in sorted(bed_metrics.keys())
        )
        healthy_count = sum(1 for item in statuses if not item.quarantined)

        return CokingGateReport(
            generation=target_gen,
            drift_magnitude=drift_mag,
            drift_alert=drift_alert,
            healthy_bed_count=healthy_count,
            quarantined_beds=tuple(sorted(quarantined_set)),
            bed_statuses=statuses,
            normalized_weights=normalized_weights,
        )

    def export_snapshot(self) -> dict[str, object]:
        """Serialize catalyst-versioned drift gate state for checkpointing."""
        return self._state.to_dict()

    def restore_snapshot(self, payload: Mapping[str, object], active_generation: int) -> None:
        """Atomically restore drift baseline and quarantine set, fencing to active_generation."""
        restored = DriftGateState.from_dict(payload)
        self._state = DriftGateState(
            generation=active_generation,
            baseline_denitro_rate=restored.baseline_denitro_rate,
            baseline_temp_c=restored.baseline_temp_c,
            quarantined_beds=restored.quarantined_beds,
            evaluations_count=restored.evaluations_count,
            last_drift_magnitude=restored.last_drift_magnitude,
        )
