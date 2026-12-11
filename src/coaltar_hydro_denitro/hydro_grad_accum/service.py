"""Micro-batch gradient staging, L2 norm clipping, and damped parameter updates."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from typing import Iterable, Mapping

from ..denitro_scale_norm.contracts import ScaledBedSample
from .contracts import (
    GradAccumConfig,
    GradGenerationError,
    GradStepReceipt,
    OptimizerState,
    StagedGradientBuffer,
)


def _fraction_to_dec(value: Fraction, quant: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 38
        return (Decimal(value.numerator) / Decimal(value.denominator)).quantize(quant, rounding=ROUND_HALF_EVEN)


class HydroGradientAccumulator:
    """Stages exact micro-batch gradients and applies damped clipped hydrodenitrogenation steps."""

    def __init__(self, config: GradAccumConfig | None = None, initial_generation: int = 0) -> None:
        self._config = config or GradAccumConfig()
        self._quant = Decimal(10) ** (-self._config.quantize_decimals)
        self._state = OptimizerState.initial(initial_generation, self._config.quantize_decimals)
        self._staged = StagedGradientBuffer.empty(initial_generation)

    @property
    def config(self) -> GradAccumConfig:
        return self._config

    @property
    def state(self) -> OptimizerState:
        return self._state

    @property
    def staged_buffer(self) -> StagedGradientBuffer:
        return self._staged

    def _check_generation(self, expected_generation: int | None) -> None:
        if expected_generation is not None and expected_generation != self._state.generation:
            raise GradGenerationError(
                f"Optimizer generation mismatch: expected {expected_generation}, active {self._state.generation}"
            )

    def predict_exact(self, scaled_features: tuple[Fraction, Fraction, Fraction, Fraction]) -> Fraction:
        pred = Fraction(self._state.bias)
        for idx in range(4):
            pred += Fraction(self._state.weights[idx]) * scaled_features[idx]
        return pred

    def predict_rate(self, scaled_features: tuple[Fraction, Fraction, Fraction, Fraction]) -> Decimal:
        return _fraction_to_dec(self.predict_exact(scaled_features), self._quant)

    def stage_micro_batch(
        self,
        scaled_samples: Iterable[ScaledBedSample],
        expected_generation: int | None = None,
    ) -> StagedGradientBuffer:
        self._check_generation(expected_generation)
        if self._staged.generation != self._state.generation:
            self._staged = StagedGradientBuffer.empty(self._state.generation)
        w_frac = tuple(Fraction(w) for w in self._state.weights)
        b_frac = Fraction(self._state.bias)
        add_count = 0
        add_weight = Fraction(0)
        add_grads = [Fraction(0)] * 5
        add_loss = Fraction(0)

        for item in scaled_samples:
            sample = item.sample
            if sample.is_bypassed:
                continue
            w = Fraction(Decimal(repr(sample.sample_weight)))
            t = Fraction(Decimal(repr(sample.observed_denitro_rate)))
            pred = b_frac + sum(w_frac[i] * item.scaled_features[i] for i in range(4))
            err = pred - t
            add_count += 1
            add_weight += w
            add_loss += w * err * err / 2
            for idx in range(4):
                add_grads[idx] += w * err * item.scaled_features[idx]
            add_grads[4] += w * err

        merged = tuple(self._staged.grad_sums[i] + add_grads[i] for i in range(5))
        self._staged = StagedGradientBuffer(
            generation=self._state.generation,
            staged_count=self._staged.staged_count + add_count,
            staged_weight_sum=self._staged.staged_weight_sum + add_weight,
            grad_sums=(merged[0], merged[1], merged[2], merged[3], merged[4]),
            loss_sum=self._staged.loss_sum + add_loss,
        )
        return self._staged

    def merge_staged_buffers(
        self,
        buffers: Iterable[StagedGradientBuffer],
        expected_generation: int | None = None,
    ) -> StagedGradientBuffer:
        self._check_generation(expected_generation)
        count = self._staged.staged_count
        weight = self._staged.staged_weight_sum
        sums = list(self._staged.grad_sums)
        loss_sum = self._staged.loss_sum
        for buf in buffers:
            if buf.generation != self._state.generation:
                raise GradGenerationError(f"Staged buffer generation {buf.generation} != active {self._state.generation}")
            count += buf.staged_count
            weight += buf.staged_weight_sum
            loss_sum += buf.loss_sum
            for idx in range(5):
                sums[idx] += buf.grad_sums[idx]
        self._staged = StagedGradientBuffer(
            self._state.generation, count, weight, (sums[0], sums[1], sums[2], sums[3], sums[4]), loss_sum
        )
        return self._staged

    def wipe_staged_buffer(self, generation: int | None = None) -> None:
        self._staged = StagedGradientBuffer.empty(self._state.generation if generation is None else generation)

    def finalize_step(
        self,
        expected_generation: int | None = None,
        next_generation: int | None = None,
    ) -> GradStepReceipt:
        self._check_generation(expected_generation)
        if self._staged.staged_count == 0 or self._staged.staged_weight_sum == 0:
            raise ValueError("Cannot finalize gradient step with an empty staged buffer")
        cfg = self._config
        l2_frac = Fraction(cfg.l2_regularization)
        mean_grads = [
            _fraction_to_dec(
                self._staged.grad_sums[i] / self._staged.staged_weight_sum + l2_frac * Fraction(self._state.weights[i]),
                self._quant,
            )
            for i in range(4)
        ]
        mean_grads.append(_fraction_to_dec(self._staged.grad_sums[4] / self._staged.staged_weight_sum, self._quant))
        mean_loss = _fraction_to_dec(self._staged.loss_sum / self._staged.staged_weight_sum, self._quant)

        with localcontext() as ctx:
            ctx.prec = 38
            grad_norm = sum((g * g for g in mean_grads), Decimal("0")).sqrt()
            was_clipped = grad_norm > cfg.max_grad_norm
            scale = (cfg.max_grad_norm / grad_norm) if (was_clipped and grad_norm > 0) else Decimal("1")
            clipped = [g * scale for g in mean_grads]
            eff_lr = cfg.base_learning_rate / (Decimal("1") + cfg.cycle_decay_rate * Decimal(self._state.step_index))
            one_minus_b = Decimal("1") - cfg.second_moment_beta
            params = list(self._state.weights) + [self._state.bias]
            new_params: list[Decimal] = []
            new_moments: list[Decimal] = []
            for idx in range(5):
                g_val = clipped[idx]
                v_next = cfg.second_moment_beta * self._state.second_moments[idx] + one_minus_b * g_val * g_val
                theta_next = params[idx] - eff_lr * g_val / (v_next.sqrt() + cfg.damping_epsilon)
                new_moments.append(v_next.quantize(self._quant, rounding=ROUND_HALF_EVEN))
                new_params.append(theta_next.quantize(self._quant, rounding=ROUND_HALF_EVEN))
            q_norm = grad_norm.quantize(self._quant, rounding=ROUND_HALF_EVEN)
            q_lr = eff_lr.quantize(self._quant, rounding=ROUND_HALF_EVEN)

        target_gen = self._state.generation if next_generation is None else next_generation
        sample_count = self._staged.staged_count
        self._state = OptimizerState(
            target_gen, self._state.step_index + 1,
            (new_params[0], new_params[1], new_params[2], new_params[3]), new_params[4],
            (new_moments[0], new_moments[1], new_moments[2], new_moments[3], new_moments[4]),
        )
        self.wipe_staged_buffer(target_gen)
        return GradStepReceipt(
            target_gen, self._state.step_index, sample_count, q_lr, mean_loss,
            q_norm, was_clipped, self._state.weights, self._state.bias,
        )

    def export_snapshot(self) -> dict[str, object]:
        return self._state.to_dict()

    def restore_snapshot(self, payload: Mapping[str, object], active_generation: int) -> None:
        r = OptimizerState.from_dict(payload)
        self._state = OptimizerState(active_generation, r.step_index, r.weights, r.bias, r.second_moments)
        self.wipe_staged_buffer(active_generation)
