"""Data contracts for damped micro-batch gradient accumulation and rollback fencing."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Mapping


class GradGenerationError(RuntimeError):
    """Raised when a gradient stage or step uses a stale catalyst generation."""


@dataclass(frozen=True)
class GradAccumConfig:
    """Hyperparameters for diagonal second-moment damped gradient updates."""

    base_learning_rate: Decimal = Decimal("0.05")
    cycle_decay_rate: Decimal = Decimal("0.02")
    l2_regularization: Decimal = Decimal("0.001")
    max_grad_norm: Decimal = Decimal("2.5")
    second_moment_beta: Decimal = Decimal("0.9")
    damping_epsilon: Decimal = Decimal("1e-8")
    quantize_decimals: int = 11


@dataclass(frozen=True)
class StagedGradientBuffer:
    """Exact rational micro-batch gradient sums staged prior to an optimizer step."""

    generation: int
    staged_count: int
    staged_weight_sum: Fraction
    grad_sums: tuple[Fraction, Fraction, Fraction, Fraction, Fraction]
    loss_sum: Fraction

    @classmethod
    def empty(cls, generation: int = 0) -> "StagedGradientBuffer":
        """Create a cleared staged gradient buffer."""
        zero5 = (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(0))
        return cls(
            generation=generation,
            staged_count=0,
            staged_weight_sum=Fraction(0),
            grad_sums=zero5,
            loss_sum=Fraction(0),
        )


@dataclass(frozen=True)
class OptimizerState:
    """Persisted model weights, bias, and diagonal second-moment damping vector."""

    generation: int
    step_index: int
    weights: tuple[Decimal, Decimal, Decimal, Decimal]
    bias: Decimal
    second_moments: tuple[Decimal, Decimal, Decimal, Decimal, Decimal]

    @classmethod
    def initial(cls, generation: int = 0, quantize_decimals: int = 11) -> "OptimizerState":
        """Construct zero-initialized weights with physical baseline bias 0.85."""
        q = Decimal(10) ** (-quantize_decimals)
        zero = Decimal("0").quantize(q)
        return cls(
            generation=generation,
            step_index=0,
            weights=(zero, zero, zero, zero),
            bias=Decimal("0.85").quantize(q),
            second_moments=(zero, zero, zero, zero, zero),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize optimizer parameters deterministically for checkpoint persistence."""
        return {
            "generation": self.generation,
            "step_index": self.step_index,
            "weights": [str(w) for w in self.weights],
            "bias": str(self.bias),
            "second_moments": [str(v) for v in self.second_moments],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "OptimizerState":
        """Restore optimizer parameters from checkpoint dictionary."""
        raw_w = [Decimal(str(x)) for x in payload["weights"]]
        raw_v = [Decimal(str(x)) for x in payload["second_moments"]]
        return cls(
            generation=int(payload["generation"]),
            step_index=int(payload["step_index"]),
            weights=(raw_w[0], raw_w[1], raw_w[2], raw_w[3]),
            bias=Decimal(str(payload["bias"])),
            second_moments=(raw_v[0], raw_v[1], raw_v[2], raw_v[3], raw_v[4]),
        )


@dataclass(frozen=True)
class GradStepReceipt:
    """Audit summary emitted after finalizing a micro-batch gradient step."""

    generation: int
    step_index: int
    sample_count: int
    effective_lr: Decimal
    mean_loss: Decimal
    grad_norm_before_clip: Decimal
    was_clipped: bool
    weights: tuple[Decimal, Decimal, Decimal, Decimal]
    bias: Decimal
