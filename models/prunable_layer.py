"""
PrunableLinear — a drop-in replacement for nn.Linear that augments every weight
with a learnable gate scalar.  The gate is passed through sigmoid during training
(soft gate, gradient flows freely) and snapped to {0, 1} at inference time via a
Straight-Through Estimator (STE), mirroring the technique used in binary-weight
quantization research (Courbariaux et al., 2016).

Nothing lives in this file except PrunableLinear.
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class PrunableLinear(nn.Module):
    """Gated linear layer with learnable per-weight sparsity gates.

    Each weight w_ij is multiplied by gate_ij = sigmoid(score_ij) before the
    linear transform.  During training the soft gate is used so gradients flow
    through sigmoid into gate_scores.  At inference (model.eval()) the gate is
    binarised at threshold 0.5 using a Straight-Through Estimator so the forward
    pass uses 0/1 masks while the backward pass still sees the sigmoid gradient.

    Parameters
    ----------
    in_features:
        Number of input features (same as nn.Linear).
    out_features:
        Number of output features (same as nn.Linear).
    bias:
        Whether to include a bias term.  Defaults to True.
    hard_threshold:
        Gate binarisation threshold used during eval-mode STE.  Defaults to 0.5.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        hard_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hard_threshold = hard_threshold

        # Standard weight and bias — identical initialisation to nn.Linear.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

        # Gate scores have the same shape as weight.  Registered as a Parameter
        # so the optimiser updates them jointly with the weights.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._init_parameters()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_parameters(self) -> None:
        """Kaiming uniform for weights (matches nn.Linear); gate scores start
        near zero so initial gates are close to 0.5, i.e. maximally uncertain."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        # Small normal init keeps sigmoid(gate_scores) close to 0.5 at start.
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.01)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute gated linear transform.

        Training mode: soft gates via sigmoid — gradient flows into gate_scores.
        Eval mode:     hard 0/1 gates via STE — forward uses binarised mask,
                       backward sees sigmoid gradient (STE property).
        """
        soft_gates = torch.sigmoid(self.gate_scores)

        if self.training:
            # Soft gating: gates are fractional, fully differentiable.
            effective_gates = soft_gates
        else:
            # Straight-Through Estimator: snap to 0/1 for the forward value
            # but let gradients pass through as if we used sigmoid.
            hard_gates = (soft_gates >= self.hard_threshold).float()
            # STE trick: replace forward value with hard_gates while keeping
            # the backward graph of soft_gates.
            effective_gates = soft_gates + (hard_gates - soft_gates).detach()

        pruned_weights = self.weight * effective_gates
        return F.linear(x, pruned_weights, self.bias)

    # ------------------------------------------------------------------
    # Gate inspection helpers
    # ------------------------------------------------------------------

    def get_gates(self) -> torch.Tensor:
        """Return current soft gate values (sigmoid of scores), detached."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity(self, threshold: float = 0.5) -> float:
        """Return fraction of gates below *threshold* (i.e. effectively pruned)."""
        gates = self.get_gates()
        return float((gates < threshold).float().mean().item())

    def freeze_dead_gates(self, threshold: float = 1e-3) -> int:
        """Zero-out and detach gate_scores whose sigmoid value is below threshold.

        Dead gates (those the optimiser has already driven to near-zero) are
        permanently locked at zero so subsequent training steps cannot revive them.
        This emulates the hard-mask step used before deployment.

        Returns the number of gates that were frozen.
        """
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            dead_mask = gates < threshold
            self.gate_scores[dead_mask] = -10.0  # sigmoid(-10) ≈ 4.5e-5
        frozen_count = int(dead_mask.sum().item())
        logger.debug("freeze_dead_gates: froze %d gates (threshold=%.1e)", frozen_count, threshold)
        return frozen_count

    def apply_hard_mask(self) -> None:
        """Binarise gate_scores in-place: scores for gates >= 0.5 become +10
        (sigmoid ≈ 1) and scores for gates < 0.5 become -10 (sigmoid ≈ 0).

        Called once after training to convert the soft probabilistic network
        into a true sparse binary-masked network ready for deployment.
        """
        with torch.no_grad():
            gates = torch.sigmoid(self.gate_scores)
            self.gate_scores.data = torch.where(
                gates >= self.hard_threshold,
                torch.full_like(self.gate_scores, 10.0),
                torch.full_like(self.gate_scores, -10.0),
            )

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, hard_threshold={self.hard_threshold}"
        )
