"""
Adaptive lambda scheduler and gate analysis utilities.

These live in sparsity.py so the training engine stays clean and each function
can be unit-tested independently.
"""

import math
from typing import Dict, List, Tuple

import torch

from models.network import SelfPruningNet


def adaptive_lambda(
    base_lambda: float,
    epoch: int,
    total_epochs: int,
    warmup_epochs: int = 5,
) -> float:
    """Compute the sparsity regularisation coefficient for a given epoch.

    Schedule:
        epochs 0..warmup_epochs-1  : linear ramp 0 -> base_lambda
            (cold start: let weights learn before gates are pushed)
        epochs warmup_epochs..end  : cosine ramp base_lambda -> 3 * base_lambda
            (gradually increase pressure so gates commit to 0 or 1)

    This mirrors production-grade L1 scheduling used in quantization-aware
    training — starting at lambda=0 prevents catastrophic gate collapse before
    the task loss has had a chance to shape the weight landscape.

    Parameters
    ----------
    base_lambda:
        The reference regularisation strength.
    epoch:
        Current epoch index (0-based).
    total_epochs:
        Total number of training epochs.
    warmup_epochs:
        Number of epochs to linearly warm up from 0 to base_lambda.

    Returns
    -------
    float:
        Lambda value to use for the current epoch.
    """
    if epoch < warmup_epochs:
        # Linear warm-up: fraction of warmup completed * base_lambda
        return base_lambda * (epoch / max(warmup_epochs, 1))

    # Cosine ramp from base_lambda to 3 * base_lambda over the remaining epochs.
    post_warmup_epochs = total_epochs - warmup_epochs
    progress = (epoch - warmup_epochs) / max(post_warmup_epochs, 1)
    # Cosine goes from 1 (at progress=0) to 0 (at progress=1)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    # Map cosine_factor to [1, 3]: when factor=1 => base_lambda, factor=0 => 3*base_lambda
    scale = 1.0 + (1.0 - cosine_factor) * 2.0
    return base_lambda * scale


def compute_gate_histogram(
    model: SelfPruningNet,
    bins: int = 50,
) -> Tuple[List[float], List[float]]:
    """Collect all gate values across prunable layers and compute a histogram.

    Returns
    -------
    (bin_edges, counts):
        Two lists suitable for plotting or serialisation.
    """
    all_gates: List[torch.Tensor] = []
    for layer in model.prunable_layers():
        all_gates.append(layer.get_gates().view(-1))
    gates_flat = torch.cat(all_gates).cpu()
    counts, edges = torch.histogram(gates_flat, bins=bins, range=(0.0, 1.0))
    return edges.tolist(), counts.tolist()


def compute_layer_sparsity(
    model: SelfPruningNet,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Return per-layer sparsity percentage keyed by layer name.

    The percentage is the fraction of weights whose gate is below *threshold*,
    expressed as a value in [0, 100].
    """
    result: Dict[str, float] = {}
    for name, module in model.named_modules():
        if hasattr(module, "get_gates"):
            gates = module.get_gates()
            pct = float((gates < threshold).float().mean().item()) * 100.0
            result[name] = round(pct, 2)
    return result


def gate_stats(model: SelfPruningNet) -> Dict[str, float]:
    """Summary statistics over all gate values."""
    all_gates = torch.cat(
        [layer.get_gates().view(-1) for layer in model.prunable_layers()]
    ).cpu()
    return {
        "mean": round(float(all_gates.mean()), 4),
        "std": round(float(all_gates.std()), 4),
        "min": round(float(all_gates.min()), 4),
        "max": round(float(all_gates.max()), 4),
        "pct_below_0.1": round(float((all_gates < 0.1).float().mean()) * 100, 2),
        "pct_above_0.9": round(float((all_gates > 0.9).float().mean()) * 100, 2),
    }
