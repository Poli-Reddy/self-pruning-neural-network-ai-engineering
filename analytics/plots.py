"""
All three matplotlib figures:
  1. gate_distribution_{run_id}.png   — histogram of gate values post-training
  2. layer_sparsity_{run_id}.png      — horizontal bar chart per layer
  3. tradeoff_curve.png               — sparsity vs accuracy scatter (multi-run)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend safe for server use
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import torch

logger = logging.getLogger(__name__)

# Consistent colour palette across all figures
_COLORS = {
    "primary": "#2563EB",
    "accent": "#10B981",
    "warn": "#F59E0B",
    "danger": "#EF4444",
    "muted": "#6B7280",
    "bg": "#0F172A",
    "surface": "#1E293B",
    "text": "#F1F5F9",
    "grid": "#334155",
}

plt.rcParams.update({
    "figure.facecolor": _COLORS["bg"],
    "axes.facecolor": _COLORS["surface"],
    "axes.edgecolor": _COLORS["grid"],
    "axes.labelcolor": _COLORS["text"],
    "axes.titlecolor": _COLORS["text"],
    "xtick.color": _COLORS["text"],
    "ytick.color": _COLORS["text"],
    "grid.color": _COLORS["grid"],
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": _COLORS["text"],
    "legend.facecolor": _COLORS["surface"],
    "legend.edgecolor": _COLORS["grid"],
    "legend.labelcolor": _COLORS["text"],
})


def plot_gate_distribution(
    model_path: Path,
    run_id: str,
    outputs_dir: Path,
    bins: int = 60,
) -> Path:
    """Plot histogram of all gate values and save to outputs_dir.

    A successful training result shows a tall spike at 0 (dead weights) and a
    second cluster near 1 (live weights) with little in between — evidence that
    the network made clean binary decisions.

    Returns the path to the saved PNG.
    """
    from models.network import SelfPruningNet

    model = SelfPruningNet()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    all_gates = torch.cat(
        [torch.sigmoid(layer.gate_scores).detach().view(-1) for layer in model.prunable_layers()]
    ).numpy()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(
        all_gates, bins=bins, range=(0.0, 1.0),
        color=_COLORS["primary"], edgecolor=_COLORS["bg"], linewidth=0.4, alpha=0.9,
    )
    ax.set_xlabel("Gate Value (sigmoid output)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(
        f"Gate Value Distribution — Run {run_id[:8]}\n"
        "Bimodal spike pattern indicates clean binary pruning decisions",
        fontsize=12, pad=12,
    )
    ax.axvline(0.5, color=_COLORS["warn"], linestyle="--", linewidth=1.2, label="threshold = 0.5")
    ax.legend(fontsize=10)
    ax.grid(axis="y")
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.tight_layout()

    out_path = outputs_dir / f"gate_distribution_{run_id}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Gate distribution plot saved to %s", out_path)
    return out_path


def plot_layer_sparsity(
    layer_sparsity: Dict[str, float],
    run_id: str,
    outputs_dir: Path,
) -> Path:
    """Horizontal bar chart of per-layer sparsity percentages.

    Returns the path to the saved PNG.
    """
    if not layer_sparsity:
        logger.warning("No layer sparsity data to plot for run %s.", run_id)
        return outputs_dir / f"layer_sparsity_{run_id}.png"

    names = list(layer_sparsity.keys())
    values = [layer_sparsity[n] for n in names]

    fig, ax = plt.subplots(figsize=(8, max(3, len(names) * 1.2)))
    bars = ax.barh(names, values, color=_COLORS["accent"], edgecolor=_COLORS["bg"], linewidth=0.4)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", ha="left", fontsize=10, color=_COLORS["text"],
        )

    ax.set_xlabel("Sparsity (%)", fontsize=12)
    ax.set_title(
        f"Layer-wise Sparsity — Run {run_id[:8]}\n"
        "Higher = more weights pruned in that layer",
        fontsize=12, pad=12,
    )
    ax.set_xlim(0, 105)
    ax.grid(axis="x")
    fig.tight_layout()

    out_path = outputs_dir / f"layer_sparsity_{run_id}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Layer sparsity plot saved to %s", out_path)
    return out_path


def plot_tradeoff_curve(
    runs: List[Dict],
    outputs_dir: Path,
) -> Optional[Path]:
    """Scatter plot of sparsity % vs test accuracy for multiple runs.

    Each point is labelled with its lambda value.  This visualises the Pareto
    frontier between model compression and predictive performance.

    Parameters
    ----------
    runs:
        List of dicts, each with keys: lambda, test_acc, sparsity_pct, run_id.

    Returns the path to the saved PNG, or None if there is nothing to plot.
    """
    if not runs:
        logger.warning("No run data provided for tradeoff curve.")
        return None

    sparsities = [r["sparsity_pct"] for r in runs]
    accuracies = [r["test_acc"] for r in runs]
    lambdas = [r.get("lambda", r.get("lambda_val", "?")) for r in runs]

    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        sparsities, accuracies,
        c=range(len(runs)), cmap="viridis", s=120, zorder=3,
        edgecolors=_COLORS["text"], linewidths=0.6,
    )

    for x, y, lam in zip(sparsities, accuracies, lambdas):
        ax.annotate(
            f"lambda={lam}",
            xy=(x, y), xytext=(6, 4), textcoords="offset points",
            fontsize=9, color=_COLORS["text"],
        )

    ax.set_xlabel("Sparsity (%)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title(
        "Sparsity vs Accuracy Trade-off Curve\n"
        "Each point is one training run; label shows lambda value",
        fontsize=12, pad=12,
    )
    ax.grid(True)
    fig.tight_layout()

    out_path = outputs_dir / "tradeoff_curve.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Trade-off curve saved to %s", out_path)
    return out_path
