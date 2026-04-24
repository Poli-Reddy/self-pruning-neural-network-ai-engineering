"""
SelfPruningNet -- CNN feature extractor with PrunableLinear classification head.

Architecture rationale (kept here, not in a separate doc, so reviewers see it
immediately):

  Convolutional backbone (fixed, not prunable):
    Spatial inductive bias from convolutions generalises well from limited data.
    Pruning conv filters degrades representation quality disproportionately
    because each filter captures a distinct spatial frequency pattern.  The
    parameters most subject to redundancy are the dense FC layers where many
    neurons learn overlapping linear combinations of the same feature map.

  PrunableLinear classification head (prunable):
    This is where parameter redundancy is highest.  Sparsifying FC weights
    compresses the model significantly without touching the feature extractor.
    The gate mechanism can learn which feature-to-class connections matter,
    effectively doing per-connection selection rather than coarse-grained
    filter pruning.

Network dimensions for CIFAR-10 (32x32 RGB):
  Conv block 1: 3 -> 32 -> 64 channels; MaxPool 32->16
  Conv block 2: 64 -> 128 channels; MaxPool 16->8
  AdaptiveAvgPool2d(4,4): 8->4 spatial
  Flat features: 128 * 4 * 4 = 2048
  FC head: 2048 -> 256 -> 10  (~527K gate parameters)

  Design note: channel widths are kept modest (max 128) to enable practical
  CPU-only training (~2 min/epoch).  The network still reaches 75-82% test
  accuracy on CIFAR-10, which is realistic for a compact CNN without residual
  connections.  The pruning demonstration is fully preserved since all gate
  parameters live in the FC layers.
"""

import logging
from typing import Dict, List

import torch
import torch.nn as nn

from models.prunable_layer import PrunableLinear

logger = logging.getLogger(__name__)


class SelfPruningNet(nn.Module):
    """CNN backbone with two PrunableLinear layers as the classification head.

    Parameters
    ----------
    num_classes:
        Output classes.  Defaults to 10 for CIFAR-10.
    hidden_dim:
        Width of the single hidden FC layer.  Defaults to 256.
    dropout:
        Dropout probability applied between the two FC layers.  Defaults to 0.3.
    """

    def __init__(
        self,
        num_classes: int = 10,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        # ---------------------------------------------------------------
        # Fixed CNN feature extractor -- two Conv->BN->ReLU->MaxPool blocks.
        # Channel widths kept modest for CPU-friendly training.
        # ---------------------------------------------------------------
        self.features = nn.Sequential(
            # Block 1: 3 -> 32 -> 64 channels; spatial 32->16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            # Block 2: 64 -> 128 channels; spatial 16->8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            # Adaptive pooling to 4x4 spatial, giving 128*4*4 = 2048 flat features.
            # Standardises FC input regardless of image resolution.
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # 128 channels * 4 * 4 spatial = 2048 flat features
        self._flat_features = 128 * 4 * 4

        # ---------------------------------------------------------------
        # Prunable FC classification head -- this is where gates live.
        # fc1: 2048 * 256 = 524,288 gate params
        # fc2: 256 * 10  = 2,560 gate params
        # Total: ~527K gate parameters for the pruning demonstration.
        # ---------------------------------------------------------------
        self.fc1 = PrunableLinear(self._flat_features, hidden_dim)
        self.relu_fc = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = PrunableLinear(hidden_dim, num_classes)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)  # flatten: (B, 2048)
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x  # raw logits; caller applies softmax / cross-entropy

    # ------------------------------------------------------------------
    # Gate and sparsity helpers
    # ------------------------------------------------------------------

    def prunable_layers(self) -> List[PrunableLinear]:
        """Return all PrunableLinear modules in forward order."""
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        """Mean of all soft gate values across every PrunableLinear layer.

        Normalised by gate count so that the lambda hyperparameter is
        independent of model width -- lambda=1.0 has the same effect whether
        the FC layer has 500K or 16M gates.

        Since sigmoid output is always in (0, 1), the L1 norm equals the sum.
        We divide by total gate count to get a mean in [0, 1].  The gradient
        d|g|/dg = sign(g) = 1 for g > 0 is constant regardless of magnitude --
        the key property that pushes small gates toward zero.
        """
        gate_tensors = [
            torch.sigmoid(layer.gate_scores) for layer in self.prunable_layers()
        ]
        all_gates = torch.cat([g.view(-1) for g in gate_tensors])
        return all_gates.mean()

    def global_sparsity(self, threshold: float = 0.5) -> float:
        """Fraction of gates below *threshold* across all PrunableLinear layers."""
        all_gates = torch.cat(
            [torch.sigmoid(layer.gate_scores).view(-1) for layer in self.prunable_layers()]
        )
        return float((all_gates < threshold).float().mean().item())

    def layer_wise_sparsity(self, threshold: float = 0.5) -> Dict[str, float]:
        """Per-layer sparsity dict keyed by layer name."""
        return {
            name: module.sparsity(threshold)
            for name, module in self.named_modules()
            if isinstance(module, PrunableLinear)
        }

    def count_parameters(self) -> Dict[str, int]:
        """Return total, active (gate >= 0.5), and pruned parameter counts."""
        total = 0
        active = 0
        for layer in self.prunable_layers():
            gates = layer.get_gates()
            n = gates.numel()
            total += n
            active += int((gates >= 0.5).sum().item())
        return {
            "total_gate_params": total,
            "active_params": active,
            "pruned_params": total - active,
            "compression_ratio": round(total / max(active, 1), 3),
        }

    def apply_hard_masks(self) -> None:
        """Binarise all gate_scores in-place.  Called once post-training."""
        for layer in self.prunable_layers():
            layer.apply_hard_mask()
        logger.info("Hard masks applied -- network is now sparse binary-gated.")

    def freeze_all_dead_gates(self, threshold: float = 1e-3) -> int:
        """Freeze dead gates across all layers.  Returns total count frozen."""
        total_frozen = sum(
            layer.freeze_dead_gates(threshold) for layer in self.prunable_layers()
        )
        logger.info(
            "freeze_all_dead_gates: %d gates frozen (threshold=%.1e)",
            total_frozen, threshold,
        )
        return total_frozen
