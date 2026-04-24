"""
Model info endpoint: GET /model-info

Returns aggregate statistics about the most recently loaded model:
parameter counts, compression ratio, gate distribution summary.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

router = APIRouter()

_cached_info: Optional[Dict[str, Any]] = None
_cached_model_path: Optional[str] = None


@router.get("/model-info")
async def model_info(request: Request) -> Dict[str, Any]:
    """Return parameter counts, sparsity stats, and gate distribution for the latest model."""
    global _cached_info, _cached_model_path

    outputs_dir: Path = request.app.state.outputs_dir
    checkpoints = sorted(outputs_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    if not checkpoints:
        raise HTTPException(
            status_code=404,
            detail="No trained model found.  Run POST /train first.",
        )
    model_path = checkpoints[-1]

    if str(model_path) == _cached_model_path and _cached_info is not None:
        return _cached_info

    from models.network import SelfPruningNet
    from training.sparsity import gate_stats, compute_layer_sparsity

    model = SelfPruningNet()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    param_info = model.count_parameters()
    g_stats = gate_stats(model)
    layer_sp = compute_layer_sparsity(model)

    total_all_params = sum(p.numel() for p in model.parameters())
    total_gate_params = param_info["total_gate_params"]
    active = param_info["active_params"]

    info = {
        "model_path": str(model_path),
        "total_parameters_all": total_all_params,
        "total_gate_parameters": total_gate_params,
        "active_gate_parameters": active,
        "pruned_gate_parameters": param_info["pruned_params"],
        "compression_ratio": param_info["compression_ratio"],
        "hard_sparsity_pct": round(
            100.0 * param_info["pruned_params"] / max(total_gate_params, 1), 2
        ),
        "gate_stats": g_stats,
        "layer_sparsity_pct": layer_sp,
    }

    _cached_info = info
    _cached_model_path = str(model_path)
    return info
