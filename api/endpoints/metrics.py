"""
Metrics endpoint: GET /metrics/{run_id}
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request

from api.cache import cache_get, cache_set
from api.endpoints.train import _run_results

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/metrics/{run_id}")
async def get_metrics(run_id: str, request: Request) -> Dict[str, Any]:
    """Return full training metrics for a completed run.

    Results are cached in Redis (or in-memory) with TTL=300s.
    Cache key: metrics:{run_id}
    """
    cache_key = f"metrics:{run_id}"

    # Try cache first
    cached = cache_get(cache_key)
    if cached is not None:
        logger.debug("Cache hit for %s.", cache_key)
        return {"source": "cache", **cached}

    # Fall back to in-process result store (run completed same process)
    result = _run_results.get(run_id)
    if result is None:
        # Try SQLite as last resort
        try:
            from rag.tracker import fetch_run
            db_result = fetch_run(run_id)
            if db_result:
                import json
                result = {
                    "run_id": db_result["run_id"],
                    "lambda": db_result["lambda_val"],
                    "test_acc": db_result["test_acc"],
                    "sparsity_pct": db_result["sparsity_pct"],
                    "epochs": db_result["epochs"],
                    "layer_sparsity": json.loads(db_result.get("layer_sparsity") or "{}"),
                }
        except Exception:
            logger.exception("SQLite lookup failed for run %s.", run_id)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"Run {run_id} not found. It may still be training.",
        )

    # Populate cache for future requests
    cache_set(cache_key, result, ttl=300)
    return {"source": "computed", **result}
