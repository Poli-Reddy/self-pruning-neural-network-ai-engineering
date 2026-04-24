"""
Training endpoints: POST /train and GET /train/{run_id}/stream (SSE).
"""

import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.cache import cache_set

logger = logging.getLogger(__name__)

router = APIRouter()

# Shared in-process store for SSE progress events.
# Key: run_id, Value: asyncio.Queue of progress dicts.
_progress_queues: Dict[str, asyncio.Queue] = {}

# Shared store for completed run results (used by /metrics)
_run_results: Dict[str, Dict[str, Any]] = {}

# Import at module level but actual training imports happen in the background
# thread to avoid blocking the event loop during startup.


class TrainRequest(BaseModel):
    lambda_val: float = Field(default=1.0, alias="lambda", ge=0.0, le=50.0)
    epochs: int = Field(default=20, ge=1, le=200)
    lr: float = Field(default=1e-3, ge=1e-6, le=0.1)

    model_config = {"populate_by_name": True}


def _run_training(
    run_id: str,
    req: TrainRequest,
    outputs_dir: Path,
    chroma_dir: Path,
    db_path: Path,
) -> None:
    """Execute training in a background thread (not the asyncio event loop)."""
    import threading

    loop = asyncio.new_event_loop()

    async def _push(event: Dict[str, Any]) -> None:
        q = _progress_queues.get(run_id)
        if q is not None:
            await q.put(event)

    def sync_push(event: Dict[str, Any]) -> None:
        asyncio.run_coroutine_threadsafe(_push(event), loop)

    def run_loop() -> None:
        loop.run_forever()

    t = threading.Thread(target=run_loop, daemon=True)
    t.start()

    try:
        from training.engine import train
        from analytics.plots import plot_gate_distribution, plot_layer_sparsity
        from rag.tracker import init_db, write_run, build_summary, index_in_chroma
        from rag.retriever import embed_texts

        init_db(db_path)

        result = train(
            run_id=run_id,
            base_lambda=req.lambda_val,
            epochs=req.epochs,
            lr=req.lr,
            outputs_dir=outputs_dir,
            progress_callback=sync_push,
        )

        # Generate plots
        gate_hist_path = plot_gate_distribution(
            model_path=Path(result["model_path"]),
            run_id=run_id,
            outputs_dir=outputs_dir,
        )
        plot_layer_sparsity(result["layer_sparsity"], run_id, outputs_dir)

        # Persist to SQLite + ChromaDB
        write_run(result, gate_histogram_path=str(gate_hist_path))
        summary = build_summary(result)
        index_in_chroma(result, summary, chroma_dir, embed_texts)

        # Cache metrics
        cache_set(f"metrics:{run_id}", result, ttl=300)
        _run_results[run_id] = result

        # Signal SSE stream that training is done
        asyncio.run_coroutine_threadsafe(
            _push({"status": "completed", **result}), loop
        )
        logger.info("Background training run %s finished.", run_id)

    except Exception:
        logger.exception("Training run %s failed.", run_id)
        asyncio.run_coroutine_threadsafe(
            _push({"status": "error", "run_id": run_id}), loop
        )
    finally:
        loop.call_soon_threadsafe(loop.stop)


@router.post("/train")
async def start_training(
    req: TrainRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> Dict[str, Any]:
    """Kick off a training run in the background.

    Returns immediately with a run_id.  Poll GET /train/{run_id}/stream for
    live progress or GET /metrics/{run_id} after completion.
    """
    run_id = str(uuid.uuid4())
    _progress_queues[run_id] = asyncio.Queue()

    outputs_dir: Path = request.app.state.outputs_dir
    chroma_dir: Path = request.app.state.chroma_dir
    db_path: Path = request.app.state.db_path

    background_tasks.add_task(
        _run_training, run_id, req, outputs_dir, chroma_dir, db_path
    )
    logger.info("Training run %s queued (lambda=%.4f, epochs=%d).", run_id, req.lambda_val, req.epochs)
    return {"run_id": run_id, "status": "started"}


@router.get("/train/{run_id}/stream")
async def stream_progress(run_id: str) -> StreamingResponse:
    """Server-Sent Events stream of training progress for a run.

    Clients receive one JSON event per epoch plus a final 'completed' event.
    """
    queue = _progress_queues.get(run_id)
    if queue is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found.")

    async def event_generator():
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=600.0)
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("status") in ("completed", "error"):
                    break
            except asyncio.TimeoutError:
                yield "data: {\"status\": \"timeout\"}\n\n"
                break

    return StreamingResponse(event_generator(), media_type="text/event-stream")
