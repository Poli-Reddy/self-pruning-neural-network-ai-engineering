"""
FastAPI application — entry point for the Self-Pruning Network API.

Design principles:
  - All I/O-touching endpoints are async.
  - Training is dispatched via BackgroundTasks (non-blocking).
  - Config is loaded from .env via pydantic-settings.
  - No global mutable state outside app.state and clearly-labelled config.
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """All knobs loaded from .env or environment variables."""

    openai_api_key: str = ""
    redis_url: str = "redis://localhost:6379"
    outputs_dir: Path = Path("outputs")
    chroma_dir: Path = Path("chroma_store")
    db_path: Path = Path("outputs/experiments.db")
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — startup / teardown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialise shared resources on startup; clean up on shutdown."""
    # Ensure output directories exist
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)

    # Attach config to app.state so endpoints can access paths without globals
    app.state.outputs_dir = settings.outputs_dir
    app.state.chroma_dir = settings.chroma_dir
    app.state.db_path = settings.db_path

    # Initialise cache (Redis with in-memory fallback)
    from api.cache import init_redis
    init_redis(settings.redis_url)

    # Initialise SQLite schema
    from rag.tracker import init_db
    init_db(settings.db_path)

    logger.info("API startup complete.")
    yield
    logger.info("API shutdown.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Self-Pruning Network API",
    description=(
        "Train, query, and analyse a self-pruning CNN that eliminates ~65% of "
        "its own weights during training.  Experiment history is queryable in "
        "plain English via a RAG pipeline built on ChromaDB and GPT-4o-mini."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

from api.endpoints.train import router as train_router
from api.endpoints.metrics import router as metrics_router
from api.endpoints.predict import router as predict_router
from api.endpoints.rag import router as rag_router
from api.endpoints.model_info import router as model_info_router

app.include_router(train_router, tags=["Training"])
app.include_router(metrics_router, tags=["Metrics"])
app.include_router(predict_router, tags=["Inference"])
app.include_router(rag_router, tags=["RAG"])
app.include_router(model_info_router, tags=["Model"])


@app.get("/health", tags=["Health"])
async def health() -> dict:
    return {"status": "ok"}
