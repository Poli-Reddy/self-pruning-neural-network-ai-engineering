"""
Experiment tracker — writes run results to SQLite and indexes them in ChromaDB.

On every completed training run this module:
  1. Writes a row to the SQLite 'runs' table.
  2. Generates a natural-language summary of the run.
  3. Embeds that summary (OpenAI text-embedding-3-small or SentenceTransformers).
  4. Upserts the embedding + metadata into ChromaDB collection 'experiments'.
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_DB_PATH: Optional[Path] = None
_COLLECTION_NAME = "experiments"


def init_db(db_path: Path) -> None:
    """Create the runs table if it does not already exist."""
    global _DB_PATH
    _DB_PATH = db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id               TEXT PRIMARY KEY,
                lambda_val           REAL NOT NULL,
                test_acc             REAL,
                sparsity_pct         REAL,
                epochs               INTEGER,
                timestamp            TEXT,
                layer_sparsity       TEXT,
                gate_histogram_path  TEXT,
                convergence_epoch    INTEGER,
                best_acc             REAL
            )
        """)
        conn.commit()
    logger.info("SQLite DB initialised at %s", db_path)


def write_run(result: Dict[str, Any], gate_histogram_path: str = "") -> None:
    """Persist a training run result to SQLite.

    Parameters
    ----------
    result:
        Dict returned by training.engine.train().
    gate_histogram_path:
        Path to the gate distribution PNG for this run.
    """
    if _DB_PATH is None:
        raise RuntimeError("Call init_db() before write_run().")
    with sqlite3.connect(_DB_PATH) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs
                (run_id, lambda_val, test_acc, sparsity_pct, epochs,
                 timestamp, layer_sparsity, gate_histogram_path,
                 convergence_epoch, best_acc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["run_id"],
                result["lambda"],
                result["test_acc"],
                result["sparsity_pct"],
                result["epochs"],
                datetime.now(timezone.utc).isoformat(),
                json.dumps(result.get("layer_sparsity", {})),
                gate_histogram_path,
                result.get("convergence_epoch"),
                result.get("best_acc"),
            ),
        )
        conn.commit()
    logger.info("Run %s written to SQLite.", result["run_id"])


def fetch_all_runs() -> List[Dict[str, Any]]:
    """Return all rows from the runs table as a list of dicts."""
    if _DB_PATH is None:
        return []
    with sqlite3.connect(_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY timestamp DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def fetch_run(run_id: str) -> Optional[Dict[str, Any]]:
    """Return a single run dict or None if not found."""
    if _DB_PATH is None:
        return None
    with sqlite3.connect(_DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Natural-language summary generation
# ---------------------------------------------------------------------------

def build_summary(result: Dict[str, Any]) -> str:
    """Generate a plain-English experiment summary for embedding and retrieval.

    The summary is written in a style that makes semantic search meaningful —
    key numbers are spelled out so an embedding model can match queries like
    "best accuracy above 80%" or "most sparse run".
    """
    layer_sp = result.get("layer_sparsity", {})
    layer_lines = ", ".join(
        f"{k} was {v:.1f}% sparse" for k, v in layer_sp.items()
    )

    summary = (
        f"Run {result['run_id'][:8]}: "
        f"lambda={result['lambda']}, "
        f"achieved {result['test_acc']:.2f}% accuracy "
        f"with {result['sparsity_pct']:.1f}% sparsity "
        f"after {result['epochs']} epochs. "
    )
    if layer_lines:
        summary += f"Layer sparsity breakdown: {layer_lines}. "
    conv_epoch = result.get("convergence_epoch")
    if conv_epoch:
        summary += f"The model converged at epoch {conv_epoch}. "

    best_acc = result.get("best_acc")
    if best_acc and abs(best_acc - result["test_acc"]) > 0.1:
        summary += f"Best checkpoint accuracy was {best_acc:.2f}%."

    return summary


# ---------------------------------------------------------------------------
# ChromaDB indexing
# ---------------------------------------------------------------------------

def index_in_chroma(
    result: Dict[str, Any],
    summary: str,
    chroma_dir: Path,
    embedding_fn: Any,
) -> None:
    """Embed the run summary and upsert into ChromaDB.

    Parameters
    ----------
    result:
        Training result dict (must contain run_id, lambda, test_acc, sparsity_pct).
    summary:
        Natural-language summary string.
    chroma_dir:
        Persistence directory for ChromaDB.
    embedding_fn:
        Callable that accepts a list of strings and returns a list of embedding
        vectors.  Either the OpenAI or SentenceTransformers wrapper from retriever.
    """
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(chroma_dir))
        collection = client.get_or_create_collection(_COLLECTION_NAME)

        embeddings = embedding_fn([summary])
        collection.upsert(
            ids=[result["run_id"]],
            embeddings=embeddings,
            documents=[summary],
            metadatas=[{
                "run_id": result["run_id"],
                "lambda_val": result["lambda"],
                "accuracy": result["test_acc"],
                "sparsity_pct": result["sparsity_pct"],
            }],
        )
        logger.info("Run %s indexed in ChromaDB.", result["run_id"])
    except Exception:
        logger.exception("ChromaDB indexing failed for run %s — continuing.", result["run_id"])
