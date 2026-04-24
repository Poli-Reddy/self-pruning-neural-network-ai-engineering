"""
ChromaDB semantic retrieval for experiment summaries.

Supports two embedding backends:
  - OpenAI text-embedding-3-small (preferred, requires OPENAI_API_KEY)
  - SentenceTransformers all-MiniLM-L6-v2 (fallback, no API key needed)

The active backend is chosen at module load time and exposed as embed_texts().
"""

import logging
import os
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "experiments"
_OPENAI_MODEL = "text-embedding-3-small"
_ST_MODEL = "all-MiniLM-L6-v2"

# Module-level singleton for the sentence transformer (heavy to load)
_st_model: Optional[Any] = None


def _load_st_model() -> Any:
    global _st_model
    if _st_model is None:
        from sentence_transformers import SentenceTransformer
        _st_model = SentenceTransformer(_ST_MODEL)
        logger.info("SentenceTransformer '%s' loaded.", _ST_MODEL)
    return _st_model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of strings.  Prefers OpenAI; falls back to SentenceTransformers."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        return _embed_openai(texts, api_key)
    return _embed_local(texts)


def _embed_openai(texts: List[str], api_key: str) -> List[List[float]]:
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(model=_OPENAI_MODEL, input=texts)
    return [item.embedding for item in response.data]


def _embed_local(texts: List[str]) -> List[List[float]]:
    model = _load_st_model()
    vectors = model.encode(texts, convert_to_numpy=True)
    return vectors.tolist()


def retrieve_experiments(
    query: str,
    chroma_dir: Path,
    top_k: int = 3,
) -> List[dict]:
    """Retrieve the top-k most semantically similar experiment summaries.

    Parameters
    ----------
    query:
        Natural-language question or search string.
    chroma_dir:
        ChromaDB persistence directory.
    top_k:
        Number of results to return.

    Returns
    -------
    List of dicts with keys: document, metadata, distance.
    """
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(chroma_dir))
        collection = client.get_or_create_collection(_COLLECTION_NAME)

        if collection.count() == 0:
            logger.warning("ChromaDB collection is empty — no experiments indexed yet.")
            return []

        query_embedding = embed_texts([query])[0]
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({"document": doc, "metadata": meta, "distance": dist})
        return hits

    except Exception:
        logger.exception("ChromaDB retrieval failed.")
        return []
