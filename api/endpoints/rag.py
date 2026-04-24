"""
RAG Q&A endpoint: POST /ask-experiment

Performs semantic retrieval over ChromaDB experiment summaries and generates
a grounded answer using GPT-4o-mini (or a template fallback when no API key
is configured).

This single endpoint exercises OpenAI API + ChromaDB RAG + SQLite — all three
core skills from the Tredence JD.
"""

import logging
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter()


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        description="Natural-language question about past training experiments.",
    )
    top_k: int = Field(default=3, ge=1, le=10)


@router.post("/ask-experiment")
async def ask_experiment(req: AskRequest, request: Request) -> Dict[str, Any]:
    """Answer a natural-language question grounded in past experiment results.

    Pipeline:
      1. Embed the question using text-embedding-3-small (or SentenceTransformers).
      2. Retrieve the top-k most relevant experiment summaries from ChromaDB.
      3. Pass retrieved context + question to GPT-4o-mini (or template fallback).
      4. Return answer, sources, and backend used.
    """
    chroma_dir: Path = request.app.state.chroma_dir

    from rag.retriever import retrieve_experiments
    from rag.answerer import answer_question

    hits = retrieve_experiments(req.question, chroma_dir, top_k=req.top_k)
    result = answer_question(req.question, hits)

    return {
        "question": req.question,
        **result,
    }
