"""
RAG answerer — grounded Q&A over experiment history.

Two modes:
  1. OpenAI GPT-4o-mini with retrieved experiment context (full RAG).
  2. Template-based answer derived directly from retrieved documents (no API key).
"""

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an ML experiment analyst.
You are given summaries of self-pruning neural network training runs as context.
Answer the user's question using only the information in the provided context.
If the context does not contain enough information, say so explicitly.
Do not fabricate numbers or results."""


def answer_question(
    question: str,
    retrieved_hits: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Generate an answer grounded in retrieved experiment context.

    Parameters
    ----------
    question:
        The user's natural-language question.
    retrieved_hits:
        List of dicts from retriever.retrieve_experiments().

    Returns
    -------
    dict with keys: answer, sources, backend_used.
    """
    if not retrieved_hits:
        return {
            "answer": (
                "No experiment data is available yet. "
                "Run at least one training job via POST /train first."
            ),
            "sources": [],
            "backend_used": "none",
        }

    context_blocks = [
        f"[Experiment {i+1}] {hit['document']}"
        for i, hit in enumerate(retrieved_hits)
    ]
    context = "\n\n".join(context_blocks)
    sources = [hit["metadata"] for hit in retrieved_hits]

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        answer = _answer_openai(question, context, api_key)
        backend = "gpt-4o-mini"
    else:
        answer = _answer_template(question, retrieved_hits)
        backend = "template"

    return {"answer": answer, "sources": sources, "backend_used": backend}


def _answer_openai(question: str, context: str, api_key: str) -> str:
    """Call GPT-4o-mini with retrieved context."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()


def _answer_template(question: str, hits: List[Dict[str, Any]]) -> str:
    """Structured template answer when no OpenAI key is configured.

    Extracts key metrics from the retrieved experiment metadata and formats
    a factual summary rather than generating a hallucinated answer.
    """
    lines = ["Based on the most relevant experiments in the database:\n"]
    for i, hit in enumerate(hits):
        meta = hit["metadata"]
        lines.append(
            f"  Run {i+1} (lambda={meta.get('lambda_val', '?')}): "
            f"accuracy={meta.get('accuracy', '?'):.2f}%, "
            f"sparsity={meta.get('sparsity_pct', '?'):.1f}%"
        )
    lines.append(
        "\nFor a more specific answer to your question, set OPENAI_API_KEY in .env "
        "to enable GPT-4o-mini grounded Q&A."
    )
    return "\n".join(lines)
