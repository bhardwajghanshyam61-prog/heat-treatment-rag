"""
RAG chain: retrieves relevant chunks then generates a grounded answer.

The chain uses a two-stage approach:
  1. Semantic search: embed the query, retrieve top-k chunks from ChromaDB
  2. Generation: pass retrieved context + query to Gemini with a domain prompt

This module is intentionally stateless — the VectorStore and LLMModel hold state.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from src.models.embedder import Embedder
from src.models.llm import LLMModel
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGChain:
    """
    Orchestrates retrieval + generation for a single query.

    Parameters
    ----------
    vector_store : VectorStore  The shared ChromaDB-backed vector store.
    """

    def __init__(self, vector_store: VectorStore) -> None:
        self.store = vector_store
        self.embedder = Embedder()
        self.llm = LLMModel()

    def query(
        self,
        question: str,
        top_k: int = 5,
        chunk_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        End-to-end RAG query.

        Parameters
        ----------
        question    : str            User's natural-language question.
        top_k       : int            Number of chunks to retrieve.
        chunk_types : list[str]|None Optional filter: ["text"], ["table"], etc.

        Returns
        -------
        dict  Keys: answer, sources, retrieval_time, generation_time, total_time.
        """
        t_total = time.time()

        # ── Step 1: Embed query ───────────────────────────────────────────────
        t_ret = time.time()
        query_embedding = self.embedder.embed(question)

        # ── Step 2: Retrieve chunks ───────────────────────────────────────────
        chunks = self.store.query(
            embedding=query_embedding,
            top_k=top_k,
            chunk_types=chunk_types,
        )
        retrieval_time = round(time.time() - t_ret, 3)
        logger.info(
            "Retrieved %d chunks for query: '%s...'", len(chunks), question[:60]
        )

        # ── Step 3: Generate answer ───────────────────────────────────────────
        t_gen = time.time()
        answer = self.llm.generate(question=question, context_chunks=chunks)
        generation_time = round(time.time() - t_gen, 3)

        # ── Step 4: Format sources ────────────────────────────────────────────
        sources = [
            {
                "filename": c["filename"],
                "page": c["page"],
                "chunk_type": c["chunk_type"],
                "chunk_id": c["chunk_id"],
                "relevance_score": c["relevance_score"],
                "snippet": c["snippet"],
            }
            for c in chunks
        ]

        return {
            "answer": answer,
            "sources": sources,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "total_time": round(time.time() - t_total, 3),
        }