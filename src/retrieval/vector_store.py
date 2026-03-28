"""
FAISS-backed vector store for multimodal chunk retrieval.

FAISS is chosen because:
  - Works on all Python versions including 3.13
  - Made by Facebook/Meta - production grade
  - Fast similarity search
  - No C++ compiler needed for installation
"""

from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

logger = logging.getLogger(__name__)

STORE_DIR = os.getenv("FAISS_STORE_DIR", ".faiss_db")
DIMENSION = 384  # all-MiniLM-L6-v2 embedding size


class VectorStore:
    """
    FAISS-backed vector store with metadata support.
    """

    def __init__(self) -> None:
        os.makedirs(STORE_DIR, exist_ok=True)
        self._index = faiss.IndexFlatIP(DIMENSION)
        self._chunks: List[Dict[str, Any]] = []
        self._load()
        logger.info(
            "FAISS store loaded. Total chunks: %d", len(self._chunks)
        )

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        faiss.write_index(self._index, os.path.join(STORE_DIR, "index.faiss"))
        with open(os.path.join(STORE_DIR, "chunks.json"), "w") as f:
            json.dump(self._chunks, f)

    def _load(self) -> None:
        idx_path = os.path.join(STORE_DIR, "index.faiss")
        chunks_path = os.path.join(STORE_DIR, "chunks.json")
        if os.path.exists(idx_path) and os.path.exists(chunks_path):
            self._index = faiss.read_index(idx_path)
            with open(chunks_path) as f:
                self._chunks = json.load(f)

    # ── Write operations ──────────────────────────────────────────────────────

    def upsert(
        self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]
    ) -> None:
        if not chunks:
            return
        now = datetime.datetime.utcnow().isoformat()
        vectors = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(vectors)
        self._index.add(vectors)
        for chunk in chunks:
            chunk["ingested_at"] = now
            chunk["content_snippet"] = chunk["content"][:200]
            self._chunks.append(chunk)
        self._save()
        logger.info("Upserted %d chunks into FAISS.", len(chunks))

    def delete_document(self, filename: str) -> int:
        matching = [
            i for i, c in enumerate(self._chunks)
            if c["filename"] == filename
        ]
        if not matching:
            raise KeyError(filename)
        keep = [
            i for i in range(len(self._chunks))
            if i not in set(matching)
        ]
        kept_chunks = [self._chunks[i] for i in keep]
        self._index = faiss.IndexFlatIP(DIMENSION)
        if kept_chunks:
            kept_embeddings = np.zeros(
                (len(kept_chunks), DIMENSION), dtype="float32"
            )
            self._index.add(kept_embeddings)
        self._chunks = kept_chunks
        self._save()
        return len(matching)

    # ── Read operations ───────────────────────────────────────────────────────

    def query(
        self,
        embedding: List[float],
        top_k: int = 5,
        chunk_types: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if len(self._chunks) == 0:
            return []
        vector = np.array([embedding], dtype="float32")
        faiss.normalize_L2(vector)
        k = min(top_k * 3, len(self._chunks))
        scores, indices = self._index.search(vector, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if chunk_types and chunk["chunk_type"] not in chunk_types:
                continue
            results.append({
                "content": chunk["content"],
                "filename": chunk["filename"],
                "page": chunk["page"],
                "chunk_type": chunk["chunk_type"],
                "chunk_id": chunk["chunk_id"],
                "relevance_score": round(float(score), 4),
                "snippet": chunk.get("content_snippet", chunk["content"][:200]),
            })
            if len(results) >= top_k:
                break
        return results

    # ── Metadata queries ──────────────────────────────────────────────────────

    def document_exists(self, filename: str) -> bool:
        return any(c["filename"] == filename for c in self._chunks)

    def list_documents(self) -> List[Dict[str, Any]]:
        doc_stats: Dict[str, Dict] = {}
        for c in self._chunks:
            fn = c["filename"]
            if fn not in doc_stats:
                doc_stats[fn] = {
                    "filename": fn,
                    "text_chunks": 0,
                    "table_chunks": 0,
                    "image_chunks": 0,
                    "total_chunks": 0,
                    "ingested_at": c.get("ingested_at", "unknown"),
                }
            ct = c.get("chunk_type", "text")
            doc_stats[fn][f"{ct}_chunks"] += 1
            doc_stats[fn]["total_chunks"] += 1
        return list(doc_stats.values())

    def get_stats(self) -> Dict[str, int]:
        total = len(self._chunks)
        docs = len({c["filename"] for c in self._chunks}) if total else 0
        return {"total_chunks": total, "document_count": docs}