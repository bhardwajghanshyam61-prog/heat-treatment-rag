"""
Text embedding model wrapper.

Selected model: **sentence-transformers/all-MiniLM-L6-v2**

Rationale:
  - Runs entirely locally — no API key required for embeddings
  - 384-dimensional embeddings: fast, memory-efficient
  - Strong semantic similarity performance for technical English text
  - Sentence-Transformers library integrates directly with FAISS/Chroma

For production scale, swap to a hosted model (OpenAI text-embedding-3-small,
Cohere embed-v3, or IBM Granite embeddings) by changing MODEL_NAME below.
"""

from __future__ import annotations

import logging
import os
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class Embedder:
    """
    Wraps a SentenceTransformer model and exposes batch embedding.

    The model is loaded lazily on first use to keep startup time short.
    """

    def __init__(self) -> None:
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(MODEL_NAME)
                logger.info("Embedding model loaded: %s", MODEL_NAME)
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required. "
                    "Run: pip install sentence-transformers"
                ) from exc

    # ── Public API ────────────────────────────────────────────────────────────

    def embed(self, text: str) -> List[float]:
        """Embed a single string. Returns a flat list of floats."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of strings in one forward pass.

        Parameters
        ----------
        texts : list[str]  Input strings.

        Returns
        -------
        list[list[float]]  One embedding vector per input.
        """
        self._load()
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,  # cosine similarity = dot product after normalisation
        )
        return vectors.tolist()

    @property
    def dimension(self) -> int:
        """Embedding dimensionality (needed to initialise the vector store)."""
        self._load()
        return self._model.get_sentence_embedding_dimension()