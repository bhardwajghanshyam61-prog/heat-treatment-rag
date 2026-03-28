"""
Document ingestion pipeline for multimodal PDFs.

Orchestrates:
  1. PDF parsing  → text, table, and image chunks   (via Docling)
  2. Image VLM summarisation                         (via src/models/vision.py)
  3. Embedding + vector store upsert                 (via VectorStore)

The pipeline is intentionally stateless — all state lives in the VectorStore.
"""

from __future__ import annotations

import io
import time
import uuid
from typing import Any, Dict, List

from src.ingestion.parser import PDFParser
from src.models.vision import VisionModel
from src.models.embedder import Embedder
from src.retrieval.vector_store import VectorStore


class IngestionPipeline:
    """
    End-to-end ingestion: parse → summarise images → embed → store.

    Parameters
    ----------
    vector_store : VectorStore
        Shared vector store instance. Injected to allow easy testing.
    """

    def __init__(self, vector_store: VectorStore) -> None:
        self.store = vector_store
        self.parser = PDFParser()
        self.vision = VisionModel()
        self.embedder = Embedder()

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest(self, pdf_bytes: bytes, filename: str) -> Dict[str, Any]:
        """
        Ingest a PDF document into the vector index.

        Parameters
        ----------
        pdf_bytes : bytes
            Raw PDF content.
        filename : str
            Original filename — used as document identifier and metadata field.

        Returns
        -------
        dict
            Ingestion summary suitable for the IngestionSummary Pydantic model.

        Raises
        ------
        ValueError
            If *filename* already exists in the vector store.
        """
        if self.store.document_exists(filename):
            raise ValueError(
                f"'{filename}' is already indexed. "
                "Delete it via DELETE /documents/{filename} before re-ingesting."
            )

        t0 = time.time()

        # ── Step 1: Parse PDF into typed chunks ──────────────────────────────
        raw_chunks = self.parser.parse(pdf_bytes=pdf_bytes, filename=filename)

        text_chunks: List[Dict] = []
        table_chunks: List[Dict] = []
        image_chunks: List[Dict] = []

        for chunk in raw_chunks:
            chunk_type = chunk["chunk_type"]
            if chunk_type == "text":
                text_chunks.append(chunk)
            elif chunk_type == "table":
                table_chunks.append(chunk)
            elif chunk_type == "image":
                image_chunks.append(chunk)

        # ── Step 2: Summarise images via VLM ─────────────────────────────────
        for img_chunk in image_chunks:
            summary = self.vision.summarise(
                image_bytes=img_chunk.pop("image_bytes"),
                context_hint=(
                    "This image is from a heat treatment / carburizing furnace "
                    "technical document. Focus on any vibration data, FFT charts, "
                    "equipment diagrams, or maintenance-related information."
                ),
            )
            img_chunk["content"] = summary

        # ── Step 3: Assign unique IDs and embed ──────────────────────────────
        all_chunks = text_chunks + table_chunks + image_chunks
        for chunk in all_chunks:
            chunk["chunk_id"] = str(uuid.uuid4())

        contents = [c["content"] for c in all_chunks]
        embeddings = self.embedder.embed_batch(contents)

        # ── Step 4: Upsert into vector store ─────────────────────────────────
        self.store.upsert(chunks=all_chunks, embeddings=embeddings)

        elapsed = round(time.time() - t0, 2)

        return {
            "filename": filename,
            "text_chunks": len(text_chunks),
            "table_chunks": len(table_chunks),
            "image_chunks": len(image_chunks),
            "total_chunks": len(all_chunks),
            "processing_time_seconds": elapsed,
            "status": "success",
        }