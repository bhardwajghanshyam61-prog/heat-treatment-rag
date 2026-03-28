"""
FastAPI route definitions for the Heat Treatment Furnace RAG system.
Each route is thin — business logic lives in src/ingestion and src/retrieval.
"""

from __future__ import annotations

import time
from typing import List

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from src.api.models import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    IngestionSummary,
    QueryRequest,
    QueryResponse,
    SourceReference,
)
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.vector_store import VectorStore
from src.retrieval.rag_chain import RAGChain

router = APIRouter()

# Singletons — initialised once at import time (lazy-init pattern)
_vector_store: VectorStore | None = None
_ingestion_pipeline: IngestionPipeline | None = None
_rag_chain: RAGChain | None = None


def _get_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


def _get_pipeline() -> IngestionPipeline:
    global _ingestion_pipeline
    if _ingestion_pipeline is None:
        _ingestion_pipeline = IngestionPipeline(_get_store())
    return _ingestion_pipeline


def _get_rag() -> RAGChain:
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain(_get_store())
    return _rag_chain


# ── GET /health ───────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
    tags=["Operations"],
)
async def health_check(request: Request) -> HealthResponse:
    """
    Returns system status, model readiness, index statistics, and uptime.
    Use this endpoint to verify the system is ready before ingesting documents.
    """
    store = _get_store()
    uptime = time.time() - request.app.state.start_time
    stats = store.get_stats()
    return HealthResponse(
        status="ok",
        model_ready=True,
        indexed_documents=stats["document_count"],
        total_chunks=stats["total_chunks"],
        uptime_seconds=round(uptime, 2),
    )


# ── POST /ingest ──────────────────────────────────────────────────────────────

@router.post(
    "/ingest",
    response_model=IngestionSummary,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a multimodal PDF",
    tags=["Ingestion"],
)
async def ingest_document(file: UploadFile = File(...)) -> IngestionSummary:
    """
    Upload a PDF document for ingestion.

    The pipeline will:
    1. Extract text paragraphs, tables, and embedded images.
    2. Summarise images via a Vision Language Model (VLM).
    3. Embed all chunks and add them to the ChromaDB vector index.

    Returns a summary with chunk counts per modality and processing time.
    Duplicate filenames are rejected — delete first via DELETE /documents/{filename}.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted. Please upload a .pdf document.",
        )

    pdf_bytes = await file.read()
    if len(pdf_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    pipeline = _get_pipeline()
    try:
        result = pipeline.ingest(pdf_bytes=pdf_bytes, filename=file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        )

    return IngestionSummary(**result)


# ── POST /query ───────────────────────────────────────────────────────────────

@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the RAG system",
    tags=["Retrieval"],
)
async def query_rag(request: QueryRequest) -> QueryResponse:
    """
    Ask a natural-language question about your ingested documents.

    The system will:
    1. Embed the question and retrieve the top-k relevant chunks.
    2. Optionally filter by chunk type (text / table / image).
    3. Feed retrieved context into the LLM with a domain-specific prompt.
    4. Return the generated answer with source references.

    **Example questions for heat treatment domain:**
    - *What vibration alarm thresholds apply to the quench fan motor?*
    - *Which gear type showed the highest case hardness in the test table?*
    - *Describe the FFT spectrum anomaly shown in the diagnostic chart.*
    """
    store = _get_store()
    if store.get_stats()["total_chunks"] == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No documents indexed yet. Please POST a PDF to /ingest first.",
        )

    rag = _get_rag()
    try:
        result = rag.query(
            question=request.question,
            top_k=request.top_k,
            chunk_types=[ct.value for ct in request.chunk_types]
            if request.chunk_types
            else None,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {exc}",
        )

    sources = [SourceReference(**s) for s in result["sources"]]
    return QueryResponse(
        question=request.question,
        answer=result["answer"],
        sources=sources,
        retrieval_time_seconds=result["retrieval_time"],
        generation_time_seconds=result["generation_time"],
        total_time_seconds=result["total_time"],
    )


# ── GET /documents ────────────────────────────────────────────────────────────

@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List all indexed documents",
    tags=["Operations"],
)
async def list_documents() -> DocumentListResponse:
    """Returns metadata for every PDF currently in the vector index."""
    store = _get_store()
    docs = store.list_documents()
    return DocumentListResponse(documents=[DocumentInfo(**d) for d in docs], total_documents=len(docs))


# ── DELETE /documents/{filename} ─────────────────────────────────────────────

@router.delete(
    "/documents/{filename}",
    response_model=DeleteResponse,
    summary="Remove a document from the index",
    tags=["Operations"],
)
async def delete_document(filename: str) -> DeleteResponse:
    """
    Deletes all chunks belonging to *filename* from the vector index.
    The filename must match the original upload name exactly.
    """
    store = _get_store()
    try:
        removed = store.delete_document(filename)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{filename}' not found in the index.",
        )
    return DeleteResponse(filename=filename, chunks_removed=removed, status="deleted")