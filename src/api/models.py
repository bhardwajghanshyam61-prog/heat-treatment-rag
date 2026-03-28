"""
Pydantic request/response models for all FastAPI endpoints.
Strict typing ensures automatic schema validation and clean Swagger docs.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


# ── Shared enums ─────────────────────────────────────────────────────────────

class ChunkType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"


# ── /health ──────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = Field(..., example="ok")
    model_ready: bool = Field(..., description="LLM + embedding model loaded")
    indexed_documents: int = Field(..., description="Number of unique PDFs ingested")
    total_chunks: int = Field(..., description="Total vector chunks in the index")
    uptime_seconds: float = Field(..., description="Server uptime in seconds")


# ── /ingest ───────────────────────────────────────────────────────────────────

class IngestionSummary(BaseModel):
    filename: str
    text_chunks: int
    table_chunks: int
    image_chunks: int
    total_chunks: int
    processing_time_seconds: float
    status: str = Field(..., example="success")


# ── /query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=5,
        example="What are the vibration thresholds for the fan motor at 950°C?",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve before generation",
    )
    chunk_types: Optional[List[ChunkType]] = Field(
        default=None,
        description="Filter retrieval to specific chunk types. Null = all types.",
    )


class SourceReference(BaseModel):
    filename: str
    page: int
    chunk_type: ChunkType
    chunk_id: str
    relevance_score: float = Field(..., description="Cosine similarity score")
    snippet: str = Field(..., description="First 200 chars of retrieved chunk")


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceReference]
    retrieval_time_seconds: float
    generation_time_seconds: float
    total_time_seconds: float


# ── /documents ────────────────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    filename: str
    text_chunks: int
    table_chunks: int
    image_chunks: int
    total_chunks: int
    ingested_at: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total_documents: int


# ── /delete ───────────────────────────────────────────────────────────────────

class DeleteResponse(BaseModel):
    filename: str
    chunks_removed: int
    status: str