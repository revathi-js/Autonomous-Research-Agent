"""Document and search API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_type: str
    file_size: int
    upload_date: datetime
    processing_status: str
    page_count: int | None = None
    chunk_count: int = 0
    embedding_model: str | None = None
    error_message: str | None = None


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    total: int


class UploadResultOut(BaseModel):
    document: DocumentOut
    duplicate: bool = False
    message: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: list[int] | None = None
    rerank: bool = False
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)


class SearchHitOut(BaseModel):
    chunk_id: str
    text: str
    document_id: int | None
    filename: str
    page_number: int | None
    section: str | None
    semantic_score: float | None
    keyword_score: float | None
    rerank_score: float | None
    fused_score: float | None
    retrieval_method: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    reranked: bool
    latency_ms: float
    candidates: int
    hits: list[SearchHitOut]
