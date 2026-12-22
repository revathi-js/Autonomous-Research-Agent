"""Report and settings API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ReportSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    report_title: str
    created_at: datetime
    research_question: str | None = None
    reference_count: int = 0


class ReportOut(ReportSummaryOut):
    report_content: str
    references: list[dict[str, Any]] | None = None
    evaluation: dict[str, Any] | None = None


class SettingsOut(BaseModel):
    llm_provider: str
    llm_model: str
    llm_temperature: float
    openai_base_url: str | None
    ollama_base_url: str
    embedding_model: str
    reranker_model: str
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int
    similarity_threshold: float
    enable_hybrid_search: bool
    enable_reranking: bool
    web_search_enabled: bool
    web_search_provider: str
    web_max_results: int
    max_workflow_iterations: int
    max_upload_mb: int
    # Secrets are never returned — only whether they are configured.
    openai_api_key_set: bool
    tavily_api_key_set: bool
    brave_api_key_set: bool
    llm_ready: bool
    llm_status: str
    web_ready: bool
    web_status: str


class SettingsUpdate(BaseModel):
    llm_provider: Literal["openai", "openai_compatible", "ollama"] | None = None
    llm_model: str | None = Field(default=None, min_length=1, max_length=200)
    llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    openai_base_url: str | None = None
    ollama_base_url: str | None = None
    embedding_model: str | None = Field(default=None, min_length=1, max_length=300)
    reranker_model: str | None = Field(default=None, min_length=1, max_length=300)
    chunk_size: int | None = Field(default=None, ge=200, le=8000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=2000)
    retrieval_top_k: int | None = Field(default=None, ge=1, le=50)
    similarity_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    enable_hybrid_search: bool | None = None
    enable_reranking: bool | None = None
    web_search_enabled: bool | None = None
    web_search_provider: Literal["none", "tavily", "brave"] | None = None
    web_max_results: int | None = Field(default=None, ge=1, le=20)
    max_workflow_iterations: int | None = Field(default=None, ge=1, le=5)
    # Secrets (stored in backend memory only; empty string clears)
    openai_api_key: str | None = None
    tavily_api_key: str | None = None
    brave_api_key: str | None = None
