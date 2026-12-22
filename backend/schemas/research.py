"""Research session and chat API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ResearchStartRequest(BaseModel):
    question: str = Field(min_length=5, max_length=2000)
    mode: Literal["standard", "deep", "comparison"] = "standard"
    document_ids: list[int] | None = None
    web_enabled: bool = False

    @field_validator("question")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 5:
            raise ValueError("Question must be at least 5 characters")
        return value


class AgentExecutionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    agent_name: str
    execution_status: str
    output_summary: str | None
    execution_time: float | None
    created_at: datetime
    iteration: int


class ResearchSessionSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    research_question: str
    status: str
    mode: str
    session_type: str
    created_at: datetime
    completed_at: datetime | None
    iterations: int
    error_message: str | None = None


class ResearchSessionOut(ResearchSessionSummary):
    research_plan: dict[str, Any] | None = None
    options: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    report_id: int | None = None
    executions: list[AgentExecutionOut] = []


class ResearchStatusOut(BaseModel):
    session_id: int
    status: str
    iterations: int
    error_message: str | None
    report_id: int | None
    executions: list[AgentExecutionOut]
    progress: float  # 0..1 based on agents finished


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: int | None = None
    document_ids: list[int] | None = None


class SourceOut(BaseModel):
    evidence_id: str
    source_type: str | None = None
    label: str
    filename: str | None = None
    document_id: int | None = None
    page_number: int | None = None
    section: str | None = None
    chunk_id: str | None = None
    url: str | None = None
    title: str | None = None
    excerpt: str | None = None
    score: float | None = None


class ChatResponseOut(BaseModel):
    session_id: int
    answer: str
    standalone_query: str
    sources: list[SourceOut]
    invalid_citations: list[str]
    insufficient_evidence: bool


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    message: str
    created_at: datetime
    sources: list[dict[str, Any]] | None = None


class ChatHistoryOut(BaseModel):
    session_id: int
    session_type: str
    title: str
    messages: list[ConversationOut]
