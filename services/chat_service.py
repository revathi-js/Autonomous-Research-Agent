"""Conversational RAG with session memory and continuation of research sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.database.models import Conversation, Report, ResearchSession
from rag.pipeline import RAGPipeline
from services.llm_service import LLMConfigurationError, LLMService, check_llm_configuration

# Test hook: inject a custom pipeline factory (e.g. scripted LLM).
_pipeline_factory = None


def set_pipeline_factory(factory) -> None:
    global _pipeline_factory
    _pipeline_factory = factory


class ChatSessionNotFound(LookupError):
    pass


@dataclass
class ChatResponse:
    session_id: int
    answer: str
    standalone_query: str
    sources: list[dict[str, Any]]
    invalid_citations: list[str]
    insufficient_evidence: bool


def _pipeline() -> RAGPipeline:
    if _pipeline_factory is not None:
        return _pipeline_factory()
    settings = get_settings()
    ok, message = check_llm_configuration(settings)
    if not ok:
        raise LLMConfigurationError(message)
    return RAGPipeline(settings, LLMService(settings))


def chat(
    db: Session, *, message: str, session_id: int | None = None, document_ids: list[int] | None = None
) -> ChatResponse:
    pipeline = _pipeline()  # fail fast before writing anything if the LLM is not configured

    if session_id is None:
        session = ResearchSession(
            research_question=message[:500], session_type="chat", mode="chat", status="active",
            options={"document_ids": document_ids or []},
        )
        db.add(session)
        db.commit()
        db.refresh(session)
    else:
        session = db.get(ResearchSession, session_id)
        if session is None:
            raise ChatSessionNotFound(f"Session {session_id} not found")

    scope = document_ids if document_ids is not None else (session.options or {}).get("document_ids") or None
    history = [
        {"role": m.role, "message": m.message}
        for m in db.query(Conversation).filter_by(session_id=session.id).order_by(Conversation.id).all()
    ]

    # Continuing a research session: give the model the prior report summary as (non-evidence) context.
    extra_context = None
    if session.session_type == "research":
        report = db.query(Report).filter_by(session_id=session.id).order_by(Report.id.desc()).first()
        if report is not None:
            extra_context = report.report_content[:4000]

    result = pipeline.answer(message, history=history, document_ids=scope, extra_context=extra_context)

    db.add(Conversation(session_id=session.id, role="user", message=message))
    db.add(Conversation(session_id=session.id, role="assistant", message=result.answer, sources=result.references))
    db.commit()
    return ChatResponse(
        session_id=session.id,
        answer=result.answer,
        standalone_query=result.standalone_query,
        sources=result.references,
        invalid_citations=result.invalid_citations,
        insufficient_evidence=result.insufficient_evidence,
    )
