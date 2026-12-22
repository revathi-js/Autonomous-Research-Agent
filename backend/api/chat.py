"""Conversational RAG endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.database.models import Conversation, ResearchSession
from backend.schemas.research import ChatHistoryOut, ChatRequest, ChatResponseOut, ConversationOut, SourceOut
from services import chat_service
from services.llm_service import LLMConfigurationError, LLMProviderError

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("", response_model=ChatResponseOut)
def send_message(payload: ChatRequest, db: Session = Depends(get_db)) -> ChatResponseOut:
    """Ask a (follow-up) question. Omit ``session_id`` to start a new conversation."""
    try:
        result = chat_service.chat(
            db, message=payload.message.strip(), session_id=payload.session_id, document_ids=payload.document_ids
        )
    except chat_service.ChatSessionNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    return ChatResponseOut(
        session_id=result.session_id,
        answer=result.answer,
        standalone_query=result.standalone_query,
        sources=[SourceOut(**s) for s in result.sources],
        invalid_citations=result.invalid_citations,
        insufficient_evidence=result.insufficient_evidence,
    )


@router.get("/sessions")
def list_chat_sessions(db: Session = Depends(get_db)) -> list[dict]:
    """Conversations plus completed research sessions (which can be continued in chat)."""
    rows = (
        db.query(ResearchSession)
        .filter(
            (ResearchSession.session_type == "chat")
            | ((ResearchSession.session_type == "research") & (ResearchSession.status == "completed"))
        )
        .order_by(ResearchSession.created_at.desc())
        .limit(100)
        .all()
    )
    return [
        {
            "id": r.id,
            "session_type": r.session_type,
            "title": r.research_question[:120],
            "created_at": r.created_at.isoformat(),
            "message_count": len(r.messages),
        }
        for r in rows
    ]


@router.get("/{session_id}/history", response_model=ChatHistoryOut)
def get_history(session_id: int, db: Session = Depends(get_db)) -> ChatHistoryOut:
    session = db.get(ResearchSession, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session {session_id} not found")
    messages = db.query(Conversation).filter_by(session_id=session_id).order_by(Conversation.id).all()
    return ChatHistoryOut(
        session_id=session.id,
        session_type=session.session_type,
        title=session.research_question[:120],
        messages=[ConversationOut.model_validate(m) for m in messages],
    )


@router.delete("/{session_id}/history", status_code=status.HTTP_204_NO_CONTENT)
def clear_history(session_id: int, db: Session = Depends(get_db)) -> Response:
    if db.get(ResearchSession, session_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Session {session_id} not found")
    db.query(Conversation).filter_by(session_id=session_id).delete()
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
