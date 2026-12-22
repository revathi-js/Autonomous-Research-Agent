"""Research session endpoints, including a Server-Sent Events progress stream."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.database.database import get_db, session_scope
from backend.database.models import AgentExecution, Report, ResearchSession
from backend.schemas.report import ReportOut
from backend.schemas.research import (
    AgentExecutionOut,
    ResearchSessionOut,
    ResearchSessionSummary,
    ResearchStartRequest,
    ResearchStatusOut,
)
from services import research_service
from services.llm_service import check_llm_configuration

router = APIRouter(prefix="/api/research", tags=["research"])

TERMINAL = {"completed", "failed", "timeout"}
WORKER_AGENTS = {"planner", "retrieval", "web_research", "analysis", "verification", "report"}


def _get_or_404(db: Session, session_id: int) -> ResearchSession:
    session = db.get(ResearchSession, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Research session {session_id} not found")
    return session


def _latest_report_id(db: Session, session_id: int) -> int | None:
    report = db.query(Report.id).filter_by(session_id=session_id).order_by(Report.id.desc()).first()
    return report[0] if report else None


def _progress(session: ResearchSession, executions: list[AgentExecution]) -> float:
    if session.status in TERMINAL:
        return 1.0
    finished = {e.agent_name for e in executions if e.agent_name in WORKER_AGENTS and e.execution_status != "running"}
    expected = 6 if (session.options or {}).get("web_enabled") else 5
    return round(min(len(finished) / expected, 0.95), 2)


@router.post("/start", response_model=ResearchSessionSummary, status_code=status.HTTP_202_ACCEPTED)
def start_research(payload: ResearchStartRequest, db: Session = Depends(get_db)) -> ResearchSessionSummary:
    """Create a research session and run the multi-agent workflow in the background."""
    if research_service._context_factory is None:
        ok, message = check_llm_configuration(get_settings())
        if not ok:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=message)
    try:
        session = research_service.create_session(
            db,
            question=payload.question,
            mode=payload.mode,
            document_ids=payload.document_ids,
            web_enabled=payload.web_enabled,
        )
    except research_service.ResearchValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    research_service.submit_session(session.id)
    return ResearchSessionSummary.model_validate(session)


@router.get("", response_model=list[ResearchSessionSummary])
def list_sessions(
    session_type: str | None = Query(default="research", alias="type"),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[ResearchSessionSummary]:
    query = db.query(ResearchSession)
    if session_type and session_type != "all":
        query = query.filter(ResearchSession.session_type == session_type)
    rows = query.order_by(ResearchSession.created_at.desc()).limit(limit).all()
    return [ResearchSessionSummary.model_validate(r) for r in rows]


@router.get("/{session_id}", response_model=ResearchSessionOut)
def get_session(session_id: int, db: Session = Depends(get_db)) -> ResearchSessionOut:
    session = _get_or_404(db, session_id)
    out = ResearchSessionOut.model_validate(session)
    out.report_id = _latest_report_id(db, session_id)
    out.executions = [AgentExecutionOut.model_validate(e) for e in session.executions]
    return out


@router.get("/{session_id}/status", response_model=ResearchStatusOut)
def get_status(session_id: int, db: Session = Depends(get_db)) -> ResearchStatusOut:
    session = _get_or_404(db, session_id)
    executions = list(session.executions)
    return ResearchStatusOut(
        session_id=session.id,
        status=session.status,
        iterations=session.iterations,
        error_message=session.error_message,
        report_id=_latest_report_id(db, session_id),
        executions=[AgentExecutionOut.model_validate(e) for e in executions],
        progress=_progress(session, executions),
    )


@router.get("/{session_id}/report", response_model=ReportOut)
def get_session_report(session_id: int, db: Session = Depends(get_db)) -> ReportOut:
    session = _get_or_404(db, session_id)
    report = db.query(Report).filter_by(session_id=session_id).order_by(Report.id.desc()).first()
    if report is None:
        detail = "Report not available yet." if session.status not in TERMINAL else "This session produced no report."
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)
    out = ReportOut.model_validate(report)
    out.research_question = session.research_question
    out.reference_count = len(report.references or [])
    return out


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: int, db: Session = Depends(get_db)) -> Response:
    session = _get_or_404(db, session_id)
    if session.status in {"pending", "running"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Session is still running.")
    db.delete(session)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _snapshot(session_id: int) -> dict[str, Any] | None:
    with session_scope() as db:
        session = db.get(ResearchSession, session_id)
        if session is None:
            return None
        executions = list(session.executions)
        return {
            "status": session.status,
            "error_message": session.error_message,
            "progress": _progress(session, executions),
            "report_id": _latest_report_id(db, session_id),
            "executions": [AgentExecutionOut.model_validate(e).model_dump(mode="json") for e in executions],
        }


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.get("/{session_id}/events")
async def stream_events(session_id: int, poll_interval: float = Query(default=1.0, ge=0.2, le=10.0)) -> StreamingResponse:
    """Server-Sent Events stream of agent executions until the session finishes."""
    first = await asyncio.to_thread(_snapshot, session_id)
    if first is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Research session {session_id} not found")

    async def generator():
        seen: dict[int, str] = {}
        last_status = None
        deadline = time.monotonic() + get_settings().workflow_timeout_seconds + 120
        snapshot = first
        while True:
            for execution in snapshot["executions"]:
                key = execution["id"]
                if seen.get(key) != execution["execution_status"]:
                    seen[key] = execution["execution_status"]
                    yield _sse("agent", execution)
            if snapshot["status"] != last_status:
                last_status = snapshot["status"]
                yield _sse("status", {k: snapshot[k] for k in ("status", "progress", "error_message", "report_id")})
            if snapshot["status"] in TERMINAL:
                yield _sse("done", {k: snapshot[k] for k in ("status", "error_message", "report_id")})
                return
            if time.monotonic() > deadline:
                yield _sse("done", {"status": "stream_timeout", "error_message": "Progress stream timed out."})
                return
            yield ": keep-alive\n\n"
            await asyncio.sleep(poll_interval)
            snapshot = await asyncio.to_thread(_snapshot, session_id)
            if snapshot is None:
                yield _sse("done", {"status": "deleted"})
                return

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
