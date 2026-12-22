"""Research session orchestration: persistence, background execution, progress."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable

from sqlalchemy.orm import Session

from agents.base import AgentContext
from backend.core.config import Settings, get_settings
from backend.core.logging_config import get_logger, redact
from backend.database.database import session_scope
from backend.database.models import AgentExecution, Document, Report, ResearchSession
from rag.pipeline import resolve_embedder, resolve_retriever
from services.evaluation_service import evaluate_research
from services.llm_service import LLMService, check_llm_configuration
from services.report_service import save_report_markdown
from services.web_search import WebSearchClient
from utils.helpers import truncate
from workflows.graph import run_research_graph
from workflows.state import ResearchMode, initial_state

logger = get_logger(__name__)

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="research")

# Test hook: build a custom AgentContext (e.g. with a scripted LLM).
_context_factory: Callable[[Settings], AgentContext] | None = None


def set_context_factory(factory: Callable[[Settings], AgentContext] | None) -> None:
    global _context_factory
    _context_factory = factory


class ResearchValidationError(ValueError):
    """Invalid research request (e.g. unknown documents)."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


class DBProgressReporter:
    """Writes agent execution rows so the UI / SSE stream can show live progress."""

    def __init__(self, session_id: int) -> None:
        self.session_id = session_id

    def agent_started(self, agent: str, iteration: int) -> int:
        with session_scope() as db:
            row = AgentExecution(
                session_id=self.session_id, agent_name=agent, execution_status="running", iteration=iteration
            )
            db.add(row)
            db.flush()
            return row.id

    def agent_finished(self, handle: int, status: str, summary: str, elapsed: float) -> None:
        with session_scope() as db:
            row = db.get(AgentExecution, handle)
            if row is not None:
                row.execution_status = status
                row.output_summary = summary
                row.execution_time = round(elapsed, 3)

    def state_updated(self, key: str, value: Any) -> None:
        if key != "plan":
            return
        with session_scope() as db:
            session = db.get(ResearchSession, self.session_id)
            if session is not None:
                session.research_plan = value


def default_context(settings: Settings, document_ids: list[int] | None = None) -> AgentContext:
    with session_scope() as db:
        query = db.query(Document).filter(Document.processing_status == "completed")
        if document_ids:
            query = query.filter(Document.id.in_(document_ids))
        docs = [{"id": d.id, "filename": d.filename} for d in query.all()]
    return AgentContext(
        settings=settings,
        llm=LLMService(settings),
        retriever=resolve_retriever(settings),
        web_client=WebSearchClient(settings),
        available_documents=docs,
    )


def create_session(
    db: Session,
    *,
    question: str,
    mode: ResearchMode = "standard",
    document_ids: list[int] | None = None,
    web_enabled: bool = False,
) -> ResearchSession:
    document_ids = sorted(set(document_ids or []))
    if document_ids:
        found = {
            d.id
            for d in db.query(Document).filter(Document.id.in_(document_ids), Document.processing_status == "completed")
        }
        missing = [d for d in document_ids if d not in found]
        if missing:
            raise ResearchValidationError(f"Documents not found or not processed: {missing}")
    session = ResearchSession(
        research_question=question.strip(),
        status="pending",
        session_type="research",
        mode=mode,
        options={"document_ids": document_ids, "web_enabled": web_enabled},
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def _fail(session_id: int, message: str) -> None:
    with session_scope() as db:
        session = db.get(ResearchSession, session_id)
        if session is not None:
            session.status = "failed"
            session.error_message = message
            session.completed_at = _now()
            db.add(
                AgentExecution(
                    session_id=session_id, agent_name="supervisor", execution_status="failed",
                    output_summary=message, execution_time=0.0,
                )
            )


def run_session(session_id: int) -> None:
    """Execute the research workflow for ``session_id`` (blocking)."""
    settings = get_settings()
    with session_scope() as db:
        session = db.get(ResearchSession, session_id)
        if session is None:
            logger.error("Research session %s not found", session_id)
            return
        question = session.research_question
        mode = session.mode
        options = dict(session.options or {})
        session.status = "running"

    try:
        if _context_factory is not None:
            context = _context_factory(settings)
        else:
            ok, message = check_llm_configuration(settings)
            if not ok:
                _fail(session_id, message)
                return
            context = default_context(settings, options.get("document_ids"))

        max_iterations = settings.max_workflow_iterations
        if mode == "deep":
            max_iterations = min(max_iterations + 1, 5)
        start = time.time()
        state = initial_state(
            session_id=session_id,
            question=question,
            mode=mode,  # type: ignore[arg-type]
            document_ids=options.get("document_ids") or [],
            web_enabled=bool(options.get("web_enabled")),
            max_iterations=max_iterations,
            started_at=start,
            deadline=start + settings.workflow_timeout_seconds,
        )
        final = run_research_graph(context, state, DBProgressReporter(session_id))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Research session %s crashed", session_id)
        _fail(session_id, redact(f"Workflow error: {type(exc).__name__}: {exc}"))
        return

    report = final.get("report") or None
    try:
        embedder = context.retriever.store.embedder if context.retriever else resolve_embedder(settings)
    except Exception:  # noqa: BLE001
        embedder = None
    evaluation = evaluate_research(final, report, settings, embedder)

    with session_scope() as db:
        session = db.get(ResearchSession, session_id)
        if session is None:
            return
        session.status = "completed" if report else ("failed" if final.get("final_status") != "timeout" else "timeout")
        session.completed_at = _now()
        session.iterations = int(final.get("iteration", 0)) + 1
        session.error_message = final.get("error") or final.get("fatal_error") or None
        session.research_plan = final.get("plan") or session.research_plan
        session.result = {
            "evidence": final.get("evidence") or [],
            "web_evidence": final.get("web_evidence") or [],
            "analysis": final.get("analysis") or {},
            "verification": final.get("verification") or {},
            "executed_queries": final.get("executed_queries") or [],
            "supervisor_log": final.get("supervisor_log") or [],
            "agent_status": final.get("agent_status") or {},
            "agent_errors": final.get("agent_errors") or {},
            "evaluation": evaluation,
            "final_status": final.get("final_status"),
        }
        if report:
            row = Report(
                session_id=session_id,
                report_title=truncate(report["title"], 480),
                report_content=report["markdown"],
                references=report["references"],
                evaluation=evaluation,
            )
            db.add(row)
            db.flush()
            try:
                save_report_markdown(settings.reports_dir, row.id, row.report_title, row.report_content)
            except OSError as exc:
                logger.warning("Could not save report file: %s", exc)
    logger.info("Research session %s finished: %s", session_id, final.get("final_status"))


def submit_session(session_id: int) -> None:
    """Run the workflow in a background thread."""
    _executor.submit(run_session, session_id)


def recover_interrupted_sessions() -> int:
    """Mark sessions left running by a previous process as failed."""
    with session_scope() as db:
        stale = db.query(ResearchSession).filter(
            ResearchSession.session_type == "research", ResearchSession.status.in_(["pending", "running"])
        ).all()
        for session in stale:
            session.status = "failed"
            session.error_message = "Interrupted by a server restart."
            session.completed_at = _now()
        return len(stale)
