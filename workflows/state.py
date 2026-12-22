"""Typed shared state for the LangGraph research workflow."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

ResearchMode = Literal["standard", "deep", "comparison"]

AGENT_NAMES = ("supervisor", "planner", "retrieval", "web_research", "analysis", "verification", "report")


class ResearchState(TypedDict, total=False):
    """Shared workflow state. Agents return partial updates that overwrite keys."""

    # Inputs
    session_id: int
    question: str
    mode: ResearchMode
    document_ids: list[int]
    web_enabled: bool

    # Planning
    plan: dict[str, Any]
    subquestions: list[str]
    search_queries: list[str]
    pending_queries: list[str]  # queries for the next retrieval round
    executed_queries: list[str]

    # Evidence
    evidence: list[dict[str, Any]]  # uploaded-document evidence (D1, D2, ...)
    web_evidence: list[dict[str, Any]]  # external evidence (W1, W2, ...)
    web_status: str

    # Results
    analysis: dict[str, Any]
    verification: dict[str, Any]
    report: dict[str, Any]

    # Control
    agent_status: dict[str, str]  # agent -> last status
    agent_errors: dict[str, str]
    completed_steps: list[str]  # "agent:iteration"
    iteration: int
    max_iterations: int
    started_at: float
    deadline: float
    next_agent: str
    supervisor_log: list[str]
    final_status: str  # completed | failed | timeout
    error: str
    fatal_error: str  # set when the workflow cannot continue (e.g. LLM not configured)


def initial_state(
    *,
    session_id: int,
    question: str,
    mode: ResearchMode = "standard",
    document_ids: list[int] | None = None,
    web_enabled: bool = False,
    max_iterations: int = 2,
    started_at: float,
    deadline: float,
) -> ResearchState:
    return ResearchState(
        session_id=session_id,
        question=question,
        mode=mode,
        document_ids=list(document_ids or []),
        web_enabled=web_enabled,
        plan={},
        subquestions=[],
        search_queries=[],
        pending_queries=[],
        executed_queries=[],
        evidence=[],
        web_evidence=[],
        web_status="not_run",
        analysis={},
        verification={},
        report={},
        agent_status={},
        agent_errors={},
        completed_steps=[],
        iteration=0,
        max_iterations=max_iterations,
        started_at=started_at,
        deadline=deadline,
        next_agent="",
        supervisor_log=[],
        final_status="",
        error="",
        fatal_error="",
    )


def all_evidence(state: ResearchState) -> list[dict[str, Any]]:
    return list(state.get("evidence") or []) + list(state.get("web_evidence") or [])
