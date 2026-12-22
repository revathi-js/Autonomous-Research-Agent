"""Agent 7 — Supervisor: decides which agent runs next.

The routing policy is deterministic and auditable (no LLM call): it enforces the
research order, handles failed agents, triggers bounded additional retrieval
when the Analysis Agent reports insufficient evidence, and stops on time or
iteration limits. Every decision is logged and shown in the UI timeline.
"""

from __future__ import annotations

import time
from typing import Any

from agents.planner_agent import fallback_plan
from workflows.state import ResearchState, all_evidence

END = "end"


def _done(state: ResearchState, agent: str, iteration: int | None = None) -> bool:
    steps = state.get("completed_steps") or []
    if iteration is None:
        return any(s.startswith(f"{agent}:") for s in steps)
    return f"{agent}:{iteration}" in steps


def decide_next(state: ResearchState, now: float | None = None) -> tuple[str, str, dict[str, Any]]:
    """Return ``(next_agent, reason, state_updates)``."""
    now = now if now is not None else time.time()
    it = state.get("iteration", 0)
    status = state.get("agent_status") or {}
    extra: dict[str, Any] = {}

    if state.get("fatal_error"):
        return END, f"Stopping: {state['fatal_error']}", {"final_status": "failed", "error": state["fatal_error"]}

    if state.get("report"):
        return END, "Report generated — research complete.", {"final_status": "completed"}

    if now > state.get("deadline", float("inf")):
        if not _done(state, "report") and all_evidence(state):
            return "report", "Time budget exhausted — writing report from evidence gathered so far.", extra
        return END, "Time budget exhausted.", {"final_status": "timeout", "error": "Workflow time limit reached."}

    # 1. Planning
    if not _done(state, "planner"):
        return "planner", "Create the research plan.", extra
    if status.get("planner") != "completed" and not state.get("plan"):
        plan = fallback_plan(state["question"], (state.get("agent_errors") or {}).get("planner", "unknown error"))
        extra.update(
            plan=plan,
            subquestions=plan["subquestions"],
            search_queries=plan["search_queries"],
            pending_queries=[state["question"]],
        )

    # 2. Evidence gathering for the current iteration
    if not _done(state, "retrieval", it):
        return "retrieval", f"Search uploaded documents (iteration {it + 1}).", extra
    if state.get("web_enabled") and not _done(state, "web_research", it):
        return "web_research", f"Search the web (iteration {it + 1}).", extra

    evidence = all_evidence({**state, **extra})  # type: ignore[arg-type]
    if not evidence:
        if not _done(state, "report"):
            return "report", "No evidence found — generating an 'insufficient evidence' report.", extra
        return END, "No evidence and report attempted.", {"final_status": "failed", "error": "No evidence found."}

    # 3. Analysis (skip a re-run if no new evidence arrived this iteration)
    analysis = state.get("analysis") or {}
    if not _done(state, "analysis", it):
        if it > 0 and analysis.get("evidence_count") == len(evidence):
            extra["completed_steps"] = list(state.get("completed_steps") or []) + [f"analysis:{it}"]
            return "verification", "Additional retrieval found no new evidence — proceeding to verification.", extra
        return "analysis", "Analyse the collected evidence.", extra

    # 4. Bounded additional retrieval when evidence is insufficient
    if status.get("analysis") == "completed" and not analysis.get("evidence_sufficient", True):
        executed = {q.lower() for q in state.get("executed_queries") or []}
        follow_ups = [q for q in analysis.get("follow_up_queries") or [] if q.lower() not in executed]
        if follow_ups and it + 1 < state.get("max_iterations", 1):
            extra.update(iteration=it + 1, pending_queries=follow_ups)
            return "retrieval", f"Evidence insufficient — {len(follow_ups)} follow-up queries (iteration {it + 2}).", extra

    # 5. Verification and report
    if not _done(state, "verification"):
        return "verification", "Verify key claims against the evidence.", extra
    if not _done(state, "report"):
        return "report", "Generate the final research report.", extra
    return END, "Report agent finished without a report.", {"final_status": "failed", "error": state.get("error") or "Report generation failed."}
