"""LangGraph supervisor workflow tests (scripted LLM)."""

from __future__ import annotations

import time

from agents.base import AgentContext
from agents.supervisor import END, decide_next
from rag.retriever import Retriever
from services.llm_service import LLMService
from tests.conftest import ScriptedLLM
from workflows.graph import run_research_graph
from workflows.state import initial_state


class RecordingReporter:
    def __init__(self):
        self.events: list[tuple[str, str]] = []

    def agent_started(self, agent, iteration):
        return agent

    def agent_finished(self, handle, status, summary, elapsed):
        self.events.append((handle, status))

    def state_updated(self, key, value):
        pass


def _run(settings, store, llm, *, max_iterations=2, deadline_in=300, **state_overrides):
    ctx = AgentContext(
        settings=settings,
        llm=LLMService(settings, model=llm),
        retriever=Retriever(store) if store is not None else None,
        available_documents=[{"id": 1, "filename": "solar.txt"}, {"id": 2, "filename": "wind.md"}],
    )
    now = time.time()
    state = initial_state(
        session_id=1, question="How efficient and affordable are solar panels?",
        max_iterations=max_iterations, started_at=now, deadline=now + deadline_in,
    )
    state.update(state_overrides)
    reporter = RecordingReporter()
    final = run_research_graph(ctx, state, reporter)
    return final, reporter


def _workers(reporter):
    return [agent for agent, _ in reporter.events if agent != "supervisor"]


def test_full_workflow_completes(indexed_store, app_env):
    llm = ScriptedLLM()
    final, reporter = _run(app_env, indexed_store, llm)
    assert final["final_status"] == "completed"
    assert _workers(reporter) == ["planner", "retrieval", "analysis", "verification", "report"]
    report = final["report"]
    assert report["references"]
    known = {e["evidence_id"] for e in final["evidence"]}
    assert {r["evidence_id"] for r in report["references"]} <= known
    assert final["agent_status"]["verification"] == "completed"


def test_insufficient_evidence_loop_is_bounded(indexed_store, app_env):
    llm = ScriptedLLM(sufficient=False)
    final, reporter = _run(app_env, indexed_store, llm, max_iterations=2)
    assert final["final_status"] == "completed"
    assert final["iteration"] == 1  # exactly one additional round (limit 2)
    assert _workers(reporter).count("retrieval") == 2
    assert "Information gap" in final["report"]["markdown"]


def test_web_agent_skipped_when_unconfigured(indexed_store, app_env):
    final, reporter = _run(app_env, indexed_store, ScriptedLLM(), web_enabled=True)
    assert ("web_research", "skipped") in reporter.events
    assert final["web_evidence"] == []
    assert final["final_status"] == "completed"


def test_planner_failure_uses_labelled_fallback(indexed_store, app_env):
    final, _ = _run(app_env, indexed_store, ScriptedLLM(fail_agents={"planner"}))
    assert final["plan"]["source"].startswith("fallback")
    assert final["agent_status"]["planner"] == "failed"
    assert final["final_status"] == "completed"


def test_verification_failure_is_reported_as_limitation(indexed_store, app_env):
    final, _ = _run(app_env, indexed_store, ScriptedLLM(fail_agents={"verification"}))
    assert final["agent_status"]["verification"] == "failed"
    assert "The fact-checking step could not be completed" in final["report"]["markdown"]


def test_missing_llm_configuration_stops_workflow(indexed_store, app_env):
    ctx = AgentContext(settings=app_env, llm=LLMService(app_env), retriever=Retriever(indexed_store))
    now = time.time()
    state = initial_state(session_id=1, question="Question about solar?", started_at=now, deadline=now + 60)
    final = run_research_graph(ctx, state)
    assert final["final_status"] == "failed"
    assert "API key" in final["error"]
    assert not final["report"]


def test_no_documents_produces_honest_report(app_env):
    from rag.pipeline import resolve_store

    llm = ScriptedLLM()
    final, reporter = _run(app_env, resolve_store(app_env), llm)
    assert ("retrieval", "skipped") in reporter.events
    assert final["final_status"] == "completed"
    assert "No relevant evidence" in final["report"]["markdown"]
    assert "analysis" not in llm.calls


def test_supervisor_respects_deadline():
    now = time.time()
    state = initial_state(session_id=1, question="q?????", started_at=now - 100, deadline=now - 1)
    nxt, reason, extra = decide_next(state)
    assert nxt == END and extra["final_status"] == "timeout"
