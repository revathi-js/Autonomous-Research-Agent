"""LangGraph workflow: a supervisor node routes to specialised agent nodes.

    START → supervisor ─┬─> planner ──────┐
                        ├─> retrieval ────┤
                        ├─> web_research ─┤  (every agent returns to the supervisor)
                        ├─> analysis ─────┤
                        ├─> verification ─┤
                        ├─> report ───────┘
                        └─> END

Execution is bounded by ``max_iterations``, a wall-clock deadline, a per-agent
timeout and LangGraph's recursion limit.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any, Protocol

from langgraph.graph import END as LG_END
from langgraph.graph import START, StateGraph

from agents.analysis_agent import AnalysisAgent
from agents.base import AgentContext, AgentResult, AgentSkipped, BaseAgent
from agents.planner_agent import PlannerAgent
from agents.report_agent import ReportAgent
from agents.retrieval_agent import RetrievalAgent
from agents.supervisor import END, decide_next
from agents.verification_agent import VerificationAgent
from agents.web_research_agent import WebResearchAgent
from backend.core.logging_config import get_logger, redact
from services.llm_service import LLMConfigurationError
from utils.helpers import truncate
from workflows.state import ResearchState

logger = get_logger(__name__)

RECURSION_LIMIT = 60


class ProgressReporter(Protocol):
    """Receives live progress events (persisted to the DB by the research service)."""

    def agent_started(self, agent: str, iteration: int) -> Any: ...

    def agent_finished(self, handle: Any, status: str, summary: str, elapsed: float) -> None: ...

    def state_updated(self, key: str, value: Any) -> None: ...


class NullReporter:
    def agent_started(self, agent: str, iteration: int) -> Any:
        return None

    def agent_finished(self, handle: Any, status: str, summary: str, elapsed: float) -> None:
        return None

    def state_updated(self, key: str, value: Any) -> None:
        return None


def _run_with_timeout(agent: BaseAgent, state: ResearchState, timeout: float) -> AgentResult:
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"agent-{agent.name}")
    future = executor.submit(agent.run, state)
    try:
        return future.result(timeout=max(1.0, timeout))
    finally:
        # Do not wait for a timed-out agent; its result will be ignored.
        executor.shutdown(wait=False, cancel_futures=True)


def _agent_node(agent: BaseAgent, context: AgentContext, reporter: ProgressReporter):
    def node(state: ResearchState) -> dict[str, Any]:
        iteration = state.get("iteration", 0)
        handle = reporter.agent_started(agent.name, iteration)
        start = time.perf_counter()
        update: dict[str, Any] = {}
        errors = dict(state.get("agent_errors") or {})
        remaining = state.get("deadline", time.time() + 3600) - time.time()
        timeout = min(context.settings.agent_timeout_seconds, max(remaining, 5.0))
        try:
            result = _run_with_timeout(agent, state, timeout)
            update, status, summary = result.update, result.status, result.summary
            errors.pop(agent.name, None)
        except AgentSkipped as exc:
            status, summary = "skipped", str(exc)
        except FuturesTimeout:
            status, summary = "failed", f"Timed out after {timeout:.0f}s."
            errors[agent.name] = summary
        except LLMConfigurationError as exc:
            status, summary = "failed", str(exc)
            errors[agent.name] = summary
            update["fatal_error"] = str(exc)
        except Exception as exc:  # noqa: BLE001 - any agent failure is recorded, not raised
            summary = redact(f"{type(exc).__name__}: {exc}")
            status = "failed"
            errors[agent.name] = truncate(summary, 500)
            logger.exception("Agent '%s' failed", agent.name)
        elapsed = time.perf_counter() - start
        reporter.agent_finished(handle, status, truncate(summary, 1000), elapsed)
        for key in ("plan", "report", "analysis", "verification"):
            if key in update:
                reporter.state_updated(key, update[key])
        update.update(
            agent_status={**(state.get("agent_status") or {}), agent.name: status},
            agent_errors=errors,
            completed_steps=list(update.get("completed_steps") or state.get("completed_steps") or [])
            + [f"{agent.name}:{iteration}"],
        )
        return update

    return node


def _supervisor_node(reporter: ProgressReporter):
    def node(state: ResearchState) -> dict[str, Any]:
        handle = reporter.agent_started("supervisor", state.get("iteration", 0))
        start = time.perf_counter()
        next_agent, reason, extra = decide_next(state)
        label = "finish" if next_agent == END else next_agent
        reporter.agent_finished(handle, "completed", f"→ {label}: {reason}", time.perf_counter() - start)
        if "plan" in extra:
            reporter.state_updated("plan", extra["plan"])
        log = list(state.get("supervisor_log") or []) + [f"[iteration {state.get('iteration', 0) + 1}] {label}: {reason}"]
        return {**extra, "next_agent": next_agent, "supervisor_log": log}

    return node


def build_agents(context: AgentContext) -> list[BaseAgent]:
    return [
        PlannerAgent(context),
        RetrievalAgent(context),
        WebResearchAgent(context),
        AnalysisAgent(context),
        VerificationAgent(context),
        ReportAgent(context),
    ]


def build_research_graph(context: AgentContext, reporter: ProgressReporter | None = None):
    """Compile the multi-agent research graph."""
    reporter = reporter or NullReporter()
    graph = StateGraph(ResearchState)
    graph.add_node("supervisor", _supervisor_node(reporter))
    agents = build_agents(context)
    for agent in agents:
        graph.add_node(agent.name, _agent_node(agent, context, reporter))
        graph.add_edge(agent.name, "supervisor")
    graph.add_edge(START, "supervisor")
    routes = {agent.name: agent.name for agent in agents}
    routes[END] = LG_END
    graph.add_conditional_edges("supervisor", lambda s: s.get("next_agent") or END, routes)
    return graph.compile()


def run_research_graph(
    context: AgentContext, state: ResearchState, reporter: ProgressReporter | None = None
) -> ResearchState:
    """Run the workflow to completion and return the final state."""
    app = build_research_graph(context, reporter)
    final = app.invoke(state, config={"recursion_limit": RECURSION_LIMIT})
    if not final.get("final_status"):
        final["final_status"] = "completed" if final.get("report") else "failed"
    return final  # type: ignore[return-value]
