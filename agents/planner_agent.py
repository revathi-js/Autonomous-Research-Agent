"""Agent 1 — Research Planner: objective, sub-questions, search queries, steps."""

from __future__ import annotations

from typing import Any

from agents.base import AgentResult, BaseAgent
from utils.helpers import as_str_list, truncate
from workflows.state import ResearchState

PLANNER_SYSTEM = """You are the Research Planner Agent in a multi-agent research system.
Analyse the user's research question and produce a structured research plan.

Return JSON with exactly these keys:
{
  "objective": "one-sentence research objective",
  "research_type": "e.g. factual | comparative | exploratory | analytical",
  "subquestions": ["focused sub-question", ...],
  "search_queries": ["keyword-rich retrieval query", ...],
  "needs_document_retrieval": true,
  "needs_web_research": false,
  "steps": [{"step": 1, "agent": "retrieval|web_research|analysis|verification|report", "description": "..."}],
  "assumptions": ["any interpretation you made of a vague question"]
}
Guidelines:
- Break complex questions into 2-6 specific, answerable sub-questions (up to 8 in deep mode).
- search_queries are query rewrites/expansions for semantic + keyword search (synonyms, key terms).
- Set needs_web_research to true only if web research is available AND the question needs
  information unlikely to be in the uploaded documents (e.g. recent events)."""


class PlannerAgent(BaseAgent):
    name = "planner"
    description = "Breaks the question into sub-questions and a research plan."

    def run(self, state: ResearchState) -> AgentResult:
        question = state["question"]
        mode = state.get("mode", "standard")
        web_available = bool(state.get("web_enabled"))
        docs = self.ctx.available_documents
        doc_list = ", ".join(truncate(d["filename"], 60) for d in docs[:30]) or "(none uploaded)"
        user = (
            f"Research question: {question}\n"
            f"Research mode: {mode}\n"
            f"Web research available: {'yes' if web_available else 'no'}\n"
            f"Documents in scope: {doc_list}"
        )
        if mode == "comparison":
            user += "\nThe user wants findings compared across the documents in scope."
        data = self.ctx.llm.complete_json(PLANNER_SYSTEM, user, agent=self.name)
        plan = normalise_plan(data, question, mode, web_available)
        summary = (
            f"Objective: {truncate(plan['objective'], 160)} | {len(plan['subquestions'])} sub-questions, "
            f"{len(plan['search_queries'])} search queries"
            + (" | web research requested" if plan["needs_web_research"] else "")
        )
        queries = _dedupe(plan["subquestions"] + plan["search_queries"])
        return AgentResult(
            update={
                "plan": plan,
                "subquestions": plan["subquestions"],
                "search_queries": plan["search_queries"],
                "pending_queries": queries,
            },
            summary=summary,
        )


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result = []
    for item in items:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            result.append(item.strip())
    return result


def normalise_plan(data: dict[str, Any], question: str, mode: str, web_available: bool) -> dict[str, Any]:
    """Validate/clean the LLM plan so downstream agents get predictable input."""
    max_sub = 8 if mode == "deep" else 6
    max_queries = 12 if mode == "deep" else 8
    subquestions = _dedupe(as_str_list(data.get("subquestions")))[:max_sub] or [question]
    queries = _dedupe([question] + as_str_list(data.get("search_queries")))[:max_queries]
    steps = []
    for i, step in enumerate(data.get("steps") or [], start=1):
        if isinstance(step, dict) and step.get("description"):
            steps.append({"step": i, "agent": str(step.get("agent", "")), "description": str(step["description"])})
    return {
        "objective": str(data.get("objective") or question).strip(),
        "research_type": str(data.get("research_type") or "exploratory"),
        "subquestions": subquestions,
        "search_queries": queries,
        "needs_document_retrieval": bool(data.get("needs_document_retrieval", True)),
        "needs_web_research": bool(data.get("needs_web_research", False)) and web_available,
        "steps": steps,
        "assumptions": as_str_list(data.get("assumptions"), limit=5),
        "source": "llm",
    }


def fallback_plan(question: str, reason: str) -> dict[str, Any]:
    """Deterministic plan used when the planner fails — clearly labelled as such."""
    return {
        "objective": question,
        "research_type": "unknown",
        "subquestions": [question],
        "search_queries": [question],
        "needs_document_retrieval": True,
        "needs_web_research": False,
        "steps": [],
        "assumptions": [],
        "source": f"fallback (planner failed: {truncate(reason, 200)})",
    }
