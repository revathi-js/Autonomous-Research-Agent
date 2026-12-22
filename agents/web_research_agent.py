"""Agent 3 — Web Research: optional external search through a configured provider."""

from __future__ import annotations

from typing import Any

from agents.base import AgentResult, AgentSkipped, BaseAgent
from backend.core.logging_config import get_logger
from services.citation_service import evidence_from_web
from services.web_search import WebSearchClient, WebSearchError, web_search_status
from workflows.state import ResearchState

logger = get_logger(__name__)


class WebResearchAgent(BaseAgent):
    name = "web_research"
    description = "Searches the web via Tavily/Brave when enabled (external sources are labelled W#)."

    def run(self, state: ResearchState) -> AgentResult:
        if not state.get("web_enabled"):
            raise AgentSkipped("Web research is disabled for this session.")
        available, message = web_search_status(self.ctx.settings)
        if not available:
            raise AgentSkipped(f"Web research was requested but is unavailable: {message}")
        client = self.ctx.web_client or WebSearchClient(self.ctx.settings)

        iteration = state.get("iteration", 0)
        plan_queries = list(state.get("search_queries") or [state["question"]])
        follow_ups = list(state.get("executed_queries") or [])[-3:] if iteration > 0 else []
        queries = (follow_ups or plan_queries)[:3]

        existing: list[dict[str, Any]] = list(state.get("web_evidence") or [])
        seen_urls = {e["url"] for e in existing}
        next_index = len(existing) + 1
        new_items: list[dict[str, Any]] = []
        errors: list[str] = []
        for query in queries:
            try:
                results = client.search(query)
            except WebSearchError as exc:
                errors.append(str(exc))
                logger.warning("Web search failed for query: %s", exc)
                continue
            for result in results:
                if result["url"] in seen_urls or not (result.get("content") or "").strip():
                    continue
                seen_urls.add(result["url"])
                new_items.append(evidence_from_web(result, f"W{next_index}", query))
                next_index += 1

        if errors and not new_items and not existing:
            raise WebSearchError("; ".join(errors[:2]))
        summary = f"{client.provider}: {len(queries)} queries, {len(new_items)} new web sources."
        if errors:
            summary += f" ({len(errors)} query error(s))"
        return AgentResult(
            update={"web_evidence": existing + new_items, "web_status": "completed"},
            summary=summary,
        )
