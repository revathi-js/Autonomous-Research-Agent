"""Agent 4 — Analysis: facts, comparisons, contradictions, gaps, sufficiency."""

from __future__ import annotations

from typing import Any

from agents.base import AgentResult, AgentSkipped, BaseAgent
from services.citation_service import build_context, filter_known_ids
from utils.helpers import as_str_list
from workflows.state import ResearchState, all_evidence

ANALYSIS_SYSTEM = """You are the Analysis Agent in a multi-agent research system.
Analyse ONLY the evidence provided (document evidence has IDs D#, web evidence W#).

Return JSON:
{
  "key_facts": [{"fact": "single factual statement", "evidence_ids": ["D1"]}],
  "insights": ["analytical insight that connects facts (interpretation)"],
  "comparisons": [{"aspect": "topic compared", "agreements": "...", "disagreements": "...", "evidence_ids": ["D1","D4"]}],
  "contradictions": [{"description": "what conflicts", "evidence_ids": ["D2","W1"]}],
  "subquestion_coverage": [{"subquestion": "...", "answered": true, "evidence_ids": ["D3"]}],
  "information_gaps": ["what is missing to fully answer the question"],
  "evidence_sufficient": true,
  "follow_up_queries": ["search query that could fill a gap"]
}
Rules:
- Every key fact must cite the evidence IDs that state it. Do not include facts without evidence.
- Distinguish document evidence (D#) from external web evidence (W#) when comparing viewpoints.
- evidence_sufficient = false if important sub-questions are unanswered by the evidence.
- follow_up_queries: at most 4, only when evidence is insufficient."""


class AnalysisAgent(BaseAgent):
    name = "analysis"
    description = "Extracts facts, compares viewpoints, finds contradictions and gaps."

    def run(self, state: ResearchState) -> AgentResult:
        evidence = all_evidence(state)
        if not evidence:
            raise AgentSkipped("No evidence available to analyse.")
        subquestions = state.get("subquestions") or [state["question"]]
        user = (
            f"Research question: {state['question']}\n"
            f"Sub-questions:\n" + "\n".join(f"- {q}" for q in subquestions) + "\n"
            f"Mode: {state.get('mode', 'standard')}\n\n"
            f"Evidence:\n{build_context(evidence)}"
        )
        data = self.ctx.llm.complete_json(ANALYSIS_SYSTEM, user, agent=self.name)
        analysis = normalise_analysis(data, evidence)
        analysis["evidence_count"] = len(evidence)
        summary = (
            f"{len(analysis['key_facts'])} facts, {len(analysis['contradictions'])} contradictions, "
            f"{len(analysis['information_gaps'])} gaps; evidence "
            + ("sufficient" if analysis["evidence_sufficient"] else "insufficient")
        )
        return AgentResult(update={"analysis": analysis}, summary=summary)


def normalise_analysis(data: dict[str, Any], evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep only well-formed entries and evidence IDs that really exist."""
    facts = []
    for item in data.get("key_facts") or []:
        if isinstance(item, dict) and str(item.get("fact", "")).strip():
            facts.append({"fact": str(item["fact"]).strip(), "evidence_ids": filter_known_ids(item.get("evidence_ids"), evidence)})
    comparisons = []
    for item in data.get("comparisons") or []:
        if isinstance(item, dict) and item.get("aspect"):
            comparisons.append(
                {
                    "aspect": str(item["aspect"]),
                    "agreements": str(item.get("agreements") or ""),
                    "disagreements": str(item.get("disagreements") or ""),
                    "evidence_ids": filter_known_ids(item.get("evidence_ids"), evidence),
                }
            )
    contradictions = []
    for item in data.get("contradictions") or []:
        if isinstance(item, dict) and item.get("description"):
            contradictions.append(
                {"description": str(item["description"]), "evidence_ids": filter_known_ids(item.get("evidence_ids"), evidence)}
            )
    coverage = []
    for item in data.get("subquestion_coverage") or []:
        if isinstance(item, dict) and item.get("subquestion"):
            coverage.append(
                {
                    "subquestion": str(item["subquestion"]),
                    "answered": bool(item.get("answered")),
                    "evidence_ids": filter_known_ids(item.get("evidence_ids"), evidence),
                }
            )
    return {
        "key_facts": facts[:25],
        "insights": as_str_list(data.get("insights"), limit=10),
        "comparisons": comparisons[:10],
        "contradictions": contradictions[:10],
        "subquestion_coverage": coverage,
        "information_gaps": as_str_list(data.get("information_gaps"), limit=10),
        "evidence_sufficient": bool(data.get("evidence_sufficient", True)),
        "follow_up_queries": as_str_list(data.get("follow_up_queries"), limit=4),
        "uncited_facts": sum(1 for f in facts if not f["evidence_ids"]),
    }
