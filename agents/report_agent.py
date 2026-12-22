"""Agent 6 — Report Generation: writes the narrative sections of the report.

The LLM writes prose sections only. Methodology, evidence tables and references
are assembled deterministically by :mod:`services.report_service`, and every
citation is validated against the evidence store.
"""

from __future__ import annotations

from typing import Any

from agents.base import AgentResult, BaseAgent
from services.citation_service import build_context
from services.report_service import assemble_report
from utils.helpers import as_str_list
from workflows.state import ResearchState, all_evidence

REPORT_SYSTEM = """You are the Report Generation Agent. Write a rigorous research report from the
analysis, the verification results and the evidence.

Return JSON:
{
  "title": "concise report title",
  "executive_summary": "3-6 sentence summary with citations like [D1]",
  "key_findings": ["finding with citations [D1, D3]", ...],
  "detailed_analysis": "multi-paragraph Markdown analysis with citations; label interpretation as such",
  "comparison_table": {"columns": ["Aspect", "Source A view", "Source B view"], "rows": [["...", "...", "..."]]},
  "limitations": ["limitation", ...],
  "conclusion": "conclusion paragraph with citations"
}
Rules:
- Cite evidence IDs in square brackets after each factual statement. Use only IDs that exist in the evidence.
- Prefer claims verified as supported; do not present unsupported or conflicting claims as fact — mention them as uncertain.
- Never invent sources, statistics, URLs, authors or page numbers.
- comparison_table may be empty ({"columns": [], "rows": []}) if there is nothing to compare."""


class ReportAgent(BaseAgent):
    name = "report"
    description = "Writes the final cited research report (Markdown, exportable to PDF)."

    def run(self, state: ResearchState) -> AgentResult:
        evidence = all_evidence(state)
        if not evidence:
            # No evidence: produce an honest report without calling the LLM.
            sections = {
                "title": f"Research: {state['question'][:120]}",
                "executive_summary": (
                    "No relevant evidence was found in the uploaded documents"
                    + (" or web sources" if state.get("web_enabled") else "")
                    + " for this question, so no evidence-based answer can be given."
                ),
                "key_findings": [],
                "detailed_analysis": "No analysis was performed because no evidence was retrieved.",
                "comparison_table": {"columns": [], "rows": []},
                "limitations": [
                    "No relevant passages were retrieved. Upload documents that cover this topic, "
                    "lower the similarity threshold, or enable web research."
                ],
                "conclusion": "The question cannot be answered from the available sources.",
                "generated_by": "deterministic (no evidence)",
            }
        else:
            analysis = state.get("analysis") or {}
            verification = state.get("verification") or {}
            claims_lines = [
                f"- {c['claim']} → {c['verdict']} ({c['confidence']} confidence) "
                f"[{', '.join(c['supporting_evidence_ids'])}]"
                for c in verification.get("claims", [])
            ]
            facts_lines = [f"- {f['fact']} [{', '.join(f['evidence_ids'])}]" for f in analysis.get("key_facts", [])]
            user = "\n\n".join(
                [
                    f"Research question: {state['question']}",
                    f"Objective: {(state.get('plan') or {}).get('objective', state['question'])}",
                    "Sub-questions:\n" + "\n".join(f"- {q}" for q in state.get("subquestions") or []),
                    "Key facts from analysis:\n" + ("\n".join(facts_lines) or "(analysis unavailable)"),
                    "Insights (interpretation):\n" + "\n".join(f"- {i}" for i in analysis.get("insights", [])),
                    "Comparisons:\n" + "\n".join(
                        f"- {c['aspect']}: agree: {c['agreements']}; disagree: {c['disagreements']} "
                        f"[{', '.join(c['evidence_ids'])}]"
                        for c in analysis.get("comparisons", [])
                    ),
                    "Contradictions:\n" + "\n".join(f"- {c['description']}" for c in analysis.get("contradictions", [])),
                    "Information gaps:\n" + "\n".join(f"- {g}" for g in analysis.get("information_gaps", [])),
                    "Verification results:\n" + ("\n".join(claims_lines) or "(verification unavailable)"),
                    f"Evidence:\n{build_context(evidence, max_chars_per_item=1000)}",
                ]
            )
            data = self.ctx.llm.complete_json(REPORT_SYSTEM, user, agent=self.name)
            sections = {
                "title": str(data.get("title") or f"Research: {state['question'][:120]}"),
                "executive_summary": str(data.get("executive_summary") or ""),
                "key_findings": as_str_list(data.get("key_findings"), limit=15),
                "detailed_analysis": str(data.get("detailed_analysis") or ""),
                "comparison_table": data.get("comparison_table") if isinstance(data.get("comparison_table"), dict) else {},
                "limitations": as_str_list(data.get("limitations"), limit=10),
                "conclusion": str(data.get("conclusion") or ""),
                "generated_by": self.ctx.llm.description,
            }

        report: dict[str, Any] = assemble_report(state, sections)
        summary = (
            f"Report '{report['title'][:80]}' — {len(report['references'])} references"
            + (f", {len(report['invalid_citations'])} invalid citation(s) removed" if report["invalid_citations"] else "")
        )
        return AgentResult(update={"report": report}, summary=summary)
