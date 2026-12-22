"""Agent 5 — Fact Verification: checks each claim against the evidence it cites."""

from __future__ import annotations

from typing import Any

from agents.base import AgentResult, AgentSkipped, BaseAgent
from services.citation_service import build_context, filter_known_ids
from workflows.state import ResearchState, all_evidence

VERDICTS = ("supported", "partially_supported", "unsupported", "conflicting")

VERIFICATION_SYSTEM = """You are the Fact Verification Agent. For each numbered claim, check whether the
evidence passages actually support it. Judge strictly from the evidence text — not from your own knowledge.

Return JSON:
{
  "claims": [
    {
      "claim_index": 0,
      "verdict": "supported | partially_supported | unsupported | conflicting",
      "supporting_evidence_ids": ["D1"],
      "conflicting_evidence_ids": [],
      "rationale": "short explanation quoting or paraphrasing the evidence"
    }
  ]
}
Definitions: supported = evidence clearly states it; partially_supported = evidence supports part of it or
is weaker than the claim; unsupported = no evidence states it; conflicting = evidence contradicts it or sources disagree.
Only reference evidence IDs that exist."""


def confidence_label(verdict: str, supporting: int, conflicting: int) -> str:
    """Deterministic confidence based on verdict and amount of evidence (not model self-report)."""
    if verdict == "supported":
        return "high" if supporting >= 2 and conflicting == 0 else "medium"
    if verdict == "partially_supported":
        return "medium" if supporting >= 2 else "low"
    return "low"


class VerificationAgent(BaseAgent):
    name = "verification"
    description = "Verifies key claims against the cited evidence and assigns confidence."

    max_claims = 15

    def run(self, state: ResearchState) -> AgentResult:
        facts = list((state.get("analysis") or {}).get("key_facts") or [])[: self.max_claims]
        if not facts:
            raise AgentSkipped("No claims to verify (analysis produced no key facts).")
        evidence = all_evidence(state)
        claims_text = "\n".join(
            f"{i}. {f['fact']} (cited: {', '.join(f['evidence_ids']) or 'none'})" for i, f in enumerate(facts)
        )
        user = f"Claims:\n{claims_text}\n\nEvidence:\n{build_context(evidence)}"
        data = self.ctx.llm.complete_json(VERIFICATION_SYSTEM, user, agent=self.name)
        verification = normalise_verification(data, facts, evidence)
        counts = verification["counts"]
        summary = ", ".join(f"{counts[v]} {v.replace('_', ' ')}" for v in VERDICTS if counts[v]) or "no verdicts"
        return AgentResult(update={"verification": verification}, summary=f"Verified {len(facts)} claims: {summary}")


def normalise_verification(
    data: dict[str, Any], facts: list[dict[str, Any]], evidence: list[dict[str, Any]]
) -> dict[str, Any]:
    by_index: dict[int, dict[str, Any]] = {}
    for item in data.get("claims") or []:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("claim_index"))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(facts):
            by_index[idx] = item

    claims = []
    for idx, fact in enumerate(facts):
        item = by_index.get(idx)
        if item is None:
            verdict, supporting, conflicting, rationale = "unverified", [], [], "The verifier returned no verdict."
        else:
            verdict = str(item.get("verdict", "")).strip().lower().replace(" ", "_")
            if verdict not in VERDICTS:
                verdict = "unverified"
            supporting = filter_known_ids(item.get("supporting_evidence_ids"), evidence)
            conflicting = filter_known_ids(item.get("conflicting_evidence_ids"), evidence)
            rationale = str(item.get("rationale") or "")
            # A "supported" verdict with no valid supporting evidence cannot stand.
            if verdict == "supported" and not supporting:
                verdict = "unsupported"
                rationale = (rationale + " [Downgraded: no valid supporting evidence ID.]").strip()
        claims.append(
            {
                "claim": fact["fact"],
                "cited_evidence_ids": fact["evidence_ids"],
                "verdict": verdict,
                "supporting_evidence_ids": supporting,
                "conflicting_evidence_ids": conflicting,
                "confidence": confidence_label(verdict, len(supporting), len(conflicting)),
                "rationale": rationale,
            }
        )
    counts = {v: sum(1 for c in claims if c["verdict"] == v) for v in (*VERDICTS, "unverified")}
    return {"claims": claims, "counts": counts}
