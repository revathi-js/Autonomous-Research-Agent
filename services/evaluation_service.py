"""Research quality evaluation.

Every metric states how it was computed. Metrics that cannot be computed are
returned as ``None`` — scores are never invented.
"""

from __future__ import annotations

from typing import Any

from backend.core.config import Settings
from rag.embeddings import Embedder
from utils.helpers import cosine
from workflows.state import ResearchState


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def evaluate_research(
    state: ResearchState, report: dict[str, Any] | None, settings: Settings, embedder: Embedder | None = None
) -> dict[str, Any]:
    doc_evidence = state.get("evidence") or []
    metrics: list[dict[str, Any]] = []

    # 1. Retrieval relevance: similarity between each passage and the query that retrieved it.
    scores = [float(e["semantic_score"]) for e in doc_evidence if e.get("semantic_score") is not None]
    metrics.append(
        {
            "name": "retrieval_relevance",
            "label": "Retrieval relevance",
            "value": _mean(scores),
            "method": f"Mean cosine similarity between each retrieved passage and its search query ({settings.embedding_model}).",
            "judged_by": "embedding",
        }
    )

    # 2. Context relevance: similarity between the *main question* and the retrieved context.
    context_value = None
    if embedder is not None and doc_evidence:
        try:
            q = embedder.embed_query(state["question"])
            vectors = embedder.embed_documents([e["text"] for e in doc_evidence])
            context_value = _mean([cosine(q, v) for v in vectors])
        except Exception:  # noqa: BLE001 - metric stays None if embeddings fail
            context_value = None
    metrics.append(
        {
            "name": "context_relevance",
            "label": "Context relevance",
            "value": context_value,
            "method": "Mean cosine similarity between the main research question and all retrieved passages.",
            "judged_by": "embedding",
        }
    )

    # 3. Faithfulness: share of verified claims supported by evidence (LLM judge).
    claims = (state.get("verification") or {}).get("claims") or []
    faithfulness = None
    if claims:
        weights = {"supported": 1.0, "partially_supported": 0.5}
        faithfulness = round(sum(weights.get(c["verdict"], 0.0) for c in claims) / len(claims), 4)
    metrics.append(
        {
            "name": "answer_faithfulness",
            "label": "Answer faithfulness",
            "value": faithfulness,
            "method": "Verification agent verdicts: supported = 1, partially supported = 0.5, otherwise 0; averaged over claims.",
            "judged_by": "llm",
        }
    )

    # 4. Citation correctness: citations that point to real evidence (deterministic).
    citation_value = None
    if report is not None:
        valid = len(report.get("cited_ids") or [])
        invalid = len(report.get("invalid_citations") or [])
        if valid + invalid:
            citation_value = round(valid / (valid + invalid), 4)
    metrics.append(
        {
            "name": "citation_correctness",
            "label": "Citation correctness",
            "value": citation_value,
            "method": "Distinct cited IDs that exist in the evidence store ÷ all distinct cited IDs (invalid ones are removed from the report).",
            "judged_by": "deterministic",
        }
    )

    # 5. Completeness: share of sub-questions the analysis marked as answered with evidence.
    coverage = (state.get("analysis") or {}).get("subquestion_coverage") or []
    completeness = None
    if coverage:
        answered = sum(1 for c in coverage if c.get("answered") and c.get("evidence_ids"))
        completeness = round(answered / len(coverage), 4)
    metrics.append(
        {
            "name": "answer_completeness",
            "label": "Answer completeness",
            "value": completeness,
            "method": "Sub-questions marked answered (with at least one valid evidence ID) by the analysis agent ÷ all sub-questions.",
            "judged_by": "llm",
        }
    )

    return {
        "metrics": metrics,
        "evidence_counts": {
            "documents": len(doc_evidence),
            "web": len(state.get("web_evidence") or []),
            "claims": len(claims),
        },
    }
