"""Agent 2 — Document Retrieval: semantic/hybrid search over uploaded documents."""

from __future__ import annotations

from typing import Any

from agents.base import AgentResult, AgentSkipped, BaseAgent
from rag.vector_store import RetrievedChunk
from services.citation_service import evidence_from_chunk
from workflows.state import ResearchState


class RetrievalAgent(BaseAgent):
    name = "retrieval"
    description = "Searches uploaded documents (ChromaDB + BM25) for relevant passages."

    def run(self, state: ResearchState) -> AgentResult:
        retriever = self.ctx.retriever
        if retriever is None:
            raise AgentSkipped("Retriever is not available.")
        if retriever.store.count() == 0:
            raise AgentSkipped("No documents are indexed yet — upload documents to enable retrieval.")

        settings = self.ctx.settings
        executed = list(state.get("executed_queries") or [])
        queries = [q for q in (state.get("pending_queries") or []) if q not in executed]
        if not queries:
            raise AgentSkipped("No new queries to run.")
        max_queries = 10 if state.get("mode") == "deep" else 6
        queries = queries[:max_queries]

        doc_ids = list(state.get("document_ids") or [])
        mode = "hybrid" if settings.enable_hybrid_search else "semantic"
        comparison = state.get("mode") == "comparison" and len(doc_ids) >= 2

        candidates: dict[str, tuple[RetrievedChunk, str]] = {}
        for query in queries:
            # In comparison mode search each document separately so every document is represented.
            scopes: list[list[int] | None] = [[d] for d in doc_ids] if comparison else [doc_ids or None]
            per_scope_k = max(2, settings.retrieval_top_k // 2) if comparison else settings.retrieval_top_k
            for scope in scopes:
                hits = retriever.retrieve(
                    query,
                    top_k=per_scope_k,
                    document_ids=scope,
                    mode=mode,  # type: ignore[arg-type]
                    rerank=settings.enable_reranking,
                    min_score=settings.similarity_threshold,
                )
                for hit in hits:
                    previous = candidates.get(hit.chunk_id)
                    if previous is None or _score(hit) > _score(previous[0]):
                        candidates[hit.chunk_id] = (hit, query)

        existing: list[dict[str, Any]] = list(state.get("evidence") or [])
        known_chunks = {e["chunk_id"] for e in existing}
        ranked = sorted(
            (c for c in candidates.values() if c[0].chunk_id not in known_chunks),
            key=lambda pair: _score(pair[0]),
            reverse=True,
        )
        room = max(0, settings.max_evidence_items - len(existing))
        next_index = len(existing) + 1
        new_items = []
        for chunk, query in ranked[:room]:
            new_items.append(evidence_from_chunk(chunk, f"D{next_index}", query))
            next_index += 1

        evidence = existing + new_items
        docs_hit = {e["filename"] for e in new_items}
        summary = (
            f"Ran {len(queries)} {mode} queries; {len(new_items)} new passages from {len(docs_hit)} document(s) "
            f"(total evidence: {len(evidence)})."
        )
        if not new_items:
            summary = f"Ran {len(queries)} {mode} queries; no new passages above the similarity threshold."
        return AgentResult(
            update={"evidence": evidence, "executed_queries": executed + queries, "pending_queries": []},
            summary=summary,
        )


def _score(chunk: RetrievedChunk) -> float:
    if chunk.rerank_score is not None:
        return chunk.rerank_score
    return chunk.semantic_score if chunk.semantic_score is not None else 0.0
