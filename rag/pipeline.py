"""RAG pipeline: ingestion (load → clean → chunk → embed → store) and Q&A.

Factories here are the single place that wires settings to concrete components,
so tests can swap the embedder / LLM without touching the rest of the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from backend.core.config import Settings, get_settings
from backend.core.logging_config import get_logger
from rag.chunking import chunk_sections
from rag.document_loader import DocumentLoadError, load_document
from rag.embeddings import Embedder, get_embedder
from rag.reranker import get_reranker
from rag.retriever import RetrievalMode, Retriever
from rag.text_cleaner import clean_sections
from rag.vector_store import RetrievedChunk, VectorStore, get_vector_store
from services.citation_service import build_context, build_references, evidence_from_chunk, validate_citations
from services.llm_service import LLMService

logger = get_logger(__name__)

# Test hook: when set, used instead of the Sentence-Transformers embedder.
_embedder_override: Callable[[str], Embedder] | None = None


def set_embedder_override(factory: Callable[[str], Embedder] | None) -> None:
    global _embedder_override
    _embedder_override = factory


def resolve_embedder(settings: Settings | None = None) -> Embedder:
    settings = settings or get_settings()
    if _embedder_override is not None:
        return _embedder_override(settings.embedding_model)
    if settings.embedding_provider == "openai_compatible":
        secret = settings.embedding_api_key or settings.openai_api_key
        return get_embedder(
            settings.embedding_model, "openai_compatible",
            secret.get_secret_value() if secret else "",
            settings.embedding_base_url or settings.openai_base_url,
        )
    return get_embedder(settings.embedding_model)


def resolve_store(settings: Settings | None = None) -> VectorStore:
    settings = settings or get_settings()
    return get_vector_store(settings.vector_db_dir, resolve_embedder(settings))


_retrievers: dict[tuple[int, str], Retriever] = {}


def resolve_retriever(settings: Settings | None = None) -> Retriever:
    """Cached retriever per (vector store, reranker model) so the BM25 index is reused."""
    settings = settings or get_settings()
    store = resolve_store(settings)
    key = (id(store), settings.reranker_model)
    if key not in _retrievers:
        _retrievers[key] = Retriever(store, reranker=get_reranker(settings.reranker_model))
    return _retrievers[key]


def reset_pipeline_caches() -> None:
    _retrievers.clear()


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #


class IngestionError(RuntimeError):
    """Raised when a document cannot be ingested."""


@dataclass
class IngestionResult:
    document_id: int
    chunk_count: int
    page_count: int | None
    section_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


class IngestionPipeline:
    def __init__(self, settings: Settings | None = None, store: VectorStore | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = store or resolve_store(self.settings)

    def ingest(self, *, document_id: int, path: Path, file_type: str, filename: str) -> IngestionResult:
        try:
            loaded = load_document(path, file_type)
        except DocumentLoadError as exc:
            raise IngestionError(str(exc)) from exc
        sections = clean_sections(loaded.sections)
        if not sections:
            raise IngestionError(
                "No extractable text found. Scanned/image-only PDFs need OCR, which is not enabled."
            )
        chunks = chunk_sections(
            sections,
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        # Re-ingesting replaces previous vectors for this document.
        self.store.delete_document(document_id)
        self.store.add_chunks(chunks)
        logger.info("Ingested document %s (%s): %d chunks", document_id, filename, len(chunks))
        return IngestionResult(
            document_id=document_id,
            chunk_count=len(chunks),
            page_count=loaded.page_count,
            section_count=len(sections),
            metadata=loaded.metadata,
        )


# --------------------------------------------------------------------------- #
# Question answering (used by the chat interface)
# --------------------------------------------------------------------------- #

REWRITE_SYSTEM = (
    "You rewrite a user's follow-up question into a standalone search query using the "
    "conversation history. Resolve pronouns and references. Return only the query text."
)

ANSWER_SYSTEM = """You are a careful research assistant answering questions from retrieved evidence.
Rules:
- Base factual statements ONLY on the evidence provided. Cite evidence IDs in square brackets, e.g. [D1] or [D2, W1].
- Only use IDs that appear in the evidence. Never invent sources, page numbers or URLs.
- If the evidence does not answer the question, say clearly that the available documents do not contain enough information.
- Clearly separate evidence-backed facts from your own interpretation (label interpretation as "Interpretation:").
- Be concise and well structured (Markdown allowed)."""


@dataclass
class AnswerResult:
    answer: str
    standalone_query: str
    evidence: list[dict[str, Any]]
    references: list[dict[str, Any]]
    invalid_citations: list[str]
    insufficient_evidence: bool


class RAGPipeline:
    """Retrieve → build context → generate a cited answer."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMService | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or LLMService(self.settings)
        self.retriever = retriever or resolve_retriever(self.settings)

    def rewrite_query(self, question: str, history: list[dict[str, str]]) -> str:
        if not history:
            return question
        transcript = "\n".join(f"{m['role']}: {m['message'][:500]}" for m in history[-6:])
        rewritten = self.llm.complete(
            REWRITE_SYSTEM, f"History:\n{transcript}\n\nFollow-up question: {question}", agent="query_rewriter"
        )
        rewritten = rewritten.strip().strip('"').splitlines()[0].strip() if rewritten.strip() else question
        return rewritten or question

    def retrieve(
        self, query: str, document_ids: list[int] | None = None, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        mode: RetrievalMode = "hybrid" if self.settings.enable_hybrid_search else "semantic"
        return self.retriever.retrieve(
            query,
            top_k=top_k or self.settings.retrieval_top_k,
            document_ids=document_ids,
            mode=mode,
            rerank=self.settings.enable_reranking,
            min_score=self.settings.similarity_threshold,
        )

    def answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        document_ids: list[int] | None = None,
        extra_context: str | None = None,
    ) -> AnswerResult:
        history = history or []
        query = self.rewrite_query(question, history)
        chunks = self.retrieve(query, document_ids)
        evidence = [evidence_from_chunk(c, f"D{i + 1}", query) for i, c in enumerate(chunks)]
        transcript = "\n".join(f"{m['role']}: {m['message'][:800]}" for m in history[-6:])
        prompt_parts = []
        if transcript:
            prompt_parts.append(f"Conversation so far:\n{transcript}")
        if extra_context:
            prompt_parts.append(f"Prior research summary (model-generated, not evidence):\n{extra_context[:4000]}")
        prompt_parts.append(f"Evidence:\n{build_context(evidence)}")
        prompt_parts.append(f"Question: {question}")
        raw = self.llm.complete(ANSWER_SYSTEM, "\n\n".join(prompt_parts), agent="chat")
        cleaned, valid, invalid = validate_citations(raw, evidence)
        if invalid:
            cleaned += "\n\n> Note: some references that didn't match any of your documents were removed from this answer."
        return AnswerResult(
            answer=cleaned,
            standalone_query=query,
            evidence=evidence,
            references=build_references(evidence, valid),
            invalid_citations=invalid,
            insufficient_evidence=not evidence,
        )
