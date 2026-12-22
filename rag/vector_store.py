"""ChromaDB persistent vector store.

One collection is used per embedding model (vectors of different models are not
comparable), so switching the embedding model never mixes dimensions.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.core.logging_config import get_logger
from rag.chunking import Chunk
from rag.embeddings import Embedder

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A chunk returned by retrieval, with all scores that were computed for it."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    semantic_score: float | None = None  # cosine similarity in [-1, 1]
    keyword_score: float | None = None  # BM25 score (unbounded)
    rerank_score: float | None = None  # cross-encoder logit
    fused_score: float | None = None  # reciprocal-rank-fusion score
    retrieval_method: str = "semantic"

    @property
    def document_id(self) -> int | None:
        value = self.metadata.get("document_id")
        return int(value) if value is not None else None

    @property
    def filename(self) -> str:
        return str(self.metadata.get("filename", "unknown"))

    @property
    def page_number(self) -> int | None:
        value = self.metadata.get("page_number")
        return int(value) if value is not None else None

    @property
    def section(self) -> str | None:
        return self.metadata.get("section")

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata,
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "section": self.section,
            "semantic_score": self.semantic_score,
            "keyword_score": self.keyword_score,
            "rerank_score": self.rerank_score,
            "fused_score": self.fused_score,
            "retrieval_method": self.retrieval_method,
        }


def collection_name_for(model_name: str, prefix: str = "docs") -> str:
    """Chroma collection names: 3-63 chars of [a-zA-Z0-9._-], alnum at both ends."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name.split("/")[-1]).strip("-._").lower()
    name = f"{prefix}_{slug}"[:63].rstrip("-._")
    return name if len(name) >= 3 else f"{prefix}_default"


_clients: dict[str, Any] = {}
_clients_lock = threading.Lock()


def _client_for(path: Path):
    key = str(path.resolve())
    with _clients_lock:
        if key not in _clients:
            path.mkdir(parents=True, exist_ok=True)
            _clients[key] = chromadb.PersistentClient(
                path=key, settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True)
            )
        return _clients[key]


def _document_filter(document_ids: list[int] | None) -> dict[str, Any] | None:
    if not document_ids:
        return None
    ids = [int(d) for d in document_ids]
    if len(ids) == 1:
        return {"document_id": ids[0]}
    return {"document_id": {"$in": ids}}


class VectorStore:
    """Thin, typed wrapper around a ChromaDB collection."""

    def __init__(self, persist_dir: Path, embedder: Embedder, prefix: str = "docs") -> None:
        self.embedder = embedder
        self.client = _client_for(persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name_for(embedder.model_name, prefix),
            metadata={"hnsw:space": "cosine", "embedding_model": embedder.model_name},
        )
        self._write_lock = threading.Lock()
        self.version = 0  # bumped on every write; used to invalidate keyword indexes

    # ----------------------------- writes ----------------------------- #
    def add_chunks(self, chunks: list[Chunk], batch_size: int = 128) -> int:
        if not chunks:
            return 0
        with self._write_lock:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                embeddings = self.embedder.embed_documents([c.text for c in batch])
                self.collection.upsert(
                    ids=[c.chunk_id for c in batch],
                    documents=[c.text for c in batch],
                    metadatas=[c.metadata for c in batch],
                    embeddings=embeddings,
                )
            self.version += 1
        return len(chunks)

    def delete_document(self, document_id: int) -> None:
        with self._write_lock:
            self.collection.delete(where={"document_id": int(document_id)})
            self.version += 1

    # ----------------------------- reads ------------------------------ #
    def count(self) -> int:
        return int(self.collection.count())

    def document_chunk_count(self, document_id: int) -> int:
        result = self.collection.get(where={"document_id": int(document_id)}, include=[])
        return len(result.get("ids") or [])

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        document_ids: list[int] | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        """Semantic similarity search. Scores are cosine similarities (1 - distance)."""
        total = self.count()
        if total == 0 or top_k <= 0:
            return []
        embedding = query_embedding if query_embedding is not None else self.embedder.embed_query(query_text)
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, total),
            where=_document_filter(document_ids),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[RetrievedChunk] = []
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            hits.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=text or "",
                    metadata=dict(meta or {}),
                    semantic_score=round(1.0 - float(dist), 4),
                    retrieval_method="semantic",
                )
            )
        return hits

    def get_chunks(self, document_ids: list[int] | None = None) -> list[RetrievedChunk]:
        """Return all stored chunks (optionally filtered) — used for keyword search."""
        result = self.collection.get(where=_document_filter(document_ids), include=["documents", "metadatas"])
        return [
            RetrievedChunk(chunk_id=cid, text=text or "", metadata=dict(meta or {}))
            for cid, text, meta in zip(result.get("ids") or [], result.get("documents") or [], result.get("metadatas") or [])
        ]

    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        if not chunk_ids:
            return {}
        result = self.collection.get(ids=chunk_ids, include=["embeddings"])
        embeddings = result.get("embeddings")
        if embeddings is None:
            return {}
        return {cid: list(map(float, emb)) for cid, emb in zip(result.get("ids") or [], embeddings)}


_stores: dict[tuple[str, str, int], VectorStore] = {}
_stores_lock = threading.Lock()


def get_vector_store(persist_dir: Path, embedder: Embedder) -> VectorStore:
    """Cached vector store per (directory, embedding model)."""
    key = (str(persist_dir.resolve()), embedder.model_name, id(embedder))
    with _stores_lock:
        if key not in _stores:
            _stores[key] = VectorStore(persist_dir, embedder)
        return _stores[key]


def reset_store_cache() -> None:
    """Forget cached clients/stores (used by tests)."""
    with _stores_lock:
        _stores.clear()
    with _clients_lock:
        _clients.clear()
