"""Retrieval: semantic, keyword (BM25) and hybrid (reciprocal-rank fusion) search."""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Literal, Protocol

from collections import Counter

from rag.vector_store import RetrievedChunk, VectorStore
from utils.helpers import cosine

RetrievalMode = Literal["semantic", "keyword", "hybrid"]

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were what "
    "when where which who why how with does do did can could should would will".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25:
    """Okapi BM25 with the Lucene IDF ``log(1 + (N - n + 0.5) / (n + 0.5))``.

    Unlike the classic Okapi IDF this is always positive, so terms that occur in
    most documents of a small library still produce a (small) positive score.
    """

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_freqs = [Counter(doc) for doc in corpus]
        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_lens) / len(corpus)) if corpus else 0.0
        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            df.update(freqs.keys())
        n_docs = len(corpus)
        self.idf = {term: math.log(1 + (n_docs - n + 0.5) / (n + 0.5)) for term, n in df.items()}

    def get_scores(self, query: list[str]) -> list[float]:
        scores = []
        for freqs, length in zip(self.doc_freqs, self.doc_lens):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avgdl or 1.0))
            for term in query:
                tf = freqs.get(term)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            scores.append(score)
        return scores


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]: ...


@dataclass
class RetrievalStats:
    mode: str
    reranked: bool
    candidates: int
    returned: int
    latency_ms: float


class Retriever:
    """Combines the vector store with an in-memory BM25 index for hybrid search."""

    RRF_K = 60

    def __init__(self, store: VectorStore, reranker: Reranker | None = None) -> None:
        self.store = store
        self.reranker = reranker
        self._bm25_cache: dict[tuple, tuple[BM25, list[RetrievedChunk]]] = {}
        self._lock = threading.Lock()
        self.last_stats: RetrievalStats | None = None

    # ----------------------------- keyword ----------------------------- #
    def _bm25(self, document_ids: list[int] | None) -> tuple[BM25 | None, list[RetrievedChunk]]:
        key = (self.store.version, self.store.count(), tuple(sorted(document_ids or [])))
        with self._lock:
            if key in self._bm25_cache:
                return self._bm25_cache[key]
        chunks = self.store.get_chunks(document_ids)
        if not chunks:
            return None, []
        corpus = [tokenize(c.text) or ["_empty_"] for c in chunks]
        index = BM25(corpus)
        with self._lock:
            self._bm25_cache = {key: (index, chunks)}  # keep only the latest index
        return index, chunks

    def keyword_search(self, query: str, top_k: int, document_ids: list[int] | None = None) -> list[RetrievedChunk]:
        index, chunks = self._bm25(document_ids)
        tokens = tokenize(query)
        if index is None or not tokens:
            return []
        scores = index.get_scores(tokens)
        ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        hits: list[RetrievedChunk] = []
        for i in ranked[:top_k]:
            if scores[i] <= 0:
                break
            src = chunks[i]
            hits.append(
                RetrievedChunk(
                    chunk_id=src.chunk_id,
                    text=src.text,
                    metadata=dict(src.metadata),
                    keyword_score=round(float(scores[i]), 4),
                    retrieval_method="keyword",
                )
            )
        return hits

    # ----------------------------- main API ---------------------------- #
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[int] | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool = False,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the ``top_k`` most relevant chunks for ``query``.

        ``min_score`` filters by cosine similarity; in hybrid mode a chunk is kept
        if it passes the threshold *or* is a strong keyword match.
        """
        start = time.perf_counter()
        query = query.strip()
        if not query:
            return []
        fetch_k = top_k * 3 if (rerank or mode == "hybrid") else top_k
        query_embedding = self.store.embedder.embed_query(query) if mode != "keyword" else None

        if mode == "semantic":
            results = self.store.query(query, fetch_k, document_ids, query_embedding=query_embedding)
        elif mode == "keyword":
            results = self.keyword_search(query, fetch_k, document_ids)
        else:
            results = self._hybrid(query, fetch_k, document_ids, query_embedding)  # type: ignore[arg-type]

        candidates = len(results)
        if min_score is not None and mode != "keyword":
            keyword_top = {c.chunk_id for c in results if c.keyword_score}
            results = [
                c
                for c in results
                if (c.semantic_score is not None and c.semantic_score >= min_score) or c.chunk_id in keyword_top
            ]
        if rerank and self.reranker is not None and results:
            results = self.reranker.rerank(query, results, top_k)
        results = results[:top_k]
        self.last_stats = RetrievalStats(
            mode=mode,
            reranked=bool(rerank and self.reranker),
            candidates=candidates,
            returned=len(results),
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        return results

    def _hybrid(
        self, query: str, fetch_k: int, document_ids: list[int] | None, query_embedding: list[float]
    ) -> list[RetrievedChunk]:
        semantic = self.store.query(query, fetch_k, document_ids, query_embedding=query_embedding)
        keyword = self.keyword_search(query, fetch_k, document_ids)
        merged: dict[str, RetrievedChunk] = {}
        fused: dict[str, float] = {}
        for rank, chunk in enumerate(semantic):
            merged[chunk.chunk_id] = chunk
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (self.RRF_K + rank + 1)
        for rank, chunk in enumerate(keyword):
            if chunk.chunk_id in merged:
                merged[chunk.chunk_id].keyword_score = chunk.keyword_score
            else:
                merged[chunk.chunk_id] = chunk
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (self.RRF_K + rank + 1)

        for cid, chunk in merged.items():
            chunk.fused_score = round(fused[cid], 6)
            both = chunk.keyword_score is not None and chunk.semantic_score is not None
            chunk.retrieval_method = "hybrid" if both else chunk.retrieval_method

        # Give keyword-only hits a real cosine score so thresholds/metrics stay honest.
        missing = [cid for cid, c in merged.items() if c.semantic_score is None]
        if missing:
            for cid, emb in self.store.get_embeddings(missing).items():
                merged[cid].semantic_score = round(cosine(query_embedding, emb), 4)
        return sorted(merged.values(), key=lambda c: c.fused_score or 0.0, reverse=True)
