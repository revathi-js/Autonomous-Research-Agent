"""Optional cross-encoder reranking."""

from __future__ import annotations

import threading

from backend.core.logging_config import get_logger
from rag.vector_store import RetrievedChunk

logger = get_logger(__name__)


class RerankerError(RuntimeError):
    """Raised when the reranker model cannot be loaded."""


class CrossEncoderReranker:
    """Scores (query, passage) pairs with a cross-encoder and re-sorts the passages."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import CrossEncoder

                        logger.info("Loading reranker '%s'", self.model_name)
                        self._model = CrossEncoder(self.model_name, device="cpu")
                    except Exception as exc:  # noqa: BLE001
                        raise RerankerError(f"Could not load reranker '{self.model_name}': {exc}") from exc
        return self._model

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
        if not chunks:
            return []
        model = self._load()
        scores = model.predict([(query, c.text) for c in chunks], show_progress_bar=False)
        for chunk, score in zip(chunks, scores):
            chunk.rerank_score = round(float(score), 4)
            chunk.retrieval_method = f"{chunk.retrieval_method}+rerank"
        ranked = sorted(chunks, key=lambda c: c.rerank_score or 0.0, reverse=True)
        return ranked[:top_k] if top_k else ranked


_cache: dict[str, CrossEncoderReranker] = {}
_cache_lock = threading.Lock()


def get_reranker(model_name: str) -> CrossEncoderReranker:
    with _cache_lock:
        if model_name not in _cache:
            _cache[model_name] = CrossEncoderReranker(model_name)
        return _cache[model_name]
