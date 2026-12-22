"""Sentence-Transformers embedding service (lazy-loaded, cached per model)."""

from __future__ import annotations

import threading
from typing import Protocol

from backend.core.logging_config import get_logger

logger = get_logger(__name__)


class Embedder(Protocol):
    """Minimal embedding interface (allows deterministic fakes in tests)."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot be loaded or run."""


class SentenceTransformerEmbedder:
    """Wraps a ``SentenceTransformer`` model; vectors are L2-normalised (cosine-ready)."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        logger.info("Loading embedding model '%s'", self.model_name)
                        self._model = SentenceTransformer(self.model_name, device="cpu")
                    except Exception as exc:  # noqa: BLE001
                        raise EmbeddingError(
                            f"Could not load embedding model '{self.model_name}': {exc}"
                        ) from exc
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @property
    def dimension(self) -> int:
        model = self._load()
        getter = getattr(model, "get_sentence_embedding_dimension", None)
        return int(getter()) if getter else len(self.embed_query("dimension probe"))


_cache: dict[str, SentenceTransformerEmbedder] = {}
_cache_lock = threading.Lock()


def get_embedder(model_name: str) -> SentenceTransformerEmbedder:
    """Return a cached embedder for ``model_name``."""
    with _cache_lock:
        if model_name not in _cache:
            _cache[model_name] = SentenceTransformerEmbedder(model_name)
        return _cache[model_name]
