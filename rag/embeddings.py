"""Embedding services: local Sentence-Transformers (lazy-loaded) or an OpenAI-compatible API."""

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


class APIEmbedder:
    """Embeddings from an OpenAI-compatible ``/embeddings`` endpoint (e.g. Gemini's free tier).

    Needs no torch, so the backend fits on small (512 MB) hosts. Vectors are
    L2-normalised so cosine similarity behaves the same as with the local model.
    """

    def __init__(self, model_name: str, api_key: str, base_url: str | None, batch_size: int = 64,
                 timeout: float = 60.0) -> None:
        if not api_key:
            raise EmbeddingError("No API key is configured for the embedding service.")
        self.model_name = model_name
        self.batch_size = batch_size
        from openai import OpenAI  # installed with langchain-openai

        self._client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=timeout, max_retries=3)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[start:start + self.batch_size]]
            try:
                response = self._client.embeddings.create(model=self.model_name, input=batch)
            except Exception as exc:  # noqa: BLE001
                raise EmbeddingError(f"The embedding service failed: {type(exc).__name__}") from exc
            data = list(response.data)
            if len(data) != len(batch):
                raise EmbeddingError(f"The embedding service returned {len(data)} vectors for {len(batch)} texts.")
            # Some providers (e.g. Gemini) leave ``index`` empty: then the response order is the input order.
            if all(isinstance(getattr(d, "index", None), int) for d in data):
                data.sort(key=lambda d: d.index)
            vectors.extend(_normalise(d.embedding) for d in data)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @property
    def dimension(self) -> int:
        return len(self.embed_query("dimension probe"))


def _normalise(vector: list[float]) -> list[float]:
    norm = sum(v * v for v in vector) ** 0.5
    return [v / norm for v in vector] if norm else list(vector)


_cache: dict[tuple, Embedder] = {}
_cache_lock = threading.Lock()


def get_embedder(model_name: str, provider: str = "local", api_key: str = "",
                 base_url: str | None = None) -> Embedder:
    """Return a cached embedder for the given provider and model."""
    key = (provider, model_name, base_url, hash(api_key))
    with _cache_lock:
        if key not in _cache:
            if provider == "openai_compatible":
                _cache[key] = APIEmbedder(model_name, api_key, base_url)
            else:
                _cache[key] = SentenceTransformerEmbedder(model_name)
        return _cache[key]
