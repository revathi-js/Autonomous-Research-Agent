"""Application configuration.

Settings are loaded from environment variables / ``.env`` (via pydantic-settings).
A small set of *runtime* settings (model names, retrieval parameters, ...) can be
changed from the Settings page; those overrides are persisted to
``data/runtime_settings.json``. Secrets entered in the UI are kept **in memory
only** and are never written to disk or returned by the API.
"""

from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]

LLMProvider = Literal["openai", "openai_compatible", "ollama"]
WebProvider = Literal["none", "tavily", "brave"]
EmbeddingProvider = Literal["local", "openai_compatible"]


class Settings(BaseSettings):
    """Environment-driven application settings."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "AI-Powered Autonomous Research Agent"
    environment: str = "development"
    log_level: str = "INFO"

    # Storage
    data_dir: Path = BASE_DIR / "data"
    database_url: str = ""  # defaults to sqlite in data_dir (see effective_database_url)

    # LLM
    llm_provider: LLMProvider = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=120, ge=5, le=900)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None  # for OpenAI-compatible providers
    ollama_base_url: str = "http://localhost:11434"

    # Embeddings / retrieval
    # "local": Sentence-Transformers on this machine (needs torch, ~1 GB RAM).
    # "openai_compatible": an embeddings API (e.g. Gemini's free gemini-embedding-001), no torch needed.
    embedding_provider: EmbeddingProvider = "local"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_api_key: SecretStr | None = None  # falls back to OPENAI_API_KEY
    embedding_base_url: str | None = None  # falls back to OPENAI_BASE_URL
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = Field(default=1000, ge=200, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)
    retrieval_top_k: int = Field(default=6, ge=1, le=50)
    similarity_threshold: float = Field(default=0.15, ge=-1.0, le=1.0)
    enable_hybrid_search: bool = True
    enable_reranking: bool = False

    # Web research
    web_search_enabled: bool = False
    web_search_provider: WebProvider = "none"
    tavily_api_key: SecretStr | None = None
    brave_api_key: SecretStr | None = None
    web_max_results: int = Field(default=5, ge=1, le=20)
    web_request_timeout_seconds: int = Field(default=20, ge=3, le=120)

    # Uploads
    max_upload_mb: int = Field(default=25, ge=1, le=500)

    # Workflow limits
    max_workflow_iterations: int = Field(default=2, ge=1, le=5)
    workflow_timeout_seconds: int = Field(default=900, ge=30, le=7200)
    agent_timeout_seconds: int = Field(default=300, ge=10, le=1800)
    max_evidence_items: int = Field(default=24, ge=4, le=100)

    # API
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"  # used by the Streamlit frontend
    cors_origins: list[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]
    app_api_key: SecretStr | None = None  # optional shared key protecting the API

    # ----- derived paths -----
    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def vector_db_dir(self) -> Path:
        return self.data_dir / "vector_db"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def effective_database_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.data_dir / 'app.db').as_posix()}"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.upload_dir, self.vector_db_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)


# Settings that may be changed at runtime from the UI (non-secret, persisted).
RUNTIME_EDITABLE_FIELDS: frozenset[str] = frozenset(
    {
        "llm_provider",
        "llm_model",
        "llm_temperature",
        "openai_base_url",
        "ollama_base_url",
        "embedding_provider",
        "embedding_model",
        "embedding_base_url",
        "reranker_model",
        "chunk_size",
        "chunk_overlap",
        "retrieval_top_k",
        "similarity_threshold",
        "enable_hybrid_search",
        "enable_reranking",
        "web_search_enabled",
        "web_search_provider",
        "web_max_results",
        "max_workflow_iterations",
    }
)
# Secrets that may be supplied at runtime (kept in memory only).
RUNTIME_SECRET_FIELDS: frozenset[str] = frozenset(
    {"openai_api_key", "embedding_api_key", "tavily_api_key", "brave_api_key"}
)


@lru_cache(maxsize=1)
def get_base_settings() -> Settings:
    """Settings as loaded from the environment (cached)."""
    settings = Settings()
    settings.ensure_directories()
    return settings


class RuntimeSettingsStore:
    """Thread-safe store for runtime overrides on top of the environment settings."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._overrides: dict[str, Any] = {}
        self._secrets: dict[str, SecretStr] = {}
        self._loaded_from: Path | None = None

    def _path(self, base: Settings) -> Path:
        return base.data_dir / "runtime_settings.json"

    def _load(self, base: Settings) -> None:
        path = self._path(base)
        if self._loaded_from == path:
            return
        self._loaded_from = path
        self._overrides = {}
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                self._overrides = {k: v for k, v in raw.items() if k in RUNTIME_EDITABLE_FIELDS}
            except (OSError, json.JSONDecodeError):
                self._overrides = {}

    def get(self) -> Settings:
        """Return effective settings (environment + persisted overrides + runtime secrets)."""
        base = get_base_settings()
        with self._lock:
            self._load(base)
            update: dict[str, Any] = dict(self._overrides)
            update.update(self._secrets)
        if not update:
            return base
        # Validate the merged result so bad overrides never leak into the app.
        merged = base.model_dump()
        merged.update(update)
        return Settings.model_validate(merged)

    def update(self, values: dict[str, Any]) -> Settings:
        """Apply runtime changes. Unknown keys raise ``ValueError``."""
        base = get_base_settings()
        unknown = set(values) - RUNTIME_EDITABLE_FIELDS - RUNTIME_SECRET_FIELDS
        if unknown:
            raise ValueError(f"Settings not editable at runtime: {sorted(unknown)}")
        with self._lock:
            self._load(base)
            new_overrides = dict(self._overrides)
            new_secrets = dict(self._secrets)
            for key, value in values.items():
                if key in RUNTIME_SECRET_FIELDS:
                    if value:
                        new_secrets[key] = SecretStr(str(value))
                    else:
                        new_secrets.pop(key, None)
                else:
                    new_overrides[key] = value
            # Validate before committing.
            merged = base.model_dump()
            merged.update(new_overrides)
            merged.update(new_secrets)
            validated = Settings.model_validate(merged)
            if validated.chunk_overlap >= validated.chunk_size:
                raise ValueError("chunk_overlap must be smaller than chunk_size")
            self._overrides = new_overrides
            self._secrets = new_secrets
            path = self._path(base)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self._overrides, indent=2, default=str), encoding="utf-8")
            return validated

    def reset_for_tests(self) -> None:
        with self._lock:
            self._overrides = {}
            self._secrets = {}
            self._loaded_from = None


runtime_settings = RuntimeSettingsStore()


def get_settings() -> Settings:
    """Effective settings used throughout the application."""
    return runtime_settings.get()
