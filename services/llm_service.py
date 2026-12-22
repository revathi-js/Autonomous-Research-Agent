"""LLM provider abstraction: OpenAI, any OpenAI-compatible API, or local Ollama.

The service never fakes a response: if a provider is not configured, a
:class:`LLMConfigurationError` with a clear message is raised; provider failures
raise :class:`LLMProviderError`. Tests inject a scripted model instead.
"""

from __future__ import annotations

from typing import Any, Protocol

from backend.core.config import Settings, get_settings
from backend.core.logging_config import get_logger, redact
from backend.core.security import UNTRUSTED_CONTENT_POLICY
from utils.helpers import extract_json

logger = get_logger(__name__)


class LLMError(RuntimeError):
    """Base class for LLM failures."""


class LLMConfigurationError(LLMError):
    """The selected provider is missing configuration (e.g. API key)."""


class LLMProviderError(LLMError):
    """The provider returned an error or an unusable response."""


class ChatModel(Protocol):
    def invoke(self, input: Any, **kwargs: Any) -> Any: ...


def check_llm_configuration(settings: Settings) -> tuple[bool, str]:
    """Return ``(ok, message)`` describing whether the LLM can be used."""
    provider = settings.llm_provider
    if not settings.llm_model:
        return False, "No LLM model configured. Set LLM_MODEL or choose a model in Settings."
    if provider == "openai":
        if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value():
            return False, (
                "OpenAI API key is not configured. Set OPENAI_API_KEY in your .env file or "
                "enter it on the Settings page (kept in memory only), or switch to Ollama."
            )
    elif provider == "openai_compatible":
        if not settings.openai_base_url:
            return False, "OPENAI_BASE_URL is required for the 'openai_compatible' provider."
    elif provider == "ollama":
        if not settings.ollama_base_url:
            return False, "OLLAMA_BASE_URL is required for the 'ollama' provider."
    else:
        return False, f"Unknown LLM provider '{provider}'."
    return True, f"{provider} / {settings.llm_model}"


def _supports_temperature(model: str) -> bool:
    name = model.lower()
    return not (name.startswith(("o1", "o3", "o4")) or name.startswith("gpt-5"))


def build_chat_model(settings: Settings) -> ChatModel:
    """Instantiate the LangChain chat model for the configured provider."""
    ok, message = check_llm_configuration(settings)
    if not ok:
        raise LLMConfigurationError(message)
    provider = settings.llm_provider
    if provider in ("openai", "openai_compatible"):
        from langchain_openai import ChatOpenAI

        api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else "not-needed"
        kwargs: dict[str, Any] = {
            "model": settings.llm_model,
            "api_key": api_key,
            "timeout": settings.llm_timeout_seconds,
            "max_retries": settings.llm_max_retries,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        if _supports_temperature(settings.llm_model):
            kwargs["temperature"] = settings.llm_temperature
        return ChatOpenAI(**kwargs)
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        client_kwargs={"timeout": settings.llm_timeout_seconds},
    )


BASE_SYSTEM_RULES = (
    "You are part of an evidence-based research system. Never invent facts, sources, "
    "citations, URLs or page numbers. Only cite evidence IDs that appear in the provided "
    "evidence. If the evidence is insufficient, say so explicitly.\n" + UNTRUSTED_CONTENT_POLICY
)


class LLMService:
    """High-level text / JSON completion API used by agents and chat."""

    def __init__(self, settings: Settings | None = None, model: ChatModel | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = model

    @property
    def model(self) -> ChatModel:
        if self._model is None:
            self._model = build_chat_model(self.settings)
        return self._model

    @property
    def description(self) -> str:
        return f"{self.settings.llm_provider}:{self.settings.llm_model}"

    def complete(self, system: str, user: str, *, agent: str = "llm") -> str:
        """Return the model's text reply. Raises ``LLMError`` subclasses on failure."""
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [SystemMessage(content=f"{BASE_SYSTEM_RULES}\n\n{system}"), HumanMessage(content=user)]
        try:
            response = self.model.invoke(messages)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalise provider errors
            logger.error("[%s] LLM call failed: %s", agent, redact(f"{type(exc).__name__}: {exc}"))
            raise LLMProviderError(
                f"LLM provider '{self.settings.llm_provider}' failed: {type(exc).__name__}: {redact(str(exc))[:300]}"
            ) from exc
        content = getattr(response, "content", response)
        if isinstance(content, list):  # some providers return content blocks
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        text = str(content or "").strip()
        if not text:
            raise LLMProviderError(f"[{agent}] The LLM returned an empty response.")
        return text

    def complete_json(self, system: str, user: str, *, agent: str = "llm", retries: int = 1) -> dict[str, Any]:
        """Return a JSON object from the model, retrying once with a stricter instruction."""
        instruction = "\n\nRespond with a single valid JSON object only. No markdown fences, no commentary."
        last_error: Exception | None = None
        prompt = user
        for attempt in range(retries + 1):
            text = self.complete(system + instruction, prompt, agent=agent)
            try:
                data = extract_json(text)
                if isinstance(data, dict):
                    return data
                last_error = ValueError("Top-level JSON value is not an object")
            except ValueError as exc:
                last_error = exc
            logger.warning("[%s] Invalid JSON from LLM (attempt %d): %s", agent, attempt + 1, last_error)
            prompt = (
                f"{user}\n\nYour previous reply was not a valid JSON object ({last_error}). "
                "Return ONLY the JSON object."
            )
        raise LLMProviderError(f"[{agent}] LLM did not return valid JSON: {last_error}")
