"""Optional external web search through legitimate search APIs (Tavily or Brave).

If no provider is configured the client reports that clearly; it never returns
made-up results.
"""

from __future__ import annotations

from typing import Any

import requests

from backend.core.config import Settings
from backend.core.logging_config import get_logger, redact

logger = get_logger(__name__)


class WebSearchError(RuntimeError):
    """Raised when the web search provider fails."""


class WebSearchNotConfigured(WebSearchError):
    """Raised when web search is requested but no provider/key is configured."""


def web_search_status(settings: Settings) -> tuple[bool, str]:
    """Return ``(available, message)`` for the configured web search provider."""
    provider = settings.web_search_provider
    if provider == "none":
        return False, "No web search provider selected (WEB_SEARCH_PROVIDER=none)."
    if provider == "tavily" and not (settings.tavily_api_key and settings.tavily_api_key.get_secret_value()):
        return False, "Tavily selected but TAVILY_API_KEY is not set."
    if provider == "brave" and not (settings.brave_api_key and settings.brave_api_key.get_secret_value()):
        return False, "Brave selected but BRAVE_API_KEY is not set."
    return True, f"Web search via {provider}."


class WebSearchClient:
    def __init__(self, settings: Settings, session: requests.Session | None = None) -> None:
        self.settings = settings
        self.session = session or requests.Session()

    @property
    def provider(self) -> str:
        return self.settings.web_search_provider

    def search(self, query: str, max_results: int | None = None) -> list[dict[str, Any]]:
        available, message = web_search_status(self.settings)
        if not available:
            raise WebSearchNotConfigured(message)
        limit = max_results or self.settings.web_max_results
        try:
            if self.provider == "tavily":
                return self._tavily(query, limit)
            return self._brave(query, limit)
        except requests.RequestException as exc:
            raise WebSearchError(f"{self.provider} search failed: {redact(str(exc))[:200]}") from exc

    def _tavily(self, query: str, limit: int) -> list[dict[str, Any]]:
        key = self.settings.tavily_api_key.get_secret_value()  # type: ignore[union-attr]
        response = self.session.post(
            "https://api.tavily.com/search",
            json={"query": query, "max_results": limit, "search_depth": "basic", "include_answer": False},
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            timeout=self.settings.web_request_timeout_seconds,
        )
        response.raise_for_status()
        results = []
        for item in response.json().get("results", [])[:limit]:
            if not item.get("url"):
                continue
            results.append(
                {
                    "title": item.get("title") or item["url"],
                    "url": item["url"],
                    "content": item.get("content") or "",
                    "score": item.get("score"),
                    "provider": "tavily",
                }
            )
        return results

    def _brave(self, query: str, limit: int) -> list[dict[str, Any]]:
        key = self.settings.brave_api_key.get_secret_value()  # type: ignore[union-attr]
        response = self.session.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": limit},
            headers={"Accept": "application/json", "X-Subscription-Token": key},
            timeout=self.settings.web_request_timeout_seconds,
        )
        response.raise_for_status()
        results = []
        for item in (response.json().get("web") or {}).get("results", [])[:limit]:
            if not item.get("url"):
                continue
            snippets = [item.get("description") or ""] + list(item.get("extra_snippets") or [])
            results.append(
                {
                    "title": item.get("title") or item["url"],
                    "url": item["url"],
                    "content": " ".join(s for s in snippets if s),
                    "score": None,
                    "provider": "brave",
                }
            )
        return results
