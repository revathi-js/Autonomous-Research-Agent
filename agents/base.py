"""Shared agent infrastructure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.core.config import Settings
from rag.retriever import Retriever
from services.llm_service import LLMService
from services.web_search import WebSearchClient
from workflows.state import ResearchState


@dataclass
class AgentContext:
    """Dependencies available to every agent (injected, so tests can mock them)."""

    settings: Settings
    llm: LLMService
    retriever: Retriever | None = None
    web_client: WebSearchClient | None = None
    available_documents: list[dict[str, Any]] = field(default_factory=list)  # [{id, filename}]


@dataclass
class AgentResult:
    """What an agent hands back to the workflow."""

    update: dict[str, Any]
    summary: str
    status: str = "completed"  # completed | skipped


class AgentSkipped(Exception):
    """Raised by an agent that has nothing to do; carries a human-readable reason."""


class BaseAgent:
    name: str = "agent"
    description: str = ""

    def __init__(self, context: AgentContext) -> None:
        self.ctx = context

    def run(self, state: ResearchState) -> AgentResult:  # pragma: no cover - interface
        raise NotImplementedError
