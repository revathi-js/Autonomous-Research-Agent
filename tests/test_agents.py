"""Agent-level tests with a scripted LLM (no paid API calls)."""

from __future__ import annotations

import time

import pytest

from agents.analysis_agent import AnalysisAgent, normalise_analysis
from agents.base import AgentContext, AgentSkipped
from agents.planner_agent import PlannerAgent
from agents.report_agent import ReportAgent
from agents.retrieval_agent import RetrievalAgent
from agents.verification_agent import VerificationAgent, confidence_label
from agents.web_research_agent import WebResearchAgent
from rag.retriever import Retriever
from services.llm_service import LLMConfigurationError, LLMProviderError, LLMService, build_chat_model
from tests.conftest import ScriptedLLM
from utils.helpers import extract_json
from workflows.state import initial_state


def _state(**overrides):
    now = time.time()
    state = initial_state(session_id=1, question="How efficient and affordable are solar panels?", started_at=now, deadline=now + 300)
    state.update(overrides)
    return state


def _ctx(settings, store=None, llm=None):
    return AgentContext(
        settings=settings,
        llm=LLMService(settings, model=llm or ScriptedLLM()),
        retriever=Retriever(store) if store is not None else None,
        available_documents=[{"id": 1, "filename": "solar.txt"}, {"id": 2, "filename": "wind.md"}],
    )


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_missing_api_key_raises_configuration_error(app_env):
    assert app_env.llm_provider == "openai"
    with pytest.raises(LLMConfigurationError, match="API key"):
        build_chat_model(app_env)
    with pytest.raises(LLMConfigurationError):
        LLMService(app_env).complete("sys", "hi")


def test_provider_failure_raises_provider_error(app_env):
    llm = LLMService(app_env, model=ScriptedLLM(fail_agents={"planner"}))
    with pytest.raises(LLMProviderError, match="simulated provider failure"):
        llm.complete("You are the Research Planner Agent", "q")


def test_planner_agent(app_env):
    result = PlannerAgent(_ctx(app_env)).run(_state())
    plan = result.update["plan"]
    assert plan["source"] == "llm"
    assert len(plan["subquestions"]) == 2
    assert plan["search_queries"][0] == "How efficient and affordable are solar panels?"
    assert plan["needs_web_research"] is False  # web not enabled
    assert result.update["pending_queries"]


def test_retrieval_agent_collects_evidence(indexed_store, app_env):
    agent = RetrievalAgent(_ctx(app_env, indexed_store))
    result = agent.run(_state(pending_queries=["solar panel efficiency", "offshore wind"]))
    evidence = result.update["evidence"]
    assert evidence and evidence[0]["evidence_id"] == "D1"
    assert {e["filename"] for e in evidence} >= {"solar.txt", "wind.md"}
    assert all(e["source_type"] == "document" for e in evidence)
    # Second run with the same queries adds nothing new.
    with pytest.raises(AgentSkipped):
        agent.run(_state(pending_queries=["solar panel efficiency"], executed_queries=["solar panel efficiency"]))


def test_retrieval_agent_skips_without_documents(app_env):
    from rag.pipeline import resolve_store

    agent = RetrievalAgent(_ctx(app_env, resolve_store(app_env)))
    with pytest.raises(AgentSkipped, match="No documents"):
        agent.run(_state(pending_queries=["anything"]))


def test_web_agent_never_pretends(app_env):
    agent = WebResearchAgent(_ctx(app_env))
    with pytest.raises(AgentSkipped, match="disabled"):
        agent.run(_state(web_enabled=False))
    with pytest.raises(AgentSkipped, match="unavailable"):
        agent.run(_state(web_enabled=True))  # no provider configured


def test_web_agent_with_mocked_provider(app_env):
    from pydantic import SecretStr

    settings = app_env.model_copy(
        update={"web_search_provider": "tavily", "tavily_api_key": SecretStr("tvly-test-key-123456")}
    )

    class FakeClient:
        provider = "tavily"

        def search(self, query, max_results=None):
            return [{"title": "Solar news", "url": "https://example.org/solar", "content": "Solar grew 20%.", "provider": "tavily"}]

    ctx = _ctx(settings)
    ctx.web_client = FakeClient()  # type: ignore[assignment]
    result = WebResearchAgent(ctx).run(_state(web_enabled=True, search_queries=["solar growth"]))
    web = result.update["web_evidence"]
    assert len(web) == 1 and web[0]["evidence_id"] == "W1" and web[0]["source_type"] == "web"
    assert web[0]["url"] == "https://example.org/solar"


def test_analysis_filters_unknown_evidence_ids(indexed_store, app_env):
    ctx = _ctx(app_env, indexed_store)
    evidence = RetrievalAgent(ctx).run(_state(pending_queries=["solar panel efficiency"])).update["evidence"]
    result = AnalysisAgent(ctx).run(_state(evidence=evidence))
    analysis = result.update["analysis"]
    all_ids = {i for f in analysis["key_facts"] for i in f["evidence_ids"]}
    assert "D999" not in all_ids
    assert analysis["evidence_sufficient"] is True


def test_analysis_skips_without_evidence(app_env):
    with pytest.raises(AgentSkipped):
        AnalysisAgent(_ctx(app_env)).run(_state())


def test_verification_downgrades_supported_without_evidence(indexed_store, app_env):
    ctx = _ctx(app_env, indexed_store)
    evidence = RetrievalAgent(ctx).run(_state(pending_queries=["solar panel efficiency"])).update["evidence"]
    analysis = normalise_analysis(
        {"key_facts": [{"fact": "A", "evidence_ids": ["D1"]}, {"fact": "B", "evidence_ids": ["D1"]}]}, evidence
    )
    result = VerificationAgent(ctx).run(_state(evidence=evidence, analysis=analysis))
    claims = result.update["verification"]["claims"]
    assert claims[0]["verdict"] == "supported"
    assert claims[1]["verdict"] == "unsupported"  # "supported" with no evidence IDs is downgraded
    assert claims[1]["confidence"] == "low"


def test_confidence_labels():
    assert confidence_label("supported", 2, 0) == "high"
    assert confidence_label("supported", 1, 0) == "medium"
    assert confidence_label("partially_supported", 1, 0) == "low"
    assert confidence_label("conflicting", 3, 1) == "low"


def test_report_agent_has_no_fabricated_references(indexed_store, app_env):
    ctx = _ctx(app_env, indexed_store, ScriptedLLM(fake_citation=True))
    evidence = RetrievalAgent(ctx).run(_state(pending_queries=["solar panel efficiency"])).update["evidence"]
    report = ReportAgent(ctx).run(_state(evidence=evidence)).update["report"]
    md = report["markdown"]
    assert "D404" in report["invalid_citations"]
    assert "[D404]" not in md
    known = {e["evidence_id"] for e in evidence}
    assert {r["evidence_id"] for r in report["references"]} <= known
    for heading in ("Executive Summary", "Research Objective", "Research Questions", "Methodology", "Key Findings",
                    "Detailed Analysis", "Comparison of Findings", "Evidence and Citations", "Limitations",
                    "Conclusion", "References"):
        assert heading in md


def test_report_agent_without_evidence_is_honest(app_env):
    llm = ScriptedLLM()
    report = ReportAgent(_ctx(app_env, llm=llm)).run(_state()).update["report"]
    assert "No relevant evidence" in report["markdown"]
    assert report["references"] == []
    assert llm.calls == []  # no LLM call when there is nothing to report on
