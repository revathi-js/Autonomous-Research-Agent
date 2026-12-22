"""Shared pytest fixtures.

Tests never call paid APIs: a deterministic hashing embedder replaces
Sentence-Transformers (except in the explicitly marked real-model test) and a
scripted chat model replaces the LLM.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Isolate configuration before any application module reads settings.
os.environ["OPENAI_API_KEY"] = ""
os.environ["LLM_PROVIDER"] = "openai"
os.environ["WEB_SEARCH_ENABLED"] = "false"
os.environ["WEB_SEARCH_PROVIDER"] = "none"
os.environ["APP_API_KEY"] = ""
os.environ["SIMILARITY_THRESHOLD"] = "0.05"
os.environ["ENABLE_RERANKING"] = "false"


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (lexical similarity)."""

    model_name = "fake-hash-embedder"
    dim = 256

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class ScriptedLLM:
    """Chat model stand-in that answers each agent's prompt with valid structured output.

    Responses reference only evidence IDs found in the prompt, mimicking a
    well-behaved model, plus optional injected faults for negative tests.
    """

    def __init__(
        self,
        *,
        sufficient: bool = True,
        fail_agents: set[str] | None = None,
        fake_citation: bool = False,
    ) -> None:
        self.sufficient = sufficient
        self.fail_agents = fail_agents or set()
        self.fake_citation = fake_citation
        self.calls: list[str] = []

    @staticmethod
    def _ids(text: str) -> list[str]:
        return list(dict.fromkeys(re.findall(r'id="([DW]\d+)"', text)))

    def invoke(self, messages: list[Any], **_: Any) -> FakeMessage:
        system = messages[0].content
        user = messages[-1].content
        ids = self._ids(user)
        import json

        if "Research Planner Agent" in system:
            agent = "planner"
            body = {
                "objective": "Understand the topic from the documents",
                "research_type": "exploratory",
                "subquestions": ["What is solar energy efficiency?", "What are the costs of solar panels?"],
                "search_queries": ["solar panel efficiency", "solar cost per watt"],
                "needs_document_retrieval": True,
                "needs_web_research": False,
                "steps": [{"step": 1, "agent": "retrieval", "description": "Search documents"}],
            }
        elif "Analysis Agent" in system:
            agent = "analysis"
            body = {
                "key_facts": [
                    {"fact": "Solar panels convert sunlight into electricity.", "evidence_ids": ids[:1]},
                    {"fact": "Costs have fallen.", "evidence_ids": ids[:2] + ["D999"]},
                ],
                "insights": ["Adoption is driven by cost declines."],
                "comparisons": [{"aspect": "Cost", "agreements": "falling", "disagreements": "rate", "evidence_ids": ids[:2]}],
                "contradictions": [],
                "subquestion_coverage": [
                    {"subquestion": "What is solar energy efficiency?", "answered": True, "evidence_ids": ids[:1]},
                    {"subquestion": "What are the costs of solar panels?", "answered": self.sufficient, "evidence_ids": ids[1:2]},
                ],
                "information_gaps": [] if self.sufficient else ["Missing regional cost data"],
                "evidence_sufficient": self.sufficient,
                "follow_up_queries": [] if self.sufficient else [f"regional solar cost data {len(self.calls)}"],
            }
        elif "Fact Verification Agent" in system:
            agent = "verification"
            body = {
                "claims": [
                    {"claim_index": 0, "verdict": "supported", "supporting_evidence_ids": ids[:2], "rationale": "stated"},
                    {"claim_index": 1, "verdict": "supported", "supporting_evidence_ids": [], "rationale": "no ids"},
                ]
            }
        elif "Report Generation Agent" in system:
            agent = "report"
            first = ids[0] if ids else "D1"
            fake = " [D404]" if self.fake_citation else ""
            body = {
                "title": "Solar Energy Research Report",
                "executive_summary": f"Solar panels convert sunlight to electricity [{first}].{fake}",
                "key_findings": [f"Panels convert sunlight [{first}]", "Unsupported claim without citation"],
                "detailed_analysis": f"Analysis paragraph [{first}].",
                "comparison_table": {"columns": ["Aspect", "View"], "rows": [["Cost", f"Falling [{first}]"]]},
                "limitations": ["Small corpus"],
                "conclusion": f"Solar is viable [{first}].",
            }
        elif "standalone search query" in system:
            agent = "rewriter"
            self.calls.append(agent)
            return FakeMessage("solar panel efficiency follow-up")
        else:
            agent = "chat"
            first = ids[0] if ids else None
            self.calls.append(agent)
            if first is None:
                return FakeMessage("The available documents do not contain enough information.")
            return FakeMessage(f"Solar panels convert sunlight into electricity [{first}] [D777].")

        self.calls.append(agent)
        if agent in self.fail_agents:
            raise RuntimeError(f"simulated provider failure in {agent}")
        return FakeMessage(json.dumps(body))


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

SOLAR_TEXT = (
    "Solar panels convert sunlight into electricity using photovoltaic cells. "
    "Modern monocrystalline solar panel efficiency ranges from 18 to 23 percent. "
    "The cost of solar panels has fallen by more than 80 percent over the last decade, "
    "and the average cost per watt is now below one dollar in many markets."
)
WIND_TEXT = (
    "Wind turbines generate electricity from moving air. Offshore wind farms produce more energy "
    "because wind speeds at sea are higher and more consistent. Turbine capacity factors range "
    "from 25 to 45 percent."
)


@pytest.fixture()
def app_env(tmp_path, monkeypatch):
    """Fresh data directory, database, vector store and runtime settings per test."""
    from backend.core import config
    from backend.database import database
    from rag import pipeline
    from rag.vector_store import reset_store_cache

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    config.get_base_settings.cache_clear()
    config.runtime_settings.reset_for_tests()
    settings = config.get_settings()
    database.init_engine(settings.effective_database_url)
    database.init_db()
    reset_store_cache()
    pipeline.reset_pipeline_caches()
    embedder = FakeEmbedder()
    pipeline.set_embedder_override(lambda _name: embedder)
    yield settings
    pipeline.set_embedder_override(None)
    pipeline.reset_pipeline_caches()
    reset_store_cache()
    if database._engine is not None:
        database._engine.dispose()
    config.runtime_settings.reset_for_tests()
    config.get_base_settings.cache_clear()


@pytest.fixture()
def sample_files(tmp_path) -> dict[str, Path]:
    """Create sample PDF, DOCX, TXT and MD files."""
    import docx
    from fpdf import FPDF

    folder = tmp_path / "samples"
    folder.mkdir()

    pdf = FPDF()
    for text in (SOLAR_TEXT, WIND_TEXT):
        pdf.add_page()
        pdf.set_font("helvetica", size=11)
        pdf.multi_cell(0, 6, text)
    pdf_path = folder / "energy_report.pdf"
    pdf.output(str(pdf_path))

    document = docx.Document()
    document.add_heading("Solar Overview", level=1)
    document.add_paragraph(SOLAR_TEXT)
    document.add_heading("Wind Overview", level=1)
    document.add_paragraph(WIND_TEXT)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Source", "Efficiency"
    table.cell(1, 0).text, table.cell(1, 1).text = "Solar", "18-23%"
    docx_path = folder / "energy_notes.docx"
    document.save(str(docx_path))

    txt_path = folder / "solar.txt"
    txt_path.write_text(SOLAR_TEXT, encoding="utf-8")
    md_path = folder / "wind.md"
    md_path.write_text(f"# Wind Energy\n\n{WIND_TEXT}\n\n## Offshore\n\nOffshore wind is growing quickly.\n", encoding="utf-8")
    return {"pdf": pdf_path, "docx": docx_path, "txt": txt_path, "md": md_path}


@pytest.fixture()
def indexed_store(app_env, sample_files):
    """Vector store with the sample TXT (doc 1) and MD (doc 2) ingested."""
    from rag.pipeline import IngestionPipeline, resolve_store

    store = resolve_store(app_env)
    pipe = IngestionPipeline(app_env, store)
    pipe.ingest(document_id=1, path=sample_files["txt"], file_type="txt", filename="solar.txt")
    pipe.ingest(document_id=2, path=sample_files["md"], file_type="md", filename="wind.md")
    return store
