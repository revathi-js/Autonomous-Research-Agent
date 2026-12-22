"""FastAPI endpoint tests (TestClient; background tasks run in-process)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import SOLAR_TEXT, ScriptedLLM


@pytest.fixture()
def client(app_env):
    from main import create_app

    with TestClient(create_app()) as c:
        yield c


def _upload(client, name, content: bytes, mime="text/plain"):
    return client.post("/api/documents/upload", files={"file": (name, content, mime)})


def _wait_processed(client, doc_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["processing_status"] in ("completed", "failed"):
            return doc
        time.sleep(0.1)
    raise AssertionError("document not processed")


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["llm_ready"] is False and body["web_ready"] is False


def test_document_lifecycle(client, sample_files):
    res = _upload(client, "solar.txt", SOLAR_TEXT.encode())
    assert res.status_code == 201, res.text
    doc_id = res.json()["document"]["id"]
    doc = _wait_processed(client, doc_id)
    assert doc["processing_status"] == "completed" and doc["chunk_count"] >= 1

    pdf = _upload(client, "report.pdf", sample_files["pdf"].read_bytes(), "application/pdf")
    assert pdf.status_code == 201
    assert _wait_processed(client, pdf.json()["document"]["id"])["page_count"] == 2

    docx = _upload(client, "notes.docx", sample_files["docx"].read_bytes(), "application/octet-stream")
    assert docx.status_code == 201

    dup = _upload(client, "copy.txt", SOLAR_TEXT.encode())
    assert dup.status_code == 409 and dup.json()["document"]["id"] == doc_id

    listing = client.get("/api/documents", params={"search": "solar"}).json()
    assert listing["total"] == 1

    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_invalid_uploads(client):
    assert _upload(client, "evil.exe", b"MZ\x90\x00").status_code == 422
    assert _upload(client, "empty.txt", b"").status_code == 422
    assert _upload(client, "fake.pdf", b"hello").status_code == 422
    res = _upload(client, "../../secret.txt", b"safe content about traversal")
    assert res.status_code == 201
    from backend.core.config import get_settings

    stored = client.get(f"/api/documents/{res.json()['document']['id']}").json()
    assert stored["filename"] == "secret.txt"
    assert all(p.parent == get_settings().upload_dir for p in get_settings().upload_dir.glob("*secret*"))


def test_search_endpoint(client):
    doc_id = _upload(client, "solar.txt", SOLAR_TEXT.encode()).json()["document"]["id"]
    _wait_processed(client, doc_id)
    for mode in ("semantic", "keyword", "hybrid"):
        res = client.post("/api/search", json={"query": "solar panel efficiency", "mode": mode, "top_k": 3})
        assert res.status_code == 200, res.text
        assert res.json()["hits"][0]["filename"] == "solar.txt"


def test_settings_never_expose_secrets(client):
    res = client.put("/api/settings", json={"openai_api_key": "sk-test-secret-key-1234567890", "retrieval_top_k": 4})
    assert res.status_code == 200
    body = res.json()
    assert body["openai_api_key_set"] is True and body["retrieval_top_k"] == 4
    assert "sk-test" not in res.text
    assert client.put("/api/settings", json={"chunk_size": 300, "chunk_overlap": 400}).status_code == 422
    # Clear the key again
    assert client.put("/api/settings", json={"openai_api_key": ""}).json()["openai_api_key_set"] is False


def test_research_requires_llm(client):
    res = client.post("/api/research/start", json={"question": "What about solar energy?"})
    assert res.status_code == 503
    assert "API key" in res.json()["detail"]
    assert client.post("/api/research/start", json={"question": "hi"}).status_code == 422


@pytest.fixture()
def scripted_research(app_env):
    from agents.base import AgentContext
    from rag.pipeline import resolve_retriever
    from services import research_service
    from services.llm_service import LLMService

    llm = ScriptedLLM()
    research_service.set_context_factory(
        lambda settings: AgentContext(settings=settings, llm=LLMService(settings, model=llm), retriever=resolve_retriever(settings))
    )
    yield llm
    research_service.set_context_factory(None)


def test_research_end_to_end(client, scripted_research):
    doc_id = _upload(client, "solar.txt", SOLAR_TEXT.encode()).json()["document"]["id"]
    _wait_processed(client, doc_id)
    assert client.post("/api/research/start", json={"question": "Solar?", "document_ids": [999]}).status_code == 400

    res = client.post("/api/research/start", json={"question": "How efficient are solar panels?", "document_ids": [doc_id]})
    assert res.status_code == 202, res.text
    session_id = res.json()["id"]

    end = time.time() + 60
    while time.time() < end:
        status = client.get(f"/api/research/{session_id}/status").json()
        if status["status"] in ("completed", "failed", "timeout"):
            break
        time.sleep(0.2)
    assert status["status"] == "completed", status
    agents = [e["agent_name"] for e in status["executions"]]
    assert {"planner", "retrieval", "analysis", "verification", "report", "supervisor"} <= set(agents)
    assert status["progress"] == 1.0

    # SSE stream replays progress and terminates for finished sessions.
    with client.stream("GET", f"/api/research/{session_id}/events") as stream:
        body = "".join(stream.iter_text())
    assert "event: agent" in body and "event: done" in body

    session = client.get(f"/api/research/{session_id}").json()
    assert session["research_plan"]["subquestions"]
    assert session["result"]["evaluation"]["metrics"]

    report = client.get(f"/api/research/{session_id}/report").json()
    report_id = report["id"]
    assert "## 11. References" in report["report_content"]
    assert all(r["filename"] == "solar.txt" for r in report["references"])

    assert any(r["id"] == report_id for r in client.get("/api/reports").json())
    md = client.get(f"/api/reports/{report_id}/download", params={"format": "md"})
    assert md.status_code == 200 and md.headers["content-type"].startswith("text/markdown")
    pdf = client.get(f"/api/reports/{report_id}/download", params={"format": "pdf"})
    assert pdf.status_code == 200 and pdf.content[:5] == b"%PDF-"

    assert client.delete(f"/api/reports/{report_id}").status_code == 204
    assert client.get(f"/api/reports/{report_id}").status_code == 404


def test_chat_flow(client):
    from rag.pipeline import RAGPipeline
    from services import chat_service
    from services.llm_service import LLMService

    doc_id = _upload(client, "solar.txt", SOLAR_TEXT.encode()).json()["document"]["id"]
    _wait_processed(client, doc_id)
    assert client.post("/api/chat", json={"message": "hello"}).status_code == 503  # no LLM configured

    llm = ScriptedLLM()
    chat_service.set_pipeline_factory(lambda: RAGPipeline(llm=LLMService(model=llm)))
    try:
        first = client.post("/api/chat", json={"message": "What do solar panels do?"})
        assert first.status_code == 200, first.text
        body = first.json()
        assert "[D1]" in body["answer"] and "D777" in body["invalid_citations"]
        assert body["sources"][0]["filename"] == "solar.txt"
        sid = body["session_id"]

        follow = client.post("/api/chat", json={"message": "And how efficient are they?", "session_id": sid}).json()
        assert follow["standalone_query"] == "solar panel efficiency follow-up"  # query rewriting used history

        history = client.get(f"/api/chat/{sid}/history").json()
        assert [m["role"] for m in history["messages"]] == ["user", "assistant", "user", "assistant"]
        assert client.delete(f"/api/chat/{sid}/history").status_code == 204
        assert client.get(f"/api/chat/{sid}/history").json()["messages"] == []
        assert client.post("/api/chat", json={"message": "x", "session_id": 9999}).status_code == 404
    finally:
        chat_service.set_pipeline_factory(None)


def test_api_key_protection(app_env, monkeypatch):
    from backend.core import config
    from main import create_app

    monkeypatch.setenv("APP_API_KEY", "super-secret-app-key")
    config.get_base_settings.cache_clear()
    with TestClient(create_app()) as c:
        assert c.get("/api/health").status_code == 200  # public
        assert c.get("/api/documents").status_code == 401
        assert c.get("/api/documents", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/api/documents", headers={"X-API-Key": "super-secret-app-key"}).status_code == 200
