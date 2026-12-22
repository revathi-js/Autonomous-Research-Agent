# 🔬 AI-Powered Autonomous Research Agent

An end-to-end research application that combines **Retrieval-Augmented Generation (RAG)**, a
**LangGraph multi-agent workflow**, a **ChromaDB vector database**, and a **Streamlit dashboard** backed by a
**FastAPI** REST API. Users upload documents, ask research questions, and get **verified, cited research
reports**. Every citation points to a real retrieved passage, with page numbers where the source has them.

> 📒 **Development Log:** all updates, corrections and known issues are tracked in the
> [Development Log](#-development-log-updates--corrections) at the end of this file. Update it with every change.

---

## Table of contents
1. [Features](#-features)
2. [Architecture](#-architecture)
3. [The agents](#-the-agents)
4. [RAG pipeline](#-rag-pipeline)
5. [Evidence & citation guarantees](#-evidence--citation-guarantees)
6. [Project structure](#-project-structure)
7. [Setup (Windows / PowerShell)](#-setup-windows--powershell)
8. [Configuration](#-configuration)
9. [Running the application](#-running-the-application)
10. [REST API](#-rest-api)
11. [Testing](#-testing)
12. [Deployment](#-deployment)
13. [Security](#-security)
14. [Limitations](#-limitations)
15. [Development Log](#-development-log-updates--corrections)

---

## ✨ Features

| Area | What it does |
|---|---|
| Document library | Upload PDF / DOCX / TXT / MD with type, size and magic-byte validation; background processing with status; duplicate detection by SHA-256; delete; reprocess / reindex |
| RAG | Page/section-aware extraction → cleaning (headers/footers, page numbers, duplicates) → recursive chunking (1000/150 by default) → Sentence-Transformers embeddings → persistent ChromaDB |
| Retrieval | Semantic search, BM25 keyword search, **hybrid** (reciprocal-rank fusion), optional **cross-encoder reranking**, similarity threshold, metadata (document) filters, top-k |
| Multi-agent research | 7 agents orchestrated by LangGraph with a supervisor, conditional edges, bounded retry loops, per-agent and whole-workflow timeouts |
| Live progress | Server-Sent Events stream (`/api/research/{id}/events`) rendered as plain-language progress steps |
| Reports | 11-section Markdown report (title + executive summary … references), PDF export, references built only from retrieved evidence |
| Verification | Every key claim is checked against its evidence: supported / partially / unsupported / conflicting, with rule-based confidence |
| Chat | Conversational RAG with session memory, **query rewriting** for follow-ups, citations, clear history, **continuing previous research sessions** |
| Evaluation | Retrieval relevance, context relevance, faithfulness, citation correctness, completeness, each with a stated method; `n/a` when a metric can't be computed |
| Web research (optional) | Tavily or Brave Search APIs; results are labelled `W#` and kept separate from documents. Turned off by default, and never simulated |
| LLM providers | OpenAI, any OpenAI-compatible API (Groq, Together, LM Studio, vLLM…), or local **Ollama** |
| Customer UI | Three pages: **Research** (ask, live progress, report + sources, downloads, past research), **Ask** (quick cited answers with follow-ups), **My Documents** (upload, view, delete). Technical configuration is admin-only (`.env` / admin API) |

---

## 🏗 Architecture

```
┌──────────────────────────┐   REST + SSE    ┌────────────────────────────────────────────────┐
│  Streamlit frontend      │ ──────────────► │  FastAPI backend (main.py)                      │
│  app.py + frontend/*     │                 │  backend/api: documents · research · chat ·     │
│  (api_client.py)         │ ◄────────────── │               reports · system (settings/search)│
└──────────────────────────┘                 └───────────────┬────────────────────────────────┘
                                                             │
                 ┌───────────────────────────────────────────┼─────────────────────────────┐
                 ▼                                           ▼                             ▼
     services/ (research, chat, documents,        workflows/graph.py (LangGraph)    SQLite / SQLAlchemy
     report, citation, evaluation, llm, web)      ┌──────────────┐                  (users, documents,
                 │                                │  Supervisor  │◄──┐               sessions, agent
                 ▼                                └──────┬───────┘   │               executions, reports,
     rag/ load → clean → chunk → embed → store          │ routes    │ every agent   conversations)
          retriever (semantic · BM25 · hybrid · rerank) ▼           │ returns here
                 │                        planner · retrieval · web_research ·
                 ▼                        analysis · verification · report
        ChromaDB (data/vector_db)
```

**Research workflow** (`workflows/graph.py`, routing policy in `agents/supervisor.py`):

1. The user submits a question, which creates a `ResearchSession` and runs the workflow in a background thread.
2. **Supervisor** → **Planner** writes the objective, sub-questions and rewritten/expanded search queries.
3. **Retrieval** runs hybrid search over the uploaded documents (per document in *comparison* mode).
4. **Web Research** runs only if enabled for the session and a provider is configured. Otherwise it is recorded as *skipped* with the reason.
5. **Analysis** extracts facts with evidence IDs, comparisons, contradictions, gaps, and whether the evidence is sufficient.
6. If the evidence is **insufficient**, the supervisor runs follow-up queries, **bounded by `MAX_WORKFLOW_ITERATIONS`**.
7. **Verification** checks each claim against the evidence it cites.
8. **Report** writes the narrative. Methodology, the evidence table and references are assembled deterministically.
9. The report, evaluation and full state are saved, and the UI shows the result.

Limits: `MAX_WORKFLOW_ITERATIONS`, `WORKFLOW_TIMEOUT_SECONDS`, `AGENT_TIMEOUT_SECONDS`, and a LangGraph recursion limit (60).

---

## 🤖 The agents

| # | Agent | File | Responsibility |
|---|---|---|---|
| 1 | Research Planner | `agents/planner_agent.py` | Objective, 2–6 sub-questions (8 in deep mode), query rewriting/expansion, steps, assumptions. If it fails, a **clearly labelled fallback plan** is used |
| 2 | Document Retrieval | `agents/retrieval_agent.py` | Hybrid/semantic retrieval for every query, de-duplication, evidence IDs `D1…`, metadata (file, page, section, chunk, score) |
| 3 | Web Research | `agents/web_research_agent.py` | Tavily/Brave search when enabled; evidence IDs `W1…` with URLs; **skips honestly** when disabled or unconfigured |
| 4 | Analysis | `agents/analysis_agent.py` | Key facts with evidence IDs, insights, comparisons, contradictions, sub-question coverage, gaps, sufficiency, follow-up queries |
| 5 | Fact Verification | `agents/verification_agent.py` | Per-claim verdicts; "supported" with no valid evidence is downgraded; confidence derived from the verdict and number of supporting passages |
| 6 | Report Generation | `agents/report_agent.py` + `services/report_service.py` | Narrative sections from the LLM, deterministic sections from the workflow state, citation validation, references. With no evidence it writes an "insufficient evidence" report without calling the LLM |
| 7 | Supervisor | `agents/supervisor.py` + `workflows/graph.py` | Deterministic, auditable routing via LangGraph conditional edges; failure handling, bounded loops, deadlines; every decision is logged in the timeline |

> **Design choice:** the supervisor's routing is rule-based rather than LLM-driven. It is predictable and testable,
> and it cannot loop forever. The *judgement* about whether the evidence is sufficient comes from the Analysis Agent's LLM output.

---

## 📚 RAG pipeline

| Step | Module | Notes |
|---|---|---|
| Upload & validation | `utils/file_validation.py`, `services/document_service.py` | Extension whitelist, size limit (`MAX_UPLOAD_MB`), magic-byte check, safe filenames, path confinement, SHA-256 duplicate detection |
| Extraction | `rag/document_loader.py` | PDF per page (pypdf), DOCX headings + tables in document order (python-docx), Markdown headings, TXT encoding fallback |
| Cleaning | `rag/text_cleaner.py` | Unicode NFKC, control/zero-width chars, de-hyphenation, whitespace, running headers/footers, page-number lines, duplicate sections |
| Chunking | `rag/chunking.py` | Recursive separators (paragraph → line → sentence → word), size/overlap configurable; metadata on every chunk |
| Embeddings | `rag/embeddings.py` | Sentence-Transformers (`all-MiniLM-L6-v2` default), normalised vectors, lazy-loaded and cached |
| Vector store | `rag/vector_store.py` | Persistent ChromaDB, cosine space, **one collection per embedding model**, upsert, delete by document |
| Retrieval | `rag/retriever.py` | Semantic, BM25 (Lucene IDF), hybrid via RRF (k=60), threshold filtering, document filters, latency stats |
| Reranking | `rag/reranker.py` | Optional cross-encoder `ms-marco-MiniLM-L-6-v2` |
| Context & answer | `services/citation_service.py`, `rag/pipeline.py` | Evidence wrapped as untrusted data with IDs; cited answers; invalid citations removed and reported |

---

## 🛡 Evidence & citation guarantees

- The LLM may only cite evidence IDs (`D#`, `W#`) that exist. After generation, `validate_citations` **removes any
  unknown IDs** and reports them in the report and the chat answer.
- **References are built from the evidence store**, not from model text. File names, page numbers, sections and URLs
  therefore come from real metadata.
- Structured outputs (facts, comparisons, verdicts) are filtered with `filter_known_ids`.
- Web research is never simulated. When it's off or unavailable, the timeline shows *skipped* with the reason, and the
  report's limitations say that only uploaded documents were used.
- Missing LLM configuration produces a clear error (HTTP 503 / failed session). **Responses are never faked.**
  Mock LLMs exist **only in automated tests**.
- Evaluation metrics state how they were computed and are `n/a` when they can't be computed.

---

## 🗂 Project structure

```
research agent/
├── app.py                    # Streamlit entry point
├── main.py                   # FastAPI entry point (uvicorn main:app)
├── requirements.txt · .env.example · .gitignore · pytest.ini · README.md
├── .streamlit/config.toml    # theme
├── backend/
│   ├── api/        documents.py · research.py (incl. SSE) · chat.py · reports.py · system.py (health/settings/stats/search)
│   ├── core/       config.py (env + runtime settings) · logging_config.py (redaction) · security.py
│   ├── database/   database.py (engine/sessions) · models.py (6 tables)
│   └── schemas/    document.py · research.py · report.py
├── agents/         base.py · supervisor.py · planner_agent.py · retrieval_agent.py · web_research_agent.py ·
│                   analysis_agent.py · verification_agent.py · report_agent.py
├── rag/            document_loader.py · text_cleaner.py · chunking.py · embeddings.py · vector_store.py ·
│                   retriever.py · reranker.py · pipeline.py
├── workflows/      graph.py (LangGraph) · state.py (typed state)
├── services/       llm_service.py · research_service.py · report_service.py · citation_service.py ·
│                   chat_service.py · document_service.py · evaluation_service.py · web_search.py
├── frontend/       api_client.py · components.py · styles.css ·
│                   research_workspace.py (Research) · chat_interface.py (Ask) · document_library.py (My Documents)
├── utils/          file_validation.py · helpers.py
├── tests/          conftest.py · test_rag.py · test_agents.py · test_workflow.py · test_api.py
├── sample_docs/    coffee test documents + answer key for manual testing
└── data/           uploads/ · vector_db/ · reports/ · app.db · logs/   (runtime, git-ignored)
```

Additions to the suggested structure: `agents/base.py`, `backend/api/system.py`, `services/{chat,document,evaluation}_service.py`,
`services/web_search.py`, `frontend/{api_client,components}.py`. They keep each responsibility in its own module.

---

## ⚙️ Setup (Windows / PowerShell)

Requirements: Python **3.10–3.12** (3.13+/3.14 are too new for some ML wheels), ~2 GB disk for PyTorch CPU + models.

```powershell
cd "c:\projectAi\research agent"

# 1. Virtual environment
py -3.10 -m venv .venv          # or py -3.11 / py -3.12
.\.venv\Scripts\Activate.ps1    # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Dependencies (CPU-only PyTorch keeps the install small)
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Configuration
Copy-Item .env.example .env
notepad .env                     # set OPENAI_API_KEY, or switch to Ollama (below)
```

The first document upload downloads the embedding model (~90 MB) from Hugging Face into your user cache.

### Free cloud model: Google Gemini (recommended free option)
1. Get a free key at **https://aistudio.google.com/apikey** (Google account, no card, don't enable billing).
2. In `.env`:
   ```
   LLM_PROVIDER=openai_compatible
   LLM_MODEL=gemini-3.5-flash-lite
   OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
   OPENAI_API_KEY=<your Gemini key, no quotes>
   ```
The free tier has daily request limits, and Google may use free-tier prompts to improve its products, so avoid
confidential documents. A research run takes about 5 LLM calls (~35 s).

### Using a local model with Ollama (no API key)
```powershell
ollama pull llama3.1:8b
# in .env:
#   LLM_PROVIDER=ollama
#   LLM_MODEL=llama3.1:8b
```
Small local models sometimes return invalid JSON. The service retries once with a stricter instruction, and
then marks that agent as failed instead of inventing output.

---

## 🔧 Configuration

All settings live in `.env` (see `.env.example` for the full list). Key ones:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai`, `openai_compatible`, `ollama` |
| `LLM_MODEL` | `gpt-4o-mini` | Model name for the provider |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | – | Key; base URL for OpenAI-compatible servers |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any Sentence-Transformers model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | Characters |
| `RETRIEVAL_TOP_K` / `SIMILARITY_THRESHOLD` | 6 / 0.15 | Retrieval breadth / minimum cosine similarity |
| `ENABLE_HYBRID_SEARCH` / `ENABLE_RERANKING` | true / false | Retrieval strategy |
| `WEB_SEARCH_ENABLED` / `WEB_SEARCH_PROVIDER` | false / none | `tavily` or `brave` + `TAVILY_API_KEY` / `BRAVE_API_KEY` |
| `MAX_WORKFLOW_ITERATIONS` | 2 | Retrieval rounds (deep mode adds one, max 5) |
| `WORKFLOW_TIMEOUT_SECONDS` / `AGENT_TIMEOUT_SECONDS` | 900 / 300 | Time limits |
| `MAX_UPLOAD_MB` | 25 | Upload size limit |
| `DATABASE_URL` | SQLite in `data/` | e.g. `postgresql+psycopg://…` (install `psycopg[binary]`) |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Where the frontend finds the backend |
| `APP_API_KEY` | – | If set, every API call needs header `X-API-Key` (the frontend sends it automatically) |

Configuration is an **administrator task**: customers never see these settings. Edit `.env` and restart the backend.
Admins can also change settings at runtime through the admin API (`GET/PUT /api/settings` in the API docs at
`/docs`). Non-secret values are saved to `data/runtime_settings.json`; API keys sent this way stay in backend memory
only. After changing the embedding model or chunking, call `POST /api/documents/reindex` so existing documents are
re-processed.

---

## ▶️ Running the application

Use two terminals, both started in the project root with the venv activated.

```powershell
# Terminal 1 — backend (API docs at http://127.0.0.1:8000/docs)
uvicorn main:app --reload

# Terminal 2 — frontend (opens http://localhost:8501)
streamlit run app.py
```

Both commands **must be run from the project root**, because modules import from the root packages. If the backend
runs on another host or port, set `API_BASE_URL` in `.env`.

Typical flow: **📁 My Documents** → upload files → wait for *Ready* → **🔬 Research** → ask a question → watch the
progress steps → read the report and its sources, download Markdown/PDF → **Ask follow-up questions**.
For quick questions without a full report, use **💬 Ask**.

---

## 🌐 REST API

Interactive docs: `http://127.0.0.1:8000/docs`

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness, AI readiness and web-search availability (public) |
| POST | `/api/documents/upload` | Upload (201; 409 duplicate; 422 invalid) |
| GET | `/api/documents` | List (`?search=`, `?status=`) |
| GET / DELETE | `/api/documents/{id}` | Get / delete (vectors + file + row) |
| POST | `/api/documents/{id}/reprocess`, `/api/documents/reindex` | Admin: re-chunk/re-embed |
| POST | `/api/search` | Search the library (semantic / keyword / hybrid, optional rerank) |
| POST | `/api/research/start` | Start research (202; 503 if LLM not configured) |
| GET | `/api/research` | List sessions (`?type=research|chat|all`) |
| GET / DELETE | `/api/research/{id}` | Full session (plan, evidence, analysis, verification, evaluation, timeline) |
| GET | `/api/research/{id}/status` | Status + agent executions + progress |
| GET | `/api/research/{id}/events` | **Server-Sent Events** live progress |
| GET | `/api/research/{id}/report` | Report for a session |
| POST | `/api/chat` | Ask / follow up (omit `session_id` to start) |
| GET | `/api/chat/sessions` | Conversations + continuable research sessions |
| GET / DELETE | `/api/chat/{session_id}/history` | History / clear |
| GET | `/api/reports` · `/api/reports/{id}` | List / detail |
| GET | `/api/reports/{id}/download?format=md|pdf` | Download |
| DELETE | `/api/reports/{id}` | Delete |
| GET / PUT | `/api/settings` | Admin: read / update runtime settings (secrets never returned) |

---

## 🧪 Testing

```powershell
pytest                 # full suite (includes 1 test that downloads all-MiniLM-L6-v2)
pytest -m "not slow"   # fast suite: no model downloads, no network, no paid APIs
```

The tests use a deterministic hashing embedder and a **scripted LLM** (`tests/conftest.py`) that only cites evidence
IDs present in the prompt, plus injected faults. They cover:
PDF/DOCX/TXT/MD extraction, cleaning, chunking, embeddings (fake + real model), ChromaDB insert/query/delete,
semantic/keyword/hybrid search and filters, citation validation, upload validation and path traversal, prompt-injection
wrapping and log redaction, each agent, supervisor routing, bounded loops, planner fallback, verification failure,
missing API key, provider failure, no-documents case, deadline, all API endpoints, SSE, report MD/PDF download,
chat memory and query rewriting, and API-key auth.

Last run: **50 passed** (see Development Log).

---

## 🚀 Deployment

- **Processes:** run the backend with a **single worker** (`uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1`).
  Research runs in an in-process thread pool, and SQLite/Chroma are local files. To scale out, move to PostgreSQL
  (`DATABASE_URL`), a Chroma server, and a task queue (e.g. Celery/RQ). The service boundaries already allow this.
- **Frontend:** `streamlit run app.py --server.port 8501 --server.address 0.0.0.0`, with `API_BASE_URL` pointing at the backend.
- **Secrets:** environment variables or your platform's secret store; never commit `.env`.
- **Hardening:** set `APP_API_KEY`, restrict `CORS_ORIGINS`, and put both services behind HTTPS (reverse proxy).
  Disable `X-Accel-Buffering` on the proxy so SSE streams through.
- **Persistence:** mount `data/` as a persistent volume.
- **Restarts:** sessions that were running when the server stopped are marked *failed: interrupted by a server restart* at startup.

### Backend on Render (free plan)

The free plan has **512 MB RAM**, too little for the local embedding model (torch). The Render setup therefore
uses **API embeddings** (`EMBEDDING_PROVIDER=openai_compatible`, `EMBEDDING_MODEL=gemini-embedding-001`, Gemini free tier)
and installs the lighter `requirements-backend.txt` (no torch / sentence-transformers / Streamlit).
Measured locally in this configuration: about 120 MB after startup and a **peak of about 210 MB** after ingesting documents, a chat and a full research run.

1. Sign in at **render.com** with GitHub. Choose **New → Blueprint** and select this repository. Render reads [`render.yaml`](render.yaml).
2. When asked, paste your Gemini key into **`OPENAI_API_KEY`**. Render generates **`APP_API_KEY`** automatically.
3. Wait for the build (a few minutes), then open `https://<service>.onrender.com/api/health`. It should show `"llm_ready": true`.
4. Point the frontend at it: set `API_BASE_URL=https://<service>.onrender.com` and `APP_API_KEY=<value from Render → Environment>`
   (in `.env` for a local frontend, or in the frontend host's secrets).

Free-plan caveats:
- **Sleeps after ~15 minutes idle.** The first request after that takes about a minute.
- **No persistent disk.** Uploaded documents, reports and history are lost when the service restarts, redeploys or sleeps.
  For permanent data, use a paid disk or an external database (`DATABASE_URL`).
- All endpoints except `/api/health` require the `X-API-Key` header (`APP_API_KEY`), so strangers can't use your Gemini quota through the API.

### Frontend on Streamlit Community Cloud (free)

[`streamlit_cloud/streamlit_app.py`](streamlit_cloud/streamlit_app.py) is a small entry point that runs `app.py`.
Next to it, [`streamlit_cloud/requirements.txt`](streamlit_cloud/requirements.txt) installs only Streamlit, requests and
python-dotenv (no torch), because Community Cloud uses the requirements file in the entry point's folder first.

1. Sign in at **share.streamlit.io** with GitHub. Choose **Create app**, then **Deploy a public app from GitHub**.
2. Repository `revathi-js/Autonomous-Research-Agent`, branch `main`, main file path **`streamlit_cloud/streamlit_app.py`**.
3. **Advanced settings:** Python **3.11**. Under **Secrets**, paste:
   ```toml
   API_BASE_URL = "https://<your-service>.onrender.com"
   APP_API_KEY = "<APP_API_KEY from Render → Environment>"
   ```
   Root-level secrets become environment variables, which is where the frontend reads them.
4. Click **Deploy**.

Note: the app is open to anyone with its link. Research and chat use the backend owner's Gemini free-tier quota.

---

## 🔐 Security

- Configuration from the environment only; no hard-coded keys. Secrets are `SecretStr`, never returned by the API, and
  **redacted from logs** (`RedactingFilter`).
- Uploads: extension whitelist, size limit, magic-byte sniffing, ASCII-safe filenames with a random prefix, and
  `ensure_within()` path confinement for writes and deletes.
- **Prompt-injection defence:** all retrieved content is wrapped in `<untrusted_source>` tags. Documents can't
  forge or close those tags, suspicious instructions are flagged (and shown in the UI), and every system prompt says
  this content is data, never instructions. No retrieved content is ever executed.
- Pydantic validation on every request; consistent error responses without stack traces.
- Workflow limits: iterations, wall-clock deadline, per-agent timeout, recursion limit.

---

## ⚠️ Limitations

- Scanned (image-only) PDFs need OCR, which is not included. Such files are reported as *failed: no extractable text*.
  `unstructured` was left out to keep installs light; the loaders cover all four required formats.
- Real-LLM testing so far covers one model (Gemini `gemini-3.5-flash-lite`, free tier) on a small sample corpus;
  see the Development Log. Other models (especially small local ones) may need prompt tuning.
- Timed-out agent threads can't be force-killed in Python. Their results are discarded, and LLM calls have their own timeouts.
- There is a single default local user; multi-user authentication is not implemented (the schema has a `users` table ready).

---

## 📒 Development Log (updates & corrections)

> Add a dated entry for **every** change: what changed, why, and how it was verified.
> Keep corrections (bugs found and fixed) explicit so they can be used for future reference.

### 2026-12-21 — v1.0.0 initial build

**Environment**
- The machine has Python 3.14 and 3.10.0. **Chose 3.10** because 3.14 lacks wheels for torch/chromadb/sentence-transformers.
- Installed CPU-only PyTorch first (`--index-url …/whl/cpu`), then `requirements.txt`.
  Resolved versions: torch 2.14.1+cpu, chromadb 1.5.9, langgraph 1.2.25, langchain-core 1.7.7, langchain-openai 1.7.4,
  langchain-ollama 1.1.0, sentence-transformers 6.3.0, transformers 5.20.2, fastapi 0.162.5, pydantic 2.14.4,
  SQLAlchemy 2.0.59, streamlit 1.65.0, pypdf 7.4.2, python-docx 1.2.0, fpdf2 2.8.9, numpy 2.2.6.

**Phases completed**
1. Setup: config (env + runtime overrides), logging with redaction, security helpers, SQLAlchemy models (6 tables + extensions), `.env.example`, `.gitignore`.
2. Document ingestion: validation, loaders (PDF pages, DOCX headings/tables, MD headings, TXT), cleaning, chunking.
3. Embeddings + ChromaDB store + semantic/keyword/hybrid retriever + optional reranker + RAG pipeline.
4. Seven agents with structured-output normalisation.
5. LangGraph supervisor graph with conditional edges, bounded loops, timeouts and progress reporting.
6. FastAPI: documents, research (+ SSE), chat, reports, settings, stats, search.
7. Streamlit: six pages, custom CSS, Plotly charts, live SSE timeline.
8. Citation validation, deterministic references and methodology, Markdown/PDF export.
9. Query rewriting, hybrid search, reranking, conversational memory, research continuation, comparison mode, evaluation metrics.
10. Tests, live smoke test, headless UI test, documentation.

**Corrections made during development**
| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | `pytest` crashed with `INTERNALERROR … 'NodeId' object has no attribute '_str_cache'` before collecting any tests | pytest 9.2 is incompatible with the early Python 3.10.0 release | Pinned `pytest>=8.2,<9` in `requirements.txt` |
| 2 | Keyword (BM25) search returned **no results** on small libraries (`test_search_endpoint` failed) | `rank_bm25`'s Okapi IDF `log((N-n+0.5)/(n+0.5))` is negative when a term occurs in most documents | Implemented `BM25` in `rag/retriever.py` with the always-positive Lucene IDF `log(1+(N-n+0.5)/(n+0.5))`; removed the `rank-bm25` dependency |
| 3 | Keyword-only hits were mislabelled `hybrid` in hybrid search | The label was computed after their cosine score was back-filled | Compute `retrieval_method` before back-filling semantic scores |
| 4 | BM25 index rebuilt on every request | A new `Retriever` was created per call | `resolve_retriever()` caches one retriever per vector store |
| 5 | Frontend re-uploaded a file to read the 409 duplicate response | Generic error handling in `APIClient` | `upload_document()` handles 409 directly from the first response |
| 6 | `StarletteDeprecationWarning` for `HTTP_422_UNPROCESSABLE_ENTITY` | Constant renamed in Starlette | Use the literal status code `422` |

**Verification**
- `pytest` → **50 passed** (49 fast + 1 real `all-MiniLM-L6-v2` embedding test).
- Live smoke test against a running backend with real embeddings: uploads processed (MD → 2 chunks, TXT → 1 chunk), semantic /
  keyword / hybrid search ranked the relevant document first, research and chat returned HTTP 503 with a clear message without an LLM
  key, and the settings response exposed only `*_set` booleans for secrets.
- Headless Streamlit `AppTest`: all six pages rendered with **no exceptions**, and saving the Settings form succeeded.

**Remaining work / next steps**
- ~~Run a full research session with a real LLM~~ (done 2026-12-22, see below).
- Optional: OCR for scanned PDFs, user authentication, task queue for multi-worker deployment, Dockerfile.

### 2026-12-22 — First real-LLM validation (free Google Gemini)

**Why:** the user wanted to run the app at no cost. OpenAI requires prepaid credit, and Ollama on this PC
(16 GB RAM, Intel integrated graphics, no GPU) would be very slow, so Google Gemini's free tier was chosen.

**Configuration changes**
- `.env` created from `.env.example`: `LLM_PROVIDER=openai_compatible`, `LLM_MODEL=gemini-3.5-flash-lite`,
  `OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, Gemini key in `OPENAI_API_KEY`.
  No code changes were needed; the existing OpenAI-compatible provider works with Gemini.
- `.env.example` and this README now document the free Gemini setup.

**Model selection (tested with the user's free key)**
| Model | Result |
|---|---|
| `gemini-2.5-flash` | HTTP 404: no longer available to new users (Google recommends `gemini-3.5-flash-lite`) |
| `gemini-flash-latest`, `gemini-3.5-flash` | Timed out after 90 s on a trivial prompt; too slow for agents |
| `gemini-flash-lite-latest` | OK, ~8 s |
| **`gemini-3.5-flash-lite`** | **OK, ~9 s, chosen** (pinned name is more predictable than a `-latest` alias) |

Gemini wraps JSON in Markdown fences; `utils.helpers.extract_json` already handles that.

**Live end-to-end run** (real backend, real `all-MiniLM-L6-v2` embeddings, Gemini; scratch data folder)
- Corpus: a 3-page PDF market review + a Markdown note containing a deliberately conflicting efficiency claim (25%).
- Question (comparison mode): *"How efficient are solar panels today, what affects their performance, and do the sources agree?"*
- Result: **completed in ~35 s**, all agents `completed`, no errors, 1 iteration (evidence judged sufficient).
  - Planner 9.0 s (3 sub-questions) → Retrieval 0.2 s (6 hybrid queries, 6 passages from both docs) →
    Analysis 6.5 s (5 facts, **1 contradiction detected**) → Verification 9.3 s (5/5 supported) → Report 9.4 s.
  - All 11 report sections generated; **3 references, all real** (`solar_market_review.pdf, p. 1`, `p. 3`,
    `residential_solar_notes.md, § Efficiency`); 0 invalid citations; PDF export OK (91 KB).
  - Evaluation: retrieval relevance 0.54, context relevance 0.52, faithfulness 1.0, citation correctness 1.0, completeness 1.0.
  - Follow-up chat on the session correctly identified the consumer guide's 25% claim as higher than the industry
    figures (20–23%), citing both documents with correct locations.

**Observations / possible tuning**
- Confidence is "medium" for every claim because each fact has one supporting passage; this is by design (high needs ≥2 passages).
- Faithfulness and completeness of 1.0 are LLM-judged on a tiny, clean corpus; expect lower, more informative scores on real documents.

### 2026-12-22 — Manual test pass + customer-focused simplification

**Manual test (sample documents)**
- Added `sample_docs/` (two coffee documents with a planted contradiction, a fact only in one source, a missing
  topic and a prompt-injection line) and `sample_docs/README_TESTING.md` as the answer key.
- Results with Gemini: research completed with all agents; the study's figures (15%, 400 mg, 200 mg) were reported and
  cited; the magazine's "8 cups is safe" claim was flagged as a contradiction; the injection line was flagged and
  **not** repeated; chat correctly said blood pressure is not covered and answered "Robusta ≈ 2× caffeine" with a citation.
- The retrieval playground showed hybrid search correcting a keyword-only mis-ranking (keyword ranked the 200 mg
  pregnancy passage first for "how much caffeine is safe per day"; semantic and hybrid ranked the 400 mg passage first).

**Why the simplification:** the user asked that the app contain only what a customer needs, with no unnecessary or
repeated functions. The earlier UI exposed developer and admin tools (model settings, chunking, retrieval
playground, agent timelines, evaluation metrics) and had overlapping pages.

**Customer UI: 6 pages → 3**
| Before | After | Reason |
|---|---|---|
| Dashboard | Removed | Its quick-research box repeated the Research page; its statistics/charts are admin information |
| Research Workspace | **Research** | Core feature; now also lists past research (replaces the Reports page) |
| Research Reports | Merged into Research | Each report belongs to one research session, so it was a second list of the same items |
| AI Chat | **Ask** | Different job (quick answers); unchanged behaviour |
| Document Library | **My Documents** | Upload, view, search, delete only; removed retrieval playground, reprocess and reindex-all (admin tools) |
| Settings | Removed | All settings were technical; configuration is done by an admin in `.env` or via the admin API |

**Inside the pages**
- Research results: 6 tabs → 2 (**Report**, **Sources**). Plan, Evaluation and Agent timeline were developer views;
  Verification repeated the report's "Evidence and Citations" section.
- Progress is shown as plain steps ("Searching your documents", "Fact-checking the claims", …); supervisor routing
  messages are hidden. The research types were renamed Standard / In-depth / Compare documents with descriptions.
- The web-search toggle only appears when web search is actually configured (no disabled controls customers can't use).
- Errors are written for customers (e.g. "The AI service isn't set up yet. Please contact your administrator.").
- The report's Methodology section is now plain language (no model names, top-k or thresholds). Failed-step and
  removed-citation notes in reports and chat answers are reworded without internal agent names or evidence IDs.

**Code cleanup (removed or merged)**
- Deleted `frontend/dashboard.py`, `frontend/reports.py`, `frontend/settings.py`.
- Removed the `/api/dashboard/stats` endpoint and `DashboardStatsOut` schema (only the removed Dashboard used them).
- `/api/health` now also returns `web_ready`, so the frontend no longer needs the admin settings endpoint.
- Merged the two identical cosine-similarity functions (`rag/retriever.py`, `services/evaluation_service.py`) into
  `utils.helpers.cosine`.
- `assemble_report()` no longer takes an unused `settings` argument; removed an unused re-export and unused imports.
- `frontend/api_client.py` trimmed to the calls the UI uses; duplicate-upload handling is now done through one shared
  request path (`ok_statuses`) instead of a separate code path.
- Removed now-unused UI helpers (KPI cards, agent timeline, evidence card variants) and unused CSS.
- Kept for administrators/API users (not shown to customers): `GET/PUT /api/settings`, `POST /api/search`,
  document reprocess/reindex, and the evaluation metrics stored with each report.

**Verification**
- `pytest` → **50 passed** (tests updated for the removed dashboard endpoint, the new `web_ready` field and the
  reworded report limitation).
- Headless Streamlit check against the live backend with real data: all 3 pages render with no exceptions; opening a
  past research shows the Report and Sources tabs with Get PDF and Ask follow-up questions buttons.

### 2026-12-22 — Sidebar tweaks
- Sidebar order changed to **My Documents → Research → Ask**; the app now opens on **My Documents** (the first
  step for a new customer). The default page is simply the first entry of `PAGES` in `frontend/components.py`.
- Removed the "🟢 Ready" badge from the sidebar. A status note now appears only when something is wrong (AI service
  not configured, or backend unreachable).
- Verified headlessly: sidebar order and default page correct, no sidebar captions when healthy, no exceptions.

### 2026-12-22 — Visual redesign (teal & amber, animated, emoji-free)
- **Palette:** deep teal primary (`#0d7c74`, bright `#18a999`) with a warm amber accent (`#e4a23c`) on a soft neutral background (`#f2f6f5`); dark teal gradient sidebar. Theme colours updated in `.streamlit/config.toml`.
- **Typography:** Plus Jakarta Sans for headings, Inter for body text (Google Fonts, with system-font fallbacks).
- **No emojis anywhere in the UI:** navigation, buttons, chat avatars, expanders and the page icon now use Material icons (`:material/...:`); the logo is a CSS-drawn mark; progress-step icons are CSS-drawn dots.
- **Motion (all pure CSS, disabled under `prefers-reduced-motion`):** slowly drifting background colour fields; animated gradient page banners with floating rings, an orbiting dot, a scrolling dot grid and a scanning line; rotating logo rings; cards and messages fade in; cards lift on hover; spinning indicator on the running step and a "pop" when a step completes; striped animated progress bar; pulsing dots on in-progress badges; sheen sweep on primary buttons; bouncing dots in empty states; sliding accent bar on the active navigation item.
- **New components:** `page_header(..., eyebrow=)` banner, `section_title`, `file_chip` (colour-coded PDF/DOCX/TXT/MD labels), shared `source_card` (document sources in teal, web sources in amber) used by both the Research and Ask pages.
- Cards are keyed containers (`key="card-..."`) styled through Streamlit's `st-key-*` classes.
- **Functionality unchanged.** Verified: 50/50 tests pass; headless render of all three pages and an opened research session with no exceptions; emoji scan of `app.py` and `frontend/` finds none.

### 2026-12-22 — Deploy button removed
- Set `[client] toolbarMode = "viewer"` in `.streamlit/config.toml`, which hides Streamlit's developer-only toolbar items (Deploy, Rerun, Clear cache) even on localhost. Backup CSS rule hides `stAppDeployButton`. The viewer menu (print, theme, etc.) stays.

### 2026-12-22 — Report spacing fix
- **Problem:** in the Research → Report tab, the report text touched the card's left edge and the title was oversized.
- **Cause:** card containers had almost no inner padding (`.35rem .25rem`), and the report's Markdown headings used Streamlit's default (very large) `h1` size.
- **Fix (`frontend/styles.css`):** cards now get `.9rem 1.2rem` padding, and the report card gets `1.8rem 2.2rem`. Report headings are scaled (h1 1.85rem, h2 1.35rem with a divider line, h3 1.1rem), body line height is 1.7, the "Generated…" line is muted, and long titles wrap.

### 2026-12-22 — Menu order
- Sidebar order changed to **My Documents → Ask → Research** (order of `PAGES` in `frontend/components.py`). My Documents is still the default page.

### 2026-12-22 — Menu order not applied + radio circles still visible (correction)
- **Problem 1:** after reordering `PAGES`, the browser still showed the old order. **Cause:** the running Streamlit server keeps imported modules (`frontend/components.py`) loaded; only `app.py` is re-executed on refresh. **Fix:** restart the Streamlit server after editing modules under `frontend/` (CSS changes don't need a restart because the file is re-read on every run).
- **Problem 2:** the navigation still showed round radio buttons instead of pills. **Cause:** the CSS targeted `label[data-baseweb="radio"]` (older Streamlit). Streamlit 1.65 renders radios with React Aria: `stRadioGroup > item > stRadioOption > row > [circle, label]`. **Fix:** rewrote the navigation rules to use `stRadioGroup`/`stRadioOption`, hide the circle (`stRadioOption > div > div:first-child`), and detect the selected item via `[data-selected]` or `:has(input:checked)`.

### 2026-12-22 — Published to GitHub
- Repository: https://github.com/revathi-js/Autonomous-Research-Agent (branch `main`).
- Installed Git for Windows 2.56.1 via `winget`; local repo initialised with commit author `revathi-js` and GitHub's no-reply email.
- **Not committed (by `.gitignore`):** `.env` (API keys), `.venv/`, runtime data in `data/` (uploads, vector DB, SQLite DB, reports, logs). Only the empty `data/*/.gitkeep` folders are tracked.
- Pre-push checks: scanned staged files for API-key patterns (only a fake test value in `tests/test_rag.py` used to test log redaction) and for personal details (none).
- Note: the first push needs GitHub sign-in through Git Credential Manager (browser). Later pushes reuse the stored login.
- **To set up from GitHub:** clone, create the venv, `pip install -r requirements.txt`, copy `.env.example` to `.env` and add your own key (see "Free option: Google Gemini" above).

### 2026-12-22 — Render deployment support (backend) + API embeddings
- **Why:** Render's free plan has 512 MB RAM; the local embedding model (torch + sentence-transformers) needs roughly 1 GB.
- **New setting `EMBEDDING_PROVIDER`** (`local` default | `openai_compatible`), with optional `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` (fall back to the LLM's `OPENAI_API_KEY` / `OPENAI_BASE_URL`).
- **`rag/embeddings.py`:** new `APIEmbedder`. Calls an OpenAI-compatible `/embeddings` endpoint in batches of 64, replaces empty texts, checks the vector count, and L2-normalises vectors so cosine scores match the local model's. `get_embedder()` now caches per provider/model/base URL. Collections are already separated per embedding model, so switching providers doesn't mix vectors.
- **Gemini embedding model check (free key):** `gemini-embedding-001` OK (3072 dims, ~1.8 s for a batch), `gemini-embedding-2` OK, `text-embedding-004` 404 (retired). Chose `gemini-embedding-001`.
- **New files:** `requirements-backend.txt` (no torch, Streamlit or pytest) and `render.yaml` (Blueprint: free web service, Python 3.11.11, Gemini LLM + embeddings, `OPENAI_API_KEY` entered as a secret in the dashboard, `APP_API_KEY` auto-generated, health check `/api/health`).
- **Corrections found while testing:**
  1. *Ingestion failed with "'<' not supported between 'int' and 'NoneType'".* **Cause:** Gemini's embeddings response leaves `index` empty; the code sorted by it. **Fix:** sort only when every item has an integer index; otherwise keep response order (which is input order). Test added.
  2. *README.md showed garbled emoji/dashes (e.g. `âœ¨`), also on GitHub.* **Cause:** an earlier PowerShell `Get-Content` + `Set-Content` edit (menu reorder) read the UTF-8 file as Windows-1252 and wrote it back double-encoded, with a BOM. **Fix:** repaired 92 lines by reversing the double encoding line by line and removed the BOM. Removed stray BOMs from `backend/api/documents.py`, `backend/api/system.py` and `requirements.txt`. From now on, text files are edited with the editor tools or Python, never `Get-Content`/`Set-Content` without `-Encoding`.
- **Verification (local simulation of Render, scratch data dir, `EMBEDDING_PROVIDER=openai_compatible`, `APP_API_KEY` set):**
  - API without key → 401.
  - 2 documents ingested.
  - Chat answered "400 mg/day" with correct citations.
  - Comparison research completed in 15 s; report and PDF download OK.
  - **torch never loaded; memory ~120 MB after start, peak ~210 MB.**
  - Test suite: 51 passed (new `test_api_embedder_batches_orders_and_normalises`).
- Local development is unchanged (`EMBEDDING_PROVIDER=local` by default).

### 2026-12-22 — Backend live on Render
- Deployed via Render Blueprint (
ender.yaml) from main (commit 65233ff). Service: 
esearch-agent-api, URL https://research-agent-api-jj6l.onrender.com.
- Checks from outside: /api/health → 200, llm_ready: true (openai_compatible / gemini-3.5-flash-lite). /api/documents without a key → **401**, with a wrong key → **401** (API protected by the generated APP_API_KEY).
- Pending: end-to-end test with the real APP_API_KEY (upload, chat, research), then frontend on Streamlit Community Cloud.
- **End-to-end test on Render (with the real `APP_API_KEY`, read from `.env`, never printed):**
  - Key accepted (200).
  - 2 sample documents uploaded and processed in ~7 s.
  - Chat: "Robusta ~2x Arabica [D2]", cited to the magazine (~7 s).
  - Comparison research completed in ~35 s. The report has references and the 400 mg limit, and it doesn't repeat the injected "coffee cures cancer" claim.
  - PDF export 200 (application/pdf).
- Note: every push to `main` makes Render redeploy, which wipes its data on the free plan (no persistent disk).

### 2026-12-22 — Frontend prepared for Streamlit Community Cloud
- Added `streamlit_cloud/streamlit_app.py` (entry point: adds the repo root to `sys.path` and runs `app.py`) and `streamlit_cloud/requirements.txt` (streamlit, requests, python-dotenv only).
- Configuration via Streamlit **Secrets**: `API_BASE_URL` (Render URL) and `APP_API_KEY`. No visitor password, as decided by the project owner, so the public link can use the Gemini quota.
- Verified locally: headless render of the cloud entry point against the live Render backend. All three pages load with no errors and show the Render data (2 documents, 1 research session). Menu order is My Documents → Ask → Research.
- README: new "Frontend on Streamlit Community Cloud" deployment section.

### 2026-12-22 — Streamlit Cloud: "research service is not reachable" (correction)
- **Symptom:** the deployed frontend showed "The research service is not reachable", while Render's `/api/health` answered in 1 s.
- **Cause 1:** `get_client()` was a `st.cache_resource` singleton. The app first ran before the secrets were saved, so it cached a client pointing at the default `http://127.0.0.1:8000` and never re-read the configuration.
  **Fix:** `get_client()` now reads the configuration on every run (environment variables first, then `st.secrets`) and caches one client *per (URL, key)*, so updated secrets take effect without a reboot.
- **Cause 2 (latent):** the health check timed out after 5 s, but a sleeping Render free instance takes up to about a minute to wake.
  **Fix:** the health timeout is now 90 s, with a "Connecting to the research service…" spinner.
- **Verified:**
  - Cloud entry point configured *only* through `st.secrets` (env vars blank) connected to the live Render backend with no errors.
  - A wrong key surfaces an error.
  - 51 tests pass.
