"""Health check, admin settings and the retrieval search API."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from backend.core.config import Settings, get_settings, runtime_settings
from backend.schemas.document import SearchHitOut, SearchRequest, SearchResponse
from backend.schemas.report import SettingsOut, SettingsUpdate
from rag.embeddings import EmbeddingError
from rag.pipeline import resolve_retriever
from rag.reranker import RerankerError
from services.llm_service import check_llm_configuration
from services.web_search import web_search_status

router = APIRouter(prefix="/api", tags=["system"])
public_router = APIRouter(prefix="/api", tags=["system"])


@public_router.get("/health")
def health() -> dict:
    """Liveness plus what the frontend needs to know: is the AI ready, is web search available."""
    settings = get_settings()
    llm_ok, llm_message = check_llm_configuration(settings)
    web_ok, _ = web_search_status(settings)
    return {
        "status": "ok",
        "app": settings.app_name,
        "llm_ready": llm_ok,
        "llm_status": llm_message,
        "web_ready": bool(web_ok and settings.web_search_enabled),
    }


def _settings_out(settings: Settings) -> SettingsOut:
    llm_ok, llm_message = check_llm_configuration(settings)
    web_ok, web_message = web_search_status(settings)

    def is_set(value) -> bool:
        return bool(value and value.get_secret_value())

    return SettingsOut(
        **{k: getattr(settings, k) for k in SettingsOut.model_fields if hasattr(settings, k)},
        openai_api_key_set=is_set(settings.openai_api_key),
        tavily_api_key_set=is_set(settings.tavily_api_key),
        brave_api_key_set=is_set(settings.brave_api_key),
        llm_ready=llm_ok,
        llm_status=llm_message,
        web_ready=web_ok,
        web_status=web_message,
    )


@router.get("/settings", response_model=SettingsOut)
def read_settings() -> SettingsOut:
    """Admin: current configuration (secrets are reported only as set / not set)."""
    return _settings_out(get_settings())


@router.put("/settings", response_model=SettingsOut)
def update_settings(payload: SettingsUpdate) -> SettingsOut:
    """Admin: update runtime settings. API keys are kept in backend memory only (never persisted or returned)."""
    values = payload.model_dump(exclude_unset=True)
    # Treat None for non-secret fields as "no change".
    values = {k: v for k, v in values.items() if v is not None or k.endswith("_api_key")}
    try:
        settings = runtime_settings.update(values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _settings_out(settings)


@router.post("/search", response_model=SearchResponse)
def search(payload: SearchRequest) -> SearchResponse:
    """Search the document library (semantic, keyword or hybrid; optionally reranked)."""
    retriever = resolve_retriever(get_settings())
    try:
        hits = retriever.retrieve(
            payload.query,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            mode=payload.mode,
            rerank=payload.rerank,
            min_score=payload.min_score,
        )
    except (EmbeddingError, RerankerError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    stats = retriever.last_stats
    return SearchResponse(
        query=payload.query,
        mode=payload.mode,
        reranked=bool(stats and stats.reranked),
        latency_ms=stats.latency_ms if stats else 0.0,
        candidates=stats.candidates if stats else len(hits),
        hits=[
            SearchHitOut(
                chunk_id=h.chunk_id,
                text=h.text,
                document_id=h.document_id,
                filename=h.filename,
                page_number=h.page_number,
                section=h.section,
                semantic_score=h.semantic_score,
                keyword_score=h.keyword_score,
                rerank_score=h.rerank_score,
                fused_score=h.fused_score,
                retrieval_method=h.retrieval_method,
            )
            for h in hits
        ],
    )
