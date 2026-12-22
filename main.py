"""FastAPI entry point.

Run from the project root:
    uvicorn main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.api import chat, documents, reports, research, system
from backend.core.config import get_settings
from backend.core.logging_config import configure_logging, get_logger
from backend.core.security import require_api_key
from backend.database.database import init_db
from services.research_service import recover_interrupted_sessions

logger = get_logger("main")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level, settings.data_dir / "logs")
    settings.ensure_directories()
    init_db()
    recovered = recover_interrupted_sessions()
    if recovered:
        logger.warning("Marked %d interrupted research session(s) as failed", recovered)
    logger.info("%s started (LLM: %s/%s)", settings.app_name, settings.llm_provider, settings.llm_model)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Autonomous research agent: RAG over uploaded documents, LangGraph multi-agent "
            "workflow (planner, retrieval, web, analysis, verification, report, supervisor), "
            "evidence-grounded reports with validated citations."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(e.get("loc", [])), "msg": e.get("msg", ""), "type": e.get("type", "")} for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": "Invalid request", "errors": errors})

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    protected = [Depends(require_api_key)]
    app.include_router(system.public_router)
    for router in (documents.router, research.router, chat.router, reports.router, system.router):
        app.include_router(router, dependencies=protected)
    return app


app = create_app()
