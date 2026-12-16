"""Local HTTP API for RAG Forge."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag_forge.config import Settings
from rag_forge.persistence.qdrant import open_qdrant
from rag_forge.persistence.sqlite import open_sqlite
from rag_forge.query import RAGQuery
from rag_forge.query_models import QueryRequest, QueryResult
from rag_forge.request_binding import LOCAL_HOSTS, LOCAL_ORIGINS, RequestBinding
from rag_forge.retrieval import QueryScopeError
from rag_forge.structured_json import load_json

MAX_QUERY_BODY_BYTES = 16_384
QUERY_BODY_TIMEOUT_SECONDS = 2.0

# Checks must be asynchronous, non-blocking, local, and cancellation-cooperative.
ReadinessCheck = Callable[[], Awaitable[bool]]
QdrantFactory = Callable[[str], AbstractAsyncContextManager[ReadinessCheck]]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]


def create_app(
    settings: Settings | None = None,
    *,
    readiness_checks: tuple[ReadinessCheck, ...] = (),
    qdrant_factory: QdrantFactory = open_qdrant,
    query_service: RAGQuery | None = None,
) -> FastAPI:
    """Create an isolated API instance with optional local readiness checks."""
    config = settings if settings is not None else Settings()
    active_checks: tuple[ReadinessCheck, ...] | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal active_checks
        async with (
            open_sqlite(config.sqlite_path) as sqlite_ready,
            qdrant_factory(config.qdrant_url) as qdrant_ready,
        ):
            active_checks = (sqlite_ready, qdrant_ready, *readiness_checks)
            try:
                yield
            finally:
                active_checks = None

    app = FastAPI(
        title=config.app_name,
        version=config.app_version,
        debug=False,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def reject_untrusted_origin(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        origins = request.headers.getlist("origin")
        if origins and (len(origins) != 1 or origins[0] not in LOCAL_ORIGINS):
            return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL_HOSTS))
    # Only bootstrap is exposed; no approval, execution, or reconciliation HTTP routes.
    browser_binding = RequestBinding()
    app.add_api_route(
        "/local/request-binding",
        browser_binding.issue,
        methods=["POST"],
        include_in_schema=False,
    )
    app.state.request_binding = browser_binding

    @app.get("/health")
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/ready", responses={503: {"model": ReadinessResponse}})
    async def ready(response: Response) -> ReadinessResponse:
        checks = active_checks
        try:
            if checks is not None:
                async with asyncio.timeout(config.readiness_timeout_seconds):
                    for check in checks:
                        if not await check():
                            break
                    else:
                        return ReadinessResponse(status="ready")
        except Exception:
            # Readiness signals failure without returning dependency details.
            pass

        response.status_code = 503
        return ReadinessResponse(status="not_ready")

    @app.post(
        "/query",
        response_model=QueryResult,
        responses={
            408: {"description": "Request body timed out"},
            409: {
                "model": QueryResult,
                "description": "Evidence is no longer eligible",
            },
            413: {"description": "Request body too large"},
            422: {"description": "Invalid request or knowledge-base scope"},
            502: {"model": QueryResult, "description": "Invalid generation"},
            503: {"description": "Query unavailable or execution failed"},
            504: {"model": QueryResult, "description": "Execution deadline exceeded"},
        },
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {"schema": QueryRequest.model_json_schema()}
                },
            }
        },
    )
    async def query(request: Request, response: Response) -> QueryResult | JSONResponse:
        if query_service is None:
            return JSONResponse({"error": "query_unavailable"}, status_code=503)

        body = bytearray()
        try:
            async with asyncio.timeout(QUERY_BODY_TIMEOUT_SECONDS):
                async for chunk in request.stream():
                    if len(body) + len(chunk) > MAX_QUERY_BODY_BYTES:
                        return JSONResponse(
                            {"error": "body_too_large"}, status_code=413
                        )
                    body.extend(chunk)
        except TimeoutError:
            return JSONResponse({"error": "request_timeout"}, status_code=408)

        try:
            submitted = QueryRequest.model_validate(load_json(body.decode("utf-8")))
        except (ValueError, RecursionError):
            return JSONResponse({"error": "invalid_query"}, status_code=422)
        try:
            result = await query_service.execute(submitted)
        except QueryScopeError:
            return JSONResponse({"error": "invalid_scope"}, status_code=422)

        if result.outcome == "failed":
            response.status_code = {
                "deadline_exceeded": 504,
                "invalid_generation": 502,
                "stale_evidence": 409,
            }.get(result.error, 503)
        return result

    return app
