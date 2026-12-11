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

LOCAL_HOSTS = ("127.0.0.1", "localhost")
LOCAL_ORIGINS = frozenset(f"http://{host}:8000" for host in LOCAL_HOSTS)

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

    return app
