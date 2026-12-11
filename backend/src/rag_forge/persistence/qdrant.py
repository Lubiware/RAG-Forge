"""Readiness for the local Qdrant REST service."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from qdrant_client import AsyncQdrantClient

REQUEST_TIMEOUT_SECONDS = 1


@asynccontextmanager
async def open_qdrant(url: str) -> AsyncIterator[Callable[[], Awaitable[bool]]]:
    try:
        client = AsyncQdrantClient(
            url=url,
            prefer_grpc=False,
            timeout=REQUEST_TIMEOUT_SECONDS,
            check_compatibility=False,
            trust_env=False,
            follow_redirects=False,
        )
    except Exception:
        raise RuntimeError("Qdrant client initialization failed") from None

    async def ready() -> bool:
        async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
            await client.get_collections()
        return True

    try:
        yield ready
    finally:
        try:
            await client.close()
        except Exception:
            raise RuntimeError("Qdrant client shutdown failed") from None
