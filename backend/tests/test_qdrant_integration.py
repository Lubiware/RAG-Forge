import asyncio

import pytest
from qdrant_client import AsyncQdrantClient

from rag_forge.config import Settings
from rag_forge.persistence.qdrant import open_qdrant

pytestmark = pytest.mark.qdrant_integration


def test_pinned_qdrant_container_responds_through_sdk() -> None:
    async def verify() -> None:
        url = Settings().qdrant_url
        async with open_qdrant(url) as ready:
            assert await ready()

        client = AsyncQdrantClient(
            url=url, timeout=1, check_compatibility=False, trust_env=False
        )
        try:
            async with asyncio.timeout(2):
                info = await client.info()
            assert info.version == "1.20.3"
        finally:
            await client.close()

    asyncio.run(verify())
