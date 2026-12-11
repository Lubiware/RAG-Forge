import asyncio
from typing import Any

import pytest
from httpx import MockTransport, Request, Response
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from rag_forge.persistence import qdrant


def test_qdrant_probe_disables_discovery_proxies_and_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []
    constructor_options: dict[str, object] = {}

    def redirect(request: Request) -> Response:
        seen.append(str(request.url))
        return Response(307, headers={"Location": "http://unexpected.invalid"})

    def intercepted_client(**options: Any) -> AsyncQdrantClient:
        constructor_options.update(options)
        return AsyncQdrantClient(**options, transport=MockTransport(redirect))

    monkeypatch.setattr(qdrant, "AsyncQdrantClient", intercepted_client)

    async def verify() -> None:
        async with qdrant.open_qdrant("http://127.0.0.1:6333") as ready:
            assert not seen
            with pytest.raises(UnexpectedResponse):
                await ready()

    asyncio.run(verify())

    assert seen == ["http://127.0.0.1:6333/collections"]
    assert constructor_options["trust_env"] is False
    assert constructor_options["check_compatibility"] is False
    assert constructor_options["prefer_grpc"] is False
