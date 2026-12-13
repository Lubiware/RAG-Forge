import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from httpx import MockTransport, Request, Response
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from rag_forge.ingestion.models import IndexProfile, PointRef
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


def test_rejects_external_endpoint_before_constructing_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor = AsyncMock()
    monkeypatch.setattr(qdrant, "AsyncQdrantClient", constructor)

    async def verify() -> None:
        with pytest.raises(ValueError, match="127.0.0.1"):
            async with qdrant.open_fixture_index(
                "http://unexpected.invalid:6333", "rag_forge_fixture_test"
            ):
                pytest.fail("External endpoint accepted")

    asyncio.run(verify())
    constructor.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["incompatible", "unowned", "unacknowledged", "missing", "metadata"]
)
def test_fixture_projection_refuses_invalid_write_or_verification(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    client = AsyncMock(spec=AsyncQdrantClient)
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            metadata=None
            if failure == "unowned"
            else {
                "rag_forge_index": "controlled-fixtures-v1",
                "model_id": "fixture:model",
            },
            params=SimpleNamespace(
                vectors=models.VectorParams(
                    size=3 if failure == "incompatible" else 2,
                    distance=models.Distance.COSINE,
                )
            ),
        )
    )
    client.upsert.return_value = SimpleNamespace(
        status=models.UpdateStatus.ACKNOWLEDGED
        if failure == "unacknowledged"
        else models.UpdateStatus.COMPLETED
    )
    client.scroll.return_value = (
        []
        if failure == "missing"
        else [SimpleNamespace(id="chunk", payload={"wrong": "scope"})],
        None,
    )
    monkeypatch.setattr(qdrant, "AsyncQdrantClient", lambda **_: client)
    ref = PointRef("chunk", "kb", "doc", "revision")
    collection = "rag_forge_fixture_test"

    async def verify() -> None:
        async with qdrant.open_fixture_index(
            "http://127.0.0.1:6333", collection
        ) as index:
            with pytest.raises(RuntimeError):
                await index.write_and_verify(
                    IndexProfile(collection, "fixture:model", 2), ((ref, (1, 0)),)
                )

    asyncio.run(verify())
    client.create_collection.assert_not_called()
    if failure in {"incompatible", "unowned"}:
        client.upsert.assert_not_called()
    else:
        assert client.upsert.call_args.kwargs["wait"] is True
    client.close.assert_awaited_once()
