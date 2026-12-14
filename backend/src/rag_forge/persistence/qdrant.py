"""Local Qdrant REST readiness and controlled fixture projection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from re import fullmatch

from qdrant_client import AsyncQdrantClient, models

from rag_forge.config import validate_qdrant_url
from rag_forge.ingestion.models import (
    IndexProfile,
    PointRef,
    RankedPoint,
    RevisionScope,
)
from rag_forge.providers.contracts import Vector

REQUEST_TIMEOUT_SECONDS = 1


@asynccontextmanager
async def open_qdrant_client(url: str) -> AsyncIterator[AsyncQdrantClient]:
    url = validate_qdrant_url(url)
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

    try:
        yield client
    finally:
        try:
            await client.close()
        except Exception:
            raise RuntimeError("Qdrant client shutdown failed") from None


@asynccontextmanager
async def open_qdrant(url: str) -> AsyncIterator[Callable[[], Awaitable[bool]]]:
    async with open_qdrant_client(url) as client:

        async def ready() -> bool:
            async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
                await client.get_collections()
            return True

        yield ready


def _scope(base_id: str, revisions: Sequence[str]) -> models.Filter:
    if not base_id or not revisions:
        raise ValueError("Qdrant fixture scope requires a knowledge base and revisions")
    return models.Filter(
        must=[
            models.FieldCondition(
                key="knowledge_base_id", match=models.MatchValue(value=base_id)
            ),
            models.FieldCondition(
                key="revision_id", match=models.MatchAny(any=list(revisions))
            ),
        ]
    )


@asynccontextmanager
async def open_fixture_index(
    url: str, collection: str
) -> AsyncIterator[_QdrantFixtureIndex]:
    async with open_qdrant_client(url) as client:
        yield _QdrantFixtureIndex(client, collection)


class _QdrantFixtureIndex:
    """A single named, cosine index with explicit ownership and model metadata."""

    def __init__(self, client: AsyncQdrantClient, collection: str) -> None:
        if not fullmatch(r"rag_forge_fixture_[a-z0-9_]{1,48}", collection):
            raise ValueError("Invalid RAG Forge fixture collection name")
        self._client = client
        self.collection = collection

    async def _require_collection(self, profile: IndexProfile, *, create: bool) -> None:
        metadata = {
            "rag_forge_index": "controlled-fixtures-v1",
            "model_id": profile.model_id,
        }
        if profile.collection != self.collection:
            raise RuntimeError("Incompatible fixture collection")
        if create and not await self._client.collection_exists(self.collection):
            if not await self._client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=profile.dimensions, distance=models.Distance.COSINE
                ),
                metadata=metadata,
            ):
                raise RuntimeError("Fixture collection creation not acknowledged")
        config = (await self._client.get_collection(self.collection)).config
        vectors = config.params.vectors
        if (
            config.metadata != metadata
            or not isinstance(vectors, models.VectorParams)
            or vectors.size != profile.dimensions
            or vectors.distance != models.Distance.COSINE
        ):
            raise RuntimeError("Incompatible fixture collection")

    async def write_and_verify(
        self, profile: IndexProfile, points: Sequence[tuple[PointRef, Vector]]
    ) -> None:
        if not points:
            raise ValueError("Fixture projection requires points")
        base_id = points[0][0].knowledge_base_id
        revision_id = points[0][0].revision_id
        scope = _scope(base_id, (revision_id,))
        if any(
            ref.knowledge_base_id != base_id or ref.revision_id != revision_id
            for ref, _ in points
        ):
            raise ValueError("Fixture projection points must share one scope")
        expected = {ref.chunk_id: ref.payload() for ref, _ in points}
        if len(expected) != len(points):
            raise ValueError("Fixture projection contains duplicate point IDs")
        async with asyncio.timeout(5):
            await self._require_collection(profile, create=True)
            result = await self._client.upsert(
                self.collection,
                [
                    models.PointStruct(
                        id=ref.chunk_id, vector=list(vector), payload=ref.payload()
                    )
                    for ref, vector in points
                ],
                wait=True,
            )
            if result.status != models.UpdateStatus.COMPLETED:
                raise RuntimeError("Fixture point write not acknowledged")
            records, offset = await self._client.scroll(
                self.collection,
                scroll_filter=scope,
                limit=len(points) + 1,
                with_payload=True,
                with_vectors=False,
            )
            actual = {str(record.id): record.payload for record in records}
            if offset is not None or len(records) != len(points) or actual != expected:
                raise RuntimeError("Fixture projection verification failed")

    async def rank(
        self,
        profile: IndexProfile,
        scopes: tuple[RevisionScope, ...],
        query: Vector,
        limit: int,
    ) -> tuple[RankedPoint, ...]:
        if not scopes:
            raise ValueError("Qdrant ranking requires an eligible scope")
        scope = models.Filter(
            should=[_scope(item.base_id, item.revisions) for item in scopes]
        )
        async with asyncio.timeout(5):
            await self._require_collection(profile, create=False)
            result = await self._client.query_points(
                self.collection,
                query=list(query),
                query_filter=scope,
                limit=limit,
                search_params=models.SearchParams(exact=True),
                with_payload=True,
                with_vectors=False,
            )
        allowed = {item.base_id: frozenset(item.revisions) for item in scopes}
        refs = []
        for point in result.points:
            payload = point.payload or {}
            base = payload.get("knowledge_base_id")
            revision, document = payload.get("revision_id"), payload.get("document_id")
            if (
                isinstance(base, str)
                and isinstance(revision, str)
                and revision in allowed.get(base, ())
                and isinstance(document, str)
                and payload.get("chunk_id") == str(point.id)
            ):
                refs.append(
                    RankedPoint(
                        PointRef(str(point.id), base, document, revision), point.score
                    )
                )
        return tuple(refs)
