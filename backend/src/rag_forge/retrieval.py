"""Shared fixture-backed dense retrieval and visibility checks."""

import asyncio
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Protocol

from rag_forge.ingestion.models import (
    FixtureChunk,
    IndexProfile,
    RankedPoint,
    RevisionScope,
)
from rag_forge.ingestion.text import FixtureError
from rag_forge.persistence.fixtures import FixtureStore
from rag_forge.providers.contracts import EmbeddingProvider, Vector

EMBEDDING_TIMEOUT_SECONDS = 1.0


class RankedIndex(Protocol):
    @property
    def collection(self) -> str: ...

    async def rank(
        self,
        profile: IndexProfile,
        scopes: tuple[RevisionScope, ...],
        query: Vector,
        limit: int,
    ) -> tuple[RankedPoint, ...]: ...


class QueryScopeError(FixtureError):
    """The selected authoritative scope is invalid or incompatible."""


@dataclass(frozen=True, slots=True)
class RankedPassage:
    chunk: FixtureChunk
    score: float


def cosine_vector(vector: Vector, dimensions: int) -> Vector:
    if len(vector) != dimensions or any(not isfinite(value) for value in vector):
        raise FixtureError("Invalid fixture embedding dimensions or values")
    scale = max(map(abs, vector))
    if not scale:
        raise FixtureError("Cosine fixture embeddings must be nonzero")
    scaled = tuple(value / scale for value in vector)
    norm = hypot(*scaled)
    return tuple(value / norm for value in scaled)


def embedding_profile(collection: str, embedder: EmbeddingProvider) -> IndexProfile:
    model_id, dimensions = embedder.model_id, embedder.dimensions
    if (
        len(model_id) > 128
        or not model_id.strip()
        or not model_id.isprintable()
        or type(dimensions) is not int
        or not 1 <= dimensions <= 4096
    ):
        raise FixtureError("Invalid fixture embedding profile")
    return IndexProfile(collection, model_id, dimensions)


class SemanticRetrieval:
    def __init__(
        self, store: FixtureStore, index: RankedIndex, embedder: EmbeddingProvider
    ) -> None:
        self._store = store
        self._index = index
        self._embedder = embedder

    async def retrieve(
        self,
        base_ids: tuple[str, ...],
        question: str,
        limit: int,
        *,
        embedding_timeout: float = EMBEDDING_TIMEOUT_SECONDS,
    ) -> tuple[RankedPassage, ...]:
        profile = embedding_profile(self._index.collection, self._embedder)
        try:
            snapshot = await asyncio.to_thread(
                self._store.ready_scope, base_ids, profile
            )
        except FixtureError as error:
            raise QueryScopeError(str(error)) from None
        scopes = tuple(scope for scope in snapshot if scope.revisions)
        if not scopes:
            return ()

        async with asyncio.timeout(embedding_timeout) as deadline:
            vector = await self._embedder.embed_query(question)
        if deadline.expired():
            raise TimeoutError
        if embedding_profile(self._index.collection, self._embedder) != profile:
            raise RuntimeError("Query embedding profile changed")
        points = await self._index.rank(
            profile, scopes, cosine_vector(vector, profile.dimensions), limit
        )
        allowed = {scope.base_id: frozenset(scope.revisions) for scope in scopes}
        candidates = []
        for point in points[:20]:
            if not isfinite(point.score) or abs(point.score) > 1.00001:
                raise RuntimeError("Invalid cosine similarity")
            if point.ref.revision_id in allowed.get(point.ref.knowledge_base_id, ()):
                candidates.append(point)
        candidates.sort(key=lambda point: (-point.score, point.ref.chunk_id))
        resolved = await asyncio.to_thread(
            self._store.eligible_chunks, tuple(point.ref for point in candidates)
        )
        unique = {}
        for point, chunk in zip(candidates, resolved, strict=True):
            if chunk is not None:
                unique.setdefault(chunk.ref.chunk_id, RankedPassage(chunk, point.score))
        return tuple(unique.values())[:limit]

    async def still_eligible(self, evidence: tuple[RankedPassage, ...]) -> bool:
        chunks = tuple(item.chunk for item in evidence)
        current = await asyncio.to_thread(
            self._store.eligible_chunks, tuple(chunk.ref for chunk in chunks)
        )
        return current == chunks
