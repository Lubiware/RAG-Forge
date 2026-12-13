"""Stage, project, verify and publish controlled fixture text."""

import asyncio
import sqlite3
from math import hypot, isfinite
from typing import Protocol

from rag_forge.ingestion.models import (
    FixtureChunk,
    FixtureRevision,
    IndexProfile,
    PointRef,
)
from rag_forge.ingestion.text import (
    Chunking,
    FixtureError,
    TextFixture,
    chunk_text,
    extract_text,
)
from rag_forge.persistence.fixtures import FixtureStore
from rag_forge.providers.contracts import EmbeddingProvider, Vector

EMBEDDING_TIMEOUT_SECONDS = 1.0


class FixtureIndex(Protocol):
    @property
    def collection(self) -> str: ...

    async def write_and_verify(
        self, profile: IndexProfile, points: tuple[tuple[PointRef, Vector], ...]
    ) -> None: ...

    async def rank(
        self,
        profile: IndexProfile,
        base_id: str,
        revisions: tuple[str, ...],
        query: Vector,
        limit: int,
    ) -> tuple[PointRef, ...]: ...


class FixtureIndexingError(RuntimeError):
    """A fixture dependency or operation failed; no internal detail is exposed."""


def _cosine_vector(vector: Vector, dimensions: int) -> Vector:
    if len(vector) != dimensions or any(not isfinite(value) for value in vector):
        raise FixtureError("Invalid fixture embedding dimensions or values")
    scale = max(map(abs, vector))
    if not scale:
        raise FixtureError("Cosine fixture embeddings must be nonzero")
    scaled = tuple(value / scale for value in vector)
    norm = hypot(*scaled)
    return tuple(value / norm for value in scaled)


class FixtureIngestion:
    def __init__(
        self, store: FixtureStore, index: FixtureIndex, embedder: EmbeddingProvider
    ) -> None:
        self._store = store
        self._index = index
        self._embedder = embedder

    def _profile(self) -> IndexProfile:
        model_id, dimensions = self._embedder.model_id, self._embedder.dimensions
        if (
            len(model_id) > 128
            or not model_id.strip()
            or not model_id.isprintable()
            or type(dimensions) is not int
            or not 1 <= dimensions <= 4096
        ):
            raise FixtureError("Invalid fixture embedding profile")
        return IndexProfile(self._index.collection, model_id, dimensions)

    async def ingest(
        self, base_id: str, fixture: TextFixture, config: Chunking = Chunking()
    ) -> FixtureRevision:
        passages = chunk_text(extract_text(fixture), config)
        profile = self._profile()
        try:
            revision = await asyncio.to_thread(
                self._store.stage, base_id, fixture, config, profile, passages
            )
        except sqlite3.Error:
            raise FixtureIndexingError("Fixture staging failed") from None
        if revision.already_ready:
            return revision

        step = "embedding"
        try:
            async with asyncio.timeout(EMBEDDING_TIMEOUT_SECONDS) as deadline:
                vectors = await self._embedder.embed_documents(
                    tuple(chunk.passage.text for chunk in revision.chunks)
                )
            if deadline.expired():
                raise TimeoutError
            if self._profile() != profile or len(vectors) != len(revision.chunks):
                raise FixtureError("Embedding batch does not match the staged profile")
            points = tuple(
                (chunk.ref, _cosine_vector(vector, profile.dimensions))
                for chunk, vector in zip(revision.chunks, vectors, strict=True)
            )
            step = "projection"
            await self._index.write_and_verify(profile, points)
            step = "publication"
            await asyncio.to_thread(self._store.publish, revision)
        except Exception:
            # A cancelled/interrupted call may leave a staged intent; it stays invisible.
            try:
                await asyncio.to_thread(self._store.fail, revision)
            except sqlite3.Error:
                raise FixtureIndexingError(
                    "Fixture failure could not be recorded"
                ) from None
            raise FixtureIndexingError(f"Fixture {step} failed") from None
        return revision

    async def inspect(
        self, base_id: str, query: str, *, limit: int = 5
    ) -> tuple[FixtureChunk, ...]:
        """Inspect a bounded set of ranked, SQLite-eligible fixture passages."""
        if type(limit) is not int or not 1 <= limit <= 20:
            raise FixtureError("Invalid fixture inspection limit")
        profile = self._profile()
        try:
            revisions = await asyncio.to_thread(
                self._store.ready_revisions, base_id, profile
            )
        except sqlite3.Error:
            raise FixtureIndexingError("Fixture scope resolution failed") from None
        if not revisions:
            return ()

        try:
            async with asyncio.timeout(EMBEDDING_TIMEOUT_SECONDS) as deadline:
                vector = await self._embedder.embed_query(query)
            if deadline.expired():
                raise TimeoutError
            if self._profile() != profile:
                raise FixtureError("Query embedding profile changed")
            refs = await self._index.rank(
                profile,
                base_id,
                revisions,
                _cosine_vector(vector, profile.dimensions),
                limit,
            )
            valid = []
            for ref in refs[:limit]:
                if ref.knowledge_base_id != base_id or ref.revision_id not in revisions:
                    continue
                chunk = await asyncio.to_thread(self._store.eligible_chunk, ref)
                if chunk is not None:
                    valid.append(chunk)
            return tuple(valid)
        except Exception:
            raise FixtureIndexingError("Fixture inspection failed") from None
