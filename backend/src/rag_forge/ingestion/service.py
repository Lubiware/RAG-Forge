"""Stage, project, verify and publish controlled fixture text."""

import asyncio
import sqlite3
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
from rag_forge.retrieval import (
    EMBEDDING_TIMEOUT_SECONDS,
    QueryScopeError,
    RankedIndex,
    SemanticRetrieval,
    cosine_vector,
    embedding_profile,
)


class FixtureIndex(RankedIndex, Protocol):
    async def write_and_verify(
        self, profile: IndexProfile, points: tuple[tuple[PointRef, Vector], ...]
    ) -> None: ...


class FixtureIndexingError(RuntimeError):
    """A fixture dependency or operation failed; no internal detail is exposed."""


class FixtureIngestion:
    def __init__(
        self, store: FixtureStore, index: FixtureIndex, embedder: EmbeddingProvider
    ) -> None:
        self._store = store
        self._index = index
        self._embedder = embedder

        self._retrieval = SemanticRetrieval(store, index, embedder)

    async def ingest(
        self, base_id: str, fixture: TextFixture, config: Chunking = Chunking()
    ) -> FixtureRevision:
        profile = embedding_profile(self._index.collection, self._embedder)
        revision = await self._stage(base_id, fixture, config, profile)
        return await self._complete_staged(revision, profile)

    async def stage(
        self, base_id: str, fixture: TextFixture, config: Chunking = Chunking()
    ) -> FixtureRevision:
        profile = embedding_profile(self._index.collection, self._embedder)
        return await self._stage(base_id, fixture, config, profile)

    async def _stage(
        self,
        base_id: str,
        fixture: TextFixture,
        config: Chunking,
        profile: IndexProfile,
    ) -> FixtureRevision:
        passages = chunk_text(extract_text(fixture), config)
        try:
            return await asyncio.to_thread(
                self._store.stage, base_id, fixture, config, profile, passages
            )
        except sqlite3.Error:
            raise FixtureIndexingError("Fixture staging failed") from None

    async def complete_staged(self, revision: FixtureRevision) -> FixtureRevision:
        profile = embedding_profile(self._index.collection, self._embedder)
        return await self._complete_staged(revision, profile)

    async def _complete_staged(
        self, revision: FixtureRevision, profile: IndexProfile
    ) -> FixtureRevision:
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
            if embedding_profile(
                self._index.collection, self._embedder
            ) != profile or len(vectors) != len(revision.chunks):
                raise FixtureError("Embedding batch does not match the staged profile")
            points = tuple(
                (chunk.ref, cosine_vector(vector, profile.dimensions))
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
        try:
            ranked = await self._retrieval.retrieve(
                (base_id,), query, limit, embedding_timeout=EMBEDDING_TIMEOUT_SECONDS
            )
        except QueryScopeError:
            raise
        except Exception:
            raise FixtureIndexingError("Fixture inspection failed") from None
        return tuple(item.chunk for item in ranked)
