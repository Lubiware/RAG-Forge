import asyncio
from pathlib import Path
from uuid import uuid4

import pytest
from qdrant_client import models

from rag_forge.config import Settings
from rag_forge.ingestion.models import IndexProfile
from rag_forge.ingestion.service import FixtureIngestion
from rag_forge.ingestion.text import Chunking, TextFixture, chunk_text, extract_text
from rag_forge.persistence.fixtures import FixtureStore
from rag_forge.persistence.qdrant import (
    open_fixture_index,
    open_qdrant,
    open_qdrant_client,
)
from rag_forge.persistence.sqlite import SQLiteStore
from rag_forge.providers.deterministic import DeterministicEmbeddingProvider

pytestmark = pytest.mark.qdrant_integration


def test_pinned_qdrant_container_responds_through_sdk() -> None:
    async def verify() -> None:
        url = Settings().qdrant_url
        async with open_qdrant(url) as ready:
            assert await ready()

        async with open_qdrant_client(url) as client:
            async with asyncio.timeout(2):
                info = await client.info()
            assert info.version == "1.20.3"

    asyncio.run(verify())


def test_real_fixture_index_filters_before_ranking(tmp_path: Path) -> None:
    sqlite = SQLiteStore(tmp_path / "fixture.sqlite3")
    sqlite.initialize()
    metadata = FixtureStore(sqlite)
    base, other = metadata.create_knowledge_base(), metadata.create_knowledge_base()
    collection = f"rag_forge_fixture_{uuid4().hex}"
    embedder = DeterministicEmbeddingProvider(
        {
            "eligible": (0, 1),
            "other base": (1, 0),
            "never published": (1, 0),
            "query": (1, 0),
        }
    )
    own_fixture = TextFixture(b"eligible", "source-1", "fixture.txt")
    foreign_fixture = TextFixture(b"other base", "source-2", "other.txt")
    pending_fixture = TextFixture(b"never published", "source-3", "pending.txt")

    async def verify() -> None:
        url = Settings().qdrant_url
        async with open_qdrant_client(url) as client:
            assert not await client.collection_exists(collection)
            try:
                async with open_fixture_index(url, collection) as index:
                    service = FixtureIngestion(metadata, index, embedder)
                    own = await service.ingest(base, own_fixture)
                    foreign = await service.ingest(other, foreign_fixture)
                    duplicate_in_other = await service.ingest(other, own_fixture)
                    assert duplicate_in_other.document_id != own.document_id
                    assert (
                        await service.ingest(base, own_fixture)
                    ).chunks == own.chunks

                    config = Chunking()
                    profile = IndexProfile(
                        collection, embedder.model_id, embedder.dimensions
                    )
                    staged = metadata.stage(
                        base,
                        pending_fixture,
                        config,
                        profile,
                        chunk_text(extract_text(pending_fixture), config),
                    )
                    pending = staged.chunks[0].ref
                    await index.write_and_verify(profile, ((pending, (1, 0)),))

                    vectors = (
                        await client.get_collection(collection)
                    ).config.params.vectors
                    assert isinstance(vectors, models.VectorParams)
                    assert (
                        vectors.size == 2 and vectors.distance == models.Distance.COSINE
                    )
                    own_ref = own.chunks[0].ref
                    (record,) = await client.retrieve(
                        collection, [own_ref.chunk_id], with_vectors=True
                    )
                    assert str(record.id) == own_ref.chunk_id
                    assert record.payload == own_ref.payload()
                    assert record.vector == [0, 1]
                    unscoped = await client.query_points(
                        collection,
                        query=[1, 0],
                        limit=2,
                        search_params=models.SearchParams(exact=True),
                    )
                    assert {str(p.id) for p in unscoped.points} == {
                        foreign.chunks[0].ref.chunk_id,
                        pending.chunk_id,
                    }
                    assert await service.inspect(base, "query", limit=1) == own.chunks
                    assert (
                        await service.inspect(other, "query", limit=1) == foreign.chunks
                    )
                    assert metadata.eligible_chunk(pending) is None
                    assert (await client.count(collection, exact=True)).count == 4
            finally:
                if await client.collection_exists(collection):
                    assert await client.delete_collection(collection)
                assert not await client.collection_exists(collection)

    asyncio.run(verify())
