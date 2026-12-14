import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, call
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client import models

from rag_forge.api import create_app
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
from rag_forge.providers.deterministic import (
    DeterministicEmbeddingProvider,
    DeterministicGenerationProvider,
)
from rag_forge.query import RAGQuery
from rag_forge.retrieval import SemanticRetrieval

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


def test_deterministic_query_api_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(sqlite_path=tmp_path / "query.sqlite3")
    sqlite = SQLiteStore(settings.sqlite_path)
    sqlite.initialize()
    store = FixtureStore(sqlite)
    allowed, other = store.create_knowledge_base(), store.create_knowledge_base()
    collection = f"rag_forge_fixture_{uuid4().hex}"
    passage = "The fixture archive opens at nine."
    cross_scope = "The separate archive opens at noon."
    question, missing = "When does the fixture archive open?", "Where is the key?"
    embedder = DeterministicEmbeddingProvider(
        {passage: (3, 4), cross_scope: (1, 0), question: (1, 0), missing: (-1, 0)}
    )
    embed_documents = AsyncMock(wraps=embedder.embed_documents)
    embed_query = AsyncMock(wraps=embedder.embed_query)
    monkeypatch.setattr(embedder, "embed_documents", embed_documents)
    monkeypatch.setattr(embedder, "embed_query", embed_query)

    async def verify() -> None:
        async with open_qdrant_client(settings.qdrant_url) as client:
            assert not await client.collection_exists(collection)
            try:
                async with open_fixture_index(settings.qdrant_url, collection) as index:
                    ingestion = FixtureIngestion(store, index, embedder)
                    own = await ingestion.ingest(
                        allowed,
                        TextFixture(passage.encode(), "archive-hours", "hours.txt"),
                    )
                    foreign = await ingestion.ingest(
                        other,
                        TextFixture(cross_scope.encode(), "separate", "other.txt"),
                    )
                    raw = await client.query_points(collection, query=[1, 0], limit=1)
                    assert str(raw.points[0].id) == foreign.chunks[0].ref.chunk_id
                    ref = own.chunks[0].ref
                    # This stronger point has the wrong base/revision pair. A pair of
                    # independent IN filters would let it displace the eligible point.
                    forged_id = str(uuid4())
                    await client.upsert(
                        collection,
                        [
                            models.PointStruct(
                                id=forged_id,
                                vector=[0.8, 0.6],
                                payload=foreign.chunks[0].ref.payload()
                                | {
                                    "knowledge_base_id": allowed,
                                    "chunk_id": forged_id,
                                },
                            )
                        ],
                        wait=True,
                    )
                    retrieval = SemanticRetrieval(store, index, embedder)
                    ranked = await retrieval.retrieve(
                        (allowed, other), question, limit=2
                    )
                    assert [item.chunk.ref for item in ranked] == [
                        foreign.chunks[0].ref,
                        ref,
                    ]
                    generator = DeterministicGenerationProvider(
                        [
                            json.dumps(
                                {
                                    "outcome": "completed",
                                    "answer": "It opens at nine.",
                                    "citations": [ref.chunk_id],
                                }
                            )
                        ]
                    )
                    service = RAGQuery(retrieval, generator)
                    app = create_app(settings, query_service=service)
                    payload = {"knowledge_base_ids": [allowed], "top_k": 1}
                    async with app.router.lifespan_context(app):
                        async with AsyncClient(
                            transport=ASGITransport(app=app),
                            base_url="http://127.0.0.1:8000",
                        ) as http:
                            completed = await http.post(
                                "/query", json=payload | {"question": question}
                            )
                            abstained = await http.post(
                                "/query", json=payload | {"question": missing}
                            )
                    assert completed.status_code == 200 and abstained.status_code == 200
                    result = completed.json()
                    assert (
                        result["outcome"] == "completed"
                        and result["answer"] == "It opens at nine."
                    )
                    assert result["grounding_status"] == "not_performed"
                    (citation,) = result["citations"]
                    assert {
                        key: citation[key] for key in ref.payload()
                    } == ref.payload()
                    assert citation["source_id"] == "archive-hours"
                    assert citation["display_name"] == "hours.txt"
                    assert (
                        citation["start"],
                        citation["end"],
                        citation["passage"],
                    ) == (0, len(passage), passage)
                    (selected,) = result["evidence"]
                    assert selected["chunk_id"] == ref.chunk_id
                    assert selected["score"] == pytest.approx(0.6)
                    assert (selected["score_type"], selected["ranking_stage"]) == (
                        "cosine_similarity",
                        "dense",
                    )
                    assert abstained.json()["outcome"] == "insufficient_evidence"
                    assert abstained.json()["citations"] == []
                    (captured,) = generator.requests
                    assert embed_documents.await_args_list == [
                        call((passage,)),
                        call((cross_scope,)),
                    ]
                    assert embed_query.await_args_list == [
                        call(question),
                        call(question),
                        call(missing),
                    ]
                    assert json.loads(captured.messages[1].content) == {
                        "question": question,
                        "evidence": [{"chunk_id": ref.chunk_id, "text": passage}],
                    }
                    print("Fixture API example:", json.dumps(result))
                    print(
                        "Fixture embedding invocations:",
                        embed_documents.await_count,
                        "document batches,",
                        embed_query.await_count,
                        "queries (one scope probe and two API calls)",
                    )
                    print(
                        "Fixture abstention:",
                        abstained.json()["outcome"],
                        "| generation invocations across both requests:",
                        len(generator.requests),
                    )
            finally:
                if await client.collection_exists(collection):
                    assert await client.delete_collection(collection)
                assert not await client.collection_exists(collection)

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
