import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from rag_forge.ingestion import service as fixture_service
from rag_forge.ingestion.models import (
    IndexProfile,
    PointRef,
    RankedPoint,
    RevisionScope,
)
from rag_forge.ingestion.service import FixtureIndexingError, FixtureIngestion
from rag_forge.ingestion.text import (
    Chunking,
    FixtureError,
    TextFixture,
    chunk_text,
    extract_text,
)
from rag_forge.persistence.fixtures import FixtureStore
from rag_forge.persistence.sqlite import SQLiteStore
from rag_forge.providers.deterministic import DeterministicEmbeddingProvider

pytestmark = pytest.mark.anyio
EXAMPLE = TextFixture(b"abc", "source", "sample.txt")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def sqlite(tmp_path: Path) -> SQLiteStore:
    sqlite = SQLiteStore(tmp_path / "fixture.sqlite3")
    sqlite.initialize()
    return sqlite


class IndexStub:
    collection = "rag_forge_fixture_test"

    def __init__(self) -> None:
        self.write_and_verify = AsyncMock()
        self.rank = AsyncMock(return_value=())


async def test_blank_windows_are_not_embedded_or_published(
    sqlite: SQLiteStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = FixtureStore(sqlite)
    base = metadata.create_knowledge_base()
    index = IndexStub()
    embedder = DeterministicEmbeddingProvider({" A  ": (1, 0), "  B ": (0, 1)})
    embed = AsyncMock(wraps=embedder.embed_documents)
    monkeypatch.setattr(embedder, "embed_documents", embed)
    service = FixtureIngestion(metadata, index, embedder)
    fixture = TextFixture(" \t\n  A  \u2003     B   ".encode(), "source", "fixture.txt")

    revision = await service.ingest(base, fixture, Chunking(4, 0))

    embed.assert_awaited_once_with((" A  ", "  B "))
    _, points = index.write_and_verify.call_args.args
    assert tuple(ref for ref, _ in points) == tuple(
        chunk.ref for chunk in revision.chunks
    )
    assert len(points) == 2
    with sqlite.connect() as connection:
        assert connection.execute(
            """SELECT ordinal, start_offset, end_offset, text
               FROM fixture_chunks ORDER BY ordinal"""
        ).fetchall() == [(0, 4, 8, " A  "), (1, 12, 16, "  B ")]
        assert connection.execute("SELECT state FROM fixture_revisions").fetchall() == [
            ("ready",)
        ]


@pytest.mark.parametrize("outcome", ["timeout", "late result", "caller cancellation"])
async def test_stalled_document_embedding_cleans_up_without_publication(
    sqlite: SQLiteStore,
    embedder: DeterministicEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    metadata = FixtureStore(sqlite)
    index = IndexStub()
    base = metadata.create_knowledge_base()
    service = FixtureIngestion(metadata, index, embedder)
    entered = asyncio.Event()
    cleaned_up = asyncio.Event()

    async def stall(_texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if outcome == "late result":
                return ((1, 0),)
            raise
        finally:
            cleaned_up.set()
        raise AssertionError("The stalled provider should not complete")

    # A zero-second test deadline fires on the next loop turn, not before entry.
    cancel = outcome == "caller cancellation"
    monkeypatch.setattr(
        fixture_service, "EMBEDDING_TIMEOUT_SECONDS", 10 if cancel else 0
    )
    monkeypatch.setattr(embedder, "embed_documents", stall)
    if cancel:
        task = asyncio.create_task(service.ingest(base, EXAMPLE))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    else:
        with pytest.raises(FixtureIndexingError, match="^Fixture embedding failed$"):
            await service.ingest(base, EXAMPLE)

    assert entered.is_set() and cleaned_up.is_set()
    index.write_and_verify.assert_not_called()
    with sqlite.connect() as connection:
        expected = "staged" if cancel else "failed"
        assert connection.execute("SELECT state FROM fixture_revisions").fetchall() == [
            (expected,)
        ]


async def test_stalled_query_embedding_cleans_up_without_ranking(
    sqlite: SQLiteStore,
    embedder: DeterministicEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = FixtureStore(sqlite)
    index = IndexStub()
    base = metadata.create_knowledge_base()
    service = FixtureIngestion(metadata, index, embedder)
    await service.ingest(base, EXAMPLE)
    cleaned_up = asyncio.Event()

    async def stall(_text: str) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up.set()

    monkeypatch.setattr(fixture_service, "EMBEDDING_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(embedder, "embed_query", stall)
    with pytest.raises(FixtureIndexingError, match="^Fixture inspection failed$"):
        await service.inspect(base, "query")

    assert cleaned_up.is_set()
    index.rank.assert_not_called()


async def test_concurrent_duplicate_does_not_embed_and_later_reuses_ready_revision(
    sqlite: SQLiteStore,
    embedder: DeterministicEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = FixtureStore(sqlite)
    base = metadata.create_knowledge_base()
    index = IndexStub()
    service = FixtureIngestion(metadata, index, embedder)
    entered = asyncio.Event()
    release = asyncio.Event()
    embed_documents = embedder.embed_documents

    async def hold(texts: tuple[str, ...]) -> tuple[tuple[float, ...], ...]:
        entered.set()
        await release.wait()
        return await embed_documents(texts)

    embed = AsyncMock(side_effect=hold)
    monkeypatch.setattr(embedder, "embed_documents", embed)
    monkeypatch.setattr(fixture_service, "EMBEDDING_TIMEOUT_SECONDS", 15)
    first = asyncio.create_task(service.ingest(base, EXAMPLE))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        with pytest.raises(FixtureError, match="active or interrupted"):
            await asyncio.wait_for(service.ingest(base, EXAMPLE), timeout=5)
        embed.assert_awaited_once_with(("abc",))
        index.write_and_verify.assert_not_called()
        with sqlite.connect() as connection:
            assert connection.execute(
                "SELECT state FROM fixture_revisions"
            ).fetchall() == [("staged",)]
    finally:
        release.set()
        published = await first

    repeated = await service.ingest(base, EXAMPLE)
    assert repeated.already_ready
    assert repeated.revision_id == published.revision_id
    embed.assert_awaited_once()
    index.write_and_verify.assert_awaited_once()
    with sqlite.connect() as connection:
        assert connection.execute(
            "SELECT id, state FROM fixture_revisions"
        ).fetchall() == [(published.revision_id, "ready")]


@pytest.fixture
def embedder() -> DeterministicEmbeddingProvider:
    return DeterministicEmbeddingProvider({"abc": (2, 0), "query": (1, 0)})


async def test_overlapping_chunks_are_projected_in_order(sqlite: SQLiteStore) -> None:
    metadata = FixtureStore(sqlite)
    base = metadata.create_knowledge_base()
    index = IndexStub()
    embedder = DeterministicEmbeddingProvider({"abcd": (2, 0), "def": (0, 3)})
    service = FixtureIngestion(metadata, index, embedder)

    revision = await service.ingest(
        base, TextFixture(b"abcdef", "source", "fixture.txt"), Chunking(4, 1)
    )

    assert [
        (c.ordinal, c.passage.start, c.passage.end, c.passage.text)
        for c in revision.chunks
    ] == [(0, 0, 4, "abcd"), (1, 3, 6, "def")]
    index.write_and_verify.assert_awaited_once_with(
        IndexProfile(index.collection, embedder.model_id, 2),
        ((revision.chunks[0].ref, (1, 0)), (revision.chunks[1].ref, (0, 1))),
    )


async def test_ingest_is_idempotent_with_independent_base_identities(
    sqlite: SQLiteStore, embedder: DeterministicEmbeddingProvider
) -> None:
    metadata = FixtureStore(sqlite)
    index = IndexStub()
    service = FixtureIngestion(metadata, index, embedder)
    base_a, base_b = metadata.create_knowledge_base(), metadata.create_knowledge_base()

    first = await service.ingest(base_a, EXAMPLE)
    repeated = await FixtureIngestion(FixtureStore(sqlite), index, embedder).ingest(
        base_a, EXAMPLE
    )
    other = await service.ingest(base_b, EXAMPLE)
    assert repeated.already_ready
    assert repeated.revision_id == first.revision_id
    assert repeated.chunks == first.chunks
    assert first.document_id != other.document_id
    assert first.chunks[0].ref.chunk_id != other.chunks[0].ref.chunk_id
    assert index.write_and_verify.await_count == 2

    with pytest.raises(FixtureError, match="changed chunking"):
        await service.ingest(base_a, EXAMPLE, Chunking(2, 0))
    changed = DeterministicEmbeddingProvider({"abc": (1,)}, model_id="fixture:new")
    with pytest.raises(FixtureError, match="Incompatible fixture index profile"):
        await FixtureIngestion(metadata, index, changed).ingest(base_a, EXAMPLE)

    with sqlite.connect() as connection:
        assert connection.execute("SELECT count(*) FROM fixture_chunks").fetchone() == (
            2,
        )
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            connection.execute(
                """INSERT INTO fixture_documents
                   SELECT 'duplicate', knowledge_base_id, digest, source_id, display_name,
                          media_type, extraction_status
                   FROM fixture_documents WHERE id = ?""",
                (first.document_id,),
            )
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            connection.execute(
                "INSERT INTO fixture_chunks VALUES (?, ?, ?, ?, ?, ?)",
                ("orphan", "nonexistent", 0, 0, 1, "a"),
            )


async def test_invalid_input_and_scope_have_no_side_effects(
    sqlite: SQLiteStore,
    embedder: DeterministicEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = FixtureStore(sqlite)
    index = IndexStub()
    provider_call = AsyncMock()
    monkeypatch.setattr(embedder, "embed_documents", provider_call)
    monkeypatch.setattr(embedder, "embed_query", provider_call)
    service = FixtureIngestion(metadata, index, embedder)
    base = metadata.create_knowledge_base()

    with pytest.raises(FixtureError):
        await service.ingest(base, TextFixture(b"\xff", "source", "name"))
    with pytest.raises(FixtureError, match="Unknown"):
        await service.ingest("missing", EXAMPLE)
    with pytest.raises(FixtureError, match="Unknown"):
        await service.inspect("", "query")
    assert await service.inspect(base, "query") == ()
    provider_call.assert_not_called()
    index.write_and_verify.assert_not_called()
    with sqlite.connect() as connection:
        assert connection.execute(
            "SELECT count(*) FROM fixture_documents"
        ).fetchone() == (0,)


@pytest.mark.parametrize("batch", [(), ((1,),), ((float("nan"), 0),), ((0, 0),), None])
async def test_provider_failure_and_invalid_vectors_never_publish(
    sqlite: SQLiteStore,
    embedder: DeterministicEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
    batch: object,
) -> None:
    metadata = FixtureStore(sqlite)
    base = metadata.create_knowledge_base()
    index = IndexStub()
    provider = AsyncMock(
        return_value=batch,
        side_effect=RuntimeError("private detail") if batch is None else None,
    )
    monkeypatch.setattr(embedder, "embed_documents", provider)
    service = FixtureIngestion(metadata, index, embedder)
    with pytest.raises(FixtureIndexingError, match="^Fixture embedding failed$"):
        await service.ingest(base, EXAMPLE)
    index.write_and_verify.assert_not_called()
    assert await service.inspect(base, "query") == ()
    with sqlite.connect() as connection:
        assert connection.execute("SELECT state FROM fixture_revisions").fetchall() == [
            ("failed",)
        ]


@pytest.mark.parametrize("failure", ["projection", "publication"])
async def test_failure_after_staging_preserves_ready_data_and_allows_one_retry(
    sqlite: SQLiteStore,
    embedder: DeterministicEmbeddingProvider,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    metadata = FixtureStore(sqlite)
    index = IndexStub()
    base = metadata.create_knowledge_base()
    service = FixtureIngestion(metadata, index, embedder)
    original = await service.ingest(base, EXAMPLE)
    extra = TextFixture(b"query", "extra", "extra.txt")

    with monkeypatch.context() as patch:
        if failure == "projection":
            index.write_and_verify.side_effect = RuntimeError("Qdrant write failed")
        else:

            def fail_publication(_revision: object) -> None:
                raise sqlite3.OperationalError("private path")

            patch.setattr(metadata, "publish", fail_publication)
        with pytest.raises(FixtureIndexingError, match=f"^Fixture {failure} failed$"):
            await service.ingest(base, extra)

    _, points = index.write_and_verify.call_args.args
    failed = points[0][0]
    index.rank.return_value = (
        RankedPoint(failed, 1),
        RankedPoint(original.chunks[0].ref, 0.5),
    )
    assert await service.inspect(base, "query") == original.chunks
    index.write_and_verify.side_effect = None
    retry = await service.ingest(base, extra)
    assert retry.document_id == failed.document_id
    assert retry.revision_id != failed.revision_id
    assert (await service.ingest(base, extra)).already_ready
    assert metadata.eligible_chunk(failed) is None


async def test_abandoned_intent_fails_closed_and_failed_retries_are_bounded(
    sqlite: SQLiteStore,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    metadata = FixtureStore(sqlite)
    index = IndexStub()
    service = FixtureIngestion(metadata, index, embedder)
    base = metadata.create_knowledge_base()
    config = Chunking()
    staged = metadata.stage(
        base,
        EXAMPLE,
        config,
        IndexProfile(index.collection, embedder.model_id, 2),
        chunk_text(extract_text(EXAMPLE), config),
    )
    with pytest.raises(FixtureError, match="active or interrupted"):
        await service.ingest(base, EXAMPLE)
    assert metadata.eligible_chunk(staged.chunks[0].ref) is None
    assert await service.inspect(base, "query") == ()
    metadata.fail(staged)
    with pytest.raises(FixtureError, match="no longer active"):
        metadata.publish(staged)
    index.write_and_verify.side_effect = RuntimeError("incomplete projection")
    with pytest.raises(FixtureIndexingError, match="projection failed"):
        await service.ingest(base, EXAMPLE)
    with pytest.raises(FixtureError, match="retry limit"):
        await service.ingest(base, EXAMPLE)
    assert index.write_and_verify.await_count == 1


async def test_inspection_rechecks_exact_sqlite_references(
    sqlite: SQLiteStore,
    embedder: DeterministicEmbeddingProvider,
) -> None:
    metadata = FixtureStore(sqlite)
    index = IndexStub()
    service = FixtureIngestion(metadata, index, embedder)
    base, other = metadata.create_knowledge_base(), metadata.create_knowledge_base()
    first = await service.ingest(base, EXAMPLE)
    second = await service.ingest(other, EXAMPLE)
    point = first.chunks[0].ref
    forged = PointRef(point.chunk_id, base, second.document_id, point.revision_id)
    index.rank.return_value = tuple(
        RankedPoint(ref, 1) for ref in (second.chunks[0].ref, forged, point)
    )
    assert await service.inspect(base, "query") == first.chunks
    _, scopes, _, _ = index.rank.call_args.args
    assert scopes == (RevisionScope(base, (first.revision_id,)),)
