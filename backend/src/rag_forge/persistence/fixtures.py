"""Authoritative metadata and publication state for controlled fixtures."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from hashlib import sha256
from sqlite3 import Connection
from uuid import uuid4, uuid5

from rag_forge.ingestion.models import (
    FixtureChunk,
    FixtureRevision,
    IndexProfile,
    PointRef,
    RevisionScope,
)
from rag_forge.ingestion.text import (
    CHUNKING_VERSION,
    Chunking,
    FixtureError,
    Passage,
    TextFixture,
)
from rag_forge.persistence.sqlite import SQLiteStore

MAX_READY_REVISIONS = 128


class FixtureStore:
    def __init__(self, sqlite: SQLiteStore) -> None:
        self._sqlite = sqlite

    @contextmanager
    def _write(self) -> Iterator[Connection]:
        with self._sqlite.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
            # Closing the connection rolls back on any exceptional exit.

    def create_knowledge_base(self) -> str:
        identifier = str(uuid4())
        with self._write() as connection:
            connection.execute(
                "INSERT INTO knowledge_bases (id) VALUES (?)", (identifier,)
            )
        return identifier

    @staticmethod
    def _check_scope(
        connection: Connection, base_id: str, profile: IndexProfile
    ) -> bool:
        row = connection.execute(
            "SELECT collection, model_id, dimensions FROM knowledge_bases WHERE id = ?",
            (base_id,),
        ).fetchone()
        if row is None:
            raise FixtureError("Unknown fixture knowledge base")
        if row[0] is None:
            return False
        if row != (profile.collection, profile.model_id, profile.dimensions):
            raise FixtureError("Incompatible fixture index profile")
        return True

    def stage(
        self,
        base_id: str,
        fixture: TextFixture,
        config: Chunking,
        profile: IndexProfile,
        passages: Sequence[Passage],
    ) -> FixtureRevision:
        digest = sha256(fixture.content).hexdigest()
        chunk_config = (CHUNKING_VERSION, config.size, config.overlap)
        with self._write() as connection:
            if not self._check_scope(connection, base_id, profile):
                connection.execute(
                    """UPDATE knowledge_bases SET collection = ?, model_id = ?, dimensions = ?
                       WHERE id = ?""",
                    (profile.collection, profile.model_id, profile.dimensions, base_id),
                )
            previous = connection.execute(
                """SELECT d.id, r.id, r.state, r.attempt, r.chunking_version,
                          r.chunk_size, r.overlap
                   FROM fixture_documents d JOIN fixture_revisions r ON r.document_id = d.id
                   WHERE d.knowledge_base_id = ? AND d.digest = ?
                   ORDER BY r.attempt DESC LIMIT 1""",
                (base_id, digest),
            ).fetchone()
            attempt = 1
            if previous is None:
                document_id = str(uuid4())
                connection.execute(
                    """INSERT INTO fixture_documents
                       (id, knowledge_base_id, digest, source_id, display_name, media_type,
                        extraction_status)
                       VALUES (?, ?, ?, ?, ?, ?, 'extracted')""",
                    (
                        document_id,
                        base_id,
                        digest,
                        fixture.source_id,
                        fixture.display_name,
                        fixture.media_type,
                    ),
                )
            else:
                document_id, previous_id, state, attempt, *stored_config = previous
                if tuple(stored_config) != chunk_config:
                    raise FixtureError(
                        "Fixture reindexing with changed chunking is unsupported"
                    )
                if state == "ready":
                    return FixtureRevision(
                        document_id,
                        previous_id,
                        self._chunks(connection, previous_id),
                        True,
                    )
                if state == "staged":
                    raise FixtureError("Fixture indexing is active or interrupted")
                if attempt >= 2:
                    raise FixtureError("Fixture indexing retry limit exhausted")
                attempt += 1

            revision_id = uuid4()
            revision_key = str(revision_id)
            connection.execute(
                """INSERT INTO fixture_revisions
                   (id, document_id, attempt, state, chunking_version, chunk_size, overlap)
                   VALUES (?, ?, ?, 'staged', ?, ?, ?)""",
                (revision_key, document_id, attempt, *chunk_config),
            )
            connection.executemany(
                """INSERT INTO fixture_chunks
                   (id, revision_id, ordinal, start_offset, end_offset, text)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                [
                    (
                        str(uuid5(revision_id, str(i))),
                        revision_key,
                        i,
                        p.start,
                        p.end,
                        p.text,
                    )
                    for i, p in enumerate(passages)
                ],
            )
            return FixtureRevision(
                document_id, revision_key, self._chunks(connection, revision_key), False
            )

    @staticmethod
    def _chunks(connection: Connection, revision_id: str) -> tuple[FixtureChunk, ...]:
        rows = connection.execute(
            """SELECT c.id, d.knowledge_base_id, d.id, r.id, c.ordinal,
                      c.start_offset, c.end_offset, c.text, d.source_id, d.display_name
               FROM fixture_chunks c JOIN fixture_revisions r ON r.id = c.revision_id
               JOIN fixture_documents d ON d.id = r.document_id
               WHERE r.id = ? ORDER BY c.ordinal""",
            (revision_id,),
        )
        return tuple(
            FixtureChunk(
                PointRef(chunk, base, doc, revision),
                ordinal,
                Passage(start, end, text),
                source,
                display,
            )
            for chunk, base, doc, revision, ordinal, start, end, text, source, display in rows
        )

    def publish(self, revision: FixtureRevision) -> None:
        with self._write() as connection:
            updated = connection.execute(
                """UPDATE fixture_revisions SET state = 'ready'
                   WHERE id = ? AND document_id = ? AND state = 'staged'""",
                (revision.revision_id, revision.document_id),
            )
            if updated.rowcount != 1:
                raise FixtureError("Fixture publication intent is no longer active")

    def fail(self, revision: FixtureRevision) -> None:
        with self._write() as connection:
            connection.execute(
                """UPDATE fixture_revisions SET state = 'failed'
                   WHERE id = ? AND document_id = ? AND state = 'staged'""",
                (revision.revision_id, revision.document_id),
            )

    def ready_revisions(self, base_id: str, profile: IndexProfile) -> tuple[str, ...]:
        return self.ready_scope((base_id,), profile)[0].revisions

    def require_staged(
        self, revision: FixtureRevision, profile: IndexProfile
    ) -> RevisionScope:
        with self._sqlite.connect() as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                """SELECT d.knowledge_base_id FROM fixture_revisions r
                   JOIN fixture_documents d ON d.id = r.document_id
                   WHERE r.id = ? AND d.id = ? AND r.state = 'staged'""",
                (revision.revision_id, revision.document_id),
            ).fetchone()
            if (
                row is None
                or revision.already_ready
                or not self._check_scope(connection, row[0], profile)
                or self._chunks(connection, revision.revision_id) != revision.chunks
            ):
                raise FixtureError("Fixture does not match the staged revision")
            return RevisionScope(row[0], (revision.revision_id,))

    def ready_scope(
        self, base_ids: tuple[str, ...], profile: IndexProfile
    ) -> tuple[RevisionScope, ...]:
        with self._sqlite.connect() as connection:
            connection.execute("BEGIN")
            scope = []
            for base_id in base_ids:
                rows = ()
                if self._check_scope(connection, base_id, profile):
                    rows = connection.execute(
                        """SELECT r.id FROM fixture_revisions r
                           JOIN fixture_documents d ON d.id = r.document_id
                           WHERE d.knowledge_base_id = ? AND r.state = 'ready'
                           ORDER BY r.id LIMIT ?""",
                        (base_id, MAX_READY_REVISIONS + 1),
                    ).fetchall()
                if len(rows) > MAX_READY_REVISIONS:
                    raise FixtureError(
                        "Fixture inspection scope exceeds revision limit"
                    )
                scope.append(RevisionScope(base_id, tuple(row[0] for row in rows)))
        return tuple(scope)

    def eligible_chunk(self, ref: PointRef) -> FixtureChunk | None:
        return self.eligible_chunks((ref,))[0]

    def eligible_chunks(
        self, refs: tuple[PointRef, ...]
    ) -> tuple[FixtureChunk | None, ...]:
        with self._sqlite.connect() as connection:
            connection.execute("BEGIN")
            return tuple(self._eligible_chunk(connection, ref) for ref in refs)

    @staticmethod
    def _eligible_chunk(connection: Connection, ref: PointRef) -> FixtureChunk | None:
        row = connection.execute(
            """SELECT c.ordinal, c.start_offset, c.end_offset, c.text,
                          d.source_id, d.display_name
                   FROM fixture_chunks c JOIN fixture_revisions r ON r.id = c.revision_id
                   JOIN fixture_documents d ON d.id = r.document_id
                   WHERE c.id = ? AND r.id = ? AND d.id = ?
                     AND d.knowledge_base_id = ? AND r.state = 'ready'""",
            (ref.chunk_id, ref.revision_id, ref.document_id, ref.knowledge_base_id),
        ).fetchone()
        if row is None:
            return None
        ordinal, start, end, text, source, display = row
        return FixtureChunk(ref, ordinal, Passage(start, end, text), source, display)
