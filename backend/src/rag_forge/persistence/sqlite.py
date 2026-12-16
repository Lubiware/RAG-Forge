"""SQLite connections, schema migrations, and local readiness."""

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path

from rag_forge.persistence.spending_schema import SPENDING_MIGRATION

LOCK_TIMEOUT_SECONDS = 0.1
MIGRATIONS = (
    ("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY)",),
    (
        """CREATE TABLE knowledge_bases (
            id TEXT PRIMARY KEY NOT NULL,
            collection TEXT,
            model_id TEXT,
            dimensions INTEGER,
            CHECK ((collection IS NULL AND model_id IS NULL AND dimensions IS NULL)
                OR (collection IS NOT NULL AND model_id IS NOT NULL
                    AND dimensions IS NOT NULL AND dimensions > 0))
        )""",
        """CREATE TABLE fixture_documents (
            id TEXT PRIMARY KEY NOT NULL,
            knowledge_base_id TEXT NOT NULL REFERENCES knowledge_bases(id),
            digest TEXT NOT NULL CHECK (length(digest) = 64),
            source_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            media_type TEXT NOT NULL CHECK (media_type = 'text/plain'),
            extraction_status TEXT NOT NULL CHECK (extraction_status = 'extracted'),
            UNIQUE (knowledge_base_id, digest)
        )""",
        """CREATE TABLE fixture_revisions (
            id TEXT PRIMARY KEY NOT NULL,
            document_id TEXT NOT NULL REFERENCES fixture_documents(id),
            attempt INTEGER NOT NULL CHECK (attempt IN (1, 2)),
            state TEXT NOT NULL CHECK (state IN ('staged', 'ready', 'failed')),
            chunking_version TEXT NOT NULL,
            chunk_size INTEGER NOT NULL CHECK (chunk_size > 0),
            overlap INTEGER NOT NULL CHECK (overlap >= 0 AND overlap < chunk_size),
            UNIQUE (document_id, attempt)
        )""",
        """CREATE UNIQUE INDEX one_live_fixture_revision
            ON fixture_revisions (document_id) WHERE state IN ('staged', 'ready')""",
        """CREATE TABLE fixture_chunks (
            id TEXT PRIMARY KEY NOT NULL,
            revision_id TEXT NOT NULL REFERENCES fixture_revisions(id),
            ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
            start_offset INTEGER NOT NULL CHECK (start_offset >= 0),
            end_offset INTEGER NOT NULL CHECK (end_offset > start_offset),
            text TEXT NOT NULL CHECK (length(text) > 0),
            UNIQUE (revision_id, ordinal)
        )""",
    ),
    SPENDING_MIGRATION,
)


class SQLiteStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def connect(self, *, create: bool = False) -> Iterator[sqlite3.Connection]:
        """Open a thread-owned connection; uncommitted work is discarded on close."""
        mode = "rwc" if create else "rw"
        connection = sqlite3.connect(
            f"{self.path.as_uri()}?mode={mode}",
            uri=True,
            timeout=LOCK_TIMEOUT_SECONDS,
            autocommit=True,
        )
        with closing(connection):
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection

    def initialize(self) -> None:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connect(create=True) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                metadata_exists = connection.execute(
                    "SELECT 1 FROM sqlite_schema WHERE type = ? AND name = ?",
                    ("table", "schema_migrations"),
                ).fetchone()
                if metadata_exists:
                    applied = connection.execute(
                        "SELECT version FROM schema_migrations ORDER BY version"
                    ).fetchall()
                    if not applied or applied != [
                        (version,) for version in range(1, len(applied) + 1)
                    ]:
                        raise RuntimeError("Invalid SQLite migration history")
                    current_version = len(applied)
                    if current_version > len(MIGRATIONS):
                        raise RuntimeError("Unsupported newer SQLite schema")
                else:
                    current_version = 0

                for version, statements in enumerate(
                    MIGRATIONS[current_version:], start=current_version + 1
                ):
                    for statement in statements:
                        connection.execute(statement)
                    connection.execute(
                        "INSERT INTO schema_migrations (version) VALUES (?)", (version,)
                    )
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    def ready(self) -> bool:
        try:
            with self.connect() as connection:
                latest = connection.execute(
                    "SELECT version FROM schema_migrations ORDER BY version DESC LIMIT 1"
                ).fetchone()
                return latest == (len(MIGRATIONS),)
        except sqlite3.Error:
            return False


@asynccontextmanager
async def open_sqlite(
    path: Path,
) -> AsyncIterator[Callable[[], Awaitable[bool]]]:
    store = SQLiteStore(path)
    try:
        await asyncio.to_thread(store.initialize)
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        raise RuntimeError("SQLite initialization failed") from None

    probe: asyncio.Task[bool] | None = None

    async def ready() -> bool:
        nonlocal probe
        # A request timeout must not orphan a thread or spawn more probes behind it.
        if probe is None or probe.done():
            probe = asyncio.create_task(asyncio.to_thread(store.ready))
        return await asyncio.shield(probe)

    try:
        yield ready
    finally:
        if probe is not None:
            await probe
