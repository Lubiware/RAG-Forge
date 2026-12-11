"""SQLite connections, schema migrations, and local readiness."""

import asyncio
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from pathlib import Path

LOCK_TIMEOUT_SECONDS = 0.1
MIGRATIONS = (("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY)",),)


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
