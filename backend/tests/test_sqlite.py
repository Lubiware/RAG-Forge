import asyncio
import sqlite3
from pathlib import Path
from threading import Event

import pytest

from rag_forge.persistence import sqlite
from rag_forge.persistence.sqlite import SQLiteStore, open_sqlite


def test_initialize_is_persistent_and_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "state" / "rag forge.sqlite3"
    SQLiteStore(path).initialize()

    reopened = SQLiteStore(path)
    reopened.initialize()

    assert reopened.ready()
    with reopened.connect() as connection:
        assert connection.execute(
            "SELECT version FROM schema_migrations"
        ).fetchall() == [(1,), (2,), (3,)]
        assert connection.execute("PRAGMA busy_timeout").fetchone() == (100,)
        assert connection.execute(
            "SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name"
        ).fetchall() == [
            ("fixture_chunks",),
            ("fixture_documents",),
            ("fixture_revisions",),
            ("knowledge_bases",),
            ("paid_approvals",),
            ("paid_attempts",),
            ("schema_migrations",),
            ("spending_policy",),
        ]


def test_migration_order_and_atomic_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SQLiteStore(tmp_path / "test.sqlite3")
    store.initialize()
    first = sqlite.MIGRATIONS
    second = ("CREATE TABLE marker (value TEXT NOT NULL)",)
    monkeypatch.setattr(
        sqlite, "MIGRATIONS", (*first, second, ("INSERT INTO unknown VALUES (1)",))
    )

    with pytest.raises(sqlite3.OperationalError):
        store.initialize()

    with store.connect() as connection:
        assert connection.execute(
            "SELECT version FROM schema_migrations"
        ).fetchall() == [(1,), (2,), (3,)]
        assert (
            connection.execute(
                "SELECT name FROM sqlite_schema WHERE name = ?", ("marker",)
            ).fetchone()
            is None
        )

    third = ("INSERT INTO marker (value) VALUES ('migrated')",)
    monkeypatch.setattr(sqlite, "MIGRATIONS", (*first, second, third))
    store.initialize()
    store.initialize()

    with store.connect() as connection:
        assert connection.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall() == [(1,), (2,), (3,), (4,), (5,)]
        assert connection.execute("SELECT value FROM marker").fetchall() == [
            ("migrated",)
        ]


def test_rejects_newer_schema(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "test.sqlite3")
    store.initialize()
    with store.connect() as connection:
        connection.execute("INSERT INTO schema_migrations (version) VALUES (?)", (4,))

    assert not store.ready()
    with pytest.raises(RuntimeError, match="Unsupported newer SQLite schema"):
        store.initialize()


def test_upgrade_v1_preserves_history_and_existing_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SQLiteStore(tmp_path / "v1.sqlite3")
    with monkeypatch.context() as patch:
        patch.setattr(sqlite, "MIGRATIONS", sqlite.MIGRATIONS[:1])
        store.initialize()
        with store.connect() as connection:
            connection.execute("CREATE TABLE prior_data (value TEXT)")
            connection.execute("INSERT INTO prior_data VALUES (?)", ("preserve me",))

    store.initialize()
    store.initialize()
    with store.connect() as connection:
        assert connection.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall() == [(1,), (2,), (3,)]
        assert connection.execute("SELECT value FROM prior_data").fetchone() == (
            "preserve me",
        )


def test_connection_enforces_foreign_keys_and_rolls_back_on_close(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "test.sqlite3")
    store.initialize()

    with store.connect() as connection:
        connection.execute("BEGIN")
        connection.execute(
            "CREATE TABLE test_child (version INTEGER REFERENCES schema_migrations)"
        )
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            connection.execute("INSERT INTO test_child (version) VALUES (?)", (999,))

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")
    with store.connect() as reopened:
        assert reopened.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert (
            reopened.execute(
                "SELECT name FROM sqlite_schema WHERE name = ?", ("test_child",)
            ).fetchone()
            is None
        )


def test_readiness_handles_lock_and_recovers(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "test.sqlite3")
    store.initialize()
    with store.connect() as connection:
        connection.execute("BEGIN EXCLUSIVE")
        assert not store.ready()
        connection.execute("ROLLBACK")

    assert store.ready()


def test_timed_out_sqlite_await_does_not_abandon_or_duplicate_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = Event()
    release = Event()
    calls: list[None] = []

    def controlled_probe(_store: SQLiteStore) -> bool:
        calls.append(None)
        entered.set()
        return release.wait(timeout=3)

    monkeypatch.setattr(SQLiteStore, "ready", controlled_probe)

    async def verify() -> None:
        async with open_sqlite(tmp_path / "test.sqlite3") as ready:
            first = asyncio.create_task(ready())
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                second = asyncio.create_task(ready())
                await asyncio.sleep(0)
                assert not second.done()
            finally:
                release.set()
            assert await second
        assert len(calls) == 1

    asyncio.run(verify())


def test_upgrade_v2_preserves_ready_fixture_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SQLiteStore(tmp_path / "v2.sqlite3")
    with monkeypatch.context() as patch:
        patch.setattr(sqlite, "MIGRATIONS", sqlite.MIGRATIONS[:2])
        store.initialize()
        with store.connect() as db:
            db.execute(
                "INSERT INTO knowledge_bases VALUES ('base', 'collection', 'model', 3)"
            )
            db.execute(
                """INSERT INTO fixture_documents VALUES
                   ('document', 'base', ?, 'source', 'fixture.txt', 'text/plain', 'extracted')""",
                ("a" * 64,),
            )
            db.execute(
                "INSERT INTO fixture_revisions VALUES ('revision', 'document', 1, 'ready', 'v2', 8, 0)"
            )
            db.execute(
                "INSERT INTO fixture_chunks VALUES ('chunk', 'revision', 0, 0, 7, 'fixture')"
            )

    store.initialize()
    store.initialize()

    with store.connect() as db:
        assert db.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall() == [
            (1,),
            (2,),
            (3,),
        ]
        assert db.execute(
            """SELECT c.text, r.state, b.model_id FROM fixture_chunks c
               JOIN fixture_revisions r ON c.revision_id = r.id
               JOIN fixture_documents d ON r.document_id = d.id
               JOIN knowledge_bases b ON d.knowledge_base_id = b.id"""
        ).fetchall() == [("fixture", "ready", "model")]
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (0,)
