import asyncio
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from rag_forge.api import ReadinessCheck, create_app
from rag_forge.config import Settings

BASE_URL = "http://127.0.0.1:8000"
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@asynccontextmanager
async def local_client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url=BASE_URL
        ) as client:
            yield client


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("RAG_FORGE_READINESS_TIMEOUT_SECONDS", raising=False)
    return Settings(
        sqlite_path=tmp_path / "test.sqlite3", qdrant_url="http://127.0.0.1:6333"
    )


@asynccontextmanager
async def fake_qdrant(_url: str) -> AsyncIterator[ReadinessCheck]:
    yield available


async def test_probe_contracts_without_network(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[str] = []

    def deny_network(*_args: object, **_kwargs: object) -> None:
        attempts.append("outbound socket operation")
        raise AssertionError("Probe attempted external network access")

    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)

    async with local_client(create_app(settings, qdrant_factory=fake_qdrant)) as client:
        health = await client.get("/health")
        ready = await client.get("/ready")

    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready"}
    assert not attempts


async def available() -> bool:
    return True


async def unavailable() -> bool:
    return False


async def failing() -> bool:
    raise RuntimeError("private-dependency-error")


async def stalled() -> bool:
    await asyncio.Event().wait()
    return True


async def test_all_registered_checks_can_pass(settings: Settings) -> None:
    app = create_app(
        settings, readiness_checks=(available, available), qdrant_factory=fake_qdrant
    )
    async with local_client(app) as client:
        assert (await client.get("/ready")).json() == {"status": "ready"}


@pytest.mark.parametrize("check", [unavailable, failing, stalled])
async def test_failed_readiness_is_safe_and_does_not_affect_liveness(
    check: ReadinessCheck, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_FORGE_READINESS_TIMEOUT_SECONDS", "0.2")
    monkeypatch.setenv("RAG_FORGE_SQLITE_PATH", str(tmp_path / "test.sqlite3"))
    monkeypatch.setenv("RAG_FORGE_QDRANT_URL", BASE_URL)
    app = create_app(readiness_checks=(available, check), qdrant_factory=fake_qdrant)

    async with local_client(app) as client:
        ready = await client.get("/ready")
        health = await client.get("/health")

    assert ready.status_code == 503
    assert ready.json() == {"status": "not_ready"}
    assert "private-dependency-error" not in ready.text
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}


async def test_openapi_available_with_probe_contracts(settings: Settings) -> None:
    async with local_client(create_app(settings, qdrant_factory=fake_qdrant)) as client:
        response = await client.get("/openapi.json")
        assert (await client.get("/docs")).status_code == 200

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"] == {
        "title": settings.app_name,
        "version": settings.app_version,
    }
    assert set(schema["paths"]) == {"/health", "/ready"}
    assert "503" in schema["paths"]["/ready"]["get"]["responses"]


async def test_host_and_origin_allowlists(settings: Settings) -> None:
    async with local_client(create_app(settings, qdrant_factory=fake_qdrant)) as client:
        assert (
            await client.get("/health", headers={"host": "unexpected.invalid"})
        ).status_code == 400
        response = await client.get(
            "/ready", headers={"origin": "https://unexpected.invalid"}
        )
        assert response.status_code == 403
        assert "access-control-allow-origin" not in response.headers
        assert (
            await client.get("/health", headers={"origin": BASE_URL})
        ).status_code == 200


@pytest.mark.parametrize(
    ("sqlite_available", "qdrant_available"),
    [(True, True), (False, True), (True, False), (False, False)],
)
async def test_storage_readiness_and_lifespan(
    settings: Settings, sqlite_available: bool, qdrant_available: bool
) -> None:
    opened = False
    closed = False

    async def probe() -> bool:
        assert opened and not closed
        return qdrant_available

    @asynccontextmanager
    async def qdrant_factory(url: str) -> AsyncIterator[ReadinessCheck]:
        nonlocal opened, closed
        assert url == settings.qdrant_url
        opened = True
        try:
            yield probe
        finally:
            closed = True

    app = create_app(settings, qdrant_factory=qdrant_factory)
    async with local_client(app) as client:
        assert settings.sqlite_path.is_file()
        if not sqlite_available:
            settings.sqlite_path.rename(settings.sqlite_path.with_suffix(".offline"))

        ready = await client.get("/ready")
        expected_ready = sqlite_available and qdrant_available
        assert ready.status_code == (200 if expected_ready else 503)
        assert ready.json() == {"status": "ready" if expected_ready else "not_ready"}
        assert (await client.get("/health")).json() == {"status": "ok"}
        assert settings.sqlite_path.exists() == sqlite_available

    assert opened and closed
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url=BASE_URL
    ) as client:
        assert (await client.get("/ready")).status_code == 503


async def test_startup_failure_is_safe(settings: Settings) -> None:
    settings.sqlite_path.mkdir()
    app = create_app(settings, qdrant_factory=fake_qdrant)

    with pytest.raises(RuntimeError, match="^SQLite initialization failed$") as error:
        async with local_client(app):
            pytest.fail("Startup should not succeed")

    assert error.value.__suppress_context__
    assert str(settings.sqlite_path) not in str(error.value)


async def test_readiness_uses_one_deadline_and_cleans_up(settings: Settings) -> None:
    config = Settings(
        sqlite_path=settings.sqlite_path,
        qdrant_url=settings.qdrant_url,
        readiness_timeout_seconds=0.4,
    )
    entered_second = asyncio.Event()
    cleaned_up = asyncio.Event()

    async def first() -> bool:
        await asyncio.sleep(0.25)
        return True

    async def second() -> bool:
        entered_second.set()
        try:
            await asyncio.sleep(0.25)
            return True
        finally:
            cleaned_up.set()

    app = create_app(
        config, readiness_checks=(first, second), qdrant_factory=fake_qdrant
    )
    async with local_client(app) as client:
        response = await client.get("/ready")

    assert entered_second.is_set()
    assert cleaned_up.is_set()
    assert response.status_code == 503
