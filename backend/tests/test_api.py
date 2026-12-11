import asyncio
import socket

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


def local_client(app: FastAPI) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("RAG_FORGE_READINESS_TIMEOUT_SECONDS", raising=False)
    return Settings()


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

    async with local_client(create_app(settings)) as client:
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
    app = create_app(settings, readiness_checks=(available, available))
    async with local_client(app) as client:
        assert (await client.get("/ready")).json() == {"status": "ready"}


@pytest.mark.parametrize("check", [unavailable, failing, stalled])
async def test_failed_readiness_is_safe_and_does_not_affect_liveness(
    check: ReadinessCheck, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_FORGE_READINESS_TIMEOUT_SECONDS", "0.01")
    app = create_app(readiness_checks=(available, check))

    async with local_client(app) as client:
        ready = await client.get("/ready")
        health = await client.get("/health")

    assert ready.status_code == 503
    assert ready.json() == {"status": "not_ready"}
    assert "private-dependency-error" not in ready.text
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}


async def test_openapi_available_with_probe_contracts(settings: Settings) -> None:
    async with local_client(create_app(settings)) as client:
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
    async with local_client(create_app(settings)) as client:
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
