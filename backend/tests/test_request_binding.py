from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import Depends, Request
from fastapi.testclient import TestClient

from rag_forge.api import ReadinessCheck, create_app
from rag_forge.config import Settings
from rag_forge.persistence.sqlite import SQLiteStore
from rag_forge.request_binding import BOOTSTRAP_HEADER, TOKEN_HEADER

ORIGIN = "http://127.0.0.1:8000"
ISSUE = "/local/request-binding"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        Settings(sqlite_path=tmp_path / "state.sqlite3"), qdrant_factory=fake_qdrant
    )

    @app.post(
        "/test-sensitive", dependencies=[Depends(app.state.request_binding.require)]
    )
    async def test_only_mutation(request: Request) -> dict[str, bool]:
        request.app.state.invocations += 1
        return {"accepted": True}

    app.state.invocations = 0
    return TestClient(app, base_url=ORIGIN)


def token(client: TestClient) -> str:
    response = client.post(ISSUE, headers={"Origin": ORIGIN, BOOTSTRAP_HEADER: "1"})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in response.headers
    assert set(response.json()) == {"token"}
    return response.json()["token"]


def test_same_origin_bootstrap_and_bound_request(client: TestClient) -> None:
    first = token(client)
    assert len(first) >= 43
    assert token(client) == first
    reply = client.post(
        "/test-sensitive", headers={"Origin": ORIGIN, TOKEN_HEADER: first}
    )
    assert reply.json() == {"accepted": True}
    assert client.app.state.invocations == 1
    assert ISSUE not in client.get("/openapi.json").json()["paths"]
    assert client.post("/query").status_code == 503


@pytest.mark.parametrize(
    "headers,status",
    [
        ([("origin", "http://not-local.invalid")], 403),
        ([("origin", "null")], 403),
        ([("origin", "http://127.0.0.1:8000/")], 403),
        ([("origin", "http://localhost:8000")], 403),
        ([("origin", ORIGIN), ("origin", ORIGIN)], 403),
        ([("origin", ORIGIN), ("host", "not-local.invalid:8000")], 400),
        (
            [
                ("origin", ORIGIN),
                ("host", "127.0.0.1:8000"),
                ("host", "localhost:8000"),
            ],
            403,
        ),
        ([], 403),
    ],
)
def test_untrusted_origins_and_hosts_cannot_bootstrap_or_execute(
    client: TestClient,
    headers: list[tuple[str, str]],
    status: int,
) -> None:
    valid = token(client)
    issued = client.post(ISSUE, headers=[*headers, (BOOTSTRAP_HEADER, "1")])
    rejected = client.post("/test-sensitive", headers=[*headers, (TOKEN_HEADER, valid)])
    assert issued.status_code == rejected.status_code == status
    assert valid not in issued.text + rejected.text
    assert client.app.state.invocations == 0


@pytest.mark.parametrize(
    "kind", ["missing", "wrong", "duplicate", "stale", "non_ascii"]
)
def test_bound_route_rejects_invalid_credentials(
    client: TestClient, tmp_path: Path, kind: str
) -> None:
    valid = token(client)
    other = TestClient(
        create_app(Settings(sqlite_path=tmp_path / "other.sqlite3")), base_url=ORIGIN
    )
    stale = token(other)
    assert stale != valid
    values = {
        "missing": [],
        "wrong": [(TOKEN_HEADER, str(uuid4()))],
        "duplicate": [(TOKEN_HEADER, valid), (TOKEN_HEADER, valid)],
        "stale": [(TOKEN_HEADER, stale)],
        "non_ascii": [(TOKEN_HEADER.encode(), b"\xff" * len(valid))],
    }[kind]
    origin = (b"origin", ORIGIN.encode()) if kind == "non_ascii" else ("origin", ORIGIN)
    reply = client.post("/test-sensitive", headers=[origin, *values])
    assert reply.status_code == 403
    assert reply.json() == {"detail": "Local request required"}
    assert client.app.state.invocations == 0


def test_issuance_requires_custom_header_and_is_not_an_unrestricted_route(
    client: TestClient,
    tmp_path: Path,
) -> None:
    settings = Settings(sqlite_path=tmp_path / "state.sqlite3")
    with client:
        assert client.get("/health").status_code == 200
        assert client.post(ISSUE, headers={"Origin": ORIGIN}).status_code == 403
        assert (
            client.post(
                ISSUE, headers={"Origin": ORIGIN, BOOTSTRAP_HEADER: "wrong"}
            ).status_code
            == 403
        )
        assert client.get(ISSUE, headers={"Origin": ORIGIN}).status_code == 405
        assert (
            client.options(
                ISSUE,
                headers={
                    "Origin": "http://not-local.invalid",
                    "Access-Control-Request-Method": "POST",
                },
            ).status_code
            == 403
        )
        token(client)
        assert client.app.state.invocations == 0
        with SQLiteStore(settings.sqlite_path).connect() as db:
            for table in ("spending_policy", "paid_approvals", "paid_attempts"):
                assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)


@asynccontextmanager
async def fake_qdrant(_url: str) -> AsyncIterator[ReadinessCheck]:
    async def check() -> bool:
        return True

    yield check
