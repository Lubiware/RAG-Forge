"""Test-process network policy; not an OS-level sandbox."""

import socket
import sys
from collections.abc import Iterator
from urllib.parse import urlsplit

import pytest

pytest_plugins = ("pytester",)

_NETWORK_EVENTS = {
    "socket.bind",
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyaddr",
    "socket.gethostbyname",
    "socket.getnameinfo",
    "socket.sendmsg",
    "socket.sendto",
}
_denied: list[str] | None = None
_qdrant_port: int | None = None


def _audit_network(event: str, args: tuple[object, ...]) -> None:
    if _denied is None or event not in _NETWORK_EVENTS:
        return

    if _qdrant_port is not None:
        if event == "socket.getaddrinfo" and args[:2] in (
            ("127.0.0.1", _qdrant_port),
            (b"127.0.0.1", _qdrant_port),
        ):
            return
        if event == "socket.connect":
            sock, address = args
            if (
                isinstance(sock, socket.socket)
                and sock.family == socket.AF_INET
                and sock.type == socket.SOCK_STREAM
                and address == ("127.0.0.1", _qdrant_port)
            ):
                return

    _denied.append(event)
    raise PermissionError(f"Test network policy denied {event}")


sys.addaudithook(_audit_network)


@pytest.fixture(autouse=True)
def test_network_policy(request: pytest.FixtureRequest) -> Iterator[None]:
    global _denied, _qdrant_port

    if request.node.get_closest_marker("qdrant_integration"):
        if request.config.getoption("markexpr") != "qdrant_integration":
            pytest.skip("Select the explicit -m qdrant_integration profile")

        from rag_forge.config import Settings

        _qdrant_port = urlsplit(Settings().qdrant_url).port

    denied: list[str] = []
    _denied = denied
    try:
        yield
    finally:
        _denied = None
        _qdrant_port = None
        if denied:
            pytest.fail(f"Unexpected test network operations: {', '.join(denied)}")
