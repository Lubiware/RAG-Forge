from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def copy_policy(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text())


def test_default_profile_denies_connections_even_if_caught(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(
        """
        import socket
        import sys
        import pytest

        @pytest.mark.parametrize("address", [("127.0.0.1", 6333), ("192.0.2.1", 443)])
        def test_caught_blocked_connect(address):
            with socket.socket() as client:
                with pytest.raises(PermissionError, match="Test network policy denied"):
                    sys.audit("socket.connect", client, address)
        """
    )

    result = pytester.runpytest_subprocess("-q")

    result.assert_outcomes(passed=2, errors=2)
    result.stdout.fnmatch_lines(
        ["*Unexpected test network operations: socket.connect*"]
    )


def test_collection_denies_network_even_if_import_catches_it(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(
        """
        import socket
        import sys
        import pytest

        with socket.socket() as client:
            with pytest.raises(PermissionError, match="Test network policy denied"):
                sys.audit("socket.connect", client, ("127.0.0.1", 6333))

        def test_never_runs():
            pytest.fail("collection denial was ignored")
        """
    )

    result = pytester.runpytest_subprocess("--collect-only", "-q")

    assert result.ret == pytest.ExitCode.TESTS_FAILED
    result.stdout.fnmatch_lines(
        ["*Unexpected collection network operations: socket.connect*"]
    )


def test_integration_profile_only_allows_configured_loopback_tcp(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_FORGE_QDRANT_URL", "http://127.0.0.1:16333")
    pytester.makeini("[pytest]\nmarkers =\n    qdrant_integration\n")
    pytester.makepyfile(
        """
        import socket
        import sys
        import pytest

        @pytest.mark.qdrant_integration
        def test_configured_endpoint():
            with socket.socket() as tcp, socket.socket(type=socket.SOCK_DGRAM) as udp:
                sys.audit("socket.connect", tcp, ("127.0.0.1", 16333))
                sys.audit("socket.getaddrinfo", "127.0.0.1", 16333)
                for client, address in [
                    (tcp, ("127.0.0.1", 6333)),
                    (tcp, ("192.0.2.1", 16333)),
                    (udp, ("127.0.0.1", 16333)),
                ]:
                    with pytest.raises(PermissionError, match="Test network policy denied"):
                        sys.audit("socket.connect", client, address)

                for host, port in [("unexpected.invalid", 16333), ("127.0.0.1", 6333)]:
                    with pytest.raises(PermissionError, match="Test network policy denied"):
                        sys.audit("socket.getaddrinfo", host, port)
        """
    )

    result = pytester.runpytest_subprocess("-q", "-m", "qdrant_integration")

    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(
        [
            "*Unexpected test network operations: socket.connect, socket.connect, "
            "socket.connect, socket.getaddrinfo, socket.getaddrinfo*"
        ]
    )
