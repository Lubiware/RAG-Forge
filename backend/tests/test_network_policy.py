from pathlib import Path

import pytest


def test_denied_outbound_call_fails_even_if_caught(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text())
    pytester.makepyfile(
        """
        import socket
        import pytest

        def test_caught_blocked_connect():
            with socket.socket() as client:
                with pytest.raises(PermissionError, match="Test network policy denied"):
                    client.connect(("192.0.2.1", 443))
        """
    )

    result = pytester.runpytest_subprocess("-q")

    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(
        ["*Unexpected test network operations: socket.connect*"]
    )
