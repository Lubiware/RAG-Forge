from importlib.metadata import version

import pytest
from pydantic import ValidationError

from rag_forge.config import Settings

TIMEOUT_ENV = "RAG_FORGE_READINESS_TIMEOUT_SECONDS"


def test_default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TIMEOUT_ENV, raising=False)

    settings = Settings()

    assert settings.app_name == "RAG Forge"
    assert settings.app_version == version("rag-forge")
    assert settings.readiness_timeout_seconds == 1.0


def test_environment_override_is_read_per_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(TIMEOUT_ENV, raising=False)
    original = Settings()

    with monkeypatch.context() as environment:
        environment.setenv(TIMEOUT_ENV, "0.25")
        assert Settings().readiness_timeout_seconds == 0.25
        assert original.readiness_timeout_seconds == 1.0

    assert Settings().readiness_timeout_seconds == 1.0


@pytest.mark.parametrize("invalid_value", ["private-input-marker", "0", "6", "nan"])
def test_invalid_environment_timeout_is_rejected(
    monkeypatch: pytest.MonkeyPatch, invalid_value: str
) -> None:
    monkeypatch.setenv(TIMEOUT_ENV, invalid_value)

    with pytest.raises(ValidationError) as error:
        Settings()

    assert "readiness_timeout_seconds" in str(error.value)
    assert "private-input-marker" not in str(error.value)
