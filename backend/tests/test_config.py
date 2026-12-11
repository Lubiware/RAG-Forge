from importlib.metadata import version
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_forge.config import Settings

TIMEOUT_ENV = "RAG_FORGE_READINESS_TIMEOUT_SECONDS"


def test_default_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TIMEOUT_ENV, raising=False)
    monkeypatch.delenv("RAG_FORGE_SQLITE_PATH", raising=False)
    monkeypatch.delenv("RAG_FORGE_QDRANT_URL", raising=False)

    settings = Settings()
    monkeypatch.chdir(tmp_path)

    assert settings.app_name == "RAG Forge"
    assert settings.app_version == version("rag-forge")
    assert settings.readiness_timeout_seconds == 1.0
    assert settings.sqlite_path.is_absolute()
    assert settings.sqlite_path == Settings().sqlite_path
    assert settings.sqlite_path.parts[-2:] == (".local", "rag-forge.sqlite3")
    assert settings.qdrant_url == "http://127.0.0.1:6333"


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


def test_persistence_environment_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "override.sqlite3"
    monkeypatch.setenv("RAG_FORGE_SQLITE_PATH", str(database))
    monkeypatch.setenv("RAG_FORGE_QDRANT_URL", "http://127.0.0.1:16333/")

    settings = Settings()

    assert settings.sqlite_path == database
    assert settings.qdrant_url == "http://127.0.0.1:16333"


@pytest.mark.parametrize(
    "url",
    [
        "http://example.invalid:6333",
        "http://localhost:6333",
        "http://127.0.0.1:0",
        "http://127.0.0.1:65536",
        "https://127.0.0.1:6333",
        "http://127.0.0.1:6333/private-input-marker",
        "http://private-input-marker@127.0.0.1:6333",
    ],
)
def test_invalid_qdrant_endpoint_is_rejected(url: str) -> None:
    with pytest.raises(ValidationError, match="qdrant_url") as error:
        Settings(qdrant_url=url)

    assert url not in str(error.value)


def test_relative_sqlite_path_is_rejected() -> None:
    with pytest.raises(ValidationError, match="sqlite_path") as error:
        Settings(sqlite_path=Path("private-input-marker.sqlite3"))

    assert "private-input-marker" not in str(error.value)
