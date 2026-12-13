"""Typed settings for the local API."""

from importlib.metadata import version
from pathlib import Path
from re import fullmatch
from typing import ClassVar

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_sqlite_path() -> Path:
    source_root = Path(__file__).resolve().parents[1]
    backend_root = source_root.parent
    if source_root.name == "src" and backend_root.name == "backend":
        return backend_root.parent / ".local" / "rag-forge.sqlite3"
    return Path.home() / ".local" / "share" / "rag-forge" / "rag-forge.sqlite3"


def validate_qdrant_url(url: str) -> str:
    match = fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/?", url)
    if match is None or not 1 <= int(match[1]) <= 65535:
        raise ValueError("Qdrant requires an HTTP URL at 127.0.0.1 with a port")
    return f"http://127.0.0.1:{int(match[1])}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_FORGE_",
        hide_input_in_errors=True,
        frozen=True,
    )

    app_name: ClassVar[str] = "RAG Forge"
    app_version: ClassVar[str] = version("rag-forge")
    readiness_timeout_seconds: float = Field(default=1.0, gt=0, le=5)
    sqlite_path: Path = Field(default_factory=default_sqlite_path)
    qdrant_url: str = "http://127.0.0.1:6333"

    @field_validator("sqlite_path")
    @classmethod
    def require_absolute_sqlite_path(cls, path: Path) -> Path:
        if not path.is_absolute() or "\x00" in str(path):
            raise ValueError("SQLite requires a valid absolute file path")
        return path

    @field_validator("qdrant_url")
    @classmethod
    def require_loopback_qdrant_url(cls, url: str) -> str:
        return validate_qdrant_url(url)
