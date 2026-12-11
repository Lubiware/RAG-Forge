"""Typed settings for the local API."""

from importlib.metadata import version
from typing import ClassVar

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_FORGE_",
        hide_input_in_errors=True,
        frozen=True,
    )

    app_name: ClassVar[str] = "RAG Forge"
    app_version: ClassVar[str] = version("rag-forge")
    readiness_timeout_seconds: float = Field(default=1.0, gt=0, le=5)
