"""Narrow async interfaces for embedding and generation."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

Vector = tuple[float, ...]


class ProviderError(RuntimeError):
    """A provider could not fulfill a request."""


class EmbeddingProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        """Return one finite vector per text in input order."""
        ...

    async def embed_query(self, text: str) -> Vector:
        """Return a finite query vector in the same space as document vectors."""
        ...


@dataclass(frozen=True, slots=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    messages: tuple[Message, ...]


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    content: str


class GenerationProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    async def generate(self, request: GenerationRequest) -> GenerationResponse: ...
