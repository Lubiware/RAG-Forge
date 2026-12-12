"""Explicit development and test fixtures, never a live-provider fallback."""

from collections import deque
from collections.abc import Mapping, Sequence
from math import isfinite

from rag_forge.providers.contracts import (
    GenerationRequest,
    GenerationResponse,
    ProviderError,
    Vector,
)


class DeterministicEmbeddingProvider:
    def __init__(
        self,
        vectors: Mapping[str, Sequence[float]],
        *,
        model_id: str = "fixture:embeddings",
    ) -> None:
        self.model_id = model_id
        self._vectors = {text: tuple(vector) for text, vector in vectors.items()}
        self.dimensions = len(next(iter(self._vectors.values()), ()))
        if not self.dimensions or any(
            len(vector) != self.dimensions for vector in self._vectors.values()
        ):
            raise ValueError(
                "Embedding fixtures require consistent positive dimensions"
            )
        if any(
            not isfinite(value) for vector in self._vectors.values() for value in vector
        ):
            raise ValueError("Embedding fixtures require finite values")

    def _lookup(self, text: str) -> Vector:
        try:
            return self._vectors[text]
        except KeyError:
            raise ProviderError(
                "No embedding fixture for the requested input"
            ) from None

    async def embed_documents(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        return tuple(self._lookup(text) for text in texts)

    async def embed_query(self, text: str) -> Vector:
        return self._lookup(text)


class DeterministicGenerationProvider:
    """Consume scripted strings in order; a None entry models a failed call."""

    def __init__(
        self, script: Sequence[str | None], *, model_id: str = "fixture:generation"
    ) -> None:
        self.model_id = model_id
        self._script = deque(script)
        self._requests: list[GenerationRequest] = []

    @property
    def requests(self) -> tuple[GenerationRequest, ...]:
        return tuple(self._requests)

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        self._requests.append(request)
        if not self._script:
            raise ProviderError("Generation fixture script exhausted")
        content = self._script.popleft()
        if content is None:
            raise ProviderError("Scripted generation failure")
        return GenerationResponse(content=content)
