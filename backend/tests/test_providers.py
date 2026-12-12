import pytest

from rag_forge.providers.contracts import (
    EmbeddingProvider,
    GenerationProvider,
    GenerationRequest,
    Message,
    ProviderError,
)
from rag_forge.providers.deterministic import (
    DeterministicEmbeddingProvider,
    DeterministicGenerationProvider,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_embeddings_keep_order_cardinality_and_dimensions() -> None:
    provider: EmbeddingProvider = DeterministicEmbeddingProvider(
        {"first": (1, 0), "second": (0, 1)}
    )
    assert provider.model_id == "fixture:embeddings"
    assert provider.dimensions == 2
    assert await provider.embed_query("first") == (1, 0)
    assert await provider.embed_documents(["second"]) == ((0, 1),)
    inputs = ["second", "first", "second"]
    expected = ((0, 1), (1, 0), (0, 1))
    assert await provider.embed_documents(inputs) == expected
    assert await provider.embed_documents(inputs) == expected
    assert await provider.embed_documents([]) == ()


@pytest.mark.parametrize(
    "vectors",
    [
        {},
        {"x": ()},
        {"x": (1,), "y": (1, 2)},
        {"x": (float("nan"),)},
        {"x": (float("inf"),)},
    ],
)
def test_rejects_invalid_vector_fixtures(
    vectors: dict[str, tuple[float, ...]],
) -> None:
    with pytest.raises(ValueError, match="Embedding fixtures require"):
        DeterministicEmbeddingProvider(vectors)


async def test_missing_embedding_fixture_fails_without_echoing_input() -> None:
    provider = DeterministicEmbeddingProvider({"known": (1,)})
    with pytest.raises(
        ProviderError, match="^No embedding fixture for the requested input$"
    ):
        await provider.embed_query("private query")
    with pytest.raises(
        ProviderError, match="^No embedding fixture for the requested input$"
    ):
        await provider.embed_documents(["known", "private document"])


async def test_generation_captures_requests_and_consumes_isolated_scripts() -> None:
    script = ["first response", "second response"]
    fixture = DeterministicGenerationProvider(script)
    provider: GenerationProvider = fixture
    independent = DeterministicGenerationProvider(script)
    first = GenerationRequest((Message("user", "first request"),))
    second = GenerationRequest((Message("user", "second request"),))

    assert provider.model_id == "fixture:generation"
    assert (await provider.generate(first)).content == "first response"
    assert (await provider.generate(second)).content == "second response"
    with pytest.raises(ProviderError, match="^Generation fixture script exhausted$"):
        await provider.generate(first)
    assert fixture.requests == (first, second, first)
    assert independent.requests == ()
    assert (await independent.generate(second)).content == "first response"


async def test_scripted_failure_is_explicit_and_does_not_end_the_script() -> None:
    fixture = DeterministicGenerationProvider([None, "next response"])
    request = GenerationRequest((Message("user", "private input"),))
    with pytest.raises(ProviderError, match="^Scripted generation failure$"):
        await fixture.generate(request)
    assert (await fixture.generate(request)).content == "next response"
    assert fixture.requests == (request, request)
