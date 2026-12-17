"""The small text-only OpenAI capability and standard-price catalog."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

from rag_forge.ingestion.models import RevisionScope
from rag_forge.providers.contracts import GenerationRequest, ProviderError
from rag_forge.spending.models import Disclosure, Operation, Price, Usage, fingerprint

EMBEDDING_MODEL = "text-embedding-3-small"
GENERATION_MODEL = "gpt-6-luna"
EMBEDDING_PATH = "/v1/embeddings"
GENERATION_PATH = "/v1/chat/completions"
EMBEDDING_INPUT_LIMIT = 8192
EMBEDDING_AGGREGATE_LIMIT = 300_000
EMBEDDING_BATCH_LIMIT = 32
GENERATION_PAYLOAD_BYTES = 8192
# Only an intercepted accounting scenario, not a provider-enforced input cap.
INTERCEPTED_GENERATION_INPUT = 8192
LIVE_GENERATION_INPUT = 922_000
PRICE_SOURCE = "developers.openai.com/api/docs/pricing"
PRICE_REVIEWED = date(2026, 12, 17)
GENERATION_PRICE_REVIEW_BY = date(2027, 1, 17)
EMBEDDING_PRICE_REVIEW_BY = date(2027, 3, 17)


class AccountingMode(StrEnum):
    INTERCEPTED = "intercepted"
    LIVE = "live"


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _hash(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def payload_fingerprint(path: str, body: object) -> str:
    return _hash((path, body))


@dataclass(frozen=True, slots=True)
class Prepared:
    disclosure: Disclosure
    price: Price
    path: str
    body: bytes = field(repr=False)

    @property
    def live_accounting(self) -> bool:
        """Both the bound and the mode-specific price must follow the permit."""
        disclosure = self.disclosure
        generation = self.path == GENERATION_PATH
        return (
            self.path in (GENERATION_PATH, EMBEDDING_PATH)
            and self.price.assumptions
            == (
                "openai_live_global_standard_text_ceiling"
                if generation
                else "openai_live_global_standard_embedding"
            )
            and disclosure.model
            == (GENERATION_MODEL if generation else EMBEDDING_MODEL)
            and disclosure.max_usage.input_tokens
            == (
                LIVE_GENERATION_INPUT
                if generation
                else disclosure.batch_size * EMBEDDING_INPUT_LIMIT
            )
            and fingerprint(self.price) == disclosure.price_fingerprint
        )


def _prepared(
    operation: Operation,
    path: str,
    body: dict,
    scope: tuple[RevisionScope, ...],
    usage: Usage,
    batch: int,
    today: date,
    categories: tuple[str, ...],
    accounting: AccountingMode,
) -> Prepared:
    generation = operation == Operation.GENERATION
    review_by = GENERATION_PRICE_REVIEW_BY if generation else EMBEDDING_PRICE_REVIEW_BY
    if not PRICE_REVIEWED <= today < review_by:
        raise ProviderError("OpenAI pricing requires review")
    if not scope or not any(item.revisions for item in scope):
        raise ProviderError("OpenAI operation requires an authoritative revision scope")
    version = (
        "openai-luna-standard-ceiling-2026-12-17"
        if generation
        else "openai-embedding-standard-2026-12-17"
    )
    live = accounting is AccountingMode.LIVE
    price = Price(
        version=f"{version}-live" if live else version,
        provider="openai",
        model=body["model"],
        operation=operation,
        # Use the highest documented global Standard token rates across
        # short/long context and both cache-write lifetimes, not a discount.
        input_rate=500_000_000 if generation else 20_000_000,
        output_rate=750_000_000 if generation else 0,
        source=PRICE_SOURCE,
        effective_on=PRICE_REVIEWED,
        assumptions=(
            "openai_live_global_standard_text_ceiling"
            if generation
            else "openai_live_global_standard_embedding"
        )
        if live
        else (
            "openai_standard_text_ceiling"
            if generation
            else "openai_standard_uncached_text"
        ),
    )
    scope_payload = sorted((item.base_id, sorted(item.revisions)) for item in scope)
    encoded = canonical(body)
    return Prepared(
        Disclosure(
            provider=price.provider,
            model=price.model,
            operation=operation,
            data_categories=categories,
            payload_fingerprint=payload_fingerprint(path, body),
            scope_fingerprint=_hash(scope_payload),
            scope_count=sum(len(s.revisions) for s in scope),
            max_usage=usage,
            batch_size=batch,
            price_version=price.version,
            price_fingerprint=fingerprint(price),
            maximum_estimate=price.estimate(usage, batch),
        ),
        price,
        path,
        encoded,
    )


def _text(value: str, limit: int) -> int:
    if type(value) is not str or not value.strip() or len(value) > limit:
        raise ProviderError("Invalid OpenAI text input")
    try:
        length = len(value.encode("utf-8"))
    except UnicodeError:
        raise ProviderError("Invalid OpenAI text input") from None
    if length > limit:
        raise ProviderError("OpenAI text exceeds the application payload limit")
    return length


def prepare_embeddings(
    texts: Sequence[str],
    dimensions: int,
    scope: tuple[RevisionScope, ...],
    *,
    query: bool,
    today: date,
    accounting: AccountingMode = AccountingMode.INTERCEPTED,
) -> Prepared:
    if not 1 <= len(texts) <= EMBEDDING_BATCH_LIMIT or (query and len(texts) != 1):
        raise ProviderError("Unsupported OpenAI embedding batch")
    if type(dimensions) is not int or not 1 <= dimensions <= 1536:
        raise ProviderError("Unsupported OpenAI embedding dimensions")
    # cl100k is byte BPE: the UTF-8 limit is an input size check, not a
    # metered token count. Reserve the entire published per-item token cap.
    for item in texts:
        _text(item, EMBEDDING_INPUT_LIMIT)
    bound = len(texts) * EMBEDDING_INPUT_LIMIT
    if bound > EMBEDDING_AGGREGATE_LIMIT:
        raise ProviderError("OpenAI embedding token bound exceeds API maximum")
    return _prepared(
        Operation.QUERY_EMBEDDING if query else Operation.DOCUMENT_EMBEDDING,
        EMBEDDING_PATH,
        {
            "model": EMBEDDING_MODEL,
            "input": list(texts),
            "dimensions": dimensions,
            "encoding_format": "float",
        },
        scope,
        Usage(input_tokens=bound, output_tokens=0),
        len(texts),
        today,
        ("query_text",) if query else ("selected_document_text",),
        accounting,
    )


def prepare_generation(
    request: GenerationRequest,
    output_limit: int,
    scope: tuple[RevisionScope, ...],
    today: date,
    *,
    accounting: AccountingMode = AccountingMode.INTERCEPTED,
) -> Prepared:
    if type(output_limit) is not int or not 1 <= output_limit <= 2048:
        raise ProviderError("Unsupported OpenAI output cap")
    if not 1 <= len(request.messages) <= 16:
        raise ProviderError("Unsupported OpenAI message count")
    messages = []
    for message in request.messages:
        if message.role not in ("system", "user", "assistant"):
            raise ProviderError("Unsupported OpenAI message role")
        _text(message.content, GENERATION_PAYLOAD_BYTES)
        messages.append({"role": message.role, "content": message.content})
    body = {
        "model": GENERATION_MODEL,
        "messages": messages,
        "max_completion_tokens": output_limit,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "none",
        "stream": False,
        "store": False,
        "service_tier": "default",
    }
    if len(canonical(body)) > GENERATION_PAYLOAD_BYTES or not any(
        "json" in m["content"].lower() for m in messages
    ):
        raise ProviderError("Unsupported OpenAI message envelope")
    # The live reservation uses the documented model input maximum over the
    # whole formatted prompt; it is not a count derived from the JSON bytes.
    input_bound = (
        LIVE_GENERATION_INPUT
        if accounting is AccountingMode.LIVE
        else INTERCEPTED_GENERATION_INPUT
    )
    return _prepared(
        Operation.GENERATION,
        GENERATION_PATH,
        body,
        scope,
        Usage(input_tokens=input_bound, output_tokens=output_limit),
        1,
        today,
        ("question", "selected_evidence", "effective_instructions"),
        accounting,
    )
