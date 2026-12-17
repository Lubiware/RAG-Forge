"""Private one-shot SDK dispatch; provisioned with an explicit HTTP transport."""

import asyncio
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import cast
from uuid import UUID

import httpx
from openai import APITimeoutError, AsyncOpenAI, OpenAIError, omit
from pydantic import SecretStr

from rag_forge.generation import parse_draft
from rag_forge.providers.contracts import GenerationResponse, ProviderError, Vector
from rag_forge.providers.openai_payload import (
    EMBEDDING_PATH,
    GENERATION_PATH,
    Prepared,
    canonical,
    payload_fingerprint,
)
from rag_forge.spending.execution import (
    AttemptContext,
    DispatchPermit,
    ProviderReply,
    claim_dispatch,
)
from rag_forge.spending.models import Code, Denied, Report, ReportKind, Usage
from rag_forge.structured_json import load_json

_BASE = "https://api.openai.com"
_MAX_RESPONSE = 4 * 1024 * 1024
ATTEMPT_EXTENSION = "rag_forge_admitted_attempt"
_HEADERS = frozenset(
    {
        "accept",
        "accept-encoding",
        "authorization",
        "connection",
        "content-length",
        "content-type",
        "host",
        "user-agent",
        "x-stainless-lang",
        "x-stainless-package-version",
        "x-stainless-os",
        "x-stainless-arch",
        "x-stainless-runtime",
        "x-stainless-runtime-version",
        "x-stainless-async",
        "x-stainless-retry-count",
        "x-stainless-read-timeout",
        "x-stainless-raw-response",
    }
)
type Value = tuple[Vector, ...] | GenerationResponse


@dataclass(frozen=True, slots=True)
class FirstCallAuthorization:
    """Trusted operator sign-off for one global Standard run after first-call review."""

    request_id: UUID
    approval_id: UUID
    credential_configuration_id: UUID

    def allows(
        self, context: AttemptContext, credential_configuration_id: UUID
    ) -> bool:
        return (
            self.request_id == context.request_id
            and self.approval_id == context.approval_id
            and self.credential_configuration_id == credential_configuration_id
        )


def check_environment() -> None:
    # This SDK merges arbitrary inherited headers even with default_headers set.
    if "OPENAI_CUSTOM_HEADERS" in os.environ:
        raise ProviderError("OpenAI custom environment headers are unsupported")


def _disable_wire_logs() -> None:
    # The pinned SDK logs request options and exception details at debug level.
    # These loggers are process-wide; no provider SDK diagnostics are enabled.
    names = tuple(logging.Logger.manager.loggerDict)
    for name in (*names, "openai", "httpx", "httpcore"):
        if name.split(".")[0] in ("openai", "httpx", "httpcore"):
            logging.getLogger(name).disabled = True


class _OneShot(httpx.AsyncBaseTransport):
    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        prepared: Prepared,
        key: str,
        permit: DispatchPermit,
        *,
        first_call: FirstCallAuthorization | None = None,
    ) -> None:
        self._inner = inner
        self._prepared = prepared
        self._authorization = f"Bearer {key}"
        self._permit = permit
        self._first_call = first_call
        self.dispatched = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        live_allowed = (
            self._first_call is not None
            and self._prepared.live_accounting
            and self._first_call.allows(
                self._permit.context, self._permit.credential_configuration_id
            )
        )
        if (
            self.dispatched
            or (not isinstance(self._inner, httpx.MockTransport) and not live_allowed)
            or self._prepared.path not in (EMBEDDING_PATH, GENERATION_PATH)
            or str(request.url) != _BASE + self._prepared.path
            or request.method != "POST"
            or request.headers.get_list("content-type") != ["application/json"]
            or request.headers.get_list("host") != ["api.openai.com"]
            or request.headers.get_list("authorization") != [self._authorization]
            or not request.headers.keys() <= _HEADERS
            or request.headers.get("x-stainless-retry-count", "0") != "0"
        ):
            raise httpx.RequestError("OpenAI dispatch rejected")
        try:
            body = load_json(request.content.decode("utf-8"))
            if (
                canonical(body) != self._prepared.body
                or payload_fingerprint(self._prepared.path, body)
                != self._prepared.disclosure.payload_fingerprint
            ):
                raise ValueError
        except (ValueError, RecursionError, httpx.RequestNotRead):
            raise httpx.RequestError("OpenAI payload rejected") from None
        caller = asyncio.current_task()
        if caller is not None and caller.cancelling():
            raise asyncio.CancelledError
        try:
            context = claim_dispatch(self._permit, self._prepared.disclosure)
        except TimeoutError:
            raise httpx.TimeoutException("OpenAI dispatch deadline reached") from None
        except Denied:
            raise httpx.RequestError("OpenAI dispatch admission rejected") from None
        # Local attribution for the trusted transport, not a request header.
        request.extensions[ATTEMPT_EXTENSION] = context
        self.dispatched = True
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _usage(data: dict, generation: bool) -> Usage:
    usage = data["usage"]
    if not isinstance(usage, dict):
        raise ValueError
    prompt, total = usage["prompt_tokens"], usage["total_tokens"]
    output = usage["completion_tokens"] if generation else 0
    normalized = Usage(input_tokens=prompt, output_tokens=output)
    if type(total) is not int or total != prompt + output:
        raise ValueError
    for field, subtotal in (
        ("prompt_tokens_details", prompt),
        ("completion_tokens_details", output),
    ):
        details = usage.get(field)
        if details is None:
            continue
        if not isinstance(details, dict):
            raise ValueError
        counts = {
            key: count
            for key, count in details.items()
            if key != "cache_write_tokens_details"
        }
        for count in counts.values():
            if count is not None and (
                type(count) is not int or not 0 <= count <= subtotal
            ):
                raise ValueError
        if any(
            details.get(k) not in (None, 0) for k in ("audio_tokens", "image_tokens")
        ):
            raise ValueError
        if field == "prompt_tokens_details":
            cached = details.get("cached_tokens") or 0
            writes = details.get("cache_write_tokens") or 0
            lifetimes = details.get("cache_write_tokens_details")
            if cached + writes > prompt:
                raise ValueError
            if lifetimes is not None and (
                not isinstance(lifetimes, dict)
                or set(lifetimes) != {"ttl_30m_tokens", "ttl_12h_tokens"}
                or any(
                    type(count) is not int or not 0 <= count <= writes
                    for count in lifetimes.values()
                )
                or sum(lifetimes.values()) != writes
            ):
                raise ValueError
        elif "cache_write_tokens_details" in details:
            raise ValueError
    return normalized


def _embeddings(data: dict, body: dict) -> tuple[Vector, ...]:
    rows, dimensions, count = data["data"], body["dimensions"], len(body["input"])
    if data["object"] != "list" or not isinstance(rows, list) or len(rows) != count:
        raise ValueError
    vectors: dict[int, Vector] = {}
    for row in rows:
        i, values = row["index"], row["embedding"]
        if (
            row["object"] != "embedding"
            or type(i) is not int
            or not 0 <= i < count
            or i in vectors
        ):
            raise ValueError
        if not isinstance(values, list) or len(values) != dimensions:
            raise ValueError
        if any(
            type(v) not in (int, float) or not isfinite(v) for v in values
        ) or not any(values):
            raise ValueError
        vectors[i] = tuple(map(float, values))
    return tuple(vectors[i] for i in range(count))


def _generation(data: dict) -> GenerationResponse:
    choices = data["choices"]
    if (
        data["object"] != "chat.completion"
        or not isinstance(choices, list)
        or len(choices) != 1
    ):
        raise ValueError
    choice = choices[0]
    if (
        type(choice["index"]) is not int
        or choice["index"] != 0
        or choice["finish_reason"] != "stop"
    ):
        raise ValueError
    message = choice["message"]
    if message["role"] != "assistant" or any(
        message.get(k) is not None
        for k in ("tool_calls", "function_call", "refusal", "audio")
    ):
        raise ValueError
    content = message["content"]
    parse_draft(content)
    return GenerationResponse(content)


def _normalize(raw: bytes, prepared: Prepared) -> ProviderReply[Value]:
    try:
        if len(raw) > _MAX_RESPONSE:
            raise ValueError
        data = load_json(raw.decode("utf-8"))
        body = json_body(prepared)
        if not isinstance(data, dict) or data.get("model") != body["model"]:
            raise ValueError  # No reliable pricing for a different response model.
        generation = prepared.path == GENERATION_PATH
        usage = _usage(data, generation)
        if generation:
            tier = data.get("service_tier")
            if tier != "default" and (prepared.live_accounting or tier is not None):
                raise ValueError
    except (ValueError, KeyError, TypeError, RecursionError):
        return ProviderReply(Report(kind=ReportKind.UNKNOWN))
    try:
        if (
            usage.input_tokens > prepared.disclosure.max_usage.input_tokens
            or usage.output_tokens > prepared.disclosure.max_usage.output_tokens
        ):
            raise ValueError
        value = _generation(data) if generation else _embeddings(data, body)
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return ProviderReply(Report(kind=ReportKind.BILLED_FAILURE, usage=usage))
    return ProviderReply(Report(kind=ReportKind.SUCCESS, usage=usage), value)


def json_body(prepared: Prepared) -> dict:
    return cast(dict, load_json(prepared.body.decode("utf-8")))


async def _dispatch(
    prepared: Prepared,
    credential: SecretStr,
    permit: DispatchPermit,
    transport_factory: Callable[[], httpx.MockTransport] | None,
    *,
    first_call: FirstCallAuthorization | None = None,
) -> ProviderReply[Value]:
    reply: ProviderReply[Value] | None = None
    guard: _OneShot | None = None
    try:
        check_environment()
        _disable_wire_logs()
        key = credential.get_secret_value()
        if transport_factory is None:
            if (
                first_call is None
                or not prepared.live_accounting
                or not first_call.allows(
                    permit.context, permit.credential_configuration_id
                )
            ):
                raise ProviderError("OpenAI live transport is not authorized")
            inner = httpx.AsyncHTTPTransport(
                verify=True, retries=0, trust_env=False, proxy=None
            )
            guard = _OneShot(inner, prepared, key, permit, first_call=first_call)
        else:
            # Injected transports are mock-only, even with first-call sign-off.
            guard = _OneShot(transport_factory(), prepared, key, permit)
        timeout = min(
            2.0, max(0.001, permit.deadline - asyncio.get_running_loop().time())
        )
        client = httpx.AsyncClient(
            transport=guard,
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
        )
        async with client:
            sdk = AsyncOpenAI(
                api_key=key,
                admin_api_key="",
                organization="",
                project="",
                default_headers={"OpenAI-Organization": omit, "OpenAI-Project": omit},
                webhook_secret="",
                base_url=_BASE + "/v1",
                max_retries=0,
                timeout=timeout,
                http_client=client,
            )
            body = json_body(prepared)
            if prepared.path == EMBEDDING_PATH:
                response = await sdk.embeddings.with_raw_response.create(**body)
            else:
                response = await sdk.chat.completions.with_raw_response.create(**body)
            reply = _normalize(response.http_response.content, prepared)
    except asyncio.CancelledError:
        # If cleanup was cancelled after a response, hand its usage to the shielded
        # ledger settlement. The executor still propagates caller cancellation.
        if reply is None:
            raise
    except APITimeoutError:
        if reply is None and guard is not None and guard.dispatched:
            raise Denied(Code.DEADLINE) from None
    except (OpenAIError, httpx.HTTPError, ProviderError):
        if reply is None and guard is not None and guard.dispatched:
            raise Denied(Code.TRANSPORT) from None
    if reply is not None:
        return reply
    return ProviderReply(Report(kind=ReportKind.UNSENT))
