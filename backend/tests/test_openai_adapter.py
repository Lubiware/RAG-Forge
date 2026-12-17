import asyncio
import json
import logging
from collections.abc import Callable
from copy import copy
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import SecretStr

from rag_forge.generation import format_request
from rag_forge.ingestion.models import RankedPoint
from rag_forge.ingestion.service import FixtureIndex, FixtureIndexingError
from rag_forge.ingestion.text import Chunking, TextFixture
from rag_forge.persistence.fixtures import FixtureStore
from rag_forge.persistence.sqlite import SQLiteStore
from rag_forge.providers.contracts import ProviderError
from rag_forge.providers.openai_adapter import OpenAIIntegration, QueryPlan
from rag_forge.providers.openai_payload import (
    EMBEDDING_MODEL,
    EMBEDDING_PRICE_REVIEW_BY,
    GENERATION_MODEL,
    LIVE_GENERATION_INPUT,
    AccountingMode,
)
from rag_forge.providers.openai_transport import (
    ATTEMPT_EXTENSION,
    FirstCallAuthorization,
)
from rag_forge.query_models import QueryRequest
from rag_forge.retrieval import RankedPassage
from rag_forge.spending.credentials import PaidConfiguration
from rag_forge.spending.execution import AttemptContext, DispatchPermit, ProviderReply
from rag_forge.spending.ledger import Ledger
from rag_forge.spending.models import (
    ApprovalTerms,
    AttemptState,
    Code,
    Denied,
    Policy,
    Report,
    ReportKind,
    Usage,
    fingerprint,
)

pytestmark = pytest.mark.anyio
KEY = "synthetic-openai-credential"
PASSAGE = "Fixture private marker: hours start at nine."
QUESTION = "When do the fixture hours start?"
NOW = int(datetime(2026, 12, 17, 12, tzinfo=UTC).timestamp() * 1000)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def embedding(*vectors: list) -> dict:
    return {
        "object": "list",
        "model": EMBEDDING_MODEL,
        "data": [
            {"object": "embedding", "index": i, "embedding": vector}
            for i, vector in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }


def completion(content: str) -> dict:
    return {
        "id": "synthetic",
        "created": 0,
        "object": "chat.completion",
        "model": GENERATION_MODEL,
        "choices": [
            {
                "finish_reason": "stop",
                "index": 0,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "prompt_tokens_details": {
                "cached_tokens": 4,
                "cache_write_tokens": 3,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 1,
                    "ttl_12h_tokens": 2,
                },
            },
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
        "service_tier": "default",
    }


class Harness:
    def __init__(
        self,
        path: Path,
        index: FixtureIndex,
        *,
        ceiling: int = 100_000_000,
        policy: Policy | None = None,
    ):
        self.sqlite = SQLiteStore(path)
        self.sqlite.initialize()
        self.store = FixtureStore(self.sqlite)
        self.base = self.store.create_knowledge_base()
        self.now = NOW
        self.ledger = Ledger(
            self.sqlite,
            policy if policy is not None else Policy(ceiling=ceiling),
            lambda: self.now,
        )
        self.config = PaidConfiguration(enabled=True, credential=SecretStr(KEY))
        self.index = index
        self.calls: list[httpx.Request] = []
        self.closed = 0
        self.reply: Callable[[httpx.Request], httpx.Response] = lambda req: (
            httpx.Response(200, json=embedding([1, 0]))
        )
        self.provider = self.integration()

    def integration(
        self,
        *,
        dimensions: int = 2,
        output_limit: int = 128,
        config: PaidConfiguration | None = None,
        accounting: AccountingMode = AccountingMode.INTERCEPTED,
    ) -> OpenAIIntegration:
        return OpenAIIntegration(
            config or self.config,
            self.ledger,
            self.store,
            self.index,
            dimensions=dimensions,
            output_limit=output_limit,
            transport_factory=self.transport,
            accounting=accounting,
        )

    def transport(self) -> httpx.MockTransport:
        harness = self

        class Intercept(httpx.MockTransport):
            async def aclose(self) -> None:
                harness.closed += 1
                await super().aclose()

        return Intercept(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        assert request.headers["authorization"] == f"Bearer {KEY}"
        assert str(request.url) in (
            "https://api.openai.com/v1/embeddings",
            "https://api.openai.com/v1/chat/completions",
        )
        context = request.extensions[ATTEMPT_EXTENSION]
        assert isinstance(context, AttemptContext)
        record = self.ledger.inspect(context.attempt_id)
        assert record.request_id == context.request_id
        assert record.approval_id == context.approval_id
        assert record.state == AttemptState.IN_FLIGHT and record.hold > 0
        assert "rag_forge_admitted_attempt" not in request.headers
        return self.reply(request)

    def terms(self, *, attempts: int = 1, estimate: int = 25_000_000) -> ApprovalTerms:
        return ApprovalTerms(
            request_id=uuid4(),
            max_usage=Usage(input_tokens=16_384, output_tokens=2048),
            max_attempts=attempts,
            maximum_estimate=estimate,
            expires_ms=self.now + 10_000,
            deadline_ms=self.now + 10_000,
        )

    def approve(self, plan) -> UUID:
        return self.provider.approve(
            plan, acknowledged=fingerprint(self.provider.preview(plan))
        )

    async def stage(self, *, passage: str = PASSAGE, chunking: Chunking = Chunking()):
        return await self.provider.stage_document(
            self.base,
            TextFixture(passage.encode(), "fixture-hours", "hours.txt"),
            self.terms(),
            chunking,
        )

    def query_plan(self, revision) -> QueryPlan:
        return QueryPlan(
            QueryRequest(knowledge_base_ids=(self.base,), question=QUESTION),
            (RankedPassage(revision.chunks[0], 1.0),),
            self.terms(attempts=2),
        )


@pytest.fixture
def demo(tmp_path: Path) -> Harness:
    index = SimpleNamespace(
        collection="fixture_openai_adapter",
        write_and_verify=AsyncMock(),
        rank=AsyncMock(),
    )
    return Harness(tmp_path / "openai.sqlite3", index)


async def test_out_of_order_batch_and_exact_wire_options(demo: Harness) -> None:
    plan = await demo.stage(passage="abcdWXYZ", chunking=Chunking(size=4, overlap=0))
    reply = embedding([1, 0], [0, 1])
    reply["data"].reverse()
    demo.reply = lambda req: httpx.Response(200, json=reply)
    approval = demo.approve(plan)
    revision = await demo.provider.publish_document(plan, approval)
    (request,) = demo.calls
    assert json.loads(request.content) == {
        "input": ["abcd", "WXYZ"],
        "dimensions": 2,
        "model": EMBEDDING_MODEL,
        "encoding_format": "float",
    }
    (_, points), _ = demo.index.write_and_verify.await_args
    assert points == (
        (revision.chunks[0].ref, (1, 0)),
        (revision.chunks[1].ref, (0, 1)),
    )
    assert demo.ledger.summary().settled_estimate == 100
    assert demo.ledger.summary().outstanding_holds == 0 and demo.closed == 1


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "count",
        "duplicate",
        "negative",
        "dimensions",
        "bool",
        "nonfinite",
        "string",
        "zero",
        "wrong_model",
        "usage",
    ],
)
async def test_bad_embedding_reconciles_without_publication(
    demo: Harness, bad: str
) -> None:
    plan = await demo.stage()
    reply = embedding([1, 0])
    item = reply["data"][0]
    if bad == "missing":
        del item["index"]
    elif bad == "count":
        reply["data"] = []
    elif bad == "duplicate":
        plan = await demo.stage(
            passage="abcdWXYZ", chunking=Chunking(size=4, overlap=0)
        )
        reply["data"].append(dict(item))
    elif bad == "wrong_model":
        reply["model"] = "other-model"
    elif bad == "usage":
        del reply["usage"]
    elif bad == "negative":
        item["index"] = -1
    else:
        item["embedding"] = {
            "dimensions": [1],
            "bool": [True, 0],
            "nonfinite": [1e309, 1],
            "string": ["1", 0],
            "zero": [0, 0],
        }[bad]
    # Build bytes directly to exercise strict wire decoding, including numeric overflow.
    demo.reply = lambda req: httpx.Response(
        200,
        content=json.dumps(reply).replace("Infinity", "1e309"),
        headers={"Content-Type": "application/json"},
    )
    with pytest.raises(FixtureIndexingError, match="embedding"):
        await demo.provider.publish_document(plan, demo.approve(plan))
    assert len(demo.calls) == demo.closed == 1
    demo.index.write_and_verify.assert_not_awaited()
    summary = demo.ledger.summary()
    if bad in ("wrong_model", "usage"):
        assert summary.unknown_usage_count == 1 and summary.outstanding_holds > 0
    else:
        assert summary.settled_estimate == 100 and summary.outstanding_holds == 0


@pytest.mark.parametrize(
    "case",
    [
        "answer",
        "abstain",
        "citation",
        "finish",
        "refusal",
        "tool",
        "multiple",
        "malformed",
        "missing_usage",
        "bad_usage",
        "bad_cache",
        "nonstandard_tier",
        "long_overrun",
    ],
)
async def test_shared_query_uses_exact_prepared_messages_and_settles(
    demo: Harness, case: str
) -> None:
    document = await demo.stage()
    revision = await demo.provider.publish_document(document, demo.approve(document))
    plan = demo.query_plan(revision)
    demo.index.rank.return_value = (RankedPoint(revision.chunks[0].ref, 1.0),)
    citation = revision.chunks[0].ref.chunk_id if case != "citation" else str(uuid4())
    content = json.dumps(
        {"outcome": "completed", "answer": "Nine.", "citations": [citation]}
    )
    if case == "abstain":
        content = '{"outcome":"insufficient_evidence"}'
    reply = completion(content)
    choice = reply["choices"][0]
    if case == "finish":
        choice["finish_reason"] = "length"
    elif case == "refusal":
        choice["message"]["refusal"] = "private refusal marker"
    elif case == "tool":
        choice["message"]["tool_calls"] = [{}]
    elif case == "multiple":
        reply["choices"].append(choice.copy())
    elif case == "malformed":
        choice["message"]["content"] = "not-json"
    elif case == "missing_usage":
        del reply["usage"]
    elif case == "bad_usage":
        reply["usage"]["total_tokens"] = 20
    elif case == "bad_cache":
        reply["usage"]["prompt_tokens_details"]["cache_write_tokens"] = 8
    elif case == "nonstandard_tier":
        reply["service_tier"] = "priority"
    elif case == "long_overrun":
        reply["usage"].update(prompt_tokens=272_001, total_tokens=272_003)
    demo.reply = lambda req: httpx.Response(
        200, json=reply if req.url.path.endswith("completions") else embedding([1, 0])
    )
    result = await demo.provider.query(plan, demo.approve(plan))
    assert result.request_id == str(plan.terms.request_id)
    assert len(demo.calls) == demo.closed == 3
    assert json.loads(demo.calls[-2].content)["input"] == [QUESTION]
    wire = json.loads(demo.calls[-1].content)
    assert wire == {
        "model": GENERATION_MODEL,
        "messages": [
            {"role": m.role, "content": m.content}
            for m in format_request(QUESTION, plan.expected_evidence).messages
        ],
        "max_completion_tokens": 128,
        "response_format": {"type": "json_object"},
        "stream": False,
        "store": False,
        "reasoning_effort": "none",
        "service_tier": "default",
    }
    assert "hours.txt" not in demo.calls[-1].content.decode()
    summary = demo.ledger.summary()
    if case in ("missing_usage", "bad_usage", "bad_cache", "nonstandard_tier"):
        assert (
            summary.outstanding_holds == 4_192_000 and summary.settled_estimate == 200
        )
    elif case == "long_overrun":
        assert (
            summary.outstanding_holds == 0 and summary.settled_estimate == 136_002_200
        )
        assert summary.overrun
    else:
        assert summary.outstanding_holds == 0 and summary.settled_estimate == 6700
    if case == "answer":
        assert (
            result.outcome == "completed"
            and result.citations[0].display_name == "hours.txt"
        )
        assert result.grounding_status == "not_performed"
    elif case == "abstain":
        assert result.outcome == "insufficient_evidence"
    else:
        assert result.outcome == "failed" and not result.citations


@pytest.mark.parametrize(
    "status", [301, 400, 401, 403, 429, 500, 503, "timeout", "connect"]
)
async def test_dispatch_failures_do_not_retry_or_release_unknown_hold(
    demo: Harness,
    status: int | str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    plan = await demo.stage()
    marker = "fixture-response-and-exception-canary"

    def reply(req: httpx.Request) -> httpx.Response:
        if status == "timeout":
            raise httpx.ReadTimeout(marker)
        if status == "connect":
            raise httpx.ConnectError(marker)
        assert isinstance(status, int)
        return httpx.Response(
            status,
            json={"error": {"message": marker}},
            headers={
                "location": "https://invalid.example/redirect",
                "x-should-retry": "true",
                "x-request-id": marker,
            },
        )

    demo.reply = reply
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(FixtureIndexingError) as result:
            await demo.provider.publish_document(plan, demo.approve(plan))
    assert len(demo.calls) == demo.closed == 1
    assert demo.ledger.summary().outstanding_holds == 163_840
    assert demo.ledger.summary().unknown_usage_count == 1
    with demo.sqlite.connect() as db:
        dump = "\n".join(
            line
            for line in db.iterdump()
            if line.startswith(('INSERT INTO "paid_', 'INSERT INTO "spending_policy"'))
        )
    for canary in (marker, KEY, PASSAGE):
        assert canary not in caplog.text + str(result.value) + dump


async def test_conflicting_environment_does_not_change_outbound_request(
    demo: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_ADMIN_KEY",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "OPENAI_WEBHOOK_SECRET",
        "OPENAI_LOG",
    ):
        monkeypatch.setenv(name, "synthetic-conflicting-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.invalid/")
    monkeypatch.setenv("HTTPS_PROXY", "http://wrong.invalid/")
    plan = await demo.stage()
    approval = demo.approve(plan)
    with monkeypatch.context() as env:
        env.setenv(
            "OPENAI_CUSTOM_HEADERS", "OpenAI-Project: synthetic-conflicting-value"
        )
        with pytest.raises(ProviderError, match="custom environment headers"):
            demo.provider.preview(plan)
    assert not demo.calls and demo.ledger.summary().outstanding_holds == 0
    await demo.provider.publish_document(plan, approval)
    assert len(demo.calls) == demo.closed == 1
    (request,) = demo.calls
    assert not {"openai-project", "openai-organization"} & request.headers.keys()
    assert "synthetic-conflicting-value" not in str(request.headers.raw)


@pytest.mark.parametrize(
    "denial", ["no_approval", "disabled", "rotated", "scope", "expired", "budget"]
)
async def test_denial_never_dispatches_or_reserves(
    tmp_path: Path,
    demo: Harness,
    denial: str,
) -> None:
    if denial == "budget":
        demo = Harness(tmp_path / "low.sqlite", demo.index, ceiling=200_000)
    plan = await demo.stage()
    if denial == "budget":
        plan = replace(
            plan, terms=plan.terms.model_copy(update={"maximum_estimate": 190_000})
        )
        demo.reply = lambda req: httpx.Response(
            200,
            json=embedding([0, 0])
            | {"usage": {"prompt_tokens": 9000, "total_tokens": 9000}},
        )
        with pytest.raises(FixtureIndexingError):
            await demo.provider.publish_document(plan, demo.approve(plan))
        plan = await demo.stage(passage="Second synthetic document")
        plan = replace(
            plan, terms=plan.terms.model_copy(update={"maximum_estimate": 190_000})
        )
    approval = uuid4() if denial == "no_approval" else demo.approve(plan)
    provider = demo.provider
    if denial == "disabled":
        provider = demo.integration(config=PaidConfiguration())
    elif denial == "rotated":
        provider = demo.integration(
            config=PaidConfiguration(
                enabled=True, credential=SecretStr("synthetic-replacement-key")
            )
        )
    elif denial == "scope":
        plan = await demo.stage(passage="Unapproved content in another staged revision")
    elif denial == "expired":
        demo.now = plan.terms.expires_ms
    with pytest.raises(FixtureIndexingError):
        await provider.publish_document(plan, approval)
    assert len(demo.calls) == int(denial == "budget")
    with demo.sqlite.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (
            int(denial == "budget"),
        )
    assert demo.ledger.summary().outstanding_holds == 0
    if denial == "budget":
        assert demo.ledger.summary().settled_estimate == 180_000


@pytest.mark.parametrize(
    "limit", ["empty", "large", "batch", "dims", "output", "price", "scope"]
)
async def test_capability_and_bound_failures_are_pre_dispatch(
    demo: Harness, limit: str
) -> None:
    if limit in ("dims", "output"):
        with pytest.raises(ProviderError):
            demo.integration(
                dimensions=1537 if limit == "dims" else 2,
                output_limit=2049 if limit == "output" else 128,
            )
    elif limit in ("empty", "large"):
        from rag_forge.providers.openai_payload import prepare_embeddings

        plan = await demo.stage()
        scope = (demo.store.require_staged(plan.revision, demo.provider._profile),)
        with pytest.raises(ProviderError):
            prepare_embeddings(
                ("" if limit == "empty" else "é" * 4097,),
                2,
                scope,
                query=False,
                today=demo.provider._today(),
            )
    else:
        plan = await demo.stage(
            passage="a" * 132 if limit == "batch" else PASSAGE,
            chunking=Chunking(size=4, overlap=0),
        )
        if limit == "price":
            demo.now = int(
                datetime.combine(
                    EMBEDDING_PRICE_REVIEW_BY, datetime.min.time(), UTC
                ).timestamp()
                * 1000
            )
        if limit == "scope":
            demo.store.fail(plan.revision)
        with pytest.raises(ValueError if limit == "scope" else ProviderError):
            demo.provider.preview(plan)
    assert not demo.calls


async def test_changed_generation_options_do_not_dispatch(
    demo: Harness,
) -> None:
    document = await demo.stage()
    revision = await demo.provider.publish_document(document, demo.approve(document))
    demo.index.rank.return_value = (RankedPoint(revision.chunks[0].ref, 1),)
    plan = demo.query_plan(revision)
    approved = demo.approve(plan)
    result = await demo.integration(output_limit=129).query(plan, approved)
    assert result.outcome == "failed"
    assert (
        len(demo.calls) == 2
    )  # Document and query only; no changed generation request.
    assert demo.ledger.summary().settled_estimate == 200


async def test_successful_response_is_withheld_if_accounting_fails(
    demo: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args, **kwargs):
        raise Denied(Code.STORAGE)

    plan = await demo.stage()
    monkeypatch.setattr(demo.ledger, "settle", fail)
    with pytest.raises(FixtureIndexingError):
        await demo.provider.publish_document(plan, demo.approve(plan))
    assert len(demo.calls) == 1
    assert demo.ledger.summary().outstanding_holds == 163_840
    demo.index.write_and_verify.assert_not_awaited()


async def test_one_shot_guard_rejects_modified_or_replayed_dispatch(
    demo: Harness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_forge.providers.openai_transport import _OneShot

    plan = await demo.stage()
    prepared = demo.provider._document(plan.revision)
    context = AttemptContext(plan.terms.request_id, demo.approve(plan), uuid4())
    capture = AsyncMock(side_effect=demo.handle)
    inner = httpx.MockTransport(capture)
    expected = "https://api.openai.com/v1/embeddings"
    loop = asyncio.get_running_loop()

    def request(
        url: str = expected, content: bytes = prepared.body, method: str = "POST"
    ) -> httpx.Request:
        return httpx.Request(
            method,
            url,
            content=content,
            headers={
                "authorization": f"Bearer {KEY}",
                "content-type": "application/json",
            },
        )

    async def forward(permit: DispatchPermit) -> httpx.Response:
        # A fresh guard must not let the same permit authorize a second send.
        return await _OneShot(inner, prepared, KEY, permit).handle_async_request(
            request()
        )

    fabricated = DispatchPermit(
        context, prepared.disclosure, loop.time() + 2, demo.config.identity
    )
    with pytest.raises(httpx.RequestError):
        await forward(fabricated)

    issued: list[DispatchPermit] = []

    async def invoke(
        credential: SecretStr, permit: DispatchPermit
    ) -> ProviderReply[None]:
        assert credential.get_secret_value() == KEY
        assert permit.context == context
        issued.append(permit)
        with pytest.raises(FrozenInstanceError):
            setattr(permit, "deadline", loop.time() + 10)
        for forged in (
            copy(permit),
            replace(permit, deadline=permit.deadline + 1),
            fabricated,
        ):
            with pytest.raises(httpx.RequestError):
                await forward(forged)
        with pytest.raises(httpx.RequestError):
            await asyncio.create_task(forward(permit))
        with monkeypatch.context() as patch:
            patch.setattr(loop, "time", lambda: permit.deadline)
            with pytest.raises(httpx.TimeoutException):
                await forward(permit)

        guard = _OneShot(inner, prepared, KEY, permit)
        for unexpected in (
            request("https://wrong.invalid/v1/embeddings"),
            request("https://api.openai.com/v1/models"),
            request(method="GET"),
            request(
                content=prepared.body.replace(b'"dimensions":2', b'"dimensions":3')
            ),
        ):
            with pytest.raises(httpx.RequestError):
                await guard.handle_async_request(unexpected)
        from rag_forge.providers.openai_payload import prepare_embeddings

        changed = prepare_embeddings(
            (PASSAGE,),
            3,
            (demo.store.require_staged(plan.revision, demo.provider._profile),),
            query=False,
            today=demo.provider._today(),
        )
        with pytest.raises(httpx.RequestError):
            await _OneShot(inner, changed, KEY, permit).handle_async_request(
                request(content=changed.body)
            )

        assert capture.await_count == 0
        await forward(permit)
        with pytest.raises(httpx.RequestError):
            await forward(permit)
        return ProviderReply(
            Report(
                kind=ReportKind.SUCCESS, usage=Usage(input_tokens=5, output_tokens=0)
            )
        )

    outcome, _ = await demo.provider._executor.execute_prepared(
        context, prepared.disclosure, prepared.price, invoke
    )
    assert outcome.state == AttemptState.SETTLED
    assert capture.await_count == 1
    assert demo.calls[0].extensions[ATTEMPT_EXTENSION] == context
    with pytest.raises(httpx.RequestError):
        await forward(issued[0])
    await inner.aclose()


@pytest.mark.qdrant_integration
async def test_intercepted_openai_fixture_rag_with_real_qdrant(tmp_path: Path) -> None:
    from rag_forge.config import Settings
    from rag_forge.ingestion.service import FixtureIngestion
    from rag_forge.persistence.qdrant import open_fixture_index, open_qdrant_client
    from rag_forge.providers.deterministic import DeterministicEmbeddingProvider

    url = Settings().qdrant_url
    collection = f"rag_forge_fixture_{uuid4().hex}"
    async with open_qdrant_client(url) as qdrant:
        assert not await qdrant.collection_exists(collection)
        try:
            async with open_fixture_index(url, collection) as index:
                demo = Harness(tmp_path / "qdrant-sdk.sqlite3", index)
                demo.reply = lambda req: httpx.Response(200, json=embedding([3, 4]))
                document = await demo.stage()
                revision = await demo.provider.publish_document(
                    document, demo.approve(document)
                )
                foreign = "Other hours are private and not allowed in this scope."
                deterministic = DeterministicEmbeddingProvider(
                    {foreign: (1, 0)}, model_id=EMBEDDING_MODEL
                )
                await FixtureIngestion(demo.store, index, deterministic).ingest(
                    demo.store.create_knowledge_base(),
                    TextFixture(foreign.encode(), "foreign", "foreign.txt"),
                )
                plan = demo.query_plan(revision)
                chunk = revision.chunks[0]
                reply = completion(
                    json.dumps(
                        {
                            "outcome": "completed",
                            "answer": "Nine.",
                            "citations": [chunk.ref.chunk_id],
                        }
                    )
                )
                demo.reply = lambda req: httpx.Response(
                    200,
                    json=reply
                    if req.url.path.endswith("completions")
                    else embedding([1, 0]),
                )
                result = await demo.provider.query(plan, demo.approve(plan))
                assert result.outcome == "completed" and result.answer == "Nine."
                assert result.citations[0].score == pytest.approx(0.6)
                assert result.citations[0].passage == PASSAGE
                assert result.citations[0].source_id == "fixture-hours"
                assert result.citations[0].display_name == "hours.txt"
                assert foreign not in demo.calls[-1].content.decode()
                assert [r.url.path for r in demo.calls] == [
                    "/v1/embeddings",
                    "/v1/embeddings",
                    "/v1/chat/completions",
                ]
                with demo.sqlite.connect() as db:
                    accounting = db.execute(
                        "SELECT reservation, estimated_cost, state FROM paid_attempts",
                    ).fetchall()
                assert accounting == [
                    (163840, 100, "settled"),
                    (163840, 100, "settled"),
                    (4192000, 6500, "settled"),
                ]
                print(
                    "Intercepted OpenAI RAG: 3 SDK dispatches; cited Nine. at cosine 0.6;",
                    accounting,
                )
        finally:
            if await qdrant.collection_exists(collection):
                await qdrant.delete_collection(collection)
        assert not await qdrant.collection_exists(collection)


@pytest.mark.parametrize("where", ["transport", "after_response"])
async def test_real_sdk_cancellation_retains_hold_or_settles_known_usage(
    demo: Harness,
    where: str,
) -> None:
    entered, cleaned = asyncio.Event(), asyncio.Event()

    async def pause() -> None:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    async def intercept(req: httpx.Request) -> httpx.Response:
        response = demo.handle(req)
        if where == "transport":
            await pause()
        return response

    class Controlled(httpx.MockTransport):
        async def aclose(self) -> None:
            if where == "after_response":
                await pause()
            await super().aclose()

    demo.provider._transport_factory = lambda: Controlled(intercept)
    plan = await demo.stage()
    approval = demo.approve(plan)
    pending = asyncio.create_task(demo.provider.publish_document(plan, approval))
    await asyncio.wait_for(entered.wait(), 2)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert cleaned.is_set() and len(demo.calls) == 1
    with demo.sqlite.connect() as db:
        state, cost = db.execute(
            "SELECT state, estimated_cost FROM paid_attempts"
        ).fetchone()
    assert (state, cost) == (
        (AttemptState.UNKNOWN, None)
        if where == "transport"
        else (AttemptState.SETTLED, 100)
    )
    demo.index.write_and_verify.assert_not_awaited()


async def test_concurrent_runs_keep_their_approved_contexts(demo: Harness) -> None:
    plans = (await demo.stage(), await demo.stage(passage="Second fixture."))
    approvals = tuple(demo.approve(plan) for plan in plans)
    arrived, release = asyncio.Event(), asyncio.Event()

    async def intercept(req: httpx.Request) -> httpx.Response:
        response = demo.handle(req)
        if len(demo.calls) == 2:
            arrived.set()
        await release.wait()
        return response

    demo.provider._transport_factory = lambda: httpx.MockTransport(intercept)
    attempts = [
        asyncio.create_task(demo.provider.publish_document(plan, approval))
        for plan, approval in zip(plans, approvals, strict=True)
    ]
    try:
        await asyncio.wait_for(arrived.wait(), 2)
        assert demo.ledger.summary().outstanding_holds == 327_680
    finally:
        release.set()
        await asyncio.gather(*attempts)

    assert {json.loads(req.content)["input"][0] for req in demo.calls} == {
        PASSAGE,
        "Second fixture.",
    }
    for approval in approvals:
        assert demo.ledger.summary(approval).settled_estimate == 100
    assert demo.ledger.summary().outstanding_holds == 0


async def test_different_eligible_evidence_stops_generation_after_charged_query(
    demo: Harness,
) -> None:
    first = await demo.stage()
    expected = await demo.provider.publish_document(first, demo.approve(first))
    second = await demo.stage(passage="A different eligible fixture.")
    selected = await demo.provider.publish_document(second, demo.approve(second))
    plan = demo.query_plan(expected)
    approval = demo.approve(plan)
    demo.index.rank.return_value = (RankedPoint(selected.chunks[0].ref, 1),)

    result = await demo.provider.query(plan, approval)

    assert result.outcome == "failed" and not result.citations
    assert [call.url.path for call in demo.calls] == ["/v1/embeddings"] * 3
    query_attempt = demo.calls[-1].extensions[ATTEMPT_EXTENSION]
    assert (
        query_attempt.approval_id == approval
        and query_attempt.request_id == plan.terms.request_id
    )
    assert demo.ledger.summary(approval).settled_estimate == 100
    assert demo.ledger.summary(approval).outstanding_holds == 0
    with demo.sqlite.connect() as db:
        assert db.execute(
            "SELECT COUNT(*) FROM paid_attempts WHERE approval_id = ?", (str(approval),)
        ).fetchone() == (1,)


@pytest.mark.parametrize(
    "limit",
    ["batch", "input", "output", "attempts", "total_input", "total_cost", "price"],
)
async def test_impossible_prepared_plan_is_not_previewed_or_granted(
    tmp_path: Path,
    demo: Harness,
    limit: str,
) -> None:
    policy = Policy(
        ceiling=100_000_000,
        **{
            "batch": {"max_batch_size": 1},
            "input": {"max_input_tokens": 8191},
            "output": {"max_output_tokens": 127},
        }.get(limit, {}),
    )
    demo = Harness(tmp_path / "limits.sqlite", demo.index, policy=policy)
    plan = await demo.stage(
        passage="abcdefgh" if limit == "batch" else PASSAGE,
        chunking=Chunking(size=4, overlap=0) if limit == "batch" else Chunking(),
    )

    if limit not in ("batch", "input", "price"):
        # Seed an authoritative ready revision without an AI request for this
        # approval-only test; the rank step is not involved.
        demo.store.publish(plan.revision)
        plan = demo.query_plan(plan.revision)
        updates = {
            "attempts": {"max_attempts": 1},
            "total_input": {
                "max_usage": Usage(input_tokens=16_383, output_tokens=2048)
            },
            "total_cost": {"maximum_estimate": 4_355_839},
        }.get(limit, {})
        plan = replace(plan, terms=plan.terms.model_copy(update=updates))

    if limit == "price":
        prepared = demo.provider._document(plan.revision)
        wrong_price = prepared.price.model_copy(update={"input_rate": 20_000_001})
        monkeypatch_prepare = replace(prepared, price=wrong_price)
        with pytest.raises(Denied, match=Code.PRICING.value):
            demo.provider._executor.preview_prepared(
                plan.terms,
                ((monkeypatch_prepare.disclosure, monkeypatch_prepare.price),),
            )
        with pytest.raises(Denied, match=Code.PRICING.value):
            demo.provider._executor.approve_prepared(
                plan.terms,
                ((prepared.disclosure, wrong_price),),
                acknowledged="not-a-grant",
            )
    else:
        with pytest.raises(Denied, match=Code.LIMIT.value):
            demo.provider.preview(plan)
        with pytest.raises(Denied, match=Code.LIMIT.value):
            demo.provider.approve(plan, acknowledged="not-a-grant")

    assert not demo.calls
    with demo.sqlite.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM paid_approvals").fetchone() == (0,)


async def test_prepared_plan_accepts_exact_positive_budget_without_reserving_at_preview(
    tmp_path: Path,
    demo: Harness,
) -> None:
    demo = Harness(tmp_path / "exact.sqlite", demo.index, ceiling=163_840)
    plan = await demo.stage()
    plan = replace(
        plan, terms=plan.terms.model_copy(update={"maximum_estimate": 163_840})
    )
    approval = demo.approve(plan)
    assert not demo.calls and demo.ledger.summary().outstanding_holds == 0
    await demo.provider.publish_document(plan, approval)
    assert (
        len(demo.calls) == 1 and demo.ledger.summary(approval).settled_estimate == 100
    )


async def test_luna_envelope_is_intercept_only_and_has_separate_price_review(
    demo: Harness,
) -> None:
    from rag_forge.providers.contracts import GenerationRequest, Message
    from rag_forge.providers.openai_payload import (
        GENERATION_PAYLOAD_BYTES,
        GENERATION_PRICE_REVIEW_BY,
        prepare_generation,
    )

    first = await demo.stage()
    demo.store.publish(first.revision)
    plan = demo.query_plan(first.revision)
    # The old generation retirement date does not expire the embedding catalog.
    demo.now = int(
        datetime.combine(
            GENERATION_PRICE_REVIEW_BY, datetime.min.time(), UTC
        ).timestamp()
        * 1000
    )
    assert (
        demo.provider._query_embedding((demo.base,), QUESTION).price.model
        == EMBEDDING_MODEL
    )
    with pytest.raises(ProviderError, match="pricing"):
        demo.provider.preview(plan)
    demo.now = NOW
    scope = demo.provider._scope((demo.base,))
    too_long = GenerationRequest(
        (
            Message("system", "JSON"),
            Message("user", "é" * (GENERATION_PAYLOAD_BYTES // 2)),
        )
    )
    with pytest.raises(ProviderError, match="message envelope"):
        prepare_generation(too_long, 128, scope, demo.provider._today())
    assert not demo.calls


async def test_non_intercepted_transport_fails_closed(demo: Harness) -> None:
    class NetworkLike(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            pytest.fail("A non-intercepted transport must never be invoked")

        async def aclose(self) -> None:
            demo.closed += 1

    demo.provider._transport_factory = NetworkLike
    document = await demo.stage()
    with pytest.raises(FixtureIndexingError):
        await demo.provider.publish_document(document, demo.approve(document))
    assert not demo.calls and demo.closed == 1
    with demo.sqlite.connect() as db:
        assert db.execute("SELECT state FROM paid_attempts").fetchall() == [("unsent",)]


async def test_revoked_before_final_admission_cannot_reach_sdk(
    demo: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = await demo.stage()
    approval = demo.approve(plan)
    begin_submission = demo.ledger.begin_submission

    def revoke_before_commit(attempt_id: UUID) -> None:
        demo.ledger.close_approval(approval, "revoked")
        begin_submission(attempt_id)

    monkeypatch.setattr(demo.ledger, "begin_submission", revoke_before_commit)
    with pytest.raises(FixtureIndexingError):
        await demo.provider.publish_document(plan, approval)
    assert not demo.calls and demo.closed == 0
    with demo.sqlite.connect() as db:
        assert db.execute("SELECT state FROM paid_attempts").fetchall() == [("unsent",)]


LIVE_QUERY_INPUT = 930_192
LIVE_GENERATION_ESTIMATE = 461_096_000
LIVE_QUERY_ESTIMATE = 461_259_840


async def live_plan(
    path: Path, index: FixtureIndex, *, policy: Policy | None = None
) -> tuple[Harness, QueryPlan]:
    demo = Harness(
        path,
        index,
        policy=policy
        if policy is not None
        else Policy(
            ceiling=LIVE_QUERY_ESTIMATE, max_input_tokens=LIVE_GENERATION_INPUT
        ),
    )
    demo.provider = demo.integration(accounting=AccountingMode.LIVE)
    document = await demo.stage()
    # Seed local eligible evidence without a paid operation; this suite tests the query run.
    demo.store.publish(document.revision)
    demo.index.rank.return_value = (RankedPoint(document.revision.chunks[0].ref, 1),)
    plan = demo.query_plan(document.revision)
    return demo, replace(
        plan,
        terms=plan.terms.model_copy(
            update={
                "max_usage": Usage(input_tokens=LIVE_QUERY_INPUT, output_tokens=128),
                "maximum_estimate": LIVE_QUERY_ESTIMATE,
            }
        ),
    )


def unmocked_integration(
    demo: Harness,
    *,
    accounting: AccountingMode = AccountingMode.LIVE,
    first_call: FirstCallAuthorization | None = None,
) -> OpenAIIntegration:
    return OpenAIIntegration(
        demo.config,
        demo.ledger,
        demo.store,
        demo.index,
        dimensions=2,
        output_limit=128,
        accounting=accounting,
        first_call=first_call,
    )


async def test_live_preview_prices_exact_bounds_and_is_separate_from_interception(
    tmp_path: Path,
    demo: Harness,
) -> None:
    demo, plan = await live_plan(tmp_path / "isolated.sqlite", demo.index)
    live = demo.provider.preview(plan)
    intercepted = demo.integration().preview(plan)
    assert fingerprint(live) != fingerprint(intercepted)
    for approved, mocked in zip(
        sorted(live.operations, key=lambda op: op.operation),
        sorted(intercepted.operations, key=lambda op: op.operation),
        strict=True,
    ):
        assert approved.payload_fingerprint == mocked.payload_fingerprint
        assert approved.price_fingerprint != mocked.price_fingerprint
        assert approved.price_version.endswith(
            "-live"
        ) and not mocked.price_version.endswith("-live")

    operations = {op.operation.value: op for op in live.operations}
    generation = operations["generation"]
    query = operations["query_embedding"]
    assert generation.max_usage == Usage(input_tokens=922_000, output_tokens=128)
    assert generation.maximum_estimate == 461_096_000
    assert query.max_usage == Usage(input_tokens=8192, output_tokens=0)
    assert query.maximum_estimate == 163_840
    assert generation.maximum_estimate + query.maximum_estimate == LIVE_QUERY_ESTIMATE
    assert sum(op.max_usage.input_tokens for op in live.operations) == LIVE_QUERY_INPUT
    demo.approve(plan)
    assert not demo.calls and demo.ledger.summary().outstanding_holds == 0


@pytest.mark.parametrize("limit", ["default_input", "aggregate", "output", "budget"])
async def test_live_preview_denies_insufficient_policy_or_approval(
    tmp_path: Path, demo: Harness, limit: str
) -> None:
    policy = Policy(
        ceiling=LIVE_QUERY_ESTIMATE - int(limit == "budget"),
        max_input_tokens=16_384 if limit == "default_input" else LIVE_GENERATION_INPUT,
        max_output_tokens=127 if limit == "output" else 128,
    )
    demo, plan = await live_plan(tmp_path / "policy.sqlite", demo.index, policy=policy)
    if limit in ("aggregate", "budget"):
        terms = plan.terms.model_copy(
            update={
                "max_usage": Usage(
                    input_tokens=LIVE_QUERY_INPUT - int(limit == "aggregate"),
                    output_tokens=128,
                ),
                "maximum_estimate": policy.ceiling,
            }
        )
        plan = replace(plan, terms=terms)
    with pytest.raises(Denied, match=Code.LIMIT.value):
        demo.provider.preview(plan)
    with pytest.raises(Denied, match=Code.LIMIT.value):
        demo.provider.approve(plan, acknowledged="not-an-approval")
    assert not demo.calls
    with demo.sqlite.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_approvals").fetchone() == (0,)
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (0,)


async def test_live_policy_does_not_replace_an_existing_durable_policy(
    tmp_path: Path,
    demo: Harness,
) -> None:
    old, plan = await live_plan(
        tmp_path / "pinned.sqlite",
        demo.index,
        policy=Policy(ceiling=LIVE_QUERY_ESTIMATE),
    )
    intercepted = old.integration()
    intercepted.approve(plan, acknowledged=fingerprint(intercepted.preview(plan)))

    requested = Policy(
        ceiling=LIVE_QUERY_ESTIMATE, max_input_tokens=LIVE_GENERATION_INPUT
    )
    reconfigured = Ledger(old.sqlite, requested, lambda: NOW)
    live = OpenAIIntegration(
        old.config,
        reconfigured,
        old.store,
        old.index,
        dimensions=2,
        output_limit=128,
        accounting=AccountingMode.LIVE,
    )
    fresh = replace(plan, terms=plan.terms.model_copy(update={"request_id": uuid4()}))
    with pytest.raises(Denied, match=Code.STORAGE.value):
        live.approve(fresh, acknowledged=fingerprint(live.preview(fresh)))
    with old.sqlite.connect() as db:
        (pinned,) = db.execute("SELECT policy_json FROM spending_policy").fetchone()
        assert Policy.model_validate_json(pinned) == old.ledger.policy
        assert db.execute("SELECT COUNT(*) FROM paid_approvals").fetchone() == (1,)
    assert not old.calls


async def test_live_query_does_not_dispatch_with_insufficient_remaining_budget(
    tmp_path: Path, demo: Harness
) -> None:
    demo, plan = await live_plan(tmp_path / "headroom.sqlite", demo.index)
    first = demo.approve(plan)
    second_plan = replace(
        plan, terms=plan.terms.model_copy(update={"request_id": uuid4()})
    )
    second = demo.approve(second_plan)
    reply = completion('{"outcome":"insufficient_evidence"}')
    del reply["usage"]
    demo.reply = lambda req: httpx.Response(
        200, json=reply if req.url.path.endswith("completions") else embedding([1, 0])
    )

    assert (await demo.provider.query(plan, first)).outcome == "failed"
    assert len(demo.calls) == 2
    assert demo.ledger.summary().outstanding_holds == LIVE_GENERATION_ESTIMATE
    demo.index.rank.reset_mock()
    assert (await demo.provider.query(second_plan, second)).outcome == "failed"
    assert len(demo.calls) == 2
    demo.index.rank.assert_not_awaited()
    with demo.sqlite.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (2,)


@pytest.mark.parametrize(
    "condition",
    [
        "no_signoff",
        "wrong_run",
        "wrong_approval",
        "wrong_credential",
        "intercepted_grant",
        "intercepted_mode",
    ],
)
async def test_external_transport_cannot_be_constructed_without_live_authority(
    tmp_path: Path, demo: Harness, monkeypatch: pytest.MonkeyPatch, condition: str
) -> None:
    demo, plan = await live_plan(tmp_path / "denied.sqlite", demo.index)
    if condition in ("intercepted_grant", "intercepted_mode"):
        approved_by = demo.integration()
        approval = approved_by.approve(
            plan, acknowledged=fingerprint(approved_by.preview(plan))
        )
    else:
        approval = demo.approve(plan)

    gate = FirstCallAuthorization(
        uuid4() if condition == "wrong_run" else plan.terms.request_id,
        uuid4() if condition == "wrong_approval" else approval,
        uuid4() if condition == "wrong_credential" else demo.config.identity,
    )

    def must_not_construct(**kwargs):
        pytest.fail("Unauthorized live transport construction")

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", must_not_construct)
    provider = unmocked_integration(
        demo,
        accounting=(
            AccountingMode.INTERCEPTED
            if condition == "intercepted_mode"
            else AccountingMode.LIVE
        ),
        first_call=None if condition == "no_signoff" else gate,
    )
    result = await provider.query(plan, approval)
    assert result.outcome == "failed" and not demo.calls
    with demo.sqlite.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (0,)


@pytest.mark.parametrize(
    "response", ["known", "unknown", "overrun", "wrong_tier", "timeout", "cancel"]
)
async def test_opt_in_live_transport_config_and_accounting_are_network_denied(
    tmp_path: Path, demo: Harness, monkeypatch: pytest.MonkeyPatch, response: str
) -> None:
    from rag_forge.providers import openai_transport

    demo, plan = await live_plan(tmp_path / "transport.sqlite", demo.index)
    approval = demo.approve(plan)
    first_call = FirstCallAuthorization(
        plan.terms.request_id, approval, demo.config.identity
    )
    reply = completion('{"outcome":"insufficient_evidence"}')
    if response == "unknown":
        del reply["usage"]
    elif response == "overrun":
        reply["usage"].update(
            prompt_tokens=922_001, completion_tokens=128, total_tokens=922_129
        )
    elif response == "wrong_tier":
        reply["service_tier"] = "priority"
    demo.reply = lambda req: httpx.Response(
        200, json=reply if req.url.path.endswith("completions") else embedding([1, 0])
    )
    entered = asyncio.Event()
    constructors: list[dict] = []
    closed: list[bool] = []
    sdk_options: list[dict] = []
    actual_sdk = openai_transport.AsyncOpenAI

    def sdk(**options):
        sdk_options.append(options)
        return actual_sdk(**options)

    class NoNetworkTransport(httpx.AsyncBaseTransport):
        def __init__(self, **kwargs):
            constructors.append(kwargs)

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            reply = demo.handle(request)
            if request.url.path.endswith("completions"):
                if response == "timeout":
                    raise httpx.ReadTimeout("synthetic transport timeout")
                if response == "cancel":
                    entered.set()
                    await asyncio.Event().wait()
            return reply

        async def aclose(self) -> None:
            closed.append(True)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", NoNetworkTransport)
    monkeypatch.setattr(openai_transport, "AsyncOpenAI", sdk)
    provider = unmocked_integration(demo, first_call=first_call)
    task = asyncio.create_task(provider.query(plan, approval))
    if response == "cancel":
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await task
        assert result.outcome == (
            "insufficient_evidence" if response == "known" else "failed"
        )

    assert (
        constructors == [dict(verify=True, retries=0, trust_env=False, proxy=None)] * 2
    )
    assert len(closed) == len(sdk_options) == len(demo.calls) == 2
    for options in sdk_options:
        assert options["max_retries"] == 0
        assert options["base_url"] == "https://api.openai.com/v1"
        assert options["api_key"] == KEY and 0 < options["timeout"] <= 2
        client = options["http_client"]
        assert client.is_closed and not client.follow_redirects and not client.trust_env
    contexts = [request.extensions[ATTEMPT_EXTENSION] for request in demo.calls]
    assert all(
        c.approval_id == approval and c.request_id == plan.terms.request_id
        for c in contexts
    )
    assert contexts[0].attempt_id != contexts[1].attempt_id
    generation = demo.ledger.inspect(contexts[1].attempt_id)
    if response == "known":
        assert generation.state == AttemptState.SETTLED and generation.hold == 0
        assert generation.settled_estimate == 6500
    elif response == "overrun":
        assert generation.state == AttemptState.SETTLED and generation.hold == 0
        assert generation.settled_estimate == LIVE_GENERATION_ESTIMATE + 500
        assert generation.usage == Usage(input_tokens=922_001, output_tokens=128)
    else:
        assert generation.state == AttemptState.UNKNOWN
        assert generation.hold == LIVE_GENERATION_ESTIMATE
