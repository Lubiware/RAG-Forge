import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from threading import Barrier, Event
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from rag_forge.api import ReadinessCheck, create_app
from rag_forge.config import Settings
from rag_forge.persistence.sqlite import SQLiteStore
from rag_forge.spending.credentials import PaidConfiguration
from rag_forge.spending.execution import PaidExecutor, SyntheticTransport
from rag_forge.spending.ledger import Ledger
from rag_forge.spending.models import (
    MAX_MONEY,
    ApprovalTerms,
    AttemptState,
    Code,
    Denied,
    Disclosure,
    Operation,
    Outcome,
    Policy,
    Price,
    Report,
    ReportKind,
    ScopeRef,
    Usage,
    Workload,
    fingerprint,
)

KEY = "fixture-credential-canary"
PAYLOAD = "private-content-canary"
ERROR = "synthetic-authorization-header-canary"
PRICE = Price(
    version="fiction-v1",
    provider="fixture",
    model="embedding-v1",
    operation=Operation.QUERY_EMBEDDING,
    input_rate=1_500_000,
    source="synthetic-test-fixture",
    effective_on=date(2025, 1, 1),
)
DOCUMENT_PRICE = Price.model_validate(
    {
        **PRICE.model_dump(),
        "operation": Operation.DOCUMENT_EMBEDDING,
        "item_fee": 2,
    }
)
GENERATION_PRICE = Price.model_validate(
    {
        **PRICE.model_dump(),
        "model": "generation-v1",
        "operation": Operation.GENERATION,
        "output_rate": 2_000_000,
        "attempt_fee": 3,
    }
)
BASE = ScopeRef(base_id="fixture-base", revision_id=UUID(int=1))
WORK = Workload(
    provider="fixture",
    model="embedding-v1",
    operation=Operation.QUERY_EMBEDDING,
    scope=(BASE,),
    inputs=("abcd",),
)
USED = Usage(input_tokens=2, output_tokens=0)
OK = Report(kind=ReportKind.SUCCESS, usage=USED)
UNKNOWN = Report(kind=ReportKind.UNKNOWN)
UNSENT = Report(kind=ReportKind.UNSENT)
BILLED = Report(kind=ReportKind.BILLED_FAILURE, usage=USED)


class Clock:
    now = 1_800_000_000_000

    def __call__(self) -> int:
        return self.now


class Fake:
    def __init__(self, report: Report = OK) -> None:
        self.calls: list[Disclosure] = []
        self.report = report
        self.on_call: Callable[[], None] = lambda: None

    async def __call__(
        self, work: Workload, disclosure: Disclosure, credential: SecretStr
    ) -> Report:
        assert credential.get_secret_value() == KEY
        assert work.operation == disclosure.operation
        self.calls.append(disclosure)
        self.on_call()
        return self.report


class Scenario:
    def __init__(self, path: Path, policy: Policy | None = None) -> None:
        self.store = SQLiteStore(path)
        self.store.initialize()
        self.clock = Clock()
        self.ledger = Ledger(self.store, policy or Policy(ceiling=100), self.clock)
        self.fake = Fake()
        self.config = PaidConfiguration(enabled=True, credential=SecretStr(KEY))
        self.executor = self.with_transport(self.fake)
        self.terms = ApprovalTerms(
            request_id=uuid4(),
            max_usage=Usage(input_tokens=100, output_tokens=100),
            max_attempts=4,
            max_retries=1,
            maximum_estimate=30,
            expires_ms=self.clock.now + 10_000,
            deadline_ms=self.clock.now + 9_000,
        )

    def with_transport(self, transport: SyntheticTransport) -> PaidExecutor:
        return PaidExecutor(
            self.config,
            self.ledger,
            (PRICE, DOCUMENT_PRICE, GENERATION_PRICE),
            transport,
        )

    def approve(self, *works: Workload, request_id: UUID | None = None) -> UUID:
        workloads = works or (WORK,)
        terms = (
            self.terms
            if request_id is None
            else self.terms.model_copy(update={"request_id": request_id})
        )
        preview = self.executor.preview(terms, workloads)
        return self.executor.approve(
            terms, workloads, acknowledged=fingerprint(preview)
        )

    async def execute(
        self,
        approval: UUID,
        attempt: UUID,
        workload: Workload = WORK,
        *,
        request_id: UUID | None = None,
        executor: PaidExecutor | None = None,
    ) -> Outcome:
        return await (executor or self.executor).execute(
            approval_id=approval,
            attempt_id=attempt,
            request_id=request_id or self.terms.request_id,
            workload=workload,
        )


@pytest.fixture
def scenario(tmp_path: Path) -> Scenario:
    return Scenario(tmp_path / "accounting.sqlite")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_paid_configuration_is_opt_in_secret_safe_and_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("RAG_FORGE_PAID_MODE", raising=False)
    monkeypatch.delenv("RAG_FORGE_PAID_CREDENTIAL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-unused-fallback")
    default = PaidConfiguration.from_environment()
    assert not default.enabled
    monkeypatch.setenv("RAG_FORGE_PAID_CREDENTIAL", KEY)
    assert not PaidConfiguration.from_environment().enabled
    with pytest.raises(Denied, match=Code.DISABLED.value):
        PaidConfiguration.from_environment().for_transport()
    monkeypatch.setenv("RAG_FORGE_PAID_MODE", "true")
    config = PaidConfiguration.from_environment()
    assert config.enabled
    assert config.model_dump() == {"enabled": True}
    for value in (
        repr(config),
        config.model_dump_json(),
        str(config.model_json_schema()),
    ):
        assert KEY not in value and "credential" not in value
    monkeypatch.delenv("RAG_FORGE_PAID_CREDENTIAL")
    with pytest.raises(ValueError, match="local credential"):
        PaidConfiguration.from_environment()
    monkeypatch.setenv("RAG_FORGE_PAID_CREDENTIAL", ERROR + " bad")
    with pytest.raises(ValueError, match="^Invalid paid configuration$") as invalid:
        PaidConfiguration.from_environment()
    assert ERROR not in str(invalid.value)
    monkeypatch.setenv("RAG_FORGE_PAID_MODE", ERROR)
    with pytest.raises(ValueError, match="^Invalid paid mode$"):
        PaidConfiguration.from_environment()

    # Ordinary API creation and inspection neither load paid config nor use it.
    @asynccontextmanager
    async def unavailable(_url: str) -> AsyncIterator[ReadinessCheck]:
        async def probe() -> bool:
            return False

        yield probe

    app = create_app(
        Settings(sqlite_path=tmp_path / "probe.sqlite3"), qdrant_factory=unavailable
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        for path, status in (("/health", 200), ("/ready", 503), ("/openapi.json", 200)):
            response = client.get(path)
            assert response.status_code == status
            assert ERROR not in response.text and KEY not in response.text
        assert client.post("/query").status_code == 503


def test_fictional_pricing_and_disclosure_use_effective_operation(
    scenario: Scenario,
) -> None:
    # ceil(3 * 1.5) + 2 items * 2 = 9, and ceil(3 * 1.5 + 3 * 2) + 3 = 14.
    documents = Workload(
        provider="fixture",
        model="embedding-v1",
        operation=Operation.DOCUMENT_EMBEDDING,
        inputs=("é", "a"),
        scope=(BASE,),
    )
    generation = Workload(
        provider="fixture",
        model="generation-v1",
        operation=Operation.GENERATION,
        inputs=("abc",),
        output_limit=3,
        scope=(BASE,),
    )
    preview = scenario.executor.preview(scenario.terms, [documents, generation, WORK])
    ops = {operation.operation: operation for operation in preview.operations}
    assert ops[Operation.DOCUMENT_EMBEDDING].maximum_estimate == 9
    assert ops[Operation.GENERATION].maximum_estimate == 14
    assert ops[Operation.QUERY_EMBEDDING].maximum_estimate == 6
    assert ops[Operation.GENERATION].max_usage == Usage(input_tokens=3, output_tokens=3)
    assert ops[Operation.GENERATION].data_categories == (
        "question",
        "selected_evidence",
        "effective_instructions",
    )
    assert fingerprint(preview) == fingerprint(
        scenario.executor.preview(scenario.terms, [WORK, generation, documents])
    )
    assert scenario.ledger.summary().unresolved_count == len(scenario.fake.calls) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"input_rate": -1},
        {"input_rate": float("nan")},
        {"input_rate": 1.5},
        {"input_rate": True},
        {"currency": "EUR"},
        {"operation": "evaluation"},
        {"output_rate": 1},
        {"input_rate": MAX_MONEY, "tokens_per_unit": 1},
        {"version": "unsafe identifier"},
    ],
)
def test_rejects_invalid_prices(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Price.model_validate({**PRICE.model_dump(), **change})


@pytest.mark.parametrize(
    "patch",
    [
        {"input_tokens": -1},
        {"input_tokens": True},
        {"output_tokens": 1.5},
        {"output_tokens": float("inf")},
        {"output_tokens": 10**9},
    ],
)
def test_rejects_ambiguous_or_out_of_range_usage(patch: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Usage.model_validate({"input_tokens": 1, "output_tokens": 0, **patch})


def test_explicit_acknowledgment_and_price_version_are_bound(
    scenario: Scenario,
) -> None:
    preview = scenario.executor.preview(scenario.terms, [WORK])
    updated = Price.model_validate(
        {**PRICE.model_dump(), "version": "fiction-v2", "input_rate": 2_000_000}
    )
    other = PaidExecutor(
        PaidConfiguration(enabled=True, credential=SecretStr(KEY)),
        scenario.ledger,
        (updated,),
        scenario.fake,
    )
    with pytest.raises(Denied, match=Code.APPROVAL.value):
        other.approve(scenario.terms, [WORK], acknowledged=fingerprint(preview))
    changed = scenario.terms.model_copy(update={"max_attempts": 5})
    with pytest.raises(Denied, match=Code.APPROVAL.value):
        scenario.executor.approve(changed, [WORK], acknowledged=fingerprint(preview))
    with scenario.store.connect() as db:
        assert db.execute("SELECT count(*) FROM paid_approvals").fetchone() == (0,)
    assert not scenario.fake.calls


@pytest.mark.anyio
@pytest.mark.parametrize(
    "kind,code",
    [
        ("disabled", Code.DISABLED),
        ("no_approval", Code.APPROVAL),
        ("expired", Code.APPROVAL),
        ("cancelled", Code.APPROVAL),
        ("completed", Code.APPROVAL),
        ("revoked", Code.APPROVAL),
        ("deadline", Code.DEADLINE),
        ("provider", Code.PRICING),
        ("model", Code.PRICING),
        ("operation", Code.SCOPE),
        ("request", Code.SCOPE),
        ("payload", Code.SCOPE),
        ("base", Code.SCOPE),
        ("revision", Code.SCOPE),
        ("price", Code.SCOPE),
        ("usage_bounds", Code.SCOPE),
        ("unbounded", Code.LIMIT),
        ("wrong_model_priced", Code.SCOPE),
    ],
)
async def test_denials_happen_before_admission_and_transport(
    scenario: Scenario, kind: str, code: Code
) -> None:
    scenario.terms = scenario.terms.model_copy(
        update={"deadline_ms": scenario.clock.now + 100}
    )
    approval = (
        scenario.approve() if kind not in ("no_approval", "usage_bounds") else uuid4()
    )
    attempt = uuid4()
    workload = WORK
    executor = None
    request_id = scenario.terms.request_id
    if kind in ("disabled", "price", "wrong_model_priced"):
        prices = (PRICE,)
        config = PaidConfiguration()
        if kind != "disabled":
            config = scenario.config
            change = (
                {"version": "fiction-v2"}
                if kind == "price"
                else {"model": "embedding-v2"}
            )
            prices = (Price.model_validate({**PRICE.model_dump(), **change}),)
            if kind == "wrong_model_priced":
                workload = WORK.model_copy(update={"model": "embedding-v2"})
        executor = PaidExecutor(config, scenario.ledger, prices, scenario.fake)
    elif kind == "no_approval":
        approval = uuid4()
    elif kind in ("cancelled", "completed", "revoked"):
        scenario.ledger.close_approval(approval, kind)
    elif kind == "expired":
        scenario.clock.now = scenario.terms.expires_ms
    elif kind == "deadline":
        scenario.clock.now = scenario.terms.deadline_ms
    elif kind == "request":
        request_id = uuid4()
    else:
        changes = {
            "provider": {"provider": "other"},
            "model": {"model": "other"},
            "operation": {"operation": Operation.DOCUMENT_EMBEDDING},
            "payload": {"inputs": ("abcde",)},
            "base": {
                "scope": (ScopeRef(base_id="other", revision_id=BASE.revision_id),)
            },
            "revision": {
                "scope": (ScopeRef(base_id=BASE.base_id, revision_id=uuid4()),)
            },
            "unbounded": {"inputs": ("é" * 8_193,)},
            "usage_bounds": {
                "operation": Operation.GENERATION,
                "output_limit": 5,
                "model": "generation-v1",
            },
        }
        if kind == "usage_bounds":
            generation = WORK.model_copy(update={**changes[kind], "output_limit": 4})
            approval = scenario.approve(generation)
        workload = WORK.model_copy(update=changes[kind])
    result = await scenario.execute(
        approval, attempt, workload, request_id=request_id, executor=executor
    )
    assert result.code == code and result.state is None
    assert not scenario.fake.calls
    with scenario.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (0,)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "report,state,settled,hold",
    [
        (OK, AttemptState.SETTLED, 3, 0),
        (
            Report(
                kind=ReportKind.SUCCESS, usage=Usage(input_tokens=4, output_tokens=0)
            ),
            AttemptState.SETTLED,
            6,
            0,
        ),
        (BILLED, AttemptState.SETTLED, 3, 0),
        (UNSENT, AttemptState.UNSENT, 0, 0),
        (UNKNOWN, AttemptState.UNKNOWN, 0, 6),
    ],
)
async def test_committed_reservation_before_send_and_reconciliation(
    scenario: Scenario, report: Report, state: AttemptState, settled: int, hold: int
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    scenario.fake.report = report

    def assert_durable_admission() -> None:
        entry = scenario.ledger.inspect(attempt)
        assert entry.state == AttemptState.IN_FLIGHT and entry.hold == 6
        assert (
            entry.approval_id == approval
            and entry.request_id == scenario.terms.request_id
        )
        assert scenario.ledger.summary(approval).headroom == 24

    scenario.fake.on_call = assert_durable_admission
    result = await scenario.execute(approval, attempt)
    assert result.state == state and len(scenario.fake.calls) == 1
    assert scenario.ledger.settle(attempt, report) == state
    entry = scenario.ledger.inspect(attempt)
    summary = scenario.ledger.summary()
    assert entry.state == state and entry.price_version == PRICE.version
    assert summary.settled_estimate == settled and summary.outstanding_holds == hold
    assert summary.unknown_usage_count == int(state == AttemptState.UNKNOWN)
    assert summary.headroom == 100 - settled - hold
    assert summary.known_input_tokens == (
        0 if report.usage is None else report.usage.input_tokens
    )
    assert (await scenario.execute(approval, attempt)).code == Code.DUPLICATE
    assert len(scenario.fake.calls) == 1


@pytest.mark.anyio
async def test_actual_overrun_pinned_price_and_late_reconciliation_after_restart(
    tmp_path: Path,
) -> None:
    s = Scenario(tmp_path / "accounting.sqlite", Policy(ceiling=6))
    s.terms = s.terms.model_copy(update={"maximum_estimate": 6})
    approval, attempt = s.approve(), uuid4()
    s.fake.report = UNKNOWN
    assert (await s.execute(approval, attempt)).state == AttemptState.UNKNOWN
    s.ledger.close_approval(approval, "cancelled")
    s.clock.now = s.terms.expires_ms
    s.store.initialize()

    reopened = Ledger(SQLiteStore(s.store.path), s.ledger.policy, s.clock)
    assert reopened.summary().outstanding_holds == 6
    billed = Report(
        kind=ReportKind.BILLED_FAILURE, usage=Usage(input_tokens=5, output_tokens=0)
    )
    assert (
        reopened.settle(attempt, billed)
        == reopened.settle(attempt, billed)
        == AttemptState.SETTLED
    )
    with pytest.raises(Denied, match=Code.CONFLICT.value):
        reopened.settle(attempt, OK)
    state = reopened.summary()
    assert state.settled_estimate == 8 and state.overrun and state.exhausted
    assert state.outstanding_holds == state.headroom == 0
    assert reopened.inspect(attempt).price_version == PRICE.version
    s.terms = s.terms.model_copy(
        update={
            "request_id": uuid4(),
            "expires_ms": s.clock.now + 2_000,
            "deadline_ms": s.clock.now + 1_000,
        }
    )
    later = s.approve()
    assert (await s.execute(later, uuid4())).code == Code.BUDGET
    assert len(s.fake.calls) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    "bound,code",
    [
        ("application_budget", Code.BUDGET),
        ("approval_budget", Code.BUDGET),
        ("concurrency", Code.CONCURRENCY),
        ("duplicate", Code.DUPLICATE),
    ],
)
async def test_concurrent_admission_uses_independent_connections(
    tmp_path: Path, bound: str, code: Code
) -> None:
    ceiling = 10 if bound == "application_budget" else 100
    concurrency = 1 if bound == "concurrency" else 2
    s = Scenario(
        tmp_path / "race.sqlite", Policy(ceiling=ceiling, max_concurrent=concurrency)
    )
    if bound in ("application_budget", "approval_budget"):
        s.terms = s.terms.model_copy(update={"maximum_estimate": 10})

    other_work = WORK.model_copy(update={"inputs": ("efgh",)})
    first_approval = s.approve(WORK, other_work)
    second_approval = first_approval
    second_request = s.terms.request_id
    if bound == "application_budget":
        second_request = uuid4()
        second_approval = s.approve(other_work, request_id=second_request)
    first_id = uuid4()
    entered, release = asyncio.Event(), asyncio.Event()
    calls: list[Disclosure] = []

    async def hold(
        work: Workload, disclosure: Disclosure, credential: SecretStr
    ) -> Report:
        assert s.ledger.inspect(first_id).hold == 6
        calls.append(disclosure)
        entered.set()
        await release.wait()
        return OK

    first = asyncio.create_task(
        s.execute(first_approval, first_id, executor=s.with_transport(hold))
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        contender = first_id if bound == "duplicate" else uuid4()
        result = await s.execute(
            second_approval, contender, other_work, request_id=second_request
        )
        assert result.code == code
        assert not s.fake.calls and len(calls) == 1
        assert s.ledger.summary().outstanding_holds == 6
    finally:
        release.set()
        outcome = await first
    assert outcome.state == AttemptState.SETTLED
    assert s.ledger.summary().settled_estimate == 3


@pytest.mark.anyio
async def test_database_lock_fails_closed_without_partial_attempt(
    scenario: Scenario,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    with scenario.store.connect() as lock:
        lock.execute("BEGIN IMMEDIATE")
        result = await scenario.execute(approval, attempt)
    assert result.code == Code.STORAGE and not scenario.fake.calls
    assert scenario.ledger.summary().unresolved_count == 0
    assert (await scenario.execute(approval, attempt)).code == Code.SUCCESS


@pytest.mark.anyio
async def test_grant_rollback_and_policy_mismatch_are_fail_closed(
    tmp_path: Path,
) -> None:
    s = Scenario(tmp_path / "failure.sqlite")
    with s.store.connect() as db:
        db.execute("""CREATE TRIGGER deny_grant BEFORE INSERT ON paid_approvals BEGIN
            SELECT RAISE(ABORT, 'synthetic storage error'); END""")
    with pytest.raises(Denied, match=Code.STORAGE.value):
        s.approve()
    with s.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM spending_policy").fetchone() == (0,)
        db.execute("DROP TRIGGER deny_grant")
    approval = s.approve()
    wrong_policy = Ledger(s.store, Policy(ceiling=200), s.clock)
    executor = PaidExecutor(
        s.config,
        wrong_policy,
        (PRICE,),
        s.fake,
    )
    assert (await s.execute(approval, uuid4(), executor=executor)).code == Code.STORAGE
    assert not s.fake.calls


@pytest.mark.anyio
@pytest.mark.parametrize(
    "debit,unknown,expected",
    [
        ("attempts", False, Code.LIMIT),
        ("tokens", False, Code.LIMIT),
        ("retries", False, Code.LIMIT),
        ("unknown", True, Code.CONFLICT),
    ],
)
async def test_explicit_retries_have_distinct_ids_and_consume_shared_limits(
    scenario: Scenario, debit: str, unknown: bool, expected: Code
) -> None:
    changes = {
        "attempts": {"max_attempts": 2},
        "tokens": {"max_usage": Usage(input_tokens=8, output_tokens=0)},
        "retries": {"max_retries": 0},
        "unknown": {},
    }[debit]
    scenario.terms = scenario.terms.model_copy(update=changes)
    approval = scenario.approve()
    scenario.fake.report = UNKNOWN if unknown else UNSENT
    attempt = uuid4()
    await scenario.execute(approval, attempt)
    if debit in ("attempts", "tokens"):
        retry = uuid4()
        assert retry != attempt
        assert (await scenario.execute(approval, retry)).state == AttemptState.UNSENT
        assert scenario.ledger.inspect(retry).hold == 0
    expected_calls = 2 if debit in ("attempts", "tokens") else 1
    result = await scenario.execute(approval, uuid4())
    assert result.code == expected
    assert len(scenario.fake.calls) == expected_calls


@pytest.mark.anyio
async def test_exact_application_usage_batch_bounds_and_invalid_workload(
    tmp_path: Path,
) -> None:
    s = Scenario(
        tmp_path / "caps.sqlite",
        Policy(
            ceiling=100,
            max_input_tokens=4,
            max_output_tokens=2,
            max_batch_size=2,
        ),
    )
    generation = Workload(
        provider="fixture",
        model="generation-v1",
        operation=Operation.GENERATION,
        inputs=("éé",),
        output_limit=2,
    )
    documents = Workload(
        provider="fixture",
        model="embedding-v1",
        operation=Operation.DOCUMENT_EMBEDDING,
        inputs=("aa", "bb"),
    )
    approval = s.approve(generation, documents)
    for change, work in (
        ({"inputs": ("ééa",)}, generation),
        ({"inputs": ("\ud800",)}, generation),
        ({"output_limit": 3}, generation),
        ({"inputs": ("a", "b", "c")}, documents),
        ({"output_limit": True}, generation),
    ):
        assert (
            await s.execute(approval, uuid4(), work.model_copy(update=change))
        ).code == Code.LIMIT
    assert not s.fake.calls
    assert (
        await s.execute(approval, uuid4(), generation)
    ).state == AttemptState.SETTLED
    assert (await s.execute(approval, uuid4(), documents)).state == AttemptState.SETTLED
    assert len(s.fake.calls) == 2


@pytest.mark.anyio
async def test_price_pin_survives_new_process_policy_catalog(
    scenario: Scenario,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    scenario.fake.report = UNKNOWN
    assert (await scenario.execute(approval, attempt)).state == AttemptState.UNKNOWN
    later_price = Price.model_validate(
        {
            **PRICE.model_dump(),
            "version": "fiction-v2",
            "input_rate": 4_000_000,
        }
    )
    restarted = Ledger(
        SQLiteStore(scenario.store.path), scenario.ledger.policy, scenario.clock
    )
    executor = PaidExecutor(
        scenario.config,
        restarted,
        (later_price,),
        scenario.fake,
    )
    assert (
        await scenario.execute(approval, uuid4(), executor=executor)
    ).code == Code.SCOPE
    assert restarted.settle(attempt, OK) == AttemptState.SETTLED
    assert restarted.inspect(attempt).settled_estimate == 3
    assert len(scenario.fake.calls) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("after", ["cancelled", "revoked", "expired"])
async def test_final_admission_rechecks_approval_before_transport(
    scenario: Scenario,
    monkeypatch: pytest.MonkeyPatch,
    after: str,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    original = scenario.ledger.begin_submission

    def invalidate(ident: UUID) -> None:
        assert scenario.ledger.inspect(ident).state == AttemptState.RESERVED
        if after in ("cancelled", "revoked"):
            scenario.ledger.close_approval(approval, after)
        else:
            scenario.clock.now = scenario.terms.expires_ms
        original(ident)

    monkeypatch.setattr(scenario.ledger, "begin_submission", invalidate)
    outcome = await scenario.execute(approval, attempt)
    assert outcome.code == Code.APPROVAL and outcome.state == AttemptState.UNSENT
    assert scenario.ledger.summary().outstanding_holds == 0
    assert not scenario.fake.calls


@pytest.mark.anyio
async def test_deadline_during_transport_retains_hold_and_does_not_retry(
    scenario: Scenario,
) -> None:
    entered, cleaned = asyncio.Event(), asyncio.Event()
    scenario.terms = scenario.terms.model_copy(
        update={"deadline_ms": scenario.clock.now + 150}
    )
    approval, attempt = scenario.approve(), uuid4()
    calls = 0

    async def stall(
        work: Workload, disclosure: Disclosure, credential: SecretStr
    ) -> Report:
        nonlocal calls
        calls += 1
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()
        return OK

    result = await scenario.execute(
        approval, attempt, executor=scenario.with_transport(stall)
    )
    assert entered.is_set() and cleaned.is_set()
    assert result.code == Code.DEADLINE and result.state == AttemptState.UNKNOWN
    assert scenario.ledger.summary().outstanding_holds == 6
    assert (await scenario.execute(approval, uuid4())).code == Code.CONFLICT
    assert calls == 1 and not scenario.fake.calls


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stage", ["before_async_start", "reserve", "begin_submission", "settle"]
)
async def test_cancellation_across_sqlite_handoffs_preserves_accounting(
    scenario: Scenario,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    entered, release, worker_done = Event(), Event(), Event()
    if stage != "before_async_start":
        original = getattr(scenario.ledger, stage)

        def controlled(*args, **kwargs):
            entered.set()
            try:
                assert release.wait(3), "test did not release worker"
                return original(*args, **kwargs)
            finally:
                worker_done.set()

        monkeypatch.setattr(scenario.ledger, stage, controlled)
    task = asyncio.create_task(scenario.execute(approval, attempt))
    try:
        if stage != "before_async_start":
            assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    if stage != "before_async_start":
        assert await asyncio.to_thread(worker_done.wait, 2)
    reopened = Ledger(
        SQLiteStore(scenario.store.path), scenario.ledger.policy, scenario.clock
    )
    if stage == "before_async_start":
        assert reopened.summary().unresolved_count == 0
    else:
        record = reopened.inspect(attempt)
        assert (
            record.state
            == {
                "reserve": AttemptState.RESERVED,
                "begin_submission": AttemptState.IN_FLIGHT,
                "settle": AttemptState.SETTLED,
            }[stage]
        )
        if stage == "settle":
            assert reopened.summary().settled_estimate == 3
        else:
            assert reopened.summary().outstanding_holds == 6
            assert (await scenario.execute(approval, attempt)).code == Code.DUPLICATE
    assert len(scenario.fake.calls) == int(stage == "settle")


@pytest.mark.anyio
async def test_cancellation_during_transport_counts_unknown_and_never_resends(
    scenario: Scenario,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    entered, cleaned = asyncio.Event(), asyncio.Event()

    async def stall(
        work: Workload, disclosure: Disclosure, credential: SecretStr
    ) -> Report:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()
        return OK

    task = asyncio.create_task(
        scenario.execute(approval, attempt, executor=scenario.with_transport(stall))
    )
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()
    record = scenario.ledger.inspect(attempt)
    assert record.state == AttemptState.UNKNOWN and record.code == Code.CANCELLED
    assert record.hold == 6
    assert (await scenario.execute(approval, uuid4())).code == Code.CONFLICT
    assert not scenario.fake.calls
    assert scenario.ledger.settle(attempt, UNSENT) == AttemptState.UNSENT
    assert scenario.ledger.summary().outstanding_holds == 0


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["exception", "metadata", "missing_usage"])
async def test_untrusted_failure_details_are_not_persisted_or_exposed(
    scenario: Scenario,
    caplog: pytest.LogCaptureFixture,
    failure: str,
) -> None:
    scenario.terms = scenario.terms.model_copy(update={"maximum_estimate": 60})
    workload = WORK.model_copy(update={"inputs": (PAYLOAD,)})
    approval, attempt = scenario.approve(workload), uuid4()
    calls = 0

    async def fail(work: Workload, disclosure: Disclosure, credential: SecretStr):
        nonlocal calls
        calls += 1
        if failure == "exception":
            raise RuntimeError(ERROR + KEY + PAYLOAD)
        if failure == "metadata":
            return {"kind": "success", "headers": {"authorization": ERROR + KEY}}
        return UNKNOWN

    with caplog.at_level(logging.DEBUG):
        result = await scenario.execute(
            approval, attempt, workload, executor=scenario.with_transport(fail)
        )
    snapshot = scenario.ledger.inspect(attempt)
    assert calls == 1 and snapshot.state == AttemptState.UNKNOWN
    assert snapshot.usage is None and snapshot.hold > 0
    with scenario.store.connect() as db:
        database = "\n".join(db.iterdump())
    preview = scenario.executor.preview(scenario.terms, [workload])
    for canary in (KEY, PAYLOAD, ERROR):
        assert canary not in database
        assert canary not in result.model_dump_json()
        assert canary not in snapshot.model_dump_json()
        assert canary not in preview.model_dump_json()
        assert canary not in caplog.text


@pytest.mark.anyio
async def test_two_workers_compete_for_same_uncommitted_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = Scenario(tmp_path / "simultaneous.sqlite", Policy(ceiling=10))
    s.terms = s.terms.model_copy(update={"maximum_estimate": 10})
    requests = (uuid4(), uuid4())
    approvals = tuple(s.approve(request_id=request_id) for request_id in requests)
    original = s.ledger.reserve
    barrier = Barrier(2)

    def race(*args):
        barrier.wait(timeout=3)
        return original(*args)

    monkeypatch.setattr(s.ledger, "reserve", race)
    entered, release = asyncio.Event(), asyncio.Event()
    calls: list[Disclosure] = []

    async def hold(
        work: Workload, disclosure: Disclosure, credential: SecretStr
    ) -> Report:
        calls.append(disclosure)
        entered.set()
        await release.wait()
        return OK

    executor = s.with_transport(hold)
    first, second = (
        asyncio.create_task(
            s.execute(approval, uuid4(), request_id=request_id, executor=executor)
        )
        for approval, request_id in zip(approvals, requests, strict=True)
    )
    try:
        await asyncio.wait_for(entered.wait(), 3)
        done, pending = await asyncio.wait(
            (first, second), timeout=3, return_when=asyncio.FIRST_COMPLETED
        )
        assert len(done) == len(pending) == 1
        assert next(iter(done)).result().code == Code.BUDGET
        assert s.ledger.summary().outstanding_holds == 6
    finally:
        release.set()
        outcomes = await asyncio.gather(first, second)
    assert {result.code for result in outcomes} == {Code.SUCCESS, Code.BUDGET}
    assert len(calls) == 1


@pytest.mark.anyio
async def test_known_usage_survives_cooperative_transport_cancellation(
    scenario: Scenario,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    entered = asyncio.Event()

    async def returns_usage(
        work: Workload, disclosure: Disclosure, credential: SecretStr
    ) -> Report:
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return BILLED
        raise AssertionError("Transport was not cancelled")

    task = asyncio.create_task(
        scenario.execute(
            approval, attempt, executor=scenario.with_transport(returns_usage)
        )
    )
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    record = scenario.ledger.inspect(attempt)
    assert record.state == AttemptState.SETTLED
    assert record.code == Code.BILLED_FAILURE and record.settled_estimate == 3


@pytest.mark.anyio
@pytest.mark.parametrize("replacement_key", ["replacement-synthetic-key", KEY])
async def test_credential_configuration_change_denies_before_reservation(
    scenario: Scenario,
    replacement_key: str,
) -> None:
    approval = scenario.approve()
    calls: list[SecretStr] = []

    async def capture(
        work: Workload, disclosure: Disclosure, credential: SecretStr
    ) -> Report:
        calls.append(credential)
        return OK

    replacement = PaidExecutor(
        PaidConfiguration(enabled=True, credential=SecretStr(replacement_key)),
        scenario.ledger,
        (PRICE,),
        capture,
    )
    result = await scenario.execute(approval, uuid4(), executor=replacement)
    assert (result.code, len(calls)) == (Code.SCOPE, 0)
    with scenario.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (0,)
        database = "\n".join(db.iterdump())
    assert KEY not in database and replacement_key not in database
    assert scenario.ledger.summary().outstanding_holds == 0


@pytest.mark.anyio
async def test_restart_requires_new_run_but_does_not_require_credential_to_settle(
    scenario: Scenario,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    scenario.fake.report = UNKNOWN
    assert (await scenario.execute(approval, attempt)).state == AttemptState.UNKNOWN

    reopened = Ledger(
        SQLiteStore(scenario.store.path), scenario.ledger.policy, scenario.clock
    )
    replacement = PaidExecutor(
        PaidConfiguration(enabled=True, credential=SecretStr(KEY)),
        reopened,
        (PRICE,),
        scenario.fake,
    )
    retry = await scenario.execute(approval, uuid4(), executor=replacement)
    assert retry.code == Code.SCOPE and len(scenario.fake.calls) == 1
    previous_terms = scenario.terms
    preview = replacement.preview(previous_terms, [WORK])
    with pytest.raises(Denied, match=Code.DUPLICATE_APPROVAL.value):
        replacement.approve(previous_terms, [WORK], acknowledged=fingerprint(preview))

    assert reopened.inspect(attempt).hold == 6
    assert reopened.settle(attempt, OK) == AttemptState.SETTLED
    assert reopened.summary().settled_estimate == 3
    assert reopened.summary().outstanding_holds == 0

    new_terms = previous_terms.model_copy(update={"request_id": uuid4()})
    new_preview = replacement.preview(new_terms, [WORK])
    with pytest.raises(Denied, match=Code.APPROVAL.value):
        replacement.approve(new_terms, [WORK], acknowledged=fingerprint(preview))
    renewed = replacement.approve(
        new_terms, [WORK], acknowledged=fingerprint(new_preview)
    )
    scenario.fake.report = OK
    result = await scenario.execute(
        renewed, uuid4(), request_id=new_terms.request_id, executor=replacement
    )
    assert result.code == Code.SUCCESS and len(scenario.fake.calls) == 2
    assert reopened.summary().settled_estimate == 6


@pytest.mark.anyio
@pytest.mark.parametrize("state", ["unused", "exhausted", "unknown"])
async def test_duplicate_approval_never_resets_request_limits(
    scenario: Scenario,
    state: str,
) -> None:
    scenario.terms = scenario.terms.model_copy(
        update={
            "max_attempts": 1,
            "max_retries": 0,
            "max_usage": Usage(input_tokens=4, output_tokens=0),
        }
    )
    approval = scenario.approve()
    if state != "unused":
        scenario.fake.report = UNKNOWN if state == "unknown" else UNSENT
        await scenario.execute(approval, uuid4())
        assert (await scenario.execute(approval, uuid4())).code == Code.LIMIT

    with pytest.raises(Denied, match=Code.DUPLICATE_APPROVAL.value):
        scenario.approve()
    # A modified acknowledgment and larger bounds cannot replace that grant either.
    scenario.terms = scenario.terms.model_copy(
        update={
            "max_attempts": 2,
            "max_retries": 1,
            "max_usage": Usage(input_tokens=8, output_tokens=0),
        }
    )
    with pytest.raises(Denied, match=Code.DUPLICATE_APPROVAL.value):
        scenario.approve()
    with scenario.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_approvals").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (
            int(state != "unused"),
        )
    assert len(scenario.fake.calls) == int(state != "unused")
    assert scenario.ledger.summary().outstanding_holds == (
        6 if state == "unknown" else 0
    )


@pytest.mark.anyio
async def test_concurrent_duplicate_acknowledgments_create_one_durable_grant(
    scenario: Scenario,
) -> None:
    barrier = Barrier(2)

    def grant() -> UUID | Code:
        barrier.wait(timeout=3)
        try:
            return scenario.approve()
        except Denied as failure:
            return failure.code

    outcomes = await asyncio.gather(asyncio.to_thread(grant), asyncio.to_thread(grant))
    assert outcomes.count(Code.DUPLICATE_APPROVAL) == 1
    with scenario.store.connect() as db:
        (persisted,) = db.execute("SELECT id FROM paid_approvals").fetchall()
    assert UUID(persisted[0]) in outcomes
    assert not scenario.fake.calls


@pytest.mark.parametrize(
    "prices",
    [
        {"input_rate": 0},
        {"input_rate": 0, "output_rate": 1},
    ],
)
def test_price_must_charge_for_an_applicable_operation(prices: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        Price.model_validate({**PRICE.model_dump(), **prices})


@pytest.mark.anyio
async def test_zero_estimate_is_rejected_at_preview_and_reservation(
    scenario: Scenario,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approval = scenario.approve()
    monkeypatch.setattr(Price, "estimate", lambda self, usage, batch_size: 0)
    with pytest.raises(Denied, match=Code.PRICING.value):
        scenario.executor.preview(scenario.terms, [WORK])
    assert (await scenario.execute(approval, uuid4())).code == Code.PRICING
    monkeypatch.undo()

    disclosure = scenario.executor.preview(scenario.terms, [WORK]).operations[0]
    monkeypatch.setattr(Price, "estimate", lambda self, usage, batch_size: 0)
    with pytest.raises(Denied, match=Code.PRICING.value):
        scenario.ledger.reserve(
            uuid4(),
            approval,
            scenario.terms.request_id,
            scenario.config.identity,
            disclosure,
            PRICE,
        )
    with scenario.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (0,)
    assert not scenario.fake.calls


@pytest.mark.anyio
@pytest.mark.parametrize("application_ceiling", [6, 100])
async def test_exact_positive_budget_fit_then_exhaustion(
    tmp_path: Path,
    application_ceiling: int,
) -> None:
    s = Scenario(tmp_path / "exact.sqlite", Policy(ceiling=application_ceiling))
    s.terms = s.terms.model_copy(update={"maximum_estimate": 6})
    second_work = WORK.model_copy(update={"inputs": ("efgh",)})
    approval = s.approve(WORK, second_work)
    scenario_usage = Usage(input_tokens=4, output_tokens=0)
    s.fake.report = Report(kind=ReportKind.SUCCESS, usage=scenario_usage)
    first = await s.execute(approval, uuid4())
    assert first.state == AttemptState.SETTLED
    assert s.ledger.summary(approval).headroom == 0
    assert (await s.execute(approval, uuid4(), second_work)).code == Code.BUDGET
    if application_ceiling == 6:
        new_request = uuid4()
        other = s.approve(second_work, request_id=new_request)
        assert s.ledger.summary().headroom == 0
        assert (
            await s.execute(other, uuid4(), second_work, request_id=new_request)
        ).code == Code.BUDGET
    with s.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM paid_attempts").fetchone() == (1,)
    assert len(s.fake.calls) == 1


@pytest.mark.anyio
async def test_known_usage_may_settle_at_zero_without_being_unknown(
    scenario: Scenario,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    zero = Usage(input_tokens=0, output_tokens=0)
    scenario.fake.report = Report(kind=ReportKind.SUCCESS, usage=zero)
    assert (await scenario.execute(approval, attempt)).state == AttemptState.SETTLED
    record = scenario.ledger.inspect(attempt)
    assert (record.usage, record.settled_estimate, record.hold) == (zero, 0, 0)
    assert scenario.ledger.summary().unknown_usage_count == 0
    assert len(scenario.fake.calls) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("event", ["revoked", "expired", "cancelled"])
async def test_submission_commit_linearizes_but_does_not_force_dispatch(
    scenario: Scenario,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
) -> None:
    approval, attempt = scenario.approve(), uuid4()
    committed = asyncio.Event()
    release, finished = Event(), Event()
    loop = asyncio.get_running_loop()
    original = scenario.ledger.begin_submission

    def pause_after_commit(ident: UUID) -> None:
        try:
            original(ident)
            loop.call_soon_threadsafe(committed.set)
            assert release.wait(3)
        finally:
            finished.set()

    monkeypatch.setattr(scenario.ledger, "begin_submission", pause_after_commit)
    task = asyncio.create_task(scenario.execute(approval, attempt))
    try:
        await asyncio.wait_for(committed.wait(), 3)
        record = scenario.ledger.inspect(attempt)
        assert record.state == AttemptState.IN_FLIGHT and record.hold == 6
        assert not scenario.fake.calls
        if event == "cancelled":
            task.cancel()
        elif event == "expired":
            scenario.clock.now = scenario.terms.deadline_ms
        else:
            scenario.ledger.close_approval(approval, "revoked")
    finally:
        release.set()

    if event == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(finished.wait, 3)
        assert not scenario.fake.calls
        assert scenario.ledger.inspect(attempt).state == AttemptState.IN_FLIGHT
        assert scenario.ledger.summary().outstanding_holds == 6
        assert (await scenario.execute(approval, attempt)).code == Code.DUPLICATE
    elif event == "expired":
        result = await task
        assert result.code == Code.DEADLINE and result.state == AttemptState.UNSENT
        assert not scenario.fake.calls
        assert scenario.ledger.summary().outstanding_holds == 0
    else:
        assert (await task).code == Code.SUCCESS
        assert (await scenario.execute(approval, attempt)).code == Code.APPROVAL
        assert len(scenario.fake.calls) == 1
