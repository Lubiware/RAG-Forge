"""Single financial execution boundary for reserved provider attempts."""

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from pydantic import SecretStr

from rag_forge.spending.credentials import PaidConfiguration
from rag_forge.spending.ledger import Ledger
from rag_forge.spending.models import (
    ApprovalDisclosure,
    ApprovalTerms,
    AttemptState,
    Code,
    Denied,
    Disclosure,
    Operation,
    Outcome,
    Price,
    Report,
    ReportKind,
    Usage,
    Workload,
    fingerprint,
)

_DATA = {
    Operation.DOCUMENT_EMBEDDING: ("selected_document_text",),
    Operation.QUERY_EMBEDDING: ("query_text",),
    Operation.GENERATION: ("question", "selected_evidence", "effective_instructions"),
}


class SyntheticTransport(Protocol):
    """Trusted in-process fixture, not a real network adapter."""

    async def __call__(
        self, workload: Workload, disclosure: Disclosure, credential: SecretStr
    ) -> Report: ...


@dataclass(frozen=True, slots=True)
class AttemptContext:
    request_id: UUID
    approval_id: UUID
    attempt_id: UUID


@dataclass(frozen=True, slots=True)
class DispatchPermit:
    """Immutable handoff; a value is not authority without the active execution."""

    context: AttemptContext
    disclosure: Disclosure
    deadline: float
    credential_configuration_id: UUID


@dataclass(slots=True)
class _ActiveDispatch:
    permit: DispatchPermit
    task: asyncio.Task
    claimed: bool = False


_active_dispatch: ContextVar[_ActiveDispatch | None] = ContextVar(
    "paid_dispatch", default=None
)


def claim_dispatch(permit: DispatchPermit, disclosure: Disclosure) -> AttemptContext:
    """Consume only the original permit in its issuing task before forwarding."""
    active = _active_dispatch.get()
    if (
        active is None
        or active.permit is not permit
        or active.task is not asyncio.current_task()
        or permit.disclosure != disclosure
        or active.claimed
    ):
        raise Denied(Code.APPROVAL)
    if asyncio.get_running_loop().time() >= permit.deadline:
        raise TimeoutError
    # No await between validation and consumption; only the issuing task can claim.
    active.claimed = True
    return permit.context


@dataclass(frozen=True, slots=True)
class ProviderReply[T]:
    report: Report
    value: T | None = field(default=None, repr=False)


class PaidExecutor:
    def __init__(
        self,
        config: PaidConfiguration,
        ledger: Ledger,
        prices: Sequence[Price],
        transport: SyntheticTransport | None = None,
    ) -> None:
        self._config = config
        self._ledger = ledger
        self._prices: dict[tuple[str, str, Operation], Price] = {}
        for price in prices:
            price = Price.model_validate(price)
            key = (price.provider, price.model, price.operation)
            if key in self._prices:
                raise Denied(Code.PRICING)
            self._prices[key] = price
        self._transport = transport

    def _prepare(self, workload: Workload) -> tuple[Disclosure, Price]:
        policy = self._ledger.policy
        try:
            workload = Workload.model_validate(workload)
            batch_size = len(workload.inputs)
            if batch_size > policy.max_batch_size:
                raise Denied(Code.LIMIT)
            # A byte of validated UTF-8 is one synthetic input token. A real adapter
            # must replace this fixture contract with effective encoded payload accounting.
            input_tokens = 0
            for content in workload.inputs:
                if not content or len(content) > policy.max_input_tokens - input_tokens:
                    raise Denied(Code.LIMIT)
                input_tokens += len(content.encode("utf-8"))
                if input_tokens > policy.max_input_tokens:
                    raise Denied(Code.LIMIT)
            if workload.output_limit > policy.max_output_tokens:
                raise Denied(Code.LIMIT)
            usage = Usage(
                input_tokens=input_tokens, output_tokens=workload.output_limit
            )
        except ValueError:
            raise Denied(Code.LIMIT) from None

        price = self._prices.get(
            (workload.provider, workload.model, workload.operation)
        )
        today = datetime.fromtimestamp(self._ledger.clock_ms() // 1_000, UTC).date()
        if (
            price is None
            or price.assumptions != "synthetic_fixture"
            or price.effective_on > today
        ):
            raise Denied(Code.PRICING)
        try:
            estimate = price.estimate(usage, batch_size)
        except ValueError:
            raise Denied(Code.PRICING) from None
        if estimate <= 0:
            raise Denied(Code.PRICING)

        payload = json.dumps(workload.inputs, separators=(",", ":"), ensure_ascii=False)
        scope = json.dumps(
            [item.model_dump(mode="json") for item in workload.scope],
            sort_keys=True,
            separators=(",", ":"),
        )
        return Disclosure(
            provider=price.provider,
            model=price.model,
            operation=price.operation,
            data_categories=_DATA[price.operation],
            payload_fingerprint=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            scope_fingerprint=hashlib.sha256(scope.encode("ascii")).hexdigest(),
            scope_count=len(workload.scope),
            max_usage=usage,
            batch_size=batch_size,
            price_version=price.version,
            price_fingerprint=fingerprint(price),
            maximum_estimate=estimate,
        ), price

    def preview(
        self, terms: ApprovalTerms, workloads: Sequence[Workload]
    ) -> ApprovalDisclosure:
        return self._preview(terms, tuple(self._prepare(work)[0] for work in workloads))

    def preview_prepared(
        self, terms: ApprovalTerms, operations: Sequence[tuple[Disclosure, Price]]
    ) -> ApprovalDisclosure:
        """Check that each required step fits without promising available headroom."""
        terms = ApprovalTerms.model_validate(terms)
        self._ledger.validate_grant_terms(terms, self._ledger.clock_ms())
        disclosures = tuple(disclosure for disclosure, _ in operations)
        preview = self._preview(terms, disclosures)
        if (
            len(disclosures) > terms.max_attempts
            or sum(d.max_usage.input_tokens for d in disclosures)
            > terms.max_usage.input_tokens
            or sum(d.max_usage.output_tokens for d in disclosures)
            > terms.max_usage.output_tokens
            or sum(d.maximum_estimate for d in disclosures) > terms.maximum_estimate
        ):
            raise Denied(Code.LIMIT)
        for disclosure, price in operations:
            self._validate_prepared(disclosure, price)
        return preview

    def _validate_bounds(self, disclosure: Disclosure) -> None:
        policy = self._ledger.policy
        if (
            not 1 <= disclosure.batch_size <= policy.max_batch_size
            or not 1 <= disclosure.max_usage.input_tokens <= policy.max_input_tokens
            or disclosure.max_usage.output_tokens > policy.max_output_tokens
        ):
            raise Denied(Code.LIMIT)

    def _validate_prepared(self, disclosure: Disclosure, price: Price) -> None:
        self._validate_bounds(disclosure)
        today = datetime.fromtimestamp(self._ledger.clock_ms() // 1_000, UTC).date()
        try:
            price = Price.model_validate(price)
            if (
                (
                    price.provider,
                    price.model,
                    price.operation,
                    price.currency,
                    price.version,
                )
                != (
                    disclosure.provider,
                    disclosure.model,
                    disclosure.operation,
                    disclosure.currency,
                    disclosure.price_version,
                )
                or price.effective_on > today
                or fingerprint(price) != disclosure.price_fingerprint
                or price.estimate(disclosure.max_usage, disclosure.batch_size)
                != disclosure.maximum_estimate
            ):
                raise Denied(Code.PRICING)
        except ValueError:
            raise Denied(Code.PRICING) from None

    def _preview(
        self, terms: ApprovalTerms, disclosures: Sequence[Disclosure]
    ) -> ApprovalDisclosure:
        if not 1 <= len(disclosures) <= self._ledger.policy.max_attempts:
            raise Denied(Code.LIMIT)
        operations = tuple(sorted(disclosures, key=fingerprint))
        if (
            len(set(operations)) != len(operations)
            or len({op.provider for op in operations}) != 1
        ):
            raise Denied(Code.SCOPE)
        if any(
            op.max_usage.input_tokens > terms.max_usage.input_tokens
            or op.max_usage.output_tokens > terms.max_usage.output_tokens
            or op.maximum_estimate > terms.maximum_estimate
            for op in operations
        ):
            raise Denied(Code.LIMIT)
        return ApprovalDisclosure(
            credential_configuration_id=self._config.identity,
            terms=terms,
            operations=operations,
        )

    def approve(
        self, terms: ApprovalTerms, workloads: Sequence[Workload], *, acknowledged: str
    ) -> UUID:
        """Explicit trusted operator action; compare against a freshly computed disclosure."""
        self._config.for_transport()
        return self._ledger.grant(self.preview(terms, workloads), acknowledged)

    async def execute(
        self,
        *,
        attempt_id: UUID,
        approval_id: UUID,
        request_id: UUID,
        workload: Workload,
    ) -> Outcome:
        transport = self._transport
        if transport is None:
            return Outcome(attempt_id=attempt_id, code=Code.DISABLED)

        async def invoke(credential: SecretStr, permit: DispatchPermit) -> Report:
            return await transport(workload, permit.disclosure, credential)

        return await self._execute_attempt(
            AttemptContext(request_id, approval_id, attempt_id),
            lambda: self._prepare(workload),
            invoke,
        )

    def approve_prepared(
        self,
        terms: ApprovalTerms,
        operations: Sequence[tuple[Disclosure, Price]],
        *,
        acknowledged: str,
    ) -> UUID:
        self._config.for_transport()
        return self._ledger.grant(
            self.preview_prepared(terms, operations), acknowledged
        )

    async def execute_prepared[T](
        self,
        context: AttemptContext,
        disclosure: Disclosure,
        price: Price,
        invoke: Callable[[SecretStr, DispatchPermit], Awaitable[ProviderReply[T]]],
    ) -> tuple[Outcome, T | None]:
        value: T | None = None

        async def send(credential: SecretStr, permit: DispatchPermit) -> Report:
            nonlocal value
            result = await invoke(credential, permit)
            value = result.value
            return result.report

        def prepare() -> tuple[Disclosure, Price]:
            self._validate_prepared(disclosure, price)
            return disclosure, price

        outcome = await self._execute_attempt(context, prepare, send)
        return (
            outcome,
            value
            if outcome.code == Code.SUCCESS and outcome.state == AttemptState.SETTLED
            else None,
        )

    async def _execute_attempt(
        self,
        context: AttemptContext,
        prepare: Callable[[], tuple[Disclosure, Price]],
        invoke: Callable[[SecretStr, DispatchPermit], Awaitable[Report]],
    ) -> Outcome:
        """Call transport once at most, after both durable admission decisions."""
        attempt_id, approval_id, request_id = (
            context.attempt_id,
            context.approval_id,
            context.request_id,
        )
        loop = asyncio.get_running_loop()
        caller = asyncio.current_task()
        assert caller is not None
        entry_cancellation_requests = caller.cancelling()
        started = loop.time()
        started_ms = self._ledger.clock_ms()
        reserved = began = sent = False
        phase = asyncio.timeout_at(
            started + self._ledger.policy.max_duration_ms / 1_000
        )
        try:
            credential = self._config.for_transport()
            disclosure, price = prepare()
            self._validate_bounds(disclosure)
            async with phase:
                deadline_ms = await asyncio.to_thread(
                    self._ledger.deadline, approval_id, request_id
                )
                deadline = min(
                    started + (deadline_ms - started_ms) / 1_000,
                    loop.time() + (deadline_ms - self._ledger.clock_ms()) / 1_000,
                    started + self._ledger.policy.max_duration_ms / 1_000,
                )
                phase.reschedule(deadline)
                if loop.time() >= deadline:
                    raise TimeoutError

                await asyncio.to_thread(
                    self._ledger.reserve,
                    attempt_id,
                    approval_id,
                    request_id,
                    self._config.identity,
                    disclosure,
                    price,
                )
                reserved = True
                await asyncio.to_thread(self._ledger.begin_submission, attempt_id)
                began = True
                if loop.time() >= deadline or self._ledger.clock_ms() >= deadline_ms:
                    raise TimeoutError
                if caller.cancelling() > entry_cancellation_requests:
                    raise asyncio.CancelledError

                sent = True
                permit = DispatchPermit(
                    context, disclosure, deadline, self._config.identity
                )
                token = _active_dispatch.set(_ActiveDispatch(permit, caller))
                try:
                    report = Report.model_validate(await invoke(credential, permit))
                finally:
                    _active_dispatch.reset(token)
        except asyncio.CancelledError:
            if sent:
                await self._settle(
                    attempt_id, Report(kind=ReportKind.UNKNOWN), Code.CANCELLED
                )
            elif reserved and began:
                await self._abandon(attempt_id, Code.CANCELLED)
            # A cancelled to_thread await does not stop the worker. If admission
            # or eligibility might still commit, leave any resulting hold intact.
            raise
        except (Denied, TimeoutError) as error:
            code = error.code if isinstance(error, Denied) else Code.DEADLINE
            if sent:
                return await self._settle(
                    attempt_id, Report(kind=ReportKind.UNKNOWN), code
                )
            if reserved and (
                began or isinstance(error, Denied) and code != Code.DUPLICATE
            ):
                return await self._abandon(attempt_id, code)
            return Outcome(attempt_id=attempt_id, code=code)
        except Exception:
            # Transport exceptions do not attest that the request was unsent.
            if sent:
                return await self._settle(
                    attempt_id, Report(kind=ReportKind.UNKNOWN), Code.TRANSPORT
                )
            return Outcome(attempt_id=attempt_id, code=Code.STORAGE)

        outcome = await self._settle(attempt_id, report)
        if caller.cancelling() > entry_cancellation_requests:
            # Preserve caller cancellation even if a transport suppressed it.
            raise asyncio.CancelledError
        if phase.expired() or loop.time() >= deadline:
            return Outcome(
                attempt_id=attempt_id, code=Code.DEADLINE, state=outcome.state
            )
        return outcome

    async def _abandon(self, attempt_id: UUID, reason: Code) -> Outcome:
        return await self._write_outcome(
            attempt_id,
            reason,
            lambda: self._ledger.abandon_before_send(attempt_id, reason),
        )

    async def _settle(
        self, attempt_id: UUID, report: Report, unknown_code: Code = Code.UNKNOWN
    ) -> Outcome:
        code = (
            unknown_code
            if report.kind == ReportKind.UNKNOWN
            else Code(report.kind.value)
        )
        return await self._write_outcome(
            attempt_id,
            code,
            lambda: self._ledger.settle(attempt_id, report, unknown_code=unknown_code),
        )

    @staticmethod
    async def _write_outcome(
        attempt_id: UUID, code: Code, write: Callable[[], AttemptState]
    ) -> Outcome:
        async def persist() -> Outcome:
            try:
                return Outcome(
                    attempt_id=attempt_id,
                    state=await asyncio.to_thread(write),
                    code=code,
                )
            except Denied as failure:
                return Outcome(attempt_id=attempt_id, code=failure.code)

        # Schedule the accounting write before yielding. Caller cancellation
        # cannot cancel the worker; an uncommitted settlement still leaves the hold.
        write_task = asyncio.create_task(persist())
        try:
            return await asyncio.shield(write_task)
        except asyncio.CancelledError:
            await asyncio.shield(write_task)
            raise
