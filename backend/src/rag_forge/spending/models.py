"""Canonical synthetic workload, approval, pricing, and accounting contracts."""

import hashlib
import json
from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

# USD nanodollars; SQLite stores individual amounts as signed 64-bit integers.
MAX_MONEY = 10**15
MAX_TOKENS = 10**6
Money = Annotated[int, Field(ge=0, le=MAX_MONEY)]
Tokens = Annotated[int, Field(ge=0, le=MAX_TOKENS)]
SafeID = Annotated[
    str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,95}\z")
]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}\z")]
EpochMs = Annotated[int, Field(gt=0, le=253_402_300_799_999)]


class Contract(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


def fingerprint(model: Contract) -> str:
    data = json.dumps(
        model.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(data.encode("ascii")).hexdigest()


class Operation(StrEnum):
    DOCUMENT_EMBEDDING = "document_embedding"
    QUERY_EMBEDDING = "query_embedding"
    GENERATION = "generation"


class Price(Contract):
    version: SafeID
    provider: SafeID
    model: SafeID
    operation: Operation
    currency: Literal["USD"] = "USD"
    tokens_per_unit: Annotated[int, Field(gt=0, le=MAX_TOKENS)] = 1_000_000
    input_rate: Money
    output_rate: Money = 0
    attempt_fee: Money = 0
    item_fee: Money = 0
    source: SafeID
    effective_on: date
    assumptions: Literal[
        "synthetic_fixture",
        "openai_standard_uncached_text",
        "openai_standard_text_ceiling",
        "openai_live_global_standard_text_ceiling",
        "openai_live_global_standard_embedding",
    ] = "synthetic_fixture"

    @model_validator(mode="after")
    def validate_rates(self) -> Self:
        if self.operation != Operation.GENERATION and self.output_rate != 0:
            raise ValueError("Embedding pricing must not define output-token charges")
        if not any(
            (self.input_rate, self.output_rate, self.attempt_fee, self.item_fee)
        ):
            raise ValueError("Pricing requires a positive rate or fee")
        # Even a valid report above the original reservation must be settleable.
        self.estimate(Usage(input_tokens=MAX_TOKENS, output_tokens=MAX_TOKENS), 128)
        return self

    def estimate(self, usage: "Usage", batch_size: int) -> int:
        numerator = (
            usage.input_tokens * self.input_rate
            + usage.output_tokens * self.output_rate
        )
        token_cost = (numerator + self.tokens_per_unit - 1) // self.tokens_per_unit
        estimate = token_cost + self.attempt_fee + batch_size * self.item_fee
        if estimate > MAX_MONEY:
            raise ValueError("Price estimate outside accounting range")
        return estimate


class Usage(Contract):
    input_tokens: Tokens
    output_tokens: Tokens


class Policy(Contract):
    ceiling: Money = 0
    max_input_tokens: Tokens = 16_384
    max_output_tokens: Tokens = 2_048
    max_batch_size: Annotated[int, Field(ge=1, le=128)] = 16
    max_attempts: Annotated[int, Field(ge=1, le=128)] = 8
    max_retries: Annotated[int, Field(ge=0, le=127)] = 1
    max_concurrent: Annotated[int, Field(ge=1, le=32)] = 2
    max_duration_ms: Annotated[int, Field(ge=1, le=300_000)] = 30_000


class ScopeRef(Contract):
    base_id: SafeID
    revision_id: UUID


class Workload(Contract):
    """Fixture-only request; no real tokenizer, SDK request, or provider options."""

    provider: SafeID
    model: SafeID
    operation: Operation
    scope: Annotated[tuple[ScopeRef, ...], Field(max_length=128)] = ()
    inputs: Annotated[
        tuple[str, ...], Field(min_length=1, max_length=128, exclude=True, repr=False)
    ]
    output_limit: Tokens = 0

    @model_validator(mode="after")
    def validate_shape(self) -> Self:
        scope_keys = [(ref.base_id, ref.revision_id) for ref in self.scope]
        if scope_keys != sorted(set(scope_keys)):
            raise ValueError("Scope must contain distinct, canonically ordered pairs")
        if self.operation != Operation.DOCUMENT_EMBEDDING and len(self.inputs) != 1:
            raise ValueError("Query embeddings and generation expect one payload")
        if bool(self.output_limit) != (self.operation == Operation.GENERATION):
            raise ValueError("Only generation requires an output token limit")
        return self


class Disclosure(Contract):
    provider: SafeID
    model: SafeID
    operation: Operation
    data_categories: tuple[str, ...]
    processing: Literal["local_storage_external_processing"] = (
        "local_storage_external_processing"
    )
    payload_fingerprint: Digest
    scope_fingerprint: Digest
    scope_count: int
    max_usage: Usage
    batch_size: int
    price_version: SafeID
    price_fingerprint: Digest
    maximum_estimate: Annotated[int, Field(gt=0, le=MAX_MONEY)]
    currency: Literal["USD"] = "USD"


class ApprovalTerms(Contract):
    request_id: UUID
    max_usage: Usage
    max_attempts: Annotated[int, Field(ge=1, le=128)]
    max_retries: Annotated[int, Field(ge=0, le=127)] = 0
    maximum_estimate: Money
    expires_ms: EpochMs
    deadline_ms: EpochMs


class ApprovalDisclosure(Contract):
    credential_configuration_id: UUID
    terms: ApprovalTerms
    operations: Annotated[tuple[Disclosure, ...], Field(min_length=1, max_length=128)]


class ReportKind(StrEnum):
    SUCCESS = "success"
    BILLED_FAILURE = "billed_failure"
    UNSENT = "unsent_or_zero_charge"
    UNKNOWN = "unknown"


class Report(Contract):
    kind: ReportKind
    usage: Usage | None = None

    @model_validator(mode="after")
    def validate_usage(self) -> Self:
        if (self.usage is not None) != (
            self.kind in (ReportKind.SUCCESS, ReportKind.BILLED_FAILURE)
        ):
            raise ValueError("Usage must match the settlement classification")
        return self


class AttemptState(StrEnum):
    RESERVED = "reserved"
    IN_FLIGHT = "in_flight"
    SETTLED = "settled"
    UNSENT = "unsent"
    UNKNOWN = "unknown"


class Code(StrEnum):
    DISABLED = "paid_mode_disabled"
    APPROVAL = "approval_denied"
    DUPLICATE_APPROVAL = "duplicate_request_approval"
    SCOPE = "scope_denied"
    LIMIT = "limit_exceeded"
    PRICING = "pricing_unavailable"
    BUDGET = "budget_exhausted"
    CONCURRENCY = "concurrency_limit"
    DUPLICATE = "duplicate_attempt"
    STORAGE = "accounting_unavailable"
    DEADLINE = "deadline_exceeded"
    CONFLICT = "settlement_conflict"
    CANCELLED = "cancelled"
    TRANSPORT = "transport_failed"
    SUCCESS = "success"
    BILLED_FAILURE = "billed_failure"
    UNSENT = "unsent_or_zero_charge"
    UNKNOWN = "usage_unknown"


class Denied(RuntimeError):
    def __init__(self, code: Code) -> None:
        self.code = code
        super().__init__(code.value)


class Outcome(Contract):
    attempt_id: UUID
    code: Code
    state: AttemptState | None = None


class FinancialSummary(Contract):
    ceiling: int
    settled_estimate: int
    outstanding_holds: int
    headroom: int
    exhausted: bool
    overrun: bool
    known_input_tokens: int
    known_output_tokens: int
    unresolved_count: int
    unknown_usage_count: int


class AttemptRecord(Contract):
    attempt_id: UUID
    approval_id: UUID
    request_id: UUID
    provider: SafeID
    model: SafeID
    operation: Operation
    price_version: SafeID
    state: AttemptState
    code: Code | None
    reserved_ms: int
    submitted_ms: int | None
    updated_ms: int
    usage: Usage | None
    settled_estimate: int | None
    hold: int
