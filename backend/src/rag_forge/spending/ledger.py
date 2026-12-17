"""Transactional financial admission and reconciliation over the local SQLite store."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Literal
from uuid import UUID, uuid4

from rag_forge.persistence.sqlite import SQLiteStore
from rag_forge.spending.models import (
    ApprovalDisclosure,
    ApprovalTerms,
    AttemptRecord,
    AttemptState,
    Code,
    Denied,
    Disclosure,
    FinancialSummary,
    Policy,
    Price,
    Report,
    ReportKind,
    Usage,
    fingerprint,
)

_HELD = (AttemptState.RESERVED, AttemptState.IN_FLIGHT, AttemptState.UNKNOWN)


class Ledger:
    def __init__(
        self, store: SQLiteStore, policy: Policy, clock_ms: Callable[[], int]
    ) -> None:
        self._store = store
        self.policy = Policy.model_validate(policy)
        self.clock_ms = clock_ms

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        try:
            with self._store.connect() as db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN IMMEDIATE")
                yield db
                db.execute("COMMIT")
        except (sqlite3.Error, ValueError):
            raise Denied(Code.STORAGE) from None

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        try:
            with self._store.connect() as db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN")
                yield db
        except (sqlite3.Error, ValueError):
            raise Denied(Code.STORAGE) from None

    def validate_grant_terms(self, terms: ApprovalTerms, now: int) -> None:
        if not now < terms.deadline_ms <= terms.expires_ms:
            raise Denied(Code.DEADLINE)
        if (
            terms.deadline_ms - now > self.policy.max_duration_ms
            or terms.expires_ms - now > self.policy.max_duration_ms
            or terms.max_attempts > self.policy.max_attempts
            or terms.max_retries > self.policy.max_retries
            or not 0 < terms.maximum_estimate <= self.policy.ceiling
        ):
            raise Denied(Code.LIMIT)

    def grant(self, disclosure: ApprovalDisclosure, acknowledged: str) -> UUID:
        approval_id = uuid4()
        terms = disclosure.terms
        digest = fingerprint(disclosure)
        if acknowledged != digest:
            raise Denied(Code.APPROVAL)
        with self._write() as db:
            now = self.clock_ms()
            self.validate_grant_terms(terms, now)
            db.execute(
                "INSERT INTO spending_policy VALUES (1, ?) ON CONFLICT DO NOTHING",
                (self.policy.model_dump_json(),),
            )
            self._require_policy(db)
            if not db.execute(
                """INSERT INTO paid_approvals
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'active')
                   ON CONFLICT(request_id) DO NOTHING""",
                (
                    str(approval_id),
                    str(terms.request_id),
                    digest,
                    disclosure.model_dump_json(),
                    now,
                    terms.expires_ms,
                    terms.deadline_ms,
                ),
            ).rowcount:
                raise Denied(Code.DUPLICATE_APPROVAL)
        return approval_id

    def close_approval(
        self, approval_id: UUID, status: Literal["cancelled", "revoked", "completed"]
    ) -> None:
        if status not in ("cancelled", "revoked", "completed"):
            raise Denied(Code.APPROVAL)
        with self._write() as db:
            self._require_policy(db)
            if not db.execute(
                "UPDATE paid_approvals SET status = ? WHERE id = ? AND status = 'active'",
                (status, str(approval_id)),
            ).rowcount:
                raise Denied(Code.APPROVAL)

    def _require_policy(self, db: sqlite3.Connection) -> None:
        stored = db.execute(
            "SELECT policy_json FROM spending_policy WHERE singleton = 1"
        ).fetchone()
        # A process with different limits must not silently spend from the same ledger.
        if stored is None or Policy.model_validate_json(stored[0]) != self.policy:
            raise Denied(Code.STORAGE)

    @staticmethod
    def _approval(db: sqlite3.Connection, approval_id: UUID) -> sqlite3.Row:
        row = db.execute(
            "SELECT * FROM paid_approvals WHERE id = ?", (str(approval_id),)
        ).fetchone()
        if row is None:
            raise Denied(Code.APPROVAL)
        return row

    def _active_approval(
        self, db: sqlite3.Connection, approval_id: UUID, now: int
    ) -> sqlite3.Row:
        approval = self._approval(db, approval_id)
        if (
            approval["status"] != "active"
            or not approval["issued_ms"] <= now < approval["expires_ms"]
        ):
            raise Denied(Code.APPROVAL)
        if now >= approval["deadline_ms"]:
            raise Denied(Code.DEADLINE)
        return approval

    @staticmethod
    def _attempt(db: sqlite3.Connection, attempt_id: UUID) -> sqlite3.Row:
        row = db.execute(
            "SELECT * FROM paid_attempts WHERE id = ?", (str(attempt_id),)
        ).fetchone()
        if row is None:
            raise Denied(Code.CONFLICT)
        return row

    @staticmethod
    def _financial_summary(
        db: sqlite3.Connection, ceiling: int, approval_id: UUID | None = None
    ) -> FinancialSummary:
        rows = db.execute(
            """SELECT state, reservation, estimated_cost, input_used, output_used
               FROM paid_attempts WHERE (? IS NULL OR approval_id = ?)""",
            (None, None)
            if approval_id is None
            else (str(approval_id), str(approval_id)),
        )
        settled = holds = unresolved = unknown = input_tokens = output_tokens = 0
        # Python integers keep the aggregate exact even after an overrun.
        for state, reservation, cost, input_used, output_used in rows:
            if state in _HELD:
                holds += reservation
                unresolved += 1
                unknown += state in (AttemptState.IN_FLIGHT, AttemptState.UNKNOWN)
            elif state == AttemptState.SETTLED:
                settled += cost
                input_tokens += input_used
                output_tokens += output_used
        remaining = ceiling - settled - holds
        return FinancialSummary(
            ceiling=ceiling,
            settled_estimate=settled,
            outstanding_holds=holds,
            headroom=max(0, remaining),
            exhausted=remaining <= 0,
            overrun=remaining < 0,
            known_input_tokens=input_tokens,
            known_output_tokens=output_tokens,
            unresolved_count=unresolved,
            unknown_usage_count=unknown,
        )

    def summary(self, approval_id: UUID | None = None) -> FinancialSummary:
        # No policy row is needed to inspect a brand-new empty ledger.
        with self._read() as db:
            stored = db.execute(
                "SELECT policy_json FROM spending_policy WHERE singleton = 1"
            ).fetchone()
            ceiling = (
                self.policy.ceiling
                if stored is None
                else Policy.model_validate_json(stored[0]).ceiling
            )
            if approval_id is not None:
                approval = self._approval(db, approval_id)
                ceiling = ApprovalDisclosure.model_validate_json(
                    approval["manifest_json"]
                ).terms.maximum_estimate
            return self._financial_summary(db, ceiling, approval_id)

    def deadline(self, approval_id: UUID, request_id: UUID) -> int:
        """Read the frozen approval deadline before starting the reservation worker."""
        with self._read() as db:
            approval = self._active_approval(db, approval_id, self.clock_ms())
            if approval["request_id"] != str(request_id):
                raise Denied(Code.SCOPE)
            return int(approval["deadline_ms"])

    def reserve(
        self,
        attempt_id: UUID,
        approval_id: UUID,
        request_id: UUID,
        credential_configuration_id: UUID,
        disclosure: Disclosure,
        price: Price,
    ) -> None:
        with self._write() as db:
            now = self.clock_ms()
            approval = self._active_approval(db, approval_id, now)
            self._require_policy(db)
            manifest = ApprovalDisclosure.model_validate_json(approval["manifest_json"])
            if fingerprint(manifest) != approval["disclosure_digest"]:
                raise Denied(Code.STORAGE)
            if (
                request_id != manifest.terms.request_id
                or str(request_id) != approval["request_id"]
                or credential_configuration_id != manifest.credential_configuration_id
                or disclosure not in manifest.operations
                or fingerprint(price) != disclosure.price_fingerprint
            ):
                raise Denied(Code.SCOPE)
            try:
                estimate = price.estimate(disclosure.max_usage, disclosure.batch_size)
            except ValueError:
                raise Denied(Code.PRICING) from None
            if estimate <= 0 or estimate != disclosure.maximum_estimate:
                raise Denied(Code.PRICING)
            if db.execute(
                "SELECT 1 FROM paid_attempts WHERE id = ?", (str(attempt_id),)
            ).fetchone():
                raise Denied(Code.DUPLICATE)

            operation_digest = fingerprint(disclosure)
            prior = db.execute(
                """SELECT operation_digest, state, code, input_bound, output_bound, input_used, output_used
                   FROM paid_attempts WHERE approval_id = ?""",
                (str(approval_id),),
            ).fetchall()
            self._require_attempt_limits(disclosure, operation_digest, prior, manifest)
            active = db.execute(
                "SELECT COUNT(*) FROM paid_attempts WHERE state IN ('reserved', 'in_flight')"
            ).fetchone()[0]
            if active >= self.policy.max_concurrent:
                raise Denied(Code.CONCURRENCY)

            for limit, scope in (
                (self.policy.ceiling, None),
                (manifest.terms.maximum_estimate, approval_id),
            ):
                summary = self._financial_summary(db, limit, scope)
                if summary.exhausted or estimate > summary.headroom:
                    raise Denied(Code.BUDGET)
            self._active_approval(db, approval_id, self.clock_ms())
            db.execute(
                """INSERT INTO paid_attempts
                   (id, approval_id, operation_digest, price_json, batch_size, input_bound,
                    output_bound, reservation, reserved_ms, updated_ms, state)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved')""",
                (
                    str(attempt_id),
                    str(approval_id),
                    operation_digest,
                    price.model_dump_json(),
                    disclosure.batch_size,
                    disclosure.max_usage.input_tokens,
                    disclosure.max_usage.output_tokens,
                    estimate,
                    now,
                    now,
                ),
            )

    @staticmethod
    def _require_attempt_limits(
        disclosure: Disclosure,
        digest: str,
        prior: list[sqlite3.Row],
        manifest: ApprovalDisclosure,
    ) -> None:
        terms = manifest.terms
        same = [row for row in prior if row["operation_digest"] == digest]
        if len(prior) >= terms.max_attempts or len(same) > terms.max_retries:
            raise Denied(Code.LIMIT)
        if any(
            row["state"] not in (AttemptState.UNSENT, AttemptState.SETTLED)
            or row["code"] == Code.SUCCESS
            for row in same
        ):
            # In particular, unknown submission never authorizes retry of the same work.
            raise Denied(Code.CONFLICT)
        input_used = sum(
            max(row["input_bound"], row["input_used"] or 0) for row in prior
        )
        output_used = sum(
            max(row["output_bound"], row["output_used"] or 0) for row in prior
        )
        if (
            input_used + disclosure.max_usage.input_tokens
            > terms.max_usage.input_tokens
            or output_used + disclosure.max_usage.output_tokens
            > terms.max_usage.output_tokens
        ):
            raise Denied(Code.LIMIT)

    def begin_submission(self, attempt_id: UUID) -> None:
        """Commit local send eligibility; later revocation is not a transport recall."""
        with self._write() as db:
            now = self.clock_ms()
            self._require_policy(db)
            row = self._attempt(db, attempt_id)
            if row["state"] != AttemptState.RESERVED:
                raise Denied(Code.DUPLICATE)
            approval_id = UUID(row["approval_id"])
            approval = self._active_approval(db, approval_id, now)
            terms = ApprovalDisclosure.model_validate_json(
                approval["manifest_json"]
            ).terms
            if (
                self._financial_summary(db, self.policy.ceiling).overrun
                or self._financial_summary(
                    db, terms.maximum_estimate, approval_id
                ).overrun
            ):
                raise Denied(Code.BUDGET)
            self._active_approval(db, approval_id, self.clock_ms())
            db.execute(
                """UPDATE paid_attempts SET state = 'in_flight', submitted_ms = ?, updated_ms = ?
                   WHERE id = ?""",
                (now, now, str(attempt_id)),
            )

    def abandon_before_send(self, attempt_id: UUID, reason: Code) -> AttemptState:
        """Internal only: the owning executor can establish that it has not invoked transport."""
        with self._write() as db:
            row = self._attempt(db, attempt_id)
            if row["state"] not in (AttemptState.RESERVED, AttemptState.IN_FLIGHT):
                raise Denied(Code.CONFLICT)
            self._record(db, attempt_id, AttemptState.UNSENT, reason)
        return AttemptState.UNSENT

    def settle(
        self, attempt_id: UUID, report: Report, *, unknown_code: Code = Code.UNKNOWN
    ) -> AttemptState:
        """Accept only trusted normalized reports, never client-supplied attestations."""
        report = Report.model_validate(report)
        with self._write() as db:
            row = self._attempt(db, attempt_id)
            state = AttemptState(row["state"])
            code = (
                Code(report.kind.value)
                if report.kind != ReportKind.UNKNOWN
                else unknown_code
            )
            if state in (AttemptState.SETTLED, AttemptState.UNSENT):
                if report.usage is not None and (
                    row["code"],
                    row["input_used"],
                    row["output_used"],
                ) == (code, report.usage.input_tokens, report.usage.output_tokens):
                    return state
                if code == row["code"] == Code.UNSENT:
                    return state
                raise Denied(Code.CONFLICT)
            if state == AttemptState.RESERVED:
                raise Denied(Code.CONFLICT)
            if report.kind == ReportKind.UNKNOWN:
                if state == AttemptState.IN_FLIGHT:
                    self._record(db, attempt_id, AttemptState.UNKNOWN, code)
                return AttemptState.UNKNOWN
            if report.kind == ReportKind.UNSENT:
                self._record(db, attempt_id, AttemptState.UNSENT, code)
                return AttemptState.UNSENT
            assert report.usage is not None
            price = Price.model_validate_json(row["price_json"])
            estimate = price.estimate(report.usage, row["batch_size"])
            self._record(
                db, attempt_id, AttemptState.SETTLED, code, report.usage, estimate
            )
            return AttemptState.SETTLED

    def _record(
        self,
        db: sqlite3.Connection,
        attempt_id: UUID,
        state: AttemptState,
        code: Code,
        usage: Usage | None = None,
        estimate: int | None = None,
    ) -> None:
        db.execute(
            """UPDATE paid_attempts SET state = ?, code = ?, updated_ms = ?, input_used = ?,
               output_used = ?, estimated_cost = ? WHERE id = ?""",
            (
                state,
                code,
                self.clock_ms(),
                None if usage is None else usage.input_tokens,
                None if usage is None else usage.output_tokens,
                estimate,
                str(attempt_id),
            ),
        )

    def inspect(self, attempt_id: UUID) -> AttemptRecord:
        with self._read() as db:
            row = self._attempt(db, attempt_id)
            approval = self._approval(db, UUID(row["approval_id"]))
            price = Price.model_validate_json(row["price_json"])
        state = AttemptState(row["state"])
        return AttemptRecord(
            attempt_id=attempt_id,
            approval_id=UUID(row["approval_id"]),
            request_id=UUID(approval["request_id"]),
            provider=price.provider,
            model=price.model,
            operation=price.operation,
            price_version=price.version,
            state=state,
            code=None if row["code"] is None else Code(row["code"]),
            reserved_ms=row["reserved_ms"],
            submitted_ms=row["submitted_ms"],
            updated_ms=row["updated_ms"],
            usage=None
            if state != AttemptState.SETTLED
            else Usage(
                input_tokens=row["input_used"],
                output_tokens=row["output_used"],
            ),
            settled_estimate=row["estimated_cost"],
            hold=row["reservation"] if state in _HELD else 0,
        )
