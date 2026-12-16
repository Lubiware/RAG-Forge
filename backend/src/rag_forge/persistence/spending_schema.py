"""Task 2.3 migration, appended after the immutable fixture migrations."""

SPENDING_MIGRATION = (
    """CREATE TABLE spending_policy (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        policy_json TEXT NOT NULL
    )""",
    """CREATE TABLE paid_approvals (
        id TEXT PRIMARY KEY NOT NULL,
        request_id TEXT NOT NULL UNIQUE,
        disclosure_digest TEXT NOT NULL CHECK (length(disclosure_digest) = 64),
        manifest_json TEXT NOT NULL,
        issued_ms INTEGER NOT NULL,
        expires_ms INTEGER NOT NULL CHECK (expires_ms > issued_ms),
        deadline_ms INTEGER NOT NULL CHECK (deadline_ms > issued_ms AND deadline_ms <= expires_ms),
        status TEXT NOT NULL CHECK (status IN ('active', 'cancelled', 'revoked', 'completed'))
    )""",
    """CREATE TABLE paid_attempts (
        id TEXT PRIMARY KEY NOT NULL,
        approval_id TEXT NOT NULL REFERENCES paid_approvals(id),
        operation_digest TEXT NOT NULL CHECK (length(operation_digest) = 64),
        price_json TEXT NOT NULL,
        batch_size INTEGER NOT NULL CHECK (batch_size BETWEEN 1 AND 128),
        input_bound INTEGER NOT NULL CHECK (input_bound > 0),
        output_bound INTEGER NOT NULL CHECK (output_bound >= 0),
        reservation INTEGER NOT NULL CHECK (reservation > 0),
        reserved_ms INTEGER NOT NULL,
        submitted_ms INTEGER,
        updated_ms INTEGER NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('reserved', 'in_flight', 'settled', 'unsent', 'unknown')),
        code TEXT,
        input_used INTEGER CHECK (input_used >= 0),
        output_used INTEGER CHECK (output_used >= 0),
        estimated_cost INTEGER CHECK (estimated_cost >= 0),
        CHECK (state NOT IN ('in_flight', 'settled', 'unknown') OR submitted_ms IS NOT NULL),
        CHECK (
            (state = 'settled' AND input_used IS NOT NULL AND output_used IS NOT NULL
                AND estimated_cost IS NOT NULL AND code IN ('success', 'billed_failure'))
            OR (state != 'settled' AND input_used IS NULL AND output_used IS NULL
                AND estimated_cost IS NULL)
        ),
        CHECK (state != 'reserved' OR submitted_ms IS NULL),
        CHECK ((state IN ('reserved', 'in_flight')) = (code IS NULL))
    )""",
    "CREATE INDEX paid_attempts_by_approval ON paid_attempts (approval_id, operation_digest)",
)
