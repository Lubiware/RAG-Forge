# RAG Forge — Implementation Roadmap

**Status:** Phases 0 and 1 are complete, with Tasks 1.1–1.4 verified. Tasks 2.1–2.2 are verified, completing the first end-to-end deterministic RAG MVP. Tasks 2.3 and 2.4 are verified. Phase 2 remains open; Task 2.5 and later tasks remain pending. [Requirements](REQUIREMENTS.md) govern scope; [architecture](ARCHITECTURE.md), [test strategy](TEST_STRATEGY.md) and [security](SECURITY.md) govern design, verification and gates. Preserve the domain-agnostic positioning in the [README](../README.md) and follow [repository instructions](../AGENTS.md).

## 1. Implementation principles

- Deliver small, working vertical slices with concurrent tests. Start with deterministic substitutes, introduce paid adapters only behind controls, and do not scaffold packages, endpoints or entities before a task needs them.
- Use stable task and requirement IDs. Review consequential choices with the developer: dependency compatibility, permissions and deletion behavior, cost admission, judge calibration, and publication boundaries. Record decisions and trade-offs rather than silently changing approved scope.
- Prefer brief, meaningful Git commits after verification and review. Commit suggestions below are for the developer or a separately authorized action; neither a task nor verification grants permission to commit or push.
- Report what was implemented and what passed, failed, was skipped, blocked, or not run. Never turn fixture results into model-quality claims.

## 2. Release milestones

| Milestone | Entry and exit |
| --- | --- |
| First working MVP — deterministic milestone complete | Task 2.2 verified the end-to-end fixture ingestion, scoped Qdrant retrieval, LangChain/FastAPI query, scripted answer with SQLite-backed citations, and abstention. Separately verify the provider/security path (2.3–2.4) and perform the authorized smoke (2.5) if approved; lack of approval does not invalidate the deterministic MVP but leaves live behavior unverified. No full frontend, dashboard or experiment framework is required. |
| Complete Core | Verify every Core row in §6, including the baseline graph, hybrid retrieval, knowledge management and approved corpus, evaluation/dashboard, observability, local delivery and isolated static replay (8.3). A documented, authorized comparison can supply genuine benchmark replay assets without an interactive experiment framework. |
| Final portfolio release | Verify Core and all Advanced requirements, including corrective retrieval, reranking, rewrite, grounding and regeneration, evaluation trend/regression analysis, interactive comparisons and meaningful authorized real evidence. Verify the published replay and the final security gate (8.4). Optional connectors, LangSmith, Ollama/local embeddings and OCR are not required. |

## 3. Implementation phases and tasks

Phase numbers organize the work, not a rigid serial schedule. Do foundational metering, approval, diagnostics and redaction in Phase 2, before real requests, and expand their UX in Phase 6. Baseline LangGraph and hybrid retrieval in Phase 4 are Core, not dependent on Advanced correction. Begin Phase 8 local delivery and Core replay work once their listed prerequisites are verified; interactive experimentation and Advanced trends are not prerequisites for Core. Independent tasks can be reviewed separately; a task that consumes paid execution or public publication still needs its explicit gate. Phase 3 uses fixtures until actual uploads are cleared.

Task effort labels describe recommended Codex reasoning, not elapsed time. Expense refers to application API usage; paid access is never implied by a phase or task. Verification commands are prospective and depend on tools selected/configured by the corresponding implementation task.

### Phase 0 — Project foundation

Foundation artifacts reviewed for positioning, scope, architecture, verification, and security alignment; this is not application acceptance:

- 0.1 Project foundation: [README](../README.md), [AGENTS](../AGENTS.md), and [ignore policy](../.gitignore).
- 0.2 [Product and system requirements](REQUIREMENTS.md).
- 0.3 [System architecture](ARCHITECTURE.md).
- 0.4 [Testing and AI evaluation strategy](TEST_STRATEGY.md).
- 0.5 [Security, privacy and cost control](SECURITY.md).
- 0.6 Implementation roadmap (this document).

#### 0.7 Review and establish the foundation baseline

- [x] **Verified. Objective and scope:** Review foundation consistency and repository hygiene, and record the developer's early license selection. The developer selected MIT for original RAG Forge material; third-party corpus content retains its own terms and attribution.
- **Prerequisites:** 0.1, 0.2, 0.3, 0.4, 0.5, 0.6. **Requirements:** NFR-MAINT-001, NFR-TEST-001.
- **Acceptance:** The developer reviews the foundation, records the license decision, and establishes the initial Git baseline. The baseline commit need not contain its own hash; use Git history or a subsequent progress update.
- **Verification:** Phase 0.7 reviewed scope and security gates, local links, requirement and task IDs, whitespace, ignore rules and candidate files for secret patterns. The developer confirmed approval and push of the foundation; local Git shows baseline commit `778cfc8`.
- **Reasoning / API expense:** Medium / none.
- **Learning objective:** Review a traceable planning baseline. **Suggested commit:** `docs: establish RAG Forge foundation`.

### Phase 1 — Backend scaffolding

#### 1.1 Initialize the backend toolchain

- [x] **Verified. Objective and scope:** Set up a minimal Python 3.12 package with uv, Ruff, Pytest and a versionable lockfile. Review compatibility; add dependencies only when the current slice needs them.
- **Prerequisites:** 0.7. **Requirements:** NFR-MAINT-001, NFR-DEPLOY-001.
- **Acceptance:** A fresh locked environment resolves and runs lint and a basic test; no speculative packages are scaffolded.
- **Verification:** Developer review and independent verification confirmed Python 3.12.12 and the correct package filename, [`__init__.py`](../backend/src/rag_forge/__init__.py). The developer reviewed and approved [`pyproject.toml`](../backend/pyproject.toml) and [`test_package.py`](../backend/tests/test_package.py). Initial verification also confirmed the installed package import and that Git ignores the environment and caches. No application AI API expenditure was reported.
  - `uv --offline lock --check` — passed.
  - `uv --offline sync --locked` — passed.
  - `uv --offline run --locked ruff check .` — passed.
  - `uv --offline run --locked ruff format --check .` — passed.
  - `uv --offline run --locked pytest -v` — 1 of 1 tests passed in 0.01 seconds.
- **Reasoning / API expense:** Medium / none.
- **Learning objective:** Build a reproducible Python toolchain. **Suggested commit:** `build: initialize locked Python backend`.

#### 1.2 Add the local API and settings

- [x] **Verified. Objective and scope:** Expose FastAPI health and readiness with typed Pydantic settings, loopback launch, and explicit Host and Origin allowlists. No environment file or runtime storage is needed. Request binding remains required when sensitive mutations are introduced.
- **Prerequisites:** 1.1. **Requirements:** NFR-DEPLOY-001, NFR-SEC-001, NFR-MAINT-001.
- **Acceptance:** Health, readiness and invalid configuration have predictable responses; no keys appear in settings output and probes make no paid calls. Disallowed hosts and origins are rejected; sensitive mutations also require valid request binding, not CORS alone.
- **Codex verification:** Python 3.12.12; offline uv lock check and locked sync passed; Ruff lint and format checks passed. Pytest measured 14 of 14 passing in 0.55 seconds, including Host/Origin rejection, sanitized and bounded readiness failures, and no outbound network attempts from the probes. Uvicorn on `127.0.0.1:8000` returned HTTP 200 for `/health`, `/ready`, and `/openapi.json` and shut down after testing.
- **Developer verification:** Independently confirmed the automated checks, local Uvicorn execution, Swagger UI, and the health and readiness endpoints. All five implementation and configuration files passed source review.
- **Reported application AI API expenditure:** $0. No first-call, upload, or public-release gate is marked satisfied.
- **Follow-up:** In 1.3, verify a shared readiness deadline across multiple checks and cancellation cleanup. In 1.4, broaden network isolation. In 3.1, add configurable trusted frontend origins. Implement and verify request binding before sensitive operations. As settings and diagnostics expand, verify that logging and serialization sanitize sensitive settings and exception details.
- **Reasoning / API expense:** Medium / none.
- **Learning objective:** Separate liveness, readiness and configuration. **Suggested commit:** `feat: add local API health and settings`.

#### 1.3 Establish local persistence and Qdrant

- [x] **Verified. Objective and scope:** Set up Qdrant-only Compose with local binding and persistent storage, plus minimal SQLite schema migrations and lifespan-managed dependency readiness.
- **Prerequisites:** 1.2. **Requirements:** NFR-DEPLOY-001, NFR-REL-001, NFR-MAINT-001.
- **Acceptance:** Qdrant can be reached locally without public exposure; temporary SQLite databases initialize and migrate reproducibly; unavailable dependencies affect readiness safely.
- **Codex automated verification:** Python 3.12.12; offline lock and sync plus Ruff lint and format checks passed. With Qdrant stopped, 36 deterministic tests passed and the integration case was deselected. One opt-in SDK connectivity test passed against real Qdrant 1.20.3 on linux/amd64 using client 1.20.1. SQLite tests verified initialization, migration order, idempotency, rollback, and rejection of newer schemas.
- **Codex local infrastructure verification:** Docker Compose configuration passed validation; only the HTTP port at `127.0.0.1:6333` was published. SQLite initialized and migration version 1 persisted across an API restart. Health stayed HTTP 200 while readiness went HTTP 200 → 503 → 200 as Qdrant stopped and restarted. In a separate check from the automated connectivity test, an isolated collection's metadata survived container restart on the same named volume. The test collection was removed, both services shut down successfully, and the named volume was retained.
- **Developer verification:** All 13 reviewed source, test, configuration, and documentation files passed review. The developer independently confirmed all final verification checklist items.
- **Decisions:** SQLite is authoritative and uses the default rollback journal. A shared readiness deadline bounds HTTP waiting; SQLite's own lock timeout and worker cleanup are independent of request cancellation. Telemetry and SDK discovery are disabled.
- **Reported application AI API expenditure:** $0. No future security gate is marked satisfied.
- **Non-blocking follow-up:**
  - In 1.4, broaden deterministic test network isolation. Monitor shared readiness deadline tests for timing-related flakiness in CI.
  - As SQLite workloads grow, revisit WAL when concurrency justifies it, preserve explicit transaction ownership and immutable applied migrations, and strengthen cancellation and shutdown handling as operations become more complex.
  - Before expanding vector operations, validate Qdrant endpoints defensively at the client boundary and use consistent redirect restrictions in future integration clients. Revisit private networking during full application containerization.
  - During observability development, add sanitized dependency failure logging.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Verify local store boundaries without coupling them. **Suggested commit:** `feat: establish local SQLite and Qdrant persistence`.

#### 1.4 Introduce deterministic providers and CI smoke

- [x] **Verified. Objective and scope:** Add async embedding/generation contracts and explicit fixture substitutes, a test-process network guard, and locked, credential-free backend CI.
- **Prerequisites:** 1.1, 1.2. **Requirements:** FR-RAG-005, NFR-TEST-001, NFR-CI-001.
- **Acceptance:** Substitutes satisfy typed contracts; standard checks pass without AI keys, and a controlled unexpected outbound attempt is denied and surfaced.
- **Source review:** All 10 changed files passed consolidated source review and network policy follow-up review.
- **Local verification:** Python 3.12.12; offline lock check, locked sync, and Ruff lint/format passed. With Qdrant stopped, 48 deterministic tests passed and one integration test was deselected. Child pytest regressions verified network denials during collection and test execution, reporting even when denials are caught, and the restricted Qdrant loopback TCP destination. One real Qdrant integration test passed against the Compose service; the service was stopped afterward and its named volume retained. Workflow YAML and job settings passed local validation.
- **Remote verification:** [GitHub pull request #1](https://github.com/Lubiware/RAG-Forge/pull/1) triggered the first remote [Backend verification workflow run](https://github.com/Lubiware/RAG-Forge/actions/runs/48936271393). All steps passed, including locked dependency installation, Ruff lint, Ruff formatting, and deterministic test execution.
- **Dependencies and reported application AI API expenditure:** No new dependencies; $0.
- **Limitations:** The Python audit guard covers pytest collection and guarded test execution, not earlier pytest/plugin startup, initial conftest imports, native code that bypasses the hook, or arbitrary subprocesses. Only explicit integration tests may connect to their validated Qdrant loopback TCP destination. No future security gate is marked satisfied.
- **Reasoning / API expense:** Medium / none.
- **Learning objective:** Make inference dependencies replaceable and testable. **Suggested commit:** `test: add deterministic providers and CI smoke`.

### Phase 2 — Core RAG engine

#### 2.1 Ingest and index a controlled text fixture

- [x] **Verified. Objective and scope:** Build validated fixture text extraction, bounded overlapping chunks, authoritative SQLite metadata, and a scoped Qdrant projection with injected deterministic embeddings. No upload route or general retrieval pipeline.
- **Prerequisites:** 1.3, 1.4. **Requirements:** FR-KB-002, FR-KB-003, FR-KB-006, FR-RAG-001.
- **Acceptance:** Valid fixture chunks are indexed with stable references; bad input stays unindexed and a second knowledge base remains excluded.
- **Source review:** All 15 changed files passed consolidated source review. Follow-up review confirmed resolution of all three findings: whitespace-only chunks, embedding deadlines, and concurrent duplicate ingestion.
- **Final local verification:** Python 3.12.12; offline lock check, locked sync, and Ruff lint and formatting passed. With Qdrant stopped, 34 focused tests and 89 deterministic tests passed (two integration tests deselected). Tests verified the SQLite v1-to-v2 upgrade, stable identifiers, staged publication and idempotence. Regressions verified that `lf-codepoints-v2` excludes whitespace-only windows from embedding and publication while counting them toward the work cap and preserving offsets; cooperative embedding deadlines sanitize failures and clean up awaits; and an in-flight duplicate does not create or embed another revision. After Compose validation, both real Qdrant integration tests passed, verifying stable point identities, staged exclusion, and knowledge-base isolation before top-K ranking. The temporary collection was removed, the collection inventory was unchanged, and Qdrant was stopped with its named volume retained.
- **Remote verification:** [GitHub PR #2](https://github.com/Lubiware/RAG-Forge/pull/2) passed the [Backend verification workflow](https://github.com/Lubiware/RAG-Forge/actions/runs/49060301254). All steps passed, including locked dependency installation, Ruff lint, Ruff formatting, and deterministic test execution.
- **Dependencies and reported application AI API expenditure:** No new dependencies; $0.
- **Limits:** Migration v2 preserves v1. Chunking policy `lf-codepoints-v2` skips blank windows without changing normalized offsets or existing revisions. SQLite publishes only after Qdrant acknowledges and verifies the staged projection; failed attempts permit one retry with a fresh revision, interrupted staged work stays invisible, and changed profiles or chunking require later lifecycle work. The one-second embedding timeout is cooperative, not a guarantee of cancelling native or remote work. These checks cover only the fixture path, not full requirements or future security gates.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Trace a document from bytes to searchable evidence. **Suggested commit:** `feat: index scoped text fixtures`.

#### 2.2 Deliver the shared RAG query MVP

- [x] **Verified. Objective and scope:** Share scoped cosine retrieval between fixture inspection and one typed query service. Compose a LangChain Core prompt for the injected generator, validate citations against SQLite, and expose the service only through explicit FastAPI injection.
- **Prerequisites:** 2.1. **Requirements:** FR-CHAT-001, FR-CHAT-004, FR-KB-006, FR-RAG-001, FR-RAG-002, FR-RAG-005, FR-WF-003.
- **Acceptance:** One deterministic API smoke path ingests, queries and cites eligible evidence; missing evidence abstains, invalid citations are rejected, and failures terminate.
- **Source review:** All 18 changed files passed consolidated review. Follow-up review resolved all four findings: malformed Unicode generation output, duplicate and ambiguous HTTP JSON, request-body timeout coverage, and complete HTTP terminal error mapping.
- **Final local verification:** Python 3.12.12 and LangChain Core 1.9.4; offline lock check, locked sync, Ruff lint and formatting passed. With Qdrant stopped, 63 focused query tests and 152 deterministic tests passed (three integration tests deselected). Compose validation and all three real Qdrant integration tests passed. Tests covered multi-knowledge-base isolation, exact base/revision filtering before ranking, LangChain prompt composition, strict structured output, SQLite citation authority, and stale evidence rejection.
- **Deterministic API smoke:** HTTP 200 returned the scripted answer “It opens at nine.” at dense cosine similarity 0.6. SQLite supplied the `archive-hours` source ID, `hours.txt` display name, stable chunk/document/revision IDs, and passage “The fixture archive opens at nine.” at half-open offsets [0, 34). The second API question abstained without another generation call. Captured calls: two document embedding batches, three query embeddings (one paired-scope probe and two API queries), and one generation. The temporary collection was removed; the collection inventory was unchanged and Qdrant stopped with its named volume retained.
- **Remote verification:** [GitHub PR #3](https://github.com/Lubiware/RAG-Forge/pull/3) passed the [Backend verification workflow](https://github.com/Lubiware/RAG-Forge/actions/runs/49382930679). Every step passed, including locked dependency installation, Ruff lint, formatting, and deterministic test execution.
- **Limits and dependencies:** Scope is one to four compatible bases, with exact base/revision pairs filtered before ranking. Citations are structurally validated, not semantically verified; the smoke is not real-model quality evidence. The default endpoint remains unavailable without injection. Deadlines and cancellation are cooperative and cannot guarantee stopping arbitrary native or remote work. The Python-level test network guard is not an OS sandbox. No live provider, retries, or future security gate is claimed. LangChain Core 1.9.4 is the only new direct dependency; transitive LangSmith tracing is not used and its pytest plugin is disabled. No existing locked dependency versions changed; reported application AI API expenditure is $0.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Validate a complete grounded RAG path. **Suggested commit:** `feat: deliver deterministic grounded query MVP`.

#### 2.3 Implement approval, metering and request guards

- [x] **Verified. Objective and scope:** Paid mode defaults off. Add backend-only BYOK, workload-bound disclosure and approval, versioned fictional price terms, per-attempt admission, reconciliation and safe diagnostics. Add exact Host/Origin and per-app browser request binding; only token issuance is exposed. The deterministic query remains unchanged, and no paid-capable route is exposed.
- **Prerequisites:** 1.2, 1.3, 1.4. **Requirements:** FR-MODE-002, FR-TRACE-001, FR-TRACE-003, FR-OBS-002, FR-WF-003, NFR-SEC-001, NFR-SEC-002, NFR-COST-001, NFR-PRIV-001, NFR-CI-001, NFR-REL-001.
- **Acceptance:** Denials send nothing; concurrent attempts cannot oversubscribe; ambiguous sends retain holds; late or duplicate settlements do not double count; sanitized startup/errors/probes do not expose keys or trigger calls.
- **Source and developer review:** All 16 changed files passed consolidated source review. All four financial safeguards findings were resolved and independently reviewed. Repository hygiene and Gitleaks passed source review, and independent developer local verification passed.
- **Review follow-up:** Reproduced a successful fake send with a replacement synthetic credential under the old approval. Approvals now bind to a random, non-secret configuration ID and cannot authorize sends after reload or restart. A new explicit run needs a new request ID: revised, unmerged SQLite v3 enforces one durable approval per request, including concurrent acknowledgment. Admission rejects zero estimates and exhausted budgets but permits an exact positive fit; known zero and reliable unsent settlement remain valid. The commit to `in_flight` sets local send eligibility. Tests distinguish pre-commit revocation, post-commit revocation (not a recall), and cancellation or expiry observed before transport. An interrupted worker can leave a hold; reconciliation does not require a credential.
- **Local verification after follow-up:** Python 3.12.12; offline lock check and locked sync passed; Ruff lint and formatting passed. With Qdrant stopped, 106 focused tests and 251 deterministic tests passed (three integration tests deselected). Tests verified fresh SQLite v3, v1/v2 upgrades, rollback, restart persistence, synthetic secret canaries, and denials with zero transport calls or new reservations. In a barrier-synchronized race across separate SQLite connections, two 6-nanodollar attempts competed for a 10-nanodollar ceiling: one transport invocation, one denial. A known two-token report settled 3 of 6 reserved nanodollars; an unknown report kept 6; a late five-token report against the original price settled 8 and blocked further unaffordable admission. No automatic retry or duplicate send.
- **Qdrant and deterministic RAG regression:** Compose configuration validated and all three explicit integration tests passed. The smoke returned “It opens at nine.” with cosine score 0.6 and authoritative SQLite citation `archive-hours` / `hours.txt`, offsets [0, 34). The second request abstained; captures showed two document embedding batches, three query embeddings (one scope probe and two API requests), and one generation across both API requests. Temporary collection inventory was unchanged and Qdrant stopped with its named volume retained.
- **First-call evidence mapping ([security](SECURITY.md#11-security-acceptance-criteria), [test strategy](TEST_STRATEGY.md#14-cost-control-and-financial-safety-testing)):** 2.3 covers the fake-only BYOK/no-probe path and browser guard (FR-MODE-002, NFR-SEC-001/002); disclosure/approval and redacted accounting (NFR-PRIV-001, FR-TRACE-001/003, FR-OBS-002); reservation races, limits, reconciliation and cooperative deadlines (NFR-COST-001, NFR-REL-001, FR-WF-003); and credential-free test egress (NFR-CI-001). 2.4 must verify effective encoded payloads and selected revisions, conservative provider input/output bounds and price terms, usage and failure mapping, disabled SDK and transport retries, and no transport bypass; guard any paid browser route before exposure. 2.5 requires a final checklist review and separate explicit authority for the actual payload, provider/models, time, attempts and maximum spend. The first-call gate is not satisfied.
- **Repository hygiene follow-up:** Added nested database, log and PEM exclusions and private AI tool state rules with explicit shared-instruction exceptions. Verified 29 ignored paths and 14 trackable paths; no tracked or historical paths matched the revised ignore rules. Audited ignored files by path only. The dedicated [Secret scanning workflow](../.github/workflows/secret-scanning.yml) uses checksum-pinned Gitleaks 8.30.1 over full fetched history, with no path filters, repository secrets, suppressions or uploaded reports. YAML and Bash syntax checks passed. Local Gitleaks found no secrets across 18 reachable commits and 55 candidate files. A deleted synthetic token in a temporary Git repository produced a finding (exit 42); its value was absent from verbose output and the redacted JSON report. The workflow scan step also failed locally when the binary was unavailable.
- **Remote verification:** [PR #4](https://github.com/Lubiware/RAG-Forge/pull/4) was confirmed open and mergeable, not merged. The [Backend verification workflow](https://github.com/Lubiware/RAG-Forge/actions/runs/49856934732) and [Secret scanning workflow](https://github.com/Lubiware/RAG-Forge/actions/runs/49856934851) passed for commit `1d780da55ee018fceb551dd9bb31afc25e46d2de`. Every job step was independently reviewed and succeeded.
- **Limits and expense:** Fixture UTF-8 bytes are not real model tokens. SQLite and transport do not share a transaction; a crash or cancelled worker can leave an unresolved hold. Such holds are not auto-released on restart; no operator reconciliation UI or policy change mechanism is exposed. Estimates are not provider bills or caps, request binding is not same-user authentication, and the test network guard is not an OS sandbox. No application dependencies, lockfile entries or backend verification workflow changed. Reported application AI API expenditure is $0.
- **Reasoning / API expense:** Extra High / none.
- **Learning objective:** Make financial admission a backend invariant. **Suggested commit:** `feat: enforce approval and per-attempt spend safeguards`.

#### 2.4 Integrate OpenAI behind the paid boundary

- [x] **Verified. Objective and scope:** OpenAI text embedding and generation adapters use the shared paid executor, exact prepared approvals and a one-use final HTTP dispatch guard. Ordinary API startup stays deterministic. Only a trusted service-level composition with an explicit transport was exercised; no paid-capable HTTP route was added.
- **Prerequisites:** 2.2, 2.3. **Requirements:** FR-MODE-002, FR-RAG-005, FR-TRACE-003, NFR-COST-001, NFR-PRIV-001.
- **Acceptance:** Fake transport demonstrates embedding and generation through the same pipeline; missing or invalid credentials fail safely without fallback; no paid route bypasses the gate.
- **Accounting:** The [GPT-6 Luna model specification](https://developers.openai.com/api/docs/models/gpt-6-luna.md) supports Chat Completions and distinguishes its 922,000-token maximum input from its 1,050,000-token context window. Use the full input maximum as a conservative bound for the formatted text request, including provider framing ([token-counting guide](https://developers.openai.com/api/docs/guides/token-counting)); this is not an exact request count or a billing guarantee. Keep the 8,192-byte request limit, explicit output cap, no reasoning, Standard service, JSON-object output, no streaming, no tools and no optional storage. The 8,192-token intercepted allowance cannot authorize live transport. The [pinned global Standard ceilings](https://developers.openai.com/api/docs/pricing.md#text-tokens) of $0.50 input and $0.75 output per million tokens give a generation reservation of 461,096,000 nanodollars ($0.461096) at a 128-token output cap. One `text-embedding-3-small` query adds 8,192 tokens and 163,840 nanodollars, for cumulative limits of 930,192 input tokens, 128 output tokens, two attempts and 461,259,840 nanodollars ($0.46125984). A previously unindexed fixture needs separate document embedding approval and budget. Generation and embedding retain independent pricing review dates.
- **Authorization and transport:** Mode-specific price terms and applicable token bounds are fingerprinted in the exact prepared approvals for both operations. Default token policy, off/zero budget settings, and pinned ledgers are unchanged. A future smoke needs compatible explicit per-operation limits and cumulative approval terms in an isolated ledger, not a reset of existing obligations. Preview is not a reservation; budget is checked atomically per attempt. Immutable task-bound permits follow committed final admission; fabricated, copied, expired, and replayed permits cannot dispatch. The approved query keeps one request ID; if retrieval selects different eligible evidence, any query embedding is still accounted for but generation is not sent. The prepared opt-in HTTPS transport uses normal TLS verification, no inherited proxies or redirects, zero SDK and HTTP retries, and bounded deadlines. It requires separate first-call operator sign-off matching the request, approval and credential configuration. There is no issuer in normal startup, no paid HTTP route and no default live transport.
- **Consolidated source review:** All 15 changed files passed review and all Task 2.4 findings were resolved. Review approved replacing the retiring GPT-4o mini generation model with GPT-6 Luna, conservative live accounting and mode-specific approvals, approval validation, and immutable task-bound dispatch permits.
- **Implementation verification:** Python 3.12.12; offline lock check, locked sync, Ruff lint and formatting, and Docker Compose validation passed. With Qdrant stopped, 186 focused tests and 336 deterministic tests passed (up from 317 deterministic). All four explicit loopback Qdrant integration cases passed, including both the deterministic API and intercepted OpenAI RAG smoke tests. The deterministic API smoke returned “It opens at nine.” with an authoritative `hours.txt` citation at cosine 0.6 and abstained on insufficient evidence. The intercepted Luna RAG case used three SDK dispatches (document embeddings, query embedding and generation), excluded foreign evidence and cited `hours.txt` at cosine 0.6. Its reservations of 163,840, 163,840 and 4,192,000 nanodollars settled to 100, 100 and 6,500 from synthetic usage. Temporary collection inventories matched; Qdrant stopped with its named volume retained.
- **Independent developer verification:** Local verification passed.
- **First-call evidence ([security](SECURITY.md#11-security-acceptance-criteria), [test strategy](TEST_STRATEGY.md#14-cost-control-and-financial-safety-testing)):** Network-denied tests verified distinct approvals, default denial, insufficient headroom without dispatch, transport configuration and closure, deadlines and cancellation, and settlement of known usage including overruns. Missing or ambiguous usage, including an unconfirmed live generation tier, retains the conservative hold. Usage over the reservation withholds the result after settlement; failed accounting also withholds results. Existing exact-body, committed reservation, one-use permit, and credential canary regressions passed. Gitleaks 8.30.1 found no secrets in 23 reachable commits and 59 audited candidate files; `git diff --check` passed. No real provider compatibility, account pricing, usage, charges or model quality was verified.
- **Remote verification:** [Lubiware/RAG-Forge#5](https://github.com/Lubiware/RAG-Forge/pull/5) was confirmed open and mergeable, not merged. The [Backend verification workflow](https://github.com/Lubiware/RAG-Forge/actions/runs/50152631756) and [Secret scanning workflow](https://github.com/Lubiware/RAG-Forge/actions/runs/50152631498) passed for commit `5266fffb716d123c85e699bc60e284a5ee66174f`. All individual workflow jobs and steps were independently verified as successful.
- **Limits and expense:** The bound assumes the documented single text request and eligible global Standard account pricing, not regional processing or other premiums. Transport configuration was verified only against a network-denied substitute; cooperative deadlines do not prove remote cancellation. Before Task 2.5, review current model and price terms, confirm account routing and exact request eligibility, prepare isolated policy and approvals, and obtain separate authorization for the actual run under the first-call checklist. The first-call security gate remains unsatisfied; the reservation is not a provider billing cap. OpenAI SDK 2.38.0 and the existing dependencies and lockfile are unchanged in this follow-up. No real OpenAI API requests were made, and no real provider credentials were accessed or used. Reported application AI API expenditure: $0.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Integrate a provider without coupling control flow to its SDK. **Suggested commit for this follow-up:** `fix: establish conservative live-provider accounting bounds`.

#### 2.5 Run an authorized real-provider MVP smoke

- [ ] **Pending. Objective and scope:** After first-call verification, request separate explicit approval for a bounded fixture-only embedding and query; capture observed result, usage, redacted trace and reconciliation evidence.
- **Prerequisites:** 2.4. **Requirements:** FR-CHAT-001, FR-RAG-005, FR-MODE-002, FR-TRACE-003, NFR-COST-001, NFR-PRIV-001.
- **Acceptance:** An approved run uses the intended credential/models and cap, produces a grounded answer with eligible citations, and reconciles or records unknown usage; without approval the task stays blocked, not passed.
- **Verification:** Review the first-call gate and authorization, execute the one bounded smoke procedure, then independently review evidence and expenditure.
- **Reasoning / API expense:** High / separately authorized paid execution.
- **Learning objective:** Separate transport proof from model quality evidence. **Suggested commit:** `docs: record authorized MVP provider smoke evidence`.

### Phase 3 — Frontend and knowledge management

#### 3.1 Scaffold the live frontend and adapter

- [ ] **Pending. Objective and scope:** Initialize React, TypeScript and Vite with a locked dependency graph and a typed local API adapter. Add component smoke tests, accessible loading/empty/error states and a Playwright harness.
- **Prerequisites:** 1.2, 2.2. **Requirements:** NFR-MAINT-001, NFR-TEST-001, NFR-DEPLOY-001, NFR-UX-001.
- **Acceptance:** The live app connects to local API fixtures; locked build/type checks succeed; no provider keys enter client settings.
- **Verification:** Run the selected frontend runner, type check, build and a mock-API browser smoke.
- **Reasoning / API expense:** Medium / none.
- **Learning objective:** Keep view components independent of transport. **Suggested commit:** `build: initialize typed live frontend`.

#### 3.2 Build chat history, citations and streaming

- [ ] **Pending. Objective and scope:** Add selected-base chat, conversation history, follow-up preparation, feedback, citation/passages, Markdown/code and usage. Implement durable stream status, interruption and cancellation.
- **Prerequisites:** 3.1, 2.2, 2.3. **Requirements:** FR-CHAT-001, FR-CHAT-002, FR-CHAT-003, FR-CHAT-004, FR-CHAT-005, FR-KB-006, NFR-UX-001, NFR-SEC-001, NFR-SEC-002.
- **Acceptance:** Chat uses scoped history and evidence, displays safe content and usage, and handles disconnect/cancel without reporting a partial response as complete.
- **Verification:** Run API event-order and persistence tests; Playwright answer, scope, feedback, preview, cancellation and accessibility cases.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Separate durable request outcomes from browser events. **Suggested commit:** `feat: add scoped streaming chat and citations`.

#### 3.3 Implement upload validation and ingestion lifecycle

- [ ] **Pending. Objective and scope:** Add bounded PDF/TXT/Markdown/HTML parsing, KB creation and inspection, duplicates, metadata, tombstones, staged index switches and recovery. Apply the existing local request guards and safe file handling before exposing the real upload path.
- **Prerequisites:** 2.1, 2.3, 3.2. **Requirements:** FR-KB-002, FR-KB-003, FR-KB-004, FR-KB-005, FR-KB-006, NFR-SEC-001, NFR-SEC-002, NFR-PRIV-001, NFR-REL-001, NFR-PERF-001.
- **Acceptance:** Fixture runs cover all supported formats; image-only PDFs fail clearly; partial revisions never activate, failed reindex retains the prior revision, and scoped deletion prevents resurrection.
- **Verification:** Run upload gate review, parser/resource tests and cross-store fault injection including restart and stale readers, all with fixtures.
- **Reasoning / API expense:** Extra High / none.
- **Learning objective:** Design recoverable writes across non-atomic stores. **Suggested commit:** `feat: enforce safe document ingestion lifecycle`.

#### 3.4 Complete knowledge base UI and upload gate

- [ ] **Pending. Objective and scope:** Expose KB selection, upload/status, document/chunk inspection, duplicate feedback, delete and reindex controls. Verify the complete gate before real user data is accepted.
- **Prerequisites:** 3.3. **Requirements:** FR-KB-002, FR-KB-003, FR-KB-004, FR-KB-005, FR-KB-006, NFR-UX-001, NFR-SEC-002, NFR-PRIV-001.
- **Acceptance:** Users can manage scoped KBs from UI; errors and statuses are actionable; upload gate passes using synthetic and approved fixtures only.
- **Verification:** Run Playwright lifecycle smoke and review host/origin, render, parsing, scope and deletion evidence before enabling real uploads.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Make asynchronous lifecycle state visible and actionable. **Suggested commit:** `feat: add knowledge base management UI`.

#### 3.5 Curate the bundled documentation corpus

- [ ] **Pending. Objective and scope:** Acquire pinned real technical sources using a reproducible manifest with digests, licensing and attribution. Package only approved materials; keep fixtures separate and do not send source content to a paid provider here.
- **Prerequisites:** 3.3. **Requirements:** FR-KB-001, FR-KB-006, NFR-REPRO-001.
- **Acceptance:** A clean local fixture-backed run can load the eligible versioned corpus; source identities and licenses reconcile and unapproved materials are absent.
- **Verification:** Review manifests, redistribution decisions and attribution notices; run offline acquisition-integrity and corpus queries with substitutes.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Connect corpus provenance to reproducibility. **Suggested commit:** `data: register the approved versioned demonstration corpus`.

### Phase 4 — Advanced RAG orchestration

#### 4.1 Adopt the baseline LangGraph workflow

- [ ] **Pending. Objective and scope:** Move the shared execution path into typed baseline graph state and nodes; record progress and explicit terminal states, with one deadline and step/attempt guard.
- **Prerequisites:** 2.2, 2.3. **Requirements:** FR-WF-001, FR-WF-003, FR-RAG-005, FR-TRACE-001, NFR-REL-001.
- **Acceptance:** The same contract now runs via LangGraph; adequate, insufficient and error paths are finite and traceable; clients do not need a separate pipeline.
- **Verification:** Run deterministic node/transition tests including timeout, cancellation and retry exhaustion.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Make graph control flow testable independently of inference. **Suggested commit:** `feat: orchestrate baseline RAG with LangGraph`.

#### 4.2 Add keyword and hybrid retrieval

- [ ] **Pending. Objective and scope:** Add a scoped keyword path and reciprocal rank fusion, bounded candidate depth, stable ties, metadata filtering, Top-K and stage-labeled scores.
- **Prerequisites:** 4.1, 3.3. **Requirements:** FR-RAG-001, FR-RAG-002, FR-KB-006.
- **Acceptance:** Each strategy runs under the same contract; filters apply before ranking, RRF matches hand calculations, and output respects Top-K.
- **Verification:** Run deterministic rankings and Qdrant/keyword integration tests on controlled data.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Compare ranked signals without treating scores as probabilities. **Suggested commit:** `feat: add scoped keyword and hybrid ranking`.

#### 4.3 Add corrective retrieval and grading

- [ ] **Pending. Objective and scope:** Introduce optional reranking, relevance grading, token-bounded context selection and scope-preserving rewrites/corrective attempts.
- **Prerequisites:** 4.2. **Requirements:** FR-RAG-003, FR-RAG-004, FR-WF-002, FR-WF-003.
- **Acceptance:** A scripted weak-evidence path can recover, while exhausted attempts abstain; filters, exact attempt limits and cost guard still apply.
- **Verification:** Run ranking/grade fixtures and graph transition tests for correction, timeout and refusal.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Distinguish rank, relevance and answerability. **Suggested commit:** `feat: add bounded corrective retrieval`.

#### 4.4 Verify grounding and buffer checked answers

- [ ] **Pending. Objective and scope:** Add grounding verification and bounded regeneration; emit immediate progress while buffering draft text when verification is enabled.
- **Prerequisites:** 4.3, 3.2. **Requirements:** FR-WF-002, FR-WF-003, FR-CHAT-002, NFR-UX-001, NFR-REL-001.
- **Acceptance:** Supported output is marked check-passed, persistent unsupported output abstains, and no rejected draft appears as completed output; operational failures remain distinct.
- **Verification:** Run graph transition and Playwright streaming tests, including cancel and combined workflow/provider/SDK attempt caps.
- **Reasoning / API expense:** Extra High / none.
- **Learning objective:** Reconcile responsive streaming with verification. **Suggested commit:** `feat: gate streamed answers on grounding checks`.

### Phase 5 — AI evaluation engine

#### 5.1 Version and review golden datasets

- [ ] **Pending. Objective and scope:** Define immutable dataset/case manifests, import and manage reviews, and separate development from held-out snapshots. Curate the initial 10–20 meaningful human-reviewed cases as a planning range.
- **Prerequisites:** 3.5. **Requirements:** FR-EVAL-001, NFR-REPRO-001.
- **Acceptance:** Reviewed cases have correct source/corpus references and expected answers or abstentions; split and review state are auditable.
- **Verification:** Run schema/import/reference tests and manually review ground truth and split leakage.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Build trustworthy ground truth independent of models. **Suggested commit:** `feat: version and validate golden evaluation datasets`.

#### 5.2 Implement metrics and batch execution

- [ ] **Pending. Objective and scope:** Run cases through the shared graph, persist outcomes and implement deterministic retrieval/citation and abstention metrics. Implement the real DeepEval judge adapter for semantic assessment through the gated provider transport; use deterministic judge substitutes in standard CI and exercise the real adapter against intercepted transport without paid calls.
- **Prerequisites:** 5.1, 4.2, 2.3, 2.4. **Requirements:** FR-EVAL-002, FR-EVAL-003, FR-EVAL-004, NFR-COST-001, NFR-CI-001, NFR-REPRO-001.
- **Acceptance:** Hand-calculated metrics reconcile; semantic support differs from reference validity; labels cannot reach generation; incomplete outcomes are explicit. The production judge path enforces approval, batch and attempt limits, reserves before each send, and reconciles usage without an implicit provider fallback.
- **Verification:** Run fixture and fake-judge batch tests, then invoke the actual DeepEval integration with controlled transport. Verify denied attempts cause no egress and permitted attempts are metered and reconciled. Close those checks before 5.5 requests live authorization.
- **Reasoning / API expense:** Extra High / none.
- **Learning objective:** Separate deterministic measures from judge inference. **Suggested commit:** `feat: run shared-pipeline evaluation batches`.

#### 5.3 Compare and export evaluation results

- [ ] **Pending. Objective and scope:** Persist baseline and candidate manifests, metric thresholds, missingness, regressions and sanitized case reports with comparability checks.
- **Prerequisites:** 5.2. **Requirements:** FR-EVAL-005, NFR-REPRO-001, NFR-PRIV-001.
- **Acceptance:** A deliberately regressed case is identified, incompatible runs are flagged, and export matches stored comparable results and versions.
- **Verification:** Run paired-run/export fixtures including incomplete and incompatible runs.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Interpret paired results without hiding missing data. **Suggested commit:** `feat: compare and export evaluation runs`.

#### 5.4 Build the Core evaluation dashboard

- [ ] **Pending. Objective and scope:** Display totals, denominators, per-case failures, expected/actual answers, retrieved evidence and evidence-linked hypotheses.
- **Prerequisites:** 5.3, 3.1. **Requirements:** FR-DASH-001, FR-DASH-002, NFR-UX-001.
- **Acceptance:** Totals reconcile to cases; hypotheses link evidence and missing values are explicit.
- **Verification:** Run component/browser fixtures for mixed outcomes, case navigation and accessibility.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Make evaluation outcomes diagnosable rather than opaque. **Suggested commit:** `feat: display evaluation diagnostics and history`.

#### 5.5 Calibrate judges and capture real evaluation evidence

- [ ] **Pending. Objective and scope:** After separate approval, calibrate on human-reviewed samples, retain disagreements and tolerances, and run a bounded live baseline/held-out evaluation. Expand toward 50–100 meaningful reviewed cases for the portfolio without making count a substitute for coverage.
- **Prerequisites:** 5.2, 5.3, 2.4. **Requirements:** FR-EVAL-002, FR-EVAL-003, FR-EVAL-004, FR-EVAL-005, NFR-TEST-001, NFR-REPRO-001.
- **Acceptance:** Authorized runs retain manifests and labeled measurement limits; judge disagreement and missingness are reviewed. Extend evidence at portfolio acceptance if later scope changes.
- **Verification:** Before requesting run approval, verify that 5.2 exercised the actual DeepEval adapter and proved authorization, metering and batch limits with intercepted transport. After the authorized run, review human/judge comparisons, baseline provenance and reconciliation.
- **Reasoning / API expense:** Extra High / separately authorized paid execution.
- **Learning objective:** Calibrate empirical gates without treating judges as ground truth. **Suggested commit:** `docs: record authorized evaluation and calibration evidence`.

#### 5.6 Add evaluation comparison and quality trends

- [ ] **Pending. Objective and scope:** Expose comparable historical trends and baseline/candidate deltas on top of existing evaluation reports.
- **Prerequisites:** 5.3, 5.4. **Requirements:** FR-DASH-003, NFR-UX-001.
- **Acceptance:** Comparable histories show metric changes and regressions; incompatible versions are flagged and never shown as like-for-like.
- **Verification:** Run UI tests with comparable, incompatible and missing-data histories.
- **Reasoning / API expense:** Medium / none.
- **Learning objective:** Visualize change without hiding comparability limits. **Suggested commit:** `feat: display evaluation comparisons and trends`.

### Phase 6 — Observability and analytics

#### 6.1 Complete structured traces and inspection

- [ ] **Pending. Objective and scope:** Extend foundational events to redacted node I/O, passage/rank evidence, routes, rewrites, retries and timings; expose historical trace inspection.
- **Prerequisites:** 4.1, 3.2, 2.3. **Requirements:** FR-TRACE-001, FR-TRACE-002, FR-TRACE-003, NFR-SEC-001, NFR-PRIV-001.
- **Acceptance:** Request and trace IDs correlate, stages are inspectable without private reasoning, and diagnostic markers are absent before persistence/export.
- **Verification:** Run trace fixtures and Playwright inspection; validate baseline data first and repeat on the advanced graph once available.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Observe application decisions without leaking private inputs. **Suggested commit:** `feat: inspect redacted workflow traces`.

#### 6.2 Add usage and performance analytics

- [ ] **Pending. Objective and scope:** Aggregate request counts, error/success and abstention outcomes, latency percentiles, retrieval, retry and provider usage/cost by operation; add historical views and structured log correlation.
- **Prerequisites:** 6.1, 2.3. **Requirements:** FR-OBS-001, FR-OBS-002, FR-OBS-003, FR-CHAT-005, FR-TRACE-003, NFR-COST-001.
- **Acceptance:** Fixed datasets reconcile to totals, costs and percentiles; unknowns are not shown as zero and duplicate settlement does not inflate totals.
- **Verification:** Run hand-calculated aggregation, redacted-log and browser view tests.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Trace financial and operational measurements to source events. **Suggested commit:** `feat: add historical usage and performance analytics`.

#### 6.3 Establish deterministic performance and recovery checks

- [ ] **Pending. Objective and scope:** Create a lightweight Locust workload with substitutes and capture method/environment; exercise resource ceilings, dependency loss and restart recovery.
- **Prerequisites:** 3.3, 4.2, 6.2. **Requirements:** NFR-PERF-001, NFR-REL-001, NFR-TEST-001.
- **Acceptance:** Reports identify workload, environment and percentiles; faults terminate safely and recover without partial active state. No unmeasured target is claimed.
- **Verification:** Run local deterministic load profiles and fault-injection procedures from the test strategy.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Measure service behavior independently of provider variability. **Suggested commit:** `test: cover deterministic load and recovery`.

### Phase 7 — Experimentation and optimization

#### 7.1 Version experiment configuration and index identity

- [ ] **Pending. Objective and scope:** Add effective config versions for chunking, embeddings, retrieval and Top-K, prompts, model, temperature and advanced controls; resolve compatible index revisions or require reindexing.
- **Prerequisites:** 3.3, 4.4. **Requirements:** FR-EXP-001, FR-EXP-002, NFR-REPRO-001.
- **Acceptance:** Saved versions round-trip; unsupported options are explicit; index-time changes require compatible revisions and query-time changes do not force a rebuild.
- **Verification:** Run config/version/provider-capability and reindex integration tests.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Separate index-time and query-time configuration. **Suggested commit:** `feat: version experiment and index configuration`.

#### 7.2 Run and visualize reproducible comparisons

- [ ] **Pending. Objective and scope:** Reuse shared evaluation and RAG runners for baseline/candidate experiments; persist histories, capture comparability metadata, and expose/export side-by-side quality, latency, tokens and cost.
- **Prerequisites:** 7.1, 5.3, 6.2. **Requirements:** FR-EXP-003, NFR-PERF-001, NFR-REPRO-001.
- **Acceptance:** Known paired results reconcile in UI and export; incompatible runs are flagged, and recorded settings can be reconstructed.
- **Verification:** Run deterministic paired-run, comparison and export tests and benchmark protocol review.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Design fair experiments and interpretable trade-offs. **Suggested commit:** `feat: compare versioned RAG experiments`.

#### 7.3 Measure authorized real-model comparisons

- [ ] **Pending. Objective and scope:** Use fixed reviewed data and declared variations to compare baseline and corrective variants or models; capture protocol, quality and cost evidence with independent approval.
- **Prerequisites:** 7.2, 5.5, 6.3. **Requirements:** FR-EXP-003, FR-EVAL-005, NFR-PERF-001, NFR-REPRO-001, NFR-COST-001.
- **Acceptance:** A reproducible authorized comparison reports all dimensions and limitations, without assuming Advanced is superior; unknown cost is explicitly reconciled or held.
- **Verification:** Review comparison protocol and run grant, execute bounded comparisons, then audit report and attempt ledger.
- **Reasoning / API expense:** High / separately authorized paid execution.
- **Learning objective:** Interpret measured quality, latency and spend together. **Suggested commit:** `docs: record authorized RAG benchmark comparisons`.

### Phase 8 — Portfolio release

#### 8.1 Harden reproducible local delivery

- [ ] **Pending. Objective and scope:** Finish full Compose and locked setup docs, extend standard CI checks, scan dependencies and credentials, and verify clean setup and local binding.
- **Prerequisites:** 3.4, 4.2, 5.4, 6.3. **Requirements:** NFR-DEPLOY-001, NFR-CI-001, NFR-SEC-001, NFR-SEC-002, NFR-TEST-001.
- **Acceptance:** A clean checkout starts the local app and runs deterministic checks without credentials; published local ports and runtime directories obey security boundaries.
- **Verification:** Run fresh locked setup and Compose smoke, scans, outbound-denial and deterministic CI profiles.
- **Reasoning / API expense:** High / none.
- **Learning objective:** Prove deployment without relying on developer machine state. **Suggested commit:** `build: verify locked local delivery and CI`.

#### 8.2 Prepare authentic approved replay evidence

- [ ] **Pending. Objective and scope:** Curate real chat, citations, traces, evaluation and benchmark artifacts. Reuse authorized results or, if needed, separately approve a bounded scripted comparison before interactive experiments ship.
- **Prerequisites:** 2.5, 3.5, 4.2, 5.5, 6.1. **Requirements:** FR-MODE-001, NFR-COST-002, NFR-PRIV-001, NFR-REPRO-001.
- **Acceptance:** Each replay asset has actual-run provenance, approved sources and explicit publication review; no secret, private excerpt or fabricated result is included.
- **Verification:** Inspect source rights, manifests, redaction and recording approval; meter any separately approved capture.
- **Reasoning / API expense:** High / separately authorized paid execution only if new provider calls are required.
- **Learning objective:** Distinguish reproducibility, sanitization and publishing approval. **Suggested commit:** `data: curate approved replay evidence`.

#### 8.3 Build, isolate and publish static replay

- [ ] **Pending. Objective and scope:** Implement the separate Vite replay entry and static adapter; verify artifact and network isolation, then publish the explicitly approved build to GitHub Pages.
- **Prerequisites:** 8.1, 8.2. **Requirements:** FR-MODE-001, NFR-COST-002, NFR-DEPLOY-001, NFR-SEC-001.
- **Acceptance:** Deployment contains no live adapter, credentials, paid proxy, local artifacts or live uploads; browser flows clearly label replay and load approved static assets only.
- **Verification:** Run dependency/asset and secret inspection, Playwright network checks, and the public publication gate on the exact deployable build.
- **Reasoning / API expense:** Extra High / none.
- **Learning objective:** Verify isolation structurally, not by hiding UI controls. **Suggested commit:** `feat: publish isolated static replay demo`.

#### 8.4 Review and document the portfolio release

- [ ] **Pending. Objective and scope:** Audit Core and Advanced acceptance. After 4.4 and 7.3, refresh replay artifacts with authorized Advanced workflow recordings and the final benchmark comparisons. Repeat 8.2's sanitization and approval and 8.3's isolation checks on the refreshed build before publishing. Prepare README, actual screenshots/diagrams, results, limitations, licensing and the final checklist.
- **Prerequisites:** 4.4, 5.6, 6.3, 7.3, 8.3. **Requirements:** FR-MODE-001, NFR-COST-002, NFR-PRIV-001, NFR-MAINT-001, NFR-TEST-001, NFR-SEC-001, NFR-SEC-002, NFR-REL-001, NFR-PERF-001, NFR-DEPLOY-001, NFR-CI-001, NFR-REPRO-001.
- **Acceptance:** Every in-scope requirement has verified release evidence; final security checks pass; the published replay reflects Advanced behavior and final comparisons, with fresh explicit approval. Claims and images match actual behavior and license/attribution review.
- **Verification:** Audit the release revision and evidence; rerun deterministic release profiles, manifest and secret checks, and Playwright network assertions on the exact refreshed static build.
- **Reasoning / API expense:** High / separately authorized paid execution only if new capture requires provider calls.
- **Learning objective:** Make release readiness auditable from claims to evidence. **Suggested commit:** `docs: finalize verified portfolio release`.

## 4. Security and financial dependencies

| Security gate | Dependencies and release rule |
| --- | --- |
| Before paid-capable API exposure and the first potentially billable call | Apply and verify the 1.2/2.3 local Host, Origin and request-binding protections before exposing any paid route; 2.4 adds none. Verify 2.4 adapter enforcement and obtain separate run authorization before 2.5 or any real embedding, generation, judge, validation probe or retry. |
| Before processing actual user uploads | Verify scoped access, validation, safe rendering, parser/resource bounds, redaction, lifecycle and deletion using 3.2–3.4. Earlier smoke paths use controlled fixtures. Paid embeddings also need the first-call gate. |
| Before live evaluations | Verify 2.3–2.4 and 5.1–5.2 before 5.5. Require intercepted-transport evidence from the real DeepEval judge adapter, including authorization and metering. Review dataset scope, label isolation, batch/attempt limits and separate run approval. Apply equivalent controls to 7.3 and new paid capture in 8.2 or 8.4. |
| Before publishing the public demo | Complete 8.1, approve sanitized artifacts and rights in 8.2, and verify the exact static artifact in 8.3 before deploying. No live inference, credentials, paid proxy or local runtime data. |
| Before final portfolio release | In 8.4 verify security, reproducibility and acceptance on the final revision. Refresh and reapprove recordings after Advanced workflows and final benchmarks; repeat public isolation verification before redeploying. |

Paid mode is disabled by default; a configured key does not authorize it. Standard CI is credential-free and blocks unintended AI traffic. The **$20–$50** development API expenditure and **$0** ongoing public hosting and visitor API expense targets are planning targets, not authorization or guaranteed provider billing limits. Unapproved live activity is blocked, not replaced with fabricated evidence.

## 5. Task format

Section 3 is the working task register. Each task has one stable ID, a checklist status, an objective/scope, prerequisites, requirement IDs, observable acceptance, planned verification, reasoning effort, API expense class, a learning objective and a suggested commit. Task-scoped implementation prompts come later. Where a task spans a UI and backend contract, keep the slice runnable and its verification focused.

Split larger tasks into independently testable subtasks when helpful (for example, 5.2a and 5.2b). Keep the parent ID stable, record inherited or narrowed requirements and prerequisites per subtask, and require all applicable subtask evidence before marking the parent verified.

## 6. Requirements coverage

This matrix maps all 53 IDs. **Partial** identifies an earlier contribution, not verified acceptance; a grouped row may list early tasks applicable to only some IDs. **Full** identifies where to collect evidence against each authoritative criterion. Every mapping is planned. Core and Advanced priorities remain those in the [requirements](REQUIREMENTS.md); tasks in the Advanced phase can satisfy Core criteria. 8.4 audits final evidence rather than substituting for the underlying checks.

| Requirement IDs | Partial coverage | Full acceptance tasks or optional disposition |
| --- | --- | --- |
| FR-KB-001 | 2.1 | 3.5 |
| FR-KB-002, FR-KB-003, FR-KB-004, FR-KB-005, FR-KB-006 | 2.1, 2.2, 3.2 | 3.3, 3.4; 3.5 for bundled scope |
| FR-KB-007 | — | Optional: public website/repository connectors not selected |
| FR-CHAT-001, FR-CHAT-002, FR-CHAT-003, FR-CHAT-004, FR-CHAT-005 | 2.2, 4.1 | 3.2; 4.4 retests checked streams |
| FR-RAG-001, FR-RAG-002 | 2.1, 2.2 | 4.2 |
| FR-RAG-003, FR-RAG-004 | 4.2 | 4.3 |
| FR-RAG-005 | 1.4, 2.4 | 2.2; 4.1 preserves integration |
| FR-WF-001 | 2.2 | 4.1 |
| FR-WF-002 | 4.3 | 4.4 |
| FR-WF-003 | 2.2, 2.3 | 4.1; 4.4 retests Advanced bounds |
| FR-TRACE-001, FR-TRACE-002, FR-TRACE-003 | 2.3, 2.4, 4.1 | 6.1; 6.2 cross-checks aggregation |
| FR-EVAL-001 | — | 5.1 |
| FR-EVAL-002, FR-EVAL-003, FR-EVAL-004 | 5.2 | 5.2 deterministic contracts + 5.5 authorized judge/real evidence |
| FR-EVAL-005 | 5.2 | 5.3; 5.5 supplies real baseline evidence |
| FR-DASH-001, FR-DASH-002 | 5.3 | 5.4 |
| FR-DASH-003 | 5.4 | 5.6 |
| FR-EXP-001, FR-EXP-002 | 3.3, 4.4 | 7.1 |
| FR-EXP-003 | 8.2 scripted comparison only | 7.2, 7.3 |
| FR-OBS-001, FR-OBS-002, FR-OBS-003 | 2.3, 6.1 | 6.2 |
| FR-MODE-001 | 8.2 | 8.3 for Core; 8.4 refreshes and reapproves portfolio replay |
| FR-MODE-002 | 2.3 | 2.4, with 2.5 to verify real use |
| FR-MODE-003 | — | Optional: Ollama/local embeddings not selected |
| NFR-SEC-001, NFR-SEC-002 | 1.2, 2.3 | 3.3, 3.4, 6.1, 8.1, 8.3; final recheck 8.4 |
| NFR-REL-001 | 1.3, 2.3 | 3.3, 4.1, 6.3; final Advanced recheck 4.4, 8.4 |
| NFR-PERF-001 | 3.3, 6.2 | 6.3; real-model evidence 7.3 at portfolio |
| NFR-COST-001 | 2.3 | 2.4, 5.2, 6.2; recheck authorized run evidence |
| NFR-COST-002 | 8.2 | 8.3 |
| NFR-PRIV-001 | 2.3 | 2.4, 3.3, 6.1, 8.2, 8.3 |
| NFR-MAINT-001, NFR-TEST-001 | 0.7, 1.1, 1.4 | 8.1 Core review of architecture and applicable test suites; 8.4 final inventory and evidence |
| NFR-CI-001 | 1.4 | 5.5, 8.1 |
| NFR-DEPLOY-001 | 1.1, 1.2, 1.3, 3.1 | 8.1, 8.3 |
| NFR-REPRO-001 | 3.5, 5.1 | 5.3, 5.5, 8.2 for Core; 7.2, 7.3 for Advanced |
| NFR-UX-001 | 3.1 | 3.2, 3.4, 5.4, 6.1, 6.2, 8.3; recheck Advanced 4.4, 5.6, 7.2 |

## 7. Development effort and scope management

Planning estimates in engineering hours with Codex assistance. They include implementation, review, tests and routine debugging, not elapsed approval/licensing delays or this completed documentation effort.

| Phase | Tasks | Hours | Main effort |
| --- | ---: | ---: | --- |
| 0 — Project foundation | 6 existing + 1 remaining | 2–4 | Remaining review and developer-led initial commit only; prior documentation effort excluded. |
| 1 — Backend scaffolding | 4 | 8–14 | Locked Python setup, API, local stores and deterministic CI smoke. |
| 2 — Core RAG engine | 5 | 15–25 | Deterministic vertical slice, first-call controls and separately authorized smoke. |
| 3 — Frontend and knowledge management | 5 | 18–30 | Scoped UX, safe upload lifecycle and curated corpus. |
| 4 — Advanced RAG orchestration | 4 | 14–24 | Baseline graph and Core hybrid ranking first; corrective and checked paths next. |
| 5 — AI evaluation engine | 6 | 17–30 | Reviewed data, metrics, dashboard, calibration and live evidence. |
| 6 — Observability and analytics | 3 | 10–18 | Historical tracing, usage, diagnostics and performance checks. |
| 7 — Experimentation and optimization | 3 | 14–24 | Config/index identity, comparisons and real benchmark evidence. |
| 8 — Portfolio release | 4 | 15–26 | Local reproducibility, approved replay, publication and release review. |
| **Total remaining** | **35** | **113–195** | Excludes optional features and external waiting time. |

The original **45–77 hours** is not a sound full-portfolio estimate. It can accommodate the deterministic MVP and some early follow-on work if tooling and corpus decisions go smoothly; it does not account for full ingestion recovery, all frontend and evaluation behavior, financial enforcement, and release evidence together. Re-estimate after the first fixture-to-answer slice, then again after index recovery and the first authorized evaluation.

**Critical path:** 0.7 → 1.1 → 1.2 → parallel 1.3 and 1.4 → 2.1 → 2.2. 2.3 can start after the scaffolding branches; both 2.2 and 2.3 must precede 2.4 → separately approved 2.5. Do not block the deterministic result on approval. Full parser/UI lifecycle, graph enhancements, dashboards and experiments can follow without holding up 2.2.

**Largest risks and simplifications:** Cross-store recovery and ambiguous provider billing need targeted fault tests, not distributed infrastructure. Corpus redistribution and human review may dominate elapsed time; start rights checks early without indexing unapproved material. Judge volatility and incompatible runs need recorded snapshots and human judgment. Use one local modular backend, SQLite job/ledger ownership, rebuildable vectors and one RAG runner; rely on bounded fixture profiles and a scripted Core benchmark rather than a second implementation. Model/library compatibility, benchmark workload, and review throughput remain assumptions. Website and GitHub connectors, LangSmith, Ollama/local embeddings and OCR can remain unimplemented; do not remove any Core or Advanced release criteria.

## 8. Progress tracking and definition of done

Keep task checkboxes unchecked until **Verified** and reviewed. Use **Pending**, **In progress**, **Implemented, pending verification**, **Verified**, **Blocked** (record dependency or missing approval), and **Deferred** (record scope decision and affected milestone). Checkpoint partial work without claiming acceptance; deferring an in-scope requirement leaves its release gate open unless scope is explicitly revised.

For each completed or blocked task record: relevant requirement IDs, decision and rationale, commands/procedures and actual results (including skipped or not-run checks), evidence links, software/config revision, actual application API expenditure where known and unknown holds where applicable, unresolved issues and review outcome. Use Git history or a subsequent progress update for commit references; no commit must contain its own hash. Record changes to scope or task ordering with who approved them and impact on milestones. The definition of done is verified applicable acceptance, review of affected security gates, and traceable evidence, not code written or a box checked without evidence.
