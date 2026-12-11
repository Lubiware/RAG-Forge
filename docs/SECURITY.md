# RAG Forge — Security, Privacy, and Cost Control

**Status:** Phase 0.5 specification. These controls are required at the gates below; they are not claims of implementation or verification. The [requirements](REQUIREMENTS.md) define acceptance behavior, the [architecture](ARCHITECTURE.md) defines enforcement boundaries, and the [test strategy](TEST_STRATEGY.md) defines planned verification. The [README](../README.md) and [repository instructions](../AGENTS.md) establish the local-first, domain-agnostic product and contributor constraints.

## 1. Threat model

RAG Forge is a single-user local application with a separate static public replay build. Treat the browser-to-loopback API, upload-to-parser, retrieved-data-to-model, backend-to-provider, contributor-to-CI, and local-export-to-public-build crossings as distinct trust boundaries. The backend enforces policy; a UI control, document, model response, or provider credential is not an authorization decision.

| Protected asset | Threat or exposure | Enforcement boundary |
| --- | --- | --- |
| Provider credentials and financial resources | Accidental commit, leakage in diagnostics, unauthorized local request, hidden retry or unbounded evaluation | Backend secret handling, scoped approval, atomic admission and metering per attempt; no provider credentials in standard CI or public assets. |
| Uploaded files, extracted text, embeddings and local databases | Unsafe paths, malicious parser input, active content, oversized workloads, cross-base access | Bounded extraction, application-owned paths, scope checks in SQLite/Qdrant access, local storage and tombstones. Embeddings are derived private data, not anonymized data. |
| Conversations, datasets, traces and logs | Direct or indirect prompt injection, overbroad provider payloads, unintended persistence or export | Data minimization, scoped history, validated references, redaction before diagnostic persistence, no execution authority for model output. |
| Local API and jobs | Untrusted browser origins targeting loopback, unexpected host headers, excessive concurrent work | Loopback/private network binding, host/origin and request validation, queue and resource limits. |
| Build, dependencies and release artifacts | Untrusted GitHub contributions, compromised packages or actions, accidental publication | Secret-free untrusted CI, reviewed locked inputs, least-privilege deployment, artifact allowlist and explicit approval. |

Application guarantees must be demonstrated by tests of authorization, scope, egress, and persistence. Model resistance to misleading instructions and semantic grounding are probabilistic. A model's apparent compliance or refusal is not proof of a security control. A compromised host, administrator, same-user process or stolen filesystem is outside the isolation this local design provides (NFR-SEC-001, NFR-SEC-002, NFR-PRIV-001).

## 2. Credential management

- Accept operator-provided credentials only in backend environment variables or ignored local secret storage with restricted filesystem access. Use dedicated development credentials, separate from unrelated workloads, with the smallest available scope. Committed templates contain placeholders only. Never forward provider keys to the UI, embed them in bundles or recordings, commit them, or expose them to untrusted CI.
- Verify configuration presence and format locally; do not submit an automatic provider probe just to check a key. An external validation call is subject to the same authorization and metering policy as any other potentially billable call. Missing, rejected or invalid credentials fail closed with a sanitized message, no blind retry and no fallback to a maintainer key.
- Allowlist diagnostic fields and remove authorization headers, tokens, raw provider errors and sensitive values before events are persisted or exported. Use secret scanning on proposed changes and deployable artifacts, with synthetic markers to verify redaction. Ignore rules help prevent accidents but are not a security boundary.
- On routine rotation, replace the local credential, verify configuration without logging the value, and retire the old key. Suspected exposure requires immediate revocation and incident review (§10), not just replacing the local copy (FR-MODE-002, NFR-SEC-001).

## 3. Local application security

Bind host-facing services to loopback. Keep Compose-only services on a private network; do not publish SQLite/filesystem data or expose the Qdrant port beyond loopback. Use the intended UI origin or a same-origin dev proxy. Check an explicit Host allowlist before serving requests (including to defend against rebinding); reject disallowed origins and enforce same-origin protections on mutations. Use a validated browser request token or equivalent request-binding mechanism for sensitive mutations when required by the chosen transport. CORS alone does not block browser requests that could have side effects. Reads, readiness probes and preflight must not initiate paid work.

Validate API contracts server-side, including types, size, operation scope and relationship IDs. Bound body size, upload and extraction effort, context/output tokens, job queue, concurrency, retries and deadlines; reject excess work before expensive processing. Resolve selected knowledge bases and revisions server-side, filter before retrieval, and recheck visibility before returning passages, citations or artifacts. Use generated file paths under the runtime root; render Markdown and HTML through sanitized output rules with active content disabled and code escaped. Validate structured model responses against typed schemas and applicable references before use.

Loopback and browser policy reduce local exposure; they are not authentication between people or processes on the machine. No public binding, enterprise authentication, or multi-tenant isolation is assumed (FR-KB-006, NFR-SEC-001, NFR-SEC-002, NFR-PERF-001).

## 4. Document and RAG security

Validate supported format and parse under bounded time, size, page and extracted-text limits. Reject malformed, unsupported, oversize or empty documents without publishing a partial index. Store uploads by application-generated ID; treat names, archive-like content and references as metadata, never filesystem instructions. Do not execute embedded scripts, macros, markup or external references, and do not fetch linked data during extraction. Text-bearing PDFs are the initial scope; reject unsupported image-only extraction clearly.

Treat user questions, document text, history, rewrites, grades and generated answers as untrusted. Separate instructions from supplied data and limit context as defense in depth; prompt design does not eliminate injection. Bind allowed knowledge bases, revisions and filters before invoking a model, and preserve them through retries and rewrites. No model or document can grant permissions, broaden scope, authorize a network call, or spend money. Validate citation IDs and locators against the eligible supplied evidence and current visibility; reject fabricated or cross-scope IDs, and route invalid answers through the bounded workflow policy or abstain. Do not expose drafts rejected by the configured grounding check (FR-KB-002, FR-CHAT-004, FR-WF-002, NFR-SEC-002).

## 5. Privacy and data lifecycle

Keep uploads, derived text/vectors, SQLite state, histories, private datasets and exports in local runtime storage. Local operation does **not** imply local AI processing. Before enabling external processing, disclose the configured provider and what leaves the machine:

| Operation | Minimum necessary outbound data |
| --- | --- |
| Embeddings | Selected document chunks or query text; omit unrelated metadata, paths and credentials from content. |
| Generation and rewriting | Current question, limited applicable history and eligible evidence only as needed by the operation. |
| Evidence grading and grounding verification | Bounded relevant passages, question and claims or candidate answer as needed. |
| Evaluation judges | Selected case inputs, outputs, passages and reference labels required by the metric. Expected answers and source labels stay on the scoring side, never entering generation. |

Do not send unrelated corpora, entire traces, or diagnostic credentials. Redact before writing logs or traces; default diagnostics to IDs, timings, outcome codes and bounded approved fields. Apply a separate export allowlist, including metadata and excerpts. Require explicit review and publication approval independent of permission to generate the artifact.

On deletion, tombstone the source first so live retrieval and preview resolution stop; check in-flight and staged revisions to prevent resurrection. Reconcile removal of private bytes, extracted text and vector projections. Previously recorded citations may retain an allowed locator and show “source removed,” not substitute new text. Mark affected historical evaluations as referencing unavailable evidence; purge retained private excerpts or exports under the deletion policy rather than quietly treating those runs as reproducible. Local deletion cannot guarantee erasure of previously exported or externally processed copies; explain that boundary. Retention periods, treatment of backups, derived history and already-published artifacts, and deletion completion criteria remain implementation decisions (FR-KB-005, FR-TRACE-002, FR-EVAL-005, NFR-PRIV-001, NFR-REPRO-001).

## 6. Paid operation authorization

The backend requires an explicit, inspectable authorization bound to the operator's intended action or run, permitted provider/models and operation classes, selected data, maximum attempts, time window and spending ceiling. The authorization expires on completion, cancellation, expiry, or exhaustion; deny changes that would exceed scope. A configured key or positive application budget is not approval.

- **Ordinary local usage:** An informed action that clearly identifies paid behavior and its bound can authorize indexing/embedding or chat generation. It may cover query embeddings, rewriting, grading, grounding checks, regeneration and transient retries within the stated workflow and limits. Do not prompt for each internal call; do not silently add paid operations outside the grant.
- **Live LLM evaluations and real-model benchmarks:** Require explicit run approval with dataset/workload, model and judge settings, processing disclosure, and a spend bound. Re-running or materially expanding the run needs new or explicitly extended approval.
- **Development tools and Codex:** Never initiate potentially billable traffic or live LLM evaluation without explicit user approval for the run, even if a local key or application UI approval is available. In standard development and CI, use deterministic substitutes.

Every provider send, including retries, is checked against mode, approval, deadlines and spend policy at the backend adapter boundary. An unauthorized, expired or exhausted grant produces a safe rejection without provider traffic (FR-WF-003, FR-EVAL-002, FR-EXP-003, NFR-COST-001, NFR-CI-001).

## 7. Application-level spending safeguards

Enforce a configurable application budget **and** per-grant ceiling, maximum input/output tokens, evaluation batch size, workflow step and retry caps, deadline and concurrent-operation limits. Treat SDK retries as separate billable attempts unless disabled; no opaque retry path may bypass metering. Embedder, generator, rewriter, grader, verifier and judge adapters all pass through equivalent authorization and metering.

Use a versioned price schedule keyed by provider/model and billable operation, with currency, units, source, effective date and applicable fee assumptions. Estimate an upper bound from bounded input/output and applicable operation charges, not an average or presumed discount. Missing, invalid or inapplicable pricing, or a request with no enforceable usage bound, blocks admission. Record the price version for each attempt so later price changes do not rewrite history.

**Illustrative reservation lifecycle (fictional budget units, not prices):**

1. A run has 10 units available. Before an attempt estimated at at most 6 units, a short SQLite transaction checks approval, settled usage plus outstanding holds, and relevant limits, then reserves 6 against a unique attempt ID. A concurrent reservation of 5 must be denied while only 4 are free. Commit before sending; do not hold a DB transaction across network I/O.
2. A provider reports usage valued at 4 units under the stored schedule. In one transaction, settle 4 against the original attempt and release the remaining 2. Replayed completion events do not settle twice. A conclusively unsent attempt can release its hold.
3. If a request times out or is cancelled after possible submission, transport state alone does not imply zero cost. Preserve a conservative hold and record unknown usage until reliable reconciliation; do not blindly resend. Meter confirmed failed-but-billed calls and any authorized retries separately. If actual usage exceeds the estimate, record it and block further admission when the budget is exhausted.

Recover orphaned reservations conservatively after restart; expose settled estimates, outstanding holds and unknowns distinctly. Do not credit an ambiguous send as free. The **$20–$50 development API budget is a planning target, not authorization**. Estimates and application limits do not guarantee provider billing caps (FR-TRACE-003, FR-OBS-002, NFR-COST-001, NFR-REL-001).

## 8. CI/CD financial and security isolation

Standard CI runs without AI provider credentials and uses deterministic substitutes. Isolate test execution from external AI egress; allow scoped local test dependencies, detect unexpected attempts, and keep dependency acquisition separate from constrained execution. Never run untrusted pull request code with paid-resource access or promotion permissions. Authorized live evaluation, if automated later, runs separately on explicitly trusted revisions, with narrowly scoped credentials and approval; PR and Pages workflows cannot trigger it.

Use reviewed dependency lockfiles and locked installs. Review dependency and action changes, pin execution inputs, and scope workflow/job permissions to the task. Separate artifact production/verification from Pages promotion. Scan and inspect build inputs and outputs for secrets and private runtime data. Deployment consumes approved static files only and does not run inference or live evaluation (NFR-CI-001, NFR-DEPLOY-001, NFR-COST-002).

## 9. Public replay isolation

Use independent public and live entry points. Share presentation, not the backend client or secret-bearing configuration. The public entry reads only same-origin static assets from an approved manifest. It cannot reach the maintainer's local application, invoke any paid-service proxy, accept live uploads or run evaluations. Ship no credentials, live inference client, local upload, database, or private runtime artifact.

Capture actual authorized outputs locally, then allowlist fields, sanitize content and metadata, review rights and provenance, and explicitly approve the exact static recordings for publication. Clearly label replayed responses, citations, traces, evaluations and benchmark comparisons as recorded. Inspect dependency graphs, emitted assets and deployment routes; scan for secrets and run Playwright network assertions on the release artifact. Reject publication if a live path, unexpected request, private artifact or unapproved recording is found. Static isolation is structural, not a hidden button or runtime permission toggle. Preserve **$0 ongoing hosting and $0 visitor API expense** targets (FR-MODE-001, NFR-COST-002).

## 10. Incident response

Contain first, retain only sanitized evidence (time, affected revisions, request/provider IDs and observed usage), then remediate and add a regression check before re-enabling the affected path.

| Incident | Immediate containment and follow-through |
| --- | --- |
| Exposed key, suspected unauthorized activity or unexpected charges | Stop paid jobs and outbound use; revoke suspected credentials, then rotate with restricted replacement credentials. Review provider usage, app ledger, approvals and retries; reconcile unknowns and investigate scope. Remove exposure from published output and relevant repository history where appropriate. **History removal does not replace revocation.** |
| Sensitive public artifact | Withdraw affected output and block promotion; inspect mirrors/caches where practical, assess exposure, and notify affected parties as appropriate. Correct the sanitization or approval gap and reverify the exact replacement build. |
| Malicious document behavior | Stop affected jobs, quarantine/tombstone the document and exclude derived content from reads and exports. Review parser, rendering, model and transport evidence; rebuild affected projections and add a controlled fixture regression. |
| Compromised dependency or action | Disable affected jobs or releases and isolate affected installs; determine which artifacts and credentials were reachable. Rotate affected secrets, adopt a reviewed dependency revision, rebuild from trusted inputs and verify against the failure mode. |

## 11. Security acceptance criteria

All checks are **planned**. Record requirement IDs, tested revision, scenario, evidence and result per [test strategy](TEST_STRATEGY.md). Required controls must pass at their gate, not be deferred to the portfolio release.

| Gate | Required evidence | Requirements and planned verification |
| --- | --- | --- |
| Before the first potentially billable call, including a validation probe or MVP embedding | Backend-only BYOK credentials; explicit bounded approval; intended payload disclosure; applicable versioned price and hard input/output limits; atomic reservation and attempt accounting; deadline, retry and concurrency controls; conservative reconciliation; safe denial with no transport send; blocked paid paths in standard tests. | FR-MODE-002, FR-WF-003, FR-OBS-002, NFR-SEC-001, NFR-COST-001, NFR-PRIV-001, NFR-CI-001. Test strategy §§13–14, 18: credential, mock-ledger race/timeout, denial and egress checks. |
| Before processing user uploads | Local API protection, bounded extraction, safe paths and rendering, scope and citation checks, no active content or embedded network fetch, redaction, tested deletion/reindex recovery. | FR-KB-002, FR-KB-005, FR-KB-006, FR-CHAT-004, NFR-SEC-002, NFR-REL-001, NFR-PRIV-001. Test strategy §§4, 7, 13: controlled fixtures and cross-store faults. |
| Before live evaluation | First-call controls also apply to judges; explicit trusted-run approval, reviewed dataset and outbound payload, batch/attempt limits and no expected labels in generation; separate standard CI. | FR-EVAL-001, FR-EVAL-002, NFR-COST-001, NFR-CI-001, NFR-REPRO-001. Test strategy §§8, 14, 18: preflight, leakage and budget tests. |
| Before public demo publication | Independent static build, approved provenance and sanitization, bundle/asset/secret inspection, allowed requests only in browser tests, and no live paid capability. | FR-MODE-001, NFR-COST-002, NFR-DEPLOY-001. Test strategy §17: release artifact and replay checks. |
| Final portfolio release | Retest boundaries with advanced correction, verification and experiment workflows enabled. Review redacted diagnostics, fault recovery, spend and usage attribution, and release artifact isolation. Check the incident procedures against representative failure scenarios. | FR-WF-002, FR-TRACE-002, FR-TRACE-003, FR-EXP-003, NFR-REL-001, NFR-TEST-001. Test strategy §§6, 12–20: graph, security, resilience and acceptance evidence. |

**Proposed defaults:** loopback/private services; paid egress disabled until authorized; no auto-retry for ambiguous sends; minimal diagnostic content; approved-assets-only public builds. **Open decisions:** concrete host/origin/request-binding configuration; resource and budget values; retention and backup/deletion rules; pricing refresh and unresolved-hold review; artifact review roles and approval record format. Validate those choices before the corresponding gate. No provider capability, current price, or security test result is asserted by this specification.
