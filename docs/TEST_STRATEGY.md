# RAG Forge — Testing and AI Evaluation Strategy

**Status:** Phase 0.4 plan. All scenarios and release checks below are planned, not executed. The [requirements](REQUIREMENTS.md) define acceptance behavior; the [architecture](ARCHITECTURE.md) defines the boundaries under test. This strategy preserves the domain-agnostic product direction in the [README](../README.md) and the safeguards in the [repository instructions](../AGENTS.md).

## 1. Testing objectives and principles

Verify software contracts deterministically; measure real retrieval and generation quality separately. Prioritize failures that could expose private data, spend money, serve stale evidence, run indefinitely, or mislead users about an answer's grounding. Cover each invariant at the cheapest reliable layer; reserve end-to-end checks for behavior that crosses meaningful boundaries. Substitute external dependencies by default, isolate state and time, and tie evidence to stable requirement IDs and reproducible run inputs. Separate tuning data from held-out cases and scoring data from generation inputs. Neither a mock nor a passing judge score proves factual accuracy. No paid request or live LLM evaluation may run without explicit authorization.

Use **passed**, **failed**, **skipped** (intentional, with reason), **blocked** (missing prerequisite or authorization), and **not run** (no execution). Record the test or procedure, requirement IDs, software revision, environment, evidence and outcome. Do not count skipped, blocked, or not-run checks as verified.

## 2. Traditional automated testing

| Layer | Dependencies and execution | Representative purpose and scenario |
| --- | --- | --- |
| Pytest unit | Pure functions, substitutes and controlled clock; default fast profile | Validate chunk boundaries, score fusion, citation rules, budget math and state-transition guards. |
| Pytest integration | Real temporary SQLite/filesystem and isolated local Qdrant, fake providers; dedicated profile | Prove index visibility and recovery across stores, request persistence and provider replacement. |
| Pytest API contracts | In-process FastAPI with injected services or temporary stores | Check validation, typed response/error shapes, scope, status, pagination, accepted job references, cancel and stream events. |
| Frontend components | Lightweight DOM-rendering tests with typed fixture adapters; choose library during scaffolding | Assert labels, keyboard interactions, unavailable usage, safe code rendering and provisional-to-terminal presentation without a backend. |
| Playwright UI | Live UI with interceptable mock API or public static build | Exercise navigation, loading/empty/error/accessibility states, traces and evaluation views, and replay network isolation. |
| End-to-end | Local UI + API + SQLite + Qdrant with deterministic providers; small smoke suite | Upload, index, select a base, ask, inspect citation/trace; run a tiny eval and inspect its report. Keep permutations below browser level. |
| Persistence/config/migrations | Temporary DBs, versioned upgrade fixtures, isolated environment and local files | Test uniqueness, transactions, invalid/incompatible config, safe defaults, prior-schema upgrades, preserved data and references, startup behavior after interrupted migration, and no credential exposure. |

## 3. Testability and dependency substitution

Inject deterministic embedding vectors by input, scripted generation including streaming deltas and failures, fixed retrieval lists, rank/grade fixtures, and scripted judge results via the application contracts. Assert calls, inputs, outputs and budgets, including that forbidden calls did not occur. A controllable clock drives deadlines, timestamps and rate-limit scenarios without real sleeps. Use per-test temporary databases and files, unique Qdrant collections with scoped teardown, fixture-backed documents, synthetic usage/pricing schedules and failures injected at commit, point write, file handoff and provider boundaries. Intercept or block network traffic in tests; allow only explicitly scoped local test dependencies. Contract-check substitutes against application-owned result shapes so they do not hide integration errors. Mock runs verify wiring and recovery, not live model accuracy or provider latency.

## 4. Document ingestion testing

| Scenario | Planned assertion |
| --- | --- |
| Accepted formats and provenance | Text-bearing PDF, TXT, Markdown and HTML fixtures yield expected normalized content, stable identifiers and source locators; manifests pin source, version, digest, license and attribution, with ineligible sources excluded. |
| Rejection and limits | Malformed, unsupported, empty and image-only PDF inputs never become ready; image-only PDFs produce the deferred-OCR status. Test upload/page/text/time bounds at and just beyond the limit; unsafe filenames cannot escape the generated storage root or dictate paths. |
| Identity, chunking and compatibility | Identical bytes in one base do not create duplicate indexed documents; the same upload to a second base remains isolated. Hand-check chunk size/overlap, metadata, extraction status and embedding fingerprint/dimension validation. |
| Interrupted indexing | Inject failures at file staging/rename, SQLite intent/activation and Qdrant write/visibility boundaries, including interruption after the last point but before activation. Verify legal status transitions and no partial revision becomes active; restart and retry reconcile orphan files/points without duplicate visibility or duplicate ambiguous paid calls. |
| Reindex and deletion | Failed reindex retains the previous valid revision; successful reindex switches readers atomically at the active pointer. Delete during concurrent read/rebuild, verify tombstones suppress eligible retrieval and previews, restart cleanup idempotently and verify the other base is unchanged. |

## 5. Retrieval testing and evaluation

Use fixed vectors for semantic search, exact terms for keyword search, and deliberately divergent branch ranks for hybrid. Check branch-local prefilters (metadata, base, revision), candidate depth before fusion and Top-K afterward, result deduplication by chunk ID, stable ties, score-stage labels, and refusal of incompatible dense profiles. Verify reranking can change order, grading removes rejected passages, and selection deduplicates and respects context tokens after prompt/output reservations. Script weak evidence and query rewriting; verify corrective retrieval retains filters and scope. Keep retrieval and ranker scores distinct from evidence sufficiency, never probability labels.

**Hand-calculated fixture (test data, not a result):** use RRF(k=10), summing 1/(10 + rank) over branches with 1-based ranks and no contribution for a missing item. Dense ranks A, B, C; keyword ranks B, A, D. A and B both score 1/11 + 1/12; C and D both score 1/13. A proposed ascending chunk-ID tie-break yields A, B, C, D, and K=2 yields A, B. Test reduced branch depth independently of K. With gold sources S1 and S2, if A and B both point to S1, source Recall@2 is 1/2, not 2/2.

- **Source Recall@K (primary):** distinct annotated source IDs represented by the first K ranked *chunks*, divided by distinct annotated source IDs. Multiple chunks from one source count once. Missing or empty positive reference labels make positive-retrieval recall inapplicable; handle expected abstentions separately.
- **Chunk Precision@K:** count unique judged-relevant chunk IDs among the first K chunk slots, divided by K; shorter output has empty, nonrelevant slots. Use only for cases with adequate chunk relevance labels over returned items; unknown labels are not negative evidence. For source precision, first collapse to unique ranked sources and define it as a separately named metric over source slots.
- **MRR@K (optional):** mean of 1/rank of the first relevant result, or zero when none is found by K, over cases with positive reference labels. Specify whether rank is a chunk slot or a deduplicated source slot; do not compare across granularities.

All are unitless in [0, 1]. Record K, relevance identity, index/chunk version, filtering and applicability. Recompute chunk-level annotations or mark comparisons inapplicable after rechunking; stable source labels can still support comparable source recall.

## 6. LangGraph workflow testing

Unit-test each node's typed input/output, scope propagation, sanitized observations and errors; unit-test route predicates and state validation. Graph tests assert exact stage sequence, terminal event and persisted outcome. Representative matrix (P prepare, R retrieve/select, G grade, W rewrite, A answer, V verify):

| Initial condition | Mocked outcomes | Expected path | Terminal |
| --- | --- | --- | --- |
| Baseline; enough evidence | R adequate; A cites eligible passages | P → R → A | Completed, unverified |
| Baseline; weak evidence | R inadequate | P → R | Abstained |
| Advanced, correction available | First G weak; W improves query; second G adequate; V passes | P → R → G → W → R → G → A → V | Completed, check passed |
| Correction exhausted | All grades weak | P → R → G → bounded corrections | Abstained |
| Advanced, adequate first pass | G adequate; V passes | P → R → G → A → V | Completed, check passed |
| Grounding fails, then recovers | V rejects draft, regenerated answer passes; separately test V requesting new evidence | A → V → A → V or V → W → R → G → A → V | Completed, check passed |
| Persistent unsupported output | V rejects every permitted draft | Bounded A/V loop, no accepted draft | Abstained |
| Provider failure | Hard failure, or transient failures through configured attempts | Stop at failing stage after allowed attempts only | Failed |
| Deadline, cancel or step limit | Fake clock expiry; cancellation during submission or node execution; exhausted graph steps | Guard prevents additional work; late output ignored | Failed on deadline/step guard; cancelled on cancellation |
| Spend rejection or invalid transition | Ledger denies admission; separately introduce illegal state/edge | No further provider call; safe reason recorded | Failed |

Count attempts at graph, provider adapter and actual test transport layers. Test retries with SDK retries disabled or explicitly included in the cap; verify counters are charged before retry edges, the same deadline governs all attempts, and one reservation exists per potentially billable send. Test cancellation versus completion races, no nonterminal loop, and no duplicate terminal artifacts after recovery. Content retry exhaustion abstains; operational exhaustion is a failure, not evidence insufficiency.

## 7. Chat and streaming testing

Verify grounded contract outputs with eligible citation IDs, locators and passage previews; reject unknown, stale or cross-scope references. Test selected base combinations, bounded follow-up history in the right conversation, no unrelated history or prior evidence overriding current scope, feedback association, and latency/usage including unknown values. Component/browser coverage checks Markdown sanitation and escaped code, no unsafe rendering, and distinct empty/loading/error states.

Assert versioned stream envelopes and monotonically increasing sequence, progress before completion, correct delta assembly when verification is off, one terminal signal, and persistence before terminal emission. Check provisional, completed/unverified, check-passed, incomplete, failed, cancelled and abstained presentations. With verification enabled, reject drafts at the graph gate and assert they are absent from all visible answer events and completed messages; progress is safe and prompt. A passed grounding check is not a guarantee of factual correctness. Simulate disconnect/reconnect to durable status, explicit cancellation and late provider results; do not show partial content as complete. No private reasoning appears in events.

## 8. Golden evaluation datasets

Use real, approved, versioned technical documentation for the default evaluation corpus; retain small synthetic fixtures for edge conditions, adversarial checks and controlled ranking. The evaluation approach applies to other domains unchanged. Target approximately **10–20 reviewed cases initially**, expanding toward **50–100 meaningful cases** for the portfolio release. These are planning ranges, not sample-size claims or gates by themselves.

| Record | Fields and validation |
| --- | --- |
| Dataset snapshot | Immutable dataset ID/version, corpus version, split assignment, provenance and review metadata; validate schema, uniqueness, compatible sources and diff before promoting. |
| Case | Stable case ID; question and optional conversation history; expected answer or expected abstention; expected source IDs; optional annotated relevant passage IDs tied to an index/chunk revision; selected KBs; corpus version reference; category/tags; human review status. Preserve lineage when correcting a case in a new version. |

Include direct factual, cross-document discovery, exact terminology, multi-source synthesis, version-specific, unanswerable, follow-up, knowledge base isolation and adversarial cases. Human reviewers validate source support, ambiguity and expected outcomes; AI-drafted cases are candidates only until reviewed. Keep related question variants together when splitting development/tuning and held-out cases. Tune retriever, prompts and thresholds on development/calibration data, not held-out answers. Restrict held-out scoring payloads to evaluation, record version/access, and retire or refresh cases exposed through analysis or public replay before treating them as held out again. Tests inspect captured generation inputs for leakage: expected answers, labels, and expected sources never enter generation, retrieval filters or query preparation.

## 9. AI evaluation metrics

DeepEval supplies applicable judge-based assessment through a replaceable adapter. Persist raw result, method/version, score direction, applicability and rubric; use documented normalized scales when converting. Custom deterministic metrics cover ranking, source/reference integrity, labeled abstention and usage. Where semantic assessment is necessary, use reviewed rubric-based outputs, not exact wording matches. The normalized scores below are proposed reporting contracts, not universal library behavior or passing thresholds.

| Metric | Inputs and calculation | Range, applicability and interpretation |
| --- | --- | --- |
| Answer correctness | Answer, question, expected facts; human or judge rubric for factual agreement and material omissions. | [0,1], higher better; answerable labeled cases. Reference answers may omit acceptable variants. |
| Answer relevancy | Question and answer; rubric scores focus and coverage of the ask. | [0,1], higher better; substantive answers. Relevant does not mean true or supported. |
| Faithfulness | Decompose answer into checkable claims and judge support in supplied context; supported claims / assessed claims. | [0,1], higher better; defined for assessable claims; claim segmentation and judge errors matter. Not independent truth. |
| Contextual precision | Ranked evidence and relevance labels; relevant passages / returned passages, with depth and identity recorded. Optional rank-weighted/judge variants are named separately. | [0,1], higher better; annotated or clearly judge-labeled; empty retrieved set is unavailable for this ratio, with recall reported separately where applicable. |
| Contextual recall | Required evidence items and supplied context; items materially covered / required items. Use annotations or judge-based coverage of reference facts, labeled separately. | [0,1], higher better; nonempty reference evidence; incomplete gold labels limit interpretation. |
| Retrieval Recall@K | Ranked chunks and distinct gold source IDs; source hits / gold sources, as in §5. | [0,1], higher better; tests retrieval coverage, not answer support. |
| Citation reference validity | Resolved and in-scope citations with correct locators / citations emitted; report expected-source matches separately. | [0,1], higher better; no citations means undefined ratio; missing required citations fail a separate contract. Valid references do not establish claim support. |
| Semantic citation support | Answer claim–citation pairs and resolved passages; supported pairs / eligible pairs assessed by human or judge. | [0,1], higher better; uncited claims tracked separately; invalid references are reported by validity checks, not assumed supportive. |
| Unsupported claim rate | Unsupported or contradicted checkable claims / assessed claims against allowed context; report unclear/unassessed claims and denominator. | [0,1], lower better; no assessable claims is inapplicable; splitting and judging claims can shift the estimate. |
| Abstention accuracy | Correct answer-vs-abstain decisions / labeled cases with valid outcomes. | [0,1], higher better; show false abstentions and missed abstentions separately, along with operational failures and coverage. |
| Response latency | Monotonic elapsed time from accepted request to terminal state; also record time to first progress/text and stage durations as applicable. | Nonnegative duration; compare like workloads, modes and terminal outcomes. |
| Token consumption | Provider-reported input/output counts by operation and attempt; label estimates and unavailable counts. | Nonnegative counts or unknown; provider counting and cached usage can differ. |
| Estimated API cost | Sum applicable token/operation quantities × versioned prices, including retries; distinguish settled estimates and unknown holds. | Nonnegative currency estimate or unknown; not an invoice or a guaranteed cap. |

Case outcome rules: **fail** on evaluated mandatory failure; **pass** only when all applicable mandatory metrics ran and met gates; otherwise **not scored** with reason. Legitimately **inapplicable** metrics are excluded with an explicit rule; **skipped**, **unavailable** and **errored** mandatory metrics leave incomplete cases, not implicit passes. A no-applicable-metrics case is not scored. Report pass/fail among adjudicated cases plus pass count over the entire planned population, scoring coverage, and counts for each missing status. Metric averages use assessed values with their own denominator; display missingness and block required release evidence when coverage is insufficient. Proposed gates are provisional until calibrated on authorized evidence.

## 10. LLM-as-a-judge reliability

Version the model identifier, rubric, instructions, scoring implementation and generation settings. Calibrate on human-reviewed examples across categories, including ambiguous and negative cases. Compare per-metric human/judge ratings and gate disagreements, investigate effects of paraphrasing, answer length, position/order, model preference and irrelevant stylistic cues, and record adjudication rather than silently correcting scores. Repeat a selected sample of stochastic assessments when variability affects a decision; report repeats, spread and invalid runs without cherry-picking. Use paired comparisons and calibrated tolerance bands; send borderline or high-risk cases to human review. Recalibrate after material model, rubric, provider configuration, scoring or dataset-distribution changes. A grounded but incorrect answer can be faithful to a flawed source and fail correctness; a correct but unsupported answer can pass correctness and fail faithfulness or citation support.

## 11. AI regression testing

Create an authorized, reviewed baseline from immutable dataset/corpus, index fingerprints, effective config, model and judge/rubric IDs, software revision and scoring conditions. Evaluate candidates against those same inputs except for declared changes. Report paired per-case regressions and gains by category and metric, aggregate deltas, comparable-case counts, missing results and reproducibility manifest. Incompatible runs may be shown as reference but do not establish regressions. Run deterministic invariants as hard CI failures. For probabilistic findings, use configurable and calibrated tolerances, inspect borderline cases and variation, and require human review for material regressions or insufficient evidence. Required missing results reduce coverage and can block acceptance; do not silently drop them from the report. Export baseline/candidate IDs, policy version, affected cases, metrics, trace references and disposition. Never use a single score as proof of overall reliability.

## 12. Experiment and benchmark verification

Compare dense semantic, exact keyword, hybrid and hybrid with reranking on one corpus and dataset. Compare baseline RAG and corrective LangGraph RAG using matched conditions; vary chunk size, Top-K, embedding profile or generation model as declared factors, ideally one at a time outside explicitly multi-factor experiments. Freeze dataset/corpus versions, scoping, metric definitions, judge parameters, unrelated model settings, workload, environment, cache/warm-up and concurrency. Verify effective settings match run snapshots; reindex or resolve a compatible revision for index-time changes, and confirm query-time changes do not rebuild unnecessarily. Verify experiment views and exports reproduce per-case and aggregate values. Report quality, latency, tokens and estimated cost together; flag confounds, unsupported settings and unavailable usage. Advanced approaches can cost more or score worse; repeatable inputs do not imply identical stochastic outputs.

## 13. AI security and adversarial testing

Use synthetic secret markers and controlled local fixtures, never real credentials or private data. Scenarios and acceptance focus on defensive outcomes:

| Threat | Planned check |
| --- | --- |
| Direct injection, indirect document instructions and attempted prompt extraction | Assert adversarial inputs cannot grant privileges, change KB scope, make unauthorized provider calls or expose protected markers. Review model refusal and instruction adherence separately as probabilistic behavior. |
| Scope and sensitive-output leakage | Check out-of-scope IDs and bytes do not appear in candidates, citations, traces, logs, errors, exports or replay data. Inspect redaction with canaries, including provider metadata. |
| Unsafe HTML/Markdown and malicious document content | Parsing and rendering fixtures must not execute active content, fetch linked resources, read unrelated files or persist unsanitized evidence into public output. |
| Oversized requests, exhaustion and retry amplification | Verify byte/context/output, queue, time and attempt limits under pressure; prove refused work cannot escape scope or trigger a paid attempt. |
| Unauthorized provider or public functionality | Missing approval or incorrect mode prevents any provider send, regardless of model output. Public replay exposes no live capability (§17). |

Enforce security at application, storage and transport boundaries, not by assuming model obedience. A probabilistic judge or refusal is not evidence that access controls hold.

## 14. Cost control and financial safety testing

Use synthetic pricing, credentials, usage counters and controlled clocks. Verify missing/invalid credentials and invalid/missing pricing reject paid admission or yield safe provider errors without fallback to an owner's key. Exercise exact token and evaluation batch boundaries. Compare estimates against hand calculations, then test insufficient budget and simultaneous reservations where combined work would exceed headroom. Assert no transport calls for denied work; every allowed attempt reserves before send and has a unique ledger identity.

Reconcile ordinary success, known zero-charge failures and usage-bearing errors; cancellation after submission can still incur usage. Ambiguous sends or unknown usage retain a conservative hold, cannot be treated as free and must not be retried automatically. Verify duplicate completion/reconciliation, process restart, and retries neither double-count an attempt nor omit paid work. Assert that standard tests and CI use no AI credentials and block unintended egress even if a wrong adapter is wired. The **$20–$50** planning target is not authorization. Reservation and reconciliation are application safeguards, not guarantees about provider billing.

## 15. Performance and resilience testing

Use lightweight Locust profiles against loopback with deterministic providers: browse metadata/readiness; query retrieval and full chat with fixed request mixes; ingest large bounded fixtures; and vary concurrency to exercise backpressure and queue/resource limits. Capture API, retrieval and end-to-end latency (P50/P95/P99 with method and sample size), throughput, outcomes and queue saturation. Record workload, arrival/concurrency profile, environment, warm-up, cache state, sample size, configuration and software/index revision. Separate timeouts and errors from successful response latency; avoid interpreting unstable tail percentiles from tiny samples. No numerical target or measured baseline is asserted here. Real-model performance requires separate explicit authorization.

Inject provider deadlines and rate limits, SQLite contention/unavailability, Qdrant outage and interrupted jobs. Verify status, bounded retries, admission denial/backpressure, cleanup and recovery after dependencies return; incomplete work is never active or reported complete. Assess repeatable bottlenecks before proposing targets.

## 16. Observability and evaluation dashboard testing

Replay known mixed-outcome fixtures and assert unique request/trace IDs, node order, route/attempt counts, timing and operation-level token/cost attribution (including missing usage). Cross-check aggregate counts, latency windows, per-operation cost totals, retries and denominators by hand; unknown differs from zero. Inspect stored and exported records for pre-persistence redaction and observable behavior only. API/component tests reconcile pass/fail totals and unscored cases; Playwright opens expected versus actual answers, retrieved passages and failed metrics, checks historical comparisons and exports. Failure hypotheses must link to supporting evidence and be labeled as hypotheses unless evidence establishes the cause. Test incompatible comparisons, unavailable values and diagnostic omissions explicitly.

## 17. Public demo isolation testing

Build live and public entries separately. Inspect the public dependency graph, emitted assets (including metadata/maps if emitted), deployment configuration and static asset allowlist: no live adapter, inference client, credentials, callable paid-service proxy, private runtime directories or unapproved assets. Verify a provenance manifest and approval for recordings from actual executions: responses, citations, traces, evaluation results and benchmark comparisons. Fixture builds can verify the gate but cannot substitute for authentic release evidence.

Run representative Playwright replay flows on the exact static release artifact, including navigation, bundled data loading and unavailable actions. Assert recorded labels, allowed same-origin static requests only, no inference or live backend requests and no unexpected traffic. Fail artifact or release verification on any live path or sensitive marker. Bundle and hosting inspection establish structural incapability, while browser assertions verify observed flows; neither merely hides controls in the UI. Public hosting and visitor API expense targets remain **$0**.

## 18. Test execution and CI/CD strategy

| Profile | Execution and boundary |
| --- | --- |
| Fast local | Unit, contract and frontend component checks with substitutes and no external AI access. |
| Standard pull request | Lint/type checks, fast suites, deterministic integration and security smoke; isolated services and locked dependencies; no AI credentials or paid calls. |
| Deterministic integration | Temporary DB/files and scoped local Qdrant, deterministic provider and judge fixtures; can run focused locally and in CI. |
| UI automation | Playwright on fixture API/local stack and static replay; small PR smoke, wider suite as changes warrant. |
| Security | Controlled defensive fixtures, redaction, isolation, egress and financial boundary checks; include high-risk checks in PR verification. |
| Local performance | Opt-in Locust against deterministic services, no external provider access. |
| Authorized live AI evaluation | Separate trusted revision and operator approval tied to dataset, models, processing and bounded spend; never triggered by untrusted PR code. |
| Authorized real-model benchmark | Separate approval for workload and spend; record environment and actual results; no automatic scheduling or PR execution. |
| Public demo release | Verify sanitized approved artifacts, isolation and exact static output before Pages publication; does not invoke models. |

Standard runs should inject substitutes and install a deny-by-default outbound boundary during test execution, allowlisting only the local API/Qdrant or static asset server as necessary. Browser interception records attempted requests; a backend transport guard and isolated execution network prevent escaping real calls even if intercepted code is bypassed. Verify the guard using a harmless controlled denied destination without contacting an AI provider; treat unexpected attempts as failures. Keep dependency acquisition separate from the constrained execution step. Live authorization is explicit and separate; do not supply live credentials to untrusted PR workflows. This document creates no CI/CD implementation.

## 19. Test organization and traceability

Proposed layout follows the architecture: **backend/tests/** for Pytest unit, API, integration, workflow, persistence and evaluation-contract suites; **frontend/tests/** for component and Playwright suites; **tests/performance/** for Locust; **tests/fixtures/** for synthetic documents, corpus snapshots, transport and usage fixtures. Curated golden datasets belong in **data/evaluation/**, approved corpus inputs/manifests in **data/corpus/**, and reviewed replay artifacts in **artifacts/public/**. Runtime outputs remain ignored. Name tests behavior-first (for example, *test_failed_reindex_keeps_active_revision*), associate requirement IDs in suite documentation or test metadata, and use focused profile markers such as unit, integration, workflow and security. Opt-in live and performance profiles are excluded from default runs. Reuse small fixtures only where their intent is clear.

**Initial verification matrix — all planned.** Suite and procedure names below are prospective. A release evidence record should include requirement ID(s), suite/scenario or procedure, revision, profile and manifest where relevant, result, artifact reference, and owner/date for human review. Link implementation work to the same requirement IDs. Group variants within suites rather than creating speculative case inventories.

| Requirements | Planned suite or procedure and eventual acceptance evidence |
| --- | --- |
| FR-KB-001 | Corpus rights/provenance review and packaged corpus manifest checks (§4). |
| FR-KB-002, FR-KB-003, FR-KB-004 | Ingestion API/integration: accepted/rejected fixtures, chunk expectations, duplicate checks, status and inspectable index evidence (§4). |
| FR-KB-005, FR-KB-006 | Lifecycle fault injection and multi-base search: staged publication, tombstones, recovery and isolation (§4–5). |
| FR-KB-007 | Optional connector fixtures and public-source acquisition/provenance review. |
| FR-CHAT-001, FR-CHAT-002, FR-CHAT-003, FR-CHAT-004, FR-CHAT-005 | Chat contract and Playwright evidence: answer/abstain, streaming, scoped history, citation previews, feedback and usage (§7). |
| FR-RAG-001, FR-RAG-002 | Retrieval/ranking fixtures and scoped integration, hand-calculated RRF, Top-K and score metadata (§5). |
| FR-RAG-003, FR-RAG-004 | Stage substitutes and graph tests: reranking, grading, token-bounded context and scoped correction (§5–6). |
| FR-RAG-005 | Shared LangChain adapter integration with deterministic substitutes and boundary review (§3, §6). |
| FR-WF-001, FR-WF-002, FR-WF-003 | Node and transition matrix, provider attempt counts, terminal state and persisted outcome evidence (§6). |
| FR-TRACE-001, FR-TRACE-002, FR-TRACE-003 | Trace integration and inspector checks: event sequences, safe excerpts, rewrites, attempts and attributed usage (§16). |
| FR-EVAL-001, FR-EVAL-002 | Dataset lifecycle/review and batch contract tests, deterministic scorer and mocked DeepEval evidence (§8–9). |
| FR-EVAL-003, FR-EVAL-004 | Hand-checked retrieval/citation scores, abstention/adversarial cases, judge calibration and authorized real evaluation evidence as applicable (§5, §9–10, §13). |
| FR-EVAL-005 | Paired-run regression and export checks with run metadata and missingness (§11). |
| FR-DASH-001, FR-DASH-002, FR-DASH-003 | Component/browser checks against established outcomes, linked hypotheses and comparable/noncomparable history (§16). |
| FR-EXP-001, FR-EXP-002, FR-EXP-003 | Config round-trip, compatibility/reindex tests, matched runs and export validation (§12). |
| FR-OBS-001, FR-OBS-002, FR-OBS-003 | Fixed-event aggregation, ledger reconciliation and redacted historical logs/views (§14, §16). |
| FR-MODE-001 | Approved recording provenance, static bundle and Pages review, Playwright replay egress evidence (§17). |
| FR-MODE-002 | Local BYOK configuration/adapter tests, missing and invalid credential handling, public absence checks (§14, §17–18). |
| FR-MODE-003 | Optional local-provider contract and explicit no-hosted-fallback/network verification. |
| NFR-SEC-001, NFR-SEC-002 | Controlled adversarial, validation, scope, rendering, redaction and artifact reviews (§4, §13, §17). |
| NFR-REL-001 | Cross-store fault injection, graph bounds and resilience/restart tests (§4, §6, §15). |
| NFR-PERF-001 | Resource limit tests and documented Locust workload and measurement artifact (§15). |
| NFR-COST-001, NFR-COST-002 | Ledger concurrency/unknown usage tests and public build/network and hosting cost review (§14, §17). |
| NFR-PRIV-001 | Provider disclosure review, intercepted-payload inspection, local storage and publication boundary checks (§3, §13, §17). |
| NFR-MAINT-001, NFR-TEST-001 | Architecture/API contract review, static checks, dependency substitution and verification inventory audit (§2–3, §19). |
| NFR-CI-001 | Isolated credential-free PR execution evidence, denied egress check, and separate review of trusted live authorization (§18). |
| NFR-DEPLOY-001 | Fresh checkout and locked setup review, later local Compose smoke, static deployment verification (§17–18). |
| NFR-REPRO-001 | Dataset/corpus/config/model snapshot inspection and deterministic rerun plus benchmark manifest review (§8, §11–12). |
| NFR-UX-001 | Keyboard/focus walkthrough and component/Playwright checks for understandable loading, empty, error and unavailable states (§2, §7, §16). |

## 20. Release acceptance and phased testing

| Stage | Entry criteria | Exit criteria |
| --- | --- | --- |
| First working MVP | Minimal ingestion, Qdrant retrieval, shared generation and API contracts available with deterministic providers. | Verify upload/index/query and citation/abstention contracts, scope and basic failure handling. A reproducible smoke workflow passes with no paid traffic. Do not claim complete Core or measured model quality. |
| Complete Core | MVP verified; Core requirements implemented, approved corpus and reviewed initial golden snapshot available, release evidence plan agreed. | All Core acceptance behaviors have traceable evidence, including deterministic CI, safe local deployment, streaming, evaluation/dashboard, tracing and cost safeguards. Verify public isolation and authentic approved recordings, including a benchmark comparison produced by a documented procedure if interactive experiments are not shipped. Missing required evidence blocks the claim. |
| Final portfolio release | Core accepted; advanced corrective workflows and experiments available; held-out dataset, comparison protocol and explicit authorization for real runs in place. | Verify all Advanced acceptance behaviors, bounded correction/regeneration, security and resilience regressions, and public isolation on the release artifact. Record meaningful real evaluation and fair benchmark comparisons, limitations and reviewed regressions; publish only approved evidence. |
| Optional capabilities | Explicit scope decision and applicable requirements selected. | Validate connector rights, ingestion and provenance or local model contracts and no paid fallback as applicable. Do not gate the portfolio release on unselected options. |

Decide during implementation: the frontend component runner, case split and reviewer process, calibration sample and tolerances, benchmark workload and measured baselines, exact profile placement and fixtures, and any later OCR acceptance criteria. Use risk and evidence to decide release readiness, not an arbitrary code coverage percentage. No tests, evaluations or benchmarks have been run for this documentation phase.
