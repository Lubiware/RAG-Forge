# RAG Forge — Product and System Requirements

**Status:** Phase 0.2 specification. Requirements describe intended behavior, not implemented or validated capabilities.

## Product vision and problem statement

**Build. Evaluate. Observe. Optimize.** RAG Forge is an open-source, domain-agnostic platform for engineering and improving retrieval-augmented generation (RAG) systems. A plausible answer alone does not show whether retrieval found the right evidence, the answer stayed grounded, or a configuration change improved quality at an acceptable cost. RAG Forge must make those questions answerable through citations, observable workflow execution, and repeatable comparisons. Bundled technical documentation is a demonstration corpus, not a limit on supported domains.

### Product objectives

- Deliver grounded conversations over selected knowledge bases and abstain when evidence is insufficient.
- Make retrieval, workflow decisions, failures, latency, usage, and estimated cost inspectable.
- Detect regressions with human-reviewed datasets, deterministic checks, and qualified judge-based assessments.
- Compare configurations using recorded inputs and repeatable methods rather than anecdotal answers.
- Offer a useful public replay without paid visitor requests, while enabling local live work with user-supplied credentials.

### Intended users

- **RAG engineers** building and tuning ingestion, retrieval, and generation workflows.
- **AI quality engineers and evaluators** maintaining golden datasets, investigating failures, and comparing runs.
- **Local operators** querying and inspecting their own document collections.
- **Public visitors** exploring recorded product behavior without credentials or live execution.

### Representative end-to-end use cases

| Use case | Flow and expected outcome | Requirement families |
| --- | --- | --- |
| UC-01: Query local documents | Create a knowledge base, upload supported files, inspect indexing status, select one or more bases, ask a question and follow-up, and inspect citations or receive an explicit abstention. | FR-KB, FR-CHAT, FR-RAG, FR-WF, FR-MODE |
| UC-02: Diagnose a failed answer | Open the request trace, inspect ranked passages, routing, retries, and timings, then distinguish an evidence gap from a generation failure using recorded artifacts. | FR-RAG, FR-WF, FR-TRACE, FR-OBS |
| UC-03: Evaluate a change | Import a reviewed golden dataset, run a baseline and candidate, compare metric and case-level results, inspect regressions, and export the report with run provenance. | FR-EVAL, FR-DASH, FR-EXP, NFR-REPRO |
| UC-04: Explore the public demo | Open the static demo, replay a recorded conversation and inspect its citations, trace, evaluation results, and benchmark comparison. No live execution is available. | FR-MODE, NFR-COST, NFR-DEPLOY |
| UC-05: Respond to a provider failure | A local request encounters a timeout or reaches its budget; work terminates within configured limits, records observable failure details, and presents a recoverable error without exposing secrets. | FR-WF, FR-TRACE, FR-OBS, NFR-REL, NFR-COST |

## Functional requirements

### Knowledge base management

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-KB-001 | Ship a versioned demonstration knowledge base of technical documentation for the technologies used by RAG Forge, with provenance, licensing, and attribution. | Core | Each bundled source has a stable identifier, upstream source reference, version or revision, and license and attribution record; an unapproved redistribution source is excluded. | Review the corpus manifest, source licenses, and packaged content. |
| FR-KB-002 | Let users create knowledge bases and upload PDF, TXT, Markdown, and HTML documents for validated text extraction. | Core | Valid fixtures in all four formats produce inspectable text; malformed, unsupported, or empty inputs receive an actionable status and are not queryable as indexed content. | Ingestion integration tests with valid and invalid fixture files. |
| FR-KB-003 | Chunk documents with configurable size and overlap, generate embeddings, index vectors, and expose document metadata and indexing status. | Core | A valid settings change produces the expected chunk boundaries; a successful job makes vectors searchable and exposes source metadata and status; a failed job does not appear ready. | Deterministic chunk tests and indexing integration tests using fixed embeddings. |
| FR-KB-004 | Detect duplicate documents within a knowledge base and allow users to inspect documents and their chunks. | Core | Re-uploading an identical document to the same base reports the duplicate without creating searchable copies; document and chunk views show text, identifiers, and source linkage. | Repeat-upload and inspection integration tests. |
| FR-KB-005 | Support document deletion and reindexing without exposing stale indexed content. | Core | After deletion completes, the document and its chunks are absent from retrieval; after successful reindexing, retrieval uses the replacement index state; failed reindexing reports failure without exposing a partial replacement. | Lifecycle integration tests, including an injected indexing failure. |
| FR-KB-006 | Isolate knowledge bases and query the bundled corpus, user-created bases, or a selected combination. | Core | Every candidate passage comes from a selected base; selecting multiple bases permits evidence from each and excludes all others. Deletion in one base does not change another base. | Multi-corpus integration tests using distinct and overlapping documents. |
| FR-KB-007 | Support future ingestion of public documentation websites and public GitHub repositories, retaining source attribution and revisions. | Optional | An allowed public source can be imported and traced to its origin and captured revision; inaccessible or disallowed content is not indexed. | Fixture-backed connector tests and provenance review. |

### Conversational RAG

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-CHAT-001 | Answer natural-language questions over selected knowledge bases using retrieved evidence, and abstain explicitly when evidence is insufficient. | Core | An answerable fixture yields a grounded answer with citations from the selected bases; an unanswerable fixture yields an explicit insufficient-evidence outcome without invented citations. | API and evaluation tests with controlled retrieval and generation. |
| FR-CHAT-002 | Stream responses and render Markdown and code blocks for completed answers. | Core | Incremental events arrive before completion; the assembled answer matches the final content, code renders as text, and interruptions end with an identifiable incomplete or failed state. | Streaming contract and browser tests with a staged mock stream. |
| FR-CHAT-003 | Maintain conversation history and use relevant prior turns to resolve follow-up questions within the same conversation. | Core | Reopening a conversation shows ordered turns; an elliptical follow-up uses the intended prior context without incorporating another conversation or bypassing current knowledge base selection. | Conversation persistence, API, and UI tests. |
| FR-CHAT-004 | Provide citations with retrieved passage previews and capture user feedback tied to a response. | Core | Selecting a citation shows its source and corresponding passage; submitted feedback can be retrieved with the correct response reference. | Browser and API tests for citation linkage and feedback. |
| FR-CHAT-005 | Show request latency and token usage with each completed request. | Core | A response exposes measured elapsed time and reported token counts when available; missing usage is identified as unavailable rather than displayed as zero. | API and UI tests using a controlled clock and provider usage fixtures. |

### Retrieval engine

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-RAG-001 | Support configurable semantic vector, keyword, and hybrid retrieval strategies. | Core | A fixed corpus demonstrates semantic and exact-keyword matches; hybrid retrieval uses both ranking signals; the selected strategy is recorded with the request. | Deterministic retrieval tests and strategy configuration checks. |
| FR-RAG-002 | Support configurable Top-K, metadata filtering, and inspectable relevance scores. | Core | Results respect the selected filters and do not exceed the configured K; each scored result identifies its score and ranking stage; scores from unlike stages are not presented as equivalent probabilities. | Filter, ranking, and output contract tests on controlled data. |
| FR-RAG-003 | Support document reranking, relevance grading, and evidence context selection. | Advanced | When enabled, reranking can change candidate order; grading identifies relevant and irrelevant candidates; final selection excludes rejected passages and respects the context budget. | Stage-level tests with fixed ranker and grader outputs. |
| FR-RAG-004 | Support query rewriting and corrective retrieval when enabled by the retrieval strategy. | Advanced | A configured weak-evidence case retrieves again using a recorded rewrite or strategy adjustment; the original query is retained and knowledge base scope and filters remain enforced. | Workflow integration tests with inadequate first-pass evidence. |
| FR-RAG-005 | Integrate LangChain into the RAG pipeline while keeping provider-specific behavior replaceable. | Core | A pipeline execution uses the LangChain integration and produces the same retrieval and answer contract when configured with deterministic provider substitutes. | Integration test with provider substitutes and boundary review. |

### AI workflow orchestration

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-WF-001 | Use a stateful LangGraph workflow with explicit state, conditional routing, evidence sufficiency checks, and grounded answer generation. | Core | State carries the query, selected knowledge bases, retrieved evidence, routing outcome, and terminal status; adequate evidence routes to generation while insufficient evidence routes to an eligible correction or abstention. | Graph transition tests and review of the state contract. |
| FR-WF-002 | Orchestrate corrective retrieval, grounding verification, and answer regeneration when appropriate and enabled. | Advanced | Weak evidence can trigger corrective retrieval; a verification failure can trigger bounded regeneration using evidence; a persistently unsupported answer is not labeled verified and yields a safe fallback. | Graph tests forcing weak evidence and failed grounding checks. |
| FR-WF-003 | Terminate every workflow through explicit success, insufficient-evidence, or error outcomes within configured retry and timeout limits. | Core | Exhausted attempts, deadline expiry, and non-retryable errors reach a terminal state and present an understandable fallback or error without indefinite work. | Fault-injection tests for retry exhaustion, timeouts, and non-retryable errors. |

### Execution tracing

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-TRACE-001 | Assign unique request and trace identifiers and retain inspectable historical traces with workflow paths, routing decisions, node timing, and failure details. | Core | Independent requests have distinct identifiers; reopening a trace shows execution order, branch choices, node durations, and sanitized failure details where applicable. | Trace integration tests for successful and failed executions. |
| FR-TRACE-002 | Record redacted node inputs and outputs, retrieved documents, query rewrites, and retry history as observable application behavior, not private model reasoning. | Core | A multi-attempt trace shows the evidence, observable routing signals, rewrites, and attempt outcomes with sensitive fields removed; the trace UI makes no claim to expose private reasoning. | Trace artifact and UI review with seeded sensitive values and retries. |
| FR-TRACE-003 | Attribute token consumption and estimated cost to requests and relevant workflow operations. | Core | Reported provider usage is linked to the relevant operation and trace, with an estimated cost or explicit unavailability when usage or pricing is missing. | Fixture-based usage attribution and cost calculation tests. |

### AI evaluation engine

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-EVAL-001 | Create, import, and manage versioned golden datasets with human-reviewed ground truth. | Core | Cases store a question, expected answer or abstention, expected source identifiers where applicable, and metadata; review status is visible and runs using reviewed ground truth cannot silently include unreviewed cases. | Dataset validation and lifecycle tests, plus review of sample ground truth. |
| FR-EVAL-002 | Run automated batch evaluations with configurable metric selection and thresholds using DeepEval and deterministic checks where appropriate. | Core | A run records per-case metric results and derives pass/fail from configured rules; skipped, errored, and unavailable metrics are distinguishable from passing results. | Mocked batch tests for thresholds, skipped metrics, and scoring failures; authorized live integration only when explicitly approved. |
| FR-EVAL-003 | Measure retrieval Recall@K and citation accuracy against reference source identifiers, and support contextual precision and recall using annotated relevance or a clearly labeled judge-based assessment. | Core | On a fixed ranked list, Recall@K equals the fraction of distinct expected source IDs retrieved within K; reference-based citation scoring validates cited IDs and source links. Contextual metrics disclose the relevance basis and method; absent references are handled explicitly. | Hand-calculated fixture comparisons and metric metadata tests. |
| FR-EVAL-004 | Measure answer correctness, answer relevancy, faithfulness, unsupported claims, and abstention accuracy, with explicit unanswerable and adversarial cases. | Core | Cases distinguish supported answers, unsupported claims, and expected abstentions; abstention accuracy can be checked against case labels. Judge-based results are identified as probabilistic assessments, not ground truth, and can be inspected against human judgments. | Controlled answer fixtures, mocked judges, and human review of a labeled sample. |
| FR-EVAL-005 | Detect regressions, retain historical results, and export evaluation reports with configuration and dataset version tracking. | Core | A run can be compared with a designated comparable baseline using recorded thresholds or tolerances; results and exports include dataset version, configuration, score methods, and case outcomes, and flag incompatible comparisons. | Paired-run regression tests and export validation. |

### Evaluation dashboard

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-DASH-001 | Show run summaries, overall pass rates, metric summaries, and individual case results. | Core | Run totals, denominator, failures, and skipped or errored cases reconcile to individual results; users can open a case and see its metric outcomes. | Browser tests against a known mixed-outcome run. |
| FR-DASH-002 | Expose expected versus actual answers, retrieved context, metric failures, failure categories, and evidence-based potential causes. | Core | A failing case displays the comparison and relevant evidence; potential causes link to supporting metrics, passages, or trace events and are labeled as hypotheses, or shown as undetermined. | Browser tests and review of representative failure analyses. |
| FR-DASH-003 | Compare runs and visualize historical quality trends and regressions. | Advanced | A selected baseline and candidate show comparable metric changes and regressed cases; trend views flag incompatible datasets or metric definitions rather than implying a like-for-like comparison. | Browser tests with comparable and incompatible run histories. |

### Experimentation and benchmarking

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-EXP-001 | Save and version experiment configurations for chunk size and overlap, Top-K, retrieval strategy, embedding model, LLM, prompts, and temperature where supported. | Advanced | Reopening a saved version restores recorded settings; edits create a distinct version; unsupported temperature is identified and not silently applied. | Configuration round-trip and provider capability tests. |
| FR-EXP-002 | Configure reranking, rewriting, grounding verification, and retry limits, and require compatible reindexing when index-affecting settings change. | Advanced | Requests honor the selected controls within enforced limits; a changed chunking or embedding configuration selects a compatible index or requires reindexing before execution under that configuration. | Integration tests for controls, version mismatches, and reindexing. |
| FR-EXP-003 | Run reproducible baseline-versus-advanced benchmarks, retain history, and export side-by-side quality, latency, token usage, and estimated cost comparisons. | Advanced | Runs capture corpus, dataset, settings, and measurement conditions; comparison views and exports show the four dimensions and flag differences that prevent a fair comparison; historical runs can be reopened. | Deterministic repeat-run and comparison/export tests; documented measurement protocol for real runs. |

### Observability and analytics

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-OBS-001 | Record request counts and outcomes, success and error rates, latency statistics and percentiles, retry frequency, and retrieval performance. | Core | A known event set reconciles to counts, rates with denominators, configured percentiles, retries, and retrieval timings or result counts. Abstentions are distinguishable from errors. | Aggregation tests against a fixed event series. |
| FR-OBS-002 | Track token consumption, estimated API costs by operation, embedding and evaluation expenditure, and progress against the development budget. | Core | Usage is attributed to generation, embeddings, or evaluation as applicable without double counting; cost totals reconcile to operation estimates, and unknown values or estimates are identified. | Synthetic usage and price schedule reconciliation tests. |
| FR-OBS-003 | Emit structured application logs and expose historical performance trends. | Core | Logs link request and trace identifiers when applicable, include operation and outcome, and omit sensitive content by default; historical views show time-windowed performance and usage with gaps distinguishable from zero. | Schema and redaction tests plus a historical analytics smoke test. |

### Operating modes

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| FR-MODE-001 | Host a static replay-only public demo via GitHub Pages using authorized, publishable recordings of real responses, citations, execution traces, evaluation results, and benchmark comparisons. | Core | Replay is clearly labeled as recorded; all five artifact types are inspectable. The deployed artifact contains no provider credentials, live inference client, or callable paid-service proxy; interactions cannot initiate paid work. | Inspect built assets and deployment, review recording provenance, and run browser network assertions for all demo interactions. |
| FR-MODE-002 | Provide a local live mode that uses credentials supplied by the local user. | Core | Local requests use the configured user's credential; missing or invalid credentials produce a clear sanitized error without falling back to owner credentials; live mode is unavailable in the public build. | Local configuration and mocked-provider integration tests. |
| FR-MODE-003 | Optionally support local generation via Ollama and local embedding models. | Optional | An explicitly selected local configuration can index and answer without a hosted AI credential or external AI provider call; it does not silently fall back to paid services. | Local-mode integration test with network and provider-call assertions. |

## Nonfunctional requirements

| ID | Requirement | Priority | Acceptance criteria | Proposed verification |
| --- | --- | --- | --- | --- |
| NFR-SEC-001 | Protect credentials and enforce knowledge base isolation across ingestion, retrieval, tracing, and export. | Core | Credential test markers are absent from committed assets, public builds, surfaced errors, logs, traces, and exports; references outside the selected or applicable knowledge base scope are rejected. | Secret scanning, artifact inspection, and cross-scope integration tests. |
| NFR-SEC-002 | Validate untrusted inputs, handle malicious documents safely, and treat retrieved content as data rather than instructions. | Core | Invalid or over-limit inputs are rejected safely; active document content is not executed; asking the model to override application rules inside a fixture cannot change application-enforced data scope or trigger unauthorized actions; redaction is applied before diagnostic data is persisted or exported. | Validation, safe-rendering, redaction, and controlled adversarial fixture tests. |
| NFR-REL-001 | Bound retries and timeouts for workflows and jobs, fail gracefully, and preserve consistent state for recovery. | Core | Injected timeouts and partial failures reach a recorded terminal state; transient failures are retried only within bounds; restarting or retrying does not duplicate completed work or publish partial indexes or completed-run results. | Fault-injection and interrupted-job recovery tests. |
| NFR-PERF-001 | Measure end-to-end and stage latency under a documented benchmark workload and enforce configurable resource limits. | Core | Measurement reports include workload, environment, sample size, and percentile method; upload, context, or workload requests exceeding configured limits are controlled. Baselines come only from actual runs; proposed targets remain labeled unvalidated until measured and reviewed. | Limit tests and repeatable load tests, with inspection of measurement artifacts. |
| NFR-COST-001 | Enforce application-level token and evaluation batch limits and spending safeguards, and estimate usage costs transparently. | Core | Tests with known estimates show accepted work below limits and denied or stopped work at configured limits; missing pricing is not treated as free, and uncertain or concurrent usage cannot bypass configured admission controls. Estimates are labeled and distinguishable from provider invoices. | Mock-meter and concurrency tests for token, batch, and spending limits. |
| NFR-COST-002 | Keep public hosting overhead and visitor-triggered API expense at zero. | Core | Deployment uses no paid hosting resources and exposes no provider credentials, paid runtime, or paid-service proxy; interaction with the demo causes no AI API calls. | Deployment configuration and cost review, static asset inspection, and browser network tests. |
| NFR-PRIV-001 | Keep uploaded documents and derived private artifacts local except for data needed by explicitly configured external processing, and disclose that processing. | Core | Before use of an external provider, local users can see which content may be sent for embedding, generation, or evaluation. Local uploads and artifacts are excluded from public builds unless separately cleared for publication; sensitive material is protected in storage, diagnostics, and export. | Review disclosures and inspect artifact builds and outbound payloads with controlled fixtures. |
| NFR-MAINT-001 | Preserve clear presentation, API, orchestration, retrieval, ingestion, generation, evaluation, and persistence boundaries with typed contracts, documentation, and testable components. | Core | Boundary contracts use type annotations and structured data; provider-specific code stays behind clear interfaces where practical; dependencies can be substituted for tests where appropriate; significant design decisions are documented. | Architecture and code review, configured static checks, and dependency substitution tests. |
| NFR-TEST-001 | Maintain appropriate unit, integration, API, UI, retrieval, workflow, AI evaluation, adversarial, resilience, regression, and performance verification. | Core | A test inventory maps each test type and applicable requirement IDs to suites or documented procedures; deterministic fixtures and mocks cover normal, boundary, and failure paths; real measurements and judge outcomes are not fabricated. | Test inventory review, deterministic suite execution, and separately authorized runs where needed. |
| NFR-CI-001 | Run standard CI deterministically without secrets or paid provider calls; run any live LLM evaluation only with explicit authorization. | Core | A clean CI run succeeds with no provider credentials and outbound AI traffic blocked; standard CI cannot trigger a live evaluation; separate live execution has explicit approval before it runs. | CI configuration review and credential-free run with provider network assertions. |
| NFR-DEPLOY-001 | Support reproducible local setup with documented environment configuration, dependency lockfiles, and Docker Compose, plus a static public deployment. | Core | A clean environment can follow documented setup using locked dependencies and safe config templates; local services can be started via Compose; the public build deploys as static assets without a backend runtime. | Fresh-checkout setup and Compose smoke tests in a later implementation phase; static artifact and deployment review. |
| NFR-REPRO-001 | Capture versioned datasets, corpus and document provenance, run configuration snapshots, and model identifiers for evaluation and benchmark reproducibility. | Core | Persisted runs identify the dataset, corpus/index revision, effective configuration, model and metric or judge identifiers as applicable, and execution environment for benchmarks; deterministic cases can be rerun and stochastic variation is disclosed. | Manifest inspection and repeat-run tests with fixed inputs and mock providers. |
| NFR-UX-001 | Provide understandable navigation and errors, accessible interaction, and distinct loading, empty, and unavailable states. | Core | Users can complete primary flows using keyboard controls with visible focus and labeled elements; loading, empty results, failures, and unavailable measurements are distinguishable without relying on color alone. | Keyboard walkthrough, automated accessibility checks, and UI state tests. |

## Project constraints

- Initial development API spend target: **$20–$50**. This is a planning target, not an allocation or permission to spend. Paid API requests and live LLM evaluations require explicit approval.
- Ongoing public hosting cost target: **$0**. Public visitor API expense target: **$0**, enforced by the replay-only deployment rather than by giving visitors a shared quota.
- This is a public repository. Never commit credentials or sensitive configuration. Keep generated local data out of version control; publish only approved artifacts that are safe to redistribute.
- Local live operation is bring-your-own-key. Local storage does not imply that configured external providers process data locally.
- Preserve separation of responsibilities and use explicit termination in AI workflows. This specification does not select low-level designs or finalize dependency versions.

## Out of scope

- Multi-tenant SaaS hosting, enterprise authentication, billing, commercial infrastructure, fine-tuning, and unrelated AI agents.
- Public live inference, public uploads, or a hosted proxy into the repository owner's provider account.
- Private model reasoning or chain-of-thought collection.
- General web or repository crawling in Core or Advanced; the public-source connectors described in FR-KB-007 are Optional.

## Release scope by priority

| Priority | Scope |
| --- | --- |
| Core | Bundled and local knowledge bases, streaming grounded chat, semantic/keyword/hybrid retrieval, bounded orchestration, trace inspection, evaluation and diagnostic dashboard, usage analytics, static demo, local bring-your-own-key, and all nonfunctional requirements. The demo includes a recorded benchmark comparison even if interactive experiment management is not yet released. |
| Advanced | Reranking and relevance grading, query rewriting and corrective retrieval, grounding verification and regeneration, dashboard run comparisons and trend visualization, and versioned interactive experimentation and benchmarking. |
| Optional | Public website and GitHub repository ingestion; local generation and embeddings. These are not prerequisites for Core or Advanced. |

## Traceability and change conventions

- Requirement IDs are stable, unique, and independent of priority and document order. Allocate the next unused suffix within the category; retire IDs rather than reusing or renumbering them.
- Use requirement IDs in architecture decisions, implementation work, tests, and release acceptance evidence. An implementation may cover multiple IDs; a requirement may need multiple tests or a documented review.
- Use case IDs group related requirements and do not replace their acceptance criteria. Record verification evidence with the relevant revision, configuration, and result. Mark not-run or blocked checks explicitly.
- Changes to a requirement's behavior, priority, or acceptance criteria should explain the rationale and update dependent evidence. Mark unvalidated targets as proposed and never present planned capabilities as implemented.

## Open architectural decisions

| Decision to resolve | Related requirements |
| --- | --- |
| Corpus acquisition and licensing review, document identity and duplicate rules beyond identical uploads, supported extraction limits (including scanned PDFs), and how to stage index replacement. | FR-KB-001–006, NFR-SEC-002, NFR-REL-001 |
| Keyword indexing, hybrid score fusion, relevance and evidence sufficiency thresholds, and context selection under token constraints. | FR-RAG-001–004, FR-WF-001–002, NFR-COST-001 |
| Streaming protocol and how to avoid presenting provisional output as verified when grounding checks run. | FR-CHAT-002, FR-WF-002–003 |
| Trace event schema, redaction rules, storage and retention for local documents, conversations, and diagnostics, and publication review for replay artifacts. | FR-TRACE-001–003, FR-MODE-001, NFR-SEC-001–002, NFR-PRIV-001 |
| Golden dataset review and versioning workflow, metric formulas and applicability, judge calibration and disagreement handling, and baseline comparability and regression thresholds. | FR-EVAL-001–005, FR-DASH-002–003, NFR-REPRO-001 |
| Benchmark workload and measurement environment, resource defaults, and how validated baselines will inform proposed performance targets. | FR-EXP-003, FR-OBS-001, NFR-PERF-001 |
| Pricing data provenance, spending limits and reservation behavior for concurrent work, and reconciliation of unknown usage. | FR-OBS-002, NFR-COST-001 |
| How the public build excludes live capabilities and how recordings are captured, sanitized, and packaged without including local artifacts. | FR-MODE-001–002, NFR-COST-002, NFR-DEPLOY-001 |
